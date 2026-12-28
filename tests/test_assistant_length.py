"""AI Chat building to a length target with clean clip ends (#738): the lengths and the target the
model sees, a short or mislabelled proposal sent back once, lengthened/shortened diffs, the
exported edges (planner and route) and the snapping of a lengthened end to the end of a phrase.

The model is the scripted ``FakeProvider`` of ``test_assistant``.
"""

from __future__ import annotations

import dataclasses
import json
import os
import wave
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from assistant_helpers import (
    CANDS,
    CLAIMS,
    SEQ,
    A,
    B,
    FakeProvider,
    Reply,
    _Resp,
    call,
    durations,
    project,
    run,
)
from cutpoint import cache, paths, sources, telemetry
from cutpoint.assistant import (
    amounts,
    context,
    edges,
    intent,
    intent_reader,
    ops,
    prompting,
    proposing,
    providers,
    session,
    topup,
    window,
)
from cutpoint.clips import EXACT_KEYS
from cutpoint.events import voice as VO
from test_assistant_routes import finish, use
from test_assistant_routes import proj as proj


class Planner:
    """Stands in for :class:`edges.EdgePlanner`: every end is ``extra`` seconds later, and a
    phrase ends 3 s after where it is asked."""

    timing = edges.Timing()

    def __init__(self, extra: float = 0.0) -> None:
        self.extra = extra
        self.asked: list[list[str]] = []

    def unreadable(self, _source: str) -> bool:
        return False

    def plan(self, rows, **_kw):
        self.asked.append([r["id"] for r in rows])
        return {r["id"]: (r["start"], r["end"] + self.extra) for r in rows}

    def phrase_end(self, _source: str, t: float) -> float:
        return t + 3.0

    def sounds(self, _source=None):
        return []

    def protected(self, _source: str) -> list:
        return []  # no dialogue stretch or event: an add's edges stay where asked (#1375)

    def words(self, _source: str) -> list:
        return []


def planned_project(extra: float = 0.0, **kw: Any) -> session.Project:
    p = project(**kw)
    p.edges = Planner(extra)  # type: ignore[assignment]
    return p


def propose(summary: str, *ops_: dict[str, Any]) -> Any:
    return call("propose_edit", summary=summary, ops=list(ops_))


def kinds(turn: session.Turn) -> list[str]:
    return [e["kind"] for e in turn.view()["events"]]


# -- what the model sees: lengths as exported, room, the total, the target, the score scale -----


def test_the_sequence_shows_each_clip_as_exported_with_its_room_and_a_total() -> None:
    table = context.MomentTable(list(CANDS), list(SEQ))
    table.durations = durations()
    table.planned = {"c2": (40.0, 53.5)}  # the export finishes the sentence 3.5 s later
    rows = [json.loads(x) for x in context.sequence_block(table).splitlines()[1:-1]]
    assert rows[0] | {"label": ""} == {
        "pos": 1,
        "id": "m2",
        "file": "a.mp4",
        "start": 40.0,
        "end": 50.0,
        "len": 13.5,
        "at": 0.0,
        "room_before": 10.0,  # capped (a trim moves an edge out by 10 s at most)
        "room_after": 10.0,
        "label": "",
    }
    assert rows[1]["len"] == 4.0 and rows[1]["room_after"] == 10.0  # raw where nothing is planned
    assert [r["at"] for r in rows[:-1]] == [0.0, 13.5, 17.5]  # after the planned lengths
    assert rows[-1] == {"total": {"clips": 3, "len": 27.5}}
    assert table.row("c2")["len"] == 13.5 and table.row("c1")["len"] == 10.0  # a moment not in it


def test_a_moment_not_in_the_sequence_shows_its_length_planned_alone_once() -> None:
    """#1391: an unused moment's len is what it would export as, added alone (as an add op
    makes its row); a sequence row keeps its length in the sequence's plan. Only the moments
    shown are planned, each once."""
    planner = Planner(extra=9.5)  # a speech tail runs on
    table = context.MomentTable(list(CANDS), list(SEQ))
    table.planned = {"c2": (40.0, 53.5)}
    table.plan_rows = planner.plan
    assert planner.asked == []  # nothing planned before a moment is shown
    assert table.row("c1")["len"] == 19.5 and table.length("c1") == 19.5  # 10 s raw
    assert table.row("c2")["len"] == 13.5  # a sequence row: the sequence's plan
    assert table.row("c3")["len"] == 4.0  # in the sequence, not in planned: raw, not alone
    assert planner.asked == [["c1"]]  # c1 once; the rows of the sequence never alone
    assert context.sequence_length(table) == 27.5  # the sequence total is unchanged


def test_a_moment_planned_alone_is_the_row_an_add_makes() -> None:
    rows: list[list[dict[str, Any]]] = []

    def plan(given):
        rows.append([dict(r) for r in given])
        return {r["id"]: (r["start"], r["end"]) for r in given}

    long_label = {**CANDS[0], "label": "x" * 300, "transcript": "hello"}  # cut to LABEL_MAX
    table = context.MomentTable([long_label], [])
    table.plan_rows = plan
    table.row("c1")
    added = ops.apply_ops([], [{"op": "add", "id": "c1"}], [long_label], durations()).after
    assert rows == [added]


def test_a_moment_falls_back_to_its_raw_length_when_planning_fails(caplog) -> None:
    asked = []

    def broken(given):
        asked.append(given[0]["id"])
        raise OSError("unreadable")

    table = context.MomentTable(list(CANDS), [])
    table.plan_rows = broken
    assert table.row("c1")["len"] == 10.0 and table.row("c3")["len"] == 4.0
    assert table.row("c1")["len"] == 10.0
    assert asked == ["c1", "c3"]  # a failure is not asked again in the turn
    warned = [r for r in caplog.records if "could not plan a moment alone" in r.getMessage()]
    assert len(warned) == 1  # once a turn, not once a moment
    left_out = context.MomentTable(list(CANDS), [])
    left_out.plan_rows = lambda given: {}  # a row the planner leaves out: raw too
    assert left_out.row("c2")["len"] == 10.0


def test_a_moment_of_a_source_known_unreadable_is_not_planned() -> None:
    """#1391 R2: a source the turn's durations already found unreadable (None) gives its
    moments their raw length without asking the planner; one not probed yet is asked."""
    planner = Planner(extra=2.0)
    probed: list[str] = []
    found = ops.Durations({A: 100.0, B: None}, lambda p: probed.append(p))
    table = context.MomentTable(list(CANDS), [])
    table.durations = found
    table.plan_rows = planner.plan
    assert table.row("c3")["len"] == 6.0  # B not probed yet: unknown, planned
    assert probed == []  # the table asks durations nothing
    assert found[B] is None  # the sequence block or an op probed it: unreadable
    again = context.MomentTable(list(CANDS), [])
    again.durations = found
    again.plan_rows = planner.plan
    assert again.row("c3")["len"] == 4.0 and again.row("c1")["len"] == 12.0
    assert planner.asked == [["c3"], ["c1"]]


def test_only_the_moments_listed_are_planned_alone() -> None:
    many = [
        {"id": f"k{i}", "source": A, "start": i * 20.0, "end": i * 20.0 + 5, "score": 99 - i}
        for i in range(60)
    ]
    planner = Planner(extra=1.0)
    table = context.MomentTable(many, [])
    table.plan_rows = planner.plan
    plan = context.budget(8192)
    text = context.build_messages(table, [], "hi", plan)[1]["content"]
    block = text.split("<<<DATA moments", 1)[1].split("<<<END DATA>>>", 1)[0]
    listed = [json.loads(x) for x in block.splitlines() if x.startswith("{")]
    assert 0 < len(listed) <= plan.moments < len(many)
    assert planner.asked == [[table.real(r["id"])] for r in listed]  # each listed one, alone
    assert all(r["len"] == 6.0 for r in listed)  # 5 s raw, planned 1 s longer


def test_the_target_is_in_the_context() -> None:
    table = context.MomentTable(list(CANDS), list(SEQ))
    msgs = context.build_messages(table, [], "make it 4 min", context.budget(8192), target=240)
    assert "asked for about 240 s. The sequence is 24 s now (216 s short)" in msgs[1]["content"]


@pytest.mark.parametrize(
    ("seconds", "state"),
    [(117.0, "(within)"), (100.0, "(20 s short)"), (190.0, "(10 s over)")],
)
def test_a_window_goal_measures_its_low_end_with_fit_tos_tolerance(
    seconds: float, state: str
) -> None:
    """117 s in 120 to 180 s is within fit_to's tolerance of the low end: fit_to would refuse it
    as already there, so the goal line does not call it short (#1787)."""
    seq = [{"id": "w1", "source": A, "start": 0.0, "end": seconds, "label": "long"}]
    table = context.MomentTable(list(CANDS), seq)
    msgs = context.build_messages(
        table, [], "hi", context.budget(8192), target=120.0, bound="between", high=180.0
    )
    goal = f"The sequence is {seconds:.0f} s now {state}"
    assert goal in msgs[1]["content"]


@pytest.mark.parametrize("bound", ["about", "exactly"])
@pytest.mark.parametrize(
    ("seconds", "state", "fit"),
    [
        (117.0, "(within)", False),
        (100.0, "(20 s short)", True),
        (140.0, "(20 s over)", True),
        (120.0, "(within)", False),
        (116.5, "(within)", False),  # just inside the low edge of fit_to's window (116.35 s)
        (116.0, "(4 s short)", True),
        (120.5, "(1 s over)", True),  # past fit_to's slack above the target
    ],
)
def test_an_about_goal_measures_with_fit_tos_tolerance(
    bound: str, seconds: float, state: str, fit: bool
) -> None:
    """117 s for about 120 s is within fit_to's tolerance, which refuses it as already there: the
    goal line says within and does not send the model to fit_to (#1816)."""
    seq = [{"id": "w1", "source": A, "start": 0.0, "end": seconds, "label": "long"}]
    table = context.MomentTable(list(CANDS), seq)
    msgs = context.build_messages(table, [], "hi", context.budget(8192), target=120.0, bound=bound)
    assert f"The sequence is {seconds:.0f} s now {state}" in msgs[1]["content"]
    assert ("(fit_to does it)" in msgs[1]["content"]) is fit


def test_a_sequence_over_a_lower_bound_has_met_it() -> None:
    table = context.MomentTable(list(CANDS), list(SEQ))  # 24 s
    plan = context.budget(8192)

    def goal(target: float) -> str:
        return context.build_messages(table, [], "hi", plan, target=target, bound="at_least")[1][
            "content"
        ]

    assert "asked for at least 20 s. The sequence is 24 s now (met)" in goal(20)
    assert "asked for at least 60 s. The sequence is 24 s now (36 s short)" in goal(60)


def test_scores_are_0_100_except_the_visual_pool_which_is_0_10() -> None:
    plain = context.MomentTable(list(CANDS), [])
    both = context.MomentTable([*CANDS, {**CANDS[0], "id": "v1", "pool": "visual"}], [])
    first = context.build_messages(plain, [], "hi", context.budget(8192))[1]["content"]
    second = context.build_messages(both, [], "hi", context.budget(8192))[1]["content"]
    assert "(score 0-100;" in first
    assert "score 0-100, but 0-10 for the visual pool" in second


# -- the planner's lengths reach the model --------------------------------------------------------


def test_a_turn_gives_the_model_the_exported_lengths() -> None:
    fake = FakeProvider(
        [call("find_moments", query="jump"), propose("Add", {"op": "add", "id": "m1"})]
    )
    turn = run(fake, "add the laugh", proj=planned_project(extra=2.0))
    assert turn.status == "done"
    context_message = fake.requests[0]["messages"][1]["content"]
    assert '"len":12.0' in context_message.replace(" ", "")  # c2: 10 s raw, 12 s exported
    assert '"total":{"clips":3,"len":30.0}' in context_message.replace(" ", "")


# -- a proposal that falls short of the asked length is sent back once -----------------------------


def test_the_length_send_back_tells_the_model_to_keep_the_proposals_other_ops() -> None:
    """#1817: a retry of only fit_to lost the export setting, so the note says to keep the rest."""
    fake = FakeProvider(
        [
            propose(
                "Add the laugh, export vertical",
                {"op": "add", "id": "m1"},
                {"op": "set_output", "vertical": True},
            )
        ]
        * 4
    )
    run(fake, "make it 240 s and export vertical")
    sent_back = fake.requests[1]["messages"][-1]["content"]
    assert "keep your other ops (such as set_output" in sent_back


def test_a_proposal_short_of_the_asked_length_is_sent_back_once_naming_fit_to_then_taken() -> None:
    """#1370: the one length send-back tells the model to use fit_to; a second proposal that
    still misses the length is taken (the closest) and topped up by code."""
    add = {"op": "add", "id": "m1"}
    fake = FakeProvider([propose("Add the laugh", add)] * 4)
    turn = run(fake, "build about 4 minutes")
    assert turn.status == "done", turn.error
    sent_back = fake.requests[1]["messages"][-1]["content"]
    assert (
        'makes 34 s of the 240 s asked; use {"op": "fit_to", "seconds": 240} instead of trims '
        "and removes, keep your other ops (such as set_output, adds and moves), and propose "
        "again." in sent_back
    )
    assert kinds(turn) == ["rejected", "proposal"]  # the second is accepted
    assert "was 34 s, short of the 240 s" in turn.view()["events"][0]["text"]
    assert turn.view()["events"][1]["length"] > 34.0  # topped up by code
    assert turn.view()["events"][1]["auto"]["lengthened"]


def test_a_proposal_that_reaches_the_length_or_a_message_without_one_is_not_sent_back() -> None:
    long_add = {"op": "add", "id": "m1", "start": 0, "end": 30}
    fake = FakeProvider([propose("Add the laugh", long_add)])
    turn = run(fake, "build about 50 s")  # 24 + 30 = 54 s
    assert kinds(turn) == ["proposal"]
    fake = FakeProvider([propose("Add the laugh", {"op": "add", "id": "m1"})])
    assert kinds(run(fake, "add the laugh")) == ["proposal"]


def test_the_length_checked_is_the_exported_one() -> None:
    add = {"op": "add", "id": "m1", "start": 0, "end": 30}  # 54 s raw
    fake = FakeProvider([propose("Add the laugh", add)])
    # four clips end 20 s later when exported (4 x 20 = 80 s more): 134 s
    turn = run(fake, "make it 130 s", proj=planned_project(extra=20.0))
    assert kinds(turn) == ["proposal"]
    assert turn.view()["events"][0]["length"] == 134.0
    turn = run(
        FakeProvider([propose("Add the laugh", add)] * 4),
        "make it 200 s",
        proj=planned_project(20.0),
    )
    assert kinds(turn) == ["rejected", "proposal"]  # sent back once, naming fit_to (#1370)


# -- a shorter edit asked with no length that a proposal makes longer is sent back once (#1815) ---


class RunOn(Planner):
    """A clip's end runs on 15 s, as a phrase does, unless the next clip continues it in its
    source: removing a clip lets the one before it run on into the gap."""

    def plan(self, rows, **_kw):
        out = {}
        for row, nxt in zip(rows, [*rows[1:], None], strict=True):
            joined = (
                nxt is not None and nxt["source"] == row["source"] and nxt["start"] == row["end"]
            )
            out[row["id"]] = (row["start"], row["end"] if joined else row["end"] + 15.0)
        return out


RUN_ON = [  # m4, m5, m6: 10 + 10 + 17 = 37 s planned
    {"id": "r1", "source": A, "start": 10.0, "end": 20.0, "label": "one"},
    {"id": "r2", "source": A, "start": 20.0, "end": 30.0, "label": "two"},
    {"id": "r3", "source": A, "start": 30.0, "end": 32.0, "label": "three"},
]


def run_on(text: str, *ops_: dict[str, Any]) -> tuple[session.Turn, FakeProvider]:
    p = project(RUN_ON)
    p.edges = RunOn()  # type: ignore[assignment]
    fake = FakeProvider([propose("Remove a clip", *ops_)] * 4)
    return run(fake, text, proj=p), fake


def sent_back(fake: FakeProvider) -> list[str]:
    """The tool results the model was sent after its proposals."""
    return [str(r["messages"][-1]["content"]) for r in fake.requests[1:]]


def test_a_removal_that_makes_a_shorter_edit_longer_is_sent_back_once_then_taken() -> None:
    """#1815: removing m5 lets m4 run on 15 s into the gap, 42 s from 37 s."""
    turn, fake = run_on("a bit shorter", {"op": "remove", "id": "m5"})
    assert turn.status == "done", turn.error
    assert kinds(turn) == ["rejected", "proposal"]  # the second proposal goes through
    assert turn.view()["events"][0]["text"] == proposing.LONGER_PAGE
    assert turn.view()["events"][1]["length"] == 42.0
    note = sent_back(fake)[0]
    assert "makes the edit 42 s, longer than the 37 s it is now; the user asked for shorter" in note
    assert "keep your other ops, and propose again." in note


@pytest.mark.parametrize("gone", ["m4", "m6"])
def test_a_removal_that_makes_a_shorter_edit_shorter_goes_through(gone: str) -> None:
    turn, fake = run_on("make it shorter", {"op": "remove", "id": gone})  # 27 s, 35 s
    assert kinds(turn) == ["proposal"]
    assert turn.view()["events"][0]["length"] < 37.0
    assert not any("asked for shorter" in text for text in sent_back(fake))


def test_an_add_asked_with_a_shorter_part_is_not_sent_back_for_a_longer_edit() -> None:
    """An add the user asked for may make the edit longer: nothing is sent back (#1815)."""
    turn, fake = run_on("keep the intro shorter but add the outro", {"op": "add", "id": "m2"})
    assert kinds(turn) == ["proposal"]
    assert turn.view()["events"][0]["length"] > 37.0
    assert not any("asked for shorter" in text for text in sent_back(fake))


@pytest.mark.parametrize(
    "text",
    [
        "make it somewhat shorter",
        "make it a bit shorter, but don't add anything",
        "you added too many clips, make it shorter",
    ],
)
def test_an_add_nobody_asked_for_that_makes_a_shorter_edit_longer_is_sent_back_once(
    text: str,
) -> None:
    """#1852: adds do not switch the check off when the message asks for none."""
    turn, fake = run_on(text, {"op": "add", "id": "m2"}, {"op": "shorten", "seconds": 2})
    assert turn.status == "done", turn.error
    assert kinds(turn) == ["rejected", "proposal"]  # the second proposal goes through
    assert turn.view()["events"][0]["text"] == proposing.LONGER_PAGE
    assert turn.view()["events"][1]["length"] > 37.0
    note = sent_back(fake)[0]
    assert "the user asked for shorter. Leave out the adds the user did not ask for" in note
    assert "neighbours run on" not in note


def test_an_add_an_earlier_message_asked_for_does_not_count() -> None:
    """#1852: "add the outro", then "a bit shorter" whose proposal adds again."""
    p = project(RUN_ON)
    p.edges = RunOn()  # type: ignore[assignment]
    earlier = [{"user": "add the outro", "reply": "ok"}]
    fake = FakeProvider([propose("Shorter", {"op": "add", "id": "m2"})] * 4)
    turn = session.Turn(fake, p, "a bit shorter", earlier)
    assert turn.earlier[0]["user"] == "add the outro"
    turn.start()
    assert turn.done.wait(10)
    assert kinds(turn) == ["rejected", "proposal"]


@pytest.mark.parametrize(
    ("text", "asked"),
    [
        ("add the funny bits and make it shorter", True),
        ("make it shorter with more action", True),
        ("swap m3 for the goal and make it a bit shorter", True),
        ("make it shorter but put the laugh back in", True),
        ("make it shorter, then bring in another joke", True),
        ("make it shorter and mix in the laugh", True),
        ("make it shorter but put the laugh in", True),
        ("make it shorter and include the goal", True),
        ("make it shorter and don't forget to add the goal", True),
        ("make it somewhat shorter", False),
        ("make it a bit shorter and more compact", False),
        ("make it a bit more", False),
        ("make it shorter, don't add anything", False),
        ("make it shorter without adding clips", False),
        ("make it shorter instead of adding clips", False),
        ("you added too many clips, make it shorter", False),
        ("make it shorter and more dynamic", False),
        ("make it shorter, remove the extra clips", False),
        ("make it shorter, remove another clip", False),
        ("make it shorter, cut more of the talking", False),
        ("make it shorter and drop the clip in the middle", False),
        ("make it shorter, bring the length down", False),
        ("make it shorter and address the slow start", False),
        ("get it a bit shorter in the middle", False),
        ("make it shorter and get back to the action faster", False),
        ("make it shorter and put the goal in the middle", False),
        ("make it shorter, don\u2019t add anything", False),
        ("make it shorter and only include the best kills", False),
    ],
)
def test_an_add_asked_in_english_is_read(text: str, asked: bool) -> None:
    assert intent.asks_add(text) is asked


class _Direction:
    """An intent reader that reads every message as the reply ``fields`` (#1833)."""

    def __init__(self, **fields: Any) -> None:
        self.fields = fields

    def read(self, text: str, cancelled: Any = None) -> intent.Intent | None:
        reply = {"v": intent_reader.INTENT_VERSION, **intent_reader.EMPTY, **self.fields}
        return intent_reader.parse(reply)


def run_on_read(text: str, reader: Any, *ops_: dict[str, Any]) -> tuple[session.Turn, FakeProvider]:
    p = project(RUN_ON)
    p.edges = RunOn()  # type: ignore[assignment]
    fake = FakeProvider([propose("Remove a clip", *ops_)] * 4)
    turn = session.Turn(fake, p, text, reader=reader)
    turn.start()
    assert turn.done.wait(10)
    return turn, fake


@pytest.mark.parametrize("text", ["mach es etwas kürzer", "hazlo un poco más corto"])
def test_a_shorter_edit_the_reader_read_in_another_language_is_sent_back_once(text: str) -> None:
    """#1833: the regexes read no "shorter" here; the reader's length_direction does."""
    assert not intent.Intent.from_regex(text).shorter
    reader = _Direction(length_direction="shorter", edit=True)
    turn, fake = run_on_read(text, reader, {"op": "remove", "id": "m5"})
    assert turn.status == "done", turn.error
    assert turn.intent.shorter
    assert kinds(turn) == ["rejected", "proposal"]
    assert "the user asked for shorter" in sent_back(fake)[0]


@pytest.mark.parametrize("direction", ["none", "longer"])
def test_the_regexes_shorter_is_sent_back_whatever_the_reader_read(direction: str) -> None:
    """#1833: either sets it, so the reader's none or longer does not undo the English
    "shorter"; longer does nothing yet."""
    reader = _Direction(length_direction=direction, edit=True)
    turn, fake = run_on_read("make it a bit shorter", reader, {"op": "remove", "id": "m5"})
    assert turn.intent.shorter and turn.intent.longer is (direction == "longer")
    assert kinds(turn) == ["rejected", "proposal"]
    assert "the user asked for shorter" in sent_back(fake)[0]


@pytest.mark.parametrize("direction", ["none", "longer"])
def test_no_shorter_edit_read_by_either_sends_nothing_back(direction: str) -> None:
    reader = _Direction(length_direction=direction, edit=True)
    turn, fake = run_on_read("mach es etwas länger", reader, {"op": "remove", "id": "m5"})
    assert not turn.intent.shorter and kinds(turn) == ["proposal"]
    assert not any("asked for shorter" in t for t in sent_back(fake))


ADD_AND_SHORTEN = ({"op": "add", "id": "m2"}, {"op": "shorten", "seconds": 2})


def test_an_add_the_reader_reads_as_not_asked_is_sent_back_once() -> None:
    """#1855: the English words read an add in "I didn't ask you to add clips"; the reader's
    clips none does not, so a shorter edit an add makes longer goes back once."""
    text = "make it shorter, I didn't ask you to add clips"
    assert intent.asks_add(text)
    reader = _Direction(length_direction="shorter", edit=True)
    turn, fake = run_on_read(text, reader, *ADD_AND_SHORTEN)
    assert turn.status == "done", turn.error
    assert not turn.intent.adds
    assert kinds(turn) == ["rejected", "proposal"]
    assert (
        "the user asked for shorter. Leave out the adds the user did not ask for"
        in (sent_back(fake)[0])
    )


@pytest.mark.parametrize("clips", ["add", "add_one"])
def test_an_add_the_reader_read_may_make_a_shorter_edit_longer(clips: str) -> None:
    """#1855: an add asked in another language, which the English words do not read."""
    text = "mach es kürzer, aber nimm das Tor wieder rein"
    assert not intent.asks_add(text)
    reader = _Direction(length_direction="shorter", subject_is="event", clips=clips, edit=True)
    turn, fake = run_on_read(text, reader, *ADD_AND_SHORTEN)
    assert turn.intent.adds and kinds(turn) == ["proposal"]
    assert not any("asked for shorter" in t for t in sent_back(fake))


def test_a_reader_that_left_the_direction_out_keeps_the_regexes_shorter() -> None:
    class _Unread:
        def read(self, text: str, cancelled: Any = None) -> intent.Intent | None:
            fields = {**intent_reader.EMPTY, "edit": True}
            del fields["length_direction"]
            return intent_reader.parse({"v": intent_reader.INTENT_VERSION, **fields})

    turn, _fake = run_on_read("make it a bit shorter", _Unread(), {"op": "remove", "id": "m5"})
    assert turn.intent.shorter and kinds(turn) == ["rejected", "proposal"]


@pytest.mark.parametrize(
    "text",
    [
        "make it longer",  # no shorter edit asked
        "remove m5",
        "make it a bit shorter, about 41 s",  # a length: the length send-backs check it
    ],
)
def test_a_longer_edit_is_not_sent_back_without_a_shorter_one_asked_with_no_length(
    text: str,
) -> None:
    turn, fake = run_on(text, {"op": "remove", "id": "m5"})
    assert not any("asked for shorter" in t for t in sent_back(fake))
    assert proposing.LONGER_PAGE not in [e.get("text") for e in turn.view()["events"]]


# -- a summary that claims what the ops do not do gets the ops' changes after it ------------------


def test_a_summary_that_claims_a_change_the_ops_do_not_make_gets_the_changes_after_it() -> None:
    add = {"op": "add", "id": "m1"}
    fake = FakeProvider([propose("Extended the jump and added the laugh", add)])
    turn = run(fake, "add the laugh")
    assert turn.status == "done", turn.error
    assert kinds(turn) == ["proposal"]  # a summary alone does not lose the proposal
    # the model's words stay, what the ops do follows them (#1478)
    want = "Extended the jump and added the laugh (Changes: 1 added; 34 s in all.)"
    assert turn.view()["events"][0]["summary"] == want
    # inside the asked length the same (24 + 10 = 34 s of 30)
    turn = run(FakeProvider([propose("Extended the jump", add)]), "make it 30 s")
    assert kinds(turn) == ["proposal"]
    assert (
        turn.view()["events"][0]["summary"] == "Extended the jump (Changes: 1 added; 34 s in all.)"
    )
    # outside it, the length is what sends it back, and the summary is told with it once
    fake = FakeProvider([propose("Extended the jump", add)] * 2)
    run(fake, "make it 90 s")
    sent_back = fake.requests[1]["messages"][-1]["content"]
    assert "summary says it extended" in sent_back and "really make: 1 added" in sent_back


def test_a_summary_that_matches_its_ops_goes_through() -> None:
    lengthen = {"op": "trim", "id": "m2", "end_delta": 5}
    fake = FakeProvider([propose("Lengthened the jump by 5 s", lengthen)])
    assert kinds(run(fake, "longer jump")) == ["proposal"]
    shift = [{"op": "trim", "id": "m2", "end_delta": 5}, {"op": "move", "id": "m3", "to": 1}]
    fake = FakeProvider([propose("Trimmed the jump and moved the crash first", *shift)])
    assert kinds(run(fake, "tidy")) == ["proposal"]


@pytest.mark.parametrize(
    ("summary", "op", "claimed"),
    [
        ("Shortened the jump", {"op": "trim", "id": "m2", "end_delta": 5}, "shortened"),
        ("Removed the crash", {"op": "add", "id": "m1"}, "removed"),
        ("Moved the laugh first", {"op": "add", "id": "m1"}, "moved"),
        ("Graded the colors", {"op": "add", "id": "m1"}, "color"),
    ],
)
def test_each_claim_is_checked_against_the_diff(summary: str, op: dict, claimed: str) -> None:
    rows = ops.apply_ops(
        SEQ, [{**op, "id": "c1" if op["id"] == "m1" else "c2"}], CANDS, durations()
    )
    gap = ops.summary_gap(summary, rows.diff, rows.color)
    assert gap is not None and claimed in gap


def test_a_later_turn_sees_what_the_proposal_really_changed() -> None:
    fake = FakeProvider(
        [propose("Lengthened the jump", {"op": "trim", "id": "m2", "end_delta": 5})]
    )
    rec = run(fake, "longer").record()
    assert rec["reply"] == "Proposed: Lengthened the jump (changes: 1 lengthened)"


# -- the diff tells lengthened from shortened -------------------------------------------------------


def test_the_diff_tells_lengthened_shortened_and_shifted_clips_apart() -> None:
    cases = {
        "lengthened": {"op": "trim", "id": "c2", "end_delta": 2},
        "shortened": {"op": "trim", "id": "c2", "start_delta": 2},
        "trimmed": {"op": "trim", "id": "c2", "start_delta": 2, "end_delta": 2},
    }
    for want, op in cases.items():
        out = ops.apply_ops(SEQ, [op], CANDS, durations())
        assert [r["changes"] for r in out.diff if r["changes"]] == [[want]], want
    assert ops.change_counts([{"changes": ["added"]}, {"changes": ["lengthened"]}], None) == (
        "1 added, 1 lengthened"
    )


# -- guardrails ---------------------------------------------------------------------------------


def test_ops_sent_as_a_json_string_are_taken() -> None:
    text = json.dumps([{"op": "add", "id": "m1"}])
    turn = run(FakeProvider([call("propose_edit", summary="Add the laugh", ops=text)]), "add it")
    assert kinds(turn) == ["proposal"]
    assert turn.view()["events"][0]["ops"] == [{"op": "add", "id": "c1"}]


def test_a_proposal_that_removes_every_clip_needs_the_user_to_ask_for_it() -> None:
    wipe = [
        {"op": "remove", "id": "m2"},
        {"op": "remove", "id": "m3"},
        {"op": "remove", "id": "m4"},
    ]
    fake = FakeProvider([propose("Remove them all", *wipe), propose("Remove them all", *wipe)])
    turn = run(fake, "make the montage better")
    assert turn.status == "failed" or kinds(turn)[:1] == ["rejected"]
    assert "remove every clip" in fake.requests[1]["messages"][-1]["content"]
    assert "proposal" not in kinds(turn)
    fake = FakeProvider([propose("Remove them all", *wipe)])
    assert kinds(run(fake, "start over")) == ["proposal"]
    fake = FakeProvider([propose("Remove them all", *wipe)])
    assert kinds(run(fake, "clear the sequence")) == ["proposal"]


def test_a_rejected_attempt_is_an_event_saved_with_the_turn(caplog) -> None:
    bad = propose("x", {"op": "trim", "id": "m2", "end": 999})
    fake = FakeProvider([bad, propose("Add the laugh", {"op": "add", "id": "m1"})])
    with caplog.at_level("INFO", logger="cutpoint.assistant.proposing"):
        turn = run(fake, "add the laugh")
    assert kinds(turn) == ["rejected", "proposal"]
    event = turn.record()["events"][0]
    assert event["kind"] == "rejected" and "is past the source's" in event["text"]
    assert any("proposal not accepted" in r.message for r in caplog.records)


# -- Ollama: AI Chat's sampling, not the Vision role's ---------------------------------------------


def test_the_vision_role_keeps_the_models_own_sampling() -> None:
    chat = providers.OllamaProvider("http://h:1", "qwen3.5:9b", 8192)
    assert chat.options() == {
        "num_ctx": 8192,
        "temperature": providers.CHAT_TEMPERATURE,
        "presence_penalty": 1.5,
        "top_k": 20,
        "top_p": 0.95,
        "num_predict": 16384,
    }
    other = providers.OllamaProvider("http://h:1", "m", 8192)  # qwen's values only for qwen
    assert other.options() == {"num_ctx": 8192, "num_predict": 16384}  # top_p too (#1478)
    seen = providers.make_vision(providers.AssistantSettings("ollama", "m", "http://h:1", 8192))
    assert isinstance(seen, providers.OllamaProvider) and seen.options() == {"num_ctx": 8192}


# -- snapping a lengthened end to the end of the phrase ---------------------------------------------


def test_a_trim_that_lengthens_an_end_ends_at_the_phrase_end_never_past_the_source() -> None:
    def snap(_source: str, t: float) -> float:
        return t + 3.0

    def end_of(op: dict[str, Any], **kw: Any) -> float:
        out = ops.apply_ops(SEQ, [{"op": "trim", "id": "c2", **op}], CANDS, durations(), **kw)
        assert out.error is None, out.error
        return out.after[0]["end"]

    assert end_of({"end_delta": 2}, snap=snap) == 55.0  # 52 -> 55
    assert end_of({"end": 56}, snap=snap) == 59.0
    assert end_of({"end": 60}, snap=snap) == 60.0  # the snap stays within +10 s of 50
    assert end_of({"end_delta": 2}) == 52.0  # no hook: where asked
    assert end_of({"end_delta": -2}, snap=snap) == 48.0  # shorter ends stay
    assert end_of({"start_delta": -2}, snap=snap) == 50.0  # a start is not snapped
    assert end_of({"end_delta": 2}, snap=lambda _s, t: t + 50) == 60.0  # at most +10 s from 50
    late = [{"id": "c2", "source": A, "start": 40.0, "end": 95.0, "label": "jump"}]
    out = ops.apply_ops(
        late,
        [{"op": "trim", "id": "c2", "end_delta": 2}],
        CANDS,
        durations(),
        snap=lambda _s, t: t + 50,
    )
    assert out.after[0]["end"] == 100.0  # the source ends at 100 s


def test_a_turns_lengthening_trim_is_snapped_to_the_phrase() -> None:
    lengthen = propose("Lengthened the jump", {"op": "trim", "id": "m2", "end_delta": 2})
    turn = run(FakeProvider([lengthen]), "longer jump", proj=planned_project())
    assert turn.view()["events"][0]["after"][0]["end"] == 55.0


def words(*spans: tuple[float, float]) -> list[dict[str, Any]]:
    return [{"word": "w", "start": a, "end": b} for a, b in spans]


@pytest.fixture
def planner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> edges.EdgePlanner:
    # speech 10-12.5 (words 0.3 s apart run on), a pause, speech 20-21
    spoken = words((10, 10.5), (10.8, 11.5), (11.8, 12.5), (20, 21))
    monkeypatch.setattr(edges.sources, "source_words", lambda _src, _lang=None: spoken)
    monkeypatch.setattr(edges.sources, "parts", lambda _p: [])  # no cached transcript file
    return edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)


def test_the_phrase_end_is_the_last_word_of_the_speech_that_runs_on_and_a_breath(planner) -> None:
    assert planner.phrase_end(A, 11.0) == pytest.approx(12.9)  # 12.5 + breath 0.4
    assert planner.phrase_end(A, 20.5) == pytest.approx(21.4)
    assert planner.phrase_end(A, 15.0) == 15.0  # silence: where it was asked
    assert planner.phrase_end(A, 5.0) == 5.0
    assert planner.phrase_end(A, 12.6) == 12.6  # after the phrase


def test_the_phrase_end_reads_the_transcript_of_the_projects_forced_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str | None] = []

    def source_words(_src: Path, language: str | None = None) -> list[dict[str, Any]]:
        asked.append(language)
        return words((10, 10.5), (10.8, 11.5))

    monkeypatch.setattr(edges.sources, "source_words", source_words)
    monkeypatch.setattr(edges.sources, "parts", lambda _p: [])
    plan = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    plan.phrase_end(A, 11.0)
    (tmp_path / "highlights.json").write_text(json.dumps({"settings": {"language": "de"}}))
    plan.phrase_end(A, 11.0)
    assert asked == [None, "de"]  # the chains of each language are kept apart


def test_a_new_transcript_drops_the_cached_phrase_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cdir = tmp_path / "cache"
    cdir.mkdir()
    transcript = cdir / "transcript-small.json"
    monkeypatch.setattr(
        edges.sources, "parts", lambda _p: [SimpleNamespace(offset=0.0, cdir=cdir, end=None)]
    )
    spoken = [words((10, 10.5), (10.8, 11.5))]
    reads = []

    def source_words(_src: Path, _lang: str | None = None) -> list[dict[str, Any]]:
        reads.append(1)
        return spoken[0]

    monkeypatch.setattr(edges.sources, "source_words", source_words)
    plan = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    transcript.write_text("[]")
    first = plan.phrase_end(A, 11.0)
    assert plan.phrase_end(A, 11.0) == first and len(reads) == 1  # cached
    spoken[0] = words((10, 10.5), (10.8, 13.0))  # the video was transcribed again
    transcript.write_text('["new"]')
    assert plan.phrase_end(A, 11.0) == pytest.approx(13.4)
    assert len(reads) == 2
    assert len(plan._chains) == 1 and len(plan._words) == 1  # the old transcript's are gone


def test_no_transcript_leaves_the_end_where_it_was_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(edges.sources, "source_words", lambda _src, _lang=None: None)
    monkeypatch.setattr(edges.sources, "parts", lambda _p: [])
    assert edges.EdgePlanner(tmp_path).phrase_end(A, 11.0) == 11.0


# -- planning the exported edges ----------------------------------------------------------------------


class Plan:
    def __init__(self, entry: dict[str, Any], start: float, end: float) -> None:
        self.entry, self.start, self.end = entry, start, end


@pytest.fixture
def planning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """``plan_edges`` and ``probe`` replaced: the calls are recorded, the ends move 1.5 s."""
    seen: dict[str, Any] = {"calls": []}

    def fake_plan(moments, project, **kw):
        seen["calls"].append({"moments": moments, "project": project, **kw})
        return [Plan(m, m["start"] - 0.5, m["end"] + 1.5) for m in moments]

    monkeypatch.setattr(edges, "plan_edges", fake_plan)
    monkeypatch.setattr(edges, "probe", lambda p: p)
    cache.save_json(
        tmp_path / "highlights.json", {"style": "funny", "settings": {"language": "en"}}
    )
    return seen


def test_a_clip_the_export_drops_is_zero_length_with_a_reason(
    tmp_path: Path, planning, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        edges, "plan_edges", lambda moments, project, **kw: [Plan(m, 0.0, 9.0) for m in moments[:1]]
    )
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    got, reasons = planner.explain(SEQ)
    dropped = SEQ[1]["id"]
    assert got[dropped][0] == got[dropped][1]
    assert reasons[dropped] == "inside another clip"


def test_the_planner_plans_with_smart_tails_and_speech_aware_cuts_on(
    tmp_path: Path, planning
) -> None:
    got = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name).plan(SEQ)
    assert got["c2"] == (39.5, 51.5) and set(got) == {"c2", "c3", "x9"}
    call_ = planning["calls"][0]
    assert call_["tail"].enabled and call_["speech"].enabled and call_["language"] == "en"
    assert all("smart_tail" not in m and "speech_aware" not in m for m in call_["moments"])


def test_a_flag_off_or_a_rows_own_off_reaches_the_plan(tmp_path: Path, planning) -> None:
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    planner.plan(SEQ, smart_tail=False)
    assert all(m["smart_tail"] is False for m in planning["calls"][-1]["moments"])
    rows = [{**SEQ[0], "speech_aware": False}, *SEQ[1:]]
    planner.plan(rows)
    flags = [m.get("speech_aware") for m in planning["calls"][-1]["moments"]]
    assert flags == [False, None, None]


def test_an_exact_row_is_planned_at_its_own_edges(tmp_path: Path, planning) -> None:
    """An add_range row reaches the plan with tails, speech pass and padding off, and the same
    rows with and without ``exact`` are two plans."""
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    planner.plan(SEQ)
    rows = [{**SEQ[0], "exact": True}, *SEQ[1:]]
    planner.plan(rows)
    assert len(planning["calls"]) == 2
    word, other, _ = planning["calls"][-1]["moments"]
    assert {k: word[k] for k in EXACT_KEYS} == EXACT_KEYS
    assert "smart_tail" not in other and "speech_aware" not in other


def test_the_planner_reads_a_sources_words_once(tmp_path: Path, monkeypatch) -> None:
    asked: list[Path] = []

    def source_words(src: Path, _language: str | None = None) -> list[dict[str, Any]]:
        asked.append(src)
        return words((10, 10.5), (11, 11.4))

    monkeypatch.setattr(edges.sources, "source_words", source_words)
    monkeypatch.setattr(edges.sources, "parts", lambda _p: [])
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    assert [w["start"] for w in planner.words(A)] == [10, 11]
    planner.phrase_end(A, 10.2)  # the phrase ends read the same words
    assert asked == [tmp_path / "a.mp4"]
    (tmp_path / "highlights.json").write_text(json.dumps({"settings": {"language": "de"}}))
    planner.words(A)  # another transcript: read again, and it replaces the one held
    assert len(asked) == 2 and len(planner._words) == 1
    monkeypatch.setattr(edges.sources, "source_words", lambda *_a: None)
    assert planner.words(B) == []  # no transcript: no words


def test_the_same_sequence_is_planned_once(tmp_path: Path, planning) -> None:
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    first = planner.plan(SEQ)
    assert planner.plan([dict(r) for r in SEQ]) == first
    assert len(planning["calls"]) == 1
    planner.plan([{**SEQ[0], "end": 51.0}, *SEQ[1:]])  # one trim: planned again
    assert len(planning["calls"]) == 2
    assert edges.length(SEQ, first) == pytest.approx(24 + 3 * 2.0)


def test_the_analysis_files_are_parsed_once_while_they_are_unchanged(
    tmp_path: Path, planning, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1085 A759: highlights.json and events.json are read and the events grouped once for
    many plans; a rewritten file, or other event types (a HUD preset changed), are read or
    grouped again, and a file held by hold_outputs is read from the hold."""
    ev = {"source": A, "kind": "audio", "label": "Laughter", "start": 41.0, "end": 42.0}
    cache.save_json(tmp_path / "events.json", {"events": [ev]})
    read: list[str] = []
    grouped: list[int] = []
    load_json, group_events = cache.load_json, edges.group_events
    mine = {"highlights.json", "events.json"}  # the presets are looked up each time (cheap)

    def counted(f: Path) -> Any:
        read.extend([f.name] if f.parent == tmp_path and f.name in mine else [])
        return load_json(f)

    monkeypatch.setattr(edges.cache, "load_json", counted)
    monkeypatch.setattr(edges, "group_events", lambda d, t: grouped.append(1) or group_events(d, t))
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)

    def events() -> dict[str, Any]:
        return planning["calls"][-1]["events"]

    planner.plan(SEQ)
    planner.plan([{**SEQ[0], "end": 51.0}, *SEQ[1:]])  # another sequence: planned again
    assert len(planning["calls"]) == 2
    assert sorted(read) == ["events.json", "highlights.json"] and len(grouped) == 1
    assert planning["calls"][0]["events"] is events()
    cache.save_json(tmp_path / "events.json", {"events": [{**ev, "start": 43.0}]})
    planner.plan([{**SEQ[0], "end": 52.0}, *SEQ[1:]])
    assert sorted(read) == ["events.json", "events.json", "highlights.json"]
    assert len(grouped) == 2 and [e["start"] for e in events()[str(Path(A))]] == [43.0]

    resolve = edges.eventtypes.resolve
    monkeypatch.setattr(edges.eventtypes, "resolve", lambda p, d: {A: ()})
    planner.plan([{**SEQ[0], "end": 53.0}, *SEQ[1:]])  # no event types now: grouped again
    assert len(read) == 3 and len(grouped) == 3
    monkeypatch.setattr(edges.eventtypes, "resolve", resolve)

    hl = {"style": "funny", "settings": {"language": "de"}}
    cache.save_json(tmp_path / "highlights.json", hl)
    planner.plan([{**SEQ[0], "end": 54.0}, *SEQ[1:]])
    assert read.count("highlights.json") == 2 and planning["calls"][-1]["language"] == "de"

    with cache.hold_outputs(tmp_path, ["events.json"]):  # analyze holds its results back
        cache.save_json(tmp_path / "events.json", {"events": [{**ev, "start": 47.0}]})
        planner.plan([{**SEQ[0], "end": 55.0}, *SEQ[1:]])
        assert [e["start"] for e in events()[str(Path(A))]] == [47.0]


def test_a_sequence_that_cannot_be_planned_keeps_its_raw_ranges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, planning
) -> None:
    def broken(*_a, **_k):
        raise ValueError("c2: 40.00-50.00 is outside a.mp4")

    monkeypatch.setattr(edges, "plan_edges", broken)
    got = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name).plan(SEQ)
    assert got == {r["id"]: (r["start"], r["end"]) for r in SEQ}


# -- the route the page asks for the planned edges ----------------------------------------------------


def test_the_edges_route_returns_each_rows_exported_range(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, proj, planning
) -> None:
    p, seq, _ids = proj
    before = {f: f.stat().st_mtime_ns for f in p.rglob("*") if f.is_file()}
    res = ui_client.post("/api/projects/cli/edges", json={"segments": seq})
    assert res.status_code == 200, res.text
    edges_ = res.json()["edges"]
    assert edges_[seq[0]["id"]] == {"start": seq[0]["start"] - 0.5, "end": seq[0]["end"] + 1.5}
    assert planning["calls"][0]["tail"].enabled and planning["calls"][0]["speech"].enabled
    off = ui_client.post(
        "/api/projects/cli/edges",
        json={"segments": seq, "smart_tail": False, "speech_aware": False},
    )
    assert off.status_code == 200
    assert all(m["smart_tail"] is False for m in planning["calls"][-1]["moments"])
    assert {
        f: f.stat().st_mtime_ns for f in p.rglob("*") if f.is_file()
    } == before  # writes nothing
    assert ui_client.post("/api/projects/cli/edges", json={"segments": "x"}).status_code == 400
    no_reason = ui_client.post("/api/projects/cli/edges", json={"segments": seq}).json()["edges"]
    assert all("reason" not in e for e in no_reason.values())  # fake plans carry no tail record
    bad = ui_client.post("/api/projects/cli/edges", json={"segments": seq, "smart_tail": "yes"})
    assert bad.status_code == 400
    assert ui_client.post(
        "/api/projects/cli/edges", json={}, headers={"X-Cutpoint-Token": "no"}
    ).status_code in (
        401,
        403,
    )


@pytest.fixture
def explained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """``plan_edges`` replaced by plans with tail, speech and padding records: c2 gets an event
    tail, c3 only a speech-aware move, x9 stays as it was."""
    seen: dict[str, Any] = {"calls": []}

    class Rich(Plan):
        def __init__(self, entry, start, end, *, tail=None, speech=None, pad_rec=None) -> None:
            super().__init__(entry, start, end)
            self.tail = SimpleNamespace(reason=tail[0], extension=tail[1]) if tail else None
            self.speech, self.pad_rec = speech, pad_rec

    def fake_plan(moments, project, **kw):
        seen["calls"].append({"moments": moments, **kw})
        by = {m["id"]: m for m in moments}
        out = []
        if "c2" not in by:  # the route test's own ids: the first row gets the event tail
            m = moments[0]
            out.append(Rich(m, m["start"], m["end"] + 10.22, tail=("event payoff (jump)", 10.22)))
        if "c2" in by:
            m = by["c2"]
            out.append(Rich(m, m["start"], m["end"] + 10.22, tail=("event payoff (jump)", 10.22)))
        if "c3" in by:
            m = by["c3"]
            out.append(Rich(m, m["start"] - 1, m["end"], speech={"start": {"moved": -1.0}}))
        if "x9" in by:
            m = by["x9"]
            out.append(Rich(m, m["start"], m["end"], tail=("min tail", 0.0)))
        return out

    monkeypatch.setattr(edges, "plan_edges", fake_plan)
    monkeypatch.setattr(edges, "probe", lambda p: p)
    cache.save_json(tmp_path / "highlights.json", {"style": "funny"})
    return seen


def test_a_moved_range_says_why_and_an_unmoved_one_does_not(tmp_path: Path, explained) -> None:
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    got, reasons = planner.explain(SEQ)
    assert reasons == {"c2": "event tail", "c3": "speech-aware"}
    assert got["c2"][1] == pytest.approx(SEQ[0]["end"] + 10.22)
    assert planner.explain(SEQ)[1] == reasons and len(explained["calls"]) == 1  # cached with it


def test_the_event_tail_smart_tail_and_extend_reasons() -> None:
    def plan(**kw: Any) -> Any:
        return SimpleNamespace(**{"tail": None, "speech": None, "pad_rec": None, **kw})

    assert edges._reason(plan(tail=SimpleNamespace(reason="audio settled", extension=2.0))) == (
        "smart tail"
    )
    assert edges._reason(plan(pad_rec={"applied": {"start": 0.0, "end": 1.5}})) == "extend"
    both = plan(
        tail=SimpleNamespace(reason="event payoff (x)", extension=3.0),
        pad_rec={"applied": {"start": 1.0, "end": 0.0}},
    )
    assert edges._reason(both) == "event tail, extend"
    assert edges._reason(plan()) is None


def test_the_other_export_settings_reach_the_plan(tmp_path: Path, explained) -> None:
    opts = edges.ExportOptions(
        event_window=4.0, tail_min=2.0, tail_max=6.0, speech_max_extend=3.0, extend_start=1.0
    )
    edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name).plan(SEQ, options=opts)
    call_ = explained["calls"][0]
    assert (call_["tail"].tail_min, call_["tail"].tail_max) == (2.0, 6.0)
    assert call_["speech"].max_extend == 3.0
    assert call_["padding"].start == 1.0 and call_["padding"].end == 0.0


def test_the_edges_route_sends_the_reason_and_takes_the_export_settings(
    ui_client: TestClient, proj, explained
) -> None:
    _p, seq, _ids = proj
    res = ui_client.post(
        "/api/projects/cli/edges",
        json={
            "segments": seq,
            "event_tails": "off",
            "event_window": 4,
            "tail_min": 2,
            "tail_max": 6,
            "extend_start": 1.5,
            "extend_end": 2,
        },
    )
    assert res.status_code == 200, res.text
    call_ = explained["calls"][-1]
    assert call_["event_settings"].enabled is False and call_["padding"].end == 2
    assert call_["tail"].tail_min == 2 and call_["tail"].tail_max == 6
    for body in (
        {"event_tails": "maybe"},
        {"tail_max": -1},
        {"event_window": 0},
        {"extend_end": 99},
    ):
        assert (
            ui_client.post("/api/projects/cli/edges", json={"segments": seq, **body}).status_code
            == 400
        )
    shown = ui_client.post("/api/projects/cli/edges", json={"segments": seq}).json()["edges"]
    reasons = {k: v.get("reason") for k, v in shown.items()}
    assert "event tail" in reasons.values()


# -- the page's timing settings in the chat (#1385) --------------------------------------------------


def test_a_timed_planner_plans_with_its_timing_and_shares_the_cache(
    tmp_path: Path, planning
) -> None:
    """The view plans with its settings, through the planner's cache, whose key tells settings
    apart; the words, phrase ends and protected stretches are the planner's own."""
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    off = planner.timed(edges.Timing(smart_tail=False))
    off.plan(SEQ)
    assert all(m["smart_tail"] is False for m in planning["calls"][-1]["moments"])
    off.plan(SEQ)
    planner.timed(edges.Timing(smart_tail=False)).plan(SEQ)
    assert len(planning["calls"]) == 1  # the same settings: planned once
    planner.plan(SEQ)  # the defaults: planned again
    assert all("smart_tail" not in m for m in planning["calls"][-1]["moments"])
    planner.timed(edges.Timing()).plan(SEQ)
    assert len(planning["calls"]) == 2
    padded = edges.Timing(options=edges.ExportOptions(extend_end=2.0))
    planner.timed(padded).plan(SEQ)
    assert len(planning["calls"]) == 3 and planning["calls"][-1]["padding"].end == 2.0
    assert (off.words, off.phrase_end, off.protected) == (
        planner.words,
        planner.phrase_end,
        planner.protected,
    )


def test_timing_reads_back_what_it_wrote_and_a_proposal_without_one_as_the_defaults() -> None:
    t = edges.Timing(smart_tail=False, options=edges.ExportOptions(event_tails=True, tail_max=4.0))
    assert t.to_json() == {
        "smart_tail": False,
        "speech_aware": True,
        "event_tails": "on",
        "tail_max": 4.0,
    }
    assert edges.Timing.from_json(t.to_json()) == t
    assert edges.Timing.from_json(None) == edges.Timing() == edges.Timing.from_json({})


@pytest.fixture
def timed_planning(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """``plan_edges`` whose ends follow the settings: 1.5 s of smart tail unless it is off,
    plus Extend end."""
    calls: list[dict[str, Any]] = []

    def fake_plan(moments, project, **kw):
        calls.append({"moments": moments, **kw})
        pad = kw["padding"].end if kw["padding"] is not None else 0.0
        return [
            Plan(m, m["start"], m["end"] + (0.0 if m.get("smart_tail") is False else 1.5) + pad)
            for m in moments
        ]

    monkeypatch.setattr(edges, "plan_edges", fake_plan)
    monkeypatch.setattr(edges, "probe", lambda p: p)
    return calls


def ask_timed(ui_client: TestClient, segments: list, **timing: Any) -> dict[str, Any]:
    res = ui_client.post(
        "/api/projects/cli/assistant/turns",
        json={"text": "add the fall", "segments": segments, **timing},
    )
    assert res.status_code == 200, res.text
    return finish(ui_client, res.json()["id"])


def test_a_turn_plans_with_the_pages_timing_and_its_length_is_the_sequences(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, proj, timed_planning
) -> None:
    """The agreement (#1385): a proposal's length is what /edges plans for its result with the
    same settings, and the proposal records them."""
    _p, seq, _ids = proj
    add = [{"op": "add", "id": "m3"}]
    use(monkeypatch, FakeProvider([call("propose_edit", summary="Add the fall", ops=add)]))
    timing = {"smart_tail": False, "extend_end": 2}
    prop = ask_timed(ui_client, seq, **timing)["events"][-1]
    assert prop["kind"] == "proposal", prop
    assert all(m["smart_tail"] is False for m in timed_planning[0]["moments"])
    assert prop["timing"] == {
        "smart_tail": False,
        "speech_aware": True,
        "event_tails": "auto",
        "extend_end": 2.0,
    }
    shown = ui_client.post(
        "/api/projects/cli/edges", json={"segments": prop["after"], **timing}
    ).json()["edges"]
    assert prop["length"] == pytest.approx(
        sum(e["end"] - e["start"] for e in shown.values()), abs=0.05
    )
    assert prop["length"] == pytest.approx(3 * (8 + 2), abs=0.05)  # not the defaults' 3 x 9.5


def test_a_turn_without_timing_plans_with_the_defaults_and_a_wrong_value_is_400(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, proj, timed_planning
) -> None:
    _p, seq, _ids = proj
    add = [{"op": "add", "id": "m3"}]
    use(monkeypatch, FakeProvider([call("propose_edit", summary="Add the fall", ops=add)]))
    prop = ask_timed(ui_client, seq)["events"][-1]
    assert prop["timing"] == edges.Timing().to_json()
    assert all("smart_tail" not in m for m in timed_planning[0]["moments"])
    for bad_ in ({"speech_aware": "no"}, {"tail_max": -1}, {"event_tails": "x"}):
        res = ui_client.post(
            "/api/projects/cli/assistant/turns",
            json={"text": "add the fall", "segments": seq, **bad_},
        )
        assert res.status_code == 400, bad_


def test_apply_after_a_timing_change_plans_the_proposal_again(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, proj, timed_planning
) -> None:
    """Other settings than the proposal's count as a change: its ops are applied again
    (``rebased``) and the entry records the settings; a proposal saved without ``timing`` is
    of the defaults."""
    p, seq, ids = proj
    add = [{"op": "add", "id": "m3"}]
    use(monkeypatch, FakeProvider([call("propose_edit", summary="Add the fall", ops=add)]))
    prop = ask_timed(ui_client, seq)["events"][-1]
    url = f"/api/projects/cli/assistant/proposals/{prop['id']}/applied"
    same = ui_client.post(url, json={"segments": seq}).json()
    assert same["rebased"] is False and same["timing"] == edges.Timing().to_json()
    moved = ui_client.post(url, json={"segments": seq, "speech_aware": False}).json()
    assert moved["rebased"] is True and [s["id"] for s in moved["after"]] == [*ids[:2], ids[2]]
    assert moved["timing"]["speech_aware"] is False
    assert ui_client.post(url, json={"segments": seq, "smart_tail": 1}).status_code == 400
    turn = next(iter(ui_client.app.state.assistant.of(str(p))))
    del turn.proposal(prop["id"])["timing"]  # made before #1385
    old = ui_client.post(url, json={"segments": seq, "smart_tail": True}).json()
    assert old["rebased"] is False


# -- round 2 ----------------------------------------------------------------------------------------


def done_chunk(reason: str, evaluated: int, prompt: int) -> list[dict]:
    return [
        {"message": {"role": "assistant", "content": "a long list"}, "done": False},
        {
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": reason,
            "eval_count": evaluated,
            "prompt_eval_count": prompt,
        },
    ]


def test_the_output_cap_is_not_a_context_cut_off(monkeypatch: pytest.MonkeyPatch) -> None:

    def chat(lines: list[dict]) -> None:
        monkeypatch.setattr(providers.requests, "post", lambda *a, **k: _Resp(lines=lines))
        p = providers.OllamaProvider("http://h:1", "m", 50000)
        p.chat([])

    with pytest.raises(providers.OutputCapError, match="limit of 16384 tokens"):
        chat(done_chunk("length", 16384, 20000))  # a 20k prompt in 50k context
    with pytest.raises(providers.TruncatedError) as err:
        chat(done_chunk("length", 3000, 47500))  # the context ran out
    assert not isinstance(err.value, providers.OutputCapError)


def test_a_reply_at_the_output_cap_is_asked_again_shorter_without_shrinking_the_context() -> None:
    def capped(_messages: Any) -> Any:
        raise providers.OutputCapError("at its limit", 16384)

    ok = propose("Add the laugh", {"op": "add", "id": "m1"})
    fake = FakeProvider([capped, ok])
    turn = run(fake, "add the laugh")
    assert turn.status == "done", turn.error
    assert fake.requests[1]["messages"][-1]["content"] == session.SHORT_REPLY
    assert len(fake.requests[1]["messages"]) == len(fake.requests[0]["messages"]) + 1  # no shrink
    twice = run(FakeProvider([capped, capped]), "add the laugh")
    assert twice.status == "failed" and "reply limit (16384 tokens) twice" in twice.error
    assert "context_tokens" not in twice.error


@pytest.mark.parametrize(
    ("summary", "claims"),
    [
        ("Added the laugh at the start", True),
        ("A longer, colorful, top-grade montage with a steep drop-in and smooth moves", False),
        ("Cut out the crash and regraded the footage", True),
    ],
)
def test_a_claim_is_an_edit_verb_not_an_adjective_or_noun(summary: str, claims: bool) -> None:
    rows = [{"changes": []}]  # nothing happened
    assert (ops.summary_gap(summary, rows) is not None) is claims


def test_too_long_is_sent_back_too_and_a_retry_further_off_falls_back_on_the_first() -> None:
    long_add = {"op": "add", "id": "m1", "start": 10, "end": 20}
    fake = FakeProvider(
        [
            propose("Add the laugh", long_add),
            propose("Remove the jump", {"op": "remove", "id": "m2"}),
        ]
    )
    turn = run(fake, "make it 60 s")
    sent = fake.requests[1]["messages"][-1]["content"]
    assert 'makes 34 s of the 60 s asked; use {"op": "fit_to", "seconds": 60}' in sent
    final = turn.view()["events"][-1]
    # the retry made 14 s: the first (34 s) is kept and topped up by code to the target
    assert final["kind"] == "proposal" and final["length"] >= 51 and final["auto"]
    fake = FakeProvider([propose("Add the laugh", long_add)] * 2)
    over = run(fake, "make it 20 s")
    # the model is told to fit it, the page gets a plain line (#1478, #1370)
    assert '{"op": "fit_to", "seconds": 20}' in fake.requests[1]["messages"][-1]["content"]
    page = "The proposal was 34 s, over the 20 s asked; asked again."
    assert over.view()["events"][0]["text"] == page


def test_a_model_that_answers_in_text_or_runs_out_of_rounds_gets_the_earlier_proposal() -> None:
    add = propose("Add the laugh", {"op": "add", "id": "m1"})
    text = Reply("I cannot reach it", [], {"role": "assistant", "content": "I cannot reach it"})
    turn = run(FakeProvider([add, text, text]), "make it 60 s")  # the text again after the nudge
    assert turn.status == "done" and kinds(turn) == ["rejected", "proposal"]
    lookups = [call("find_moments", query="laugh")] * session.MAX_ROUNDS
    turn = run(FakeProvider([add, *lookups]), "make it 60 s")
    assert turn.status == "done" and kinds(turn)[-1] == "proposal"


def test_a_trim_lengthens_an_edge_by_at_most_ten_seconds_per_proposal() -> None:
    def trim(*edits: dict) -> Any:
        return ops.apply_ops(
            SEQ, [{"op": "trim", "id": "c2", **e} for e in edits], CANDS, durations()
        )

    assert trim({"end_delta": 10}).error is None
    assert "at most +10 s per edge" in trim({"end_delta": 10.5}).error
    assert "at most +10 s per edge" in trim({"start": 29}).error
    assert (
        "at most +10 s per edge" in trim({"end_delta": 6}, {"end_delta": 6}).error
    )  # per proposal
    assert trim({"end_delta": -5}).error is None  # shorter is free


def test_the_cap_refusal_says_the_direction_and_how_to_shorten() -> None:
    """The model read "at most +10 s per edge" as a size limit and retried a negative
    start_delta, which still lengthened: the text names the way the edge moves."""

    def trim(**edit: float) -> Any:
        return ops.apply_ops(SEQ, [{"op": "trim", "id": "c2", **edit}], CANDS, durations())

    for edit, why in [
        (
            {"start_delta": -30},
            "the start would move 30 s earlier (outward); to shorten from the start give "
            "a later start or a positive start_delta, or use shorten; outward is at most +10 s "
            "per edge in a proposal (asked +30 s)",
        ),
        (
            {"start": 10},  # absolute, as a sequence apply file gives it
            "the start would move 30 s earlier (outward); to shorten from the start give "
            "a later start or a positive start_delta, or use shorten; outward is at most +10 s "
            "per edge in a proposal (asked +30 s)",
        ),
        (
            {"end_delta": 30},
            "the end would move 30 s later (outward); to shorten from the end give an "
            "earlier end or a negative end_delta, or use shorten; outward is at most +10 s "
            "per edge in a proposal (asked +30 s)",
        ),
    ]:
        error = trim(**edit).error
        assert error is not None and error.endswith(why), (edit, error)
        assert error.startswith("op 1 (trim "), error
    assert trim(start_delta=5).error is None  # shortening from the start is accepted


def test_an_add_edge_far_from_the_moment_is_ignored_and_the_rest_kept() -> None:
    def add(*extra: dict, **e: Any) -> Any:
        return ops.apply_ops(SEQ, [{"op": "add", "id": "c1", **e}, *extra], CANDS, durations())

    def edges(out: Any) -> tuple[float, float]:
        row = next(s for s in out.after if s["id"] == "c1")
        return row["start"], row["end"]

    out = add(start=0, end=30)  # the moment is 10-20: both within 10 s
    assert out.error is None and out.notes == [] and edges(out) == (0, 30)
    out = add(end=31)  # 11 s away: the moment's own end, with a note
    assert out.error is None and edges(out) == (10, 20)
    assert out.notes == ["add c1: end 31 ignored (not near the moment's 10-20); added as it is"]
    out = add({"op": "remove", "id": "c2"}, start=-10, end=15)  # negative start; rest applied
    assert out.error is None and edges(out) == (10, 15)
    assert all(s["id"] != "c2" for s in out.after)
    assert out.notes == ["add c1: start -10 ignored (not near the moment's 10-20); added as it is"]
    out = add(start=-50, end=2)  # both far away
    assert edges(out) == (10, 20) and len(out.notes) == 2 and out.ignored == ["c1"]
    assert add().ignored == [] and add(end=31).ignored == ["c1"]
    out = add(start=20)  # within the slack but not before the moment's own end: both fall back
    assert edges(out) == (10, 20) and out.notes[0].startswith("add c1: start 20 ignored (")
    out = add(start=19.95)  # under the shortest clip: only the edge given is named
    assert edges(out) == (10, 20) and out.notes[0].startswith("add c1: start 19.95 ignored (")
    early = [{"id": "e1", "source": CANDS[0]["source"], "start": 5.0, "end": 9.0, "score": 1}]
    out = ops.apply_ops(SEQ, [{"op": "add", "id": "e1", "start": -3}], early, durations())
    assert (out.after[-1]["start"], out.after[-1]["end"]) == (5, 9)  # -3 is before 0
    assert out.notes[0].startswith("add e1: start -3 ignored (")
    assert "must be a number" in add(start="x").error  # the other checks stay
    unknown = ops.apply_ops(SEQ, [{"op": "add", "id": "zz"}], CANDS, durations())
    assert "not a moment" in unknown.error


def test_a_proposal_with_an_ignored_add_edge_is_shown_with_a_note() -> None:
    bad = {"op": "add", "id": "m1", "start": -10, "end": 5}  # times relative to the moment
    turn = run(FakeProvider([propose("Add the laugh", bad)]), "add the laugh")
    final = turn.view()["events"][-1]
    assert final["kind"] == "proposal" and "notes" not in final
    assert "1 clip was added at its own length" in final["summary"]
    assert "ignored" not in final["summary"] and "m1" not in final["summary"]
    assert "ignored" not in "".join(str(e.get("text", "")) for e in turn.view()["events"][:-1])
    assert next(r["changes"] for r in final["diff"] if r["id"] == "c1")


def test_two_ignored_adds_are_one_plural_line() -> None:
    one = {"op": "add", "id": "m1", "start": -10, "end": 20}
    two = {"op": "add", "id": "m3", "end": 500}  # the crash, out of the sequence here
    proj = project(segments=[SEQ[0], SEQ[2]])
    turn = run(FakeProvider([propose("Add both", one, two)]), "add both", proj=proj)
    final = turn.view()["events"][-1]
    assert (
        "2 clips were added at their own length: the times asked did not fit." in final["summary"]
    )
    assert "ignored" not in final["summary"]


def test_a_fallback_proposal_keeps_the_edge_note_and_no_notes_key() -> None:
    bad = {"op": "add", "id": "m1", "start": -10, "end": 20}
    fake = FakeProvider([propose("Add the laugh", bad)] + [call("find_moments", query="x")] * 8)
    turn = run(fake, "make it 240 s")
    events = turn.view()["events"]
    shown = [e["text"] for e in events if e["kind"] == "rejected" and "asked" in e["text"]]
    assert shown and all("ignored" not in t and "m1" not in t for t in shown)
    assert any("1 clip was added at its own length" in t for t in shown)
    sent = fake.requests[1]["messages"][-1]["content"]  # the model keeps the tool's own note
    assert "add m1: start -10 ignored (not near the moment's 10-20)" in sent
    final = events[-1]
    assert final["kind"] == "proposal" and "notes" not in final
    assert "1 clip was added at its own length" in final["summary"]
    assert "ignored" not in final["summary"]


def test_one_past_the_end_is_the_last_position() -> None:
    out = ops.apply_ops(SEQ, [{"op": "move", "id": "c2", "to": 4}], CANDS, durations())
    assert out.error is None and [s["id"] for s in out.after][-1] == "c2"
    out = ops.apply_ops(SEQ, [{"op": "add", "id": "c1", "at": 4}], CANDS, durations())
    assert out.error is None and out.after[-1]["id"] == "c1"


def test_the_room_follows_the_exported_edges() -> None:
    table = context.MomentTable(list(CANDS), list(SEQ))
    table.durations = durations()
    table.planned = {"c2": (47.0, 98.5)}  # exported edges, not the raw 40-50
    rows = [json.loads(x) for x in context.sequence_block(table).splitlines()[1:-1]]
    assert rows[0]["room_before"] == 10.0 and rows[0]["room_after"] == 1.5


@pytest.mark.parametrize(
    "text",
    [
        "remove all the laughing clips",
        "drop every clip under 3 s",
        "reset the order",
        "clear it up",
    ],
)
def test_a_narrow_request_does_not_disable_the_remove_all_guard(text: str) -> None:
    wipe = [{"op": "remove", "id": i} for i in ("m2", "m3", "m4")]
    fake = FakeProvider([propose("Remove them all", *wipe)] * 2)
    assert "proposal" not in kinds(run(fake, text))
    for ok in ("remove all clips", "remove everything", "empty the sequence", "start over"):
        assert kinds(run(FakeProvider([propose("Remove them all", *wipe)]), ok)) == ["proposal"]


def test_malformed_json_ops_are_rejected_with_the_parse_error() -> None:
    bad = call("propose_edit", summary="Add the laugh", ops='[{"op": "add", "id": "m1"')
    fake = FakeProvider([bad, propose("Add the laugh", {"op": "add", "id": "m1"})])
    run(fake, "add the laugh")
    sent = fake.requests[1]["messages"][-1]["content"]
    assert "not valid JSON" in sent and "at position" in sent
    assert "non-empty list" not in sent


# -- round 3 ----------------------------------------------------------------------------------------


def test_a_short_length_is_sent_back_once_then_the_closest_is_offered() -> None:
    def add(end: float) -> Any:
        return propose("Add the laugh", {"op": "add", "id": "m1", "start": 10, "end": end})

    # target 240 s, the sequence is 24 s: 34 s is sent back (naming fit_to, #1370); the second
    # (28 s) is further off, so the first is offered instead, topped up
    fake = FakeProvider([add(20), add(14), add(30), add(15)])
    turn = run(fake, "make it 240 s")
    texts = [e["text"] for e in turn.view()["events"] if e["kind"] == "rejected"]
    assert texts == ["The proposal was 34 s, short of the 240 s asked; asked again."]
    final = turn.view()["events"][-1]
    assert final["kind"] == "proposal"
    assert final["length"] > 34.0 and final["auto"]  # topped up from the 34 s one
    assert len(fake.requests) == 2


def test_the_fallback_is_never_over_the_tolerance_and_a_false_summary_gets_the_changes() -> None:
    long_add = {"op": "add", "id": "m1", "start": 10, "end": 20}  # 34 s of 30 s: over the +15%? no
    fake = FakeProvider(
        [propose("Add the laugh", long_add)] * 3 + [call("find_moments", query="x")] * 8
    )
    # 34 s against 20 s is over +15%: no fallback to offer, the turn ends without a proposal
    turn = run(fake, "make it 20 s")
    assert "proposal" not in kinds(turn)
    # a proposal sent back with a false summary is offered with what its ops do after it
    lie = propose("Extended the jump", {"op": "add", "id": "m1"})  # short of 240 s too
    fake = FakeProvider([lie, *[call("find_moments", query="x")] * 8])
    turn = run(fake, "make it 240 s")
    offered = turn.view()["events"][-1]
    assert offered["kind"] == "proposal"
    # the fill's note, then what the proposal shown does, last (#1478)
    want = "Extended the jump Auto-filled towards ~4:00: lengthened 4 clips; now 74 s. "
    assert offered["summary"] == f"{want}(Changes: 1 added, 3 lengthened; 74 s in all.)"


def test_ops_followed_by_punctuation_are_taken_and_other_text_is_not() -> None:
    good = call("propose_edit", summary="Add the laugh", ops='[{"op": "add", "id": "m1"}].')
    assert kinds(run(FakeProvider([good]), "add the laugh")) == ["proposal"]
    junk = call("propose_edit", summary="Add the laugh", ops='[{"op": "add", "id": "m1"}] and more')
    fake = FakeProvider([junk, propose("Add the laugh", {"op": "add", "id": "m1"})])
    run(fake, "add the laugh")
    assert "text after the JSON list" in fake.requests[1]["messages"][-1]["content"]


def test_a_text_only_edit_turn_without_a_target_gets_one_nudge_toward_a_proposal() -> None:
    # #743: no length asked and no moment named, but an edit asked for
    said = Reply(
        "The jump and the crash would work well.", [], {"role": "assistant", "content": "x"}
    )
    ok = propose("Add the laugh", {"op": "add", "id": "m1"})
    fake = FakeProvider([said, ok])
    assert kinds(run(fake, "add something funny")) == ["proposal"]  # #1713: never the nudged text
    assert fake.requests[1]["messages"][-1]["content"] == session.NUDGE
    # once a turn: the answer given again is the reply
    fake = FakeProvider([said, said])
    turn = run(fake, "add something funny")
    assert kinds(turn) == ["reply"] and len(fake.requests) == 2
    assert turn.view()["events"][0]["text"] == said.text
    # a message that asks no edit gets no nudge (questions with an edit word: the table below)
    fake = FakeProvider([said])
    assert kinds(run(fake, "what is the best moment?")) == ["reply"] and len(fake.requests) == 1


# One row per branch of the edit-request check (``intent.edits``, ``intent.asks_advice``):
# each leading edit phrase and where it may stand, a request phrased as a question, and the help
# questions and statements with the same words that ask for no edit (#863, #864, #881 review).
# The route test of test_assistant_routes shows the nudge follows it.
@pytest.mark.parametrize(
    ("text", "nudged"),
    [
        ("get rid of the long pause", True),
        ("take out the menu part", True),
        ("use the laugh at 12:30", True),
        ("open with the jump", True),
        ("end with the win", True),
        ("let's start with the crash", True),
        ("ok, use the laugh then", True),
        ("can you drop the intro?", True),
        ("Can you use the laugh at 12:30?", True),
        ("how about we drop the intro?", True),
        ("could we add the laugh?", True),
        # advice and help questions, and statements, ask none
        ("should I drop the intro?", False),
        ("Can I use this for YouTube Shorts?", False),
        ("Can you use my GPU?", False),
        ("Let's start with the basics: what is a style?", False),
        ("Tell me how to use the timeline.", False),
        ("I don't know where to start with this.", False),
        ("We use OBS to record.", False),
    ],
)
def test_which_phrasings_ask_for_an_edit(text: str, nudged: bool) -> None:
    assert (
        session.Turn._asks_edit(SimpleNamespace(text=text, intent=intent.Intent.from_regex(text)))
        is nudged
    )


@pytest.mark.parametrize(
    ("msg", "nudged"),
    [
        ("could we add the laugh?", True),
        ("can we add something funny?", True),
        ("hey, can you add the laugh?", True),
        ("add the laugh, ok?", True),
        ("can you trim the intro?", True),
        ("what would you trim?", False),
        ("anything to fix?", False),
        ("should I cut the intro?", False),
    ],
)
def test_a_question_that_asks_for_an_edit_gets_the_nudge_one_that_asks_advice_not(
    msg: str, nudged: bool
) -> None:
    said = Reply(
        "The jump and the crash would work well.", [], {"role": "assistant", "content": "x"}
    )
    fake = FakeProvider([said, propose("Add the laugh", {"op": "add", "id": "m1"})])
    turn = run(fake, msg)
    assert kinds(turn) == (["proposal"] if nudged else ["reply"])
    assert (len(fake.requests) == 2) is nudged


def test_a_reply_that_announces_work_is_nudged_for_a_question_form_edit_request() -> None:
    # the question forms themselves: test_a_question_that_asks_for_an_edit_gets_the_nudge...
    msg = "make it 2 min?"
    said = Reply("Let me search for more funny moments.", [], {"role": "assistant", "content": "x"})
    fake = FakeProvider([said, propose("Add the laugh", {"op": "add", "id": "m1"})])
    run(fake, msg)  # "make it 2 min?": the 34 s proposal then goes back as short
    assert fake.requests[1]["messages"][-1]["content"] == session.NUDGE


# One row per branch of ``Turn._length_gap`` for a proposal exported at 34 s, over the claims
# of ``intent.claimed_seconds`` (``assistant_helpers.CLAIMS``).
@pytest.mark.parametrize(
    ("summary", "claimed", "flagged"), CLAIMS, ids=[summary for summary, *_ in CLAIMS]
)
def test_a_length_claim_in_a_summary_is_checked_against_the_exported_length(
    summary: str, claimed: float | None, flagged: bool
) -> None:
    gap = session.Turn._length_gap(summary, {"length": 34.0})
    assert (gap is not None) is flagged
    if flagged:
        assert "makes 34 s as exported" in gap and f"says the sequence is {claimed:.0f} s" in gap


LIE_TEXT = "Added the laugh; now about 3 minutes."


def test_a_claim_that_fits_the_change_or_a_clip_is_not_flagged() -> None:
    # read as the sequence's, but it is the change in length or one clip's length
    assert session.Turn._length_gap("Added the laugh; now 10 s.", {"length": 34.0}) is not None
    assert (
        session.Turn._length_gap("Added the laugh; now 10 s.", {"length": 34.0}, lambda: [10.0])
        is None
    )
    # through a turn: the laugh adds 10 s (24 s to 34 s), c3 is 4 s
    for summary in ("Added the laugh; now 10 s.", "Added the laugh; it now runs 4 s."):
        event = run(FakeProvider([propose(summary, {"op": "add", "id": "m1"})]), "add the laugh")
        assert event.view()["events"][-1]["summary"] == summary
    lie = propose("Added the laugh; now about 3 minutes.", {"op": "add", "id": "m1"})
    event = run(FakeProvider([lie]), "add the laugh").view()["events"][-1]
    assert event["summary"] == f"{LIE_TEXT} (Changes: 1 added; 34 s in all.)"


@pytest.mark.parametrize("text", ["add the laugh", "make it 34 s"])
def test_a_wrong_length_claim_is_flagged_with_or_without_a_target(text: str) -> None:
    # 34 s as proposed: within the 34 s target, so only the claim is wrong
    lie = propose("Added the laugh; now about 3 minutes.", {"op": "add", "id": "m1"})
    turn = run(FakeProvider([lie]), text)
    event = turn.view()["events"][-1]
    assert event["kind"] == "proposal" and event["length"] == 34.0
    assert event["summary"] == f"{LIE_TEXT} (Changes: 1 added; 34 s in all.)"
    true = propose("Added the laugh; now about 34 s long.", {"op": "add", "id": "m1"})
    event = run(FakeProvider([true]), text).view()["events"][-1]
    assert event["summary"] == "Added the laugh; now about 34 s long."


def test_a_wrong_length_claim_goes_back_with_a_short_proposal() -> None:
    lie = propose("Added the laugh; now about 1 minute.", {"op": "add", "id": "m1"})
    fake = FakeProvider([lie, propose("Add the laugh", {"op": "add", "id": "m1"})])
    run(fake, "make it 60 s")
    sent = fake.requests[1]["messages"][-1]["content"]
    assert "makes 34 s of the 60 s asked" in sent and "says the sequence is 60 s" in sent


def test_a_summary_that_names_the_asked_length_is_taken_as_it_is() -> None:
    summary = "Added the laugh. You asked for a total of 4 minutes, but only 34 s exist."
    fake = FakeProvider([propose(summary, {"op": "add", "id": "m1"})] * 4)
    turn = run(fake, "build about 4 minutes")
    rejected = [e["text"] for e in turn.view()["events"] if e["kind"] == "rejected"]
    assert rejected and not any("summary says" in text for text in rejected)
    assert turn.view()["events"][-1]["summary"].startswith(summary)


# the four shapes of #867, with an exported length of 34 s
ASKED_AFTER = [
    "Added the laugh; now 34 s. To get 60 s overall, you would need more footage.",
    "Added the laugh, now 34 s; reaching 60 s total needs more footage.",
    "Added the laugh; now 34 s, short of 60 s overall, which you asked for.",
    "Added the laugh; now 34 s, not 60 s total, which you wanted.",
]


def test_a_wrong_claim_is_still_flagged_when_no_length_named_fits() -> None:
    summary = "Added the laugh; now 90 s, after 24 s."
    assert intent.named_seconds(summary) == [90.0, 24.0]
    assert session.Turn._length_gap(summary, {"length": 34.0}) is not None
    assert session.Turn._length_gap(summary, {"length": 24.0}) is None  # 24 s is named


def test_a_turn_with_a_summary_that_names_the_asked_length_keeps_it() -> None:
    for summary in ASKED_AFTER:
        turn = run(FakeProvider([propose(summary, {"op": "add", "id": "m1"})]), "add the laugh")
        events = turn.view()["events"]
        assert not any("summary says" in e.get("text", "") for e in events)
        assert kinds(turn) == ["proposal"] and events[-1]["length"] == 34.0
        assert events[-1]["summary"] == summary


# -- round 4 ----------------------------------------------------------------------------------------


def evaluator(snap=None):
    """``evaluate`` of ``top_up`` over the real apply path of the ops."""

    def evaluate(op_list):
        out = ops.apply_ops(SEQ, op_list, CANDS, durations(), snap=snap)
        if out.error:
            return None
        total = sum(r["end"] - r["start"] for r in out.after)
        return {"ops": op_list, "after": out.after, "diff": out.diff, "length": total}

    return evaluate


def fill(target: float, searched=(), snap=None, extra_cands=()):
    start = {"ops": [], "after": [dict(r) for r in SEQ], "diff": [], "length": 24.0}
    return topup.top_up(
        start,
        target=target,
        low=target * 0.85,
        high=target * 1.15,
        evaluate=evaluator(snap),
        before=SEQ,
        candidates={c["id"]: c for c in [*CANDS, *extra_cands]},
        searched=list(searched),
        durations=durations(),
        phrase_end=lambda _s, t: t + 3 if t == 9.0 else t,  # only c3 ends in speech
    )


def test_topup_lengthens_the_clips_first_the_ones_cut_mid_speech_then_adds_searched_moments() -> (
    None
):
    got = fill(60, searched=[["c1"]])
    assert got is not None and got.lengthened[0] == "c3"  # ends in speech: first
    assert set(got.lengthened) == {"c3", "c2", "x9"} and got.added == ["c1"]
    ends = {r["id"]: r["end"] for r in got.checked["after"]}
    assert ends["c2"] <= 60.0 and ends["x9"] <= 80.0  # at most +10 s per edge
    assert got.reached and 51 <= got.checked["length"] <= 69  # within 15%, none over
    extra = got.checked["ops"]
    assert all(op["auto"] is True for op in extra) and len(extra) == 4  # labelled auto ops


def test_topup_snaps_a_lengthened_end_and_never_goes_past_the_cap_or_the_source() -> None:
    got = fill(40, snap=lambda _s, t: t + 3.0)
    assert got is not None
    ends = {r["id"]: r["end"] for r in got.checked["after"]}
    assert ends["c3"] == 19.0  # 9 + 10 asked, a snap 3 s on stays within the +10 s cap
    far = fill(500)
    assert far is not None and not far.reached  # +10 s per edge is all there is: say so
    assert {r["id"]: r["end"] for r in far.checked["after"]} == {"c2": 60.0, "c3": 19.0, "x9": 80.0}


def test_topup_does_not_overshoot_and_uses_only_this_turns_searches() -> None:
    assert fill(30, snap=lambda _s, t: t + 10.0).checked["length"] <= 34.5  # the cap holds
    assert fill(30).checked["length"] <= 34.5
    nothing = fill(200)  # lengthening alone; c1 was never searched for
    assert nothing is not None and nothing.added == []
    overlap = {"id": "c9", "source": A, "start": 41.0, "end": 49.0, "label": "same place"}
    got = fill(80, searched=[["c2", "c9", "c1"]], extra_cands=[overlap])
    assert got.added == ["c1"]  # c2 is in the sequence and c9 overlaps it


def test_topup_does_nothing_for_a_sequence_that_is_long_enough() -> None:
    assert fill(25) is None


def test_a_short_final_proposal_is_filled_in_the_proposal_the_user_reviews() -> None:
    add = propose("Add the laugh", {"op": "add", "id": "m1"})
    fake = FakeProvider([call("find_moments", query="crash laugh"), add, add, add, add])
    turn = run(fake, "make it 70 s")
    event = next(e for e in turn.view()["events"] if e["kind"] == "proposal")
    assert event["auto"]["reached"] and 59.5 <= event["length"] <= 80.5
    assert "Auto-filled to reach ~1:10" in event["summary"]
    auto_rows = [r for r in event["diff"] if r.get("auto")]
    assert auto_rows and all(op.get("auto") for op in event["ops"][1:])
    again = ops.apply_ops(SEQ, event["ops"], CANDS, durations())  # the normal apply path
    assert again.error is None and again.after == event["after"]
    assert (
        f"{len(event['auto']['lengthened']) + len(event['auto']['added'])} auto-filled"
        in (turn.record()["reply"])
    )


def test_without_searches_the_fill_lengthens_only_and_says_how_far_it_got() -> None:
    add = propose("Add the laugh", {"op": "add", "id": "m1"})
    turn = run(FakeProvider([add] * 4), "make it 240 s")
    event = turn.view()["events"][-1]
    assert event["auto"]["added"] == [] and event["auto"]["reached"] is False
    assert "Auto-filled towards ~4:00" in event["summary"]


# summary claims about order (T3)
def test_sorted_by_time_over_added_clips_is_not_a_move_claim() -> None:
    added = [{"changes": ["added"]}, {"changes": ["added"]}]
    assert ops.summary_gap("Added two clips, sorted by time", added) is None
    assert ops.summary_gap("Sorted by score", [{"changes": []}]) is not None
    assert ops.summary_gap("Sorted by score", [{"changes": ["moved"]}]) is None
    assert ops.summary_gap("Moved the crash first", added) is not None


# a position out of range appends (T4)
@pytest.mark.parametrize("at", [4, 9])
def test_an_add_at_a_position_out_of_range_is_appended(at: int) -> None:
    out = ops.apply_ops(SEQ, [{"op": "add", "id": "c1", "at": at}], CANDS, durations())
    assert out.error is None and out.after[-1]["id"] == "c1"
    empty = ops.apply_ops([], [{"op": "add", "id": "c1", "at": at}], CANDS, durations())
    assert empty.error is None and [r["id"] for r in empty.after] == ["c1"]


@pytest.mark.parametrize(
    ("op", "first"),
    [
        ({"op": "add", "id": "c1", "at": 0}, "c1"),
        ({"op": "add_range", "source": "/v/a.mp4", "start": 1.0, "end": 2.0, "at": 0}, "r"),
        ({"op": "move", "id": "x9", "to": 0}, "x9"),
        ({"op": "move", "id": "x9", "to": "0"}, "x9"),
    ],
)
def test_a_position_0_is_the_first_as_a_model_counting_from_0_means_it(
    op: dict[str, Any], first: str
) -> None:
    """An add at 0 was appended, though the model's summary said it went first."""
    out = ops.apply_ops(SEQ, [op], CANDS, durations())
    assert out.error is None, out.error
    assert out.after[0]["id"].startswith(first)


@pytest.mark.parametrize("at", [-1, 1.5, "two", "-1", "1.5", True])
def test_an_add_at_a_negative_or_odd_position_is_still_rejected(at: Any) -> None:
    out = ops.apply_ops(SEQ, [{"op": "add", "id": "c1", "at": at}], CANDS, durations())
    assert out.error and "at must be a position" in out.error


# -- round 5 ----------------------------------------------------------------------------------------


def test_a_proposal_that_removes_half_the_clips_unasked_is_rejected_and_never_a_base() -> None:
    drop = [{"op": "remove", "id": "m2"}, {"op": "remove", "id": "m3"}]  # 2 of 3 rows
    fake = FakeProvider([propose("Fresh start", *drop), propose("Fresh start", *drop)])
    turn = run(fake, "Create a new sequence of beauty shots")
    sent = fake.requests[1]["messages"][-1]["content"]
    assert "you removed 2 of 3 clips; the user didn't ask to remove any" in sent
    assert "proposal" not in kinds(turn)  # nothing to keep as a fallback or to fill up
    ok = run(FakeProvider([propose("Take them out", *drop)]), "remove the jump and the crash")
    assert kinds(ok) == ["proposal"]
    one = run(FakeProvider([propose("Drop one", {"op": "remove", "id": "m2"})]), "tidy up")
    assert kinds(one) == ["proposal"]  # under half


def test_a_negated_removal_does_not_loosen_the_half_guard() -> None:  # #1750
    drop = [{"op": "remove", "id": "m2"}, {"op": "remove", "id": "m3"}]
    fake = FakeProvider([propose("Drop", *drop)] * 2)
    turn = run(fake, "don't remove the intro")
    sent = fake.requests[1]["messages"][-1]["content"]
    assert "you removed 2 of 3 clips; the user didn't ask to remove any" in sent
    assert "proposal" not in kinds(turn)


def test_clips_the_reader_reads_as_kept_open_the_half_guard() -> None:  # #1855
    drop = [{"op": "remove", "id": "m2"}, {"op": "remove", "id": "m3"}]
    reader = _Direction(subject_is="event", clips="kept", edit=True)
    fake = FakeProvider([propose("Only the kills", *drop)] * 2)
    turn = session.Turn(fake, project(), "keep only the kills", reader=reader)
    turn.start()
    assert turn.done.wait(10)
    assert turn.intent.keeps and not turn.intent.remove
    assert kinds(turn) == ["proposal"]
    # with no reading the guard holds, as before
    alone = run(FakeProvider([propose("Only the kills", *drop)] * 2), "keep only the kills")
    assert "proposal" not in kinds(alone)


def test_a_range_cut_does_not_let_other_removes_past_the_half_guard() -> None:
    seq = [*SEQ, {"id": "c1", "source": A, "start": 10.0, "end": 20.0, "label": "big laugh"}]
    cut = {"op": "cut_range", "edit_from": 0, "edit_to": 2}
    drop = [{"op": "remove", "id": f"m{i}"} for i in (1, 2, 3)]  # 3 of 4 rows, unasked
    fake = FakeProvider([propose("Trim and tidy", cut, *drop)] * 2)
    turn = run(fake, "cut the first two seconds", proj=project(seq))
    sent = fake.requests[1]["messages"][-1]["content"]
    assert "you removed 3 of 4 clips; the user didn't ask to remove any" in sent
    assert "proposal" not in kinds(turn)
    alone = run(FakeProvider([propose("Cut", {**cut, "edit_to": 22})]), "cut the start")
    assert kinds(alone) == ["proposal"]  # the 2 clips the range takes are asked for


def test_adds_take_one_hit_from_each_search_in_turn() -> None:
    cands = [
        {"id": f"n{i}", "source": A, "start": 82.0 + 2 * i, "end": 83.5 + 2 * i, "label": "x"}
        for i in range(1, 7)
    ]
    start = {"ops": [], "after": [dict(r) for r in SEQ], "diff": [], "length": 24.0}

    def evaluate(op_list):
        out = ops.apply_ops(SEQ, op_list, [*CANDS, *cands], durations())
        total = sum(r["end"] - r["start"] for r in out.after) if not out.error else 0
        return (
            None if out.error else {"ops": op_list, "after": out.after, "diff": [], "length": total}
        )

    got = topup.top_up(
        start,
        target=60,
        low=51.0,
        high=69.0,
        evaluate=evaluate,
        before=SEQ,
        candidates={c["id"]: c for c in [*CANDS, *cands]},
        searched=[["n1", "n2", "n3"], ["n4", "n5"], ["n1", "n6"]],  # beauty, skiing, dialogue
        durations=durations(),
    )
    assert got is not None and got.added == ["n1", "n4"]  # the first of each search in turn
    assert list(topup._round_robin([["a", "b", "c"], ["d"], ["a", "e"]])) == [
        "a",
        "d",
        "b",
        "e",
        "c",
    ]


def test_the_gap_is_split_between_lengthening_and_adding() -> None:
    got = fill(60, searched=[["c1"]], extra_cands=[])
    assert got is not None
    order = [("trim" if op["op"] == "trim" else "add", op["id"]) for op in got.checked["ops"]]
    assert order[0] == ("trim", "c3")  # the clip cut mid-speech, 4 s long: first
    assert order[1] == ("add", "c1")  # then a moment before the next lengthening
    assert order[2][0] == "trim"
    assert got.reached and got.checked["length"] <= 69
    # not every clip got +10 s before the add: the target was reached with one clip untouched
    near = fill(50, searched=[["c1"]])
    assert near is not None and len(near.lengthened) < 3 and near.added == ["c1"]


# -- round 6 ----------------------------------------------------------------------------------------


def kinded(i: str, kind: str, score: int, start: float) -> dict[str, Any]:
    return {
        "id": i,
        "source": A,
        "start": start,
        "end": start + 4,
        "score": score,
        "label": i,
        "kind": kind,
    }


KINDS = [
    kinded("c2", "view", 70, 40.0),
    kinded("c3", "speed", 60, 5.0),
    kinded("v1", "view", 90, 80.0),
    kinded("v2", "view", 50, 86.0),
    kinded("s1", "speed", 70, 92.0),
    kinded("l1", "laugh", 99, 20.0),  # a kind the sequence does not have
]
KSEQ = [
    {"id": "c2", "source": A, "start": 40.0, "end": 44.0, "label": "c2"},
    {"id": "c3", "source": B, "start": 5.0, "end": 9.0, "label": "c3"},
]


def test_kind_groups_are_the_best_unused_moments_of_each_kind_in_the_sequence() -> None:
    cands = {c["id"]: c for c in KINDS}
    groups = topup.kind_groups(KSEQ, cands, lambda c: c["kind"])
    assert groups == [["v1", "v2"], ["s1"]]  # view, speed; laugh is not in the sequence
    assert topup.kind_groups([], cands, lambda c: c["kind"]) == [
        ["l1", "v1", "c2", "s1", "c3", "v2"]
    ]
    assert topup.kind_groups(KSEQ, {}, lambda c: c.get("kind", "")) == []


def test_without_searches_the_fill_adds_best_scoring_moments_by_the_kinds_present() -> None:
    p = session.Project(list(KINDS), list(KSEQ), durations(), "", "key0")
    short = propose("Lengthen the jump", {"op": "trim", "id": "m1", "end_delta": 1})
    turn = run(FakeProvider([short] * 4), "make it 40 s", proj=p)
    event = next(e for e in turn.view()["events"] if e["kind"] == "proposal")
    assert event["auto"]["added"][:2] == ["v1", "s1"]  # one of each kind in turn, best first
    assert "l1" not in event["auto"]["added"] and event["auto"]["reached"]
    assert 34 <= event["length"] <= 46


# a moment the ranking dropped for an ad or sponsor read (#1862), the best score of its kind
AD_DROPPED = {**kinded("v0", "view", 99, 100.0), "ad_status": "dropped"}


def test_kind_groups_leave_out_a_moment_dropped_for_an_ad() -> None:
    cands = {c["id"]: c for c in [*KINDS, AD_DROPPED]}
    assert topup.kind_groups(KSEQ, cands, lambda c: c["kind"]) == [["v1", "v2"], ["s1"]]


def test_the_chat_fill_never_adds_a_moment_dropped_for_an_ad() -> None:
    p = session.Project([*KINDS, AD_DROPPED], list(KSEQ), durations(), "", "key0")
    short = propose("Lengthen the jump", {"op": "trim", "id": "m1", "end_delta": 1})
    turn = run(FakeProvider([short] * 4), "make it 40 s", proj=p)
    event = next(e for e in turn.view()["events"] if e["kind"] == "proposal")
    assert event["auto"]["added"][:2] == ["v1", "s1"] and "v0" not in event["auto"]["added"]


def test_topup_never_adds_a_searched_moment_dropped_for_an_ad() -> None:
    gone = {**CANDS[0], "id": "d1", "score": 99, "ad_status": "dropped"}  # c1's span
    cands = [*CANDS, gone]

    def evaluate(op_list):
        out = ops.apply_ops(SEQ, op_list, cands, durations())
        if out.error:
            return None
        total = sum(r["end"] - r["start"] for r in out.after)
        return {"ops": op_list, "after": out.after, "diff": out.diff, "length": total}

    start = {"ops": [], "after": [dict(r) for r in SEQ], "diff": [], "length": 24.0}
    got = topup.top_up(
        start,
        target=60,
        low=51,
        high=69,
        evaluate=evaluate,
        before=SEQ,
        candidates={c["id"]: c for c in cands},
        searched=[["d1", "c1"]],
        durations=durations(),
    )
    assert got is not None and got.added == ["c1"]


def test_with_searches_the_fill_still_goes_by_the_searches() -> None:
    laugh = [*KINDS[:-1], {**KINDS[-1], "label": "laugh"}]
    p = session.Project(laugh, list(KSEQ), durations(), "", "key0")
    short = propose("Lengthen the jump", {"op": "trim", "id": "m1", "end_delta": 1})
    turn = run(
        FakeProvider([call("find_moments", query="laugh"), *[short] * 4]), "make it 40 s", proj=p
    )
    event = next(e for e in turn.view()["events"] if e["kind"] == "proposal")
    assert "l1" in event["auto"]["added"] and "v1" not in event["auto"]["added"]


def text_reply(text: str) -> Reply:
    return Reply(text, [], {"role": "assistant", "content": text})


def test_a_turn_that_ends_in_text_gets_a_labelled_fill_to_review() -> None:
    p = session.Project(list(KINDS), list(KSEQ), durations(), "", "key0")
    said = text_reply("I would add a few more views.")
    turn = run(FakeProvider([said, said]), "make it 40 s", proj=p)  # again after the nudge
    assert kinds(turn) == ["proposal"]  # code's card: not the text above it (#1713)
    event = turn.view()["events"][0]
    assert "(the assistant didn't propose an edit)" in event["summary"]
    assert event["summary"].startswith("Auto-filled to reach ~0:40")
    assert event["ops"] and all(op["auto"] is True for op in event["ops"])
    assert all(row.get("auto") for row in event["diff"] if row["changes"])
    again = ops.apply_ops(KSEQ, event["ops"], KINDS, durations())  # the normal apply path
    assert again.error is None and again.after == event["after"]
    assert turn.status == "done"


def test_the_rounds_running_out_gets_the_fill_too() -> None:
    p = session.Project(list(KINDS), list(KSEQ), durations(), "", "key0")
    lookups = [call("find_moments", query="v1")] * session.MAX_ROUNDS
    turn = run(FakeProvider(lookups), "make it 40 s", proj=p)
    assert turn.status == "done" and kinds(turn)[-1] == "proposal"
    assert "didn't propose an edit" in turn.view()["events"][-1]["summary"]


def test_no_fill_for_a_question_a_long_enough_sequence_or_no_target() -> None:
    p = session.Project(list(KINDS), list(KSEQ), durations(), "", "key0")
    said = text_reply("It is 8 s now.")
    assert kinds(run(FakeProvider([said]), "can it be 40 s long?", proj=p)) == ["reply"]
    # a length asked for gets the nudge: the model gives its answer again
    assert kinds(run(FakeProvider([said, said]), "make it 8 s", proj=p)) == ["reply"]
    assert kinds(run(FakeProvider([said]), "what is in it?", proj=p)) == ["reply"]


@pytest.mark.parametrize(
    ("msg", "request_"),
    [
        ("could we make it 40 s?", True),
        ("could we add the laugh to make it 40 s?", True),
        ("make it 40 s, ok?", True),
        ("make it 40 s", True),
        ("should I make it 40 s?", False),
        ("what would you add to make it 40 s?", False),
        ("can it be 40 s long?", False),
    ],
)
def test_the_nudge_and_the_fill_offer_read_a_question_the_same_way(
    msg: str, request_: bool
) -> None:
    # #866: one rule for both; a request gets the nudge and then the fill, advice gets neither
    assert intent.asks_advice(msg) is not request_
    p = session.Project(list(KINDS), list(KSEQ), durations(), "", "key0")
    said = text_reply("It is 8 s now.")
    fake = FakeProvider([said, said])
    turn = run(fake, msg, proj=p)
    assert turn._asks_edit() is request_
    assert (len(fake.requests) == 2) is request_  # the nudge
    assert kinds(turn) == (["proposal"] if request_ else ["reply"])  # the fill, no text (#1713)


# -- a start over the model answers with a question (#1368) -----------------------------------


def start_over_project(target_total: float | None = 12.0, segments=KSEQ) -> session.Project:
    return session.Project(
        list(KINDS), list(segments), durations(), "", "key0", target_total=target_total
    )


def test_a_start_over_answered_with_a_question_gets_the_codes_clear_and_a_rebuild() -> None:
    asked = text_reply("What would you like to do?")
    turn = run(FakeProvider([asked, asked]), "start over", proj=start_over_project())
    assert kinds(turn) == ["proposal"]  # code's card: not the question above it (#1713)
    event = turn.view()["events"][0]
    assert event["summary"] == (
        "Remove all 2 clips to start over (the assistant didn't propose an edit)."
    )
    assert event["after"] == [] and event["length"] == 0
    assert all(op["op"] == "remove" for op in event["ops"])
    assert ops.apply_ops(KSEQ, event["ops"], KINDS, durations()).after == []
    [rebuild] = event["suggestions"]
    assert rebuild["summary"] == "Rebuild from the best moments (~0:12)"
    # the best that fit 12 s (l1 99, v1 90, c2 70), in the order of the footage
    assert [r["id"] for r in rebuild["after"]] == ["l1", "c2", "v1"]
    again = ops.apply_ops(KSEQ, rebuild["ops"], KINDS, durations())  # the normal apply path
    assert again.error is None and again.after == rebuild["after"]
    assert turn.status == "done"


def test_the_rounds_running_out_on_a_start_over_get_the_clear_too() -> None:
    lookups = [call("find_moments", query="v1")] * session.MAX_ROUNDS
    turn = run(FakeProvider(lookups), "start over", proj=start_over_project())
    assert turn.status == "done" and kinds(turn)[-1] == "proposal"
    assert turn.view()["events"][-1]["after"] == []


def test_a_length_in_the_message_is_the_length_the_rebuild_aims_for() -> None:
    asked = text_reply("What would you like to do?")
    p = start_over_project(target_total=8.0)  # alone: only the best moment (l1) fits
    turn = run(FakeProvider([asked, asked]), "start over and make it 12 s", proj=p)
    assert kinds(turn) == ["proposal"]  # the clear, not the fill of the clips there
    event = turn.view()["events"][0]
    assert event["after"] == []
    [rebuild] = event["suggestions"]
    assert rebuild["summary"] == "Rebuild from the best moments (~0:12)"
    assert [r["id"] for r in rebuild["after"]] == ["l1", "c2", "v1"]
    turn = run(FakeProvider([asked, asked]), "start over", proj=p)
    [rebuild] = turn.view()["events"][0]["suggestions"]
    assert [r["id"] for r in rebuild["after"]] == ["l1"]


def test_a_start_over_without_a_known_length_gets_no_rebuild() -> None:
    asked = text_reply("What would you like to do?")
    turn = run(FakeProvider([asked, asked]), "start over", proj=start_over_project(None))
    assert kinds(turn) == ["proposal"]
    event = turn.view()["events"][0]
    assert event["after"] == [] and event["suggestions"] == []


def test_the_models_own_start_over_proposal_is_shown_and_code_offers_none() -> None:
    wipe = [{"op": "remove", "id": i} for i in ("m2", "m3", "m4")]
    turn = run(FakeProvider([propose("Remove them all", *wipe)]), "start over")
    assert kinds(turn) == ["proposal"]
    event = turn.view()["events"][0]
    assert event["summary"] == "Remove them all" and event["suggestions"] == []


def test_no_clear_for_an_empty_sequence_or_an_advice_question() -> None:
    asked = text_reply("What would you like to do?")
    empty = start_over_project(segments=[])
    assert kinds(run(FakeProvider([asked, asked]), "start over", proj=empty)) == ["reply"]
    said = text_reply("Starting over helps when the order no longer works.")
    p = start_over_project()
    assert kinds(run(FakeProvider([said, said]), "should I start over?", proj=p)) == ["reply"]


@pytest.mark.parametrize(
    "text",
    [
        "don't start over, which clip is the best one",
        "I do not want to start over. Is clip 2 too long",
        "please do not remove all clips",
    ],
)
def test_a_clear_said_not_to_be_wanted_keeps_the_models_text(text: str) -> None:
    said = text_reply("The laugh is the best one.")
    turn = run(FakeProvider([said, said]), text, proj=start_over_project())
    assert kinds(turn) == ["reply"]


def test_a_start_over_with_only_some_moments_gets_the_clear_but_no_rebuild() -> None:
    asked = text_reply("Which dialogue bits do you mean?")
    msg = "start over with only the dialogue bits"
    turn = run(FakeProvider([asked, asked]), msg, proj=start_over_project())
    assert kinds(turn) == ["proposal"]
    event = turn.view()["events"][0]
    assert event["after"] == [] and event["suggestions"] == []  # the best moments: not asked


# -- review fixes (PR #737) ---------------------------------------------------------------------------


def test_a_phrase_end_far_away_leaves_the_end_and_a_trim_never_passes_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chain = words(*[(10 + i * 0.5, 10.4 + i * 0.5) for i in range(240)])  # 120 s of speech
    monkeypatch.setattr(edges.sources, "source_words", lambda _src, _lang=None: chain)
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    assert planner.phrase_end(A, 20.0) == 20.0  # the phrase ends over max_extend later
    seq = [{"id": "c1", "source": A, "start": 10.0, "end": 20.0, "label": "x"}]
    out = ops.apply_ops(
        seq,
        [{"op": "trim", "id": "c1", "end_delta": 2}],
        CANDS,
        durations(),
        snap=planner.phrase_end,
    )
    assert out.error is None and out.after[0]["end"] == 22.0
    far = lambda _s, t: t + 50  # noqa: E731
    out = ops.apply_ops(
        seq, [{"op": "trim", "id": "c1", "end_delta": 2}], CANDS, durations(), snap=far
    )
    assert out.after[0]["end"] == 30.0  # first end 20 + MAX_GROW_S


def test_a_length_below_the_sequence_may_remove_half_the_clips() -> None:
    drop = [{"op": "remove", "id": "m3"}, {"op": "remove", "id": "m4"}]  # leaves the 10 s jump
    fake = FakeProvider([propose("Take them out", *drop)])
    turn = run(fake, "cut it to 10 s")
    assert kinds(turn) == ["proposal"]
    # no length asked: the guard stays
    fake = FakeProvider([propose("Take them out", *drop)] * 2)
    assert "proposal" not in kinds(run(fake, "make the montage better"))
    wipe = [{"op": "remove", "id": i} for i in ("m2", "m3", "m4")]
    fake = FakeProvider([propose("Take them out", *wipe)] * 2)
    assert "proposal" not in kinds(run(fake, "cut it to 5 s"))  # every clip: still refused


def test_a_proposal_far_over_the_length_is_shown_with_a_fit_button_after_the_send_backs() -> None:
    """#1370: the over-length rejection counts toward MAX_LENGTH_BACKS and names fit_to; then
    the proposal is shown with a code-built "Fit to 20 s" suggestion."""
    big = propose("Add the laugh", {"op": "add", "id": "m1", "start": 0, "end": 30})  # 54 s
    fake = FakeProvider([big] * 6)
    turn = run(fake, "make it 20 s")
    assert kinds(turn) == ["rejected"] * proposing.MAX_LENGTH_BACKS + ["proposal"]
    for request in fake.requests[1 : proposing.MAX_LENGTH_BACKS + 1]:
        assert '{"op": "fit_to", "seconds": 20} instead' in request["messages"][-1]["content"]
    shown = turn.view()["events"][-1]
    assert shown["length"] == 54.0
    [fit] = shown["suggestions"]
    # its add is kept, then fit_to (#1370 F4), with the turn's bound (#1781)
    assert fit["ops"] == [
        {"op": "add", "id": "c1", "start": 0, "end": 30},
        {"op": "fit_to", "seconds": 20.0, "bound": "about"},
    ]
    assert fit["summary"].startswith("Fit to 20 s. Fit the edit to 20 s: ")
    assert 19.0 <= fit["length"] <= 20.0


def test_the_fit_button_keeps_the_adds_and_drops_the_hand_trims_and_removes() -> None:
    """#1370 F4: a proposal that adds a moment and removes a clip by hand, still over the length
    after the send-backs: the button adds it too, then fits; the remove is left to fit_to."""
    big = propose(
        "Add the laugh",
        {"op": "add", "id": "m1", "start": 0, "end": 30},
        {"op": "remove", "id": "m3"},
    )
    turn = run(FakeProvider([big] * 6), "make it 20 s")
    shown = turn.view()["events"][-1]
    assert shown["kind"] == "proposal" and shown["length"] > 20.0
    [fit] = shown["suggestions"]
    assert fit["ops"] == [
        {"op": "add", "id": "c1", "start": 0, "end": 30},
        {"op": "fit_to", "seconds": 20.0, "bound": "about"},
    ]
    assert 19.0 <= fit["length"] <= 20.0


def test_a_proposal_within_an_at_most_limit_already_met_is_not_sent_back() -> None:
    """The 24 s edit is within "under 30 s": a proposal that removes a clip is shown as it is."""
    turn = run(
        FakeProvider([propose("Drop it", {"op": "remove", "id": "m3"})]), "keep it under 30 s"
    )
    assert kinds(turn) == ["proposal"]


def test_a_trim_after_an_add_in_the_same_proposal_keeps_the_cap() -> None:
    both = [
        {"op": "add", "id": "c1"},
        {"op": "trim", "id": "c1", "end_delta": 25},
    ]
    out = ops.apply_ops(SEQ, both, CANDS, durations())
    assert out.error is not None and "at most +10 s per edge" in out.error


def test_a_failed_plan_is_not_cached_and_one_bad_source_keeps_only_its_rows_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, planning
) -> None:
    def probe(path: Path) -> Path:
        if path.name == Path(B).name:
            raise OSError("unreadable")
        return path

    monkeypatch.setattr(edges, "probe", probe)
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    got = planner.plan(SEQ)
    assert got["c2"] == (39.5, 51.5) and got["x9"] == (59.5, 71.5)  # planned
    assert got["c3"] == (5.0, 9.0)  # the unreadable source: raw
    assert [m["id"] for m in planning["calls"][0]["moments"]] == ["c2", "x9"]
    planner.plan(SEQ)
    assert len(planning["calls"]) == 2  # not cached
    monkeypatch.setattr(edges, "probe", lambda p: p)
    assert planner.plan(SEQ)["c3"] == (4.5, 10.5)  # the source is back
    planner.plan(SEQ)
    assert len(planning["calls"]) == 3  # a whole plan is


def test_a_plan_after_a_failed_probe_probes_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, planning, caplog
) -> None:
    """#1391 R5: a failed probe is only recorded (unreadable(), one WARNING per version);
    the next plan, right after, probes again and plans the source once the probe works."""
    probes: list[str] = []
    works = [False]

    def probe(path: Path) -> Path:
        probes.append(path.name)
        if path.name == Path(B).name and not works[0]:
            raise OSError("unreadable")
        return path

    monkeypatch.setattr(edges, "probe", probe)
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    assert planner.plan(SEQ)["c3"] == (5.0, 9.0) and planner.unreadable(B)
    assert planner.plan(SEQ)["c3"] == (5.0, 9.0)
    assert probes.count(Path(B).name) == 2  # probed again, not skipped
    warned = [r for r in caplog.records if "could not read" in r.getMessage()]
    assert len(warned) == 1  # logged once while the file is unchanged
    works[0] = True
    assert planner.plan(SEQ)["c3"] == (4.5, 10.5) and not planner.unreadable(B)
    assert probes.count(Path(B).name) == 3


def test_a_source_that_changed_is_planned_again(tmp_path: Path, planning) -> None:
    src = tmp_path / Path(A).name
    src.write_bytes(b"x")
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    planner.plan(SEQ)
    src.write_bytes(b"xy")
    planner.plan(SEQ)
    assert len(planning["calls"]) == 2


# #1390: a kept plan misses when any file the plan reads changes, highlights.json and
# events.json untouched; the changes rewrite a file of source A with another size


def _cached(tmp_path: Path, name: str) -> Path:
    path = cache.source_dir(tmp_path / Path(A).name) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _transcript(tmp_path: Path, n: int) -> None:
    _cached(tmp_path, "transcript-small.json").write_text("[]" + " " * n)


def _audio(tmp_path: Path, n: int) -> None:
    with wave.open(str(_cached(tmp_path, "audio16k.wav")), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sources.SR)
        w.writeframes(b"\0\0" * sources.SR * (n + 1))


def _read_errors(tmp_path: Path, n: int) -> None:
    _cached(tmp_path, sources.READ_ERRORS_FILE).write_text("{}" + " " * n)


def _voice(tmp_path: Path, n: int) -> None:
    path = VO.cache_path(tmp_path / Path(A).name, VO.VoiceParams())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"v" * (n + 1))


def _speed(tmp_path: Path, n: int) -> None:
    _cached(tmp_path, f"telemetry-{telemetry.TelemetryParams().key()}.npz").write_bytes(
        b"s" * (n + 1)
    )


PLAN_INPUTS: dict[str, Callable[[Path, int], None]] = {
    "transcript": _transcript,
    "audio": _audio,
    "read errors": _read_errors,
    "voice grid": _voice,
    "telemetry": _speed,
}
ROW_SETS = {"sequence": SEQ, "one row": SEQ[:1]}  # kept in _plans, and in _alone


@pytest.fixture
def written(tmp_path: Path) -> Path:
    """Sources A and B as files, A with every cached file a plan reads."""
    for src in (A, B):
        (tmp_path / Path(src).name).write_bytes(b"x")
    for write in PLAN_INPUTS.values():
        write(tmp_path, 0)
    return tmp_path


@pytest.mark.parametrize("rows", ROW_SETS.values(), ids=ROW_SETS.keys())
@pytest.mark.parametrize("change", PLAN_INPUTS.values(), ids=PLAN_INPUTS.keys())
def test_a_kept_plan_misses_when_a_file_it_reads_changes(
    written: Path, planning, rows: list[dict[str, Any]], change: Callable[[Path, int], None]
) -> None:
    planner = edges.EdgePlanner(written, lambda s: written / Path(s).name)
    planner.plan(rows)
    planner.plan(rows)
    assert len(planning["calls"]) == 1  # nothing changed: kept
    change(written, 1)
    planner.plan(rows)
    assert len(planning["calls"]) == 2
    planner.plan(rows)
    assert len(planning["calls"]) == 2  # kept again


@pytest.mark.parametrize("rows", ROW_SETS.values(), ids=ROW_SETS.keys())
def test_a_kept_plan_misses_when_the_event_types_change(
    written: Path, planning, monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, Any]]
) -> None:
    """A HUD preset edit changes the event types the events are grouped by (their payoff and
    tail), not events.json."""
    ev = {"source": A, "kind": "audio", "label": "Laughter", "start": 51.0, "end": 52.0}
    cache.save_json(written / "events.json", {"events": [ev]})
    payoff = SimpleNamespace(matches=lambda _e: True, payoff=True, tail_s=4.0)
    types: list[dict[str, Any]] = [{}]
    monkeypatch.setattr(edges.eventtypes, "resolve", lambda _p, _d: types[0])
    planner = edges.EdgePlanner(written, lambda s: written / Path(s).name)
    planner.plan(rows)
    planner.plan(rows)
    assert len(planning["calls"]) == 1
    types[0] = {A: (payoff,)}  # the preset now makes the laugh a payoff with a 4 s tail
    planner.plan(rows)
    assert len(planning["calls"]) == 2
    assert planning["calls"][-1]["events"][str(Path(A))][0]["_tail_s"] == 4.0
    planner.plan(rows)
    assert len(planning["calls"]) == 2


@pytest.mark.parametrize("rows", ROW_SETS.values(), ids=ROW_SETS.keys())
def test_a_kept_plan_misses_when_the_recorded_user_style_changes(
    written: Path, planning, rows: list[dict[str, Any]]
) -> None:
    """The smart-tail and speech settings come from the style; a user style's are in its
    file, which can change (or go) without highlights.json changing."""
    style = paths.styles_dir() / "mine.json"
    style.parent.mkdir(parents=True, exist_ok=True)
    mine = {"schema": 1, "name": "mine", "base": "gaming", "source": "hand", "weights": {}}
    style.write_text(json.dumps(mine))
    cache.save_json(written / "highlights.json", {"style": "mine"})
    planner = edges.EdgePlanner(written, lambda s: written / Path(s).name)
    planner.plan(rows)
    planner.plan(rows)
    assert len(planning["calls"]) == 1
    style.write_text(json.dumps({**mine, "base": "commentary"}))
    planner.plan(rows)
    assert len(planning["calls"]) == 2
    style.unlink()
    planner.plan(rows)
    assert len(planning["calls"]) == 3


def test_the_edge_plan_of_a_deleted_user_style_reads_its_recorded_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A style missing from the library: the plan uses the base highlights.json records; an
    older file with none falls back to auto's style for unclear footage (action), and a file
    without a style uses its style_base or detection (#1002)."""
    seen: list[str] = []

    def stop(*_a, **_kw):
        raise RuntimeError("stop")

    tails = edges.TailSettings.from_style

    def from_style(style, **kw):
        seen.append(style.name)
        return tails(style, **kw)

    monkeypatch.setattr(edges.TailSettings, "from_style", staticmethod(from_style))
    monkeypatch.setattr(edges, "probe", lambda _p: object())
    monkeypatch.setattr(edges, "plan_edges", stop)
    row = {"id": "x", "source": "a.mp4", "start": 1.0, "end": 3.0}
    files = (
        {"style": "gone", "style_base": "commentary"},
        {"style": "gone"},
        {},
        {"style_base": "sport"},
        {"detection": {"style": "funny"}},
    )
    for data in files:
        (tmp_path / "highlights.json").write_text(json.dumps(data), encoding="utf-8")
        plan = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
        with pytest.raises(RuntimeError, match="stop"):
            plan._plan([row], True, True, edges.ExportOptions(), plan._highlights(), None)
    assert seen == ["commentary", "action", "action", "sport", "funny"]


def test_a_file_rewritten_while_a_plan_reads_it_is_planned_again(
    tmp_path: Path, planning, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1 (#1390): the stamp is read before the files, so a highlights.json rewritten during a
    plan leaves that plan under the old stamp and the next ask plans again."""
    hl = tmp_path / "highlights.json"
    old = hl.stat().st_mtime_ns
    events = edges.EdgePlanner._events
    state = {"rewrite": True}

    def rewriting(self: Any) -> Any:
        out = events(self)
        if state["rewrite"]:
            state["rewrite"] = False
            cache.save_json(hl, {"style": "funny", "settings": {"language": "de"}})
            os.utime(hl, ns=(old + 5_000_000_000, old + 5_000_000_000))
        return out

    monkeypatch.setattr(edges.EdgePlanner, "_events", rewriting)
    planner = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    planner.plan(SEQ)  # read "en" (highlights parsed before the rewrite)
    assert planning["calls"][-1]["language"] == "en"
    got = planner.plan(SEQ)
    assert len(planning["calls"]) == 2 and planning["calls"][-1]["language"] == "de"
    fresh = edges.EdgePlanner(tmp_path, lambda s: tmp_path / Path(s).name)
    assert got == fresh.plan(SEQ)


# -- a length's bound (#1478) -----------------------------------------------------------------

BOUNDED = [
    # under 2 minutes: anything over goes back, nothing under it is short
    ("keep it under 2 minutes", 90.0, False, False),
    ("keep it under 2 minutes", 120.0, False, False),
    ("keep it under 2 minutes", 170.0, False, True),
    ("keep it under 2 minutes", 121.0, False, True),  # no slack over an upper bound
    # at least 2 minutes: short under it, over past 15% more (#1782)
    ("at least 2 minutes please", 90.0, True, False),
    ("at least 2 minutes please", 120.0, False, False),
    ("at least 2 minutes please", 138.0, False, False),
    ("at least 2 minutes please", 139.0, False, True),
    ("at least 2 minutes please", 170.0, False, True),
    # about 2 minutes: within 15% either way
    ("make it about 2 minutes", 90.0, True, False),
    ("make it about 2 minutes", 120.0, False, False),
    ("make it about 2 minutes", 170.0, False, True),
]


@pytest.mark.parametrize(("text", "have", "short", "over"), BOUNDED)
def test_a_proposal_is_measured_against_the_bound_asked(
    text: str, have: float, short: bool, over: bool
) -> None:
    turn = session.Turn(FakeProvider([]), project(), text)
    assert turn.intent.target_seconds == 120.0
    assert (turn._short(have), turn._over(have)) == (short, over)


def test_under_a_length_takes_nothing_off_a_shorter_sequence_and_is_not_filled() -> None:
    turn = session.Turn(FakeProvider([]), project(), "keep it under 2 minutes")
    assert turn._asks_less(90.0) is False and turn._asks_less(150.0) is True
    main = {"ops": [], "after": [dict(r) for r in SEQ], "diff": [], "length": 24.0}
    assert turn._filled("Kept it short.", main) == ("Kept it short.", main)  # no top-up
    at_least = session.Turn(FakeProvider([]), project(), "at least 2 minutes please")
    assert at_least._asks_less(500.0) is False  # a lower bound never asks for less


def test_an_over_proposal_is_sent_back_with_a_plain_page_line() -> None:
    long_add = {"op": "add", "id": "m1", "start": 10, "end": 20}  # 34 s
    fake = FakeProvider([propose("Add the laugh", long_add)] * 2)
    turn = run(fake, "keep it under 30 s")
    page = "The proposal was 34 s, over the 30 s asked; asked again."
    first = turn.view()["events"][0]
    assert (first["kind"], first["text"]) == ("rejected", page)
    assert '{"op": "fit_to", "seconds": 30}' in fake.requests[1]["messages"][-1]["content"]


def test_at_least_a_length_is_filled_to_a_little_over_it() -> None:
    add = propose("Add the laugh", {"op": "add", "id": "m1"})
    fake = FakeProvider([call("find_moments", query="crash laugh"), add, add, add, add])
    event = next(
        e for e in run(fake, "make it at least 60 s").view()["events"] if e["kind"] == "proposal"
    )
    assert event["auto"]["target"] == 60.0 and event["length"] >= 60.0


def test_at_least_a_length_shows_the_one_short_of_it_before_a_retry_far_over_it() -> None:
    # 90 s now; c1 makes 100 s (short of at least 120 s, sent back), c2 makes 160 s: over the
    # window (120-138 s, #1782), so the 100 s one is shown instead, filled into the window
    cands = [
        {"id": "c1", "source": A, "start": 100.0, "end": 110.0, "score": 90, "label": "laugh"},
        {"id": "c2", "source": A, "start": 200.0, "end": 270.0, "score": 80, "label": "run"},
    ]
    seq = [{"id": "x1", "source": A, "start": 0.0, "end": 90.0, "label": "start"}]
    p = session.Project(cands, seq, ops.Durations({A: 300.0}, lambda _p: None), "", "key0")
    fake = FakeProvider(
        [
            propose("Add the laugh", {"op": "add", "id": "m1"}),
            propose("Add the run", {"op": "add", "id": "m2"}),
        ]
    )
    turn = run(fake, "make it at least 2 minutes", proj=p)
    assert kinds(turn) == ["rejected", "proposal"]
    shown = turn.view()["events"][-1]
    assert shown["summary"].startswith("Add the laugh") and 120.0 <= shown["length"] <= 138.0
    assert "c2" not in shown["auto"]["added"]  # the 70 s run would go past the window


# -- Auto-fill stays inside the length window (#1782) ----------------------------------------------


def test_the_length_window_of_each_bound() -> None:
    assert window.length_window(None, intent.ABOUT) == (None, None)
    assert window.length_window(120.0, intent.AT_MOST) == (None, 120.0)
    assert window.length_window(120.0, intent.AT_LEAST) == (120.0, pytest.approx(138.0))
    assert window.length_window(120.0, intent.ABOUT) == (pytest.approx(102.0), pytest.approx(138.0))
    about = (pytest.approx(102.0), pytest.approx(138.0))
    assert window.length_window(120.0, intent.EXACTLY) == about  # exactly is checked as about
    # a window: from fit_to's tolerance (3 %, at least 0.5 s) under the shorter end to the longer
    assert window.length_window(180.0, intent.BETWEEN, 240.0) == (pytest.approx(174.6), 240.0)
    assert window.length_window(10.0, intent.BETWEEN, 20.0) == (pytest.approx(9.5), 20.0)
    assert window.length_window(120.0, intent.BETWEEN) == about  # no longer end: about it
    assert window.length_window(None, intent.BETWEEN, 240.0) == (None, None)


def at_least_project(seq_end: float, cands: list[dict[str, Any]]) -> session.Project:
    seq = [{"id": "x1", "source": A, "start": 0.0, "end": seq_end, "label": "start"}]
    return session.Project(cands, seq, ops.Durations({A: 300.0}, lambda _p: None), "", "key0")


LONG_RUN = {"id": "c1", "source": A, "start": 200.0, "end": 270.0, "score": 90, "label": "run"}
LAUGH = {"id": "c2", "source": A, "start": 150.0, "end": 175.0, "score": 80, "label": "laugh"}


def test_at_least_a_length_is_auto_filled_into_the_window_without_the_stale_fit_line() -> None:
    # 88.6 s; fit_to lengthens it to 98.6 s and says it is short; the best moment (70 s) would
    # make 168.6 s, so the fill takes the 25 s one: 123.6 s, and the fit line is dropped
    fit = propose("Fit it", {"op": "fit_to", "seconds": 120})
    turn = run(FakeProvider([fit, fit]), "make it at least 2 minutes",
               proj=at_least_project(88.6, [LONG_RUN, LAUGH]))  # fmt: skip
    event = turn.view()["events"][-1]
    assert event["kind"] == "proposal" and event["auto"]["reached"]
    assert event["auto"]["added"] == ["c2"] and 120.0 <= event["length"] <= 138.0
    assert "Auto-filled to reach ~2:00" in event["summary"]
    assert proposing.FIT_LINE not in event["summary"]


def test_at_least_a_length_stops_short_when_every_moment_would_go_past_the_window() -> None:
    said = text_reply("I would add the run.")
    turn = run(FakeProvider([said, said]), "make it at least 2 minutes",
               proj=at_least_project(100.0, [LONG_RUN]))  # fmt: skip
    event = turn.view()["events"][-1]
    assert event["kind"] == "proposal" and event["auto"]["reached"] is False
    assert event["auto"]["added"] == [] and event["length"] < 120.0
    assert "Auto-filled towards ~2:00" in event["summary"]


class _Window:
    """An intent reader that reads every message as asking for 2 to 3 minutes."""

    def read(self, text: str, cancelled: Any = None) -> intent.Intent:
        return intent.Intent(120.0, max_seconds=180.0, length_bound=intent.BETWEEN)


def run_window(replies: list[Any], proj: session.Project) -> session.Turn:
    turn = session.Turn(FakeProvider(replies), proj, "make it between 2 and 3 minutes",
                        reader=_Window())  # fmt: skip
    turn.start()
    assert turn.done.wait(10) and turn.status == "done", turn.error
    return turn


def test_a_between_window_is_auto_filled_to_its_low_end_not_to_the_high_end() -> None:
    # 94.5 s, "between 2 and 3 minutes" (120-180 s): one 20 s moment makes 114.5 s (0.95 of 120 s,
    # still under the window), the fill goes on and stops once it is in the window
    # (about 120 s), it neither stops at 0.95 of the target nor fills on to 180 s
    cands = [
        {"id": f"c{i}", "source": A, "start": 100.0 + 30 * i, "end": 120.0 + 30 * i,
         "score": 90 - i, "label": f"moment {i}"}
        for i in range(1, 7)
    ]  # fmt: skip
    said = text_reply("I would add some moments.")
    turn = run_window([said, said], at_least_project(94.5, cands))
    assert turn.intent.length_bound == intent.BETWEEN and turn.intent.max_seconds == 180.0
    event = turn.view()["events"][-1]
    low = 120.0 - amounts.tolerance(120.0)
    assert event["kind"] == "proposal" and event["auto"]["reached"] is True
    assert event["auto"]["added"] and low <= event["length"] <= 180.0
    assert event["length"] < 150.0  # about the low end, not filled to 180 s
    assert "towards" not in event["summary"] and "Auto-filled to reach ~2:00" in event["summary"]


def test_a_between_window_the_moments_cannot_reach_is_never_filled_past_its_high_end() -> None:
    # 80 s and one 25 s moment: 105 s, short of the window; it says so and stays under 180 s
    said = text_reply("I would add the laugh.")
    turn = run_window([said, said], at_least_project(80.0, [LAUGH]))
    event = turn.view()["events"][-1]
    assert event["kind"] == "proposal" and event["auto"]["reached"] is False
    assert event["length"] < 120.0 - amounts.tolerance(120.0) and event["length"] <= 180.0
    assert "Auto-filled towards ~2:00" in event["summary"]


class _Longer:
    """An intent reader that reads every message as asking for 30 s more than 100 s."""

    def read(self, text: str, cancelled: Any = None) -> intent.Intent:
        return intent.Intent(130.0, length_change=30.0, length_bound=intent.ABOUT)


def test_a_positive_length_change_is_filled_to_the_windows_raised_low_end() -> None:
    # 100 s, "30 s longer" (130 s): the window's low end is 125.5 s (130 s less 15 % of the 30 s),
    # over the usual stop at 0.95 of 130 s (123.5 s); two 12 s moments make 124 s, so the fill
    # goes on to a third and says it reached the length (the clip's source ends with it: no
    # lengthening, only adds)
    cands = [
        {"id": f"c{i}", "source": B, "start": 30.0 * i, "end": 12.0 + 30 * i,
         "score": 90 - i, "label": f"moment {i}"}
        for i in range(1, 5)
    ]  # fmt: skip
    seq = [{"id": "x1", "source": A, "start": 0.0, "end": 100.0, "label": "start"}]
    seq_proj = session.Project(cands, seq, ops.Durations({A: 100.0, B: 300.0}, lambda _p: None),
                           "", "key0")  # fmt: skip
    said = text_reply("I would add some moments.")
    turn = session.Turn(FakeProvider([said, said]), seq_proj, "make it 30 seconds longer",
                        reader=_Longer())  # fmt: skip
    turn.start()
    assert turn.done.wait(10) and turn.status == "done", turn.error
    event = turn.view()["events"][-1]
    low = window.length_window(130.0, intent.ABOUT)[0]
    assert low is not None
    low = max(low, 130.0 - proposing.TOLERANCE * 30.0)
    assert event["kind"] == "proposal" and event["auto"]["reached"] is True
    assert low <= event["length"] and "towards" not in event["summary"]


def test_at_least_a_length_stops_filling_once_it_reaches_it() -> None:
    start = {"ops": [], "after": [dict(r) for r in SEQ], "diff": [], "length": 24.0}
    got = topup.top_up(
        start,
        target=30.0,
        low=30.0,
        high=34.5,
        stop=30.0,
        evaluate=evaluator(),
        before=SEQ,
        candidates={c["id"]: c for c in CANDS},
        searched=[],
        durations=durations(),
    )
    assert got is not None and got.reached and 30.0 <= got.checked["length"] <= 34.5


@pytest.mark.parametrize(
    ("text", "op", "after"),
    [
        ("at least 2 minutes; name the clip Intro", {"op": "rename", "id": "m2", "label": "Intro"}, 170.0),
        ("make it at least 2 minutes and add the laugh", {"op": "add", "id": "m1"}, 195.0),
    ],
)  # fmt: skip
def test_at_least_a_length_puts_no_cap_on_an_edit_that_already_reaches_it(
    text: str, op: dict[str, Any], after: float
) -> None:
    turn = run(FakeProvider([propose("Done", op)] * 4), text, proj=at_least_project(170.0, [LAUGH]))
    assert kinds(turn) == ["proposal"]  # shown at once, never sent back for fit_to
    assert turn.view()["events"][-1]["length"] == after


class _Mixes:
    """An intent reader that reads every message as asking to mix kinds."""

    def read(self, text: str, cancelled: Any = None) -> intent.Intent:
        return dataclasses.replace(intent.Intent.from_regex(text), mix=True)


def test_the_stale_fit_line_stays_dropped_after_the_kinds_are_spread() -> None:
    # 88.6 s with 1 s of room; fit_to says it is short, Auto-fill adds 3 moments (126.6 s) and
    # pacing spreads the laughs: its proposal is checked again, the fit line must not return
    spans = [("fast", 20.0)] * 3 + [("fast", 18.6), ("laugh", 5.0), ("laugh", 5.0)]
    seq = [
        {"id": f"x{i}", "source": f"/w/s{i}.mp4", "start": 0.0, "end": end, "label": kind}
        for i, (kind, end) in enumerate(spans)
    ]
    cands = [
        {"id": "c1", "source": "/w/t1.mp4", "start": 0.0, "end": 15.0, "score": 90, "label": "fast"},
        {"id": "c2", "source": "/w/t2.mp4", "start": 0.0, "end": 12.0, "score": 80, "label": "laugh"},
        {"id": "c3", "source": "/w/t3.mp4", "start": 0.0, "end": 10.0, "score": 70, "label": "fast"},
    ]  # fmt: skip
    ends = {r["source"]: r["end"] for r in [*seq, *cands]} | {"/w/s0.mp4": 21.0}
    p = session.Project(cands, seq, ops.Durations(ends, lambda _p: None), "", "key0")
    fit = propose("Fit it", {"op": "fit_to", "seconds": 120})
    text = "make it at least 2 minutes with an occasional funny moment between the action"
    turn = session.Turn(FakeProvider([fit, fit]), p, text, reader=_Mixes())
    turn.start()
    assert turn.done.wait(10) and turn.status == "done", turn.error
    event = turn.view()["events"][-1]
    assert event["pace"]["spread"] and event["auto"]["reached"]
    assert 120.0 <= event["length"] <= 138.0
    assert proposing.FIT_LINE not in event["summary"]


def test_a_fit_to_line_starts_with_the_prefix_the_fill_drops() -> None:
    seq = [{"id": "x1", "source": A, "start": 0.0, "end": 88.6, "label": "start"}]
    out = ops.apply_ops(seq, [{"op": "fit_to", "seconds": 120}], [LAUGH],
                        ops.Durations({A: 300.0}, lambda _p: None))  # fmt: skip
    assert out.error is None and out.adjustments
    assert out.adjustments[-1].startswith(proposing.FIT_LINE)


def test_the_changes_note_survives_the_fill_cut_of_a_long_summary() -> None:
    lie = "Extended the jump " + "and kept the rest as it was " * 16  # about 470 characters
    assert len(lie) > 450
    add = {"op": "add", "id": "m1"}  # 34 s of 240 s: filled
    fake = FakeProvider([propose(lie, add), *[call("find_moments", query="x")] * 8])
    offered = run(fake, "make it 240 s").view()["events"][-1]
    assert offered["kind"] == "proposal"
    summary = offered["summary"]
    assert summary.startswith("Extended the jump and kept") and len(summary) <= 500
    assert "Auto-filled" in summary or "Still" in summary  # the fill's note is kept
    assert summary.endswith(f"; {offered['length']:.0f} s in all.)") and "(Changes: " in summary


def test_a_fill_without_searches_names_the_kinds_of_the_sequence() -> None:
    p = session.Project(list(KINDS), list(KSEQ), durations(), "", "key0")
    said = text_reply("I would add a few more views.")
    turn = run(FakeProvider([said, said]), "make it 40 s", proj=p)
    event = next(e for e in turn.view()["events"] if e["kind"] == "proposal")
    added = len(event["auto"]["added"])
    assert added and f"added {added} more of the kinds in the sequence" in event["summary"]
    assert "searches" not in event["summary"]


def test_drop_as_a_noun_claims_no_removal() -> None:
    adds = [{"changes": ["added"]}] * 3
    assert ops.summary_gap("Added the sick drop and 2 more.", adds) is None
    assert ops.summary_gap("We drop m2 next.", adds) is None  # a bare drop never claims
    assert ops.summary_gap("Drops of rain on the lens.", adds) is None
    for claim in ("This drops the intro.", "Dropped m3.", "Dropping the crash."):
        assert ops.summary_gap(claim, adds) is not None, claim


# -- fit_to: the length asked, fitted by code (#1370) ---------------------------------------------


def answer(text: str) -> Reply:
    return Reply(text, [], {"role": "assistant", "content": text})


def test_a_turn_with_a_length_gets_the_fit_rule_instead_of_the_cut_rule() -> None:
    fake = FakeProvider([answer("ok")])
    run(fake, "trim it to 2 minutes")  # a trim verb: the cut rule would fire without the length
    rules = fake.requests[0]["messages"][0]["content"]
    assert '- {"op": "fit_to", "seconds": 120}' in rules  # in the op list of every turn
    assert "the video's length: code cuts or lengthens; add moments if short" in rules
    assert (
        '\nThe user asks for about 120 s: use {"op": "fit_to", "seconds": 120}; code picks what '
        "to cut or add, not trim or remove." in rules
    )
    assert "The user asks to cut time" not in rules
    goal = fake.requests[0]["messages"][1]["content"]
    assert "a proposal must reach that length (fit_to does it)." in goal
    fake = FakeProvider([answer("ok")])
    run(fake, "keep it under 90 s")  # the 24 s edit is within it: no fit rule, no cut rule
    rules = fake.requests[0]["messages"][0]["content"]
    assert "The user asks for at most 90 s" not in rules and "The user asks to cut" not in rules
    fake = FakeProvider([answer("ok")])
    run(fake, "cut 10 s from the end, keep it under 2 minutes")  # within: the cut rule fills in
    rules = fake.requests[0]["messages"][0]["content"]
    assert "The user asks to cut time" in rules and "The user asks for at most 120 s" not in rules
    fake = FakeProvider([answer("ok")])
    run(fake, "take out every pause, max 90 seconds")  # no clip's length, as on main
    assert "The user asks for clips of" not in fake.requests[0]["messages"][0]["content"]
    fake = FakeProvider([answer("ok")])
    run(fake, "trim every pause to 1 s")  # a pause's length, not a clip's: the pauses rule
    rules = fake.requests[0]["messages"][0]["content"]
    assert prompting.EVERY_PAUSE_RULE in rules and "The user asks for clips of" not in rules
    fake = FakeProvider([answer("ok")])
    run(fake, "make it at least 10 s")  # met
    assert "The user asks for at least 10 s" not in fake.requests[0]["messages"][0]["content"]
    fake = FakeProvider([answer("ok")])
    run(fake, "make it at least 60 s")  # not met yet
    assert (
        'The user asks for at least 60 s: use {"op": "fit_to", "seconds": 60}'
        in fake.requests[0]["messages"][0]["content"]
    )
    fake = FakeProvider([answer("ok")])
    run(fake, "keep it under 30 s")  # 24 s: within, and so is no proposal over it
    assert "The user asks for at most 30 s" not in fake.requests[0]["messages"][0]["content"]
    fake = FakeProvider([answer("ok")])
    run(fake, "what would you cut to reach 2 minutes?")  # advice: no rule
    assert 'fit_to", "seconds": 120}; code' not in fake.requests[0]["messages"][0]["content"]


def test_a_fit_to_proposal_is_not_sent_back_for_its_length_and_a_short_one_is_filled() -> None:
    """The edit is 24 s; fit_to 100 lengthens the ends within their room (54 s raw), short of
    the 85 s the window allows: no send-back, and the fill adds a moment."""
    fit = propose("Fit it to 100 s", {"op": "fit_to", "seconds": 100})
    fake = FakeProvider([fit])
    turn = run(fake, "make it 100 s")
    assert kinds(turn) == ["proposal"], turn.view()["events"]
    shown = turn.view()["events"][0]
    assert "Fit the edit to 54 s, of the 100 s asked" in shown["summary"]
    assert shown["auto"]["added"] == ["c1"] and shown["length"] > 54.0
    assert not shown["suggestions"]  # no cut or fit suggestion next to a fit_to


def test_a_fit_to_far_off_the_length_asked_gets_code_s_fit_first() -> None:
    """D4: code's fit_to of the length read first, the model's proposal its second choice."""
    off = propose("Fit it", {"op": "fit_to", "seconds": 12})
    fake = FakeProvider([off, off])
    turn = run(fake, "make it 20 s")
    assert kinds(turn) == ["proposal"] and len(fake.requests) == 1
    shown = turn.view()["events"][0]
    assert shown["ops"] == [{"op": "fit_to", "seconds": 20.0, "bound": "about"}]
    assert shown["summary"].startswith(
        "Fit the edit to 20 s for the 20 s you asked for (the assistant's fit was 12 s)."
    ), shown["summary"]
    [second] = shown["suggestions"]
    assert second["summary"] == proposing.AS_PROPOSED
    assert second["ops"] == [{"op": "fit_to", "seconds": 12}]
    vertical = {"op": "set_output", "vertical": True}
    both = propose("Fit it", {"op": "fit_to", "seconds": 12}, vertical)
    turn = run(FakeProvider([both, both]), "make it 20 s and export vertical")
    assert turn.view()["events"][0]["ops"] == [
        {"op": "fit_to", "seconds": 20.0, "bound": "about"},
        vertical,
    ]
    near = propose("Fit it", {"op": "fit_to", "seconds": 18})  # within 15%: taken
    assert kinds(run(FakeProvider([near]), "make it 20 s")) == ["proposal"]


def test_a_fit_to_in_minutes_gets_code_s_fit_in_seconds_first() -> None:
    slip = propose("Fit it", {"op": "fit_to", "seconds": 2})
    fake = FakeProvider([slip, slip])
    turn = run(fake, "make it 2 minutes")
    assert kinds(turn) == ["proposal"] and len(fake.requests) == 1
    shown = turn.view()["events"][0]
    assert shown["ops"] == [{"op": "fit_to", "seconds": 120.0, "bound": "about"}]
    assert shown["suggestions"][0]["ops"] == [{"op": "fit_to", "seconds": 2}]
    assert "fit_to" in proposing.CUT_BY  # code picks the cut: no "cut exactly" suggestion


def test_fit_to_removals_do_not_trip_the_removed_clips_guard() -> None:
    """Removing clips for fit_to is the op's own work (Outcome.range_removed), not the model
    removing clips nobody asked to remove."""
    seq = [
        {"id": c["id"], "source": c["source"], "start": c["start"], "end": c["end"],
         "label": c["label"]}
        for c in CANDS
    ]  # fmt: skip
    fit = propose("Fit it", {"op": "fit_to", "seconds": 10})
    turn = run(FakeProvider([fit]), "make it 10 s", proj=project(seq))
    shown = turn.view()["events"][-1]
    assert shown["kind"] == "proposal", turn.view()["events"]
    # c1 (90), 10 s, is the length asked and the best: it is kept, c2 (70) and c3 (80) go
    assert (
        "Fit the edit to 10 s: removed 2 clips, keeping the best that fit; now 10 s."
        in (shown["summary"])
    )
    assert [r["id"] for r in shown["after"]] == ["c1"]


@pytest.mark.parametrize(
    ("text", "bound"),
    [("make it 10 s", "about"), ("keep it under 10 s", "at_most"), ("at least 10 s", "at_least")],
)
def test_a_fit_to_for_the_length_asked_takes_the_turns_bound(text: str, bound: str) -> None:
    """#1781: code copies the turn's bound onto a fit_to for the length asked, so the op lands
    where the proposal check takes it; the model's tool schema has no bound."""
    seq = [
        {"id": c["id"], "source": c["source"], "start": c["start"], "end": c["end"],
         "label": c["label"]}
        for c in CANDS
    ]  # fmt: skip
    turn = run(FakeProvider([propose("Fit it", {"op": "fit_to", "seconds": 10})]), text,
               proj=project(seq))  # fmt: skip
    shown = turn.view()["events"][-1]
    assert shown["kind"] == "proposal", turn.view()["events"]
    assert shown["ops"] == [{"op": "fit_to", "seconds": 10, "bound": bound}]
    if bound == "at_most":
        assert shown["length"] <= 10.0
    if bound == "at_least":
        assert shown["length"] >= 10.0


def test_a_clip_the_proposal_removed_never_comes_back_as_a_fill() -> None:
    """The model removes c1 and fits to 100 s: the ends lengthen, still short, and Auto-fill
    would add the best unused moment, c1 itself. It does not; without the remove the same fill
    adds c1, marked auto."""
    seq = [{k: CANDS[0][k] for k in ("id", "source", "start", "end", "label")}, *SEQ[:2]]
    fit = {"op": "fit_to", "seconds": 100}
    turn = run(FakeProvider([propose("Fit", {"op": "remove", "id": "m1"}, fit)]),
               "make it 100 s", proj=project(seq))  # fmt: skip
    shown = turn.view()["events"][-1]
    assert shown["kind"] == "proposal", turn.view()["events"]
    assert "c1" not in [r["id"] for r in shown["after"]]
    assert "c1" not in (shown.get("auto") or {}).get("added", [])
    control = run(FakeProvider([propose("Fit", fit)]), "make it 100 s")  # c1 unused
    filled = control.view()["events"][-1]
    assert filled["auto"]["added"] == ["c1"]
    assert {"op": "add", "id": "c1", "auto": True} in filled["ops"]  # the auto mark is kept
