"""AI Chat's ``set_output`` op (#1385): the Export panel's Vertical 9:16, Burn in captions,
Normalize loudness, Video transition, Smart tails and Speech-aware cuts. The op's checks, its
CLI flags, the summary checks, the turn-only rule, a proposal planned with the timing it sets,
and Apply, Revert and the stale re-apply through the routes.

The model is the scripted ``FakeProvider``; the planner a stand-in whose smart tails add 2 s.
"""

from __future__ import annotations

from typing import Any

import pytest

from assistant_helpers import CANDS, SEQ, FakeProvider, call, durations, project, run
from cutpoint import cli
from cutpoint.assistant import edges, ops, prompting, session
from test_assistant_cut_range import trims

OUT = {"op": "set_output"}


def apply(*op: dict[str, Any]) -> ops.Outcome:
    return ops.apply_ops([dict(s) for s in SEQ], list(op), CANDS, durations())


# -- the op ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"vertical": True},
        {"captions": False},
        {"loudnorm": True},
        {"transition": "fade"},
        {"transition": "cut"},
        {"smart_tail": False},
        {"speech_aware": True},
        {"vertical": True, "captions": True, "transition": "fade", "smart_tail": False},
    ],
)
def test_a_set_output_op_gives_its_fields_and_changes_no_row(fields: dict) -> None:
    out = apply({**OUT, **fields})
    assert out.error is None, out.error
    assert out.output == fields and out.color is None
    assert out.after == SEQ and all(not r["changes"] for r in out.diff)


@pytest.mark.parametrize(
    ("op", "why"),
    [
        (
            OUT,
            "op 1 (set_output): give at least one of vertical, captions, loudnorm, transition, "
            "smart_tail, speech_aware",
        ),
        (
            {**OUT, "format": "otio"},
            "op 1 (set_output): format is not an output setting; one of "
            "vertical, captions, loudnorm, transition, smart_tail, speech_aware",
        ),
        ({**OUT, "caption_model": "small"}, "caption_model is not an output setting"),
        ({**OUT, "vertical": "true"}, "op 1 (set_output): vertical must be true or false"),
        ({**OUT, "smart_tail": 0}, "smart_tail must be true or false"),
        ({**OUT, "transition": "crossfade"}, "op 1 (set_output): transition must be cut or fade"),
        ({**OUT, "transition": True}, "transition must be cut or fade"),
    ],
)
def test_a_bad_set_output_op_is_refused_naming_the_allowed_set(op: dict, why: str) -> None:
    out = apply(op)
    assert out.after is None and out.output is None and why in (out.error or ""), out.error


def test_one_set_output_op_per_proposal_and_it_goes_with_row_ops() -> None:
    twice = apply({**OUT, "vertical": True}, {**OUT, "captions": True})
    assert "op 2 (set_output): only one set_output op in a proposal" in (twice.error or "")
    both = apply({"op": "remove", "id": "c3"}, {**OUT, "captions": True})
    assert both.error is None and both.output == {"captions": True}
    assert [r["changes"] for r in both.diff if r["id"] == "c3"] == [["removed"]]
    assert apply({"op": "remove", "id": "c1"}, {**OUT, "captions": True}).output is None


# -- the CLI flags, parsed with the real parsers -----------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"vertical": True, "captions": True, "loudnorm": True, "transition": "fade"},
        {"vertical": False, "captions": False, "loudnorm": False, "transition": "cut"},
        {"smart_tail": False, "speech_aware": False},
        {"smart_tail": True, "speech_aware": True, "vertical": True},
    ],
)
def test_output_flags_are_the_assemble_flags_of_the_fields(fields: dict) -> None:
    flags = ops.output_flags(fields)
    a = cli.build_parser().parse_args(["assemble", "p", "--sequence", *flags])
    for k, v in fields.items():
        assert getattr(a, k) == v, (k, flags)


def test_output_flags_of_the_clips_fields_parse_on_clips_too() -> None:
    fields = {"vertical": True, "smart_tail": False, "speech_aware": True}
    a = cli.build_parser().parse_args(["clips", "p", "--sequence", *ops.output_flags(fields)])
    assert (a.vertical, a.smart_tail, a.speech_aware) == (True, False, True)
    assert ops.output_flags({}) == []


# -- counts and summaries ----------------------------------------------------------------------


def test_change_counts_name_the_settings() -> None:
    fields = {"vertical": True, "transition": "fade", "smart_tail": False}
    assert ops.change_counts([], None, fields) == "vertical on, transition fade, smart tails off"
    rows = [{"changes": ["added"]}]
    assert ops.change_counts(rows, {"mode": "auto"}, {"captions": True}) == (
        "1 added, color auto, captions on"
    )


@pytest.mark.parametrize(
    "summary",
    [
        "Added captions.",
        "Added burned-in captions and fade transitions.",
        "Removed the loudness normalization.",
        "Dropped the smart tails so the clips end where they are cut.",
    ],
)
def test_a_setting_claimed_with_a_set_output_op_is_no_clip_claim(summary: str) -> None:
    fields = {"captions": True, "transition": "fade", "loudnorm": False, "smart_tail": False}
    assert ops.summary_gap(summary, [], None, fields) is None


@pytest.mark.parametrize(
    ("summary", "rows", "output", "gap"),
    [
        # footage and a setting kept claim no export change (review of #1414)
        ("Added the steep vertical section", [{"changes": ["added"]}], None, None),
        ("Removed the intro; captions stay off", [{"changes": ["removed"]}], None, None),
        # a clip claim next to a setting is still a clip claim
        ("Removed 2 clips with captions", [], {"captions": True}, "removed"),
        ("Added a fade transition and the dog clip", [], {"transition": "fade"}, "added"),
        ("Added captions and the dog clip", [], {"captions": True}, "added"),
        ("Added captions with m3", [], {"captions": True}, "added"),
        # ... but not next to another setting (review of #1414, R7)
        (
            "Added burned-in captions and a fade transition",
            [],
            {"captions": True, "transition": "fade"},
            None,
        ),
        (
            "Added captions and a fade between the clips",
            [],
            {"captions": True, "transition": "fade"},
            None,
        ),
        ("Added captions with the 9:16 crop", [], {"captions": True, "vertical": True}, None),
        ("Made it vertical", [], None, "changed an export setting"),
    ],
)
def test_summary_claims_read_the_format_not_the_footage(
    summary: str, rows: list, output: dict | None, gap: str | None
) -> None:
    said = ops.summary_gap(summary, rows, None, output)
    assert (said is None) if gap is None else f"says it {gap}," in (said or ""), said


def test_a_setting_claimed_without_a_set_output_op_is_a_false_claim() -> None:
    gap = ops.summary_gap("Made it vertical with captions.", [], None, None)
    assert gap is not None and "changed an export setting" in gap
    # narrow words: these claim no export setting
    moved = [{"changes": ["moved"]}]
    assert ops.summary_gap("Moved the crash for a smoother transition.", moved) is None
    assert ops.summary_gap("Kept the vertical wall.", []) is None
    # a clip named with the setting still claims the clip
    assert ops.summary_gap("Added captions. Added the laugh.", [], None, {"captions": True})


# -- a turn ------------------------------------------------------------------------------------


def test_an_output_only_proposal_is_a_proposal_whose_summary_is_kept() -> None:
    fake = FakeProvider(
        [
            call(
                "propose_edit",
                summary="Added burned-in captions and made it vertical.",
                ops=[{**OUT, "captions": True, "vertical": True}],
            )
        ]
    )
    turn = run(fake, "make it vertical with captions")
    prop = turn.events[-1]
    assert prop["kind"] == "proposal", turn.events
    assert prop["output"] == {"captions": True, "vertical": True}
    assert prop["summary"] == "Added burned-in captions and made it vertical."
    assert prop["after"] == SEQ and "timing_after" not in prop and "length_before" not in prop
    assert "captions on" in turn.record()["reply"]


def test_a_summary_claiming_a_setting_its_ops_do_not_set_gets_the_true_one() -> None:
    fake = FakeProvider(
        [
            call(
                "propose_edit",
                summary="Made it vertical.",
                ops=[{"op": "move", "id": "m3", "to": 1}],
            )
        ]
    )
    prop = run(fake, "move the crash first").events[-1]
    assert prop["kind"] == "proposal"
    assert prop["summary"] == "Made it vertical. (Changes: 1 moved; 24 s in all.)"  # #1478


BACK = "The user did not ask to change the export settings: leave set_output out, or keep it only if the message asks for it."
MOVE = {"op": "move", "id": "m3", "to": 1}


def _proposals(*ops_lists: list) -> list:
    return [call("propose_edit", summary="Moved the crash first.", ops=o) for o in ops_lists]


def test_a_set_output_nobody_asked_for_is_sent_back_once_then_goes_through() -> None:
    sets = {**OUT, "vertical": True}
    fake = FakeProvider(_proposals([MOVE, sets], [MOVE, sets]))
    turn = run(fake, "move the crash first")
    rejected = [e for e in turn.events if e["kind"] == "rejected"]
    assert [e["text"] for e in rejected] == [BACK]
    prop = turn.events[-1]
    assert prop["kind"] == "proposal" and prop["output"] == {"vertical": True}


def test_a_proposal_sent_back_for_length_and_the_export_is_never_offered_later() -> None:
    long_add = {"op": "add", "id": "m1", "start": 0, "end": 30}
    plain = {"op": "add", "id": "m1"}
    fake = FakeProvider(
        _proposals([long_add, {**OUT, "vertical": True}], [plain], [plain], [plain])
    )
    turn = run(fake, "build about 4 minutes")
    prop = turn.events[-1]
    assert prop["kind"] == "proposal" and not prop.get("output"), prop
    assert BACK in fake.requests[1]["messages"][-1]["content"]


def test_a_proposal_without_set_output_is_not_sent_back_for_the_export() -> None:
    turn = run(FakeProvider(_proposals([MOVE])), "move the crash first")
    assert not [e for e in turn.events if e["kind"] == "rejected"]
    assert turn.events[-1]["kind"] == "proposal"


def test_a_set_output_the_message_asked_for_is_not_sent_back() -> None:
    sets = {**OUT, "captions": True}
    turn = run(FakeProvider(_proposals([MOVE, sets])), "move the crash first and add captions")
    assert not [e for e in turn.events if e["kind"] == "rejected"]
    assert turn.events[-1]["output"] == {"captions": True}


def rules(text: str, **kw: Any) -> str:
    turn = session.Turn(FakeProvider([]), project(), text, **kw)
    return turn._messages(False)[0]["content"]


@pytest.mark.parametrize(
    ("text", "ruled"),
    [
        ("make it vertical with captions", True),
        ("turn off smart tails and cut it to 60 s", True),
        ("what does burn in captions do?", False),  # advice: no rule
        ("add the laugh", False),
    ],
)
def test_the_output_rule_is_sent_only_on_a_turn_that_asks_for_a_setting(
    text: str, ruled: bool
) -> None:
    assert (prompting.OUTPUT_RULE in rules(text)) is ruled
    assert "set_output" in str(session.Turn(FakeProvider([]), project(), text)._tools())


# -- the timing it sets ------------------------------------------------------------------------


class TimedPlanner:
    """Stands in for a timed :class:`edges.EdgePlanner`: with smart tails on every end is 2 s
    later. Records the timing of each plan."""

    def __init__(self, timing: edges.Timing | None = None, log: list | None = None) -> None:
        self.timing = timing or edges.Timing()
        self.log = [] if log is None else log

    def timed(self, timing: edges.Timing) -> TimedPlanner:
        return TimedPlanner(timing, self.log)

    def plan(self, rows, **_kw):
        self.log.append(self.timing)
        extra = 2.0 if self.timing.smart_tail else 0.0
        return {r["id"]: (r["start"], r["end"] + extra) for r in rows}

    def unreadable(self, _source: str) -> bool:
        return False

    def phrase_end(self, _source: str, t: float) -> float:
        return t

    def sounds(self, _source=None):
        return []

    def protected(self, _source: str) -> list:
        return []

    def words(self, _source: str) -> list:
        return []


def timed_project() -> session.Project:
    p = project()
    p.edges = TimedPlanner()  # type: ignore[assignment]
    return p


def test_timing_with_output_flips_the_toggles_and_drops_what_the_panel_turns_off() -> None:
    opts = edges.ExportOptions(
        event_tails=True, tail_max=4.0, event_window=3.0, speech_max_lead=1.0, extend_end=2.0
    )
    t = edges.Timing(options=opts)
    off = t.with_output({"smart_tail": False, "speech_aware": False, "vertical": True})
    assert (off.smart_tail, off.speech_aware) == (False, False)
    assert off.options == edges.ExportOptions(extend_end=2.0)
    assert off.with_output({"smart_tail": True}).smart_tail is True
    # the page has one Smart edges box (#1467): either switch sets both, off when either is off
    assert (off.with_output({"smart_tail": True}).speech_aware) is True
    one = t.with_output({"smart_tail": False})
    assert (one.smart_tail, one.speech_aware) == (False, False)
    assert t.with_output({"smart_tail": True, "speech_aware": False}).smart_tail is False
    assert t.with_output({"captions": True}) == t
    # a toggle already off keeps what the page sends (Event tails in auto picks): no new plan
    already = edges.Timing(smart_tail=False, speech_aware=False, options=opts)
    assert already.with_output({"smart_tail": False, "speech_aware": False}) == already


def test_a_proposal_that_turns_smart_tails_off_is_planned_and_measured_without_them() -> None:
    """24 s raw, 30 s with smart tails: "make it 24 s" with smart tails off fits, so it is not
    sent back; the proposal keeps the timing it was made with and the one it applies."""
    fake = FakeProvider(
        [
            call(
                "propose_edit",
                summary="Turned off smart tails.",
                ops=[{**OUT, "smart_tail": False}],
            )
        ]
    )
    turn = run(fake, "turn off smart tails and make it 24 s", proj=timed_project())
    prop = turn.events[-1]
    assert prop["kind"] == "proposal", turn.events
    assert prop["length"] == 24.0 and prop["length_before"] == 30.0
    assert prop["timing"] == edges.Timing().to_json()
    assert prop["timing_after"]["smart_tail"] is False
    assert len(fake.requests) == 1  # not sent back for its length


def test_a_shorten_with_smart_tails_turned_off_cuts_the_seconds_of_the_new_timing() -> None:
    fake = FakeProvider(
        [
            call(
                "propose_edit",
                summary="Smart tails off, 4 s shorter.",
                ops=[{**OUT, "smart_tail": False}, {"op": "shorten", "seconds": 4}],
            )
        ]
    )
    p = timed_project()
    prop = run(fake, "turn off smart tails and cut 4 s", proj=p).events[-1]
    assert prop["kind"] == "proposal", prop
    assert prop["length"] == pytest.approx(20.0, abs=0.6)  # 24 - 4, not 30 - 4
    assert prop["length_before"] == 30.0
    assert any(not t.smart_tail for t in p.edges.log)  # type: ignore[union-attr]


def test_a_set_output_without_timing_fields_plans_with_the_turns_timing() -> None:
    fake = FakeProvider(
        [call("propose_edit", summary="Vertical.", ops=[{**OUT, "vertical": True}])]
    )
    p = timed_project()
    prop = run(fake, "make it vertical", proj=p).events[-1]
    assert prop["length"] == 30.0 and "timing_after" not in prop
    assert all(t == edges.Timing() for t in p.edges.log)  # type: ignore[union-attr]


def test_a_cut_exactly_suggestion_keeps_the_set_output_op_unless_it_sets_the_timing() -> None:
    def trims_and(sets: dict[str, Any]):
        def reply(messages):
            ops_ = [*trims(1, 3)(messages).tool_calls[0].arguments["ops"], {**OUT, **sets}]
            return call("propose_edit", summary="Trimmed", ops=ops_)

        return reply

    turn = run(FakeProvider([trims_and({"captions": True})]), "turn on captions and trim 6 s")
    (own,) = turn.view()["events"][-1]["suggestions"]
    assert own["ops"] == [{"op": "shorten", "seconds": 6.0}, {**OUT, "captions": True}]
    assert own["output"] == {"captions": True}
    turn = run(FakeProvider([trims_and({"smart_tail": False})]), "no smart tails and trim 6 s")
    assert turn.view()["events"][-1]["suggestions"] == []  # 6 s of which timing: none


# -- routes ------------------------------------------------------------------------------------

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from test_assistant_routes import ask, use  # noqa: E402
from test_assistant_routes import proj as proj  # noqa: E402

BASE = "/api/projects/cli/assistant"
PAGE = {
    "vertical": False,
    "captions": False,
    "loudnorm": True,
    "transition": "cut",
    "smart_tail": True,
    "speech_aware": True,
}


def test_an_output_change_is_applied_recorded_and_reverted(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, proj
) -> None:
    p, seq, _ = proj
    sets = {"vertical": True, "captions": True}
    use(
        monkeypatch, FakeProvider([call("propose_edit", summary="Vertical", ops=[{**OUT, **sets}])])
    )
    prop = ask(ui_client, "make it vertical with captions", seq)["events"][0]
    assert prop["output"] == sets
    entry = ui_client.post(
        f"{BASE}/proposals/{prop['id']}/applied", json={"segments": seq, "output": PAGE}
    ).json()
    assert entry["output"] == {"before": PAGE, "after": {**PAGE, **sets}}
    assert entry["after"] == seq and all(not r["changes"] for r in entry["diff"])
    assert not (p / "ui" / "review.json").exists()

    # revert: the settings the change set, as they were, unless the page has them so already
    now = {**PAGE, **sets, "loudnorm": False}  # the user turned loudness off since
    rev = ui_client.post(
        f"{BASE}/history/{entry['id']}/revert", json={"segments": seq, "output": now}
    )
    assert rev.status_code == 200, rev.text
    assert rev.json()["output"] == {"vertical": False, "captions": False}
    same = ui_client.post(
        f"{BASE}/history/{entry['id']}/revert", json={"segments": seq, "output": PAGE}
    )
    assert same.status_code == 409 and "already as it was" in same.json()["detail"]
    done = ui_client.post(
        f"{BASE}/proposals/{rev.json()['id']}/applied",
        json={"segments": seq, "base_key": rev.json()["base_key"], "output": now},
    ).json()
    assert done["output"] == {"before": now, "after": {**now, "vertical": False, "captions": False}}


def test_the_page_output_is_checked_before_it_is_recorded(
    ui_client: TestClient, monkeypatch, proj
) -> None:
    _, seq, _ = proj
    use(
        monkeypatch,
        FakeProvider([call("propose_edit", summary="Fade", ops=[{**OUT, "transition": "fade"}])]),
    )
    prop = ask(ui_client, "use fade transitions", seq)["events"][0]
    url = f"{BASE}/proposals/{prop['id']}/applied"
    for junk in ("vertical", {"vertical": "yes", "transition": "wipe"}, 5, None):
        got = ui_client.post(url, json={"segments": seq, "output": junk}).json()
        assert got["output"] == {"before": None, "after": {"transition": "fade"}}
    mixed = ui_client.post(url, json={"segments": seq, "output": {"captions": True, "x": 1}}).json()
    assert mixed["output"]["before"] == {"captions": True}


def test_a_stale_output_only_proposal_applies_again_and_plans_with_the_timing_it_sets(
    ui_client: TestClient, monkeypatch, proj
) -> None:
    _, seq, _ids = proj
    use(
        monkeypatch,
        FakeProvider(
            [call("propose_edit", summary="Smart tails off", ops=[{**OUT, "smart_tail": False}])]
        ),
    )
    prop = ask(ui_client, "turn off smart tails", seq)["events"][0]
    asked: list[edges.Timing] = []
    real = edges.EdgePlanner.timed

    def timed(self, timing):
        asked.append(timing)
        return real(self, timing)

    monkeypatch.setattr(edges.EdgePlanner, "timed", timed)
    url = f"{BASE}/proposals/{prop['id']}/applied"
    moved = list(reversed(seq))  # the sequence changed since
    entry = ui_client.post(url, json={"segments": moved, "output": PAGE}).json()
    assert entry["rebased"] is True and entry["after"] == moved
    assert entry["output"]["after"]["smart_tail"] is False
    assert asked and asked[-1].smart_tail is False  # the ops planned as they will export
    assert entry["timing"]["smart_tail"] is True  # the page's timing when applied


def test_a_cut_whose_timing_the_user_already_set_as_its_op_applies_as_proposed(
    ui_client: TestClient, monkeypatch, proj
) -> None:
    """Smart edges turned off by hand before Apply of a proposal that turns Smart tails off and
    shortens: the timing after the op is the one it was planned with, so no "ask again". The
    page's one Smart edges box turns both off with the op (#1467)."""
    _, seq, _ids = proj
    sets = [{**OUT, "smart_tail": False}, {"op": "shorten", "seconds": 2}]
    use(monkeypatch, FakeProvider([call("propose_edit", summary="Shorter", ops=sets)]))
    prop = ask(ui_client, "turn off smart tails and cut 2 s", seq)["events"][0]
    assert prop["kind"] == "proposal", prop
    url = f"{BASE}/proposals/{prop['id']}/applied"
    body = {"segments": seq, "base_key": prop["base_key"], "output": PAGE}
    pad = ui_client.post(url, json={**body, "smart_tail": False, "extend_end": 2.0})
    assert pad.status_code == 409 and "ask again" in pad.json()["detail"]
    off = ui_client.post(url, json={**body, "smart_tail": False, "speech_aware": True})
    assert off.status_code == 200, off.text  # the op turns the one box off: both off
    assert off.json()["rebased"] is False and off.json()["after"] == prop["after"]
