"""Slips in a proposal's ops that code repairs in place of a send-back (``Proposing._repaired``,
chat study step 3): an add at a position that is none (a fraction is a time of the edit), a remove of a clip that is not there and
an add of a clip that is there. The proposal says what code changed; anything unclear goes back
to the model as before, as does a shorten "from each" of more than the whole edit (no field of
the reading tells time off each clip from time off the whole edit).

The model is the scripted ``FakeProvider``; the sequence is c2, c3, x9 (m2, m3 and a hand row),
24 s.
"""

from __future__ import annotations

from typing import Any

import pytest

from assistant_helpers import A, B, FakeProvider, call, project, run
from cutpoint.assistant import proposing
from test_assistant_length import Planner

MOVE = {"op": "move", "id": "m3", "to": 1}
RENAME = {"op": "rename", "id": "m2", "label": "the jump"}
AT_LINE = "The assistant put m1 at position -1, which is not one; Cutpoint adds it last."
MOVED_LINE = (
    "The assistant added m3 at position 1, but it is already in the sequence; Cutpoint moves it "
    "to position 1."
)
LEFT_LINE = "The assistant added m3, which is already in the sequence; Cutpoint left that out."


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The keys the eval hook is told of."""
    keys: list[str] = []
    monkeypatch.setattr(proposing, "SEND_BACK_SEEN", lambda key, _ops: keys.append(key))
    return keys


def _propose(*ops: dict[str, Any]) -> Any:
    return call("propose_edit", summary="Done.", ops=list(ops))


@pytest.mark.parametrize(
    ("text", "ops", "after", "lines", "keys"),
    [
        (
            "add the laugh",
            [{"op": "add", "id": "m1", "at": -1}],
            ["c2", "c3", "x9", "c1"],
            [AT_LINE],
            ["repair_add_at"],
        ),
        (
            "put the crash first and drop the laugh",
            [MOVE, {"op": "remove", "id": "m1"}],
            ["c3", "c2", "x9"],
            ["The assistant removed m1, which is not in the sequence; Cutpoint left that out."],
            ["repair_remove"],
        ),
        (  # a position as digits, as apply_ops reads it
            "put the crash first",
            [{"op": "add", "id": "m3", "at": "1"}],
            ["c3", "c2", "x9"],
            [MOVED_LINE],
            ["repair_add_present"],
        ),
        (  # a position past the end: the line names the one used
            "put the crash last",
            [{"op": "add", "id": "m3", "at": 9}],
            ["c2", "x9", "c3"],
            [
                "The assistant added m3 at position 9, but it is already in the sequence; "
                "Cutpoint moves it to position 3."
            ],
            ["repair_add_present"],
        ),
        (  # no position: left out, the other ops stay
            "add the crash and call the jump the jump",
            [{"op": "add", "id": "m3"}, RENAME],
            ["c2", "c3", "x9"],
            [LEFT_LINE],
            ["repair_add_present"],
        ),
        (  # at the place it has: no move, left out
            "add the crash second and call the jump the jump",
            [{"op": "add", "id": "m3", "at": 2}, RENAME],
            ["c2", "c3", "x9"],
            [LEFT_LINE],
            ["repair_add_present"],
        ),
        (  # two slips: repaired in order, a line each
            "add the laugh and put the crash first",
            [{"op": "add", "id": "m1", "at": -1}, {"op": "add", "id": "m3", "at": 1}],
            ["c3", "c2", "x9", "c1"],
            [AT_LINE, MOVED_LINE],
            ["repair_add_at", "repair_add_present"],
        ),
    ],
)
def test_a_harmless_slip_is_repaired_by_code_with_a_line_and_no_second_call(
    seen: list[str],
    text: str,
    ops: list[dict[str, Any]],
    after: list[str],
    lines: list[str],
    keys: list[str],
) -> None:
    fake = FakeProvider([_propose(*ops)])
    turn = run(fake, text)
    prop = turn.events[-1]
    assert prop["kind"] == "proposal", turn.events
    assert not [e for e in turn.events if e["kind"] == "rejected"]
    assert len(fake.requests) == 1
    assert [r["id"] for r in prop["after"]] == after
    assert prop["summary"].startswith(f"Done. {' '.join(lines)}")
    assert seen == keys
    assert "repaired" not in prop and "leave" not in prop
    # only a move code made has a second choice
    leave = [s["summary"] for s in prop["suggestions"] if s["summary"].startswith("Leave")]
    assert leave == (["Leave m3 where it is"] if MOVED_LINE in lines and len(ops) > 1 else [])


@pytest.mark.parametrize(
    ("text", "ops"),
    [
        ("add the laugh", [{"op": "add", "id": "m1", "at": "end"}]),  # a position in words
        ("drop the laugh", [{"op": "remove", "id": "m1"}]),  # nothing would be left
        ("add the crash", [{"op": "add", "id": "m3"}]),  # nothing would be left
        ("trim the crash", [{"op": "add", "id": "m3", "start": 6.0}]),  # a trim, maybe
        # 30 s of a 24 s edit, whether the user meant 10 s off it or off each clip
        ("trim 10 seconds", [{"op": "shorten", "seconds": 10, "from": "each"}]),
        ("trim 10 s off each clip", [{"op": "shorten", "seconds": 10, "from": "each"}]),
    ],
)
def test_an_unclear_slip_still_goes_back_to_the_model(
    seen: list[str], text: str, ops: list[dict[str, Any]]
) -> None:
    fake = FakeProvider([_propose(*ops), _propose(MOVE)])
    turn = run(fake, text)
    assert len([e for e in turn.events if e["kind"] == "rejected"]) == 1
    assert len(fake.requests) == 2
    assert turn.events[-1]["kind"] == "proposal"
    assert "The assistant" not in turn.events[-1]["summary"]
    assert not [k for k in seen if k.startswith("repair_")]


# c2 0-9.5 s, c3 9.5-13.5 s, x9 (m4) 13.5-23.5 s of the edit
TIMED = [
    {"id": "c2", "source": A, "start": 40.0, "end": 49.5, "label": "jump"},
    {"id": "c3", "source": B, "start": 5.0, "end": 9.0, "label": "crash"},
    {"id": "x9", "source": A, "start": 60.0, "end": 70.0, "label": "kept by hand"},
]
ONE = [{"id": "c3", "source": B, "start": 5.0, "end": 11.5, "label": "crash"}]  # 6.5 s


@pytest.mark.parametrize(
    ("seq", "at", "after", "line"),
    [
        # inside c3: after the clip playing then, not "there" (#1997 F7)
        (
            TIMED,
            12.5,
            ["c2", "c3", "c1", "x9"],
            "; Cutpoint adds it after m3, the clip playing then.",
        ),
        (TIMED, 9.5, ["c2", "c1", "c3", "x9"], "; Cutpoint adds it there, after m2."),  # c3's start
        (TIMED, 30.5, ["c2", "c3", "x9", "c1"], ", past its end; Cutpoint adds it last."),
        (ONE, 6.5, ["c3", "c1"], "; Cutpoint adds it there, after m3."),  # the edit's end
    ],
)
def test_an_add_at_a_fraction_goes_in_at_that_time_of_the_edit(
    seen: list[str], seq: list[dict[str, Any]], at: float, after: list[str], line: str
) -> None:
    """The model gives at in the edit seconds the sequence block shows each row's at in."""
    fake = FakeProvider([_propose({"op": "add", "id": "m1", "at": at})])
    prop = run(fake, "add the laugh", proj=project(seq)).events[-1]
    assert prop["kind"] == "proposal", prop
    assert [r["id"] for r in prop["after"]] == after
    assert prop["summary"] == f"Done. The assistant put m1 at {at:g} s of the edit{line}"
    assert seen == ["repair_add_at"] and len(fake.requests) == 1


@pytest.mark.parametrize(
    ("at", "after", "line"),
    [
        (11.8, ["c2", "c1", "c3", "x9"], "; Cutpoint adds it there, after m2."),  # c3's at
        (12.2, ["c2", "c3", "c1", "x9"], "; Cutpoint adds it after m3, the clip playing then."),
    ],
)
def test_an_add_at_a_time_goes_by_the_times_as_planned(
    seen: list[str], at: float, after: list[str], line: str
) -> None:
    """#1997 F9: every end 2.25 s later (smart tails), so c3 starts at 11.75 s, shown as 11.8;
    the times the sequence block shows are the planned ones, so are the times read."""
    proj = project(TIMED)
    proj.edges = Planner(2.25)
    fake = FakeProvider([_propose({"op": "add", "id": "m1", "at": at})])
    prop = run(fake, "add the laugh", proj=proj).events[-1]
    assert prop["kind"] == "proposal", prop
    assert [r["id"] for r in prop["after"]] == after
    assert prop["summary"] == f"Done. The assistant put m1 at {at:g} s of the edit{line}"
    assert seen == ["repair_add_at"] and len(fake.requests) == 1


def test_an_add_range_at_a_fraction_goes_in_at_that_time_as_an_add_does(seen: list[str]) -> None:
    """#1997 follow-up: the range of a file goes after the clip playing at 12.5 s."""
    add = {"op": "add_range", "file": "a.mp4", "start": 50, "end": 55, "at": 12.5}
    fake = FakeProvider([_propose(add)])
    prop = run(fake, "add 0:50 to 0:55 of a.mp4", proj=project(TIMED)).events[-1]
    assert prop["kind"] == "proposal", prop
    ids = [r["id"] for r in prop["after"]]
    assert ids[:2] == ["c2", "c3"] and ids[3] == "x9" and len(ids) == 4
    assert prop["summary"] == (
        "Done. The assistant put the clip from a.mp4 at 12.5 s of the edit; Cutpoint adds it "
        "after m3, the clip playing then."
    )
    assert seen == ["repair_add_at"] and len(fake.requests) == 1


def test_a_repair_switched_off_by_the_eval_sends_the_slip_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(proposing, "SEND_BACK_OFF", frozenset({"repair_add_at"}))
    fake = FakeProvider([_propose({"op": "add", "id": "m1", "at": -1}), _propose(MOVE)])
    turn = run(fake, "add the laugh")
    rejected = [e["text"] for e in turn.events if e["kind"] == "rejected"]
    assert len(rejected) == 1 and "at must be a position" in rejected[0]


def test_a_clip_already_there_moved_by_code_has_leave_it_where_it_is_as_the_second_choice() -> None:
    """The card: code's move is the proposal, the model's other ops without it the suggestion."""
    fake = FakeProvider([_propose({"op": "add", "id": "m3", "at": 1}, RENAME)])
    prop = run(fake, "put the crash first and call the jump the jump").events[-1]
    assert prop["kind"] == "proposal", prop
    assert [r["id"] for r in prop["after"]] == ["c3", "c2", "x9"]
    assert MOVED_LINE in prop["summary"]
    first = prop["suggestions"][0]
    assert first["summary"] == "Leave m3 where it is"
    assert first["ops"] == [{**RENAME, "id": "c2"}]
    assert [r["id"] for r in first["after"]] == ["c2", "c3", "x9"]
    assert first["id"] != prop["id"]


def test_adds_by_time_into_an_empty_sequence_keep_their_order(seen: list[str]) -> None:
    """The bench's shape: the model fills an empty sequence, giving each add its time in the
    edit it builds; nothing was there, so each goes after the one before."""
    ops = [{"op": "add", "id": "m1", "at": 0}, {"op": "add", "id": "m2", "at": 6.5}]
    fake = FakeProvider([_propose(*ops)])
    prop = run(fake, "make a mix", proj=project([])).events[-1]
    assert prop["kind"] == "proposal", prop
    assert [r["id"] for r in prop["after"]] == ["c1", "c2"]
    assert prop["summary"] == (
        "Done. The assistant put m2 at 6.5 s of the edit; Cutpoint adds it after m1."
    )
    assert seen == ["repair_add_at"]
