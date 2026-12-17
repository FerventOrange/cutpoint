"""Slips in a proposal's ops that code repairs in place of a send-back (``Proposing._repaired``,
chat study step 3): an add at a position that is none, a remove of a clip that is not there, an
add of a clip that is there and a shorten "from each" on a turn read as that time off the whole
edit. The proposal says what code changed; anything unclear goes back to the model as before.

The model is the scripted ``FakeProvider``; the sequence is c2, c3, x9 (m2, m3 and a hand row),
24 s.
"""

from __future__ import annotations

from typing import Any

import pytest

from assistant_helpers import FakeProvider, call, run
from cutpoint.assistant import proposing

MOVE = {"op": "move", "id": "m3", "to": 1}


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The keys the eval hook is told of."""
    keys: list[str] = []
    monkeypatch.setattr(proposing, "SEND_BACK_SEEN", lambda key, _ops: keys.append(key))
    return keys


def _propose(*ops: dict[str, Any]) -> Any:
    return call("propose_edit", summary="Done.", ops=list(ops))


@pytest.mark.parametrize(
    ("text", "ops", "after", "line", "key"),
    [
        (
            "add the laugh",
            [{"op": "add", "id": "m1", "at": -1}],
            ["c2", "c3", "x9", "c1"],
            "The assistant put m1 at position -1, which is not one; Cutpoint adds it last.",
            "repair_add_at",
        ),
        (
            "put the crash first and drop the laugh",
            [MOVE, {"op": "remove", "id": "m1"}],
            ["c3", "c2", "x9"],
            "The assistant removed m1, which is not in the sequence; Cutpoint left that out.",
            "repair_remove",
        ),
        (
            "put the crash first",
            [{"op": "add", "id": "m3", "at": 1}],
            ["c3", "c2", "x9"],
            "The assistant added m3 at position 1, but it is already in the sequence; Cutpoint "
            "moves it there instead.",
            "repair_add_present",
        ),
        (
            "trim 10 seconds",
            [{"op": "shorten", "seconds": 10, "from": "each"}],  # 30 s of a 24 s edit
            ["c2", "c3", "x9"],
            "The assistant took 10 s off each clip, more than the whole edit; Cutpoint takes 10 s "
            "off the whole edit, as you asked.",
            "repair_shorten_each",
        ),
    ],
)
def test_a_harmless_slip_is_repaired_by_code_with_a_line_and_no_second_call(
    seen: list[str], text: str, ops: list[dict[str, Any]], after: list[str], line: str, key: str
) -> None:
    fake = FakeProvider([_propose(*ops)])
    turn = run(fake, text)
    prop = turn.events[-1]
    assert prop["kind"] == "proposal", turn.events
    assert not [e for e in turn.events if e["kind"] == "rejected"]
    assert len(fake.requests) == 1
    assert [r["id"] for r in prop["after"]] == after
    assert prop["summary"].startswith(f"Done. {line}")
    assert seen == [key]
    assert "repaired" not in prop and "leave" not in prop
    if key == "repair_shorten_each":
        assert prop["ops"] == [{"op": "shorten", "seconds": 10}]


@pytest.mark.parametrize(
    ("text", "ops"),
    [
        ("add the laugh", [{"op": "add", "id": "m1", "at": "end"}]),  # a position in words
        ("drop the laugh", [{"op": "remove", "id": "m1"}]),  # nothing would be left
        ("trim the crash", [{"op": "add", "id": "m3", "start": 6.0}]),  # a trim, maybe
        ("trim 5 seconds", [{"op": "shorten", "seconds": 10, "from": "each"}]),  # not 10 s read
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
    rename = {"op": "rename", "id": "m2", "label": "the jump"}
    fake = FakeProvider([_propose({"op": "add", "id": "m3", "at": 1}, rename)])
    prop = run(fake, "put the crash first and call the jump the jump").events[-1]
    assert prop["kind"] == "proposal", prop
    assert [r["id"] for r in prop["after"]] == ["c3", "c2", "x9"]
    assert "Cutpoint moves it there instead." in prop["summary"]
    first = prop["suggestions"][0]
    assert first["summary"] == "Leave m3 where it is"
    assert first["ops"] == [{**rename, "id": "c2"}]
    assert [r["id"] for r in first["after"]] == ["c2", "c3", "x9"]
    assert first["id"] != prop["id"]
