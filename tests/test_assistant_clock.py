"""A clock in the message ("start with the clip at 2:15"): the late rules say which row plays at
that time of the edit (:func:`prompting.clock_rule`), so the model does not convert m:ss and
compare it with the sequence table by hand.

The turns are those of :func:`test_assistant_fit_to._part_turn`: twelve 50 s clips k1-k12, k1 at
0-50 s of the edit.
"""

from __future__ import annotations

import pytest

from cutpoint.assistant import amounts, prompting
from cutpoint.assistant.providers import Reply
from test_assistant_fit_to import REMOVE_K2, REMOVES, _part_turn, _proposed, _remove_turn

REPLY = Reply("Done.", [], {"role": "assistant"})


def _rule(text: str) -> tuple[str, str]:
    """The rule of a turn on ``text`` and the short id of k3 (150 s of the edit ends it)."""
    _fake, turn = _part_turn(text, None, REPLY)
    assert turn.status == "done", turn.error
    return prompting.clock_rule(turn.table, text), turn.table.name("k3")


def test_row_at_follows_the_edit_not_the_source() -> None:
    """A reordered sequence: edit time and source time differ; a boundary and the end are none."""
    rows = [
        {"id": "a", "start": 100.0, "end": 130.0},
        {"id": "b", "start": 0.0, "end": 50.0},
    ]
    assert amounts.row_at(rows, None, 10.0) == 0
    assert amounts.row_at(rows, None, 40.0) == 1  # 40 s of the source is in no row's range
    assert amounts.row_at(rows, None, 30.0) is None  # on the boundary
    assert amounts.row_at(rows, None, 80.0) is None  # at the end
    assert amounts.row_at([], None, 5.0) is None
    assert amounts.row_at(rows, {"b": (10.0, 20.0)}, 35.0) == 1  # planned edges: b is 10 s long


@pytest.mark.parametrize(
    ("text", "line"),
    [
        (
            "start with the clip at 2:15",
            "At 2:15 (135 s) of the edit plays {k3} (position 3, 100.0-150.0 s of the edit).",
        ),
        ("go to 2:00 please", "At 2:00 (120 s) of the edit plays {k3}"),
        ("what is at 2:30", "2:30 (150 s) of the edit falls on the edge of {k3} (position 3) and "),
        ("play 12:00", "12:00 (720 s) is past the end of the edit (600.0 s long)."),
    ],
)
def test_the_line_names_the_row_playing_then(text: str, line: str) -> None:
    got, k3 = _rule(text)
    assert got.startswith("\n" + line.format(k3=k3)), got
    assert "\n" not in got[1:]


@pytest.mark.parametrize(
    "text",
    [
        "cut out 1:00 to 1:30",  # two clocks
        "shorten the clip at 2:15 by 10 seconds",  # a clock and an amount
        "make it 3 minutes",  # no clock
        "start with the clip at 2m15s",  # not a clock (numbers)
        "start with the clip at 1:02:03",  # not a clock either
    ],
)
def test_no_line_without_exactly_one_clock_and_no_other_number(text: str) -> None:
    assert _rule(text)[0] == ""


def test_an_empty_sequence_says_no_clip_plays() -> None:
    _fake, turn = _part_turn("delete the clip at 1:30", None, REPLY)
    turn.table.segments.clear()
    assert "has no clips" in prompting.clock_rule(turn.table, "delete the clip at 1:30")


def test_the_line_is_in_the_late_rules_of_both_modes_and_only_on_such_a_turn() -> None:
    fake, turn = _part_turn("start with the clip at 2:15", None, REPLY)
    line = prompting.clock_rule(turn.table, "start with the clip at 2:15").strip()
    assert line in fake.requests[0]["messages"][0]["content"]
    for json_mode in (False, True):
        assert line in turn._messages(json_mode)[0]["content"]
    other, _t = _part_turn("make it shorter", None, REPLY)
    assert "of the edit plays" not in other.requests[0]["messages"][0]["content"]


def test_code_s_removal_and_the_line_name_the_same_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_removal_at`` and the line read one row for one message (they share ``row_at``)."""
    text = "delete the clip at 1:30"
    fake, turn = _remove_turn(monkeypatch, text, REMOVES, _proposed({"op": "remove", "id": "m5"}))
    assert turn.status == "done", turn.error
    proposals = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert next(p["ops"] for p in proposals) == REMOVE_K2
    sent = fake.requests[0]["messages"][0]["content"]
    assert f"plays {turn.table.name('k2')} (position 2," in sent
