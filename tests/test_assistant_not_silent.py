"""An export setting the message names is never dropped after a themed pick without a word, and
code's dialogue proposal says it only removes (#2278)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import FakeProvider, call
from cutpoint.assistant import best_talk, intent, talk
from cutpoint.assistant.providers import Reply
from test_assistant_best_talk import PICK, TOPIC, edit, project, proposal, turn_of

BOTH = {"output": True, "settings": ["vertical", "captions"], **TOPIC}
ONE = {"output": True, "settings": ["vertical"], **TOPIC}
TEXT = "make a 2 minute video about their work, vertical with subtitles"
# messages whose ordinary words ("talk", "speak", "end") the English setting words would read as
# a setting: only the reader's own reading names one
LOOSE = [
    "make a vertical video of where they talk about their work",
    "a vertical video of the moments they speak about food",
    "a vertical video about the end of the trip",
]


def vertical(**more: Any) -> Reply:
    return edit({"op": "set_output", "vertical": True, **more})


def test_a_named_setting_the_model_leaves_out_is_asked_for_again(tmp_path: Path) -> None:
    both = [vertical(), edit({"op": "set_output", "captions": True})]
    fake = FakeProvider([call("best_talk", theme="it"), *PICK, *both])
    event = proposal(turn_of(fake, project(tmp_path), TEXT, **BOTH))
    assert event["output"] == {"vertical": True, "captions": True}
    assert event["summary"].endswith("Also: vertical on, captions on.")
    assert "the export settings (captions): call" in fake.requests[-1]["messages"][-1]["content"]


def test_a_named_setting_still_left_out_is_named_in_the_not_done_line(tmp_path: Path) -> None:
    fake = FakeProvider([call("best_talk", theme="it"), *PICK, vertical(), vertical()])
    event = proposal(turn_of(fake, project(tmp_path), TEXT, **BOTH))
    assert event["output"] == {"vertical": True}
    assert event["summary"].endswith(
        "Also: vertical on. Not done yet: the export settings (captions). Ask for that next."
    )


def test_two_set_output_ops_in_one_proposal_are_one_op(tmp_path: Path) -> None:
    rest = edit({"op": "set_output", "vertical": True}, {"op": "set_output", "captions": True})
    fake = FakeProvider([call("best_talk", theme="it"), *PICK, rest])
    event = proposal(turn_of(fake, project(tmp_path), TEXT, **BOTH))
    assert event["output"] == {"vertical": True, "captions": True}
    assert "Not done" not in event["summary"]


def test_a_message_that_names_one_setting_is_asked_as_before(tmp_path: Path) -> None:
    """One setting named: any output counts as done, and a second set_output is not taken."""
    plain = FakeProvider([call("best_talk", theme="it"), *PICK, vertical()])
    event = proposal(turn_of(plain, project(tmp_path), TEXT, **ONE))
    assert event["output"] == {"vertical": True} and "Not done" not in event["summary"]
    spare = FakeProvider(
        [call("best_talk", theme="it"), *PICK, vertical(), vertical(captions=True)]
    )
    again = tmp_path / "again"  # a folder of its own: the first run's read of the talk is cached
    again.mkdir()
    other = proposal(turn_of(spare, project(again), TEXT, **ONE))
    assert {**other, "id": 0} == {**event, "id": 0}  # the ids differ by the turn
    assert len(spare.requests) == len(plain.requests)  # the second reply is never asked for


@pytest.mark.parametrize("text", LOOSE)
def test_ordinary_words_of_the_message_name_no_setting(text: str, tmp_path: Path) -> None:
    """The reader named vertical only: no other setting is required, so the turn is the one-setting
    turn of main (no ask again, no "Not done" line)."""
    base = FakeProvider([call("best_talk", theme="it"), *PICK, vertical()])
    event = proposal(turn_of(base, project(tmp_path), TEXT, **ONE))
    loose = tmp_path / "loose"
    loose.mkdir()
    fake = FakeProvider([call("best_talk", theme="it"), *PICK, vertical(), vertical()])
    got = proposal(turn_of(fake, project(loose), text, **ONE))
    assert got["output"] == {"vertical": True} and "Not done" not in got["summary"]
    assert got["summary"] == event["summary"]
    assert len(fake.requests) == len(base.requests)


def test_without_a_reading_of_the_settings_nothing_is_required(tmp_path: Path) -> None:
    fake = FakeProvider([call("best_talk", theme="it"), *PICK, vertical()])
    event = proposal(turn_of(fake, project(tmp_path), TEXT, output=True, **TOPIC))
    assert event["output"] == {"vertical": True} and "Not done" not in event["summary"]


@pytest.mark.parametrize(
    "fields",
    [
        {"output": True, **TOPIC},
        {"output": True, "settings": [], **TOPIC},
        {"output": True, "settings": ["bogus", "vertical", "vertical"], **TOPIC},
        {"output": True, "settings": ["vertical", "captions", "captions"], **TOPIC},
    ],
    ids=["absent", "empty", "unknown-and-duplicate", "duplicate"],
)
@pytest.mark.parametrize(
    "rest",
    [
        [edit({"op": "set_output"})],
        [edit({"op": "set_output", "vertical": "yes"})],
        [edit({"op": "set_output", "loudnorm": True})],
        [edit({"op": "set_output", "vertical": True}, {"op": "set_output", "vertical": False})],
    ],
    ids=["no-fields", "not-a-bool", "not-named", "two-ops"],
)
def test_odd_readings_and_ops_end_in_a_proposal(
    fields: dict[str, Any], rest: list[Reply], tmp_path: Path
) -> None:
    fake = FakeProvider([call("best_talk", theme="it"), *PICK, *rest, *rest])
    turn = turn_of(fake, project(tmp_path), TEXT, **fields)
    assert turn.status == "done", turn.error
    assert proposal(turn)["kind"] == "proposal"


def picked(named: frozenset[str]) -> best_talk.Picked:
    return best_talk.Picked(
        ["n1"],
        [],
        talk.TalkPick("picked"),
        None,
        best_talk.Length(),
        "add",
        best_talk.also(intent.Intent(output=True), True),
        named=named,
    )


ALL = "the export settings"
LACKS = [
    (None, ALL),
    ({}, ALL),
    ([], ALL),
    ("x", f"{ALL} (vertical, captions)"),
    ({"bogus": 1}, f"{ALL} (vertical, captions)"),
    ({"vertical": True}, f"{ALL} (captions)"),
    ({"captions": None}, f"{ALL} (vertical)"),
]


@pytest.mark.parametrize(("output", "said"), LACKS)
def test_the_settings_are_not_done_by_an_output_that_lacks_a_named_one(
    output: Any, said: str
) -> None:
    p = picked(frozenset({"vertical", "captions"}))
    p.ops = [{"op": "set_output"}]
    assert [a.name for a in p.missing({"diff": [], "output": output})] == [said]


def test_a_proposal_with_every_named_setting_leaves_nothing_missing() -> None:
    p = picked(frozenset({"vertical", "captions"}))
    p.ops = [{"op": "set_output"}]
    main = {"diff": [], "output": {"captions": False, "vertical": True, "loudnorm": True}}
    assert p.missing(main) == () and p.left_out(main) == []
    held = p.more([{"op": "set_output", "captions": True, "vertical": False}])
    assert held == [{"op": "set_output", "captions": True, "vertical": False}]  # one op


def test_with_one_setting_or_none_named_any_output_counts() -> None:
    for named in (frozenset(), frozenset({"vertical"})):
        p = picked(named)
        p.ops = [{"op": "set_output"}]
        assert p.missing({"diff": [], "output": {"captions": True}}) == ()
        assert p.missing({"diff": [], "output": {}}) != ()
        held = p.more([{"op": "set_output", "captions": True}])
        assert held == [{"op": "set_output"}, {"op": "set_output", "captions": True}]
