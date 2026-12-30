"""The export settings the reader reads with their values, set by code beside a themed pick
(#2278): the reading decides, the model is not asked for them; without values read the turn is
as before. And a malformed reading of the new fields fails no turn: it is no reading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import SEQ, FakeProvider, call
from cutpoint.assistant import intent_reader, toolcalls
from cutpoint.assistant.intent_reader import IntentReader
from cutpoint.assistant.providers import Reply
from test_assistant_best_talk import ADD, PICK, edit, project
from test_assistant_themed_pick import TEXT, THEMED, reader, turn_of

DONE = [Reply("Done.", [], {}) for _ in range(4)]


def named(**values: Any) -> dict[str, Any]:
    """A reply's ``settings``: ``values`` for the settings named, none for every other."""
    return {**intent_reader.EMPTY["settings"], **values}


NO_CAPTIONS = named(vertical="on", captions="off")


def picked(tmp_path: Path, text: str, read: Any, *rest: Reply) -> tuple[dict[str, Any], Any]:
    """The proposal of a themed turn whose model answers in text twice (code calls the picker)
    and then with ``rest``; and the model."""
    fake = FakeProvider([*TEXT, *PICK, *rest, *DONE])
    turn = turn_of(fake, text, read, project(tmp_path, segments=SEQ))
    (event,) = [e for e in turn.events if e["kind"] == "proposal"]
    return event, fake


def test_the_settings_read_are_set_and_the_model_is_not_asked(tmp_path: Path) -> None:
    read = reader(edit=True, output=True, settings=NO_CAPTIONS, **THEMED)
    event, fake = picked(tmp_path, "a vertical video about their work, without subtitles", read)
    assert event["output"] == {"vertical": True, "captions": False}
    assert "Also: vertical on, captions off." in event["summary"]
    assert "Not done yet" not in event["summary"]
    assert len(fake.requests) == len(TEXT) + len(PICK)  # nothing asked after the picks


def test_the_model_s_own_values_for_them_are_not_taken(tmp_path: Path) -> None:
    """It is asked for the colors only; what it sends for the settings is left out."""
    read = reader(edit=True, output=True, color=True, settings=NO_CAPTIONS, **THEMED)
    rest = edit(
        {"op": "set_output", "captions": True, "loudnorm": True},
        {"op": "color", "mode": "auto"},
    )
    text = "their work talk, upright, no subtitles, and warmer colours"
    event, fake = picked(tmp_path, text, read, rest)
    assert event["output"] == {"vertical": True, "captions": False}
    assert event["color"]["mode"] == "auto"
    asked = fake.requests[len(TEXT) + len(PICK)]["messages"][-1]["content"]
    assert "The user also asked for the colors: call propose_edit" in asked
    assert "export settings" not in asked and "Not done yet" not in event["summary"]


def test_a_hard_cut_is_set_as_read(tmp_path: Path) -> None:
    read = reader(edit=True, output=True, settings=named(captions="on", transition="cut"), **THEMED)
    event, _ = picked(tmp_path, "their work stories with subtitles and hard cuts", read)
    assert event["output"] == {"captions": True, "transition": "cut"}


def test_an_off_is_sent_as_false_even_where_it_looks_like_a_default(tmp_path: Path) -> None:
    """The Export panel normalises the loudness unless told not to: its off is a real change,
    sent as false and said, as captions off is."""
    read = reader(edit=True, output=True, settings=named(loudnorm="off"), **THEMED)
    event, _ = picked(tmp_path, "their work chat, and do not touch the sound levels", read)
    assert event["output"] == {"loudnorm": False}
    assert "Also: loudnorm off." in event["summary"]


@pytest.mark.parametrize(
    "fields",
    [
        {"settings": named()},  # a platform, or the settings as a whole: every one none
        {"settings": None},  # left out of the reply: not read
    ],
    ids=["none-named", "unread"],
)
def test_without_values_read_the_model_sets_them_as_before(
    fields: dict[str, Any], tmp_path: Path
) -> None:
    reply = {"v": intent_reader.INTENT_VERSION, **intent_reader.EMPTY, "edit": True}
    reply |= {"output": True, **THEMED, **fields}
    if reply["settings"] is None:
        del reply["settings"]
    read = IntentReader(FakeProvider([Reply(json.dumps(reply), [], {})] * 4))
    rest = edit({"op": "set_output", "vertical": True})
    event, fake = picked(tmp_path, "a short about their work for the phone", read, rest)
    assert event["output"] == {"vertical": True}
    asked = fake.requests[len(TEXT) + len(PICK)]["messages"][-1]["content"]
    assert "The user also asked for the export settings" in asked


def test_settings_the_picks_cannot_take_go_to_the_model_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The picks with the settings read fail their check: the model is asked for the export
    settings, and its op is the one set."""
    real = toolcalls.ToolCalls._with_picks
    refused: list[list[dict[str, Any]]] = []

    def with_picks(self: toolcalls.ToolCalls, picked: Any, ops: Any = ()) -> Any:
        ops = list(ops)
        if not refused and any(op["op"] == "set_output" for op in ops):
            refused.append(ops)
            return None, "refused once"
        return real(self, picked, ops)

    monkeypatch.setattr(toolcalls.ToolCalls, "_with_picks", with_picks)
    read = reader(edit=True, output=True, settings=NO_CAPTIONS, **THEMED)
    rest = edit({"op": "set_output", "vertical": True})
    text = "a vertical video about their work, without subtitles"
    event, fake = picked(tmp_path, text, read, rest)
    assert refused == [[{"op": "set_output", "vertical": True, "captions": False}]]
    assert event["output"] == {"vertical": True}
    asked = fake.requests[len(TEXT) + len(PICK)]["messages"][-1]["content"]
    assert "The user also asked for the export settings" in asked


def test_settings_read_beside_clips_added_are_set_too(tmp_path: Path) -> None:
    """The model calls the picker to add clips about a topic; the settings read go with them."""
    reply = {"v": intent_reader.INTENT_VERSION, **intent_reader.EMPTY, "edit": True}
    reply |= {"output": True, "settings": NO_CAPTIONS, **ADD, "subject": "the market"}
    several = Reply(json.dumps({"wants": "several"}), [], {})
    read = IntentReader(FakeProvider([Reply(json.dumps(reply), [], {}), several] * 2))
    fake = FakeProvider([call("best_talk", theme="the market"), *PICK, *DONE])
    text = "add some clips about the market, upright and with no subtitles"
    turn = turn_of(fake, text, read, project(tmp_path, segments=SEQ))
    (event,) = [e for e in turn.events if e["kind"] == "proposal"]
    assert [r["id"] for r in event["after"]][: len(SEQ)] == [s["id"] for s in SEQ]
    assert event["output"] == {"vertical": True, "captions": False}
    assert "Also: vertical on, captions off." in event["summary"]
    assert len(fake.requests) == 1 + len(PICK)  # nothing asked after the picks


def test_a_reading_that_asks_for_no_export_sets_nothing(tmp_path: Path) -> None:
    """Settings named beside output false contradict each other: code adds nothing."""
    read = reader(edit=True, output=False, settings=NO_CAPTIONS, **THEMED)
    event, fake = picked(tmp_path, "a film about their work", read)
    assert "output" not in event
    assert len(fake.requests) == len(TEXT) + len(PICK)


# -- a malformed reply of the new fields, through a whole turn -----------------------------------
MALFORMED = [
    {"settings": ["vertical"]},  # schema 9's list
    {"settings": "vertical"},
    {"settings": None},
    {"settings": True},
    {"settings": {}},
    {"settings": {"vertical": "on"}},  # the named ones only
    {"settings": {k: v for k, v in named().items() if k != "loudnorm"}},  # one missing
    {"settings": named(portrait="on")},  # one too many
    {"settings": named(vertical=True)},
    {"settings": named(vertical="fade")},
    {"settings": named(transition="on")},
    {"settings": named(vertical=None)},
    {"settings": named(captions=["on"])},
    {"other": "yes"},
    {"other": 1},
    {"other": None},
    {"v": 9},
    {"v": 9, "settings": ["vertical", "captions"]},
]


@pytest.mark.parametrize("bad", MALFORMED, ids=[json.dumps(b) for b in MALFORMED])
def test_a_malformed_reading_is_no_reading_and_fails_nothing(
    bad: dict[str, Any], tmp_path: Path
) -> None:
    reply = {"v": intent_reader.INTENT_VERSION, **intent_reader.EMPTY, "edit": True}
    reply |= {"output": True, "dialogue": True, "clips": "kept", "subject_is": "talk", **bad}
    read = IntentReader(FakeProvider([Reply(json.dumps(reply), [], {})] * 4))
    text = "vertical please, and keep only the people talking"
    bodies = []
    for reading in (read, None):  # as with no reader: the regexes read it alone
        fake = FakeProvider([Reply("Here is what I would do.", [], {}) for _ in range(6)])
        turn = turn_of(fake, text, reading, project(tmp_path, segments=SEQ))
        assert turn.status == "done"
        body = json.dumps([fake.requests, turn.events], sort_keys=True, default=str)
        bodies.append(body.replace(turn.id, "<turn>"))
    assert read.last is None and bodies[0] == bodies[1]
