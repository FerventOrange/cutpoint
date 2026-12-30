"""A themed request on talk footage reaches ``best_talk`` by code (#2278): code calls it with
the subject the reader read when the model answers in text, a call written in the text is taken
as one, a subject read keeps it offered, and the code's fill says the settings it did not set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import SEQ, FakeProvider, call
from cutpoint.assistant import best_talk, intent_reader, session
from cutpoint.assistant.intent_reader import IntentReader
from cutpoint.assistant.providers import Capabilities, Reply
from test_assistant_best_talk import (
    EDGES,
    JSON_ONLY,
    PICK,
    _Reader,
    edit,
    found,
    project,
    ranked,
    rows,
    themes,
)

NOTHING = "I read the talk and found no conversation that fits what you asked for."


def reader(**fields: Any) -> IntentReader:
    """The real reader, its model answering every message with the reply ``fields``."""
    reply = {"v": intent_reader.INTENT_VERSION, **intent_reader.EMPTY, **fields}
    return IntentReader(FakeProvider([Reply(json.dumps(reply), [], {})] * 4))


def turn_of(
    fake: FakeProvider, text: str, read: Any, proj: session.Project | None = None
) -> session.Turn:
    fake.context_tokens = 50_000
    turn = session.Turn(fake, proj, text, reader=read)
    turn.start()
    assert turn.done.wait(10)
    return turn


def tools(turn: session.Turn) -> list[dict[str, Any]]:
    return [e for e in turn.events if e["kind"] == "tool"]


def said(turn: session.Turn) -> list[str]:
    return [e["text"] for e in turn.events if e["kind"] == "reply"]


# a request about what is said: the only reading code calls the picker for itself
THEMED = {"subject": "their work", "subject_is": "talk", "clips": "new"}
TEXT = [Reply("None of the moments is about that.", [], {}), Reply("Still none.", [], {})]


# -- (A) code calls the picker ------------------------------------------------------------------
def test_code_calls_the_picker_with_the_subject_and_the_model_works_from_it(
    tmp_path: Path,
) -> None:
    rest = edit({"op": "set_output", "vertical": True})
    fake = FakeProvider([*TEXT, *PICK, rest])
    text = "a video about their work, vertical"
    turn = turn_of(fake, text, reader(output=True, **THEMED), project(tmp_path, segments=SEQ))
    assert [(e["name"], e["theme"]) for e in tools(turn)] == [(best_talk.NAME, "their work")]
    event = next(e for e in turn.events if e["kind"] == "proposal")
    assert [r[1:] for r in rows(event)] == [(120.0, 240.0, "A title 2")]
    assert event["output"] == {"vertical": True}
    # the result is in the conversation the model built the rest from, as JSON mode sends one
    last = fake.requests[-1]["messages"]
    assert last[-1]["role"] == "user"
    assert last[-1]["content"].startswith(f"{best_talk.NAME} result:\n")
    assert "The user also asked for the export settings" in last[-1]["content"]


def test_json_mode_gets_the_code_s_call_too(tmp_path: Path) -> None:
    text = [Reply(json.dumps({"tool": "reply", "text": t}), [], {}) for t in ("No.", "None.")]
    fake = FakeProvider([*text, *PICK], JSON_ONLY)
    turn = turn_of(fake, "a film about their work", reader(**THEMED), project(tmp_path))
    assert [e["theme"] for e in tools(turn)] == ["their work"]
    assert len(rows(next(e for e in turn.events if e["kind"] == "proposal"))) == 1


def test_nothing_fitting_is_said_as_when_the_model_calls_it(tmp_path: Path) -> None:
    answer = Reply("Ask for another subject.", [], {})
    fake = FakeProvider([*TEXT, found(), answer, answer])
    turn = turn_of(fake, "the scary stories only", reader(**THEMED), project(tmp_path))
    assert len(tools(turn)) == 1  # at most one call of code's a turn
    assert said(turn) == [NOTHING, answer.text]
    assert not [e for e in turn.events if e["kind"] == "proposal"]


def test_without_a_subject_the_turn_is_as_before(tmp_path: Path) -> None:
    fake = FakeProvider([Reply("Nothing like that.", [], {}), Reply("No.", [], {})])
    read = reader(subject=None, subject_is="talk", clips="new")
    turn = turn_of(fake, "the best talk", read, project(tmp_path))
    assert not tools(turn) and said(turn) == ["No."] and len(fake.requests) == 2


def test_no_code_call_once_the_model_called_it(tmp_path: Path) -> None:
    answer = Reply("Ask for another subject.", [], {})
    fake = FakeProvider([call("best_talk", theme="its own"), found(), answer, answer])
    turn = turn_of(fake, "talk on work", reader(**THEMED), project(tmp_path))
    assert [e["theme"] for e in tools(turn)] == ["its own"]


def test_no_code_call_on_a_turn_not_read_as_by_talk(tmp_path: Path) -> None:
    fake = FakeProvider([Reply("Here is what I see.", [], {})] * 3)
    read = reader(subject="their work", subject_is="topic", clips="none")
    turn = turn_of(fake, "what do they say about work?", read, project(tmp_path))
    assert not tools(turn)


# -- (B) a call written in the text -------------------------------------------------------------
WRITTEN = '{"op": "best_talk", "theme": "scary talk"}'


@pytest.mark.parametrize(
    ("text", "args"),
    [
        (f"I will call it now.\n\n```json\n{WRITTEN}\n```", {"theme": "scary talk"}),
        (WRITTEN, {"theme": "scary talk"}),
        ('```\n{"op": "best_talk", "seconds": 60, "add": true}\n```', {"seconds": 60, "add": True}),
        ('{"op": "best_talk"}', {}),
        ('{"op": "best_talk", "theme": 3}', None),
        ('{"op": "best_talk", "seconds": true}', None),
        ('{"op": "best_talk", "seconds": NaN}', None),
        ('{"op": "best_talk", "theme": "a", "limit": 2}', None),
        ('{"op": "find_moments", "query": "a"}', None),
        ('{"tool": "best_talk", "arguments": {}}', None),
        ('{"op": "best_talk", "theme": "a"', None),
        (f"```json\n{WRITTEN}\n```\n```json\n{WRITTEN}\n```", None),
        (f"Call best_talk with {WRITTEN} if you like.", None),
        ("No such talk.", None),
    ],
)
def test_only_a_well_formed_call_in_the_text_is_taken(text: str, args: Any) -> None:
    got = session._written_call(text)
    want = None if args is None else (best_talk.NAME, args)
    assert (None if got is None else (got.name, got.arguments)) == want


def test_the_written_arguments_are_the_tool_s_own() -> None:
    names = set(best_talk.TOOL["function"]["parameters"]["properties"])
    assert set(session._WRITTEN_ARGS) == names


def test_a_call_written_in_the_text_is_made(tmp_path: Path) -> None:
    written = Reply(f"Sure.\n```json\n{WRITTEN}\n```", [], {})
    fake = FakeProvider([written, *PICK])
    turn = turn_of(fake, "only the scary talk", reader(**THEMED), project(tmp_path))
    assert [e["theme"] for e in tools(turn)] == ["scary talk"]
    assert len(fake.requests) == 1 + len(PICK)  # no nudge: it was a call
    assert next(e for e in turn.events if e["kind"] == "proposal")


def test_a_call_written_where_the_tool_is_not_offered_stays_text(tmp_path: Path) -> None:
    written = Reply(WRITTEN, [], {})
    fake = FakeProvider([written, written])
    read = reader(subject=None, subject_is="none", clips="none", edit=True)
    turn = turn_of(fake, "tidy it", read, project(tmp_path))
    assert not tools(turn) and said(turn) == [WRITTEN]


CUT = {"subject": "money", "subject_is": "topic", "clips": "none", "edit": True}


def test_a_call_described_on_a_turn_the_tool_does_not_lead_stays_text(tmp_path: Path) -> None:
    """F1 of #2279: "cut out the part where they talk about money" got a themed pick for a
    reply that described the call and asked first."""
    text = f"I can run the picker:\n```json\n{WRITTEN}\n```\nShall I?"
    fake = FakeProvider([Reply(text, [], {})] * 2)
    turn = turn_of(fake, "cut out the money talk", reader(**CUT), project(tmp_path, segments=SEQ))
    assert not tools(turn) and said(turn) == [text]
    assert not [e for e in turn.events if e["kind"] == "proposal"]


def test_a_call_that_is_the_whole_reply_is_made_where_the_tool_does_not_lead(
    tmp_path: Path,
) -> None:
    fake = FakeProvider([Reply(f"```json\n{WRITTEN}\n```", [], {}), *PICK])
    turn = turn_of(fake, "the money talk, cut", reader(**CUT), project(tmp_path))
    assert [e["theme"] for e in tools(turn)] == ["scary talk"]


def fenced(body: str) -> str:
    return f"Here it is.\n```json\n{body}\n```"


# replies and reader subjects of every malformed kind: (reply, subject, whether it is a call)
MALFORMED = [
    (fenced('{"op": "best_talk", "theme": 5}'), None, False),
    (fenced('{"op": "best_talk", "theme": ["a", "b"]}'), None, False),
    (fenced('{"op": "best_talk", "theme": null}'), None, False),
    (fenced('{"op": "best_talk", "theme": true}'), None, False),
    (fenced('{"op": "best_talk", "theme": ""}'), None, True),
    (fenced(json.dumps({"op": "best_talk", "theme": "x" * 5000})), None, True),
    (fenced('{"theme": "work"}'), None, False),
    (fenced('{"op": "best_talk"} {"op": "best_talk"}'), None, False),
    (fenced('{"op": "best_talk", "theme": "work"'), None, False),
    ("[" * 100_000 + "]" * 100_000, None, False),
    (fenced("[" * 100_000), None, False),
    (fenced(json.dumps({"op": "best_talk", "seconds": 10**400})), None, False),  # G1 of #2279
    ("No such talk.", "", False),
    ("No such talk.", "   ", False),
    ("No such talk.", 5, False),
]


@pytest.mark.parametrize(("text", "subject", "is_call"), MALFORMED, ids=range(len(MALFORMED)))
def test_malformed_calls_and_subjects_fail_nothing(
    text: str, subject: Any, is_call: bool, tmp_path: Path
) -> None:
    """A malformed op crashed new code on another PR's bench: nothing here raises, and what is
    no call ends as a text answer does on main (the nudge, then the answer)."""
    # a blank theme is no theme: the talk's own themes are asked for first, as for a model's call
    blank = [found((2, 3)), found(), themes("work"), ranked({2: "strong"}), EDGES]
    after = (blank if '"theme": ""' in text else PICK) if is_call else [Reply(text, [], {})]
    fake = FakeProvider([Reply(text, [], {}), *after])
    fields = {**THEMED, "subject": subject}
    message = f"talk about work {len(text)} {subject!r}"
    turn = turn_of(fake, message, reader(**fields), project(tmp_path))
    assert turn.status == "done" and turn.error is None
    if is_call:
        assert len(tools(turn)) == 1 and len(tools(turn)[0]["theme"] or "") < 5000
        assert next(e for e in turn.events if e["kind"] == "proposal")
    else:
        assert not tools(turn) and said(turn) == [text.strip()]
        assert fake.requests[1]["messages"][-1]["content"] == best_talk.NUDGE


def test_a_length_no_float_holds_in_a_call_is_no_length(tmp_path: Path) -> None:
    """G1 of #2279: ``seconds`` of 400 digits raised OverflowError in the length's check."""
    fake = FakeProvider([call("best_talk", theme="it", seconds=10**400), *PICK])
    fake.context_tokens = 50_000
    turn = session.Turn(fake, project(tmp_path), "the talk")
    turn.start()
    assert turn.done.wait(10)
    assert turn.status == "done" and turn.error is None
    event = next(e for e in turn.events if e["kind"] == "proposal")
    assert "you asked for" not in event["summary"]


# -- a new video whose subject the reader names but calls none ---------------------------------
@pytest.mark.parametrize(
    ("subject", "clips", "by_talk"),
    [
        ("the garden", "new", "new"),
        ("the garden", "add_one", None),
        ("the garden", "none", None),
        ("the garden", "add", None),
        ("the garden", "kept", None),
        ("", "new", None),
        ("   ", "new", None),
        (None, "new", None),
    ],
)
def test_a_subject_named_and_called_none_is_a_topic_for_a_new_video(
    subject: Any, clips: str, by_talk: Any
) -> None:
    """The reader named the subject of a timed video asked with export settings and called it
    none: the picker was not offered (#2278). Removes read so keep their reading."""
    reply = {"v": intent_reader.INTENT_VERSION, **intent_reader.EMPTY}
    reply |= {"subject": subject, "subject_is": "none", "clips": clips}
    got = intent_reader.parse(reply)
    assert got is not None and got.by_talk == by_talk
    for kind in ("event", "quality"):
        other = intent_reader.parse({**reply, "subject_is": kind})
        assert other is not None and other.by_talk is None


NAMED = {"subject": "the garden", "subject_is": "none", "clips": "new"}  # read as a topic
TOPIC = {"subject": "the garden", "subject_is": "topic", "clips": "new"}


def test_such_a_reading_leads_with_the_picker_and_the_model_calls_it(tmp_path: Path) -> None:
    fake = FakeProvider([call("best_talk", theme="the garden"), *PICK])
    turn = turn_of(fake, "a video on the garden", reader(**NAMED), project(tmp_path))
    assert {t["function"]["name"] for t in fake.requests[0]["tools"]} == {best_talk.NAME}
    assert [e["theme"] for e in tools(turn)] == ["the garden"]
    assert next(e for e in turn.events if e["kind"] == "proposal")


def spied(tmp_path: Path, fields: dict[str, Any], off: bool, monkey: Any) -> tuple[str, str]:
    """The requests and events of a turn whose model declines the picker twice; ``off``: with
    the code's own call taken out, as main has none."""
    if off:
        monkey.setattr(session.Turn, "_picker_call", lambda _self, _closing: None)
    fake = FakeProvider([*TEXT, *PICK])
    text = f"a video on the garden {fields['subject_is']}"
    turn = turn_of(fake, text, reader(**fields), project(tmp_path))
    events = [{k: v for k, v in e.items() if k != "id"} for e in turn.events]
    return json.dumps(fake.requests, default=str), json.dumps(events, default=str)


@pytest.mark.parametrize("fields", [TOPIC, NAMED], ids=["topic", "named, none"])
def test_a_topic_the_model_declines_is_not_picked_by_code(
    fields: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader calls a thing only seen a topic too: code's call failed every such run of
    #2279's bench, where the model declined it. The turn is the one main has."""
    on = spied(tmp_path, fields, False, monkeypatch)
    assert '"name": "best_talk"' not in on[1]
    assert json.loads(on[0])[0]["tools"][0]["function"]["name"] == best_talk.NAME  # it leads
    assert on == spied(tmp_path, fields, True, monkeypatch)


# -- (C) a subject read keeps the tool offered --------------------------------------------------
def offered(tmp_path: Path, **fields: Any) -> set[str]:
    fake = FakeProvider([Reply("hi", [], {})] * 3)
    turn = turn_of(fake, "x " + json.dumps(fields), reader(edit=True, **fields), project(tmp_path))
    assert turn.status == "done"
    return {t["function"]["name"] for t in fake.requests[0]["tools"]}


@pytest.mark.parametrize(
    ("fields", "has"),
    [
        ({"subject": "their work", "subject_is": "topic", "clips": "none"}, True),
        ({"subject": None, "subject_is": "talk", "clips": "none"}, True),
        ({"subject": "the crash", "subject_is": "event", "clips": "none"}, False),
        ({"subject": "funny", "subject_is": "quality", "clips": "none"}, False),
        ({"subject": "their work", "subject_is": "topic", "clips": "kept"}, False),
        ({"subject": "the dog", "subject_is": "topic", "clips": "add_one"}, False),
        ({"subject": None, "subject_is": "none", "clips": "none"}, False),
    ],
    ids=str,
)
def test_the_tool_stays_offered_for_a_subject_to_pick_by(
    fields: dict[str, Any], has: bool, tmp_path: Path
) -> None:
    names = offered(tmp_path, **fields)
    assert "propose_edit" in names and (best_talk.NAME in names) is has


def test_a_turn_without_a_subject_sends_what_it_sent_before(tmp_path: Path) -> None:
    """The same reading from a reader that keeps no subject: byte-identical requests."""
    fields = {"subject": None, "subject_is": "none", "clips": "none", "edit": True}
    bodies = []
    for read in (reader(**fields), _Reader(**fields)):
        fake = FakeProvider([Reply("Nothing like that.", [], {}), Reply("No.", [], {})])
        turn_of(fake, "make it nicer", read, project(tmp_path, segments=SEQ))
        bodies.append(json.dumps(fake.requests, sort_keys=True, default=str))
    assert bodies[0] == bodies[1]


# -- (D) the code's fill and the settings read --------------------------------------------------
@pytest.mark.parametrize(
    "settings",
    [
        {**intent_reader.EMPTY["settings"], "captions": "on", "vertical": "on"},
        intent_reader.EMPTY["settings"],  # none named
    ],
)
def test_the_fill_says_the_settings_it_did_not_set(
    settings: dict[str, str], tmp_path: Path
) -> None:
    fake = FakeProvider([Reply("Here you go.", [], {})] * 3, Capabilities(True, True))
    names = sorted(k for k, v in settings.items() if v != intent_reader.NOT_NAMED)
    read = reader(target_seconds=300, output=bool(names), settings=settings, edit=True)
    turn = turn_of(fake, f"make it 5 minutes {names}", read, project(tmp_path, segments=SEQ))
    event = next(e for e in turn.events if e["kind"] == "proposal")
    assert "Auto-filled" in event["summary"]
    not_done = "Not done yet: the export settings. Ask for that next."
    assert event["summary"].endswith(not_done) is bool(names)
    assert "output" not in event
