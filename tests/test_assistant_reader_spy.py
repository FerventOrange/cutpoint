"""The chat requests and the events of turns the reader's follow-up questions must not change
(#2278): a themed pick with a platform named, a general settings turn, a plain dialogue-only
turn, a length and a remove, scripted (no model). The fixture holds what the turns sent and
showed on main: a hash of each, as the requests are long. The reader's own requests are counted
apart: a follow-up question is asked on the dialogue-only turn and on the themed pick only."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import test_assistant_dialogue_only as dialogue
from assistant_helpers import SEQ, FakeProvider, call, durations
from assistant_helpers import project as small_project
from cutpoint.assistant import intent_reader, session
from cutpoint.assistant.intent_reader import IntentReader
from cutpoint.assistant.providers import Reply
from test_assistant_best_talk import PICK, edit, project

FIXTURE = Path(__file__).parent / "fixtures" / "assistant_spy" / "turns.json"
DONE = [Reply("Done.", [], {}) for _ in range(4)]
THEMED = {"subject": "their work", "subject_is": "talk", "clips": "new"}
NOTHING_MORE = Reply(json.dumps({"more": False}), [], {})


def reader(*after: Reply, **fields: Any) -> IntentReader:
    """The real reader, its model answering with the reply ``fields`` (unnamed ones empty), then
    with ``after`` (a follow-up question's answers)."""
    reply = {"v": intent_reader.INTENT_VERSION, **intent_reader.EMPTY, **fields}
    return IntentReader(FakeProvider([Reply(json.dumps(reply), [], {}), *after]))


def played(fake: FakeProvider, proj: session.Project, text: str, read: IntentReader) -> Any:
    fake.context_tokens = 50_000
    turn = session.Turn(fake, proj, text, reader=read)
    turn.start()
    assert turn.done.wait(10)
    return turn


def themed_platform(tmp: Path) -> tuple[FakeProvider, session.Turn]:
    rest = edit({"op": "set_output", "vertical": True})
    # two answers in text: then code calls the picker with the subject read
    text = [Reply("None is about that.", [], {}), Reply("Still none.", [], {})]
    fake = FakeProvider([*text, *PICK, rest, *DONE])
    # a platform named: the settings question answers every setting none (the assistant chooses)
    unsaid = Reply(json.dumps(dict.fromkeys(intent_reader.SETTINGS, "none")), [], {})
    read = reader(unsaid, edit=True, output=True, **THEMED)
    text = "a short on their work for the phone app with the dances"
    return fake, played(fake, project(tmp, segments=SEQ), text, read)


def general_settings(tmp: Path) -> tuple[FakeProvider, session.Turn]:
    fake = FakeProvider([edit({"op": "set_output", "captions": True}), *DONE])
    read = reader(edit=True, output=True, settings=["captions"])
    return fake, played(fake, small_project(), "switch the subtitles on for me", read)


def dialogue_plain(tmp: Path) -> tuple[FakeProvider, session.Turn]:
    fake = FakeProvider(list(DONE))
    proj = session.Project(list(dialogue.CANDS), list(dialogue.SEQ), durations(), "", "key0")
    text = "leave in just the stretches where people speak"
    return fake, played(fake, proj, text, reader(NOTHING_MORE, **dialogue.KEEP))


def length(tmp: Path) -> tuple[FakeProvider, session.Turn]:
    fake = FakeProvider([Reply("Here you go.", [], {}) for _ in range(3)])
    read = reader(target_seconds=60, edit=True)
    return fake, played(fake, project(tmp, segments=SEQ), "bring it down to one minute", read)


def remove(tmp: Path) -> tuple[FakeProvider, session.Turn]:
    take = call("propose_edit", summary="Removed the crash", ops=[{"op": "remove", "id": "m3"}])
    fake = FakeProvider([take, *DONE])
    read = reader(edit=True, remove=True)
    return fake, played(fake, small_project(), "lose the crash clip", read)


TURNS: dict[str, Callable[[Path], tuple[FakeProvider, session.Turn]]] = {
    "themed-platform": themed_platform,
    "general-settings": general_settings,
    "dialogue-plain": dialogue_plain,
    "length": length,
    "remove": remove,
}
# the reader's requests of each turn: the main reading; the dialogue-only turn, which code
# builds, also asks whether the message asks for more, and the themed pick that asks for the
# export the values of the settings (all none: the turn is main's)
READER_CALLS = dict.fromkeys(TURNS, 1) | {"dialogue-plain": 2, "themed-platform": 2}


def _hash(value: Any, tmp: Path, turn: session.Turn) -> str:
    """The sha256 of ``value`` as JSON, the run's own folder written as ``<tmp>`` and the turn's
    random id as ``<turn>``."""
    text = json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
    once = json.dumps(str(tmp))[1:-1]  # a folder in a prompt's data block is JSON in JSON
    for folder in (json.dumps(once)[1:-1], once):
        text = text.replace(folder, "<tmp>")
    text = text.replace(turn.id, "<turn>")
    return hashlib.sha256(text.encode()).hexdigest()


def recorded(name: str, tmp: Path) -> tuple[dict[str, Any], int]:
    """What the turn ``name`` sent to the chat model and showed, and how many requests its
    reader made: the reader's requests go to its own provider."""
    fake, turn = TURNS[name](tmp)
    events = turn.view()["events"]
    assert isinstance(turn.reader, IntentReader)
    provider = turn.reader.provider
    assert isinstance(provider, FakeProvider)
    return {
        "requests": len(fake.requests),
        "kinds": [e["kind"] for e in events],
        "requests_sha": _hash(fake.requests, tmp, turn),
        "events_sha": _hash(events, tmp, turn),
    }, len(provider.requests)


@pytest.mark.parametrize("name", list(TURNS))
def test_the_turn_sends_and_shows_what_it_did_before(name: str, tmp_path: Path) -> None:
    got, calls = recorded(name, tmp_path)
    assert got == json.loads(FIXTURE.read_text(encoding="utf-8"))[name]
    assert calls == READER_CALLS[name]
