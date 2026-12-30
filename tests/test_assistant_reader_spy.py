"""The chat requests and the events of turns the reader's new fields must not change (#2278): a
themed pick with a platform named, a general settings turn, a plain dialogue-only turn, a length
and a remove, scripted (no model). The fixture holds what the turns sent and showed before the
reader returned setting values and ``other``: a hash of each, as the requests are long."""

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


def reader(**fields: Any) -> IntentReader:
    """The real reader, its model answering with the reply ``fields`` (unnamed ones empty)."""
    reply = {"v": intent_reader.INTENT_VERSION, **intent_reader.EMPTY, **fields}
    return IntentReader(FakeProvider([Reply(json.dumps(reply), [], {})] * 4))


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
    read = reader(edit=True, output=True, **THEMED)
    text = "a short on their work for the phone app with the dances"
    return fake, played(fake, project(tmp, segments=SEQ), text, read)


def general_settings(tmp: Path) -> tuple[FakeProvider, session.Turn]:
    fake = FakeProvider([edit({"op": "set_output", "captions": True}), *DONE])
    captions = {**intent_reader.EMPTY["settings"], "captions": "on"}  # the others none
    read = reader(edit=True, output=True, settings=captions)
    return fake, played(fake, small_project(), "switch the subtitles on for me", read)


def dialogue_plain(tmp: Path) -> tuple[FakeProvider, session.Turn]:
    fake = FakeProvider(list(DONE))
    proj = session.Project(list(dialogue.CANDS), list(dialogue.SEQ), durations(), "", "key0")
    text = "leave in just the stretches where people speak"
    return fake, played(fake, proj, text, reader(**dialogue.KEEP))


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


def _hash(value: Any, tmp: Path, turn: session.Turn) -> str:
    """The sha256 of ``value`` as JSON, the run's own folder written as ``<tmp>`` and the turn's
    random id as ``<turn>``."""
    text = json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
    once = json.dumps(str(tmp))[1:-1]  # a folder in a prompt's data block is JSON in JSON
    for folder in (json.dumps(once)[1:-1], once):
        text = text.replace(folder, "<tmp>")
    text = text.replace(turn.id, "<turn>")
    return hashlib.sha256(text.encode()).hexdigest()


def recorded(name: str, tmp: Path) -> dict[str, Any]:
    """What the turn ``name`` sent to the chat model and showed: the reader's own request goes
    to its own provider, so every request here comes after it."""
    fake, turn = TURNS[name](tmp)
    events = turn.view()["events"]
    return {
        "requests": len(fake.requests),
        "kinds": [e["kind"] for e in events],
        "requests_sha": _hash(fake.requests, tmp, turn),
        "events_sha": _hash(events, tmp, turn),
    }


@pytest.mark.parametrize("name", list(TURNS))
def test_the_turn_sends_and_shows_what_it_did_before(name: str, tmp_path: Path) -> None:
    assert recorded(name, tmp_path) == json.loads(FIXTURE.read_text(encoding="utf-8"))[name]
