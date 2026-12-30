"""The chat requests and the events of turns the reader's follow-up questions must not change
(#2278): a themed pick with a platform named, a general settings turn, a plain dialogue-only
turn, a length and a remove, scripted (no model). The fixture holds what the turns sent and
showed on main: a hash of each, as the requests are long. The reader's own requests are counted
apart: a follow-up question is asked on the dialogue-only turn and on the themed pick only.

What the hash sees is the same on every machine (:func:`_normal`): the run's folder in any
spelling is ``<tmp>`` and the rest of a path in it has ``/`` separators, the turn's random id is
``<turn>``, and a moment's id, a hash of its source's real path (on Windows with the drive of the
current folder), is ``<moment START-END>`` where it is the id of the source and span beside it:
two moments keep two tokens, so a swap of one for the other changes the hash.

The fixture is recorded on main's source, not on a branch: extract it (``git archive origin/main
src | tar -x -C <dir>``), check that ``cutpoint.__file__`` is in ``<dir>/src``, then run
``SPY_RECORD=<out> PYTHONPATH=<dir>/src pytest -p no:cacheprovider
tests/test_assistant_reader_spy.py`` and write the ``<name>.entry.json`` files of ``<out>`` into
the fixture as one object, by turn name. ``SPY_RECORD`` also writes the normalised texts."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pytest

import test_assistant_dialogue_only as dialogue
from assistant_helpers import SEQ, FakeProvider, call, durations
from assistant_helpers import project as small_project
from cutpoint import segments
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


def _folders(tmp: Path) -> list[str]:
    """Every spelling of the run's folder ``tmp``: as given, resolved and real (a long name for
    an 8.3 one), each also with ``/`` separators."""
    forms = {str(tmp), str(tmp.resolve()), os.path.realpath(tmp)}
    return sorted(forms | {f.replace("\\", "/") for f in forms}, key=len, reverse=True)


def _moment_ids(value: Any) -> dict[str, str]:
    """The ids in ``value`` of a moment beside its source and span, each with its token
    ``<moment START-END>``: the id is the hash of the source's real path
    (:func:`segments.moment_id`), which differs between machines, and the span, which does not,
    keeps two moments apart."""
    found: dict[str, str] = {}
    if isinstance(value, dict):
        span = (value.get("source"), value.get("start"), value.get("end"))
        if isinstance(span[0], str) and value.get("id") == segments.moment_id(*span):
            found[value["id"]] = f"<moment {span[1]}-{span[2]}>"
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            found |= _moment_ids(item)
    return found


# the rest of a path after the folder: runs of separators (a backslash doubled per JSON level)
# and names; it stops at a quote, escaped or not
_TAIL = re.compile(r"<tmp>((?:[\\/]+[^\\/\"\s<>]+)+)")


def _normal(value: Any, folders: Iterable[str], turn_id: str) -> str:
    """``value`` as JSON, the same on every machine: each of ``folders`` written as ``<tmp>``
    (in a prompt's data block a path is JSON in JSON, so escaped twice; on Windows in any case)
    and the rest of the path with ``/``, the turn's id as ``<turn>`` and a moment's id as
    ``<moment START-END>`` (its own span)."""
    text = json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
    flags = re.IGNORECASE if os.name == "nt" else 0
    for folder in folders:
        once = json.dumps(folder)[1:-1]
        for form in (json.dumps(once)[1:-1], once):
            text = re.sub(re.escape(form), "<tmp>", text, flags=flags)
    text = _TAIL.sub(lambda m: "<tmp>" + re.sub(r"[\\/]+", "/", m[1]), text)
    for moment, token in _moment_ids(value).items():
        text = text.replace(moment, token)
    return text.replace(turn_id, "<turn>")


def _hash(value: Any, tmp: Path, turn: session.Turn) -> str:
    """The sha256 of :func:`_normal`."""
    return hashlib.sha256(_normal(value, _folders(tmp), turn.id).encode()).hexdigest()


def recorded(name: str, tmp: Path) -> tuple[dict[str, Any], int]:
    """What the turn ``name`` sent to the chat model and showed, and how many requests its
    reader made: the reader's requests go to its own provider."""
    fake, turn = TURNS[name](tmp)
    events = turn.view()["events"]
    assert isinstance(turn.reader, IntentReader)
    provider = turn.reader.provider
    assert isinstance(provider, FakeProvider)
    entry = {
        "requests": len(fake.requests),
        "kinds": [e["kind"] for e in events],
        "requests_sha": _hash(fake.requests, tmp, turn),
        "events_sha": _hash(events, tmp, turn),
    }
    if out := os.environ.get("SPY_RECORD"):  # conftest clears every CUTPOINT_* variable
        for part, value in (("requests", fake.requests), ("events", events)):
            text = _normal(value, _folders(tmp), turn.id)
            (Path(out) / f"{name}.{part}.txt").write_text(text, encoding="utf-8")
        (Path(out) / f"{name}.entry.json").write_text(json.dumps(entry), encoding="utf-8")
    return entry, len(provider.requests)


@pytest.mark.parametrize("name", list(TURNS))
def test_the_turn_sends_and_shows_what_it_did_before(name: str, tmp_path: Path) -> None:
    got, calls = recorded(name, tmp_path)
    assert got == json.loads(FIXTURE.read_text(encoding="utf-8"))[name]
    assert calls == READER_CALLS[name]


# -- the normalisation: the same on every machine, and still every character --------------------
WINDOWS = "C:\\Users\\RUNNER~1\\AppData\\Local\\Temp\\pytest-0\\test_x0"
POSIX = "/tmp/pytest-of-runner/pytest-0/test_x0"


def _rendered(folder: str, sep: str) -> list[dict[str, Any]]:
    """A turn's text that names ``folder`` and files in it, in a data block (JSON in JSON) and
    plainly, the OS's separator ``sep`` between the names."""
    block = json.dumps({"folder": folder, "file": sep.join([folder, "media", "a.mp4"])})
    content = f"<<<DATA files>>>\n{block}\n<<<END DATA>>>"
    return [{"role": "system", "content": content}, {"path": sep.join([folder, "clips", "b.mp4"])}]


def test_the_folder_in_another_os_s_spelling_hashes_the_same() -> None:
    windows = _normal(_rendered(WINDOWS, "\\"), [WINDOWS, WINDOWS.replace("\\", "/")], "t1")
    posix = _normal(_rendered(POSIX, "/"), [POSIX], "t1")
    assert windows == posix and "<tmp>/media/a.mp4" in posix and "<tmp>/clips/b.mp4" in posix
    assert WINDOWS.split("\\")[1] not in windows  # no part of either folder is left


@pytest.mark.parametrize("drive", ["H:\\v\\a.mp4", "C:\\v\\a.mp4", "/v/a.mp4"])
def test_a_moment_id_of_another_drive_hashes_the_same(
    drive: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os.path, "realpath", lambda path: drive)  # segments.moment_id's
    moment = {"id": segments.moment_id("/v/a.mp4", 1.0, 2.0), "source": "/v/a.mp4"}
    moment |= {"start": 1.0, "end": 2.0}
    assert _normal([moment, {"op": "add", "id": moment["id"]}], [POSIX], "t1") == (
        '[{"end": 2.0, "id": "<moment 1.0-2.0>", "source": "/v/a.mp4", "start": 1.0}, '
        '{"id": "<moment 1.0-2.0>", "op": "add"}]'
    )


def test_two_moments_get_two_tokens_and_a_swap_changes_the_hash(tmp_path: Path) -> None:
    moments = []
    for start, end in ((1.0, 2.0), (5.0, 9.5)):
        found = {"source": "/v/a.mp4", "start": start, "end": end}
        moments.append(found | {"id": segments.moment_id("/v/a.mp4", start, end)})
    ids = _moment_ids(moments)
    assert sorted(ids.values()) == ["<moment 1.0-2.0>", "<moment 5.0-9.5>"]

    def hashed(wanted: str) -> str:
        text = _normal([*moments, {"op": "add", "id": wanted}], [str(tmp_path)], "t1")
        return hashlib.sha256(text.encode()).hexdigest()

    assert hashed(moments[0]["id"]) != hashed(moments[1]["id"])


def test_one_changed_character_changes_the_hash(tmp_path: Path) -> None:
    fake, turn = themed_platform(tmp_path)
    same = _hash(fake.requests, tmp_path, turn)
    for at in (0, len(fake.requests) - 1):
        changed = json.loads(json.dumps(fake.requests, default=str))
        system = changed[at]["messages"][0]
        system["content"] = system["content"].replace("e", "E", 1)
        assert _hash(changed, tmp_path, turn) != same
    moved = json.loads(json.dumps(turn.view()["events"], default=str))
    moved[-1]["moments"][0]["start"] = 121.0  # a moment's span, beside its masked id
    assert _hash(moved, tmp_path, turn) != _hash(turn.view()["events"], tmp_path, turn)
