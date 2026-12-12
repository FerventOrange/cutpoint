"""The numbering of same-named sources stays with the chat (#1291)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from assistant_helpers import FakeProvider, Reply, project
from cutpoint.assistant import context, session, store

A, B, C = "/w/day1/clip.mp4", "/w/day2/clip.mp4", "/w/day3/clip.mp4"


def test_a_source_inserted_ahead_keeps_the_number_of_the_other() -> None:
    saved = context.numbering([A, B])
    assert saved == {A: "clip.mp4", B: "clip.mp4 (2)"}
    shown = context.file_names([C, A, B], local=False, fixed=saved)
    assert shown == {A: "clip.mp4", B: "clip.mp4 (2)", C: "clip.mp4 (3)"}


def test_a_removed_sources_number_is_not_reused() -> None:
    saved = context.numbering([A, B])
    kept = context.numbering([A, C], saved)
    assert kept[C] == "clip.mp4 (3)" and kept[B] == "clip.mp4 (2)"
    assert context.file_names([A, C], local=False, fixed=saved)[C] == "clip.mp4 (3)"


def test_a_new_duplicate_takes_the_next_number() -> None:
    saved = context.numbering([A])
    assert saved == {A: "clip.mp4"}
    assert context.numbering([A, B], saved)[B] == "clip.mp4 (2)"
    assert context.numbering([A, B, C], context.numbering([A, B], saved))[C] == "clip.mp4 (3)"


def test_a_saved_name_never_gives_the_name_of_another_source() -> None:
    real = "/w/clip.mp4 (2)"
    shown = context.file_names([A, real], local=False, fixed={A: "clip.mp4", B: "clip.mp4 (2)"})
    assert shown == {A: "clip.mp4", real: "clip.mp4 (2)"}


def test_a_malformed_saved_map_is_ignored() -> None:
    bad = {
        A: 3,
        B: "other.mp4",
        C: "clip.mp4 (x)",
        5: "clip.mp4 (2)",
        "/w/z/clip.mp4": "clip.mp4 (1)",
    }
    assert context.file_names([A, B, C], local=False, fixed=bad) == context.file_names(
        [A, B, C], local=False
    )
    twice = {A: "clip.mp4 (2)", B: "clip.mp4 (2)"}  # one name for two sources
    shown = context.file_names([A, B], local=False, fixed=twice)  # type: ignore[arg-type]
    assert len(set(shown.values())) == 2


def test_the_local_naming_ignores_the_saved_numbers() -> None:
    fixed = {A: "clip.mp4 (3)"}
    assert context.file_names([A, B], local=True, fixed=fixed) == context.file_names(
        [A, B], local=True
    )
    assert context.file_names([A, B], local=True)[B] == "day2/clip.mp4"


def test_other_names_follow_the_saved_numbering() -> None:
    table = context.MomentTable([], [])
    table.durations = dict.fromkeys([C, A, B], 60.0)
    table.fixed = {A: "clip.mp4", B: "clip.mp4 (2)"}
    assert table.file(B) == "clip.mp4 (2)" and table.file(C) == "clip.mp4 (3)"
    table.local = True
    assert table.other_names()["clip.mp4 (2)"] == "day2/clip.mp4"
    assert table.other_names()["clip.mp4 (3)"] == "day3/clip.mp4"


def test_the_store_keeps_the_numbering_beside_the_turns_and_clear_chat_drops_it(
    tmp_path: Path,
) -> None:
    (tmp_path / store.FOLDER).mkdir(parents=True)
    store.add_turn(tmp_path, {"user": "a"}, {A: "clip.mp4", B: "clip.mp4 (2)"})
    store.add_turn(tmp_path, {"user": "b"})  # keeps them
    assert store.names(tmp_path) == {A: "clip.mp4", B: "clip.mp4 (2)"}
    assert len(store.turns(tmp_path)) == 2
    store.clear_chat(tmp_path)
    assert store.names(tmp_path) == {} and store.turns(tmp_path) == []


def test_the_store_ignores_a_malformed_or_missing_map(tmp_path: Path) -> None:
    assert store.names(tmp_path) == {}
    f = tmp_path / store.FOLDER / store.CHAT
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"turns": [], "names": ["x", {"a": 1}]}))
    assert store.names(tmp_path) == {}
    f.write_text(json.dumps({"turns": [], "names": {A: "clip.mp4", B: 4, "k": None}}))
    assert store.names(tmp_path) == {A: "clip.mp4"}
    f.write_text("not json")
    assert store.names(tmp_path) == {}


def test_a_turn_is_given_the_saved_numbering() -> None:
    class Hosted(FakeProvider):
        local = False

    proj = dataclasses.replace(project(), durations=dict.fromkeys([C, A, B], 60.0))
    turn = session.Turn(Hosted([Reply("ok")]), proj, "hi", names={A: "clip.mp4", B: "clip.mp4 (2)"})
    assert turn.table.file(B) == "clip.mp4 (2)"
    assert turn.table.file(C) == "clip.mp4 (3)"


def test_a_cancelled_turn_saves_the_old_numbering_when_a_moment_is_added_meanwhile() -> None:
    table = context.MomentTable([], [])
    table.fixed = {A: "clip.mp4"}

    def boom() -> list[str]:
        raise RuntimeError("dictionary changed size during iteration")

    table._sources = boom  # type: ignore[method-assign]
    assert table.numbering() == {A: "clip.mp4"}
