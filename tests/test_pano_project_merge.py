"""``pano.project._merge_recordings``: which copy of one recording is kept (#1342, #1670)."""

from __future__ import annotations

from pathlib import Path

from conftest import remap
from cutpoint.pano import project as P
from cutpoint.pano.x3 import X3Clip

NAME = "VID_20240101_120000_00_007.insv"


def _entry(folder: Path) -> dict:
    clip = X3Clip(
        clip_id="007",
        start_local="2024-01-01T12:00:00",
        mode="4k",
        lrv=None,
        insv=[str(folder / NAME)],
        frames=100,
        bytes_insv=1234,
    )
    return clip.to_json()


def test_merge_keeps_the_copy_whose_remapped_file_exists(home, monkeypatch, tmp_path) -> None:
    moved_from, other, moved_to = tmp_path / "old_a", tmp_path / "old_b", tmp_path / "new_a"
    moved_to.mkdir()
    (moved_to / NAME).write_bytes(b"x")
    remap(home, monkeypatch, moved_from, moved_to)
    first, last = _entry(moved_from), _entry(other)  # neither exists at its recorded path
    kept = P._merge_recordings([(first, None), (last, None)])
    assert [d for d, _ in kept] == [first]
    assert first["insv"] == [str(moved_from / NAME)]  # the recorded path stays as it was


def test_merge_without_a_remap_keeps_the_existing_file_else_the_last(tmp_path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    (a / NAME).write_bytes(b"x")
    first, last = _entry(a), _entry(b)
    assert [d for d, _ in P._merge_recordings([(first, None), (last, None)])] == [first]
    gone_a, gone_b = _entry(tmp_path / "c"), _entry(tmp_path / "d")
    assert [d for d, _ in P._merge_recordings([(gone_a, None), (gone_b, None)])] == [gone_b]
