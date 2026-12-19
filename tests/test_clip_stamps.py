"""Stamps (size and mtime) of clips, ``.srt`` files and manifest.json itself, recorded in new
manifests and ``resume.json`` (clips ownership, step 2): written only, nothing reads them yet."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from cutpoint import cache, cli, folders, sources
from test_clip_resume import NAMES, _clips, _Encoder, _project, _resume_dir, cpu_encoder

__all__ = ["cpu_encoder"]  # its autouse fixture

WORDS = [{"start": 0.5, "end": 0.9, "word": "hello"}]
EVEN = 2_000_000_000


def _stamp(path: Path) -> dict[str, int]:
    st = path.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _manifest(folder: Path) -> dict:
    return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))


def _check(folder: Path, srt: bool) -> dict:
    """Every clip, ``.srt`` and the manifest of ``folder`` have exact stamps on even seconds."""
    data = _manifest(folder)
    path = folder / "manifest.json"
    assert data["stamp"] == _stamp(path)
    assert data["stamp"]["size"] == len(path.read_bytes())
    assert data["stamp"]["mtime_ns"] % EVEN == 0
    assert [e["file"] for e in data["clips"]] == NAMES
    for e in data["clips"]:
        assert e["stamp"] == _stamp(folder / e["file"])
        assert e["stamp"]["mtime_ns"] % EVEN == 0
        assert e["size"] == e["stamp"]["size"]  # the old key stays
        if srt:
            assert e["srt_stamp"] == _stamp(folder / e["srt"])
            assert e["srt_stamp"]["mtime_ns"] % EVEN == 0
        else:
            assert "srt" not in e and "srt_stamp" not in e
    return data


@pytest.fixture
def words(monkeypatch):
    monkeypatch.setattr(sources, "source_words", lambda _s, _lang=None: WORDS)


@pytest.mark.parametrize("force", [False, True], ids=["direct", "staged"])
def test_clips_records_exact_stamps(home, monkeypatch, words, force):
    project = _project(home)
    _Encoder(monkeypatch)
    assert _clips(project) == 0
    if force:  # into the staging folder, then moved in
        _project(home, shift=1.0)
        assert _clips(project, "--force") == 0
    _check(project / "clips", srt=True)


@pytest.mark.parametrize("in_place", [False, True], ids=["out", "in-place"])
def test_extend_records_exact_stamps(home, monkeypatch, words, in_place):
    project = _project(home)
    _Encoder(monkeypatch)
    assert _clips(project) == 0
    clips_dir = project / "clips"
    out = clips_dir if in_place else project / "clips_x"
    # no transcript now: the srt_stamp of the old entries is not carried over
    monkeypatch.setattr(sources, "source_words", lambda _s, _lang=None: None)
    argv = ["extend", str(clips_dir), "--seconds", "1", "--no-speech-aware", "--out", str(out)]
    assert cli.main([*argv, "--force"]) == 0
    _check(out, srt=False)


def test_a_resumed_run_records_the_stamps_of_its_finished_clips(home, monkeypatch):
    project = _project(home)
    _Encoder(monkeypatch)
    assert _clips(project) == 0
    _project(home, shift=1.0)
    _Encoder(monkeypatch, stop_at="003_c.mp4")
    assert _clips(project, "--force") == 130
    kept = _resume_dir(project)
    done = json.loads((kept / "resume.json").read_text(encoding="utf-8"))["clips"]
    assert sorted(done) == NAMES[:2]
    for name, rec in done.items():
        assert rec["stamp"] == _stamp(kept / name)
        assert rec["stamp"]["mtime_ns"] % EVEN == 0

    again = _Encoder(monkeypatch)
    assert _clips(project, "--force") == 0
    assert again.encoded == NAMES[2:]
    data = _check(project / "clips", srt=False)
    # the clips taken over kept the time they were recorded with
    assert {e["file"]: e["stamp"] for e in data["clips"][:2]} == {
        n: r["stamp"] for n, r in done.items()
    }


def test_a_manifest_without_stamps_is_read_but_its_folder_is_not_replaced(
    home, monkeypatch, caplog
):
    """An older version's folder can still be extended into another; replacing it would take
    files Cutpoint cannot tell are its own, so that stops with what to do."""
    project = _project(home)
    _Encoder(monkeypatch)
    assert _clips(project) == 0
    clips_dir = project / "clips"
    data = _manifest(clips_dir)
    del data["stamp"]
    for e in data["clips"]:
        del e["stamp"]
    cache.save_json(clips_dir / "manifest.json", data)  # as an older version wrote it
    before = {p.name: p.read_bytes() for p in clips_dir.iterdir()}
    argv = ["extend", str(clips_dir), "--seconds", "1", "--no-speech-aware", "--out"]
    assert cli.main([*argv, str(project / "clips_x")]) == 0
    _check(project / "clips_x", srt=False)
    assert cli.main([*argv, str(clips_dir), "--force"]) == 1
    _project(home, shift=1.0)
    assert _clips(project, "--force") == 1
    assert {p.name: p.read_bytes() for p in clips_dir.iterdir()} == before
    assert "cannot tell that they are its own" in caplog.text


def test_set_stamp_rounds_down_to_an_even_second(tmp_path):
    f = tmp_path / "a.mp4"
    f.write_bytes(b"clip")
    os.utime(f, ns=(0, 1_700_000_001_500_000_000))
    assert folders.set_stamp(f) == {"size": 4, "mtime_ns": 1_700_000_000_000_000_000}
    assert f.stat().st_mtime_ns == 1_700_000_000_000_000_000
    assert folders.set_stamp(tmp_path / "missing.mp4") is None


def test_set_stamp_records_what_the_disk_shows_when_it_refuses(tmp_path, monkeypatch):
    f = tmp_path / "a.mp4"
    f.write_bytes(b"clip")
    os.utime(f, ns=(0, 1_700_000_001_500_000_000))

    def refuse(*_a, **_kw):
        raise PermissionError("not here")

    monkeypatch.setattr(folders.os, "utime", refuse)
    assert folders.set_stamp(f) == {"size": 4, "mtime_ns": 1_700_000_001_500_000_000}


def test_the_manifest_records_its_own_size_across_a_digit(tmp_path):
    """Its size is the length of the bytes that hold it, also where one more digit makes it
    longer (a size near 1000)."""
    sizes = set()
    for pad in range(880, 910):
        folders.save_manifest(tmp_path, {"pad": "x" * pad, "clips": []})
        data = _manifest(tmp_path)
        assert data["stamp"] == _stamp(tmp_path / "manifest.json")
        assert data["stamp"]["mtime_ns"] % EVEN == 0
        sizes.add(data["stamp"]["size"])
    assert min(sizes) < 1000 < max(sizes)
