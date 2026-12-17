"""A folder or file of the user's with the name of a new clip, its ``.srt`` or manifest.json is
never replaced: there before the export (#1937) or put there while it runs (#1938).

Planning, staging and swap are the real code; only the encoder is faked.
"""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import sys
import unicodedata
from pathlib import Path

import pytest

import test_case_blind_folder
from conftest import stamp_manifest, write
from cutpoint import clips, config, extend, folders, movefile, planning, sources
from export_helpers import install_fake_export
from test_case_blind_folder import (
    RUNS,
    WORDS,
    _clips,
    _files,
    _listed,
    _no_leftovers,
    _other_clips,
)

project = test_case_blind_folder.project  # its fixtures
blind = test_case_blind_folder.blind


@pytest.fixture
def encoded(monkeypatch):
    """The faked encoder, writing through the real atomic_output; ``.names``: what it encoded.

    One clip at a time, whatever the host's encoder: with a GPU (NVENC) auto picks two export
    workers, the clips then start and finish in any order and ``.names`` and the stops of
    :func:`_stopped`, which count calls, would not say which clip was encoded."""
    monkeypatch.setenv("CUTPOINT_EXPORT_WORKERS", "1")
    fake = install_fake_export(monkeypatch, clips, extend)
    fake.names = []

    def export(*args, **kwargs):
        out = args[4]
        fake.names.append(out.name)
        with folders.atomic_output(out) as part:
            fake(*args[:4], part, *args[5:], **kwargs)

    monkeypatch.setattr(clips, "export_clip_checked", export)
    monkeypatch.setattr(extend, "export_clip_checked", export)
    return fake


def _old_clips(project: Path) -> Path:
    """A clips folder of an earlier run that holds another clip."""
    out = project / "clips"
    write(out / "002_b.mp4", "old")
    _listed(out, "002_b.mp4")
    return out


NOT_OURS = "cannot tell that they are its own"  # the swap, for a manifest that is not as recorded


def _refused(name: str) -> str:
    """What the swap's error says for a file of the user's at ``name`` (any spelling)."""
    return NOT_OURS if name.lower() == "manifest.json" else f"(?i)Cannot replace {re.escape(name)}"


def _once(encoded, action) -> None:
    """Do ``action`` during the first encode only."""

    def on_call(_bound):
        encoded.on_call = None
        action()

    encoded.on_call = on_call


# ------------------------------------------------------------ a folder in the way (#1937)
@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("name", ["001_a.mp4", "001_a.srt"])
@pytest.mark.parametrize("listed", [True, False])
def test_a_folder_with_a_new_name_stops_the_run_before_the_export(
    project, encoded, run, name, listed
):
    out = _old_clips(project)
    if listed:
        _listed(out, "001_a.mp4", "002_b.mp4")
    write(out / name / "mine.txt", "mine")
    if run == "extend":
        _other_clips(project)
    encoded.on_call = lambda _b: pytest.fail("nothing may be exported")
    with pytest.raises(FileExistsError, match=rf"Cannot replace {re.escape(name)} in"):
        RUNS[run](project)
    assert (out / name / "mine.txt").read_text(encoding="utf-8") == "mine"
    assert (out / "002_b.mp4").read_text(encoding="utf-8") == "old"
    _no_leftovers(project)


@pytest.mark.parametrize("listed", [["001_a.mp4"], None])
def test_a_folder_gets_its_own_reason(tmp_path, listed):
    (tmp_path / "001_a.mp4").mkdir()
    with pytest.raises(FileExistsError) as err:
        planning.check_unlisted_clips(tmp_path, ["001_a.mp4"], listed)
    assert "a folder has the name of a new clip or its subtitles. Move" in str(err.value)
    assert "manifest.json" not in str(err.value)
    write(tmp_path / "002_b.mp4", "mine")
    with pytest.raises(FileExistsError) as err:
        planning.check_unlisted_clips(tmp_path, ["001_a.mp4", "002_b.mp4"], listed)
    assert "manifest.json" in str(err.value)
    assert "a folder has the name of a new clip or its subtitles (001_a.mp4)" in str(err.value)


def test_the_set_of_new_names_is_not_built_again_for_each_entry(tmp_path, monkeypatch):
    """4000 clips took 5 s. A clip and its .srt share a hash here, so each build compares them."""
    compared = []

    class Key(str):
        def __hash__(self):
            return hash(self.rpartition(".")[0])

        def __eq__(self, other):
            compared.append(1)
            return str.__eq__(self, other)

    monkeypatch.setattr(planning, "path_key", lambda n, _folder: Key(n))
    names = [write(tmp_path / f"{i:02}.mp4").name for i in range(50)]
    planning.check_unlisted_clips(tmp_path, names, names)
    assert 0 < len(compared) < 50 * 50


def test_a_folder_named_manifest_json_stops_the_run(project, encoded):
    mine = write(project / "clips" / "manifest.json" / "mine.txt", "mine")
    encoded.on_call = lambda _b: pytest.fail("nothing may be exported")
    with pytest.raises(FileExistsError, match=NOT_OURS):
        _clips(project)
    assert mine.read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize("name", ["001_A.mp4", "001_A.srt"])
@pytest.mark.parametrize("known", [True, False], ids=["path_key-folds", "only-the-folder-does"])
def test_a_folder_in_another_case_stops_the_run(project, blind, encoded, monkeypatch, name, known):
    out = _old_clips(project)
    write(out / name / "mine.txt", "mine")
    blind(out)
    if known:
        monkeypatch.setattr(config, "folds_case", lambda _folder: True)
    # the file system finds it under the run's spelling, which is named
    with pytest.raises(FileExistsError, match=rf"(?i)Cannot replace {re.escape(name)} in"):
        _clips(project)
    assert encoded.names == []
    assert (out / name / "mine.txt").read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize("suffix", [".mp4", ".srt"])
def test_a_folder_in_another_unicode_form_stops_the_run(tmp_path, blind, suffix):
    nfc, nfd = (unicodedata.normalize(f, "001_é") for f in ("NFC", "NFD"))
    out = tmp_path / "clips"
    write(out / f"{nfd}{suffix}" / "mine.txt", "mine")
    blind(out, lambda n: unicodedata.normalize("NFC", n))
    with pytest.raises(FileExistsError) as err:
        planning.check_unlisted_clips(out, [f"{nfc}.mp4"], [f"{nfc}.mp4"])
    assert f"Cannot replace {nfd}{suffix} in" in str(err.value)


def test_clips_force_ignores_a_folder_named_like_the_srt_of_a_clip_without_a_transcript(
    project, encoded, monkeypatch
):
    """Cannot replace 001_a.srt stopped the run although no .srt is written for the clip (#1964)."""
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: None)
    out = _old_clips(project)
    write(out / "001_a.srt" / "mine.txt", "mine")
    _clips(project)
    assert (out / "001_a.srt" / "mine.txt").read_text(encoding="utf-8") == "mine"
    assert (out / "001_a.mp4").read_bytes() == b"new"
    assert "srt" not in json.loads((out / "manifest.json").read_text(encoding="utf-8"))["clips"][0]
    _no_leftovers(project)


def test_clips_force_with_a_partial_transcript_checks_only_the_clips_that_get_an_srt(
    project, encoded, monkeypatch
):
    """Two clips, only the first with a transcript: a folder named like the first's .srt still
    stops the run, one named like the second's does not."""
    src = project / "src.mp4"
    other = write(project / "src2.mp4", b"x")
    moments = [
        {"source": str(src), "start": 100.0, "end": 104.0, "label": "a"},
        {"source": str(other), "start": 100.0, "end": 104.0, "label": "b"},
    ]
    write(project / "seg.json", json.dumps(moments))
    monkeypatch.setattr(
        sources, "source_words", lambda s, _lang=None: WORDS if Path(s) == src else None
    )
    out = project / "clips"
    write(out / "001_a.srt" / "mine.txt", "mine")
    encoded.on_call = lambda _b: pytest.fail("nothing may be exported")
    with pytest.raises(FileExistsError, match=r"Cannot replace 001_a\.srt in"):
        _clips(project)
    (out / "001_a.srt" / "mine.txt").unlink()
    (out / "001_a.srt").rmdir()
    write(out / "002_b.srt" / "mine.txt", "mine")
    encoded.on_call = None
    _clips(project)
    assert (out / "002_b.srt" / "mine.txt").read_text(encoding="utf-8") == "mine"
    assert sorted(p.name for p in out.iterdir()) == [
        "001_a.mp4",
        "001_a.srt",
        "002_b.mp4",
        "002_b.srt",
        "manifest.json",
    ]
    _no_leftovers(project)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows locks a folder that is open")
def test_clips_force_with_the_clips_folder_open_elsewhere_names_it_and_stops(project, encoded):
    """Another program holding the clips folder stopped the run with a raw [WinError 32] (#1961)."""
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    out = _old_clips(project)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    # read access, shared with nobody, as a program holding the folder open has it
    handle = kernel.CreateFileW(str(out), 0x80000000, 0, None, 3, 0x02000000, None)
    assert handle not in (None, wintypes.HANDLE(-1).value)
    encoded.on_call = lambda _b: pytest.fail("nothing may be exported")
    try:
        with pytest.raises(PermissionError) as err:
            _clips(project)
    finally:
        kernel.CloseHandle(handle)
    assert str(out) in str(err.value)
    assert "open in another program" in str(err.value) and "Close it and re-run" in str(err.value)
    assert "WinError" not in str(err.value)
    assert (out / "002_b.mp4").read_text(encoding="utf-8") == "old"
    _no_leftovers(project)
    encoded.on_call = None
    _clips(project)  # closed: the same command goes on
    assert (out / "001_a.mp4").read_bytes() == b"new"


def test_a_folder_with_another_name_is_left_alone(project, encoded):
    out = _old_clips(project)
    write(out / "002_b.srt" / "mine.txt", "mine")  # listed, but not a name of this run
    _clips(project)
    assert sorted(p.name for p in out.iterdir()) == [
        "001_a.mp4",
        "001_a.srt",
        "002_b.srt",
        "manifest.json",
    ]
    assert (out / "002_b.srt" / "mine.txt").read_text(encoding="utf-8") == "mine"


def test_a_link_named_like_the_subtitles_is_kept_as_a_file_is(project, encoded):
    out = _old_clips(project)
    target = project / "elsewhere"
    target.mkdir()
    try:
        (out / "001_a.srt").symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("no symlinks here")
    _clips(project)
    assert (out / "001_a.srt").is_symlink()
    assert (out / "001_a.mp4").read_bytes() == b"new"


def test_subtitles_with_an_upper_case_extension_are_protected(tmp_path, monkeypatch):
    """Where names fold, 001_a.SRT is the name of the new 001_a.srt."""
    write(tmp_path / "001_a.SRT", "mine")
    monkeypatch.setattr(config, "folds_case", lambda _folder: True)
    assert planning.unlisted_srts(tmp_path, []) == {"001_a.srt"}


# ------------------------------------------------------------ added during the export (#1938)
@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("name", ["001_a.mp4", "001_a.srt", "manifest.json"])
@pytest.mark.parametrize("kind", ["file", "folder"])
def test_what_appears_during_the_export_is_kept_and_so_are_the_clips(
    project, encoded, run, name, kind
):
    out = project / "clips"
    write(out / "notes.txt", "notes")
    if run == "extend":
        _other_clips(project)
    encoded.names.clear()
    mine = out / name if kind == "file" else out / name / "mine.txt"
    _once(encoded, lambda: write(mine, "mine"))
    with pytest.raises(FileExistsError, match=_refused(name)):
        RUNS[run](project)
    assert mine.read_text(encoding="utf-8") == "mine"
    assert sorted(p.name for p in out.iterdir()) == sorted([name, "notes.txt"])
    assert (folders.resume_path(out) / "001_a.mp4").read_bytes() == b"new"
    _no_leftovers(project)

    (out / name).rename(project / "moved")
    assert encoded.names == ["001_a.mp4"]
    RUNS[run](project)
    assert encoded.names == ["001_a.mp4"]  # nothing encoded again
    assert sorted(p.name for p in out.iterdir()) == [
        "001_a.mp4",
        "001_a.srt",
        "manifest.json",
        "notes.txt",
    ]
    assert not folders.resume_path(out).exists()


@pytest.mark.parametrize("name", ["001_a.mp4", "001_a.srt", "manifest.json"])
@pytest.mark.parametrize("kind", ["file", "folder"])
def test_what_takes_the_place_of_a_listed_file_is_kept(project, encoded, name, kind):
    """The user swapped cutpoint's own file for one of theirs while the run encodes."""
    _clips(project)
    out = project / "clips"
    shutil.rmtree(folders.resume_path(out), ignore_errors=True)
    encoded.names.clear()
    mine = out / name if kind == "file" else out / name / "mine.txt"

    def swap():
        (out / name).unlink()
        write(mine, "something of mine")

    _once(encoded, swap)
    with pytest.raises(FileExistsError, match=_refused(name)):
        _clips(project)
    assert mine.read_text(encoding="utf-8") == "something of mine"
    assert (folders.resume_path(out) / "001_a.mp4").is_file()


@pytest.mark.parametrize("name", ["001_a.mp4", "001_a.srt"])
@pytest.mark.parametrize("then", ["moved", "renamed", "deleted"])
def test_a_refused_file_with_a_listed_name_stops_the_next_run_too(project, encoded, name, then):
    """Listed, it would pass for cutpoint's own clip."""
    _clips(project)
    out = project / "clips"
    mine = out / name

    def swap():
        mine.unlink()
        write(mine, "something of mine")

    encoded.names.clear()
    _once(encoded, swap)
    for _ in range(1 if name.endswith(".srt") else 3):
        with pytest.raises(FileExistsError, match=rf"Cannot replace {re.escape(name)} .*Move"):
            _clips(project)
        assert mine.read_text(encoding="utf-8") == "something of mine"
    assert encoded.names == ["001_a.mp4"]
    if name.endswith(".srt"):  # kept, and the clip gets no subtitles (design section 5)
        _srt_of_mine_kept(out, name, lambda: _clips(project))
        assert encoded.names == ["001_a.mp4"]  # nothing encoded again
        return
    if then == "deleted":
        mine.unlink()
    else:
        mine.rename(project / name if then == "moved" else out / f"mine{mine.suffix}")
    _clips(project)
    assert encoded.names == ["001_a.mp4"]  # nothing encoded again
    assert (out / "001_a.mp4").read_bytes() == b"new"
    assert not folders.resume_path(out).exists()


@pytest.mark.parametrize("name", ["001_a.mp4", "001_a.srt"])
def test_a_refused_file_edited_in_place_stays_refused(project, encoded, name):
    _clips(project)
    mine = project / "clips" / name

    def swap():
        mine.unlink()
        write(mine, "something of mine")

    encoded.names.clear()
    _once(encoded, swap)
    with pytest.raises(FileExistsError):
        _clips(project)
    write(mine, "something of mine, edited and longer")
    if name.endswith(".srt"):  # kept, and the clip gets no subtitles (design section 5)
        _clips(project)
        assert mine.read_text(encoding="utf-8") == "something of mine, edited and longer"
        return
    for _ in range(2):
        with pytest.raises(FileExistsError, match=rf"Cannot replace {re.escape(name)} .*Move"):
            _clips(project)
        assert mine.read_text(encoding="utf-8") == "something of mine, edited and longer"
    assert encoded.names == ["001_a.mp4"]


# ------------------------------------------------- stop, do what the error says, run again
TWO = ["001_a.mp4", "001_a.srt", "002_b.mp4", "002_b.srt", "manifest.json"]


def _moments(project: Path, *labels: str) -> None:
    at = {"a": 100.0, "b": 150.0}
    segs = [
        {"source": str(project / "src.mp4"), "start": at[x], "end": at[x] + 4, "label": x,
         "speech_aware": False, "smart_tail": False}
        for x in labels
    ]  # fmt: skip
    write(project / "seg.json", json.dumps(segs))


@pytest.fixture
def two(project, encoded, monkeypatch) -> Path:
    """The clips folder with two clips, each with subtitles."""
    words = [{"start": t, "end": t + 0.4, "word": "hello"} for t in (101.0, 151.0)]
    monkeypatch.setattr(planning.sources, "source_words", lambda _src, _lang=None: words)
    _moments(project, "a", "b")
    _clips(project)
    encoded.names.clear()
    return project / "clips"


def _in_place(project: Path, seconds: float = 1.0) -> None:
    out = project / "clips"
    extend.extend_clips(out, extend.Padding(seconds, seconds), out_dir=out, force=True)


BOTH = {**RUNS, "in place": _in_place}


def _put(f: Path, text: str = "something of mine") -> None:
    """A file of the user's in the place of ``f``."""
    f.unlink(missing_ok=True)
    write(f, text)


def _names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def _entries(out: Path) -> list[str]:
    return [e["file"] for e in json.loads((out / "manifest.json").read_bytes())["clips"]]


def _srt_of_mine_kept(two: Path, name: str, run) -> None:
    """The user's ``.srt`` at a clip's subtitles: the next run keeps it and writes that clip
    without subtitles (design section 5), each clip encoded once."""
    run()
    assert (two / name).read_text(encoding="utf-8") == "something of mine"
    entry = next(e for e in json.loads((two / "manifest.json").read_bytes())["clips"]
                 if e["file"] == name.replace(".srt", ".mp4"))  # fmt: skip
    assert "srt" not in entry and "srt_stamp" not in entry


def _interrupt(_bound) -> None:
    raise KeyboardInterrupt


@pytest.mark.parametrize("run", BOTH)
@pytest.mark.parametrize("name", TWO[:4])
def test_once_the_file_is_moved_no_clip_is_lost_or_encoded_again(project, encoded, two, run, name):
    if run == "extend":
        _other_clips(project)
        encoded.names.clear()
    _once(encoded, lambda: _put(two / name))
    for _ in range(1 if name.endswith(".srt") else 2):
        with pytest.raises(FileExistsError, match=rf"Cannot replace {re.escape(name)} .*Move"):
            BOTH[run](project)
        assert (two / name).read_text(encoding="utf-8") == "something of mine"
    if name.endswith(".srt"):
        _srt_of_mine_kept(two, name, lambda: BOTH[run](project))
        assert encoded.names == ["001_a.mp4", "002_b.mp4"]
        return
    (two / name).rename(project / "moved")
    BOTH[run](project)
    assert encoded.names == ["001_a.mp4", "002_b.mp4"]
    assert _names(two) == TWO
    assert _entries(two) == ["001_a.mp4", "002_b.mp4"]
    assert (project / "moved").read_text(encoding="utf-8") == "something of mine"
    assert not folders.resume_path(two).exists()
    _no_leftovers(project)


@pytest.mark.parametrize("seconds", [1.0, 2.0])
def test_a_second_stop_does_not_forget_the_missing_clip(project, encoded, two, seconds):
    _once(encoded, lambda: _put(two / "001_a.mp4"))
    with pytest.raises(FileExistsError):
        _in_place(project)
    (two / "001_a.mp4").rename(project / "moved")
    (folders.resume_path(two) / "002_b.mp4").unlink()  # one to encode, so one to interrupt
    encoded.on_call = _interrupt
    with pytest.raises(KeyboardInterrupt):
        _in_place(project, seconds)
    _once(encoded, lambda: _put(two / "002_b.mp4"))
    with pytest.raises(FileExistsError, match=r"Cannot replace 002_b\.mp4 in"):
        _in_place(project, seconds)
    (two / "002_b.mp4").rename(project / "moved too")
    encoded.names.clear()
    _in_place(project, seconds)
    assert encoded.names == []
    assert _names(two) == TWO
    assert _entries(two) == ["001_a.mp4", "002_b.mp4"]


def test_a_clip_deleted_in_review_stays_deleted_in_place(project, encoded, two):
    (two / "002_b.mp4").unlink()
    _once(encoded, lambda: _put(two / "001_a.mp4"))
    with pytest.raises(FileExistsError):
        _in_place(project)
    (two / "001_a.mp4").unlink()
    _in_place(project)
    assert _entries(two) == ["001_a.mp4"]


@pytest.mark.parametrize("known", [True, False], ids=["path_key-folds", "only-the-folder-does"])
def test_in_place_a_file_in_another_case_stops_every_run(
    project, blind, encoded, monkeypatch, two, known
):
    blind(two)
    if known:
        monkeypatch.setattr(config, "folds_case", lambda _folder: True)
    mine = two / "001_A.mp4"
    _once(encoded, lambda: ((two / "001_a.mp4").unlink(), write(mine, "something of mine")))
    for _ in range(3):
        with pytest.raises(FileExistsError, match=r"(?i)Cannot replace 001_a\.mp4"):
            _in_place(project)
        assert mine.read_text(encoding="utf-8") == "something of mine"
        assert "001_A.mp4" in _names(two)
    mine.rename(project / "moved")
    _in_place(project)
    assert encoded.names == ["001_a.mp4", "002_b.mp4"]
    assert _names(two) == TWO


@pytest.mark.parametrize("run", BOTH)
@pytest.mark.parametrize("also", [None, "001_a.mp4"])
def test_a_manifest_edited_during_the_run_is_the_users_and_stops_the_run(
    project, encoded, two, run, also
):
    """Not as Cutpoint recorded it: nothing in the folder is provably its own, so nothing is
    replaced; renamed as the error says, the folder is kept and nothing is encoded again."""
    if run == "extend":
        _other_clips(project)
        encoded.names.clear()
    manifest = two / "manifest.json"
    edited = json.dumps(json.loads(manifest.read_bytes()) | {"note": "mine"}) + "\n" * 50

    def edit():
        _put(manifest, edited)
        if also:
            _put(two / also)

    _once(encoded, edit)
    with pytest.raises(FileExistsError, match=rf"{NOT_OURS}.*Rename the folder"):
        BOTH[run](project)
    assert manifest.read_text(encoding="utf-8") == edited
    assert not also or (two / also).read_text(encoding="utf-8") == "something of mine"
    if run == "in place":  # its input is that folder
        return
    two.rename(project / "mine")
    BOTH[run](project)
    assert encoded.names == ["001_a.mp4", "002_b.mp4"]
    assert _names(two) == TWO
    assert json.loads((project / "mine" / "manifest.json").read_bytes())["note"] == "mine"


@pytest.mark.parametrize("run", BOTH)
def test_a_foreign_manifest_put_there_during_the_run_is_never_replaced(project, encoded, two, run):
    if run == "extend":
        _other_clips(project)
        encoded.names.clear()
    manifest = two / "manifest.json"
    own, own_stat = manifest.read_bytes(), manifest.stat()
    foreign = json.dumps({"generator": "other", "format": {}, "clips": []})
    _once(encoded, lambda: _put(manifest, foreign))
    with pytest.raises(FileExistsError, match=NOT_OURS):
        BOTH[run](project)
    with pytest.raises((FileExistsError, ValueError), match=r"manifest\.json"):
        BOTH[run](project)
    assert manifest.read_text(encoding="utf-8") == foreign
    manifest.write_bytes(own)  # Cutpoint's put back, with its time (as cp -p does)
    os.utime(manifest, ns=(own_stat.st_atime_ns, own_stat.st_mtime_ns))
    BOTH[run](project)
    assert encoded.names == ["001_a.mp4", "002_b.mp4"]
    assert _names(two) == TWO


def test_a_manifest_that_appears_where_there_was_none_stays_refused(project, encoded):
    out = project / "clips"
    write(out / "notes.txt", "notes")
    manifest = {"generator": planning.MANIFEST_GENERATOR, "clips": [{"file": "009_z.mp4"}]}
    # it looks like cutpoint's, but without the stamps Cutpoint writes
    _once(encoded, lambda: write(out / "manifest.json", json.dumps(manifest)))
    for _ in range(2):  # the second run is stopped before its export, as it was refused
        with pytest.raises(FileExistsError, match=rf"{NOT_OURS}|Cannot replace manifest\.json"):
            _clips(project)
        assert "009_z.mp4" in (out / "manifest.json").read_text(encoding="utf-8")
    (out / "manifest.json").rename(project / "moved")
    _clips(project)
    assert encoded.names == ["001_a.mp4"]


@pytest.mark.parametrize("finishes", [True, False])
def test_a_run_that_leaves_the_refused_file_alone_is_not_stopped(project, encoded, finishes):
    _moments(project, "a")
    _clips(project)
    out = project / "clips"
    mine = out / "002_b.mp4"
    _moments(project, "a", "b")
    _once(encoded, lambda: _put(mine))
    with pytest.raises(FileExistsError, match=r"Cannot replace 002_b\.mp4 in"):
        _clips(project)
    _moments(project, "a")
    encoded.names.clear()
    if finishes:
        _clips(project)
        assert encoded.names == []
        assert _entries(out) == ["001_a.mp4"]
    else:
        (folders.resume_path(out) / "001_a.mp4").unlink()
        encoded.on_call = _interrupt
        with pytest.raises(KeyboardInterrupt):
            _clips(project)
        encoded.on_call = None
    _moments(project, "a", "b")
    with pytest.raises(FileExistsError, match=r"Cannot replace 002_b\.mp4 .*Move"):
        _clips(project)
    assert mine.read_text(encoding="utf-8") == "something of mine"
    mine.rename(project / "moved")
    _clips(project)
    assert _entries(out) == ["001_a.mp4", "002_b.mp4"]


def test_a_run_without_the_clip_keeps_the_refused_file(project, encoded, two, caplog):
    """Its name is listed, but it is not as recorded: the user's, kept with the warning."""
    mine = two / "002_b.mp4"
    _once(encoded, lambda: _put(mine))
    with pytest.raises(FileExistsError):
        _clips(project)
    _moments(project, "a")
    _clips(project)
    assert mine.read_text(encoding="utf-8") == "something of mine"
    assert "Kept 002_b.mp4 in" in caplog.text and "so it is yours" in caplog.text
    assert _entries(two) == ["001_a.mp4"]


def test_a_drive_root_has_no_refused_names():
    assert folders.refused_names(Path(Path.cwd().anchor)) == []


@pytest.mark.parametrize("name", ["001_A.mp4", "001_A.srt", "Manifest.json"])
def test_a_file_in_another_case_added_where_path_key_folds_is_kept(
    project, blind, encoded, monkeypatch, name
):
    out = project / "clips"
    write(out / "notes.txt", "notes")
    blind(out)
    monkeypatch.setattr(config, "folds_case", lambda _folder: True)
    _once(encoded, lambda: write(out / name, "mine"))
    with pytest.raises(FileExistsError, match=_refused(name)):
        _clips(project)
    assert _files(out) == {name: b"mine", "notes.txt": b"notes"}
    assert (folders.resume_path(out) / "001_a.mp4").is_file()


def test_a_run_without_force_keeps_a_file_that_appears_too(project, encoded):
    out = project / "clips"
    out.mkdir()
    _once(encoded, lambda: write(out / "001_a.mp4", "mine"))
    seg = clips.Selection(segments=project / "seg.json")
    with pytest.raises(FileExistsError, match=r"Cannot replace 001_a\.mp4 in"):
        clips.export_clips(project, selection=seg)
    assert _files(out) == {"001_a.mp4": b"mine"}


@pytest.mark.parametrize("run", ["clips", "in place"])
def test_ordinary_runs_replace_their_own_clips(project, encoded, run):
    _clips(project)
    out = project / "clips"
    encoded.content = b"newer"
    _once(encoded, lambda: write(out / "notes.txt", "added meanwhile"))  # another name
    if run == "clips":
        _clips(project)
    else:
        extend.extend_clips(out, extend.Padding(1.0, 1.0), out_dir=out, force=True)
    files = _files(out)
    assert sorted(files) == ["001_a.mp4", "001_a.srt", "manifest.json", "notes.txt"]
    assert files["001_a.mp4"] == b"newer"
    _no_leftovers(project)


def test_an_mtime_the_file_system_rounds_is_no_change(tmp_path):
    f = write(tmp_path / "001_a.mp4", "old")
    os.utime(f, ns=(10**18 + 1, 10**18 + 1_234_567_890))
    stamp = folders.entry_stamp(f)
    os.utime(f, ns=(10**18, 10**18))
    assert not folders._changed(f, stamp)
    os.utime(f, ns=(10**18, 10**18 + 60 * 10**9))
    assert folders._changed(f, stamp)


# ------------------------------------------------- stopped or killed before the swap (#1938)
class Killed(BaseException):
    """Ends a run as a hard kill does: nothing is cleaned up after it."""


def _kill(m: pytest.MonkeyPatch) -> None:
    def dead(*_a, **_kw):
        raise Killed

    m.setattr(folders, "_keep_for_resume", dead)
    m.setattr(folders, "_roll_back", dead)
    m.setattr(folders.shutil, "rmtree", dead)
    raise Killed


def _fail(_m: pytest.MonkeyPatch) -> None:
    raise OSError("the encoder failed")


def _ctrl_c(_m: pytest.MonkeyPatch) -> None:
    raise KeyboardInterrupt


STOPS = {"ctrl+c": _ctrl_c, "error": _fail, "killed": _kill}


def _stopped(encoded, go, stop: str, after: int = 0, action=lambda: None) -> None:
    """Run ``go``, do ``action`` while it encodes and end it after ``after`` finished clips."""
    count = []
    with pytest.MonkeyPatch.context() as m:

        def on_call(_bound):
            if not count:
                action()
            if len(count) == after:
                encoded.names.pop()  # this one is not encoded
                STOPS[stop](m)
            count.append(1)

        encoded.on_call = on_call
        with pytest.raises((KeyboardInterrupt, OSError, Killed)):
            go()
        encoded.on_call = None


@pytest.mark.parametrize("run", BOTH)
@pytest.mark.parametrize("name", TWO[:4])
@pytest.mark.parametrize("stop", STOPS)
@pytest.mark.parametrize("after", [0, 1], ids=["no-clip-finished", "one-finished"])
def test_a_file_swapped_during_a_stopped_run_stops_the_next_ones(
    project, encoded, two, run, name, stop, after
):
    if run == "extend":
        _other_clips(project)
        encoded.names.clear()
    _stopped(encoded, lambda: BOTH[run](project), stop, after, lambda: _put(two / name))
    if name.endswith(".srt"):
        _srt_of_mine_kept(two, name, lambda: BOTH[run](project))
        assert encoded.names == ["001_a.mp4", "002_b.mp4"]  # each clip once
        return
    for _ in range(2):
        with pytest.raises(FileExistsError, match=rf"Cannot replace {re.escape(name)} .*Move"):
            BOTH[run](project)
        assert (two / name).read_text(encoding="utf-8") == "something of mine"
    (two / name).rename(project / "moved")
    BOTH[run](project)
    assert encoded.names == ["001_a.mp4", "002_b.mp4"]  # each clip once
    assert _names(two) == TWO
    assert _entries(two) == ["001_a.mp4", "002_b.mp4"]
    assert (project / "moved").read_text(encoding="utf-8") == "something of mine"
    assert not folders.resume_path(two).exists()
    _no_leftovers(project)


@pytest.mark.parametrize("run", BOTH)
@pytest.mark.parametrize("stop", STOPS)
def test_a_stopped_run_without_a_swap_leaves_nothing_behind(project, encoded, two, run, stop):
    if run == "extend":
        _other_clips(project)
    before = _names(project)
    _stopped(encoded, lambda: BOTH[run](project), stop)
    folders.recover_swap(two)  # after a kill: what the next run does first
    assert [n for n in _names(project) if "lock" not in n] == before
    BOTH[run](project)
    assert _names(two) == TWO


def test_a_file_swapped_after_the_run_was_stopped_is_kept(project, encoded, two):
    """Not as Cutpoint recorded it, so it is the user's (it was replaced before step 3)."""
    _stopped(encoded, lambda: _clips(project), "ctrl+c", 1)
    _put(two / "001_a.mp4")
    with pytest.raises(FileExistsError, match=r"001_a\.mp4.*it is yours"):
        _clips(project)
    assert (two / "001_a.mp4").read_text(encoding="utf-8") == "something of mine"


@pytest.mark.parametrize("stop", STOPS)
def test_a_run_stopped_before_its_first_clip_keeps_the_older_finished_clips(
    project, encoded, two, monkeypatch, stop
):
    """Stopped while it measures loudness or color: it did not take them over yet."""
    _stopped(encoded, lambda: _clips(project), "ctrl+c", 1, lambda: _put(two / "002_b.mp4"))
    (two / "002_b.mp4").rename(project / "moved")
    with monkeypatch.context() as m:

        def level(*_a):
            _put(two / "001_a.mp4")
            STOPS[stop](m)

        m.setattr(clips, "_level_and_grade", level)
        with pytest.raises((KeyboardInterrupt, OSError, Killed)):
            _clips(project)
    with pytest.raises(FileExistsError, match=r"Cannot replace 001_a\.mp4 .*Move"):
        _clips(project)
    assert folders.refused_names(two) == ["001_a.mp4", "002_b.mp4"]
    (two / "001_a.mp4").rename(project / "moved too")
    _in_place(project, 0.5)  # another plan, and both clips are still the folder's
    assert _entries(two) == ["001_a.mp4", "002_b.mp4"]
    assert not folders.resume_path(two).exists()


@pytest.mark.parametrize("stop", STOPS)
def test_a_stopped_run_with_another_plan_passes_the_name_on(project, encoded, two, stop):
    mine = two / "001_a.mp4"
    _stopped(encoded, lambda: _clips(project), stop, 0, lambda: _put(mine))
    mine.rename(project / "moved")
    _moments(project, "b")
    _stopped(encoded, lambda: _clips(project), stop)
    (project / "moved").rename(mine)
    _moments(project, "a", "b")
    with pytest.raises(FileExistsError, match=r"Cannot replace 001_a\.mp4 .*Move"):
        _clips(project)
    assert mine.read_text(encoding="utf-8") == "something of mine"


@pytest.mark.parametrize("run", BOTH)
@pytest.mark.parametrize("stop", STOPS)
def test_a_manifest_edited_during_a_stopped_run_stops_the_next_one(
    project, encoded, two, run, stop
):
    if run == "extend":
        _other_clips(project)
        encoded.names.clear()
    manifest = two / "manifest.json"
    edited = json.dumps(json.loads(manifest.read_bytes()) | {"note": "mine"}) + "\n" * 50
    _stopped(encoded, lambda: BOTH[run](project), stop, 1, lambda: _put(manifest, edited))
    with pytest.raises(FileExistsError, match=NOT_OURS):
        BOTH[run](project)
    assert manifest.read_text(encoding="utf-8") == edited
    assert _names(two) == TWO


@pytest.mark.parametrize("stop", STOPS)
def test_a_folder_of_clips_put_there_during_a_stopped_run_is_kept(project, encoded, stop):
    """Copied in with new times, its manifest.json is not as recorded: nothing there is
    provably Cutpoint's. (A copy that keeps the times, cp -p, is Cutpoint's by the rule.)"""
    out = project / "clips"
    write(out / "notes.txt", "notes")

    def put():
        write(out / "009_z.mp4", "mine")
        _listed(out, "009_z.mp4")
        manifest = out / "manifest.json"
        os.utime(manifest, ns=(0, manifest.stat().st_mtime_ns + 6_000_000_000))

    _stopped(encoded, lambda: _clips(project), stop, 0, put)
    with pytest.raises(FileExistsError, match=NOT_OURS):
        _clips(project)
    (out / "manifest.json").rename(project / "moved")
    _clips(project)
    assert (out / "009_z.mp4").read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize("stop", STOPS)
def test_a_file_with_the_name_of_a_clip_deleted_in_review_is_kept(project, encoded, two, stop):
    """Still listed, it would pass for that clip; once moved, the clip stays deleted."""
    mine = two / "002_b.mp4"
    mine.unlink()
    _stopped(encoded, lambda: _in_place(project), stop, 0, lambda: _put(mine))
    for _ in range(2):
        with pytest.raises(FileExistsError, match=r"Cannot replace 002_b\.mp4 .*Move"):
            _in_place(project)
    mine.rename(project / "moved")
    _stopped(encoded, lambda: _in_place(project), stop)  # passed on
    _in_place(project)
    assert _entries(two) == ["001_a.mp4"]


def _finished(project: Path) -> set[str]:
    """The clips a hidden folder of ``clips`` both lists and holds."""
    names = set()
    for f in project.glob(".clips.cutpoint-*/resume.json"):
        listed = json.loads(f.read_bytes()).get("clips", {})
        names |= {n for n in listed if (f.parent / n).is_file()}
    return names


@pytest.mark.parametrize("run", BOTH)
@pytest.mark.parametrize("older", [False, True], ids=["fresh", "takes-clips-over"])
def test_a_kill_at_any_step_never_refuses_cutpoints_own_files(project, encoded, two, run, older):
    """Each file operation of the run in turn: the next run works and encodes no finished clip."""
    if run == "extend":
        _other_clips(project)
    srt, steps = two / "001_a.srt", 0
    while True:
        for f in two.iterdir():  # else the new clips have the size and time of the old ones
            os.utime(f, ns=(10**18, 10**18))
        stamp_manifest(two)  # as recorded again: still Cutpoint's
        if older:
            # a file of the user's was in the way, and was moved: its name is passed on
            _stopped(encoded, lambda: BOTH[run](project), "ctrl+c", 1, lambda: _put(srt))
            srt.replace(project / "moved")
        done = [0]
        with pytest.MonkeyPatch.context() as m:

            def counted(real, m=m, done=done, last=steps + 1):
                def call(*a, **kw):
                    done[0] += 1
                    if done[0] == last:
                        _kill(m)
                    return real(*a, **kw)

                return call

            for op in ("replace", "rename", "unlink", "mkdir", "rmdir"):
                m.setattr(Path, op, counted(getattr(Path, op)))
            m.setattr(movefile, "_rename_new", counted(movefile._rename_new))
            m.setattr(folders.shutil, "rmtree", counted(shutil.rmtree))
            try:
                BOTH[run](project)
                break
            except Killed:
                pass
        finished = _finished(project)
        encoded.names.clear()
        BOTH[run](project)
        assert not finished & set(encoded.names), steps
        assert _names(two) == TWO
        assert _entries(two) == ["001_a.mp4", "002_b.mp4"]
        assert not folders.resume_path(two).exists()
        _no_leftovers(project)
        steps += 1
    assert steps > 15


@pytest.mark.parametrize(
    "planned", [None, 5, ["001_a.mp4"], {"001_a.mp4": "x", "../x": None, "002_b.mp4": [1, 2, "3"]}]
)
def test_an_unreadable_plan_in_the_record_does_not_stop_the_run(project, encoded, two, planned):
    tmp = folders.staging_path(two)
    write(tmp / folders.RESUME_FILE, json.dumps({"planned": planned}))
    _clips(project)
    assert _names(two) == TWO


def test_a_locked_record_is_not_taken_for_an_empty_one(project, encoded, two, monkeypatch):
    """Windows: finished clips are never deleted because their record cannot be read."""
    monkeypatch.setattr(folders.cache.time, "sleep", lambda _s: None)
    _stopped(encoded, lambda: _clips(project), "killed", 1)
    tmp = folders.staging_path(two)
    real = Path.read_bytes

    def locked(self):
        if self == tmp / folders.RESUME_FILE:
            raise PermissionError(13, "locked")
        return real(self)

    with monkeypatch.context() as m:
        m.setattr(Path, "read_bytes", locked)
        with pytest.raises(PermissionError):
            _clips(project)
    encoded.names.clear()
    _clips(project)
    assert encoded.names == ["002_b.mp4"]


# ------------------------------------------------------------ direct export, no swap (#1938)
@pytest.fixture
def direct(project, monkeypatch) -> Path:
    """An empty clips folder that nothing can be renamed into (a bind mount)."""
    out = project / "clips"
    out.mkdir()
    real = Path.rename

    def rename(self, target):
        if self.name == folders._SWAP_PROBE:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    return out


@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("name", ["001_a.mp4", "manifest.json"])
def test_a_direct_export_does_not_overwrite_what_appears(project, encoded, direct, run, name):
    if run == "extend":
        _other_clips(project)
    _once(encoded, lambda: write(direct / name, "mine"))
    said = rf"Cannot replace {re.escape(name)} in .* the clips already exported out of the folder"
    with pytest.raises(FileExistsError, match=said):
        RUNS[run](project)
    assert (direct / name).read_text(encoding="utf-8") == "mine"
    for f in list(direct.iterdir()):  # what the error says to do
        f.rename(project / f"moved {f.name}")
    RUNS[run](project)
    assert (direct / "001_a.mp4").read_bytes() == b"new"
    assert not folders.part_path(direct / "001_a.mp4").exists()
    assert folders._DIRECT == {}


@pytest.mark.parametrize("run", RUNS)
def test_a_direct_export_keeps_subtitles_that_appear_and_goes_on(project, encoded, direct, run):
    if run == "extend":
        _other_clips(project)
    _once(encoded, lambda: write(direct / "001_a.srt", "mine"))
    RUNS[run](project)
    files = _files(direct)
    assert files["001_a.srt"] == b"mine" and files["001_a.mp4"] == b"new"
    assert "srt" not in json.loads(files["manifest.json"])["clips"][0]


def test_a_direct_export_writes_its_own_names_again(project, encoded, direct):
    """A clip written twice by the run itself is no file of the user's."""
    with folders.staged_dir(direct, direct_if_empty=True) as work:
        assert work == direct
        for text in ("one", "two"):
            with folders.atomic_output(work / "001_a.mp4") as part:
                write(part, text)
    assert _files(direct) == {"001_a.mp4": b"two"}
