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
import unicodedata
from pathlib import Path

import pytest

import test_case_blind_folder
from conftest import write
from cutpoint import clips, config, extend, folders, planning
from export_helpers import install_fake_export
from test_case_blind_folder import (
    RUNS,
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
    """The faked encoder, writing through the real atomic_output; ``.names``: what it encoded."""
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
    with pytest.raises(FileExistsError, match=r"manifest\.json may not be one cutpoint wrote"):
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
    with pytest.raises(FileExistsError, match=rf"Cannot replace {re.escape(name)} in"):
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
    with pytest.raises(FileExistsError, match=rf"Cannot replace {re.escape(name)} in"):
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
    with pytest.raises(FileExistsError, match=rf"Cannot replace {re.escape(name)} in"):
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
    for _ in range(3):
        with pytest.raises(FileExistsError, match=rf"Cannot replace {re.escape(name)} .*Move"):
            _clips(project)
        assert mine.read_text(encoding="utf-8") == "something of mine"
    assert encoded.names == ["001_a.mp4"]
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
    for _ in range(2):
        with pytest.raises(FileExistsError, match=rf"Cannot replace {re.escape(name)} .*Move"):
            _clips(project)
        assert mine.read_text(encoding="utf-8") == "something of mine, edited and longer"
    assert encoded.names == ["001_a.mp4"]


@pytest.mark.parametrize("name", ["001_A.mp4", "001_A.srt", "Manifest.json"])
def test_a_file_in_another_case_added_where_path_key_folds_is_kept(
    project, blind, encoded, monkeypatch, name
):
    out = project / "clips"
    write(out / "notes.txt", "notes")
    blind(out)
    monkeypatch.setattr(config, "folds_case", lambda _folder: True)
    _once(encoded, lambda: write(out / name, "mine"))
    with pytest.raises(FileExistsError, match=rf"Cannot replace {re.escape(name)} in"):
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
