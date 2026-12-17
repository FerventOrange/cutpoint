"""Folders that ignore case while ``config.folds_case`` says they do not (#1930): some network
and FUSE mounts give each spelling of a name its own inode number.

Simulated below ``Path``, in ``os``: a name in such a folder is found in any case, a listing has
only the spelling on disk, and another spelling has another inode number. Planning and swap are
the real code; only the encoder is faked.
"""

from __future__ import annotations

import builtins
import errno
import io
import json
import os
import re
import sys
import unicodedata
from collections.abc import Callable
from pathlib import Path

import pytest

from conftest import media_info, stamp_manifest, write
from cutpoint import clips, config, extend, folders, movefile, planning, reset_state, sources
from export_helpers import install_fake_export

WORDS = [{"start": 101.0, "end": 101.4, "word": "hello"}]


@pytest.fixture
def blind(tmp_path, monkeypatch):
    """Call with a folder to make it ignore case (``fold``: what else it ignores) with an inode
    number per spelling."""
    if sys.platform == "win32":
        pytest.skip("path_key always folds on Windows")
    probe = write(tmp_path / ".case-probe")
    if (tmp_path / ".CASE-PROBE").exists():
        pytest.skip("needs a case-sensitive file system")
    probe.unlink()
    roots: dict[str, Callable[[str], str]] = {}
    real_lexists = os.path.lexists
    real_scandir = os.scandir
    real = {n: getattr(os, n) for n in ("stat", "lstat", "unlink", "replace", "rename")}
    real_open = io.open
    inside: list[int] = []  # os.path.lexists itself calls os.lstat

    def actual(path):
        if not isinstance(path, str | os.PathLike) or inside:
            return path
        folder, name = os.path.split(Path(path).absolute())
        if folder not in roots:
            return path
        inside.append(1)
        try:
            if real_lexists(path):
                return path
            fold = roots[folder]
            with real_scandir(folder) as entries:
                return next((e.path for e in entries if fold(e.name) == fold(name)), path)
        finally:
            inside.pop()

    def look_up(name):
        def call(path, *a, **k):
            found = actual(path)
            st = real[name](found, *a, **k)
            if found is path:
                return st
            cls, (fields, extra) = st.__reduce__()
            ino = int.from_bytes(Path(path).name.encode()[-7:], "big")
            return cls((fields[0], ino, *fields[2:]), extra)

        return call

    def move(name):
        def call(src, dst, **k):
            src, variant = actual(src), actual(dst)
            if variant is not dst and os.fspath(variant) != os.fspath(src):
                real["unlink"](variant)
            return real[name](src, dst, **k)

        return call

    def opened(file, *a, **k):
        return real_open(actual(file), *a, **k)

    def rename_new(src, dst):  # move_new's rename, which refuses a taken name in any spelling
        src, taken = actual(src), actual(dst)
        if real_lexists(taken) and os.fspath(taken) != os.fspath(src):
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), os.fspath(dst))
        real["rename"](src, dst)

    monkeypatch.setattr(os, "stat", look_up("stat"))
    monkeypatch.setattr(os, "lstat", look_up("lstat"))
    monkeypatch.setattr(os, "unlink", lambda p, **k: real["unlink"](actual(p), **k))
    monkeypatch.setattr(os, "replace", move("replace"))
    monkeypatch.setattr(os, "rename", move("rename"))
    monkeypatch.setattr(movefile, "_rename_new", rename_new)
    monkeypatch.setattr(io, "open", opened)
    monkeypatch.setattr(builtins, "open", opened)

    def make(folder: Path, fold=str.lower) -> None:
        roots[str(folder.absolute())] = fold
        reset_state()

    return make


@pytest.fixture
def project(home, monkeypatch) -> Path:
    """A project with one moment, cut into ``001_a.mp4`` and ``001_a.srt``."""
    project = home / "projects" / "p"
    src = write(project / "src.mp4", b"x")
    write(
        project / "seg.json",
        json.dumps([{"source": str(src), "start": 100.0, "end": 104.0, "label": "a",
                     "speech_aware": False, "smart_tail": False}]),
    )  # fmt: skip
    for module in (clips, extend):
        monkeypatch.setattr(module, "probe", lambda p: media_info(p, 200.0))
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: WORDS)
    monkeypatch.setattr(sources, "readable_range", lambda _src, _t, d: (0.0, d))
    return project


@pytest.fixture
def encoded(monkeypatch):
    return install_fake_export(monkeypatch, clips, extend)


def _clips(project: Path) -> None:
    seg = clips.Selection(segments=project / "seg.json")
    clips.export_clips(project, selection=seg, force=True)


def _other_clips(project: Path) -> Path:
    other = project / "other"
    if not other.exists():
        seg = clips.Selection(segments=project / "seg.json")
        clips.export_clips(project, selection=seg, out_dir=other)
    return other


def _extend_into(project: Path) -> None:
    """``extend`` of another folder's clips into ``clips``."""
    other = _other_clips(project)
    extend.extend_clips(other, extend.Padding(1.0, 1.0), out_dir=project / "clips", force=True)


RUNS = {"clips": _clips, "extend": _extend_into}


def _listed(out: Path, *names: str) -> None:
    """A manifest.json of cutpoint's that names the clips ``names`` and their .srt."""
    entries = [{"file": n, "srt": n.replace(".mp4", ".srt")} for n in names]
    manifest = {"generator": planning.MANIFEST_GENERATOR, "clips": entries}
    write(out / "manifest.json", json.dumps(manifest))
    stamp_manifest(out)  # the files there now are Cutpoint's


def _files(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


def _no_leftovers(project: Path) -> None:
    assert not [p.name for p in project.iterdir() if p.name.endswith(("-tmp", "-bak"))]


def test_the_simulated_folder_fools_the_probe(tmp_path, blind):
    write(tmp_path / "d" / "001_A.mp4", "mine")
    blind(tmp_path / "d")
    assert (tmp_path / "d" / "001_a.mp4").read_text(encoding="utf-8") == "mine"
    assert config.folds_case(tmp_path / "d") is False


@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("manifest", [True, False])
def test_an_unlisted_clip_in_another_case_stops_the_run(project, blind, encoded, run, manifest):
    out = project / "clips"
    write(out / "001_A.mp4", "mine")
    if manifest:
        _listed(out, "002_b.mp4")
    blind(out)
    if run == "extend":
        _other_clips(project)
    before = _files(out)
    encoded.on_call = lambda _b: pytest.fail("nothing may be exported")
    # the file system finds it under the run's spelling, which is named
    with pytest.raises(FileExistsError, match=r"(?i)Cannot replace 001_A\.mp4 in"):
        RUNS[run](project)
    assert _files(out) == before
    _no_leftovers(project)


@pytest.mark.parametrize("run", RUNS)
def test_unlisted_subtitles_in_another_case_are_kept(project, blind, encoded, run):
    out = project / "clips"
    write(out / "001_A.srt", "mine")
    _listed(out, "002_b.mp4")
    blind(out)
    RUNS[run](project)
    files = _files(out)
    assert sorted(files) == ["001_A.srt", "001_a.mp4", "manifest.json"]
    assert files["001_A.srt"] == b"mine" and files["001_a.mp4"] == b"new"
    _no_leftovers(project)


def test_another_manifest_spelling_that_cannot_be_read_is_kept(project, blind, encoded):
    out = project / "clips"
    write(out / "Manifest.json", "my notes")
    blind(out)
    with pytest.raises(FileExistsError, match="Cutpoint cannot tell that they are its own"):
        _clips(project)
    assert _files(out) == {"Manifest.json": b"my notes"}


def test_a_folder_in_the_way_is_kept(project, blind, encoded):
    out = project / "clips"
    write(out / "001_A.mp4" / "mine.txt", "mine")
    _listed(out, "001_a.mp4")  # even with the new name listed
    blind(out)
    with pytest.raises(FileExistsError, match=r"(?i)001_A\.mp4"):
        _clips(project)
    assert (out / "001_A.mp4" / "mine.txt").read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("listed", ["001_A.mp4", "001_a.mp4"])
def test_cutpoints_own_clip_in_another_case_is_replaced(project, blind, encoded, run, listed):
    """Relabelled since (listed as on disk), or renamed in case only during review."""
    out = project / "clips"
    write(out / "001_A.mp4", "old")
    write(out / "001_A.srt", "old")
    blind(out)
    _listed(out, listed)  # stamped as the folder shows them
    RUNS[run](project)
    files = _files(out)
    assert sorted(files) == ["001_a.mp4", "001_a.srt", "manifest.json"]
    assert files["001_a.mp4"] == b"new" and b"hello" in files["001_a.srt"]
    _no_leftovers(project)


@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("name", ["001_A.mp4", "001_A.srt", "Manifest.json"])
def test_a_file_put_there_while_the_run_encodes_is_kept(project, blind, encoded, run, name):
    """The last check, at the swap: nothing was moved yet."""
    out = project / "clips"
    write(out / "002_b.mp4", "old")
    _listed(out, "002_b.mp4")
    if name == "Manifest.json":  # else the folder has a manifest.json already
        (out / "manifest.json").unlink()
    blind(out)
    if run == "extend":
        _other_clips(project)
    before = _files(out)
    encoded.on_call = lambda _b: write(out / name, "mine")
    # the swap names the new file's spelling; a manifest of the user's: the whole folder
    why = "cannot tell that they are its own" if name == "Manifest.json" else re.escape(name)
    with pytest.raises(FileExistsError, match=f"(?i){why}"):
        RUNS[run](project)
    assert _files(out) == {**before, name: b"mine"}
    _no_leftovers(project)


@pytest.mark.parametrize("siblings", [True, False], ids=["backup-folds", "backup-does-not"])
@pytest.mark.parametrize("nth", range(1, 6))  # the journal, two out, two in
def test_a_failed_swap_puts_the_original_in_another_case_back(
    project, blind, monkeypatch, siblings, nth
):
    """Rolled back, the original is not then deleted as a new-only file, and no new clip is
    lost."""
    dst, new = project / "clips", project / "staged"
    write(dst / "001_A.mp4", "old")
    folders.save_manifest(dst, {"clips": [{"file": "001_A.mp4"}]})
    old_manifest = (dst / "manifest.json").read_bytes()
    write(new / "001_a.mp4", "new")
    write(new / "manifest.json", "new manifest")
    blind(dst)
    if siblings:
        blind(folders.backup_path(dst))
    real = folders.cache.retry_locked
    calls: list[str] = []

    def failing(op, path, action, locked=None):
        if action in ("replace", "move"):
            calls.append(path.name)
            if len(calls) == nth:
                raise PermissionError("locked")
        return real(op, path, action, locked)

    monkeypatch.setattr(folders.cache, "retry_locked", failing)
    with pytest.raises(PermissionError):
        folders.swap_in(new, dst, ["001_A.mp4", "manifest.json"])
    assert {n.lower(): b for n, b in _files(dst).items()} == {
        "001_a.mp4": b"old",
        "manifest.json": old_manifest,
    }
    assert _files(new) == {"001_a.mp4": b"new", "manifest.json": b"new manifest"}
    _no_leftovers(project)


def test_recovery_leaves_an_original_that_never_left_beside_its_other_case(project):
    """Two files on a case-sensitive disk, killed after one moved out, with an older resume
    folder: the other is not taken for a new clip that moved in."""
    dst = project / "clips"
    write(dst / "001_a.mp4", "old a")
    if (dst / "001_A.mp4").exists():
        pytest.skip("needs a case-sensitive file system")
    write(folders.resume_path(dst) / folders.RESUME_FILE, "{}")
    bak = folders.backup_path(dst)
    write(bak / "001_A.mp4", "old A")
    journal = {"old": ["001_A.mp4", "001_a.mp4"], "new": ["001_a.mp4"], "created": False}
    write(bak / folders._SWAP_JOURNAL, json.dumps(journal))
    folders.recover_swap(dst)
    assert _files(dst) == {"001_A.mp4": b"old A", "001_a.mp4": b"old a"}


def test_recovery_keeps_the_original_when_the_folder_no_longer_says_it_folds(
    project, blind, monkeypatch
):
    """The swap knew that the folder ignores case; after the kill it is empty and the next run
    gets "no": the original just put back is not deleted as a new file."""
    dst, new = project / "clips", project / "staged"
    write(dst / "001_A.mp4", "old")
    folders.save_manifest(dst, {"clips": [{"file": "001_A.mp4"}]})
    write(new / "001_a.mp4", "new")
    blind(dst)

    class Killed(BaseException):
        pass

    def killed(*_a):
        raise Killed

    with monkeypatch.context() as m:
        m.setattr(folders, "path_key", lambda p, _folder=None: p.lower())
        m.setattr(folders, "_roll_back", killed)
        real = folders.cache.retry_locked

        def retry(op, path, action, locked=None):
            if path.name == "001_a.mp4":  # the new clip moving in
                raise Killed
            return real(op, path, action, locked)

        m.setattr(folders.cache, "retry_locked", retry)
        with pytest.raises(Killed):
            folders.swap_in(new, dst, ["001_A.mp4"])
    assert [p.name for p in dst.iterdir()] == ["manifest.json"]
    folders.recover_swap(dst)
    assert [b for n, b in _files(dst).items() if n != "manifest.json"] == [b"old"]


def test_swap_in_moves_one_file_of_two_spellings_once(project, blind):
    """``old`` names it as 001_A, the folder lists 001_a."""
    dst, new = project / "clips", project / "staged"
    write(dst / "001_a.mp4", "old")
    folders.save_manifest(dst, {"clips": [{"file": "001_a.mp4"}]})
    write(new / "001_a.mp4", "new")
    blind(dst)
    folders.swap_in(new, dst, ["001_A.mp4"])
    assert _files(dst)["001_a.mp4"] == b"new" and len(_files(dst)) == 2
    _no_leftovers(project)


def test_a_source_in_another_case_is_named_as_one(project, blind, encoded):
    out = project / "clips"
    src = write(out / "001_A.mp4", "source")
    _listed(out, "001_A.mp4")
    blind(out)
    with pytest.raises(ValueError, match=r"001_A\.mp4: this run reads it as a source"):
        planning.replace_plan(out, ["001_a.mp4"], folders.file_keys(src))


def test_a_name_that_cannot_be_looked_up_stops_the_run(project, monkeypatch, encoded):
    out = project / "clips"
    write(out / "002_b.mp4", "old")
    _listed(out, "002_b.mp4")
    before = _files(out)
    real = Path.lstat

    def lstat(self):
        if self.name == "001_a.mp4":
            raise PermissionError(13, "Permission denied", str(self))
        return real(self)

    monkeypatch.setattr(Path, "lstat", lstat)
    encoded.on_call = lambda _b: pytest.fail("nothing may be exported")
    with pytest.raises(PermissionError, match=r"001_a\.mp4"):
        _clips(project)
    assert _files(out) == before


def test_a_found_name_like_no_listed_one_is_a_conflict(tmp_path, monkeypatch):
    out = tmp_path / "clips"
    write(out / "other.mp4", "mine")
    monkeypatch.setattr(Path, "lstat", lambda _self: os.stat_result([0] * 10))
    with pytest.raises(FileExistsError, match=r"001_a\.mp4"):
        planning.check_unlisted_clips(out, ["001_a.mp4"], ["001_a.mp4"])


def test_unicode_forms_the_folder_merges(tmp_path, blind):
    """A folder that merges composed and decomposed names but not case."""
    nfc, nfd = (unicodedata.normalize(f, "001_é.mp4") for f in ("NFC", "NFD"))
    out = tmp_path / "clips"
    write(out / nfd, "x")
    write(out / unicodedata.normalize("NFC", "001_É.mp4"), "another clip")
    blind(out, lambda n: unicodedata.normalize("NFC", n))
    with pytest.raises(FileExistsError) as err:  # the other case is listed, this file is not
        planning.check_unlisted_clips(out, [nfc], [unicodedata.normalize("NFC", "001_É.mp4")])
    assert f"Cannot replace {nfd} in" in str(err.value)
    planning.check_unlisted_clips(out, [nfc], [nfc])  # exported by cutpoint


@pytest.mark.parametrize("same_stat", [False, True])
def test_a_clip_in_another_case_beside_the_listed_one_in_another_form(tmp_path, blind, same_stat):
    """A folder that ignores case but keeps Unicode forms apart."""
    nfc, nfd = (unicodedata.normalize(f, "002_é.mp4") for f in ("NFC", "NFD"))
    upper = unicodedata.normalize("NFC", "002_É.mp4")
    out, new = tmp_path / "clips", tmp_path / "staged"
    for name, text, mtime in ((nfd, "old", 1), (upper, "own" if same_stat else "mine", 2)):
        os.utime(write(out / name, text), (1, 1 if same_stat else mtime))
    if len(_files(out)) != 2:
        pytest.skip("the file system merges the names")
    _listed(out, nfd)
    write(new / nfc, "new")
    blind(out)
    before = _files(out)
    with pytest.raises(FileExistsError, match=nfc):  # the spelling it writes
        planning.replace_plan(out, [nfc], set())
    with pytest.raises(FileExistsError, match=nfc):  # the swap names the spelling it writes
        folders.swap_in(new, out, [nfd])
    assert _files(out) == before
    if not same_stat:  # both are cutpoint's
        _listed(out, nfd, upper)
        assert {nfd, upper} <= {*planning.replace_plan(out, [nfc], set()).replace}


def test_cutpoints_own_clip_with_a_greek_final_sigma_is_replaced(tmp_path, blind):
    out, new = tmp_path / "clips", tmp_path / "staged"
    write(out / "001_οδος.mp4", "old")
    blind(out, str.casefold)
    _listed(out, "001_ΟΔΟΣ.mp4")  # stamped as the folder shows it
    write(new / "001_ΟΔΟΣ.mp4", "new")
    plan = planning.replace_plan(out, ["001_ΟΔΟΣ.mp4"], set())
    assert plan.replace == ["001_ΟΔΟΣ.mp4"]  # as listed: the file system finds it
    folders.swap_in(new, out, plan.replace)
    assert [n for n in _files(out) if n != "manifest.json"] == ["001_ΟΔΟΣ.mp4"]


def test_two_spellings_stay_two_files_on_a_case_sensitive_disk(project, blind, encoded):
    out = project / "clips"  # not made blind
    write(out / "001_A.mp4", "mine")
    write(out / "001_A.srt", "mine")
    write(out / "001_a.mp4", "old")
    _listed(out, "001_a.mp4")
    _clips(project)
    files = _files(out)
    assert sorted(files) == ["001_A.mp4", "001_A.srt", "001_a.mp4", "001_a.srt", "manifest.json"]
    assert files["001_A.mp4"] == files["001_A.srt"] == b"mine" and files["001_a.mp4"] == b"new"


def test_one_lookup_per_new_name_that_is_not_listed(tmp_path, monkeypatch):
    out = tmp_path / "clips"
    write(out / "001_a.mp4", "old")
    _listed(out, "001_a.mp4")
    asked: list[str] = []
    real = Path.lstat
    config.folds_case(out)  # its own look-ups are done once per folder
    monkeypatch.setattr(Path, "lstat", lambda self: asked.append(self.name) or real(self))
    planning.replace_plan(out, ["001_a.mp4", "002_b.mp4"], set())
    names = ["001_a.mp4", "001_a.srt", "002_b.mp4", "002_b.srt", "manifest.json"]
    assert sorted(set(asked)) == names  # no probing of other spellings
    assert len(asked) <= 4 * len(names)
