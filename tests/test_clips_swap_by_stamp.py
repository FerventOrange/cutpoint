"""A clips folder swap replaces or deletes only files whose size and mtime are as Cutpoint
recorded them (design of the clips folder rule, step 3). Cases 1-6 are the losses reproduced on
main ed88326e; each kill is simulated, so these run against any version of ``swap_in``: moves go
through ``Path.replace`` (older versions) or ``folders.move_new``."""

from __future__ import annotations

import errno
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from conftest import messages, write
from cutpoint import cache, folders, movefile
from cutpoint.errors import UserError

OLD = ("a.mp4", "b.mp4")
NEW = ("a.mp4", "b.mp4", "c.mp4")  # c.mp4: a name only the new run makes
MINE = b"MINE, the user's file" * 10


class _Kill(BaseException):
    """Stands in for taskkill /F: nothing after it runs, the folders stay as they are."""


@pytest.fixture
def dst(tmp_path) -> Path:
    """A clips folder an earlier run made, with stamps, and the staging folder of the next."""
    folder = tmp_path / "clips"
    for n in OLD:
        write(folder / n, f"old {n}")
    folders.save_manifest(folder, {"clips": [{"file": n} for n in OLD]})
    new = folders.staging_path(folder)
    for n in NEW:  # other sizes than the old ones: never the same stamp
        write(new / n, f"the new clip {n}")
    folders.save_manifest(new, {"clips": [{"file": n} for n in NEW]})
    cache.save_json(new / folders.RESUME_FILE, {"clips": {}})
    return folder


def _swap(dst: Path) -> None:
    folders.swap_in(folders.staging_path(dst), dst, [*OLD, "manifest.json"])


def _bak(dst: Path) -> Path:
    return folders.backup_path(dst)


def _on_move(monkeypatch, hook: Callable[[Path, Path], None]) -> None:
    """Call ``hook(src, dst)`` before each move of the swap (either way it moves)."""
    real_replace, real_move = Path.replace, getattr(folders, "move_new", None)

    def replace(self, target):
        hook(self, Path(target))
        return real_replace(self, target)

    def move(src, target):
        hook(Path(src), Path(target))
        assert real_move is not None
        return real_move(src, target)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(folders, "move_new", move, raising=False)


def _kill_at(monkeypatch, dst: Path, at: Callable[[Path, Path], bool]) -> None:
    """Run the swap until the move ``at(src, target)`` picks, then 'kill' it there: no
    rollback or clean-up runs."""
    dead: list[int] = []
    real_unlink = Path.unlink

    def hook(src: Path, target: Path) -> None:
        if dead or at(src, target):
            dead.append(1)
            raise _Kill

    def unlink(self, *a, **kw):
        if dead:
            raise _Kill
        return real_unlink(self, *a, **kw)

    with monkeypatch.context() as m:  # the process is gone afterwards: real calls again
        _on_move(m, hook)
        m.setattr(Path, "unlink", unlink)
        with pytest.raises(_Kill):
            _swap(dst)


def _moving_in(dst: Path, name: str) -> Callable[[Path, Path], bool]:
    return lambda src, target: src == folders.staging_path(dst) / name


def _swap_error(dst: Path) -> FileExistsError | None:
    try:
        _swap(dst)
    except FileExistsError as err:
        return err
    return None


def _recover(dst: Path) -> UserError | None:
    try:
        folders.recover_swap(dst)
    except UserError as err:
        return err
    return None


def _old_files_kept(dst: Path, names=OLD) -> None:
    """Each old clip is in the folder or in the backup, never lost."""
    for n in names:
        held = [f for f in (dst / n, _bak(dst) / n) if f.is_file()]
        assert any(f.read_text(encoding="utf-8") == f"old {n}" for f in held), n


def test_case1_restore_keeps_a_file_put_at_an_old_name_after_the_kill(dst, monkeypatch):
    """folders.py:423: killed after the old clips were moved aside; the user puts a file at
    an old clip's name; the next run's recovery put the old clip back over it."""
    _kill_at(monkeypatch, dst, _moving_in(dst, "a.mp4"))
    write(dst / "a.mp4", MINE)
    err = _recover(dst)
    assert (dst / "a.mp4").read_bytes() == MINE
    _old_files_kept(dst)
    assert (dst / "b.mp4").read_text(encoding="utf-8") == "old b.mp4"
    assert err is not None and "a.mp4" in str(err) and str(_bak(dst)) in str(err)
    # once the user moved theirs, the next run puts the old clip back
    (dst / "a.mp4").rename(dst.parent / "mine.mp4")
    folders.recover_swap(dst)
    assert (dst / "a.mp4").read_text(encoding="utf-8") == "old a.mp4"
    assert not _bak(dst).exists()


def test_case2_restore_keeps_a_file_put_at_a_new_only_name_after_the_kill(dst, monkeypatch):
    """folders.py:432: as case 1, at a name only the new run makes: deleted without a check."""
    _kill_at(monkeypatch, dst, _moving_in(dst, "c.mp4"))
    assert not (dst / "c.mp4").exists()
    write(dst / "c.mp4", MINE)
    assert _recover(dst) is None
    assert (dst / "c.mp4").read_bytes() == MINE
    for n in OLD:
        assert (dst / n).read_text(encoding="utf-8") == f"old {n}"
    assert not _bak(dst).exists()


def test_case3_a_new_clip_edited_after_the_kill_stays_in_the_folder(dst, monkeypatch):
    """folders.py:416: killed late in the swap; the user edits a new clip; the recovery moved
    the edit into the hidden resume folder, lost at the next --force."""
    _kill_at(monkeypatch, dst, _moving_in(dst, "manifest.json"))
    edited = (dst / "a.mp4").read_bytes() + b" trimmed by the user"
    (dst / "a.mp4").write_bytes(edited)
    err = _recover(dst)
    assert (dst / "a.mp4").read_bytes() == edited
    _old_files_kept(dst)
    assert err is not None and "a.mp4" in str(err)
    # the new clips that were not edited went back to the staging folder, for resume
    staged = folders.staging_path(dst)
    assert (staged / "b.mp4").read_text(encoding="utf-8") == "the new clip b.mp4"
    assert not (dst / "c.mp4").exists()


def test_case4_a_file_put_at_a_new_name_just_before_its_move_stays(dst, monkeypatch):
    """folders.py:834: a file with a new clip's name appears between the check and the move."""
    staged = folders.staging_path(dst) / "c.mp4"

    def hook(src: Path, _target: Path) -> None:
        if src == staged and not (dst / "c.mp4").exists():
            write(dst / "c.mp4", MINE)

    _on_move(monkeypatch, hook)
    err = _swap_error(dst)
    assert (dst / "c.mp4").read_bytes() == MINE
    assert err is not None and "c.mp4" in str(err)
    for n in OLD:
        assert (dst / n).read_text(encoding="utf-8") == f"old {n}"
    assert not _bak(dst).exists()
    assert (staged.parent / "c.mp4").read_text(encoding="utf-8") == "the new clip c.mp4"


@pytest.mark.parametrize("name", ["a.mp4", "manifest.json"])
def test_case5_a_file_saved_at_an_old_name_just_before_it_is_moved_aside_stays(
    dst, monkeypatch, name
):
    """folders.py:859: a listed clip or the manifest is saved between the check and its move
    aside; the backup folder was then deleted whole."""

    def hook(src: Path, target: Path) -> None:
        if src == dst / name and target.parent == _bak(dst) and src.read_bytes() != MINE:
            write(src, MINE)

    _on_move(monkeypatch, hook)
    err = _swap_error(dst)
    assert (dst / name).read_bytes() == MINE
    assert err is not None and "Cannot replace" in str(err)
    assert not _bak(dst).exists()


def test_case5_a_file_saved_at_an_old_only_name_stays_and_the_swap_goes_on(
    tmp_path, monkeypatch, caplog
):
    """As case 5, at an old clip's name the new run does not write: it stays, as the user's."""
    dst = tmp_path / "clips"
    for n in ("a.mp4", "d.mp4"):
        write(dst / n, f"old {n}")
    folders.save_manifest(dst, {"clips": [{"file": n} for n in ("a.mp4", "d.mp4")]})
    new = folders.staging_path(dst)
    write(new / "a.mp4", "the new clip a.mp4")
    folders.save_manifest(new, {"clips": [{"file": "a.mp4"}]})

    def hook(src: Path, target: Path) -> None:
        if src == dst / "d.mp4" and target.parent == _bak(dst) and src.read_bytes() != MINE:
            write(src, MINE)

    _on_move(monkeypatch, hook)
    folders.swap_in(new, dst, ["a.mp4", "d.mp4", "manifest.json"])
    assert (dst / "d.mp4").read_bytes() == MINE
    assert (dst / "a.mp4").read_text(encoding="utf-8") == "the new clip a.mp4"
    assert not _bak(dst).exists() and not new.exists()
    assert any("d.mp4" in m for m in messages(caplog))


@pytest.mark.skipif(sys.platform == "win32", reason="an open file cannot be moved on Windows")
@pytest.mark.parametrize("replaced", [True, False], ids=["new-name", "old-only-name"])
def test_case6_an_old_clip_saved_by_an_editor_after_it_was_moved_aside_stays(
    tmp_path, monkeypatch, caplog, replaced
):
    """folders.py:859: an editor still has an old clip open and saves after it was moved
    aside (Linux): the backup folder was deleted whole."""
    dst = tmp_path / "clips"
    for n in OLD:
        write(dst / n, f"old {n}")
    folders.save_manifest(dst, {"clips": [{"file": n} for n in OLD]})
    new = folders.staging_path(dst)
    writes = ("a.mp4", "b.mp4") if replaced else ("b.mp4",)
    for n in writes:
        write(new / n, f"the new clip {n}")
    folders.save_manifest(new, {"clips": [{"file": n} for n in writes]})
    editor = (dst / "a.mp4").open("r+b")
    saved = b"saved by the editor" * 5

    def hook(src: Path, _target: Path) -> None:
        if src.parent == new and not editor.closed:  # every old file is aside by now
            editor.seek(0)
            editor.write(saved)
            editor.close()

    _on_move(monkeypatch, hook)
    try:
        folders.swap_in(new, dst, [*OLD, "manifest.json"])
    finally:
        editor.close()
    if replaced:  # the new clip has the name: the edit waits in the backup, named
        assert (dst / "a.mp4").read_text(encoding="utf-8") == "the new clip a.mp4"
        assert (_bak(dst) / "a.mp4").read_bytes() == saved
        assert any("a.mp4" in m and str(_bak(dst)) in m for m in messages(caplog))
    else:  # put back where it was
        assert (dst / "a.mp4").read_bytes() == saved
        assert not _bak(dst).exists()
    assert (dst / "b.mp4").read_text(encoding="utf-8") == "the new clip b.mp4"


# --- beyond the six cases: the journal, an older version's journal, old manifests


def test_swap_replaces_cutpoints_files_and_leaves_no_hidden_folder(dst):
    _swap(dst)
    for n in NEW:
        assert (dst / n).read_text(encoding="utf-8") == f"the new clip {n}"
    assert json.loads((dst / "manifest.json").read_text(encoding="utf-8"))["stamp"]
    assert not _bak(dst).exists() and not folders.staging_path(dst).exists()


@pytest.mark.parametrize("why", ["no-stamps", "edited"])
def test_a_manifest_that_is_not_as_recorded_stops_the_swap_and_changes_nothing(dst, why):
    """Section 3 of the design: nothing in such a folder is provably Cutpoint's, so --force
    replaces and deletes nothing there, and stops rather than add clips beside."""
    path = dst / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if why == "no-stamps":  # as an older version wrote it
        path.write_text(json.dumps({"clips": [{"file": n} for n in OLD]}), encoding="utf-8")
    else:
        path.write_text(json.dumps(data | {"note": "mine"}), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in dst.iterdir()}
    with pytest.raises(FileExistsError, match="cannot tell that they are its own"):
        _swap(dst)
    assert {p.name: p.read_bytes() for p in dst.iterdir()} == before
    assert not _bak(dst).exists()


def test_a_trimmed_clip_at_a_new_name_stops_the_swap(dst):
    (dst / "b.mp4").write_text("old b.mp4, trimmed", encoding="utf-8")
    with pytest.raises(FileExistsError, match=r"b\.mp4.*it is yours"):
        _swap(dst)
    assert (dst / "b.mp4").read_text(encoding="utf-8") == "old b.mp4, trimmed"
    rec = json.loads((folders.staging_path(dst) / folders.RESUME_FILE).read_text("utf-8"))
    assert rec["complete"] is True  # every clip was finished: the next run takes them over


def test_a_journal_marked_done_deletes_only_what_is_as_recorded(dst, monkeypatch):
    """Killed after the journal was marked done: the next run finishes the deleting."""
    real = folders._finish
    monkeypatch.setattr(folders, "_finish", lambda *a: (_ for _ in ()).throw(_Kill))
    with pytest.raises(_Kill):
        _swap(dst)
    monkeypatch.setattr(folders, "_finish", real)
    bak = _bak(dst)
    (bak / "b.mp4").write_bytes(MINE)  # changed in the backup: the user's now
    write(bak / "notes.txt", "mine too")
    folders.recover_swap(dst)
    assert not (bak / "a.mp4").exists()
    assert (dst / "b.mp4").read_text(encoding="utf-8") == "the new clip b.mp4"
    assert (bak / "b.mp4").read_bytes() == MINE  # its name is taken: it waits there
    assert (bak / "notes.txt").read_text(encoding="utf-8") == "mine too"
    # the folder is kept, so no swap starts until the user has moved them
    with (
        pytest.raises(FileExistsError, match="Move what you want to keep"),
        folders.staged_dir(dst),
    ):
        pass


def test_a_backup_without_a_journal_is_never_deleted_whole(dst, caplog):
    """folders.py:470 deleted a backup folder without a journal whole."""
    bak = _bak(dst)
    write(bak / "a.mp4", MINE)
    folders.recover_swap(dst)
    assert (bak / "a.mp4").read_bytes() == MINE
    assert any(str(bak) in m and "a.mp4" in m for m in messages(caplog))
    bak.joinpath("a.mp4").unlink()
    folders.recover_swap(dst)  # an empty one goes
    assert not bak.exists()


def test_an_older_versions_journal_puts_back_what_fits_and_deletes_nothing(dst):
    """An interrupted swap of the previous version: names only, so nothing it names is
    provably Cutpoint's. The new a.mp4 had been moved in, the new c.mp4 too."""
    bak = _bak(dst)
    bak.mkdir()
    for n in (*OLD, "manifest.json"):
        (dst / n).replace(bak / n)
    write(dst / "a.mp4", "the new clip a.mp4")
    write(dst / "c.mp4", "the new clip c.mp4")
    journal = {"old": ["manifest.json", *OLD], "new": [*NEW, "manifest.json"], "created": False}
    write(bak / folders._SWAP_JOURNAL, json.dumps(journal))
    err = _recover(dst)
    assert err is not None and "a.mp4" in str(err) and "older version" in str(err)
    assert (dst / "a.mp4").read_text(encoding="utf-8") == "the new clip a.mp4"
    assert (bak / "a.mp4").read_text(encoding="utf-8") == "old a.mp4"
    assert (dst / "b.mp4").read_text(encoding="utf-8") == "old b.mp4"
    assert (dst / "c.mp4").read_text(encoding="utf-8") == "the new clip c.mp4"
    assert (dst / "manifest.json").is_file() and (bak / folders._SWAP_JOURNAL).is_file()
    # the user keeps the new one elsewhere: the old clip comes back and the backup goes
    (dst / "a.mp4").rename(dst.parent / "kept.mp4")
    assert _recover(dst) is None
    assert (dst / "a.mp4").read_text(encoding="utf-8") == "old a.mp4"
    assert (dst / "c.mp4").read_text(encoding="utf-8") == "the new clip c.mp4"
    assert not bak.exists()


@pytest.mark.parametrize("n", range(1, 7))
def test_a_kill_at_any_move_loses_nothing_and_the_next_run_puts_back_the_old_set(
    dst, monkeypatch, n
):
    """3 old files aside, then 3 + manifest new ones in: a kill before the n-th move."""
    moves: list[Path] = []

    def at(src: Path, _target: Path) -> bool:
        moves.append(src)
        return len(moves) == n

    _kill_at(monkeypatch, dst, at)
    folders.recover_swap(dst)
    for name in OLD:
        assert (dst / name).read_text(encoding="utf-8") == f"old {name}"
    assert not (dst / "c.mp4").exists() and not _bak(dst).exists()
    resume = folders.resume_path(dst)
    staged = resume if resume.exists() else folders.staging_path(dst)
    if staged.exists():  # back where they came from: none is encoded twice
        names = {p.name for p in staged.iterdir()}
        assert names <= {*NEW, "manifest.json", folders.RESUME_FILE}


@pytest.mark.parametrize("way", ["link", "copy", "copy-beside"])
@pytest.mark.parametrize("where", ["both-names", "partial-copy"])
@pytest.mark.parametrize("n", range(1, 7))
def test_a_kill_inside_a_linked_or_copied_move_loses_nothing(dst, monkeypatch, way, where, n):
    """Where no rename refuses a taken name: killed with the n-th file under both names, or
    halfway through its copy. The next run puts back the old set; a partial copy beside its
    name (Windows) is a dead run's and goes, one at the name itself is kept as no one's."""
    if where == "partial-copy" and way == "link":
        pytest.skip("a link is made in one step")
    if way == "copy" and sys.platform == "win32":
        pytest.skip("Windows always copies beside the new name")
    calls: list[int] = []
    real_rename, real_remove, real_move = (
        movefile._rename_new,
        movefile._remove_old,
        folders.move_new,
    )
    real_unlink, real_copy = Path.unlink, shutil.copyfileobj

    def dead() -> bool:
        return len(calls) >= n

    def rename(src, target):  # only the copy beside dst is still renamed onto it
        if not str(src).endswith(".tmp"):
            raise OSError(errno.EINVAL, os.strerror(errno.EINVAL))
        real_rename(src, target)

    def remove_old(src, target):
        calls.append(1)
        if dead():
            raise _Kill
        real_remove(src, target)

    def copy_half(fin, fout, *_a):
        calls.append(1)
        if dead():
            fout.write(fin.read(5))
            raise _Kill
        real_copy(fin, fout)

    def move(src, target):  # the process is gone: nothing runs after the kill
        if dead():
            raise _Kill
        real_move(src, target)

    def unlink(self, *a, **kw):
        if dead():
            raise _Kill
        return real_unlink(self, *a, **kw)

    with monkeypatch.context() as m:
        m.setattr(movefile, "_rename_new", rename)
        if way != "link":
            m.setattr(movefile.os, "link", lambda *_a, **_k: _raise(errno.EPERM))
            m.setattr(movefile, "_BESIDE", way == "copy-beside")
        if where == "both-names":
            m.setattr(movefile, "_remove_old", remove_old)
        else:
            m.setattr(movefile.shutil, "copyfileobj", copy_half)
        m.setattr(folders, "move_new", move)
        m.setattr(Path, "unlink", unlink)
        with pytest.raises(_Kill):
            _swap(dst)
    monkeypatch.setattr(cache.procs, "pid_alive", lambda *_a: False)  # the killed run's
    err = _recover(dst)
    _old_files_kept(dst)
    for f in (folders.resume_path(dst), folders.staging_path(dst)):  # whole: encoded once
        for x in NEW:
            if (f / x).exists():
                assert (f / x).read_text(encoding="utf-8") == f"the new clip {x}"
    if where == "partial-copy" and way == "copy":
        # cut short at the name itself: no stamp tells it from a file of the user's, so it
        # stays (and names itself in the error when an original cannot go back past it)
        assert err is None or "a file of yours has its name" in str(err)
        return
    assert err is None
    assert {p.name: p.read_text(encoding="utf-8") for p in dst.iterdir() if p.suffix == ".mp4"} == {
        x: f"old {x}" for x in OLD
    }
    assert {p.name for p in dst.iterdir()} == {*OLD, "manifest.json"}
    assert not _bak(dst).exists()


def _raise(code: int):
    raise OSError(code, os.strerror(code))


def test_a_stop_while_done_is_flushed_keeps_the_new_set_for_recovery(dst, monkeypatch):
    """F1: the journal says done on disk; a rollback then, cut short, would have left the next
    run's clean-up to delete the originals it had not put back."""
    real = folders.save_json

    def save(path, data, **kw):
        real(path, data, **kw)
        if isinstance(data, dict) and data.get("done") is True:
            raise KeyboardInterrupt  # in its flush, after the rename

    monkeypatch.setattr(folders, "save_json", save)
    with pytest.raises(KeyboardInterrupt):
        _swap(dst)
    monkeypatch.undo()
    assert {n: (dst / n).read_text(encoding="utf-8") for n in NEW} == {
        n: f"the new clip {n}" for n in NEW
    }
    _old_files_kept(dst)  # not put back: in the backup, for the clean-up
    folders.recover_swap(dst)
    assert {p.name for p in dst.iterdir()} == {*NEW, "manifest.json"}
    assert not _bak(dst).exists()


def test_recovery_never_deletes_a_users_partial_file(dst, monkeypatch):
    """F2: ``<name>.partial`` is an older version's temp name only in Cutpoint's own files."""
    _kill_at(monkeypatch, dst, _moving_in(dst, "c.mp4"))
    write(dst / "c.mp4.partial", MINE)
    write(_bak(dst) / "a.mp4.partial", MINE)
    _recover(dst)
    assert (dst / "c.mp4.partial").read_bytes() == MINE
    assert (_bak(dst) / "a.mp4.partial").read_bytes() == MINE


def test_a_taken_name_with_a_changed_original_does_not_call_it_cutpoints(dst, monkeypatch):
    """F3: the original in the backup was changed after it was moved aside: both are the
    user's, so deleting the backup is not offered."""
    _kill_at(monkeypatch, dst, _moving_in(dst, "a.mp4"))
    write(dst / "a.mp4", MINE)
    err = _recover(dst)
    assert err is not None and "Cutpoint's earlier file" in str(err)
    write(_bak(dst) / "a.mp4", b"edited in the backup")
    err = _recover(dst)
    assert err is not None and "may be yours too" in str(err)
    assert "drop Cutpoint's" not in str(err)
    assert (_bak(dst) / "a.mp4").read_bytes() == b"edited in the backup"


def test_a_copy_that_keeps_the_time_of_a_clip_is_not_taken_for_it(dst):
    """F4: same size and time as Cutpoint's a.mp4, at another name the run writes."""
    copy = dst / "c.mp4"
    copy.write_bytes((dst / "a.mp4").read_bytes())
    st = (dst / "a.mp4").stat()
    os.utime(copy, ns=(st.st_atime_ns, st.st_mtime_ns))
    with pytest.raises(FileExistsError, match=r"Cannot replace c\.mp4"):
        folders.check_own_files(dst, ["c.mp4"])
    assert _swap_error(dst) is not None
    assert copy.read_text(encoding="utf-8") == "old a.mp4"
