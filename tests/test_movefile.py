"""``movefile.move_new``: a move never replaces a file and never loses one (design of the
clips folder rule, step 1). Each way is forced by failing the system call before it; the copy
runs both into ``dst`` itself and, as on Windows, beside it (``copy-beside``)."""

from __future__ import annotations

import ctypes
import errno
import os
import shutil
import sys
import tempfile
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import link_file, messages, write
from cutpoint import cache, movefile
from cutpoint.movefile import move_new

MINE_BYTES = b"MINE" * 10
MTIME = 1_700_000_001_123_456_700  # 100 ns steps, as NTFS has
COPIES = ["copy", "copy-beside"]
WAYS = ["rename", "link", *COPIES]


def _fail(code: int):
    def call(*_args, **_kwargs):
        raise OSError(code, os.strerror(code))

    return call


def _force(monkeypatch, way: str) -> None:
    if way == "copy" and sys.platform == "win32":
        pytest.skip("Windows always copies beside the new name")
    if way != "rename":
        real = movefile._rename_new

        def rename(a, b):  # the copy beside dst is still renamed onto it
            if not str(a).endswith(".tmp"):
                raise OSError(errno.EINVAL, os.strerror(errno.EINVAL))
            real(a, b)

        monkeypatch.setattr(movefile, "_rename_new", rename)
    if way in COPIES:
        monkeypatch.setattr(os, "link", _fail(errno.EPERM))
        monkeypatch.setattr(movefile, "_BESIDE", way == "copy-beside")


@pytest.fixture(params=WAYS)
def way(request, monkeypatch) -> str:
    if request.param == "rename":
        real = movefile._rename_new

        def rename(src, dst):  # a disk without it would run another way unseen
            try:
                real(src, dst)
            except OSError as err:
                if err.errno in movefile._NO_RENAME:
                    pytest.skip("no refusing rename here")
                raise

        monkeypatch.setattr(movefile, "_rename_new", rename)
    _force(monkeypatch, request.param)
    return request.param


@pytest.fixture(params=COPIES)
def copy(request, monkeypatch) -> str:
    _force(monkeypatch, request.param)
    return request.param


@pytest.fixture
def src(tmp_path) -> Path:
    f = write(tmp_path / "a" / "old.mp4", b"clip" * 1000)
    os.utime(f, ns=(MTIME, MTIME))
    (tmp_path / "b").mkdir()
    return f


def _is_whole(f: Path, like: os.stat_result) -> None:
    st = f.lstat()
    assert (st.st_size, st.st_mtime_ns) == (like.st_size, like.st_mtime_ns)
    assert f.read_bytes() == b"clip" * 1000


def _written(dst: Path) -> Path:
    """The name the copy writes to: ``dst``, or its temporary name beside it."""
    return next(dst.parent.glob(f"{dst.name}.*.tmp"), dst)


@pytest.mark.parametrize("name", ["new.mp4", "Größe_日本_🎬 é.mp4", "n" * 200 + ".mp4"])
def test_moves_with_the_same_size_and_time(tmp_path, src, way, name):
    if sys.platform == "win32" and len(str(tmp_path / "b" / name)) >= 260:
        pytest.skip("path too long for Windows")
    before = src.lstat()
    dst = tmp_path / "b" / name
    move_new(src, dst)
    _is_whole(dst, before)
    assert not src.exists()
    assert len(list((tmp_path / "b").iterdir())) == 1


@pytest.mark.parametrize("taken", ["file", "folder", "link", "dangling", "case", "unicode"])
def test_a_taken_name_is_refused(tmp_path, src, way, taken):
    dst = there = tmp_path / "b" / "é.mp4"
    if taken == "folder":
        dst.mkdir()
    elif taken == "link":
        link_file(dst, write(tmp_path / "target", "mine"))
    elif taken == "dangling":
        link_file(dst, tmp_path / "missing")
    elif taken == "case":
        there = write(dst.with_name("É.MP4"), "mine")
    elif taken == "unicode":
        there = write(dst.with_name(unicodedata.normalize("NFD", dst.name)), "mine")
    else:
        write(dst, "mine")
    if not os.path.lexists(dst):
        pytest.skip("this file system keeps the two names apart")
    before, mine = src.lstat(), there.lstat()
    with pytest.raises(FileExistsError):
        move_new(src, dst)
    _is_whole(src, before)
    assert os.path.samestat(there.lstat(), mine)
    if taken == "dangling":
        assert not (tmp_path / "missing").exists()
    elif taken != "folder":
        assert there.read_text(encoding="utf-8") == "mine"
    assert sorted(p.name for p in (tmp_path / "b").iterdir()) == [there.name]


def test_a_name_taken_at_the_last_moment_is_refused(tmp_path, src, way, monkeypatch):
    """The file appears right before the system call: a check before it would have passed."""
    dst = tmp_path / "b" / "new.mp4"
    calls = {
        "rename": [(movefile, "_rename_new")],
        "link": [(os, "link")],
        "copy": [(os, "open")],
        "copy-beside": [(movefile, "_rename_new")],
    }[way]

    def late(real):
        def call(*args, **kwargs):
            # the copy's own call, not the forced failure before it
            moving = str(args[0]) == str(src)
            if (
                str(dst) in map(str, args)
                and moving == (way in ("rename", "link"))
                and not os.path.lexists(dst)
            ):
                with tempfile.TemporaryDirectory(dir=tmp_path) as folder:
                    write(Path(folder) / "mine", "mine").replace(dst)
            return real(*args, **kwargs)

        return call

    for owner, name in calls:
        monkeypatch.setattr(owner, name, late(getattr(owner, name)))
    before = src.lstat()
    with pytest.raises(FileExistsError):
        move_new(src, dst)
    assert dst.read_text(encoding="utf-8") == "mine"
    _is_whole(src, before)
    assert sorted(p.name for p in (tmp_path / "b").iterdir()) == ["new.mp4"]


@pytest.mark.parametrize("kind", ["file", "folder", "link", "dangling"])
@pytest.mark.parametrize("when", ["copy", "utime"])
def test_a_file_put_at_the_new_name_during_the_copy_is_not_touched(
    tmp_path, src, copy, monkeypatch, when, kind
):
    """With the same size it once passed every check, got the moved file's time, and the
    moved file was deleted. A folder or link there was opened (or followed) as the copy."""
    if when == "utime" and sys.platform == "win32":
        pytest.skip("Windows sets the time by the name, which only this run uses")
    dst = tmp_path / "b" / "new.mp4"
    owner, name = (shutil, "copyfileobj") if when == "copy" else (os, "utime")
    real = getattr(owner, name)
    mine = write(tmp_path / "mine", b"MINE" * 1000)
    os.utime(mine, ns=(MTIME, MTIME + 10**9))
    there: list[Path] = []

    def replaced(*args, **kwargs):
        if when == "copy":
            real(*args, **kwargs)
        if not there:
            there.append(_written(dst))
            try:
                if kind == "file":
                    mine.replace(there[0])
                else:
                    there[0].unlink()
            except PermissionError:
                pytest.skip("an open file cannot be replaced here")
            if kind == "folder":
                there[0].mkdir()
            elif kind != "file":
                link_file(there[0], mine if kind == "link" else tmp_path / "missing")
        if when == "utime":
            real(*args, **kwargs)

    monkeypatch.setattr(owner, name, replaced)
    if real in os.supports_fd:  # the stand-in takes a descriptor too
        monkeypatch.setattr(os, "supports_fd", {*os.supports_fd, replaced})
    before = src.lstat()
    with pytest.raises(FileExistsError, match="Replaced while it was copied"):
        move_new(src, dst)
    _is_whole(src, before)
    assert [p.name for p in (tmp_path / "b").iterdir()] == [there[0].name]
    assert there[0].is_dir() if kind == "folder" else os.path.lexists(there[0])
    assert not (tmp_path / "missing").exists()
    if kind in ("file", "link"):
        assert kind == "file" or mine.read_bytes() == b"MINE" * 1000
        assert there[0].read_bytes() == b"MINE" * 1000
        assert there[0].stat().st_mtime_ns == MTIME + 10**9


@pytest.mark.parametrize("replaced", [True, False], ids=["another-file", "own-file"])
def test_a_reopen_refused_for_another_file_is_a_taken_name(
    tmp_path, src, copy, monkeypatch, replaced
):
    """F12: a read-only file (or another user's) put at the name during the copy makes the
    reopen fail with EACCES: that is a taken name, not a lock. On the copy's own file the
    EACCES is raised as it is."""
    dst = tmp_path / "b" / "new.mp4"
    real_copy, real_open = shutil.copyfileobj, os.open
    there: list[Path] = []

    def copied(*args, **kwargs):
        real_copy(*args, **kwargs)
        there.append(_written(dst))

    def reopen(path, flags, *args, **kwargs):
        if there and Path(path) == there[0] and flags & os.O_RDWR:
            if replaced:  # once the copy was closed (Windows cannot replace an open file)
                write(tmp_path / "mine", MINE_BYTES).replace(there[0])
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(shutil, "copyfileobj", copied)
    monkeypatch.setattr(os, "open", reopen)
    before = src.lstat()
    with pytest.raises(FileExistsError if replaced else PermissionError) as err:
        move_new(src, dst)
    assert replaced or not isinstance(err.value, FileExistsError)
    _is_whole(src, before)
    if replaced:
        assert there[0].read_bytes() == MINE_BYTES
    else:
        assert not os.path.lexists(there[0])


def test_a_source_that_cannot_be_read_leaves_nothing(tmp_path, src, copy, monkeypatch):
    real = Path.open

    def held(self, *args, **kwargs):
        if self == src:
            raise PermissionError(errno.EACCES, "held by another program", str(src))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", held)
    before = src.lstat()
    with pytest.raises(PermissionError):
        move_new(src, tmp_path / "b" / "new.mp4")
    monkeypatch.setattr(Path, "open", real)
    _is_whole(src, before)
    assert list((tmp_path / "b").iterdir()) == []


@pytest.mark.skipif(sys.platform != "linux", reason="renameat2 is Linux only")
@pytest.mark.parametrize(
    "code", [errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV, None]
)
def test_a_refused_or_missing_system_call_falls_back(tmp_path, src, monkeypatch, code):
    def refuse(*_args):
        ctypes.set_errno(code)
        return -1

    libc = SimpleNamespace() if code is None else SimpleNamespace(renameat2=refuse)
    monkeypatch.setattr(movefile.ctypes, "CDLL", lambda *_a, **_k: libc)
    before = src.lstat()
    move_new(src, tmp_path / "b" / "new.mp4")
    _is_whole(tmp_path / "b" / "new.mp4", before)
    assert not src.exists()


def test_another_error_of_the_rename_is_raised(tmp_path, src, monkeypatch):
    monkeypatch.setattr(movefile, "_rename_new", _fail(errno.ENOSPC))
    monkeypatch.setattr(os, "link", lambda *_a, **_k: pytest.fail("no other way may be tried"))
    with pytest.raises(OSError, match=os.strerror(errno.ENOSPC)):
        move_new(src, tmp_path / "b" / "new.mp4")
    assert src.exists()


def test_a_link_is_moved_itself_and_never_copied(tmp_path, src, way):
    link = tmp_path / "a" / "link.mp4"
    link_file(link, src)
    dst = tmp_path / "b" / "new.mp4"
    if way == "link" and sys.platform != "win32":
        try:
            os.link(link, tmp_path / "probe", follow_symlinks=False)
        except OSError:
            pytest.skip("links have no hard links here")
    if way in COPIES:
        with pytest.raises(OSError, match="Cannot copy a link"):
            move_new(link, dst)
        assert link.is_symlink() and not os.path.lexists(dst)
    else:
        move_new(link, dst)
        assert dst.is_symlink() and not os.path.lexists(link)
    assert src.read_bytes() == b"clip" * 1000


@pytest.mark.parametrize("exc", [OSError(errno.ENOSPC, "full"), KeyboardInterrupt()])
@pytest.mark.parametrize("replaced", [False, True])
def test_a_failed_copy_removes_only_its_own_partial_file(
    tmp_path, src, copy, monkeypatch, exc, replaced
):
    dst = tmp_path / "b" / "new.mp4"
    there = []

    def dies(_fin, out, *_args):
        out.write(b"clip")
        there.append(_written(dst))
        if replaced:
            try:
                write(tmp_path / "mine", "mine").replace(there[0])
            except PermissionError:
                pytest.skip("an open file cannot be replaced here")
        raise exc

    monkeypatch.setattr(shutil, "copyfileobj", dies)
    before = src.lstat()
    with pytest.raises(type(exc)):
        move_new(src, dst)
    _is_whole(src, before)
    left = [p.name for p in (tmp_path / "b").iterdir()]
    assert left == ([there[0].name] if replaced else [])
    assert not replaced or there[0].read_text(encoding="utf-8") == "mine"


def test_a_crashed_copy_beside_is_known_as_a_leftover(tmp_path, src, monkeypatch):
    _force(monkeypatch, "copy-beside")
    monkeypatch.setattr(movefile, "_discard", lambda _p: None)  # as after a hard kill
    monkeypatch.setattr(shutil, "copyfileobj", _fail(errno.EIO))
    dst = tmp_path / "b" / "new.mp4"
    with pytest.raises(OSError):
        move_new(src, dst)
    assert _written(dst) != dst
    monkeypatch.setattr(cache.procs, "pid_alive", lambda _pid, _t: False)
    cache.sweep_stale_tmp(dst)
    assert list((tmp_path / "b").iterdir()) == []


def test_a_file_changed_during_the_copy_stays(tmp_path, src, copy, monkeypatch):
    real = shutil.copyfileobj

    def edited(*args):
        real(*args)
        src.write_bytes(b"edited")

    monkeypatch.setattr(shutil, "copyfileobj", edited)
    with pytest.raises(OSError, match="Changed while it was moved"):
        move_new(src, tmp_path / "b" / "new.mp4")
    assert src.read_bytes() == b"edited"
    assert list((tmp_path / "b").iterdir()) == []


def test_a_copy_that_cannot_keep_the_time_is_refused(tmp_path, src, copy, monkeypatch):
    """FAT has 2 s steps: the moved file would not match its record any more."""
    real, step = os.utime, 2 * 10**9
    monkeypatch.setattr(os, "utime", lambda p, ns: real(p, ns=tuple(t // step * step for t in ns)))
    before = src.lstat()
    with pytest.raises(OSError, match="not the same size and time"):
        move_new(src, tmp_path / "b" / "new.mp4")
    _is_whole(src, before)
    assert list((tmp_path / "b").iterdir()) == []


def test_the_copy_is_on_disk_before_the_old_name_goes(tmp_path, src, copy, monkeypatch):
    events = []
    real_fsync, real_unlink = os.fsync, Path.unlink

    def fsync(fd):
        events.append(("fsync", os.fstat(fd).st_size))
        real_fsync(fd)

    def unlink(self, missing_ok=False):
        events.append(("unlink", self))
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(Path, "unlink", unlink)
    move_new(src, tmp_path / "b" / "new.mp4")
    assert ("fsync", 4000) in events
    assert events.index(("fsync", 4000)) < events.index(("unlink", src))


def _on_unlink(monkeypatch, path: Path, action) -> None:
    real = Path.unlink

    def unlink(self, missing_ok=False):
        if self == path:
            action(lambda: real(self, missing_ok=missing_ok))
        else:
            real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)


def _locked() -> PermissionError:
    err = PermissionError(errno.EACCES, "being used by another process")
    if sys.platform != "win32":
        err.winerror = 32
    return err


@pytest.mark.parametrize("way", ["link", *COPIES])
@pytest.mark.parametrize("times", [1, 99])
def test_an_old_name_that_stays_locked_takes_the_new_one_back(
    tmp_path, src, monkeypatch, way, times
):
    _force(monkeypatch, way)
    monkeypatch.setattr(cache.time, "sleep", lambda _s: None)
    tries = []

    def locked(remove):
        tries.append(1)
        if len(tries) <= times:
            raise _locked()
        remove()

    _on_unlink(monkeypatch, src, locked)
    dst = tmp_path / "b" / "new.mp4"
    before = src.lstat()
    if times == 1:
        move_new(src, dst)
        _is_whole(dst, before)
        assert not src.exists()
    else:
        with pytest.raises(PermissionError):
            move_new(src, dst)
        _is_whole(src, before)
        assert list((tmp_path / "b").iterdir()) == []


@pytest.mark.parametrize("times", [1, 99])
def test_a_locked_file_is_tried_again(tmp_path, src, monkeypatch, times):
    monkeypatch.setattr(cache.time, "sleep", lambda _s: None)
    real, tries = movefile._rename_new, []

    def rename(a, b):
        tries.append(1)
        if len(tries) <= times:
            raise _locked()
        real(a, b)

    monkeypatch.setattr(movefile, "_rename_new", rename)
    dst = tmp_path / "b" / "new.mp4"
    if times == 1:
        move_new(src, dst)
    else:
        with pytest.raises(PermissionError):
            move_new(src, dst)
    assert (src.exists(), dst.exists()) == ((times != 1), (times == 1))


def test_both_names_stay_if_neither_can_be_removed(tmp_path, src, copy, monkeypatch, caplog):
    monkeypatch.setattr(cache.time, "sleep", lambda _s: None)

    def unlink(_self, missing_ok=False):
        raise _locked()

    monkeypatch.setattr(Path, "unlink", unlink)
    before = src.lstat()
    with pytest.raises(PermissionError):
        move_new(src, tmp_path / "b" / "new.mp4")
    _is_whole(src, before)
    _is_whole(tmp_path / "b" / "new.mp4", before)
    assert "still there too" in messages(caplog)[0]


@pytest.mark.parametrize("way", ["link", *COPIES])
def test_ctrl_c_right_after_the_old_name_went_keeps_the_new_one(tmp_path, src, monkeypatch, way):
    """The new name is the only one left then: taking it back would lose the file."""
    _force(monkeypatch, way)

    def interrupted(remove):
        remove()
        raise KeyboardInterrupt

    _on_unlink(monkeypatch, src, interrupted)
    before = src.lstat()
    with pytest.raises(KeyboardInterrupt):
        move_new(src, tmp_path / "b" / "new.mp4")
    _is_whole(tmp_path / "b" / "new.mp4", before)


@pytest.mark.parametrize("way", ["link", *COPIES])
def test_a_file_put_at_the_old_name_meanwhile_stays(tmp_path, src, monkeypatch, way):
    _force(monkeypatch, way)
    before = src.lstat()
    # the last step before the old name is removed
    monkeypatch.setattr(
        cache, "_fsync_dir", lambda _d: write(tmp_path / "mine", "mine").replace(src)
    )
    move_new(src, tmp_path / "b" / "new.mp4")
    assert src.read_text(encoding="utf-8") == "mine"
    _is_whole(tmp_path / "b" / "new.mp4", before)


def test_a_write_to_a_linked_file_still_moves_it(tmp_path, src, monkeypatch):
    """Both names showed the new size, unlike the one remembered: the file stayed under both."""
    _force(monkeypatch, "link")

    def append(_folder):
        with src.open("ab") as f:
            f.write(b"more")

    monkeypatch.setattr(cache, "_fsync_dir", append)
    move_new(src, tmp_path / "b" / "new.mp4")
    assert not src.exists()
    assert (tmp_path / "b" / "new.mp4").read_bytes().endswith(b"more")


def test_the_old_name_goes_where_each_name_has_its_own_inode_number(tmp_path, src, monkeypatch):
    """As on FUSE folders: after the hard link the old name did not look like the same file."""
    _force(monkeypatch, "link")
    real = Path.lstat

    def lstat(self):
        cls, (fields, extra) = real(self).__reduce__()
        return cls((fields[0], len(self.name), *fields[2:]), extra)

    monkeypatch.setattr(Path, "lstat", lstat)
    move_new(src, tmp_path / "b" / "other.mp4")
    assert not src.exists() and (tmp_path / "b" / "other.mp4").exists()


_FREE_FOR_TESTS = 1 << 30  # a fuller disk is never written to
# read before conftest's isolation clears every CUTPOINT_* variable
_OTHER_DISK = os.environ.get("CUTPOINT_TEST_OTHER_DISK")


def _other_disk_folders() -> list[Path]:
    """Existing temporary folders that may be on another volume; never a drive's root."""
    if _OTHER_DISK:
        return [Path(_OTHER_DISK)]
    if sys.platform != "win32":
        return [Path("/dev/shm")]
    found = [Path(f) for f in (os.environ.get("RUNNER_TEMP"),) if f]
    for drive in os.listdrives():
        found += [Path(drive) / "Temp", Path(drive) / "tmp"]
    return found


@pytest.fixture
def other_disk(tmp_path):
    """A new temporary folder, removed afterwards, on another volume than ``tmp_path``:
    ``CUTPOINT_TEST_OTHER_DISK`` when set, else an existing temporary folder (Windows: the
    runner's, or ``Temp`` or ``tmp`` on another drive; elsewhere /dev/shm) with 1 GB free.
    Skipped without one."""
    here = tmp_path.stat().st_dev
    chosen = bool(_OTHER_DISK)
    tried = _other_disk_folders()
    for base in tried:
        try:
            if not base.is_dir() or base.stat().st_dev == here or base == Path(base.anchor):
                continue
            if not chosen and shutil.disk_usage(base).free < _FREE_FOR_TESTS:
                continue
            folder = Path(tempfile.mkdtemp(dir=base, prefix="cutpoint-test-"))
            break
        except OSError:  # not writable, not ready (an empty card reader), or gone
            continue
    else:
        pytest.skip(
            f"needs a writable temporary folder with 1 GB free on another volume than "
            f"{tmp_path.anchor} (tried {[str(f) for f in tried]}); set "
            "CUTPOINT_TEST_OTHER_DISK to one"
        )
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


@pytest.mark.parametrize("beside", [False, True])
def test_moves_to_another_disk(tmp_path, src, monkeypatch, beside, other_disk):
    monkeypatch.setattr(movefile, "_BESIDE", beside)
    before = src.lstat()
    dst = other_disk / "new.mp4"
    move_new(src, dst)
    _is_whole(dst, before)
    assert not src.exists()
    src.write_bytes(b"other")
    with pytest.raises(FileExistsError):
        move_new(src, dst)
    _is_whole(dst, before)
    assert src.read_bytes() == b"other"
    assert [p.name for p in other_disk.iterdir()] == ["new.mp4"]
