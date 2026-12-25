"""Taking a stale folder lock over (cutpoint.folders.swap_lock): never two holders at once."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from cutpoint import cache, folders, procs
from cutpoint.errors import FolderBusyError

# Windows: a file open in another thread cannot be removed, so a removal can fail for good
_REMOVAL_CAN_FAIL = sys.platform == "win32"


class Killed(BaseException):
    """A hard kill at that point: nothing after it runs."""


def _dead_lock(dst: Path) -> Path:
    """The lock of ``dst`` left by a process that is gone (:func:`procs.pid_alive` False)."""
    dst.parent.mkdir()
    lock = folders.lock_path(dst)
    rec = {"pid": 4321, "host": socket.gethostname(), "started": "2026-12-01 10:00:00"}
    lock.write_bytes(json.dumps({**rec, "token": "theirs"}).encode("utf-8"))
    return lock


def _given_up(folder: Path) -> list[bool]:
    """For each take-over file in ``folder``: whether it is marked given up (no process)."""
    return [json.loads(c.read_bytes())["pid"] == 0 for c in folder.glob("*.takeover")]


@pytest.mark.slow
def test_threads_taking_stale_locks_over_never_hold_one_lock_together(
    monkeypatch, tmp_path, caplog
):
    """#1928: the take-over moved a lock aside and put it back, replacing a lock another
    thread had created meanwhile (two holders) or losing it. Threads take the lock in turn;
    every third take leaves it behind (its removal fails, as after a hard kill), so the others
    keep taking stale locks over. None may be inside together or find its lock file gone.

    Left at the end: no take-over going on. Take-over files of the lock still there are only
    given up ones (pid 0, their numbers stay taken). Those of a lock that is gone are removed by
    the run that removed it, but on Windows a file another thread has open cannot be removed
    (cache.retry_locked gives up): such a one is left, given up or with this process's record
    (stale to it), and is harmless, as no lock with that content comes again."""
    work_dir = tmp_path / "work"  # tmp_path is also the isolated home
    work_dir.mkdir()
    dst = work_dir / "out"
    lock = folders.lock_path(dst)
    local = threading.local()
    real_unlink = Path.unlink

    def unlink(path, *a, **kw):
        if path == lock and getattr(local, "leave", False):
            raise OSError(errno.EIO, "Input/output error")
        return real_unlink(path, *a, **kw)

    monkeypatch.setattr(Path, "unlink", unlink)
    guard = threading.Lock()
    seen = {"inside": 0, "together": 0, "lost": 0}
    errors: list[BaseException] = []

    workers = 8
    start = threading.Barrier(workers)  # all contend from the first turn

    def work(i: int) -> None:
        try:
            start.wait(timeout=30)
        except threading.BrokenBarrierError as err:
            errors.append(err)
            raise
        for r in range(300):
            local.leave = (r + i) % 3 == 0
            try:
                with folders.swap_lock(dst):
                    with guard:
                        seen["together"] += seen["inside"] > 0
                        seen["inside"] += 1
                        seen["lost"] += not lock.exists()
                    time.sleep(0)
                    with guard:
                        seen["inside"] -= 1
            except FolderBusyError:
                time.sleep(0)
            except BaseException as err:  # a thread that died would only take fewer turns
                errors.append(err)
                raise

    caplog.set_level("INFO")
    switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)  # threads switch often: the windows get hit
    try:
        threads = [threading.Thread(target=work, args=(i,)) for i in range(workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
    finally:
        sys.setswitchinterval(switch)
    assert not any(t.is_alive() for t in threads)
    assert errors == []
    assert seen["together"] == 0
    assert seen["lost"] == 0
    assert "left by a cutpoint run that is no longer running" in caplog.text  # taken over
    # The lock is gone, or left by the last take (its removal failed) and held by nobody
    assert [p.name for p in work_dir.iterdir() if p.suffix != ".takeover"] in ([], [lock.name])
    assert not folders.lock_held(dst)
    raw = lock.read_bytes() if lock.exists() else None
    of_lock = f"{lock.name}.{hashlib.sha256(raw).hexdigest()[:12]}." if raw is not None else None
    for claim in work_dir.glob("*.takeover"):  # none of a take-over going on
        content = claim.read_bytes()
        assert folders._claim_stale(claim, content), claim.name
        pid = json.loads(content)["pid"]
        if of_lock is not None and claim.name.startswith(of_lock):
            # of the lock still left: given up ones (pid 0); on Windows also one whose give-up
            # rewrite failed for good, left with this process's record (stale once unmarked)
            assert pid == 0 or (_REMOVAL_CAN_FAIL and pid == os.getpid()), claim.name
        else:  # of a lock that is gone: only where its removal can fail
            assert _REMOVAL_CAN_FAIL and pid in (0, os.getpid()), claim.name


def test_a_take_over_killed_midway_holds_the_lock_back_only_until_it_is_old(monkeypatch, tmp_path):
    """A run killed during its take-over leaves its take-over file: the stale lock is not
    taken while that file is fresh (it may be a take-over going on), then it is."""
    dst = tmp_path / "work" / "out"
    lock = _dead_lock(dst)
    stale = lock.read_bytes()
    monkeypatch.setattr(procs, "pid_alive", lambda pid, not_after=None: False)
    real_open = os.open

    def killed_open(path, *a, **kw):
        fd = real_open(path, *a, **kw)
        if str(path).endswith(".takeover"):
            os.close(fd)
            raise Killed
        return fd

    monkeypatch.setattr(os, "open", killed_open)
    with pytest.raises(Killed), folders.swap_lock(dst):
        pytest.fail("locked")
    monkeypatch.setattr(os, "open", real_open)
    [claim] = lock.parent.glob("*.takeover")

    with pytest.raises(FolderBusyError), folders.swap_lock(dst):
        pytest.fail("locked")
    assert lock.read_bytes() == stale

    old = time.time() - 3600
    os.utime(claim, (old, old))
    with folders.swap_lock(dst):
        assert json.loads(lock.read_bytes())["pid"] == os.getpid()
    assert list(lock.parent.iterdir()) == []


def test_a_take_over_killed_after_removing_the_lock_does_not_block_the_next_one(tmp_path):
    """A run killed right after it removed the stale lock leaves its take-over file. Locks
    never written all read the same (empty), so the next one left gets the same take-over
    file name: that dead run's file is stepped over and the lock is taken over all the same."""
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    dst = work_dir / "out"
    lock = folders.lock_path(dst)

    def never_written() -> None:  # left by a run killed before it wrote its record
        lock.write_bytes(b"")
        old = time.time() - 3600
        os.utime(lock, (old, old))

    never_written()
    child = textwrap.dedent(
        """
        import os, sys
        from pathlib import Path
        from cutpoint import folders
        dst = Path(sys.argv[1])
        lock, real = folders.lock_path(dst), Path.unlink
        def unlink(path, *a, **kw):
            real(path, *a, **kw)
            if path == lock:
                os._exit(0)  # killed right after removing the stale lock
        Path.unlink = unlink
        with folders.swap_lock(dst):
            pass
        sys.exit(1)
        """
    )
    subprocess.run([sys.executable, "-c", child, str(dst)], check=True, timeout=120)
    assert not lock.exists()
    assert len(list(work_dir.glob("*.takeover"))) == 1

    never_written()
    with folders.swap_lock(dst):
        assert json.loads(lock.read_bytes())["pid"] == os.getpid()
    assert list(work_dir.iterdir()) == []


def test_a_take_over_held_up_is_not_stepped_over_while_its_run_is_going(monkeypatch, tmp_path):
    """Review of #1928: a take-over file counted as a killed run's by its age alone. Thread
    B, held up in its take-over after reading the lock again (a pause, a sleep, a clock 60 s
    behind), had its take-over file stepped over by thread C, which took the lock; B then
    removed C's live lock and took it too: two holders."""
    dst = tmp_path / "work" / "out"
    lock = _dead_lock(dst)
    monkeypatch.setattr(procs, "pid_alive", lambda pid, not_after=None: pid != 4321)
    paused, resume, b_done, c_settled = (threading.Event() for _ in range(4))
    real_read = Path.read_bytes

    def read_bytes(path):
        data = real_read(path)
        mine = path == lock and threading.current_thread().name == "B"
        # B in its take-over (its take-over file is there), the lock read again
        if mine and not paused.is_set() and any(lock.parent.glob("*.takeover")):
            paused.set()
            assert resume.wait(10)
        return data

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    guard = threading.Lock()
    inside: list[str] = []
    held: list[tuple[str, bool, bytes | None, bytes | None]] = []  # name, not alone, lock in, out

    def now() -> bytes | None:
        return real_read(lock) if lock.exists() else None

    outcome: dict[str, str] = {}

    def run() -> None:
        name = threading.current_thread().name
        try:
            with folders.swap_lock(dst):
                with guard:
                    others = bool(inside)
                    inside.append(name)
                entry = now()
                if name == "C":
                    c_settled.set()
                    b_done.wait(10)  # holds while B goes on
                with guard:
                    inside.remove(name)
                held.append((name, others, entry, now()))
            outcome[name] = "held"
        except FolderBusyError:  # anything else: missing from ``outcome``
            outcome[name] = "busy"
        finally:
            (b_done if name == "B" else c_settled).set()

    b = threading.Thread(target=run, name="B")
    c = threading.Thread(target=run, name="C")
    b.start()
    try:
        assert paused.wait(10)
        old = time.time() - 60
        for claim in lock.parent.glob("*.takeover"):
            os.utime(claim, (old, old))
        c.start()
        assert c_settled.wait(10)
    finally:
        resume.set()
        b.join(10)
        b_done.set()
        c.join(10)
    assert not b.is_alive() and not c.is_alive()
    assert [(name, others, entry == left) for name, others, entry, left in held] == [
        ("B", False, True)  # alone, and its lock file stayed its own
    ]
    assert outcome == {"B": "held", "C": "busy"}  # B's take-over was going on
    assert list(lock.parent.iterdir()) == []


def test_a_released_lock_never_drops_the_marker_of_the_thread_that_took_it_next(
    monkeypatch, tmp_path
):
    """Found by the stress test above: a release dropped its marker with a get then a del;
    another thread that took the lock in between had its marker dropped, so its live lock read
    as left over and was taken over (two holders). The releasing thread here waits between the
    two (up to 1 s) for the next thread to mark the lock held."""
    dst = tmp_path / "work" / "out"
    checked, marked = threading.Event(), threading.Event()

    class PausingGet(dict):
        def get(self, key, default=None):
            value = super().get(key, default)
            if threading.current_thread().name == "holder" and not checked.is_set():
                checked.set()
                marked.wait(1)  # the guard keeps "second" out meanwhile: it marks after
            return value

        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            if threading.current_thread().name == "second":
                marked.set()

    monkeypatch.setattr(folders, "_HELD_LOCKS", PausingGet())
    second_in, second_done = threading.Event(), threading.Event()

    def hold() -> None:
        with folders.swap_lock(dst):
            pass

    def take() -> None:
        with folders.swap_lock(dst):
            second_in.set()
            assert second_done.wait(10)

    holder = threading.Thread(target=hold, name="holder")
    second = threading.Thread(target=take, name="second")
    holder.start()
    try:
        assert checked.wait(10)  # released: its lock file is gone, its marker not yet
        second.start()
        holder.join(10)
        assert second_in.wait(10)
        with pytest.raises(FolderBusyError), folders.swap_lock(dst):
            pytest.fail("locked by the second thread")
    finally:
        second_done.set()
        holder.join(10)
        second.join(10)
    assert not folders.lock_path(dst).exists()


def test_a_given_up_take_over_of_another_computer_does_not_block_the_lock(monkeypatch, tmp_path):
    """On a shared folder, a take-over given up (pid 0) by another computer counted as a run
    still going there, and all never-written locks share its name: none was taken over again."""
    dst = tmp_path / "work" / "out"
    dst.parent.mkdir()
    lock = folders.lock_path(dst)
    lock.write_bytes(b"")  # never written: a run killed at once
    old = time.time() - 3600
    os.utime(lock, (old, old))
    real_unlink = Path.unlink

    def unlink(path, *a, **kw):  # the first take-over cannot remove it: given up
        if path == lock:
            raise PermissionError(errno.EACCES, "Access is denied")
        return real_unlink(path, *a, **kw)

    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(FolderBusyError), folders.swap_lock(dst):
        pytest.fail("locked")
    monkeypatch.setattr(Path, "unlink", real_unlink)
    for claim in lock.parent.glob("*.takeover"):  # as if written on another computer
        rec = json.loads(claim.read_bytes())
        claim.write_bytes(json.dumps({**rec, "host": "other-pc"}).encode("utf-8"))
    assert _given_up(lock.parent)

    with folders.swap_lock(dst):
        assert json.loads(lock.read_bytes())["pid"] == os.getpid()
    assert list(lock.parent.iterdir()) == []


def test_a_take_over_interrupted_in_its_cleanup_does_not_block_this_process(monkeypatch, tmp_path):
    """Ctrl+C while the take-over tidied up (a retry of its file) kept the marker that this
    process was taking the lock over: its own take-over file then read as a run going on."""
    dst = tmp_path / "work" / "out"
    lock = _dead_lock(dst)
    monkeypatch.setattr(procs, "pid_alive", lambda pid, not_after=None: False)
    real_unlink, real_retry = Path.unlink, cache.retry_locked

    def unlink(path, *a, **kw):  # open elsewhere: the take-over gives its file up
        if path == lock:
            raise PermissionError(errno.EACCES, "Access is denied")
        return real_unlink(path, *a, **kw)

    def retry(op, path, *a, **kw):
        if str(path).endswith(".takeover"):
            raise KeyboardInterrupt  # in the retry sleep
        return real_retry(op, path, *a, **kw)

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(cache, "retry_locked", retry)
    with pytest.raises(KeyboardInterrupt), folders.swap_lock(dst):
        pytest.fail("locked")
    monkeypatch.setattr(Path, "unlink", real_unlink)
    monkeypatch.setattr(cache, "retry_locked", real_retry)

    with folders.swap_lock(dst):
        assert json.loads(lock.read_bytes())["pid"] == os.getpid()
    assert list(lock.parent.iterdir()) == []


@pytest.mark.parametrize(
    ("there", "fails", "late_file", "expected"),
    [
        (None, cache.REPLACE_ATTEMPTS - 1, False, None),  # pending for a moment: taken
        ("file", None, False, FolderBusyError),  # still pending after the retries: busy
        (None, None, False, PermissionError),  # nothing there, folder writable: hard error
        ("dir", None, False, PermissionError),  # a folder of that name: hard error
        (None, cache.REPLACE_ATTEMPTS, False, None),  # the one extra try works: taken
        (None, cache.REPLACE_ATTEMPTS, True, FolderBusyError),  # file there by then: busy
    ],
)
@pytest.mark.usefixtures("no_sleep")
def test_a_lock_still_delete_pending_after_the_retries_is_busy(
    monkeypatch, tmp_path, there, fails, late_file, expected
):
    """CI flake (test_threads_taking_stale_locks_over...): on Windows creating a lock whose
    removal is still pending fails with "Permission denied"; that was reported as "Cannot
    create the lock file" although the lock is still there (another run holds it)."""
    dst = tmp_path / "out"
    lock = folders.lock_path(dst)
    if there == "file":
        lock.write_bytes(b"")  # unreadable or empty: as a lock being removed reads
    elif there == "dir":
        lock.mkdir()
    real_open, calls = os.open, []

    def open_(path, *a, **kw):
        if str(path) == str(lock):
            calls.append(1)
            if late_file and len(calls) == fails + 1:
                lock.write_bytes(b"")
            if fails is None or len(calls) <= fails + late_file:
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real_open(path, *a, **kw)

    monkeypatch.setattr(os, "open", open_)
    if expected is None:
        with folders.swap_lock(dst):
            assert lock.exists()
        assert not lock.exists()
    else:
        with pytest.raises(expected) as got, folders.swap_lock(dst):
            pytest.fail("locked")
        assert ("Cannot create the lock file" in str(got.value)) == (expected is PermissionError)
        assert os.path.lexists(lock) == (there is not None or late_file)
    assert [p.name for p in dst.parent.iterdir()] == ([lock.name] if lock.exists() else [])
    assert len(calls) <= cache.REPLACE_ATTEMPTS + 1  # no new loop beyond the one extra try


@pytest.mark.parametrize("failing", ["read-again", "unreadable", "unlink"])
def test_a_stale_lock_open_elsewhere_is_left_alone(monkeypatch, tmp_path, failing):
    """Windows: a file open in another program cannot be read or removed (PermissionError).
    The lock is then taken for held, never for stale: it stays as it is and the run stops.
    "unreadable": an old lock never readable now (it reads as empty, so it looks stale by its
    age) made each try leave a take-over file; only a failed removal leaves one, given up."""
    dst = tmp_path / "work" / "out"
    lock = _dead_lock(dst)
    stale = lock.read_bytes()
    old = time.time() - 3600
    os.utime(lock, (old, old))
    monkeypatch.setattr(procs, "pid_alive", lambda pid, not_after=None: False)
    denied = PermissionError(errno.EACCES, "Access is denied")
    reads = []
    real_read, real_unlink = Path.read_bytes, Path.unlink

    def read_bytes(path):
        if path == lock and failing != "unlink":
            reads.append(path)
            if failing == "unreadable" or len(reads) > 1:  # "read-again": found stale first
                raise denied
        return real_read(path)

    def unlink(path, *a, **kw):
        if path == lock and failing == "unlink":
            raise denied
        return real_unlink(path, *a, **kw)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(Path, "unlink", unlink)
    for _ in range(3):
        with pytest.raises(FolderBusyError), folders.swap_lock(dst):
            pytest.fail("locked")
    assert real_read(lock) == stale
    assert [p.name for p in lock.parent.iterdir() if p.suffix != ".takeover"] == [lock.name]
    left = _given_up(lock.parent)
    assert all(left) and (failing == "unlink" or left == [])  # the next run steps over them
