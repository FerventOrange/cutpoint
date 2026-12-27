"""The clean-up helper that ends only a test's own process (``process_helpers``).

Bug: the interrupt tests' clean-ups killed by a pid read from a pid file, after the stand-in
that wrote it had ended. Windows gives a free pid out again at once, and under xdist another
worker's healthy ffmpeg got it: it died with ``exit 15`` and no output (``os.kill(pid,
SIGTERM)`` there is TerminateProcess with exit code 15), failing a test in another area."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

import process_helpers
from process_helpers import end_own, end_own_pid_file, end_own_pid_files, is_same_instance

# The base interpreter: on Windows a venv's python.exe is a launcher (another process)
PYTHON = getattr(sys, "_base_executable", sys.executable)
# real handles on the process: Windows (OpenProcess) and Linux (a pidfd); elsewhere none
REAL = sys.platform == "win32" or (sys.platform.startswith("linux") and hasattr(os, "pidfd_open"))
SLEEPS_S = 60  # longer than any wait below: only the helper (or the finally) ends it


@pytest.mark.parametrize(
    ("created", "alive_at", "same"),
    [
        (100.0, 100.5, True),  # created before its pid file was written: the writer
        (100.6, 100.5, False),  # created after: a later owner of the pid
        (100.5, 100.5, False),  # the same tick: not proven
        (None, 100.5, False),  # ended, or its start cannot be read
    ],
)
def test_only_a_process_created_before_the_record_is_the_same_instance(created, alive_at, same):
    assert is_same_instance(created, alive_at) is same


class _Fake:
    def __init__(self, created: float | None) -> None:
        self._created, self.ended, self.closed = created, [], False

    def created(self) -> float | None:
        return self._created

    def end(self, tree: bool) -> None:
        self.ended.append(tree)

    def close(self) -> None:
        self.closed = True


def _fake_open(monkeypatch, proc: _Fake | None) -> None:
    @contextmanager
    def opened(_pid):
        yield proc

    monkeypatch.setattr(process_helpers, "_opened", opened)


def test_a_later_owner_of_the_pid_is_not_signalled_and_the_writer_is(monkeypatch):
    """The logic of every platform on one handle: the check and the end are on it."""
    later = _Fake(created=200.0)
    _fake_open(monkeypatch, later)
    assert end_own(4242, alive_at=150.0) is False
    assert later.ended == []
    writer = _Fake(created=100.0)
    _fake_open(monkeypatch, writer)
    assert end_own(4242, alive_at=150.0, tree=True) is True
    assert writer.ended == [True]
    _fake_open(monkeypatch, None)  # no such process
    assert end_own(4242, alive_at=150.0) is False


def test_a_missing_or_half_written_pid_file_ends_nothing(monkeypatch, tmp_path):
    _fake_open(monkeypatch, writer := _Fake(created=0.0))
    (tmp_path / "half.pid").write_text("")
    assert end_own_pid_file(tmp_path / "half.pid") is False
    assert end_own_pid_file(tmp_path / "never.pid") is False
    assert writer.ended == []


def _stand_in(pid_file: Path | None = None) -> subprocess.Popen:
    """A sleeper; with ``pid_file``, it writes its pid there 0.2 s after its start (well after
    any clock tick its start time is rounded to)."""
    code = f"import time; time.sleep({SLEEPS_S})"
    if pid_file is not None:
        tmp = f"{pid_file}.tmp"
        code = (
            f"import os, time; time.sleep(0.2); open({tmp!r}, 'w').write(str(os.getpid()))\n"
            f"os.replace({tmp!r}, {str(pid_file)!r})\n{code}"
        )
    return subprocess.Popen([PYTHON, "-c", code])


def _written(path: Path) -> None:
    deadline = time.monotonic() + 30
    while not path.exists():
        assert time.monotonic() < deadline, f"{path.name} not written within 30 s"
        time.sleep(0.02)


@pytest.mark.skipif(not REAL, reason="no process handle to prove identity on this platform")
def test_a_live_process_with_a_recorded_pid_but_a_later_start_is_left_alone(tmp_path):
    """The bug's case with real processes: a stand-in records itself and ends; another
    process runs under a pid presented with that old record (POSIX cannot force a pid: the
    record is moved onto the new process's pid). It is left running; its own record ends it."""
    first = tmp_path / "first.pid"
    old = _stand_in(first)
    started = [old]
    try:
        _written(first)
        old.kill()
        old.wait(10)
        recorded_at = first.stat().st_mtime  # the old instance's record
        new = _stand_in()
        started.append(new)
        stale = tmp_path / "stale.pid"
        stale.write_text(str(new.pid))
        os.utime(stale, (recorded_at, recorded_at))  # the new pid with the old identity
        assert end_own_pid_file(stale) is False
        assert end_own(new.pid, recorded_at) is False
        with pytest.raises(subprocess.TimeoutExpired):
            new.wait(0.5)  # still running: not signalled
        own = tmp_path / "own.pid"
        writer = _stand_in(own)
        started.append(writer)
        _written(own)
        end_own_pid_files(tmp_path)  # stale.pid: left alone; own.pid: its writer ended
        assert writer.wait(10) == (1 if os.name == "nt" else -9)
        assert new.poll() is None, "the process under the stale record was ended"
    finally:
        for proc in started:
            proc.kill()
            proc.wait(10)


@pytest.mark.skipif(not REAL, reason="no process handle to prove identity on this platform")
def test_an_ended_writer_is_not_ended_again(tmp_path):
    """Its pid file outlives it (the usual clean-up: the code under test ended it): nothing."""
    pid_file = tmp_path / "child.pid"
    proc = _stand_in(pid_file)
    try:
        _written(pid_file)
        proc.kill()
        proc.wait(10)
        assert end_own_pid_file(pid_file) is False
    finally:
        proc.kill()
        proc.wait(10)


@pytest.mark.skipif(not REAL, reason="no process handle to prove identity on this platform")
def test_a_stand_in_that_writes_its_pid_file_at_once_is_its_own(tmp_path):
    """As the real stand-ins: the pid line first. Its creation and its pid file are a Python
    start apart (Windows: about 27 ms; Linux: 1 to 10 ms after the rounding up of its start to
    the next tick); the helper ends it when its start reads as before the file, and never ends
    one it does not read so. On Windows the start usually reads as before: the Python start
    (about 27 ms) is longer than the 16 ms tick the helper adds to its creation time; once it
    was not, and the helper declined it: the safe way."""
    tmp = f"{tmp_path / 'child.pid'}.tmp"
    pid_file = tmp_path / "child.pid"
    code = (
        f"import os; open({tmp!r}, 'w').write(str(os.getpid())); "
        f"os.replace({tmp!r}, {str(pid_file)!r})\nimport time; time.sleep({SLEEPS_S})"
    )
    proc = subprocess.Popen([PYTHON, "-c", code])
    try:
        _written(pid_file)
        with process_helpers._opened(proc.pid) as handle:
            assert handle is not None
            created = handle.created()
        before = is_same_instance(created, pid_file.stat().st_mtime)
        assert end_own_pid_file(pid_file) is before
        if before:
            assert proc.wait(10) == (1 if os.name == "nt" else -9)
        else:  # younger than a tick: declined, the safe direction
            assert created is not None and created - pid_file.stat().st_mtime < 0.05, (
                f"declined by more than a tick: {created}"
            )
            assert proc.poll() is None
    finally:
        proc.kill()
        proc.wait(10)


def test_a_pid_file_that_refuses_its_first_reads_is_read_again(monkeypatch, tmp_path):
    """The Windows flake: a pid file just renamed into place refused a read (PermissionError);
    the clean-up gave up on it. Now it reads again, for a bounded time, then gives up."""
    pid_file = tmp_path / "child.pid"
    pid_file.write_text("4242")
    real, refusals = Path.read_text, [2]

    def read_text(self, *a, **kw):
        if self == pid_file and refusals[0]:
            refusals[0] -= 1
            raise PermissionError(13, "in use")
        return real(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", read_text)
    writer = _Fake(created=0.0)
    _fake_open(monkeypatch, writer)
    assert process_helpers.pid_in(pid_file) is None  # a refused read: not there yet
    assert end_own_pid_file(pid_file) is True and writer.ended == [False]
    refusals[0] = 10**6  # never readable: bounded
    t0 = time.monotonic()
    assert end_own_pid_file(pid_file, retry_s=0.2) is False
    assert time.monotonic() - t0 < 5
