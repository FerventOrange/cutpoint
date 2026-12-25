"""A Ctrl+C right after ffmpeg started, before the code that waits for it has it, stops it.

The KeyboardInterrupt is raised exactly there: the test's ``_spawn`` starts the real child,
waits until it (and a watched child's grandchild) runs, and raises instead of returning it, as
a Ctrl+C that lands as ``_spawn`` returns. The children are small Python programs standing in
for ffmpeg that ignore SIGINT and end by themselves after a while; each is killed afterwards
with the ``Popen`` methods as they were before the test."""

from __future__ import annotations

import gc
import os
import signal
import subprocess
import sys
import time
import warnings
from contextlib import suppress
from pathlib import Path

import pytest

from cutpoint import ffmpeg_utils, procs
from cutpoint.ffmpeg_utils import ChildScope, Watch

GRACE_S = 0.5  # INTERRUPT_GRACE_S of the tests
OLD_S = 30.0  # SOFT_STOP_S of the tests: a stop that waited it would be far over the bounds
MARGIN_S = 8.0  # a kill and its reaping take milliseconds; this is for a loaded machine
START_S = 30.0  # a process start on a loaded machine
# The base interpreter: on Windows a venv's python.exe is a launcher whose kill would leave
# the real interpreter running
PYTHON = getattr(sys, "_base_executable", sys.executable)
KILL = getattr(signal, "SIGKILL", signal.SIGTERM)
IGNORES = "import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\ntime.sleep(25)\n"


def pid_line(path: Path) -> str:
    tmp = f"{path}.tmp"
    return f"import os; open({tmp!r}, 'w').write(str(os.getpid())); os.replace({tmp!r}, {str(path)!r})\n"


def written(path: Path) -> int:
    deadline = time.monotonic() + START_S
    while not path.exists():
        assert time.monotonic() < deadline, f"{path.name} not written within {START_S:g} s"
        time.sleep(0.02)
    return int(path.read_text())


def gone(pid: int) -> bool:
    deadline = time.monotonic() + 10
    while procs.pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)  # a killed process of another parent is reaped by init
    if procs.pid_alive(pid) and sys.platform.startswith("linux"):
        with suppress(OSError, IndexError):  # a zombie has ended
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    return not procs.pid_alive(pid)


class Trap:
    """The test's ``_spawn``: every child is kept in :attr:`started`; while :attr:`armed`, the
    first call waits for ``pid_files`` and raises KeyboardInterrupt instead of returning (it
    disarms first). :attr:`raised_at`: when."""

    def __init__(self, tmp_path: Path) -> None:
        self.started: list[subprocess.Popen] = []
        self.armed = False
        self.pid_files: list[Path] = []
        self.raised_at = 0.0
        self.tmp_path = tmp_path

    def arm(self, *pid_files: Path) -> None:
        self.pid_files = list(pid_files)
        self.armed = True


@pytest.fixture
def trap(monkeypatch, tmp_path):
    """``ffmpeg``/``ffprobe`` run the stand-in code the test sets (:func:`stand_in`)."""
    monkeypatch.setattr(procs, "INTERRUPT_GRACE_S", GRACE_S)
    monkeypatch.setattr(procs, "SOFT_STOP_S", OLD_S)
    trap = Trap(tmp_path)
    spawn = ffmpeg_utils._spawn
    kill, wait = subprocess.Popen.kill, subprocess.Popen.wait

    def spawning(*a, **kw):
        proc = spawn(*a, **kw)
        trap.started.append(proc)
        if trap.armed:
            trap.armed = False
            for pid_file in trap.pid_files:
                written(pid_file)
            trap.raised_at = time.monotonic()
            raise KeyboardInterrupt  # as a Ctrl+C that lands as _spawn returns
        return proc

    monkeypatch.setattr(ffmpeg_utils, "_spawn", spawning)
    yield trap
    trap.armed = False  # first: nothing below may raise the test's interrupt
    for proc in trap.started:
        with suppress(OSError):
            kill(proc)
        with suppress(subprocess.TimeoutExpired):
            wait(proc, 10)
    for pid_file in tmp_path.glob("*.pid"):
        pid = int(pid_file.read_text())
        if procs.pid_alive(pid):
            with suppress(OSError):
                os.kill(pid, KILL)


def stand_in(monkeypatch, code: str) -> None:
    monkeypatch.setattr(ffmpeg_utils, "_command", lambda _tool, _args: [PYTHON, "-c", code])


def assert_stopped(trap: Trap, bound: float, scope: ChildScope | None = None) -> None:
    elapsed = time.monotonic() - trap.raised_at
    (child,) = trap.started
    assert child.returncode is not None, "the child was left running"
    assert gone(child.pid), f"the child (pid {child.pid}) still runs"
    assert elapsed < bound, f"stopped in {elapsed:.1f} s"
    if scope is not None:
        assert child not in scope._procs, "the child stayed in its scope"


def test_an_unwatched_run(trap, monkeypatch, tmp_path):
    """Stopped as an interrupted run(): INTERRUPT_GRACE_S, then killed."""
    pid = tmp_path / "child.pid"
    stand_in(monkeypatch, pid_line(pid) + IGNORES)
    trap.arm(pid)
    with ffmpeg_utils.child_scope(ChildScope()) as scope, pytest.raises(KeyboardInterrupt):
        ffmpeg_utils.run(["ffmpeg"])
    assert_stopped(trap, GRACE_S + MARGIN_S, scope)


def test_a_probe(trap, monkeypatch, tmp_path):
    """A probe is killed at once, even when the grace of run() children is long."""
    monkeypatch.setattr(procs, "INTERRUPT_GRACE_S", OLD_S)
    pid = tmp_path / "child.pid"
    stand_in(monkeypatch, pid_line(pid) + IGNORES)
    trap.arm(pid)
    with ffmpeg_utils.child_scope(ChildScope()) as scope, pytest.raises(KeyboardInterrupt):
        ffmpeg_utils._exec("ffprobe", [], None, "x.mp4")
    assert_stopped(trap, MARGIN_S, scope)


_HELD = {
    "run": lambda: ffmpeg_utils.run(["ffmpeg"]),
    "probe": lambda: ffmpeg_utils._exec("ffprobe", [], None, "x.mp4"),
    "run_progress": lambda: ffmpeg_utils.run_progress(["ffmpeg"], 9, "t"),
    "decode_raw": lambda: next(ffmpeg_utils.decode_raw("x.mp4", size=(2, 2), hwaccel=None)),
}


@pytest.mark.parametrize("call", _HELD)
def test_the_stopped_childs_pipes_are_closed(trap, monkeypatch, tmp_path, call):
    """Review note (b): the guard closes the output pipes it stopped (none was read yet), so
    none is left to the garbage collector (an "unclosed file" ResourceWarning)."""
    monkeypatch.setattr(procs, "SOFT_STOP_S", GRACE_S)  # run_progress's grace
    pid = tmp_path / "child.pid"
    stand_in(monkeypatch, pid_line(pid) + IGNORES)
    with warnings.catch_warnings():  # what earlier tests of this worker left: not counted
        warnings.simplefilter("ignore", ResourceWarning)
        gc.collect()
    trap.arm(pid)
    with pytest.raises(KeyboardInterrupt):
        _HELD[call]()
    (child,) = trap.started
    assert child.returncode is not None, "the child was left running"
    pipes = [p for p in (child.stdout, child.stderr) if p is not None]
    assert pipes and all(p.closed for p in pipes), "a pipe of the stopped child is open"
    trap.started.clear()  # the last reference: its pid file still has it for the teardown
    del child, pipes
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", ResourceWarning)
        gc.collect()
    left = [str(w.message) for w in seen if issubclass(w.category, ResourceWarning)]
    assert not left, f"left to the garbage collector: {left}"


def test_a_probe_interrupted_inside_spawn(trap, monkeypatch, tmp_path):
    """Review F1: a Ctrl+C in _spawn's registration (the caller already holds the child) is
    stopped once, by the caller, by a probe's rule: killed at once, not after SOFT_STOP_S."""
    monkeypatch.setattr(procs, "INTERRUPT_GRACE_S", OLD_S)
    pid = tmp_path / "child.pid"
    stand_in(monkeypatch, pid_line(pid) + IGNORES)
    scope = ChildScope()
    real_add = scope.add

    def add(proc):
        real_add(proc)
        trap.started.append(proc)  # _spawn does not return it: kept for the teardown
        if trap.armed:
            trap.armed = False
            written(pid)
            trap.raised_at = time.monotonic()
            raise KeyboardInterrupt  # as a Ctrl+C inside _spawn, after the holder has it
        return None

    monkeypatch.setattr(scope, "add", add)
    trap.armed = True  # fires in scope.add, not in the test's _spawn (it never returns)
    with ffmpeg_utils.child_scope(scope), pytest.raises(KeyboardInterrupt):
        ffmpeg_utils._exec("ffprobe", [], None, "x.mp4")
    assert_stopped(trap, MARGIN_S, scope)


@pytest.mark.skipif(os.name == "nt", reason="Windows: a watched child is still suspended")
def test_a_watched_run_and_its_grandchild(trap, monkeypatch, tmp_path):
    """No tree was made yet: the child and the ffmpeg it started are killed at once."""
    monkeypatch.setattr(procs, "INTERRUPT_GRACE_S", OLD_S)
    pid, grand = tmp_path / "child.pid", tmp_path / "grandchild.pid"
    wrapper = (
        pid_line(pid)
        + "import signal, subprocess, sys\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        + f"subprocess.call([sys.executable, '-c', {pid_line(grand) + IGNORES!r}])\n"
    )
    stand_in(monkeypatch, wrapper)
    trap.arm(pid, grand)
    with ffmpeg_utils.child_scope(ChildScope()) as scope, pytest.raises(KeyboardInterrupt):
        ffmpeg_utils.run(["ffmpeg"], watch=Watch("t.mp4", None, None))
    assert_stopped(trap, MARGIN_S, scope)
    assert gone(int(grand.read_text())), "the grandchild still runs"


def test_run_progress(trap, monkeypatch, tmp_path):
    """Stopped as in its wait (SOFT_STOP_S, made short here); its reader thread ends."""
    monkeypatch.setattr(procs, "SOFT_STOP_S", GRACE_S)
    pid = tmp_path / "child.pid"
    stand_in(monkeypatch, pid_line(pid) + IGNORES)
    trap.arm(pid)
    with pytest.raises(KeyboardInterrupt):
        ffmpeg_utils.run_progress(["ffmpeg"], 9, "t")
    assert_stopped(trap, GRACE_S + MARGIN_S)


def test_decode_raw(trap, monkeypatch, tmp_path):
    """A decode pass is killed at once, as one whose consumer stopped."""
    pid = tmp_path / "child.pid"
    stand_in(monkeypatch, pid_line(pid) + IGNORES)
    trap.arm(pid)
    frames = ffmpeg_utils.decode_raw("x.mp4", size=(2, 2), hwaccel=None, timeout=300.0)
    with ffmpeg_utils.child_scope(ChildScope()) as scope, pytest.raises(KeyboardInterrupt):
        next(frames)
    assert_stopped(trap, MARGIN_S, scope)
