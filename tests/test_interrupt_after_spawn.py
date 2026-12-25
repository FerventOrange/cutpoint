"""A Ctrl+C right after ffmpeg started, before the code that waits for it has it, stops it.

The KeyboardInterrupt is raised exactly there: the test's ``_spawn`` starts the real child,
waits until it (and a watched child's grandchild) runs, and raises instead of returning it, as
a Ctrl+C that lands as ``_spawn`` returns. The children are small Python programs standing in
for ffmpeg that ignore SIGINT and end by themselves after a while; each is killed afterwards
with the ``Popen`` methods as they were before the test."""

from __future__ import annotations

import ctypes
import gc
import os
import signal
import subprocess
import sys
import time
import warnings
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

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


# -- a Ctrl+C inside the watched tree's start or as it returns (follow-up to #2129)


def _wrapper(pid: Path, grand: Path) -> str:
    """A child that ignores SIGINT and starts a grandchild that ignores it too."""
    return (
        pid_line(pid)
        + "import signal, subprocess, sys\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        + f"subprocess.call([sys.executable, '-c', {pid_line(grand) + IGNORES!r}])\n"
    )


class Once:
    """An interrupt the test injects: it fires once, and never after the test (a finalizer)."""

    def __init__(self, request) -> None:
        self.armed = True
        request.addfinalizer(self.disarm)

    def disarm(self) -> None:
        self.armed = False

    def fire(self, trap: Trap, *pid_files: Path) -> None:
        """Wait for ``pid_files`` (the stand-ins run), disarm, raise KeyboardInterrupt."""
        for pid_file in pid_files:
            written(pid_file)
        self.armed = False
        trap.raised_at = time.monotonic()
        raise KeyboardInterrupt


def _assert_tree_stopped(trap: Trap, scope: ChildScope, grand: Path) -> None:
    assert_stopped(trap, MARGIN_S, scope)
    assert gone(int(grand.read_text())), "the grandchild still runs"
    (child,) = trap.started
    pipes = [p for p in (child.stdout, child.stderr) if p is not None]
    assert pipes and all(p.closed for p in pipes), "a pipe of the stopped child is open"


@pytest.mark.skipif(os.name == "nt", reason="POSIX: the child runs (and starts) at once")
def test_a_ctrl_c_as_the_tree_is_made_kills_the_grandchild(trap, monkeypatch, tmp_path, request):
    """The interrupt lands as ProcessTree(proc) returns, before _watched has the tree: the
    tree is on the child already, so the grandchild the child started is killed too."""
    monkeypatch.setattr(procs, "INTERRUPT_GRACE_S", OLD_S)
    pid, grand = tmp_path / "child.pid", tmp_path / "grandchild.pid"
    stand_in(monkeypatch, _wrapper(pid, grand))
    once = Once(request)

    class Interrupted(procs.ProcessTree):
        def __init__(self, proc) -> None:
            super().__init__(proc)
            if once.armed:
                once.fire(trap, pid, grand)  # as a Ctrl+C at the return of the call

    monkeypatch.setattr(procs, "ProcessTree", Interrupted)
    with ffmpeg_utils.child_scope(ChildScope()) as scope, pytest.raises(KeyboardInterrupt):
        ffmpeg_utils.run(["ffmpeg"], watch=Watch("t.mp4", None, None))
    assert not once.armed, "the interrupt was not injected"
    _assert_tree_stopped(trap, scope, grand)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux: the start reads /proc")
def test_a_ctrl_c_inside_the_trees_start_kills_the_grandchild(trap, monkeypatch, tmp_path, request):
    """The interrupt lands in the tree's start, after its /proc read of the child and before
    the child is listed: the half-made tree still finds and kills the grandchild."""
    monkeypatch.setattr(procs, "INTERRUPT_GRACE_S", OLD_S)
    pid, grand = tmp_path / "child.pid", tmp_path / "grandchild.pid"
    stand_in(monkeypatch, _wrapper(pid, grand))
    once = Once(request)
    real = procs._proc_stat

    def proc_stat(p: int):
        if once.armed and trap.started and p == trap.started[0].pid:
            written(pid)
            written(grand)  # the grandchild runs before the read below
            real(p)  # the real work, then the interrupt as it returns
            once.fire(trap)
        return real(p)

    monkeypatch.setattr(procs, "_proc_stat", proc_stat)
    with ffmpeg_utils.child_scope(ChildScope()) as scope, pytest.raises(KeyboardInterrupt):
        ffmpeg_utils.run(["ffmpeg"], watch=Watch("t.mp4", None, None))
    assert not once.armed, "the interrupt was not injected"
    _assert_tree_stopped(trap, scope, grand)


@pytest.mark.skipif(os.name == "nt", reason="Windows: communicate's reader threads close them")
def test_an_interrupted_watched_childs_pipes_are_closed(trap, monkeypatch, tmp_path, request):
    """Leftover B: a Ctrl+C while the watched child runs kills its tree and closes its pipes,
    so none is left to the garbage collector (an "unclosed file" ResourceWarning)."""
    monkeypatch.setattr(ffmpeg_utils, "POLL_S", 0.05)
    pid = tmp_path / "child.pid"
    stand_in(monkeypatch, pid_line(pid) + IGNORES)
    once = Once(request)
    real = procs.ProcessTree.sample

    def sample(self):
        if once.armed and pid.exists():
            once.fire(trap, pid)  # in the watch loop: communicate has read
        return real(self)

    monkeypatch.setattr(procs.ProcessTree, "sample", sample)
    with warnings.catch_warnings():  # what earlier tests of this worker left: not counted
        warnings.simplefilter("ignore", ResourceWarning)
        gc.collect()
    with ffmpeg_utils.child_scope(ChildScope()) as scope, pytest.raises(KeyboardInterrupt):
        ffmpeg_utils.run(["ffmpeg"], watch=Watch("t.mp4", None, None))
    assert not once.armed, "the interrupt was not injected"
    assert_stopped(trap, GRACE_S + MARGIN_S, scope)
    _assert_nothing_left(trap)


def _assert_nothing_left(trap: Trap) -> None:
    (child,) = trap.started
    pipes = [p for p in (child.stdout, child.stderr) if p is not None]
    assert pipes and all(p.closed for p in pipes), "a pipe of the child is open"
    trap.started.clear()  # the last reference: its pid file still has it for the teardown
    del child, pipes
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", ResourceWarning)
        gc.collect()
    left = [str(w.message) for w in seen if issubclass(w.category, ResourceWarning)]
    assert not left, f"left to the garbage collector: {left}"


def test_a_healthy_decode_closes_its_stderr(trap, monkeypatch):
    """Leftover B: decode_raw's stderr reader closes the pipe at its end (on main it was left
    to the garbage collector on every run)."""
    stand_in(
        monkeypatch,
        "import sys\nsys.stderr.write('a line\\n')\nsys.stdout.buffer.write(bytes(24))\n",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)
        gc.collect()
    frames = list(ffmpeg_utils.decode_raw("x.mp4", size=(2, 2), hwaccel=None))
    assert len(frames) == 2
    (child,) = trap.started
    deadline = time.monotonic() + START_S
    while not child.stderr.closed:  # its reader thread closes it as its last read ends
        assert time.monotonic() < deadline, f"stderr still open after {START_S:g} s"
        time.sleep(0.02)
    del child, frames
    _assert_nothing_left(trap)


# -- the tree's Windows job handle, on a fake kernel32 and ntdll (handle-state logic only)


class _FakeChild:
    """A suspended child for ProcessTree's Windows start: ``kill`` ends it."""

    stdout = stderr = None

    def __init__(self) -> None:
        self._handle, self.pid, self.returncode = 5, 1005, None
        self.kills = 0

    def kill(self) -> None:
        self.kills += 1
        self.returncode = 1

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("ffmpeg", timeout)
        return self.returncode


class _Win:
    """kernel32 and ntdll as ProcessTree uses them; ``calls`` records what ran, and each close
    records whether the tree still had the handle set then. ``resume``: NtResumeProcess's
    status; ``after_resume``: raised once it has resumed (a Ctrl+C as the call returns)."""

    def __init__(self, resume: int = 0, after_resume: BaseException | None = None) -> None:
        self.calls: list[tuple] = []
        self.child = _FakeChild()
        self.resume, self.after_resume = resume, after_resume

        def fn(f):  # a plain function: the code under test sets argtypes and restype on it
            return lambda *a: f(*a)

        self.CreateJobObjectW = fn(lambda _a, _n: self.calls.append(("create",)) or 77)
        self.AssignProcessToJobObject = fn(lambda job, _h: self.calls.append(("assign", job)) or 1)
        self.TerminateJobObject = fn(self._terminate)
        self.QueryInformationJobObject = fn(lambda *a: self.calls.append(("query",)) or 0)
        self.NtResumeProcess = fn(self._resume)
        self.CloseHandle = fn(self._close)

    def _terminate(self, job, _code):
        self.calls.append(("terminate", job))
        self.child.kill()
        return 1

    def _resume(self, _handle):
        self.calls.append(("resume",))
        if self.after_resume is not None:
            err, self.after_resume = self.after_resume, None
            raise err
        return self.resume

    def _close(self, handle):
        tree = getattr(self.child, "watch_tree", None)
        self.calls.append(("close", handle.value, tree is not None and tree._job is not None))
        return 1


@pytest.fixture
def win(monkeypatch):
    def install(**kw) -> _Win:
        fake = _Win(**kw)
        monkeypatch.setattr(ctypes, "WinDLL", lambda _name, **_: fake, raising=False)
        monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
        monkeypatch.setattr(procs, "sys", SimpleNamespace(platform="win32"))
        monkeypatch.setattr(procs, "os", SimpleNamespace(name="nt"))
        monkeypatch.setattr(
            procs.subprocess, "run", lambda args, **_: fake.calls.append(("taskkill", *args[1:3]))
        )
        return fake

    return install


def test_a_failed_resume_leaves_no_closed_handle_set(win):
    """The failed resume kills the job and closes its handle, unset first; a later kill (the
    caller's stop finds the tree on the child) never ends the closed handle's job, it kills
    the child; alive() and a second close() do not touch the handle either."""
    fake = win(resume=0xC000010A)
    with pytest.raises(OSError, match="could not be resumed"):
        procs.ProcessTree(fake.child)  # type: ignore[arg-type]
    tree = fake.child.watch_tree
    assert tree._job is None
    assert fake.calls == [
        ("create",), ("assign", 77), ("resume",), ("terminate", 77), ("close", 77, False)
    ]  # fmt: skip
    fake.calls.clear()
    kills = fake.child.kills
    tree.kill()
    assert fake.calls == [("taskkill", "/PID", "1005")]  # no TerminateJobObject
    assert fake.child.kills == kills + 1, "the child was not killed by its Popen"
    assert tree.alive() is False
    tree.close()
    tree.close()
    assert fake.calls == [("taskkill", "/PID", "1005")]


def test_close_unsets_the_handle_before_it_closes_it(win):
    fake = win()
    tree = procs.ProcessTree(fake.child)  # type: ignore[arg-type]
    assert tree._job == 77
    tree.close()
    tree.close()
    assert [c for c in fake.calls if c[0] == "close"] == [("close", 77, False)]
    tree.kill()
    assert ("terminate", 77) not in fake.calls


def test_a_watched_failed_resume_is_an_ffmpeg_error_and_ends_no_closed_job(win):
    """Through _watched: the tree that raised is on the child, its kill there runs after the
    handle was closed, so TerminateJobObject ran once (before the close), never after it."""
    fake = win(resume=0xC000010A)
    scope = ChildScope()
    scope.add(fake.child)  # type: ignore[arg-type]
    with pytest.raises(ffmpeg_utils.FFmpegError, match="could not be started"):
        ffmpeg_utils._watched(fake.child, scope, None, "ffmpeg", Watch("t", None, None), held=[])  # type: ignore[arg-type]
    names = [c[0] for c in fake.calls]
    assert names.count("terminate") == 1
    assert names.index("terminate") < names.index("close")
    assert fake.child not in scope._procs


def test_a_ctrl_c_right_after_the_resume_ends_the_job(win):
    """Leftover A on Windows: the interrupt lands as NtResumeProcess returns (the child may
    have started a grandchild in the job): _watched's stop ends the whole job, then closes."""
    fake = win(after_resume=KeyboardInterrupt())
    scope = ChildScope()
    scope.add(fake.child)  # type: ignore[arg-type]
    with pytest.raises(KeyboardInterrupt):
        ffmpeg_utils._watched(fake.child, scope, None, "ffmpeg", Watch("t", None, None), held=[])  # type: ignore[arg-type]
    names = [c[0] for c in fake.calls]
    assert "terminate" in names, "the job (the grandchild with it) was not ended"
    assert names.index("terminate") < names.index("close")
    assert [c for c in fake.calls if c[0] == "close"] == [("close", 77, False)]
    assert fake.child.returncode is not None and fake.child not in scope._procs
