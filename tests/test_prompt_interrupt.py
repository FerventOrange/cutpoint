"""Ctrl+C stops a :func:`ffmpeg_utils.run` promptly even when its ffmpeg does not die of it.

On Windows an untimed ``communicate`` or ``wait`` does not see Ctrl+C while the child runs; a
timed one raises KeyboardInterrupt when its step ends. So an untimed child wait is made of
:data:`ffmpeg_utils.POLL_S` steps, and an interrupted ``run()`` child (its output is removed
anyway) gets :data:`procs.INTERRUPT_GRACE_S`, not ``SOFT_STOP_S``, before the kill. The
children are small Python programs standing in for ffmpeg; ``SOFT_STOP_S`` is made long, so a
stop that still waited for it would be far over the bounds."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import pytest

from cutpoint import ffmpeg_utils, procs
from cutpoint.ffmpeg_utils import Watch

GRACE_S = 0.5  # INTERRUPT_GRACE_S of the tests
OLD_S = 30.0  # SOFT_STOP_S of the tests: the wait an interrupted child got before
MARGIN_S = 8.0  # a kill and its reaping take milliseconds; this is for a loaded machine
# The base interpreter: on Windows a venv's python.exe is a launcher whose kill would leave
# the real interpreter running
PYTHON = getattr(sys, "_base_executable", sys.executable)
IGNORE_SIGINT = "import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\n"
IGNORES = IGNORE_SIGINT + "time.sleep(60)\n"
WRAP = "import subprocess, sys; sys.exit(subprocess.call([sys.executable, '-c', sys.argv[1]]))"
KILL = getattr(signal, "SIGKILL", signal.SIGTERM)


def pid_line(path: Path) -> str:
    tmp = f"{path}.tmp"
    return f"import os; open({tmp!r}, 'w').write(str(os.getpid())); os.replace({tmp!r}, {str(path)!r})\n"


def until_exists(path: Path) -> None:
    deadline = time.monotonic() + 60
    while not path.exists():
        assert time.monotonic() < deadline, f"{path.name} never written"
        time.sleep(0.02)


def wait_for(path: Path) -> int:
    until_exists(path)
    return int(path.read_text())


def gone(pid: int) -> bool:
    deadline = time.monotonic() + 5
    while procs.pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)  # a killed process of another parent is reaped by init
    if procs.pid_alive(pid) and sys.platform.startswith("linux"):
        with suppress(OSError, IndexError):  # a zombie has ended
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    return not procs.pid_alive(pid)


# The stand-in for ffmpeg: the options before ``-c`` (those the code under test adds, such as
# run_progress's ``-progress pipe:1 -nostats``) are ignored; the code after it runs with what
# follows as its argv, as ``python -c``. Handed to python itself, ``-progress`` is ``-p``: python
# exits 2 at once (review: the CI failure of the run_progress case).
STANDIN = """\
import sys
at = sys.argv.index("-c", 1)
code, sys.argv = sys.argv[at + 1], ["-c", *sys.argv[at + 2 :]]
exec(compile(code, "<stand-in>", "exec"), {"__name__": "__main__"})
"""


class Started(list):
    """The children a test started. ``live``: the test runs; the interrupts a test arms raise
    only then, so a test that ends early never interrupts its teardown or the pytest worker."""

    live = True


@pytest.fixture
def children(monkeypatch, tmp_path):
    """``run(["ffmpeg", *args])`` runs the stand-in with ``args``; the list gets every child
    started, and each of them, and every pid written to ``tmp_path/*.pid``, is killed
    afterwards, with the ``Popen`` methods as they were before the test patched any."""
    standin = tmp_path / "standin.py"
    standin.write_text(STANDIN, encoding="utf-8")
    monkeypatch.setattr(procs, "INTERRUPT_GRACE_S", GRACE_S)
    monkeypatch.setattr(procs, "SOFT_STOP_S", OLD_S)
    monkeypatch.setattr(ffmpeg_utils, "_command", lambda _tool, args: [PYTHON, str(standin), *args])
    started = Started()
    spawn = ffmpeg_utils._spawn
    kill, wait = subprocess.Popen.kill, subprocess.Popen.wait

    def recording(*a, **kw):
        started.append(spawn(*a, **kw))
        return started[-1]

    monkeypatch.setattr(ffmpeg_utils, "_spawn", recording)
    yield started
    started.live = False  # disarm first: nothing below may raise a test's interrupt
    for proc in started:
        with suppress(OSError):
            kill(proc)
        with suppress(subprocess.TimeoutExpired):
            wait(proc, 10)
    for pid_file in tmp_path.glob("*.pid"):
        pid = int(pid_file.read_text())
        if procs.pid_alive(pid):
            with suppress(OSError):
                os.kill(pid, KILL)


def interrupt_once(monkeypatch, method: str, children: Started) -> list:
    """The first ``Popen.<method>`` call while the test runs raises KeyboardInterrupt, as a
    timed wait does on Windows after a Ctrl+C; it records the call's timeout and the time it
    was raised."""
    real = getattr(subprocess.Popen, method)
    seen: list = []

    def interrupted(self, *a, **kw):
        if not seen and children.live:
            seen.append((a[0] if a else kw.get("timeout"), time.monotonic()))
            raise KeyboardInterrupt
        return real(self, *a, **kw)

    monkeypatch.setattr(subprocess.Popen, method, interrupted)
    return seen


_UNWATCHED = {
    "run": ("communicate", lambda: ffmpeg_utils.run(["ffmpeg", "-c", IGNORES])),
    "untimed-probe": (
        "communicate",
        lambda: ffmpeg_utils._exec("ffprobe", ["-c", IGNORES], None, "x.mp4"),
    ),
    "run_progress": (
        "wait",
        lambda: ffmpeg_utils.run_progress(["ffmpeg", "-c", IGNORES], 9, "t"),
    ),
}


@pytest.mark.parametrize("runner", _UNWATCHED)
def test_ctrl_c_stops_an_unwatched_child_that_ignores_it(children, monkeypatch, runner):
    """An untimed child wait is made of POLL_S steps (so Ctrl+C is seen on Windows), and a
    run() child that does not exit is killed after INTERRUPT_GRACE_S, not SOFT_STOP_S.
    run_progress keeps SOFT_STOP_S (its output is not always removed): only its steps count."""
    method, call = _UNWATCHED[runner]
    if runner == "run_progress":
        monkeypatch.setattr(procs, "SOFT_STOP_S", GRACE_S)
    seen = interrupt_once(monkeypatch, method, children)
    with pytest.raises(KeyboardInterrupt):
        call()
    elapsed = time.monotonic() - seen[0][1]
    assert seen[0][0] == ffmpeg_utils.POLL_S
    assert elapsed < GRACE_S + MARGIN_S, f"stopped in {elapsed:.1f} s"
    (child,) = children
    assert child.returncode is not None and gone(child.pid)


@pytest.mark.parametrize("timeout", [None, 300.0], ids=["untimed", "timed"])
def test_ctrl_c_kills_a_probe_at_once(children, monkeypatch, timeout):
    """Review F1: an _exec child (a probe) writes nothing, so it gets no grace: killed at the
    end of the step that saw the Ctrl+C even when the grace of run() children is long."""
    monkeypatch.setattr(procs, "INTERRUPT_GRACE_S", OLD_S)
    seen = interrupt_once(monkeypatch, "communicate", children)
    with pytest.raises(KeyboardInterrupt):
        ffmpeg_utils._exec("ffprobe", ["-c", IGNORES], timeout, "x.mp4")
    elapsed = time.monotonic() - seen[0][1]
    assert elapsed < MARGIN_S, f"stopped in {elapsed:.1f} s"
    (child,) = children
    assert child.returncode is not None and gone(child.pid)


def test_ctrl_c_before_the_watched_tree_runs_kills_the_child_at_once(children, monkeypatch):
    """Review F3: a Ctrl+C while the tree is made finds the child not yet running (on
    Windows still suspended: it cannot exit by itself), so it is killed without a grace."""
    monkeypatch.setattr(procs, "INTERRUPT_GRACE_S", OLD_S)

    real = procs.ProcessTree

    def interrupted(proc):
        if children.live:
            raise KeyboardInterrupt
        return real(proc)

    monkeypatch.setattr(procs, "ProcessTree", interrupted)
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        ffmpeg_utils.run(["ffmpeg", "-c", IGNORES], watch=Watch("t", None, None))
    elapsed = time.monotonic() - t0
    assert elapsed < MARGIN_S, f"stopped in {elapsed:.1f} s"
    (child,) = children
    assert child.returncode is not None and gone(child.pid)


def test_ctrl_c_stops_a_watched_tree_that_ignores_it(children, monkeypatch, tmp_path):
    """Watched: the whole tree (the ffmpeg behind a wrapper too) is killed after
    INTERRUPT_GRACE_S and has ended when the KeyboardInterrupt leaves."""
    monkeypatch.setattr(ffmpeg_utils, "POLL_S", 0.05)
    grandchild = tmp_path / "grandchild.pid"
    raised: list[float] = []
    real = procs.ProcessTree.sample

    def sample(self):
        if grandchild.exists() and not raised and children.live:
            raised.append(time.monotonic())
            raise KeyboardInterrupt
        return real(self)

    monkeypatch.setattr(procs.ProcessTree, "sample", sample)
    with pytest.raises(KeyboardInterrupt):
        ffmpeg_utils.run(
            ["ffmpeg", "-c", WRAP, pid_line(grandchild) + IGNORES], watch=Watch("t", None, None)
        )
    elapsed = time.monotonic() - raised[0]
    assert elapsed < GRACE_S + MARGIN_S, f"stopped in {elapsed:.1f} s"
    (child,) = children
    assert child.returncode is not None
    assert gone(int(grandchild.read_text()))


# Runs one run() whose child ignores SIGINT, and exits 130 on KeyboardInterrupt. The child
# writes its pid once it ignores SIGINT; the driver writes ``<pid_file>.waiting`` as it enters
# its wait for the child (a Ctrl+C before that is not what the test is about).
DRIVER = """\
import subprocess, sys
from cutpoint import ffmpeg_utils, procs

mode, pid_file = sys.argv[1], sys.argv[2]
procs.SOFT_STOP_S = float(sys.argv[3])
tmp = pid_file + ".tmp"
child = (
    sys.argv[4]
    + f"import os; open({tmp!r}, 'w').write(str(os.getpid())); os.replace({tmp!r}, {pid_file!r})\\n"
    + "import time; time.sleep(60)\\n"
)
communicate = subprocess.Popen.communicate


def waiting(self, *a, **kw):
    open(pid_file + ".waiting", "w").close()
    return communicate(self, *a, **kw)


subprocess.Popen.communicate = waiting
ffmpeg_utils._command = lambda _tool, args: [sys.executable, *args]
watch = ffmpeg_utils.Watch("t", None, None) if mode == "watched" else None
try:
    ffmpeg_utils.run(["ffmpeg", "-c", child], watch=watch)
except KeyboardInterrupt:
    sys.exit(130)
sys.exit(1)
"""


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
@pytest.mark.parametrize("mode", ["unwatched", "watched"])
@pytest.mark.parametrize("target", ["group", "python-only"])
def test_a_real_sigint_stops_a_run_whose_child_ignores_it(tmp_path, mode, target):
    """The terminal's Ctrl+C (SIGINT to the group) or an IDE's stop (SIGINT to Python only):
    exit 130 within INTERRUPT_GRACE_S and a margin, the child gone."""
    pid_file = tmp_path / "child.pid"
    driver = subprocess.Popen(
        [sys.executable, "-c", DRIVER, mode, str(pid_file), str(OLD_S), IGNORE_SIGINT],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    child = None
    try:
        child = wait_for(pid_file)
        # the order: the child ignores SIGINT (its pid file), the driver is in its wait for it
        until_exists(Path(f"{pid_file}.waiting"))
        t0 = time.monotonic()
        if target == "group":
            os.killpg(driver.pid, signal.SIGINT)
        else:
            os.kill(driver.pid, signal.SIGINT)
        out = driver.communicate(timeout=OLD_S + MARGIN_S)[0]
        elapsed = time.monotonic() - t0
        assert driver.returncode == 130, out.decode(errors="replace")
        assert elapsed < procs.INTERRUPT_GRACE_S + MARGIN_S, f"exited in {elapsed:.1f} s"
        assert gone(child)
    finally:
        with suppress(OSError):
            os.killpg(driver.pid, signal.SIGKILL)
        with suppress(subprocess.TimeoutExpired):
            driver.communicate(timeout=10)
        if child is not None and procs.pid_alive(child):
            with suppress(OSError):
                os.kill(child, signal.SIGKILL)


# a line to stdout and one to stderr at once, then every 0.5 s for 3 s, the last as it exits
TALKS = """\
import sys, time
for i in range(7):
    if i:
        time.sleep(0.5)
    print(f"o{i}", flush=True)
    print(f"e{i}", file=sys.stderr, flush=True)
"""


def test_the_steps_keep_all_the_output_in_order(children, monkeypatch):
    monkeypatch.setattr(ffmpeg_utils, "POLL_S", 0.3)
    real = subprocess.Popen.communicate
    steps: list = []

    def counted(self, *a, **kw):
        steps.append(kw.get("timeout"))
        return real(self, *a, **kw)

    monkeypatch.setattr(subprocess.Popen, "communicate", counted)
    out = ffmpeg_utils.run(["ffmpeg", "-c", TALKS])
    lines = [f"o{i}\n" for i in range(7)] + [f"e{i}\n" for i in range(7)]
    assert out == "".join(lines)  # stdout, then stderr: each whole, once, in order
    assert len(steps) >= 3 and set(steps) == {0.3}  # several steps went by


def pipes_closed(proc: subprocess.Popen) -> bool:
    """Whether both output pipes of a timed-out ``proc`` are closed: at once (POSIX, closed by
    the timeout), or once communicate's reader threads reach the end (Windows)."""
    deadline = time.monotonic() + 5
    while not (proc.stdout.closed and proc.stderr.closed) and time.monotonic() < deadline:
        time.sleep(0.02)
    return proc.stdout.closed and proc.stderr.closed


def spy_steps(monkeypatch, children: Started, interrupt_at: int | None = None) -> list:
    """Record the timeout of every ``Popen.communicate``; the ``interrupt_at``-th (1-based)
    raises KeyboardInterrupt instead while the test runs (Ctrl+C at the end of that step); its
    time is kept."""
    real = subprocess.Popen.communicate
    steps: list = []

    def counted(self, *a, **kw):
        steps.append(kw.get("timeout"))
        if len(steps) == interrupt_at and children.live:
            steps.append(time.monotonic())
            raise KeyboardInterrupt
        return real(self, *a, **kw)

    monkeypatch.setattr(subprocess.Popen, "communicate", counted)
    return steps


def stepped_clock(monkeypatch, steps: list) -> None:
    """``ffmpeg_utils``' monotonic clock advances by exactly the timeout of each step taken
    (``steps``), so the steps' arithmetic does not depend on how late a loaded runner wakes a
    timed ``communicate``; the real waits still take place."""
    base = time.monotonic()
    clock = SimpleNamespace(**{**vars(time), "monotonic": lambda: base + sum(steps)})
    monkeypatch.setattr(ffmpeg_utils, "time", clock)


def test_a_callers_timeout_is_read_in_steps_to_the_same_deadline(children, monkeypatch):
    """1.0 s with POLL_S 0.3: steps 0.3, 0.3, 0.3 and the rest, so the error comes at 1.0 s,
    not at a step's end (0.3 or 1.2), with the caller's words; the child is killed."""
    monkeypatch.setattr(ffmpeg_utils, "POLL_S", 0.3)
    steps = spy_steps(monkeypatch, children)
    stepped_clock(monkeypatch, steps)
    t0 = time.monotonic()
    with pytest.raises(ffmpeg_utils.FFmpegError, match=r"^ffmpeg timed out after 1s$") as err:
        ffmpeg_utils.run(["ffmpeg", "-c", "import time; time.sleep(60)"], timeout=1.0)
    elapsed = time.monotonic() - t0
    assert err.value.__cause__.timeout == 1.0
    timed = steps  # after the kill only the child is waited for: no communicate
    assert len(timed) >= 4
    assert max(timed) <= 0.3 and timed[-1] < 0.3 and sum(timed) <= 1.0 + 1e-6
    assert 1.0 <= elapsed < 1.0 + MARGIN_S, f"timed out after {elapsed:.2f} s"
    (child,) = children
    assert child.returncode is not None and gone(child.pid)
    assert pipes_closed(child)  # review F4: no pipe left open (ResourceWarning) after a timeout


def test_ctrl_c_during_a_callers_timeout_is_raised_at_once(children, monkeypatch):
    monkeypatch.setattr(ffmpeg_utils, "POLL_S", 0.3)
    steps = spy_steps(monkeypatch, children, interrupt_at=2)
    with pytest.raises(KeyboardInterrupt):
        ffmpeg_utils.run(["ffmpeg", "-c", IGNORES], timeout=60)
    elapsed = time.monotonic() - steps[2]
    assert steps[:2] == [0.3, 0.3]
    assert elapsed < GRACE_S + MARGIN_S, f"stopped in {elapsed:.1f} s"
    (child,) = children
    assert child.returncode is not None and gone(child.pid)


class _Waits:
    """A child for ``stop_child`` that never exits by itself; ``wait`` records its timeout
    and raises ``raises[n]`` at the n-th wait."""

    def __init__(self, raises: dict[int, BaseException] | None = None, killable=True) -> None:
        self.raises, self.calls, self.returncode, self.pid = raises or {}, [], None, 7
        self.killable = killable

    def wait(self, timeout=None):
        self.calls.append(("wait", timeout))
        if len(self.calls) in self.raises:
            raise self.raises[len(self.calls)]
        if self.returncode is None:
            raise subprocess.TimeoutExpired("ffmpeg", timeout)
        return self.returncode

    def poll(self):
        return self.returncode

    def kill(self) -> None:
        self.calls.append(("kill",))
        if self.killable:
            self.returncode = -9


def test_the_grace_is_waited_in_steps_and_a_second_ctrl_c_ends_it(monkeypatch):
    """On Windows a wait does not see Ctrl+C until it ends: the grace is equal waits of at
    most STEP_S, and a second Ctrl+C in one of them kills the child at once."""
    monkeypatch.setattr(procs, "STEP_S", 0.2)
    monkeypatch.setattr(procs, "SOFT_STOP_S", 5.0)
    proc = _Waits()
    procs.stop_child(proc, KeyboardInterrupt(), grace=1.0)  # type: ignore[arg-type]
    waits = [c[1] for c in proc.calls[:-2]]
    assert waits == pytest.approx([0.2] * 5) and proc.calls[-2:] == [("kill",), ("wait", 5.0)]
    second = KeyboardInterrupt()
    proc = _Waits(raises={2: second})
    with pytest.raises(KeyboardInterrupt) as err:
        procs.stop_child(proc, KeyboardInterrupt(), grace=1.0)  # type: ignore[arg-type]
    assert err.value is second
    assert proc.calls[2:] == [("kill",), ("wait", 5.0)]  # killed after the second step


class _Tree:
    """A :class:`procs.ProcessTree` stand-in: ``kill`` kills the child, nothing else runs."""

    def __init__(self, proc: _Waits) -> None:
        self.proc = proc

    def kill(self) -> None:
        self.proc.kill()

    def alive(self) -> bool:
        return False


def test_every_wait_of_a_watched_stop_is_a_step(monkeypatch):
    """Review F2: the grace and the wait after the tree's kill (KILL_WAIT_S) are steps of at
    most STEP_S, so on Windows a second Ctrl+C is seen during either."""
    monkeypatch.setattr(procs, "STEP_S", 0.2)
    monkeypatch.setattr(procs, "INTERRUPT_GRACE_S", 0.4)
    monkeypatch.setattr(ffmpeg_utils, "KILL_WAIT_S", 1.0)
    proc = _Waits(killable=False)  # it does not end even after the kill
    ffmpeg_utils._stop_watched(proc, _Tree(proc), KeyboardInterrupt())  # type: ignore[arg-type]
    waits = [c[1] for c in proc.calls if c[0] == "wait"]
    assert proc.calls.count(("kill",)) == 1
    assert len(waits) == 2 + 5 and max(waits) <= 0.2 + 1e-9


# a child that starts a grandchild holding its pipes (a wrapper, a shim), then hangs itself
HOLDS_PIPES = """\
import subprocess, sys
subprocess.Popen([sys.executable, "-c", sys.argv[1]])
import time; time.sleep(60)
"""


def test_a_timed_out_child_whose_grandchild_holds_the_pipes_is_not_waited_for(
    children, monkeypatch, tmp_path
):
    """Review F1: after the caller's timeout only the killed child is waited for; a process
    it started that keeps the pipes open does not hold up the timeout error."""
    grandchild = tmp_path / "grandchild.pid"
    real = subprocess.Popen.communicate
    seen: list[float] = []

    def once_the_grandchild_runs(self, *a, **kw):
        # the order: the grandchild holds the pipes before the timed wait whose end kills
        # the child (a slow start would let the timeout kill the child before it started one)
        if not seen and children.live:
            wait_for(grandchild)
            seen.append(time.monotonic())
        return real(self, *a, **kw)

    monkeypatch.setattr(subprocess.Popen, "communicate", once_the_grandchild_runs)
    try:
        with pytest.raises(
            ffmpeg_utils.FFmpegError, match=r"^ffprobe timed out after 0\.5s on x\.mp4$"
        ):
            ffmpeg_utils._exec(
                "ffprobe", ["-c", HOLDS_PIPES, pid_line(grandchild) + IGNORES], 0.5, "x.mp4"
            )
        elapsed = time.monotonic() - seen[0]
        assert elapsed < 0.5 + MARGIN_S, f"timed out after {elapsed:.1f} s"  # it sleeps 60 s
        (child,) = children
        assert child.returncode is not None
        if os.name != "nt":  # Windows: the grandchild holds them, and only its end closes them
            assert child.stdout.closed and child.stderr.closed  # review F4
    finally:
        pid = wait_for(grandchild)
        with suppress(OSError):
            os.kill(pid, KILL)
