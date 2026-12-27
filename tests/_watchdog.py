"""Stand-in children and readings for the tests of the stall watchdog (``test_watchdog.py``,
``test_assemble_stall.py``): Python programs standing in for ffmpeg, the shrunk watchdog
constants and the readings that mark a started child as alive."""

from __future__ import annotations

import faulthandler
import logging
import os
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import NamedTuple

import pytest

from cutpoint import ffmpeg_utils, procs

# CPU work counted in CPU time, not wall time, so a loaded machine only makes it slower: n
# rounds of 0.1 s CPU, each followed by 0.3 s asleep (well above CPU_MIN_S per window)
BUSY = (
    "import time\nfor _ in range({n}):\n    t = time.process_time() + 0.1\n"
    "    while time.process_time() < t: pass\n    time.sleep(0.3)"
)
WIDE_S = 3.0  # the window of the tests where a child must NOT be stopped (see started)
START_S = 30.0  # how long started waits for a stand-in to start before real readings judge it


@pytest.fixture
def spawned(monkeypatch, readings) -> Iterator[list[subprocess.Popen]]:
    """Shrunk constants; ``run(["python", *args])`` runs ``sys.executable *args``; the list
    gets every child started, and each of them is killed and waited for afterwards (a test
    that fails early leaves no 30 s stand-in running), with the ``Popen`` methods unpatched.
    Every watched run is recorded (:class:`Readings`) and shown if the test fails."""
    monkeypatch.setattr(ffmpeg_utils, "POLL_S", 0.05)
    monkeypatch.setattr(ffmpeg_utils, "CPU_MIN_S", 0.05)
    monkeypatch.setattr(ffmpeg_utils, "KILL_WAIT_S", 5.0)
    monkeypatch.setattr(ffmpeg_utils, "_command", lambda _tool, args: [sys.executable, *args])
    children: list[subprocess.Popen] = []
    spawn = ffmpeg_utils._spawn
    kill, wait = subprocess.Popen.kill, subprocess.Popen.wait

    def recording(*a, **kw):
        proc = spawn(*a, **kw)
        children.append(proc)
        return proc

    monkeypatch.setattr(ffmpeg_utils, "_spawn", recording)
    readings.watch(monkeypatch)  # every watched run of the test is recorded, shown if it fails
    yield children
    for proc in children:
        with suppress(OSError):
            kill(proc)
        with suppress(subprocess.TimeoutExpired):
            wait(proc, 10)


# A healthy stand-in is a fresh interpreter: on a loaded runner (CI, Windows) it may show no
# CPU or disk activity for longer than a short window before its first line runs, and be
# stopped as stalled. The tests where a child must NOT be stopped take one of these two:


def started(monkeypatch, tmp_path: Path) -> str:
    """Real readings judge a child only once it has started: until the line returned (the
    stand-in's first) has run, every reading of a tree is marked ``changed`` (alive), at most
    :data:`START_S`. What the child does afterwards is judged by its real CPU and I/O."""
    marker = tmp_path / "started"
    real = procs.ProcessTree.sample
    deadline = time.monotonic() + START_S

    def sample(self):
        got = real(self)
        if got is not None and not marker.exists() and time.monotonic() < deadline:
            return got._replace(changed=True)
        return got

    monkeypatch.setattr(procs.ProcessTree, "sample", sample)
    return f"open({str(marker)!r}, 'w').close()\n"


def alive_from(monkeypatch, spawned: list[subprocess.Popen], first: int) -> None:
    """The children started from the ``first``-th on (0-based) are read as alive (their real
    readings, marked ``changed``): the healthy run after a stall in the retry tests, which are
    about what follows a stop. The runs before keep their real readings, so a real idle child
    is still what gets stopped; a real healthy child: test_a_child_with_signs_of_life_..."""
    real = procs.ProcessTree.sample

    def sample(self):
        got = real(self)
        if got is None or not any(self.proc is p for p in spawned[first:]):
            return got
        return got._replace(changed=True)

    monkeypatch.setattr(procs.ProcessTree, "sample", sample)


def _counted(count: Path, exe: list[str]):
    """A ``_command`` that runs ``exe`` with the run's number (``count`` counts the runs)."""

    def command(_tool, args):
        n = int(count.read_text()) if count.exists() else 0
        count.write_text(str(n + 1))
        return [*exe, str(n), *args]

    return command


# A wrapper, shim or launcher that leaves a process holding its output open: it starts
# argv[1] as Python in a child that inherits its stdout and stderr, waits for the files
# argv[3:], writes a line to each pipe, creates argv[3] + ".exit" and exits with status argv[2]
LEAVES = (
    "import os, subprocess, sys, time\n"
    "subprocess.Popen([sys.executable, '-c', sys.argv[1]])\n"
    "for f in sys.argv[3:]:\n"
    "    while not os.path.exists(f): time.sleep(0.02)\n"
    "print('child out', flush=True); sys.stderr.write('child err\\n'); sys.stderr.flush()\n"
    "open(sys.argv[3] + '.exit', 'w').close()\n"
    "sys.exit(int(sys.argv[2]))\n"
)


def holder(stop: Path) -> str:
    """Python for the process :data:`LEAVES` leaves: it holds the pipes it inherited until the
    file ``stop`` exists (the test makes it in its ``finally``), at most 60 s, then exits by
    itself: no test signals a pid read from a file (a reused pid is another process)."""
    return (
        "import os, time\nend = time.monotonic() + 60\n"
        f"while not os.path.exists({str(stop)!r}) and time.monotonic() < end: time.sleep(0.05)\n"
    )


def read_in_steps(monkeypatch, size: int = 1 << 16) -> None:
    """POSIX: watched runs read their output as on Windows (``ffmpeg_utils._PipeReader``,
    #2208), with non-blocking reads of at most ``size`` bytes standing in for PeekNamedPipe
    and ReadFile (b"" when the pipe holds nothing, None at its end)."""

    def read(pipe) -> bytes | None:
        fd = pipe.fileno()
        os.set_blocking(fd, False)
        try:
            return os.read(fd, size) or None
        except BlockingIOError:
            return b""

    monkeypatch.setattr(
        ffmpeg_utils, "_pipe_reader", lambda proc: ffmpeg_utils._PipeReader(proc, read)
    )


def seen(monkeypatch, tmp_path: Path) -> Path:
    """Linux: the file returned is made once a reading of a tree lists more than one process
    (a stand-in's child is one of the tree: a stop of the tree reaches it), for a stand-in
    that waits for it (:data:`LEAVES`)."""
    path = tmp_path / "seen"
    real = procs.ProcessTree.sample

    def sample(self):
        got = real(self)
        if len(self._last) > 1 and not path.exists():
            path.touch()
        return got

    monkeypatch.setattr(procs.ProcessTree, "sample", sample)
    return path


# -- what the watch loop did: shown when a stall test fails -------------------------------------
# A stall test that fails (a stop that never came, one too many) cannot say from the failure why
# the watch loop did not judge a run: the tree gave no readings, it read as ended, the loop did
# not step for a while (ffmpeg_utils.JUMP_S, and then the window does not count the gap and the
# cap's clock counts JUMP_S of it), or the first read returned before any step.
# Readings records, per run, what the loop was given and how long each of its calls took.

HEAD_ROWS = 20  # per run: the first rows are kept, and
TAIL_ROWS = 200  # the last ones (a run's start and the lead-up to its end)
READINGS = pytest.StashKey["Readings"]()  # the test's recorder, for the hook below
LOGGERS = ("cutpoint.ffmpeg_utils", "cutpoint.procs")  # whose DEBUG lines the report has
# How a step of the loop reads the output: communicate(timeout=POLL_S), on Windows the reader
# of #2208 (ffmpeg_utils._PipeReader); the rows of its calls are named so
READ = "read" if sys.platform == "win32" else "comm"
# A read or communicate still running this long after its own timeout has every thread's stack
# dumped to stderr (#2208: where a call that does not come back sits), in the test's output
DUMP_LATE_S = 3.0
_DUMP = threading.Lock()  # faulthandler has one such timer a process: held by the call setting it


@contextmanager
def dump_if_late(timeout: float | None) -> Iterator[None]:
    """Around one timed call: every thread's stack is dumped (not ended) once it runs
    :data:`DUMP_LATE_S` past ``timeout``. Set only when no other call holds the timer (calls
    in parallel threads), cancelled in the end; a timer that cannot be set is skipped."""
    armed = timeout is not None and sys.__stderr__ is not None and _DUMP.acquire(blocking=False)
    if armed:
        try:  # fd 2: the test's captured stderr while it runs, valid after it too
            faulthandler.dump_traceback_later(
                timeout + DUMP_LATE_S, exit=False, file=sys.__stderr__
            )
        except (OSError, ValueError, RuntimeError):
            _DUMP.release()
            armed = False
    try:
        yield
    finally:
        if armed:
            faulthandler.cancel_dump_traceback_later()
            _DUMP.release()


class _Run:
    def __init__(self, proc: object, spawned: float | None) -> None:
        self.proc = proc
        self.spawned = spawned  # when _spawn returned it
        self.entered: float | None = None  # when _watch_loop began
        self.left: float | None = None  # when it ended
        self.outcome = "still running"
        self.head: list[tuple] = []
        self.tail: deque[tuple] = deque(maxlen=TAIL_ROWS)
        self.rows = 0
        self.last = 0.0  # the monotonic time of the last row
        self.max_gap = 0.0
        self.steps: list[float] = []  # when each read (READ) timed out


class Summary(NamedTuple):
    """What the loop did in a run, derived from the recorded step times with the loop's own
    rule (a gap over ``JUMP_S`` is a jump: the window starts again and the cap's clock counts
    ``JUMP_S`` of the gap), not read from the loop."""

    steps: int  # reads (READ) that timed out: one step of the loop each
    jumps: int  # steps whose gap since the last (the loop's start for the first) was over JUMP_S
    elapsed: float  # the cap's clock at the end: the gaps, JUMP_S for each jump


class Readings:
    """Records, per watched run (numbered from 0 in the order the runs enter the watch loop):
    every ``sample`` and ``alive`` of its ``ProcessTree`` and every ``communicate`` of its
    process, or on Windows every read of its ``_PipeReader`` (with the bytes it took and the
    pipes at their end): when, the gap since the run's previous row, how long the call took,
    and what came back (an ``Activity``, None for a tree that cannot be read, a bool, or how
    the call ended). Each read is under :func:`dump_if_late`; its row is added after it.
    The wrappers are on the run's own objects, outside whatever the tests patch on the classes
    (:func:`alive_from`, :func:`started`), so a row is what the loop got. Also keeps the DEBUG
    lines of :data:`LOGGERS`. Only a bounded number of rows per run is kept (:data:`HEAD_ROWS`
    first, :data:`TAIL_ROWS` last). :meth:`report` renders it all as text."""

    def __init__(self) -> None:
        self._t0 = time.monotonic()
        self._wall0 = time.time()
        self._runs: dict[int, _Run] = {}
        self._spawned: list[tuple[object, float]] = []
        self._lines: deque[str] = deque(maxlen=TAIL_ROWS)
        self._lock = threading.Lock()
        self._watching = False
        self._handler: logging.Handler | None = None
        self._levels: list[tuple[logging.Logger, int]] = []

    # -- recording -------------------------------------------------------------------------

    def start(self) -> None:
        """Keep the DEBUG lines of :data:`LOGGERS` from now until :meth:`stop`."""
        readings = self

        class Keep(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                at = record.created - readings._wall0
                with readings._lock:
                    readings._lines.append(
                        f"  +{at:7.2f}s {record.name} {record.levelname}: {record.getMessage()}"
                    )

        self._handler = Keep(logging.DEBUG)
        for name in LOGGERS:
            log = logging.getLogger(name)
            self._levels.append((log, log.level))
            log.setLevel(logging.DEBUG)
            log.addHandler(self._handler)

    def stop(self) -> None:
        for log, level in self._levels:
            log.setLevel(level)
            if self._handler is not None:
                log.removeHandler(self._handler)
        self._levels.clear()

    def watch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Record every run the watch loop takes from now on (undone with the monkeypatch):
        the loop is entered through a wrapper that puts recording wrappers on the run's process
        and tree. They call what is there when they are called (the classes' methods as the
        test patched them), so the readings, and their timing, are the real ones."""
        if self._watching:
            return
        self._watching = True
        spawn, loop = ffmpeg_utils._spawn, ffmpeg_utils._watch_loop

        def spawn_run(*args, **kwargs):
            proc = spawn(*args, **kwargs)
            self._spawned.append((proc, time.monotonic()))
            return proc

        def watch_loop(proc, scope, timeout, tool, watch, tree, reader=None):
            run = self._enter(proc)
            real_communicate = proc.communicate

            def communicate(*args, **kwargs):
                began = time.perf_counter()
                try:
                    with dump_if_late(kwargs.get("timeout")):
                        got = real_communicate(*args, **kwargs)
                except subprocess.TimeoutExpired:
                    self.add(proc, "comm", "timed out", took=time.perf_counter() - began)
                    run.steps.append(time.monotonic())
                    raise
                except BaseException as err:
                    outcome = f"raised {type(err).__name__}"
                    self.add(proc, "comm", outcome, took=time.perf_counter() - began)
                    raise
                self.add(proc, "comm", "returned", took=time.perf_counter() - began)
                return got

            def read(seconds):
                had = [len(b) for b in reader._got]
                began = time.perf_counter()

                def row(outcome: str) -> None:
                    took = time.perf_counter() - began
                    out, err = (len(b) - n for b, n in zip(reader._got, had, strict=True))
                    names = ("out", "err")
                    ended = [n for n, o in zip(names, reader._open, strict=True) if not o]
                    what = f"{outcome}: +{out} B out, +{err} B err"
                    if ended:
                        what += f"; at the end: {', '.join(ended)}"
                    self.add(proc, "read", what, took=took)

                try:
                    with dump_if_late(seconds):
                        got = real_read(seconds)
                except BaseException as err:
                    row(f"raised {type(err).__name__}")
                    raise
                row("timed out" if got is None else "returned")
                if got is None:
                    run.steps.append(time.monotonic())
                return got

            def alive():
                began = time.perf_counter()
                got = type(tree).alive(tree)
                self.add(proc, "alive", got, took=time.perf_counter() - began)
                return got

            def sample():
                began = time.perf_counter()
                got = type(tree).sample(tree)
                took = time.perf_counter() - began
                self.add(proc, "sample", got, len(getattr(tree, "_last", ())), took=took)
                return got

            if reader is not None:
                real_read = reader.read
                reader.read = read
            try:  # a stand-in that takes no attributes is not recorded
                proc.communicate = communicate
                tree.sample = sample
                tree.alive = alive
            except AttributeError:
                pass
            try:
                got = loop(proc, scope, timeout, tool, watch, tree, reader)
            except BaseException as err:
                run.outcome = f"raised {type(err).__name__}"
                raise
            else:
                run.outcome = "returned"
                return got
            finally:
                run.left = time.monotonic()

        monkeypatch.setattr(ffmpeg_utils, "_spawn", spawn_run)
        monkeypatch.setattr(ffmpeg_utils, "_watch_loop", watch_loop)

    def _enter(self, proc: object) -> _Run:
        now = time.monotonic()
        with self._lock:
            spawned = next((t for p, t in self._spawned if p is proc), None)
            run = self._runs[len(self._runs)] = _Run(proc, spawned)
            run.entered = run.last = now
            return run

    def add(
        self, proc: object, kind: str, value: object, count: int | None = None, took=None
    ) -> None:
        """One row of the run of ``proc``: ``kind`` ``sample`` (``value`` an Activity or None;
        ``count``: the processes the tree lists, where it says), ``alive`` (a bool), ``comm``
        or ``read`` (how the call ended); ``took``: seconds the call took."""
        now = time.monotonic()
        with self._lock:
            run = next((r for r in self._runs.values() if r.proc is proc), None)
            if run is None:  # not entered through the loop: a recorder used directly
                run = self._runs[len(self._runs)] = _Run(proc, None)
                run.last = now
            gap = now - run.last
            run.last = now
            run.max_gap = max(run.max_gap, gap)
            row = (now - self._t0, gap, kind, value, count, took)
            run.rows += 1
            (run.head if len(run.head) < HEAD_ROWS else run.tail).append(row)

    # -- reading ---------------------------------------------------------------------------

    def rows(self, number: int) -> list[tuple]:
        """The kept rows of run ``number``: (time, gap, kind, value, count, took)."""
        with self._lock:
            run = self._runs[number]
            return [*run.head, *run.tail]

    def summary(self, number: int) -> Summary:
        """The :class:`Summary` of run ``number`` (derived, see there)."""
        with self._lock:
            return self._summary(self._runs[number])

    @staticmethod
    def _summary(run: _Run) -> Summary:
        last, jumps, elapsed = run.entered or 0.0, 0, 0.0
        for at in run.steps:
            gap, last = at - last, at
            if gap > ffmpeg_utils.JUMP_S:
                jumps += 1
            elapsed += min(gap, ffmpeg_utils.JUMP_S)
        return Summary(len(run.steps), jumps, elapsed)

    @staticmethod
    def _row(row: tuple) -> str:
        at, gap, kind, value, count, took = row
        if kind == "alive":
            what = f"alive   {value}"
        elif kind in ("comm", "read"):
            what = f"{kind}    {value}"
        elif value is None:
            what = "sample  None"
        else:
            what = (
                f"sample  cpu={value.cpu_s:.2f}s io={value.io_bytes}B "
                f"changed={int(value.changed)} running={int(value.running)}"
            )
            if count is not None:
                what += f" procs={count}"
        spent = "" if took is None else f" took {took:6.3f}s"
        return f"  +{at:7.2f}s gap {gap:6.2f}s{spent}  {what}"

    def report(self) -> str:
        """The recorded runs as one compact table each, then the DEBUG lines."""
        with self._lock:
            out = ["watch readings (time since the test's start, gap since the run's last row)"]
            if not self._runs:
                out.append("  no run was read: no watch loop ran")
            for number, run in self._runs.items():
                kept = len(run.head) + len(run.tail)
                out.append(
                    f"run {number} (pid {getattr(run.proc, 'pid', '?')}): {run.rows} rows, "
                    f"max gap {run.max_gap:.2f}s"
                    + (f", {run.rows - kept} in the middle omitted" if run.rows > kept else "")
                )
                if run.entered is not None:
                    first = run.steps[0] - run.spawned if run.steps and run.spawned else None
                    summary = self._summary(run)
                    out.append(
                        f"  spawn to the loop: "
                        f"{'?' if run.spawned is None else f'{run.entered - run.spawned:.3f}s'}"
                        f", to its first step: {'none ran' if first is None else f'{first:.3f}s'}"
                        f"; steps {summary.steps}, over JUMP_S {summary.jumps}, cap clock "
                        f"{summary.elapsed:.2f}s (all three derived); "
                        f"loop {run.outcome}"
                        + ("" if run.left is None else f" after {run.left - run.entered:.2f}s")
                    )
                out += [self._row(row) for row in run.head]
                if run.rows > kept:
                    out.append("  ...")
                out += [self._row(row) for row in run.tail]
            out.append(f"DEBUG lines of {', '.join(LOGGERS)}:")
            out += self._lines or ["  none"]
        return "\n".join(out)


@pytest.fixture
def readings(request, monkeypatch) -> Iterator[Readings]:
    """A :class:`Readings`, listening to the DEBUG lines of :data:`LOGGERS`; a test that fails
    carries its :meth:`~Readings.report` (the hook below). ``spawned`` starts the recording
    (:meth:`~Readings.watch`)."""
    got = Readings()
    got.start()
    request.node.stash[READINGS] = got
    yield got
    got.stop()
    # pytest keeps every item for the session: let go of the runs (their children's and trees'
    # handles) now; a failed call's report was built before this teardown
    del request.node.stash[READINGS]
    got._runs.clear()
    got._spawned.clear()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_makereport(item, call):
    """A failed test that has a ``readings`` shows them in its report (a section of the call)."""
    got = item.stash.get(READINGS, None)
    if got is not None and call.when == "call" and call.excinfo is not None:
        item.add_report_section("call", "watch readings", got.report())
