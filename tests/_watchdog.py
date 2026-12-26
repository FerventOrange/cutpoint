"""Stand-in children and readings for the tests of the stall watchdog (``test_watchdog.py``,
``test_assemble_stall.py``): Python programs standing in for ffmpeg, the shrunk watchdog
constants and the readings that mark a started child as alive."""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path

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
def spawned(monkeypatch) -> Iterator[list[subprocess.Popen]]:
    """Shrunk constants; ``run(["python", *args])`` runs ``sys.executable *args``; the list
    gets every child started, and each of them is killed and waited for afterwards (a test
    that fails early leaves no 30 s stand-in running), with the ``Popen`` methods unpatched."""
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
