"""A Ctrl+C right after MediaSDKTest started, before ``run_sdk``'s wait has it, stops it.

The gap #2129 closed for ffmpeg, in the 360 stitcher: the KeyboardInterrupt is raised by the
first call ``run_sdk`` makes after the start (``ProgressThrottle``), once the real child runs.
The child is a small Python program standing in for MediaSDKTest that ignores SIGINT and would
run for a minute; it is killed afterwards with the ``Popen`` methods as they were before."""

from __future__ import annotations

import gc
import os
import subprocess
import time
import warnings
from contextlib import suppress

import pytest

from cutpoint import procs
from cutpoint.pano import stitch
from test_interrupt_after_spawn import KILL, PYTHON, pid_line, written

pytestmark = pytest.mark.slow

GRACE_S = 0.5  # SOFT_STOP_S of the test: what run_sdk gives the SDK after Ctrl+C
MARGIN_S = 8.0  # a kill and its reaping take milliseconds; this is for a loaded machine
DEAD_S = 15.0  # how long the test waits to see the child gone
SLEEPS = "import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\ntime.sleep(60)\n"


def dead(pid: int) -> bool:
    deadline = time.monotonic() + DEAD_S
    while procs.pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not procs.pid_alive(pid)


def test_a_ctrl_c_before_the_wait_stops_the_sdk(monkeypatch, tmp_path):
    """Bug: a KeyboardInterrupt between the SDK's start and ``run_sdk``'s wait left
    MediaSDKTest running with nothing holding it (and ``_stitch_one`` removing the partial file
    it still writes). It is stopped as the wait would stop it (SOFT_STOP_S, then killed), the
    interrupt goes on, and its pipes are closed."""
    monkeypatch.setattr(procs, "SOFT_STOP_S", GRACE_S)
    pid_file = tmp_path / "sdk.pid"
    started: list[subprocess.Popen] = []
    kill, wait = subprocess.Popen.kill, subprocess.Popen.wait

    class Recorded(subprocess.Popen):
        def __init__(self, *a, **kw) -> None:
            super().__init__(*a, **kw)
            started.append(self)

    raised_at: list[float] = []

    def throttle(*_a, **_kw):
        written(pid_file)  # the child runs
        raised_at.append(time.monotonic())
        raise KeyboardInterrupt  # as a Ctrl+C that lands right after the start

    monkeypatch.setattr(subprocess, "Popen", Recorded)
    monkeypatch.setattr(stitch, "ProgressThrottle", throttle)
    with warnings.catch_warnings():  # what earlier tests of this worker left: not counted
        warnings.simplefilter("ignore", ResourceWarning)
        gc.collect()
    try:
        with pytest.raises(KeyboardInterrupt):
            stitch.run_sdk([PYTHON, "-c", pid_line(pid_file) + SLEEPS], label="clip 001")
        elapsed = time.monotonic() - raised_at[0]
        (child,) = started
        assert child.returncode is not None, "the SDK was left running"
        assert dead(child.pid), f"the SDK (pid {child.pid}) still runs"
        assert elapsed < GRACE_S + MARGIN_S, f"stopped in {elapsed:.1f} s"
        pipes = [child.stdout, child.stderr]
        assert all(p is not None and p.closed for p in pipes), "a pipe of the SDK is open"
        started.clear()  # the last references: the pid file still has it for the teardown
        del child, pipes
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", ResourceWarning)
            gc.collect()
        left = [str(w.message) for w in seen if issubclass(w.category, ResourceWarning)]
        assert not left, f"left to the garbage collector: {left}"
    finally:
        for proc in started:
            with suppress(OSError):
                kill(proc)
            with suppress(subprocess.TimeoutExpired):
                wait(proc, 10)
        if pid_file.exists() and procs.pid_alive(pid := int(pid_file.read_text())):
            with suppress(OSError):
                os.kill(pid, KILL)
