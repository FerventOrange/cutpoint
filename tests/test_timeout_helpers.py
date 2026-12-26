"""The timeout helper without pytest-timeout (an older venv that missed ``uv sync``)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

import timeout_helpers
from process_helpers import _opened, is_same_instance

pytest_plugins = ["pytester"]


def test_a_run_without_pytest_timeout_warns_once_and_passes(pytester: pytest.Pytester):
    pytester.makepyfile("def test_ok():\n    assert True\n")
    result = pytester.runpytest_inprocess("-p", "timeout_helpers", "-p", "no:timeout", "-n", "0")
    result.assert_outcomes(passed=1)  # no INTERNALERROR: unknown configuration value 'timeout'
    warning = [line for line in result.errlines if "pytest-timeout" in line]
    assert len(warning) == 1 and "uv sync" in warning[0]


def test_the_time_limit_ends_a_listed_child_but_not_a_later_owner_of_a_listed_pid(monkeypatch):
    """Near the limit the listed children are ended, each only if it is still the process the
    listing saw: one created after the listing began (a listed child that ended and whose pid
    went to another worker's process) is left alone (it was ended with taskkill /T before)."""
    if not (sys.platform == "win32" or hasattr(os, "pidfd_open")):
        pytest.skip("no process handle to prove identity on this platform")
    python = getattr(sys, "_base_executable", sys.executable)
    sleeper = [python, "-c", "import time; time.sleep(60)"]
    child = subprocess.Popen(sleeper)  # started before the listing: the child the test waits on
    started = [child]
    deadline = time.monotonic() + 30
    while True:  # its start reads as before now (the helper may decline one under a tick old)
        with _opened(child.pid) as handle:
            assert handle is not None
            if is_same_instance(handle.created(), time.time()):
                break
        assert time.monotonic() < deadline, "the child never read as started"
        time.sleep(0.01)

    def listing(_since):
        later = subprocess.Popen(sleeper)  # created during the listing, under a listed pid
        started.append(later)
        return [{"pid": p.pid, "ppid": os.getpid(), "cmd": "sleeper"} for p in (child, later)]

    monkeypatch.setattr(timeout_helpers, "children_started_since", listing)
    monkeypatch.delenv(timeout_helpers._MARKS_ENV, raising=False)  # no worker mark to leave
    item = SimpleNamespace(nodeid="tests/x.py::test_x", stash={})
    try:
        timeout_helpers._fire_locked(item, 0.0, 60.0, threading.get_ident())  # type: ignore[arg-type]
        assert child.wait(10) == (1 if os.name == "nt" else -9)
        assert started[1].poll() is None, "a process created after the listing began was ended"
        assert "Killed these children" in item.stash[timeout_helpers._KEY]
    finally:
        for proc in started:
            proc.kill()
            proc.wait(10)
