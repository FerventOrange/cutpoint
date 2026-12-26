"""Hung child processes: name them and end them shortly before the per-test time limit.

The limit is pytest-timeout (``timeout`` and ``timeout_method = thread`` in ``pyproject.toml``);
when it fires it dumps the stacks and ends the xdist worker (``os._exit``), which loses the rest
of that worker's tests' state and leaves any child (a hung ffmpeg) running. Most hangs are a test
waiting on a child, so a timer of our own runs ``MARGIN_S`` seconds earlier: if the test has
child processes of this worker that it started, it logs the test id, each child's command line
and where the test thread is waiting, then kills those children. The hung ``subprocess.run``
returns, the test is failed (even if it ignores the return code, in setup, call or teardown)
and the worker lives on. pytest-timeout stays the backstop for hangs with no child. A ``@pytest.mark.timeout(N)`` test gets
the matching earlier kill. Registered in conftest's ``pytest_plugins``.

A hang with no child ends the worker through pytest-timeout. With ``--dist loadfile`` xdist then
hands the crashed test to the replacement worker again, and so on until it gives up (about nine
times the limit, the rest of the file never reporting). So the early timer also leaves a mark file
for a test still running at that point, holding the stack of the test thread (the worker's own
stderr is not shown by xdist); a rerun of a marked test fails at once, printing that stack. The
mark stays until the test returns, so a kill that does not free the test changes nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import pytest

from process_helpers import end_own

try:
    from pytest_timeout import is_debugging
except ImportError:  # no dev group: there is no time limit either

    def is_debugging() -> bool:
        return False


MARGIN_S = 30.0
_KEY = pytest.StashKey[str]()  # the failure message, set when the timer killed children
_STATE = pytest.StashKey["_State"]()  # timer, lock and done flag of the running test
_SKIP = pytest.StashKey[str]()  # set on a rerun of a test that ended its worker
_MARKS_ENV = "PYTEST_TIMEOUT_MARKS_DIR"  # directory shared by the controller and its workers


class _State:
    """The early timer of one test; ``lock`` makes "the test is over" and "kill" exclusive."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.done = False
        self.timer: threading.Timer | None = None

    def stop(self) -> None:
        with self.lock:  # waits for a running _fire, which re-checks ``done`` under the lock
            self.done = True
        if self.timer is not None:
            self.timer.cancel()


def _mark(item: pytest.Item) -> Path | None:
    root = os.environ.get(_MARKS_ENV)
    if not root:
        return None
    return Path(root) / hashlib.sha1(item.nodeid.encode()).hexdigest()


def _has_timeout_plugin(config: pytest.Config) -> bool:
    """Whether pytest-timeout is loaded (not installed in an older venv, or ``-p no:timeout``)."""
    return config.pluginmanager.hasplugin("timeout")


def pytest_configure(config: pytest.Config) -> None:
    if not _has_timeout_plugin(config):
        if not hasattr(config, "workerinput"):  # once, not once per xdist worker
            sys.stderr.write(
                "WARNING: pytest-timeout is not installed: no time limit per test. "
                "Run `uv sync` to install it.\n"
            )
        return
    if not hasattr(config, "workerinput") and _MARKS_ENV not in os.environ:
        os.environ[_MARKS_ENV] = tempfile.mkdtemp(prefix="cutpoint-timeout-")
        config._cutpoint_marks = os.environ[_MARKS_ENV]  # type: ignore[attr-defined]


def pytest_unconfigure(config: pytest.Config) -> None:
    root = getattr(config, "_cutpoint_marks", None)
    if root:
        shutil.rmtree(root, ignore_errors=True)
        os.environ.pop(_MARKS_ENV, None)


def _limit(item: pytest.Item) -> float | None:
    """The time limit pytest-timeout applies to ``item``: marker, then --timeout, env, ini.

    None without the plugin: its ``timeout`` option and ini value do not exist then."""
    if not _has_timeout_plugin(item.config):
        return None
    marker = item.get_closest_marker("timeout")
    raw = None
    if marker is not None:
        raw = marker.args[0] if marker.args else marker.kwargs.get("timeout")
    if raw is None:
        raw = item.config.getoption("timeout", None)
    if raw is None:
        raw = os.environ.get("PYTEST_TIMEOUT") or item.config.getini("timeout")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _processes() -> list[dict]:
    """Every process as ``{pid, ppid, started (epoch s), cmd}``."""
    if sys.platform == "win32":
        script = (
            "Get-CimInstance Win32_Process | ForEach-Object { [pscustomobject]@{"
            "pid=$_.ProcessId; ppid=$_.ParentProcessId; cmd=$_.CommandLine; "
            "started=([datetimeoffset]$_.CreationDate).ToUnixTimeSeconds()} } | ConvertTo-Json"
        )
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        ).stdout
        rows = json.loads(out or "[]")
        return [r for r in rows if isinstance(r, dict)]
    boot = next(
        int(line.split()[1])
        for line in Path("/proc/stat").read_text().splitlines()
        if line.startswith("btime")
    )
    hz = os.sysconf("SC_CLK_TCK")
    rows = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            # "pid (comm) state ppid ...": comm may hold spaces and parentheses
            fields = stat.read_text().rpartition(")")[2].split()
            cmd = (
                (stat.parent / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            )
            rows.append(
                {
                    "pid": int(stat.parent.name),
                    "ppid": int(fields[1]),
                    "started": boot + int(fields[19]) / hz,
                    "cmd": cmd.strip(),
                }
            )
        except (OSError, ValueError, IndexError):
            continue
    return rows


def children_started_since(since: float, root: int | None = None) -> list[dict]:
    """Descendants of ``root`` (default: this process) that started at or after ``since``."""
    procs = _processes()
    kids: dict[int, list[dict]] = {}
    for p in procs:
        kids.setdefault(p["ppid"], []).append(p)
    found: list[dict] = []
    todo = [os.getpid() if root is None else root]
    while todo:
        for p in kids.get(todo.pop(), []):
            # a process may start in the same second as the test: allow a second of slack
            if (
                p["pid"] != os.getpid()
                and p["started"] >= since - 1
                and "Get-CimInstance Win32_Process" not in (p["cmd"] or "")  # our own listing
            ):
                found.append(p)
                todo.append(p["pid"])
    return found


def _fire(item: pytest.Item, state: _State, started: float, limit: float, main_ident: int) -> None:
    with state.lock:
        if state.done or is_debugging():  # the test ended meanwhile, or a debugger is attached
            return
        _fire_locked(item, started, limit, main_ident)


def _fire_locked(item: pytest.Item, started: float, limit: float, main_ident: int) -> None:
    frame = sys._current_frames().get(main_ident)
    where = "".join(traceback.format_stack(frame)) if frame else "(stack unavailable)"
    # Mark first: listing the processes is slow on a busy Windows runner, and the worker may be
    # ended by pytest-timeout before it is done. The mark stays until the test returns.
    mark = _mark(item)
    if mark is not None:
        mark.write_text(json.dumps({"limit": round(limit), "stack": where}))
    # Every listed process had its pid at some moment after this (the listing reads them all
    # after it starts); one that ended since may have handed it to another worker's process,
    # created after that moment: end_own ends only one created before it (see process_helpers)
    listed_at = time.time()
    try:
        kids = children_started_since(started)
    except Exception:  # noqa: BLE001  never fail a test from the helper itself
        traceback.print_exc()  # pytest-timeout is still the backstop
        return
    if not kids:
        return  # no child to blame: pytest-timeout's own dump and exit follow
    lines = "\n".join(f"  pid {p['pid']} (parent {p['ppid']}): {p['cmd']}" for p in kids)
    message = (
        f"{item.nodeid} ran {limit:.0f} s (time limit) and was waiting on child processes.\n"
        f"Killed these children it started:\n{lines}\n"
        f"The test was waiting here:\n{where}"
    )
    item.stash[_KEY] = message
    sys.__stderr__.write(f"\n[timeout] {message}\n")
    sys.__stderr__.flush()
    # Windows: /T takes the subtree, and only direct children are named (a later pid of the list
    # may be reused once the first tree is gone). Linux has no /T: every descendant is killed.
    me = os.getpid()
    for p in kids:
        if sys.platform != "win32" or p["ppid"] == me:
            end_own(p["pid"], listed_at, tree=sys.platform == "win32")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem):
    limit = _limit(item)
    state = _State()
    item.stash[_STATE] = state
    mark = _mark(item)
    if mark is not None and mark.exists():  # a worker was ended while running this test
        try:
            seen = json.loads(mark.read_text())
        except ValueError:
            seen = {}
        item.stash[_SKIP] = (
            f"{item.nodeid} was still running {seen.get('limit', '?')} s in, hit the time limit and"
            " ended its worker; not run again. It was waiting here:\n"
            f"{seen.get('stack', '(no stack recorded)')}"
        )
    elif limit is not None and not is_debugging():
        early = limit - MARGIN_S if limit > 2 * MARGIN_S else limit * 0.75
        state.timer = threading.Timer(
            early, _fire, (item, state, time.time(), limit, threading.main_thread().ident)
        )
        state.timer.daemon = True
        state.timer.name = f"children-timeout {item.nodeid}"
        state.timer.start()
    try:
        return (yield)
    finally:
        state.stop()
        if mark is not None:
            mark.unlink(missing_ok=True)


def pytest_exception_interact(node: pytest.Item) -> None:
    """A failure is being debugged (``--pdb``): leave the process alone."""
    if not node.config.getvalue("usepdb"):  # called for every failed phase, not only under --pdb
        return
    state = node.stash.get(_STATE, None)
    if state is not None:
        state.stop()


def _fail_if_killed(item: pytest.Item) -> None:
    message = item.stash.get(_KEY, None)
    if message is not None:
        del item.stash[_KEY]  # reported once, in the phase that was waiting
        pytest.fail(message, pytrace=False)


def _wrap_phase(item: pytest.Item):
    """Run a phase; if the timer killed children meanwhile, fail with the cause."""
    try:
        result = yield
    except BaseException:
        _fail_if_killed(item)  # the killed child's error is a symptom: report the cause
        raise
    _fail_if_killed(item)
    return result


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item):
    skip = item.stash.get(_SKIP, None)
    if skip is not None:
        pytest.fail(skip, pytrace=False)
    return (yield from _wrap_phase(item))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):
    return (yield from _wrap_phase(item))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item):
    return (yield from _wrap_phase(item))
