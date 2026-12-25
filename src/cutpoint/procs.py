"""Child processes: isolate, lower the priority of, stop and kill them, and tie them to Python.

On Windows a child goes in a job object (:func:`kill_with_parent`, :func:`join_tree_job`, and
the job of a :class:`ProcessTree`, which ends its tree when its handle is closed); on Linux it
gets SIGTERM when Python exits (:func:`pdeathsig_hook`). The Windows-only modules
(``ctypes``) are imported inside the functions that need them, never at import time.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import threading
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

SOFT_STOP_S = 5.0  # a stopped child (ffmpeg; a UI job after CTRL_BREAK) gets this long
# A stopped job gets this long before the hard kill: its own soft stop waits SOFT_STOP_S for
# ffmpeg, then kills it and waits SOFT_STOP_S again, and only then removes the partial file;
# the rest is for that removal and the interpreter's exit (#257).
JOB_STOP_S = 2 * SOFT_STOP_S + 2.0
# An interrupted ffmpeg_utils.run() child (Ctrl+C, a parallel export's stop) gets this long
# instead: its partial output is removed whatever its exit, so a clean exit buys nothing and a
# hung one is killed sooner.
INTERRUPT_GRACE_S = 2.0
# The longest single wait of a grace (wait_in_steps): on Windows a wait for a child does not
# see Ctrl+C until it ends, so a second Ctrl+C takes effect within a step.
STEP_S = 0.2


def isolated_kwargs() -> dict[str, Any]:
    """``Popen`` options that start a child in its own process group (Windows) or session
    (POSIX), so the console's Ctrl+C (and the terminal's SIGINT) does not reach it: the
    caller stops it. No stdin, so it never reads the console."""
    if os.name == "nt":
        return {"stdin": subprocess.DEVNULL, "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"stdin": subprocess.DEVNULL, "start_new_session": True}


# Isolated children also go in a Windows job object (:func:`kill_with_parent`):
# out of the console's group, a ``taskkill /F`` of Python would leave ffmpeg running until its
# next write to the closed pipe; the job (KILL_ON_JOB_CLOSE) ends it at once. POSIX does nothing:
# the pipe closes with the parent and ffmpeg 7+ exits on EPIPE (6.x finishes its pass first).


def nice_prefix(args: list[str]) -> list[str]:
    """``args`` run through ``nice -n 10`` when there is one (POSIX; it execs, so the pid and
    group stay the same), else ``args`` as they are."""
    nice = shutil.which("nice")
    return [nice, "-n", "10", *args] if nice else args


def stop_child(
    proc: subprocess.Popen[Any],
    err: BaseException | None,
    *,
    label: str | None = None,
    grace: float | None = None,
) -> None:
    """Let ``proc`` exit before the caller removes its partial output (#199, #229).

    On Windows a running ffmpeg keeps its output open, so removing a ``.part`` or
    ``.tmp.wav`` file right after Ctrl+C fails. After a KeyboardInterrupt (Ctrl+C,
    Ctrl+Break, the UI's cancel) the child got the same event, so it is given ``grace``
    seconds (None: ``SOFT_STOP_S``) to exit; after any other error, ``err`` None (a timeout),
    or when it is still running then, it is killed and waited for (at most ``SOFT_STOP_S``).
    The caller re-raises ``err``.

    ``label``: when ``proc`` is still running after the kill, log a warning naming it (the
    360 stitcher's MediaSDKTest). The UI's cancel also gives a job ``SOFT_STOP_S`` before
    ending it: a child that is slow to exit can use it up before the partial file is removed.
    """
    try:
        if isinstance(err, KeyboardInterrupt):
            wait_in_steps(proc, SOFT_STOP_S if grace is None else grace)
    finally:  # a second Ctrl+C during the wait still kills it (within a step on Windows)
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(SOFT_STOP_S)
            except subprocess.TimeoutExpired:
                if label:
                    logger.warning("%s (pid %s) did not exit after kill", label, proc.pid)


def wait_in_steps(proc: subprocess.Popen[Any], seconds: float) -> None:
    """Wait up to ``seconds`` for ``proc`` to exit, as equal timed waits of at most
    :data:`STEP_S`, so a KeyboardInterrupt is raised within a step on Windows too. Returns
    whether or not it exited (``proc.poll()`` tells)."""
    steps = max(1, math.ceil(seconds / STEP_S - 1e-9))
    for _ in range(steps):
        try:
            proc.wait(seconds / steps)
        except subprocess.TimeoutExpired:
            continue
        return


def join_tree_job(proc: subprocess.Popen[str]) -> None:
    """Windows: put ``proc`` in a job object of its own, so its descendants join it too.

    ``kill_tree`` ends the job, which reaches every descendant even when the leader is gone:
    ``taskkill /T`` walks the tree from a live leader only, and a soft stop that worked has ended
    the leader. A descendant can miss CTRL_BREAK: a venv's python.exe launcher ignores the event,
    so an interpreter it starts just after the event keeps running and holds the job's stdout.
    """
    import ctypes  # noqa: PLC0415 - Windows only

    k32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined]
    k32.CreateJobObjectW.restype = ctypes.c_void_p
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return
    if k32.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(int(proc._handle))):  # type: ignore[attr-defined]
        proc.tree_job = job  # type: ignore[attr-defined]
        weakref.finalize(proc, k32.CloseHandle, ctypes.c_void_p(job))
    else:  # e.g. the leader already exited: taskkill alone, as before
        k32.CloseHandle(ctypes.c_void_p(job))


def kill_tree(proc: subprocess.Popen[str], wait: float = JOB_STOP_S, *, term: bool = True) -> None:
    """Stop ``proc`` and everything it started (ffmpeg, workers): TERM, wait ``wait``, then KILL.

    ``term=False``: the KILL alone, for a job that was already sent its TERM.

    Windows: CTRL_BREAK_EVENT to the job's process group first (cutpoint turns it into
    KeyboardInterrupt: partial files removed, exit 130), then the job object ``spawn`` made
    and ``taskkill /T /F``. The event
    needs a console shared with the job; without one (pythonw) only the hard kill runs.
    GenerateConsoleCtrlEvent is called directly: when it fails, ``os.kill`` falls through to
    TerminateProcess on the leader alone, which orphans its ffmpeg before taskkill can see it.
    """
    if os.name == "nt":
        import ctypes  # noqa: PLC0415 - Windows only

        k32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined]
        if term and k32.GenerateConsoleCtrlEvent(signal.CTRL_BREAK_EVENT, proc.pid):
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(wait)
        job = getattr(proc, "tree_job", None)
        if job:  # every descendant, including ones the leader's exit left out of /T
            k32.TerminateJobObject(ctypes.c_void_p(job), 1)
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False
        )
        return
    if term:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(wait)
    with contextlib.suppress(ProcessLookupError):  # sweeps members that outlived the leader
        os.killpg(proc.pid, signal.SIGKILL)


JOB_LIMITS = 9  # JobObjectExtendedLimitInformation, SetInformationJobObject's class
KILL_ON_JOB_CLOSE = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE


def _kill_on_close_info() -> Any:
    """A JOBOBJECT_EXTENDED_LIMIT_INFORMATION (:data:`JOB_LIMITS`) whose only limit is
    :data:`KILL_ON_JOB_CLOSE`: once the job's last handle is closed (also by the system, when
    Python ends however it ends), every process still in the job is ended."""
    import ctypes  # noqa: PLC0415 - Windows only
    from ctypes import wintypes  # noqa: PLC0415

    class _Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _Ext(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _Basic),
            ("IoInfo", ctypes.c_uint64 * 6),  # IO_COUNTERS
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    info = _Ext()
    info.BasicLimitInformation.LimitFlags = KILL_ON_JOB_CLOSE
    return info


_JOB_HANDLE: Any = None
_LOCK = threading.Lock()  # ffmpeg is started from worker threads too: create one job only


def kill_with_parent(proc: subprocess.Popen[Any]) -> None:
    """Windows: put ``proc`` in a job object that is killed when Python exits.

    No-op on other platforms or if the API is unavailable or fails (logged at DEBUG).
    """
    global _JOB_HANDLE
    if os.name != "nt":
        return
    try:
        import ctypes  # noqa: PLC0415
        from ctypes import wintypes  # noqa: PLC0415

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        with _LOCK:
            if _JOB_HANDLE is None:
                k32.CreateJobObjectW.restype = wintypes.HANDLE
                job = k32.CreateJobObjectW(None, None)
                if not job:
                    logger.debug("job object not created: error %d", ctypes.get_last_error())
                    return
                info = _kill_on_close_info()
                if not k32.SetInformationJobObject(
                    wintypes.HANDLE(job), JOB_LIMITS, ctypes.byref(info), ctypes.sizeof(info)
                ):
                    logger.debug("job object limits not set: error %d", ctypes.get_last_error())
                    k32.CloseHandle(wintypes.HANDLE(job))
                    return
                _JOB_HANDLE = job
        if not k32.AssignProcessToJobObject(
            wintypes.HANDLE(_JOB_HANDLE),
            wintypes.HANDLE(int(proc._handle)),  # type: ignore[attr-defined]
        ):
            logger.debug(
                "process %d not put in the job object: error %d", proc.pid, ctypes.get_last_error()
            )
    except (OSError, AttributeError, ValueError) as err:
        logger.debug("job object not available: %s", err)


def pdeathsig_hook() -> Callable[[], None] | None:
    """Linux ``preexec_fn`` that makes the child get SIGTERM when Python exits.

    The Linux counterpart of :func:`kill_with_parent`: without either, a crashed or killed
    driver leaves the child running. libc is loaded here, in the parent, so the child only
    calls ``prctl`` between fork and exec.
    None on other platforms or if libc is unavailable.
    """
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes  # noqa: PLC0415

        prctl = ctypes.CDLL(None, use_errno=True).prctl
    except (OSError, AttributeError) as err:
        logger.debug("prctl not available: %s", err)
        return None
    parent = os.getpid()

    def hook() -> None:
        try:
            prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
            if os.getppid() != parent:  # parent already gone
                os.kill(os.getpid(), signal.SIGTERM)
        except Exception:  # noqa: BLE001 - best effort, must not break the launch
            pass

    return hook


def _win_created(k32: Any, handle: Any) -> float | None:
    """Creation time (epoch seconds) of the Windows process ``handle``, or None."""
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    times = [wintypes.FILETIME() for _ in range(4)]  # creation, exit, kernel, user
    k32.GetProcessTimes.argtypes = (wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4)
    if not k32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
        return None
    ft = times[0].dwHighDateTime << 32 | times[0].dwLowDateTime  # 100 ns since 1601
    return (ft - 116444736000000000) / 1e7


# Windows file times (the lock's mtime) and process creation times come from clocks of
# different granularity, so a lock written right after its process started can read a little
# earlier than that process's creation time. Real id reuse comes long after the lock.
_CREATED_SLACK = 2.0


def pid_alive(pid: int, not_after: float | None = None) -> bool:
    """Whether the process ``pid`` is running (True when that cannot be told).

    ``not_after``: on Windows, which reuses process ids quickly, a process created after
    this time (epoch seconds, the lock file's mtime, plus a small slack)
    is another one that got the id: False.
    """
    if pid <= 0 or pid > 0xFFFFFFFF:
        return False
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415
        from ctypes import wintypes  # noqa: PLC0415

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            # 87 (ERROR_INVALID_PARAMETER): no such process; anything else (5, access
            # denied, for a protected or another user's process): it exists
            return ctypes.get_last_error() != 87
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            if code.value != 259:  # STILL_ACTIVE
                return False
            created = _win_created(k32, handle) if not_after is not None else None
            return created is None or not_after is None or created <= not_after + _CREATED_SLACK
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)  # signal 0 only checks (on Windows os.kill would terminate it)
    except ProcessLookupError:
        return False
    except OSError:  # PermissionError: it exists, owned by another user
        return True
    return True


class Activity(NamedTuple):
    """One reading of a :class:`ProcessTree`: CPU seconds and I/O bytes of the whole tree so
    far (they only grow), whether a process of it started or ended since the last reading
    (``changed``: a tree that changes is alive), and whether any process of it still runs."""

    cpu_s: float
    io_bytes: int
    changed: bool
    running: bool


CREATE_SUSPENDED = 0x4


def watched_popen() -> dict[str, Any]:
    """``Popen`` options of a child a :class:`ProcessTree` watches: on Windows it starts
    suspended, so it is in its job before it can start anything (the tree resumes it)."""
    return {"creationflags": CREATE_SUSPENDED} if sys.platform == "win32" else {}


class ProcessTree:
    """``proc`` and every process it starts (a wrapper script, a shim or a launcher starts the
    real ffmpeg as its child), for the stall watchdog of :func:`cutpoint.ffmpeg_utils.run`
    (#2088): :meth:`sample` reads their activity, :meth:`kill` ends them all, :meth:`alive`
    tells whether any still runs. Never raises after it is made.

    Windows: ``proc`` (started with :func:`watched_popen`) gets a job object of its own, nested
    in any job Python is in, and is resumed only then; its descendants join the job. The job's
    accounting includes processes that have exited, so a launcher that has ended never reads
    as a stall while its ffmpeg works. The job ends what is still in it once its handle is
    closed (KILL_ON_JOB_CLOSE): by the system when Python ends without stopping the run (a
    crash, a kill, a closed console), so the tree ends with Cutpoint; at the run's end by
    :meth:`end`, so a process that outlived ``proc`` ends then (or by the finalizer of a tree
    dropped unclosed). A session whose job forbids a nested one, or a job whose limit cannot be
    set: no job, no readings (only the cap), and the kill is ``taskkill /T /F`` while ``proc``
    runs. Linux: ``/proc``; the processes found are remembered (by pid and start time), so a
    descendant whose parent exited is still one.
    Other systems: no readings; the kill takes the descendants the live ``proc`` has (``ps``).

    The tree sets itself as ``proc.watch_tree`` before it starts anything, so a Ctrl+C inside
    the start or as it returns still finds it (the caller's stop kills what ``proc`` started,
    :func:`cutpoint.ffmpeg_utils._stop_held`); :meth:`kill` and :meth:`alive` work on a tree whose
    start was cut short. Its job handle is never left closed but set: :meth:`close` sets it to
    None first.

    Raises (when made):
        OSError: On Windows, if the suspended ``proc`` could not be resumed (it was killed).
    """

    def __init__(self, proc: subprocess.Popen[Any]) -> None:
        self.proc = proc
        self._job: Any = None
        self._close: Callable[[], Any] = lambda: None
        self._members: dict[int, int] = {}  # Linux: pid -> start time (clock ticks after boot)
        self._last: dict[int, tuple[int, int]] = {}  # pid -> (CPU in clock ticks, I/O bytes)
        self._gone = (0, 0)  # what members that ended did (whole ticks: the sums only grow)
        self._blind = False
        proc.watch_tree = self  # type: ignore[attr-defined]  # first: see the class docstring
        if sys.platform == "win32":
            self._win_start()
        elif sys.platform.startswith("linux"):
            root = _proc_stat(proc.pid)
            if root is None:
                self._blind = True
            else:
                self._members[proc.pid] = root.start
        else:
            self._blind = True

    # -- reading ---------------------------------------------------------------------------

    def sample(self) -> Activity | None:
        """The tree's :class:`Activity`; None when it cannot be read."""
        if self._blind:
            return None
        try:
            job = self._job  # read once: close() may set it to None meanwhile
            if job is not None:
                return self._win_sample(job)
            return self._linux_sample()
        except Exception as err:  # noqa: BLE001 - no reading is "cannot tell", never an error
            logger.debug("activity of process %s not read: %s", self.proc.pid, err)
            return None

    def alive(self) -> bool:
        """Whether any process of the tree still runs (``proc`` alone where the tree cannot be
        read)."""
        try:
            job = self._job  # read once: close() may set it to None meanwhile
            if job is not None:
                acct = _win_query(job)
                if acct is not None:
                    return acct.active > 0
            elif sys.platform.startswith("linux") and not self._blind:
                return any(st.state != "Z" for st in self._live().values())
        except Exception as err:  # noqa: BLE001
            logger.debug("process tree of %s not read: %s", self.proc.pid, err)
        return self.proc.poll() is None

    def _linux_sample(self) -> Activity:
        live = self._live()
        current: dict[int, tuple[int, int]] = {}
        for pid, st in live.items():
            # the root's reaped children (cutime, cstime) too: one that came and went between
            # two readings was never seen
            cpu = st.cpu + (st.children if pid == self.proc.pid else 0)
            if st.state == "Z":  # its I/O counters may be gone: keep the last ones
                io = self._last.get(pid, (0, 0))[1]
            else:
                io = io_bytes(Path(f"/proc/{pid}/io").read_text(encoding="ascii"))
            current[pid] = (cpu, io)
        changed = bool(self._last) and current.keys() != self._last.keys()
        for pid in self._last.keys() - current.keys():  # ended: keep what it did (monotone)
            cpu, io = self._last[pid]
            self._gone = (self._gone[0] + cpu, self._gone[1] + io)
        self._last = current
        return Activity(
            (self._gone[0] + sum(c for c, _ in current.values())) / os.sysconf("SC_CLK_TCK"),
            self._gone[1] + sum(b for _, b in current.values()),
            changed,
            any(st.state != "Z" for st in live.values()),
        )

    def _live(self) -> dict[int, StatFields]:
        """Linux: the members that still exist (same start time) and their descendants."""
        stats = {pid: st for pid in _pids() if (st := _proc_stat(pid)) is not None}
        root = stats.get(self.proc.pid)
        if not self._members and root is not None and self.proc.returncode is None:
            # made, but its start was cut short (a Ctrl+C) before the root was listed: list it
            # now (not reaped yet, so the pid is still its own)
            self._members[self.proc.pid] = root.start
        live = {
            p: stats[p]
            for p, start in self._members.items()
            if p in stats and stats[p].start == start
        }
        grew = True
        while grew:
            grew = False
            for pid, st in stats.items():
                if pid not in live and st.ppid in live and st.start >= live[st.ppid].start:
                    live[pid] = st
                    grew = True
        self._members = {pid: st.start for pid, st in live.items()}
        return live

    # -- killing ---------------------------------------------------------------------------

    def kill(self) -> None:
        """Kill every process of the tree (``proc`` too); the caller waits (:meth:`alive`). Its
        job part does nothing once the job handle is closed (:meth:`close`); without a job,
        Windows runs ``taskkill /T /F`` only while ``proc`` runs."""
        try:
            job = self._job  # read once: close() may set it to None meanwhile
            if job is not None:
                self._win_terminate(job)
            elif os.name == "nt":  # no job of its own (or closed): the best that can be done
                # only while proc runs: taskkill finds no process by an exited one's pid (the
                # tree is gone as far as alive() can tell), and each call takes about 0.6 s
                if self.proc.poll() is None:
                    subprocess.run(
                        ["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                        capture_output=True,
                        check=False,
                    )
            else:
                self._posix_kill()
        except Exception as err:  # noqa: BLE001
            logger.debug("process tree of %s not killed: %s", self.proc.pid, err)
        with contextlib.suppress(OSError):
            self.proc.kill()

    def _posix_kill(self) -> None:
        """Freeze the tree (so it starts nothing more) until no new member shows up, then kill
        it: a parent killed first would leave its children to init, out of reach."""
        stopped: set[int] = set()
        for _ in range(10):
            found = self._descendants()
            new = found - stopped
            if not new:
                break
            for pid in new:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGSTOP)
            stopped |= new
        for pid in stopped:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)

    def _descendants(self) -> set[int]:
        if sys.platform.startswith("linux") and not self._blind:
            return set(self._live())
        if self.proc.poll() is not None:  # gone: its children cannot be told from others
            return set()
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True)
        return tree_pids(self.proc.pid, parse_ps(out.stdout))

    def close(self) -> None:
        """Release the job handle (Windows) once the tree has ended; again: nothing. The close
        ends whatever is still in the job (KILL_ON_JOB_CLOSE): the callers close a tree once
        :meth:`alive` is False, or at the run's end once its job was ended (:meth:`end`).

        The handle is unset before it is closed: a Ctrl+C between the two leaves it open (the
        finalizer closes it with the tree, else the system at Python's exit, ending what is still
        in the job then), never closed but set, where a later :meth:`kill` would end whatever
        job got its value."""
        self._job = None
        self._close()

    def end(self) -> None:
        """At the run's end (``proc`` has exited): Windows, whatever is still in the job (a
        process that outlived ``proc``) is ended there and the job closed, not when the tree is
        collected or Python exits; no ``taskkill`` (``proc`` has exited). Without a job (POSIX,
        or a session that refused one) nothing: a leftover is left alone, as before."""
        job = self._job  # read once: close() may set it to None meanwhile
        if job is None:
            return
        try:
            if self.alive():
                self._win_terminate(job)
        except Exception as err:  # noqa: BLE001
            logger.debug("process tree of %s not ended: %s", self.proc.pid, err)
        self.close()

    # -- Windows ---------------------------------------------------------------------------

    def _win_start(self) -> None:
        """Make the job, limit it (KILL_ON_JOB_CLOSE), put the suspended ``proc`` in it and
        resume it. A job whose limit cannot be set is closed unused, as one Python's job refuses:
        no job without the limit, which would leave the tree running when Python is killed."""
        import ctypes  # noqa: PLC0415 - Windows only
        from ctypes import wintypes  # noqa: PLC0415

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        k32.SetInformationJobObject.argtypes = (
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD
        )  # fmt: skip
        k32.SetInformationJobObject.restype = wintypes.BOOL
        handle = wintypes.HANDLE(int(self.proc._handle))  # type: ignore[attr-defined]
        # KILL_ON_JOB_CLOSE only: in particular not JOB_OBJECT_LIMIT_BREAKAWAY_OK, so no
        # descendant can leave. Not inheritable (no attributes): no other child holds it open.
        info = _kill_on_close_info()  # first: nothing between the job's creation and its limit
        job = k32.CreateJobObjectW(None, None)
        if not job:
            logger.debug("job object not created: error %d", ctypes.get_last_error())  # type: ignore[attr-defined]
        elif not k32.SetInformationJobObject(
            job, JOB_LIMITS, ctypes.byref(info), ctypes.sizeof(info)
        ):
            logger.debug(
                "job of process %d not limited (error %d): only the cap applies",
                self.proc.pid,
                ctypes.get_last_error(),  # type: ignore[attr-defined]
            )
            k32.CloseHandle(job)
        elif not k32.AssignProcessToJobObject(job, handle):
            # e.g. 5 (access denied): Python's own job forbids a nested one
            logger.debug(
                "process %d not put in a job of its own (error %d): only the cap applies",
                self.proc.pid,
                ctypes.get_last_error(),  # type: ignore[attr-defined]
            )
            k32.CloseHandle(job)
        else:
            self._job = job
            close = weakref.finalize(self, k32.CloseHandle, wintypes.HANDLE(job))
            # at exit the system closes it (ending what is still in the job): no closed handle
            # while set
            close.atexit = False
            self._close = close
        if self._job is None:
            self._blind = True
        ntdll = ctypes.WinDLL("ntdll")  # type: ignore[attr-defined]
        ntdll.NtResumeProcess.argtypes = (wintypes.HANDLE,)
        ntdll.NtResumeProcess.restype = ctypes.c_long
        status = ntdll.NtResumeProcess(handle)
        if status != 0:  # the tree is on proc already: close() unsets the handle first
            self.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.proc.wait(SOFT_STOP_S)
            self.close()
            raise OSError(f"process {self.proc.pid} could not be resumed (NTSTATUS {status:#x})")

    def _win_sample(self, job: Any) -> Activity | None:
        acct = _win_query(job)
        if acct is None:
            return None
        changed = bool(self._last) and self._last.get(0) != (acct.total, acct.active)
        self._last = {0: (acct.total, acct.active)}
        return Activity(acct.cpu_s, acct.io_bytes, changed, acct.active > 0)

    def _win_terminate(self, job: Any) -> None:
        import ctypes  # noqa: PLC0415 - Windows only
        from ctypes import wintypes  # noqa: PLC0415

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
        k32.TerminateJobObject.restype = wintypes.BOOL
        if not k32.TerminateJobObject(job, 1):
            logger.debug("TerminateJobObject failed: error %d", ctypes.get_last_error())  # type: ignore[attr-defined]


class StatFields(NamedTuple):
    """What the watchdog uses of ``/proc/<pid>/stat``."""

    state: str
    ppid: int
    cpu: int  # utime + stime, clock ticks
    children: int  # cutime + cstime of reaped children, clock ticks
    start: int  # start time, clock ticks after boot


def parse_stat(stat: str) -> StatFields:
    """Fields 3, 4, 14+15, 16+17 and 22 of a ``/proc/<pid>/stat`` line. The command name (field
    2, in parentheses) may hold spaces and parentheses itself, so the fields are counted from
    its last ``)``.

    Raises:
        ValueError: If the line is not one.
    """
    f = stat[stat.rindex(")") + 1 :].split()  # f[0] is field 3, the state
    return StatFields(f[0], int(f[1]), int(f[11]) + int(f[12]), int(f[13]) + int(f[14]), int(f[19]))


def _proc_stat(pid: int) -> StatFields | None:
    try:
        return parse_stat(Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError, IndexError):  # gone meanwhile
        return None


def _pids() -> list[int]:
    return [int(e.name) for e in os.scandir("/proc") if e.name.isdigit()]


def io_bytes(io: str) -> int:
    """``rchar + wchar`` of a ``/proc/<pid>/io`` text (every read and write call, so reads from
    the page cache count too).

    Raises:
        ValueError: If either is missing.
    """
    values = dict(line.split(":", 1) for line in io.splitlines() if ":" in line)
    try:
        return int(values["rchar"]) + int(values["wchar"])
    except KeyError as err:
        raise ValueError(f"no {err} in /proc/<pid>/io") from None


def parse_ps(text: str) -> dict[int, int]:
    """pid -> parent pid of ``ps -A -o pid=,ppid=`` output."""
    pairs = (line.split() for line in text.splitlines())
    return {
        int(p[0]): int(p[1]) for p in pairs if len(p) == 2 and p[0].isdigit() and p[1].isdigit()
    }


def tree_pids(root: int, parents: dict[int, int]) -> set[int]:
    """``root`` and its descendants in a pid -> parent pid map."""
    found, grew = {root}, True
    while grew:
        grew = False
        for pid, ppid in parents.items():
            if ppid in found and pid not in found:
                found.add(pid)
                grew = True
    return found


class JobAccounting(NamedTuple):
    cpu_s: float
    io_bytes: int
    total: int  # processes ever in the job
    active: int  # processes in it now


# JOBOBJECT_BASIC_AND_IO_ACCOUNTING_INFORMATION (QueryInformationJobObject class 8): BasicInfo
# (TotalUserTime, TotalKernelTime, ThisPeriodTotalUserTime, ThisPeriodTotalKernelTime as
# LARGE_INTEGER in 100 ns; TotalPageFaultCount, TotalProcesses, ActiveProcesses,
# TotalTerminatedProcesses as DWORD), then IoInfo (IO_COUNTERS: Read, Write, Other operation
# counts, Read, Write, Other transfer counts, ULONGLONG). 96 bytes, no padding.
JOB_ACCOUNTING = struct.Struct("<4q4I6Q")


def job_accounting(buf: bytes) -> JobAccounting:
    """The :class:`JobAccounting` of a JOBOBJECT_BASIC_AND_IO_ACCOUNTING_INFORMATION buffer:
    the job's CPU time (user + kernel) and its read and write transfers (not "other")."""
    user, kernel, _pu, _pk, _faults, total, active, _ended, *io = JOB_ACCOUNTING.unpack(buf)
    return JobAccounting((user + kernel) / 1e7, io[3] + io[4], total, active)


def _win_query(job: Any) -> JobAccounting | None:
    """QueryInformationJobObject of ``job``; None on any failure."""
    import ctypes  # noqa: PLC0415 - Windows only
    from ctypes import wintypes  # noqa: PLC0415

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    k32.QueryInformationJobObject.argtypes = (
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p
    )  # fmt: skip
    k32.QueryInformationJobObject.restype = wintypes.BOOL
    buf = ctypes.create_string_buffer(JOB_ACCOUNTING.size)
    if not k32.QueryInformationJobObject(job, 8, buf, JOB_ACCOUNTING.size, None):
        logger.debug("QueryInformationJobObject failed: error %d", ctypes.get_last_error())  # type: ignore[attr-defined]
        return None
    return job_accounting(buf.raw)
