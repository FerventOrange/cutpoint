"""Ending, in a test's clean-up, only a process the test can prove is its own.

A clean-up that kills by a pid it read earlier (from a pid file, a job's output) can end a
stranger: once its own stand-in has ended, the pid is free, and Windows hands pids out again
at once. Under xdist that stranger can be another worker's healthy ffmpeg, which then fails
with ``exit 15`` and no output (``os.kill(pid, SIGTERM)`` on Windows is TerminateProcess with
exit code 15). So the process with that pid is ended only when it was created before
``alive_at``, a moment the test's own process certainly had the pid (its pid file's mtime: it
was writing the file): any process given the pid after that was created later.

The proof: a live process created before ``alive_at`` holds the pid now, and the test's own
process held it at ``alive_at``; only one process holds a pid at a time, so both are the same
one. It needs ``alive_at`` to be a moment the own process certainly held the pid: a pid file's
mtime (it was writing it), the time a job's pid line was read while the job's child sleeps,
or the start of a process listing (every process the listing shows held its pid at some
moment after that start). A time read from the record itself (a listing's creation time, in
whole seconds on Windows) is no proof: another process created in the same second matches.

The check and the kill go through one handle (Windows: OpenProcess; Linux: a pidfd), so the
pid cannot change hands between them. Elsewhere (no creation time to read) nothing is ended:
the stand-ins end by themselves after their bounded sleep.

The helper may decline its own process: one whose start is less than a clock tick (Windows:
16 ms; Linux: 1/CLK_TCK) before ``alive_at`` (a stand-in whose first line writes its pid file
on a fast machine). That is the safe direction: it is not ended, and a test that failed then
leaves its stand-in to that stand-in's bounded sleep."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Protocol

from cutpoint import procs

_WIN_TICK_S = 0.016  # Windows' default clock tick (15.6 ms): its times may be that coarse


class _Handle(Protocol):
    def created(self) -> float | None: ...  # see is_same_instance
    def end(self, tree: bool) -> None: ...
    def close(self) -> None: ...


def is_same_instance(created: float | None, alive_at: float) -> bool:
    """Whether a live process created at ``created`` is the one that had its pid at
    ``alive_at``: strictly earlier (a pid's next owner is created after the last one ended,
    and a stand-in writes its pid file well after its start). ``created``: epoch seconds, a
    bound the real start is not after (the clock tick after it), so a coarse clock never
    makes a later owner look earlier; None (ended, or cannot be told): not proven."""
    return created is not None and created < alive_at


def end_own(pid: int, alive_at: float, *, tree: bool = False) -> bool:
    """End the process ``pid`` if it is still the one that had that pid at ``alive_at``
    (epoch seconds). True when it was ended; never raises.

    ``tree`` (Windows): ``taskkill /T`` too, while the handle holds the pid. Proven: the pid
    names the process checked. Not proven: its descendants, which taskkill finds by their
    recorded parent pid; a stranger is among them only if it records a parent pid of the tree
    that is not its parent (Windows keeps a parent pid after that parent ends: the pid went
    on to a process of the tree): unlikely in a test's short tree, not excluded. Linux: the
    process only, as the sites' SIGKILL."""
    if pid <= 0 or pid > 0xFFFFFFFF:
        return False
    with _opened(pid) as proc:
        if proc is None or not is_same_instance(proc.created(), alive_at):
            return False
        with suppress(OSError, subprocess.SubprocessError):
            proc.end(tree)
            return True
    return False


def pid_in(pid_file: Path) -> int | None:
    """The pid in ``pid_file``, or None: not there yet, or not readable at this moment (on
    Windows a file just renamed into place can refuse a read: PermissionError)."""
    try:
        return int(pid_file.read_text())
    except (OSError, ValueError):  # ValueError: empty or partial
        return None


def end_own_pid_file(pid_file: Path, retry_s: float = 1.0) -> bool:
    """:func:`end_own` for the process that wrote ``pid_file`` (its pid; its mtime, a moment
    the writer had that pid). A file that is there but cannot be read yet is read again for up
    to ``retry_s``; a missing one at once ends nothing."""
    deadline = time.monotonic() + retry_s
    while True:
        try:
            alive_at = pid_file.stat().st_mtime
            pid = int(pid_file.read_text())
        except FileNotFoundError:  # never written
            return False
        except (OSError, ValueError):  # PermissionError (Windows), or empty or partial
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
            continue
        return end_own(pid, alive_at)


def end_own_pid_files(folder: Path) -> None:
    """The clean-up of the interrupt tests: every ``folder/*.pid`` writer still running (a
    stand-in a failed test left) is ended; a pid that changed hands is left alone."""
    for pid_file in folder.glob("*.pid"):
        end_own_pid_file(pid_file)


@contextmanager
def _opened(pid: int) -> Iterator[_Handle | None]:
    """A handle on the process ``pid`` now (None: no such process, or no way to prove it)."""
    if sys.platform == "win32":
        proc: _Handle | None = _WinProcess.open(pid)
    elif sys.platform.startswith("linux") and hasattr(os, "pidfd_open"):
        proc = _LinuxProcess.open(pid)
    else:
        proc = None
    try:
        yield proc
    finally:
        if proc is not None:
            proc.close()


class _WinProcess:
    """An OpenProcess handle: while it is open, the pid stays with this process."""

    def __init__(self, k32: Any, handle: Any, pid: int) -> None:
        self.k32, self.handle, self.pid = k32, handle, pid

    @classmethod
    def open(cls, pid: int) -> _WinProcess | None:
        import ctypes  # noqa: PLC0415 - Windows only
        from ctypes import wintypes  # noqa: PLC0415

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        # PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION
        handle = k32.OpenProcess(0x0001 | 0x1000, False, pid)
        return cls(k32, handle, pid) if handle else None

    def created(self) -> float | None:
        import ctypes  # noqa: PLC0415 - Windows only
        from ctypes import wintypes  # noqa: PLC0415

        code = wintypes.DWORD()
        if not self.k32.GetExitCodeProcess(self.handle, ctypes.byref(code)):
            return None
        if code.value != 259:  # not STILL_ACTIVE: it has ended (another handle keeps its pid)
            return None
        created = procs._win_created(self.k32, self.handle)
        return None if created is None else created + _WIN_TICK_S

    def end(self, tree: bool) -> None:
        if tree:  # the open handle keeps the pid from naming any other process meanwhile
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(self.pid)], capture_output=True, timeout=30
            )
        self.k32.TerminateProcess(self.handle, 1)  # 1, as the code under test's kills

    def close(self) -> None:
        self.k32.CloseHandle(self.handle)


class _LinuxProcess:
    """A pidfd: signals through it reach this process only, never a later owner of the pid."""

    def __init__(self, fd: int, pid: int) -> None:
        self.fd, self.pid = fd, pid

    @classmethod
    def open(cls, pid: int) -> _LinuxProcess | None:
        try:
            return cls(os.pidfd_open(pid), pid)
        except OSError:  # ProcessLookupError: no such process
            return None

    def created(self) -> float | None:
        try:
            stat = Path(f"/proc/{self.pid}/stat").read_text(encoding="utf-8", errors="replace")
            ticks = int(stat.rsplit(")", 1)[1].split()[19])  # field 22: start, ticks since boot
            signal.pidfd_send_signal(self.fd, 0)  # still ours after the read: it read ours
        except (OSError, ValueError, IndexError):
            return None
        boot = time.time() - time.clock_gettime(time.CLOCK_BOOTTIME)
        return boot + (ticks + 1) / os.sysconf("SC_CLK_TCK")  # the tick after its start

    def end(self, tree: bool) -> None:  # tree: as the sites' SIGKILL, the process only
        signal.pidfd_send_signal(self.fd, signal.SIGKILL)

    def close(self) -> None:
        os.close(self.fd)
