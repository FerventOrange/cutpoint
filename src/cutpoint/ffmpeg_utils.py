"""Thin wrappers around the ffmpeg / ffprobe executables.

Media reads go through a few typed primitives: :func:`ffprobe_json` (metadata),
:func:`decode_raw` (raw video frames), :func:`grab_images` (JPEG/PNG stills) and
:func:`decode_pcm` (audio samples). Each one reads the staged copy of a source
(:func:`stage_inputs`), accepts an optional timeout and raises :class:`FFmpegError`
with the tail of ffmpeg's stderr on failure. Their argv builders
(``*_args``) are pure functions. Note the hardware defaults differ, as their
callers expect: :func:`decode_raw` tries the probed GPU decoder first (``hwaccel="auto"``:
CUDA, then VAAPI), while :func:`grab_images` decodes on the CPU unless asked (``hwaccel=None``).

The executables are located (in order) via the ``CUTPOINT_FFMPEG`` /
``CUTPOINT_FFPROBE`` environment variables, the tested build in Cutpoint's tools folder
(:mod:`cutpoint.ffmpeg_build`), ``PATH``, and on Windows the WinGet package folder
(so a fresh ``winget install Gyan.FFmpeg``, which the installer runs on a Windows system with no
tested build, works before the shell's PATH is refreshed).
"""

from __future__ import annotations

import glob
import io
import itertools
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from collections import deque
from collections.abc import Callable, Generator, Iterator, Sequence
from concurrent.futures import FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, lru_cache
from pathlib import Path
from typing import IO, Any, Literal, NamedTuple, cast

import numpy as np

from cutpoint import ffmpeg_build, folders, paths, procs, state
from cutpoint.cache import atomic_path, host_tag
from cutpoint.config import get_config
from cutpoint.errors import (
    EncoderUnavailableError,
    FFmpegError,
    FFmpegNotFoundError,
    FFmpegStalled,
    FolderBusyError,
)
from cutpoint.utils import file_stamp

logger = logging.getLogger(__name__)


class RunCancelled(Exception):
    """A :func:`run_progress` was stopped by its ``cancel`` event (ffmpeg was killed)."""


PROGRESS_DRAIN_S = 5.0  # run_progress reads the rest of the progress pipe this long after exit
# a failed child in a ChildScope waits this long for the cancel of a Ctrl+C (3 polls of the
# controlling thread, clips.POLL_S) before its exit counts as an ffmpeg failure
STOP_GRACE_S = 0.3
GRAB_WORKERS = 4  # frames of one moment grabbed at once (each is its own ffmpeg, #909, #946)


def exit_code(rc: int) -> str:
    """``rc`` as error messages show it.

    Windows reports crash codes (NTSTATUS) unsigned, e.g. 3221225477; these are shown
    signed with their hex form, ``-1073741819 (0xC0000005)``. Ordinary codes and POSIX
    signals (``-9``) are shown as they are.
    """
    if -256 < rc < 2**31:
        return str(rc)
    u = rc & 0xFFFFFFFF
    return f"{u - 2**32 if u >= 2**31 else u} (0x{u:08X})"


@state.register_cache
@cache
def find_tool(name: str) -> str:
    """Return the absolute path of ``ffmpeg`` or ``ffprobe``.

    In a command of the CLI the first lookup also warns when it is not the tested build
    (:func:`cutpoint.ffmpeg_build.used`).

    Args:
        name: Either ``"ffmpeg"`` or ``"ffprobe"``.

    Raises:
        FFmpegNotFoundError: If the executable cannot be found anywhere.
    """
    exe = _locate(name)
    ffmpeg_build.used(exe)
    return exe


def _locate(name: str) -> str:
    env = paths.env(name.upper())
    if env:
        if not Path(env).is_file():
            raise FFmpegNotFoundError(
                f"CUTPOINT_{name.upper()} is set to {env!r}, which is not a file. Set it to "
                f"the full path of {name}, or unset it to let Cutpoint find {name}."
            )
        return env
    if tested := ffmpeg_build.installed_tool(name):
        return str(tested)
    on_path = _on_path(name)
    if on_path:
        return on_path
    tested_build = (
        f"Get the build Cutpoint is tested with: {ffmpeg_build.SETUP_COMMAND}. Or install"
        if ffmpeg_build.build_for_here()
        else "There is no build Cutpoint is tested with for this system: install"
    )
    if sys.platform != "win32":
        by = "brew install" if sys.platform == "darwin" else "sudo apt install"
        raise FFmpegNotFoundError(
            f"{name} not found. {tested_build} ffmpeg 6.1 or newer with your package manager "
            f"(e.g. {by} ffmpeg) or set CUTPOINT_{name.upper()}=/path/to/{name}."
        )
    local = os.environ.get("LOCALAPPDATA", "")
    roots = [
        # no LOCALAPPDATA: no WinGet folders (not ones relative to the current folder)
        *(
            [Path(local) / "Microsoft" / "WinGet" / d for d in ("Links", "Packages")]
            if local
            else []
        ),
        Path("C:/ffmpeg/bin"),
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "ffmpeg" / "bin",  # noqa: SIM112 - Windows spelling
    ]
    for root in roots:
        if not root.is_absolute() or not root.is_dir():
            continue
        hits = sorted(root.glob(f"**/{name}.exe"), key=lambda p: len(str(p)))
        if hits:
            # a guessed folder (C:/ffmpeg/bin can be made by any local user): say which
            logger.info("Using %s (not on PATH)", hits[0])
            return str(hits[0])
    raise FFmpegNotFoundError(
        f"{name} not found. {tested_build} it (winget install --id Gyan.FFmpeg -e) or set "
        f"the CUTPOINT_{name.upper()} environment variable to the full path of {name}.exe."
    )


def _on_path(name: str) -> str | None:
    """``shutil.which(name)`` over the absolute folders of ``PATH`` only: on Windows a plain
    lookup tries the current folder first, so an ``ffmpeg.exe`` in the footage folder
    cutpoint runs from would win (A664)."""
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        hit = shutil.which(str(Path(folder) / name)) if Path(folder).is_absolute() else None
        if hit:
            return hit
    return None


def stage_inputs(cmd: list[str]) -> list[str]:
    """Redirect every ``-i <source>`` of an ffmpeg command to its staged copy.

    ``cutpoint stage`` copies sources on slow or network storage to a local folder once; see
    :func:`cutpoint.stage.staged_path`. Arguments that are not staged
    sources are returned unchanged.
    """
    from cutpoint.stage import staged_path  # noqa: PLC0415

    out = list(cmd)
    for i in range(len(out) - 1):
        if out[i] == "-i":
            out[i + 1] = staged_path(str(out[i + 1]))
    return out


class ChildScope:
    """ffmpeg runs of worker threads that a controlling thread can stop (parallel export, #464).

    A thread inside :func:`child_scope` registers every :func:`run` child here. After
    :meth:`cancel` no new child starts, and a child that ends (stopped by the same Ctrl+C or
    Ctrl+Break as Python, or by :meth:`kill`) raises KeyboardInterrupt instead of
    FFmpegError, so its ``.part`` is removed and no CPU retry follows
    (:func:`encode_with_fallback` retries FFmpegError only). ffmpeg can get the Ctrl+C and
    exit before the controlling thread cancels, so a child that fails waits up to
    :data:`STOP_GRACE_S` for a cancel before its exit counts as a failure.

    GPU encodes of the scope's threads also hold a slot (:meth:`acquire_gpu`): once NVENC has
    no free encode session (#470), :meth:`limit_gpu` lets one GPU encode run at a time.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: set[subprocess.Popen] = set()
        self._stopped = threading.Event()
        self._gpu = threading.Condition()
        self._gpu_running = 0
        self._gpu_limit: int | None = None  # None: as many as there are threads
        self._gpu_retries = 0  # retries waiting for a slot: they go before new clips

    @property
    def cancelled(self) -> bool:
        return self._stopped.is_set()

    def wait_cancelled(self, timeout: float) -> bool:
        """Whether the scope is cancelled within ``timeout`` seconds."""
        return self._stopped.wait(timeout)

    def check(self) -> None:
        """Raise KeyboardInterrupt once the scope is cancelled."""
        if self.cancelled:
            raise KeyboardInterrupt

    def cancel(self) -> None:
        """Start no new child; running ones go on until they exit or :meth:`kill`."""
        self._stopped.set()
        with self._gpu:  # a thread waiting for a GPU slot stops too
            self._gpu.notify_all()

    def kill(self) -> None:
        """Cancel and kill every running child."""
        with self._lock:
            self._stopped.set()
            running = list(self._procs)
        with self._gpu:
            self._gpu.notify_all()
        for proc in running:
            _kill_quietly(proc)

    def acquire_gpu(self, retry: bool = False) -> bool:
        """Wait for a GPU encode slot (a ``retry`` goes before new clips); release it with
        :meth:`release_gpu`. Returns whether the encode now runs alone under :meth:`limit_gpu`.

        Raises:
            KeyboardInterrupt: If the scope is or gets cancelled first.
        """
        with self._gpu:
            if retry:
                self._gpu_retries += 1
            try:
                while True:
                    self.check()
                    limit = self._gpu_limit
                    if limit is None or (
                        self._gpu_running < limit and (retry or not self._gpu_retries)
                    ):
                        break
                    self._gpu.wait()
            finally:
                if retry:
                    self._gpu_retries -= 1
            self._gpu_running += 1
            return limit is not None

    def release_gpu(self) -> None:
        with self._gpu:
            self._gpu_running -= 1
            self._gpu.notify_all()

    def limit_gpu(self) -> bool:
        """One GPU encode at a time from now on; True for the call that set the limit."""
        with self._gpu:
            first = self._gpu_limit is None
            self._gpu_limit = 1
            return first

    def add(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._procs.add(proc)
            if not self.cancelled:
                return
        _kill_quietly(proc)  # cancelled while it started

    def discard(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._procs.discard(proc)


def _kill_quietly(proc: subprocess.Popen) -> None:
    """Kill ``proc`` (a watched one with everything it started, #2088); an OSError (it already
    exited, or access denied) is logged, not raised."""
    tree = getattr(proc, "watch_tree", None)
    if tree is not None:
        tree.kill()
    try:
        proc.kill()
    except OSError as err:
        logger.debug("kill of child %s failed: %s", proc.pid, err)


_SCOPE = threading.local()


@contextmanager
def child_scope(scope: ChildScope) -> Iterator[ChildScope]:
    """Register this thread's :func:`run` children in ``scope`` (see :class:`ChildScope`)."""
    previous = getattr(_SCOPE, "current", None)
    _SCOPE.current = scope
    try:
        yield scope
    finally:
        _SCOPE.current = previous


class _Refused(Exception):
    """A :func:`map_in_steps` call that started after another call failed (``first_error``)."""


def map_in_steps[T, R](
    fn: Callable[[T], R], items: Sequence[T], workers: int, *, first_error: bool = False
) -> list[R]:
    """``list(pool.map(fn, items))`` on ``min(workers, len(items))`` threads, for calls that
    run ffmpeg (frame grabs, measurements: calls whose children write nothing that is kept).

    The calls run in one :class:`ChildScope` and this thread waits for them in steps of
    :data:`~cutpoint.procs.STEP_S`, so a Ctrl+C (KeyboardInterrupt) is raised within a step on
    Windows too. When this thread is itself in a :func:`child_scope` (an export worker), a
    cancel of that scope counts as a Ctrl+C here, seen within a step. When the wait ends in an
    exception (a Ctrl+C or a call's), the calls still queued then never run, the running
    children are killed at once (as an interrupted probe), and every worker has ended before
    the exception leaves; a worker whose call failed may start the next queued call before
    this thread has seen the failure, and that call's children are killed at once. A Ctrl+C
    while the workers end kills again and is raised then, instead of a call's exception.
    ``first_error``: raise as soon as any call has failed (of the calls failed by then, the
    first in ``items`` order), not once the calls before it end; a call that starts after
    another call has failed does not run ``fn`` at all. One item or one worker: the calls run
    in this thread, one by one (in its own scope, if any).

    Raises:
        BaseException: The exception of the first call (in ``items`` order) that raised one;
            with ``first_error``, the first of those failed when a failure is first seen.
        KeyboardInterrupt: On a Ctrl+C, or a cancel of this thread's scope, also while the
            workers end.
    """
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    outer: ChildScope | None = getattr(_SCOPE, "current", None)
    scope = ChildScope()
    refuse = threading.Event()  # a call has failed: with first_error, later calls refuse

    def call(x: T) -> R:
        with child_scope(scope):
            scope.check()
            if first_error and refuse.is_set():
                raise _Refused
            try:
                return fn(x)
            except BaseException:
                refuse.set()  # before its future is done: a refused call can end first
                raise

    pool = ThreadPoolExecutor(min(workers, len(items)), "cutpoint-map")
    futures: list[Future[R]] = []
    leaving: BaseException | None = None  # what the wait ended in
    interrupt: KeyboardInterrupt | None = None  # the first Ctrl+C while the workers end
    try:
        for x in items:
            futures.append(pool.submit(call, x))
        # Invariant: a _Refused exists only after some call's fn raised, and that call's
        # future becomes done with its own exception (it stays in ``pending`` until then).
        # So the scan skips refusals and finds the real failure within a step or, at the
        # latest, once ``pending`` is empty: the loop raises it and _Refused never leaves.
        # The item-order pass below meets no _Refused: without first_error no call refuses,
        # with it the pass is reached only when no call failed.
        pending = set(futures) if first_error else set()
        while pending:
            if outer is not None:
                outer.check()
            _, pending = wait(pending, procs.STEP_S, return_when=FIRST_EXCEPTION)
            for f in futures:  # of the calls failed by now, the first in item order raises
                failed = f.exception() if f.done() else None
                if failed is not None and not isinstance(failed, _Refused):
                    f.result()
        results: list[R] = []
        for f in futures:
            while not f.done():
                if outer is not None:
                    outer.check()
                wait([f], procs.STEP_S)
            results.append(f.result())
        return results
    except BaseException as err:
        leaving = err
        scope.kill()
        raise
    finally:
        for f in futures:
            f.cancel()  # not started yet
        while not all(f.done() for f in futures):
            try:
                wait(futures, procs.STEP_S)
                if outer is not None:
                    outer.check()
            except KeyboardInterrupt as err:
                interrupt = interrupt or err
                scope.kill()
        pool.shutdown()
        if interrupt is not None and not isinstance(leaving, KeyboardInterrupt):
            raise interrupt  # Ctrl+C wins over a call's exception


def _spawn(
    cmd: list[str],
    scope: ChildScope | None,
    *,
    isolate: bool = False,
    held: list[subprocess.Popen] | None = None,
    **popen: Any,
) -> subprocess.Popen:
    """Start ``cmd`` (``popen``: the ``Popen`` options of the caller's output handling) and
    register it in ``scope``. ``isolate``: in its own process group (Windows; also in a job
    object that ends it with Python) or session (POSIX), without stdin
    (:func:`cutpoint.procs.isolated_kwargs`). ``held``: the child is appended to it before
    anything else, so the caller's guard (a ``try`` around this call and the wait) has it even
    when a Ctrl+C lands as this returns (:func:`_stop_held`).

    Raises:
        KeyboardInterrupt: If ``scope`` is cancelled before the child starts.
    """
    if scope is not None:
        scope.check()
    # What no code can close: a Ctrl+C inside Popen() after the process was created (CPython
    # closes the pipes then, not the child) or at the end of the call, before ``proc`` is bound,
    # loses the handle. From the binding on, the child is in a ``try``: CPython raises a pending
    # KeyboardInterrupt only at a call, a function's entry or a loop's jump, not at a store.
    proc = subprocess.Popen(cmd, **popen, **(procs.isolated_kwargs() if isolate else {}))
    try:
        if held is not None:
            held.append(proc)
        if isolate:
            procs.kill_with_parent(proc)
        if scope is not None:
            scope.add(proc)
    except BaseException as err:  # a Ctrl+C right after the start: no child left behind
        if held is None or proc not in held:  # held: the caller stops it, by its kind's rules
            procs.stop_child(proc, err)
        if scope is not None:
            scope.discard(proc)  # a set's discard: safe when it was never added
        raise
    return proc


def _stop_held(
    held: list[subprocess.Popen],
    scope: ChildScope | None,
    err: BaseException,
    *,
    grace: float | None,
    watched: bool = False,
    reading: Sequence[Any] = (),
    label: str | None = None,
) -> None:
    """The guard of a caller of :func:`_spawn` (``held``): ``err`` left before the code that
    waits for the child took it over (that code empties ``held``), so the child is stopped here
    as that code would (:func:`cutpoint.procs.stop_child` with ``grace``) and leaves ``scope``.
    ``watched`` (:func:`_watched`, also when its tree's start was cut short): killed at once
    with all it started, by the tree it carries (``watch_tree``: a tree sets it before it
    starts) or, without one, POSIX, a new one (it ran from the start; Windows: still
    suspended, it started nothing), and left in ``scope`` as long as any of that runs. Its
    output pipes are closed then (no ``communicate`` reads them yet, on Windows neither), but
    not those in ``reading``: a thread of the caller may read them (a close would wait for it).
    ``label``: as in :func:`~cutpoint.procs.stop_child` (a child still running after its kill
    is named in a warning); not for a watched one.
    """
    for proc in held:
        tree = None
        try:
            if watched and sys.platform != "win32" and getattr(proc, "watch_tree", None) is None:
                proc.watch_tree = procs.ProcessTree(proc)  # type: ignore[attr-defined]
        finally:  # a second Ctrl+C as the tree is made still stops the child
            if watched:
                tree = getattr(proc, "watch_tree", None)
            if tree is not None:
                _kill_tree(proc, tree)
            else:
                procs.stop_child(proc, err, grace=grace, label=label)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None and pipe not in reading:
                with suppress(OSError):
                    pipe.close()
        if tree is not None:
            if tree.alive():
                continue
            tree.close()
            proc.watch_tree = None  # type: ignore[attr-defined]  # no cycle: freed at once
        if scope is not None:
            scope.discard(proc)
    held.clear()


def _communicate(
    proc: subprocess.Popen,
    scope: ChildScope | None,
    timeout: float | None,
    tool: str,
    where: str = "",
    *,
    grace: float | None = None,
    held: list[subprocess.Popen] | None = None,
) -> tuple[Any, Any]:
    """``(stdout, stderr)`` of ``proc`` (from :func:`_spawn`) once it exits; it leaves
    ``scope`` then. Killed after ``timeout`` seconds (:class:`FFmpegError` naming ``tool``,
    then ``where``) and on any other error (:func:`cutpoint.procs.stop_child`). The exit code
    is the caller's. It is read in steps of at most :data:`POLL_S` (up to ``timeout``): on
    Windows a wait for the child does not see Ctrl+C until it ends. After Ctrl+C the child
    gets ``grace`` seconds (None: :data:`~cutpoint.procs.INTERRUPT_GRACE_S`) to exit.
    ``held``: the caller's guard (:func:`_spawn`), emptied once this has the child.

    Raises:
        FFmpegError: If it runs longer than ``timeout`` seconds.
        KeyboardInterrupt: If ``scope`` is cancelled by the time it ends, or within
            :data:`STOP_GRACE_S` after a failed exit (it got the Ctrl+C first).
    """
    try:
        if held is not None:
            held.clear()  # this stops it from here on
        stdout, stderr = _communicate_in_steps(proc, timeout)
    except subprocess.TimeoutExpired as err:
        proc.kill()
        # Only the killed child is waited for, not the rest of its output (dropped anyway): a
        # process it started can hold the pipes open for as long as it runs
        procs.wait_in_steps(proc, procs.SOFT_STOP_S)
        _close_pipes(proc)
        raise FFmpegError(f"{tool} timed out after {timeout:g}s{where}") from err
    except BaseException as err:
        procs.stop_child(proc, err, grace=procs.INTERRUPT_GRACE_S if grace is None else grace)
        raise
    finally:
        if scope is not None:
            scope.discard(proc)
    if scope is not None:
        scope.check()  # stopped from outside: not an ffmpeg failure
        if proc.returncode != 0 and scope.wait_cancelled(STOP_GRACE_S):
            raise KeyboardInterrupt  # ffmpeg got the Ctrl+C before the scope was cancelled
    return stdout, stderr


def _close_pipes(proc: subprocess.Popen) -> None:
    """Close the output pipes of ``proc``, whose output is not read to the end. Not on Windows:
    there ``communicate``'s reader threads hold the pipes' locks while they read (a close would
    wait for them), and they close the pipes themselves at the end of the output."""
    if os.name == "nt":
        return
    for pipe in (proc.stdout, proc.stderr):
        if pipe is not None:
            with suppress(OSError):
                pipe.close()


def _communicate_in_steps(proc: subprocess.Popen, timeout: float | None) -> tuple[Any, Any]:
    """``proc.communicate(timeout=timeout)`` as timed steps of at most :data:`POLL_S`, the last
    one ending at the same deadline, so a Ctrl+C is raised at the end of a step. A
    ``communicate`` after a TimeoutExpired goes on with the output read so far (no input is
    sent: none was given).

    Raises:
        subprocess.TimeoutExpired: As ``communicate`` with ``timeout``, once the step that
            reaches the deadline ends.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        last = False
        step = POLL_S
        if deadline is not None:
            left = max(0.0, deadline - time.monotonic())
            last = left <= POLL_S
            step = min(POLL_S, left)
        try:
            return proc.communicate(timeout=step)
        except subprocess.TimeoutExpired as err:
            if last and timeout is not None:  # last is only set with a timeout
                raise subprocess.TimeoutExpired(err.cmd, timeout, err.output, err.stderr) from None


# The stall watchdog of run(watch=...) (#2088): a child that shows no sign of life (CPU time
# and I/O bytes of it and all it started, procs.ProcessTree) for a window is killed, and so is one that runs past a cap.
POLL_S = 2.0  # how often the child's counters are read
STALL_S = 120.0  # default window (CUTPOINT_STALL_TIMEOUT): an SMB read may block ~60 s and return
# two readings further apart than this: the machine slept (or the watch did not run); the
# window starts again and the cap counts this much of the gap, not all of it
JUMP_S = 10.0
CPU_MIN_S = 0.5  # CPU seconds since the last sign of life that count as one
IO_MIN_B = 1 << 20  # bytes read or written since the last sign of life that count as one
KILL_WAIT_S = 30.0  # a killed child gets this long to end (Windows: it holds its output open)
CAP_MIN_S = 600.0  # a clip export's cap: CAP_FACTOR times the clip's length, at least this
CAP_FACTOR = 20
_now = time.monotonic  # the watchdog's clock (tests replace it)


def stall_window() -> float | None:
    """The stall window in seconds (``CUTPOINT_STALL_TIMEOUT``, default :data:`STALL_S`);
    None when it is 0: no stall check and no cap.

    Raises:
        ValueError: If the variable is not a number of seconds, 0 or more.
    """
    value = paths.env("STALL_TIMEOUT")
    if value is None:
        return STALL_S
    try:
        seconds = float(value)
    except ValueError:
        seconds = -1.0
    if not 0 <= seconds < float("inf"):  # also NaN
        raise ValueError(
            f"CUTPOINT_STALL_TIMEOUT is {value!r}; expected seconds, 0 or more (0 turns the "
            "check off)"
        )
    return seconds or None


@dataclass(frozen=True)
class Watch:
    """How :func:`run` watches its child (#2088). ``label`` names the run in logs;
    ``stall_s``: kill it after this long without a sign of life (CPU or I/O, see
    :data:`CPU_MIN_S`, :data:`IO_MIN_B`); ``cap_s``: kill it after this long in all. Either
    may be None (no such limit). Time the machine slept (a gap over :data:`JUMP_S` between
    two readings) counts toward the stall window not at all, toward the time limit at most
    :data:`JUMP_S` a gap: a watch that is late step after step still ends the run at its cap."""

    label: str
    cap_s: float | None
    stall_s: float | None


def measure_watch(label: str, seconds: float) -> Watch | None:
    """The :class:`Watch` of a measurement run of ``label`` over ``seconds`` of media: the
    stall window of :func:`stall_window` and the cap of a clip export (:data:`CAP_FACTOR`
    times ``seconds``, at least :data:`CAP_MIN_S`). None when the check is off (a window of 0).

    Raises:
        ValueError: As :func:`stall_window`.
    """
    stall_s = stall_window()
    return None if stall_s is None else Watch(label, max(CAP_MIN_S, CAP_FACTOR * seconds), stall_s)


def _watched(
    proc: subprocess.Popen,
    scope: ChildScope | None,
    timeout: float | None,
    tool: str,
    watch: Watch,
    *,
    held: list[subprocess.Popen] | None = None,
) -> tuple[Any, Any]:
    """:func:`_communicate` of a :func:`run` child under ``watch``: the child and every process
    it starts (:class:`cutpoint.procs.ProcessTree`; a wrapper's or launcher's ffmpeg) are
    watched and killed together. The child stays in ``scope`` until all of them have ended, so
    the scope's :meth:`~ChildScope.kill` reaches them too. At its normal end, a process the
    child left running is ended on Windows (:meth:`~cutpoint.procs.ProcessTree.end`) and left
    alone elsewhere, as before. Once the tree is closed, the child no longer holds it
    (``watch_tree`` is None), so both are freed at once, not by the cyclic garbage collector
    (Windows: the job handle with them); a tree that still runs stays on the child, in
    ``scope``. ``held``: as in :func:`_communicate`. On Windows its output is read by a
    :class:`_PipeReader` (:func:`_pipe_reader`), whose pipes are closed here at the end.

    Raises:
        FFmpegStalled: If ``watch`` killed it.
        FFmpegError: If it runs longer than ``timeout`` seconds, or (Windows) it could not be
            started in a job of its own.
        KeyboardInterrupt: As :func:`_communicate`, also instead of FFmpegStalled.
    """
    try:
        if held is not None:
            held.clear()  # this stops it from here on
        tree = procs.ProcessTree(proc)
    except BaseException as err:  # OSError: not resumed (killed); Ctrl+C before or as it runs
        # killed at once with what it started: the tree is on proc from its start on, also
        # when that start (or its return) was cut short; Windows without one: still suspended
        _stop_held([proc], scope, err, grace=0.0, watched=True)
        if isinstance(err, OSError):
            if scope is not None:
                scope.check()  # cancelled as it started: a stop, not an ffmpeg failure
            raise FFmpegError(f"{tool} could not be started: {err}") from err
        raise
    reader = None
    try:
        proc.watch_tree = tree  # type: ignore[attr-defined]  # the tree set it; a stand-in may not
        reader = _pipe_reader(proc)
        stdout, stderr = _watch_loop(proc, scope, timeout, tool, watch, tree, reader)
        tree.end()  # Windows: what the child left running ends now; POSIX: nothing (as before)
    except FFmpegStalled:
        if scope is not None:
            scope.check()  # stopped from outside meanwhile: Ctrl+C wins over a retry
        raise
    except BaseException as err:
        _stop_watched(proc, tree, err, reader)
        _close_pipes(proc)  # not read to the end (Windows: the reader's close below)
        raise
    finally:
        if reader is not None:
            reader.close()  # after any stop: the child is not cut off from its stderr first
        if not tree.alive():
            tree.close()
            proc.watch_tree = None  # type: ignore[attr-defined]  # no cycle: freed at once
            if scope is not None:
                scope.discard(proc)
    if scope is not None:
        scope.check()
        if proc.returncode != 0 and scope.wait_cancelled(STOP_GRACE_S):
            raise KeyboardInterrupt
    return stdout, stderr


def _stop_watched(
    proc: subprocess.Popen,
    tree: procs.ProcessTree,
    err: BaseException,
    reader: _PipeReader | None = None,
) -> None:
    """Stop a watched child on ``err``: after a KeyboardInterrupt it gets
    :data:`~cutpoint.procs.INTERRUPT_GRACE_S` to exit (a second Ctrl+C ends the wait), then all
    of ``tree`` is killed (a wrapper's ffmpeg too) and waited for, at most :data:`KILL_WAIT_S`,
    so that on Windows its part file is free before the caller removes it. ``reader``
    (Windows): its pipes are read during the grace, as ``communicate``'s threads did, so a
    child that writes as it exits is not held up by a full pipe."""
    try:
        if isinstance(err, KeyboardInterrupt):
            if reader is None:
                procs.wait_in_steps(proc, procs.INTERRUPT_GRACE_S)
            else:
                reader.wait(procs.INTERRUPT_GRACE_S)
    finally:
        _kill_tree(proc, tree)


def _kill_tree(proc: subprocess.Popen, tree: procs.ProcessTree) -> None:
    """Kill all of ``tree`` and wait for it, at most :data:`KILL_WAIT_S`."""
    tree.kill()
    deadline = time.monotonic() + KILL_WAIT_S
    procs.wait_in_steps(proc, KILL_WAIT_S)  # steps: a second Ctrl+C is seen on Windows
    while tree.alive() and time.monotonic() < deadline:
        time.sleep(0.05)


def _watch_loop(
    proc: subprocess.Popen,
    scope: ChildScope | None,
    timeout: float | None,
    tool: str,
    watch: Watch,
    tree: procs.ProcessTree,
    reader: _PipeReader | None = None,
) -> tuple[Any, Any]:
    """``proc.communicate()``, read in :data:`POLL_S` steps (the pipes are drained all along)
    while ``tree`` is sampled; kills the tree as ``watch`` says. ``reader`` (Windows,
    :func:`_pipe_reader`) reads instead of ``communicate`` (:func:`_read_for`)."""
    start = last = mark = _now()
    elapsed = 0.0  # the cap's clock: at most JUMP_S of each gap over JUMP_S (a sleep)
    base = tree.sample()
    blind = base is None
    if blind:
        logger.debug(
            "%s: no readings of the watched tree; only the time limit applies", watch.label
        )
    ended = False
    while True:
        got = _read_for(proc, reader, POLL_S)
        if got is not None:
            return got
        now = _now()
        if timeout is not None and now - start >= timeout:
            tree.kill()  # all of it, so the pipes close; bounded all the same
            if reader is None:
                with suppress(subprocess.TimeoutExpired):
                    _communicate_in_steps(proc, KILL_WAIT_S)
            else:
                reader.read(KILL_WAIT_S)
            raise FFmpegError(f"{tool} timed out after {timeout:g}s ({watch.label})")
        gap, last = now - last, now
        if gap > JUMP_S:
            # the machine slept (or this thread did not run): the stall window starts again, no
            # stall on waking. The cap's clock counts JUMP_S of the gap: a sleep adds at most that
            # to a cap of CAP_MIN_S or more, and a loop that is late step after step still reaches
            # its cap instead of leaving the run unjudged
            logger.debug(
                "%s: %.1f s since the last reading; the stall window starts again",
                watch.label,
                gap,
            )
            mark, base = now, tree.sample()
            elapsed += JUMP_S
        else:
            elapsed += gap
            sample = tree.sample()
            if sample is not None and not sample.running:
                # all of it ended (or what holds the pipes was never listed): only the cap
                if not ended:
                    ended = True
                    logger.debug(
                        "%s: the watched tree reads as ended; only the time limit applies",
                        watch.label,
                    )
            elif sample is None:
                if not blind:
                    logger.debug("%s: process activity cannot be read; only the cap", watch.label)
                blind = True
            elif (
                base is None
                or sample.changed
                or sample.cpu_s - base.cpu_s >= CPU_MIN_S
                or sample.io_bytes - base.io_bytes >= IO_MIN_B
            ):
                mark, base = now, sample
            elif watch.stall_s is not None and now - mark >= watch.stall_s:
                _kill_watched(proc, tree, watch, "stall", watch.stall_s, reader)
        if watch.cap_s is not None and elapsed >= watch.cap_s:
            _kill_watched(proc, tree, watch, "cap", watch.cap_s, reader)


def _read_for(
    proc: subprocess.Popen, reader: _PipeReader | None, seconds: float
) -> tuple[Any, Any] | None:
    """``(stdout, stderr)`` of ``proc`` once it has exited and its output has ended, read for
    at most ``seconds`` (None: not by then): by ``reader`` (Windows), else ``communicate``."""
    if reader is not None:
        return reader.read(seconds)
    try:
        return proc.communicate(timeout=seconds)
    except subprocess.TimeoutExpired:
        return None


def _kill_watched(
    proc: subprocess.Popen,
    tree: procs.ProcessTree,
    watch: Watch,
    kind: Literal["stall", "cap"],
    seconds: float,
    reader: _PipeReader | None = None,
) -> None:
    """Kill ``tree``, wait until none of it runs, and raise :class:`FFmpegStalled` (``final``
    when some of it still runs: a retry would write the same part file beside it). The rest of
    the output is read for at most :data:`KILL_WAIT_S` (:func:`_read_for`)."""
    what = (
        f"showed no CPU or disk activity for {seconds:g} s"
        if kind == "stall"
        else f"ran {seconds:,.0f} s, its time limit"
    )
    logger.debug("%s: ffmpeg %s; stopping it", watch.label, what)
    tree.kill()
    deadline = time.monotonic() + KILL_WAIT_S
    ended = False
    with suppress(subprocess.TimeoutExpired):
        proc.wait(KILL_WAIT_S)
        while tree.alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        ended = not tree.alive()
    if not ended:
        _close_pipes(proc)
        raise FFmpegStalled(
            f"{watch.label}: ffmpeg {what} and was still running {KILL_WAIT_S:g} s after it was "
            f"killed (pid {proc.pid}). Close the program that keeps ffmpeg running, or restart "
            "the computer, and run the command again; until then the clip's part file may "
            "still be in use.",
            kind=kind,
            seconds=seconds,
            final=True,
        )
    _read_for(proc, reader, KILL_WAIT_S)  # reads the rest and closes the pipes
    raise FFmpegStalled(f"{watch.label}: ffmpeg {what}; it was stopped", kind=kind, seconds=seconds)


# On Windows the watch loop reads a watched run's output itself, in its own thread (#2208): once
# a communicate(timeout=POLL_S), whose reader threads read the pipes, came back only after 29 s,
# and the loop judged neither a stall nor the time limit meanwhile. A read takes only what a
# pipe holds, so none waits; the pauses between them are time.sleep, which Ctrl+C ends at once.
# A pipe's buffer (about 4 KB on Windows) holds up a chatty child between two looks: after a look
# that took bytes, the next pause is PIPE_MIN_S, and each empty look after it doubles the pause,
# up to PIPE_WAIT_S, which is what an idle child costs
PIPE_MIN_S = 0.001
PIPE_WAIT_S = 0.01


def _pipe_reader(proc: subprocess.Popen) -> _PipeReader | None:
    """The reader of a watched run's output: a :class:`_PipeReader` on Windows; None elsewhere,
    where ``communicate`` reads it (its waits are bounded)."""
    return _PipeReader(proc, _peek_read) if sys.platform == "win32" else None


def _peek_read(pipe: IO[Any]) -> bytes | None:
    """Windows: the bytes ``pipe`` holds now (b"" when none) without waiting; None at its end
    (every process that had it open for writing has closed it)."""
    if sys.platform != "win32":
        raise NotImplementedError("a read of a Windows pipe")
    import _winapi  # noqa: PLC0415 - Windows only
    import msvcrt  # noqa: PLC0415 - Windows only

    handle = msvcrt.get_osfhandle(pipe.fileno())
    try:
        held = cast(int, _winapi.PeekNamedPipe(handle, 0)[0])  # size 0: (available, left)
        return _winapi.ReadFile(handle, held)[0] if held else b""
    except BrokenPipeError:
        return None


class _PipeReader:
    """The text-mode stdout and stderr of a watched ``proc`` (as :func:`run` makes them), read
    without blocking by ``read`` (:func:`_peek_read`; a test gives another): it returns the
    bytes a pipe holds now, b"" when none, None at the pipe's end. The text is decoded at the
    end as the pipes' own reads would: their encoding and errors, ``\\r\\n`` and ``\\r`` as
    ``\\n``. A pipe is closed at its end, or by :meth:`close`."""

    def __init__(self, proc: subprocess.Popen, read: Callable[[IO[Any]], bytes | None]) -> None:
        self._proc = proc
        self._read = read
        self._pipes = [cast(io.TextIOWrapper, proc.stdout), cast(io.TextIOWrapper, proc.stderr)]
        self._got = [bytearray(), bytearray()]
        self._open = [True, True]
        self._pause = PIPE_MIN_S  # the next pause after an empty look (kept from read to read)

    def read(self, seconds: float) -> tuple[str, str] | None:
        """As ``communicate(timeout=seconds)``: ``(stdout, stderr)`` once ``proc`` has exited and
        both pipes are at their end, else None after ``seconds``."""
        if self._drain(seconds, lambda: not any(self._open) and self._proc.poll() is not None):
            return self._text(0), self._text(1)
        return None

    def wait(self, seconds: float) -> None:
        """Wait up to ``seconds`` for ``proc`` to exit, reading its pipes meanwhile (a child
        whose pipe is full cannot write its last lines, so it could not exit)."""
        self._drain(seconds, lambda: self._proc.poll() is not None)

    def _drain(self, seconds: float, done: Callable[[], bool]) -> bool:
        """Read the pipes until ``done()`` (True) or for ``seconds`` (False): at once again after
        a look that took bytes, else after a pause (:data:`PIPE_MIN_S` doubling up to
        :data:`PIPE_WAIT_S`), never past the deadline."""
        deadline = time.monotonic() + seconds
        while True:
            came = self._take()
            if done():
                return True
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            if came:
                self._pause = PIPE_MIN_S
            else:
                time.sleep(min(self._pause, left))
                self._pause = min(self._pause * 2, PIPE_WAIT_S)

    def _take(self) -> bool:
        """One read of each open pipe; whether any bytes came."""
        came = False
        for n, pipe in enumerate(self._pipes):
            if not self._open[n]:
                continue
            data = self._read(pipe)
            if data is None:
                self._open[n] = False
                with suppress(OSError):
                    pipe.close()
            elif data:
                self._got[n] += data
                came = True
        return came

    def _text(self, n: int) -> str:
        pipe = self._pipes[n]
        text = self._got[n].decode(pipe.encoding, pipe.errors or "strict")  # a wrapper's default
        return text.replace("\r\n", "\n").replace("\r", "\n")

    def close(self) -> None:
        """Close the pipes not read to their end (no other thread reads them: none waits)."""
        for n, pipe in enumerate(self._pipes):
            if self._open[n]:
                self._open[n] = False
                with suppress(OSError):
                    pipe.close()


def run(
    args: list[str],
    *,
    cwd: Path | None = None,
    timeout: float | None = None,
    watch: Watch | None = None,
) -> str:
    """Run ffmpeg/ffprobe (first arg is the tool name) and return stderr+stdout.

    ``watch``: kill the child when it stalls or runs past its cap (:class:`Watch`, #2088).

    Raises:
        FFmpegError: If the process exits non-zero or runs longer than ``timeout`` s.
        FFmpegStalled: If ``watch`` killed it.
    """
    cmd = _command(args[0], args[1:])
    logger.debug("exec: %s", subprocess.list2cmdline(cmd))
    scope: ChildScope | None = getattr(_SCOPE, "current", None)
    held: list[subprocess.Popen] = []
    try:
        proc = _spawn(
            cmd,
            scope,
            held=held,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=cwd,
            **(procs.watched_popen() if watch is not None else {}),
        )
        if watch is None:
            stdout, stderr = _communicate(proc, scope, timeout, args[0], held=held)
        else:
            stdout, stderr = _watched(proc, scope, timeout, args[0], watch, held=held)
    except BaseException as err:
        # watched: no tree made yet (Windows: still suspended), killed at once
        grace = procs.INTERRUPT_GRACE_S if watch is None else 0.0
        _stop_held(held, scope, err, grace=grace, watched=watch is not None)
        raise
    out = (stdout or "") + (stderr or "")
    if proc.returncode != 0:
        raise FFmpegError(f"{args[0]} failed (exit {exit_code(proc.returncode)}):\n{_tail(out)}")
    return out


@dataclass(frozen=True)
class ProgressResult:
    """Diagnostics from a :func:`run_progress` call.

    Attributes:
        stderr: Everything ffmpeg wrote to stderr (warnings included).
        out_time: Last output timestamp ffmpeg reported (s), i.e. how far it got.
        dropped: Frames ffmpeg's output frame-rate sync dropped (``drop_frames`` of its
            progress report), for example frames whose timestamps went back.
    """

    stderr: str
    out_time: float
    dropped: int = 0


# ffmpeg exits 0 after these, leaving a silently truncated output. On Windows a
# bad sector typically surfaces as "Permission denied" (EACCES) or "I/O error".
READ_ERROR_RE = re.compile(
    r"Error during demuxing[^\n]*|Input/output error|I/O error|"
    r"Error reading[^\n]*|partial file",
    re.IGNORECASE,
)


def run_progress(
    args: list[str], total: float, label: str, cancel: threading.Event | None = None
) -> ProgressResult:
    """Run an ffmpeg command, logging progress roughly every 10% for long inputs.

    Args:
        args: Command starting with "ffmpeg" (output path last).
        total: Expected media duration in seconds (for percentages).
        label: Short description for log lines.
        cancel: For a run in a background thread: once it is set, ffmpeg is killed and
            :class:`RunCancelled` is raised.

    Returns:
        stderr text and the last reported output time, so callers can detect
        read errors that ffmpeg reports but does not fail on.

    Raises:
        FFmpegError: If the process exits non-zero.
        RunCancelled: When ``cancel`` was set before ffmpeg finished.
    """
    cmd = _command(args[0], ["-progress", "pipe:1", "-nostats", *args[1:]])
    t0, next_pct, out_time, dropped = time.perf_counter(), 10, 0.0, 0

    def read_progress(stream: IO[str]) -> None:
        nonlocal next_pct, out_time, dropped
        try:
            for line in stream:
                if line.startswith("drop_frames="):
                    with suppress(ValueError):
                        dropped = max(dropped, int(line.split("=", 1)[1]))
                    continue
                if not line.startswith("out_time_us="):
                    continue
                try:
                    out_time = max(out_time, int(line.split("=", 1)[1]) / 1e6)
                except ValueError:
                    continue
                pct = out_time / total * 100 if total else 0
                if total >= 600 and pct >= next_pct:
                    elapsed = time.perf_counter() - t0
                    logger.info("  %s: %d%% (%.0fs elapsed)", label, int(pct), elapsed)
                    next_pct = (int(pct) // 10 + 1) * 10
        finally:  # here, not in the caller: closing a pipe another thread reads blocks too
            with suppress(OSError):  # unread progress must not block ffmpeg's exit
                stream.close()

    with tempfile.TemporaryFile() as err:
        held: list[subprocess.Popen] = []
        reading: list[Any] = []
        try:
            proc = _spawn(
                cmd,
                None,
                held=held,
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert proc.stdout is not None
            # The pipe reaches EOF only when every copy of its write end is closed, which a
            # process other than ffmpeg can delay forever (#338); so the exit of ffmpeg ends the
            # run.
            reading.append(proc.stdout)  # before its reader exists: never closed under it
            reader = threading.Thread(
                target=read_progress, args=(proc.stdout,), name="ffmpeg-progress", daemon=True
            )
            reader.start()
            if cancel is None:
                while proc.poll() is None:  # timed steps: on Windows an untimed wait misses Ctrl+C
                    with suppress(subprocess.TimeoutExpired):
                        proc.wait(POLL_S)
            else:
                while proc.poll() is None:
                    if cancel.wait(CANCEL_POLL_S):
                        raise RunCancelled(label)
            reader.join(PROGRESS_DRAIN_S)
        except BaseException as exc:
            # from the start on: killing it ends reader
            _stop_held(held, None, exc, grace=None, reading=reading)
            raise
        if reader.is_alive():
            logger.debug("%s: progress pipe still open after ffmpeg exited; not waiting", label)
        err.seek(0)
        stderr = err.read().decode("utf-8", "replace")
        if proc.returncode != 0:
            code = exit_code(proc.returncode)
            raise FFmpegError(f"ffmpeg failed during {label} (exit {code}):\n{_tail(stderr)}")
    return ProgressResult(stderr=stderr, out_time=out_time, dropped=dropped)


@dataclass(frozen=True)
class MediaInfo:
    """Subset of ffprobe output the toolkit cares about."""

    path: Path
    duration: float
    vduration: float
    width: int
    height: int
    fps: Fraction
    pix_fmt: str
    vcodec: str
    audio_streams: int
    acodec: str | None
    sample_rate: int | None
    channels: int | None
    # End of the longest audio stream (s, from the container start); None without audio or
    # when a stream has no duration (MKV).
    audio_duration: float | None = None
    # End of each audio stream (s, from the container start), in track order: None for a
    # stream without a duration (in an MKV only the ``DURATION`` tag counts, #1637); empty
    # without audio. In an MPEG-TS/PS it may be the container's end (:func:`ends_unsure`).
    audio_ends: tuple[float | None, ...] = ()
    # ffprobe's color tags of the video stream (``color_transfer``, ``color_primaries``,
    # ``color_space``, ``color_range``); None when untagged or "unknown".
    color_transfer: str | None = None
    color_primaries: str | None = None
    color_space: str | None = None
    color_range: str | None = None
    # Where the video stream starts (s, from the container start); 0 unless it starts late.
    vstart: float = 0.0
    # Where the container starts on its own clock (s, ffprobe's format start_time): ``-ss`` and
    # the clips count from here; 1.4 or more in MPEG-TS, usually 0 elsewhere.
    fstart: float = 0.0
    # ffprobe's format_name of the file probed (``mpegts``, ``mov,mp4,m4a,3gp,3g2,mj2``, ...).
    container: str = ""
    # Index of the video stream among the file's streams: the concat demuxer joins by index.
    vindex: int = 0
    # Display rotation of the video stream (degrees counter-clockwise, as ffprobe's display
    # matrix: 0, 90, 180 or 270). ffmpeg turns decoded frames upright, so ``width`` and
    # ``height`` are the displayed size: a phone clip stored 1920x1080 at 90 is 1080x1920.
    rotation: int = 0
    # Whether the display matrix also mirrors the picture (:func:`stream_mirrored`): top to bottom
    # at ``rotation`` 0, left to right at 180, with a quarter turn at 90 and 270.
    mirrored: bool = False
    # Where the earliest audio stream starts (s, from the container start); 0 without audio.
    astart: float = 0.0
    # Where each audio stream starts (s, from the container start), in track order; empty
    # without audio.
    astarts: tuple[float, ...] = ()
    # Time base of the video stream (ffprobe's ``time_base``: 1/90000 in an MPEG-TS/PS, 1/1000 in
    # a Matroska file); None when ffprobe gives none.
    vtime_base: Fraction | None = None
    # Whether the video's frame rate is constant: ffprobe's ``r_frame_rate`` (the rate its
    # timestamps keep) is its ``avg_frame_rate``.
    constant_rate: bool = False

    @property
    def stored_width(self) -> int:
        """Width of the picture as stored in the file, before the rotation."""
        return self.height if self.rotation in (90, 270) else self.width

    @property
    def stored_height(self) -> int:
        """Height of the picture as stored in the file, before the rotation."""
        return self.width if self.rotation in (90, 270) else self.height

    def concat_key(self) -> tuple:
        """Parameters that must match to join the video losslessly with the concat demuxer,
        colour tags included (the copy keeps the first clip's); the audio is decoded and
        encoded again anyway (:func:`~cutpoint.assemble.concat_copy`)."""
        colour = (self.color_space, self.color_primaries, self.color_transfer, self.color_range)
        return (
            self.vcodec,
            self.width,
            self.height,
            self.fps,
            self.pix_fmt,
            self.vindex,
            self.rotation,
            self.mirrored,
            *colour,
        )


_STANDARD_FPS = [
    Fraction(24000, 1001),
    Fraction(24),
    Fraction(25),
    Fraction(30000, 1001),
    Fraction(30),
    Fraction(50),
    Fraction(60000, 1001),
    Fraction(60),
    Fraction(120),
    Fraction(144),
    Fraction(240),
]


def snap_fps(fps: Fraction) -> Fraction:
    """Snap a measured (often VFR-averaged) rate to the nearest standard rate."""
    best = min(_STANDARD_FPS, key=lambda s: abs(float(s) - float(fps)))
    return (
        best if abs(float(best) - float(fps)) / float(best) < 0.01 else fps.limit_denominator(1001)
    )


# probe() results by (caller's path, probed path, its file_stamp); oldest dropped past the cap
_PROBED: dict[tuple[str, str, tuple[int, int, int]], MediaInfo] = state.register_container(
    __name__, "_PROBED", {}
)
_PROBED_MAX = 256
_PROBED_LOCK = threading.Lock()


def probe(path: Path) -> MediaInfo:
    """Probe a media file with ffprobe (a staged copy is probed if present).

    Memoised per caller path, probed file (the staged copy or ``path``) and its size, mtime and
    inode, so a rewritten or newly staged file is probed again (#372). Failures are not cached;
    :func:`cutpoint.reset_state` empties the memo.
    """
    from cutpoint.stage import staged_path  # noqa: PLC0415

    target = staged_path(str(path))
    stamp = file_stamp(Path(target))
    if stamp is None:  # unreadable: let ffprobe report it, uncached
        return _probe(path)
    key = (str(path), target, stamp)
    with _PROBED_LOCK:
        hit = _PROBED.pop(key, None)
        if hit is not None:
            _PROBED[key] = hit  # most recently used last
            return hit
    info = _probe(path)
    with _PROBED_LOCK:
        _PROBED[key] = info
        while len(_PROBED) > _PROBED_MAX:
            del _PROBED[next(iter(_PROBED))]
    return info


def _mkv_stream_end(stream: dict[str, Any], container_s: float, f_start: float) -> float | None:
    """Where a Matroska audio ``stream`` ends (s, from the container start), from its
    ``DURATION`` tag (``HH:MM:SS.fffffffff``; ffprobe gives no stream duration for MKV, #1637).

    ffmpeg (OBS) writes the tag as the stream's end on the file's own clock, so the container
    start ``f_start`` is taken off. None without a usable tag, or when it is past the container's length: a file that was
    not finalised (no tag, or a stale one) is judged by the container, so a cut-off recording
    is still short.
    """
    tag = (stream.get("tags") or {}).get("DURATION")
    if not isinstance(tag, str):
        return None
    try:
        h, m, sec = tag.split(":")
        end = int(h) * 3600 + int(m) * 60 + float(sec)
    except ValueError:
        return None
    end -= f_start
    return end if 0 < end <= container_s + 0.5 else None


def video_end(info: MediaInfo) -> float:
    """Where the video of ``info``'s file ends (s, from the container start) as the file tells
    it, also when the file is cut off before. ffprobe gives no stream duration for MKV: there
    the video's ``DURATION`` tag is read, else the container's end counts."""
    if info.container.split(",")[0] == "matroska":
        for s in ffprobe_json(info.path, show_streams=True).get("streams", []):
            if s.get("index") != info.vindex:
                continue
            if _mkvmerge_tags(s):  # a length, not an end
                length = _mkv_stream_end(s, info.duration, 0.0)
                end = None if length is None else info.vstart + length
            else:
                end = _mkv_stream_end(s, info.duration, info.fstart)
            return info.duration if end is None else end
    return info.vstart + info.vduration


def _mkvmerge_tags(stream: dict[str, Any]) -> bool:
    """Whether ``stream`` has mkvmerge's statistics tags: its ``DURATION`` is then the track's
    length, not its end, which differ for a track that starts late (#1917)."""
    return any(key.startswith("_STATISTICS_") for key in stream.get("tags") or {})


# ffprobe's longer look (:func:`_probe`) into a file whose picture size its default one does not
# find: H.264 in an MPEG-TS at 1 or 2 fps came 0x0 at 90000 fps, sized from 45 s on (#2230)
LONG_PROBE = ("-analyzeduration", "120000000", "-probesize", "50000000")


def _video_stream(data: dict[str, Any]) -> dict[str, Any] | None:
    """The video stream of ffprobe's ``data``: cover art (an attached picture) is not the
    video, but is when it is all there is; None without one."""
    videos = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    video = next((s for s in videos if not s.get("disposition", {}).get("attached_pic")), None)
    return video or next(iter(videos), None)


def _sized(video: dict[str, Any]) -> bool:
    """Whether ffprobe gave the picture size of its ``video`` stream."""
    return bool(_number(video.get("width")) and _number(video.get("height")))


def _probe(path: Path) -> MediaInfo:
    """:func:`probe` without the memo. A video stream the first look gives no picture size is
    probed once more with :data:`LONG_PROBE`; when that sizes it neither, it is an error."""
    data = ffprobe_json(path, show_format=True, show_streams=True)
    video = _video_stream(data)
    if video is not None and not _sized(video):
        data = ffprobe_json(path, show_format=True, show_streams=True, options=LONG_PROBE)
        video = _video_stream(data)
    streams = data.get("streams", [])
    audios = [s for s in streams if s.get("codec_type") == "audio"]
    if video is None:
        raise FFmpegError(f"No video stream in {path}")
    if not _sized(video):
        raise FFmpegError(f"Cannot read {path}: its picture size could not be read")
    rate = video.get("avg_frame_rate") or "0/0"
    if rate == "0/0":
        rate = video.get("r_frame_rate") or "30/1"
    if rate == "0/0" or rate.endswith("/0"):  # no usable rate at all
        logger.warning("%s: the video stream has no frame rate; assuming 30 fps", path)
        rate = "30/1"
    duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0)
    a0 = audios[0] if audios else {}
    # ``-ss`` seeks from the container start, so a stream starting late ends that much later
    f_start = float(data.get("format", {}).get("start_time") or 0)
    a_starts = tuple(float(s.get("start_time") or f_start) - f_start for s in audios)
    a_ends = tuple(
        t0 + float(s["duration"]) if s.get("duration") else None
        for t0, s in zip(a_starts, audios, strict=True)
    )
    known = [e for e in a_ends if e is not None]
    audio_duration = max(known) if audios and len(known) == len(audios) else None
    # an MKV's stream tags end only the read check's audio, not ``audio_duration`` (#1637); a
    # duration ffprobe gives there is the container's, of a track it saw no packet of (#1917),
    # whose start is not known either: mkvmerge's tag then does not tell the end
    container = str(data.get("format", {}).get("format_name") or "")
    mkv = container.split(",")[0] == "matroska"
    a_ends = tuple(
        (None if e is not None and _mkvmerge_tags(s) else _mkv_stream_end(s, duration, f_start))
        if mkv or e is None
        else e
        for e, s in zip(a_ends, audios, strict=True)
    )
    rotation = stream_rotation(video)
    width, height = int(video["width"]), int(video["height"])
    if rotation in (90, 270):  # decoded frames come out turned: the displayed size
        width, height = height, width
    r_rate = _fraction(video.get("r_frame_rate"))
    return MediaInfo(
        path=Path(path),
        duration=duration,
        vduration=float(video.get("duration") or duration),
        width=width,
        height=height,
        fps=snap_fps(Fraction(rate)),
        pix_fmt=video.get("pix_fmt", ""),
        vcodec=video.get("codec_name", ""),
        audio_streams=len(audios),
        acodec=a0.get("codec_name"),
        sample_rate=int(a0["sample_rate"]) if a0.get("sample_rate") else None,
        channels=a0.get("channels"),
        audio_duration=audio_duration,
        audio_ends=a_ends,
        color_transfer=_color_tag(video, "color_transfer"),
        color_primaries=_color_tag(video, "color_primaries"),
        color_space=_color_tag(video, "color_space"),
        color_range=_color_tag(video, "color_range"),
        vstart=float(video.get("start_time") or f_start) - f_start,
        fstart=f_start,
        container=container,
        astart=min(a_starts, default=0.0),
        astarts=a_starts,
        vindex=int(video.get("index") or 0),
        rotation=rotation,
        mirrored=stream_mirrored(video),
        vtime_base=_fraction(video.get("time_base")),
        constant_rate=r_rate is not None and r_rate == _fraction(video.get("avg_frame_rate")),
    )


def _fraction(value: Any) -> Fraction | None:
    """ffprobe's ``value`` (``"1/1000"``) as a positive Fraction, or None (missing, ``0/0``)."""
    try:
        got = Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        return None
    return got if got > 0 else None


def stream_rotation(stream: dict[str, Any]) -> int:
    """Display rotation of an ffprobe video ``stream``: 0, 90, 180 or 270 degrees
    counter-clockwise. Read from the display matrix (``side_data_list``), else from the
    ``rotate`` tag of older ffmpeg (clockwise). An angle more than 1 degree from a right angle
    counts as 0: ffmpeg does not turn such frames by quarter turns."""
    angle: float | None = None
    for side in stream.get("side_data_list") or []:
        if isinstance(side, dict) and side.get("rotation") is not None:
            angle = _number(side["rotation"])
            break
    if angle is None:
        tag = _number((stream.get("tags") or {}).get("rotate"))
        angle = None if tag is None else -tag
    if angle is None:
        return 0
    quarter = round(angle / 90)
    return quarter % 4 * 90 if abs(angle - quarter * 90) <= 1 else 0


def stream_mirrored(stream: dict[str, Any]) -> bool:
    """Whether the display matrix of an ffprobe video ``stream`` mirrors the picture: the
    determinant of its turn is negative. ffprobe's ``rotation`` is only an angle, -180 for a
    left-to-right mirror and 0 for a top-to-bottom one (#1936). Only for the quarter turns of
    :func:`stream_rotation`: ffmpeg does not mirror a frame it turns by another angle."""
    for side in stream.get("side_data_list") or []:
        if isinstance(side, dict) and side.get("rotation") is not None:
            # three lines "00000000:   a   b   u", each number 16.16 fixed point
            rows = [r.split(":")[-1].split() for r in str(side.get("displaymatrix")).split("\n")]
            try:
                (a, b, _), (c, d, _) = [[int(n) for n in row] for row in rows if row][:2]
            except ValueError:
                return False
            angle = _number(side["rotation"]) or 0.0
            return a * d - b * c < 0 and abs(angle - round(angle / 90) * 90) <= 1
    return False


def _number(value: Any) -> float | None:
    """``value`` as a float, or None when it is missing or not a number."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def display_rotation(path: Path | str) -> int:
    """:attr:`MediaInfo.rotation` of ``path`` (memoised :func:`probe`); 0 when it cannot be
    probed."""
    try:
        return probe(Path(path)).rotation
    except (OSError, FFmpegError):
        return 0


def display_turned(path: Path | str) -> bool:
    """Whether ffmpeg turns or mirrors the decoded frames of ``path`` to show them upright
    (memoised :func:`probe`); False when it cannot be probed."""
    try:
        return bool(display_rotation(path)) or probe(Path(path)).mirrored
    except (OSError, FFmpegError):
        return False


def rotation_key(path: Path | str) -> dict[str, int]:
    """``{"rot": N}`` for a cache key of results read from the frames of a rotated ``path``;
    empty for a file without rotation, so its keys stay as they were."""
    rot = display_rotation(path)
    return {"rot": rot} if rot else {}


# showinfo's time base and the integer pts of its first frame: its pts_time has 6 significant
# digits on ffmpeg 6 (54322.7437 s prints as 54322.7) and may take exponent form
_SHOWINFO_TB = re.compile(r"config in time_base:\s*(\d+)/(\d+)")
_SHOWINFO_PTS = re.compile(r"\bn:\s*\d+\s+pts:\s*(-?\d+)\b")


def showinfo_first_time(log: str) -> float | None:
    """The time (s) of the first frame in a ``showinfo`` ``log``: its integer pts times the
    filter's input time base; None when either is missing (no frame, or a NOPTS frame)."""
    tb, pts = _SHOWINFO_TB.search(log), _SHOWINFO_PTS.search(log)
    if tb is None or pts is None or int(tb.group(2)) == 0:
        return None
    return float(int(pts.group(1)) * Fraction(int(tb.group(1)), int(tb.group(2))))


def first_frame_time(path: Path | str, *, keyframes: bool = False, start: float = 0.0) -> float:
    """The file timestamp (s, as :attr:`MediaInfo.fstart` counts) of the first video frame
    ffmpeg decodes from ``path`` on the CPU, keyframes only with ``keyframes``, after an input
    seek to ``start`` (s from the container start) when it is above 0: one frame decoded, of
    the video stream ffmpeg picks without ``-map`` (the largest), as the scene pass does. In an
    MPEG-TS cut in the middle of a GOP that is the first keyframe, not the first packet; after
    a seek in MPEG-TS, the keyframe the seek lands on.

    Raises:
        FFmpegError: If ffmpeg fails, times out or decodes no frame with a time.
    """
    skip = ["-skip_frame", "nokey"] if keyframes else []
    seek = ["-ss", f"{start:.3f}"] if start > 0 else []
    out = run(
        ["ffmpeg", "-hide_banner", "-nostats", "-v", "info", *skip, *seek, "-copyts", "-i",
         str(path),
         "-frames:v", "1", "-an", "-vf", "showinfo", "-f", "null", "-"],
        timeout=FFPROBE_TIMEOUT_S,
    )  # fmt: skip
    t = showinfo_first_time(out)
    if t is None:
        raise FFmpegError(f"no timed video frame decoded from {path}")
    return t


def _color_tag(stream: dict[str, Any], key: str) -> str | None:
    """``stream[key]``, or None when it is missing, empty or "unknown"."""
    value = stream.get(key) or ""
    return None if value in ("", "unknown") else value


# Puts the samples of an audio read on the container's clock: a forward gap in the timestamps
# (a TS with a jump under tsrepair's 10 s) is filled with silence, not dropped, so the WAV and
# the waveform are as long as the video (#1056). The settings of encode.A_FMT, which clip export
# already uses (keep the two in step); the rate is left to the caller's ``-ar``.
AUDIO_CLOCK = "aresample=async=1:min_hard_comp=0.02:first_pts=0"


# AUDIO_CLOCK of each track of a mix read as 16-bit mono PCM (:func:`_map_tracks`, the waveform).
# ffmpeg may make the downmix to mono in these filters, in float, where it is not scaled down as
# the conversion to 16-bit scales it (a stereo track would come out 3 dB louder);
# ``rematrix_maxval=1`` scales it as that conversion does, so each track comes in at the level it
# has when read alone. That is the level of a downmix after the sum when the tracks have the same
# layout; that downmix was in the first track's layout, so with mixed layouts a later track
# differs from it by up to 3 dB (a mono track after a stereo one 3 dB louder, a stereo track
# after a mono one 3 dB quieter) (#1724).
PCM_MIX_CLOCK = f"{AUDIO_CLOCK}:rematrix_maxval=1"
# Follows the clock of the first track of a mix (:func:`clocked_mix`, #1917)
MIX_FIRST_PAD = ",apad=pad_len=1"
# Follows ``amix``: its frames are timed by their sample count, and a mix of one sample in all,
# which is that pad, is dropped (in frames of 1024 only such a mix has a first frame of one)
MIX_END = ",asetnsamples=n=1024:p=0,asetpts=N/SR/TB,aselect='gt(n+samples_n,1)'"


def clocked_mix(tracks: Sequence[int], input_idx: int = 0, clock: str = AUDIO_CLOCK) -> str:
    """Filters summing ``tracks`` (two or more audio track indices) of input ``input_idx``,
    each put on the container's clock (``clock``, :data:`AUDIO_CLOCK`) first: ``amix`` lines its
    inputs up by sample count, so a track that starts later than another keeps its delay only
    when it is padded to the clock before the sum (#1724). No normalisation, so a game and a
    separate mic track both keep their level; the output pad is left open for the next filter.

    The mix lasts as long as its longest track, whatever the order the tracks end in (#1917).
    ``amix`` of ffmpeg before 7.0 throws away what its first input still has queued when that
    input ends, i.e. all its sound after another track of the file ended: the one silent sample
    :data:`MIX_FIRST_PAD` adds is handed out only once the queue is used up, so the input ends
    after it. Once the first track has ended, the frames of ``amix`` have no timestamp in any
    version, and ``afade`` takes them as time 0 (silence): they are timed by their sample count,
    which is the container's clock, as every track is padded from 0 on. A read in which no track
    has sound (a clip after all of them ended) gives no audio at all, not the one silent sample
    (:data:`MIX_END`): a clip with such an audio stream cannot be joined."""
    pads, ins = clocked_tracks(tracks[:1], input_idx, clock + MIX_FIRST_PAD)
    rest, more = clocked_tracks(tracks[1:], input_idx, clock)
    amix = f"amix=inputs={len(tracks)}:normalize=0:duration=longest"
    return f"{pads}{rest}{ins}{more}{amix}{MIX_END}"


def clocked_tracks(
    tracks: Sequence[int], input_idx: int = 0, clock: str = AUDIO_CLOCK
) -> tuple[str, str]:
    """Filters putting each of ``tracks`` of input ``input_idx`` on ``clock`` (:data:`AUDIO_CLOCK`),
    and the pads they leave open, for the filter that joins them (``amix``, ``amerge``)."""
    pads = "".join(f"[{input_idx}:a:{i}]{clock}[ck{input_idx}_{i}];" for i in tracks)
    ins = "".join(f"[ck{input_idx}_{i}]" for i in tracks)
    return pads, ins


def mix_head(tracks: Sequence[int], input_idx: int = 0, place: str = "") -> str:
    """Start of a filter chain reading ``tracks`` (audio track indices) of input ``input_idx``,
    each through the filters ``place`` first (of :func:`clip_window`, ending in a comma).

    One track gives its pad (``[0:a:0]``); several are summed on the container's clock
    (:func:`clocked_mix`), with a trailing comma. Either way the next filter follows directly.
    """
    if len(tracks) > 1:
        return f"{clocked_mix(tracks, input_idx, place + AUDIO_CLOCK)},"
    return "".join(f"[{input_idx}:a:{i}]{place}" for i in tracks)


# Containers whose timestamps may jump (ffprobe's format_name, first name): ffmpeg starts their
# clock at the earliest stream a command reads, not at the file's start, so an audio-only read
# loses a delay of the audio after the video (#1064)
TS_CONTAINERS = ("mpegts", "mpeg")


def ts_clock(info: MediaInfo) -> bool:
    """Whether ``info`` is of an MPEG-TS or MPEG-PS file, whose audio reads also read the video
    (:func:`video_clock_args`)."""
    return info.container.split(",")[0] in TS_CONTAINERS


# Read this much (s) around a clip placed by the file's timestamps, so nothing of it is missing
# where a version of ffmpeg seeks off by the file's start time (about 1.4 s in an MPEG-TS)
PLACE_SLACK_S = 2.0
# The picture is read from this much (s) before it: a seek in an MPEG-TS may land on any packet,
# and nothing can be decoded before the next key frame (x264: every 250 frames at most)
PLACE_LEAD_S = 12.0


class ClipWindow(NamedTuple):
    """How to read a span of a source (:func:`clip_window`)."""

    seek: list[str]  # arguments before its ``-i``
    video: str = ""  # filters the picture goes through first, ending in a comma
    audio: str = ""  # filters each audio track goes through first, ending in a comma


def clip_window(
    info: MediaInfo,
    start: float,
    dur: float,
    tracks: Sequence[int],
    video: bool = True,
    digits: int = 3,
) -> ClipWindow:
    """How to read ``dur`` s from ``start`` of ``info``, of which the audio ``tracks`` are used,
    and the picture if ``video``, seeking to ``digits`` decimals: a plain seek, which drops every
    frame before ``start``, so the clip starts on the first one at or after it, but by the file's
    own timestamps when:

    - the picture is read of a source :func:`key_placed` takes: the read starts at the key frame
      before the clip (:func:`keyframe_window`). In an MPEG-TS/PS a seek lands on any packet,
      and nothing is decoded up to the next key frame, which ``-fps_mode cfr`` then shows from
      the clip's start (#2091). In an MP4, MOV or MKV a plain seek started the clip a frame
      late, that frame shown twice, for half of all starts (#2194). One of these in which no key
      frame is found is read plainly.
    - only the sound is of an MPEG-TS/PS, and a track is left out while no track in use starts
      as early as the file: ffmpeg puts such a seek up to 1.4 s off, by version (#1968).

    ``-copyts`` holds for every input of the command, and ffmpeg does not follow a jump of the
    timestamps with it: a recording whose timestamps jump is read from a copy (tsrepair). Its
    picture is read so too: a plain seek of it started the clip on the first frame at or after
    ``start``, a frame late for half of all starts (#2190). The clip placed by the timestamps
    starts on the frame shown at ``start`` and its frame count follows :func:`_placed`: a length
    that is not a whole number of frames gives one frame more or less at the end than a plain
    seek would, and at the recording's end the last frame is held once (``tpad``)."""
    if video and key_placed(info):
        window = keyframe_window(info, start, dur, digits, sound=bool(tracks))
        if window is not None:
            return window
    if ts_placed(info, tracks, video):
        return placed_window(info, start, dur, video, digits)
    return ClipWindow(["-ss", f"{start:.{digits}f}", "-t", f"{dur:.3f}"])


# Containers (ffprobe's format_name, first name) besides the MPEG-TS/PS whose clips are placed by
# the file's own timestamps (:func:`key_placed`, #2194): MP4, MOV, M4V, 3GP, 3G2 and MJ2 ("mov"),
# MKV and WebM ("matroska"). Measured with H.264, HEVC and VP9, constant and variable rates,
# edit lists and a start time that is not 0. Any other (AVI, FLV, ...) is not measured: plain seek
KEY_PLACED_CONTAINERS = frozenset({"mov", "matroska"})


def key_placed(info: MediaInfo) -> bool:
    """Whether a clip of ``info`` with the picture is read from the key frame before it by the
    file's own timestamps (:func:`keyframe_window`), so that it starts on the frame shown at its
    start: an MPEG-TS/PS or its timeline copy, and :data:`KEY_PLACED_CONTAINERS`. The one place
    that decides it: a kind of file left out here (another container, a condition on ``info``
    such as its :attr:`~MediaInfo.constant_rate`) keeps the plain seek of :func:`clip_window`."""
    if ts_clock(info) or timeline_read(info):
        return True
    return info.container.split(",")[0] in KEY_PLACED_CONTAINERS


def timeline_read(info: MediaInfo) -> bool:
    """Whether ``info``'s recording is read through its timeline copy (:mod:`cutpoint.tsrepair`),
    the stream copy of an MPEG-TS/PS whose timestamps jump."""
    from cutpoint.stage import timeline_copy  # noqa: PLC0415

    return timeline_copy(str(info.path)) is not None


def ts_placed(info: MediaInfo, tracks: Sequence[int], video: bool = True) -> bool:
    """Whether a plain seek of ``info`` puts a read of its audio ``tracks`` (and the picture if
    ``video``) off (#1968): in an MPEG-TS/PS, where ffmpeg starts the clock at the earliest stream
    it reads, one that leaves out a track that starts before every stream in use."""
    if not ts_clock(info) or len(tracks) == info.audio_streams:
        return False
    starts = [*(info.astarts[i] for i in tracks), *([info.vstart] if video else [])]
    return min(starts) >= 5e-6  # half a tick of the 90 kHz clock; the earliest stream has 0


def placed_window(
    info: MediaInfo, start: float, dur: float, video: bool = True, digits: int = 3
) -> ClipWindow:
    """The read of :func:`clip_window` by the file's own timestamps from a fixed lead before it
    (:data:`PLACE_LEAD_S` with the picture), for any input of a command with ``-copyts``; a
    360 render reads its pictures so."""
    first = max(0.0, start - (PLACE_LEAD_S if video else PLACE_SLACK_S))
    return _placed(info, start, dur, first, digits)


def keyframe_window(
    info: MediaInfo, start: float, dur: float, digits: int = 3, sound: bool = True
) -> ClipWindow | None:
    """The read of :func:`clip_window` with the picture of a source :func:`key_placed` takes: as
    :func:`placed_window`, from just before the key frame at or before ``start``
    (:func:`key_seek`, or :func:`indexed_seek`; ``sound``: its audio is used) instead of a fixed
    lead. None when no key frame is found in a file that is not an MPEG-TS/PS or its copy (a
    broken index, a scan that fails): it is read plainly."""
    key, seek = key_frame(info, round(start, digits), 10**-digits)
    if key is None and not (ts_clock(info) or timeline_read(info)):
        logger.debug("%s: no key frame found before %.3f s; read plainly", info.path.name, start)
        return None
    at = indexed_seek(info, round(start, digits), key, sound)
    if at is not None:
        return _placed(info, start, dur, at, digits, key, KEY_SEEK_DIGITS)
    return _placed(info, start, dur, seek, digits, key)


# An MP4, MOV or MKV read from its key frame (:func:`indexed_seek`) seeks to this many decimals:
# 1 us before the key frame, as one shown at 2.0333 s is not at 2.033 s
KEY_SEEK_DIGITS = 6
# A read whose sound is used keeps the slack: its sound is decoded from where it lands too (an
# MP4 or MOV from the sound frame at or before the key frame's decode time, an MKV or WebM from
# its cluster, whose first sound may come a frame later), and a sound frame decodes right only
# after the ones before it. Measured against the read from 2 s before (ffmpeg 6.1 and 9.0,
# #2253): AAC, Vorbis and MP3 wrong or missing up to 10 to 80 ms after the key frame, Opus up to
# 0.25 s; and on a real MP4 the decoded sound of a 4-channel AAC track changed 0.5 s and 7.7 s
# after it (#2256), so no lead after the key frame is safe.


def indexed_seek(
    info: MediaInfo, start: float, key: float | None, sound: bool = True
) -> float | None:
    """Where (s, from the file's start) the read of :func:`keyframe_window` of a clip of ``info``
    from ``start`` seeks when it starts at its key frame at ``key`` (same count), or None when it
    seeks :data:`PLACE_SLACK_S` before it (:func:`key_seek`). An MP4, MOV or MKV is seeked by its
    index, to the key frame at or before the time asked for, so that slack decoded the whole
    group of frames before the clip's (a 2 s clip of a 4K 120 fps HEVC: 4.2 to 5.6 s, 2.4 s
    seeked plainly). This seek is 1 us before the key frame: ffmpeg rounds it to the file's clock,
    on the key frame, and drops what is decoded before it (``-ss`` without ``-noaccurate_seek``),
    the frames before the key frame in the order shown too. Every clip of an MKV or WebM with
    B-frames is read from the key frame before its own, so it is slower. None for a read whose
    ``sound`` is used (the sound of the clip is read from the recording, not from its sound
    files), for an MPEG-TS/PS and its timeline copy, seeked by position, which may land after the
    time asked for, and for a file whose key frame is not found."""
    if sound or key is None or ts_clock(info) or timeline_read(info):
        return None
    # No later seek: ffmpeg moves a Matroska seek 3/23 s earlier when a stream has B-frames, so
    # such a file is read from the key frame before. Seeking that much later was tried and dropped:
    # an MKV always probes as constant rate, and with uneven frames the frame shown at the cut can
    # begin before the seek point and is trimmed away (#2256)
    return key - 1e-6


def _seek_from(seek: float, digits: int = 3) -> list[str]:
    """The ``-ss`` of a read by the file's own timestamps that seeks to ``seek`` (s, from the
    file's start, ``digits`` decimals), none when that is at the file's start: such a seek of an
    MPEG-TS/PS lands by the packets' dts a little before the file's start time, after the first
    key frame's packet where its picture is shown two frames after it is decoded (H.264 with
    B-frames, at 6.6 fps or less), and nothing was decoded up to the next key frame (#2230).
    Without it the read starts at the first packet."""
    return ["-ss", f"{seek:.{digits}f}"] if round(seek, 3) > 0 else []


def _placed(
    info: MediaInfo,
    start: float,
    dur: float,
    seek: float,
    digits: int,
    key: float | None = None,
    seek_digits: int = 3,
) -> ClipWindow:
    """A read of ``dur`` s from ``start`` by the file's own timestamps (``-copyts``) that seeks
    to ``seek`` (:func:`_seek_from`, to ``seek_digits`` decimals). ``seek``, ``start`` and
    ``key`` (the key frame before the clip, :func:`key_frame`) count from the file's start, as
    ``-ss`` does with ``-copyts`` too; the filters count on the file's own clock, from
    ``info.fstart``. A picture on a coarse clock is put back on its frame grid from ``key``
    (:func:`_on_grid`) when its frames there are on one (:func:`grid_anchor`)."""
    length = start - seek + dur + PLACE_SLACK_S
    clock = f"{info.fstart + round(start, digits):.6f}"
    pts = f"PTS-({clock})/TB"
    grid = frame_grid(info)
    # No picture is dropped: ``fps`` takes the last one at 0, the one shown when the clip starts
    # (the first one after it when that is less than half a frame later), and the first one after
    # the clip is held when there is no other. ``tpad`` repeats the last one of the source once,
    # as ``fps`` gives none when all are at 0.
    anchor = None if grid is None or key is None else grid_anchor(info, info.fstart + key, grid)
    if grid is None or anchor is None:
        video = f"setpts='max(0,{pts})',"
    else:
        video = _on_grid(grid, Fraction(clock), anchor)
    return ClipWindow(
        ["-copyts", *_seek_from(seek, seek_digits), "-t", f"{length:.3f}"],
        f"{video}tpad=stop=1:stop_mode=clone,",
        f"asetpts={pts},atrim=0:{dur:.3f},",
    )


# A video clock of this tick (s) or a coarser one cannot hold the frames of most rates: in a
# Matroska file (1 ms) 60 fps frames are 16, 17 and 17 ms apart (#2200)
COARSE_TICK_S = Fraction(1, 1000)
# A frame of such a clock is put on its grid when it is at most this far (s) from it: the
# clock's rounding moves a frame by half a tick; one farther off is not on that grid
GRID_SNAP_S = Fraction(3, 2000)


def frame_grid(info: MediaInfo) -> tuple[int, int] | None:
    """``(ticks per second, frame duration in those ticks)`` of a fine clock on which the frames
    of ``info``'s picture are put back on their grid (:func:`_on_grid`), or None: its clock is
    fine (an MPEG-TS/PS: 90 kHz), its rate is not constant (:attr:`MediaInfo.constant_rate`: no
    grid) or every frame is on a tick already (25 and 50 fps on 1 ms). The rate is
    :attr:`MediaInfo.fps` (snapped: the ``19001/317`` of a 59.94 fps Matroska is 60000/1001), and
    the clock both it and the file's clock count exactly in."""
    tb, fps = info.vtime_base, info.fps
    if tb is None or tb < COARSE_TICK_S or not info.constant_rate or fps <= 0:
        return None
    if (1 / (fps * tb)).denominator == 1:
        return None
    ticks = math.lcm(tb.denominator, fps.numerator)
    return ticks, ticks * fps.denominator // fps.numerator


# How long (s) from the key frame on :func:`grid_anchor` reads the frames' times
GRID_READ_S = 1.0


def grid_anchor(info: MediaInfo, key: float, grid: tuple[int, int]) -> int | None:
    """Where (in the ticks of ``grid``, :func:`frame_grid`, on the file's clock) the frame grid of
    ``info``'s picture runs through near its key frame at ``key`` (s, same clock): each frame's
    time on the coarse clock is its time on the grid rounded, so the frames of the
    :data:`GRID_READ_S` from ``key`` on that are on one grid (within :data:`GRID_SNAP_S`) tell
    where it lies to a fraction of a tick, closer than the key frame's own time (off by up to
    half a tick: a start that near the half point of a frame was put on the wrong one). The key
    frame's time when the frames are not read (DEBUG), tell nothing, or contradict each other
    (a join, a stray frame). None when they split into more than :data:`GRID_RUNS_MAX` runs on
    one grid each (:func:`_grid_runs`): they are on none (an MKV probes as constant rate
    however uneven its frames are), and a grid would move the clip's start by up to half a frame.
    Memoised as :func:`key_frame`."""
    from cutpoint.stage import staged_path  # noqa: PLC0415

    ticks, step = grid
    target = Path(staged_path(str(info.path)))
    stamp = file_stamp(target)
    tb = info.vtime_base
    if stamp is None or tb is None:
        return round(key * ticks)
    return _grid_anchor(target, stamp, key, ticks, step, tb)


@state.register_cache
@lru_cache(maxsize=256)
def _grid_anchor(
    path: Path, _stamp: tuple[int, int, int], key: float, ticks: int, step: int, tb: Fraction
) -> int | None:
    """:func:`grid_anchor`, memoised per file and its :func:`file_stamp`."""
    at = round(key * ticks)
    try:
        data = ffprobe_json(
            path,
            entries="packet=pts_time",
            streams="V:0",
            options=("-read_intervals", f"{key:.3f}%+{GRID_READ_S:g}"),
            timeout=KEY_SCAN_TIMEOUT_S,
        )
    except (FFmpegError, OSError) as err:
        logger.debug("%s: frame times not read; grid from the key frame: %s", path.name, err)
        return at
    half, near = tb * ticks / 2, GRID_SNAP_S * ticks
    times = sorted(
        t for p in data.get("packets") or [] if (t := _number(p.get("pts_time"))) is not None
    )
    every = []  # each frame's time off the grid through the key frame (ticks), in time order
    for t in times:
        off = round(t * ticks) - at
        every.append(off - round(Fraction(off, step)) * step)
    if _grid_runs(every, half, step) > GRID_RUNS_MAX:
        # Frames that break off one grid again and again (jittered by a few ms: 42 to 57 runs in
        # 60 frames) are on none: a grid moved the clip's start by up to half a frame
        return None
    offsets = [off for off in every if abs(off) <= near]
    # Frames on one grid are each within half a tick of it, so these intervals always meet;
    # frames of a second grid (after a join) farther than GRID_SNAP_S are left out. When they
    # do not (a join to a nearer grid, a stray frame) the grid runs through the key frame
    lo, hi = max(offsets, default=0) - half, min(offsets, default=0) + half
    return at + round((lo + hi) / 2) if lo <= hi else at


# Most runs of frames on one grid each (:func:`_grid_runs`) in the frames :func:`grid_anchor`
# reads of a file put on a grid. Measured: frames on one grid 1; a join or one stray frame about
# 3; a constant rate rounded onto a coarser clock up to 4 (a phone recording's 1/600 clock copied
# into Matroska); two stray frames a second 5 and jitter from 0.3 ms 6 and more, where clips on
# the grid started a frame off. The limit sits between 4 and 5: raise it only after measuring
# first frames
GRID_RUNS_MAX = 4


def _grid_runs(offsets: list[int], half: Fraction, step: int) -> int:
    """How many runs, in time order, the frames off a grid of ``step`` by ``offsets`` (ticks)
    split into, each run's frames on one grid (their ``half``-tick intervals meet, a frame
    counted on the side of the run's grid it is nearer: a grid half a frame off gives one run),
    each frame in the run before it when it can be."""
    runs, lo, hi = 0, Fraction(1), Fraction(0)
    for off in offsets:
        if runs:
            off -= round((off - (lo + hi) / 2) / step) * step
        lo, hi = max(lo, off - half), min(hi, off + half)
        if lo > hi:
            runs, lo, hi = runs + 1, off - half, off + half
    return runs


def _on_grid(grid: tuple[int, int], clock: Fraction, anchor: int) -> str:
    """Filters (ending in a comma) that put each frame of a picture on a coarse clock on its
    frame grid (``grid``: :func:`frame_grid`) and the clip's start at 0, for :func:`_placed`'s
    read from ``clock`` (s, on the file's clock), the grid running through the tick ``anchor``
    (:func:`grid_anchor`).

    On a millisecond clock a frame lands on the half point of an ``fps`` slot for about one start
    in 25: it was rounded into the next slot, the one after it replaced it there and the emptied
    slot repeated the frame before, every third frame of the whole clip at 60 fps (#2200). Here
    each frame within :data:`GRID_SNAP_S` of the grid is put on it, in integer ticks of a fine
    clock (no drift, 59.94 fps exact), and the start on the frame shown at it: the clip's frames
    then sit on ``fps``'s slots. A frame farther off (after a join, of an uneven rate) keeps its
    time, counted from that start too. The frame shown at the start is, as without the grid, the
    last one less than half a frame after it."""
    ticks, step = grid
    first = math.ceil((clock * ticks - anchor) / step + Fraction(1, 2)) - 1
    near = f"round((PTS-{anchor})/{step})*{step}"
    limit = float(GRID_SNAP_S * ticks)
    snapped = f"if(lte(abs(PTS-{anchor}-{near}),{limit:g}),{near},PTS-{anchor})"
    return f"settb=1/{ticks},setpts='max(0,{snapped}-{first * step})',"


# Limit (s) of each ffprobe read of :func:`key_seek`
KEY_SCAN_TIMEOUT_S = 10.0
# How far (s) before a clip :func:`key_seek` looks for a key frame when none is found within
# PLACE_LEAD_S
KEY_SCAN_WIDE_S = 60.0
# How far (s) before a clip :func:`key_seek` looks at most (#2230): x264's 250 frames between key
# frames down to under 1 fps. When none is found, a clip within it of the file's start is read from
# the file's start (at most this much decoded); a later one from KEY_SCAN_WIDE_S before the clip
KEY_SCAN_MAX_S = 300.0
# A frame is shown at most this long (s) after it is decoded (its pts after its dts)
KEY_REORDER_S = 0.5


def last_key(packets: Sequence[dict[str, Any]], until: float) -> float | None:
    """The time of the last key-frame packet of ffprobe's ``packets`` (``pts_time``,
    ``dts_time``) shown at or before ``until`` (same clock), or None. A packet without a
    ``pts_time`` (most of an MPEG-PS) has its ``dts_time``, and counts when it is
    :data:`KEY_REORDER_S` before ``until``, as it is shown up to that much later."""
    keys = []
    for p in packets:
        if "K" not in p.get("flags", ""):
            continue
        pts, dts = _number(p.get("pts_time")), _number(p.get("dts_time"))
        if pts is not None and pts <= until:
            keys.append(pts)
        elif pts is None and dts is not None and dts + KEY_REORDER_S <= until:
            keys.append(dts)
    return max(keys, default=None)


def key_seek(info: MediaInfo, start: float, slack: float = 1e-3) -> float:
    """Where (s, from the file's start, as ``-ss`` counts) a read of an MPEG-TS/PS seeks so that
    the frame at ``start`` (same count) is decoded: :data:`PLACE_SLACK_S` before the last key
    frame at or before it (``slack``: the rounding of ``start``), as the seek lands on a packet
    before the time asked for, or that far off by version. Looked for in the
    :data:`PLACE_LEAD_S` before ``start``, then in the :data:`KEY_SCAN_WIDE_S`, then in twice
    as much before that each time, up to :data:`KEY_SCAN_MAX_S` (key frames minutes apart,
    #2230); when none is found there, the read starts :data:`KEY_SCAN_WIDE_S` before ``start``,
    or at the file's start when that is within it (DEBUG). When a read fails (DEBUG), it starts
    :data:`PLACE_LEAD_S` before ``start``, or at the file's start. Read in the file ffmpeg reads
    (a staged copy, which
    :func:`cutpoint.stage.unrepaired` changes), as :func:`probe` does."""
    return key_frame(info, start, slack)[1]


def key_frame(info: MediaInfo, start: float, slack: float = 1e-3) -> tuple[float | None, float]:
    """The time (s, from the file's start) of the key frame :func:`key_seek` found, None when
    it found none, and that seek."""
    from cutpoint.stage import staged_path  # noqa: PLC0415

    target = Path(staged_path(str(info.path)))
    stamp = file_stamp(target)
    if stamp is None:  # unreadable here: let ffmpeg report it
        return None, max(0.0, start - PLACE_LEAD_S)
    return _key_frame(target, stamp, info.fstart, start, slack)


@state.register_cache
@lru_cache(maxsize=256)
def _key_frame(
    path: Path,
    _stamp: tuple[int, int, int],
    fstart: float,
    start: float,
    slack: float,
) -> tuple[float | None, float]:
    """:func:`key_frame`, memoised per file and its :func:`file_stamp`: a clip's export reads
    its window several times."""
    clock_at = fstart + start  # on the file's clock, as ffprobe's -read_intervals and pts_time
    lead, until = PLACE_LEAD_S, clock_at + 0.5
    while True:
        try:
            data = ffprobe_json(
                path,
                entries="packet=pts_time,dts_time,flags",
                streams="V:0",
                options=("-read_intervals", f"{clock_at - lead:.3f}%{until:.3f}"),
                timeout=KEY_SCAN_TIMEOUT_S,
            )
        except (FFmpegError, OSError) as err:
            logger.debug(
                "%s: key frames not read; reading %.0f s before %.3f s: %s",
                path.name,
                PLACE_LEAD_S,
                start,
                err,
            )
            return None, max(0.0, start - PLACE_LEAD_S)
        key = last_key(data.get("packets") or [], clock_at + slack)
        if key is not None:
            return key - fstart, max(0.0, key - fstart - PLACE_SLACK_S)
        if start <= lead:  # read from the file's start
            break
        if lead >= KEY_SCAN_MAX_S:
            logger.debug("%s: no key frame %.0f s before %.3f s", path.name, lead, start)
            return None, start - KEY_SCAN_WIDE_S
        if lead >= KEY_SCAN_WIDE_S:  # further back, twice as far each time, only what is new
            lead, until = min(2 * lead, KEY_SCAN_MAX_S), clock_at - lead + PLACE_SLACK_S
        else:
            lead = KEY_SCAN_WIDE_S
    logger.debug("%s: no key frame before %.3f s; reading from the file's start", path.name, start)
    return None, 0.0


# Codecs whose key frames, decoded alone (``-skip_frame nokey``), come out of an MPEG-TS/PS under
# their own timestamps (measured). MPEG-2 gives each one under the next one's, so the picture
# picked by time was a key frame interval early (#2091)
NOKEY_CODECS = ("h264", "hevc")


def picture_seek(path: Path | str, start: float, keyframe: bool = False) -> tuple[list[str], str]:
    """The input options that seek a picture read of ``path`` to ``start`` (s, from the file's
    start, 3 decimals), and the filters its frames go through first (ending in a comma, or "").

    A plain ``-ss``, but in an MPEG-TS/PS (:func:`ts_clock`) such a seek lands on a packet
    before ``start``, nothing is decoded up to the next key frame, and the frame read was up to
    a key frame interval late, or none came (#2091). There the read starts just before the key
    frame at or before ``start`` (:func:`key_frame`), by the file's own timestamps
    (``-copyts``: ``-ss`` still counts from the file's start, the filters on its clock):

    - by default the first frame is the one nearest to ``start`` (the first that is less than
      half a frame before it; a clip's first frame, :func:`_placed`), put at 0 as a plain seek
      puts its first one: frame ``k`` of an ``fps`` filter after it is the one at
      ``start + k / fps``.
    - with ``keyframe``, key frames only (``-skip_frame nokey -noaccurate_seek``, in the
      options) from that key frame on, which is never after ``start``; from the read's start
      when no key frame was found. Only for :data:`NOKEY_CODECS`: the others are read as by
      default, from the frame nearest to ``start``.

    An MPEG-TS/PS read at or near the file's start is not seeked (:func:`_seek_from`). Any
    other container is seeked plainly (with ``keyframe``, the key frame at or before
    ``start``), as is a source ffprobe cannot read, so ffmpeg reports it."""
    nokey = ["-skip_frame", "nokey", "-noaccurate_seek"] if keyframe else []
    plain = [*nokey, "-ss", f"{start:.3f}"]
    info = _ts_source(path)
    if info is None:
        return plain, ""
    if round(start, 3) <= 0:  # from the first packet, unseeked (:func:`_seek_from`)
        return nokey, ""
    at = round(start, 3)
    key, seek = key_frame(info, at)
    half = 0.5 / float(info.fps)
    head = ["-copyts", *_seek_from(seek)]
    if keyframe and info.vcodec in NOKEY_CODECS:
        return [*nokey, *head], "" if key is None else f"trim=start={info.fstart + key - half:.6f},"
    clock = info.fstart + at
    return head, f"trim=start={clock - half:.6f},setpts='max(0,PTS-({clock:.6f})/TB)',"


def _ts_source(path: Path | str) -> MediaInfo | None:
    """The probe of ``path`` when it is an MPEG-TS/PS (:func:`ts_clock`), else None (also when
    it cannot be read or probed)."""
    from cutpoint.stage import staged_path  # noqa: PLC0415

    if file_stamp(Path(staged_path(str(path)))) is None:
        return None
    try:
        info = probe(Path(path))
    except FFmpegError:
        return None
    return info if ts_clock(info) else None


def picture_lead(path: Path | str, keyframes: bool = False) -> float:
    """Where (s, on the file's clock: from :attr:`MediaInfo.fstart`) the first frame of a
    picture read of ``path`` from its start lies (key frames only with ``keyframes``), when
    :func:`decode_raw` puts it there itself: in an MPEG-TS/PS (:func:`ts_clock`) ffmpeg counts
    such a read (``-an``) from the video instead (6.1 and 9.0 put its first frame at 0), so
    each stamp was early by this much (#1725). Measured by a one-frame decode
    (:func:`first_frame_time`), memoised per file ffmpeg reads (a staged copy, as
    :func:`probe`) and its :func:`file_stamp`. 0.0 for any other container, a source whose
    video starts with the file, and one ffprobe or the decode fails on (its reads count as
    ffmpeg does)."""
    from cutpoint.stage import staged_path  # noqa: PLC0415

    info = _ts_source(path)
    if info is None:
        return 0.0
    target = Path(staged_path(str(path)))
    stamp = file_stamp(target)
    return 0.0 if stamp is None else _picture_lead(target, stamp, info.fstart, keyframes)


@state.register_cache
@lru_cache(maxsize=256)
def _picture_lead(
    path: Path, _stamp: tuple[int, int, int], fstart: float, keyframes: bool
) -> float:
    """:func:`picture_lead`, memoised per file and its :func:`file_stamp`; under half a tick
    of the 90 kHz clock is 0."""
    try:
        lead = first_frame_time(path, keyframes=keyframes) - fstart
    except FFmpegError as err:
        logger.debug("%s: no first frame time (%s); its reads count as ffmpeg does", path, err)
        return 0.0
    return lead if lead >= 5e-6 else 0.0


def key_read(
    path: Path | str, start: float, timed: bool = False
) -> tuple[list[str], list[str], str]:
    """How a key-frame-only read of ``path`` seeks to ``start`` (s, from the file's start, 3
    decimals): its decoder options (``-skip_frame nokey``, or none), its other input options
    (the seek), and the filters its frames go through first (ending in a comma, or ""): the
    key frames from ``start`` on, each at its time less ``start``, as a plain seek gives them
    in a container that seeks exactly.

    In an MPEG-TS/PS (:func:`ts_clock`) a plain seek put them up to the file's start time late
    (1.4 s in an MPEG-TS) when the read leaves out the stream the file starts with (the
    sound; #1725): there the read seeks :data:`PLACE_SLACK_S` earlier by the file's own
    timestamps (``-copyts``; any key frame can be decoded where that seek lands) and drops
    what comes before ``start``. With ``timed`` (their times are used), a codec not in
    :data:`NOKEY_CODECS` decodes every frame and keeps its key frames (``select``): decoded
    alone they come under another one's time. An MPEG-TS/PS read at or near the file's start
    is not seeked (:func:`_seek_from`). Any other container, and a source ffprobe cannot read,
    is seeked plainly."""
    nokey = ["-skip_frame", "nokey"]
    info = _ts_source(path)
    if info is None:
        return nokey, ["-ss", f"{start:.3f}"], ""
    if round(start, 3) <= 0:  # from the first packet, unseeked (:func:`_seek_from`)
        return nokey, [], ""
    clock = info.fstart + round(start, 3)
    half = 0.5 / float(info.fps)
    head = f"trim=start={clock - half:.6f},setpts='max(0,PTS-({clock:.6f})/TB)',"
    if timed and info.vcodec not in NOKEY_CODECS:
        nokey, head = [], f"select='eq(pict_type\\,I)',{head}"
    seek = ["-noaccurate_seek", "-copyts", *_seek_from(start - PLACE_SLACK_S)]
    return nokey, seek, head


# Containers (ffprobe's format_name, first name) without an index of where each track starts:
# a track whose first packet comes after the part of the file ffprobe reads (about 5.5 s late in
# an MKV, sooner at a high bitrate) is reported to start with the file (#1878)
UNSURE_START_CONTAINERS = ("matroska", "mpegts", "mpeg")
# A track reported to start less than this (s) after the earliest one may really start later
SAME_START_S = 0.1
# Limit (s) of :func:`track_starts` for all tracks of a file together: ffprobe reads the whole
# file for a track without any packet
TRACK_STARTS_TIMEOUT_S = 5.0


def track_starts(
    info: MediaInfo, tracks: Sequence[int] | None = None
) -> tuple[tuple[float, ...], bool]:
    """:attr:`MediaInfo.astarts` of ``info`` with the true starts of its audio ``tracks`` (None:
    all), and whether every read worked: in an MKV or MPEG-TS/PS, the first packet of each one
    reported to start with the earliest is read (#1878), about 0.1 s per track. Nothing is read
    for another container or fewer than two ``tracks``.

    A track without packets, or not read because of an error or
    :data:`TRACK_STARTS_TIMEOUT_S` (logged), counts as starting with the earliest track, so it
    never looks late; when none could be read, the reported starts are returned."""
    starts = info.astarts
    picked = [i for i in (range(len(starts)) if tracks is None else tracks) if i < len(starts)]
    if len(picked) < 2 or info.container.split(",")[0] not in UNSURE_START_CONTAINERS:
        return starts, True
    first = min(starts[i] for i in picked)
    unsure = [i for i in picked if starts[i] - first < SAME_START_S]
    read: dict[int, float] = {}
    complete = True
    deadline = time.monotonic() + TRACK_STARTS_TIMEOUT_S
    for i in unsure:
        try:
            data = ffprobe_json(
                info.path,
                entries="packet=pts_time",
                streams=f"a:{i}",
                options=("-read_intervals", "%+#1"),
                timeout=max(0.0, deadline - time.monotonic()),
            )
        except (FFmpegError, OSError) as err:
            logger.warning(
                "%s: could not read where audio track %d starts; using the reported start: %s",
                info.path.name,
                i + 1,
                err,
            )
            complete = False
            break  # the next one would fail too, or has no time left
        pts = _number(next(iter(data.get("packets") or []), {}).get("pts_time"))
        if pts is not None:
            read[i] = pts - info.fstart
    if not read:
        return starts, complete
    known = {i: starts[i] for i in picked if i not in unsure} | read
    early = min(known.values())
    true = tuple(known.get(i, early) if i in picked else s for i, s in enumerate(starts))
    return true, complete


# Tracks that end less than this (s) apart end together: the ends ffprobe estimates for an
# MPEG-TS are up to 0.3 s early
SAME_END_S = 0.5


def ends_unsure(info: MediaInfo, tracks: Sequence[int] | None = None) -> bool:
    """Whether :func:`mix_cut` needs the true starts of ``tracks`` (None: all): in an MPEG-TS/PS,
    ffprobe reports a track it saw no packet of as long as the container. The first track's end
    does not matter: the container's is its worst case."""
    spans = list(zip(info.astarts, info.audio_ends, strict=False))
    picked = [i for i in (range(len(spans)) if tracks is None else tracks) if i < len(spans)]
    return ts_clock(info) and any(
        start < SAME_START_S and end is not None and abs(end - info.duration) < 0.01
        for start, end in (spans[i] for i in picked[1:])
    )


def mix_cut(
    info: MediaInfo,
    tracks: Sequence[int] | None = None,
    offset: float = 0.0,
    starts: Sequence[float] | None = None,
) -> float:
    """How much sound (s) a mix of the audio ``tracks`` of ``info`` (None: all) read from
    ``offset`` may lack when it was made before #1917: what the first track has after the
    earliest end of another one; 0 below :data:`SAME_END_S` and for fewer than two tracks. A
    track whose end ffprobe does not tell (an MKV that was not finalised or that mkvmerge wrote,
    an MPEG-PS) may have ended anywhere, so it counts as the worst case. ``starts``: the true starts
    (:func:`track_starts`). An MPEG-TS/PS track that starts later than reported has a made-up
    end (:func:`ends_unsure`): it may have ended as soon as it started."""
    ends = info.audio_ends
    picked = [i for i in (range(len(ends)) if tracks is None else tracks) if i < len(ends)]
    if len(picked) < 2:
        return 0.0
    first = ends[picked[0]]
    last = info.duration if first is None else first
    if first is not None and info.container.split(",")[0] == "matroska":
        # mkvmerge's tag is the track's length, so a late track ends that much later
        last = min(info.duration, first + max(0.0, info.astarts[picked[0]]))
    others = [ends[i] for i in picked[1:]]
    if starts is not None and ts_clock(info):
        late = [starts[i] - info.astarts[i] >= SAME_START_S for i in picked[1:]]
        others = [
            starts[i] if moved else e for i, e, moved in zip(picked[1:], others, late, strict=True)
        ]
    cut = last - max(offset, min(offset if e is None else e for e in others))
    return cut if cut >= SAME_END_S else 0.0


def video_clock_args(duration: float | None = None) -> list[str]:
    """A second ffmpeg output that reads the video stream of input 0 and discards it (a stream
    copy to ``null``), so an audio read of an MPEG-TS/PS starts on the file's clock, where the
    video starts, and keeps the delay of audio that starts later (#1064). ``duration``: the
    output ``-t`` of the audio read, so this output stops there too."""
    dur = ["-t", f"{duration:.3f}"] if duration is not None else []
    return ["-map", "0:V:0?", "-c:v", "copy", *dur, "-f", "null", "-"]


def _map_tracks(tracks: Sequence[int]) -> list[str]:
    """ffmpeg arguments reading ``tracks`` (audio track indices) of input 0 as one stream on
    the container's clock (:data:`AUDIO_CLOCK`) for 16-bit PCM: one is mapped directly, several
    are each put on the clock and summed (:func:`clocked_mix`, :data:`PCM_MIX_CLOCK`), so a
    track that starts later keeps its delay (#1724)."""
    if len(tracks) < 2:  # none: ffmpeg reports the missing stream, as before
        return ["-map", f"0:a:{tracks[0] if tracks else 0}", "-af", AUDIO_CLOCK]
    return ["-filter_complex", f"{clocked_mix(tracks, clock=PCM_MIX_CLOCK)}[a]", "-map", "[a]"]


def source_tracks(src: Path, info: MediaInfo) -> tuple[int, ...] | None:
    """Audio tracks of ``src`` the analysis audio mixes: every track but copies of another
    across the whole source (:func:`cutpoint.audio_tracks.analysis_tracks`); None when they
    could not be compared."""
    from cutpoint.audio_tracks import analysis_tracks  # noqa: PLC0415 - it imports this module

    return analysis_tracks(src, info.audio_streams, info.audio_duration or info.duration)


def _tracks_or_every(src: Path, info: MediaInfo) -> tuple[int, ...]:
    """:func:`source_tracks`, or every track when they could not be compared (as before)."""
    found = source_tracks(src, info)
    return tuple(range(info.audio_streams)) if found is None else found


def extract_audio(
    src: Path,
    dst: Path,
    info: MediaInfo,
    start: float = 0.0,
    tracks: Sequence[int] | None = None,
) -> ProgressResult:
    """Extract the audio tracks of ``src`` mixed down to 16 kHz mono WAV.

    Tracks that copy another one (OBS writes the same mix to several) are left out: summed,
    N copies would come out 20*log10(N) dB too loud and clip.

    Args:
        src: Source video.
        dst: Output WAV path.
        info: Probe result for ``src``.
        start: Seek here first (input seek, so the WAV starts at ``start``).
        tracks: Audio tracks to mix; default :func:`source_tracks` (every track when they
            could not be compared).

    Returns:
        ffmpeg's diagnostics; check them (and the WAV length) for read errors.
    """
    if info.audio_streams == 0:
        raise FFmpegError(f"No audio stream in {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    sweep_tmp(dst)
    tmp = unique_tmp(dst)
    seek = ["-ss", f"{start:.3f}"] if start > 0 else []
    args = ["ffmpeg", "-y", "-v", "error", *seek, "-i", str(src), "-vn"]
    args += _map_tracks(_tracks_or_every(src, info) if tracks is None else tracks)
    args += ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(tmp)]
    if ts_clock(info):
        args += video_clock_args()
    try:
        res = run_progress(args, info.duration - start, f"audio extract {src.name}")
        tmp.replace(dst)
    except BaseException:
        with suppress(OSError):  # still locked (Windows, right after Ctrl+C): keep the real error
            tmp.unlink(missing_ok=True)
        raise
    return res


def extract_tracks(
    src: Path,
    dsts: dict[int, Path],
    info: MediaInfo,
    start: float = 0.0,
    duration: float | None = None,
) -> ProgressResult:
    """Extract audio tracks of ``src`` each to its own 16 kHz mono WAV, in one read (#1709).

    Each track is read as :func:`extract_audio` reads a single one (on the container's clock,
    :data:`AUDIO_CLOCK`, and with the video's clock for an MPEG-TS/PS), so its WAV lines up
    with the analysis WAV. When that WAV was made from the sound files (a read from 0, #1978),
    so are these (:func:`cutpoint.sound.write_mix` of each track).

    Args:
        src: Source video.
        dsts: Output WAV path per audio track index.
        info: Probe result for ``src``.
        start: Seek here first (input seek, so each WAV starts at ``start``).
        duration: Read at most this long (s); None: to the end.
    """
    from cutpoint import sound  # noqa: PLC0415 - it imports this module

    clocked = sound.usable(src, info) if start == 0 else None
    if clocked is not None and sound.mix_made(clocked):
        try:
            got = 0.0
            for i, dst in dsts.items():
                got = max(got, sound.write_mix(clocked, [i], dst, duration=duration))
            return ProgressResult("", got)
        except OSError as err:  # the files went meanwhile (a cache cap, another run): ffmpeg
            logger.debug("sound files of %s not read (%s); reading with ffmpeg", src.name, err)
    seek = ["-ss", f"{start:.3f}"] if start > 0 else []
    dur = ["-t", f"{duration:.3f}"] if duration is not None else []
    args = ["ffmpeg", "-y", "-v", "error", *seek, "-i", str(src)]
    for i, dst in dsts.items():
        args += ["-map", f"0:a:{i}", "-af", AUDIO_CLOCK, *dur]
        args += ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)]
    if ts_clock(info):
        args += video_clock_args(duration)
    total = duration if duration is not None else info.duration - start
    return run_progress(args, total, f"audio track extract {src.name}")


def unique_tmp(dst: Path) -> Path:
    """A temp file name beside ``dst`` that no other run uses (the per-source cache is shared
    by every project of that source, maybe from several computers):
    ``<stem>.<pid>.<host>.<random>.tmp<suffix>``, with the process id and an 8-digit hex tag
    of this computer's name."""
    name = f"{dst.stem}.{os.getpid()}.{_host_tag()}.{uuid.uuid4().hex[:8]}.tmp{dst.suffix}"
    return dst.with_name(name)


def _host_tag() -> str:
    """8 hex digits that tell this computer from another one sharing the cache folder."""
    return host_tag()


def _tmp_fields(dst: Path, tmp: Path) -> tuple[int | None, str | None]:
    """``(pid, host tag)`` in the name of ``tmp``, a :func:`unique_tmp` of ``dst`` (None for
    a field it lacks)."""
    fields = tmp.name[len(dst.stem) + 1 :].split(".")
    pid = int(fields[0]) if fields[0].isdigit() else None
    return pid, (fields[1] if len(fields) > 4 else None)


def _tmp_pid(dst: Path, tmp: Path) -> int | None:
    """The process id in the name of ``tmp``, a :func:`unique_tmp` of ``dst`` (None if none)."""
    return _tmp_fields(dst, tmp)[0]


def tmp_files(dst: Path, own: bool = False) -> list[Path]:
    """The temp files :func:`unique_tmp` made for ``dst`` that exist now; ``own``: only those
    of this process."""
    found = dst.parent.glob(f"{glob.escape(dst.stem)}.*.tmp{glob.escape(dst.suffix)}")
    return [p for p in found if not own or _tmp_pid(dst, p) == os.getpid()]


def sweep_tmp(dst: Path) -> None:
    """Remove the :func:`unique_tmp` files of ``dst`` that runs which are gone left behind (a
    hard-killed run cannot clean up its own); those of a live process stay, and so do those
    of another computer (its processes cannot be told), as for a lock
    (:func:`cutpoint.folders._lock_stale`). Also the fixed ``<stem>.tmp<suffix>`` of older
    versions."""
    with suppress(OSError):
        dst.with_name(f"{dst.stem}.tmp{dst.suffix}").unlink(missing_ok=True)
    for tmp in tmp_files(dst):
        pid, host = _tmp_fields(dst, tmp)
        try:
            if pid is None or host != _host_tag() or procs.pid_alive(pid, tmp.stat().st_mtime):
                continue
            tmp.unlink()
        except OSError as err:
            logger.debug("could not remove %s: %s", tmp, err)


def wav_duration(path: Path) -> float:
    """Length of a PCM WAV file in seconds (header only, no decode)."""
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


# What read_window_ok decodes per probe (s): a failed probe at t had a read error between t and
# about t + this (find_resume_point's ``unreadable_until``)
READ_PROBE_S = 3.0
# Share of the probe window that must decode to audio for the spot to count as readable: a
# cut-off file can end silently (exit 0, no message) with nothing decoded (#1634)
READ_PROBE_MIN_FRAC = 0.5
READ_PROBE_RATE = 8000  # Hz of the probe's decoded mono audio
READ_PROBE_TIMEOUT_S = 120.0  # a probe decodes seconds: a stalled read fails instead of hanging


def read_window_ok(src: Path, t: float, dur: float = READ_PROBE_S) -> bool:
    """Decode ``dur`` s of audio at ``t``; False on a read error or too little decoded audio.

    Readable: exit 0, no read-error message and at least :data:`READ_PROBE_MIN_FRAC` of the
    window decoded (a file cut off mid-way reads to its end without a message).

    Used to find where a damaged file becomes readable again. It reads only a
    few MB, so probing a bad region a handful of times stays gentle on the disk.
    """
    args = [
        "-hide_banner",
        "-nostats",
        "-v",
        "error",
        "-ss",
        f"{t:.3f}",
        "-i",
        str(src),
        "-t",
        f"{dur:.3f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(READ_PROBE_RATE),
        "-c:a",
        "pcm_s16le",
        "-f",
        "s16le",
        "-",
    ]
    try:
        proc = _exec("ffmpeg", args, READ_PROBE_TIMEOUT_S, src)
    except FFmpegNotFoundError:
        raise
    except FFmpegError as err:  # timed out: a read that stalls is not readable
        logger.warning("%s", err)
        return False
    stderr = (proc.stderr or b"").decode("utf-8", "replace")
    if proc.returncode != 0 or READ_ERROR_RE.search(stderr):
        return False
    samples = len(proc.stdout or b"") // 2
    return samples >= READ_PROBE_MIN_FRAC * dur * READ_PROBE_RATE


def read_pcm_window(src: Path, info: MediaInfo, t0: float, t1: float) -> bytes:
    """16 kHz mono s16le PCM of ``[t0, t1]`` decoded straight from ``src``.

    Fallback for when no cached analysis WAV covers the window: the tracks are mixed as in
    that WAV when its tracks are cached, else as a clip export of the window mixes them
    (:func:`cutpoint.audio_tracks.window_tracks`), so the window never decodes the whole
    source. Read from the sound files when the source has them (#1978).
    """
    from cutpoint import sound  # noqa: PLC0415 - it imports this module
    from cutpoint.audio_tracks import window_tracks  # noqa: PLC0415 - it imports this module

    start = max(0.0, t0)
    tracks = window_tracks(src, info.audio_streams, info.duration, (start, t1 - start))
    clocked = sound.for_windows(src, info)
    if clocked is not None:
        try:
            rows = sound.read_window(clocked, tracks, start, t1 - start, 16000)
            return sound.pcm16(rows.sum(axis=0)).tobytes()
        except OSError as err:  # the files went meanwhile (a cache cap, another run): ffmpeg
            logger.debug("sound files of %s not read (%s); reading with ffmpeg", src.name, err)
    try:
        pcm = decode_pcm(
            src, sr=16000, start=start, duration=t1 - start, tracks=tracks, video=ts_clock(info)
        )
    except FFmpegError as err:
        raise FFmpegError(f"Audio window {t0:.1f}-{t1:.1f}s of {src.name} failed: {err}") from err
    return pcm.tobytes()


_CROP_RE = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")


def cropdetect_at(src: Path, t: float, frames: int = 30) -> tuple[int, int, int, int] | None:
    """Run ``cropdetect`` on ``frames`` frames from ``t`` (:func:`picture_seek`); (w, h, x, y)
    or None."""
    seek, head = picture_seek(src, t)
    args = [
        "-hide_banner",
        "-nostats",
        *seek,
        "-i",
        str(src),
        "-frames:v",
        str(frames),
        "-an",
        "-vf",
        f"{head}cropdetect=limit=24:round=2:reset=0",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = _exec("ffmpeg", args, READ_PROBE_TIMEOUT_S, src)
    except FFmpegNotFoundError:
        raise
    except FFmpegError as err:
        logger.warning("%s", err)
        return None
    hits = _CROP_RE.findall((proc.stderr or b"").decode("utf-8", "replace"))
    if proc.returncode != 0 or not hits:
        return None
    w, h, x, y = map(int, hits[-1])
    return (w, h, x, y) if w > 0 and h > 0 else None


_INTEGRATED_RE = re.compile(r"Integrated loudness:\s*I:\s*(-?[\d.]+|-inf) LUFS")
_TRUE_PEAK_RE = re.compile(r"True peak:\s*Peak:\s*(-?[\d.]+|-inf) dBFS")


def measure_loudness(path: Path, *, watch: Watch | None = None) -> tuple[float, float]:
    """Integrated loudness (LUFS) and true peak (dBTP) of ``path``'s audio.

    ``watch``: stop ffmpeg when it stalls (:func:`run`, :func:`measure_watch`).

    Raises:
        FFmpegStalled: If ``watch`` killed ffmpeg (not retried here).
    """
    out = run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-vn",
            "-af",
            "ebur128=peak=true:framelog=quiet",
            "-f",
            "null",
            "-",
        ],
        watch=watch,
    )
    i_m, tp_m = _INTEGRATED_RE.findall(out), _TRUE_PEAK_RE.findall(out)
    if not i_m or not tp_m:
        raise FFmpegError(f"Could not parse loudness of {path}")

    def num(v: str) -> float:
        return -120.0 if v == "-inf" else float(v)

    return num(i_m[-1]), num(tp_m[-1])


# a block of digital silence may be printed ``nan`` or ``-nan`` (seen on ffmpeg 6.1.1 at 48 kHz,
# after sound); it is read as silence, as ``-inf`` is, and keeps its place in time
_EBUR_RE = re.compile(r"t:\s*([\d.]+)\s+TARGET:.*?M:\s*(-?[\d.]+|-inf|-?nan)")


def _momentary(value: str) -> float:
    """One ``M:`` value of :data:`_EBUR_RE` (LUFS): -120 for silence (``-inf``, ``nan``)."""
    return -120.0 if value in ("-inf", "nan", "-nan") else float(value)


def momentary_loudness(wav: Path) -> tuple[list[float], list[float]]:
    """Return (times, momentary LUFS) at ~10 Hz using the ``ebur128`` filter."""
    out = run(
        [
            "ffmpeg",
            "-nostats",
            "-hide_banner",
            "-i",
            str(wav),
            "-filter_complex",
            "ebur128=peak=none",
            "-f",
            "null",
            "-",
        ]
    )
    times: list[float] = []
    values: list[float] = []
    for m in _EBUR_RE.finditer(out):
        times.append(float(m.group(1)))
        values.append(_momentary(m.group(2)))
    if not times:
        raise FFmpegError(f"Could not parse ebur128 output for {wav}")
    return times, values


def clip_momentary(
    src: Path,
    streams: int,
    start: float | None = None,
    duration: float | None = None,
    chain: str = "",
    *,
    watch: Watch | None = None,
) -> list[float]:
    """Momentary loudness (LUFS, 400 ms blocks every 100 ms) of a clip's audio.

    ``streams`` audio tracks are mixed as a clip export of the same span mixes them
    (duplicate tracks left out, see :func:`cutpoint.audio_tracks.export_tracks`); 1 reads
    track 0 only.
    ``start``/``duration`` (s) cut a source span (input seek, as the export). ``chain``
    (filters ending in a comma) is applied before the measurement. Returns ``[]`` for
    ``streams`` 0 or no blocks. ``watch``: stop ffmpeg when it stalls (:func:`run`,
    :func:`measure_watch`); :class:`FFmpegStalled` is raised, not retried here.
    """
    from cutpoint.audio_tracks import export_tracks  # noqa: PLC0415 - it imports this module

    if streams < 1:
        return []
    span = [*(["-ss", f"{start:.3f}"] if start is not None else [])]
    span += ["-t", f"{duration:.3f}"] if duration is not None else []
    clip = (start or 0.0, duration) if duration is not None else None
    tracks = export_tracks(src, streams, span=clip)
    place = ""
    if clip and len(tracks) < streams:
        window = clip_window(probe(src), *clip, tracks, video=False)
        if window.audio:
            span, place = window.seek, window.audio
    head = mix_head(tracks, place=place)
    return graph_momentary([*span, "-i", str(src)], f"{head}{chain}", watch=watch)


def graph_momentary(inputs: list[str], graph: str, *, watch: Watch | None = None) -> list[float]:
    """Momentary loudness (as :func:`clip_momentary`) of the audio ``graph`` (filters ending in
    a comma, or ""; their one output is measured) of the ffmpeg input arguments ``inputs``.
    ``watch`` as in :func:`clip_momentary`."""
    out = run(
        [
            "ffmpeg",
            "-nostats",
            "-hide_banner",
            *inputs,
            "-filter_complex",
            f"{graph}ebur128=peak=none",
            "-vn",
            "-sn",
            "-dn",
            "-f",
            "null",
            "-",
        ],
        watch=watch,
    )
    return [_momentary(m.group(2)) for m in _EBUR_RE.finditer(out)]


VIDEO_CODECS = {"nvenc": "h264_nvenc", "amf": "h264_amf", "vaapi": "h264_vaapi", "cpu": "libx264"}


@dataclass(frozen=True)
class VideoEncoder:
    """One way to encode H.264: ``kind`` is nvenc, amf, vaapi or cpu (libx264).

    ``device`` is the VAAPI render node. Callers add :attr:`upload` to their last video
    filter (:meth:`chain`) and put :meth:`args` where they used to put the encoder options;
    those include the pixel format, so callers must not add their own ``-pix_fmt``.
    """

    kind: str
    device: str | None = None

    @property
    def codec(self) -> str:
        return VIDEO_CODECS[self.kind]

    @property
    def upload(self) -> str:
        """Filters that move frames into GPU memory (VAAPI only; "" for the others)."""
        return "format=nv12,hwupload" if self.kind == "vaapi" else ""

    def chain(self, filters: str) -> str:
        """``filters`` followed by :attr:`upload`, so a ``-vf`` / filter_complex ends GPU-ready."""
        return f"{filters},{self.upload}" if self.upload else filters

    def args(self, quality: int = 20) -> list[str]:
        """Encoder options; ``quality`` is CRF (libx264), CQ (NVENC) or QP (AMF, VAAPI)."""
        q = str(quality)
        codec = ["-c:v", self.codec]
        yuv = ["-profile:v", "high", "-pix_fmt", "yuv420p"]
        if self.kind == "nvenc":
            return [*codec, "-preset", "p5", "-rc", "vbr", "-cq", q, "-b:v", "0", *yuv]
        if self.kind == "amf":
            qp = ["-qp_i", q, "-qp_p", q, "-qp_b", q]
            return [*codec, "-quality", "quality", "-rc", "cqp", *qp, *yuv]
        if self.kind == "vaapi":  # frames are VAAPI surfaces: a -pix_fmt would break the graph
            # A named device for hwupload, so a CUDA device opened for decoding is never used.
            bind = ["-init_hw_device", f"vaapi=cp:{self.device}", "-filter_hw_device", "cp"]
            return [*bind, *codec, "-profile:v", "high", "-qp", q]
        return [*codec, "-preset", "medium", "-crf", q, "-pix_fmt", "yuv420p"]


# ffmpeg's closing lines after the real error: they name no cause, so a probe skips them.
_TRAILER_RE = re.compile(
    r"Nothing was written into output file|Terminating thread|Task finished|Conversion failed!"
)


def _first_error_line(err: FFmpegError) -> str:
    """The first line of ``err``'s ffmpeg output that is not a trailer, else its last line."""
    lines = str(err).splitlines()
    for line in lines[1:]:  # lines[0] is run()'s "ffmpeg failed (exit N):" header
        if line.strip() and not _TRAILER_RE.search(line):
            return line.strip()
    return lines[-1]


def buildconf_has_soxr(buildconf: str) -> bool:
    """True if ``ffmpeg -buildconf`` output lists ``--enable-libsoxr``."""
    return re.search(r"(?m)^\s*--enable-libsoxr\s*$", buildconf) is not None


@state.register_cache
@cache
def has_soxr() -> bool:
    """True if this ffmpeg build has the soxr resampler (libsoxr); not every build does."""
    try:
        found = buildconf_has_soxr(run(["ffmpeg", "-hide_banner", "-buildconf"], timeout=30))
    except FFmpegError:
        found = False
    logger.debug("ffmpeg resampler: %s", "soxr" if found else "swr (no libsoxr in this build)")
    return found


def filter_names(listing: str) -> frozenset[str]:
    """Filter names in ``ffmpeg -filters`` output (lines like `` .S zscale  V->V  ...``)."""
    return frozenset(re.findall(r"(?m)^ [.A-Z|]{2,3} (\w+)\s+\S+->\S+", listing))


@state.register_cache
@cache
def ffmpeg_filters() -> frozenset[str]:
    """Names of this ffmpeg build's filters (empty if ``ffmpeg -filters`` fails)."""
    try:
        return filter_names(run(["ffmpeg", "-hide_banner", "-filters"], timeout=30))
    except FFmpegError:
        return frozenset()


def ffmpeg_major(version: str) -> int | None:
    """The major version in ``ffmpeg -version`` output (``ffmpeg version 9.0.2-...``,
    ``n7.1``); None for a git build (``N-118000-g...``) or text it cannot read."""
    found = re.search(r"ffmpeg version n?(\d+)\.", version)
    return int(found.group(1)) if found else None


@state.register_cache
@cache
def _script_option() -> str:
    """The option that reads a filter graph from a file: ``-/filter_complex`` from ffmpeg 7 on
    (``-filter_complex_script`` is gone from ffmpeg 9), ``-filter_complex_script`` before 7,
    which has no ``-/``. A git build or an unreadable version counts as new."""
    try:
        major = ffmpeg_major(run(["ffmpeg", "-hide_banner", "-version"], timeout=30))
    except FFmpegError:
        major = None
    return "-filter_complex_script" if major is not None and major < 7 else "-/filter_complex"


def filter_script_args(script: Path) -> list[str]:
    """The arguments that make ffmpeg read its ``-filter_complex`` graph from ``script``, so a
    long graph stays off the command line (#1480)."""
    return [_script_option(), str(script)]


def vaapi_devices() -> list[str]:
    """VAAPI render nodes (Linux), in a stable order; each is probed, none is assumed."""
    if not sys.platform.startswith("linux"):
        return []
    return sorted(str(p) for p in Path("/dev/dri").glob("renderD*"))


# Encoder and decoder probes really encode and decode a test clip, and `cutpoint ui` starts one
# process per job, so their verdicts are kept in the cache folder (A737). A verdict is used while
# the ffmpeg build (path, size, modification time) and the GPU driver (:func:`_driver_stamp`) are
# the same, for a week. Only a working verdict is stored: a failure (a busy GPU, a timeout) may be
# temporary, so it is kept for this process only. `cutpoint capabilities` probes again
# (find_encoder with ``refresh``). Processes update the file under its lock
# (``.probe-verdicts.cutpoint-lock``, :func:`cutpoint.folders.swap_lock`), so none loses
# another's entry; one that cannot get it in time stores nothing (it probes again next time).
PROBE_FILE = "probe-verdicts.json"
PROBE_OK_TTL_S = 7 * 86400
PROBE_LOCK_WAIT_S = 5.0
_PROBE_LOCK = threading.Lock()  # around the file update only, never the probe itself
_PROBE_FILE_BUSY = False  # the lock timed out once: no later update of this process waits again


def _forget_probe_file_busy() -> None:
    global _PROBE_FILE_BUSY
    _PROBE_FILE_BUSY = False


state.register(
    state.Entry(
        f"{__name__}._PROBE_FILE_BUSY", _forget_probe_file_busy, lambda: int(_PROBE_FILE_BUSY)
    )
)
# Where libva looks for its drivers (``<name>_drv_video.so``, Mesa's radeonsi, Intel's iHD) when
# LIBVA_DRIVERS_PATH is not set; the common distribution folders.
_VA_DRIVER_DIRS = (
    "/usr/lib/x86_64-linux-gnu/dri",
    "/usr/lib/aarch64-linux-gnu/dri",
    "/usr/lib64/dri",
    "/usr/lib/dri",
)


def _probe_driver(kind: str) -> str:
    """Which driver family the encoder or decoder ``kind`` depends on (see :func:`_driver_stamp`)."""
    if kind in ("nvenc", "cuda"):
        return "nvidia"
    return kind if kind in ("amf", "vaapi") else ""


def _driver_stamp(driver: str) -> str:
    """What identifies the installed ``driver`` (``"nvidia"``, ``"amf"``, ``"vaapi"``, or ``""``
    for the CPU), read cheaply and never raising. NVIDIA: nvidia-smi's driver version. Linux AMF
    and VAAPI: the kernel release (amdgpu and i915 are in the kernel), the amdgpu module version
    (a DKMS amdgpu-pro install) and the size and modification time of every VAAPI driver library
    (Mesa's radeonsi, Intel's iHD; an update replaces them). Windows AMF: the version of each AMD
    display driver in the registry. A part that cannot be read is left out; with nothing read the
    stamp is ``""``, as before this was stamped, so the verdict still holds for the ffmpeg build
    and expires after :data:`PROBE_OK_TTL_S`, instead of every run probing again."""
    try:
        if driver == "nvidia":
            from cutpoint import memguard  # noqa: PLC0415 - not needed for the CPU or AMD paths

            return memguard.gpu_driver_version()
        if driver not in ("amf", "vaapi"):
            return ""
        if sys.platform == "win32":
            return _windows_amd_drivers()
        if not sys.platform.startswith("linux"):
            return ""
        parts = [os.uname().release]
        with suppress(OSError):
            parts.append("amdgpu=" + Path("/sys/module/amdgpu/version").read_text().strip())
        dirs = os.environ.get("LIBVA_DRIVERS_PATH", "").split(os.pathsep)
        for d in [d for d in dirs if d] or _VA_DRIVER_DIRS:
            for lib in sorted(Path(d).glob("*_drv_video.so")):
                st = file_stamp(lib)
                if st is not None:
                    parts.append(f"{lib.name}={st[0]}:{st[1]}")
        return ";".join(parts)
    except Exception:  # a stamp never fails a probe
        logger.debug("Could not read the %s driver stamp", driver, exc_info=True)
        return ""


def _windows_display_adapters() -> list[tuple[str, str]]:
    """``(DriverDesc, DriverVersion or "")`` of each display adapter in the Windows registry."""
    import winreg  # noqa: PLC0415

    if sys.platform != "win32":
        raise ImportError("the Windows registry exists only on Windows")

    key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    found = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as cls:
        for i in range(winreg.QueryInfoKey(cls)[0]):
            try:
                with winreg.OpenKey(cls, winreg.EnumKey(cls, i)) as sub:
                    desc = str(winreg.QueryValueEx(sub, "DriverDesc")[0])
                    try:
                        version = str(winreg.QueryValueEx(sub, "DriverVersion")[0])
                    except OSError:
                        version = ""
            except OSError:  # "Configuration" / "Properties" folders have no adapter
                continue
            found.append((desc, version))
    return found


def _windows_amd_drivers() -> str:
    """``DriverDesc=DriverVersion`` of each AMD display adapter in the registry (as
    :func:`cutpoint.capabilities.gpu_vendors` reads them), ``;``-joined; ``""`` if none."""
    return ";".join(
        sorted(
            f"{desc}={version}"
            for desc, version in _windows_display_adapters()
            if re.search(r"amd|radeon", desc, re.I)
        )
    )


@state.register_cache
@cache
def _probe_stamp(driver: str) -> str | None:
    """What a stored verdict depends on (None: unknown, so nothing is stored or used):
    the ffmpeg build and :func:`_driver_stamp` of ``driver``."""
    try:
        exe = find_tool("ffmpeg")
    except FFmpegNotFoundError:
        return None
    st = file_stamp(Path(exe))
    if st is None:
        return None
    return f"{exe}|{st[0]}|{st[1]}|{_driver_stamp(driver)}"


def _probe_verdict(ident: str, probe: Callable[[], str | None], *, driver: str) -> str | None:
    """``probe()``, or the verdict an earlier process stored for ``ident`` with the same stamp
    (see :data:`PROBE_FILE`); a fresh "works" verdict is stored, a failure is not."""
    stamp = _probe_stamp(driver)
    file = paths.cache_dir() / PROBE_FILE
    data: dict[str, Any] = {}
    if stamp is not None:
        try:
            loaded = json.loads(file.read_text(encoding="utf-8"))
            data = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            data = {}
        hit = data.get(ident)
        if isinstance(hit, dict) and hit.get("stamp") == stamp:
            at = hit.get("at")
            if (
                hit.get("error") is None
                and isinstance(at, (int, float))
                and 0 <= time.time() - at < PROBE_OK_TTL_S
            ):
                return None
    error = probe()
    if stamp is not None and error is None:  # a failure may be temporary: not stored
        _update_probe_file(ident, {"stamp": stamp, "error": None, "at": time.time()})
    return error


@contextmanager
def _probe_file_lock(file: Path) -> Iterator[bool]:
    """Hold the lock of ``file`` (:func:`cutpoint.folders.swap_lock`) for one read-modify-write,
    waiting up to :data:`PROBE_LOCK_WAIT_S` for another process; yields False when it could not be
    taken (busy that long, or not creatable), and the caller then stores nothing."""
    deadline = time.monotonic() + PROBE_LOCK_WAIT_S
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(folders.swap_lock(file.with_suffix("")))
                break
            except FolderBusyError:
                if time.monotonic() >= deadline:
                    global _PROBE_FILE_BUSY
                    _PROBE_FILE_BUSY = True
                    logger.warning(
                        "%s has been held for %g s; encoder verdicts are not saved. "
                        "If no other cutpoint run is active, delete it.",
                        folders.lock_path(file.with_suffix("")),
                        PROBE_LOCK_WAIT_S,
                    )
                    yield False
                    return
                time.sleep(0.02)
            except OSError as err:
                logger.debug("Cannot lock %s (%s); this verdict is not stored", file, err)
                yield False
                return
        yield True


def _update_probe_file(ident: str, verdict: dict[str, Any] | None) -> None:
    """Set (or, with None, drop) the stored verdict of ``ident``: the file is read again, changed
    and replaced atomically under a lock, as the parallel export threads and other processes all
    call this."""
    file = paths.cache_dir() / PROBE_FILE
    if _PROBE_FILE_BUSY:
        return
    with _PROBE_LOCK, _probe_file_lock(file) as locked:
        if not locked:
            return
        try:
            loaded = json.loads(file.read_text(encoding="utf-8"))
            data: dict[str, Any] = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            data = {}
        if verdict is None:
            if data.pop(ident, None) is None:
                return
        else:
            data[ident] = verdict
        try:
            file.parent.mkdir(parents=True, exist_ok=True)
            with atomic_path(file) as tmp:
                tmp.write_text(json.dumps(data), encoding="utf-8")
        except OSError:  # a read-only cache folder: probed again next time
            pass


def _forget_probe(ident: str) -> None:
    """Drop the stored verdict of ``ident`` (a forced re-probe)."""
    _update_probe_file(ident, None)


@state.register_cache
@cache
def encoder_error(enc: VideoEncoder) -> str | None:
    """None if ffmpeg really encodes with ``enc`` here, else the first real line of its error.
    The verdict is kept across processes (see :data:`PROBE_FILE`)."""
    return _probe_verdict(
        f"enc:{enc.kind}:{enc.device or ''}",
        lambda: _encoder_probe(enc),
        driver=_probe_driver(enc.kind),
    )


def _encoder_probe(enc: VideoEncoder) -> str | None:
    """:func:`encoder_error` without the stored verdict: really encode a test clip."""
    try:
        run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=640x360:d=0.2",
                "-vf",
                enc.chain("format=yuv420p"),
                *enc.args(),
                "-f",
                "null",
                "-",
            ],
            timeout=60,
        )
    except FFmpegError as err:
        return _first_error_line(err)
    return None


def find_encoder(kind: str, *, refresh: bool = False) -> tuple[VideoEncoder | None, list[str]]:
    """The first working encoder of ``kind`` (VAAPI: first working render node) and the errors.
    ``refresh`` probes again instead of using a verdict stored by an earlier process."""
    if kind == "vaapi" and not sys.platform.startswith("linux"):
        return None, ["VAAPI is Linux-only"]
    if kind == "vaapi":
        cands = [VideoEncoder("vaapi", d) for d in vaapi_devices()]
        errors = [] if cands else ["no /dev/dri/renderD* render device"]
    else:
        cands, errors = [VideoEncoder(kind)], []
    for enc in cands:
        if refresh:
            _forget_probe(f"enc:{enc.kind}:{enc.device or ''}")
            encoder_error.cache_clear()
        error = encoder_error(enc)
        if error is None:
            return enc, []
        errors.append(f"{enc.device or enc.codec}: {error}")
    return None, errors


# ----------------------------------------------------------------- GPU decode
# Decoders are probed like encoders: a working encoder says nothing about the decoder.
_GPU_DOWNLOAD = "hwdownload,format=nv12,format=yuv420p"  # to the 8-bit 4:2:0 the CPU chain expects
# Source pixel format -> the format NVDEC downloads it in (8- and 10-bit 4:2:0 only).
NVDEC_DOWNLOAD = {"yuv420p": "nv12", "yuvj420p": "nv12", "yuv420p10le": "p010le"}
# Source codec -> the pixel formats NVDEC decodes (conservative: H.264 has no 10-bit or 4:2:2).
_NVDEC_CODEC_FORMATS = {
    "h264": frozenset({"yuv420p", "yuvj420p"}),
    "hevc": frozenset(NVDEC_DOWNLOAD),
    "vp9": frozenset({"yuv420p", "yuv420p10le"}),
    "av1": frozenset({"yuv420p", "yuv420p10le"}),
}


def nvdec_download(codec: str | None, pix_fmt: str | None) -> str | None:
    """The format NVDEC downloads a ``codec`` source of ``pix_fmt`` in (nv12, p010le), or None
    when it does not decode that combination (ffmpeg then decodes it in software and the
    frames keep ``pix_fmt``)."""
    if pix_fmt not in _NVDEC_CODEC_FORMATS.get(codec or "", ()):
        return None
    return NVDEC_DOWNLOAD[pix_fmt or ""]


@dataclass(frozen=True)
class HwDecoder:
    """A hardware decode path: NVDEC (``cuda``), or VAAPI on the render node ``device``."""

    kind: str
    device: str | None = None

    def __str__(self) -> str:
        return self.kind if self.device is None else f"{self.kind} {self.device}"

    def input_args(self, *, keep_on_gpu: bool = False) -> list[str]:
        """Input options (before ``-i``). ``keep_on_gpu`` leaves CUDA frames on the GPU; VAAPI
        frames always stay there, so :func:`gpu_chain` must download them."""
        if self.kind == "vaapi":
            args = ["-hwaccel", "vaapi", "-hwaccel_device", str(self.device)]
            return [*args, "-hwaccel_output_format", "vaapi"]
        args = ["-hwaccel", "cuda"]
        if keep_on_gpu:
            args += ["-hwaccel_output_format", "cuda"]
        return args


def gpu_chain(hw: HwDecoder | None, chain: str | None) -> str | None:
    """``chain`` with the VAAPI frames downloaded first; CUDA and CPU chains pass unchanged."""
    if hw is None or hw.kind != "vaapi":
        return chain
    return _GPU_DOWNLOAD if chain is None else f"{_GPU_DOWNLOAD},{chain}"


@state.register_cache
@cache
def decoder_error(dec: HwDecoder) -> str | None:
    """None if ffmpeg decodes a generated 8-bit H.264 clip on ``dec`` here, else the first real
    line of its error. Frames go through :data:`_GPU_DOWNLOAD`, so a hardware start that fell back
    to software (which ffmpeg does silently) fails here instead of passing. The verdict is kept
    across processes (see :data:`PROBE_FILE`)."""
    return _probe_verdict(
        f"dec:{dec.kind}:{dec.device or ''}",
        lambda: _decoder_probe(dec),
        driver=_probe_driver(dec.kind),
    )


def _decoder_probe(dec: HwDecoder) -> str | None:
    """:func:`decoder_error` without the stored verdict."""
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "probe.mp4"
        make = ["-f", "lavfi", "-i", "testsrc=size=640x360:rate=25:duration=0.4"]
        enc = ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
        try:
            run(["ffmpeg", "-v", "error", *make, *enc, str(clip)], timeout=60)
        except FFmpegError as err:
            return f"no probe clip: {_first_error_line(err)}"
        dec_args = [*dec.input_args(keep_on_gpu=True), "-i", str(clip)]
        try:
            out = run(
                ["ffmpeg", "-v", "error", *dec_args, "-vf", _GPU_DOWNLOAD, "-f", "framemd5", "-"],
                timeout=60,
            )
        except FFmpegError as err:
            return _first_error_line(err)
    return None if re.search(r"(?m)^0,", out) else "no frame decoded"


def _is_amd_node(device: str) -> bool:
    """True if the VAAPI render node ``device`` belongs to an AMD GPU (PCI vendor 0x1002)."""
    try:
        vendor = Path("/sys/class/drm", Path(device).name, "device", "vendor").read_text()
    except OSError:
        return False
    return vendor.strip().lower() == "0x1002"


def decoder_candidates() -> list[HwDecoder]:
    """The decoders that fit the GPUs found here: NVDEC for NVIDIA, VAAPI on AMD render nodes.
    A vendor that is not present is never tried."""
    from cutpoint import capabilities  # noqa: PLC0415 - it imports this module

    found = [HwDecoder("cuda")] if capabilities.nvidia_present() else []
    if capabilities.gpu_vendors()["amd"]:
        found += [HwDecoder("vaapi", d) for d in vaapi_devices() if _is_amd_node(d)]
    return found


@state.register_cache
@cache
def gpu_decoder() -> HwDecoder | None:
    """The GPU decoder ``hwaccel="auto"`` uses: the first of :func:`decoder_candidates` that
    really decodes; ``None`` = CPU. Logged once at INFO, like the video encoder; a failed NVIDIA
    probe too, since it moves every decode to the CPU (a failed VAAPI node is tried next).
    ``CUTPOINT_VIDEO_DECODER=cpu`` skips the GPU decoders (escape hatch)."""
    if (paths.env("VIDEO_DECODER") or "").strip().lower() == "cpu":
        logger.info("Video decoder: CPU (CUTPOINT_VIDEO_DECODER=cpu)")
        return None
    for dec in decoder_candidates():
        error = decoder_error(dec)
        if error is None:
            logger.info("Video decoder: %s", dec)
            return dec
        logger.log(
            logging.INFO if dec.kind == "cuda" else logging.DEBUG,
            "%s decode not used: %s",
            dec,
            error,
        )
    logger.info("Video decoder: CPU (no GPU decoder works here)")
    return None


# decoder_for's ffprobe result per source: path -> (file_stamp, VAAPI can decode it). A rewritten
# or replaced file has another stamp, so it is probed again.
_VAAPI_OK: dict[str, tuple[tuple[int, int, int], bool]] = state.register_container(
    __name__, "_VAAPI_OK", {}
)


def decoder_for(path: Path | str) -> HwDecoder | None:
    """The GPU decoder for ``path`` (:func:`gpu_decoder`), or ``None`` for the CPU. VAAPI is only
    used for 8-bit limited-range 4:2:0 H.264, the format it is probed with; other sources decode
    on the CPU. The source is probed once per file version."""
    dec = gpu_decoder()
    if dec is None or dec.kind == "cuda":
        return dec
    key, stamp = str(path), file_stamp(Path(path))
    hit = _VAAPI_OK.get(key)
    if hit is not None and stamp is not None and hit[0] == stamp:
        return dec if hit[1] else None
    try:
        streams = ffprobe_json(path, entries="stream=codec_name,pix_fmt", streams="V:0")
    except FFmpegError:
        return None  # the CPU decode reports the unreadable source
    info = (streams.get("streams") or [{}])[0]
    ok = info.get("codec_name") == "h264" and info.get("pix_fmt") == "yuv420p"
    if stamp is not None:  # an unreadable stamp (a staged or remote path) is not remembered
        _VAAPI_OK[key] = (stamp, ok)
    return dec if ok else None


# video_encoder() results by configured choice, so an edited ``video_encoder`` is followed (the
# probes stay cached in encoder_error).
_ENCODERS: dict[str, VideoEncoder] = state.register_container(__name__, "_ENCODERS", {})


def video_encoder() -> VideoEncoder:
    """The encoder to use: the configured one (``video_encoder``), else the first that works.

    Auto tries NVENC, then AMF (Windows) or VAAPI and AMF (Linux), by actually encoding a short
    clip, and falls back to libx264. A named encoder that does not work is an error. Cached per
    configured value; a failure is not cached.

    Raises:
        EncoderUnavailableError: A GPU encoder was named but cannot encode here.
    """
    choice = get_config().video_encoder
    enc = _ENCODERS.get(choice)
    if enc is None:
        enc = _ENCODERS[choice] = _pick_encoder(choice)
    return enc


def _pick_encoder(choice: str) -> VideoEncoder:
    """:func:`video_encoder` for ``choice`` without the cache."""
    if choice == "cpu":
        return VideoEncoder("cpu")
    if choice != "auto":
        enc, errors = find_encoder(choice)
        if enc is None:
            raise EncoderUnavailableError(
                f"video_encoder {choice!r} cannot encode on this machine ({'; '.join(errors)}). "
                "Set CUTPOINT_VIDEO_ENCODER / video_encoder in config.json to 'auto' or 'cpu', "
                "or run `cutpoint capabilities`."
            )
        return enc
    for kind in ("nvenc", "amf") if sys.platform == "win32" else ("nvenc", "vaapi", "amf"):
        enc, _ = find_encoder(kind)
        if enc is not None:
            logger.info("Video encoder: %s%s", enc.codec, f" on {enc.device}" if enc.device else "")
            return enc
    logger.info("No GPU video encoder works; encoding with libx264")
    return VideoEncoder("cpu")


# Codecs of auto-chosen GPU encoders that failed on real footage while libx264 then worked:
# the rest of the run encodes on the CPU instead of failing and retrying every clip.
_GPU_ENCODE_FAILED: set[str] = state.register_container(__name__, "_GPU_ENCODE_FAILED", set())
# Codecs whose GPU encode failed while the CPU redo still runs (#464), with the number of
# such redos: parallel exports starting a clip then use the CPU too, as after the failure.
_GPU_ENCODE_SUSPECT: dict[str, int] = state.register_container(__name__, "_GPU_ENCODE_SUSPECT", {})
_GPU_FAILED_LOCK = threading.Lock()
# Codecs :func:`forget_gpu_encode_failure` took out of _GPU_ENCODE_FAILED: a GPU that fails
# again is retried on the CPU with an INFO line, not one WARNING per UI preview.
_GPU_ENCODE_FORGOTTEN: set[str] = state.register_container(__name__, "_GPU_ENCODE_FORGOTTEN", set())


def forget_gpu_encode_failure() -> None:
    """Let the next encode try the GPU encoder again after :func:`encode_with_fallback` moved
    the process to libx264 (:data:`_GPU_ENCODE_FAILED`): a long-lived process (the UI's 360
    previews) calls it per job. Encodes still on their CPU redo (:data:`_GPU_ENCODE_SUSPECT`)
    are left as they are."""
    with _GPU_FAILED_LOCK:
        _GPU_ENCODE_FORGOTTEN.update(_GPU_ENCODE_FAILED)
        _GPU_ENCODE_FAILED.clear()


def _unmark_suspect(codec: str) -> None:
    """End one CPU redo of ``codec`` in :data:`_GPU_ENCODE_SUSPECT` (hold the lock)."""
    left = _GPU_ENCODE_SUSPECT.get(codec, 1) - 1
    if left > 0:
        _GPU_ENCODE_SUSPECT[codec] = left
    else:
        _GPU_ENCODE_SUSPECT.pop(codec, None)


# NVENC could not open an encode session (#470): libavcodec/nvenc.c (6.x, 7.x) logs
# nvenc_print_error's "OpenEncodeSessionEx failed: <desc> (<code>)" (7.x may add ": <driver
# text>"), then "No capable devices found". GeForce drivers report their session limit (other
# encodes in this run, ShadowPlay, OBS) as out of memory (10) or, older ones, incompatible
# client key (21). Other codes (no encode device, unsupported device), "No capable devices
# found" alone (no NVENC GPU) and InitializeEncoder failures (bad parameters) do not mean the
# sessions are taken and are not matched.
NVENC_SESSION_RE = re.compile(
    r"OpenEncodeSessionEx failed: (?:out of memory \(10\)|incompatible client key \(21\))"
)


def nvenc_session_limit(err: FFmpegError) -> bool:
    """Whether ``err`` is NVENC finding no free encode session (:data:`NVENC_SESSION_RE`)."""
    return NVENC_SESSION_RE.search(str(err)) is not None


class _GpuOff(Exception):
    """A clip of :func:`_scoped_encode` got its GPU slot after the auto-chosen GPU encoder
    failed (or became suspect) for the run: it is encoded on the CPU."""


def _gpu_off() -> bool:
    """Whether a GPU encoder failed or is suspect for this run (:data:`_GPU_ENCODE_FAILED`)."""
    with _GPU_FAILED_LOCK:
        return bool(_GPU_ENCODE_FAILED or _GPU_ENCODE_SUSPECT)


def _scoped_encode[T](
    encode: Callable[[VideoEncoder], T],
    enc: VideoEncoder,
    auto: bool,
    on_fail: Callable[[], None],
) -> T:
    """``encode(enc)``; in a :class:`ChildScope` (parallel export, #470) a GPU encode holds a
    GPU slot of the scope. When NVENC has no free session while other encodes may hold one,
    the rest of the scope runs one GPU encode at a time and this one is retried on the GPU once
    it runs alone; a failure then is the caller's, as in a sequential run. ``on_fail()`` runs
    before a failed encode frees its slot, so a clip waiting for it sees the caller's mark
    (not for a stalled one, :class:`FFmpegStalled`, #2088).

    Raises:
        _GpuOff: With ``auto`` (``video_encoder`` "auto"), when the GPU encoder failed for the
            run while this clip waited for its slot: as sequentially, it goes to the CPU with
            no GPU attempt or WARNING.
    """
    scope: ChildScope | None = getattr(_SCOPE, "current", None)
    if scope is None or enc.kind == "cpu":
        return encode(enc)
    alone = scope.acquire_gpu()
    try:
        if auto and _gpu_off():
            raise _GpuOff
        return encode(enc)
    except FFmpegError as err:
        if alone or enc.kind != "nvenc" or not nvenc_session_limit(err):
            if not isinstance(err, FFmpegStalled):  # a stall blames only its clip (#2088)
                on_fail()
            raise
    finally:
        scope.release_gpu()
    if scope.limit_gpu():
        logger.info("NVENC has no free encode session; exporting one clip at a time")
    scope.acquire_gpu(retry=True)
    try:
        if auto and _gpu_off():
            raise _GpuOff
        return encode(enc)
    except FFmpegError as err:
        if not isinstance(err, FFmpegStalled):
            on_fail()
        raise
    finally:
        scope.release_gpu()


def encode_with_fallback[T](encode: Callable[[VideoEncoder], T], what: str) -> T:
    """Run ``encode`` with :func:`video_encoder`; retry once on the CPU if a GPU encode fails.

    The probe in :func:`video_encoder` encodes 0.2 s of black, so a driver can still fail
    on real footage. With ``video_encoder`` "auto" a failed GPU encode is retried with
    libx264 (one WARNING); if that works, the GPU encoder is skipped for the rest of the
    process while ``video_encoder`` stays "auto". ffmpeg's error does not reliably say whether the encoder or something else
    (a bad read, a filter) failed, so any failure is retried; a failure that is not the
    encoder's fails again on the CPU and that error is raised. A CPU encode is not retried.
    In a parallel export, NVENC finding no free session is first retried on the GPU with one
    encode at a time (:func:`_scoped_encode`). A GPU encode stopped by run's watchdog
    (:class:`FFmpegStalled`, #2088) is retried on the CPU as well, logged at DEBUG only (its
    caller warns), but blames only that clip: later clips (and those of other workers) still
    use the GPU and its stored probe verdict stays. One marked ``final`` is raised as it is.

    Raises:
        FFmpegError: If the CPU encode fails, or a GPU encoder named in ``video_encoder``
            fails (the message names the setting that switches to the CPU).
    """
    choice = get_config().video_encoder
    enc = VideoEncoder("cpu") if choice == "auto" and _gpu_off() else video_encoder()
    off = marked = False

    def mark() -> None:  # parallel export (#464): no new GPU encode during the redo
        nonlocal marked
        if choice == "auto" and not marked:
            with _GPU_FAILED_LOCK:
                _GPU_ENCODE_SUSPECT[enc.codec] = _GPU_ENCODE_SUSPECT.get(enc.codec, 0) + 1
            marked = True

    try:
        return _scoped_encode(encode, enc, choice == "auto", mark)
    except _GpuOff:
        off = True
    except FFmpegError as err:
        # a stall the caller retried already, or a child that would not end: as it is (#2088)
        if enc.kind == "cpu" or (isinstance(err, FFmpegStalled) and err.final):
            raise
        if choice != "auto":
            raise FFmpegError(
                f"{err}\n{what}: {enc.codec} (video_encoder {choice!r}) failed. Set "
                'CUTPOINT_VIDEO_ENCODER=cpu or "video_encoder": "cpu" in config.json to '
                "encode on the CPU."
            ) from err
        with _GPU_FAILED_LOCK:
            again = enc.codec in _GPU_ENCODE_FORGOTTEN
        stalled = isinstance(err, FFmpegStalled)  # the caller warned (export_stalled)
        logger.log(
            logging.DEBUG if stalled else logging.INFO if again else logging.WARNING,
            "%s: %s failed (%s); retrying on the CPU (libx264)",
            what,
            enc.codec,
            _first_error_line(err),
        )
        if stalled:  # only this clip is redone on the CPU; the GPU stays in use (#2088)
            return encode(VideoEncoder("cpu"))
        mark()  # made already when a GPU slot was freed (#470)
    if off:  # failed while this clip waited (#470): a CPU encode, its failure raised as is
        return encode(VideoEncoder("cpu"))
    try:
        result = encode(VideoEncoder("cpu"))
    except BaseException:
        with _GPU_FAILED_LOCK:  # not the encoder's failure: later clips may use the GPU
            _unmark_suspect(enc.codec)
        raise
    with _GPU_FAILED_LOCK:  # parallel export (#464): one INFO line
        _unmark_suspect(enc.codec)
        first = enc.codec not in _GPU_ENCODE_FAILED
        _GPU_ENCODE_FAILED.add(enc.codec)
    # The CPU worked where the GPU failed: a stored "works" verdict is wrong, so probe again.
    _forget_probe(f"enc:{enc.kind}:{enc.device or ''}")
    if first:
        logger.info("Encoding the rest of this run with libx264 instead of %s", enc.codec)
    return result


def grab_frame_jpeg(src: Path, t: float, width: int = 640) -> bytes:
    """Decode a single frame at time ``t`` and return it as JPEG bytes."""
    try:
        return grab_images(src, t, width=width, quality=4)[0]
    except FFmpegError as err:
        raise FFmpegError(f"Frame grab failed at {t:.2f}s of {src}: {err}") from err


# --------------------------------------------------------------------------- media I/O primitives
HwAccel = Literal["auto"] | None
ImageFormat = Literal["jpeg", "png"]
PixFmt = Literal["rgb24", "bgr24", "gray"]

# Bytes per pixel of the raw formats :func:`decode_raw` can return.
PIX_CHANNELS = {"rgb24": 3, "bgr24": 3, "gray": 1}

_STDERR_TAIL = 15
# ffprobe_json's default timeout (#470): a hung read (a stalled network share, a driver) fails
# instead of blocking an export or a probe forever. Callers that read little pass less (60 s);
# this leaves room for a packet listing of a long file.
FFPROBE_TIMEOUT_S = 300.0
_PTS_RE = re.compile(rb"pts_time:\s*([-\d.]+)")
_PTS_WAIT_S = 30.0  # showinfo logs a frame before it is written; a lag this long is a bug


# Protocols an ffmpeg input may open: a "video" that is really a playlist or a concat
# script must not make ffmpeg fetch URLs or open concat:/subfile: paths (A665).
INPUT_PROTOCOLS = "file,pipe"


def limit_protocols(cmd: list[str]) -> list[str]:
    """``cmd`` with ``-protocol_whitelist`` :data:`INPUT_PROTOCOLS` before every ``-i``
    (also what the input opens: a concat list's files); not for a ``-f lavfi`` input (a
    filter graph, no file) or one that sets its own."""
    out: list[str] = []
    group: list[str] = []  # the options of the input being read
    i = 0
    while i < len(cmd):
        if cmd[i] == "-i" and i + 1 < len(cmd):
            lavfi = any(a == "-f" and b == "lavfi" for a, b in itertools.pairwise(group))
            if not lavfi and "-protocol_whitelist" not in group:
                out += ["-protocol_whitelist", INPUT_PROTOCOLS]
            out += cmd[i : i + 2]
            group = []
            i += 2
            continue
        out.append(cmd[i])
        group.append(cmd[i])
        i += 1
    return out


def _command(tool: str, args: Sequence[str]) -> list[str]:
    """Full argv for ``tool`` with every ``-i`` input redirected to its staged copy, and
    limited to local files and pipes (:func:`limit_protocols`)."""
    return limit_protocols(stage_inputs([find_tool(tool), *args]))


def _tail(stderr: bytes | str, n: int = _STDERR_TAIL) -> str:
    """Last ``n`` lines of a process's stderr."""
    text = stderr.decode("utf-8", "replace") if isinstance(stderr, bytes) else stderr
    return "\n".join(text.strip().splitlines()[-n:])


def _exec(
    tool: str, args: Sequence[str], timeout: float | None, path: Path | str
) -> subprocess.CompletedProcess:
    """Run ``tool`` with staged inputs, capturing stdout/stderr as bytes.

    A thread in a :func:`child_scope` registers the child there, as :func:`run` does (#470).

    Raises:
        FFmpegError: If the process runs longer than ``timeout`` seconds. The exit
            code is not checked; callers decide what counts as failure.
        KeyboardInterrupt: In a :class:`ChildScope` that is cancelled before the child
            starts or by the time it ends.
    """
    cmd = _command(tool, args)
    logger.debug("exec: %s", subprocess.list2cmdline(cmd))
    scope: ChildScope | None = getattr(_SCOPE, "current", None)
    return _exec_scoped(scope, cmd, timeout, tool, path)


def _exec_scoped(
    scope: ChildScope | None, cmd: list[str], timeout: float | None, tool: str, path: Path | str
) -> subprocess.CompletedProcess:
    """:func:`_exec`: the child is registered in ``scope`` (if any) and read in steps by
    :func:`_communicate`, so Ctrl+C is seen on Windows too."""
    held: list[subprocess.Popen] = []
    try:
        proc = _spawn(cmd, scope, held=held, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        # it writes nothing: no grace after Ctrl+C, it is killed at once
        stdout, stderr = _communicate(
            proc, scope, timeout, tool, f" on {path}", grace=0.0, held=held
        )
    except BaseException as err:
        _stop_held(held, scope, err, grace=0.0)
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def _hw_passes(
    hwaccel: HwAccel, fallback_cpu: bool, path: Path | str
) -> tuple[HwDecoder | None, ...]:
    """Decode passes to try: the GPU pass, then the CPU (``None``) if ``fallback_cpu``."""
    if hwaccel not in (None, "auto"):
        raise ValueError(f"unsupported hwaccel {hwaccel!r} (expected 'auto' or None)")
    if hwaccel is None:
        return (None,)
    dec = decoder_for(path)
    if dec is None:
        return (None,)
    # VAAPI frames stay on the GPU, where ffmpeg does not turn a rotated picture upright
    if dec.kind == "vaapi" and display_turned(path):
        return (None,)
    return (dec, None) if fallback_cpu else (dec,)


def gpu_pass_for(path: Path | str) -> HwDecoder | None:
    """The GPU decoder a decode of ``path`` with ``hwaccel="auto"`` uses (:func:`decode_raw`,
    :func:`grab_images`): :func:`decoder_for`, but never VAAPI for a source with a display
    rotation. None: the CPU."""
    return _hw_passes("auto", False, path)[0]


# ----------------------------------------------------------------- ffprobe
def ffprobe_args(
    path: Path | str,
    *,
    entries: str | None = None,
    streams: str | None = None,
    show_format: bool = False,
    show_streams: bool = False,
    options: Sequence[str] = (),
) -> list[str]:
    """ffprobe arguments (without the executable) for :func:`ffprobe_json`.

    The input is passed as ``-i <path>`` (ffprobe accepts it) so that
    :func:`stage_inputs` redirects it like any ffmpeg input.
    """
    args = ["-v", "error"]
    if streams is not None:
        args += ["-select_streams", streams]
    args += list(options)
    if entries is not None:
        args += ["-show_entries", entries]
    if show_format:
        args.append("-show_format")
    if show_streams:
        args.append("-show_streams")
    return [*args, "-of", "json", "-i", str(path)]


def ffprobe_json(
    path: Path | str,
    *,
    entries: str | None = None,
    streams: str | None = None,
    show_format: bool = False,
    show_streams: bool = False,
    options: Sequence[str] = (),
    timeout: float | None = FFPROBE_TIMEOUT_S,
) -> dict[str, Any]:
    """Run ffprobe on ``path`` (its staged copy if any) and return the parsed JSON.

    Args:
        path: Media file.
        entries: ``-show_entries`` spec, e.g. ``"stream=width,height"`` or
            ``"frame=pts_time"``.
        streams: ``-select_streams`` spec, e.g. ``"v:0"``.
        show_format: Add ``-show_format``.
        show_streams: Add ``-show_streams``.
        options: Extra ffprobe options, e.g. ``("-read_intervals", "%+12")``.
        timeout: Seconds before ffprobe is killed (:data:`FFPROBE_TIMEOUT_S`; None: never).

    Raises:
        FFmpegError: If ffprobe fails, times out or prints invalid JSON.
    """
    args = ffprobe_args(
        path,
        entries=entries,
        streams=streams,
        show_format=show_format,
        show_streams=show_streams,
        options=options,
    )
    proc = _exec("ffprobe", args, timeout, path)
    if proc.returncode != 0:
        raise FFmpegError(
            f"ffprobe failed on {path} (exit {exit_code(proc.returncode)}):\n{_tail(proc.stderr)}"
        )
    try:  # decoded leniently, as run() always has (tags may hold invalid UTF-8)
        return json.loads(proc.stdout.decode("utf-8", "replace") or "{}")
    except ValueError as err:
        raise FFmpegError(f"ffprobe printed invalid JSON for {path}: {err}") from err


# ----------------------------------------------------------------- raw video
def decode_raw_args(
    path: Path | str,
    *,
    hw: HwDecoder | None,
    vf: str | None = None,
    vf_cuda: str | None = None,
    pix_fmt: PixFmt = "rgb24",
    start: float | None = None,
    duration: float | None = None,
    keyframes_only: bool = False,
    pts: bool = False,
) -> list[str]:
    """ffmpeg arguments (without the executable) for one :func:`decode_raw` pass.

    ``hw`` adds that decoder's input options (``None`` = CPU). On CUDA with ``vf_cuda`` the frames
    also stay on the GPU and ``vf_cuda`` replaces ``vf``; VAAPI frames are downloaded before ``vf``.
    ``start`` seeks by :func:`picture_seek`; with ``keyframes_only`` by :func:`key_read`, as
    any key frame can be decoded where the seek lands. A read from the start of an MPEG-TS/PS
    puts its first frame at its time on the file's clock (:func:`picture_lead`, #1725).
    """
    args = ["-hide_banner", "-nostats", "-v", "info" if pts else "error"]
    skip, seek, head = ["-skip_frame", "nokey"] if keyframes_only else [], [], ""
    if start is not None and keyframes_only:
        skip, seek, head = key_read(path, start, pts)
    elif start is not None:
        seek, head = picture_seek(path, start)
    args += skip
    on_gpu = hw is not None and hw.kind == "cuda" and vf_cuda is not None
    if hw is not None:
        args += hw.input_args(keep_on_gpu=on_gpu)
    args += seek
    if not start and (lead := picture_lead(path, keyframes_only)):
        head = f"setpts=PTS-STARTPTS+{lead:.6f}/TB,"
    args += ["-i", str(path)]
    if duration is not None:
        args += ["-t", f"{duration:.3f}"]
    args += ["-an", "-sn", "-dn"]
    chain = vf_cuda if on_gpu else vf
    if head:
        chain = f"{head}{chain}" if chain else head[:-1]
    chain = gpu_chain(hw, chain)
    if pts:
        chain = f"{chain},showinfo" if chain else "showinfo"
    if chain:
        args += ["-vf", chain]
    if pts:
        args += ["-fps_mode", "passthrough"]  # exactly one showinfo line per written frame
    return [*args, "-pix_fmt", pix_fmt, "-f", "rawvideo", "-"]


class _StderrLog:
    """stderr of one decode pass, filled by that pass's reader thread.

    Each pass gets its own instance (passed to its thread as an argument), so a
    reader that outlives its pass (the join has a timeout) can never write into
    the next pass's state.
    """

    def __init__(self, pts: bool, lines: list[str] | None) -> None:
        self.pts = pts
        self.lines = lines
        self.times: list[float] = []
        self.interval = 0.0  # a frame's length (s) once known, for a missing showinfo line
        self._last: float | None = None  # the time returned for the previous frame
        self.tail: deque[str] = deque(maxlen=20)
        self.cond = threading.Condition()

    def read(self, stream: Any) -> None:
        """Consume ``stream`` (lines of bytes) until EOF, close it (nothing else reads it), then
        post an end marker."""
        for raw in stream:
            m = _PTS_RE.search(raw) if self.pts else None
            with self.cond:
                if m and b"showinfo" in raw.lower():
                    self.times.append(float(m.group(1)))
                else:
                    line = raw.decode("utf-8", "replace").rstrip()
                    self.tail.append(line)
                    if self.lines is not None:
                        self.lines.append(line)
                self.cond.notify_all()
        stream.close()
        with self.cond:
            self.times.append(float("nan"))  # end marker
            self.cond.notify_all()

    def pts_time(self, k: int) -> float:
        """Presentation time of output frame ``k`` (waits for its showinfo line)."""
        with self.cond:
            self.cond.wait_for(lambda: len(self.times) > k, timeout=_PTS_WAIT_S)
            t = self.times[k] if len(self.times) > k else float("nan")
        if np.isfinite(t):
            if self._last is not None and t > self._last:
                self.interval = t - self._last
            self._last = t
            return t
        # No showinfo line (should not happen): the previous time plus a frame, so the frame
        # is kept and stays in order; a frame index is not a time.
        guess = 0.0 if self._last is None else self._last + (self.interval or 1 / 30)
        logger.warning("No presentation time for decoded frame %d; assuming %.3fs", k, guess)
        self._last = guess
        return guess

    def text(self) -> str:
        """The last stderr lines (``showinfo`` excluded)."""
        return "\n".join(self.tail)


class _CancelWatch:
    """Kill a decode pass's process as soon as ``cancel`` is set (checked every
    :data:`CANCEL_POLL_S`), so a stalled ffmpeg dies at once instead of at the consumer's
    next frame. :attr:`fired` tells the pass that the kill was its own."""

    def __init__(self, proc: Any, cancel: threading.Event) -> None:
        self.fired = False
        self._proc = proc
        self._cancel = cancel
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._done.is_set():
            if self._cancel.wait(CANCEL_POLL_S):
                if not self._done.is_set() and self._proc.poll() is None:
                    self.fired = True
                    self._proc.kill()
                return

    def finish(self) -> None:
        """The pass is over: stop watching."""
        self._done.set()


CANCEL_POLL_S = 0.1


class _Deadline:
    """Kill a decode pass's process ``timeout`` wall-clock seconds after it started.

    The kill (and :attr:`expired`) happens only if the pass is still running:
    not after :meth:`finish` (end of output or early stop) and not once the
    process has exited, so a timer firing just after a complete decode is a no-op.
    """

    def __init__(self, proc: Any, timeout: float) -> None:
        self.expired = False
        self._proc = proc
        self._done = False
        self._lock = threading.Lock()
        self._timer = threading.Timer(timeout, self._fire)
        self._timer.daemon = True
        self._timer.start()

    def _fire(self) -> None:
        with self._lock:
            if self._done or self._proc.poll() is not None:
                return
            self.expired = True
        self._proc.kill()

    def finish(self) -> None:
        """The pass is over: cancel the timer (a late firing does nothing)."""
        with self._lock:
            self._done = True
        self._timer.cancel()


def decode_raw(
    path: Path | str,
    *,
    size: tuple[int, int],
    vf: str | None = None,
    vf_cuda: str | None = None,
    pix_fmt: PixFmt = "rgb24",
    start: float | None = None,
    duration: float | None = None,
    stamp_fps: float | None = None,
    keyframes_only: bool = False,
    pts: bool = False,
    hwaccel: HwAccel = "auto",
    fallback_cpu: bool = True,
    stderr_lines: list[str] | None = None,
    timeout: float | None = None,
    isolate: bool = False,
    cancel: threading.Event | None = None,
    exit_codes: list[int] | None = None,
) -> Generator[tuple[float, np.ndarray]]:
    """Stream decoded frames of ``path`` (its staged copy if any) as raw arrays.

    One sequential ffmpeg pass writes ``rawvideo`` to a pipe; frames are yielded
    as they arrive. A GPU pass (``hwaccel="auto"``) decodes first; if it
    yields no frames at all and ``fallback_cpu`` is set, a CPU pass follows. Once
    a pass has yielded a frame it is final (its exit code is not checked).

    Args:
        path: Media file.
        size: ``(width, height)`` of the frames the filter chain outputs.
        vf: Filter chain; it must output ``size`` (scale, fps, crop etc. stay in
            the caller's order).
        vf_cuda: Filter chain for the CUDA pass with frames kept on the GPU
            (``-hwaccel_output_format cuda``), e.g.
            ``"scale_cuda=W:H:format=nv12,hwdownload,format=nv12,..."``. ``None`` uses ``vf``
            on the CUDA pass too (ffmpeg downloads the frames), as does a source with a display
            rotation: ffmpeg turns only frames in memory upright (VAAPI is then not used).
        pix_fmt: Output pixel format (``-pix_fmt``): ``rgb24``, ``bgr24`` or ``gray``.
        start: Input seek (``-ss`` before ``-i``) in seconds; ``None`` = no seek. In an
            MPEG-TS/PS from the key frame before it (:func:`picture_seek`); with
            ``keyframes_only`` by :func:`key_read`.
        duration: Decode this many seconds (``-t``); ``None`` = to the end.
        stamp_fps: Rate the chain outputs, used only for timestamps (it adds no
            filter): frame ``k`` is stamped ``start + k / stamp_fps``. Ignored
            with ``pts``; without either, frame ``k`` is stamped ``k``. In an MPEG-TS/PS a
            ``start`` before its first frame counts from that frame (:func:`picture_lead`).
        keyframes_only: Decode keyframes only (``-skip_frame nokey``).
        pts: Stamp frames with their presentation time (``showinfo`` is appended
            to the chain and frames pass through without duplication).
        hwaccel: ``"auto"`` (the probed GPU decoder, else the CPU) or ``None`` (CPU only).
        fallback_cpu: Retry on the CPU when the GPU pass yields nothing.
        stderr_lines: If given, ffmpeg's stderr lines (``showinfo`` excluded) are
            appended to it as they arrive.
        timeout: Wall-clock seconds per pass, including the time the consumer
            spends between frames, before ffmpeg is killed. Frames already
            yielded are followed by :class:`FFmpegError`. A pass whose output
            already ended (or whose process exited) never times out.
        isolate: Start ffmpeg in its own process group (Windows; also in a job object
            that ends it with Python) or session (POSIX), without stdin, so Ctrl+C does
            not stop it: for a decode in a background thread, whose owner stops it by
            closing the generator (ffmpeg is killed) instead of reading a cut-short pass.
        cancel: Kill ffmpeg as soon as this is set (a watcher thread), even while the
            consumer is busy or ffmpeg stalls; the pass then ends like a short one.
        exit_codes: If given, a pass's non-zero exit code is appended when the decode did
            not cause it (no early stop, timeout or ``cancel``): ffmpeg was stopped from
            outside, e.g. by a console Ctrl+Break, which reaches every process group.

    Yields:
        ``(t, frame)``: ``frame`` is a read-only ``uint8`` array of shape
        ``(height, width, 3)`` (``(height, width)`` for ``gray``).

    In a :func:`child_scope` each pass's ffmpeg is registered there, as in :func:`run` (#470).

    Raises:
        FFmpegError: If the last pass yields no frames, or a pass times out.
        ValueError: For an unknown ``pix_fmt`` or ``hwaccel``.
        KeyboardInterrupt: In a :class:`ChildScope` that is cancelled before a pass starts or
            by the time it ends.
    """
    if pix_fmt not in PIX_CHANNELS:
        raise ValueError(f"unsupported pix_fmt {pix_fmt!r} (expected one of {list(PIX_CHANNELS)})")
    passes = _hw_passes(hwaccel, fallback_cpu, path)
    if vf_cuda is not None and passes[0] is not None and display_turned(path):
        vf_cuda = None  # frames kept on the GPU are not turned upright: download them
    width, height = size
    channels = PIX_CHANNELS[pix_fmt]
    shape = (height, width, channels) if channels > 1 else (height, width)
    frame_bytes = width * height * channels
    # A seek before the first frame of an MPEG-TS/PS starts with that frame; a read from the
    # start has the frames before it filled with it, as in any container (#1725)
    lead = picture_lead(path, keyframes_only) if stamp_fps and not pts and start else 0.0
    t_base = max(start or 0.0, lead)
    scope: ChildScope | None = getattr(_SCOPE, "current", None)  # as in run() (#470)
    for i, hw in enumerate(passes):
        args = decode_raw_args(
            path,
            hw=hw,
            vf=vf,
            vf_cuda=vf_cuda,
            pix_fmt=pix_fmt,
            start=start,
            duration=duration,
            keyframes_only=keyframes_only,
            pts=pts,
        )
        cmd = _command("ffmpeg", args)
        logger.debug("exec: %s", subprocess.list2cmdline(cmd))
        log = _StderrLog(pts, stderr_lines)
        held: list[subprocess.Popen] = []
        reading: list[Any] = []
        deadline: _Deadline | None = None
        watch: _CancelWatch | None = None
        stopped = False  # killed here because the consumer stopped early
        ended = False  # ffmpeg closed its output
        k = 0
        try:
            proc = _spawn(
                cmd,
                scope,
                isolate=isolate,
                held=held,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=frame_bytes * 4,
            )
            reading.append(proc.stderr)  # before its reader exists: never closed under it
            reader = threading.Thread(target=log.read, args=(proc.stderr,), daemon=True)
            reader.start()
            assert proc.stdout is not None  # stdout=PIPE
            deadline = _Deadline(proc, timeout) if timeout is not None else None
            watch = _CancelWatch(proc, cancel) if cancel is not None else None
        except BaseException as err:  # before the read: killed at once, as an early stop
            _stop_held(held, scope, err, grace=0.0, reading=reading)
            if deadline is not None:
                deadline.finish()
            if watch is not None:
                watch.finish()
            raise
        try:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    ended = True
                    break
                t = log.pts_time(k) if pts else (t_base + k / stamp_fps if stamp_fps else float(k))
                yield t, np.frombuffer(buf, np.uint8).reshape(shape)
                k += 1
        finally:
            if deadline is not None:
                deadline.finish()  # output ended or the consumer stopped: no timeout now
            if watch is not None:
                watch.finish()
            if ended and exit_codes is not None:  # let it exit by itself: its code counts
                with suppress(subprocess.TimeoutExpired):
                    proc.wait(procs.SOFT_STOP_S)
            proc.stdout.close()
            if proc.poll() is None:
                stopped = True
                proc.kill()  # the consumer stopped early
            proc.wait()
            reader.join(timeout=5)
            if scope is not None:
                scope.discard(proc)
        if scope is not None:
            scope.check()  # stopped from outside: not a short pass
        ours = stopped or (watch is not None and watch.fired) or bool(deadline and deadline.expired)
        if exit_codes is not None and proc.returncode != 0 and not ours:
            exit_codes.append(proc.returncode)
        if deadline is not None and deadline.expired:
            raise FFmpegError(
                f"ffmpeg timed out after {timeout:g}s decoding {path} (hw={hw}):\n{log.text()}"
            )
        if k:
            return
        if i + 1 < len(passes):
            logger.debug("decode of %s (hw=%s) produced no frames: %s", path, hw, log.text())
            continue
        if scope is not None and scope.wait_cancelled(STOP_GRACE_S):
            raise KeyboardInterrupt  # ffmpeg got the Ctrl+C before the scope was cancelled
        raise FFmpegError(f"ffmpeg decoded no frames from {path} (hw={hw}):\n{log.text()}")


# ----------------------------------------------------------------- stills
def _split_jpegs(data: bytes) -> list[bytes]:
    """Split concatenated JPEGs (an ``image2pipe`` stream) at their SOI/EOI markers.

    A trailing image without an end marker (truncated output) is dropped.
    """
    images, pos = [], 0
    while (a := data.find(b"\xff\xd8", pos)) != -1:
        b = data.find(b"\xff\xd9", a)
        if b == -1:
            break
        images.append(data[a : b + 2])
        pos = b + 2
    return images


def grab_images_args(
    path: Path | str,
    start: float,
    *,
    hw: HwDecoder | None = None,
    count: int = 1,
    duration: float | None = None,
    fps: float | str | None = None,
    width: int | None = None,
    height: int | None = None,
    fmt: ImageFormat = "jpeg",
    quality: int | None = None,
    color: str = "",
    keyframe: bool = False,
) -> list[str]:
    """ffmpeg arguments (without the executable) for one :func:`grab_images` pass."""
    if (width is None) == (height is None):
        raise ValueError("give exactly one of width / height")
    if fmt not in ("jpeg", "png"):
        raise ValueError(f"unsupported image format {fmt!r}")
    scale = f"scale={width}:-2" if width is not None else f"scale=-2:{height}"
    if color:
        scale = f"{scale},{color}"
    args = ["-hide_banner", "-v", "error"]
    if hw is not None:
        args += hw.input_args()
    seek, head = picture_seek(path, start, keyframe)  # with keyframe: the one at or before
    args += [*seek, "-i", str(path)]
    if duration is not None:
        args += ["-t", f"{duration:.3f}"]
    chain = head + (f"fps={fps},{scale}" if fps is not None else scale)
    args += ["-an", "-sn", "-vf", gpu_chain(hw, chain)]
    if keyframe:  # that keyframe has a negative timestamp: the default fps mode drops it
        args += ["-fps_mode", "passthrough"]
    args += ["-frames:v", str(count)]
    if fmt == "jpeg":
        args += ["-c:v", "mjpeg"]
        if quality is not None:
            args += ["-q:v", str(quality)]
    else:
        args += ["-c:v", "png"]
    return [*args, "-f", "image2pipe", "-"]


def grab_images(
    path: Path | str,
    start: float,
    *,
    count: int = 1,
    duration: float | None = None,
    fps: float | str | None = None,
    width: int | None = None,
    height: int | None = None,
    fmt: ImageFormat = "jpeg",
    quality: int | None = None,
    hwaccel: HwAccel = None,
    fallback_cpu: bool = True,
    timeout: float | None = None,
    color: str = "",
    keyframe: bool = False,
) -> list[bytes]:
    """Encoded stills from ``path`` (its staged copy if any), after one input seek.

    Args:
        path: Media file.
        start: Input seek (``-ss`` before ``-i``) in seconds (3 decimals); in an MPEG-TS/PS
            from the key frame before it (:func:`picture_seek`).
        count: At most this many images (``-frames:v``).
        duration: Read only this many seconds after ``start`` (``-t``).
        fps: Rate of an ``fps`` filter placed before the scale, e.g. ``"1/0.5"``
            (one image every 0.5 s) or ``"6/12.000"``. ``None`` takes consecutive
            frames (use ``count=1`` for a single still).
        width: Scale to this width (the height keeps the aspect, rounded even).
        height: Scale to this height (the width keeps the aspect, rounded even).
            Give exactly one of ``width`` / ``height``.
        fmt: ``"jpeg"`` (mjpeg) or ``"png"`` (``count`` must be 1).
        quality: JPEG ``-q:v`` (2 = best .. 31); ``None`` = encoder default.
        hwaccel: ``"auto"`` (the probed GPU decoder first) or ``None`` = CPU only. VAAPI is
            not used for a source with a display rotation (its frames would stay unturned).
        fallback_cpu: Retry on the CPU when the GPU pass returns no image.
        timeout: Seconds per pass before ffmpeg is killed.
        color: Filters placed after the scale, e.g. :func:`~cutpoint.encode.sdr_filter`'s
            tone map of an HDR source ("" = none).
        keyframe: Decode only the keyframe at or before ``start`` (``-skip_frame nokey
            -noaccurate_seek``, kept by ``-fps_mode passthrough``): no decode from that
            keyframe up to ``start``, but the still is up to one keyframe interval early. In
            an MPEG-TS/PS of a codec outside :data:`NOKEY_CODECS` (MPEG-2, ...) the frame at
            ``start``, as without it (:func:`picture_seek`).

    Returns:
        The encoded images in time order (at least one; the exit code is not
        checked once ffmpeg produced an image).

    Raises:
        FFmpegError: If no image was produced or ffmpeg timed out.
        ValueError: For bad ``width`` / ``height`` / ``fmt`` / ``count`` combinations.
    """
    if fmt == "png" and count != 1:
        raise ValueError("png grabs support count=1 only")
    passes = _hw_passes(hwaccel, fallback_cpu, path)
    err = b""
    for hw in passes:
        args = grab_images_args(
            path,
            start,
            hw=hw,
            count=count,
            duration=duration,
            fps=fps,
            width=width,
            height=height,
            fmt=fmt,
            quality=quality,
            color=color,
            keyframe=keyframe,
        )
        proc = _exec("ffmpeg", args, timeout, path)
        if fmt == "jpeg":
            images = _split_jpegs(proc.stdout)
        else:
            images = [proc.stdout] if proc.stdout else []
        if images:
            return images
        err = proc.stderr
        logger.debug("image grab of %s (hw=%s) failed: %s", path, hw, _tail(err, 3))
    raise FFmpegError(f"No image decoded at {start:.2f}s of {path}:\n{_tail(err)}")


# ----------------------------------------------------------------- audio
def decode_pcm_args(
    path: Path | str,
    *,
    sr: int,
    start: float | None = None,
    duration: float | None = None,
    tracks: Sequence[int] | None = None,
    video: bool = False,
) -> list[str]:
    """ffmpeg arguments (without the executable) for :func:`decode_pcm`; the samples are on
    the container's clock (:data:`AUDIO_CLOCK`), as in the analysis WAV (#1290). ``video``:
    also read the video and discard it (:func:`video_clock_args`, MPEG-TS/PS); such a read
    from the file's start is not seeked (:func:`_seek_from`: the sound came 2 s late from a
    4 fps one)."""
    args = ["-hide_banner", "-v", "error"]
    if start is not None:
        args += _seek_from(start) if video else ["-ss", f"{start:.3f}"]
    args += ["-i", str(path)]
    if duration is not None:
        args += ["-t", f"{duration:.3f}"]
    args.append("-vn")
    args += _map_tracks(tracks) if tracks is not None else ["-af", AUDIO_CLOCK]
    args += ["-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    return [*args, *video_clock_args(duration)] if video else args


def decode_pcm(
    path: Path | str,
    *,
    sr: int,
    start: float | None = None,
    duration: float | None = None,
    timeout: float | None = None,
    tracks: Sequence[int] | None = None,
    video: bool = False,
) -> np.ndarray:
    """Decode the audio of ``path`` (its staged copy if any) to 16-bit PCM.

    Args:
        path: Media file.
        sr: Output sample rate (Hz).
        start: Input seek (``-ss`` before ``-i``) in seconds; ``None`` = no seek.
        duration: Decode this many seconds (``-t``); ``None`` = to the end.
        timeout: Seconds before ffmpeg is killed.
        tracks: Audio track indices to mix (one is mapped directly); ``None`` leaves the
            choice to ffmpeg's default stream selection.
        video: Also read the video stream and discard it, so the samples of an MPEG-TS/PS
            keep the delay of audio that starts after the video (:func:`ts_clock`, #1064).

    Returns:
        Read-only ``int16`` samples (1-D); ``pcm_float`` turns them into -1..1 floats.

    Raises:
        FFmpegError: If ffmpeg exits non-zero or times out.
    """
    args = decode_pcm_args(
        path,
        sr=sr,
        start=start,
        duration=duration,
        tracks=tracks,
        video=video,
    )
    proc = _exec("ffmpeg", args, timeout, path)
    if proc.returncode != 0:
        code = exit_code(proc.returncode)
        raise FFmpegError(
            f"ffmpeg audio decode of {path} failed (exit {code}):\n{_tail(proc.stderr)}"
        )
    data = proc.stdout
    return np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2")


def decode_tracks(
    path: Path | str,
    streams: int,
    *,
    sr: int,
    start: float,
    duration: float,
    timeout: float | None = None,
) -> np.ndarray:
    """Decode the first ``streams`` audio tracks of ``path`` side by side, each downmixed to mono.
    From the sound files when the source has them (:func:`cutpoint.sound.read_window`, #1978):
    only the window is read, also after a track's end (#1969).

    Returns:
        ``int16`` samples of shape ``(streams, samples)``, one row per track, ``duration`` long:
        a track is 0 before its start and after its end.

    Raises:
        FFmpegError: If ffmpeg exits non-zero or times out.
    """
    from cutpoint import sound  # noqa: PLC0415 - it imports this module

    clocked = sound.for_windows(Path(path))
    if clocked is not None and streams <= len(clocked.files.tracks):
        try:
            return sound.pcm16(sound.read_window(clocked, range(streams), start, duration, sr))
        except OSError as err:  # the files went meanwhile (a cache cap, another run): ffmpeg
            logger.debug("sound files of %s not read (%s); reading with ffmpeg", path, err)
    # Each track goes on the container's clock first: ``amerge`` lines its inputs up by sample
    # count, so a track that starts later would be compared shifted (#1761). Each is padded to
    # ``duration`` too, as ``amerge`` stops at the end of the shortest one (#1889).
    clocks, _ = clocked_tracks(range(streams))
    rows = "".join(
        f"[ck0_{i}]aformat=sample_fmts=s16:sample_rates={sr}:channel_layouts=mono,apad[t{i}];"
        for i in range(streams)
    )
    merge = "".join(f"[t{i}]" for i in range(streams)) + f"amerge=inputs={streams}[a]"
    args = ["-hide_banner", "-v", "error", "-ss", f"{start:.3f}", "-i", str(path)]
    graph = clocks + rows + merge
    args += ["-t", f"{duration:.3f}", "-vn", "-filter_complex", graph, "-map", "[a]"]
    proc = _exec("ffmpeg", [*args, "-f", "s16le", "-"], timeout, path)
    if proc.returncode != 0:
        code = exit_code(proc.returncode)
        raise FFmpegError(
            f"ffmpeg track decode of {path} failed (exit {code}):\n{_tail(proc.stderr)}"
        )
    data = proc.stdout
    frames = len(data) // (2 * streams)
    pcm = np.frombuffer(data[: frames * 2 * streams], dtype="<i2")
    return pcm.reshape(frames, streams).T


def pcm_float(pcm: bytes | np.ndarray) -> np.ndarray:
    """16-bit little-endian PCM (bytes or :func:`decode_pcm` samples) as float32 in -1..1."""
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
