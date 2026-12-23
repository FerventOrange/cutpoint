"""Child ``cutpoint`` jobs of ``cutpoint ui`` and their progress."""

from __future__ import annotations

import contextlib
import json
import math
import re
import secrets
import subprocess
import threading
from collections import deque
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from cutpoint import folders, jsonout, procs, runstate
from cutpoint.ui.common import (
    BUSY_TEXT,
    CLIPS_BUSY_TEXT,
    EXPORT_BUSY_TEXT,
    MAX_JOBS,
    MAX_LOG_LINES,
    OTHER_BUSY_TEXT,
    PROGRESS_LINE,
    STEP_STATES,
    bad,
    finite_number,
    logger,
    number_in,
    spawn,
)


# --------------------------------------------------------------------------- jobs
def parse_progress(line: str) -> dict[str, Any] | None:
    """The step update a ``PROGRESS {...}`` output line carries, or None for any other line.

    A line that starts like one but is not a valid update (bad JSON, missing or wrong fields) is
    None as well, so it stays in the log as text.
    """
    m = PROGRESS_LINE.fullmatch(line.strip())
    if not m:
        return None
    try:
        raw = json.loads(m.group(1))
    except (ValueError, RecursionError):  # RecursionError: nested too deeply
        return None
    if not isinstance(raw, dict):
        return None
    step, index, label, state = (raw.get(k) for k in ("step", "index", "label", "state"))
    total, pct, detail = raw.get("total"), raw.get("pct"), raw.get("detail")
    if (
        not isinstance(step, str)
        or not step
        or number_in(index, -math.inf, integer=True) is None
        or state not in STEP_STATES
    ):
        return None
    pct = finite_number(pct)
    return {
        "step": step,
        "index": index,
        "total": number_in(total, -math.inf, integer=True),
        "label": label if isinstance(label, str) and label else step,
        "state": state,
        "pct": None if pct is None else min(100.0, max(0.0, pct)),
        "detail": detail if isinstance(detail, str) and detail else None,
    }


def parse_result(line: str) -> dict[str, Any] | None:
    """The ``--json`` envelope (:mod:`cutpoint.jsonout`) an output line carries, else None.

    The envelope is one JSON object on stdout; jobs merge stdout into their output."""
    text = line.strip()
    if not text.startswith("{"):
        return None
    try:
        raw = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if (
        not isinstance(raw, dict)
        or raw.get("schema") != jsonout.SCHEMA
        or not isinstance(raw.get("ok"), bool)
        or not isinstance(raw.get("outputs"), dict)
    ):
        return None
    return raw


MAX_WARNINGS = 20  # a run can warn per clip: the page gets the first ones and the count of the rest
MAX_WARNING_CHARS = 1000  # a message's length the page gets; a longer one ends in "…"
MAX_WARNING_FILES = 10  # files per warning the page gets, and the count of the rest


def sendable(text: str) -> str:
    """``text`` with each lone surrogate replaced by U+FFFD, every other character kept: a file
    name that is not valid UTF-8 reaches the server as one (the CLI's JSON writes it as a
    ``\\udcXX`` escape) and would fail the JSON reply (UnicodeEncodeError, a 500)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return text


def _sendable_all(value: Any) -> Any:
    """``value`` with :func:`sendable` text throughout its lists and dict values."""
    if isinstance(value, str):
        return sendable(value)
    if isinstance(value, list):
        return [_sendable_all(v) for v in value]
    if isinstance(value, dict):
        return {k: _sendable_all(v) for k, v in value.items()}
    return value


def result_warnings(result: dict[str, Any] | None) -> tuple[list[dict[str, Any]], int]:
    """The envelope's warnings as the page shows them, in the CLI's order: each ``{code,
    message, files}`` once (a repeat adds its other files to the first), its message as the CLI
    wrote it (:func:`sendable`, shortened past :data:`MAX_WARNING_CHARS`), at most
    :data:`MAX_WARNING_FILES` files plus ``files_more`` when there were more; at most
    :data:`MAX_WARNINGS`, with the count of the rest. An entry that is not a dict or has no
    text message is left out; a code or file that is not text is dropped."""
    kept: dict[tuple[str, str], list[str]] = {}  # (code, message): its files, in order
    raw = (result or {}).get("warnings")
    for w in raw if isinstance(raw, list) else []:
        msg = w.get("message") if isinstance(w, dict) else None
        if not isinstance(msg, str) or not msg.strip():
            continue
        code = w.get("code")
        code = sendable(code) if isinstance(code, str) else ""
        files = w.get("files")
        files = (
            [sendable(f) for f in files if isinstance(f, str)] if isinstance(files, list) else []
        )
        have = kept.setdefault((code, sendable(msg)), [])
        have.extend(f for f in dict.fromkeys(files) if f not in have)
    out: list[dict[str, Any]] = []
    for (code, msg), files in list(kept.items())[:MAX_WARNINGS]:
        if len(msg) > MAX_WARNING_CHARS:
            msg = msg[: MAX_WARNING_CHARS - 1] + "…"
        item: dict[str, Any] = {
            "code": code,
            "message": msg,
            "files": [f[:MAX_WARNING_CHARS] for f in files[:MAX_WARNING_FILES]],
        }
        if len(files) > MAX_WARNING_FILES:
            item["files_more"] = len(files) - MAX_WARNING_FILES
        out.append(item)
    return out, max(0, len(kept) - MAX_WARNINGS)


_LOCK_FILE = re.compile(r"\.(.+)\.cutpoint-lock")  # folders.lock_path: .<name>.cutpoint-lock
_ANALYSIS_COMMANDS = frozenset({"analyze", "edit", "events", "crashes", "profile", "360 analyze"})
_FOLDER_ONLY = frozenset({"assemble", "extend"})  # jobs whose commands hold no project run lock


def _clips_lock_held(p: Path) -> bool:
    """A run holds a lock in ``p`` other than its run lock: one of its clips folders' (or the
    temporary clips of ``assemble <project>``)."""
    try:
        names = [e.name for e in p.iterdir()]
    except OSError:
        return False
    return any(
        (m := _LOCK_FILE.fullmatch(n)) is not None
        and m.group(1) != runstate.LOCK_NAME
        and folders.lock_held(p / m.group(1))
        for n in names
    )


def busy_text(p: Path | None, action: str) -> str:
    """What a job ``action`` on project ``p`` that stopped with ``folder_busy`` says: the run
    that holds the lock, as the project's files tell it. The run lock is named from
    ``progress.json`` while it reads running (analysis or export); a clips folder's lock is
    an export or join; anything else (``rerank``, no record) is another run. ``assemble`` and
    ``extend`` take no run lock, so only a clips folder's lock can have stopped them."""
    if p is None:
        return OTHER_BUSY_TEXT
    if action not in _FOLDER_ONLY and folders.lock_held(p / runstate.LOCK_NAME):
        rec = runstate.read(p) or {}
        if rec.get("status") == "running":
            if rec.get("command") in _ANALYSIS_COMMANDS:
                return BUSY_TEXT
            if rec.get("command") == "clips":
                return EXPORT_BUSY_TEXT
        return OTHER_BUSY_TEXT
    return CLIPS_BUSY_TEXT if _clips_lock_held(p) else OTHER_BUSY_TEXT


class Job:
    """One child process and what it said."""

    def __init__(
        self,
        project_id: str,
        action: str,
        plan: list[dict[str, str]] | None = None,
        cwd: Path | None = None,
    ) -> None:
        self.id = secrets.token_hex(6)
        self.project_id = project_id
        self.action = action
        self.plan = plan  # the steps the command will report (``{step, label}``), if known
        self.cwd = cwd  # the folder its commands run in (the projects folder)
        self.result: dict[str, Any] | None = None  # its command's ``--json`` envelope
        self.error_code: str | None = None  # the envelope's ``error.code`` of a failed job
        self.status = "running"
        self.logs: deque[str] = deque(maxlen=MAX_LOG_LINES)
        self.logged = 0  # lines ever added to ``logs`` (it drops the oldest past its size)
        # Latest update per step (``parse_progress``), keyed by step: the CLI's PROGRESS lines.
        self.steps: dict[str, dict[str, Any]] = {}
        self.steps_total: int | None = None
        self.error: str | None = None
        self.started = datetime.now().isoformat(timespec="seconds")
        self.proc: subprocess.Popen[str] | None = None
        self.cancelled = False
        self.done = threading.Event()

    def add_output(self, line: str) -> None:
        """One output line: a step update goes to the steps, the ``--json`` envelope to
        ``result``, any other text to the log."""
        step = parse_progress(line)
        if step is None and (result := parse_result(line)) is not None:
            self.result = result
            return
        if step is None:
            if line.strip():
                self.logs.append(line.rstrip())
                self.logged += 1
            return
        total = step.pop("total")
        if total is not None:
            self.steps_total = total
        self.steps[step["step"]] = step  # replaced, never changed in place: ``view`` copies it

    def note(self, level: str, message: str) -> None:
        """A log line of the server's own, in the CLI's ``HH:MM:SS LEVEL message`` form."""
        self.logs.append(f"{datetime.now():%H:%M:%S} {level} {message}")
        self.logged += 1

    def drop_lines(self, text: str) -> None:
        """Take the log lines holding ``text`` out of the log."""
        self.logs = deque((ln for ln in self.logs if text not in ln), maxlen=MAX_LOG_LINES)

    def interrupt_steps(self) -> None:
        """The job failed or was stopped: a step still running will not finish."""
        for name, step in list(self.steps.items()):
            if step["state"] == "running":
                self.steps[name] = {**step, "state": "interrupted"}

    def view(self, logs: bool = True) -> dict[str, Any]:
        """The job as the page reads it; ``logs`` false leaves its log out."""
        # Ordered by the CLI's step index; a step sent again later keeps its place.
        steps = sorted(self.steps.values(), key=lambda s: s["index"])
        out: dict[str, Any] = {
            "id": self.id,
            "project_id": self.project_id,
            "action": self.action,
            # Cancelled but the watcher has not seen the exit yet (Windows can lag a poll or two).
            "status": "cancelling" if self.cancelled and self.status == "running" else self.status,
            **({"logs": list(self.logs)} if logs else {}),
            "progress": {"total": self.steps_total, "steps": steps},
            "started": self.started,
        }
        if self.plan:
            out["progress"]["plan"] = self.plan
        if self.error:
            out["error"] = self.error
        if self.error_code:
            out["error_code"] = self.error_code
        # clips, extend or a resumed export (#109): finished clips of a stopped export it kept
        taken = (self.result or {}).get("outputs", {}).get("taken_over")
        taken = number_in(taken, 1, integer=True)
        if taken is not None:
            out["taken_over"] = taken
        # with the log (only the jobs the page shows): the CLI's warnings, which it shows the user
        warnings, more = result_warnings(self.result) if logs else ([], 0)
        if warnings:
            out["warnings"] = warnings
            if more:
                out["warnings_more"] = more
        # the error, steps and log lines carry the CLI's text (its JSON, a server note of it) too
        return _sendable_all(out)


class Jobs:
    """At most one running job serverwide."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.jobs: dict[str, Job] = {}

    def start(
        self,
        project_id: str,
        action: str,
        args: list[str],
        on_success: Callable[[], None] | None = None,
        check: Callable[[], None] | None = None,
        plan: list[dict[str, str]] | None = None,
        before: Callable[[Job], list[str] | None] | None = None,
        *,
        cwd: Path | None = None,
        on_result: Callable[[Job], None] | None = None,
        on_end: Callable[[], None] | None = None,
        on_refused: Callable[[], None] | None = None,
    ) -> Job:
        """Start ``args`` as a job; ``check`` runs under the lock first and may refuse it.
        ``plan``: the steps it will report, shown as waiting before their first update.
        ``before``: runs in the job's thread first and returns a command to run ahead of
        ``args``, or None; that command failing (or ``before`` raising) only warns, then
        ``args`` runs. Cancel stops both. ``cwd``: the folder the commands run in.
        ``on_result``: runs after ``on_success``, given the job (its ``--json`` envelope in
        ``result``). ``on_end``: runs when the job ended, however it did (a failure is only
        logged).
        ``on_refused``: runs under the lock when the command could not be started, to put back
        what ``check`` changed."""
        with self.lock:
            if any(j.status == "running" for j in self.jobs.values()):
                raise bad("another job is already running", 409)
            if check:
                check()
            job = Job(project_id, action, plan, cwd)
            if before is None:
                try:
                    job.proc = self._popen(job, args)
                except OSError as err:
                    if on_refused:
                        with contextlib.suppress(OSError):
                            on_refused()
                    raise bad(f"could not start job: {err}", 500) from err
            for old in [k for k, j in self.jobs.items() if j.status != "running"][
                : max(0, len(self.jobs) + 1 - MAX_JOBS)
            ]:
                del self.jobs[old]
            self.jobs[job.id] = job
        threading.Thread(
            target=self._watch, args=(job, args, on_success, before, on_result, on_end), daemon=True
        ).start()
        return job

    @staticmethod
    def _popen(job: Job, args: list[str]) -> subprocess.Popen[str]:
        return spawn(args) if job.cwd is None else spawn(args, cwd=job.cwd)

    def _spawn(self, job: Job, args: list[str]) -> bool:
        """Start ``args`` as the job's process, unless it was cancelled; False if it was."""
        with self.lock:  # a Cancel either sees this process or stops the job before it starts
            if job.cancelled:
                return False
            job.proc = self._popen(job, args)
        return True

    @staticmethod
    def _follow(job: Job) -> int:
        """Read the job's process output into the job until it exits; its exit code."""
        proc = job.proc
        assert proc is not None and proc.stdout is not None
        for line in proc.stdout:
            try:
                job.add_output(line)
            except Exception:  # one odd line must not end the watcher: keep it as text
                logger.exception("job %s could not read an output line", job.id)
                job.logs.append(line.rstrip())
                job.logged += 1
        return proc.wait()

    def _first(self, job: Job, before: Callable[[Job], list[str] | None]) -> None:
        """Run the command ``before`` asks for ahead of the job's own; a failure only warns."""
        try:
            first = before(job)
        except Exception as err:
            logger.exception("job %s: the step before it failed", job.id)
            job.note("WARNING", f"skipped the step before {job.action}: {err}")
            return
        if first is None:
            return
        try:
            if not self._spawn(job, first):
                return
        except OSError as err:
            job.note("WARNING", f"could not start the step before {job.action}: {err}")
            return
        start = job.logged
        code = self._follow(job)
        with self.lock:
            job.proc = None  # exited: a Cancel from now on has nothing of it to stop
        if code != 0 and not job.cancelled:
            job.interrupt_steps()
            job.note("WARNING", f"the step before {job.action} failed (exit code {code})")
        elif code == 0 and job.logged > start:
            # e.g. 360 stitch exits 0 when the SDK failed on a recording: it logs an ERROR
            said = list(job.logs)[-(job.logged - start) :]
            if any(re.search(r"\bERROR\s", ln) for ln in said):
                job.note(
                    "WARNING",
                    f"the step before {job.action} reported errors: those recordings export "
                    "from the 360 preview",
                )

    def _watch(
        self,
        job: Job,
        args: list[str],
        on_success: Callable[[], None] | None,
        before: Callable[[Job], list[str] | None] | None = None,
        on_result: Callable[[Job], None] | None = None,
        on_end: Callable[[], None] | None = None,
    ) -> None:
        try:
            mark = 0  # the job's own error is an ERROR line of its own command
            if before is not None:
                self._first(job, before)
                mark = job.logged
                try:
                    started = self._spawn(job, args)
                except OSError as err:
                    job.error, job.status = f"could not start job: {err}", "failed"
                    return
                if not started:
                    job.interrupt_steps()
                    job.status = "cancelled"
                    return
            code = self._follow(job)
            if job.cancelled or code != 0:
                job.interrupt_steps()
            if job.cancelled:
                job.status = "cancelled"
            elif code != 0 and self._busy(job):
                job.status = "failed"
            elif code != 0:
                job.error, job.status = self._error_text(job, mark) or f"exit code {code}", "failed"
            else:
                try:
                    if on_success:
                        on_success()
                    if on_result:
                        on_result(job)
                    job.status = "completed"
                except HTTPException as err:  # a refused write: its message is the error
                    job.error, job.status = err.detail, "failed"
                except Exception as err:  # surfaced to the user as the job error
                    logger.exception("job %s post-processing failed", job.id)
                    job.error, job.status = str(err), "failed"
        except Exception as err:  # the watcher itself broke: never leave the job "running"
            logger.exception("job %s: watching it failed", job.id)
            job.error = job.error or f"the server stopped following the job: {err}"
            with self.lock:
                proc, job.proc = job.proc, None
            if proc is not None and proc.poll() is None:  # unread, it would block on its output
                with contextlib.suppress(Exception):
                    procs.kill_tree(proc)
        finally:
            if job.status == "running":  # also after a BaseException: the next job may start
                job.interrupt_steps()
                job.error = job.error or "the server stopped following the job"
                job.status = "failed"
            if on_end:
                try:
                    on_end()
                except Exception:
                    logger.exception("job %s: the cleanup after it failed", job.id)
            job.done.set()

    @staticmethod
    def _error_text(job: Job, mark: int) -> str | None:
        """Why the job's command failed: the first line of its ``--json`` envelope's
        ``error.message`` (an ffmpeg failure's message goes on with its stderr), else the last
        ERROR line it logged after line ``mark`` (a command that stopped before its envelope)."""
        err = (job.result or {}).get("error")
        message = err.get("message") if isinstance(err, dict) else None
        if isinstance(message, str) and (
            lines := [ln for ln in message.splitlines() if ln.strip()]
        ):
            return lines[0].strip()
        own = list(job.logs)[-(job.logged - mark) :] if job.logged > mark else []
        return next(
            (m.group(1) for ln in reversed(own) if (m := re.search(r"ERROR\s+(.*)", ln))), None
        )

    @staticmethod
    def _busy(job: Job) -> bool:
        """The job's command stopped with ``folder_busy`` (another run holds the project's run
        lock or a clips folder's): the error names that run (:func:`busy_text`), and the CLI's
        ERROR line, which tells the user to delete the lock file, leaves the log."""
        err = (job.result or {}).get("error")
        code = err.get("code") if isinstance(err, dict) else None
        if isinstance(code, str):
            job.error_code = code
        if not isinstance(err, dict) or code != jsonout.FOLDER_BUSY:
            return False
        if isinstance(err.get("message"), str) and err["message"]:
            job.drop_lines(err["message"])
        text = busy_text(job.cwd / job.project_id if job.cwd is not None else None, job.action)
        job.note("ERROR", text)
        job.error = text
        return True

    def get(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise bad("unknown job", 404)
        return job

    def cancel(self, job_id: str) -> Job:
        """Stop the job in the background and return at once; it reads "cancelling" until it exits."""
        job = self.get(job_id)
        with self.lock:  # one killer per job, however often Cancel is pressed
            start = job.status == "running" and not job.cancelled
            if start:
                job.cancelled = True  # also between two steps: the next one never starts
            proc = job.proc
        if start and proc is not None:
            threading.Thread(target=procs.kill_tree, args=(proc,), daemon=True).start()
        return job

    def shutdown(self) -> None:
        # One by one: at most one job runs at a time (``start``), so this waits JOB_STOP_S at most.
        for job in list(self.jobs.values()):
            if job.status != "running":
                continue
            with self.lock:  # as in ``cancel``: did a killer already send the TERM?
                stopping, job.cancelled = job.cancelled, True
                proc = job.proc
            if proc is None:  # between two steps: the next one never starts
                continue
            if not stopping:
                procs.kill_tree(proc)
            elif not job.done.wait(procs.JOB_STOP_S):  # a second TERM could cut short its cleanup
                procs.kill_tree(proc, term=False)
