"""Development labelling (#1392): a blind review page to judge the moments of a pool file
(``scripts/label_pool.py``) keep, skip or unsure. Not part of the package.

Usage::

    uv run --offline python scripts/label_review.py --pool pool.json --video footage/race-1.mp4 \\
        --out labels/race-1.json --seed 7 --pad 2 --precut

It serves a page on this computer only (``127.0.0.1``, a free port; the address is printed) and
runs until Ctrl+C. Open the address in a browser. The page plays each moment's time range of the
source, ``--pad`` seconds of context before and after it, and says where in the clip the moment
is. Each clip is cut by ffmpeg into a temporary folder as a 720p H.264/AAC file (as the
``cutpoint ui`` previews), named by its position in the order. The source is only read.

- Without ``--precut`` the clips are cut on one thread as the page needs them: the current
  moment's and the next ``--ahead`` (default 3) moments'. With ``--precut`` every clip is cut
  first, with a line per clip (``n of N``, the time so far and an estimate of the rest) and the
  folder's size at the end, and only then is the address printed, so no moment waits.
- The folder is removed when the script ends by Ctrl+C, SIGTERM, SIGHUP (POSIX), Ctrl+Break
  (Windows) or an error, also during ``--precut``; a running ffmpeg is stopped first (asked to
  stop, then killed after a few seconds). ffmpeg is started as the package starts its own
  (``ffmpeg_utils._spawn``: its own process group or session; on Windows also a job object
  that ends it with Python). After a hard kill of the script, or closing the console on
  Windows (which may end the script before it cleans up), ffmpeg is ended by the job object
  on Windows; on Linux and macOS the running cut goes on until it finishes that one clip.
  Either way the folder is left behind and removed at the next start.
- A folder of an earlier session that was killed hard is removed at the start: only folders
  named ``cutpoint-label-review-*`` in the system temp folder whose owner file names a process
  that is no longer running (however old), or, without a readable owner file, that are older
  than a day. A line says what was removed.

- Keys: K keep, S skip, U unsure, B (or Backspace) back to the moment before, R play again,
  Space play or pause. Buttons do the same. A held key answers once.
- The order is random, the same for the same pool and ``--seed``. The page shows no moment's
  origin, rank, score, draft label or pool id, and no time in the source: it knows a moment
  only by its position in the order. An answer is taken only for a moment the page has been
  given (the current one, or one reached before, so Back and a changed answer work); one for a
  moment further on is refused (409) and nothing is skipped.
- A cut that takes longer than 120 s, or 20 times the clip's length if that is more, is
  stopped and shown as an error on the page.
- Every answer is saved at once (an atomic write) to ``--out``, a label file in the
  ``scripts/moment_eval.py`` format that ``scripts/bench.py`` reads. Run the same command again
  to resume: answered moments are kept and the page starts at the first unanswered one. A file
  at ``--out`` that is not this review of this pool and seed is refused, never overwritten,
  and so is a ``--labelled-by`` other than the one the file has.

The label file (keep it out of the repository)::

    {"video": "race-1.mp4", "duration": 3600.0,
     "keep": [[100.0, 110.0]], "skip": [[400.0, 409.5]], "unsure": [[812.0, 820.0]],
     "labelled_by": "owner",
     "review": {"pool_sha256": "<hex>", "seed": 7, "answers": {"m001": "keep"}}}

``keep`` and ``skip`` are the moments' ranges in seconds; ``unsure`` moments are in neither.
``unsure``, ``labelled_by`` (only with ``--labelled-by``) and ``review`` (the state of the
review: the pool file's sha256, the seed and the answer per moment id) are keys the label loader
ignores. The page's write requests are taken only from the page itself (the address it was
served from, JSON bodies), and the only file they write is ``--out``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import http.server
import importlib.util
import json
import logging
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cutpoint import cache

logger = logging.getLogger(__name__)

ANSWERS = ("keep", "skip", "unsure")
AHEAD = 3  # moments after the current one whose clips are cut ahead (--ahead)
CLIP_RE = re.compile(r"^/clip/(\d{1,9})\.mp4$")
CUT_MIN_S = 120.0  # a cut may take this long, or CUT_PER_S times the clip's length if more
CUT_PER_S = 20.0
CLOSE_WAIT_S = 30.0  # close() waits this long for a running cut, then removes the folder
STOP_FLAG_WAIT_S = 1.0  # a cut that ends with exit 255 waits this long for the stop flag
STOP_WAIT_S = 3.0  # a stopped ffmpeg gets this long to exit before it is killed
PREFIX = "cutpoint-label-review-"  # the temporary folders of this script
OWNER = "owner.json"  # in each folder: the pid and start time of the session that made it
STALE_S = 24 * 3600.0  # a folder of this script older than this is removed at the start
CHUNK = 1 << 16
MAX_BODY = 4096

Range = tuple[float, float]
#: ``cut(video, lo, hi, out)``: write the clip of ``[lo, hi]`` of ``video`` to ``out``.
Cutter = Callable[[Path, float, float, Path], None]


def _load_label_pool() -> Any:
    """``scripts/label_pool.py`` (a sibling script, not a package module)."""
    name = "label_pool"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).resolve().with_name("label_pool.py")
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


lp = _load_label_pool()
me = lp.me


# -- review state ------------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Review:
    """One review of a pool: the moments in a seeded order, the answers, the position, and the
    label file written after every answer. Only the moments' times are kept from the pool."""

    def __init__(
        self,
        pool: dict[str, Any],
        pool_sha256: str,
        out: Path,
        seed: int,
        labelled_by: str | None = None,
    ) -> None:
        self.video = pool["video"]
        self.duration = float(pool["duration"])
        self.moments: dict[str, Range] = {
            m["id"]: (float(m["start"]), float(m["end"])) for m in pool["moments"]
        }
        self.order = sorted(self.moments)
        random.Random(seed).shuffle(self.order)
        self.pool_sha256 = pool_sha256
        self.out = out
        self.seed = seed
        self.labelled_by = labelled_by
        self.answers: dict[str, str] = {}
        self.lock = threading.Lock()
        if out.exists():
            self._resume()
        self.pos = self._next_open(0)
        # positions the page has been given (view) or answered in an earlier sitting: the only
        # ones an answer is taken for
        self.given = {i for i, mid in enumerate(self.order) if mid in self.answers}

    def _resume(self) -> None:
        """Take the answers of an earlier sitting from the label file.

        Raises:
            ValueError: The file is not a review of this pool and seed.
        """
        try:
            data = json.loads(self.out.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as err:
            raise ValueError(f"{self.out} exists and is not a review label file: {err}") from None
        review = data.get("review") if isinstance(data, dict) else None
        if not isinstance(review, dict) or not isinstance(review.get("answers"), dict):
            raise ValueError(f"{self.out} exists and is not a review label file; not overwritten")
        if review.get("pool_sha256") != self.pool_sha256:
            raise ValueError(f"{self.out} is the review of another pool file; not overwritten")
        if review.get("seed") != self.seed:
            raise ValueError(
                f"{self.out} was reviewed with --seed {review.get('seed')}; run with that seed"
            )
        answers = review["answers"]
        if any(k not in self.moments or v not in ANSWERS for k, v in answers.items()):
            raise ValueError(f"{self.out}: its answers do not match the pool's moments")
        self.answers = dict(answers)
        stored = data.get("labelled_by")
        if self.labelled_by is not None and stored is not None and stored != self.labelled_by:
            raise ValueError(
                f"{self.out} is labelled by {stored!r}, not {self.labelled_by!r}; resume with "
                "that --labelled-by, or without it"
            )
        if self.labelled_by is None and isinstance(stored, str):
            self.labelled_by = stored

    def _next_open(self, start: int) -> int:
        """The first position from ``start`` (then from the beginning) without an answer;
        ``len(order)`` when every moment has one."""
        n = len(self.order)
        for i in [*range(start, n), *range(start)]:
            if self.order[i] not in self.answers:
                return i
        return n

    def label_file(self) -> dict[str, Any]:
        """The label file of the answers so far."""

        def ranges(kind: str) -> list[list[float]]:
            spans = sorted(self.moments[k] for k, v in self.answers.items() if v == kind)
            return [[a, b] for a, b in spans]

        out: dict[str, Any] = {"video": self.video, "duration": self.duration}
        out |= {kind: ranges(kind) for kind in ANSWERS}
        if self.labelled_by is not None:
            out["labelled_by"] = self.labelled_by
        out["review"] = {
            "pool_sha256": self.pool_sha256,
            "seed": self.seed,
            "answers": {k: self.answers[k] for k in sorted(self.answers)},
        }
        return out

    def view(self) -> dict[str, Any]:
        """What the page gets: counts and the current moment's token (its position in the
        shuffled order, :meth:`moment_id`) and answer. No pool id, no times in the source, no
        origin."""
        with self.lock:
            done = self.pos >= len(self.order)
            mid = None if done else self.order[self.pos]
            if not done:
                self.given.add(self.pos)
            return {
                "total": len(self.order),
                "answered": len(self.answers),
                "position": None if done else self.pos + 1,
                "moment": None
                if mid is None
                else {"token": self.pos, "answer": self.answers.get(mid)},
            }

    def moment_id(self, token: Any) -> str:
        """The pool id of the moment at position ``token`` (an int, or its digits).

        Raises:
            KeyError: Not a position of the order.
        """
        text = str(token)
        if not text.isdigit() or not 0 <= int(text) < len(self.order):
            raise KeyError(token)
        return self.order[int(text)]

    def answer(self, mid: str, answer: str) -> None:
        """Record ``answer`` for moment ``mid``, save the label file, and go to the next
        moment without an answer.

        Raises:
            KeyError: An unknown moment or answer.
            NotGiven: The page has not been given this moment (:meth:`view`) yet.
            OSError: The label file could not be written (the answer is not kept).
        """
        if mid not in self.moments or answer not in ANSWERS:
            raise KeyError(mid)
        with self.lock:
            if self.order.index(mid) not in self.given:
                raise NotGiven(mid)
            before = self.answers.get(mid)
            self.answers[mid] = answer
            try:
                cache.save_json(self.out, self.label_file(), durable=True)
            except BaseException:
                if before is None:
                    del self.answers[mid]
                else:
                    self.answers[mid] = before
                raise
            self.pos = self._next_open(self.order.index(mid) + 1)

    def back(self) -> None:
        with self.lock:
            self.pos = max(0, min(self.pos, len(self.order)) - 1)

    def ahead(self, count: int = AHEAD) -> list[tuple[str, Range]]:
        """The tokens and times of the current moment and the ``count`` after it, for cutting
        their clips."""
        with self.lock:
            last = min(len(self.order), self.pos + 1 + count)
            return [(str(i), self.moments[self.order[i]]) for i in range(self.pos, last)]

    def everything(self) -> list[tuple[str, Range]]:
        """The tokens and times of every moment, in the order (for ``--precut``)."""
        return [(str(i), self.moments[mid]) for i, mid in enumerate(self.order)]


class NotGiven(Exception):
    """An answer for a moment the page has not been given yet."""


# -- clips -------------------------------------------------------------------------------------


def cut_timeout(length: float) -> float:
    """Seconds a cut of a clip ``length`` seconds long may take before ffmpeg is killed."""
    return max(CUT_MIN_S, CUT_PER_S * length)


class CutError(RuntimeError):
    """A cut failed, took too long, or was stopped."""


class ChildCutter:
    """A cutter that runs ``argv(video, lo, hi, out)`` as a child process that :meth:`stop`
    ends: in its own process group or session (:func:`cutpoint.procs.isolated_kwargs`, so
    the console's Ctrl+C reaches only this script, which stops it), in the Windows job object
    that ends it with Python (:func:`cutpoint.procs.kill_with_parent`): the start of
    ``ffmpeg_utils._spawn``. No ``preexec_fn`` (a parent-death signal): it makes Python fork
    the whole process for each cut, which failed with ENOMEM on CI (review round 1, F1) and is
    unsafe with threads; so on POSIX a hard kill of the script leaves the running cut to
    finish its clip. A child that runs longer than :func:`cut_timeout` is killed."""

    def __init__(self, argv: Callable[[Path, float, float, Path], list[str]]) -> None:
        self.argv = argv
        self.lock = threading.Lock()
        self.running: set[subprocess.Popen[bytes]] = set()
        self.stopped = False

    def __call__(self, src: Path, lo: float, hi: float, out: Path) -> None:
        from cutpoint import procs  # noqa: PLC0415

        with self.lock:  # stop() sees every child that started
            if self.stopped:
                raise CutError("the review is stopping")
            proc = subprocess.Popen(
                self.argv(src, lo, hi, out),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                **procs.isolated_kwargs(),
            )
            self.running.add(proc)
        limit = cut_timeout(hi - lo)
        try:
            procs.kill_with_parent(proc)
            try:
                _, err = proc.communicate(timeout=limit)
            except subprocess.TimeoutExpired:
                procs.kill_tree(proc, STOP_WAIT_S)
                proc.communicate()
                raise CutError(f"the cut took longer than {limit:g} s and was stopped") from None
        finally:
            with self.lock:
                self.running.discard(proc)
        # Ctrl+Break reaches ffmpeg too (exit 255), maybe before the main thread sets the flag
        if (
            self.stopped
            or _STOPPING.is_set()
            or (proc.returncode == 255 and _STOPPING.wait(STOP_FLAG_WAIT_S))
        ):
            raise CutError("the review is stopping")
        if proc.returncode != 0:
            tail = "\n".join(err.decode("utf-8", "replace").strip().splitlines()[-5:])
            raise CutError(f"ffmpeg failed (exit {proc.returncode}): {tail}")

    def stop(self) -> None:
        """Start no new child; ask the running ones to stop, kill them after
        :data:`STOP_WAIT_S` (:func:`cutpoint.procs.kill_tree`), and wait for them."""
        from cutpoint import procs  # noqa: PLC0415

        with self.lock:
            self.stopped = True
            running = list(self.running)
        for proc in running:
            try:
                procs.kill_tree(proc, STOP_WAIT_S)
                proc.wait(STOP_WAIT_S)
            except (OSError, subprocess.TimeoutExpired) as err:
                logger.warning("Could not stop ffmpeg (pid %s): %s", proc.pid, err)


def ffmpeg_cutter(info: Any) -> ChildCutter:
    """A cutter that writes 720p H.264/AAC clips of the video ``info`` (its
    :class:`~cutpoint.ffmpeg_utils.MediaInfo`) describes, with the ``cutpoint ui`` preview
    command (:func:`cutpoint.ui.media.proxy_args`: the source's audio tracks mixed, HDR made
    SDR), the ffmpeg :func:`cutpoint.ffmpeg_utils.run` would start."""
    from cutpoint import ffmpeg_utils  # noqa: PLC0415
    from cutpoint.encode import preview_filter  # noqa: PLC0415
    from cutpoint.ui.media import proxy_args  # noqa: PLC0415

    color = preview_filter(info)

    def argv(src: Path, lo: float, hi: float, out: Path) -> list[str]:
        args = proxy_args(src, out, info.audio_streams, color=color, lo=lo, hi=hi)
        # private on purpose: the argv ffmpeg_utils.run would start (the tool found, inputs
        # staged, protocols limited); there is no public helper that gives it for a Popen child
        # that can be stopped, and run() blocks
        # no camera tags in a clip (a timecode, a GPS location): grading needs none. Dropping
        # the tags is also what keeps a timecode track out: the muxer writes a tmcd track from
        # the copied timecode tag even when only the first video stream is mapped
        args[-1:-1] = ["-map_metadata", "-1", "-map_chapters", "-1"]
        return ffmpeg_utils._command(args[0], args[1:])

    return ChildCutter(argv)


def _owner(folder: Path) -> tuple[int, float] | None:
    """The pid and start time in ``folder``'s owner file; None when it has none (yet)."""
    try:
        data = json.loads((folder / OWNER).read_text(encoding="utf-8"))
        return int(data["pid"]), float(data["started"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def sweep_stale(root: Path | None = None, now: float | None = None) -> list[Path]:
    """Remove the folders this script left in ``root`` (the system temp folder) when it was
    killed hard, and return them. Only folders named :data:`PREFIX` ``*`` (not links) are
    looked at: one with an owner file is removed only when its owner is not running
    (:func:`cutpoint.procs.pid_alive`; on Windows also a process that got the pid after the
    recorded start time), however old the folder; one without a readable owner file (the
    script's earlier version, or a crash before the file was written) only when it was last
    changed more than :data:`STALE_S` before ``now`` (default: the current time), so a
    session that is just starting keeps its folder. Anything else is never touched."""
    from cutpoint import procs  # noqa: PLC0415

    root = Path(tempfile.gettempdir()) if root is None else root
    now = time.time() if now is None else now
    removed = []
    for folder in sorted(root.glob(f"{PREFIX}*")):
        try:
            if folder.is_symlink() or folder.is_junction() or not folder.is_dir():
                continue
            owner = _owner(folder)
            if owner is None:
                stale = now - folder.stat().st_mtime > STALE_S
            else:
                stale = not procs.pid_alive(owner[0], not_after=owner[1])
        except OSError:
            continue
        if stale:
            shutil.rmtree(folder, ignore_errors=True)
            if not folder.exists():
                removed.append(folder)
    return removed


def folder_size(folder: Path) -> int:
    """Bytes of the files in ``folder``."""
    return sum(p.stat().st_size for p in folder.iterdir() if p.is_file())


class Clips:
    """The clips of the moments, by token (:meth:`Review.moment_id`), cut on demand (and
    ahead, on one background thread) into a temporary folder in ``root`` (the system temp
    folder) that :meth:`close` removes. The folder holds an owner file (:data:`OWNER`) for
    :func:`sweep_stale`."""

    def __init__(
        self, video: Path, duration: float, pad: float, cut: Cutter, root: Path | None = None
    ) -> None:
        self.video = video
        self.duration = duration
        self.pad = pad
        self.cut = cut
        self.folder = Path(tempfile.mkdtemp(prefix=PREFIX, dir=root))
        started = time.time()
        (self.folder / OWNER).write_text(
            json.dumps({"pid": os.getpid(), "started": started}), encoding="utf-8"
        )
        self.pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="label-clips")
        self.lock = threading.Lock()
        self.jobs: dict[str, concurrent.futures.Future[Path]] = {}

    def window(self, moment: Range) -> Range:
        """The clip's range in the source: the moment with ``pad`` before and after it."""
        return max(0.0, moment[0] - self.pad), min(self.duration, moment[1] + self.pad)

    def _make(self, key: str, moment: Range) -> Path:
        path = self.folder / f"{key}.mp4"
        part = self.folder / f"{key}.part.mp4"
        lo, hi = self.window(moment)
        self.cut(self.video, lo, hi, part)
        part.replace(path)
        return path

    def get(self, mid: str, moment: Range) -> Path:
        """The clip file of the moment with token ``mid``, cut first when needed (waits).

        Raises:
            Exception: What the cut raised (a failed cut is tried again on the next request).
        """
        with self.lock:
            job = self.jobs.get(mid)
            if job is None or (job.done() and job.exception() is not None):
                job = self.jobs[mid] = self.pool.submit(self._make, mid, moment)
        return job.result()

    def prefetch(self, items: list[tuple[str, Range]]) -> None:
        with self.lock:
            for key, moment in items:
                if key not in self.jobs:
                    self.jobs[key] = self.pool.submit(self._make, key, moment)

    def precut(self, items: list[tuple[str, Range]]) -> int:
        """Cut the clips of ``items`` one after another, logging ``n of N``, the time so far
        and an estimate of the rest (no token, id or time in the source), then the folder's
        size. A failed cut is logged and tried again when the page asks for it. Returns the
        number that failed.

        Raises:
            KeyboardInterrupt: Ctrl+C (or a signal made one); the caller closes.
        """
        t0, failed, total = time.monotonic(), 0, len(items)
        for n, (key, moment) in enumerate(items, 1):
            with self.lock:
                job = self.jobs.get(key)
                if job is None or (job.done() and job.exception() is not None):
                    job = self.jobs[key] = self.pool.submit(self._make, key, moment)
            while True:  # a timed wait, so Ctrl+C is handled on Windows too
                try:
                    job.result(timeout=0.5)
                    break
                except concurrent.futures.TimeoutError:
                    continue
                except Exception as err:  # noqa: BLE001 - logged; the page tries again
                    failed += 1
                    logger.error("Clip %d of %d could not be cut: %s", n, total, err)
                    break
            spent = time.monotonic() - t0
            logger.info(
                "Cut clip %d of %d (%.0f s so far, about %.0f s left)",
                n,
                total,
                spent,
                spent / n * (total - n),
            )
        logger.info(
            "Cut %d clips in %.0f s; %s holds %.1f MB",
            total - failed,
            time.monotonic() - t0,
            self.folder,
            folder_size(self.folder) / 1e6,
        )
        return failed

    def close(self) -> None:
        """Drop the cuts not started, stop a running one (a cutter's ``stop()``, as
        :meth:`ChildCutter.stop`), wait at most :data:`CLOSE_WAIT_S` for it, and remove the
        folder."""
        self.pool.shutdown(wait=False, cancel_futures=True)
        stop = getattr(self.cut, "stop", None)
        if stop is not None:
            stop()
        with self.lock:  # the dropped ones are done; wait() would not count them
            running = [job for job in self.jobs.values() if not job.done()]
        concurrent.futures.wait(running, timeout=CLOSE_WAIT_S)
        for _ in range(3):  # Windows: a just-ended ffmpeg can hold its file a moment longer
            shutil.rmtree(self.folder, ignore_errors=True)
            if not self.folder.exists():
                return
            time.sleep(0.5)
        logger.warning("Could not remove %s; the next session removes it", self.folder)


# -- server ------------------------------------------------------------------------------------


def byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """The ``(first, last)`` bytes of one ``Range: bytes=`` request of a file of ``size``
    bytes; None for the whole file (no header, or one this server does not split).

    Raises:
        ValueError: The range is outside the file (416).
    """
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
    if not m or not (m[1] or m[2]):
        return None
    if m[1]:
        first = int(m[1])
        last = min(int(m[2]), size - 1) if m[2] else size - 1
    else:
        first, last = max(0, size - int(m[2])), size - 1
    if first >= size or first > last:
        raise ValueError("range not satisfiable")
    return first, last


def make_server(
    review: Review, clips: Clips, port: int = 0, ahead: int = AHEAD
) -> http.server.ThreadingHTTPServer:
    """The review page's server on ``127.0.0.1`` (``port`` 0: a free one), cutting the clips
    of ``ahead`` moments after the current one ahead; not started."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), _handler(review, clips, ahead))
    server.daemon_threads = True
    return server


def _handler(review: Review, clips: Clips, ahead: int) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            logger.debug("%s - %s", self.address_string(), format % args)

        def _origins(self) -> tuple[str, ...]:
            port = self.server.server_address[1]
            return (f"127.0.0.1:{port}", f"localhost:{port}")

        def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code: int, data: Any) -> None:
            self._send(code, json.dumps(data).encode("utf-8"), "application/json")

        def _error(self, code: int, message: str) -> None:
            self._json(code, {"error": message})

        def _host_ok(self) -> bool:
            if self.headers.get("Host") not in self._origins():
                self._error(403, "unknown host")
                return False
            return True

        def do_GET(self) -> None:
            if not self._host_ok():
                return
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/state":
                self._state()
            elif m := CLIP_RE.match(path):
                self._clip(m[1])
            else:
                self._error(404, "not found")

        do_HEAD = do_GET

        def do_POST(self) -> None:
            try:  # read first, so a refused request leaves no body on a kept-alive connection
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= MAX_BODY:
                    raise ValueError
            except ValueError:
                self.close_connection = True
                self._error(400, "bad request")
                return
            raw = self.rfile.read(length)
            if not self._host_ok():
                return
            origin = self.headers.get("Origin")
            if origin is not None and origin not in [f"http://{o}" for o in self._origins()]:
                self._error(403, "not from this page")
                return
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                self._error(415, "expected JSON")
                return
            try:
                body = json.loads(raw or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                self._error(400, "bad request")
                return
            if self.path == "/api/answer":
                try:
                    mid = review.moment_id(body.get("token"))
                    review.answer(mid, str(body.get("answer")))
                except KeyError:
                    self._error(400, "unknown moment or answer")
                    return
                except NotGiven:
                    self._error(409, "this moment has not been shown yet")
                    return
                except OSError as err:
                    logger.error("Could not save %s: %s", review.out, err)
                    self._error(500, f"could not save the answer: {err}")
                    return
            elif self.path == "/api/back":
                review.back()
            else:
                self._error(404, "not found")
                return
            self._state()

        def _state(self) -> None:
            view = review.view()
            if view["moment"] is not None:
                token = view["moment"]["token"]
                a, b = review.moments[review.moment_id(token)]
                lo, _ = clips.window((a, b))
                view["moment"] |= {
                    "clip": f"/clip/{token}.mp4",
                    "lead": round(a - lo, 3),
                    "length": round(b - a, 3),
                }
                clips.prefetch(review.ahead(ahead))
            self._json(200, view)

        def _clip(self, token: str) -> None:
            try:
                moment = review.moments[review.moment_id(token)]
            except KeyError:
                self._error(404, "no such moment")
                return
            try:
                path = clips.get(token, moment)
            except Exception as err:  # noqa: BLE001 - any failed cut is shown on the page
                logger.error("Could not cut the clip of moment %s: %s", token, err)
                self._error(502, f"could not cut this clip: {err}")
                return
            size = path.stat().st_size
            try:
                rng = byte_range(self.headers.get("Range"), size)
            except ValueError:
                self._send(416, b"", "video/mp4", {"Content-Range": f"bytes */{size}"})
                return
            first, last = rng or (0, size - 1)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Length", str(last - first + 1))
            if rng:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            with path.open("rb") as f, contextlib.suppress(ConnectionError):
                f.seek(first)
                left = last - first + 1
                while left > 0:
                    chunk = f.read(min(CHUNK, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

    return Handler


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Moment review</title>
<style>
body{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:0;padding:1rem;
text-align:center}
video{max-width:100%;max-height:70vh;background:#000}
button{font-size:1.1rem;margin:.3rem;padding:.5rem 1.2rem;cursor:pointer}
#status,#where,#msg{margin:.5rem}
#msg{color:#f88}
.chosen{outline:3px solid #6cf}
</style></head><body>
<div id="status" aria-live="polite">Loading...</div>
<video id="v" controls autoplay playsinline></video>
<div id="where"></div>
<div>
<button id="keep">Keep (K)</button><button id="skip">Skip (S)</button>
<button id="unsure">Unsure (U)</button><button id="back">Back (B)</button>
<button id="again">Play again (R)</button>
</div>
<div id="msg" aria-live="polite"></div>
<script>
"use strict";
const v = document.getElementById("v");
let current = null;
function secs(t) { return t.toFixed(1) + " s"; }
function show(s) {
  document.getElementById("msg").textContent = "";
  current = s.moment;
  for (const a of ["keep", "skip", "unsure"]) {
    document.getElementById(a).classList.toggle("chosen", !!current && current.answer === a);
  }
  if (!current) {
    document.getElementById("status").textContent =
      "All " + s.total + " moments answered. Use Back to change one, or stop the script.";
    document.getElementById("where").textContent = "";
    v.removeAttribute("src"); v.load();
    return;
  }
  document.getElementById("status").textContent =
    "Moment " + s.position + " of " + s.total + " (" + s.answered + " answered)";
  document.getElementById("where").textContent = "The moment runs from " +
    secs(current.lead) + " to " + secs(current.lead + current.length) + " of this clip.";
  if (!v.src.endsWith(current.clip)) { v.src = current.clip; }
}
async function call(path, body) {
  const opts = body === undefined ? {} : {method: "POST",
    headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)};
  const r = await fetch(path, opts);
  const s = await r.json();
  if (!r.ok) { document.getElementById("msg").textContent = s.error || "error"; return; }
  show(s);
}
function answer(a) { if (current) { call("/api/answer", {token: current.token, answer: a}); } }
function again() { if (current) { v.currentTime = 0; v.play(); } }
v.addEventListener("error", async () => {
  if (!current) { return; }
  const r = await fetch(current.clip, {method: "GET", headers: {Range: "bytes=0-0"}});
  if (!r.ok) {
    const s = await r.json().catch(() => ({}));
    document.getElementById("msg").textContent = s.error || "this clip does not play";
  }
});
// a clicked button gives up the focus, so Space or Enter never answers the next moment
function onClick(id, act) {
  const b = document.getElementById(id);
  b.addEventListener("click", () => { b.blur(); act(); });
}
for (const a of ["keep", "skip", "unsure"]) { onClick(a, () => answer(a)); }
onClick("back", () => call("/api/back", {}));
onClick("again", again);
document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) { return; }
  const k = e.key.toLowerCase();
  if (k === " " || k === "enter") { e.preventDefault(); }
  if (e.repeat) { return; }  // a held key answers once
  if (k === " ") { if (v.paused) { v.play(); } else { v.pause(); } }
  else if (k === "k") { answer("keep"); }
  else if (k === "s") { answer("skip"); }
  else if (k === "u") { answer("unsure"); }
  else if (k === "b" || k === "backspace") { e.preventDefault(); call("/api/back", {}); }
  else if (k === "r") { again(); }
});
call("/api/state");
</script></body></html>
"""


_STOPPING = threading.Event()  # set once the clean-up runs: a second signal does not cut it short


def _interrupt(signum: int, frame: object) -> None:
    if not _STOPPING.is_set():
        _STOPPING.set()  # a cut that ffmpeg ends on the same key is a stop, not a failure
        raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pool", type=Path, required=True, help="the pool file (label_pool.py)")
    ap.add_argument("--video", type=Path, required=True, help="the source video file")
    ap.add_argument("--out", type=Path, required=True, help="the label file to write or resume")
    ap.add_argument("--seed", type=int, required=True, help="seed of the moment order")
    ap.add_argument(
        "--pad", type=float, required=True, help="seconds of context before and after a moment"
    )
    ap.add_argument("--labelled-by", help="who labels, stored as 'labelled_by' (free text)")
    ap.add_argument(
        "--precut",
        action="store_true",
        help="cut every clip before the page starts (no moment waits; uses more disk)",
    )
    ap.add_argument(
        "--ahead",
        type=int,
        default=AHEAD,
        metavar="N",
        help=f"clips of the next N moments cut ahead (default {AHEAD})",
    )
    ap.add_argument("-v", "--verbose", action="store_true", help="debug output")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.pad < 0:
        ap.error("--pad must be 0 or more")
    if args.ahead < 0:
        ap.error("--ahead must be 0 or more")
    from cutpoint import ffmpeg_utils  # noqa: PLC0415
    from cutpoint.errors import FFmpegError  # noqa: PLC0415

    try:
        pool = lp.load_pool(args.pool)
        if args.video.name.lower() != pool["video"].lower():
            raise ValueError(f"the pool is of {pool['video']!r}, not {args.video.name!r}")
        info = ffmpeg_utils.probe(args.video)
        if abs(info.duration - float(pool["duration"])) > me.DURATION_TOLERANCE_S:
            raise ValueError(
                f"{args.video} is {info.duration:.1f} s, the pool's source {pool['duration']:.1f}"
                " s: another file?"
            )
        if not args.out.parent.is_dir():
            raise ValueError(f"the folder of {args.out} does not exist")
        review = Review(pool, file_sha256(args.pool), args.out, args.seed, args.labelled_by)
        cut = ffmpeg_cutter(info)
    except (OSError, ValueError, KeyError, FFmpegError) as err:
        logger.error("%s", err)
        return 1
    try:
        removed = sweep_stale()
    except OSError as err:  # the sweep is a courtesy; the review goes on
        logger.warning("Could not look for old clip folders: %s", err)
        removed = []
    if removed:
        logger.info(
            "Removed %d clip folder(s) left by an earlier session: %s",
            len(removed),
            ", ".join(p.name for p in removed),
        )
    for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK"):  # each cleans up like Ctrl+C
        if hasattr(signal, name):  # SIGHUP: POSIX; SIGBREAK: Windows (also closing the console)
            signal.signal(getattr(signal, name), _interrupt)
    try:
        clips = Clips(args.video, review.duration, args.pad, cut)
    except OSError as err:
        logger.error("Could not make the clip folder: %s", err)
        return 1
    server = None
    try:
        if args.precut:
            logger.info("Cutting all %d clips first (Ctrl+C stops)", len(review.order))
            clips.precut(review.everything())
        server = make_server(review, clips, ahead=args.ahead)
        logger.info(
            "%d of %d moments answered so far; open http://127.0.0.1:%d/ (Ctrl+C stops)",
            len(review.answers),
            len(review.order),
            server.server_address[1],
        )
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info(
            "Stopped; %d of %d answered, saved in %s",
            len(review.answers),
            len(review.order),
            args.out,
        )
    except OSError as err:
        logger.error("Could not start the page: %s", err)
        return 1
    finally:
        _STOPPING.set()
        if server is not None:
            server.server_close()
        clips.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
