"""Development labelling (#1392): a blind review page to judge the moments of a pool file
(``scripts/label_pool.py``) keep, skip or unsure. Not part of the package.

Usage::

    uv run --offline python scripts/label_review.py --pool pool.json --video footage/race-1.mp4 \\
        --out labels/race-1.json --seed 7 --pad 2

It serves a page on this computer only (``127.0.0.1``, a free port; the address is printed) and
runs until Ctrl+C. Open the address in a browser. The page plays each moment's time range of the
source, ``--pad`` seconds of context before and after it, and says where in the clip the moment
is. Each clip is cut by ffmpeg into a temporary folder as a 720p H.264/AAC file (as the
``cutpoint ui`` previews; the next moments are cut ahead), and the folder is removed when the
script ends. The source is only read.

- Keys: K keep, S skip, U unsure, B (or Backspace) back to the moment before, R play again,
  Space play or pause. Buttons do the same. A held key answers once.
- The order is random, the same for the same pool and ``--seed``. The page shows no moment's
  origin, rank, score, draft label or pool id, and no time in the source: it knows a moment
  only by its position in the order.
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
import random
import re
import shutil
import signal
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cutpoint import cache

logger = logging.getLogger(__name__)

ANSWERS = ("keep", "skip", "unsure")
AHEAD = 2  # moments after the current one whose clips are cut ahead
CLIP_RE = re.compile(r"^/clip/(\d{1,9})\.mp4$")
CUT_MIN_S = 120.0  # a cut may take this long, or CUT_PER_S times the clip's length if more
CUT_PER_S = 20.0
CLOSE_WAIT_S = 30.0  # close() waits this long for a running cut, then removes the folder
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
            OSError: The label file could not be written (the answer is not kept).
        """
        if mid not in self.moments or answer not in ANSWERS:
            raise KeyError(mid)
        with self.lock:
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

    def ahead(self) -> list[tuple[str, Range]]:
        """The tokens and times of the current moment and the :data:`AHEAD` after it, for
        cutting their clips."""
        with self.lock:
            last = min(len(self.order), self.pos + 1 + AHEAD)
            return [(str(i), self.moments[self.order[i]]) for i in range(self.pos, last)]


# -- clips -------------------------------------------------------------------------------------


def cut_timeout(length: float) -> float:
    """Seconds a cut of a clip ``length`` seconds long may take before ffmpeg is killed."""
    return max(CUT_MIN_S, CUT_PER_S * length)


def ffmpeg_cutter(info: Any) -> Cutter:
    """A cutter that writes 720p H.264/AAC clips of the video ``info`` (its
    :class:`~cutpoint.ffmpeg_utils.MediaInfo`) describes, with the ``cutpoint ui`` preview
    command (:func:`cutpoint.ui.media.proxy_args`: the source's audio tracks mixed, HDR made
    SDR)."""
    from cutpoint import ffmpeg_utils  # noqa: PLC0415
    from cutpoint.encode import preview_filter  # noqa: PLC0415
    from cutpoint.ui.media import proxy_args  # noqa: PLC0415

    color = preview_filter(info)

    def cut(src: Path, lo: float, hi: float, out: Path) -> None:
        argv = proxy_args(src, out, info.audio_streams, color=color, lo=lo, hi=hi)
        ffmpeg_utils.run(argv, timeout=cut_timeout(hi - lo))

    return cut


class Clips:
    """The clips of the moments, by token (:meth:`Review.moment_id`), cut on demand (and
    ahead, on one background thread) into a temporary folder that :meth:`close` removes."""

    def __init__(self, video: Path, duration: float, pad: float, cut: Cutter) -> None:
        self.video = video
        self.duration = duration
        self.pad = pad
        self.cut = cut
        self.folder = Path(tempfile.mkdtemp(prefix="cutpoint-label-review-"))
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

    def close(self) -> None:
        """Drop the cuts not started, wait at most :data:`CLOSE_WAIT_S` for a running one
        (ffmpeg itself is killed after :func:`cut_timeout`), and remove the folder."""
        self.pool.shutdown(wait=False, cancel_futures=True)
        with self.lock:  # the dropped ones are done; wait() would not count them
            running = [job for job in self.jobs.values() if not job.done()]
        concurrent.futures.wait(running, timeout=CLOSE_WAIT_S)
        shutil.rmtree(self.folder, ignore_errors=True)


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


def make_server(review: Review, clips: Clips, port: int = 0) -> http.server.ThreadingHTTPServer:
    """The review page's server on ``127.0.0.1`` (``port`` 0: a free one); not started."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), _handler(review, clips))
    server.daemon_threads = True
    return server


def _handler(review: Review, clips: Clips) -> type[http.server.BaseHTTPRequestHandler]:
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
                clips.prefetch(review.ahead())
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


def _interrupt(signum: int, frame: object) -> None:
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
    ap.add_argument("-v", "--verbose", action="store_true", help="debug output")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.pad < 0:
        ap.error("--pad must be 0 or more")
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
    clips = Clips(args.video, review.duration, args.pad, cut)
    try:
        server = make_server(review, clips)
    except OSError as err:
        clips.close()
        logger.error("Could not start the page: %s", err)
        return 1
    logger.info(
        "%d of %d moments answered so far; open http://127.0.0.1:%d/ (Ctrl+C stops)",
        len(review.answers),
        len(review.order),
        server.server_address[1],
    )
    if sys.platform != "win32":  # a SIGTERM cleans up like Ctrl+C
        signal.signal(signal.SIGTERM, _interrupt)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info(
            "Stopped; %d of %d answered, saved in %s",
            len(review.answers),
            len(review.order),
            args.out,
        )
    finally:
        server.server_close()
        clips.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
