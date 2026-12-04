"""Shared helpers for the events layers: sources, caching, transcript, GPU hygiene."""

from __future__ import annotations

import contextlib
import logging
import re
import sys
import threading
import time
import wave
import zipfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests

from cutpoint import cache, jsonout, memguard, projectfiles
from cutpoint.backends import ollama_post, ollama_ps, ollama_url
from cutpoint.config import path_key, source_path
from cutpoint.errors import LowMemoryError
from cutpoint.projectfiles import TRANSCRIPT

logger = logging.getLogger(__name__)

WAV_SR = 16000
EVENTS_CACHE_VERSION = 1


def params_key(params: dict[str, Any]) -> str:
    """Short stable hash of a parameter dict (for cache file names)."""
    return cache.params_hash({"v": EVENTS_CACHE_VERSION, **params})


def layer_cache_path(cdir: Path, layer: str, params: dict[str, Any]) -> Path:
    """Cache file for one layer's results on one source, keyed by parameters."""
    return cdir / f"events-{layer}-{params_key(params)}.json"


def nearest_index(t: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Index of the nearest of the sorted, non-empty times ``t`` per ``q`` (ties: earlier)."""
    idx = np.clip(np.searchsorted(t, q), 1, max(1, len(t) - 1))
    left = np.clip(idx - 1, 0, len(t) - 1)
    right = np.clip(idx, 0, len(t) - 1)
    return np.where(np.abs(t[left] - q) <= np.abs(t[right] - q), left, right)


@dataclass(frozen=True)
class AudioPart:
    """A contiguous cached 16 kHz WAV covering ``[offset, offset + duration]``."""

    offset: float
    wav: Path
    duration: float


@dataclass
class Source:
    """One source video plus its analysis cache."""

    path: Path
    duration: float
    cdir: Path
    audio_parts: list[AudioPart]

    @property
    def name(self) -> str:
        """File name used in log lines (matches transcript.txt)."""
        return self.path.name

    @property
    def io_path(self) -> Path:
        """File to decode: ``path`` or its ``source_remap`` copy (``path`` stays the id)."""
        from cutpoint.config import remap_source  # noqa: PLC0415

        return remap_source(self.path)


def _audio_parts(src: Path) -> list[AudioPart]:
    """Cached WAV parts for ``src``; uses ``sources.parts`` when available.

    ``sources.parts`` stitches files recovered by ``analyze --recover``; older
    trees only have the single base cache folder.
    """
    from cutpoint.sources import parts as cached_parts  # noqa: PLC0415

    found = [(p.offset, p.cdir) for p in cached_parts(src)]
    out: list[AudioPart] = []
    for offset, cdir in found:
        wav = cdir / "audio16k.wav"
        if wav.exists():
            with wave.open(str(wav), "rb") as w:
                out.append(AudioPart(offset, wav, w.getnframes() / w.getframerate()))
    return out


def load_source(path: Path, duration: float | None = None) -> Source:
    """Build a :class:`Source` without decoding anything (metadata only).

    Args:
        path: Source video (only ``stat``-ed here).
        duration: Known duration (e.g. from highlights.json); else the WAV length.
    """
    parts = _audio_parts(path)
    if duration is None:
        duration = max((p.offset + p.duration for p in parts), default=0.0)
    return Source(path=path, duration=duration, cdir=cache.source_dir(path), audio_parts=parts)


def iter_audio_blocks(
    src: Source, block_s: float, overlap_s: float = 0.0
) -> Iterator[tuple[float, np.ndarray, bool, bool]]:
    """Yield ``(abs_start_time, float32 samples, first, last)`` blocks of the cached 16 kHz
    audio.

    Blocks overlap by ``overlap_s`` so models get context at the edges. Only
    one block is in memory at a time. ``first`` and ``last`` mark the first and last block
    of each :class:`AudioPart`: no other block covers their outer edge, so a caller that
    drops block edges keeps those (a multi-part ``--recover`` source has such edges at every
    seam, not only at its start and end).

    Raises:
        ValueError: ``overlap_s`` is negative, or ``block_s`` or ``block_s - overlap_s``
            is under one sample (the read position would never advance). Raised on the
            first ``next()``, before any audio is decoded.
    """
    step = int((block_s - overlap_s) * WAV_SR)
    size = int(block_s * WAV_SR)
    if overlap_s < 0 or step < 1 or size < 1:
        raise ValueError(
            f"overlap_s must be >= 0 and block_s and block_s - overlap_s at least one sample: "
            f"got block_s={block_s}, overlap_s={overlap_s}"
        )
    for part in src.audio_parts:
        with wave.open(str(part.wav), "rb") as w:
            n_total = w.getnframes()
            pos = 0
            while pos < n_total:
                w.setpos(pos)
                raw = w.readframes(min(size, n_total - pos))
                samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                last = pos + size >= n_total
                yield part.offset + pos / WAV_SR, samples, pos == 0, last
                if last:
                    break
                pos += step


# --------------------------------------------------------------------------- project

_TRANSCRIPT_RE = re.compile(
    r"^\[(?P<name>.+?) (?P<a>\d\d:\d\d:\d\d\.\d)-(?P<b>\d\d:\d\d:\d\d\.\d)\] (?P<text>.*)$"
)


def parse_clock(s: str) -> float:
    """Inverse of :func:`cutpoint.utils.clock` (including a leading ``-``)."""
    neg = s.startswith("-")
    h, m, sec = s.removeprefix("-").split(":")
    t = int(h) * 3600 + int(m) * 60 + float(sec)
    return -t if neg else t


_PART_FROM_RE = re.compile(r" \(from [\d:.]+\)$")  # a recovered part's heading suffix


def is_line_of(line: dict[str, Any], source: str | Path) -> bool:
    """Whether the transcript ``line`` (:func:`load_transcript_lines`) is of ``source``: the
    file name matches and, when the line sits under a ``# <path>`` heading, so does the
    path (two cards with a ``GX010001.MP4`` each keep their own lines)."""
    path = str(source)
    if line["name"].split("@")[0] != source_path(path).name:
        return False
    head = line.get("source")
    return head is None or path_key(head) == path_key(path)


def load_transcript_lines(project: Path) -> list[dict[str, Any]]:
    """Parse ``transcript.txt`` into ``{source_name, start, end, text, line}`` dicts (the
    text of the analysis in progress, see :func:`pending_highlights`)."""
    text = _PENDING_TRANSCRIPTS.get(project.resolve()) if _PENDING_TRANSCRIPTS else None
    if text is None:
        path = project / TRANSCRIPT
        if not path.exists():
            return []
        text = path.read_text(encoding="utf-8")
    out = []
    head: str | None = None  # the "# <path>" heading the lines below belong to
    for line in text.splitlines():
        if line.startswith("# "):
            head = _PART_FROM_RE.sub("", line[2:])
            continue
        m = _TRANSCRIPT_RE.match(line)
        if m:
            out.append(
                {
                    "name": m["name"],
                    "source": head,
                    "start": parse_clock(m["a"]),
                    "end": parse_clock(m["b"]),
                    "text": m["text"],
                    "line": line,
                }
            )
    return out


def transcript_excerpt(
    lines: list[dict[str, Any]], source: str | Path, t0: float, t1: float, max_chars: int = 900
) -> str:
    """Transcript text overlapping ``[t0, t1]``, with times relative to ``t0``."""
    parts = [
        f"[{max(0.0, ln['start'] - t0):.1f}s] {ln['text']}"
        for ln in lines
        if is_line_of(ln, source) and ln["end"] >= t0 and ln["start"] <= t1
    ]
    return "\n".join(parts)[:max_chars]


# Analyses in progress: project folder -> the highlights.json and transcript.txt they will
# write.
_PENDING: dict[Path, dict[str, Any]] = {}
_PENDING_TRANSCRIPTS: dict[Path, str] = {}


@contextlib.contextmanager
def pending_highlights(
    project: Path, data: dict[str, Any], transcript: str | None = None
) -> Iterator[None]:
    """Let :func:`load_highlights` return ``data`` for ``project`` in the block (and
    :func:`load_transcript_lines` parse ``transcript``, unless None).

    ``cutpoint analyze`` runs the event layers and crash detection before it writes
    highlights.json and transcript.txt (at the end, so a cancelled run leaves neither);
    they read the analysis from here meanwhile.
    """
    key = project.resolve()
    _PENDING[key] = data
    if transcript is not None:
        _PENDING_TRANSCRIPTS[key] = transcript
    try:
        yield
    finally:
        _PENDING.pop(key, None)
        _PENDING_TRANSCRIPTS.pop(key, None)


def load_highlights(project: Path) -> dict[str, Any]:
    """Read ``highlights.json`` of a project (or the analysis in progress, see
    :func:`pending_highlights`).

    Raises:
        FileNotFoundError: If it is missing.
        ValueError: If it is unreadable, not valid JSON, has no ``sources`` list or has a
            candidate that is not an object.
    """
    if _PENDING and (pending := _PENDING.get(project.resolve())) is not None:
        return pending
    return projectfiles.load_highlights(
        project, strict=True, missing="{path} not found; run `cutpoint analyze` first"
    )


# --------------------------------------------------------------------------- GPU


def unload_ollama(url: str | None = None) -> list[str]:
    """Ask Ollama to unload every loaded model (``keep_alive: 0``).

    Args:
        url: Ollama base URL (default: :func:`cutpoint.backends.ollama_url`).

    Returns:
        Names of the models that were unloaded (empty if Ollama is not running).
    """
    from cutpoint.vision import ollama_allowed  # noqa: PLC0415

    try:
        url = url or ollama_url()
        if not ollama_allowed(url):  # an Ollama on another machine the user did not agree to
            return []
    except (requests.RequestException, ValueError):
        return []
    names = []
    for m in ollama_ps(url):
        name = m.get("name") or m.get("model")
        if not isinstance(name, str):
            continue
        try:
            payload = {"model": name, "keep_alive": 0}
            ollama_post(url, "/api/generate", payload, timeout=30, read=False)
            logger.info("Unloaded Ollama model %s", name)
            names.append(name)
        except requests.RequestException as err:
            logger.warning("Could not unload Ollama model %s: %s", name, err)
    if not names:  # nothing was loaded (or nothing could be unloaded): no wait
        return names
    deadline = time.time() + 15
    while time.time() < deadline:
        if not ollama_ps(url):
            break
        time.sleep(0.5)
    return names


def gpu_memory_used_mib() -> int | None:
    """Current GPU memory use in MiB of the GPU the models use via nvidia-smi
    (:func:`cutpoint.memguard.gpu_mib`; None if unavailable)."""
    got = memguard.gpu_mib("used")
    return got[0] if got is not None else None


class VramMonitor:
    """Background thread that records peak GPU memory use while active.

    Entering and leaving cost no nvidia-smi call: the baseline is the thread's first
    reading, and leaving signals the thread without waiting for its poll in flight
    (that poll still reaps its process, and its result is dropped). A layer shorter
    than one poll reports None. It polls every ``interval_s`` (5 s): each poll starts an
    nvidia-smi process, and the peak is only recorded (events.json ``stats.vram_mib``).

    Usage::

        with VramMonitor() as vm:
            ...
        vm.peak_mib, vm.baseline_mib
    """

    def __init__(self, interval_s: float = 5.0) -> None:
        self.interval_s = interval_s
        self.baseline_mib: int | None = None
        self.peak_mib: int | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()  # a late poll never changes the stats after exit
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            used = gpu_memory_used_mib()
            with self._lock:
                if self._stop.is_set():
                    return
                if used is not None:
                    if self.baseline_mib is None:
                        self.baseline_mib = used
                    self.peak_mib = max(self.peak_mib or 0, used)
            self._stop.wait(self.interval_s)

    def __enter__(self) -> VramMonitor:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        with self._lock:
            self._stop.set()

    def summary(self) -> dict[str, int | None]:
        """``{"baseline_mib", "peak_mib"}`` for timing reports."""
        with self._lock:
            return {"baseline_mib": self.baseline_mib, "peak_mib": self.peak_mib}


def free_torch() -> None:
    """Release cached CUDA memory held by torch (no-op without torch/CUDA; torch is not
    imported when nothing loaded it, as it then caches nothing)."""
    import gc  # noqa: PLC0415

    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


class SourceGuard:
    """One bad source skips only itself (#985, #1033), the rule of every per-source loop of
    the events layers, the action-cam telemetry read, the contact sheets and the crash layer.

    In the loop, ``except Exception as err: guard.skip(err, name, path)`` (then ``continue``):
    a :class:`~cutpoint.errors.LowMemoryError` is raised again and an out-of-memory ``err``
    stops the run as one (:func:`~cutpoint.memguard.raise_if_out_of_memory`, resumable);
    any other error is logged at DEBUG with its traceback, a WARNING and a ``step_failed``
    warning name the source, and it is recorded in :attr:`failed`. After the loop,
    :meth:`raise_if_all_failed` raises the last error when every source failed: not one bad
    file, the step failed. KeyboardInterrupt is not an :class:`Exception`: it passes.

    Args:
        what: The step, in the message: ``"<name>: <what> skipped this source (<err>)"``.
        message: Another message (``str.format`` fields ``name``, ``what`` and ``err``).
        oom_what: The step in the out-of-memory error (default: ``what``).
        debug_what: The step in the DEBUG line ``"<path>: <debug_what> failed"`` (default:
            ``what``).
        log: The logger of the lines (default: this module's); the caller's keeps their
            logger name (``caplog`` and ``-v`` filters by it).
    """

    def __init__(
        self,
        what: str,
        *,
        message: str = "{name}: {what} skipped this source ({err})",
        oom_what: str | None = None,
        debug_what: str | None = None,
        log: logging.Logger | None = None,
    ) -> None:
        self.what = what
        self.log = log or logger
        self.message = message
        self.oom_what = oom_what or what
        self.debug_what = debug_what or what
        self.failed: dict[str, Exception] = {}  # str(path): its error, in the order they failed

    def skip(self, err: Exception, name: str, path: Path | str, *, warn: bool = True) -> None:
        """Skip the source ``name`` (``path``) that failed with ``err`` (see the class);
        ``warn=False``: logged at DEBUG only (the caller warned for it already).

        Raises:
            LowMemoryError: If ``err`` is one or is an out-of-memory error.
        """
        if isinstance(err, LowMemoryError):
            raise err
        memguard.raise_if_out_of_memory(err, self.oom_what, name)
        self.log.debug("%s: %s failed", path, self.debug_what, exc_info=True)
        if warn:
            message = self.message.format(name=name, what=self.what, err=err)
            self.log.warning("%s", message)
            jsonout.warn("step_failed", message, [path])
        self.failed[str(path)] = err

    def all_failed(self, total: int) -> bool:
        """Whether a source failed and as many failed as ``total`` (the sources it counts)."""
        return bool(self.failed) and len(self.failed) == total

    def raise_if_all_failed(self, total: int) -> None:
        """Raise the last source's error, unchanged (cli.py maps its type), when
        :meth:`all_failed`."""
        if self.all_failed(total):
            raise list(self.failed.values())[-1]


def for_each_source(
    guard: SourceGuard,
    sources: list[Source],
    fn: Callable[[Source], Any],
    errors: list[Exception] | None = None,
    total: int | None = None,
) -> int:
    """Run ``fn`` on every source under ``guard`` (one bad source skips only itself) and
    return how many gave a result (not None), the loop of the layers that compute a per-source
    cache.

    The errors of the sources that failed are appended to ``errors`` (the caller decides), or
    without ``errors`` the last one is raised when as many failed as ``total`` (default: every
    source of ``sources``): not one bad file, the layer failed.
    :class:`~cutpoint.errors.LowMemoryError` always propagates.
    """
    done = 0
    for s in sources:
        try:
            got = fn(s)
        except Exception as err:  # noqa: BLE001 - one bad source, logged
            guard.skip(err, s.name, s.path)
            continue
        if got is not None:
            done += 1
    if errors is not None:
        errors += guard.failed.values()
    else:
        guard.raise_if_all_failed(len(sources) if total is None else total)
    return done


def rotation_key(src: Source | Path) -> dict[str, int]:
    """``{"rot": N}`` for the cache key of a layer read from the frames of ``src`` when it has
    a display rotation (:func:`~cutpoint.ffmpeg_utils.rotation_key`); empty otherwise."""
    from cutpoint.config import remap_source  # noqa: PLC0415
    from cutpoint.ffmpeg_utils import rotation_key as file_rotation_key  # noqa: PLC0415

    return file_rotation_key(src.io_path if isinstance(src, Source) else remap_source(src))


def npz_cache_path(src: Source | Path, layer: str, params: dict[str, Any]) -> Path:
    """``cache/<source>/<layer>-<hash>.npz``: the array cache of one layer on one source."""
    cdir = src.cdir if isinstance(src, Source) else cache.source_dir(src)
    return cdir / f"{layer}-{params_key(params)}.npz"


def npz_present(path: Path, keys: Iterable[str] = ()) -> bool:
    """Whether the ``.npz`` at ``path`` exists as a readable archive holding the arrays
    ``keys``, read from its zip directory only (no array is decompressed): a presence check
    for a layer's cache, where loading it would decompress every array. A damaged entry
    behind an intact directory still counts as present (its load returns None until
    ``--force``)."""
    try:
        with zipfile.ZipFile(path) as z:
            names = {n.removesuffix(".npy") for n in z.namelist()}
    except cache.NPZ_ERRORS:
        return False
    return set(keys) <= names
