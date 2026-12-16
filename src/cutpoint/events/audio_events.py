"""Layer 1a: sound-event detection with PANNs (Cnn14_DecisionLevelMax).

The model wants 32 kHz audio. By default the toolkit's cached 16 kHz analysis
WAV is upsampled 2x, so the H: drive is never touched. The cached audio has no
content above 8 kHz, which slightly weakens the gunshot/explosion classes but
barely affects voice classes (laughter, screams). The audio is processed in
blocks, so RAM use is flat for multi-hour files.

Detection on single-track gameplay mixes: laughter under gunfire scores low in
absolute terms, so each class fires when its pooled probability exceeds
EITHER an absolute threshold OR a relative one (``rel_factor`` times the local
rolling median over ``baseline_s`` plus ``rel_margin``) with a lower floor.

Multi-track sources (#1709): a voice recorded quietly on a track of its own can stay under
every threshold in the mix, so each track the analysis WAV mixes
(:func:`cutpoint.audio_tracks.analysis_tracks`) is also run on its own, unless it is silent
(:data:`SILENT_TRACK_DB`), and its events are merged with the mix's
(:func:`merge_track_events`). A single-track source runs the mix only.
"""

from __future__ import annotations

import contextlib
import csv
import importlib.machinery
import importlib.util
import logging
import os
import pickle
import re
import shutil
import sys
import tempfile
import time
import types
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cutpoint import cache, memguard, procs
from cutpoint.audio_tracks import SILENT_DB
from cutpoint.errors import FFmpegError, UserError
from cutpoint.events import paths
from cutpoint.events.common import (
    AudioPart,
    Source,
    free_torch,
    iter_audio_blocks,
    layer_cache_path,
)
from cutpoint.ffmpeg_utils import extract_tracks, probe, source_tracks, wav_duration
from cutpoint.intervals import overlaps

logger = logging.getLogger(__name__)

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

MODEL_SR = 32000
FRAME_S = 0.01  # framewise output resolution of Cnn14_DecisionLevelMax (hop 320 @ 32 kHz)
# The version of the cached result's track handling (``tracks_v``, not in the cache key): 1, a
# multi-track source's events of each track merged with the mix's (#1709). An older file holds
# the mix's events only; a multi-track source detects again (:func:`cached_audio_events`).
TRACKS_VERSION = 1
# A track whose peak (dBFS) stays under this across the source is silent and is not run on its
# own (the silence level of :mod:`cutpoint.audio_tracks`)
SILENT_TRACK_DB = SILENT_DB
# The temporary folder of the single tracks' WAVs, in the source's cache folder:
# ``<prefix><pid>.<host tag>.<random>`` (:func:`_sweep_track_tmp`)
TRACK_TMP_PREFIX = ".audio-tracks-"


@dataclass(frozen=True)
class ClassGroup:
    """AudioSet labels reported together under one name, with thresholds.

    Attributes:
        name: Event label written to events.json (e.g. "Laughter").
        labels: Exact AudioSet display names (class_labels_indices.csv).
        abs_thr: Fire when the pooled probability is at least this.
        rel_factor: ...or at least ``rel_factor * local_median + rel_margin``...
        rel_margin: ...(see above)...
        rel_floor: ...and at least this (keeps the relative rule out of noise).
        min_dur: Drop spans shorter than this (s).
        seed: Whether spans of this group seed VLM windows.
    """

    name: str
    labels: tuple[str, ...]
    abs_thr: float
    rel_factor: float = 3.0
    rel_margin: float = 0.04
    rel_floor: float = 0.08
    min_dur: float = 0.3
    seed: bool = True


# The groups of people reacting, by their names in DEFAULT_GROUPS (the ``label`` of their audio
# events): scoring, tails and the VLM window seeds read them by these names.
LAUGHTER, SCREAM, CHEERING = "Laughter", "Scream", "Cheering"
REACTION_GROUPS = (LAUGHTER, SCREAM, CHEERING)

# Calibrated on a 1080p tactical-shooter stream (game + voice chat on one track):
# genuine laughter peaks at only 0.04-0.13 there (0.4 in loud bursts) and the
# local median is ~0, so the relative rule effectively becomes ``rel_floor``.
DEFAULT_GROUPS: tuple[ClassGroup, ...] = (
    ClassGroup(
        LAUGHTER,
        ("Laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle", "Baby laughter"),
        abs_thr=0.12,
        rel_factor=4.0,
        rel_margin=0.03,
        rel_floor=0.04,
    ),
    ClassGroup(
        SCREAM,
        ("Screaming", "Shout", "Yell", "Bellow", "Battle cry", "Children shouting"),
        abs_thr=0.15,
        rel_factor=4.0,
        rel_margin=0.02,
        rel_floor=0.03,
    ),
    ClassGroup(
        CHEERING,
        ("Cheering", "Whoop", "Applause"),
        abs_thr=0.15,
        rel_factor=4.0,
        rel_margin=0.015,
        rel_floor=0.02,
    ),
    # Booms (#801), never a VLM seed by themselves: gameplay booms all the time, so an
    # Explosion counts only once :mod:`cutpoint.events.explosions` confirms it. Gunshot classes
    # are left out: they fire on every shot of the player's own gun.
    ClassGroup(
        "Explosion",
        ("Explosion", "Boom", "Eruption"),
        abs_thr=0.10,
        rel_factor=4.0,
        rel_margin=0.05,
        rel_floor=0.05,
        seed=False,
    ),
)


@dataclass
class AudioParams:
    """Tunable parameters for :func:`detect_audio_events` (all go into the cache key)."""

    pool_s: float = 0.32  # time resolution of the pooled probabilities
    block_s: float = 60.0  # seconds of audio per inference block
    overlap_s: float = 2.0  # context shared between blocks (edges discarded)
    batch: int = 4  # blocks per forward pass
    baseline_s: float = 60.0  # window of the rolling median baseline
    merge_gap_s: float = 0.7  # join spans separated by less than this
    groups: tuple[ClassGroup, ...] = field(default_factory=lambda: DEFAULT_GROUPS)

    def key(self) -> dict[str, Any]:
        """Parameters as a JSON-able dict for cache keys."""
        return {**asdict(self), "groups": [asdict(g) for g in self.groups]}


def load_labels() -> list[str]:
    """AudioSet display names in model output order."""
    with paths.panns_labels().open(encoding="utf-8") as fh:
        return [row["display_name"] for row in csv.DictReader(fh)]


def _import_panns_models() -> types.ModuleType:
    """Import ``panns_inference.models`` without running the package ``__init__``.

    The package ``__init__`` reads (and tries to download) the label CSV in
    ``~/panns_data``; we keep everything under ``models/panns`` instead.
    """
    if "panns_inference.models" in sys.modules:
        return sys.modules["panns_inference.models"]
    spec = importlib.util.find_spec("panns_inference")
    if spec is None or not spec.submodule_search_locations:
        # the CLI reports it as missing_extra with the install hint, as a failed import (#1498)
        raise ModuleNotFoundError("No module named 'panns_inference'", name="panns_inference")
    if "panns_inference" not in sys.modules:
        pkg = types.ModuleType("panns_inference")
        pkg.__path__ = list(spec.submodule_search_locations)
        # a spec, so a later find_spec("panns_inference") does not raise ValueError (#669)
        pkg.__spec__ = importlib.machinery.ModuleSpec("panns_inference", None, is_package=True)
        pkg.__spec__.submodule_search_locations = pkg.__path__
        sys.modules["panns_inference"] = pkg
    import panns_inference.models as models  # noqa: PLC0415

    return models


class PannsDetector:
    """Loaded Cnn14_DecisionLevelMax returning framewise class probabilities."""

    def __init__(self, device: str | None = None) -> None:
        import torch  # noqa: PLC0415

        if not paths.panns_ckpt().exists():
            raise FileNotFoundError(
                f"{paths.panns_ckpt()} missing; run cutpoint setup --only panns"
            )
        self.torch = torch
        self.device = memguard.device_for(  # the GPU short of memory: on the CPU
            "panns", device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        models = _import_panns_models()
        self.model = models.Cnn14_DecisionLevelMax(
            sample_rate=MODEL_SR,
            window_size=1024,
            hop_size=320,
            mel_bins=64,
            fmin=50,
            fmax=14000,
            classes_num=527,
        )
        try:
            # weights_only: the checkpoint is a dict of tensors; never unpickle arbitrary code
            ckpt = torch.load(paths.panns_ckpt(), map_location="cpu", weights_only=True)
        except pickle.UnpicklingError as e:
            detail = next(
                (
                    _ANSI.sub("", line).strip()
                    for line in str(e).splitlines()
                    if "Unsupported global" in line
                ),
                "",
            )
            raise UserError(
                f"{paths.panns_ckpt()} cannot be loaded safely (it holds more than weights"
                f"{': ' + detail if detail else ''}); delete it and run cutpoint setup --only panns"
            ) from e
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device).eval()
        logger.info("PANNs Cnn14_DecisionLevelMax on %s", self.device)

    def framewise(self, batch: list[np.ndarray]) -> list[np.ndarray]:
        """Framewise probabilities ``(frames, 527)`` for each 32 kHz waveform."""
        torch = self.torch
        n = max(len(x) for x in batch)
        arr = np.zeros((len(batch), n), dtype=np.float32)
        for i, x in enumerate(batch):
            arr[i, : len(x)] = x
        with torch.inference_mode():
            out = self.model(torch.from_numpy(arr).to(self.device))["framewise_output"]
        probs = out.float().cpu().numpy()
        return [probs[i, : int(len(x) / MODEL_SR / FRAME_S)] for i, x in enumerate(batch)]

    def close(self) -> None:
        """Drop the model and release GPU memory."""
        del self.model
        free_torch()


def upsample_2x(x: np.ndarray) -> np.ndarray:
    """16 kHz -> 32 kHz polyphase resampling (scipy if present, else linear)."""
    try:
        from scipy.signal import resample_poly  # noqa: PLC0415

        return resample_poly(x, 2, 1).astype(np.float32)
    except ImportError:
        t = np.arange(len(x) * 2) / 2.0
        return np.interp(t, np.arange(len(x)), x).astype(np.float32)


def _rolling_median(x: np.ndarray, win: int) -> np.ndarray:
    """Rolling median with a coarse stride (fast enough for hours of data)."""
    if len(x) == 0:
        return x
    stride = max(1, win // 8)
    centers = np.arange(0, len(x), stride)
    meds = np.array([np.median(x[max(0, c - win // 2) : c + win // 2 + 1]) for c in centers])
    return np.interp(np.arange(len(x)), centers, meds)


def _spans(
    mask: np.ndarray, probs: np.ndarray, dt: float, gap: float, min_dur: float
) -> list[dict[str, float]]:
    """Merge a boolean mask into spans with peak/mean probability."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    spans: list[list[int]] = [[idx[0], idx[0]]]
    max_gap = max(1, round(gap / dt))
    for i in idx[1:]:
        if i - spans[-1][1] <= max_gap:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    out = []
    for a, b in spans:
        start, end = a * dt, (b + 1) * dt
        if end - start < min_dur:
            continue
        seg = probs[a : b + 1]
        peak = int(np.argmax(seg))
        out.append(
            {
                "start": round(start, 2),
                "end": round(end, 2),
                "peak": round(float(seg[peak]), 3),
                "peak_t": round((a + peak) * dt, 2),
                "mean": round(float(seg.mean()), 3),
            }
        )
    return out


def pooled_probabilities(
    src: Source, det: PannsDetector, params: AudioParams, class_idx: list[int]
) -> np.ndarray:
    """Run PANNs over the whole source; return ``(T, len(class_idx))`` pooled probs.

    Every block's frames are max-pooled into one absolute time grid, so
    overlapping blocks join seamlessly (block edges, which lack context, are
    dropped except at the start and end of each audio part).

    Returns:
        Pooled probabilities; row 0 is at time 0 and rows are ``params.pool_s`` apart.
    """
    dt = max(1, round(params.pool_s / FRAME_S)) * FRAME_S
    total = max((p.offset + p.duration for p in src.audio_parts), default=0.0)
    grid = np.zeros((int(total / dt) + 2, len(class_idx)), dtype=np.float32)
    edge = int(params.overlap_s / 2 / FRAME_S)
    pending: list[tuple[float, np.ndarray, bool, bool]] = []

    def flush() -> None:
        outs = det.framewise([upsample_2x(x) for _, x, _, _ in pending])
        for (t, _x, is_first, is_last), fr in zip(pending, outs, strict=True):
            lo = 0 if is_first else edge
            hi = len(fr) if is_last else max(lo, len(fr) - edge)
            if hi <= lo:
                continue
            times = t + np.arange(lo, hi) * FRAME_S
            rows = np.minimum((times / dt).astype(np.int64), len(grid) - 1)
            np.maximum.at(grid, rows, fr[lo:hi][:, class_idx])
        pending.clear()

    for t, block, first, last in iter_audio_blocks(src, params.block_s, params.overlap_s):
        pending.append((t, block, first, last))
        if len(pending) >= params.batch:
            flush()
    if pending:
        flush()
    return grid


def track_list(src: Source) -> tuple[int, ...]:
    """The audio tracks of ``src`` also run on their own: those its analysis WAV mixes (copies
    of another track left out, :func:`cutpoint.ffmpeg_utils.source_tracks`), when it mixes two
    or more; () otherwise, or when the source cannot be probed (the mix only)."""
    try:
        info = probe(src.io_path)
    except (FFmpegError, OSError) as err:
        logger.debug(
            "%s: audio tracks not probed (%s); audio events of the mix only", src.name, err
        )
        return ()
    if info.audio_streams < 2:
        return ()
    found = source_tracks(src.io_path, info)
    tracks = tuple(range(info.audio_streams)) if found is None else tuple(found)
    return tracks if len(tracks) > 1 else ()


def cached_audio_events(src: Source, params: AudioParams) -> list[dict[str, Any]] | None:
    """Cached audio events of one source, or None on a cache miss (a hit may be empty).

    A file older than :data:`TRACKS_VERSION` is a miss for a source with tracks to run on their
    own (:func:`track_list`): it holds the mix's events only."""
    hit = cache.load_json(layer_cache_path(src.cdir, "audio", params.key()))
    if hit is None:
        return None
    if hit.get("tracks_v") != TRACKS_VERSION and track_list(src):
        return None
    return hit["events"]


def has_cached_events(src: Source, params: AudioParams) -> bool:
    """Whether a cache file of audio events (a file older than :data:`TRACKS_VERSION` too) is
    there for ``src`` and ``params``; an empty one counts."""
    return cache.load_json(layer_cache_path(src.cdir, "audio", params.key())) is not None


def has_no_audio(src: Source) -> bool:
    """Whether ``src`` has no cached 16 kHz audio to detect on (no audio track)."""
    return not src.audio_parts


def merge_track_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``events`` of the mix and of single tracks (``track``) with one per moment: of events
    of the same ``label`` that overlap, the one with the highest confidence is kept (the mix's
    on a tie). By start."""
    kept: list[dict[str, Any]] = []
    for e in sorted(events, key=lambda e: (-e["confidence"], "track" in e, e["t"])):
        if not any(
            k["label"] == e["label"] and overlaps(k["t"], k["end"], e["t"], e["end"]) for k in kept
        ):
            kept.append(e)
    return sorted(kept, key=lambda e: e["t"])


def peak_db(src: Source) -> float:
    """The peak level (dBFS) of the cached audio of ``src`` (-inf when it is all zeros)."""
    peak = 0.0
    for _t, block, _first, _last in iter_audio_blocks(src, 60.0):
        if len(block):
            peak = max(peak, float(np.abs(block).max()))
    return 20 * float(np.log10(peak)) if peak > 0 else float("-inf")


@dataclass(frozen=True)
class _Classes:
    """The AudioSet classes :func:`detect_audio_events` reads: their labels, model indices and
    the group each belongs to."""

    labels: list[str]
    idx: list[int]
    owner: list[int]


def _classes(params: AudioParams) -> _Classes:
    labels = load_labels()
    class_idx: list[int] = []
    owner: list[int] = []  # group index of each selected class
    for gi, g in enumerate(params.groups):
        for lab in g.labels:
            if lab not in labels:
                raise ValueError(f"AudioSet label {lab!r} not in {paths.panns_labels()}")
            class_idx.append(labels.index(lab))
            owner.append(gi)
    return _Classes(labels, class_idx, owner)


def _classify(
    src: Source, det: PannsDetector, params: AudioParams, cls: _Classes
) -> list[dict[str, Any]]:
    """The audio events of the cached audio of ``src`` (uncached, unlogged), by start."""
    probs = pooled_probabilities(src, det, params, cls.idx)
    dt = max(1, round(params.pool_s / FRAME_S)) * FRAME_S
    win = max(3, int(params.baseline_s / dt))
    events: list[dict[str, Any]] = []
    owner_arr = np.array(cls.owner)
    for gi, g in enumerate(params.groups):
        cols = np.flatnonzero(owner_arr == gi)
        gp = probs[:, cols].max(axis=1)
        top = probs[:, cols].argmax(axis=1)
        base = _rolling_median(gp, win)
        mask = (gp >= g.abs_thr) | (
            (gp >= g.rel_floor) & (gp >= g.rel_factor * base + g.rel_margin)
        )
        for sp in _spans(mask, gp, dt, params.merge_gap_s, g.min_dur):
            i_peak = round(sp["peak_t"] / dt)
            i_peak = min(max(i_peak, 0), len(top) - 1)
            events.append(
                {
                    "t": sp["start"],
                    "end": sp["end"],
                    "type": "audio",
                    "label": g.name,
                    "confidence": sp["peak"],
                    "mean": sp["mean"],
                    "peak_t": sp["peak_t"],
                    "top_class": cls.labels[cls.idx[cols[top[i_peak]]]],
                    "baseline": round(float(base[i_peak]), 3),
                    "relative": bool(sp["peak"] < g.abs_thr),
                    "seed": g.seed,
                }
            )
    events.sort(key=lambda e: e["t"])
    return events


def _sweep_track_tmp(cdir: Path) -> None:
    """Remove the temporary track folders in ``cdir`` that runs which are gone left behind (a
    hard kill cannot clean up), as :func:`cutpoint.ffmpeg_utils.sweep_tmp` does for files:
    only those of dead processes of this computer; a live process's stay, and so do those of
    another computer (its processes cannot be told)."""
    for tmp in cdir.glob(f"{TRACK_TMP_PREFIX}*"):
        fields = tmp.name[len(TRACK_TMP_PREFIX) :].split(".")
        if len(fields) < 3 or not fields[0].isdigit() or fields[1] != cache.host_tag():
            continue
        with contextlib.suppress(OSError):
            if not tmp.is_dir() or procs.pid_alive(int(fields[0]), tmp.stat().st_mtime):
                continue
            shutil.rmtree(tmp, ignore_errors=True)


def _track_events(
    src: Source, det: PannsDetector, params: AudioParams, cls: _Classes, tracks: tuple[int, ...]
) -> tuple[list[dict[str, Any]], bool]:
    """The audio events of each of ``tracks`` (indices) of ``src`` on its own, with its number
    from 1 (``track``, as the log lines count tracks), and whether the tracks could be read.

    Every track is extracted in one read per audio part (16 kHz mono, as the analysis WAV,
    into a temporary folder in the source's cache folder, removed after), and a silent one
    (:data:`SILENT_TRACK_DB`) is not run. A read that fails gives none (WARNING) and False."""
    io = src.io_path
    out: list[dict[str, Any]] = []
    silent: list[int] = []
    src.cdir.mkdir(parents=True, exist_ok=True)
    _sweep_track_tmp(src.cdir)
    with tempfile.TemporaryDirectory(
        prefix=f"{TRACK_TMP_PREFIX}{os.getpid()}.{cache.host_tag()}.",
        dir=src.cdir,
        ignore_cleanup_errors=True,
    ) as tmp:
        parts: dict[int, list[AudioPart]] = {i: [] for i in tracks}
        try:
            info = probe(io)
            for k, part in enumerate(src.audio_parts):
                dsts = {i: Path(tmp) / f"part{k}-track{i}.wav" for i in tracks}
                extract_tracks(io, dsts, info, start=part.offset, duration=part.duration)
                for i, wav in dsts.items():
                    parts[i].append(AudioPart(part.offset, wav, wav_duration(wav)))
        except (FFmpegError, OSError, EOFError, wave.Error) as err:
            logger.warning(
                "%s: its audio tracks could not be read one by one (%s); audio events of the "
                "mix only",
                src.name,
                err,
            )
            return [], False
        for i in tracks:
            one = Source(path=src.path, duration=src.duration, cdir=src.cdir, audio_parts=parts[i])
            if peak_db(one) < SILENT_TRACK_DB:
                silent.append(i)
                continue
            out += [{**e, "track": i + 1} for e in _classify(one, det, params, cls)]
    if silent:
        logger.info(
            "%s: audio track%s %s silent; not run on %s own",
            src.name,
            "s" if len(silent) > 1 else "",
            ", ".join(str(i + 1) for i in silent),
            "their" if len(silent) > 1 else "its",
        )
    return out, True


def detect_audio_events(
    src: Source, det: PannsDetector | None, params: AudioParams, force: bool = False
) -> list[dict[str, Any]]:
    """Detect audio events in one source (cached per source + parameters).

    A source whose analysis WAV mixes several tracks (:func:`track_list`) is also run on each
    track and the events are merged (:func:`merge_track_events`); a track's own carry its
    number from 1 (``track``).

    Args:
        src: Source with cached 16 kHz audio.
        det: Loaded detector, or None to only read the cache (returns [] on miss; a file older
            than :data:`TRACKS_VERSION` is read as it is).
        params: Detection parameters.
        force: Ignore the cache.

    Returns:
        Events ``{t, end, type: "audio", label, confidence, top_class, ...}``.
    """
    cpath = layer_cache_path(src.cdir, "audio", params.key())
    if not force and (hit := cached_audio_events(src, params)) is not None:
        return hit
    if det is None:
        old = None if force else cache.load_json(cpath)  # the mix's events: better than none
        return [] if old is None else old["events"]
    if not src.audio_parts:
        logger.warning("%s: no cached 16 kHz audio; run `cutpoint analyze` first", src.name)
        return []
    cls = _classes(params)
    t_start = time.perf_counter()
    events = _classify(src, det, params, cls)
    tracks = track_list(src)
    complete = True  # every track read: the file counts as of TRACKS_VERSION
    if tracks:
        own, complete = _track_events(src, det, params, cls, tracks)
        events = merge_track_events(events + own)
    if tracks and complete:
        logger.info(
            "%s: audio tracks %s also run one by one; %d of %d audio events are from one track",
            src.name,
            ", ".join(str(i + 1) for i in tracks),
            sum("track" in e for e in events),
            len(events),
        )
    elapsed = time.perf_counter() - t_start
    logger.info(
        "%s: %d audio events in %.1fs (%.0fx realtime)",
        src.name,
        len(events),
        elapsed,
        src.duration / max(elapsed, 1e-6),
    )
    cache.save_json(
        cpath,
        {
            "source": str(src.path),
            "params": params.key(),
            "tracks_v": TRACKS_VERSION if complete else None,  # None: read the tracks again
            "tracks": list(tracks),
            "elapsed_s": round(elapsed, 2),
            "events": events,
        },
    )
    return events
