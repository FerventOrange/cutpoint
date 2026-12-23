"""Crash / wipeout detection for action-cam footage (``cutpoint crashes``).

The older telemetry rule (:mod:`cutpoint.telemetry`: one impact >= 4 g
followed by a GPS stop) misses the crashes that matter most: a long tumble
keeps sliding down the slope at speed, so there is no stop right after the
biggest impact, and the accelerometer clips at 8 g per axis. This module
combines four independent kinds of evidence per candidate window:

* **telemetry** (full-rate GPMF IMU, cached per source as
  ``cache/<source>/crashimu-v<N>.npz`` on the 0.1 s grid, filled by the telemetry step's
  parse; parsed here, files on network storage are read through a GPMF-only remux of a few
  MB): repeated hard
  impacts and axis saturation, extreme vibration, off-axis rotation (pitch /
  roll; looking around is yaw), the camera's gravity vector turning away from
  its riding orientation (upside down, sideways), a speed collapse and lying
  still afterwards;
* **visual**: CLIP ViT-L/14 zero-shot crash prompts of the activity profile ("a
  blurry tumbling view", "a person lying on the ground after a fall", ...)
  against normal footage of the activity, on the cached ~1 fps keyframe embeddings of the visual
  layer (``cutpoint events``);
* **audio**: PANNs yell / scream and loudness from the cached voice layer, and
  laughter in the aftermath;
* **transcript**: crash words in the next few minutes ("you good?", "tumble",
  "yard sale", "ate it", "fell", ...).

A 1 fps keyframe sample is too coarse for a 1-2 s tumble, so the best
candidates are **confirmed densely**: their window is decoded at ``dense_fps``
(GPU-decoded seek, about 10 s of video each) and every frame is embedded with CLIP;
the dense crash-prompt score and the frame-to-frame view change (a tumble
spins the view; riding changes it smoothly) are cached per source and
window (``cache/<source>/crashdense-<hash>.json``).

Results go to ``<project>/crashes.json``: every candidate with its signals,
the five sub-scores (telemetry, visual, dense, audio, words), ``confidence``
(0-1), and the clip it deserves (lead-in
from ``lead_s`` before the first impact, through the aftermath: until the rider
is moving again, the talk about it ends or ``max_after_s``). ``cutpoint analyze
--style action-cam`` reads this file: candidates at or above the style's
``must_include_crash`` confidence become must-include clips that ``cutpoint clips``
always exports (rare events are underweighted by learned taste weights), and
the ``wipeout`` feature carries the confidence on the grid.

Nothing here is specific to one activity: the visual prompts and the transcript
words come from the project's activity profile (:mod:`cutpoint.activity`:
``--activity``, ``--context`` or detected from the footage); impacts, rotation,
gravity and stops work for any GoPro HERO 9-13 sport. Prompts passed through
:class:`CrashParams` override the profile. With a profile, each frame's crash share is
the larger of the profile's and that of ``generic`` (``floor_pos`` / ``floor_neg``), so
a discovered profile never sees less of a crash than ``--activity generic`` does.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import re
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from cutpoint import activity, cache, jsonout, memguard, progress
from cutpoint.dsp import bin_of
from cutpoint.projectfiles import CRASHES

logger = logging.getLogger(__name__)
# Why the run that calls detect_project has no visual layer (``analyze`` left the
# keyframes step out); None: the user can add it with ``cutpoint events``.
_NO_VISUAL_REASON: ContextVar[str | None] = ContextVar("no_visual_reason", default=None)


@contextlib.contextmanager
def no_visual_reason(reason: str | None) -> Iterator[None]:
    """Inside the block, the ``no_visual_layer`` warning gives ``reason`` instead of
    asking for ``cutpoint events``."""
    token = _NO_VISUAL_REASON.set(reason)
    try:
        yield
    finally:
        _NO_VISUAL_REASON.reset(token)


DT = 0.1
G = 9.80665
# 2: CLIP built with QuickGELU (dense scores and crash keys changed); 3: the crash share is
# at least generic's (floor prompts), a profile without negatives takes generic's (#932)
# 4: without an IMU the confidence is fused over the signals that exist, not 0.4 short
# 5: transcript words in any script are compared, a word with no letters or digits matches nothing (#1095)
CRASH_VERSION = 5
DENSE_VERSION = 3  # the dense cache's own version: the crash confidence change did not touch it
IMU_VERSION = 1
# Crops of a dense window's frames, kept in each window of the store; 2: portrait frames are
# cropped along the height (#1085 A182)
DENSE_CROPS = 2
CRASHES_FILE = CRASHES
CHECK_DIR = "crash_check"
# On-lift damping reaches this far past the event: the lift line and boarding
# jostle the camera just before the ride, and the GPS lift mask starts up to
# ~1 s after the chair departs.
LIFT_LEAD_S = 5.0
# The crashes that count (the trim rail, crash moments of ``analyze``, ``mix``): at least
# CRASH_FLOOR_MIN confidence and CRASH_FLOOR_REL of the best one in the project's crashes.json.
CRASH_FLOOR_MIN = 0.2
CRASH_FLOOR_REL = 0.6
# The audio sub-score is a yell or laugh against the source's own loudest 1% (its 99th
# percentile; one reference per source, :attr:`SourceInputs.voice_refs`), but never against
# less than the level where the voice layer starts to read laughter
# (:class:`cutpoint.events.voice.VoiceCalibration`: ``laugh_log_thr``, the cheer through its
# ``cheer_weight``): in a quiet source the loudest 1% is no yell, and it no longer scores 0.5
# (#1085 A189). Typical footage, with laughter around 1e-3, is above it and unchanged.
AUDIO_REF_LAUGH = 10**-3.7
AUDIO_REF_YELL = AUDIO_REF_LAUGH / 0.7


# --------------------------------------------------------------------------- params
@dataclass(frozen=True)
class CrashParams:
    """Thresholds and weights (the detection part is in the cache key).

    Attributes:
        impact_g: A 0.1 s bin at or above this |a| is an impact.
        hard_g: A "hard" impact (counted for tumbles).
        cluster_gap_s: Shocks closer than this belong to one event (events
            closer than 3 s are merged too: a tumble keeps going).
        still_kmh: GPS speed that counts as stopped.
        lead_s: Clip lead-in before the first impact (the approach).
        min_after_s: Aftermath always kept after the last impact.
        max_after_s: Aftermath cap after the last impact.
        max_clip_s: Total clip length cap.
        dense_fps: Frame rate of the confirm decode.
        dense_pre_s: Confirm window before the first impact.
        dense_post_s: Confirm window after the last impact.
        dense_top: Candidates per project that get the dense confirm.
        prefilter: Candidates below this pre-score (telemetry + visual + audio
            + transcript, before the dense step) are not confirmed.
        drop_from_kmh: A candidate below ``prefilter`` still gets the dense
            confirm when its GPS speed before the event was at least this and it
            fell to a stop (``still_kmh`` + 1, as in the telemetry score) within
            10 s after it: a fast rider stopped dead right after a shock. The
            dense score can only raise such a candidate's confidence.
        drop_top: At most this many such speed-drop candidates per project are
            confirmed on top of ``dense_top``.
        weights: Fusion weights of the sub-scores.
        pos, neg: Zero-shot prompts (CLIP ViT-L/14, the visual layer's model).
        words: Transcript cues (phrase -> weight, prefix match with a trailing ``*``).
        floor_pos, floor_neg: The incident prompts of ``generic``
            (:func:`cutpoint.activity.generic_incident`): a frame's crash share is the larger
            of the ``pos`` / ``neg`` one and this one. None: ``pos`` / ``neg`` alone.

    ``pos``, ``neg`` and ``words`` left None come from the project's activity profile
    (:func:`detect_project` resolves it, :meth:`with_profile`, which also sets the floor);
    given ones override it.
    """

    impact_g: float = 4.0
    hard_g: float = 6.0
    cluster_gap_s: float = 1.5
    still_kmh: float = 3.0
    lead_s: float = 5.0
    min_after_s: float = 8.0
    max_after_s: float = 30.0
    max_clip_s: float = 40.0
    dense_fps: float = 5.0
    dense_pre_s: float = 4.0
    dense_post_s: float = 6.0
    dense_top: int = 15
    prefilter: float = 0.2
    drop_from_kmh: float = 40.0
    drop_top: int = 5
    weights: tuple[tuple[str, float], ...] = (
        ("telemetry", 0.40),
        ("visual", 0.15),
        ("dense", 0.20),
        ("audio", 0.10),
        ("words", 0.15),
    )
    pos: tuple[str, ...] | None = None
    neg: tuple[str, ...] | None = None
    words: tuple[tuple[str, float], ...] | None = None
    floor_pos: tuple[str, ...] | None = None
    floor_neg: tuple[str, ...] | None = None

    def key(self) -> str:
        """Short hash of everything that changes results (+ code version)."""
        return cache.params_hash({**asdict(self), "v": CRASH_VERSION})

    def dense_key(self) -> str:
        """Hash of what the dense decode depends on (prompts, floor prompts, fps)."""
        return cache.params_hash(
            {
                "fps": self.dense_fps,
                "pos": self.pos,
                "neg": self.neg,
                "floor": (self.floor_pos, self.floor_neg),
                "v": DENSE_VERSION,
            }
        )

    @property
    def resolved(self) -> bool:
        """Whether prompts and words are all set (no activity profile needed)."""
        return None not in (self.pos, self.neg, self.words)

    def with_profile(self, profile: dict[str, Any]) -> CrashParams:
        """These params with an activity profile's incident prompts and words where
        they are None, and the floor prompts of ``generic`` where those are None."""
        inc = profile["incident"]
        floor = activity.generic_incident() if None in (self.floor_pos, self.floor_neg) else {}
        return replace(
            self,
            pos=tuple(inc["pos"]) if self.pos is None else self.pos,
            neg=tuple(inc["neg"]) if self.neg is None else self.neg,
            words=tuple(inc["words"].items()) if self.words is None else self.words,
            floor_pos=tuple(floor["pos"]) if self.floor_pos is None else self.floor_pos,
            floor_neg=tuple(floor["neg"]) if self.floor_neg is None else self.floor_neg,
        )


# --------------------------------------------------------------------------- IMU grids
def _gpmf_copy(src: Path, tmp: Path) -> Path | None:
    """GPMF-only MP4 of ``src`` in ``tmp`` (ffmpeg reads just that track's chunks).

    telemetry-parser reads only the metadata and GPMF chunks of the file it is
    given; remuxing the "GoPro MET" track alone reads a few MB from slow or
    network storage.
    """
    from cutpoint.errors import FFmpegError  # noqa: PLC0415
    from cutpoint.ffmpeg_utils import run  # noqa: PLC0415
    from cutpoint.telemetry import gpmd_stream_index  # noqa: PLC0415

    idx = gpmd_stream_index(src)
    if idx is None:
        return None
    dst = tmp / f"{src.stem}.gpmf.mp4"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(src),
        "-map",
        f"0:{idx}",
        "-c",
        "copy",
        "-copy_unknown",
        "-metadata:s:0",
        "handler_name=GoPro MET",
        "-f",
        "mov",
        str(dst),
    ]
    try:
        run(cmd, timeout=600)
    except (OSError, FFmpegError):
        return None
    return dst if dst.exists() and dst.stat().st_size > 0 else None


def _full_scale(groups: list[Any], key: str) -> float | None:
    """Per-axis full scale of a GPMF stream in its own unit (int16 max / SCAL)."""
    for g in groups:
        v = g.get(key)
        if isinstance(v, dict) and v.get("Scale"):
            sc = v["Scale"]
            sc = sc[0] if isinstance(sc, list | tuple) else sc
            try:
                return 32767.0 / float(sc)
            except (TypeError, ValueError, ZeroDivisionError):
                return None
    return None


def _is_insta360(groups: list[Any]) -> bool:
    """True for telemetry-parser output of an Insta360 file (trailer metadata)."""
    return any(
        isinstance(g.get("Default"), dict) and "Metadata" in g["Default"] for g in groups[:2]
    )


def _grav_stream(groups: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Camera-fused gravity vector (GRAV, HERO 9+): times and unit vectors."""
    ts, vs = [], []
    pays = []
    for g in groups:
        v = g.get("GravityVector")
        if isinstance(v, dict) and "TimestampUs" in v and v.get("Data"):
            pays.append((int(v["TimestampUs"]) / 1e6, v["Data"]))
    for i, (t, data) in enumerate(pays):
        span = (pays[i + 1][0] - t) if i + 1 < len(pays) else len(data) / 30.0
        for k, d in enumerate(data):
            if isinstance(d, dict):
                ts.append(t + k * span / len(data))
                vs.append((d.get("x", 0.0), d.get("y", 0.0), d.get("z", 0.0)))
    if not ts:
        return np.zeros(0), np.zeros((0, 3))
    v = np.asarray(vs, float)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    return np.asarray(ts), v


def _compute_imu(
    read_path: Path, duration: float, force: bool = False
) -> dict[str, np.ndarray] | None:
    from cutpoint.telemetry import parse_imu  # noqa: PLC0415

    # ``force`` (``crashes --force``) logs a parse failure at INFO: the grids are then
    # recomputed before ``telemetry.extract`` runs, which may hit its cache. Unforced:
    # DEBUG, as telemetry.extract (run first on the same source) logged it at INFO.
    return _grids_of(parse_imu(read_path, logging.INFO if force else logging.DEBUG), duration)


def _grids_of(
    parsed: tuple[Any, list[Any], np.ndarray, np.ndarray, np.ndarray] | None, duration: float
) -> dict[str, np.ndarray] | None:
    """The IMU grids of a :func:`cutpoint.telemetry.parse_imu` result (None: no IMU)."""
    from cutpoint.telemetry import gravity  # noqa: PLC0415

    if parsed is None or len(parsed[2]) < 10:
        return None
    _, groups, t, acc, gyr = parsed
    n = max(1, int(duration / DT) + 1)
    fs = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    idx = np.clip((t / DT).astype(int), 0, n - 1)
    am = np.linalg.norm(acc, axis=1) / G
    fs_acc = _full_scale(groups, "Accelerometer")
    if _is_insta360(groups):  # X3: the stream's full scale is in g (+-32 g per axis)
        sat = np.abs(acc).max(1) >= 0.985 * (fs_acc or 32.0) * G
    elif fs_acc:
        sat = np.abs(acc).max(1) >= 0.985 * fs_acc
    else:
        sat = am >= 7.9
    gdeg = np.linalg.norm(gyr, axis=1)  # normalized_imu gives deg/s
    # Off-axis rotation: the gyro component perpendicular to gravity (1 s
    # low-pass of the accelerometer). Looking around / turning is yaw about
    # gravity; a fall pitches and rolls the head.
    grav_lp = gravity(acc, int(fs))
    yaw = (gyr * grav_lp).sum(1)
    perp = np.linalg.norm(gyr - yaw[:, None] * grav_lp, axis=1)
    dt = np.diff(t, prepend=t[0])
    dt = np.clip(dt, 0, 0.05)

    def bmax(v: np.ndarray) -> np.ndarray:
        out = np.zeros(n)
        np.maximum.at(out, idx, v)
        return out

    def bsum(v: np.ndarray) -> np.ndarray:
        return np.bincount(idx, weights=v, minlength=n)[:n]

    grids = {
        "acc_g": bmax(am),
        "sat": bmax(sat.astype(float)),
        "gyro_dps": bmax(gdeg),
        "rot_deg": bsum(gdeg * dt),
        "offaxis_deg": bsum(perp * dt),
    }
    # Gravity direction: the camera's fused GRAV stream when present (robust
    # while tumbling), else a 0.5 s low-pass of the accelerometer.
    gt, gv = _grav_stream(groups)
    if len(gt) < 10:
        gt, gv = t, gravity(acc, int(fs / 2))
    gi = np.clip((gt / DT).astype(int), 0, n - 1)
    cnt = np.bincount(gi, minlength=n)[:n]
    for k, axis in enumerate("xyz"):
        s = np.bincount(gi, weights=gv[:, k], minlength=n)[:n]
        grids[f"grav_{axis}"] = np.divide(s, cnt, out=np.full(n, np.nan), where=cnt > 0)
    grids["imu_hz"] = np.array([fs])
    return grids


def imu_grids(
    src: Path, duration: float, force: bool = False, tmp_dir: Path | None = None
) -> dict[str, np.ndarray] | None:
    """Crash-relevant IMU grids of one source (0.1 s bins), cached per source.

    Grids: ``acc_g`` (peak |a|, g), ``sat`` (1 if an accelerometer axis hit
    full scale), ``gyro_dps`` (peak rotation rate), ``rot_deg`` / ``offaxis_deg``
    (rotation per bin: total, and perpendicular to gravity), ``grav_x/y/z``
    (camera gravity direction, unit vector; NaN without data).

    Args:
        src: Source (original path; ``source_remap`` and the stage apply).
        duration: Container duration (sets the grid length).
        force: Ignore the cache.
        tmp_dir: Where the GPMF-only remux of a remote file goes.
    """
    from cutpoint.telemetry import imu_read_path  # noqa: PLC0415

    path = _imu_cache(src)
    if not force and (z := cache.load_npz(path)) is not None:
        if "none" in z:
            if z["none"][0] > 0:  # an old "none" (zeros) may follow a read error: read again
                return None
        else:
            return {k: v.astype(np.float64) for k, v in z.items()}
    io, _, read_path, unstaged = imu_read_path(src)
    t0 = time.perf_counter()
    grids = None
    if unstaged:
        with tempfile.TemporaryDirectory(dir=tmp_dir) as tmp:
            small = _gpmf_copy(io, Path(tmp))
            if small is not None:
                try:
                    grids = _compute_imu(small, duration, force)
                except Exception as err:  # noqa: BLE001 - the parser raises plain Exceptions
                    # the copy is unreadable: the full file below says if the source is
                    logger.debug("%s: GPMF copy not read (%s)", src.name, err)
    if grids is None:
        grids = _compute_imu(read_path, duration, force)
    _save_imu(path, grids)
    if grids is None:
        return None
    logger.info(
        "%s: crash IMU grids in %.1fs (%.0f Hz)",
        src.name,
        time.perf_counter() - t0,
        float(grids["imu_hz"][0]),
    )
    return grids


def _imu_cache(src: Path) -> Path:
    return cache.source_dir(src) / f"crashimu-v{IMU_VERSION}.npz"


def _save_imu(path: Path, grids: dict[str, np.ndarray] | None) -> None:
    if grids is None:
        cache.save_npz(path, none=np.ones(1))  # no IMU in the file (a read error raises)
    else:
        arrays: dict[str, Any] = {k: v.astype(np.float32) for k, v in grids.items()}
        cache.save_npz(path, **arrays)


def cache_imu_grids(
    src: Path,
    duration: float,
    parsed: tuple[Any, list[Any], np.ndarray, np.ndarray, np.ndarray] | None,
) -> None:
    """Fill the :func:`imu_grids` cache of ``src`` from a parse already made (by
    :func:`cutpoint.telemetry.extract`), so the file is not parsed a second time.

    A valid cache is kept as it is. A file without telemetry (None) and an empty IMU result
    are cached as "none"; a read error never gets here (it raises in the parse).
    """
    path = _imu_cache(src)
    if cache.load_npz(path) is None:
        _save_imu(path, _grids_of(parsed, duration))


# --------------------------------------------------------------------------- dense confirm
def decode_window(
    path: Path, t0: float, t1: float, fps: float, width: int = 448
) -> tuple[np.ndarray, np.ndarray]:
    """Frames of ``[t0, t1]`` at ``fps`` (one seek, GPU decode when available).

    Returns:
        ``(times (N,), frames (N, H, W, 3) uint8 RGB)``; empty arrays on failure.
    """
    from cutpoint.errors import FFmpegError  # noqa: PLC0415
    from cutpoint.ffmpeg_utils import decode_raw, probe  # noqa: PLC0415

    info = probe(path)
    height = round(width * info.height / max(1, info.width) / 2) * 2
    t0 = max(0.0, t0)
    dur = max(0.2, min(t1, info.duration) - t0)
    try:
        got = list(
            decode_raw(
                path,
                size=(width, height),
                # fps before scale: after it, ffmpeg 7.1 can drop the last frame (#1899)
                vf=f"fps={fps:g},scale={width}:{height}:flags=area,format=rgb24",
                vf_cuda=f"scale_cuda={width}:{height}:format=nv12,hwdownload,format=nv12,fps={fps:g},format=rgb24",
                start=t0,
                duration=dur,
                stamp_fps=fps,
                timeout=300,
            )
        )
    except FFmpegError as err:
        logger.debug("dense decode %s %.1f-%.1fs failed: %s", path.name, t0, t0 + dur, err)
        got = []
    if not got:
        return np.zeros(0), np.zeros((0, height, width, 3), np.uint8)
    return np.array([t for t, _ in got]), np.stack([f for _, f in got])


class ClipEncoder:
    """CLIP ViT-L/14 image tower only (the visual layer's model and weights)."""

    def __init__(self, device: str | None = None) -> None:
        from cutpoint.events import paths  # noqa: PLC0415
        from cutpoint.events.visual import CLIP_MEAN, CLIP_STD, load_clip  # noqa: PLC0415

        paths.apply_torch_home()
        import open_clip  # noqa: F401, PLC0415 - fails first without the events extra
        import torch  # noqa: PLC0415

        self.torch = torch
        self.device = memguard.device_for(  # the GPU short of memory: on the CPU (float32)
            "clip", device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        model = load_clip()  # local files only
        self.model = model.eval().to(self.device, self.dtype)
        self.on_device = True
        self.mean = torch.tensor(CLIP_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=self.device).view(1, 3, 1, 1)

    @classmethod
    def from_visual(cls, models: Any) -> ClipEncoder:
        """The CLIP model the visual layer has loaded (a ``VisualModels``), without
        loading it again; same device, dtype and normalisation.

        The model waits on the CPU (the visual layer's close then frees its VRAM)
        and moves back to ``device`` on the first :meth:`embed`, through
        :func:`cutpoint.memguard.device_for` as a fresh load: on the CPU (float32) with a
        WARNING when the GPU's memory is short by then.
        """
        enc = cls.__new__(cls)
        enc.torch, enc.device, enc.dtype = models.torch, models.device, models.dtype
        enc.model, enc.mean, enc.std = models.clip.to("cpu"), models.mean, models.std
        enc.on_device = False
        return enc

    def embed(self, frames: np.ndarray, batch: int = 32, centre: bool = False) -> np.ndarray:
        """``(N, 3, 768)`` L2-normalised embeddings of left / centre / right crops; with
        ``centre`` ``(N, 1, 768)`` of the centre crop alone (the light frame index, #989).
        Portrait frames are cropped top / centre / bottom, as the visual layer does."""
        from cutpoint.events.visual import embed_crops, square_crops  # noqa: PLC0415

        assert self.model is not None  # not closed
        torch = self.torch
        if not self.on_device:
            # the VRAM checked when the visual layer loaded may be taken since (#721)
            device = memguard.device_for("clip", self.device) if self.device != "cpu" else "cpu"
            if device != self.device:
                self.device, self.dtype = device, torch.float32
                self.mean, self.std = self.mean.to(device), self.std.to(device)
                self.model = self.model.to(device, self.dtype)
            else:
                self.model = self.model.to(self.device)
            self.on_device = True
        crops = 1 if centre else 3
        out = []
        for i in range(0, len(frames), batch):
            x = torch.from_numpy(frames[i : i + batch]).to(self.device).permute(0, 3, 1, 2)
            x = x.float() / 255
            b = x.shape[0]
            sq = square_crops(x)
            c = sq[1] if centre else torch.cat(sq, 0)
            # the visual layer's resize, normalisation and CLIP pass (#1085 A357)
            e = embed_crops(torch, self.model, self.mean, self.std, self.dtype, c)
            out.append(e.view(crops, b, -1).permute(1, 0, 2).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, crops, 768), np.float32)

    def close(self) -> None:
        """Release the model and GPU memory (again: no-op)."""
        from cutpoint.events.common import free_torch  # noqa: PLC0415

        if self.model is None:
            return
        self.model = None
        free_torch()


def crash_prompt_scores(emb: np.ndarray, params: CrashParams) -> np.ndarray:
    """Zero-shot crash share per frame (mean over the crops), ``emb`` (N, 3, 768): the
    larger of the ``pos`` / ``neg`` share and the floor's (:class:`CrashParams`)."""
    from cutpoint.events.visual import prompt_score  # noqa: PLC0415

    if not len(emb):
        return np.zeros(0)
    assert params.pos is not None and params.neg is not None  # with_profile
    share = prompt_score(emb, params.pos, params.neg).mean(1)
    floor_pos, floor_neg = params.floor_pos, params.floor_neg
    if floor_pos is None or floor_neg is None or (floor_pos, floor_neg) == (params.pos, params.neg):
        return share
    return np.maximum(share, prompt_score(emb, floor_pos, floor_neg).mean(1))


def view_change(emb: np.ndarray) -> np.ndarray:
    """1 - cosine similarity of consecutive frames (centre crop), first frame 0."""
    if len(emb) < 2:
        return np.zeros(len(emb))
    c = emb[:, 1].astype(np.float32)
    sim = (c[1:] * c[:-1]).sum(1)
    return np.r_[0.0, 1.0 - sim]


# --------------------------------------------------------------------------- per-source inputs
@dataclass
class SourceInputs:
    """Everything cached about one source that the detector reads."""

    path: Path
    duration: float
    tel: Any = None  # cutpoint.telemetry.Telemetry
    imu: dict[str, np.ndarray] | None = None
    voice: dict[str, np.ndarray] | None = None
    visual: Any = None  # cutpoint.events.visual.VisualData
    words: list[dict[str, Any]] | None = None
    transcript: str | None = None  # words_stamp of ``words`` as read (None: not read)
    hits: list[tuple[float, float, str]] = field(default_factory=list)
    flip: np.ndarray | None = None
    kf_crash: np.ndarray | None = None
    lift: np.ndarray | None = None  # telemetry lift mask | 360 CLIP lift rides

    # Per-source constants the per-candidate scorers read: computed once per source.
    @functools.cached_property
    def offaxis_1s(self) -> np.ndarray | None:
        """Off-axis rotation per 1 s (deg), from the IMU grid; None without one."""
        if self.imu is None or "offaxis_deg" not in self.imu:
            return None
        return np.convolve(self.imu["offaxis_deg"], np.ones(10), mode="same")

    @functools.cached_property
    def visual_t(self) -> np.ndarray | None:
        """Keyframe times as float; None without a visual layer."""
        return None if self.visual is None else self.visual.t.astype(float)

    @functools.cached_property
    def voice_refs(self) -> tuple[np.ndarray, float, float] | None:
        """``(yell, yell reference, laugh reference)`` of the voice layer (at least
        :data:`AUDIO_REF_YELL` and :data:`AUDIO_REF_LAUGH`); None without one."""
        v = self.voice
        if v is None:
            return None
        yell = np.maximum(v["raw_cheer"], v["hp_cheer"])
        return (
            yell,
            max(float(np.percentile(yell, 99)), AUDIO_REF_YELL),
            max(float(np.percentile(v["hp_laugh"], 99)), AUDIO_REF_LAUGH),
        )

    @property
    def name(self) -> str:
        """File name."""
        return self.path.name


def _telemetry_or_none(read: Callable[[], Any], src: Path, warn: bool = True) -> tuple[Any, bool]:
    """``(read(), False)``, or ``(None, True)`` when the telemetry cannot be read: the source
    is then scored without it for this run (a WARNING and a ``step_failed`` warning name it,
    unless ``warn`` is False; nothing is cached).

    Raises:
        LowMemoryError: Too little memory (also an out-of-memory error).
    """
    from cutpoint.events.pipeline import SourceGuard  # noqa: PLC0415

    try:
        return read(), False
    except Exception as err:  # noqa: BLE001 - one unreadable source, logged
        SourceGuard(
            "crash detection",
            message="{name}: telemetry not read ({err}); scored without it",
            debug_what="telemetry",
            log=logger,
        ).skip(err, src.name, src, warn=warn)
        return None, True


def words_stamp(words: list[dict[str, Any]] | None) -> str:
    """A hash of a source's transcript words (:func:`cutpoint.sources.source_words`; None:
    untranscribed): stored with each crash as ``transcript_stamp``, so a crash found from another
    transcript than the one cached now is not reused (:func:`transcript_now`)."""
    return cache.params_hash(words, 16)


def transcript_now(src: str, language: str | None) -> str | None:
    """:func:`words_stamp` of the words :func:`load_inputs` would read for ``src`` now
    (``language`` as there); None when they cannot be read (the source is not reachable)."""
    from cutpoint.sources import source_words  # noqa: PLC0415

    try:
        return words_stamp(source_words(Path(src), language))
    except OSError:
        return None


def transcript_mtime_ns(src: str | Path) -> int | None:
    """The modification time (ns) of the newest cached transcript (``transcript-*.json``) in the
    part folders of ``src`` (:func:`cutpoint.sources.parts`); None without one or when it cannot
    be read."""
    from cutpoint.sources import parts  # noqa: PLC0415

    try:
        times = [
            f.stat().st_mtime_ns for p in parts(Path(src)) for f in p.cdir.glob("transcript-*.json")
        ]
    except OSError:
        return None
    return max(times, default=None)


def file_mtime_ns(path: Path) -> int | None:
    """The modification time (ns) of ``path``, None when it cannot be read."""
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def unstamped_ok(src: str | Path, written_ns: int | None) -> bool:
    """Whether a result without a transcript stamp (written before results recorded one), in a
    file last written at ``written_ns``, may be reused: unless the newest cached transcript of
    ``src`` (:func:`transcript_mtime_ns`) is newer than that file. A source without a cached
    transcript, or a time that cannot be read, shows no change: reused."""
    made = transcript_mtime_ns(src)
    return made is None or written_ns is None or made <= written_ns


def load_inputs(
    src: Path,
    duration: float,
    params: CrashParams,
    tmp_dir: Path | None = None,
    language: str | None = None,
) -> SourceInputs:
    """Gather the cached layers of one source (computing only the IMU grids); its words
    from the transcript of ``language`` (:func:`cutpoint.sources.source_words`)."""
    from cutpoint.events import visual as V  # noqa: PLC0415
    from cutpoint.events import voice as VO  # noqa: PLC0415
    from cutpoint.mix import lift_rides  # noqa: PLC0415
    from cutpoint.sources import source_words  # noqa: PLC0415
    from cutpoint.telemetry import extract  # noqa: PLC0415
    from cutpoint.transcribe import keyword_hits  # noqa: PLC0415

    inp = SourceInputs(path=src, duration=duration)
    inp.tel, tel_failed = _telemetry_or_none(lambda: extract(src, duration), src)
    # one warning per source: the IMU read of a source whose telemetry failed is DEBUG only
    inp.imu, _ = _telemetry_or_none(
        lambda: imu_grids(src, duration, tmp_dir=tmp_dir), src, warn=not tel_failed
    )
    inp.voice = VO.load_voice(src)
    inp.visual = V.load_visual(src)
    inp.words = source_words(src, language)
    inp.transcript = words_stamp(inp.words)
    if inp.words:
        assert params.words is not None  # with_profile
        inp.hits = keyword_hits(inp.words, dict(params.words))
    if inp.imu is not None:
        inp.flip = _flip_deg(inp)
    if inp.visual is not None and len(inp.visual.t):
        inp.kf_crash = crash_prompt_scores(inp.visual.emb, params)
    tel_lift = _grid(inp, "lift_mask")
    n = len(tel_lift) if tel_lift is not None else max(1, int(duration / DT) + 1)
    rides = lift_rides(src, n)
    if rides is not None:
        inp.lift = rides if tel_lift is None else np.maximum(tel_lift, rides)
    return inp


def _flip_deg(inp: SourceInputs) -> np.ndarray:
    """Angle (deg) between the camera's gravity direction and its riding orientation.

    The riding orientation is the median gravity direction while moving
    (> 10 km/h, not on a lift); without GPS, the median over the whole clip.
    """
    g = inp.imu
    assert g is not None  # the caller checked
    grav = np.stack([g["grav_x"], g["grav_y"], g["grav_z"]], 1)
    ok = np.isfinite(grav).all(1)
    sel = ok.copy()
    if inp.tel is not None:
        n = min(len(sel), inp.tel.n)
        sp = np.nan_to_num(inp.tel.grid["speed_kmh"][:n])
        moving = np.zeros(len(sel), bool)
        moving[:n] = (sp > 10) & (inp.tel.grid["lift_mask"][:n] == 0)
        if (ok & moving).sum() > 100:
            sel = ok & moving
    if not sel.any():
        return np.zeros(len(grav))
    base = np.median(grav[sel], 0)
    base /= np.linalg.norm(base) + 1e-9
    cos = np.nan_to_num(grav @ base, nan=1.0)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _grid(inp: SourceInputs, key: str) -> np.ndarray | None:
    if inp.tel is None or key not in inp.tel.grid:
        return None
    return inp.tel.grid[key]


def _seg(x: np.ndarray | None, a: float, b: float) -> np.ndarray:
    """Finite values of a 0.1 s grid between ``a`` and ``b`` seconds."""
    if x is None:
        return np.zeros(0)
    i, j = max(0, bin_of(a, DT)), min(len(x), bin_of(b, DT) + 1)
    s = np.asarray(x[i:j], float) if j > i else np.zeros(0)
    return s[np.isfinite(s)]


def _smax(x: np.ndarray | None, a: float, b: float, default: float = 0.0) -> float:
    s = _seg(x, a, b)
    return float(s.max()) if s.size else default


def _smed(x: np.ndarray | None, a: float, b: float) -> float | None:
    s = _seg(x, a, b)
    return float(np.median(s)) if s.size else None


def _clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


# --------------------------------------------------------------------------- telemetry
def _shock_spans(inp: SourceInputs, p: CrashParams) -> list[tuple[float, float]]:
    """``(first, last)`` shock times: impacts, very fast spins, off-axis rotation."""
    g = inp.imu
    off1 = inp.offaxis_1s  # deg per 1 s
    assert g is not None and off1 is not None  # the caller checked the IMU
    shock = (g["acc_g"] >= p.impact_g) | (g["gyro_dps"] >= 900) | (off1 >= 150)
    idx = np.flatnonzero(shock)
    spans: list[list[int]] = []
    gap = int(p.cluster_gap_s / DT)
    for i in idx:
        if spans and i - spans[-1][1] <= gap:
            spans[-1][1] = int(i)
        else:
            spans.append([int(i), int(i)])
    return [(a * DT, b * DT) for a, b in spans]


def telemetry_features(inp: SourceInputs, t0: float, t1: float, p: CrashParams) -> dict[str, Any]:
    """Telemetry evidence for an event from ``t0`` (first shock) to ``t1`` (last)."""
    g = inp.imu or {}
    off1 = inp.offaxis_1s
    acc = g.get("acc_g")
    speed, vib = _grid(inp, "speed_kmh"), _grid(inp, "vibration")
    still = _grid(inp, "still_mask")
    lift = inp.lift if inp.lift is not None else _grid(inp, "lift_mask")
    hard = int((_seg(acc, t0, t1) >= p.hard_g).sum())
    sat = int(_seg(g.get("sat"), t0, t1).sum())
    v_before = _smed(speed, t0 - 4.0, t0 - 0.5)
    v_peak_before = _smax(speed, t0 - 5.0, t0, default=float("nan"))
    sp_after = _seg(speed, t1, t1 + 10.0)
    v_min_after = float(sp_after.min()) if sp_after.size else None
    still_after = float(np.mean(_seg(still, t1, t1 + 15.0))) if still is not None else 0.0
    vib_before = _smed(vib, t0 - 4.0, t0 - 0.5) or 0.0
    f = {
        "peak_g": round(_smax(acc, t0, t1), 2),
        "hard_impacts": hard,
        "saturated": sat,
        "gyro_dps": round(_smax(g.get("gyro_dps"), t0, t1), 0),
        "offaxis_deg_1s": round(_smax(off1, t0 - 0.5, t1 + 0.5), 0),
        "vibration_g": round(_smax(vib, t0, t1), 2),
        "flip_deg": round(_smax(inp.flip, t0, t1 + 5.0), 0),
        "flip_after_deg": round(_smed(inp.flip, t1 + 1.0, t1 + 5.0) or 0.0, 0),
        "speed_before_kmh": None if v_before is None else round(v_before, 1),
        "speed_min_after_kmh": None if v_min_after is None else round(v_min_after, 1),
        "still_after": round(still_after, 2),
        "on_lift": bool(_smax(lift, t0, t1 + LIFT_LEAD_S) > 0),
    }
    # Moving before the event: GPS, else riding vibration (camera handling while
    # standing spins and flips the camera too).
    if v_before is not None:
        moving = _clip01((max(v_before, np.nan_to_num(v_peak_before)) - 4.0) / 8.0)
    else:
        moving = _clip01((vib_before - 0.06) / 0.1)
    stopped = 0.0
    if v_min_after is not None and v_before is not None:
        stopped = float(v_min_after <= p.still_kmh + 1.0)
    stopped = max(stopped, still_after)
    parts = {
        "impact": _clip01((f["peak_g"] - 5.0) / 5.0),
        "repeat": _clip01((hard - 1) / 5.0),
        "saturation": _clip01((sat - 1) / 3.0),
        "spin": max(
            _clip01((f["offaxis_deg_1s"] - 150.0) / 200.0), _clip01((f["gyro_dps"] - 900.0) / 900.0)
        ),
        "vibration": _clip01((f["vibration_g"] - 1.2) / 0.8),
        "flip": max(
            _clip01((f["flip_deg"] - 70.0) / 60.0),
            _clip01((f["flip_after_deg"] - 45.0) / 45.0) * stopped,
        ),
        "stop": stopped,
    }
    w = {
        "impact": 0.15,
        "repeat": 0.2,
        "saturation": 0.1,
        "spin": 0.2,
        "vibration": 0.15,
        "flip": 0.15,
        "stop": 0.15,
    }
    raw = sum(w[k] * v for k, v in parts.items())
    score = _clip01(raw) * (0.3 + 0.7 * moving) * (0.2 if f["on_lift"] else 1.0)
    f["parts"] = {k: round(v, 2) for k, v in parts.items()}
    f["moving_before"] = round(moving, 2)
    f["score"] = round(score, 3)
    return f


# --------------------------------------------------------------------------- other evidence
def visual_feature(inp: SourceInputs, t0: float, t1: float) -> dict[str, Any]:
    """Keyframe (~1 fps) zero-shot crash score around the event."""
    if inp.kf_crash is None:
        return {"score": 0.0, "kf_max": None}
    t = inp.visual_t
    assert t is not None  # kf_crash comes with a visual layer
    sel = (t >= t0 - 0.5) & (t <= t1 + 5.0)
    if not sel.any():
        return {"score": 0.0, "kf_max": None}
    vals = np.sort(inp.kf_crash[sel])[::-1]
    top = float(vals[:2].mean())  # two frames, so one odd frame does not decide
    return {
        "score": round(_clip01((top - 0.6) / 0.3), 3),
        "kf_max": round(float(vals[0]), 3),
    }


def audio_feature(inp: SourceInputs, t0: float, t1: float) -> dict[str, Any]:
    """Yell / scream at the event and laughter in the aftermath (voice layer)."""
    refs = inp.voice_refs
    if refs is None:
        return {"score": 0.0}
    v = inp.voice
    assert v is not None  # refs come with a voice layer
    yell, ref_y, ref_l = refs
    y = _smax(yell, t0 - 1.0, t1 + 6.0)
    lg = _smax(v["hp_laugh"], t1, t1 + 30.0)
    s_y = _clip01(np.log10(max(y, 1e-6) / ref_y) / np.log10(4.0) + 0.5)
    s_l = _clip01(np.log10(max(lg, 1e-6) / ref_l) / np.log10(4.0) + 0.5)
    return {
        "score": round(max(s_y, 0.7 * s_l), 3),
        "yell": round(y, 4),
    }


def words_feature(
    inp: SourceInputs, t0: float, t1: float, horizon_s: float = 240.0
) -> dict[str, Any]:
    """Crash words said during and after the event (decaying over ~90 s)."""
    total, found = 0.0, []
    for t, w, phrase in inp.hits:
        if t0 - 1.0 <= t <= t1 + horizon_s:
            total += w * float(np.exp(-max(0.0, t - t1) / 90.0))
            found.append((round(t, 1), phrase))
    return {
        "score": round(1.0 - float(np.exp(-total)), 3),
        "sum": round(total, 2),
        "phrases": found[:12],
    }


def _fuse(scores: dict[str, float], weights: dict[str, float], use: tuple[str, ...]) -> float:
    tot = sum(weights[k] for k in use)
    return sum(weights[k] * scores.get(k, 0.0) for k in use) / max(tot, 1e-9)


def _fused(
    scores: dict[str, float], tel: dict[str, Any] | None, use: tuple[str, ...]
) -> tuple[str, ...]:
    """The signals of ``use`` that exist (``scores`` has them): without an IMU
    (``tel["absent"]``) telemetry is left out, so the weights of the others are renormalised
    instead of keeping its share of the denominator at 0."""
    absent = bool((tel or {}).get("absent"))
    return tuple(k for k in use if k in scores and not (k == "telemetry" and absent))


# --------------------------------------------------------------------------- candidates
def candidate_events(inp: SourceInputs, p: CrashParams) -> list[dict[str, Any]]:
    """Event spans of one source: telemetry shocks, plus strong spoken cues with
    no telemetry event before them (a friend's fall, a crash without GPMF)."""
    cands: list[dict[str, Any]] = []
    if inp.imu is not None:
        merged: list[list[float]] = []
        for a, b in _shock_spans(inp, p):
            if merged and a - merged[-1][1] <= 3.0:  # a tumble keeps going
                merged[-1][1] = b
            else:
                merged.append([a, b])
        cands += [{"t0": round(a, 1), "t1": round(b, 1), "origin": "telemetry"} for a, b in merged]
    cue_t: list[float] = []
    for t, w, _ in sorted(inp.hits):
        if w < 0.8 or any(abs(t - c) < 45 for c in cue_t):
            continue
        cue_t.append(t)
        # Words explained by a telemetry event: 90 s after a weak one, 5 min after
        # a strong one (a big crash is talked about for a while).
        explained = False
        for c in cands:
            if c["origin"] != "telemetry" or not c["t0"] - 1 <= t <= c["t1"] + 300:
                continue
            if "_tel" not in c:
                c["_tel"] = telemetry_features(inp, c["t0"], c["t1"], p)["score"]
            s = c["_tel"]
            if s >= 0.5 or (s >= 0.15 and t <= c["t1"] + 90):
                explained = True
                break
        if explained:
            continue
        # The fall is just before the words: the strongest keyframe in 20 s.
        tc = t - 5.0
        if inp.kf_crash is not None:
            vt = inp.visual_t
            assert vt is not None  # kf_crash comes with a visual layer
            sel = (vt >= t - 20.0) & (vt <= t - 1.0)
            if sel.any():
                tc = float(vt[sel][int(np.argmax(inp.kf_crash[sel]))])
        cands.append(
            {
                "t0": round(max(0.0, tc - 1.0), 1),
                "t1": round(tc + 1.0, 1),
                "origin": "words",
                "cue_t": round(t, 1),
            }
        )
    for c in cands:
        c.pop("_tel", None)
    return cands


def _speed_drop(c: dict[str, Any], p: CrashParams) -> bool:
    """True if the rider went from ``drop_from_kmh`` or faster to a stop around ``c``."""
    tel = c.get("telemetry") or {}
    before, after = tel.get("speed_before_kmh"), tel.get("speed_min_after_kmh")
    return (
        before is not None
        and after is not None
        and not tel.get("on_lift")
        and before >= p.drop_from_kmh
        and after <= p.still_kmh + 1.0
    )


def score_candidate(inp: SourceInputs, c: dict[str, Any], p: CrashParams) -> dict[str, Any]:
    """Telemetry, visual, audio and transcript sub-scores plus the pre-score."""
    from cutpoint.config import source_fingerprint  # noqa: PLC0415

    t0, t1 = c["t0"], c["t1"]
    tel = (
        telemetry_features(inp, t0, t1, p)
        if inp.imu is not None
        else {"score": 0.0, "absent": True}  # no IMU: not a weak signal, no signal
    )
    vis = visual_feature(inp, t0, t1)
    aud = audio_feature(inp, t0, t1)
    wrd = words_feature(inp, t0, t1)
    w = dict(p.weights)
    scores = {
        "telemetry": tel["score"],
        "visual": vis["score"],
        "audio": aud["score"],
        "words": wrd["score"],
    }
    pre = _fuse(scores, w, _fused(scores, tel, ("telemetry", "visual", "audio", "words")))
    return {
        **c,
        "source": str(inp.path),
        "fingerprint": source_fingerprint(inp.path),
        "transcript_stamp": inp.transcript,
        "name": inp.name,
        "scores": scores,
        "pre_score": round(pre, 3),
        "telemetry": tel,
        "visual": vis,
        "audio": aud,
        "words": wrd,
    }


def _chain(words: list[dict[str, Any]], i: int, gap: float = 0.8) -> tuple[int, int]:
    """Indices of the first and last word of the utterance chain around word ``i``."""
    a = b = i
    while a > 0 and words[a]["start"] - words[a - 1]["end"] < gap:
        a -= 1
    while b + 1 < len(words) and words[b + 1]["start"] - words[b]["end"] < gap:
        b += 1
    return a, b


def _normal_view(inp: SourceInputs, t0: float, t1: float) -> bool:
    """True when the keyframes of ``[t0, t1]`` no longer look like a crash (the
    rider is up: not lying on the ground looking at the sky)."""
    if inp.kf_crash is None:
        return True
    t = inp.visual_t
    assert t is not None  # kf_crash comes with a visual layer
    sel = (t >= t0) & (t <= t1)
    return bool(not sel.any() or float(np.median(inp.kf_crash[sel])) < 0.6)


def plan_clip(inp: SourceInputs, c: dict[str, Any], p: CrashParams) -> dict[str, Any]:
    """Clip for a crash: the approach, the impact and the aftermath.

    Starts ``lead_s`` before the first shock. After the last one it runs at
    least ``min_after_s``; if the rider stopped, it plays on until they move
    again or the first thing said after the stop has been said, capped at
    ``max_after_s`` after the last shock and ``max_clip_s`` in total. A
    ``reaction`` is planned too: one utterance (at most 12 s) with the
    strongest crash words of the next 4 minutes, preferring one said once the
    view is back to normal (a rider lying on the ground films the sky for
    minutes while talking).
    """
    t0, t1 = c["t0"], c["t1"]
    start = max(0.0, t0 - p.lead_s)
    hard_end = min(inp.duration, t1 + p.max_after_s, start + p.max_clip_s)
    end = min(hard_end, t1 + p.min_after_s)
    speed = _grid(inp, "speed_kmh")
    words = inp.words or []
    why = "min aftermath"
    # grid indices: a GPS gap (NaN) must not shift the stop earlier (#1085 A181)
    i0 = max(0, bin_of(t1, DT))
    still = np.zeros(0, bool)
    if speed is not None:
        i1 = min(len(speed), bin_of(t1 + 12.0, DT) + 1)
        still = np.nan_to_num(np.asarray(speed[i0:i1], float), nan=np.inf) <= p.still_kmh + 1.0
    if still.any():
        assert speed is not None  # still is only set from it
        i_stop = i0 + int(np.argmax(still))
        t_stop = i_stop * DT
        x = np.nan_to_num(speed[i_stop : bin_of(hard_end, DT)], nan=0.0)
        go = np.convolve(x > 5.0, np.ones(20), mode="valid") >= 20  # moving for 2 s
        t_go = t_stop + float(np.argmax(go)) * DT if go.any() else hard_end
        after = [k for k, wd in enumerate(words) if t_stop <= wd["start"] < hard_end]
        t_talk = words[_chain(words, after[0])[1]]["end"] + 0.5 if after else hard_end
        cand = min(t_go, t_talk, hard_end)
        if cand > end:
            end, why = cand, ("moving again" if t_go <= t_talk else "first words after")
    clip = {"start": round(start, 2), "end": round(end, 2), "until": why}
    best = None  # (view is back to normal, weight, word index): best wins, earliest on ties
    for k, wd in enumerate(words):
        if not end + 2.0 < wd["start"] <= end + 240.0:
            continue
        hit = [w for t, w, _ in inp.hits if abs(t - wd["start"]) < 0.05]
        if not hit or max(hit) < 0.9:
            continue
        a, b = _chain(words, k)
        rank = (_normal_view(inp, words[a]["start"], words[b]["end"] + 3.0), max(hit), k)
        if best is None or rank[:2] > best[:2]:
            best = rank
    if best is not None:
        best = (best[1], best[2])
        a, b = _chain(words, best[1])
        r0 = max(end, words[a]["start"] - 0.4)
        r1 = min(words[b]["end"] + 1.5, r0 + 12.0, inp.duration)
        clip["reaction"] = {
            "start": round(r0, 2),
            "end": round(r1, 2),
            "text": " ".join(w["word"].strip() for w in words[a : b + 1])[:200],
        }
    return clip


# --------------------------------------------------------------------------- dense step
def _rot_tag(src: Path) -> str:
    """``-rot90`` (and so on) for a source with a display rotation, else ""."""
    from cutpoint.config import remap_source  # noqa: PLC0415
    from cutpoint.ffmpeg_utils import rotation_key  # noqa: PLC0415

    rot = rotation_key(remap_source(src)).get("rot")
    return f"-rot{rot}" if rot else ""


def _dense_cache(src: Path, p: CrashParams) -> Path:
    """The dense store's file; a rotated source's has its rotation in the name (its windows
    before the probe read rotation were squashed)."""
    return cache.source_dir(src) / f"crashdense-{p.dense_key()}{_rot_tag(src)}.json"


def _portrait(src: Path) -> bool | None:
    """Whether the frames of ``src`` are taller than wide (None when it cannot be probed)."""
    from cutpoint.config import remap_source  # noqa: PLC0415
    from cutpoint.errors import FFmpegError  # noqa: PLC0415
    from cutpoint.ffmpeg_utils import probe  # noqa: PLC0415

    try:
        info = probe(remap_source(src))
    except (OSError, FFmpegError):
        return None
    return info.height > info.width


def _load_dense(src: Path, p: CrashParams) -> dict[str, Any]:
    """The dense store of ``src``. Windows of a portrait source embedded before its frames
    were cropped along the height (#1085 A182) are dropped, so they are computed again."""
    store = cache.load_json(_dense_cache(src, p))
    if not isinstance(store, dict):
        return {}
    old = [k for k, r in store.items() if r.get("crops") != DENSE_CROPS]
    if old:
        portrait = _portrait(src)
        if portrait is None:  # cannot be probed now: keep the store unmarked, probe next run
            return store
        if portrait:
            for k in old:
                del store[k]
    for r in store.values():
        r["crops"] = DENSE_CROPS
    return store


def dense_needs_run(srcs: list[Path]) -> bool:
    """Whether the dense confirm of :func:`detect_project` will likely embed frames: a
    source has no dense cache yet (for any activity profile, whose prompts are only known
    then). Checks the cache folders only; unreachable footage is skipped there too.
    A source without crash candidates never gets a dense cache, so it always counts as
    needing a run: the kept model then only costs RAM until the crash step frees it."""
    for src in srcs:
        try:
            cdir = cache.source_dir(src)
        except OSError:
            continue
        tag = _rot_tag(src)  # only the stores of this source's rotation (or of none)
        if not any(
            (m := _DENSE_NAME.fullmatch(f.name)) is not None and m[1] == tag
            for f in cdir.glob("crashdense-*.json")
        ):
            return True
    return False


_DENSE_NAME = re.compile(r"crashdense-[^-]*(.*)\.json")


def dense_window(c: dict[str, Any], p: CrashParams) -> tuple[float, float]:
    """Decode range of the confirm step (at most 24 s)."""
    a = max(0.0, c["t0"] - p.dense_pre_s)
    b = min(c["t1"] + p.dense_post_s, a + 24.0)
    return round(a, 1), round(b, 1)


def dense_feature(
    enc: ClipEncoder | None,
    inp: SourceInputs,
    c: dict[str, Any],
    p: CrashParams,
    store: dict[str, Any],
) -> dict[str, Any] | None:
    """Dense crash-prompt and view-change evidence (cached in ``store``)."""
    from cutpoint.config import remap_source  # noqa: PLC0415

    a, b = dense_window(c, p)
    key = f"{a:.1f}-{b:.1f}"
    rec = store.get(key)
    if rec is None:
        if enc is None:
            return None
        ts, frames = decode_window(remap_source(inp.path), a, b, p.dense_fps)
        if not len(ts):
            return None
        emb = enc.embed(frames)
        rec = {
            "t": [round(float(x), 2) for x in ts],
            "crash": [round(float(x), 3) for x in crash_prompt_scores(emb, p)],
            "change": [round(float(x), 3) for x in view_change(emb)],
            "crops": DENSE_CROPS,
        }
        store[key] = rec
    t = np.asarray(rec["t"])
    cs, ch = np.asarray(rec["crash"]), np.asarray(rec["change"])
    at = (t >= c["t0"] - 0.5) & (t <= c["t1"] + 3.0)
    hit = (t >= c["t0"] - 0.5) & (t <= c["t1"] + 1.0)
    lead = t < c["t0"] - 1.0
    if not at.any():
        return None
    q = np.sort(cs[at])[::-1]
    top = float(q[: max(1, len(q) // 4)].mean())
    chaos = float((ch[hit] >= 0.1).mean()) if hit.any() else 0.0
    chaos_lead = float((ch[lead] >= 0.1).mean()) if lead.any() else 0.0
    s = 0.5 * _clip01((top - 0.45) / 0.4) + 0.5 * _clip01((chaos - chaos_lead) / 0.25)
    return {
        "score": round(s, 3),
        "chaos": round(chaos, 3),
        "chaos_lead": round(chaos_lead, 3),
        "frames": len(t),
        "window": [a, b],
    }


# --------------------------------------------------------------------------- sheets
def write_sheet(
    c: dict[str, Any],
    out: Path,
    fps: float = 4.0,
    pre_s: float = 4.0,
    post_s: float = 6.0,
    cols: int = 8,
    width: int = 240,
    span: tuple[float, float] | None = None,
) -> Path | None:
    """Contact sheet of a candidate: ``pre_s`` before the first shock to ``post_s``
    after the last (or ``span``), ``fps`` frames per second, captioned with the time."""
    import cv2  # noqa: PLC0415

    from cutpoint.config import remap_source  # noqa: PLC0415
    from cutpoint.events.sheets import contact_sheet  # noqa: PLC0415

    a, b = span if span else (max(0.0, c["t0"] - pre_s), c["t1"] + post_s)
    ts, frames = decode_window(remap_source(c["source"]), a, b, fps, width)
    if not len(ts):
        return None
    items = [
        {
            "frame": cv2.cvtColor(np.ascontiguousarray(fr), cv2.COLOR_RGB2BGR),
            "caption": f"{t:.1f}s ({t - c['t0']:+.1f})",
            # the tiles of the candidate itself have a red caption band
            "highlight": (0, 0, 160) if c["t0"] - 0.05 <= t <= c["t1"] + 0.05 else None,
        }
        for t, fr in zip(ts, frames, strict=True)
    ]
    return contact_sheet(items, out, cols=cols, title=c.get("caption", ""))


# --------------------------------------------------------------------------- project
def _project_sources(hl: dict[str, Any]) -> list[tuple[Path, float]]:
    """The sources of the highlights ``hl`` with their durations, each path once."""
    seen: dict[str, float] = {}
    for s in hl["sources"]:  # recovered parts share the path
        seen.setdefault(s["path"], float(s["duration"]))
    return [(Path(k), v) for k, v in seen.items()]


def _confidence(c: dict[str, Any], w: dict[str, float]) -> float:
    """Weighted fusion of the sub-scores.

    The visual and dense evidence is halved when the rider was not moving
    before the event: an upside-down, spinning view while standing is the
    camera being taken off or handled, not a fall.
    """
    s = dict(c["scores"])
    moving = (c.get("telemetry") or {}).get("moving_before")
    if moving is not None:
        for k in ("visual", "dense"):
            if k in s:
                s[k] *= 0.5 + 0.5 * moving
    use = tuple(k for k in ("telemetry", "visual", "dense", "audio", "words") if k in s)
    return _fuse(s, w, _fused(s, c.get("telemetry"), use))


def _absorb(cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop candidates inside a stronger candidate's clip (same source).

    The lead-in and the aftermath of a crash (lying on the ground, getting up)
    trigger their own weaker candidates; they are listed under ``absorbed``.
    """
    kept: list[dict[str, Any]] = []
    for c in cands:  # strongest first
        host = next(
            (
                k
                for k in kept
                if k["source"] == c["source"]
                and k["clip"]["start"] - 1.0 <= c["t0"] <= k["clip"]["end"] + 1.0
            ),
            None,
        )
        if host is None:
            kept.append(c)
        else:
            host.setdefault("absorbed", []).append(
                {"t0": c["t0"], "t1": c["t1"], "confidence": c["confidence"], "origin": c["origin"]}
            )
    return kept


def crash_floor(confidences: Iterable[float]) -> float:
    """The lowest confidence a crash of crashes.json counts with: max(:data:`CRASH_FLOOR_MIN`,
    :data:`CRASH_FLOOR_REL` x the best of ``confidences``, those of every crash in the file)."""
    return max(CRASH_FLOOR_MIN, CRASH_FLOOR_REL * max(confidences, default=0.0))


def load_crashes(project: Path) -> dict[str, Any] | None:
    """``<project>/crashes.json`` or None; an object gets ``_file_mtime_ns``, the file's
    modification time (None when it cannot be read), for crashes written without a transcript
    stamp (:func:`unstamped_ok`)."""
    path = project / CRASHES_FILE
    data = cache.load_json(path)
    if isinstance(data, dict):
        data["_file_mtime_ns"] = file_mtime_ns(path)
    return data


def _source_failed(guard: Any, src: Path | str, err: Exception, *, warn: bool = True) -> None:
    """One source failed in the step of ``guard`` (:class:`~cutpoint.events.pipeline.SourceGuard`,
    which holds the step's wording): skip it, naming its file; ``warn=False``: logged at DEBUG
    only (the caller warned for it already).

    Raises:
        LowMemoryError: Too little memory (also an out-of-memory error): the run stops.
    """
    guard.skip(err, Path(src).name, src, warn=warn)


def _load_all_inputs(
    project: Path,
    sources: list[tuple[Path, float]],
    p: CrashParams,
    prompts: activity.Prompts | None,
    force: bool,
    tmp_dir: Path | None,
    language: str | None,
) -> dict[str, SourceInputs]:
    """The :class:`SourceInputs` of every source (by path), warning of the layers each lacks.

    ``prompts``: the profile's (None: the project's). A source whose inputs fail to load is
    skipped (:func:`_source_failed`); when every source fails, the last error is raised.
    """
    from cutpoint.events.pipeline import SourceGuard  # noqa: PLC0415

    inputs: dict[str, SourceInputs] = {}
    progress.start("inputs")
    guard = SourceGuard("crash detection", debug_what="crash inputs", log=logger)
    with activity.use_prompts(prompts or activity.project_prompts(project)):
        for src, dur in sources:
            try:
                if force:
                    _, failed = _telemetry_or_none(
                        lambda s=src, d=dur: imu_grids(s, d, force=True, tmp_dir=tmp_dir),
                        src,
                        warn=False,
                    )
                    if failed:
                        # not the old grids: load_inputs below reads again and warns
                        cache.remove(_imu_cache(src))
                inp = load_inputs(src, dur, p, tmp_dir, language)
            except Exception as err:  # noqa: BLE001 - one unreadable source, logged
                _source_failed(guard, src, err)
                continue
            inputs[str(src)] = inp
            if inp.imu is None:
                jsonout.warn(
                    "no_telemetry",
                    f"{src.name}: no IMU telemetry; crashes are found from the transcript only",
                    [src],
                )
            if inp.visual is None:
                reason = _NO_VISUAL_REASON.get()
                jsonout.warn(
                    "no_visual_layer",
                    f"{src.name}: no visual layer ({reason}); crashes are found without what "
                    "the camera sees"
                    if reason
                    else f"{src.name}: no visual layer; run `cutpoint events` first to score "
                    "what the camera sees",
                    [src],
                )
    if guard.all_failed(len(sources)):  # no source loaded: not one bad file, the step failed
        last_src, last = list(guard.failed.items())[-1]
        logger.warning(
            "crash detection failed for every source (last: %s: %s)", Path(last_src).name, last
        )
        guard.raise_if_all_failed(len(sources))  # unchanged: cli.py maps its type (missing_extra)
    return inputs


def _dense_confirm(
    cands: list[dict[str, Any]],
    inputs: dict[str, SourceInputs],
    p: CrashParams,
    *,
    dense: bool,
    force: bool,
    encoder: ClipEncoder | None,
    batch_size: int,
) -> tuple[set[int], dict[str, Exception]]:
    """The dense confirm of the best candidates (``c["dense"]``, None when it failed), the
    windows cached per source. Returns ``id`` of the candidates that reached the check through
    the speed-drop bypass (it may confirm them, never lower their confidence) and the
    sources whose check failed (path: error; their candidates stay unconfirmed).

    ``encoder`` (and any model loaded here) is closed at the end; with ``batch_size`` it is
    closed and loaded again after that many windows. When every source with dense windows
    fails, the last error is raised.
    """
    from cutpoint.events.pipeline import SourceGuard  # noqa: PLC0415

    todo = [c for c in cands if c["pre_score"] >= p.prefilter][: p.dense_top] if dense else []
    if dense:
        drops = [c for c in cands if c["pre_score"] < p.prefilter and _speed_drop(c, p)]
        for c in drops[: p.drop_top]:
            tel = c["telemetry"]
            logger.debug(
                "%s %.1fs: pre-score %.3f < prefilter, %.1f -> %.1f km/h: dense check",
                c["name"],
                c["t0"],
                c["pre_score"],
                tel["speed_before_kmh"],
                tel["speed_min_after_kmh"],
            )
        todo += drops[: p.drop_top]
    # Speed-drop candidates only reach the dense check through the bypass:
    # it may confirm them but never lower their confidence.
    bypass = {id(c) for c in todo if c["pre_score"] < p.prefilter}
    enc = encoder
    stores: dict[str, dict[str, Any]] = {}
    windows: set[tuple[str, str]] = set()
    # a source whose dense check failed: warned, its candidates unconfirmed (other windows skipped)
    dense_guard = SourceGuard("crash dense check", oom_what="the crash dense check", log=logger)
    dense_failed = dense_guard.failed  # source: its error

    for c in todo:
        src = c["source"]
        if src not in stores:
            try:  # the cache folder stats the file: one gone since its inputs loaded fails
                stores[src] = {} if force else _load_dense(Path(src), p)
            except OSError as err:
                _source_failed(dense_guard, src, err)
                stores[src] = {}
        windows.add((src, "{:.1f}-{:.1f}".format(*dense_window(c, p))))
    if dense:
        progress.start("dense")
        progress.continuing("dense check", sum(k in stores[s] for s, k in windows), len(windows))
    seen: set[tuple[str, str]] = set()  # the dense windows of this loop so far
    try:
        for c in todo:
            src = c["source"]
            if src in dense_failed:
                c["dense"] = None
                continue
            store = stores[src]
            a, b = dense_window(c, p)
            key = f"{a:.1f}-{b:.1f}"
            if batch_size and seen and (src, key) not in seen and not len(seen) % batch_size:
                if enc is not None:  # a batch boundary: CLIP is loaded again for the next ones
                    enc.close()
                    enc = None
                progress.continuing("dense check", len(seen), len(windows))
            seen.add((src, key))
            if enc is None and key not in store:
                enc = ClipEncoder()
            new = key not in store
            try:
                c["dense"] = dense_feature(enc, inputs[src], c, p, store)
            except Exception as err:  # noqa: BLE001 - one bad source, logged
                _source_failed(dense_guard, src, err)
                c["dense"] = None
                continue
            if new and key in store:  # saved at once: an interrupted run keeps its windows
                cache.save_json(_dense_cache(Path(src), p), store)
        dense_guard.raise_if_all_failed(len(stores))  # not one bad file: it failed
    finally:
        if enc is not None:
            enc.close()
    for src, store in stores.items():
        if src not in dense_failed:  # a failed source may be gone: its windows were saved
            cache.save_json(_dense_cache(Path(src), p), store)
    return bypass, dense_failed


def _write_sheets(
    cands: list[dict[str, Any]],
    out_dir: Path,
    sheets: int,
    dense_failed: dict[str, Exception],
) -> list[Path]:
    """The contact sheets of the first ``sheets`` candidates in ``out_dir`` (the ones of an
    earlier run are removed first), each candidate's ``caption`` and ``sheet`` set; the
    paths written. A source whose sheets fail gets none (warned once, unless its dense check
    failed and was warned for); an out-of-memory error stops the run."""
    from cutpoint.events.pipeline import SourceGuard  # noqa: PLC0415

    written: list[Path] = []
    if sheets:
        for f in out_dir.glob("*.jpg"):
            cache.remove(f)
    sheet_failed: set[str] = set(dense_failed)  # sources whose frames cannot be read
    sheet_guard = SourceGuard(
        "crash contact sheets",
        oom_what="the crash contact sheets",
        debug_what="crash contact sheet",
        log=logger,
    )
    for c in cands[:sheets]:
        c["caption"] = (
            f"{c['id']} {c['name']} {c['t0']:.1f}-{c['t1']:.1f}s "
            f"conf {c['confidence']:.2f} tel {c['scores']['telemetry']:.2f} "
            f"vis {c['scores']['visual']:.2f} "
            f"dense {c['scores'].get('dense', 0):.2f} "
            f"aud {c['scores']['audio']:.2f} words {c['scores']['words']:.2f}"
        )
        if c["source"] in sheet_failed:
            continue
        try:
            path = write_sheet(c, out_dir / f"{c['id']}_{Path(c['name']).stem}_{c['t0']:.0f}.jpg")
        except Exception as err:  # noqa: BLE001 - a sheet is a by-product: crashes.json is written
            # warned once per source (a source whose dense check failed was warned for then)
            _source_failed(sheet_guard, c["source"], err, warn=c["source"] not in dense_failed)
            sheet_failed.add(c["source"])
            continue
        if path:
            c["sheet"] = str(path)
            written.append(path)
    return written


def detect_project(
    project: Path,
    params: CrashParams | None = None,
    *,
    dense: bool = True,
    sheets: int = 15,
    force: bool = False,
    tmp_dir: Path | None = None,
    activity_name: str | None = None,
    context: str | None = None,
    refresh_profile: bool = False,
    encoder: ClipEncoder | None = None,
    warn_unreachable: bool = True,
    llm: bool | str = True,
    batch_size: int = 0,
    ollama_url: str | None = None,
    ollama_model: str | None = None,
) -> Path:
    """Find crashes in every source of a project and write ``crashes.json``.

    Needs ``cutpoint analyze`` (audio, transcript, telemetry); the visual and voice
    layers (``cutpoint events``) are used when cached. Only the IMU grids and the
    dense confirm decode anything; both are cached. A source whose inputs fail to load
    (unreadable telemetry or IMU) is skipped with a WARNING and a ``step_failed`` warning;
    when every source fails, the last error is raised and nothing is written. A source whose
    dense confirm fails keeps its candidates unconfirmed, with the same warnings; when every
    source with dense windows fails, the last error is raised. A source whose contact sheets
    fail (or whose dense confirm failed) gets none; crashes.json is still written. An
    out-of-memory error in any of these stops the run
    (:class:`~cutpoint.errors.LowMemoryError`, resumable) instead of skipping the source.

    Args:
        project: Project folder (highlights.json).
        params: Thresholds / weights / prompts.
        dense: Run the dense confirm on the best candidates (GPU, ~2 s each).
        sheets: Contact sheets for this many top candidates
            (``<project>/crash_check``); 0 = none.
        force: Recompute the IMU grids and the dense step.
        tmp_dir: Scratch folder for GPMF-only remuxes of files on slow storage.
        activity_name: Activity profile by name (default: detected, see
            :func:`cutpoint.activity.resolve`); not resolved when ``params`` brings
            its own prompts and words (each one left None comes from the profile).
        context: The user's words about the video (refines the profile).
        refresh_profile: Re-detect / re-synthesize the profile.
        encoder: An already loaded CLIP model for the dense confirm (else it is
            loaded when needed); closed after the dense step, the caller closes
            it if this raises before.
        warn_unreachable: Log a WARNING and add a ``footage_unreachable`` JSON
            warning per unreachable source; False when the caller already did
            both (the line is then logged at DEBUG).
        llm: Let the profile detection ask the local Ollama models
            (:func:`cutpoint.activity.resolve`; :data:`~cutpoint.activity.AUTO`: not asked for);
            False: library and generic profiles only.
        batch_size: ``--batch-size`` (#109): the CLIP model is closed after every this many
            dense windows and loaded again for the next ones (0: kept for all of them).
        ollama_url, ollama_model: ``--ollama-url`` / ``--ollama-model``: the Ollama of the
            profile detection (#816; None: from config.json and the environment).

    Returns:
        Path of crashes.json.
    """
    from cutpoint.events.common import load_highlights  # noqa: PLC0415
    from cutpoint.sources import settings_language  # noqa: PLC0415

    hl = load_highlights(project)  # the analysis in progress when analyze runs this step
    sources = _reachable_sources(project, hl, warn_unreachable)
    p = params or CrashParams()
    prof = full_prof = None
    t_profile = time.perf_counter()
    if not p.resolved:
        progress.start("profile")  # the steps of cutpoint crashes (progress.json only)
        prof = activity.resolve(
            project,
            activity=activity_name,
            context=context,
            refresh=refresh_profile,
            llm=llm,
            warn_unreachable=False,  # warned above (or by the caller)
            ollama_url=ollama_url,
            ollama_model=ollama_model,
        )
        # as the visual layers read it (an old record gets generic's negatives if it has none)
        full_prof = activity.record_profile(prof)
        p = p.with_profile(full_prof)
    t_start = time.perf_counter()
    # the profile (a discovery asks the local models: often the slowest part of a run)
    timings: dict[str, float] = {"profile_s": round(t_start - t_profile, 1)}
    language = settings_language(hl)
    t0 = time.perf_counter()
    # The 360 lift rides of load_inputs are found with this profile's lift captions.
    prompts = activity.prompts(full_prof) if full_prof else None
    inputs = _load_all_inputs(project, sources, p, prompts, force, tmp_dir, language)
    timings["inputs_s"] = round(time.perf_counter() - t0, 1)
    cands = []
    for inp in inputs.values():
        cands += [score_candidate(inp, c, p) for c in candidate_events(inp, p)]
    cands.sort(key=lambda c: -c["pre_score"])
    t0 = time.perf_counter()
    bypass, dense_failed = _dense_confirm(
        cands, inputs, p, dense=dense, force=force, encoder=encoder, batch_size=batch_size
    )
    timings["dense_s"] = round(time.perf_counter() - t0, 1)
    cands = _rank(cands, inputs, p, bypass)
    t0 = time.perf_counter()
    progress.start("result")  # the contact sheets and crashes.json
    written = _write_sheets(cands, project / CHECK_DIR, sheets, dense_failed)
    timings["sheets_s"] = round(time.perf_counter() - t0, 1)
    timings["total_s"] = round(time.perf_counter() - t_start, 1)
    data = {
        "activity": prof and {k: prof.get(k) for k in ("name", "source")},
        "params": {**asdict(p), "key": p.key()},
        "language": language,  # the transcript language of each crash's ``transcript_stamp``
        "timings": timings,
        "crashes": [{k: v for k, v in c.items() if k != "caption"} for c in cands],
    }
    out = project / CRASHES_FILE
    cache.save_json(out, data)
    _log_result(out, cands, len(written), timings["total_s"])
    return out


def _reachable_sources(
    project: Path, hl: dict[str, Any], warn_unreachable: bool
) -> list[tuple[Path, float]]:
    """``(source, duration)`` of the project's footage (``hl``, its highlights) that can be
    read; an unreachable
    source is skipped with a WARNING and a ``footage_unreachable`` JSON warning (DEBUG only
    without ``warn_unreachable``: the caller did both).

    Raises:
        ValueError: No source is reachable.
    """
    sources = []
    for src, dur in _project_sources(hl):
        try:
            cache.source_dir(src)  # every cached layer is keyed by the file's size and mtime
        except OSError as err:
            if not warn_unreachable:  # the caller already logged and warned
                logger.debug("%s: footage not reachable (%s); skipped", src, err)
                continue
            logger.warning("%s: footage not reachable (%s); skipped", src, err)
            jsonout.warn(
                "footage_unreachable", f"{src}: footage not reachable ({err}); skipped", [src]
            )
            continue
        sources.append((src, dur))
    if not sources:
        raise ValueError(f"No footage of {project.name} is reachable; reconnect it and rerun")
    return sources


def _rank(
    cands: list[dict[str, Any]],
    inputs: dict[str, SourceInputs],
    p: CrashParams,
    bypass: set[int],
) -> list[dict[str, Any]]:
    """The candidates after the dense confirm, each with its ``confidence`` (a ``bypass``
    candidate's never lowered by the dense score), ``confirmed`` and ``clip``, best first,
    overlapping ones absorbed and numbered ``c001``...."""
    w = dict(p.weights)
    for c in cands:
        d = c.get("dense")
        before = _confidence(c, w)
        if d is not None:
            c["scores"]["dense"] = d["score"]
        conf = _confidence(c, w)
        c["confidence"] = round(max(before, conf) if id(c) in bypass else conf, 3)
        c["confirmed"] = d is not None
        c["clip"] = plan_clip(inputs[c["source"]], c, p)
    cands = _absorb(sorted(cands, key=lambda c: -c["confidence"]))
    for k, c in enumerate(cands, 1):
        c["id"] = f"c{k:03d}"
    return cands


def _log_result(out: Path, cands: list[dict[str, Any]], sheets: int, total_s: float) -> None:
    """INFO lines of a finished crash detection: the ten best candidates and the summary."""
    for c in cands[:10]:
        logger.info(
            "%s %s %6.1f-%6.1fs conf %.2f (tel %.2f vis %.2f dense %s aud %.2f words %.2f)",
            c["id"],
            c["name"],
            c["t0"],
            c["t1"],
            c["confidence"],
            c["scores"]["telemetry"],
            c["scores"]["visual"],
            f"{c['scores']['dense']:.2f}" if "dense" in c["scores"] else "-",
            c["scores"]["audio"],
            c["scores"]["words"],
        )
    # inside `analyze` crashes.json is held back until the analysis completes
    held = " (written when analyze completes)" if cache.is_held(out) else ""
    logger.info(
        "%s %s%s (%d candidates, %d checked densely, %d sheets) in %.1fs",
        "Prepared" if held else "Wrote",
        out,
        held,
        len(cands),
        sum(c["confirmed"] for c in cands),
        sheets,
        total_s,
    )
