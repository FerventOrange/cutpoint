"""Action-cam scoring: telemetry + audio + VLM features, masks and clip picking.

Used by ``cutpoint analyze --style action-cam`` (and learned presets based on it) and by
``scripts/refmatch.py`` to evaluate and fit weights. Every feature is 0-1 on the 0.1 s
analysis grid of one source:

    airtime  telemetry airtime events (strength by duration and confidence)
    crash    telemetry crash events (impact g followed by a stop; head tilt raises it)
    vlm      ``cutpoint events`` window tags: max of jump_air, landing, spray
             and friends_faces (0-10 -> 0-1); friends only outside the lift/still
             mask, scaled down by the window's transit / standing_talking /
             indoor_break tags; 0 before ``cutpoint events`` has run
    speed    GPS speed percentile within the day (above-median part, 0-1); the
             GoPro wind meter stands in where there is no GPS fix
    social   PANNs Laughter / Scream / Cheering (after ``cutpoint events``) and
             transcript laughter, the larger of the two (registry parts
             ``social_heard`` and ``social_said``); core, so lite counts it
    carve    telemetry turn rhythm x speed
    scenic   VLM tag scenic_vista
    speech   capped style keywords (kept low: wind and chatter are constant)
    faces    GoPro FACE detections (weight 0 by default; available to fitting)
    stopped  1 while stopped (telemetry still_mask); weight 0 by default, only
             useful with a soft mask (``mask_friends`` false, learned presets)
    short_clip 1 for a whole clip shorter than 30 s (recorded on purpose);
             weight 0 by default

Features from the ``cutpoint events`` voice and visual layers (0 until they ran):

    beauty   beauty-shot score: CLIP zero-shot vista-vs-junk contrast x LAION
             aesthetic head x steadiness (telemetry speed; embedding change
             without GPS)
    people   friends close to the camera: Faster R-CNN person boxes (the
             wearer's own legs and gear dropped) by closeness and count, boosted by
             the zero-shot group prompt
    group    the zero-shot "friends / group of people" prompt alone
    (360 clips: the same three from :mod:`cutpoint.pano.views`, taking the
    best of 8 levelled horizon views per second, wearer excluded)
    voice_laughter PANNs laughter on 200 Hz high-passed audio above a
             wind-raised threshold (wind from the low-band energy and telemetry
             speed); called ``laughter`` before #514 phase 1b, which older
             learned presets and saved feature files still say (read as this)
    voice    Silero VAD and PANNs speech both above wind-raised thresholds

From ``cutpoint crashes`` (``<project>/crashes.json``, 0 until it ran):

    wipeout  crash confidence (telemetry + visual + dense confirm + audio +
             transcript, :mod:`cutpoint.crash`) from the first shock to
             3 s after the last. Crashes at or above the style's
             ``must_include_crash`` also become must-include candidates
             (:func:`must_include_picks`), whatever the weights say.

Every feature is registered in :mod:`cutpoint.features` (:data:`FEATURES` is its
:data:`~cutpoint.features.ACTION_CAM_FEATURES`); :func:`cutpoint.scorer.action_cam_combined` weighs them.
The weighted sum is hard-masked on lifts and stops (``lift_mask | still_mask``);
friends in view do not lift the mask. Peaks are
turned into clips whose length depends on the dominant feature: jumps 3-6 s
(1.5 s before take-off to 1.5 s after landing), crashes 4-8 s, speed/carve
4-10 s, scenic 5-7 s, social/VLM 4-8 s. Each pick takes its whole stretch
(the run around the peak above ``STRETCH`` of it), so a flat stretch gives
one clip, not several back to back.

A source without camera telemetry (a phone or DJI clip in a GoPro project, #950) has the
telemetry features (:data:`TELEMETRY_FEATURES`) at 0: its score is renormalised over the
features it has (:func:`source_available`) and its pick floor scaled to match
(:func:`source_floor`), so its moments rank with those of the sources that have telemetry.
A source whose telemetry has no GPS rows and no wind-meter reading (IMU only, #959) leaves
out ``speed`` the same way. A source with GPS rows or wind readings scores and picks exactly
as before.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cutpoint import cache, features, scorer
from cutpoint.config import path_key, source_path
from cutpoint.dsp import bin_of
from cutpoint.events import audio_events
from cutpoint.events.common import SourceGuard
from cutpoint.intervals import overlaps
from cutpoint.projectfiles import EVENTS_JSON, TELEMETRY
from cutpoint.telemetry import DT, Telemetry, extract, join_runs, paint_spans

logger = logging.getLogger(__name__)

FEATURES = features.ACTION_CAM_FEATURES
# Features computed from the voice / visual layers.
NEW_FEATURES = tuple(f for f in FEATURES if features.get(f).layer in ("audio", "visual"))
SHORT_CLIP_S = 30.0  # a clip this short was recorded on purpose for one moment
VLM_ACTION_TAGS = ("jump_air", "landing", "spray")
VLM_IDLE_TAGS = ("transit", "standing_talking", "indoor_break")  # friends do not count there
STRETCH = 0.7  # a pick takes the run around its peak that stays above this share of it
FEATURES_DIR = "action_cam_features"
# A peak of the weighted sum at or below this gives no clip (:func:`pick`). No share of the
# part's strongest peak: one strong moment (a 1.0 ``wipeout``) hides none of the part's other
# moments, and the cut is the same score points in every source and recovered part (#1085
# A188; analyze scales it per source with :func:`source_floor`, the mix and the visual pool
# pick on fixed weights over 0-1 grids and use it as it is).
PICK_FLOOR = 0.02
# The features only camera telemetry fills (:func:`build_features`). Not ``wipeout``:
# crashes.json can list a crash on a source without telemetry (spoken cues, the visual check).
TELEMETRY_FEATURES = ("airtime", "crash", "speed", "carve", "faces", "stopped", "short_clip")
# Clip geometry per dominant feature: (min_len, max_len, pre, post) around the peak.
GEOMETRY: dict[str, tuple[float, float, float, float]] = {
    "airtime": (3.0, 6.0, 1.5, 1.5),  # pre/post relative to take-off / landing
    "crash": (4.0, 8.0, 2.0, 4.0),  # relative to the impact
    "speed": (4.0, 10.0, 3.0, 3.0),
    "carve": (4.0, 10.0, 3.0, 3.0),
    "scenic": (5.0, 7.0, 2.5, 2.5),
    "social": (4.0, 8.0, 3.5, 2.5),
    "vlm": (4.0, 8.0, 3.0, 3.0),
    "speech": (4.0, 8.0, 3.0, 2.5),
    "faces": (3.0, 6.0, 2.0, 2.0),
    "stopped": (3.0, 6.0, 2.5, 2.5),
    "short_clip": (2.0, 8.0, 4.0, 4.0),
    "beauty": (5.0, 7.0, 2.5, 2.5),
    "people": (3.0, 6.0, 2.0, 2.0),
    "group": (3.0, 6.0, 2.0, 2.0),
    "voice_laughter": (4.0, 8.0, 3.5, 2.5),
    "voice": (4.0, 8.0, 3.0, 2.5),
    "wipeout": (6.0, 40.0, 5.0, 8.0),  # crashes.json plans its own clip
}
KIND_LABEL = {
    "airtime": "jump",
    "crash": "crash",
    "speed": "fast",
    "carve": "carve",
    "scenic": "scenic",
    "social": "laugh",
    "vlm": "vlm",
    "speech": "talk",
    "faces": "friends",
    "stopped": "stop",
    "short_clip": "clip",
    "beauty": "view",
    "people": "friends",
    "group": "crew",
    "voice_laughter": "laugh",
    "voice": "talk",
    "wipeout": "crash",
}


@dataclass
class ActionCamContext:
    """Day-level inputs shared by every source of an action-cam analysis."""

    project: Path
    telemetry: dict[str, Telemetry | None]
    speed_ref: np.ndarray  # sorted speeds (km/h) of the day's moving samples
    audio_events: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    windows: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    runs: dict[str, Any] = field(default_factory=dict)
    crashes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # crashes.json
    unreadable: list[str] = field(default_factory=list)  # sources whose telemetry read failed


def _key(path: str | Path) -> str:
    return path_key(str(Path(path)))


def prepare(
    sources: Sequence[Path],
    durations: dict[str, float],
    project: Path,
    *,
    raise_if_all_failed: bool = True,
    quiet: bool = False,
) -> ActionCamContext:
    """Extract telemetry for every source, load events.json, write telemetry.json.

    A source whose telemetry fails to read is scored without it (a WARNING and a
    ``step_failed`` warning name it, and :attr:`ActionCamContext.unreadable` lists it); when
    every source fails, the last error is raised unless ``raise_if_all_failed`` is False (the
    caller then decides). An out-of-memory error stops the run
    (:class:`~cutpoint.errors.LowMemoryError`).

    Args:
        sources: Source videos (original paths, as recorded in highlights.json).
        durations: ``{str(source): container duration}``.
        project: Project folder.
        raise_if_all_failed: Raise the last error when every source's telemetry failed to read.
        quiet: Leave out the INFO line about the order of clips on different clocks.
    """

    tels: dict[str, Telemetry | None] = {}
    guard = SourceGuard(
        "the telemetry read",
        message="{name}: telemetry not read ({err}); scored without it",
        debug_what="telemetry",
        log=logger,
    )
    for src in sources:
        try:
            tels[str(src)] = extract(src, durations[str(src)])
        except Exception as err:  # noqa: BLE001 - one unreadable source, logged
            guard.skip(err, src.name, src)
            tels[str(src)] = None
    if raise_if_all_failed:
        guard.raise_if_all_failed(len(sources))  # not one bad file: the step failed
    elif guard.failed and all(t is None for t in tels.values()):
        # no telemetry anywhere (unreadable or none): the caller falls back, no telemetry.json
        return ActionCamContext(
            project=project, telemetry=tels, speed_ref=np.zeros(0), unreadable=list(guard.failed)
        )
    good = [t for t in tels.values() if t is not None]
    speeds = []
    for t in good:
        g = t.grid
        moving = (g["gps_ok"] > 0) & (g["lift_mask"] == 0) & (g["still_mask"] == 0)
        speeds.append(g["speed_kmh"][moving & (g["speed_kmh"] > 5)])
    speed_ref = np.sort(np.concatenate(speeds)) if speeds else np.zeros(0)
    runs = join_runs(good, quiet=quiet) if good else {}
    ctx = ActionCamContext(project=project, telemetry=tels, speed_ref=speed_ref, runs=runs)
    ctx.unreadable = list(guard.failed)
    ev = cache.load_json(project / EVENTS_JSON)
    if ev:
        for e in ev.get("events", []):
            if e.get("kind") == "audio":
                ctx.audio_events.setdefault(_key(e["source"]), []).append(e)
        for w in ev.get("windows", []):
            ctx.windows.setdefault(_key(w["source"]), []).append(w)
        logger.info(
            "action-cam: using events.json (%d audio events, %d VLM windows)",
            sum(map(len, ctx.audio_events.values())),
            sum(map(len, ctx.windows.values())),
        )
    from cutpoint.crash import load_crashes  # noqa: PLC0415

    cr = load_crashes(project)
    if cr:
        for c in cr.get("crashes", []):
            ctx.crashes.setdefault(_key(c["source"]), []).append(c)
        top = max((c["confidence"] for c in cr.get("crashes", [])), default=0.0)
        logger.info(
            "action-cam: using crashes.json (%d candidates, best confidence %.2f)",
            len(cr.get("crashes", [])),
            top,
        )
    write_telemetry_json(project, ctx)
    return ctx


def write_telemetry_json(project: Path, ctx: ActionCamContext) -> Path:
    """``<project>/telemetry.json``: day summary, runs, per-source summary and events."""
    data = {
        "day": ctx.runs.get("day"),
        "runs": ctx.runs.get("runs", []),
        "clips": ctx.runs.get("clips", []),
        "sources": {
            src: ({**t.summary(), "events": t.events} if t else None)
            for src, t in ctx.telemetry.items()
        },
    }
    path = project / TELEMETRY
    cache.save_json(path, data)
    day = data["day"] or {}
    if day:
        logger.info(
            "telemetry: %d clips, top %.0f km/h, %d runs, %d airtime (%d high), "
            "%d crash, lift %.0f s, stopped %.0f s",
            day["clips"],
            day["top_speed_kmh"] or 0,
            day["runs"],
            day["airtime_events"],
            day["airtime_high"],
            day["crash_events"],
            day["lift_s"],
            day["still_s"],
        )
    return path


# --------------------------------------------------------------------------- features
def _resize(x: np.ndarray, n: int, fill: float = 0.0) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.full(n - len(x), fill)])


def build_features(
    src: Path, n: int, sig: dict[str, np.ndarray], ctx: ActionCamContext, offset: float = 0.0
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Feature grids, the hard mask and the friends-exception grid for one source.

    Args:
        src: Source path (key into the context).
        n: Grid length of this (part of the) source.
        sig: Generic analysis signals (``speech``, ``laughter``) on the same grid.
        ctx: Day context.
        offset: Start of a recovered part (grids are sliced).

    Returns:
        ``(features, mask, friends)``; ``mask`` is 1 where clips are not allowed.
    """
    tel = ctx.telemetry.get(str(src))
    o = bin_of(offset, DT)
    f = {k: np.zeros(n) for k in FEATURES}
    mask = np.zeros(n)
    sp_kmh = None
    if tel is not None:
        g = {k: _resize(v[o:], n) for k, v in tel.grid.items()}
        f["airtime"], f["crash"], f["carve"] = g["airtime"], g["crash"], g["carve"]
        # Without GPS the wind meter stands in for speed, but only while the IMU
        # shows riding vibration (handling the camera indoors also moves the meter).
        proxy = 55.0 * g["wind"] * (g["vibration"] >= 0.12) * (g["indoor"] < 0.5)
        sp = np.where(g["gps_ok"] > 0, np.nan_to_num(g["speed_kmh"]), proxy)
        sp_kmh = sp
        if ctx.speed_ref.size:
            pct = np.searchsorted(ctx.speed_ref, sp) / ctx.speed_ref.size
            f["speed"] = np.clip((pct - 0.5) / 0.5, 0, 1)
        f["faces"] = np.clip(g["faces"] / 0.02, 0, 1)
        f["stopped"] = g["still_mask"].copy()
        mask = np.maximum(g["lift_mask"], g["still_mask"])
        f["speed"] *= 1 - mask
        f["carve"] *= 1 - mask
    if tel is not None and tel.duration <= SHORT_CLIP_S:
        f["short_clip"][:] = 1.0
    f["speech"] = sig.get("speech", np.zeros(n))[:n]
    social = sig.get("laughter", np.zeros(n))[:n].copy()
    norm = {audio_events.LAUGHTER: 0.12, audio_events.SCREAM: 0.3, audio_events.CHEERING: 0.3}
    spans = [
        (
            e["start"] - offset - 0.5,
            e["end"] - offset + 0.5,
            min(1.0, (e.get("confidence") or 0) / norm[e["label"]]),
        )
        for e in ctx.audio_events.get(_key(src), [])
        if e.get("label") in norm
    ]
    f["social"] = np.maximum(social, paint_spans(n, spans))
    friends = np.zeros(n)
    wins = ctx.windows.get(_key(src), [])
    if wins:
        act, scen, fr, fr_ride = [], [], [], []
        for w in wins:
            tags = w.get("tags") or {}
            a, b = w["start"] - offset, w["end"] - offset
            act.append((a, b, max(tags.get(t, 0) for t in VLM_ACTION_TAGS) / 10))
            scen.append((a, b, tags.get("scenic_vista", 0) / 10))
            fr.append((a, b, tags.get("friends_faces", 0) / 10))
            # Friends raise a riding moment, not transit, standing or break time, where
            # they are in view for minutes: scaled down by the window's idle tags.
            idle = max(tags.get(t, 0) for t in VLM_IDLE_TAGS) / 10
            fr_ride.append((a, b, tags.get("friends_faces", 0) / 10 * (1 - idle)))
        f["scenic"], friends = paint_spans(n, scen), paint_spans(n, fr)
        # ... and only outside the telemetry lift/still mask.
        f["vlm"] = np.maximum(paint_spans(n, act), paint_spans(n, fr_ride) * (1 - mask))
    f["wipeout"] = paint_spans(
        n,
        [
            (c["t0"] - offset, c["t1"] - offset + 3.0, c["confidence"])
            for c in ctx.crashes.get(_key(src), [])
        ],
    )
    vis = layer_features(src, n, offset, sp_kmh)
    f.update(vis)
    friends = np.maximum(friends, vis.get("people", np.zeros(n)))
    return f, mask, friends


def layer_features(
    src: Path,
    n: int,
    offset: float = 0.0,
    speed_kmh: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Features from the cached voice / visual layers (missing layers are skipped).

    Generic: nothing here needs telemetry. ``speed_kmh`` (on the grid) only
    sharpens the steadiness modifier of ``beauty`` and the wind level of the
    voice features.

    Args:
        src: Source path.
        n: Grid length of this (part of the) source.
        offset: Start of a recovered part.
        speed_kmh: Optional speed (km/h) on the same grid.
    """
    from cutpoint.events import visual as V  # noqa: PLC0415
    from cutpoint.events import voice as VO  # noqa: PLC0415

    out: dict[str, np.ndarray] = {}
    o = bin_of(offset, DT)  # as build_features slices the telemetry (#1085 A187)
    vg = VO.load_voice(src)
    if vg is not None:
        moving = None if speed_kmh is None else np.clip(speed_kmh / 40.0, 0, 1)
        grids = {k: _resize(v[o:], n) for k, v in vg.items()}
        vf = VO.voice_features(grids, moving)
        out["voice_laughter"], out["voice"] = vf["laughter"], vf["voice"]
    from cutpoint.pano.views import layer_grids  # noqa: PLC0415

    pano = layer_grids(src, n, offset, DT)  # 360 clip: best direction per second
    if pano is not None:
        out.update(pano)
    vd = V.load_visual(src)
    if vd is not None and len(vd.t):
        t = vd.t.astype(float) - offset
        try:
            sc = V.frame_scores(vd)
        except V.ClipWeightsMissing as err:  # new captions need CLIP; nothing is downloaded
            logger.warning("%s: visual features skipped: %s", src.name, err)
            return out
        steady = None
        if speed_kmh is not None:  # telemetry speed at the frame times
            idx = np.clip(np.round(t / DT).astype(int), 0, n - 1)
            steady = np.clip(1 - speed_kmh[idx] / 35.0, 0, 1)
        grid = (
            {}
            if pano is not None
            else {
                "beauty": V.beauty_score(sc, steady),
                "people": V.friends_score(sc),
                "group": sc["group_zs"],
            }
        )
        for k, v in grid.items():
            out[k] = V.to_grid(t, smooth3(v), n, DT)
    return out


def source_available(avail: frozenset[str] | None, tel: Telemetry | None) -> frozenset[str] | None:
    """The features a source's score is renormalised over (#950, #959): the project's
    ``avail`` (:func:`cutpoint.scorer.available_for`; None counts every weight), without
    :data:`TELEMETRY_FEATURES` for a source without camera telemetry, and without ``speed``
    for one whose telemetry has no GPS rows and no wind-meter reading (an Insta360 X3 file:
    IMU only). ``avail`` itself, the same object, for a source with GPS rows or wind."""
    if tel is not None and (tel.meta.get("gps_samples", 0) > 0 or tel.grid["wind"].any()):
        return avail
    have = frozenset(features.REGISTRY) if avail is None else avail
    if tel is None:
        return have - frozenset(TELEMETRY_FEATURES)
    return have - {"speed"}


def source_floor(
    weights: dict[str, float], avail: frozenset[str] | None, src_avail: frozenset[str] | None
) -> float:
    """The :func:`pick` floor of a source scored over ``src_avail`` (:func:`source_available`):
    :data:`PICK_FLOOR` scaled by its divisor over the project's (``avail``), so it is the same
    score points for every source. Exactly :data:`PICK_FLOOR` for a source scored over ``avail``."""
    if src_avail == avail:
        return PICK_FLOOR
    return PICK_FLOOR * (features.divisor(weights, src_avail) / features.divisor(weights, avail))


def smooth3(x: np.ndarray) -> np.ndarray:
    """Median of each frame and its neighbours (drops one-frame flickers)."""
    if len(x) < 3:
        return x
    p = np.r_[x[0], x, x[-1]]
    return np.median(np.stack([p[:-2], p[1:-1], p[2:]]), 0)


def effective_mask(mask: np.ndarray, friends_strong: bool = True) -> np.ndarray:
    """1 where clips are forbidden: lift/stop.

    ``friends_strong`` (a style's ``mask_friends``) True keeps the mask hard;
    False means a *soft* mask (nothing is forbidden; the ``stopped`` weight
    decides). Friends in view do not lift the mask: people standing and
    chatting, or in transit, are in view for minutes.
    """
    if not friends_strong:
        return np.zeros_like(mask)
    return mask.copy()


def combine(
    features: dict[str, np.ndarray],
    weights: dict[str, float],
    mask: np.ndarray,
    friends_strong: bool = True,
) -> np.ndarray:
    """Weighted feature sum with the hard mask applied (:func:`cutpoint.scorer.action_cam_combined`)."""
    return scorer.action_cam_combined(features, weights, 1 - effective_mask(mask, friends_strong))


# --------------------------------------------------------------------------- picking
@dataclass
class Pick:
    """A clip chosen from the combined curve (part-relative times)."""

    start: float
    end: float
    peak_t: float
    peak: float
    kind: str
    signals: dict[str, float]
    label: str
    event: dict[str, Any] | None = None


def _nearest_event(
    events: list[dict[str, Any]], typ: str, t: float, slack: float
) -> dict[str, Any] | None:
    best = None
    for e in events:
        if e["type"] != typ or not (e["t"] - slack <= t <= e["end"] + slack):
            continue
        if best is None or abs((e["t"] + e["end"]) / 2 - t) < abs(
            (best["t"] + best["end"]) / 2 - t
        ):
            best = e
    return best


def pick(
    features: dict[str, np.ndarray],
    weights: dict[str, float],
    mask: np.ndarray,
    events: list[dict[str, Any]],
    duration: float,
    max_picks: int,
    offset: float = 0.0,
    friends_strong: bool = True,
    floor: float = PICK_FLOOR,
) -> list[Pick]:
    """Peak-pick clips with feature-specific geometry; results do not overlap.

    Args:
        features, weights, mask: As for :func:`combine`.
        events: Telemetry events in source time (shifted by ``-offset``).
        duration: Length of this (part of the) source.
        max_picks: Upper bound on clips.
        offset: Start of a recovered part.
        friends_strong: A style's ``mask_friends`` (see :func:`effective_mask`).
        floor: No clip from a peak at or below this (:func:`source_floor` for a source
            without telemetry).
    """
    combined = combine(features, weights, mask, friends_strong)
    n = len(combined)
    score = combined.copy()
    gmax = float(score.max()) if n else 0.0
    evs = [{**e, "t": e["t"] - offset, "end": e["end"] - offset} for e in events]
    picks: list[Pick] = []
    taken = np.zeros(n, dtype=bool)  # suppressed by a pick: its clip and its stretch
    while len(picks) < max_picks and gmax > 0:
        i = int(score.argmax())
        peak = float(score[i])
        if peak <= floor:
            break
        # The stretch: the run around the peak that stays above STRETCH of it (a
        # flat VLM window, a long fast section) is one moment and gives one clip.
        # A stretch that reaches an earlier pick's, with no dip below STRETCH
        # between them, is that moment's shoulder: suppressed, not picked.
        s0, s1 = i, i
        while s0 > 0 and combined[s0 - 1] >= STRETCH * peak:
            s0 -= 1
        while s1 < n - 1 and combined[s1 + 1] >= STRETCH * peak:
            s1 += 1
        if taken[max(0, s0 - 1) : s1 + 2].any():
            score[s0 : s1 + 1] = 0.0
            taken[s0 : s1 + 1] = True
            continue
        # On a flat top, centre on the run of samples at the peak, not its first sample.
        r0, r1 = i, i
        while r0 > s0 and combined[r0 - 1] >= peak:
            r0 -= 1
        while r1 < s1 and combined[r1 + 1] >= peak:
            r1 += 1
        i = (r0 + r1) // 2
        t = i * DT
        contrib = {k: weights.get(k, 0) * features[k][i] for k in features}
        kind = max(contrib, key=lambda k: contrib[k])
        lo_len, hi_len, pre, post = GEOMETRY.get(kind, GEOMETRY["vlm"])
        ev = None
        if kind == "airtime" and (ev := _nearest_event(evs, "airtime", t, 0.5)):
            a, b = ev["t"] - pre, ev["end"] + post
        elif kind == "crash" and (ev := _nearest_event(evs, "crash", t, 1.0)):
            tc = ev.get("impact_t", ev["t"]) - offset if "impact_t" in ev else ev["t"]
            a, b = tc - pre, tc + post
        elif kind in ("speed", "carve"):
            j0, j1 = i, i
            while j0 > 0 and combined[j0 - 1] >= 0.75 * peak and (i - j0) * DT < hi_len / 2:
                j0 -= 1
            while j1 < n - 1 and combined[j1 + 1] >= 0.75 * peak and (j1 - i) * DT < hi_len / 2:
                j1 += 1
            a, b = min(j0 * DT, t - pre), max(j1 * DT, t + post)
        else:
            a, b = t - pre, t + post
        if b - a > hi_len:  # keep the peak inside, centred
            mid = (a + b) / 2 if ev is not None else t
            a, b = mid - hi_len / 2, mid + hi_len / 2
        if b - a < lo_len:
            grow = (lo_len - (b - a)) / 2
            a, b = a - grow, b + grow
        if kind in ("scenic", "beauty"):  # keep the length near a source edge: shift inside
            shift = max(0.0, -a) - max(0.0, b - duration)
            a, b = a + shift, b + shift
        a, b = max(0.0, a), min(duration, b)
        ia = max(0, min(bin_of(a, DT), s0) - 5)
        ib = min(n, max(bin_of(b, DT), s1 + 1) + 5)
        score[ia:ib] = 0.0
        taken[ia:ib] = True
        sl = slice(bin_of(a, DT), max(bin_of(a, DT) + 1, bin_of(b, DT)))
        sigs = {k: round(float(v[sl].max()), 3) for k, v in features.items()}
        picks.append(
            Pick(
                start=round(a, 2),
                end=round(b, 2),
                peak_t=t,
                peak=peak,
                kind=kind,
                signals=sigs,
                label=_label(kind, ev),
                event=ev,
            )
        )
    return _deoverlap(picks, duration)


def _label(kind: str, ev: dict[str, Any] | None) -> str:
    if kind == "airtime" and ev:
        return f"jump {ev['air_s']:.1f}s"
    if kind == "crash" and ev:
        return f"crash {ev['peak_g']:.0f}g"
    return KIND_LABEL.get(kind, kind)


def _regrow(p: Pick, keep: list[Pick], duration: float) -> None:
    """Extend a trimmed scenic pick back to its minimum length on a free side, inside the
    source and off the kept picks; left as it is when it cannot reach it."""
    need = GEOMETRY[p.kind][0] - (p.end - p.start)
    if need <= 0:
        return
    lo = max([q.end for q in keep if q.end <= p.start] or [0.0])
    hi = min([q.start for q in keep if q.start >= p.end] or [duration])
    hi = min(hi, duration)
    if p.peak_t < p.start + (p.end - p.start) / 2 and hi - p.end >= need:
        p.end = round(p.end + need, 2)
    elif p.start - lo >= need:
        p.start = round(p.start - need, 2)
    elif hi - p.end >= need:
        p.end = round(p.end + need, 2)


def _deoverlap(picks: list[Pick], duration: float = float("inf")) -> list[Pick]:
    """Trim overlaps in favour of the higher peak; drop clips that become too short."""
    keep: list[Pick] = []
    for p in sorted(picks, key=lambda p: -p.peak):
        for q in keep:
            if overlaps(p.start, p.end, q.start, q.end):
                if p.peak_t < q.start:
                    p.end = min(p.end, q.start)
                else:
                    p.start = max(p.start, q.end)
        if p.kind in ("scenic", "beauty"):
            _regrow(p, keep, duration)
        if p.end - p.start >= 0.6 * GEOMETRY.get(p.kind, GEOMETRY["vlm"])[0]:
            keep.append(p)
    return keep


def must_include_picks(
    src: Path, ctx: ActionCamContext, threshold: float, duration: float, offset: float = 0.0
) -> list[Pick]:
    """Clips for crashes at or above ``threshold`` confidence (``crashes.json``).

    Learned taste weights underweight rare events (a crash is a few seconds of
    a day), so a confident crash is added regardless of the weights: its
    planned clip (approach, impact, aftermath) and, when one was found, the
    reaction afterwards. ``threshold`` <= 0 turns this off.

    Args:
        src: Source path.
        ctx: Day context (``ctx.crashes``).
        threshold: Minimum crash confidence (0-1).
        duration: Length of this (part of the) source.
        offset: Start of a recovered part (results are part-relative).
    """
    if threshold <= 0:
        return []
    out: list[Pick] = []
    for c in ctx.crashes.get(_key(src), []):
        if c.get("confidence", 0.0) < threshold:
            continue
        spans = [("crash", c["clip"]["start"], c["clip"]["end"], c["t0"])]
        if c["clip"].get("reaction"):
            r = c["clip"]["reaction"]
            spans.append(("crash reaction", r["start"], r["end"], r["start"]))
        for label, a, b, peak_t in spans:
            a, b = max(0.0, a - offset), min(duration, b - offset)
            if b - a < 1.0:
                continue  # in another part of a recovered source
            out.append(
                Pick(
                    start=round(a, 2),
                    end=round(b, 2),
                    peak_t=peak_t - offset,
                    peak=float(c["confidence"]),
                    kind="wipeout",
                    signals={
                        "wipeout": round(float(c["confidence"]), 3),
                        **{k: round(float(v), 3) for k, v in c.get("scores", {}).items()},
                    },
                    label=label,
                    event={
                        "type": "crash",
                        "id": c.get("id"),
                        "t": c["t0"],
                        "end": c["t1"],
                        "confidence": c["confidence"],
                    },
                )
            )
    return out


def merge_must_include(picks: list[Pick], forced: list[Pick]) -> list[Pick]:
    """``forced`` plus the picks that do not overlap any of them."""
    keep = [p for p in picks if not any(p.start < f.end and f.start < p.end for f in forced)]
    return forced + keep


# --------------------------------------------------------------------------- persistence
def features_path(project: Path, src: Path, offset: float = 0.0) -> Path:
    """``<project>/action_cam_features/<stem>-<digest>.npz`` for one source (part)."""
    digest = hashlib.sha1(f"{_key(src)}|{offset:.3f}".encode()).hexdigest()[:8]
    return project / FEATURES_DIR / f"{source_path(src).stem}-{digest}.npz"


def save_features(
    project: Path,
    src: Path,
    offset: float,
    duration: float,
    features: dict[str, np.ndarray],
    mask: np.ndarray,
    friends: np.ndarray,
    events: list[dict[str, Any]],
) -> Path:
    """Store the grids so ``scripts/refmatch.py`` can refit and re-rank without re-analysis."""
    path = features_path(project, src, offset)
    meta = json.dumps(
        {"source": str(src), "offset": offset, "duration": duration, "events": events}
    )
    arrays: dict[str, Any] = {f"f_{k}": v.astype(np.float32) for k, v in features.items()}
    cache.save_npz(  # atomic (held back until `analyze` completes)
        path,
        parents=True,
        mask=mask.astype(np.float32),
        friends=friends.astype(np.float32),
        meta=np.array(meta),
        **arrays,
    )
    return path


def load_features(path: Path, data: bytes | None = None) -> dict[str, Any]:
    """Inverse of :func:`save_features` (of the file ``path``, or of its bytes ``data``).

    Raises:
        ValueError: For a file of an older Cutpoint, with the grid ``laughter`` (now
            ``voice_laughter``): naming the file and saying to analyze again.
    """
    with np.load(path if data is None else io.BytesIO(data)) as z:
        if "f_laughter" in z.files:
            raise ValueError(
                f"{path}: action-cam features of an older Cutpoint (grid 'laughter', now "
                "'voice_laughter'); run `cutpoint analyze --style action-cam` on the "
                "project again to rebuild them"
            )
        meta = json.loads(str(z["meta"]))
        return {
            **meta,
            "mask": z["mask"].astype(float),
            "friends": z["friends"].astype(float),
            "features": {k[2:]: z[k].astype(float) for k in z.files if k.startswith("f_")},
        }


def load_part(project: Path, src: Path, offset: float = 0.0) -> dict[str, Any] | None:
    """:func:`load_features` of one source (part) of ``project``, also while ``analyze``
    still holds this run's file back (:func:`cutpoint.cache.hold_outputs`); None without
    one."""
    path = features_path(project, src, offset)
    data = cache.load_bytes(path)
    if data is None:
        return None
    try:
        return load_features(path, data)
    except cache.NPZ_ERRORS as err:
        logger.warning("%s: action-cam features unreadable (%s); treated as missing", path, err)
        return None


def load_project_features(project: Path) -> list[dict[str, Any]]:
    """Every saved source of an action-cam project (offset-0 parts first)."""
    folder = project / FEATURES_DIR
    if not folder.is_dir():
        raise FileNotFoundError(
            f"{folder} not found; run `cutpoint analyze --style action-cam` first"
        )
    return sorted(
        (load_features(p) for p in folder.glob("*.npz")), key=lambda d: (d["source"], d["offset"])
    )
