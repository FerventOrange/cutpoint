"""Direction QA of rendered 360 clips (``cutpoint 360 qa``).

Ground truth is the rendered picture: every clip is decoded at ``fps`` (2) and
640x360, the visual-layer models run on those frames (3-crop CLIP, Faster
R-CNN persons, person-crop CLIP) and each frame gets flags:

``occluded``
    a confident "self" person box (the wearer's glove, arm, sleeve, own body)
    covers more than ``self_area`` of the frame, unless it only comes in from
    the bottom (:func:`wearer_allowed`), or the zero-shot occluder prompts
    (the profile's ``occluder`` captions, max over the 3 crops) exceed ``occl_zs``.
``too_close``
    any confident person box (but an allowed self box) covers more than
    ``close_area`` of the frame, or is (nearly) full height and wide.
``edge_cut``
    the subject (largest kept person, if at least ``size_min_h`` tall) or any
    kept person of area >= ``edge_min_area`` touches the left / right edge (from
    ``edge_side_min_area`` there when that is lower: the ``--paths`` QA's projected
    boxes), or the top edge while taller than ``edge_top_h`` and ending above
    ``edge_top_max_y2`` (feet cut at the bottom are fine; a box spanning the
    frame height is a tight framing, reported by ``size_ok``). A box sharing
    ``edge_self_overlap`` of the smaller one's area with a self box and at most
    :data:`~cutpoint.pano.boxes.SELF_DUPLICATE_MAX_RATIO` times its area is the wearer
    detected twice and does not count.
``low_info``
    fog / flat snow / sky: low grey contrast plus the profile's ``low_info``
    prompts (mean over the crops), or a very confident prompt alone.
``too_far``
    on a ``friend`` target: the subject is shorter than ``too_far_h``.
``dark``
    a covered lens or a camera being handled: mean grey below ``dark_mean`` and
    ``dark_rel`` x the clip's median, with more than ``dark_share`` of the pixels
    near black (grey < ``dark_px``); or mean grey below ``dark_abs`` (covered throughout).
``tilt``
    the rendered horizon roll exceeds ``tilt_deg``: the IMU's true up seen through
    the ``v360`` rotation the clip was rendered with, replayed from its ``.cmd`` file
    (:mod:`cutpoint.pano.qa_horizon`), so render bugs show. A clip without a
    readable ``.cmd`` (rendered before the file had a header, or a still path) falls
    back to the renderer's own stabilisation model (:func:`horizon_roll`), which only
    shows the tilt the render intends; ``qa.json`` names the ``source`` of the horizon.

Self boxes: when the clip's director path, IMU orientation and 360 view layer are at
hand and the render was levelled with that IMU (dual fisheye, or an SDK stitch without
FlowState), a person box is the wearer when its centre, seen through the rotation the
clip was rendered with, lies in the wearer cone (:func:`cone_self`: the cone the
geometric QA and the director use, :func:`views.wearer_cone` around the clip's wearer axis).
The own-body CLIP classifier (:func:`cutpoint.events.visual.self_boxes`) misses the
wearer's head, goggles and gloves at the frame edge; it still runs, and a box either one
tags is self (``self_method`` ``cone+clip``), or alone when the cone is unavailable
(``clip``). ``self_tags`` counts the boxes each one tagged (``cone`` None without it).

Pan metrics come from the director path (30 fps samples of
:func:`cutpoint.pano.director.evaluate`, hard cuts excluded). Per clip:
flag shares, longest runs, flagged spans, a 0-100 score and a pass/fail by
the rule in :class:`QAThresholds`; per edit the duration-weighted summary.
When ``360 director --vl-check`` ran, the bad frames its vision model found in
the clip (the path's ``vl`` record, :func:`vl_summary`) count toward the pass
too (``max_vl_bad``); a path without that record (check skipped or the model
unavailable) is judged without it.

Zero-shot captions (occluders, low information, the beauty and own-body prompts)
come from the project's activity profile (:func:`cutpoint.activity.project_prompts`:
its ``activity.json``, else the ``generic`` lists); :func:`qa_negatives` are the negatives
shared by the occluder and low-information prompts.

Inputs: a clips folder (``manifest.json`` entries with ``pano.path_file`` and
``start``) or a director preview folder (``NNN_x.mp4`` + ``NNN_x.json``; the
offset is the path's ``segment.start``). Outputs go to ``<dir>_qa/``:
``qa.json``, ``flagged_NN.jpg`` (one tile per flagged span; subject box green,
self boxes red) and ``overview_NN.jpg`` (one frame per 2 s per clip). Each ``qa.json``
clip records how it was rendered (:data:`RENDER_KEYS`: source ``mode``, ``proxy`` for
the previews, levelling, FlowState, input file name, ``cmd_every``) and the edit summary
breaks ``edge_cut`` down by ``mode`` and ``self_method`` (:func:`edge_cut_by`), so preview
and final-clip runs can be compared.
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cutpoint import cache, folders, written
from cutpoint.config import path_key
from cutpoint.pano import boxes as B
from cutpoint.projectfiles import MANIFEST
from cutpoint.utils import clip_files

if TYPE_CHECKING:
    from cutpoint.activity import Prompts
    from cutpoint.pano import geometry as G

logger = logging.getLogger(__name__)

QA_VERSION = 1
PROBLEM_FLAGS = ("occluded", "too_close", "edge_cut", "low_info", "too_far", "tilt", "dark")
CAPTION = {
    "occluded": "OCCL",
    "too_close": "CLOSE",
    "edge_cut": "EDGE",
    "low_info": "LOW",
    "too_far": "FAR",
    "tilt": "TILT",
    "dark": "DARK",
}


def qa_negatives(prompts: Prompts | None = None) -> tuple[str, ...]:
    """Negative prompts shared by the ``occluder`` and ``low_info`` prompts of ``prompts``
    (default the active set): its group and highlight positives plus its ``scene``."""
    from cutpoint.activity import active_prompts  # noqa: PLC0415

    return (prompts or active_prompts()).qa_negatives()


def _project_of(qa_dir: Path) -> Path:
    """The project of a clips folder or of a director folder (``<project>/pano_paths/<name>``)."""
    return qa_dir.parent.parent if qa_dir.parent.name == "pano_paths" else qa_dir.parent


@dataclass(frozen=True)
class QAThresholds:
    """Every QA threshold (box sizes are shares of the frame, 0-1)."""

    # per frame
    person_min_score: float = 0.6  # PeopleRules.min_score
    subject_min_h: float = 0.06  # PeopleRules.min_height
    size_min_h: float = 0.17  # 0.22 at the old 72 deg FOV floor, x tan(36) / tan(43) at 86
    size_max_h: float = 0.80
    too_far_h: float = 0.12
    close_area: float = 0.62
    close_h: float = 0.95
    close_w: float = 0.65
    edge_margin: float = 0.01
    edge_min_area: float = 0.10  # other kept people this big count for edge cuts
    # ... at the left / right edge from this area when lower (the rendered QA keeps 0.10;
    # the --paths QA lowers it for its projected boxes: qa_paths.paths_thresholds)
    edge_side_min_area: float = 0.10
    edge_top_h: float = 0.30
    edge_top_max_y2: float = 0.90  # top contact of a box reaching lower is tight, not cut
    # a box sharing this much of the smaller one's area with a self box is the wearer
    # detected twice (head / goggles / gloves at the side edge), not an edge cut
    edge_self_overlap: float = 0.5
    safe_x: float = 0.05
    safe_top: float = 0.03
    self_area: float = 0.20
    # the wearer coming in from the bottom only (box reaching the bottom edge, top edge
    # this low) may be any size: wider framing shows the wearer's arms and gear there
    wearer_bottom_y2: float = 0.98
    wearer_bottom_y1: float = 0.60
    occl_zs: float = 0.8
    lowinfo_std: float = 0.07
    lowinfo_zs: float = 0.6
    lowinfo_zs_alone: float = 0.8
    # display tilt (deg): the render levels only level_strength of the camera lean, so
    # (1 - level_strength) of it (lean capped at max_follow_deg) shows by design; an
    # absolute cap on what is shown,
    # measured from the emitted v360 commands (falls back to the render's model, see tilt)
    tilt_deg: float = 12.0
    # a hand over the lens: grey mean 0.04 with 86 % of the pixels below 0.1 (its edge
    # frames 0.19 / 61 %, clip median 0.44); the darkest clean frame of a snow day, on a
    # dim lift ride (median 0.29), is 0.266 / 48 %: absolute limits alone are too close
    dark_mean: float = 0.22
    dark_px: float = 0.10
    dark_share: float = 0.5
    dark_rel: float = 0.6  # ... and this far below the clip's median mean grey
    dark_abs: float = 0.08  # dark on its own (a clip covered throughout)
    # score weights
    w_occluded: float = 2.0
    w_too_close: float = 2.0
    w_edge_cut: float = 1.5
    w_low_info: float = 1.0
    w_too_far: float = 0.5
    w_tilt: float = 1.0
    w_dark: float = 2.0  # a covered lens fails the clip, so it weighs like an occlusion
    # clip pass rule
    max_occl_close: float = 0.03
    max_occl_close_run_s: float = 1.0  # fail at a run >= this
    max_edge_cut: float = 0.08
    max_edge_run_s: float = 1.0  # fail at a run > this
    min_subject_present: float = 0.80
    max_low_info: float = 0.05
    max_pan_p95: float = 35.0
    max_pan_max: float = 55.0
    min_shot_s: float = 2.0
    max_horizon_p95: float = 12.0  # display tilt, see tilt_deg; any dark frame fails a clip too
    max_vl_bad: int = 1  # bad VL check frames (blocked / low info) a clip may have


def dark_frames(gray: np.ndarray, th: QAThresholds) -> np.ndarray:
    """Per frame of a clip's ``gray`` ``(n, h, w)`` (0-1): a covered lens / near-black
    picture, judged against the clip's own brightness."""
    g = gray.reshape(len(gray), -1)
    m = g.mean(1)
    rel = (m < th.dark_mean) & ((g < th.dark_px).mean(1) > th.dark_share)
    return (rel & (m < th.dark_rel * np.median(m))) | (m < th.dark_abs)


# --------------------------------------------------------------------------- per frame
def wearer_allowed(box: Any, th: QAThresholds) -> Any:
    """True where the wearer's in-frame box ``(x1, y1, x2, y2)`` (clipped, 0-1; arrays
    broadcast) is fine to show: at most ``self_area`` of the frame, or coming in from the
    bottom only (``y2 >= wearer_bottom_y2`` and ``y1 >= wearer_bottom_y1``).

    Shared by the director's safe-area pass, the geometric QA and :func:`frame_flags`.
    """
    x1, y1, x2, y2 = (np.asarray(v, float) for v in box)
    area = np.clip(x2 - x1, 0.0, None) * np.clip(y2 - y1, 0.0, None)
    bottom = (y2 >= th.wearer_bottom_y2) & (y1 >= th.wearer_bottom_y1)
    return (area <= th.self_area) | bottom


def _box_rows(det: np.ndarray, i: int) -> np.ndarray:
    return det[det[:, 0].astype(int) == i] if len(det) else np.zeros((0, 7))


def edge_candidates(
    rows: np.ndarray, sel: np.ndarray, th: QAThresholds, person_label: int = 1
) -> np.ndarray:
    """Per box of one frame (``rows`` in :func:`frame_flags` layout, ``sel`` its self
    flags): a candidate for an edge cut. Kept (confident, not self, at least
    ``subject_min_h`` tall) boxes of area >= ``edge_min_area`` (``edge_side_min_area``
    when lower for a box touching the left / right edge), and the subject (the
    largest kept box) when at least ``size_min_h`` tall; a box sharing
    ``edge_self_overlap`` with a self box, and at most
    :data:`~cutpoint.pano.boxes.SELF_DUPLICATE_MAX_RATIO` times its area
    (:func:`~cutpoint.pano.boxes.duplicates`), is the wearer detected twice and is left out.

    Shared by :func:`frame_flags` and ``360 qa --compare``
    (:func:`cutpoint.pano.qa_compare.cut_boxes`)."""
    if not len(rows):
        return np.zeros(0, bool)
    person = (rows[:, 1].astype(int) == person_label) & (rows[:, 2] >= th.person_min_score)
    h = rows[:, 6] - rows[:, 4]
    area = (rows[:, 5] - rows[:, 3]) * h
    kept = person & ~sel & (h >= th.subject_min_h)
    selfb = person & sel
    m = th.edge_margin
    side = (rows[:, 3] <= m) | (rows[:, 5] >= 1 - m)
    cand = kept & ((area >= th.edge_min_area) | (side & (area >= th.edge_side_min_area)))
    if kept.any():
        k = int(np.flatnonzero(kept)[np.argmax(area[kept])])
        if h[k] >= th.size_min_h:
            cand[k] = True
    if cand.any() and selfb.any():  # the wearer detected twice is not a cut
        cand &= ~B.duplicates(rows[:, 3:7], rows[selfb, 3:7], th.edge_self_overlap).any(1)
    return cand


def edge_hit(rows: np.ndarray, th: QAThresholds) -> np.ndarray:
    """Per box: touches the left / right edge, or the top while taller than
    ``edge_top_h`` and ending above ``edge_top_max_y2``."""
    if not len(rows):
        return np.zeros(0, bool)
    x1, y1, x2, y2 = (rows[:, c] for c in (3, 4, 5, 6))
    m = th.edge_margin
    top = (y1 <= m) & (y2 - y1 > th.edge_top_h) & (y2 < th.edge_top_max_y2)
    return (x1 <= m) | (x2 >= 1 - m) | top


def frame_flags(
    det: np.ndarray,
    is_self: np.ndarray,
    n: int,
    *,
    gray_std: np.ndarray,
    occl_zs: np.ndarray,
    lowinfo_zs: np.ndarray,
    targets: list[str],
    roll: np.ndarray | None,
    th: QAThresholds,
    person_label: int = 1,
    dark: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Per-frame QA records.

    Args:
        det: Detections ``(M, 7)`` (frame, label, score, x1, y1, x2, y2), normalised.
        is_self: Per detection row: the wearer's own body / gear (``self_boxes``).
        n: Number of frames.
        gray_std, occl_zs, lowinfo_zs: Per-frame grey std (0-1) and prompt scores.
        targets: Director target per frame (``friend`` / ``selfie`` / ...).
        roll: Rendered horizon roll (deg) per frame, or None.
        th: Thresholds.
        dark: Per frame: a near-black picture (:func:`dark_frames`), or None.

    Returns:
        ``{"flags", "subj", "self", "boxes", "size_ok", "safe", "occl_zs",
        "lowinfo_zs", "gray_std", "roll"}`` per frame (``subj`` = ``[x1, y1, x2, y2]``
        or None; ``boxes`` = every person detection ``[score, x1, y1, x2, y2, self]``).
    """
    out = []
    for i in range(n):
        rows = _box_rows(det, i)
        sel = is_self[det[:, 0].astype(int) == i] if len(det) else np.zeros(0, bool)
        person = (rows[:, 1].astype(int) == person_label) & (rows[:, 2] >= th.person_min_score)
        w = rows[:, 5] - rows[:, 3]
        h = rows[:, 6] - rows[:, 4]
        area = w * h
        kept = person & ~sel & (h >= th.subject_min_h)
        selfb = person & sel
        ok_self = selfb & wearer_allowed(rows[:, 3:7].T, th)  # not occluded / too close
        flags: list[str] = []
        subj = None
        if kept.any():
            k = int(np.flatnonzero(kept)[np.argmax(area[kept])])
            subj = [round(float(v), 4) for v in rows[k, 3:7]]
        # occluded: own body / gear filling the frame, or occluder prompts
        if (selfb & ~ok_self).any() or occl_zs[i] > th.occl_zs:
            flags.append("occluded")
        close = (area > th.close_area) | ((h >= th.close_h) & (w >= th.close_w))
        if (person & ~ok_self & close).any():
            flags.append("too_close")
        if (edge_candidates(rows, sel, th, person_label) & edge_hit(rows, th)).any():
            flags.append("edge_cut")
        lz = float(lowinfo_zs[i])
        if (gray_std[i] < th.lowinfo_std and lz > th.lowinfo_zs) or lz > th.lowinfo_zs_alone:
            flags.append("low_info")
        size_ok = safe = None
        if subj is not None:
            sh = subj[3] - subj[1]
            size_ok = th.size_min_h <= sh <= th.size_max_h
            safe = subj[0] >= th.safe_x and subj[2] <= 1 - th.safe_x and subj[1] >= th.safe_top
        if targets[i] == "friend" and subj is not None and subj[3] - subj[1] < th.too_far_h:
            flags.append("too_far")
        r = None if roll is None else float(roll[i])
        if r is not None and abs(r) > th.tilt_deg:
            flags.append("tilt")
        if dark is not None and dark[i]:
            flags.append("dark")
        out.append(
            {
                "flags": flags,
                "subj": subj,
                "self": [[round(float(v), 4) for v in rows[j, 3:7]] for j in np.flatnonzero(selfb)],
                "boxes": [
                    [*(round(float(v), 4) for v in rows[j, 2:7]), bool(sel[j])]
                    for j in np.flatnonzero(rows[:, 1].astype(int) == person_label)
                ],
                "size_ok": size_ok,
                "safe": safe,
                "occl_zs": round(float(occl_zs[i]), 3),
                "lowinfo_zs": round(lz, 3),
                "gray_std": round(float(gray_std[i]), 4),
                "roll": None if r is None else round(r, 2),
            }
        )
    return out


# --------------------------------------------------------------------------- path metrics
def upright_orientation(path: dict[str, Any]) -> G.Orientation | None:
    """The cached orientation track of an upright clip's path (``forward_axis`` the lens
    axis), for :func:`pan_metrics`; None for a mounted clip or an uncached track."""
    from cutpoint.pano import geometry as G  # noqa: PLC0415

    if path.get("forward_axis") != G.axis_name(G.LENS_V) or not path.get("source"):
        return None
    return G.load_orientation(Path(path["source"]))


def pan_metrics(
    path: dict[str, Any],
    start: float,
    dur: float,
    fps: float = 30.0,
    orient: G.Orientation | None = None,
) -> dict[str, Any]:
    """Pan speed / acceleration / jerk / FOV rate and cuts of ``[start, start + dur]``.

    ``orient`` (the clip's orientation track): an upright clip's yaw is judged in the
    world, as the viewer sees it, since its display frame turns with the camera's heading
    and the director holds the view against it (:func:`cutpoint.pano.director.hold_offset`).

    Speed is the angular rate of the view direction (yaw scaled by cos pitch,
    plus pitch) at ``fps`` samples, with differences across hard cuts dropped;
    acceleration and jerk use the yaw / pitch after a 5-sample moving average
    (key interpolation can step the velocity at keys, which makes raw second
    differences impulsive).
    """
    from cutpoint.pano import geometry as G  # noqa: PLC0415
    from cutpoint.pano.director import evaluate, shot_index  # noqa: PLC0415

    times = start + np.arange(0.0, max(dur, 1.0 / fps), 1.0 / fps)
    yaw, pitch, fov = evaluate(path, times)
    if orient is not None and orient.forward_axis == G.axis_name(G.LENS_V):
        yaw = yaw - np.interp(times, orient.t, orient.heading_smooth)
    seg = shot_index(path, times)

    def rate(a: np.ndarray, b: np.ndarray, scale: np.ndarray | None = None) -> np.ndarray:
        da = np.diff(a) * (1.0 if scale is None else scale[1:])
        return np.hypot(da, np.diff(b)) * fps

    same = seg[1:] == seg[:-1]
    cosp = np.cos(np.radians(pitch))
    speed = rate(yaw, pitch, cosp)[same]
    fov_rate = np.abs(np.diff(fov))[same] * fps
    acc_v, jerk_v = [], []
    for s in np.unique(seg):
        m = seg == s
        if m.sum() < 8:
            continue
        k = np.ones(5) / 5
        ys = np.convolve(np.pad(yaw[m], 2, mode="edge"), k, "valid")
        ps = np.convolve(np.pad(pitch[m], 2, mode="edge"), k, "valid")
        v = np.stack([np.diff(ys) * cosp[m][1:], np.diff(ps)], 1) * fps
        a = np.diff(v, axis=0) * fps
        acc_v.append(np.linalg.norm(a, axis=1))
        jerk_v.append(np.linalg.norm(np.diff(a, axis=0) * fps, axis=1))
    acc = np.concatenate(acc_v) if acc_v else np.zeros(0)
    jerk = np.concatenate(jerk_v) if jerk_v else np.zeros(0)
    cuts = [float(c) for c in path.get("cuts", []) if start < c < start + dur]
    bounds = [start, *cuts, start + dur]
    shots = np.diff(bounds)

    def p(x: np.ndarray, q: float) -> float:
        return round(float(np.percentile(x, q)), 1) if len(x) else 0.0

    return {
        "speed_p95": p(speed, 95),
        "speed_max": round(float(speed.max()), 1) if len(speed) else 0.0,
        "accel_p95": p(acc, 95),
        "jerk_p95": p(jerk, 95),
        "fov_rate_p95": p(fov_rate, 95),
        "cuts": len(cuts),
        "cut_times": [round(c - start, 2) for c in cuts],
        "min_shot_s": round(float(shots.min()), 2),
        "cuts_per_min": round(len(cuts) / max(dur / 60.0, 1e-6), 2),
    }


def nearest_keys(keys: list[dict[str, Any]], times: Any) -> list[dict[str, Any]]:
    """The nearest path key per (source) time (ties: the earlier key)."""
    kt = np.array([k["t"] for k in keys], float)
    idx = np.abs(kt[None, :] - np.asarray(times, float)[:, None]).argmin(1)
    return [keys[int(i)] for i in idx]


def targets_at(path: dict[str, Any] | None, times: np.ndarray) -> list[str]:
    """Director target of the nearest path key per (source) time."""
    if path is None or not path.get("keys"):
        return ["unknown"] * len(times)
    return [k["target"] for k in nearest_keys(path["keys"], times)]


def horizon_roll(orient: Any, path: dict[str, Any], times: np.ndarray) -> np.ndarray:
    """Roll (deg) of the true horizon in the rendered view at increasing source ``times``.

    The renderer's rotation is ``R = R_VW @ view`` at the frame shown at each time
    (:func:`render.model_rotations`, with the ``pano`` config's ``level_strength`` /
    ``tilt_follow_s`` / ``max_follow_deg``); the true up seen through it shows the tilt
    left in: ``u = R.T @ up`` in output coordinates, roll = atan2(u_x, -u_y).
    """
    from cutpoint.pano.render import model_frames, model_rotations  # noqa: PLC0415

    fps = float(orient.meta.get("fps") or 30000 / 1001)
    idx = np.clip(model_frames(times, fps), 0, len(orient.q) - 1)
    rot, _ = model_rotations(path, orient, idx, fps)
    up = np.einsum("kji,j->ki", orient.cam_to_world(idx), [0.0, -1.0, 0.0])
    out = np.zeros(len(idx))
    for i in range(len(idx)):
        u = rot[i].T @ up[i]
        out[i] = math.degrees(math.atan2(u[0], -u[1]))
    return out


RENDER_ASPECT = (1920, 1080)  # rendered clip frame (vertical: swapped); only the aspect matters


def render_rotations(
    item: dict[str, Any], orient: Any, src_times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(R, h_fov)`` of an IMU-levelled rendered clip at increasing source ``src_times``:
    output ray -> camera ray ``(K, 3, 3)`` and the horizontal FOV (deg) per time.

    From the clip's emitted ``v360`` commands when it has them (as
    :func:`qa_horizon.emitted_roll` replays them; an SDK equirect input is turned back
    into camera coordinates; the FOV from the path), else the renderer's model
    ``R_VW @ view`` and FOV at the frame shown (:func:`render.model_rotations`, as
    :func:`horizon_roll`).
    """
    from cutpoint.pano import geometry as G  # noqa: PLC0415

    t = np.asarray(src_times, float)
    cmd = item.get("commands")
    if cmd is not None:
        from cutpoint.pano.director import evaluate  # noqa: PLC0415

        first = round(cmd.start * cmd.fps)
        j = np.clip(np.round(t * cmd.fps).astype(int), first, len(orient.q) - 1)
        r = cmd.rotation(j / cmd.fps - cmd.start + 1e-6)
        r = G.SDK_EQUIRECT_FROM_CAMERA.T @ r if cmd.projection == "equirect" else r
        return r, evaluate(item["path"], t)[2]
    from cutpoint.pano.render import model_frames, model_rotations  # noqa: PLC0415

    fps = float(orient.meta.get("fps") or 30000 / 1001)
    idx = np.clip(model_frames(t, fps), 0, len(orient.q) - 1)
    return model_rotations(item["path"], orient, idx, fps)


def cone_self(item: dict[str, Any], det: np.ndarray, src_times: np.ndarray) -> np.ndarray | None:
    """Per detection row of a rendered clip: the box centre lies in the wearer cone.

    The geometric QA's wearer test (:func:`qa_paths.person_rows`) in the rendered
    picture: each box centre ``(cx, cy)`` (``det`` in :func:`frame_flags` layout,
    frame index into ``src_times``) is the output ray of a rectilinear frame with the
    FOV at that time, turned into camera coordinates with :func:`render_rotations`
    (rotation and FOV of one shown frame), and is the wearer within the clip's wearer cone
    (:func:`views.wearer_cone`, ``WEARER_CONE_DEG`` on a helmet mount) of its wearer
    axis (:func:`views.wearer_axis`).

    Returns:
        The boolean array, or None (use the CLIP classifier) when the clip has no
        director path or source, was not levelled with the IMU (a FlowState stitch or
        Studio export: the picture's relation to the camera is unknown), or its IMU
        orientation or 360 view layer is not cached.
    """
    from cutpoint.config import remap_source  # noqa: PLC0415
    from cutpoint.pano import geometry as G  # noqa: PLC0415
    from cutpoint.pano.views import load_views, wearer_axis, wearer_cone  # noqa: PLC0415

    path = item.get("path")
    if path is None or not item.get("imu_levelled") or not path.get("source"):
        return None
    src = remap_source(path["source"])
    orient = G.load_orientation(src)
    if orient is None or orient.q is None:
        return None
    pv = load_views(src)
    if pv is None:
        return None
    if not len(det):
        return np.zeros(0, bool)
    t = np.asarray(src_times, float)
    rot, fov = render_rotations(item, orient, t)
    w, h = (RENDER_ASPECT[1], RENDER_ASPECT[0]) if path.get("vertical") else RENDER_ASPECT
    fi = np.clip(det[:, 0].astype(int), 0, len(t) - 1)
    hf = fov[fi].astype(float)
    tx = np.tan(np.radians(hf) / 2)
    ty = np.array([math.tan(math.radians(G.flat_fov(float(f), w, h)) / 2) for f in hf])
    cx, cy = (det[:, 3] + det[:, 5]) / 2, (det[:, 4] + det[:, 6]) / 2
    d = np.stack([(2 * cx - 1) * tx, (2 * cy - 1) * ty, np.ones(len(det))], 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    cam = np.einsum("kij,kj->ki", rot[fi], d)
    ang = np.degrees(np.arccos(np.clip(cam @ wearer_axis(pv), -1.0, 1.0)))
    return ang <= wearer_cone(pv)


# --------------------------------------------------------------------------- aggregation
def runs_of(mask: Sequence[bool] | np.ndarray) -> list[tuple[int, int]]:
    """``[start, end)`` index ranges where ``mask`` is True."""
    m = np.r_[False, np.asarray(mask, bool), False]
    d = np.diff(m.astype(int))
    return [
        (int(a), int(b))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True)
    ]


def aggregate_clip(
    frames: list[dict[str, Any]],
    fps: float,
    pan: dict[str, Any] | None,
    horizon: dict[str, float] | None,
    th: QAThresholds,
    vl: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Shares, longest runs (s), flagged spans, score and pass for one clip.

    ``frames`` need ``t``, ``target`` and the :func:`frame_flags` fields. Shares
    of the problem flags are over all frames; ``subject_present`` /
    ``size_ok`` over ``friend`` frames; ``safe_area`` over frames with a subject.
    Each frame stands for ``1 / fps`` seconds. ``vl`` is the clip's
    :func:`vl_summary` (None: no VL check, no say in the pass).
    """
    n = len(frames)
    has = {f: np.array([f in fr["flags"] for fr in frames], bool) for f in PROBLEM_FLAGS}
    has["occl_close"] = has["occluded"] | has["too_close"]
    share: dict[str, Any] = {f: round(float(v.mean()), 3) if n else 0.0 for f, v in has.items()}
    runs = {
        f: round(max((b - a for a, b in runs_of(v)), default=0) / fps, 2) for f, v in has.items()
    }
    friend = [fr for fr in frames if fr["target"] == "friend"]
    subj = [fr for fr in frames if fr["subj"] is not None]
    share["subject_present"] = (
        round(sum(fr["subj"] is not None for fr in friend) / len(friend), 3) if friend else None
    )
    share["size_ok"] = (
        round(sum(bool(fr["size_ok"]) for fr in friend) / len(friend), 3) if friend else None
    )
    share["safe_area"] = (
        round(sum(bool(fr["safe"]) for fr in subj) / len(subj), 3) if subj else None
    )
    cdev = [abs((fr["subj"][0] + fr["subj"][2]) / 2 - 0.5) for fr in subj]
    centre_dev = round(float(np.percentile(cdev, 90)), 3) if cdev else None
    spans = []
    for f in PROBLEM_FLAGS:
        for a, b in runs_of(has[f]):
            spans.append(
                {"what": f, "t0": frames[a]["t"], "t1": round(frames[b - 1]["t"] + 1 / fps, 2)}
            )
    spans.sort(key=lambda s: (s["t0"], s["what"]))
    penalty = (
        th.w_occluded * share["occluded"]
        + th.w_too_close * share["too_close"]
        + th.w_edge_cut * share["edge_cut"]
        + th.w_low_info * share["low_info"]
        + th.w_too_far * share["too_far"]
        + th.w_tilt * share["tilt"]
        + th.w_dark * share["dark"]
    )
    score = round(float(np.clip(100 * (1 - penalty), 0, 100)), 1)
    fails = []
    count = {f: int(v.sum()) for f, v in has.items()}
    # a single flagged frame is noise, not a share (short clips: 1 frame > 3-5 %)
    if share["occl_close"] > th.max_occl_close and count["occl_close"] > 1:
        fails.append(f"occluded+too_close {share['occl_close']:.0%}")
    if runs["occl_close"] >= th.max_occl_close_run_s:
        fails.append(f"occluded/close run {runs['occl_close']:.1f}s")
    if share["edge_cut"] > th.max_edge_cut:
        fails.append(f"edge_cut {share['edge_cut']:.0%}")
    if runs["edge_cut"] > th.max_edge_run_s:
        fails.append(f"edge_cut run {runs['edge_cut']:.1f}s")
    sp = share["subject_present"]
    if sp is not None and sp < th.min_subject_present:
        fails.append(f"subject present {sp:.0%}")
    if share["low_info"] > th.max_low_info and count["low_info"] > 1:
        fails.append(f"low_info {share['low_info']:.0%}")
    if pan is not None:
        if pan["speed_p95"] > th.max_pan_p95 or pan["speed_max"] > th.max_pan_max:
            fails.append(f"pan p95 {pan['speed_p95']:.0f} max {pan['speed_max']:.0f} deg/s")
        if pan["min_shot_s"] < th.min_shot_s:
            fails.append(f"shot {pan['min_shot_s']:.1f}s")
    if count["dark"]:
        fails.append(f"dark {count['dark'] / fps:.1f}s")
    if horizon is not None and horizon["p95"] > th.max_horizon_p95:
        fails.append(f"horizon p95 {horizon['p95']:.1f} deg")
    # like the shares above, a single bad frame is noise (the check samples few frames)
    if vl is not None and vl["bad"] > th.max_vl_bad:
        fails.append(f"vl {vl['bad']}/{vl['frames']} frames bad")
    return {
        "share": share,
        "runs": runs,
        "centre_dev_p90": centre_dev,
        "score": score,
        "pass": not fails,
        "fails": fails,
        "flags": spans,
    }


def edge_cut_by(clips: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    """``{value: {"clips", "frames", "duration", "edge_cut"}}`` of the clips grouped by
    their record's ``key`` (``mode`` or ``self_method``; ``unknown`` when not recorded, as
    for a ``--paths`` path without its video): ``edge_cut`` is the duration-weighted share,
    as in the edit's ``share``."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for c in clips:
        groups.setdefault(str(c.get(key) or "unknown"), []).append(c)
    out = {}
    for name, cs in sorted(groups.items()):
        vals = [(c["share"].get("edge_cut"), float(c["duration"])) for c in cs]
        vals = [(v, d) for v, d in vals if v is not None]
        w = sum(d for _, d in vals)
        out[name] = {
            "clips": len(cs),
            "frames": sum(len(c.get("frames") or []) for c in cs),
            "duration": round(sum(float(c["duration"]) for c in cs), 2),
            "edge_cut": round(sum(v * d for v, d in vals) / w, 3) if w > 0 else None,
        }
    return out


def aggregate_edit(clips: list[dict[str, Any]]) -> dict[str, Any]:
    """Duration-weighted edit summary of per-clip results (with the ``edge_cut`` share by
    render ``mode`` and ``self_method``, :func:`edge_cut_by`)."""
    dur = np.array([c["duration"] for c in clips], float)
    total = float(dur.sum())
    if not clips or total <= 0:
        return {"clips": len(clips), "duration": 0.0}

    def wmean(key: str) -> float | None:
        vals = [(c["share"].get(key), d) for c, d in zip(clips, dur, strict=True)]
        vals = [(v, d) for v, d in vals if v is not None]
        if not vals:
            return None
        return round(sum(v * d for v, d in vals) / sum(d for _, d in vals), 3)

    pans = [c["pan"] for c in clips if c.get("pan")]
    hor = [c["horizon"] for c in clips if c.get("horizon")]
    vls = [c["vl"] for c in clips if c.get("vl")]
    return {
        "clips": len(clips),
        "passed": sum(bool(c["pass"]) for c in clips),
        "pass_share": round(sum(bool(c["pass"]) for c in clips) / len(clips), 3),
        "duration": round(total, 2),
        "score": round(float(np.dot([c["score"] for c in clips], dur) / total), 1),
        "share": {
            k: wmean(k)
            for k in (*PROBLEM_FLAGS, "occl_close", "subject_present", "size_ok", "safe_area")
        },
        "longest_occl_close_run_s": max(c["runs"]["occl_close"] for c in clips),
        "pan_p95_max": max((p["speed_p95"] for p in pans), default=None),
        "pan_max": max((p["speed_max"] for p in pans), default=None),
        "jerk_p95_max": max((p["jerk_p95"] for p in pans), default=None),
        "min_shot_s": min((p["min_shot_s"] for p in pans), default=None),
        "horizon_p95_max": max((h["p95"] for h in hor), default=None),
        "horizon_max": max((h["max"] for h in hor), default=None),
        "vl_checked": len(vls),
        "vl_bad": sum(v["bad"] for v in vls),
        "by_mode": edge_cut_by(clips, "mode"),
        "by_self_method": edge_cut_by(clips, "self_method"),
    }


# --------------------------------------------------------------------------- inputs
def load_path(ref: str | None) -> dict[str, Any] | None:
    """The camera path in the file ``ref`` (through ``source_remap``), or None when there is
    none or it is not a usable path (a WARNING names the problem,
    :func:`cutpoint.pano.director.validate_path`)."""
    if not ref:
        return None
    from cutpoint.config import remap_source  # noqa: PLC0415
    from cutpoint.pano.director import validate_path  # noqa: PLC0415

    for p in (Path(ref), remap_source(ref)):
        if p.is_file():
            try:
                return validate_path(cache.read_json(p))
            except ValueError as err:
                logger.warning("%s: not a usable camera path (%s)", p, err)
                return None
    return None


def imu_levelled(pano: dict[str, Any]) -> bool:
    """True when the renderer levelled the clip with our IMU track (dual fisheye, or
    an SDK stitch whose sidecar says no FlowState), so the horizon can be checked; as the
    render recorded it (``levelled`` False)."""
    mode = pano.get("mode")
    if mode in ("dfisheye", "proxy"):
        return True
    return mode in ("sdk", "studio") and pano.get("levelled") is False


# how a clip was rendered (:func:`render_info`), kept in its ``qa.json`` record
RENDER_KEYS = ("mode", "imu_levelled", "levelled", "flowstate", "input", "cmd_every")


def _basename(f: str | None) -> str | None:
    """The file name of a recorded path (either slash: it may come from another OS)."""
    return re.split(r"[\\/]", f)[-1] if f else None


def render_info(pano: dict[str, Any], file: str) -> dict[str, Any]:
    """:data:`RENDER_KEYS` of a clips-folder clip ``file``, from its manifest ``pano`` record.

    ``mode`` is the render source (``sdk``, ``studio`` or ``dfisheye``), ``levelled`` and
    ``flowstate`` as recorded by the render, ``input`` the file name of the first render
    input and ``cmd_every`` the frames between ``v360`` updates; None where unknown. An SDK
    or Studio record without ``levelled`` (exported by an older Cutpoint) is logged: no
    horizon check for it until the clips are exported again."""
    mode = pano.get("mode")
    inputs = [str(f) for f in pano.get("inputs") or []]
    if mode in ("sdk", "studio") and "levelled" not in pano:
        logger.warning(
            "%s: exported by an older Cutpoint (no levelled record); export the clips "
            "again for a full check",
            file,
        )
    return {
        "mode": mode,
        "imu_levelled": imu_levelled(pano),
        "levelled": pano.get("levelled"),
        "flowstate": pano.get("flowstate"),
        "input": _basename(inputs[0]) if inputs else None,
        "cmd_every": pano.get("cmd_every"),
    }


def preview_render_info(path: dict[str, Any]) -> dict[str, Any]:
    """:data:`RENDER_KEYS` of a director preview (``360 director --preview``): the
    ``.lrv`` proxy (``proxy``; ``dfisheye``, the ``.insv``, for a clip without one) at one
    command per frame, levelled with our IMU track."""
    src = str(path.get("source") or "")
    return {
        "mode": "proxy" if src.lower().endswith(".lrv") else "dfisheye",
        "imu_levelled": True,
        "levelled": False,
        "flowstate": False,
        "input": _basename(src),
        "cmd_every": 1,
    }


def find_inputs(qa_dir: Path) -> list[dict[str, Any]]:
    """Rendered clips of a clips folder or director preview folder.

    Returns:
        ``{"file", "video", "offset", "kind", "path", "path_missing", "commands"}`` plus
        :data:`RENDER_KEYS` per clip (``path`` is the director path dict or None;
        ``path_missing`` when the manifest names a path file that is gone; ``commands``
        the parsed ``.cmd`` file of an IMU-levelled clip, or None; :func:`render_info`,
        :func:`preview_render_info`).
    """
    from cutpoint.pano.director import validate_path  # noqa: PLC0415

    files = clip_files(qa_dir)
    manifest = cache.load_json(qa_dir / MANIFEST)
    out = []
    if manifest is not None:
        by_file = {e["file"]: e for e in manifest.get("clips", [])}
        for f in files:
            e = by_file.get(f.name)
            if e is None:
                continue
            pano = e.get("pano") or {}
            path = load_path(pano.get("path_file"))
            missing = bool(pano.get("path_file")) and path is None
            info = render_info(pano, f.name)
            levelled = info["imu_levelled"]
            cmd = None
            if levelled and path is not None and pano.get("cmd_file"):
                cmd = _sibling(pano["path_file"], pano["cmd_file"])
            if missing:
                logger.warning(
                    "%s: director path %s not found; no targets, pans or horizon",
                    f.name,
                    pano["path_file"],
                )
            out.append(
                {
                    "file": f.name,
                    "video": f,
                    "offset": float(e["start"]),
                    "kind": e.get("kind"),
                    "path": path,
                    "path_missing": missing,
                    **info,
                    "commands": load_commands(f.name, cmd) if levelled and path else None,
                }
            )
        return out
    for f in files:
        js = f.with_suffix(".json")
        if not js.is_file():
            continue
        try:
            path = validate_path(cache.read_json(js))
        except ValueError as err:
            logger.warning("%s: not a usable camera path (%s); skipped", js, err)
            continue
        out.append(
            {
                "file": f.name,
                "video": f,
                "offset": float(path["segment"]["start"]),
                "kind": path.get("kind"),
                "path": path,
                "path_missing": False,
                **preview_render_info(path),
                "commands": load_commands(f.name, f.with_suffix(".cmd")),
            }
        )
    return out


def _sibling(path_file: str, name: str) -> Path:
    """``name`` in the folder of ``path_file`` (as recorded, else through ``source_remap``)."""
    from cutpoint.config import remap_source  # noqa: PLC0415

    here = Path(path_file).parent / name
    return here if here.is_file() else remap_source(path_file).parent / name


def load_commands(file: str, cmd: Path | None) -> Any:
    """The parsed ``.cmd`` file of a rendered clip (:func:`qa_horizon.read_commands`), or
    None (logged: the horizon then comes from the stabilisation model)."""
    from cutpoint.pano.qa_horizon import read_commands  # noqa: PLC0415

    got = None
    if cmd is not None and cmd.is_file():
        try:
            got = read_commands(cmd)
        except (ValueError, KeyError) as err:
            logger.warning("%s: unreadable v360 commands %s (%s)", file, cmd, err)
    if got is None:
        logger.info(
            "%s: no recorded v360 commands; horizon predicted from the stabilisation model "
            "(re-render the clip to measure it)",
            file,
        )
    return got


# --------------------------------------------------------------------------- run
def decode(video: Path, fps: float, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """``(times, frames)`` of ``video`` at ``fps``, scaled to ``size`` (RGB uint8).

    ``round=up``: the frame at each time (the default rounding shows a later one)."""
    from cutpoint.ffmpeg_utils import decode_raw  # noqa: PLC0415

    w, h = size
    ts, frames = [], []
    for t, fr in decode_raw(
        video,
        size=size,
        vf=f"fps={fps:g}:round=up,scale={w}:{h}:flags=area,format=rgb24",
        vf_cuda=f"fps={fps:g}:round=up,scale_cuda={w}:{h}:format=nv12,hwdownload,format=nv12,format=rgb24",
        pts=True,
    ):
        ts.append(t)
        frames.append(fr)
    return np.array(ts, float), np.stack(frames) if frames else np.zeros((0, h, w, 3), np.uint8)


def horizon(item: dict[str, Any], src_times: np.ndarray) -> np.ndarray | None:
    """Per-time rendered roll, or None (not IMU-levelled, no path / cached IMU).

    Measured from the clip's emitted ``v360`` commands (``item["commands"]``,
    :func:`qa_horizon.emitted_roll`) when it has them, else predicted from the director
    path with the renderer's model (:func:`horizon_roll`); :func:`horizon_source` says which.
    """
    from cutpoint.config import remap_source  # noqa: PLC0415
    from cutpoint.pano.geometry import load_orientation  # noqa: PLC0415
    from cutpoint.pano.qa_horizon import emitted_roll  # noqa: PLC0415

    path = item["path"]
    if path is None or not item.get("imu_levelled") or not path.get("source"):
        return None
    orient = load_orientation(remap_source(path["source"]))
    if orient is None:
        return None
    if item.get("commands") is not None:
        return emitted_roll(item["commands"], orient, src_times)
    return horizon_roll(orient, path, src_times)


def ensure_horizon_tracks(items: list[dict[str, Any]], project: Path) -> None:
    """Compute the cached orientation track of every IMU-levelled clip of ``items`` that has
    none, so :func:`horizon` and :func:`cone_self` can use it. After an update that raised
    ``ORIENT_VERSION`` the old file is no longer read and the check of clips exported before
    would be skipped (#1916). Fusing a track reads the clip's IMU (seconds a clip, over a
    network share too), so it is computed once per source and only when missing; a recording
    that cannot be read, or has no clip in ``project``'s ``pano.json``, is named in a WARNING
    and its horizon is not checked."""
    from cutpoint.config import remap_source  # noqa: PLC0415
    from cutpoint.pano import geometry as G  # noqa: PLC0415
    from cutpoint.pano.project import clip_for, load  # noqa: PLC0415
    from cutpoint.pano.render import clip_orientation  # noqa: PLC0415

    lacking: dict[str, str] = {}  # source -> the first clip file that needs its track
    for it in items:
        path = it.get("path")
        if path is None or not it.get("imu_levelled") or not path.get("source"):
            continue
        if (
            path["source"] not in lacking
            and G.load_orientation(remap_source(path["source"])) is None
        ):
            lacking[path["source"]] = it["file"]
    if not lacking:
        return
    clips = load(project)
    for src, file in lacking.items():
        clip = clip_for(clips, src)
        try:
            if clip is None:
                raise ValueError(f"no clip for it in {project / 'pano.json'}")
            logger.info(
                "%s: computing the orientation track of %s for the horizon", file, clip.clip_id
            )
            clip_orientation(clip)
        except Exception as err:  # noqa: BLE001 - any IMU or file error: the check is skipped
            logger.warning(
                "%s: horizon not checked: the orientation track of %s is not cached and cannot "
                "be computed (%s)",
                file,
                Path(src).name,
                err,
            )


def horizon_source(item: dict[str, Any]) -> str:
    """``commands`` (measured from the emitted ``v360`` commands) or ``model``."""
    return "commands" if item.get("commands") is not None else "model"


def qa_clip(
    item: dict[str, Any], models: Any, fps: float, size: tuple[int, int], th: QAThresholds
) -> dict[str, Any] | None:
    """Decode, run the models and evaluate one rendered clip (prompts: the active set)."""
    from cutpoint.activity import active_prompts  # noqa: PLC0415
    from cutpoint.events import visual as V  # noqa: PLC0415

    ts, frames = decode(item["video"], fps, size)
    if not len(ts):
        logger.warning("%s: no frames decoded", item["file"])
        return None
    data = V.visual_data_from_frames(models, ts, frames)
    gray = frames.astype(np.float32).mean(3) / 255.0
    gray_std = gray.reshape(len(gray), -1).std(1)
    dark = dark_frames(gray, th)
    del frames, gray
    pr = active_prompts()
    neg = pr.qa_negatives()
    emb = data.emb.astype(np.float32)
    occl = V.prompt_score(emb, pr.occluder, neg, models).max(1)
    low = V.prompt_score(emb, pr.low_info, neg, models).mean(1)
    src_t = item["offset"] + ts
    clip_self = V.self_boxes(data)  # always run: also the fallback
    cone = cone_self(item, data.det, src_t)
    if cone is None:
        is_self, self_method = clip_self, "clip"
    else:
        is_self, self_method = cone | clip_self, "cone+clip"
    self_tags = {
        "cone": None if cone is None else int(cone.sum()),
        "clip": int(np.asarray(clip_self, bool).sum()),
    }
    logger.debug("%s: self boxes by %s %s", item["file"], self_method, self_tags)
    roll_frames = horizon(item, src_t)
    targets = targets_at(item["path"], src_t)
    recs = frame_flags(
        data.det,
        is_self,
        len(ts),
        gray_std=gray_std,
        occl_zs=occl,
        lowinfo_zs=low,
        targets=targets,
        roll=roll_frames,
        th=th,
        dark=dark,
    )
    for t, tg, r in zip(ts, targets, recs, strict=True):
        r["t"] = round(float(t), 2)
        r["target"] = tg
    from cutpoint.ffmpeg_utils import probe  # noqa: PLC0415

    dur = float(probe(item["video"]).duration)
    pan = (
        pan_metrics(item["path"], item["offset"], dur, orient=upright_orientation(item["path"]))
        if item["path"]
        else None
    )
    hor = None
    if item["path"] is not None:
        hor = horizon_summary(
            horizon(item, item["offset"] + np.arange(0.0, dur, 1 / 30.0)), horizon_source(item)
        )
    try:
        beauty = round(float(V.beauty_score(V.frame_scores(data, models)).mean()), 3)
    except FileNotFoundError:  # no aesthetic head installed
        beauty = None
    return clip_record(item, dur, recs, fps, pan, hor, th, beauty, self_method, self_tags)


def horizon_summary(roll: np.ndarray | None, source: str | None = None) -> dict[str, Any] | None:
    """``{"p95", "max"}`` of the absolute rendered roll (plus ``source``, see
    :func:`horizon_source`, when given), or None."""
    if roll is None or not len(roll):
        return None
    a = np.abs(roll)
    out: dict[str, Any] = {
        "p95": round(float(np.percentile(a, 95)), 2),
        "max": round(float(a.max()), 2),
    }
    if source is not None:
        out["source"] = source
    return out


FRAME_KEYS = (
    "t",
    "target",
    "flags",
    "subj",
    "self",
    "boxes",
    "occl_zs",
    "lowinfo_zs",
    "gray_std",
    "roll",
)
# geometric QA: seconds to the view frame used (None: none), and the boxes dropped as
# mostly outside the view ([x1, y1, x2, y2, is_self], clipped to the frame)
EXTRA_FRAME_KEYS = ("view_dt", "slivers")


def vl_summary(path: dict[str, Any] | None, offset: float, dur: float) -> dict[str, Any] | None:
    """The director's VL check of a clip's span ``[offset, offset + dur]`` (source s).

    Returns:
        ``{"model", "frames", "bad", "flags"}`` from the path's ``vl`` record, ``bad``
        and ``flags`` limited to the span (``frames`` counts the whole checked segment),
        or None when the check did not run or no frame was answered.
    """
    vl = (path or {}).get("vl")
    if not isinstance(vl, dict) or not vl.get("frames"):
        return None
    flags = [f for f in vl.get("flags", []) if offset <= float(f["t"]) <= offset + dur]
    return {"model": vl.get("model"), "frames": vl["frames"], "bad": len(flags), "flags": flags}


def _span(seg: Any) -> list[float] | None:
    """``[start, end]`` of a path's ``{"start", "end"}`` record, or None."""
    if not isinstance(seg, dict) or "start" not in seg or "end" not in seg:
        return None
    return [round(float(seg["start"]), 3), round(float(seg["end"]), 3)]


def clip_record(
    item: dict[str, Any],
    dur: float,
    recs: list[dict[str, Any]],
    fps: float,
    pan: dict[str, Any] | None,
    hor: dict[str, float] | None,
    th: QAThresholds,
    beauty: float | None = None,
    self_method: str | None = None,
    self_tags: dict[str, int | None] | None = None,
) -> dict[str, Any]:
    """The ``qa.json`` record of one clip (rendered or geometric QA).

    ``offset`` is the clip's source start, ``segment`` the path's planned
    ``[start, end]`` (None without a path), ``selected`` the path's ``selected`` span
    (``cutpoint clips``: the moment picked, before tails and padding; None for previews
    and older paths), :data:`RENDER_KEYS` how the clip was rendered (:func:`find_inputs`;
    None where the item has none), ``self_method`` how self boxes were
    tagged (``cone+clip`` or ``clip``, :func:`qa_clip`; ``cone`` for the geometric QA) and
    ``self_tags`` the boxes each method tagged. Frames keep :data:`FRAME_KEYS`
    plus :data:`EXTRA_FRAME_KEYS` where the QA recorded them."""
    vl = vl_summary(item.get("path"), float(item["offset"]), dur)
    agg = aggregate_clip(recs, fps, pan, hor, th, vl)
    path = item.get("path") or {}
    return {
        "file": item["file"],
        "kind": item["kind"],
        "path_missing": bool(item.get("path_missing")),
        "offset": round(float(item["offset"]), 3),
        "segment": _span(path.get("segment")),
        "selected": _span(path.get("selected")),
        **{k: item.get(k) for k in RENDER_KEYS},
        "self_method": self_method,
        "self_tags": self_tags,
        "duration": round(dur, 2),
        "share": agg["share"],
        "runs": agg["runs"],
        "pan": pan,
        "horizon": hor,
        "centre_dev_p90": agg["centre_dev_p90"],
        "beauty_mean": beauty,
        "vl": vl,
        "score": agg["score"],
        "pass": agg["pass"],
        "fails": agg["fails"],
        "flags": agg["flags"],
        "frames": [
            {k: r[k] for k in (*FRAME_KEYS, *(x for x in EXTRA_FRAME_KEYS if x in r))} for r in recs
        ],
    }


def _sheet_item(
    video: Path, stem: str, fr: dict[str, Any], what: str, view: str = ""
) -> dict[str, Any]:
    boxes = [(*b, False) for b in fr.get("self", [])]
    if fr["subj"] is not None:
        boxes.append((*fr["subj"], True))
    return {
        "path": str(video),
        "t": fr["t"],
        "caption": f"{stem[:16]} {fr['t']:.1f}s {what} {fr['target']}{view}",
        "boxes": boxes,
    }


def _views(path: dict[str, Any] | None, offset: float, frames: list[dict[str, Any]]) -> list[str]:
    """Per frame: `` y<yaw> p<pitch>`` of the director path at its source time (yaw wrapped
    to -180..180 degrees), or ``""`` for every frame without a path."""
    if not path or not path.get("keys"):
        return [""] * len(frames)
    from cutpoint.pano.director import evaluate  # noqa: PLC0415

    yaw, pitch, _ = evaluate(path, offset + np.array([fr["t"] for fr in frames], float))
    yaw = (yaw + 180.0) % 360.0 - 180.0
    return [f" y{y:.0f} p{q:.0f}" for y, q in zip(yaw, pitch, strict=True)]


def write_sheets(
    qa_dir: Path,
    out_dir: Path,
    clips: list[dict[str, Any]],
    paths: dict[str, dict[str, Any]] | None = None,
) -> list[Path]:
    """``flagged_NN.jpg`` (one tile per flagged span) and ``overview_NN.jpg``; overview tiles
    of a clip with a director path in ``paths`` (by file) also give its yaw and pitch."""
    from cutpoint.events.sheets import contact_sheet  # noqa: PLC0415

    flagged, overview = [], []
    for c in clips:
        video = qa_dir / c["file"]
        stem = Path(c["file"]).stem
        by_t = {fr["t"]: fr for fr in c["frames"]}
        seen: set[float] = set()
        for s in c["flags"]:
            inside = [fr for fr in c["frames"] if s["t0"] <= fr["t"] < s["t1"]]
            fr = inside[len(inside) // 2] if inside else by_t.get(s["t0"])
            if fr is None or fr["t"] in seen:
                continue
            seen.add(fr["t"])
            what = "/".join(CAPTION[f] for f in fr["flags"])
            flagged.append(_sheet_item(video, stem, fr, what))
        step = max(1, round(2.0 / max(1e-6, _frame_dt(c["frames"]))))
        picked = c["frames"][::step]
        views = _views((paths or {}).get(c["file"]), float(c["offset"]), picked)
        for fr, view in zip(picked, views, strict=True):
            what = "/".join(CAPTION[f] for f in fr["flags"]) or "ok"
            overview.append(_sheet_item(video, stem, fr, what, view))
    sheets = []
    for name, items, cols, width, per in (
        ("flagged", flagged, 4, 480, 24),
        ("overview", overview, 8, 240, 64),
    ):
        for k in range(0, len(items), per):
            out = _free_sheet(out_dir, f"{name}_{k // per + 1:02d}")
            p = contact_sheet(items[k : k + per], out, cols, width, save=_save_sheet)
            if p is not None:
                sheets.append(p)
    return sheets


def _save_sheet(path: Path, data: bytes) -> None:
    """Write a sheet of ``360 qa`` into its ``<dir>_qa`` folder (Cutpoint's) and record it."""
    path.parent.mkdir(parents=True, exist_ok=True)  # as the sheet writer does for others
    written.save_recorded(path, data, always=True, by="360 qa")


def _free_sheet(out_dir: Path, stem: str) -> Path:
    """``<stem>.jpg`` in ``out_dir``, or ``<stem>-N.jpg`` while that name is taken: after
    :func:`_clear_sheets`, a sheet still there is the user's and is never written over."""
    path, n = out_dir / f"{stem}.jpg", 2
    while os.path.lexists(path):
        path, n = out_dir / f"{stem}-{n}.jpg", n + 1
    return path


def _ours(path: Path, record: dict[str, dict[str, int]]) -> bool:
    """Whether ``path`` is as ``360 qa`` wrote it: in ``record`` (:func:`cutpoint.written.recorded`)
    and unchanged since."""
    stamp = record.get(path_key(path.name, path.parent))
    return stamp is not None and folders.owns(folders.entry_stamp(path), stamp)


# the sheets 360 qa names (flagged_01.jpg; flagged_01-2.jpg next to a sheet of the user's)
SHEET_NAME = re.compile(r"(?:flagged|overview)_\d{2,}(?:-(?:[2-9]|[1-9]\d+))?\.jpg")
GAP_NAME = "edge_gap.json"  # what `360 qa --compare` writes next to the rendered qa.json


def _refuse_aside(out_dir: Path) -> None:
    """Refuse when ``out_dir`` holds a record kept aside (:func:`cutpoint.written.is_aside`),
    with or without a current record: it may list QA files this version cannot read, so no file
    here can be told from the user's. A folder that cannot be listed (not there yet) passes.

    Raises:
        UserError: Naming the kept-aside file.
    """
    from cutpoint.errors import UserError  # noqa: PLC0415

    try:
        aside = sorted(n for n in os.listdir(out_dir) if written.is_aside(n))  # noqa: PTH208
    except OSError:
        return
    if aside:
        raise UserError(
            f"Cannot use {out_dir}: it holds {aside[0]}, a record of the files Cutpoint wrote "
            "here that could not be read, so QA files in it may be Cutpoint's and cannot be "
            "told from yours. Nothing was changed. Move the QA files you want to keep and "
            f"remove {aside[0]}, or choose another --out."
        )


def check_out(
    out_dir: Path, names: tuple[str, ...], older: bool = True, starts: bool = True
) -> None:
    """Before a run writes the reports ``names`` into ``out_dir``: refuse when one of them is
    the user's, so nothing is analysed, written or deleted.

    In a folder with a record, a report is Cutpoint's only while the record lists it
    unchanged; any other (changed, copied in, or left out of the record) is the user's and
    the run is refused. A folder without a record is not checked: an older version's QA
    folder is taken over once (its reports replaced, recorded from then on), and one INFO
    line says so when ``older`` (a QA folder Cutpoint names, ``<dir>_qa``, ``<dir>_paths_qa``)
    and ``starts`` (this run starts the record: ``360 qa``, not ``--compare``, which only adds
    to a record that is there) and the folder holds files.

    A folder holding a record kept aside (:func:`_refuse_aside`) is refused first, whatever
    else it holds.

    Raises:
        UserError: Naming the file.
    """
    from cutpoint.errors import UserError  # noqa: PLC0415

    _refuse_aside(out_dir)
    if not (out_dir / written.RECORD).is_file():
        if older and starts and out_dir.is_dir() and any(out_dir.iterdir()):
            logger.info(
                "%s was made by an older version of Cutpoint: its QA files are replaced and "
                "recorded from now on",
                out_dir,
            )
        return
    record = written.recorded(out_dir)
    for name in names:
        path = out_dir / name
        if not os.path.lexists(path) or _ours(path, record):
            continue
        raise UserError(
            f"Cannot replace {name} in {out_dir}: not as Cutpoint wrote it (added, changed "
            "or renamed since?), so it is yours. Nothing was changed. Move or rename it, "
            "then run again."
        )


def _clear_sheets(out_dir: Path) -> None:
    """Delete the sheets of an earlier run (also with ``--json-only``: none go stale): those
    the folder's record (:mod:`cutpoint.written`) holds and that are unchanged. Any other is
    the user's (added, or changed since): it stays, with a WARNING, and the new sheet of that
    name gets a free one (:func:`_free_sheet`). A folder without a record (an older version's)
    loses its sheets by the names Cutpoint gives them (:data:`SHEET_NAME`) and its
    ``edge_gap.json``, which compared the qa.json this run replaces: so no file of Cutpoint's
    is left unrecorded there. A sheet of another name (``flagged_notes.jpg``) always stays.

    Raises:
        UserError: The folder holds a record kept aside (:func:`_refuse_aside`); nothing is
            deleted.
    """
    _refuse_aside(out_dir)
    old = sorted({*out_dir.glob("flagged_*.jpg"), *out_dir.glob("overview_*.jpg")})
    if not (out_dir / written.RECORD).is_file():  # taken over once (check_out said so)
        gap = out_dir / GAP_NAME
        if gap.is_file() and not gap.is_symlink():
            gap.unlink()
        record = None
    else:
        record = written.recorded(out_dir)
    for f in old:
        if SHEET_NAME.fullmatch(f.name) and (record is None or _ours(f, record)):
            f.unlink()
        else:
            logger.warning(
                "Kept %s in %s: not as Cutpoint wrote it (added or changed since), so it is "
                "yours. New sheets take other names.",
                f.name,
                out_dir,
            )


def _frame_dt(frames: list[dict[str, Any]]) -> float:
    if len(frames) < 2:
        return 0.5
    return float(np.median(np.diff([fr["t"] for fr in frames])))


def run_qa(
    qa_dir: Path,
    fps: float = 2.0,
    size: tuple[int, int] = (640, 360),
    json_only: bool = False,
    th: QAThresholds | None = None,
) -> dict[str, Any]:
    """Rendered-frame QA of every clip in ``qa_dir``; writes ``<qa_dir>_qa/``. The
    zero-shot captions are the project's (:func:`cutpoint.activity.project_prompts`)."""
    from cutpoint.activity import project_prompts, use_prompts  # noqa: PLC0415
    from cutpoint.errors import FFmpegError  # noqa: PLC0415
    from cutpoint.events.visual import VisualModels  # noqa: PLC0415

    # normalise "." / ".." (no name for <dir>_qa) without turning mapped drives into UNC
    qa_dir = Path(os.path.abspath(qa_dir))  # noqa: PTH100
    th = th or QAThresholds()
    items = find_inputs(qa_dir)
    if not items:
        raise FileNotFoundError(f"{qa_dir}: no rendered clips (manifest.json or NNN_x.mp4+.json)")
    out_dir = qa_dir.with_name(qa_dir.name + "_qa")
    check_out(out_dir, ("qa.json",))  # before any long work
    prompts = project_prompts(_project_of(qa_dir))
    logger.debug("360 qa: the %s prompts", prompts.name)
    ensure_horizon_tracks(items, _project_of(qa_dir))
    # a failed run leaves no empty folder behind
    with folders.output_dir(out_dir), use_prompts(prompts):
        _clear_sheets(out_dir)
        t0 = time.perf_counter()
        models = VisualModels()
        clips, skipped = [], []
        try:
            for item in items:
                c0 = time.perf_counter()
                try:
                    res = qa_clip(item, models, fps, size, th)
                except (FFmpegError, OSError, KeyError, ValueError) as err:
                    logger.warning("%s: skipped (%s)", item["file"], err)
                    skipped.append({"file": item["file"], "error": str(err)[:300]})
                    continue
                if res is None:
                    skipped.append({"file": item["file"], "error": "no frames decoded"})
                    continue
                clips.append(res)
                logger.debug("%s: %.1fs", item["file"], time.perf_counter() - c0)
        finally:
            models.close()
        report = {
            "version": QA_VERSION,
            "source_dir": str(qa_dir),
            "mode": "rendered",
            "fps": fps,
            "size": list(size),
            "thresholds": asdict(th),
            "clips": clips,
            "skipped": skipped,
            "edit": aggregate_edit(clips),
        }
        report["edit"]["elapsed_s"] = round(time.perf_counter() - t0, 1)
        # <dir>_qa is Cutpoint's folder: always recorded
        raw = cache.json_bytes(report, indent=1)
        written.save_recorded(out_dir / "qa.json", raw, always=True, by="360 qa")
    paths = {it["file"]: it["path"] for it in items if it.get("path")}
    sheets = [] if json_only else write_sheets(qa_dir, out_dir, clips, paths)
    report["sheets"] = [str(p) for p in sheets]
    report["out_dir"] = str(out_dir)
    return report


def log_report(report: dict[str, Any]) -> None:
    """Per-clip summary table plus the edit summary."""
    logger.info(
        "%-22s %6s %5s %4s %5s %5s %5s %5s %5s %5s %5s %5s %5s  %s",
        "clip",
        "dur",
        "score",
        "pass",
        "occl",
        "close",
        "edge",
        "low",
        "subj",
        "pan95",
        "shot",
        "hor95",
        "vl",
        "fails",
    )

    def pct(v: float | None) -> str:
        return "-" if v is None else f"{100 * v:.0f}%"

    for c in report["clips"]:
        s, pan, hor, vl = c["share"], c["pan"] or {}, c["horizon"] or {}, c.get("vl")
        logger.info(
            "%-22s %5.1fs %5.1f %4s %5s %5s %5s %5s %5s %5s %5s %5s %5s  %s",
            c["file"][:22],
            c["duration"],
            c["score"],
            "ok" if c["pass"] else "FAIL",
            pct(s["occluded"]),
            pct(s["too_close"]),
            pct(s["edge_cut"]),
            pct(s["low_info"]),
            pct(s["subject_present"]),
            f"{pan['speed_p95']:.0f}" if pan else "-",
            f"{pan['min_shot_s']:.1f}" if pan else "-",
            f"{hor['p95']:.1f}" if hor else "-",
            f"{vl['bad']}/{vl['frames']}" if vl else "-",
            "; ".join(c["fails"]),
        )
    e = report["edit"]
    sh = e.get("share", {})
    logger.info(
        "edit: %d clips, %.1fs, score %.1f, %d/%d pass; occl %s close %s edge %s low %s "
        "subject %s; longest occl/close run %.1fs; pan p95<=%s max %s; min shot %s; "
        "horizon p95<=%s (%.0fs)",
        e["clips"],
        e["duration"],
        e.get("score", 0.0),
        e.get("passed", 0),
        e["clips"],
        pct(sh.get("occluded")),
        pct(sh.get("too_close")),
        pct(sh.get("edge_cut")),
        pct(sh.get("low_info")),
        pct(sh.get("subject_present")),
        e.get("longest_occl_close_run_s", 0.0),
        e.get("pan_p95_max"),
        e.get("pan_max"),
        e.get("min_shot_s"),
        e.get("horizon_p95_max"),
        e.get("elapsed_s", 0.0),
    )
    if e.get("vl_checked"):
        logger.info(
            "vl check: %d bad frame(s) in %d checked clip(s); a clip fails above %d",
            e["vl_bad"],
            e["vl_checked"],
            report["thresholds"]["max_vl_bad"],
        )
    logger.info("wrote %s", Path(report["out_dir"]) / "qa.json")
    for p in report.get("sheets", []):
        logger.info("wrote %s", p)
