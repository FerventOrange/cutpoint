"""Render a director path to a flat MP4 with ffmpeg ``v360`` + ``sendcmd``.

For every update time the virtual camera (display-frame yaw / pitch / FOV from
the path) is composed with the clip's horizon-levelling rotation and written
as ``v360`` commands (``rorder=ryp``, see :mod:`cutpoint.pano.geometry`).
Runtime rotation commands are *incremental* in ffmpeg 9.0.2 (measured: each
``yaw`` / ``pitch`` / ``roll`` command right-multiplies the current rotation
by that one axis, in the order listed; re-sending ``yaw 30`` turns another 30
deg), so each update sends the delta from the tracked current rotation::

    0.0667 v360@cam roll -0.412, v360@cam yaw 0.087, v360@cam pitch 0.233;

Each changed ``v360`` option rebuilds its remap table (~33 ms at 1920x1080 on
this machine), but stabilisation needs the correction on every frame: a
command sent every second frame and held leaves the shake visible on every
other frame (measured: 40-64% of the rendered motion at 15 Hz). So one
command goes out per frame (``cmd_every``, default 1), timed just before that
frame's timestamp, and an angle is only re-sent when it moved by more than
0.05 deg. Measured on a 10 s 5.7K clip: no commands 5.7 s, one command per
frame 15.4 s, three per frame 37 s.

Stabilisation (unlevelled sources): the camera's full rotation
(:attr:`~cutpoint.pano.geometry.Orientation.q`) is undone per frame and
replaced by a display frame whose yaw 0 is the smoothed heading and whose up
is the true vertical (``level_strength`` 1) or follows the camera's own
smoothed tilt (0; ``tilt_follow_s``), blended in between. The tilt followed is
relative to the clip's mean attitude (a fixed mount cancels out) and capped at
``max_follow_deg`` before the blend, so a fall or the camera being handled
(a turn of 100 deg or more) shows at most ``(1 - level_strength) * max_follow_deg``.

Sources (:func:`cutpoint.pano.project.resolve_source`): the raw dual fisheye
(``_00_`` + ``_10_`` stacked, or the 4K side-by-side file) or an SDK equirect
stitched without FlowState, both levelled with our own IMU orientation (the
equirect through the constant
:data:`~cutpoint.pano.geometry.SDK_EQUIRECT_FROM_CAMERA`); or a ``levelled``
equirect (FlowState SDK stitch, Studio export), on which the path angles are
used directly although its yaw 0 does not follow the director's display
frame (see :func:`~cutpoint.pano.project.resolve_source`). Audio is the clip's original track,
taken from the ``.lrv`` (the same AAC stream as ``_00_.insv``) with the
usual baked fade.

Clip export integrates with ``cutpoint clips`` / ``cutpoint extend`` through
:class:`PanoExporter`: numbering, tails, padding, speech-aware boundaries and
the manifest work as for any other source; the manifest entry gets a
``pano`` record (clip, source mode, path file, preview flag).
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import cache as memo
from pathlib import Path
from typing import Any

import numpy as np

from cutpoint import cache, folders, jsonout, state
from cutpoint.dsp import gauss_smooth
from cutpoint.encode import (
    _NO_SOUND_WRITTEN,
    BT709_TAGS,
    CLIP_SHORT_S,
    PEAK_TAG,
    SILENCE,
    ClipSound,
    Grade,
    _audio_chain,
    _clip_tracks,
    _empty_sound_fails,
    _file_audio,
    _file_sound,
    _FileSound,
    _heard,
    _source_audio,
    _warn_unread,
    bt709_filter,
    edge_keyframes,
    track_timescale,
    video_complete,
    warn_if_unread,
)
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import (
    READ_ERROR_RE,
    HwDecoder,
    MediaInfo,
    VideoEncoder,
    encode_with_fallback,
    gpu_chain,
    gpu_pass_for,
    placed_window,
    probe,
    run,
    video_end,
)
from cutpoint.insta360 import imu_source
from cutpoint.pano import director as D
from cutpoint.pano import geometry as G
from cutpoint.pano.project import (
    MAX_FOLLOW_DEG,
    RenderSource,
    clip_for,
    equirect_yaw_offset,
    imu_offset_s,
    level_settings,
    load,
    resolve_source,
    source_flowstate,
)
from cutpoint.pano.project import cmd_every as pano_cmd_every
from cutpoint.pano.x3 import X3Clip
from cutpoint.projectfiles import PANO

logger = logging.getLogger(__name__)

PATHS_DIR = "pano_paths"
ANGLE_EPS = 0.05
FOV_EPS = 0.2
CMD_LEAD_S = 0.005  # commands go out this long before the frame they are meant for
# First line of a ``.cmd`` file, a sendcmd comment: ``input=``, the initial ``rorder``,
# ``yaw``, ``pitch`` and ``roll``, the seek ``start`` and the source ``fps`` (for ``360 qa``)
CMD_HEADER = "# cutpoint-v360"
PROGRESS_POLL_S = 0.1  # ``render_segment(progress=)``: ffmpeg's progress file is read this often
PROGRESS_MIN_S = 0.1  # ... and the callback called at most once per this many seconds
SOUND_DIGITS = 6  # the start is frame-exact to the microsecond (flat clips: 3)
UPRIGHT = "upright"  # path ``level``: no IMU, level for the nominal mount (sky lens up)


@dataclass(frozen=True)
class Format360:
    """Output geometry. ``fps`` is a whole number or a Fraction (30000/1001)."""

    width: int = 1920
    height: int = 1080
    fps: int | Fraction = 30

    @property
    def rate(self) -> int | str:
        """``fps`` as ffmpeg and the cache keys take it: the int when whole, else ``"n/d"``
        (a Fraction is not JSON, and ``int()`` or a float would change 29.97)."""
        rate = Fraction(self.fps)
        return rate.numerator if rate.denominator == 1 else f"{rate.numerator}/{rate.denominator}"


DEFAULT_FORMAT = Format360()


def _slerp(a: np.ndarray, b: np.ndarray, f: float) -> np.ndarray:
    """Spherical interpolation from unit vectors ``a`` to ``b`` (rows) by ``f``."""
    om = np.arccos(np.clip((a * b).sum(-1), -1.0, 1.0))[:, None]
    so = np.sin(om)
    safe = np.where(so > 1e-6, so, 1.0)
    out = np.where(so > 1e-6, (np.sin((1 - f) * om) * a + np.sin(f * om) * b) / safe, a)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def stabilised_r_vw(
    orient: G.Orientation,
    idx: np.ndarray,
    level_strength: float,
    tilt_follow_s: float,
    max_follow_deg: float = MAX_FOLLOW_DEG,
) -> np.ndarray:
    """``R_VW`` (display -> camera) ``(K, 3, 3)`` for the increasing frame indices ``idx``.

    The display frame (display -> world) has its yaw 0 at the heading of the
    clip's forward axis (``orient.fwd``) low-passed over ``heading_smooth_s``
    (as the director's frame) and its up
    ``level_strength`` of the way from the camera's own up axis (its mean over
    ``idx``, or its up at the middle of ``idx`` when that mean is near zero, as the
    world sees it, low-passed over ``tilt_follow_s``, and pulled back along its great
    circle to at most ``max_follow_deg`` from vertical) to the true vertical. ``R_VW`` is
    the camera rotation transposed times that frame.
    """
    fps = float(orient.meta["fps"])
    sigma = float(orient.meta.get("heading_smooth_s", 1.5)) * fps
    pad = int(3 * max(sigma, tilt_follow_s * fps))  # both low-passes see their whole kernel
    lo = max(0, int(idx[0]) - pad - 1)
    assert orient.q is not None  # fused tracks have it
    hi = min(len(orient.q), int(idx[-1]) + pad + 2)
    rel = np.clip(idx - lo, 0, hi - lo - 1)
    rw = orient.cam_to_world(np.arange(lo, hi))  # camera -> world
    fw = rw @ orient.fwd
    heading = np.unwrap(np.arctan2(fw[:, 0], fw[:, 2]))
    hs = gauss_smooth(heading, sigma, min_sigma=0.5)[rel]
    up_w = np.array([0.0, -1.0, 0.0])
    ups = np.einsum("kji,j->ki", rw[rel], up_w)  # up in camera axes per frame
    nominal = ups.mean(0)
    if np.linalg.norm(nominal) < 1e-3:  # a flip over the span cancels it: the middle frame's
        nominal = ups[len(ups) // 2]
    nominal /= np.linalg.norm(nominal)
    own = gauss_smooth(rw @ nominal, tilt_follow_s * fps, min_sigma=0.5)[rel]
    own /= np.linalg.norm(own, axis=1, keepdims=True)
    f = np.stack([np.sin(hs), np.zeros_like(hs), np.cos(hs)], 1)
    c = own @ up_w
    cap = math.radians(max(float(max_follow_deg), 0.0))
    side = own - c[:, None] * up_w  # direction of the lean, on the great circle to vertical
    n = np.linalg.norm(side, axis=1, keepdims=True)
    side = np.where(n > 1e-6, side / np.maximum(n, 1e-12), f)  # upside down: lean forward
    capped = math.cos(cap) * up_w + math.sin(cap) * side
    own = np.where((np.arccos(np.clip(c, -1.0, 1.0)) > cap)[:, None], capped, own)
    u = _slerp(own, np.tile(up_w, (len(rel), 1)), level_strength)
    y = -u
    f -= (f * y).sum(1, keepdims=True) * y
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    disp = np.stack([np.cross(y, f), y, f], 2)  # columns: display axes in world
    return np.einsum("kji,kjl->kil", rw[rel], disp)


def model_frames(times: Any, fps: float) -> np.ndarray:
    """Source frame shown at each source time: ``ceil(t * fps)`` (after a seek the first
    frame is the one at or after the seek time, :func:`command_lines`)."""
    return np.ceil(np.asarray(times, float) * fps - 1e-6).astype(int)


def model_rotations(
    path: dict[str, Any],
    orient: G.Orientation | None,
    idx: np.ndarray,
    fps: float,
    *,
    yaw_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """The renderer's rotation model at the increasing source frames ``idx``.

    Returns ``(R, h_fov)``: ``R`` ``(K, 3, 3)`` maps output rays to camera rays,
    ``R_VW @ view`` (:func:`stabilised_r_vw` with :func:`level_settings`) with ``orient``,
    else the plain ``view`` (a ``levelled`` source, whose path yaw gets ``yaw_offset``,
    :func:`equirect_yaw_offset`); the path is evaluated at the frame times ``idx / fps``.
    An SDK equirect input still needs :data:`~cutpoint.pano.geometry.SDK_EQUIRECT_FROM_CAMERA`
    on top. :func:`command_lines` and the QA's model (:func:`cutpoint.pano.qa.horizon_roll`,
    :func:`cutpoint.pano.qa.render_rotations`) share it.
    """
    yaw, pitch, fov = D.evaluate(path, idx / fps)
    r_vw = None if orient is None else stabilised_r_vw(orient, idx, *level_settings())
    rot = np.empty((len(idx), 3, 3))
    for i in range(len(idx)):
        view = G.view_matrix(float(yaw[i]) + yaw_offset, float(pitch[i]))
        rot[i] = view if r_vw is None else r_vw[i] @ view
    return rot, fov


def clip_orientation(clip: X3Clip) -> G.Orientation:
    """The IMU orientation track :func:`render_segment` levels ``clip`` with (cached; with
    ``pano.imu_offset_s``).

    Raises:
        OSError: If the source is not reachable.
        Exception: Any IMU read error when the track is not cached yet (no ``_00_.insv``,
            no IMU samples, an unreadable trailer).
    """
    src = Path(clip.source)
    return G.orientation(
        src,
        imu_source(src),
        clip.fps,
        max(clip.frames, 1),
        q_offset_s=imu_offset_s(),
    )


def upright_orientation(fps: float, n_frames: int) -> G.Orientation:
    """A still camera in the nominal mount (sky lens up, ``up`` = camera ``-z``) for
    ``n_frames`` frames: the horizon of a clip without IMU data (path ``level``
    :data:`UPRIGHT`). Fused by :func:`~cutpoint.pano.geometry.fuse` from a synthetic
    resting IMU, so its axes and quaternion follow the same conventions as a real track."""
    t = np.arange(0.0, 1.0, 1e-3)
    acc = np.tile(G.M_IMU_TO_V @ np.array([0.0, 0.0, -G.G]), (len(t), 1))  # gravity: rest
    one = G.fuse(t, acc, np.zeros((len(t), 3)), fps, 1)
    n = max(int(n_frames), 1)
    assert one.q is not None  # fuse sets it
    return G.Orientation(
        t=np.arange(n) / fps,
        up=np.tile(one.up[0], (n, 1)),
        heading=np.zeros(n),
        heading_smooth=np.zeros(n),
        meta=one.meta | {"level": UPRIGHT},
        q=np.tile(one.q[0], (n, 1)),
    )


class _Progress:
    """Forwards the ``-progress`` output of :func:`render_segment`'s ffmpeg runs to a callback.

    Each ffmpeg run writes its own temp file (:meth:`attempt`), read by a helper thread every
    :data:`PROGRESS_POLL_S`. Values are ``out_time / dur``, capped below 1.0, sent only when
    they rise (a GPU failure redone on the CPU starts over: the fraction holds until it passes
    the earlier one) and at most once per :data:`PROGRESS_MIN_S`; :meth:`done` sends the one
    1.0. Calls never overlap (a lock). The first exception of the callback is logged at DEBUG
    and the callback is dropped.
    """

    def __init__(self, fn: Callable[[float], object], total: float, name: str) -> None:
        self.fn: Callable[[float], object] | None = fn
        self.total = total
        self.name = name
        self.last = 0.0
        self.sent = -math.inf
        self.lock = threading.Lock()

    def emit(self, frac: float, final: bool = False) -> None:
        with self.lock:
            if self.fn is None:
                return
            if not final:
                frac = min(max(frac, 0.0), 0.999)
                now = time.monotonic()
                if frac <= self.last or now - self.sent < PROGRESS_MIN_S:
                    return
                self.sent = now
            self.last = frac
            try:
                self.fn(frac)
            except Exception:  # a progress callback never breaks the render
                logger.debug(
                    "%s: progress callback failed; not called again", self.name, exc_info=True
                )
                self.fn = None

    def done(self) -> None:
        self.emit(1.0, final=True)

    def _tail(self, file: Path, stop: threading.Event) -> None:
        buf = ""
        try:
            with file.open(encoding="utf-8", errors="replace") as fh:
                while True:
                    stopped = stop.wait(PROGRESS_POLL_S)
                    buf += fh.read()
                    *lines, buf = buf.split("\n")
                    for line in lines:
                        if not line.startswith("out_time_us=") or self.total <= 0:
                            continue
                        with contextlib.suppress(ValueError):  # "N/A" before the first frame
                            self.emit(int(line.split("=", 1)[1]) / 1e6 / self.total)
                    if stopped:
                        return
        except OSError as err:
            logger.debug("%s: progress not read (%s)", self.name, err)

    @contextlib.contextmanager
    def attempt(self) -> Any:
        """A fresh progress file for one ffmpeg run (yielded), read while the run lasts;
        the reader is joined and the file removed on exit."""
        fd, name = tempfile.mkstemp(prefix="cutpoint-progress-", suffix=".txt")
        os.close(fd)
        file = Path(name)
        stop = threading.Event()
        reader = threading.Thread(
            target=self._tail, args=(file, stop), name="pano-render-progress", daemon=True
        )
        reader.start()
        try:
            yield file
        finally:
            stop.set()
            reader.join()
            try:  # never fails the render (or hides a Ctrl+C): a scanner may hold it on Windows
                file.unlink(missing_ok=True)
            except OSError as err:
                logger.debug("%s: progress file %s not removed (%s)", self.name, file, err)


def command_lines(
    clip: X3Clip,
    path: dict[str, Any],
    src: RenderSource,
    start: float,
    dur: float,
    fmt: Format360,
    cmd_every: int,
    orient: G.Orientation | None,
) -> tuple[list[str], dict[str, float]]:
    """``sendcmd`` lines (relative times) and the initial ``v360`` option values.

    The ``v360`` rotation maps output rays to input rays: ``view`` for a
    ``levelled`` source, ``R_VW @ view`` for the dual fisheye and
    ``SDK_EQUIRECT_FROM_CAMERA @ R_VW @ view`` for an unlevelled equirect,
    with ``R_VW`` from :func:`stabilised_r_vw` at the displayed frame
    (:func:`model_rotations`). After
    the seek the first frame is source frame ``ceil(start * fps)``, so each
    command is timed :data:`CMD_LEAD_S` before its frame's timestamp.
    """
    fps = clip.fps or 30000 / 1001
    j0 = math.ceil(start * fps - 1e-6)
    n = math.ceil(dur * fps) + 1  # one spare: the output can end on a frame past start + dur
    idx = j0 + np.arange(0, n, max(1, cmd_every))
    rel = np.maximum(idx / fps - start - CMD_LEAD_S, 0.0)
    yaw_off = equirect_yaw_offset()
    imu = None if src.levelled else orient
    rots, fov = model_rotations(path, imu, idx, fps, yaw_offset=yaw_off if src.levelled else 0.0)
    lines: list[str] = []
    init: dict[str, float] = {}
    cur = np.eye(3)  # rotation v360 currently applies (tracked exactly as sent)
    last_fov = (0.0, 0.0)
    for i, t in enumerate(rel):
        r = rots[i]
        if imu is not None and src.projection == "equirect":  # SDK stitch without FlowState
            r = G.SDK_EQUIRECT_FROM_CAMERA @ r
        h = float(fov[i])
        v = G.flat_fov(h, fmt.width, fmt.height)
        if i == 0:
            y_, p_, r_ = (round(x, 3) for x in G.decompose_ryp(r))
            init = {"yaw": y_, "pitch": p_, "roll": r_, "h_fov": h, "v_fov": v}
            cur = G.rot_r(r_) @ G.rot_y(y_) @ G.rot_p(p_)
            last_fov = (h, v)
            continue
        # Runtime yaw/pitch/roll commands are *incremental*: each one right-multiplies
        # the current rotation by that single-axis rotation, in the order listed
        # (measured on ffmpeg 9.0.2). So send the delta cur^T @ target as
        # roll, yaw, pitch (the ryp decomposition), and track what was sent.
        d_y, d_p, d_r = G.decompose_ryp(cur.T @ r)
        parts = []
        for name, val, axis in (
            ("roll", d_r, G.rot_r),
            ("yaw", d_y, G.rot_y),
            ("pitch", d_p, G.rot_p),
        ):
            val = round(val, 3)
            if abs(val) > ANGLE_EPS:
                parts.append(f"v360@cam {name} {val:.3f}")
                cur = cur @ axis(val)
        if abs(h - last_fov[0]) > FOV_EPS:
            parts += [f"v360@cam h_fov {h:.3f}", f"v360@cam v_fov {v:.3f}"]
            last_fov = (h, v)
        if parts:
            lines.append(f"{t:.4f} " + ", ".join(parts) + ";")
    return lines, init


def _read_info(clip: X3Clip) -> tuple[Path, MediaInfo]:
    """The file the sound of ``clip`` is read from (``source_remap`` applied) and its probe."""
    from cutpoint.config import remap_source  # noqa: PLC0415

    read = remap_source(clip.source)
    return read, probe(read)


def sound_window(clip: X3Clip, start: float, end: float) -> tuple[Path, MediaInfo, float, float]:
    """``(read, info, start, end)``: the sound the render of ``[start, end]`` of ``clip`` reads.

    These are the values the render gives :func:`~cutpoint.encode._file_sound` (and, with
    :data:`SOUND_DIGITS`, the rest of the sound): ``read`` is the recording after
    ``source_remap``, ``info`` its probe, ``start`` the given start moved up to a whole frame
    of ``clip`` (the audio seek matches the first picture), ``end`` as given. Pass the planned
    start and end, as :func:`render_segment` gets them, and no format: the clip's frame rate
    alone decides. It probes ``read``. A render that later SHORTENS the clip (a short picture)
    reads less than this window; a caller that measured this window does not measure it again.
    """
    fps = clip.fps or 30000 / 1001
    start = math.ceil(start * fps - 1e-6) / fps
    read, info = _read_info(clip)
    return read, info, start, end


def render_segment(
    clip: X3Clip,
    path: dict[str, Any],
    start: float,
    end: float,
    out: Path,
    *,
    fmt: Format360 = DEFAULT_FORMAT,
    src: RenderSource | None = None,
    audio_fade: float = 0.25,
    cmd_every: int | None = None,
    work_dir: Path | None = None,
    grade: Grade | None = None,
    progress: Callable[[float], object] | None = None,
    peaks: str = "",
) -> dict[str, Any]:
    """Render ``[start, end]`` of ``clip`` along ``path`` into ``out``; ``grade`` grades it
    after the BT.709 conversion, and ``peaks`` (:meth:`~cutpoint.encode.PeakPlan.filter`)
    compresses and levels the audio before the fade, as in a flat export. The audio is the mix
    a flat export of the span has (#1931). A source without audio, or without any in the span
    (#1955), gets silence. As in a flat export, the sound comes from the recording's sound files
    when they can be used (:func:`~cutpoint.encode._file_sound`): one run, silent where they have
    no sound in the span; files removed before ffmpeg read them (by the cache limit) make it read
    the recording's sound instead, with one INFO line.

    Unlevelled sources are levelled with :func:`clip_orientation`, or with
    :func:`upright_orientation` when the path's ``level`` is :data:`UPRIGHT` (a
    ``level_forward`` preview of a clip without IMU data,
    :func:`cutpoint.pano.candidates.preview_path`).

    ``progress``: called with the rendered fraction (0.0 to 1.0) from ffmpeg's ``-progress``
    output: rising values below 1.0 at most about 10 times per second (from a helper
    thread; calls never overlap, so keep it quick), then exactly one 1.0 from the calling
    thread once ``out`` is complete (a failed render sends no 1.0). Never called after this
    function returns or raises. If it raises, that is logged once at DEBUG and it is not called
    again; the render goes on. None: no progress file, the ffmpeg command is unchanged.

    Returns:
        A record: ``mode``, ``inputs``, ``levelled`` (the path angles used on the input as
        is, :class:`~cutpoint.pano.project.RenderSource`), ``flowstate``
        (:func:`~cutpoint.pano.project.source_flowstate`), ``preview``, ``seconds``,
        ``commands``, ``read_error`` (or None), ``sound`` (:attr:`~cutpoint.encode.ClipSound.mark`:
        ``"unreadable"`` when it warned ``sound_unreadable``, else None; the sound is always
        ``clip.source``'s, also for a stitched input).

    Raises:
        FFmpegError: If ffmpeg fails with and without GPU decoding, or if ffmpeg 7 or later
            wrote the clip without its sound although sound may be there (#2057).
    """
    src = src or resolve_source(clip)
    cmd_every = int(cmd_every or pano_cmd_every())
    fps = clip.fps or 30000 / 1001
    read, info, start, end = sound_window(clip, start, end)
    dur = end - start
    orient = _render_orientation(clip, path, src, end, fps)
    lines, init = command_lines(clip, path, src, start, dur, fmt, cmd_every, orient)
    work = work_dir or out.parent
    work.mkdir(parents=True, exist_ok=True)
    rot = f"rorder=ryp:yaw={init['yaw']:.3f}:pitch={init['pitch']:.3f}:roll={init['roll']:.3f}"
    cmd_file = _write_commands(work / (out.stem + ".cmd"), lines, src, rot, start, fps)
    runs = _ffmpeg_runs(
        clip, src, start, end, fmt, init, rot, cmd_file, audio_fade, grade, work, peaks, out.name,
        (read, info),
    )  # fmt: skip
    runs.prog = _Progress(progress, dur, out.name) if progress is not None else None
    t0 = time.perf_counter()
    # A failed auto GPU encode is redone with libx264; out only appears once complete.
    with folders.atomic_output(out) as part:
        text, got = _render_checked(runs, part, out.name, start, end)
    el = time.perf_counter() - t0
    read_err = _read_error(text, got, start, end, out.name, [clip.source, *src.inputs])
    if runs.sound.silent and runs.sound.from_files:
        if runs.sound.unread:  # the sound files have none in its range, and a track did not decode
            _warn_unread(out.name, Path(clip.source))
    elif runs.sound.silent:
        read, info, *_ = runs.span
        last = read_err["end"] if read_err else end
        tracks = _clip_tracks(read, info, start, last)
        runs.sound.unread = warn_if_unread(out.name, Path(clip.source), info, start, last, tracks)
    if runs.prog is not None:
        runs.prog.done()
    return {
        "mode": src.mode,
        "inputs": list(src.inputs),
        "levelled": src.levelled,
        "flowstate": source_flowstate(src.mode, src.inputs),
        "preview": src.preview,
        "note": src.note,
        "seconds": round(el, 1),
        "realtime": round(dur / max(el, 1e-6), 2),
        "commands": len(lines),
        "cmd_every": cmd_every,
        "cmd_file": cmd_file.name if cmd_file is not None else None,
        "read_error": read_err,
        "sound": runs.sound.mark,
    }


def _render_checked(
    runs: _Runs, part: Path, name: str, start: float, end: float
) -> tuple[str, float]:
    """Render into ``part``: ffmpeg's messages and the length (s) :func:`_read_error` judges.
    With silence as audio, or the sound files' (which go on where the recording's read stopped),
    that is the video's (#1952), and a short render is made again with the audio as long as its
    video. With the recording's sound it is the clip's, unless the video stops before it where
    the inputs go on (a lens file cut off, #1960): then as with silence. A render from the
    sound files without audio fails: they always deliver."""
    from cutpoint.config import remap_source  # noqa: PLC0415

    def render() -> str:
        return encode_with_fallback(lambda enc: runs.encode(enc, part), name)

    text = render()
    made = probe(part)

    def sources() -> list[MediaInfo]:
        # the input whose picture goes on longest: a lens file that ends before the other one
        # (written shorter) is cut off there too (#1960)
        return [max((probe(remap_source(f)) for f in runs.src.inputs), key=video_end)]

    if runs.files is None and not runs.sound.silent and made.audio_streams:
        # the recording's sound goes on where a lens file cut off stops the picture (#1960)
        if made.duration < end - start - CLIP_SHORT_S or video_complete(
            sources(), start, end, made.vstart + made.vduration
        ):
            return text, made.duration
    elif _sound_missing(runs, made, name):
        text += render()
        made = probe(part)
    got = made.vstart + made.vduration
    if video_complete(sources(), start, end, got):
        return text, end - start
    runs.shorten(got)
    render()
    # the shorter range may have no sound (the recording's starts after it): made again silent
    # as the first render is, also where ffmpeg leaves the empty stream out (6.1, and 9.0.2 with
    # the sound in a graph of its own) instead of failing
    if _sound_missing(runs, probe(part), name):
        render()
    return text, got


def _sound_missing(runs: _Runs, made: MediaInfo, name: str) -> bool:
    """Whether the render ``made`` of :func:`_render_checked` lacks its sound and is to be made
    again silent (``runs.sound`` now says so). Raises FFmpegError when that lack is a failure:
    from the sound files (they always deliver), or on ffmpeg 7+ where the span may have sound."""
    if runs.sound.silent or made.audio_streams:
        return False
    # the sound files always deliver: not a clip without sound (#2057 is of the source).
    # 6.1 leaves an empty audio stream out; 7+ fails then, but may write none instead with the
    # sound in a graph of its own (#2057): then as when it fails (ClipSound.run)
    if runs.files is not None or (_empty_sound_fails() and runs.heard()):
        raise FFmpegError(f"ffmpeg wrote {name} without sound: {_NO_SOUND_WRITTEN}")
    runs.sound.silent = True
    return True


def _render_orientation(
    clip: X3Clip, path: dict[str, Any], src: RenderSource, end: float, fps: float
) -> G.Orientation | None:
    """The orientation :func:`render_segment` levels an unlevelled ``src`` with (None for a
    levelled one)."""
    if src.levelled:
        return None
    if path.get("level") == UPRIGHT:
        return upright_orientation(fps, max(clip.frames, math.ceil(end * fps) + 2))
    return clip_orientation(clip)


def _write_commands(
    file: Path, lines: list[str], src: RenderSource, rot: str, start: float, fps: float
) -> Path | None:
    """Write the ``sendcmd`` file of :func:`render_segment` (``file``), or remove an earlier
    one and return None for a still path."""
    # A still path has no commands: ffmpeg rejects an empty sendcmd file, and the
    # initial v360 options already hold the static view.
    if not lines:  # an earlier render's commands would mislead `360 qa`
        file.unlink(missing_ok=True)
        return None
    # A sendcmd comment first: the initial rotation and the timing the incremental
    # commands start from, so `360 qa` can replay what ffmpeg was told (CMD_HEADER).
    head = f"{CMD_HEADER} input={src.projection} {rot.replace(':', ' ')} "
    head += f"start={start:.6f} fps={fps:.6f}"
    file.write_text("\n".join([head, *lines]) + "\n", encoding="utf-8")
    return file


@state.register_cache
@memo
def hstack_cuts_last_frame() -> bool:
    """True if this ffmpeg's ``hstack`` ends its stream where the last frame starts (seen up to
    7.1, not in 9.0.2), so that the ``fps`` after it drops that frame (#1899)."""
    # Two frames at 10 fps are four at 20 fps when the last one keeps its length.
    graph = "color=s=16x16:r=10:d=0.2,split[a][b];[a][b]hstack,fps=20"
    args = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", graph, "-f", "framemd5", "-"]
    try:
        frames = len(re.findall(r"(?m)^0,", run(args, timeout=30)))
    except FFmpegError:
        return False
    return 0 < frames < 4


def _ffmpeg_runs(
    clip: X3Clip,
    src: RenderSource,
    start: float,
    end: float,
    fmt: Format360,
    init: dict[str, float],
    rot: str,
    cmd_file: Path | None,
    audio_fade: float,
    grade: Grade | None,
    work: Path,
    peaks: str = "",
    name: str = "",
    read_info: tuple[Path, MediaInfo] | None = None,
) -> _Runs:
    """The filter graph pieces and the decoder of :func:`render_segment`'s ffmpeg runs, of the
    clip ``name`` (for logs); its sound from the sound files when they can be used, as in a flat
    export (:func:`~cutpoint.encode._export`). ``read_info``: the ``read`` and ``info`` of
    :func:`sound_window` (None: probed here); ``start`` and ``end`` are its too."""
    from cutpoint.config import remap_source  # noqa: PLC0415

    dur = end - start
    sendcmd = f"sendcmd=f={cmd_file.name}," if cmd_file is not None else ""
    if src.projection == "dfisheye":
        v360_in = f"input=dfisheye:ih_fov={G.DFISHEYE_FOV:g}:iv_fov={G.DFISHEYE_FOV:g}"
    else:
        v360_in = "input=equirect"
    read, info = read_info or _read_info(clip)
    # HDR / BT.2020 footage is converted to SDR Rec.709 before the 8-bit format (#289), BT.601
    # to BT.709 and untagged HD tagged bt709 (#290), as in a flat export. Insta360 X3 files are
    # tagged BT.709 (full range), so for them nothing changes.
    same = Path(src.inputs[0]) == Path(clip.source)
    vinfo = info if same else probe(remap_source(src.inputs[0]))
    color = bt709_filter(vinfo)
    # Full range in (the X3 originals, tagged so), unless the input says it is limited: an
    # SDK stitch or Studio export may be, and would lose its contrast as full range.
    in_range = "" if vinfo.color_range in ("tv", "mpeg") else "in_range=pc:"
    chain = ",".join(f for f in (color, grade.filter() if grade else "") if f)
    v360 = (
        f"v360@cam={v360_in}:output=flat:{rot}:h_fov={init['h_fov']:.3f}:"
        f"v_fov={init['v_fov']:.3f}:w={fmt.width}:h={fmt.height}:interp=line"
    )
    # fps before scale: after it, ffmpeg 7.1 drops the last frame (#1899)
    body = (
        f"{sendcmd}{v360},setpts=PTS-STARTPTS,fps={fmt.rate}:round=down,"
        f"scale={in_range}out_range=tv,setsar=1,{chain + ',' if chain else ''}format=yuv420p"
    )
    # One GPU decoder for every input, or the CPU: the probed one fits the GPU found here, and
    # only 8-bit H.264 without a display rotation (see gpu_pass_for) is decoded on a VAAPI GPU.
    decs = {gpu_pass_for(remap_source(inp)) for inp in src.inputs}
    # the sound is always the recording's (clip.source), whatever input supplies the picture
    files = _file_sound(read, info, start, end, name, digits=SOUND_DIGITS)
    sound = ClipSound(info.audio_streams == 0)
    if files is not None:
        _decide_sound(sound, files, info)
    # Where hstack cuts the last frame, a held copy of it takes the cut (#1899), as where the
    # two lens files end apart: there 9.0.2 cuts the last frame of the one that ends first
    # (#1960). Elsewhere the copy would show when the span runs past the end of the picture;
    # inside the picture it changes no frame (the output's -t ends it first).
    lenses = src.projection == "dfisheye" and len(src.inputs) == 2
    hold = lenses and (hstack_cuts_last_frame() or _ends_differ(src.inputs))
    return _Runs(
        src=src,
        seek=["-ss", f"{start:.6f}", "-t", f"{dur:.3f}"],
        body=body,
        span=(read, info, start, end, audio_fade, peaks),
        silent_fmt=_audio_chain(dur, audio_fade, None, peaks),
        sound=sound,
        peaked=bool(peaks),
        bt709=bool(color),
        dur=dur,
        work=work,
        hw=decs.pop() if len(decs) == 1 else None,
        name=name,
        files=files,
        hold=hold,
        timescale=track_timescale(fmt.fps),
    )


def _ends_differ(inputs: tuple[str, ...]) -> bool:
    """Whether the pictures of two lens files end half a frame or more apart, as the files tell
    it (:func:`~cutpoint.ffmpeg_utils.video_end`: a file cut off keeps the length it was to have)."""
    from cutpoint.config import remap_source  # noqa: PLC0415

    a, b = (probe(remap_source(f)) for f in inputs)  # memoised: the check of the render reuses it
    return abs(video_end(a) - video_end(b)) >= 0.5 / float(max(a.fps, b.fps) or 30)


def _decide_sound(sound: ClipSound, files: _FileSound | None, info: MediaInfo) -> None:
    """Set ``sound`` for the clip's sound from ``files`` (:func:`~cutpoint.encode._file_sound`),
    as :func:`~cutpoint.encode._export` does; None: read from the recording (``info``)."""
    sound.silent, sound.unread = info.audio_streams == 0, False
    sound.from_files = files is not None
    if files is not None:
        sound.silent = not files.spans
        sound.unread = sound.silent and files.undecodable


@dataclass
class _Runs:
    """The ffmpeg runs of one :func:`render_segment`: the command line per encoder and
    decoder, and the decoder fallback. ``hw`` is the GPU decoder still tried (None after it
    failed once: every later run decodes on the CPU); ``span`` is the clip's sound (the first
    arguments of :func:`~cutpoint.encode._source_audio`), ``silent_fmt`` the audio filters of
    silence, ``sound`` says which is used; ``name`` names the output in the fallback's WARNING;
    ``prog`` gets each run's progress. ``files``: the sound from the sound files
    (:func:`~cutpoint.encode._file_sound`) instead of ``span``'s read; None after they were
    removed meanwhile. ``hold``: the joined lens files' last frame is held (:func:`_ffmpeg_runs`),
    the same for every run."""

    src: RenderSource
    seek: list[str]
    body: str
    span: tuple[Path, MediaInfo, float, float, float, str]
    silent_fmt: str
    sound: ClipSound
    peaked: bool
    bt709: bool
    dur: float
    work: Path
    hw: HwDecoder | None
    name: str = ""
    prog: _Progress | None = None
    files: _FileSound | None = None
    hold: bool = False
    timescale: int = 90000

    def stack_for(self, dec: HwDecoder | None) -> str:
        """The inputs joined for v360; VAAPI frames are downloaded first (CUDA and CPU ones
        are not). The join ends where either lens file's picture ends: by default hstack would
        repeat the last frame of a lens file cut off before the other, so that the clip kept its
        length with half of it standing still (#1960); short, it is made again and reported as
        a cut-off picture (:func:`_render_checked`). With ``hold`` a held copy of the last frame
        takes the cut of hstack (:func:`_ffmpeg_runs`)."""
        dl = gpu_chain(dec, None)
        if not (self.src.projection == "dfisheye" and len(self.src.inputs) == 2):
            return f"[0:V]{dl}," if dl else "[0:V]"
        hold = "tpad=stop=1:stop_mode=clone," if self.hold else ""
        stack = f"hstack=inputs=2:shortest=1,{hold}"
        if not dl:
            return f"[0:V][1:V]{stack}"
        return f"[0:V]{dl}[d0];[1:V]{dl}[d1];[d0][d1]{stack}"

    def args_for(
        self, enc: VideoEncoder, dec: HwDecoder | None, dst: Path, prog: Path | None = None
    ) -> list[str]:
        from cutpoint.config import remap_source  # noqa: PLC0415

        args = ["ffmpeg", "-y", "-v", "error"]
        if prog is not None:
            args += ["-progress", str(prog), "-nostats"]
        n = len(self.src.inputs)
        sound, af = [], ""
        if self.files is not None:
            # WAV inputs after the pictures, without the decoder's options; no -copyts: each
            # file's read starts on its first sample, whatever the pictures' seek
            if self.files.spans:
                fade, peaks = self.span[4], self.span[5]
                sound, af = _file_audio(self.files.spans, self.dur, fade, peaks, input_idx=n)
        elif self.span[1].audio_streams:
            sound, af = _source_audio(*self.span, input_idx=n, digits=SOUND_DIGITS, video=False)
        placed = "-copyts" in sound
        if self.sound.silent:
            af = f"[{n}:a]{self.silent_fmt}[a]"
            sound = ["-f", "lavfi", "-t", f"{self.dur:.3f}", "-i", SILENCE]
        # Read moved footage through source_remap; the record keeps the original inputs.
        paths = [remap_source(inp) for inp in self.src.inputs]
        seeks, stack = [self.seek] * n, self.stack_for(dec)
        if placed:
            # The sound is placed by its file's timestamps (#1968), so each picture is too: the
            # option holds for every input. ffmpeg 9.0.2 may never end with a lavfi input
            # beside it.
            windows = [
                placed_window(probe(p), self.span[2], self.dur, digits=SOUND_DIGITS) for p in paths
            ]
            seeks = [w.seek for w in windows]
            dl = gpu_chain(dec, None)
            stack = self.stack_for(None)
            for i, w in enumerate(windows):
                stack = stack.replace(f"[{i}:V]", f"[p{i}]")
                stack = f"[{i}:V]{dl + ',' if dl else ''}{w.video}null[p{i}];{stack}"
            if self.sound.silent:
                sound, af = [], f"{SILENCE}:d={self.dur:.3f},{self.silent_fmt}[a]"
        # ffmpeg 9.0.2 may never end when the picture and the sound share a graph (#1968, #2057)
        graphs = ["-filter_complex", f"{stack}{enc.chain(self.body)}[v]", "-filter_complex", af]
        for p, seek in zip(paths, seeks, strict=True):
            args += (dec.input_args() if dec else []) + seek + ["-i", str(p)]
        args += sound
        return [
            *args,
            *graphs,
            "-map",
            "[v]",
            "-map",
            "[a]",
            *enc.args(19),
            *edge_keyframes(enc, self.dur),
            "-color_range",
            "tv",
            *(BT709_TAGS if self.bt709 else []),
            "-fps_mode",
            "cfr",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-t",
            f"{self.dur:.3f}",
            "-video_track_timescale",
            str(self.timescale),
            *(["-metadata", f"comment={PEAK_TAG}"] if self.peaked else []),
            "-movflags",
            "+faststart",
            str(dst),
        ]

    def shorten(self, dur: float) -> None:
        """Render ``dur`` s from now on (a short picture). The sound files are decided again for
        that range, as a flat export is made again with its safe end: the fade-out at the new
        end, the WAV reads no longer than it needs; gone by now, the recording's sound is read,
        also with its fade-out at the new end."""
        self.dur = dur
        read, info, start, _end, fade, peaks = self.span
        self.span = (read, info, start, start + dur, fade, peaks)
        if self.files is None:  # the recording's sound or silence
            return
        self.files = _file_sound(read, info, start, start + dur, self.name, digits=SOUND_DIGITS)
        _decide_sound(self.sound, self.files, info)

    def heard(self) -> bool:
        """Whether the clip has any sound in the span."""
        # the audio has an input of its own
        return _heard(*self.span, digits=SOUND_DIGITS, video=False)

    def run_one(self, enc: VideoEncoder, dec: HwDecoder | None, dst: Path) -> str:
        if self.files is not None:  # the files say whether there is sound: one run
            try:
                return self._run(enc, dec, dst)
            except FFmpegError:
                if self.files.present():
                    raise
                read, info, *_ = self.span
                logger.info(
                    "%s: the sound files of %s were removed meanwhile; its sound is read from "
                    "the recording",
                    self.name,
                    read.name,
                )
                self.files = None
                _decide_sound(self.sound, None, info)
        # inside the decoder and encoder fallbacks: empty audio is not their failure
        return self.sound.run(lambda _silent: self._run(enc, dec, dst), self.heard)

    def _run(self, enc: VideoEncoder, dec: HwDecoder | None, dst: Path) -> str:
        if self.prog is None:
            return run(self.args_for(enc, dec, dst), cwd=self.work)
        with self.prog.attempt() as pfile:
            return run(self.args_for(enc, dec, dst, pfile), cwd=self.work)

    def encode(self, enc: VideoEncoder, dst: Path) -> str:
        """Render into ``dst`` with ``enc``: GPU decoding first, then CPU decoding."""
        if self.hw is not None:
            try:
                return self.run_one(enc, self.hw, dst)
            except FFmpegError as err:
                logger.warning(
                    "  %s: %s render failed, retrying on the CPU (%s)",
                    self.name,
                    self.hw.kind,
                    str(err).splitlines()[-1][:200],
                )
                self.hw = None  # the CPU-encoder retry decodes on the CPU too
        return self.run_one(enc, None, dst)


def _read_error(
    text: str, got: float, start: float, end: float, name: str, files: list[str | Path]
) -> dict[str, Any] | None:
    """The ``read_error`` record of a render that logged read errors or came out short
    (logged), else None. A render of full length that logged read errors is kept whole
    (``failure_time`` None, a ``read_errors_in_clip`` warning), as in a flat export."""
    found = [m.strip() for m in READ_ERROR_RE.findall(text)]
    dur = end - start
    if got >= dur - CLIP_SHORT_S:
        if not found:
            return None
        messages = list(dict.fromkeys(found))[:5]
        jsonout.log_warn(
            "read_errors_in_clip",
            f"{name} from {Path(files[0]).name} is complete but ffmpeg reported read errors "
            f"inside it: {'; '.join(messages)}",
            files,
            logger=logger,
        )
        return {"failure_time": None, "messages": messages, "retried": False, "end": end}
    logger.warning("READ ERROR rendering %s: got %.2f of %.2f s", name, got, dur)
    return {
        "failure_time": round(start + got, 3),
        "messages": found[:5],
        "end": round(start + got, 3),
    }


def backup_path_file(f: Path) -> Path:
    """Copy a director path file (it may be hand-edited) to the first free backup name
    (``<file>.bak``, then ``<file>.1.bak``, ``<file>.2.bak``, ...) and return it; earlier
    backups are never overwritten."""
    bak = free_backup_name(f, f.name, ".bak")
    with cache.atomic_path(bak, match=False) as tmp:  # the copy keeps the file's mode
        shutil.copy2(f, tmp)
    return bak


def free_backup_name(f: Path, base: str, ext: str) -> Path:
    """The first free backup name for ``f`` in its folder: ``<base><ext>``, then
    ``<base>.1<ext>``, ``<base>.2<ext>``, ...

    Raises:
        OSError: If a name cannot be checked (permission denied, stale mount, name
            too long); a name that cannot be checked is never used.
    """
    bak = f.with_name(base + ext)
    n = 0
    while True:
        try:
            if not bak.exists():
                return bak
        except OSError as err:
            raise OSError(
                err.errno,
                f"Cannot check backup name, not writing a backup ({err.strerror})",
                str(bak),
            ) from err
        n += 1
        bak = f.with_name(f"{base}.{n}{ext}")


def _covers(span: dict[str, Any], start: float, end: float) -> bool:
    """``span`` (``{"start", "end"}``) covers ``[start, end]`` within 0.5 s."""
    return span.get("start", 1e9) <= start + 0.5 and span.get("end", -1e9) >= end - 0.5


# --------------------------------------------------------------------- cutpoint clips / extend
class PanoExporter:
    """Renders the X3 moments of a ``cutpoint clips`` / ``cutpoint extend`` run.

    Args:
        project: Project folder with ``pano.json``.
        out_dir: Clips folder being written (path files go to
            ``<project>/pano_paths/<folder name>/``).
        vertical: 9:16 output.
        source_mode: ``auto`` | ``sdk`` | ``studio`` | ``dfisheye``.
        cmd_every: Frames between ``v360`` updates (default ``pano.cmd_every`` or 1).
    """

    def __init__(
        self,
        project: Path,
        out_dir: Path,
        vertical: bool = False,
        source_mode: str = "auto",
        cmd_every: int | None = None,
    ) -> None:
        self.project = project
        self.clips = load(project)
        self.fmt = Format360(1080, 1920) if vertical else Format360()
        self.vertical = vertical
        self.source_mode = source_mode
        self.cmd_every = cmd_every
        self.paths_dir = project / PATHS_DIR / out_dir.name
        self.overrides = D.config_overrides() or None  # pano.director, as `360 director`
        self._warned = False

    def handles(self, source: str | Path) -> bool:
        """True when ``source`` is a scanned X3 clip of this project."""
        return clip_for(self.clips, source) is not None

    def recorded(self, source: str) -> str:
        """The source identity analysis recorded for ``source``: ``clip.source`` (the proxy
        its transcript, events and subtitles are keyed by) for a scanned X3 clip, even when
        ``source`` names its ``.insv``; any other ``source`` as it is."""
        clip = clip_for(self.clips, source)
        return source if clip is None else clip.source

    def path_for(
        self,
        clip: X3Clip,
        name: str,
        start: float,
        end: float,
        kind: str | None,
        reuse: Path | None = None,
        selected: tuple[float, float] | None = None,
    ) -> tuple[dict[str, Any], Path]:
        """Load ``reuse`` (an earlier, possibly hand-edited path) if it covers the range
        (within 0.5 s: its ``fixed`` span, else its ``planned`` one) and is not older than
        :data:`director.MIN_REUSE_VERSION` (an older one is re-planned with a WARNING), else
        take the path
        ``360 analyze`` planned for exactly this span and these settings
        (:func:`cutpoint.pano.candidates.cached_path`; an INFO line names why it is not
        reused), else run the director
        (with the ``pano.director`` overrides of config.json, like ``cutpoint 360
        director``); the path is saved under ``pano_paths``. A re-planned ``reuse``
        file is overwritten after a copy to the first free backup name (``<file>.bak``,
        then ``<file>.1.bak``, ``<file>.2.bak``, ...); earlier backups are never
        overwritten.

        ``selected``: the moment picked for the clip, before tails, padding and the speech
        pass (source s), saved as the path's ``selected`` ``{"start", "end"}`` (``segment``
        stays the rendered span); without it, a re-planned ``reuse`` keeps its ``selected``.

        On failure ``paths_dir`` (and ``pano_paths``) is removed again if this call
        created it and it is still empty (see :func:`~cutpoint.folders.output_dir`)."""
        with folders.output_dir(self.paths_dir):
            return self._path_for(clip, name, start, end, kind, reuse, selected)

    def _path_for(
        self,
        clip: X3Clip,
        name: str,
        start: float,
        end: float,
        kind: str | None,
        reuse: Path | None,
        selected: tuple[float, float] | None = None,
    ) -> tuple[dict[str, Any], Path]:
        """:meth:`path_for` inside the existing ``paths_dir``."""
        out = self.paths_dir / (Path(name).stem + ".json")
        sel = None
        if selected is not None:
            sel = {"start": round(float(selected[0]), 3), "end": round(float(selected[1]), 3)}
        if reuse is not None and reuse.is_file():
            path = cache.load_json(reuse)
            path = path if isinstance(path, dict) else {}
            sel = sel or path.get("selected")
            version = path.get("version", 1)
            pl = path.get("fixed") or path.get("planned") or {}
            axis = G.cached_forward_axis(Path(clip.source))  # None: no track cached, no check
            if version < D.MIN_REUSE_VERSION:
                logger.warning(
                    "  %s: version %s director path predates the current framing (version %d); "
                    "re-directing",
                    reuse,
                    version,
                    D.PATH_VERSION,
                )
            elif axis is not None and path.get("forward_axis", G.axis_name(G.FORWARD_V)) != axis:
                logger.warning(
                    "  %s: planned for another forward axis (upright clip); re-directing", reuse
                )
            elif _covers(pl, start, end):
                try:  # a hand-edited path: a clear message, not a numpy error mid-export
                    D.validate_path(path)
                except ValueError as err:
                    raise ValueError(
                        f"{reuse}: not a usable camera path ({err}); fix it, or delete it to "
                        "plan the path anew"
                    ) from None
                self._check_reused(path, reuse, kind)
                changed = sel is not None and path.get("selected") != sel
                if changed:
                    path["selected"] = sel
                if changed or reuse.resolve() != out.resolve():
                    cache.save_json(out, path, indent=1)
                return path, out
            else:
                logger.info(
                    "  %s: path %s does not cover %.1f-%.1f; re-directing",
                    name,
                    reuse.name,
                    start,
                    end,
                )
        from cutpoint.pano.candidates import plan_path  # noqa: PLC0415

        path, cached, why = plan_path(
            self.project, clip, start, end, kind, self.overrides, self.vertical
        )
        if sel is not None:
            path["selected"] = sel
        if cached:
            logger.info("  %s: director path planned by 360 analyze", name)
        elif why is not None:
            logger.info("  %s: director path re-planned (%s)", name, why)
        if reuse is not None and reuse.is_file() and reuse.resolve() == out.resolve():
            bak = backup_path_file(out)
            logger.warning("  %s: re-planned; the previous path is kept as %s", name, bak)
        cache.save_json(out, path, indent=1)
        return path, out

    def _check_reused(self, path: dict[str, Any], file: Path, kind: str | None) -> None:
        """Warn when a reused path was planned with other director settings than the
        current ones (it is still used: it may be hand-edited)."""
        want = asdict(D.with_params(D.params_for(kind), self.overrides or {}))
        have = path.get("params") or {}
        diff = sorted(k for k, v in want.items() if have.get(k) != v)
        if diff:
            logger.warning(
                "  %s: planned with other director params (%s); reusing it as is, delete it "
                "to re-direct",
                file,
                ", ".join(diff[:8]) + (", ..." if len(diff) > 8 else ""),
            )

    def _modes(self, mode: str | None) -> list[str]:
        """Source modes :meth:`_source` tries, in order: ``source_mode`` alone, or a
        recorded ``mode`` that differs from it, then ``auto``."""
        if mode is None or mode == self.source_mode:
            return [self.source_mode]
        return [mode, "auto"]

    def _source(self, clip: X3Clip, mode: str | None) -> RenderSource:
        """Render source for ``mode`` (a clip's recorded mode), else ``source_mode``.

        A recorded mode that is no longer available falls back to ``auto``.
        """
        first, *fallback = self._modes(mode)
        if not fallback:
            return resolve_source(clip, first)
        try:
            src = resolve_source(clip, first)
        except (FileNotFoundError, ValueError) as err:
            logger.warning(
                "  clip %s: recorded 360 source %r unavailable (%s); using auto",
                clip.clip_id,
                mode,
                err,
            )
            return resolve_source(clip, fallback[0])
        if src.preview:
            best = resolve_source(clip, "auto")
            if not best.preview:
                logger.warning(
                    "  clip %s: re-rendering from the recorded %s source; a "
                    "better one exists now (%s), pass --pano-source auto",
                    clip.clip_id,
                    mode,
                    best.mode,
                )
        return src

    def inputs(self, source: str, mode: str | None = None) -> list[Path]:
        """Files a render of ``source`` may read, kept safe from ``clips --force``: the
        camera files (``.lrv``, ``.insv``), ``clip.source`` and the render input that
        :meth:`export` with ``source_mode=mode`` picks (falling back to ``auto``), each as
        recorded and through ``source_remap``. Never raises for an unavailable mode (the
        render reports it); empty if ``source`` is not an X3 clip of the project."""
        from cutpoint.config import remap_source  # noqa: PLC0415

        clip = clip_for(self.clips, source)
        if clip is None:
            return []
        files = [p for p in (clip.lrv, *clip.insv, clip.source) if p]
        for m in dict.fromkeys([*self._modes(mode), "auto"]):
            try:
                files += resolve_source(clip, m).inputs
                break
            except (FileNotFoundError, ValueError):
                continue
        return [q for f in files for q in (Path(f), remap_source(f))]

    def export(
        self,
        source: str,
        start: float,
        end: float,
        out: Path,
        *,
        audio_fade: float,
        kind: str | None = None,
        reuse_path: Path | None = None,
        source_mode: str | None = None,
        grade: Grade | None = None,
        selected: tuple[float, float] | None = None,
        peaks: str = "",
    ) -> tuple[dict[str, Any] | None, dict[str, Any], str | None]:
        """Render one clip. Returns ``(read_error record or None, manifest pano record,
        manifest "sound" or None)`` (the ``sound`` of :func:`render_segment`).

        ``selected``: the clip's picked moment, recorded in its path file (:meth:`path_for`).

        ``source_mode`` (the mode recorded for this clip by an earlier run)
        replaces the exporter's ``source_mode``; if it is no longer available
        the best available source (``auto``) is used. ``grade``: the clip's grade (``--lut``).
        ``peaks``: the clip's peak compression filter (``--compress-peaks``).
        """
        clip = clip_for(self.clips, source)
        if clip is None:
            raise ValueError(f"{source} is not an X3 clip of {self.project}")
        src = self._source(clip, source_mode)
        if src.preview and not self._warned:
            logger.warning(
                "360: rendering from the raw dual fisheye (ffmpeg v360): PREVIEW "
                "quality, hard lens seam along the horizon. Use `cutpoint 360 stitch` "
                "(SDK) or Insta360 Studio equirect exports for final quality."
            )
            self._warned = True
        path, pfile = self.path_for(clip, out.name, start, end, kind, reuse_path, selected)
        rec = render_segment(
            clip,
            path,
            start,
            end,
            out,
            fmt=self.fmt,
            src=src,
            audio_fade=audio_fade,
            cmd_every=self.cmd_every,
            work_dir=self.paths_dir,
            grade=grade,
            peaks=peaks,
        )
        logger.info(
            "  %s: 360 %s, %s; rendered %.1fs at %.2fx realtime",
            out.name,
            src.mode,
            D.describe(path),
            rec["seconds"],
            rec["realtime"],
        )
        read_err, said = rec.pop("read_error"), rec.pop("sound")
        rec.update(
            {
                "clip": clip.clip_id,
                "path_file": str(pfile),
                "format": [self.fmt.width, self.fmt.height],
            }
        )
        return read_err, rec, said


MIXED_SOURCES = "pano_mixed_sources"  # --json warning code of :func:`source_mix_warning`


def source_mix_warning(records: list[tuple[str, dict[str, Any]]]) -> str | None:
    """The WARNING message for the 360 clips of one run, ``(file, manifest pano record)``
    each, when their renders are not like-for-like: stitched (``sdk``, ``studio``) and dual
    fisheye sources mixed, or an equirect rendered without our IMU levelling (``levelled``:
    FlowState, no sidecar or a Studio export). None when every clip renders the same way."""
    stitched = [f for f, r in records if r.get("mode") in ("sdk", "studio")]
    fisheye = [f for f, r in records if r.get("mode") == "dfisheye"]
    levelled = [f for f, r in records if r.get("levelled")]
    parts = []
    if stitched and fisheye:
        parts.append(
            f"stitched sources ({', '.join(stitched)}) mixed with the dual fisheye "
            f"({', '.join(fisheye)})"
        )
    if levelled:
        parts.append(
            f"equirects rendered without our IMU levelling (FlowState, no sidecar or a Studio "
            f"export: {', '.join(levelled)})"
        )
    if not parts:
        return None
    return (
        f"360 clips not rendered like-for-like: {'; '.join(parts)}. Their 360 qa does not "
        "compare like-for-like with each other or with the director previews (the .lrv dual "
        "fisheye); export with --pano-source dfisheye for a like-for-like comparison"
    )


def exporter_for(
    project: Path,
    out_dir: Path,
    vertical: bool,
    source_mode: str = "auto",
    cmd_every: int | None = None,
) -> PanoExporter | None:
    """A :class:`PanoExporter` when the project has ``pano.json``, else None."""
    if not (project / PANO).is_file():
        return None
    return PanoExporter(project, out_dir, vertical, source_mode, cmd_every)
