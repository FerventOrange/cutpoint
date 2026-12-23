"""Footage category detection: ``--style auto`` on ``analyze`` and ``edit``, and ``cutpoint detect``.

A source is one of five categories (#513):

    action-cam  camera telemetry in the file (a GoPro GPMF track, an Insta360 X3 IMU trailer)
    gameplay    a screen recording: overlay pixels that never change (the HUD), helped by
                screen-recorder marks in the container; sure from the picture alone only
                with a screen recorder's own tags, as broadcast and camera overlays (a
                score bug, a chyron, a logo, an FPV OSD) look the same (#1347)
    action      a sport or other fast physical activity filmed by a camera that rides along or
                follows the person, without telemetry (only the vision model tells)
    talk        speech covers most of a long recording (known after transcription)
    general     everything else

:func:`probe_source` measures one source (cached per source as :data:`CACHE_FILE`) and
:func:`decide` turns the probes and the speech coverage into a :class:`Detection`, without
I/O. The project gets one category by duration-weighted majority; :func:`resolve_auto` in
:mod:`cutpoint.styles` maps it and the emphasis to a style. Nothing here needs torch: the
frame probe is 24 small grey frames and numpy. A source the frames leave unsure between
gameplay and general also gets the HUD text check (:func:`text_probe`, cached as
:data:`TEXT_FILE`): the HUD OCR engine of the events extra looks for text that stays in place
over a few frames, as a thin game HUD has; without the extra (Cutpoint lite) the weaker
screen-text cue (:func:`anchor_probe`, no OCR) takes its place. A source still
unsure after that, or one that camera tags alone make general, is shown to the vision model
(:func:`needs_vision`); for a camera-tagged source only an ``action`` answer counts (#958).

``--vision-detect-all`` (#1069, off by default) shows every source with frames and without
telemetry to the vision model, not only the unsure ones, and runs the HUD text check on every
source without camera tags. It only settles sources: one decided sure without it stays so,
except sure gameplay that the vision answer and the read text both see no game in: not
gameplay then, never on the answer alone (:func:`_source`, #1479).
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib.util
import logging
import math
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from cutpoint import cache, state
from cutpoint.config import remap_source
from cutpoint.errors import FFmpegError, LowMemoryError
from cutpoint.ffmpeg_utils import GRAB_WORKERS
from cutpoint.telemetry import has_telemetry
from cutpoint.utils import context_block, context_hash, footage_context

logger = logging.getLogger(__name__)

VERSION = 4  # 2: the lower-third box (box, hud_box); 3: per window, bars cropped, size;
# 4: no frame pairs (noise_floor, shake) and no audio_tracks
CACHE_FILE = f"category-v{VERSION}.json"  # in the source's cache folder

ACTION_CAM = "action-cam"
ACTION = "action"
GAMEPLAY = "gameplay"
TALK = "talk"
GENERAL = "general"
CATEGORIES = (ACTION_CAM, ACTION, GAMEPLAY, TALK, GENERAL)

# ---- the frame probe
GRID = (320, 180)  # (width, height) of every probe frame
SPREAD = 24  # frames spread over 10-90% of the source, read at READ_SCALE x GRID
READ_SCALE = 2  # spread frames are read this much finer than GRID, cropped, then scaled
WINDOWS = 4  # consecutive groups of the spread frames, each judged on its own (#513)
WINDOW_MIN = 4  # fewer lit frames in a window: not judged
DARK_LUMA = 12.0  # a spread frame darker than this (mean luma: black, a fade) is left out
SPAN = (0.1, 0.9)
FRAME_TIMEOUT_S = 60.0
MIN_FRAMES = 6  # fewer spread frames decoded: no frame measures
STATIC_STD = 3.0  # luma levels: a pixel this steady over the spread frames is static
EDGE = 24.0  # luma gradient of the mean frame that counts as an edge
# A HUD's still edges are packed (text, icons, bars); still edges scattered over the picture
# are not one (a repeated pattern such as a grid in the background of several fixed cameras
# lines up between cuts by chance). Only still edges in cells of HUD_CELL x HUD_CELL grid
# pixels with at least HUD_DENSE of them count (#513).
HUD_CELL = 8
HUD_DENSE = 0.2
BAR_LUMA, BAR_STD = 24.0, 3.0  # a letterbox / pillarbox row or column
MARGIN = 2  # pixels left out next to the content's edge
# A lower-third or news-ticker box: a run of rows in the bottom of the picture that moves far
# less than the rest (an opaque or nearly opaque box over the picture) across most of the
# width. Its text stays put like a HUD's, so it counts as neither static HUD nor HUD text.
BOX_FROM = 0.6  # the box lies below this share of the picture's height
BOX_QUIET = 0.35  # a box pixel: luma std at most this share of the picture's median std
BOX_WIDTH = 0.8  # a box row: at least this share of its pixels are box pixels
BOX_ROWS = 0.04  # a box: a run of box rows at least this share of the picture's height

# ---- the decision
# Gameplay score, calibrated on 69 labelled recordings (#513): only a static HUD separates
# gameplay from camera footage. Screen-recorder tags are weak (OBS re-encodes of camera
# footage carry them too); the noise floor and the shake are not measured, as fast gameplay
# shakes and re-encoded camera footage has no sensor noise (checked again on 54 labelled
# files, 2026-11-09: neither separates). A 2:1 frame of 360 video counts as camera tags: a
# re-encode keeps its geometry, not its tags.
BASE_SCORE = 0.3  # no evidence either way
CAMERA_TAGS, SCREEN_TAGS, HUD_WEIGHT = -0.3, 0.1, 0.5
EQUIRECT_MIN_W = 3840  # px: the narrowest 2:1 frame taken as 360 video
HUD_FULL = 0.004  # static HUD share at which the HUD term is full
STILL_SHARE = 0.6  # above this static share the footage is a still or a tripod shot: no HUD
GENERAL_SURE = 0.25  # gameplay score below which general is sure (camera tags)
GAMEPLAY_MIN, GAMEPLAY_SURE = 0.5, 0.6  # gameplay score: ambiguous from, sure from
TALK_SPEECH, TALK_BAND = 0.55, 0.40  # speech coverage: talk from, ambiguous from
TALK_MIN_S = 480.0  # a talk recording is at least this long
SPEECH_BRIDGE_S = 1.0  # pauses up to this long between words count as speech
TELEMETRY_SHARE = 0.5  # action cam wins with telemetry in at least this share of the footage
DISAGREE_SHARE = 0.10  # minorities above this share of the footage: style_sources_disagree

# ---- the HUD text check (OCR), for a source the frame probe leaves unsure
# A thin HUD (a few lines of text) is too small to stay static at GRID; the HUD OCR engine
# finds its text at TEXT_WIDTH. Only text boxes in the same place in most frames count, less
# clocks, dates, speeds and GPS positions (a camera's or dashcam's burned-in overlay) and the
# subtitle band.
TEXT_VERSION = 1
TEXT_FILE = f"category-text-v{TEXT_VERSION}.json"  # in the source's cache folder
TEXT_FRAMES = 8  # frames spread over SPAN
TEXT_WIDTH = 1280  # OCR frame width (a narrower source: its own)
TEXT_MIN_FRAMES = 6  # fewer frames decoded: no check (and nothing cached)
TEXT_KEEP = 0.6  # a text anchor: a box in the same place in this share of the frames
TEXT_MIN_SCORE = 0.7  # recognition score below which an anchor's text does not count (noise)
TEXT_ANCHORS = 3  # kept anchors from which the text is a HUD's
TEXT_WEIGHT = 0.3  # gameplay score of a HUD's text
# gameplay score without the HUD text below which the text alone leaves a source unsure: fixed
# text in a fixed camera's shot (a studio's signs and labels) has anchors as a HUD has (#513)
TEXT_SUPPORT = 0.4
SUBTITLE_BAND = (0.3, 0.7, 0.75)  # x from, x to, y from (share of the frame): subtitles
CLOCK_RE = re.compile(
    r"\d{1,2}\s*[:.]\s*\d{2}(\s*[:.]\s*\d{2})?|\d{4}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{1,2}|"
    r"\d{1,2}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{2,4}|\b[ap]\.?m\b|km/?h|mph|[NSEW]\s?\d{1,3}\.\d|"
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?\s*\d{1,2}\b|"
    r"\b\d{1,2}\s*(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b|"
    r"\d{1,3}\s*°\s*\d{1,2}\s*'|\d{1,3}\s*°\s*[CF]\b",
    re.I,
)

_TEXT_FAILED: set[Path] = state.register_container(
    __name__, "_TEXT_FAILED", set()
)  # cache folders whose text check failed in this process

# ---- the screen-text cue, in place of the HUD text check without OCR (Cutpoint lite, #904)
# On the text check's frames: pixels that keep their value (against the median frame) and have
# strong edges, joined into word blobs; a text-like blob (a line's height, wider than tall) in
# the same place in most frames (:func:`text_anchors`) at the edge of the picture, where a HUD
# sits, is an anchor; the subtitle band and the lower-third box are left out. Weaker than read
# text: it lifts by ANCHOR_WEIGHT and never makes a source sure. Values from a prototype on 19
# labelled sources; checked on the 99-source held-out run of #904.
ANCHOR_VERSION = 1
ANCHOR_FILE = f"category-anchors-v{ANCHOR_VERSION}.json"  # in the source's cache folder
ANCHOR_EDGE = 60.0  # luma gradient (|dx| + |dy|) of a text pixel
ANCHOR_STILL = 6.0  # luma levels: a pixel this close to the median frame stays in place
ANCHOR_JOIN = 0.006  # share of the frame's height: blobs this close in a row join (min 2 px)
ANCHOR_HEIGHT = (0.008, 0.06)  # share of the frame's height: a text line's
ANCHOR_MAX_WIDTH = 0.5  # share of the frame's width
ANCHOR_OUTER = (0.2, 0.25)  # x, y share of each side: an anchor's centre lies in that band
ANCHOR_WEIGHT = 0.2  # gameplay score of TEXT_ANCHORS anchors (no source is sure from them)
_ANCHORS_FAILED: set[Path] = state.register_container(
    __name__, "_ANCHORS_FAILED", set()
)  # cache folders whose cue failed in this process

# ---- the vision question, for a source the rest leaves unsure (#898), or that camera tags
# alone make general (#958: an action camera without telemetry has the tags of a phone clip)
# The shared vision model (local Ollama, or a hosted Vision provider with the user's consent)
# gets a few frames and one generic question. Its answer is cached per source and model.
VISION_VERSION = 3  # 2: the answer action; 3: fast first-person motion is action (#958)
VISION_FILE = f"category-vision-v{VISION_VERSION}.json"  # in the source's cache folder
VISION_FRAMES = 6  # frames spread over SPAN
VISION_WIDTH = 640  # px of each frame sent
VISION_TIMEOUT_S = 120.0  # a cold model load included
V_GAMEPLAY, V_ACTION, V_CAMERA, V_SCREEN, V_OTHER = (
    "gameplay",
    "action",
    "camera",
    "screen",
    "other",
)
VISION_ANSWERS = (V_GAMEPLAY, V_ACTION, V_CAMERA, V_SCREEN, V_OTHER)
VISION_PROMPT = (
    "These are {n} frames spread over one video, in order. What kind of footage is it?\n"
    "gameplay: a recording of a video game being played. Rendered graphics, a game's "
    "interface, menus, maps, loading screens and cutscenes, with or without a webcam, chat "
    "or other stream overlays.\n"
    "action: a sport or other fast physical activity filmed by a camera that rides along "
    "(worn on the body or helmet, mounted on a board) or that follows the person, or a "
    "drone flying fast through the scene (also first-person FPV flight). Fast first-person "
    "motion, where the view rushes past close to the ground, water or obstacles, is action.\n"
    "camera: other real-world scenes filmed with a camera at an everyday pace (a phone, a "
    "vlog, a walk, a dashcam, an event, a slow drone shot), also when edited with captions, "
    "titles or cuts.\n"
    "screen: people talking (a podcast, an interview, a talk to the camera), or a recording "
    "of a computer screen that is not a game (a desktop, apps, a browser, slides).\n"
    "other: none of these, or you cannot tell.\n"
    'Reply with JSON only: {{"footage": "gameplay" | "action" | "camera" | "screen" | "other"}}'
)
VISION_SCHEMA = {
    "type": "object",
    "properties": {"footage": {"type": "string", "enum": list(VISION_ANSWERS)}},
    "required": ["footage"],
}
# Why a source's vision check has no answer (``why_not`` of SourceProbe.vision_check): not
# needed (the rest decided it, or telemetry, a 360 frame), off (the footage check turned off:
# vision is None), or why a check that was needed got none (VC_MISSING, a failed frame read
# included), with the hint of the vision_check_missing warning
VC_NOT_NEEDED, VC_OFF = "not_needed", "off"
VC_MISSING = {
    "no_model": "no vision model answered: start Ollama with its vision model, or set up the "
    "Vision role in the Models tab of cutpoint ui (expected in Cutpoint lite without one)",
    "bad_url": "the Ollama URL is invalid: fix --ollama-url, OLLAMA_HOST or ollama_url",
    "consent": "the Vision provider needs your consent: allow it in the Models tab of cutpoint ui",
    "low_memory": "too little free memory for the vision model: close other programs and run again",
    "request_failed": "a vision request failed or timed out: check that the model runs, then "
    "run again",
    "no_answer": "the vision model gave no usable answer: check the Vision model in the Models "
    "tab of cutpoint ui",
    "no_frames": "the frames could not be read: check that the file is reachable and run again",
}

SCREEN_HANDLERS = ("videohandle",)  # NVIDIA ShadowPlay / the NVIDIA app
CAMERA_RE = re.compile(
    r"gopro|dji|insta360|ambarella|apple|iphone|android|samsung|pixel|sony|canon|nikon|"
    r"panasonic|fujifilm|olympus|osmo|akaso|hero\d",
    re.I,
)
CAMERA_TAG_RE = re.compile(r"^(com\.apple\.quicktime\.|com\.android\.|make$|model$|location)", re.I)


@dataclass
class SourceProbe:
    """What :func:`probe_source` measured of one source.

    Attributes:
        path: The source as given.
        duration: Seconds.
        telemetry: Camera telemetry in the file (:func:`cutpoint.telemetry.has_telemetry`).
        handler, encoder: The video stream's ``handler_name`` and ``encoder`` tags, or the
            container's encoder ("" when untagged).
        make, model: The camera's make and model tags ("" when untagged).
        width, height: The video's display size (0: unknown, a probe cached before it).
        frames: Spread frames decoded (0: no frame measures, such as with telemetry).
        hud_static: Share of the picture that never changes and has edges (a HUD, a logo).
        static_share: Share of the picture that never changes at all.
        box: ``[top, bottom]`` of a lower-third box (:func:`lower_box`), as shares of the
            frame's height, or None.
        hud_box: Share of the picture that is static with edges (as ``hud_static``) inside
            ``box``: the box's own text and edges.
        hud_text: HUD text anchors the HUD text check kept (None: not checked). Cached
            apart, in :data:`TEXT_FILE`, so not in :meth:`to_json`.
        screen_anchors: Text anchors the screen-text cue kept, run in place of the HUD text
            check without the OCR engine (Cutpoint lite; None: not run). Cached
            apart, in :data:`ANCHOR_FILE`, so not in :meth:`to_json`.
        vision: The vision model's answer (one of :data:`VISION_ANSWERS`; None: not asked).
            Cached apart, in :data:`VISION_FILE`, so not in :meth:`to_json`.
    """

    path: str
    duration: float
    telemetry: bool
    handler: str = ""
    encoder: str = ""
    make: str = ""
    model: str = ""
    width: int = 0
    height: int = 0
    frames: int = 0
    hud_static: float | None = None
    static_share: float | None = None
    box: list[float] | None = None
    hud_box: float | None = None
    hud_text: int | None = None
    screen_anchors: int | None = None
    vision: str | None = None

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        del data["hud_text"], data["screen_anchors"], data["vision"]
        return {"version": VERSION, **data}

    @property
    def vision_check(self) -> dict[str, Any] | None:
        """How the vision check went in this run (:func:`vision_record`), set by
        :func:`probe_source`; None for a probe made otherwise. Run state, not a measure: no
        field (``replace`` and :meth:`to_json` leave it out)."""
        return self.__dict__.get("_vision_check")

    @classmethod
    def from_json(cls, data: Any) -> SourceProbe | None:
        """The probe of a cached record, or None for another version or a broken file."""
        if not isinstance(data, dict) or data.get("version") != VERSION:
            return None
        try:
            return cls(**{k: v for k, v in data.items() if k != "version"})
        except TypeError:
            return None

    @property
    def hud(self) -> float | None:
        """The static HUD share that counts as HUD evidence: ``hud_static`` less the
        lower-third box's (None without frame measures)."""
        if self.hud_static is None:
            return None
        return max(0.0, self.hud_static - (self.hud_box or 0.0))

    @property
    def camera_marks(self) -> bool:
        """The container names a camera (make, model, a camera maker's handler)."""
        return bool(self.make or self.model) or bool(
            CAMERA_RE.search(f"{self.handler} {self.encoder}")
        )

    @property
    def screen_marks(self) -> bool:
        """The container carries a screen recorder's own signature (ShadowPlay's handler) and
        no camera marks. Several audio tracks are no sign: editors export them too."""
        return not self.camera_marks and self.handler.lower() in SCREEN_HANDLERS

    @property
    def equirect(self) -> bool:
        """The picture is a 2:1 frame of at least :data:`EQUIRECT_MIN_W` pixels: a stitched
        360 video (a 2:1 phone screen recording is narrower)."""
        return self.width >= EQUIRECT_MIN_W and abs(self.width - 2 * self.height) <= 2


# --------------------------------------------------------------------------- probing
def _tags(stream_or_format: Mapping[str, Any]) -> dict[str, str]:
    tags = stream_or_format.get("tags")
    return {str(k): str(v) for k, v in tags.items()} if isinstance(tags, dict) else {}


def _metadata(data: Mapping[str, Any]) -> dict[str, Any]:
    """Handler, encoder, make and model of ``ffprobe`` output."""
    streams = data.get("streams") or []
    videos = [s for s in streams if s.get("codec_type") == "video"]
    # cover art (an attached picture) is not the video; its tags only when it is all there is
    video = next((s for s in videos if not (s.get("disposition") or {}).get("attached_pic")), None)
    video = video or next(iter(videos), {})
    vtags, ftags = _tags(video), _tags(data.get("format") or {})
    make = model = ""
    for key, value in {**ftags, **vtags}.items():
        low = key.lower()
        if low.endswith(("make", "manufacturer")):
            make = make or value
        elif low.endswith("model"):
            model = model or value
        elif CAMERA_TAG_RE.match(key) and not make:
            make = key.split(".")[1] if low.startswith("com.") else "camera"
    return {
        "handler": vtags.get("handler_name", ""),
        "encoder": vtags.get("encoder") or ftags.get("encoder", ""),
        "make": make,
        "model": model,
    }


def _parallel[T, R](fn: Callable[[T], R], items: Sequence[T]) -> list[R]:
    """``[fn(x) for x in items]`` with :data:`~cutpoint.ffmpeg_utils.GRAB_WORKERS` calls at once, in
    ``items`` order (each grab is its own ffmpeg, #946); an exception surfaces as in the loop."""
    if not items:
        return []
    with ThreadPoolExecutor(min(len(items), GRAB_WORKERS)) as pool:
        return list(pool.map(fn, items))


def _grab(
    io: Path, t: float, vf: str, count: int, size: tuple[int, int] = GRID
) -> list[np.ndarray]:
    """Up to ``count`` consecutive grey ``size`` frames of ``io`` from ``t`` ([] on a
    failure)."""
    from cutpoint.ffmpeg_utils import decode_raw  # noqa: PLC0415

    out: list[np.ndarray] = []
    try:
        for _t, frame in decode_raw(
            io,
            size=size,
            vf=vf,
            pix_fmt="gray",
            start=max(0.0, t),
            duration=2.0,
            hwaccel=None,
            timeout=FRAME_TIMEOUT_S,
        ):
            out.append(frame.astype(np.float32))
            if len(out) >= count:
                break
    except FFmpegError as err:
        logger.debug("frame probe of %s at %.1fs failed: %s", io, t, err)
    return out


def _content_box(mean: np.ndarray, std: np.ndarray) -> tuple[slice, slice]:
    """The picture inside letterbox and pillarbox bars, less :data:`MARGIN`."""

    def inner(m: np.ndarray, s: np.ndarray) -> tuple[int, int]:
        bar = (m < BAR_LUMA) & (s < BAR_STD)
        lo, hi = 0, len(bar)
        while lo < hi and bar[lo]:
            lo += 1
        while hi > lo and bar[hi - 1]:
            hi -= 1
        return lo + MARGIN, max(lo + MARGIN + 1, hi - MARGIN)

    r0, r1 = inner(mean.mean(axis=1), std.mean(axis=1))
    c0, c1 = inner(mean.mean(axis=0), std.mean(axis=0))
    return slice(r0, r1), slice(c0, c1)


def _gradient(img: np.ndarray) -> np.ndarray:
    """Central-difference gradient magnitude (|dx| + |dy|), same shape, edges zero."""
    g = np.zeros_like(img)
    g[1:-1, 1:-1] = np.abs(img[1:-1, 2:] - img[1:-1, :-2]) + np.abs(img[2:, 1:-1] - img[:-2, 1:-1])
    return g


def lower_box(std: np.ndarray) -> tuple[int, int] | None:
    """Rows ``(top, bottom)`` (bottom exclusive) of a lower-third box in the per-pixel luma
    std of the picture (bars left out): the longest run, below :data:`BOX_FROM` of its
    height, of rows that are mostly (:data:`BOX_WIDTH`) far quieter (:data:`BOX_QUIET`)
    than the picture's median; None when no run is :data:`BOX_ROWS` of the height."""
    h = std.shape[0]
    quiet = std < max(STATIC_STD, BOX_QUIET * float(np.median(std)))
    rows = quiet.mean(axis=1) >= BOX_WIDTH
    best, start = (0, 0), None
    for y in range(int(h * BOX_FROM), h + 1):
        if y < h and rows[y]:
            start = y if start is None else start
            continue
        if start is not None and y - start > best[1] - best[0]:
            best = (start, y)
        start = None
    return best if best[1] - best[0] >= max(1, round(BOX_ROWS * h)) else None


def _packed(mask: np.ndarray) -> np.ndarray:
    """``mask`` with only its pixels in cells (:data:`HUD_CELL`) where at least
    :data:`HUD_DENSE` of the pixels are set; a partial cell at the right or bottom edge is
    judged on its own pixels."""
    h, w = mask.shape
    out = np.zeros_like(mask)
    for y in range(0, h, HUD_CELL):
        for x in range(0, w, HUD_CELL):
            cell = mask[y : y + HUD_CELL, x : x + HUD_CELL]
            if cell.mean() >= HUD_DENSE:
                out[y : y + HUD_CELL, x : x + HUD_CELL] = cell
    return out


def static_measures(frames: np.ndarray) -> dict[str, Any]:
    """``hud_static``, ``static_share`` and, with a lower-third box (:func:`lower_box`),
    ``box`` and ``hud_box`` of spread frames ``(n, h, w)``: the share of the picture (bars
    left out) that stays still and has packed edges (:func:`_packed`), that stays still at
    all, the box's rows as shares of the frame's height, and the still, packed edges' share
    of the picture inside it."""
    mean, std = frames.mean(axis=0), frames.std(axis=0)
    rows, cols = _content_box(mean, std)
    static = std[rows, cols] < STATIC_STD
    edgy = _gradient(mean)[rows, cols] > EDGE
    if not static.size:
        return {"hud_static": 0.0, "static_share": 0.0}
    hud = _packed(static & edgy)
    out: dict[str, Any] = {"hud_static": float(hud.mean()), "static_share": float(static.mean())}
    box = lower_box(std[rows, cols])
    if box is not None:
        out["box"] = [round((rows.start + y) / frames.shape[1], 4) for y in box]
        out["hud_box"] = float(hud[box[0] : box[1]].sum() / hud.size)
    return out


def _bars(frames: np.ndarray) -> tuple[slice, slice]:
    """The picture inside black bars that stay over ``frames`` ``(n, h, w)``: rows and
    columns whose every pixel is dark (:data:`BAR_LUMA`) and steady (:data:`BAR_STD`), as a
    letterbox, a pillarbox or a game window inside a larger canvas has."""
    mean, std = frames.mean(axis=0), frames.std(axis=0)
    bar = (mean < BAR_LUMA) & (std < BAR_STD)

    def inner(lines: np.ndarray) -> tuple[int, int]:
        lo, hi = 0, len(lines)
        while lo < hi and lines[lo]:
            lo += 1
        while hi > lo and lines[hi - 1]:
            hi -= 1
        return lo, hi

    r0, r1 = inner(bar.all(axis=1))
    c0, c1 = inner(bar.all(axis=0))
    return slice(r0, r1), slice(c0, c1)


def _to_grid(frames: np.ndarray) -> np.ndarray:
    """``frames`` ``(n, h, w)`` cropped to the picture inside their black bars (:func:`_bars`)
    and scaled to :data:`GRID`."""
    import cv2  # noqa: PLC0415

    rows, cols = _bars(frames)
    if rows.stop - rows.start < GRID[1] // 4 or cols.stop - cols.start < GRID[0] // 4:
        rows, cols = slice(None), slice(None)  # all dark: nothing to crop to
    return np.stack(
        [
            cv2.resize(f[rows, cols], GRID, interpolation=cv2.INTER_AREA).astype(np.float32)
            for f in frames
        ]
    )


def window_measures(spread: list[np.ndarray]) -> dict[str, Any]:
    """:func:`static_measures` of the spread frames (in time order) judged per window: the
    frames in :data:`WINDOWS` consecutive groups, dark frames left out (:data:`DARK_LUMA`), each
    group cropped to the picture inside its black bars and scaled to :data:`GRID`. The HUD
    measures (``hud_static``, ``box``, ``hud_box``) are those of the window with the most HUD
    evidence that is no still picture, so menus, loading, dark scenes and cutscenes in other
    windows do not dilute it; ``static_share`` is that of all the lit frames (a still picture
    overall)."""
    lit = [f for f in spread if float(f.mean()) >= DARK_LUMA]
    pooled = static_measures(_to_grid(np.stack(lit if len(lit) >= WINDOW_MIN else spread)))
    size = math.ceil(len(spread) / WINDOWS)
    best: dict[str, Any] | None = None
    for i in range(0, len(spread), size):
        part = [f for f in spread[i : i + size] if float(f.mean()) >= DARK_LUMA]
        if len(part) < WINDOW_MIN:
            continue
        m = static_measures(_to_grid(np.stack(part)))
        if m["static_share"] > STILL_SHARE:
            continue
        hud = m["hud_static"] - m.get("hud_box", 0.0)
        if best is None or hud > best["hud_static"] - best.get("hud_box", 0.0):
            best = m
    if best is None:  # every window a still or dark: the frames as a whole
        return pooled
    return {**best, "static_share": pooled["static_share"]}


def frame_measures(spread: list[np.ndarray]) -> dict[str, Any]:
    """The frame fields of :class:`SourceProbe` from decoded frames (``spread`` at any size:
    :func:`window_measures` scales them to :data:`GRID`)."""
    out: dict[str, Any] = {"frames": len(spread)}
    if len(spread) >= MIN_FRAMES:
        out.update(window_measures(spread))
    return out


def _frame_probe(io: Path, duration: float) -> dict[str, Any]:
    lo, hi = SPAN
    times = [duration * (lo + (hi - lo) * i / (SPREAD - 1)) for i in range(SPREAD)]
    read = (GRID[0] * READ_SCALE, GRID[1] * READ_SCALE)  # finer: bars are cropped off later
    scale_read = f"scale={read[0]}:{read[1]}"
    spread = [f[0] for f in _parallel(lambda t: _grab(io, t, scale_read, 1, read), times) if f]
    return frame_measures(spread)


# --------------------------------------------------------------------------- HUD text
Box = tuple[float, float, float, float]  # (x0, y0, x1, y1) in frame pixels


def _same_place(a: Box, b: Box) -> bool:
    """Two text boxes of one HUD element: the same line (centres within half the lower
    box's height, heights within 1.6x) and overlapping by half the narrower box, so a
    number whose width changes still matches."""
    ah, bh = a[3] - a[1], b[3] - b[1]
    if min(ah, bh) <= 0 or max(ah, bh) > 1.6 * min(ah, bh):
        return False
    if abs((a[1] + a[3]) - (b[1] + b[3])) / 2 > min(ah, bh) / 2:
        return False
    return min(a[2], b[2]) - max(a[0], b[0]) >= 0.5 * min(a[2] - a[0], b[2] - b[0])


def text_anchors(frames: Sequence[Sequence[Box]]) -> list[tuple[int, Box]]:
    """``(first frame, box)`` of every text anchor of the text boxes per frame: a box in
    the same place (:func:`_same_place`) in at least :data:`TEXT_KEEP` of the frames."""
    groups: list[tuple[int, Box, set[int]]] = []
    for i, boxes in enumerate(frames):
        for b in boxes:
            for _first, rep, seen in groups:
                if i not in seen and _same_place(rep, b):
                    seen.add(i)
                    break
            else:
                groups.append((i, b, {i}))
    need = max(2, math.ceil(TEXT_KEEP * len(frames)))
    return [(first, rep) for first, rep, seen in groups if len(seen) >= need]


def hud_anchors(anchors: Sequence[Mapping[str, Any]], box: Sequence[float] | None = None) -> int:
    """How many of the HUD text check's ``anchors`` (``box`` as shares of the frame,
    ``text``, ``score``) are a HUD's: read (score of at least :data:`TEXT_MIN_SCORE`), not
    a clock, date, speed or position (a camera's burned-in overlay), not in the subtitle
    band and not in the lower-third ``box`` (:attr:`SourceProbe.box`)."""
    x_lo, x_hi, y_lo = SUBTITLE_BAND
    kept = 0
    for a in anchors:
        x0, y0, x1, y1 = a["box"]
        text = str(a.get("text") or "")
        if a.get("score", 0.0) < TEXT_MIN_SCORE or not text.strip() or CLOCK_RE.search(text):
            continue
        if (y0 + y1) / 2 >= y_lo and x_lo <= (x0 + x1) / 2 <= x_hi:
            continue
        if box is not None and box[0] <= (y0 + y1) / 2 <= box[1]:
            continue
        kept += 1
    return kept


def _text_frames(io: Path, duration: float, width: int, height: int) -> list[np.ndarray]:
    """:data:`TEXT_FRAMES` BGR frames of ``io`` spread over :data:`SPAN`, at most
    :data:`TEXT_WIDTH` wide (a failed read is left out)."""
    from cutpoint.ffmpeg_utils import decode_raw  # noqa: PLC0415

    w = min(TEXT_WIDTH, width) // 2 * 2
    size = (w, max(2, round(w * height / width / 2) * 2))
    lo, hi = SPAN

    def one(i: int) -> list[np.ndarray]:
        t = duration * (lo + (hi - lo) * i / (TEXT_FRAMES - 1))
        try:
            for _t, frame in decode_raw(
                io,
                size=size,
                vf=f"scale={size[0]}:{size[1]}",
                pix_fmt="bgr24",
                start=t,
                duration=2.0,
                hwaccel=None,
                timeout=FRAME_TIMEOUT_S,
            ):
                return [frame]
        except FFmpegError as err:
            logger.debug("text probe of %s at %.1fs failed: %s", io, t, err)
        return []

    return [f for got in _parallel(one, range(TEXT_FRAMES)) for f in got]


def text_probe(io: Path, duration: float, width: int, height: int) -> dict[str, Any] | None:
    """The HUD text check of one source, as cached in :data:`TEXT_FILE`: text detection
    (no recognition) on :data:`TEXT_FRAMES` frames, then one recognition of each text
    anchor (:func:`text_anchors`) in the first frame that has it. None when too few
    frames were read.

    Needs ``rapidocr_onnxruntime`` (the events extra).
    """
    from cutpoint.events.ocr_engine import OcrEngine  # noqa: PLC0415
    from cutpoint.events.ocr_raw import engine_version  # noqa: PLC0415

    frames = _text_frames(io, duration, width, height)
    if len(frames) < TEXT_MIN_FRAMES:
        return None
    make = _TEXT_OCR.get()
    engine = make() if make is not None else OcrEngine()

    def boxes(frame: np.ndarray) -> list[Box]:
        found = []
        for quad in engine.detect(frame):
            xs, ys = [p[0] for p in quad], [p[1] for p in quad]
            found.append((min(xs), min(ys), max(xs), max(ys)))
        return found

    anchors = text_anchors(engine.map(boxes, frames))
    fh, fw = frames[0].shape[:2]
    out = []
    for first, (x0, y0, x1, y1) in anchors:
        read = engine.read_rows(frames[first], [(y0, x0, y1, x1)], 0.0)
        text = " ".join(t for _box, t, _s in read)
        score = min((s for _box, _t, s in read), default=0.0)
        out.append(
            {
                "box": [round(x0 / fw, 4), round(y0 / fh, 4), round(x1 / fw, 4), round(y1 / fh, 4)],
                "text": text,
                "score": round(score, 3),
            }
        )
    return {
        "version": TEXT_VERSION,
        "engine": engine_version(),
        "frames": len(frames),
        "anchors": out,
    }


# the engine factory of :func:`probe_sources` for the HUD text checks of its sources
_TEXT_OCR: contextvars.ContextVar[Callable[[], Any] | None] = contextvars.ContextVar(
    "text_ocr", default=None
)


@contextlib.contextmanager
def _one_ocr() -> Iterator[None]:
    """One OCR engine for the HUD text checks in the block (#1085 A694): built at the first
    check that reads, freed at the end."""
    if not ocr_installed():
        yield
        return
    from cutpoint.events.ocr_engine import SharedOcr  # noqa: PLC0415

    shared = SharedOcr()
    token = _TEXT_OCR.set(shared)
    try:
        yield
    finally:
        _TEXT_OCR.reset(token)
        shared.release()


def ocr_installed() -> bool:
    """Whether the HUD OCR engine (the events extra, not in Cutpoint lite) is installed."""
    return importlib.util.find_spec("rapidocr_onnxruntime") is not None


def needs_text(p: SourceProbe, every_source: bool = False) -> bool:
    """Whether the HUD text check can settle ``p``: no telemetry, no camera tags, a frame
    probe that is not a still picture, and a gameplay score that is neither sure gameplay
    nor sure general (the text never makes camera-tagged footage or a still gameplay).
    ``every_source`` (``--vision-detect-all``): whatever the gameplay score."""
    if p.telemetry or p.camera_marks or p.hud_static is None:
        return False
    if p.static_share is not None and p.static_share > STILL_SHARE:
        return False
    return every_source or GENERAL_SURE <= gameplay_score(_bare(p))[0] < GAMEPLAY_SURE


def _bare(p: SourceProbe) -> SourceProbe:
    """``p`` without the HUD text check's and the screen-text cue's results."""
    return replace(p, hud_text=None, screen_anchors=None)


def rotated_name(file: str, rotation: int) -> str:
    """The cache file ``file`` of a source with a display ``rotation`` (``-rot90`` before the
    suffix): its frames were read squashed before the probe read the rotation. ``file`` as it
    is without one."""
    if not rotation:
        return file
    stem, dot, ext = file.rpartition(".")
    return f"{stem}-rot{rotation}{dot}{ext}"


def _cached_check(
    found: SourceProbe,
    cdir: Path,
    io: Path | None,
    *,
    file: str,
    fresh: Callable[[Any], bool],
    failed: set[Path],
    probe_fn: Callable[[Path, float, int, int], dict[str, Any] | None],
    what: str,
    needs_ocr: bool = False,
) -> dict[str, Any] | None:
    """The record of one cached check of ``found`` (the HUD text check or the screen-text
    cue): ``file`` in ``cdir`` when ``fresh``, else ``probe_fn`` (saved there). None when it
    failed in this process before (``failed``), now (``failed`` then has ``cdir``) or, with
    ``needs_ocr``, there is no OCR engine (Cutpoint lite)."""
    from cutpoint.ffmpeg_utils import display_rotation, probe  # noqa: PLC0415

    io = io or remap_source(Path(found.path))
    file = rotated_name(file, display_rotation(io))
    rec = cache.load_json(cdir / file)
    if fresh(rec):
        return rec
    if cdir in failed:
        return None
    if needs_ocr and not ocr_installed():
        logger.debug("%s of %s: no OCR engine, screen-text cue", what, found.path)
        return None
    t0 = time.perf_counter()
    try:
        info = probe(io)
        rec = probe_fn(io, info.duration, info.width, info.height)
    except LowMemoryError:  # the memory guard stops the run; no guess without the check
        raise
    except Exception as err:  # noqa: BLE001 - an OCR or decode failure: the frame probe stands
        logger.warning("%s of %s failed: %s", what, Path(found.path).name, err)
        failed.add(cdir)
        return None
    if rec is None:
        failed.add(cdir)
        return None
    logger.debug("%s of %s: %.1fs", what, found.path, time.perf_counter() - t0)
    cache.save_json(cdir / file, rec)
    return rec


def _with_text(
    found: SourceProbe, cdir: Path, io: Path | None = None, every_source: bool = False
) -> SourceProbe:
    """``found`` with :attr:`SourceProbe.hud_text` when :func:`needs_text` (``every_source``
    as there): from :data:`TEXT_FILE`, else from :func:`text_probe` (cached); unchanged
    without the OCR engine (Cutpoint lite) or when the check fails (tried once per process)."""
    if not needs_text(found, every_source):
        return found
    from cutpoint.events.ocr_raw import engine_version  # noqa: PLC0415

    engine = engine_version()
    rec = _cached_check(
        found,
        cdir,
        io,
        file=TEXT_FILE,
        fresh=lambda r: (
            isinstance(r, dict)
            and r.get("version") == TEXT_VERSION
            and r.get("engine") == engine
            and isinstance(r.get("anchors"), list)
        ),
        failed=_TEXT_FAILED,
        probe_fn=text_probe,
        what="HUD text check",
        needs_ocr=True,
    )
    if rec is None:
        return found
    return replace(found, hud_text=hud_anchors(rec["anchors"], found.box))


# --------------------------------------------------------------------------- screen-text cue
def anchor_boxes(frames: Sequence[np.ndarray]) -> list[list[Box]]:
    """Text-like boxes per BGR frame (frame pixels) for the screen-text cue: word blobs of
    pixels with strong edges (:data:`ANCHOR_EDGE`) that keep their value against the median
    of ``frames`` (:data:`ANCHOR_STILL`), inside black bars that stay (:func:`_bars`), a line
    high (:data:`ANCHOR_HEIGHT`), at least as wide as high and at most
    :data:`ANCHOR_MAX_WIDTH` of the frame."""
    import cv2  # noqa: PLC0415

    fh, fw = frames[0].shape[:2]
    luma = np.stack(
        [
            (0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]).astype(np.float32)
            for f in frames
        ]
    )
    rows, cols = _bars(luma)
    if rows.stop - rows.start < fh // 4 or cols.stop - cols.start < fw // 4:
        rows, cols = slice(0, fh), slice(0, fw)  # all dark: nothing to crop to
    luma = luma[:, rows, cols]
    median = np.median(luma, axis=0)
    lo, hi = ANCHOR_HEIGHT[0] * fh, ANCHOR_HEIGHT[1] * fh
    join = max(2, round(ANCHOR_JOIN * fh))
    kernel = np.ones((3, 2 * join + 1), np.uint8)
    out: list[list[Box]] = []
    for f in luma:
        mask = (_gradient(f) > ANCHOR_EDGE) & (np.abs(f - median) < ANCHOR_STILL)
        mask[:MARGIN] = mask[-MARGIN:] = False
        mask[:, :MARGIN] = mask[:, -MARGIN:] = False
        blobs = cv2.dilate(mask.astype(np.uint8), kernel)
        stats = cv2.connectedComponentsWithStats(blobs, connectivity=8)[2]
        boxes: list[Box] = []
        for x, y, w, h, _area in stats[1:].tolist():
            if lo <= h <= hi and h <= w <= ANCHOR_MAX_WIDTH * fw:
                x0, y0 = cols.start + x, rows.start + y
                boxes.append((float(x0), float(y0), float(x0 + w), float(y0 + h)))
        out.append(boxes)
    return out


def anchor_probe(io: Path, duration: float, width: int, height: int) -> dict[str, Any] | None:
    """The screen-text cue of one source, as cached in :data:`ANCHOR_FILE`: the text anchors
    (:func:`text_anchors`) of :func:`anchor_boxes` on the HUD text check's frames
    (:func:`_text_frames`), boxes as shares of the frame. None when too few frames were
    read. Needs no OCR engine."""
    frames = _text_frames(io, duration, width, height)
    if len(frames) < TEXT_MIN_FRAMES:
        return None
    fh, fw = frames[0].shape[:2]
    anchors = [
        {"box": [round(x0 / fw, 4), round(y0 / fh, 4), round(x1 / fw, 4), round(y1 / fh, 4)]}
        for _first, (x0, y0, x1, y1) in text_anchors(anchor_boxes(frames))
    ]
    return {"version": ANCHOR_VERSION, "frames": len(frames), "anchors": anchors}


def screen_anchors(anchors: Sequence[Mapping[str, Any]], box: Sequence[float] | None = None) -> int:
    """How many of the screen-text cue's ``anchors`` (``box`` as shares of the frame) are a
    HUD's: centred in the outer band of the picture (:data:`ANCHOR_OUTER`), not in the
    subtitle band and not in the lower-third ``box`` (:attr:`SourceProbe.box`)."""
    x_lo, x_hi, y_lo = SUBTITLE_BAND
    out_x, out_y = ANCHOR_OUTER
    kept = 0
    for a in anchors:
        x0, y0, x1, y1 = a["box"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if cy >= y_lo and x_lo <= cx <= x_hi:
            continue
        if box is not None and box[0] <= cy <= box[1]:
            continue
        if out_x <= cx <= 1 - out_x and out_y <= cy <= 1 - out_y:
            continue
        kept += 1
    return kept


def _with_anchors(
    found: SourceProbe, cdir: Path, io: Path | None = None, every_source: bool = False
) -> SourceProbe:
    """``found`` with :attr:`SourceProbe.screen_anchors` when :func:`needs_text`
    (``every_source`` as there) and there is no OCR engine (Cutpoint lite; a full install
    whose HUD text check fails gets no cue): from :data:`ANCHOR_FILE`, else from
    :func:`anchor_probe` (cached); unchanged when the cue fails (tried once per process)."""
    if found.hud_text is not None or ocr_installed() or not needs_text(found, every_source):
        return found
    rec = _cached_check(
        found,
        cdir,
        io,
        file=ANCHOR_FILE,
        fresh=lambda r: (
            isinstance(r, dict)
            and r.get("version") == ANCHOR_VERSION
            and isinstance(r.get("anchors"), list)
        ),
        failed=_ANCHORS_FAILED,
        probe_fn=anchor_probe,
        what="Screen-text cue",
    )
    if rec is None:
        return found
    return replace(found, screen_anchors=screen_anchors(rec["anchors"], found.box))


# --------------------------------------------------------------------------- vision (#898)
def vision_frames(io: Path, duration: float) -> list[bytes]:
    """:data:`VISION_FRAMES` JPEG frames of ``io`` spread over :data:`SPAN`,
    :data:`VISION_WIDTH` wide (a failed grab is left out)."""
    from cutpoint.ffmpeg_utils import grab_frame_jpeg  # noqa: PLC0415

    lo, hi = SPAN

    def one(i: int) -> list[bytes]:
        t = duration * (lo + (hi - lo) * i / (VISION_FRAMES - 1))
        try:
            return [grab_frame_jpeg(io, t, VISION_WIDTH)]
        except FFmpegError as err:
            logger.debug("vision frame of %s at %.1fs failed: %s", io, t, err)
        return []

    return [f for got in _parallel(one, range(VISION_FRAMES)) for f in got]


class FootageVision:
    """The vision question for the sources of one detection that :func:`needs_vision`: one
    client of the shared vision model (:class:`cutpoint.vision.VisionRater`: the local Ollama,
    or the hosted Vision provider the user agreed to), checked once and freed by :meth:`close`.

    ``ollama_url`` and ``ollama_model`` are the run's ``--ollama-url`` and ``--ollama-model``
    (they pick the Ollama over a hosted Vision role, as for the rating). ``explicit``: the
    user asked for vision (``--vision-detect`` or ``--vision``, ``"vision_detect": true`` or
    ``"vision": true``: :func:`footage_choice`). ``context``: the user's
    ``--context`` words about the footage (#1068), a hint in the question (the frames decide);
    the answers are cached apart per text (:meth:`key`). ``every_source``
    (``--vision-detect-all``, #1069): ask about every source with frames and without
    telemetry, and check the HUD text of every source without camera tags (:func:`needs_vision`,
    :func:`needs_text`); the answers share the cache of the unsure-only question (the same
    prompt). Without a model it changes nothing.

    Quiet: when no model answers or memory is short, one INFO line, and the sources stay as
    the rest decided them. Without the user's Vision consent the same, unless
    ``explicit``: then the ``vision_consent_needed`` WARNING (once per run).
    """

    def __init__(
        self,
        ollama_url: str | None = None,
        ollama_model: str | None = None,
        explicit: bool = False,
        context: str | None = None,
        every_source: bool = False,
    ) -> None:
        self._url, self._model, self._explicit = ollama_url, ollama_model, explicit
        self.context = footage_context(context)
        self.every_source = every_source
        self._client: Any = None
        self._made = False
        self._ready: bool | None = None  # None: not checked yet
        self.why_not: str | None = None  # a key of VC_MISSING once the model is not asked
        self.missed: str | None = None  # why the last ask gave no answer (VC_MISSING)
        self.sent = False  # the last ask sent its question to the model
        self.asked_io: set[Path] = set()  # the sources whose question went out in this run

    def _skip(self, why: str, code: str) -> None:
        self._ready = False
        self.why_not = code
        logger.info("Footage category: the vision model is not asked (%s)", why)

    def client(self) -> Any:
        """The :class:`~cutpoint.vision.VisionRater`, not checked yet (None with a bad Ollama
        URL; the reason is logged once)."""
        if not self._made:
            self._made = True
            from cutpoint.vision import VisionRater  # noqa: PLC0415

            try:
                self._client = VisionRater(self._url, self._model)
            except ValueError as err:  # a bad port in OLLAMA_HOST / config.json
                self._skip(str(err), "bad_url")
        return self._client

    def key(self) -> str | None:
        """The cache key of the model's answers, ``<model>@<host>``, with ``#<hash>`` of the
        ``--context`` words when given (None without a client)."""
        rater = self.client()
        if rater is None:
            return None
        words = context_hash(self.context)
        return f"{rater.model}@{rater.host}" + (f"#{words}" if words else "")

    def _rater(self) -> Any:
        """The client once it is checked (consent, then the model answering), else None."""
        rater = self.client()
        if self._ready is None and rater is not None:
            if rater.consent_needed:
                if self._explicit:
                    rater.warn_consent()
                    self._ready = False
                    self.why_not = "consent"
                else:
                    self._skip(
                        "the Vision provider needs your consent in the Models tab of cutpoint ui",
                        "consent",
                    )
            else:
                self._ready = rater.available()  # it logs why not (INFO)
                if not self._ready:
                    self.why_not = "no_model"
        return rater if self._ready else None

    def ready(self) -> bool:
        """Whether the model can be asked: the client is checked (consent, answering) and its
        model id is known (:meth:`key`)."""
        return self._rater() is not None

    def ask(self, io: Path, duration: float) -> str | None:
        """The model's answer (one of :data:`VISION_ANSWERS`) about :func:`vision_frames` of
        ``io``; None when it is not asked, fails or answers something else. A failed request
        stops the questions of this detection; an unusable reply is no answer for ``io``
        only. Without an answer, :attr:`missed` says why (a key of :data:`VC_MISSING`);
        :attr:`sent`: the question went to the model."""
        self.sent = False
        rater = self._rater()
        if rater is None:
            self.missed = self.why_not or "no_model"
            self.sent = io in self.asked_io  # its question went out in an earlier detection
            return None
        frames = vision_frames(io, duration)
        if len(frames) < 2:
            self.missed = "no_frames"
            return None
        try:
            reply = rater.ask_json(
                vision_prompt(len(frames), self.context),
                frames,
                VISION_SCHEMA,
                num_predict=256,
                timeout=VISION_TIMEOUT_S,
            )
        except LowMemoryError as err:
            self._skip(str(err), "low_memory")
            self.missed = "low_memory"
            return None
        self.sent = True
        self.asked_io.add(io)
        if reply is None:  # logged; a failed request: no more requests in this detection
            self.missed = "no_answer"
            if rater.last_failure != "reply":
                self._ready = False
                self.why_not = self.missed = "request_failed"
            return None
        answer = reply.get("footage")
        if answer not in VISION_ANSWERS:
            self.missed = "no_answer"
            return None
        self.missed = None
        return answer

    def close(self) -> None:
        """Free the model's memory for what runs next (only if a request went to it)."""
        if self._client is not None:
            self._client.unload()


def vision_prompt(n: int, context: str | None = None) -> str:
    """The footage question about ``n`` frames, with the user's ``context`` words as a hint
    before the reply format (:data:`VISION_PROMPT` as it is without any)."""
    prompt = VISION_PROMPT.format(n=n)
    block = context_block(context)
    if not block:
        return prompt
    hint = block + "Take it as a hint only: answer from what the frames show.\n"
    return prompt.replace("Reply with JSON only:", hint + "Reply with JSON only:", 1)


@contextlib.contextmanager
def footage_vision(
    vision: bool | None = None,
    ollama_url: str | None = None,
    ollama_model: str | None = None,
    context: str | None = None,
    every_source: bool = False,
) -> Iterator[FootageVision | None]:
    """A :class:`FootageVision` for one detection, closed at the end. ``vision``
    (:func:`footage_choice`): True = asked for (a missing consent is a WARNING), None = the
    default (asked quietly), False = off (``--no-vision-detect``: None is yielded, whatever
    ``every_source``). ``ollama_url``, ``ollama_model``, ``context``, ``every_source``: see
    :class:`FootageVision`."""
    footage = (
        None
        if vision is False
        else FootageVision(ollama_url, ollama_model, vision is True, context, every_source)
    )
    try:
        yield footage
    finally:
        if footage is not None:
            footage.close()


def footage_choice(rating: bool | None, detect: bool | None) -> bool | None:
    """The footage question's ``vision`` for :func:`footage_vision` from the run's two vision
    switches: ``detect`` (``--vision-detect`` / ``--no-vision-detect``, ``"vision_detect"``)
    False is off; else True (a missing consent is a WARNING) when ``detect`` or ``rating``
    (``--vision``, ``"vision"``) is True, None (asked quietly) otherwise."""
    if detect is False:
        return False
    return True if detect or rating else None


def needs_vision(p: SourceProbe, every_source: bool = False) -> bool:
    """Whether to ask the vision model about ``p``: no telemetry, a frame probe, and the rest
    (the HUD text check included) leaves it unsure, or camera tags alone make it sure general
    (an action camera without telemetry has the tags of a phone clip; only an ``action``
    answer counts for it, see :func:`_source`). A 360 source (a 2:1 frame) is never asked,
    whatever its tags. ``every_source`` (``--vision-detect-all``): also every other source
    with a frame probe and without telemetry that is not a 360 source."""
    if p.telemetry or p.frames < MIN_FRAMES:
        return False
    if every_source and not p.equirect:
        return True
    return _asks_vision(p, _decide(_unseen(p), None))


def _with_vision(
    found: SourceProbe, cdir: Path, vision: FootageVision | None, io: Path | None = None
) -> SourceProbe:
    """``found`` with :attr:`SourceProbe.vision` when :func:`needs_vision` (with
    ``vision``'s ``every_source``): from :data:`VISION_FILE` (per model), else asked and
    cached; without ``vision`` or an answer, only its :attr:`SourceProbe.vision_check`
    (always set)."""
    if vision is None:
        return _checked(found, vision_record(False, VC_OFF))
    if not found.telemetry and found.frames < MIN_FRAMES:  # a failed frame read: nothing to send
        return _checked(found, vision_record(False, "no_frames"))
    if not needs_vision(found, vision.every_source):
        return _checked(found, vision_record(False, VC_NOT_NEEDED))
    where = io or remap_source(Path(found.path))
    # a cached answer: asked only if its question went out in this run (edit's first detection)
    cached = vision_record(where in getattr(vision, "asked_io", ()), None)
    rec = cache.load_json(cdir / VISION_FILE)
    answers = rec.get("answers") if isinstance(rec, dict) else None
    if (
        not isinstance(rec, dict)
        or not isinstance(answers, dict)
        or rec.get("version") != VISION_VERSION
    ):
        answers = {}
    key = vision.key()
    if key is None:
        why = getattr(vision, "why_not", None) or "no_model"  # a stand-in may lack it
        return _checked(found, vision_record(False, why))
    if answers.get(key) not in VISION_ANSWERS:
        if vision.ready():  # a hosted model's id is known once it is checked: look again
            key = vision.key() or key
        if answers.get(key) in VISION_ANSWERS:
            return _checked(replace(found, vision=answers[key]), cached)
        if (shared := _TEXT_OCR.get()) is not None:
            shared.release()  # rebuilt at the next text check; not loaded during the question
        t0 = time.perf_counter()
        answer = vision.ask(where, found.duration)
        if answer is None:
            why = getattr(vision, "missed", None) or "no_answer"
            sent = getattr(vision, "sent", True) is True
            return _checked(found, vision_record(sent, why))
        logger.info(
            "The vision model sees %s in the footage of %s (%.1fs)",
            answer,
            Path(found.path).name,
            time.perf_counter() - t0,
        )
        answers = {**answers, key: answer}
        cache.save_json(cdir / VISION_FILE, {"version": VISION_VERSION, "answers": answers})
        return _checked(replace(found, vision=answer), vision_record(True, None))
    return _checked(replace(found, vision=answers[key]), cached)


def _checked(found: SourceProbe, check: dict[str, Any]) -> SourceProbe:
    """``found`` (changed in place) with ``check`` as its :attr:`SourceProbe.vision_check`."""
    found.__dict__["_vision_check"] = check
    return found


def vision_record(asked: bool, why_not: str | None) -> dict[str, Any]:
    """The ``vision_check`` record of a source: ``asked`` (its question went to the vision
    model in this run; False for an answer read from the cache), ``answered`` and ``why_not``
    (None when answered; :data:`VC_NOT_NEEDED`, :data:`VC_OFF` or a key of
    :data:`VC_MISSING`)."""
    return {"asked": asked, "answered": why_not is None, "why_not": why_not}


def check_missing(check: Mapping[str, Any] | None) -> bool:
    """Whether a ``vision_check`` record is of a needed check that got no answer (not off)."""
    return isinstance(check, Mapping) and check.get("why_not") in VC_MISSING


def probe_sources(
    sources: Sequence[Path], vision: FootageVision | None = None
) -> list[SourceProbe]:
    """:func:`probe_source` of each of ``sources``, in order; their HUD text checks share
    one OCR engine (#1085 A694)."""
    with _one_ocr():
        return [probe_source(s, vision) for s in sources]


def probe_source(src: Path, vision: FootageVision | None = None) -> SourceProbe:
    """Measure ``src`` for :func:`decide`; cached in its cache folder as :data:`CACHE_FILE`.

    The telemetry check and the container tags are always read; the frame probe
    (:data:`SPREAD` scaled frames) only without telemetry,
    the HUD text check only when the rest leaves the source unsure (:func:`needs_text`), and
    with ``vision`` the vision model only when it is still unsure or camera tags alone make
    it general (:func:`needs_vision`); with ``vision``'s ``every_source`` both for every
    source they can read.

    Raises:
        FFmpegError: If ffprobe cannot read the file.
    """
    from cutpoint.ffmpeg_utils import display_rotation, ffprobe_json, probe  # noqa: PLC0415

    every = vision is not None and vision.every_source
    cdir = cache.source_dir(src)
    io = remap_source(src)
    record = cdir / rotated_name(CACHE_FILE, display_rotation(io))
    cached = SourceProbe.from_json(cache.load_json(record))
    if cached is not None:  # saved under the path of its first run, maybe another remap
        found = _with_text(replace(cached, path=str(src)), cdir, every_source=every)
        found = _with_anchors(found, cdir, every_source=every)
        return _with_vision(found, cdir, vision)
    info = probe(io)
    meta = _metadata(ffprobe_json(io, show_format=True, show_streams=True, timeout=60))
    found = SourceProbe(
        str(src),
        round(info.duration, 3),
        has_telemetry(src),
        **meta,
        width=info.width,
        height=info.height,
    )
    if not found.telemetry:
        for key, value in _frame_probe(io, info.duration).items():
            setattr(found, key, round(value, 5) if isinstance(value, float) else value)
    if found.telemetry or found.frames >= MIN_FRAMES:  # else a read failure that may pass
        cache.save_json(record, found.to_json())
    found = _with_anchors(_with_text(found, cdir, io, every), cdir, io, every)
    return _with_vision(found, cdir, vision, io)


# --------------------------------------------------------------------------- speech
def speech_coverage(segments: Sequence[Mapping[str, Any]], duration: float) -> float:
    """Share of ``duration`` covered by spoken words (pauses up to :data:`SPEECH_BRIDGE_S`
    between words count), 0-1."""
    spans = sorted(
        (float(w["start"]), float(w["end"])) for s in segments for w in s.get("words") or []
    )
    total, cur = 0.0, None
    for a, b in spans:
        if cur is not None and a - cur[1] <= SPEECH_BRIDGE_S:
            cur[1] = max(cur[1], b)
            continue
        if cur is not None:
            total += cur[1] - cur[0]
        cur = [a, b]
    if cur is not None:
        total += cur[1] - cur[0]
    return min(1.0, total / duration) if duration > 0 else 0.0


# --------------------------------------------------------------------------- the decision
@dataclass
class SourceDecision:
    """The category of one source and why."""

    path: str
    duration: float
    category: str
    ambiguous: bool
    reason: str
    gameplay: float | None = None  # gameplay score 0-1 (None with telemetry)
    speech: float | None = None  # speech coverage 0-1 (None: not transcribed yet)
    # the evidence that decided (telemetry, static HUD, HUD text, camera tags, 360 frame,
    # speech, vision, vision + HUD text); None when ambiguous
    decided_by: str | None = None
    # whether the vision model was asked and answered (:func:`vision_record`); None: the
    # probe was not made by probe_source
    vision_check: dict[str, Any] | None = field(default=None, compare=False)


@dataclass
class Detection:
    """The project's category (:func:`decide`).

    Attributes:
        category: One of :data:`CATEGORIES`.
        ambiguous: The decision is not sure: the caller falls back to its default style.
        reason: Short text for the log line, such as ``screen recorder tags, static HUD 0.9%``.
        scores: Share of the footage's duration per category.
        sources: Per-source decisions, in input order.
        pending: The talk check needs the speech coverage of a general or action source of at least
            :data:`TALK_MIN_S` (not given yet); ``category`` is general or action until
            :func:`decide` gets it.
        disagree: Sources of another category than the project's, when they are more than
            :data:`DISAGREE_SHARE` of the footage (else empty).
        suggest: A style to suggest (``commentary`` for gameplay that is mostly speech),
            or None.
        decided_by: The evidence (as in :attr:`SourceDecision.decided_by`) that decided the
            sure sources of the category, most footage first; empty when the detection is
            ambiguous.
        every_source: Decided as ``--vision-detect-all`` asks (:func:`decide`).
        vision_missing: Paths of the sources whose missing vision answer may have changed
            the category or style (:func:`_answer_mattered`); not in :meth:`record`.
    """

    category: str
    ambiguous: bool
    reason: str
    scores: dict[str, float]
    sources: list[SourceDecision]
    pending: bool = False
    disagree: list[str] = field(default_factory=list)
    suggest: str | None = None
    decided_by: list[str] = field(default_factory=list)
    every_source: bool = False
    vision_missing: list[str] = field(default_factory=list, compare=False)

    def record(self, emphasis: str, style: str, fallback: str | None) -> dict[str, Any]:
        """The ``detection`` block of highlights.json and of ``--json``."""
        return {
            "category": self.category,
            "emphasis": emphasis,
            "style": style,
            "reason": self.reason,
            "ambiguous": self.ambiguous,
            "scores": self.scores,
            "fallback": fallback,
            "suggest": self.suggest,
            "decided_by": self.decided_by,
            "sources": [asdict(s) for s in self.sources],
            # --vision-detect-all (#1069): only when on
            **({"vision_detect_all": True} if self.every_source else {}),
        }


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%" if x < 0.1 else f"{100 * x:.0f}%"


def gameplay_score(p: SourceProbe) -> tuple[float, list[str]]:
    """Gameplay score (0-1) of a probe without telemetry, and the evidence behind it."""
    score, why = BASE_SCORE, []
    if p.camera_marks:
        score += CAMERA_TAGS
        why.append(f"camera tags ({p.make or p.handler or p.encoder})".replace("  ", " "))
    elif p.equirect:
        score += CAMERA_TAGS
        why.append(f"360 frame ({p.width}x{p.height})")
    elif p.screen_marks:
        score += SCREEN_TAGS
        why.append("screen recorder tags")
    if p.hud is not None:
        if p.static_share is not None and p.static_share > STILL_SHARE:
            why.append(f"still picture ({_pct(p.static_share)} static)")
        else:
            hud = min(1.0, p.hud / HUD_FULL)
            score += HUD_WEIGHT * hud
            why.append(f"static HUD {_pct(p.hud)}" if hud >= 0.5 else "no static HUD")
            if p.box is not None:  # its text stays put like a HUD's: counted as neither
                why.append("lower-third box")
    if p.hud_text is not None:  # only checked when the above is unsure (needs_text)
        if p.hud_text >= TEXT_ANCHORS:
            score += TEXT_WEIGHT
            why.append(f"HUD text in {p.hud_text} places")
        else:
            why.append("no HUD text")
    elif p.screen_anchors is not None:  # the screen-text cue in its place (no OCR)
        if p.screen_anchors >= TEXT_ANCHORS:
            score += ANCHOR_WEIGHT
            why.append(f"screen text anchors in {p.screen_anchors} places (no OCR)")
        else:
            why.append("no screen text anchors (no OCR)")
    return round(max(0.0, min(1.0, score)), 3), why


def _cue_lifted(p: SourceProbe) -> bool:
    """The screen-text cue (no OCR) lifts ``p``'s gameplay score: never to sure gameplay."""
    return p.hud_text is None and (p.screen_anchors or 0) >= TEXT_ANCHORS


def _text_alone(p: SourceProbe) -> bool:
    """``p``'s gameplay score rests on its HUD text (or the screen-text cue) alone
    (:data:`TEXT_SUPPORT`)."""
    lifted = (p.hud_text or 0) >= TEXT_ANCHORS or _cue_lifted(p)
    return lifted and gameplay_score(_bare(p))[0] < TEXT_SUPPORT


def _overlay_alone(p: SourceProbe) -> bool:
    """``p``'s gameplay evidence is the picture alone (its static HUD, HUD text or screen-text
    cue), without a screen recorder's own tags: a broadcast's score bug, a chyron, a podcast's
    logo or an FPV OSD stays in place and reads as a game's HUD does, at the same share
    (#1347), so only the vision answer makes it sure gameplay."""
    return not p.screen_marks


def _gameplay_evidence(p: SourceProbe) -> str:
    """What made ``p`` sure gameplay without the vision model: ``HUD text`` when the source
    is sure only with it, else ``static HUD``."""
    lifted = (p.hud_text or 0) >= TEXT_ANCHORS
    if lifted and gameplay_score(_bare(p))[0] < GAMEPLAY_SURE:
        return "HUD text"
    return "static HUD"


def _general_evidence(p: SourceProbe) -> str:
    """What made ``p`` sure general: ``camera tags`` or ``360 frame``."""
    return "camera tags" if p.camera_marks else "360 frame"


def _text_count(p: SourceProbe) -> int | None:
    """The HUD text anchors of ``p``, or the screen-text cue's without the OCR engine
    (Cutpoint lite); None when neither ran."""
    return p.hud_text if p.hud_text is not None else p.screen_anchors


def _texted(p: SourceProbe) -> SourceProbe:
    """``p`` with the HUD text check's and the screen-text cue's results only when
    :func:`needs_text` says they were needed (without ``--vision-detect-all``)."""
    return p if needs_text(p) else _bare(p)


def _unseen(p: SourceProbe) -> SourceProbe:
    """``p`` as decided without the vision model: :func:`_texted`, without its answer."""
    return replace(_texted(p), vision=None)


def _asks_vision(p: SourceProbe, quiet: SourceDecision) -> bool:
    """Whether the vision model is asked about ``p`` (a frame probe, no telemetry) without
    ``--vision-detect-all``, given ``quiet``, its decision without the answer and the speech:
    unsure, or camera tags alone make it general (never a 360 source)."""
    return quiet.ambiguous or (quiet.decided_by == "camera tags" and not p.equirect)


def _evidence(p: SourceProbe) -> tuple[float, list[str]]:
    """:func:`gameplay_score` of ``p``, its evidence followed by the vision model's answer."""
    score, why = gameplay_score(p)
    if p.vision in VISION_ANSWERS:
        why.append(f"vision: {p.vision}")
    return score, why


def _tags_stand(p: SourceProbe, plain: SourceDecision, quiet: SourceDecision) -> bool:
    """A vision answer about camera-tagged ``p`` was asked only because the tags decide
    (:func:`needs_vision`): it can make it action, nothing else. True when the decision
    without the answer stands: ``plain`` (with the speech) and ``quiet`` (without it) are
    :func:`_unseen`'s decisions."""
    if p.vision is None or not p.camera_marks:
        return False
    action = p.vision == V_ACTION and plain.decided_by == "camera tags" and not p.equirect
    return quiet.decided_by == "camera tags" and not action


def _answered(
    p: SourceProbe, speech: float | None, plain: SourceDecision, quiet: SourceDecision
) -> SourceDecision:
    """The decision of :func:`_texted` ``p`` with its vision answer, without
    ``--vision-detect-all``; ``plain`` and ``quiet`` as for :func:`_tags_stand`."""
    return plain if _tags_stand(p, plain, quiet) else _decide(p, speech)


def _source(p: SourceProbe, speech: float | None, every_source: bool = False) -> SourceDecision:
    """The category of one source. The vision model's answer (:attr:`SourceProbe.vision`,
    only asked when the rest is unsure or camera tags alone decide, :func:`needs_vision`)
    settles gameplay or not; ``other`` leaves it open. A source the camera tags make sure
    general without it stays so unless the answer is ``action`` (re-exports and phone clips
    carry the tags too, #958).

    ``every_source`` (``--vision-detect-all``, #1069): every source was shown to the vision
    model and had the HUD text check. It only settles sources (the decision without it
    keeps the HUD text only when :func:`needs_text` and the answer only when
    :func:`needs_vision` say so). With an answer other than ``other``: a source sure without the
    option stays as decided, except sure gameplay that the answer (not ``gameplay``) and the
    checked HUD text (fewer than :data:`TEXT_ANCHORS` places) both contradict: not gameplay
    (:func:`_no_game`; never the answer alone, #1479). With the screen-text cue instead of
    read text (Cutpoint lite), unsure gameplay. A source unsure without it is decided as
    there, with the answer. Without such an answer the source is decided as without
    ``every_source``."""
    if p.telemetry:
        return SourceDecision(
            p.path, p.duration, ACTION_CAM, False, "camera telemetry", None, speech, "telemetry"
        )
    every = every_source and p.vision in (V_GAMEPLAY, V_ACTION, V_CAMERA, V_SCREEN)
    if not every and (p.vision is None or not p.camera_marks):
        # the text checked only for --vision-detect-all counts only with its answer
        return _decide(_texted(p), speech)
    unseen = _unseen(p)
    plain = _decide(unseen, speech)
    quiet = plain if speech is None else _decide(unseen, None)
    if not every:
        return _answered(_texted(p), speech, plain, quiet)
    if _tags_stand(p, plain, quiet):
        return plain
    # it only settles: a sure decision without it stays, unless both see no game; without it
    # the answer counts only where needs_vision would have asked
    asked = p.frames >= MIN_FRAMES and _asks_vision(p, quiet)
    base = _answered(_texted(p) if asked else unseen, speech, plain, quiet)
    if not base.ambiguous:
        text = _text_count(p)
        doubted = p.vision != V_GAMEPLAY and text is not None and text < TEXT_ANCHORS
        if base.category == GAMEPLAY and doubted:  # the answer and the text see no game
            if p.hud_text is not None:  # read text only: never the lite cue (#1479)
                return _no_game(p, speech)
            score, why = _evidence(p)
            return SourceDecision(
                p.path, p.duration, GAMEPLAY, True, ", ".join(why), score, speech, None
            )
        return base
    return _decide(p, speech)


def _no_game(p: SourceProbe, speech: float | None) -> SourceDecision:
    """The decision of ``p`` (``--vision-detect-all``) whose vision answer (not ``gameplay``)
    and HUD text both see no game: as any other source the answer says is no game (action,
    general or talk, :func:`_decide`), decided by ``vision + HUD text`` where the answer
    decided it (#1479)."""
    found = _decide(p, speech)
    if found.decided_by != "vision":
        return found
    return replace(found, decided_by="vision + HUD text")


def _decide(p: SourceProbe, speech: float | None) -> SourceDecision:
    """The decision of ``p`` (no telemetry) as it stands: the HUD text, the screen-text cue
    and the vision answer counted as given (see :func:`_source`)."""
    score, why = _evidence(p)
    seen = p.vision if p.vision in (V_GAMEPLAY, V_ACTION, V_CAMERA, V_SCREEN) else None
    if (score >= GAMEPLAY_MIN) if seen is None else seen == V_GAMEPLAY:
        ambiguous = seen is None and (
            score < GAMEPLAY_SURE or _overlay_alone(p) or _text_alone(p) or _cue_lifted(p)
        )
        decided = None if ambiguous else "vision" if seen else _gameplay_evidence(p)
        return SourceDecision(
            p.path, p.duration, GAMEPLAY, ambiguous, ", ".join(why), score, speech, decided
        )
    if speech is not None and speech >= TALK_BAND and p.duration >= TALK_MIN_S:
        why = [f"speech {_pct(speech)} of {p.duration / 60:.0f} min", *why]
        # partial HUD evidence (not a still picture) keeps a talky game stream unsure, unless
        # the vision model saw no game
        part_hud = (
            seen is None
            and p.hud_static is not None
            and p.hud_static >= HUD_FULL / 4
            and not (p.static_share is not None and p.static_share > STILL_SHARE)
        )
        ambiguous = speech < TALK_SPEECH or part_hud
        return SourceDecision(
            p.path,
            p.duration,
            TALK,
            ambiguous,
            ", ".join(why),
            score,
            speech,
            None if ambiguous else "speech",
        )
    if speech is not None:
        why.append(f"speech {_pct(speech)}")
    reason = ", ".join(why) or "no gameplay signs"
    if seen == V_ACTION:
        return SourceDecision(p.path, p.duration, ACTION, False, reason, score, speech, "vision")
    ambiguous = seen is None and score >= GENERAL_SURE
    decided = None if ambiguous else "vision" if seen else _general_evidence(p)
    return SourceDecision(p.path, p.duration, GENERAL, ambiguous, reason, score, speech, decided)


def decide(
    probes: Sequence[SourceProbe],
    speech: Mapping[str, float] | None = None,
    every_source: bool = False,
) -> Detection:
    """The project category of ``probes`` (``speech``: coverage per source path, None before
    transcription), by duration-weighted majority in two stages, so the speech coverage can
    only turn general or action into talk: first action cam (telemetry in at least
    :data:`TELEMETRY_SHARE` of the footage), gameplay or other; then, for other, talk,
    action or general. The project is ambiguous when ambiguous sources make up at least half of the
    winning category. ``every_source``: the probes are ``--vision-detect-all``'s (:func:`_source`).
    """
    if not probes:
        raise ValueError("no sources to detect")
    srcs = [
        replace(
            _source(p, None if speech is None else speech.get(p.path), every_source),
            vision_check=p.vision_check,
        )
        for p in probes
    ]
    total = sum(max(s.duration, 1e-3) for s in srcs)

    def share(cats: Sequence[str], among: Sequence[SourceDecision] = srcs) -> float:
        return sum(max(s.duration, 1e-3) for s in among if s.category in cats) / total

    tel = share((ACTION_CAM,))
    if tel >= TELEMETRY_SHARE:
        cat = ACTION_CAM
    else:  # the largest group; a tie goes to other, then gameplay
        groups = [(share((TALK, GENERAL, ACTION)), 2, GENERAL), (share((GAMEPLAY,)), 1, GAMEPLAY)]
        cat = max([*groups, (tel, 0, ACTION_CAM)])[2]
        # talk against the rest, then action against general; a tie goes to general
        if cat == GENERAL:
            if share((TALK,)) > share((GENERAL, ACTION)):
                cat = TALK
            elif share((ACTION,)) > share((GENERAL,)):
                cat = ACTION
    winners = [s for s in srcs if s.category == cat]
    won = sum(max(s.duration, 1e-3) for s in winners)
    unsure = sum(max(s.duration, 1e-3) for s in winners if s.ambiguous)
    ambiguous = bool(won) and unsure >= won / 2
    scores = {c: round(share((c,)), 3) for c in CATEGORIES}
    same = (GENERAL, ACTION) if cat in (GENERAL, ACTION) else (cat,)  # one style: no disagreement
    minority = 1.0 - share(same)
    disagree = [s.path for s in srcs if s.category not in same] if minority > DISAGREE_SHARE else []
    best = max(winners, key=lambda s: s.duration)
    reason = best.reason
    if len(srcs) > 1:
        reason = f"{_pct(share((cat,)))} of the footage; {reason}"
    # a general or action source long enough for talk and not transcribed yet: talk is still open
    pending = cat in (GENERAL, ACTION) and any(
        s.category in (GENERAL, ACTION) and s.speech is None and s.duration >= TALK_MIN_S
        for s in srcs
    )
    if pending:
        reason += "; talk is checked after transcription"
    suggest = None
    if cat == GAMEPLAY:
        spoken = [s for s in winners if s.speech is not None]
        talk_s = sum(s.duration for s in spoken if (s.speech or 0) >= TALK_SPEECH)
        if spoken and talk_s >= sum(s.duration for s in winners) / 2:
            suggest = "commentary"
    weight: dict[str, float] = {}
    for s in winners:
        if s.decided_by and not ambiguous:
            weight[s.decided_by] = weight.get(s.decided_by, 0.0) + max(s.duration, 1e-3)
    return Detection(
        cat,
        ambiguous,
        reason,
        scores,
        srcs,
        pending=pending,
        disagree=disagree,
        suggest=suggest,
        decided_by=sorted(weight, key=lambda k: -weight[k]),
        every_source=every_source,
        vision_missing=[p.path for p in probes if _answer_mattered(p)],
    )


def _answer_mattered(p: SourceProbe) -> bool:
    """Whether ``p`` needed the vision check, got no answer (:func:`check_missing`) and the
    answer may have changed its category or style. The line: only a source that the rest
    leaves unsure without the answer and the speech (gameplay or not, talk or not) counts; a
    source that camera tags alone make sure General is left out, as the answer could only
    make it Action, which has the same style, and so is a sure source that only
    ``--vision-detect-all`` asked about (its ``vision_check`` record still says so)."""
    if p.telemetry or not check_missing(p.vision_check):
        return False
    return _decide(_unseen(p), None).ambiguous


def disagreeing(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The sources of a ``detection`` record (:meth:`Detection.record`) whose category is not
    the project's, when the others make up more than :data:`DISAGREE_SHARE` of the footage (as
    :attr:`Detection.disagree`), else none."""
    cat = record.get("category")
    scores = record.get("scores")
    same = (GENERAL, ACTION) if cat in (GENERAL, ACTION) else (cat,)
    share = None
    if isinstance(scores, Mapping):
        # an old record has no ``action`` score: a missing partner counts as 0
        vals = [scores.get(c, None if c == cat else 0.0) for c in same]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            share = sum(vals)
    if (
        not isinstance(share, (int, float))
        or isinstance(share, bool)
        or 1.0 - share <= DISAGREE_SHARE
    ):
        return []
    srcs = record.get("sources")
    if not isinstance(srcs, list):
        return []
    return [s for s in srcs if isinstance(s, dict) and s.get("category") not in same]


def label(category: str) -> str:
    """Display name of a category (``Action cam``, ``Action``, ``Gameplay``, ``Talk``, ``General``)."""
    return category.replace("-", " ").capitalize()


def fallback_label(det: Detection) -> str:
    """Display name of the category whose style an ambiguous ``det`` uses
    (:func:`choose_style`): its best guess's, or General's."""
    from cutpoint.styles import auto_fallback_category  # noqa: PLC0415

    return label(auto_fallback_category(det.category))


def detect(
    sources: Sequence[Path],
    vision: bool | None = None,
    ollama_url: str | None = None,
    ollama_model: str | None = None,
    *,
    shared: FootageVision | None = None,
    context: str | None = None,
    every_source: bool = False,
) -> tuple[list[SourceProbe], Detection]:
    """Probe ``sources`` (:func:`probe_source`, cached) and decide without the speech
    coverage (talk is then pending, see :attr:`Detection.pending`).

    ``vision``, ``ollama_url``, ``ollama_model``, ``context`` and ``every_source`` as for
    :func:`footage_vision`; ``shared`` is a :class:`FootageVision` of the caller (the other
    arguments are ignored) so that two detections of a run ask one client; the model is freed
    after each detection.
    """
    logger.info("Detecting the footage category of %d source(s)", len(sources))
    if shared is not None:
        probes = probe_sources(sources, shared)
        shared.close()
        every = shared.every_source
    else:
        with footage_vision(vision, ollama_url, ollama_model, context, every_source) as fv:
            probes = probe_sources(sources, fv)
        every = fv is not None and fv.every_source
    return probes, decide(probes, every_source=every)


def choose_style(det: Detection, emphasis: str) -> tuple[str, str | None]:
    """``(style, fallback used)``: the style of ``det``'s category and ``emphasis``
    (:func:`cutpoint.styles.resolve_auto`); when the detection is ambiguous, the style of
    :func:`cutpoint.styles.auto_fallback` (also returned as the second item)."""
    from cutpoint.styles import auto_fallback, resolve_auto  # noqa: PLC0415

    if det.ambiguous:
        name = auto_fallback(emphasis, det.category)
        return name, name
    return resolve_auto(det.category, emphasis), None


def source_speech(
    sources: Sequence[Path], parts: Sequence[tuple[Path, float, Sequence[Mapping[str, Any]]]]
) -> dict[str, float]:
    """Speech coverage per source path of ``parts`` (``(source, seconds analysed, transcript
    segments)``; a source with recovered parts has several)."""
    out = {}
    for src in sources:
        mine = [(d, segs) for s, d, segs in parts if s == src]
        segments = [seg for _, segs in mine for seg in segs]
        out[str(src)] = round(speech_coverage(segments, sum(d for d, _ in mine)), 3)
    return out


def warn(det: Detection, style: str, fallback: str | None) -> None:
    """Log the decision (``style: gaming (Gameplay: static HUD 0.9%)``), with the
    ``--json`` warnings ``style_ambiguous``, ``style_sources_disagree`` and
    ``vision_check_missing`` (:func:`warn_vision_missing`)."""
    from cutpoint import jsonout  # noqa: PLC0415

    logger.info("style: %s (%s: %s)", style, label(det.category), det.reason)
    if fallback is not None:
        unsure = [s.path for s in det.sources if s.ambiguous]
        message = (
            f"The footage category is not clear ({label(det.category)}?: {det.reason}); "
            f"using the {fallback_label(det)} style ({fallback}). Give --style to choose one"
        )
        logger.warning("%s", message)
        jsonout.warn("style_ambiguous", message, unsure)
    if det.disagree:
        cats = sorted({s.category for s in det.sources if s.path in det.disagree})
        message = (
            f"{len(det.disagree)} source(s) look like {', '.join(map(label, cats))}, not "
            f"{label(det.category)}; the project uses one style ({style}). Analyze them "
            "apart, or give --style"
        )
        logger.warning("%s", message)
        jsonout.warn("style_sources_disagree", message, det.disagree)
    if det.suggest:
        logger.info(
            "Speech covers most of this gameplay: --style %s keeps whole talking points",
            det.suggest,
        )
    warn_vision_missing(det)


def warn_vision_missing(det: Detection) -> None:
    """One WARNING and the ``--json`` warning ``vision_check_missing`` when sources were
    decided without a vision answer that may have changed their category or style
    (:attr:`Detection.vision_missing`): it names them, why and what to do."""
    from cutpoint import jsonout  # noqa: PLC0415

    missing = [s for s in det.sources if s.path in det.vision_missing]
    if not missing:
        return
    whys = list(dict.fromkeys(str((s.vision_check or {})["why_not"]) for s in missing))
    names = ", ".join(Path(s.path).name for s in missing)
    message = (
        f"The footage category of {len(missing)} source(s) ({names}) was decided without the "
        f"vision check it needed: {'; '.join(VC_MISSING[w] for w in whys)}. "
        '--no-vision-detect (or "vision_detect": false in config.json) turns the footage check '
        "off; --style chooses a style"
    )
    logger.warning("%s", message)
    jsonout.warn("vision_check_missing", message, [s.path for s in missing])
