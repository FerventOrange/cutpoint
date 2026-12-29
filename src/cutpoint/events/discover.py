"""Game-agnostic HUD region discovery for the OCR layer.

``cutpoint events --discover-regions`` (or automatically when a game has no preset)
samples short bursts of frames spread across the game's sources, runs
full-frame RapidOCR on each and finds where text *repeatedly appears and
changes*:

* Frames are taken in bursts (default 40 bursts x 4 frames, 1.5 s apart), so
  "changes over time" can be measured where it matters: within seconds, as a
  kill feed or a banner does, not across minutes.
* Menu / scoreboard frames are dropped (:func:`gameplay_frames`): text spread
  over most of the screen centre, or far more text boxes than the source
  usually shows. A busy HUD (many boxes along the edges, in every frame) stays.
* Every text box is rasterised onto a coarse grid (1920x1080 reference, 24 px
  cells; on a smaller picture inside black bars, cells of its scale from its corner, #1571).
  Per cell: how often text is there (occupancy) and how often its text
  differs between consecutive frames of a burst (change rate). Cells with
  frequent static text (ammo labels, minimap letters) are ignored.
* Connected groups of "dynamic" cells become regions, classified from the
  boxes inside them:
    - ``feed``: stacked lines (2+ rows per frame) near a screen edge or corner,
      fewer than :data:`FEED_SCORE_ROWS` of them a "+" number alone, grown up
      and down by rows that continue it at its row pitch but show too rarely to be
      dynamic (:func:`_grow_feed`, up to twice its height);
        - icon feeds: such a region whose lines are often icon kill lines (two names
          split by an icon gap, :func:`_icon_lines`) is a feed even with one row at a
          time and few names that repeat (no readout either); the preset then gets
          ``"feed": {"row_notices": true}``, so its rows that are no kills are read as
          notices;
        - the end new rows appear at: when a burst's new lines show above the lines read
          before it (:func:`feed_newest`), the preset gets ``"feed": {"newest": "top"}``;
          else the bottom row is read as the newest;
    - ``popup``: such lines, but :data:`FEED_SCORE_ROWS` of them a "+" number
      alone (score popups: a value over a label, "+10" / "CRATE OPENED"); not read unless the
      vision model labels it ``player_popup``, and no extra notice comes from inside them;
    - ``banner``: large text (>= 3.4% of the frame height) near the centre that
      appears briefly;
    - ``notice``: other centred text lines (objective messages, hints);
    - ``dynamic``: anything else (reported, OCR'd with the generic vocabulary).
* Small numbers that hold still within a burst and change between bursts (a round score, a
  counter) become up to 2 ``score`` proposals on their own, wherever they are, also inside a
  readout (:func:`score_proposals`); their regions are read in full at 2.5x, once a second
  (:func:`score_region`). For a game with a preset without a ``score`` region they are only
  listed under ``suggested_regions``.
* Text that keeps appearing outside every covered region (the discovered ones and
  the big-text region, or an existing preset's regions) but too rarely for its
  cells to count as dynamic becomes up to 2 extra ``notice`` regions
  (:func:`notice_proposals`; ``extra_notice``, ``extra_notice2``, marked
  ``"origin": "outside"``): it must recur at a fixed screen anchor (left edge,
  right edge or centre) in 3+ bursts, and not as one or two texts that come back
  burst after burst and stay on screen (a label) or a few short readouts (a gauge). A
  new preset gets them with the rest; for a game with a preset they are only listed
  under ``suggested_regions`` in the proposal, to be copied into the preset by hand,
  and its own outside regions count against the 2.

A ``feed`` needs a score of at least :data:`MIN_REGION_SCORE`, and a group of text whose rows
change text height (chat over a battle log) is cut into one proposal per style
(:func:`_style_split`). Then the shared vision model labels each proposal
(:mod:`cutpoint.events.feed_labels`, :func:`apply_labels`): a ``kill_feed`` proposal is the
feed region, a ``player_popup`` one a ``player_popup`` region (the player's own score and kill
popup, whose kill lines are the player's kills); without a model the rules alone decide.

The proposal is written as a preset JSON (see :mod:`cutpoint.events.regions`)
plus ``discovery/overlay.jpg`` (mean frame, dynamic-text heat map, proposed
rectangles) and the sampled frames as JPEGs, so the result can be checked by eye
and edited.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import logging
import re
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from cutpoint import cache, folders
from cutpoint.errors import FFmpegError
from cutpoint.events.common import Source
from cutpoint.events.feed_parser import ICON_PAIR_GAP
from cutpoint.events.picture import (
    FULL,
    Picture,
    cached_picture,
    frame_picture,
    small,
    source_picture,
)
from cutpoint.events.regions import (
    REF_H,
    REF_VERSION,
    REF_W,
    Region,
    bigtext_region,
    guard_entry,
    guard_regions,
    is_ref_aspect,
    ref_map,
    source_tag,
)
from cutpoint.events.styles import (
    STYLE_MIN_ROWS,
    STYLE_ROW,
    kept_rows,
    row_size,
    style_bands,
)
from cutpoint.events.text import alnum_words, notice_letters
from cutpoint.ffmpeg_utils import grab_images, probe
from cutpoint.imageio import read_image, write_jpeg

logger = logging.getLogger(__name__)

CELL = 24  # reference pixels per grid cell (on a 16:9 frame; :class:`Grid`)
GW, GH = REF_W // CELL, REF_H // CELL  # the 16:9 grid's size (:data:`GRID`)
MENU_CELL_W, MENU_CELL_H = REF_W // 8, REF_H // 6  # coarse 8 x 6 grid for the menu test
# Region kinds (cluster_regions): a region whose label variety is below READOUT_VARIETY or
# whose letter share is below READOUT_ALPHA is a readout (gauges, compass, ammo: labels fixed,
# numbers change). A side region (centre within SIDE_EDGE of the left or right edge) of small
# text (median height below SMALL_TEXT_H) with FEED_MIN_ROWS rows per frame on average is a
# feed; a centred region (centre within BANNER_CENTRE of the middle) of larger text is a
# banner, and one within NOTICE_CENTRE of the middle a notice. Rows count per ROW_BIN px of
# box centre height. Edges, middles, areas and text heights are those of the frames' picture
# (:mod:`cutpoint.events.picture`, #1533): text heights scale with its height in the reference
# (1 for 16:9 footage, which fills it), so a letterboxed or vertical picture is measured as a
# 16:9 frame would be. The grid (:class:`Grid`), the menu grid, row bins, slot widths, anchor
# tolerances and paddings follow the picture too (#1571): px limits are times its scale
# (:func:`_px`, exactly 1 on 16:9, so 16:9 footage is measured as before) and the grid counts its
# cells from its corner.
SMALL_TEXT_H = 0.034 * REF_H
READOUT_VARIETY = 0.15
READOUT_ALPHA = 0.45
FEED_MIN_ROWS = 1.3
SIDE_EDGE = 0.3
BANNER_CENTRE = 0.25
NOTICE_CENTRE = 0.2
ROW_BIN = 14
# Feed growth (_grow_feed): a feed's oldest rows show only when it is full, too rarely for
# their cells to count as dynamic. A row one pitch above or below the feed is added when
# text of the feed's height and x-span sits there in FEED_GROW_SHARE of the feed's frames
# (and FEED_GROW_BURSTS bursts) and varies (label variety >= FEED_GROW_VARIETY: no static
# label). A full feed is rare, so a row in fewer frames (FEED_GROW_MIN_FRAMES at least) is
# added too when its sightings differ (sighting variety >= FEED_GROW_VARIED: distinct
# normalised frame texts per burst; a static label seen in 2 bursts has 0.5) and at least
# FEED_GROW_FULL_SHARE of its frames show the full feed (an oldest row shows only then, a
# notice or chat line next to the feed any time). The feed grows to FEED_GROW_MAX times its
# height at most.
FEED_GROW_SHARE = 0.05
FEED_GROW_BURSTS = 2
FEED_GROW_VARIETY = READOUT_VARIETY  # the readout cut of cluster_regions
FEED_GROW_MIN_FRAMES = 2
FEED_GROW_VARIED = 0.75
FEED_GROW_FULL_SHARE = 0.5
FEED_GROW_MAX = 2.0
# A stack is no feed when FEED_SCORE_ROWS of its rows are a "+" number alone: a score
# popup stacks a value over a label ("+10" / "CRATE OPENED"), a feed's rows are names (a
# wrapped entry's tail such as "4-5)" or a crew count "2/3" has no sign). Measured: popups
# 0.42 and 0.47, feeds and every other stack 0.04 at most.
FEED_SCORE_ROWS = 0.3
_SCORE_RE = re.compile(r"\+\s?\d[\d,.]*")
# Icon kill lines ("name [weapon icon] name", no kill word): a line of two name-like boxes
# (_NAME_RE: one token, no ":" "%" "/" as in "FPS:106" or "3/4", half its letters and digits
# letters) split by a gap of FEED_ICON_GAP to FEED_ICON_GAP_MAX text heights. A side region
# of small text is a feed even with one row per frame and names that repeat (few players)
# when FEED_ICON_SHARE of its frames with text show such a line, in FEED_ICON_BURSTS bursts,
# with FEED_ICON_NAMES distinct names, FEED_ICON_BOTH of them on both sides of a line
# somewhere (players kill and die; a two-label HUD notice such as "Capture [icon] Alpha"
# keeps its verbs left and its targets right). Measured: R6 feeds 0.42 and 0.45 (6 and 10
# names, 2 of them on both sides), every other side region of R6, War Thunder, Destiny 2 and
# BF6 0.08 at most.
FEED_ICON_GAP = ICON_PAIR_GAP  # the OCR read's two-box test (feed_parser)
FEED_ICON_GAP_MAX = 8.0
FEED_ICON_SHARE = 0.3
FEED_ICON_BURSTS = 3
FEED_ICON_NAMES = 4
FEED_ICON_BOTH = 1
_NAME_RE = re.compile(r"[^\s:%/]+")
# The feed end new rows appear at (feed_newest, the preset's ``feed.newest``): in two frames of
# a burst, the lines of the later one that no line of the earlier one reads as (_same_text) are
# new. When every new line lies above every line read before, the pair votes "top"; below them,
# "bottom"; else (a line read anew in the middle, nothing read before) it does not vote. OCR
# noise reads a row anew at either end alike, so "top" needs FEED_NEWEST_VOTES votes and
# FEED_NEWEST_SHARE of them; else the feed is newest-at-bottom, as without the test. A "top"
# vote also needs the new top line no more than FEED_NEWEST_SLOT row pitches (a line height,
# for one line) above the earlier frame's top line: a new row takes the top row's place and
# pushes the others down, while the oldest row of a newest-at-bottom feed that OCR missed in
# one frame comes back a row above them. A row missed at the bottom gives "bottom" votes,
# which can only keep the default.
FEED_NEWEST_VOTES = 3
FEED_NEWEST_SHARE = 0.75
FEED_NEWEST_SLOT = 0.5
# Outside notices (notice_proposals): text that keeps appearing outside every covered region.
# A left-over box is NOTICE_MIN_H px to NOTICE_MAX_H of the frame height tall; text in
# NOTICE_STATIC_SHARE of its source's frames, or on NOTICE_STATIC_CELLS static cells, is a
# label. Boxes join into a line across a gap of NOTICE_JOIN_GAP text heights. Lines of
# different frames cluster at heights within NOTICE_H_TOL and an edge or centre within
# NOTICE_ANCHOR_PX; a cluster needs NOTICE_MIN_FRAMES frames and fewer than
# NOTICE_SCOREBOARD_SHARE of them with a box-count jump. Rectangles stacked within
# NOTICE_MERGE_GAP text heights and overlapping by NOTICE_MERGE_OVERLAP merge; they are padded
# NOTICE_PAD_Y px and NOTICE_PAD_X of the width, and dropped over NOTICE_MAX_AREA of the frame
# or NOTICE_MAX_LINES lines (heights, area and NOTICE_BIG_TEXT_H relative to the picture, as
# above). Text of NOTICE_BIG_TEXT_H px is detected at 0.6x. Two texts
# (lower-cased, digits left out) count as one when the shorter one, NOTICE_SAME_MIN characters
# or more, is part of the longer one or they match by NOTICE_SAME_RATIO (difflib ratio) with
# at most NOTICE_SAME_EDITS characters of the two unmatched: OCR misreads and cuts one text in
# many ways, while a fixed phrase with a different name is another text.
NOTICE_MIN_H = 10
NOTICE_MAX_H = 0.06
NOTICE_STATIC_SHARE = 0.45
NOTICE_STATIC_CELLS = 0.5
NOTICE_JOIN_GAP = 1.5
NOTICE_H_TOL = 0.25
NOTICE_ANCHOR_PX = 24
NOTICE_MIN_FRAMES = 3
NOTICE_SCOREBOARD_SHARE = 0.5
NOTICE_MERGE_GAP = 1.5
NOTICE_MERGE_OVERLAP = 0.5
NOTICE_PAD_Y = 12
NOTICE_PAD_X = 0.25
NOTICE_MAX_AREA = 0.06
NOTICE_MAX_LINES = 4
NOTICE_BIG_TEXT_H = 30
NOTICE_SAMPLES = 8
NOTICE_SAME_MIN = 4
NOTICE_SAME_RATIO = 0.8
NOTICE_SAME_EDITS = 3
NOTICE_BAND = 0.5 * NOTICE_MAX_H * REF_H  # cluster lookup band: half the tallest text

# Score readout (score_proposals): a small number that holds still and now and then steps, such
# as a round score or a counter. A box whose text is a number of 1 or 2 digits with at most one
# stray glyph on each side (an icon stuck to the digit; score_value), never a clock (":"), a
# share ("%") or a point pop-up ("+10"). Boxes cluster into slots by centre, within half of
# SCORE_SLOT_PX. A slot needs gameplay boxes in SCORE_MIN_BURSTS bursts, one value all through
# a burst in SCORE_STEADY_SHARE of them (a timer, ammo or a speed changes within the 4.5 s of a
# burst), at least 2 values over the bursts and none above SCORE_MAX_VALUE. At most
# SCORE_MAX_SLOTS (two sides) become "score" regions, read on every SCORE_EVERY-th frame at
# SCORE_UPSCALE x (a thin digit read in 27% of the seconds at 1x, 46% at 2.5x).
SCORE_SLOT_PX = 48
SCORE_MIN_BURSTS = 6
SCORE_STEADY_SHARE = 0.8
SCORE_MAX_VALUE = 30
SCORE_MAX_SLOTS = 2
SCORE_EVERY = 3
SCORE_UPSCALE = 2.5
_SCORE_VALUE_RE = re.compile(r"\D?(\d{1,2})\D?")
_SCORE_VALUE3_RE = re.compile(r"\D?(\d{1,3})\D?")  # an overlay scoreboard (#1069)
MINUTE_MARKS = ("'", "\u2032", "\u2019")  # ', prime, and the right quote OCR reads for it

# a feed needs this score at least, as a banner or notice does (a loadout box that changes a
# little scored 0.004 and was the only "feed", so it was kept as the best one)
MIN_REGION_SCORE = 0.02

# splitting a proposal whose rows differ in text style (stream chat above a battle log): the
# STYLE_* limits and the cut of :mod:`cutpoint.events.styles` (shared with the read, #1532)


@dataclass
class DiscoverParams:
    """Sampling and clustering parameters."""

    bursts: int = 40
    burst_frames: int = 4
    burst_step_s: float = 1.5
    width: int = 1280  # decode width for OCR (text >= ~12 px at 1080p stays legible)
    min_score: float = 0.5
    # menus/scoreboards (see gameplay_frames): at least menu_min_boxes boxes and either
    # box centres in >= menu_cover of the centre cells of the coarse menu grid, or
    # >= menu_jump x the source's median boxes per frame
    menu_min_boxes: int = 24
    menu_cover: float = 0.5
    menu_jump: float = 2.0
    static_occupancy: float = 0.45  # cells with text this often...
    static_change: float = 0.12  # ...and changing less than this are static HUD
    min_change: float = 0.2  # dynamic cell: changes in >= 20% of its occupied pairs
    min_hits: int = 3  # dynamic cell: text seen in >= this many bursts...
    min_burst_share: float = 0.08  # ...and in >= 8% of the gameplay bursts
    min_occupancy: float = 0.03  # ...and in >= 3% of the gameplay frames
    # outside notices (see notice_proposals): a cluster of text outside every covered
    # region needs notice_min_bursts bursts; at most notice_max_regions are proposed,
    # counting the preset's own outside regions (0: off).
    # 3 bursts, not 2: world text (signs, name tags) lands within a text height of an
    # earlier sighting in some second burst by chance; in three, rarely
    notice_min_bursts: int = 3
    notice_max_regions: int = 2
    # a cluster whose lines are, for notice_steady_share of them, one or two texts (OCR
    # variants count as one) is a label when it shows in more than notice_steady_bursts
    # bursts per text (a map name, a lobby line, a gauge label; a notice with two messages
    # in 3 or 4 bursts stays) and in notice_steady_frames of the frames of those bursts (a
    # notice that recurs for a frame or so stays); stacked lines merged into one notice
    # are dropped when labels and gauges make up notice_steady_share of them
    notice_steady_share: float = 0.8
    notice_steady_bursts: float = 2.0
    notice_steady_frames: float = 0.3
    # ...and a gauge when notice_readout_share of its lines are readouts (at most
    # notice_readout_chars letters and digits, with a digit or mixed case: "RPM2100",
    # "ALTft"; plain words in any case, such as role names, are no readouts) of at most
    # notice_readout_texts texts with digits left out (a column of short names has more)
    notice_readout_chars: int = 8
    notice_readout_share: float = 0.5
    notice_readout_texts: int = 4


# --------------------------------------------------------------------------- sampling


def _burst_frames(path: Path, t: float, n: int, step: float, width: int) -> list[np.ndarray]:
    """Decode ``n`` frames ``step`` s apart from ``t`` as BGR arrays (width ``width``)."""
    import cv2  # noqa: PLC0415

    try:
        jpegs = grab_images(
            path, t, count=n, duration=n * step, fps=f"1/{step}", width=width, quality=3
        )
    except FFmpegError:
        return []
    frames = []
    for jpg in jpegs:
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            frames.append(img)
    return frames


# A frame that is not 16:9 is decoded so that its picture (:mod:`cutpoint.events.picture`) is
# DECODE_PICTURE_H px high (the height of a 16:9 frame decoded DiscoverParams.width wide), never
# lower than that width gives it, and read cropped to that picture: a 21:9 picture's text gets
# the pixels 16:9 text gets, a 9:16 frame's black bars are not read (#1592). The picture's
# longer side stays within DECODE_MAX_PICTURE (the OCR detection scales a longer image down,
# see ocr_engine) and the frame's within DECODE_MAX_SIDE (a thin strip of a picture), unless
# the width alone gives more. DECODE_VERSION is in the OCR records read so (``decode_v``); a
# record without it was read whole, that width wide, and stays valid while that is still the
# plan (16:9, a 4:3 frame without bars, a picture not found), else it is read again.
DECODE_VERSION = 1
DECODE_PICTURE_H = 720
DECODE_MAX_PICTURE = 2000
DECODE_MAX_SIDE = 3840
DECODE_WHOLE_TOL = 8  # reference px a found picture may differ from its whole frame by


@dataclass(frozen=True)
class _Plan:
    """How a source's burst frames are decoded and read (:func:`_decode_plan`): ``width`` wide,
    cropped to ``pic`` (None: whole), records marked ``decode_v`` (None: as before #1592)."""

    width: int
    pic: Picture | None = None
    decode_v: int | None = None


def _whole(pic: Picture, size: tuple[int, int]) -> bool:
    """Whether ``pic`` is the whole ``size`` frame, within :data:`DECODE_WHOLE_TOL` (a picture
    is found on small frames, whose rounded height moves its edges a few px)."""
    f = frame_picture(*size)
    return (
        pic.x <= f.x + DECODE_WHOLE_TOL
        and pic.y <= f.y + DECODE_WHOLE_TOL
        and pic.x + pic.w >= f.x + f.w - DECODE_WHOLE_TOL
        and pic.y + pic.h >= f.y + f.h - DECODE_WHOLE_TOL
    )


def _decode_plan(src: Source, width: int) -> _Plan:
    """How ``src``'s burst frames are decoded and read (#1592).

    A 16:9 frame, one whose size or picture is not known (the probe fails or too few frames
    show it, :func:`~cutpoint.events.picture.source_picture`) and one without bars that
    ``width`` already gives :data:`DECODE_PICTURE_H` px are decoded ``width`` wide and read
    whole, as before; any other so that its picture is :data:`DECODE_PICTURE_H` px high (never
    fewer than ``width`` gives it; within :data:`DECODE_MAX_PICTURE` and
    :data:`DECODE_MAX_SIDE`), read cropped to it when it has bars."""
    before = _Plan(width)
    try:
        info = probe(src.io_path)
    except (FFmpegError, OSError) as err:
        logger.debug("%s: no frame size for the discovery decode: %s", src.name, err)
        return before
    size = info.width, info.height
    if min(size) <= 0 or is_ref_aspect(*size):
        return before
    pic = source_picture(src, size)
    if cached_picture(src) is None:  # not found (too few frames) or not cached: as before
        return before
    m = ref_map(*size)
    pw, ph = pic.w * m.to_px_x, pic.h * m.to_px_y  # the picture in source px
    was = width / size[0]  # the scale of the decode before #1592
    want = min(DECODE_PICTURE_H / ph, DECODE_MAX_PICTURE / max(pw, ph), DECODE_MAX_SIDE / max(size))
    whole = _whole(pic, size)
    if whole and want <= was:
        return before
    w = width if want <= was else max(2, 2 * round(size[0] * want / 2))
    return _Plan(w, None if whole else pic, DECODE_VERSION)


def _crop(img: np.ndarray, pic: Picture) -> tuple[np.ndarray, int, int]:
    """``img`` cropped to the picture ``pic`` (reference px) it shows, and the crop's left and
    top in ``img`` px; the whole frame when the crop would be empty."""
    h, w = img.shape[:2]
    m = ref_map(w, h)
    x0, x1 = max(0, int(m.px_x(pic.x))), min(w, int(np.ceil(m.px_x(pic.x + pic.w))))
    y0, y1 = max(0, int(m.px_y(pic.y))), min(h, int(np.ceil(m.px_y(pic.y + pic.h))))
    if x1 <= x0 or y1 <= y0:
        return img, 0, 0
    return img[y0:y1, x0:x1], x0, y0


def _saved(img: np.ndarray, width: int) -> np.ndarray:
    """``img`` as its frame is saved: at most ``width`` wide, the size later steps read it at
    before #1592 (the hint maps and labels send these frames to a vision model)."""
    import cv2  # noqa: PLC0415

    h, w = img.shape[:2]
    if w <= width:
        return img
    return cv2.resize(img, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


def plan_bursts(sources: list[Source], n: int) -> list[tuple[Source, float]]:
    """``n`` burst start times spread over all sources in proportion to duration."""
    total = sum(max(0.0, s.duration) for s in sources)
    if total <= 0:
        return []
    out = []
    for k in range(n):
        pos = (k + 0.5) / n * total
        for s in sources:
            if pos <= s.duration:
                lo, hi = 0.01 * s.duration, 0.99 * s.duration - 8
                out.append((s, float(np.clip(pos, lo, max(lo, hi)))))
                break
            pos -= s.duration
    return out


# --------------------------------------------------------------------------- OCR


def read_ocr_samples(path: Path) -> list[dict[str, Any]]:
    """The OCR'd burst frames cached in ``path`` (``discovery/<game>/ocr.jsonl``).

    Each record: ``{id, source, src_key, t, burst, k, frame, ref_v, boxes}``; ``source`` is
    the file name and ``src_key`` tells files of one name apart (the file name and
    the source's cache key, see :func:`_src`); a frame decoded and read to its picture
    (:func:`_decode_plan`) also has ``decode_v`` (:data:`DECODE_VERSION`). A box is
    ``{x0, y0, x1, y1, text, score}`` in reference pixels. Unreadable lines are
    skipped; a missing file gives ``[]``.
    """
    out: dict[Any, dict[str, Any]] = {}  # a frame read again replaces its earlier record
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and "id" in rec:
                out[rec["id"]] = rec
    return list(out.values())


def _src(f: dict[str, Any]) -> str:
    """The source an OCR record belongs to, for grouping per source: its ``src_key``
    (``<file name>~<cache key>``), so two files of one name in different folders stay
    apart (#817). A record without one (written between #815 and #828) has it as its id's
    prefix (``<src_key>@<time>``, see :func:`_ocr_frames`); a record whose id has no
    ``@`` (frame records of the OCR layer, :func:`~cutpoint.events.menu_rules.menu_rules`)
    is grouped by its ``source``."""
    key = f.get("src_key")
    if not key:
        fid = str(f.get("id", ""))
        key = fid.rsplit("@", 1)[0] if "@" in fid else f.get("source")
    return str(key)


def _picture(f: dict[str, Any]) -> Picture:
    """The picture an OCR record's frame shows (``picture``, set by :func:`_add_pictures` for a
    frame that is not 16:9); :data:`~cutpoint.events.picture.FULL` without one."""
    return Picture.from_key(f.get("picture"))


def _common_picture(pics: Iterable[Picture]) -> Picture:
    """The most common of ``pics`` (the first seen on a tie), the pictures of the frames a
    region was found in: one found in the frames of sources of different sizes is measured
    against it. FULL without any."""
    counts = Counter(pics)
    return counts.most_common(1)[0][0] if counts else FULL


def _picture_note(pic: Picture) -> dict[str, Any]:
    """A proposal's ``evidence`` entry of the picture it was measured against: none for
    :data:`~cutpoint.events.picture.FULL` (16:9 proposals stay as they were)."""
    return {} if pic == FULL else {"picture": pic.key()}


def _px(v: int, pic: Picture) -> int:
    """A limit of ``v`` reference px on a 16:9 frame, on the picture ``pic``: times its scale,
    rounded (``v`` itself at scale 1, so 16:9 footage keeps its values and types, #1571)."""
    return v if pic.scale == 1 else max(1, round(v * pic.scale))


def _pxf(v: float, pic: Picture) -> float:
    """:func:`_px` unrounded, for comparisons and bins."""
    return v if pic.scale == 1 else v * pic.scale


@dataclass(frozen=True)
class Grid:
    """The dynamic-text grid of a discovery (#1571): cells of :data:`CELL` px times the scale of
    the picture most of its gameplay frames show (:func:`grid_of`), counted from that picture's
    corner (``ox``, ``oy``: the corner modulo a cell, so the grid still covers the whole
    reference). A 16:9 majority keeps the 24 px grid from 0,0."""

    cell: int = CELL
    ox: int = 0
    oy: int = 0

    @property
    def gw(self) -> int:
        return -(-(REF_W - self.ox) // self.cell)

    @property
    def gh(self) -> int:
        return -(-(REF_H - self.oy) // self.cell)

    def x(self, gx: int) -> int:
        """The left edge of grid column ``gx`` in reference px."""
        return self.ox + gx * self.cell

    def y(self, gy: int) -> int:
        """The top edge of grid row ``gy`` in reference px."""
        return self.oy + gy * self.cell

    def col(self, x: float) -> int:
        """The column reference x lies in (floor)."""
        return int((x - self.ox) // self.cell)

    def row(self, y: float) -> int:
        """The row reference y lies in (floor)."""
        return int((y - self.oy) // self.cell)

    def col_end(self, x: float) -> int:
        """The first column right of reference x (ceil): a rectangle ending at x ends there."""
        return -int((self.ox - x) // self.cell)

    def row_end(self, y: float) -> int:
        """The first row below reference y (ceil)."""
        return -int((self.oy - y) // self.cell)


GRID = Grid()  # 16:9 footage's


def grid_of(frames: Iterable[dict[str, Any]]) -> Grid:
    """The :class:`Grid` of ``frames`` (a run's gameplay frames): that of their most common
    picture (:func:`_common_picture`)."""
    pic = _common_picture(_picture(f) for f in frames)
    if pic == FULL:
        return GRID
    cell = _px(CELL, pic)
    return Grid(cell, pic.x % cell, pic.y % cell)


def boxes_in(frame: dict[str, Any], x: int, y: int, w: int, h: int) -> list[dict[str, Any]]:
    """Text boxes of an OCR'd ``frame`` whose centre lies in the rectangle
    (reference pixels)."""
    return [
        b
        for b in frame["boxes"]
        if x <= (b["x0"] + b["x1"]) / 2 <= x + w and y <= (b["y0"] + b["y1"]) / 2 <= y + h
    ]


def _source_tag(src: Source) -> str:
    """Short digest of the source's path, size and mtime, like the key of
    :func:`cutpoint.cache.source_dir` (:func:`~cutpoint.events.regions.source_tag`)."""
    return source_tag(src.path, src.io_path)


def src_key(src: Source) -> str:
    """The ``src_key`` of the source's OCR records (see :func:`_src`)."""
    return f"{src.name}~{_source_tag(src)}"


def _frame_name(source: str, t: float) -> str:
    """The JPEG name of a burst frame: from its source and time, so that no other burst
    plan writes a frame over a cached record's picture."""
    return hashlib.sha1(f"{source}@{t:.2f}".encode()).hexdigest()[:16] + ".jpg"


def other_aspect(path: Path) -> bool:
    """Whether the saved frame at ``path`` is not 16:9
    (:func:`~cutpoint.events.regions.is_ref_aspect`); an unreadable one counts as 16:9."""
    img = read_image(path)
    return img is not None and not is_ref_aspect(img.shape[1], img.shape[0])


def _ocr_frames(
    bursts: list[tuple[Source, float]],
    params: DiscoverParams,
    frame_dir: Path,
    cache_path: Path,
    on_frame: Callable[[int, int], None] | None = None,
    make_engine: Callable[[], Any] | None = None,
) -> list[dict[str, Any]]:
    """OCR every burst frame (cached in ``cache_path`` as JSON lines); ``on_frame`` is
    called with (frames done, frames planned) after each frame and each burst.
    ``make_engine`` gives the engine of the run (#1085 A707), an ``OcrEngine(lanes=1,
    rec_batch=1)`` as below; None: one of its own."""

    from cutpoint.events.ocr_engine import OcrEngine  # noqa: PLC0415

    done = {rec["id"]: rec for rec in read_ocr_samples(cache_path)}
    total = len(bursts) * params.burst_frames
    report = on_frame or (lambda _done, _total: None)
    engine = None
    out: list[dict[str, Any]] = []
    fh = None
    # a frame's id is its source and time; bursts overlap on a short source, so a time
    # taken by an earlier frame gets the burst and frame number too (unique and stable)
    # the source's cache key (path, size, mtime; see cache.source_dir) is in the id, so two
    # files of one name in different folders (or a file that changed) never share one (#794)
    seen: set[str] = set()
    plan_ids = []
    src_keys = []  # per burst: the record's src_key, the id's prefix (see _src)
    for bi, (src, t) in enumerate(bursts):
        ids = []
        skey = src_key(src)
        src_keys.append(skey)
        for k in range(params.burst_frames):
            fid = f"{skey}@{t + k * params.burst_step_s:.1f}"
            fid = f"{fid}#{bi}.{k}" if fid in seen else fid
            seen.add(fid)
            ids.append(fid)
        plan_ids.append(ids)

    wide: dict[str, bool] = {}  # src_key: its saved frames are not 16:9 (other_aspect)
    plans: dict[str, _Plan] = {}  # src_key: its _decode_plan

    def plan(bi: int) -> _Plan:
        """The decode plan of burst ``bi``'s source, made once (#1592)."""
        if src_keys[bi] not in plans:
            plans[src_keys[bi]] = _decode_plan(bursts[bi][0], params.width)
        return plans[src_keys[bi]]

    def cached(bi: int, k: int) -> dict[str, Any] | None:
        """The cached record of this frame: same id and time (an older cache can hold
        another burst's frame under a shared id), in this run's burst, and its JPEG still
        there. Every hit gets this source's ``src_key``."""
        fid, t = plan_ids[bi][k], bursts[bi][1] + k * params.burst_step_s
        rec = done.get(fid)
        if rec is None or rec.get("t") != round(t, 2):
            return None
        name = rec.get("frame")
        if not isinstance(name, str) or not (frame_dir / name).is_file():
            return None
        ok = rec.get("ref_v") == REF_VERSION
        if not ok or rec.get("decode_v") != DECODE_VERSION:
            skey = src_keys[bi]  # a source's frames share one aspect: one image read for it
            if skey not in wide:
                wide[skey] = other_aspect(frame_dir / name)
            if wide[skey] and not ok:
                return None  # boxes of another frame mapping (REF_VERSION): read again
            if wide[skey] and rec.get("decode_v") != plan(bi).decode_v:
                return None  # read under another decode than this run's (#1592): read again
        return rec | {"src_key": src_keys[bi], "burst": bi, "k": k}

    # failed before the first frame is saved: no empty frames/ (or empty ocr.jsonl) left
    # behind; the cache is opened on the first record and closed before output_dir cleans up
    with folders.output_dir(frame_dir), ExitStack() as stack:
        for bi, (src, t) in enumerate(bursts):
            ids = plan_ids[bi]
            hits = [cached(bi, k) for k in range(len(ids))]
            if all(h is not None for h in hits):
                out += [h for h in hits if h is not None]
                report((bi + 1) * params.burst_frames, total)
                continue
            how = plan(bi)
            frames = _burst_frames(
                src.io_path, t, params.burst_frames, params.burst_step_s, how.width
            )
            for k, img in enumerate(frames):
                fid, hit = ids[k], hits[k]
                if hit is not None:
                    out.append(hit)
                    continue
                if engine is None:  # only once a frame needs reading
                    # full frames, one at a time: all the threads on one engine. A frame has
                    # many boxes of very different widths: recognised one at a time, none is
                    # padded to the widest of a batch, which made first-run discovery about
                    # 22% faster on 5 test clips (#443)
                    engine = make_engine() if make_engine else OcrEngine(lanes=1, rec_batch=1)
                m = ref_map(img.shape[1], img.shape[0])
                read, cx, cy = _crop(img, how.pic) if how.pic is not None else (img, 0, 0)
                items = engine(read, params.min_score)
                boxes = []
                for box, text, score in items:
                    xs = [m.ref_x(p[0] + cx) for p in box]
                    ys = [m.ref_y(p[1] + cy) for p in box]
                    boxes.append(
                        {
                            "x0": round(min(xs)),
                            "y0": round(min(ys)),
                            "x1": round(max(xs)),
                            "y1": round(max(ys)),
                            "text": text,
                            "score": round(score, 3),
                        }
                    )
                fname = _frame_name(str(src.path), t + k * params.burst_step_s)
                write_jpeg(frame_dir / fname, _saved(img, params.width), 80)
                rec = {
                    "id": fid,
                    "source": src.name,
                    "src_key": src_keys[bi],
                    "t": round(t + k * params.burst_step_s, 2),
                    "burst": bi,
                    "k": k,
                    "frame": fname,
                    "ref_v": REF_VERSION,
                    "boxes": boxes,
                }
                if how.decode_v is not None:  # records read as before #1592 stay as they were
                    rec["decode_v"] = how.decode_v
                if fh is None:
                    fh = stack.enter_context(cache_path.open("a", encoding="utf-8"))
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                out.append(rec)
                report(bi * params.burst_frames + k + 1, total)
            report((bi + 1) * params.burst_frames, total)  # a short burst counts as done
            if (bi + 1) % 10 == 0:
                logger.info("  discovery OCR: %d/%d bursts", bi + 1, len(bursts))
        # JPEGs of frames this run does not use (another burst plan, older names) go
        keep = {rec["frame"] for rec in out}
        for old in frame_dir.glob("*.jpg"):
            if old.name not in keep:
                try:
                    old.unlink(missing_ok=True)
                except OSError as err:  # a locked file: it stays, discovery goes on
                    logger.debug("Could not remove %s: %s", old, err)
        # the records of earlier plans, files and sources are never read again (#795); a
        # run that stopped early never gets here, so its records stay for the next one
        if out and set(done) != {rec["id"] for rec in out}:
            text = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in out)
            try:
                if fh is not None:
                    fh.close()  # the append handle: the rewrite replaces the file
                cache.save_bytes(cache_path, text.encode("utf-8"))
            except OSError as err:  # a locked file: the old records stay, discovery goes on
                logger.debug("Could not prune %s: %s", cache_path, err)
    return out


PICTURE_SAMPLES = 24  # discovery frames per source the picture is found in, spread over them


def _add_pictures(
    frames: list[dict[str, Any]], sources: list[Source], frame_dir: Path
) -> list[dict[str, Any]]:
    """``frames`` with the picture of their source (:func:`~cutpoint.events.picture.source_picture`,
    from up to :data:`PICTURE_SAMPLES` of its saved frames) as ``picture`` on those of a source
    that is not 16:9; 16:9 sources' frames stay as they are (no frame is read for them), as do
    those of a source whose records name no saved frame."""
    by_src: dict[str, list[dict[str, Any]]] = {}
    for f in frames:
        if isinstance(f.get("frame"), str):
            by_src.setdefault(_src(f), []).append(f)
    found: dict[str, list[int]] = {}
    for src in sources:
        own = by_src.get(src_key(src))
        if not own or src_key(src) in found:
            continue
        first = read_image(frame_dir / own[0]["frame"])
        if first is None or is_ref_aspect(first.shape[1], first.shape[0]):
            continue
        pick = own[:: max(1, len(own) // PICTURE_SAMPLES)][:PICTURE_SAMPLES]

        def saved(pick: list[dict[str, Any]] = pick) -> list[np.ndarray]:
            imgs = (read_image(frame_dir / f["frame"]) for f in pick)
            return [small(img) for img in imgs if img is not None]

        try:
            info = probe(src.io_path)
            size = (info.width, info.height)
        except (FFmpegError, OSError):
            size = (first.shape[1], first.shape[0])
        pic = source_picture(src, size, saved)
        if pic != FULL:
            found[src_key(src)] = pic.key()
    return [f | {"picture": found[_src(f)]} if _src(f) in found else f for f in frames]


# --------------------------------------------------------------------------- menus


def _centre_cover(frame: dict[str, Any]) -> float:
    """Share of the 24 centre cells (6 x 4 inside the coarse 8 x 6 grid) that hold
    a text box centre: HUDs hug the edges and keep the centre free for the game
    view; menus and scoreboards fill it. The grid is that of the frame's picture
    (:func:`_picture`, #1571: a letterboxed picture lies inside 8 of the reference's 24 centre
    cells)."""
    pic = _picture(frame)
    cw, ch = (MENU_CELL_W, MENU_CELL_H) if pic == FULL else (pic.w / 8, pic.h / 6)
    cells = set()
    for b in frame.get("boxes", []):
        gx = int(((b["x0"] + b["x1"]) / 2 - pic.x) // cw)
        gy = int(((b["y0"] + b["y1"]) / 2 - pic.y) // ch)
        if 1 <= gx <= 6 and 1 <= gy <= 4:
            cells.add((gx, gy))
    return len(cells) / 24


def gameplay_frames(frames: list[dict[str, Any]], params: DiscoverParams) -> list[dict[str, Any]]:
    """``frames`` without menu and scoreboard frames, in order.

    A frame is a menu when it has at least ``params.menu_min_boxes`` text boxes
    and either their centres fall in at least ``params.menu_cover`` of the
    centre cells (:func:`_centre_cover`, on the frame's picture) or it has at least
    ``params.menu_jump`` times the median box count of its source's frames. A box count alone
    says nothing: a busy HUD shows 50 to 100 boxes in every frame. Discovery, the game profile
    builder and the HUD fit check use this test, so all see the same frames (the fit check's
    records carry their picture too, #1591).
    """
    counts: dict[str, list[int]] = {}
    for f in frames:
        counts.setdefault(_src(f), []).append(len(f.get("boxes", [])))
    median = {s: float(np.median(c)) for s, c in counts.items()}
    out = []
    for f in frames:
        n = len(f.get("boxes", []))
        menu = n >= params.menu_min_boxes and (
            _centre_cover(f) >= params.menu_cover or n >= params.menu_jump * median[_src(f)]
        )
        if not menu:
            out.append(f)
    return out


# --------------------------------------------------------------------------- clustering


def _norm_text(t: str) -> str:
    """Lower-case letters and digits in any script, nothing else (:func:`alnum_words`)."""
    return alnum_words(t).replace(" ", "").lower()


def _cells(b: dict[str, Any], g: Grid = GRID) -> tuple[slice, slice]:
    """The cells of grid ``g`` box ``b`` touches."""
    return (
        slice(max(0, g.row(b["y0"])), min(g.gh, g.row(b["y1"]) + 1)),
        slice(max(0, g.col(b["x0"])), min(g.gw, g.col(b["x1"]) + 1)),
    )


def _components(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Bounding boxes (gx0, gy0, gx1, gy1) of connected True groups.

    Cells join along a text line across a one-cell gap (horizontal dilation
    only) and vertically when directly adjacent, so stacked feed rows stay one
    group but scattered world text does not chain into a screen-sized blob.
    """
    import cv2  # noqa: PLC0415

    grown = cv2.dilate(mask.astype(np.uint8), np.ones((1, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=4)
    out = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if (mask[y : y + h, x : x + w] & (labels[y : y + h, x : x + w] == i)).sum() >= 2:
            out.append((int(x), int(y), int(x + w), int(y + h)))
    return out


def _alpha_share(texts: list[str]) -> float:
    chars = "".join(texts)
    return sum(c.isalpha() for c in chars) / max(1, len(chars))


def _label_variety(texts: list[str]) -> float:
    """Distinct texts with digits removed / sightings: ~0 for readouts
    ("GEAR5", "RPM2100", "278"), high for feeds and messages (names vary)."""
    stripped = [re.sub(r"[0-9.,:%\-+]", "", t) for t in texts]
    return len({s for s in stripped if s}) / max(1, len(texts))


def _lines(bs: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The boxes of one frame grouped into lines, each in x order: boxes whose y-ranges
    overlap by half the shorter box's height or more share a line."""
    lines: list[list[dict[str, Any]]] = []
    for b in sorted(bs, key=lambda b: b["y0"]):
        h = b["y1"] - b["y0"]
        for ln in lines:
            if any(
                min(b["y1"], o["y1"]) - max(b["y0"], o["y0"]) >= 0.5 * min(h, o["y1"] - o["y0"])
                for o in ln
            ):
                ln.append(b)
                break
        else:
            lines.append([b])
    return [sorted(ln, key=lambda o: o["x0"]) for ln in lines]


def _score_rows(frames: list[list[dict[str, Any]]]) -> float:
    """Share of the lines whose text is a "+" number alone ("+10", "+1,000"). A line is
    the boxes of one frame whose y-ranges overlap by half the shorter box's height or
    more (:func:`_lines`), joined in x order, so a shorter or bottom-aligned "+N" box next
    to a name stays on the name's line instead of counting as a row of its own."""
    rows = ["".join(o["text"] for o in ln) for bs in frames for ln in _lines(bs)]
    return sum(bool(_SCORE_RE.fullmatch(t.strip())) for t in rows) / max(1, len(rows))


def score_value(text: str, digits: int = 2) -> int | None:
    """The number a score box shows (:data:`SCORE_SLOT_PX`): 1 or 2 digits (``digits`` 3: up
    to 3, an overlay scoreboard's "102", #1069) with at most one other glyph before and after
    ("3", "12", "3X"), else None; never with ":" or "%" (a clock, a share) or starting with
    "+" (a point pop-up); with ``digits`` 3 never ending in a minute mark ("65'", a match
    clock inside the scoreboard).
    """
    t = text.strip()
    if ":" in t or "%" in t or t.startswith("+"):
        return None
    if digits >= 3 and t.endswith(MINUTE_MARKS):
        return None
    m = (_SCORE_VALUE3_RE if digits >= 3 else _SCORE_VALUE_RE).fullmatch(t)
    return int(m[1]) if m else None


def score_proposals(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``score`` proposals from the gameplay ``frames``: the slots of small numbers that hold
    still within a burst and change between bursts (:data:`SCORE_SLOT_PX`), the
    :data:`SCORE_MAX_SLOTS` seen in the most bursts, as tight rectangles (unpadded). The slot
    width is the one of each frame's picture (:func:`_pxf`, #1571)."""
    slots: list[dict[str, Any]] = []  # {"cx", "cy", "bursts": {burst: [values]}, "boxes"}
    for f in frames:
        bkey = (_src(f), f["burst"])
        pic = _picture(f)
        half = _pxf(SCORE_SLOT_PX, pic) / 2
        for b in f["boxes"]:
            v = score_value(b["text"])
            if v is None:
                continue
            cx, cy = (b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2
            for slot in slots:
                if abs(cx - slot["cx"]) <= half and abs(cy - slot["cy"]) <= half:
                    break
            else:
                slot = {"cx": cx, "cy": cy, "bursts": {}, "boxes": [], "pics": []}
                slots.append(slot)
            slot["bursts"].setdefault(bkey, []).append(v)
            slot["boxes"].append(b)
            slot["pics"].append(pic)
    out = []
    for slot in slots:
        per_burst = list(slot["bursts"].values())
        steady = [vs[0] for vs in per_burst if len(set(vs)) == 1]
        values = sorted(set(steady))
        if (
            len(per_burst) < SCORE_MIN_BURSTS
            or len(steady) < SCORE_STEADY_SHARE * len(per_burst)
            or len(values) < 2
            or max(v for vs in per_burst for v in vs) > SCORE_MAX_VALUE
        ):
            continue
        bs = slot["boxes"]
        x0, y0 = min(b["x0"] for b in bs), min(b["y0"] for b in bs)
        x1, y1 = max(b["x1"] for b in bs), max(b["y1"] for b in bs)
        out.append(
            {
                "kind": "score",
                "x": int(x0),
                "y": int(y0),
                "w": int(x1 - x0),
                "h": int(y1 - y0),
                "score": round(len(steady) / len(per_burst), 3),
                "evidence": {
                    "bursts": len(per_burst),
                    "steady_bursts": len(steady),
                    "values": values,
                    "median_text_h": round(float(np.median([b["y1"] - b["y0"] for b in bs])), 1),
                }
                | _picture_note(_common_picture(slot["pics"])),
            }
        )
    out.sort(key=lambda p: (-p["evidence"]["bursts"], p["x"], p["y"]))
    return out[:SCORE_MAX_SLOTS]


def _name_like(text: str) -> bool:
    """One token of 3+ letters and digits, half of them letters, without ":" "%" "/"."""
    t = text.strip()
    n = sum(c.isalnum() for c in t)
    return n >= 3 and sum(c.isalpha() for c in t) >= 0.5 * n and bool(_NAME_RE.fullmatch(t))


def _icon_lines(
    inside: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> tuple[float, int, int, int]:
    """Icon kill lines in a region: (share of its frames with one, bursts, distinct names,
    names seen both left and right of an icon gap).

    An icon line ("name [weapon icon] name", no kill word) has two adjacent name-like
    boxes (:func:`_name_like`) split by a gap of :data:`FEED_ICON_GAP` to
    :data:`FEED_ICON_GAP_MAX` times their median height. Names count lower-cased, letters
    only."""
    hits, bursts, left, right = 0, set(), set(), set()
    for f, bs in inside:
        found = False
        for ln in _lines(bs):
            for a, b in pairwise(ln):
                h = float(np.median([a["y1"] - a["y0"], b["y1"] - b["y0"]]))
                gap = b["x0"] - a["x1"]
                if (
                    FEED_ICON_GAP * h <= gap <= FEED_ICON_GAP_MAX * h
                    and _name_like(a["text"])
                    and _name_like(b["text"])
                ):
                    found = True
                    left.add(re.sub(r"\d", "", _norm_text(a["text"])))
                    right.add(re.sub(r"\d", "", _norm_text(b["text"])))
        if found:
            hits += 1
            bursts.add((_src(f), f["burst"]))
    names, both = (left | right) - {""}, (left & right) - {""}
    return hits / max(1, len(inside)), len(bursts), len(names), len(both)


def _sighting_variety(band: list[tuple[str, tuple[str, int], float, str]]) -> float:
    """Distinct texts of a row's sightings per burst, at most 1. A sighting is the
    texts of one frame in ``band`` (``(frame, burst, centre y, text)``), each
    lower-cased, without digits and punctuation, joined in sorted order; so a row that
    stays for a few frames or is split into boxes (in any order) counts once per text,
    and a static label (in any case) has 1 / bursts."""
    texts: dict[str, list[str]] = {}
    for fid, _, _, t in band:
        texts.setdefault(fid, []).append(re.sub(r"\d", "", _norm_text(t)))
    distinct = {"".join(sorted(ts)) for ts in texts.values()} - {""}
    return min(1.0, len(distinct) / max(1, len({bk for _, bk, _, _ in band})))


def _grow_feed(
    frames: list[dict[str, Any]], rect: tuple[int, int, int, int], med_h: float, n_feed: int
) -> tuple[int, int, int]:
    """Grow a feed rectangle ``(x0, y0, x1, y1)`` up and down by whole rows.

    Rows are text boxes centred in the feed's x-span, 0.5 to 2 times its median
    text height ``med_h``. The row pitch is the median gap between adjacent
    rows of a frame inside the feed. The feed's top (bottom) row is the outermost
    row inside it with the support a grown row needs (:func:`_outer_row`), so a
    stray box near the edge does not set it. One pitch past the top (bottom) row
    a row is added when its boxes (centre within a third of a pitch) show in at
    least :data:`FEED_GROW_SHARE` of the ``n_feed`` frames with feed text and in
    :data:`FEED_GROW_BURSTS` bursts and their texts vary
    (:data:`FEED_GROW_VARIETY`). A row in fewer frames, but at least
    :data:`FEED_GROW_MIN_FRAMES`, is added when its sightings differ
    (:func:`_sighting_variety` at least :data:`FEED_GROW_VARIED`) and at least
    :data:`FEED_GROW_FULL_SHARE` of its frames show the full feed (the feed's row next
    to it and a row at every other pitch from its top to its bottom row but one, as OCR
    misses a box now and then). Growth stops at :data:`FEED_GROW_MAX` times
    the height. One DEBUG line says which condition added each row ("ok: frames" or
    "ok: varied") and why growth stopped in each direction.

    Returns:
        (y0, y1, rows added).
    """
    x0, y0, x1, y1 = rect
    rows: list[tuple[str, tuple[str, int], float, str]] = []  # (frame, burst, centre y, text)
    gaps: list[float] = []
    for f in frames:
        cys = []
        for b in f["boxes"]:
            cy, h = (b["y0"] + b["y1"]) / 2, b["y1"] - b["y0"]
            if x0 <= (b["x0"] + b["x1"]) / 2 <= x1 and 0.5 * med_h <= h <= 2 * med_h:
                rows.append((str(f["id"]), (_src(f), f["burst"]), cy, b["text"]))
                if y0 <= cy <= y1:
                    cys.append(cy)
        cys.sort()
        gaps += [b - a for a, b in pairwise(cys) if 0.5 * med_h < b - a < 3 * med_h]
    where = f"feed {x0},{y0} {x1 - x0}x{y1 - y0}"
    if not gaps:
        logger.debug("Feed growth %s: no two rows in one frame, no pitch; 0 rows added", where)
        return y0, y1, 0
    pitch = float(np.median(gaps))
    need = max(2.0, FEED_GROW_SHARE * n_feed)
    inner = sorted((cy, fid) for fid, _, cy, _ in rows if y0 <= cy <= y1)
    top, bottom = _outer_row(inner, pitch, need, -1), _outer_row(inner, pitch, need, 1)
    limit = FEED_GROW_MAX * (y1 - y0)
    ends = {-1: (top, y0), 1: (bottom, y1)}  # direction -> (outer row centre, edge)
    # a frame shows the full feed when it has a row at every pitch from top to bottom
    slots = round((bottom - top) / pitch) + 1
    per_frame: dict[str, set[int]] = {}
    for cy, fid in inner:
        per_frame.setdefault(fid, set()).add(round((cy - top) / pitch))
    # for growth past the top (bottom) row a frame counts as full when it has that row and
    # misses at most one other: OCR misses a box now and then
    near_full = {
        d: {
            fid
            for fid, s in per_frame.items()
            if end in s and len(s & set(range(slots))) >= slots - 1
        }
        for d, end in ((-1, 0), (1, slots - 1))
    }
    added = 0
    why: dict[int, list[str]] = {-1: [], 1: []}
    for d in (-1, 1):
        while True:
            centre = ends[d][0] + d * pitch
            band = [row for row in rows if abs(row[2] - centre) <= pitch / 3]
            edge = centre + d * pitch / 2
            n_frames = len({fid for fid, _, _, _ in band})
            n_bursts = len({bk for _, bk, _, _ in band})
            n_full = len({fid for fid, _, _, _ in band} & near_full[d])
            variety = _label_variety([t for _, _, _, t in band])
            seen = _sighting_variety(band)
            # a full feed is rare: fewer frames do when the row's sightings differ and
            # show with the full feed
            varied = (
                n_frames >= FEED_GROW_MIN_FRAMES
                and seen >= FEED_GROW_VARIED
                and n_full >= FEED_GROW_FULL_SHARE * n_frames
            )
            checks = (
                ("limit", abs(edge - ends[-d][1]) > limit),
                ("screen edge", not 0 <= edge <= REF_H),
                ("frames", n_frames < need and not varied),
                ("bursts", n_bursts < FEED_GROW_BURSTS),
                ("variety", variety < FEED_GROW_VARIETY),
            )
            stop = next((name for name, hit in checks if hit), None)
            row = (
                f"row at y {centre:.0f}: {n_frames} frames ({n_full} full), {n_bursts} bursts, "
                f"variety {variety:.2f}, sighting variety {seen:.2f}, "
            )
            if stop is not None:
                why[d].append(f"{row}stop: {stop}")
                break
            why[d].append(f"{row}ok: {'frames' if n_frames >= need else 'varied'}")
            centre = float(np.median([cy for _, _, cy, _ in band]))
            ends[d] = (centre, round(centre + d * pitch / 2))
            added += 1
    if logger.isEnabledFor(logging.DEBUG):
        full_ids = {fid for fid, s in per_frame.items() if len(s & set(range(slots))) >= slots}
        logger.debug(
            "Feed growth %s: pitch %.1f px, %d rows, full in %d/%d frames; a row needs "
            "%.0f frames (%d if sighting variety >= %.2f and %.0f%% full), %d bursts, "
            "variety %.2f; above: %s; below: %s; %d rows added",
            where,
            pitch,
            slots,
            len(full_ids),
            n_feed,
            need,
            FEED_GROW_MIN_FRAMES,
            FEED_GROW_VARIED,
            100 * FEED_GROW_FULL_SHARE,
            FEED_GROW_BURSTS,
            FEED_GROW_VARIETY,
            " | ".join(why[-1]),
            " | ".join(why[1]),
            added,
        )
    return min(y0, int(ends[-1][1])), max(y1, int(ends[1][1])), added


def _outer_row(inner: list[tuple[float, str]], pitch: float, need: float, d: int) -> float:
    """Centre of the top (``d`` = -1) or bottom (1) row of ``inner`` (``(centre y,
    frame)`` sorted by y): the first row from that end whose boxes within a third of a
    pitch show in ``need`` frames, re-centred on their median. Falls back to the
    outermost box when no row has the support."""
    cys = [cy for cy, _ in inner]
    order = range(len(cys)) if d == -1 else range(len(cys) - 1, -1, -1)
    for i in order:
        lo = bisect.bisect_left(cys, cys[i] - pitch / 3)
        hi = bisect.bisect_right(cys, cys[i] + pitch / 3)
        if len({fid for _, fid in inner[lo:hi]}) >= need:
            c = float(np.median(cys[lo:hi]))
            lo = bisect.bisect_left(cys, c - pitch / 3)
            hi = bisect.bisect_right(cys, c + pitch / 3)
            return float(np.median(cys[lo:hi]))
    return cys[0] if d == -1 else cys[-1]


def feed_newest(
    frames: list[dict[str, Any]], rects: list[tuple[int, int, int, int]]
) -> tuple[str, dict[str, int]]:
    """The end of the feeds at ``rects`` (``x, y, w, h``, reference px) that new rows appear
    at, from the OCR'd burst ``frames``: ``("top" or "bottom", votes)``. Per pair of
    consecutive frames of a burst, per feed, the new lines of the later frame vote where they
    lie against the lines read before (a new top line only where the top line was,
    :data:`FEED_NEWEST_SLOT`); ``"top"`` needs a clear majority
    (:data:`FEED_NEWEST_VOTES`, :data:`FEED_NEWEST_SHARE`), else ``"bottom"`` (also with no
    votes: a feed of one row at a time)."""
    votes = {"top": 0, "bottom": 0}
    by_burst: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for f in frames:
        by_burst.setdefault((_src(f), f["burst"]), []).append(f)
    for burst in by_burst.values():
        burst.sort(key=lambda f: f["k"])
        for rect in rects:
            # per frame its lines, top to bottom: (text, centre y, height)
            lines = [
                [
                    (
                        _norm_text("".join(b["text"] for b in ln)),
                        (min(b["y0"] for b in ln) + max(b["y1"] for b in ln)) / 2,
                        max(b["y1"] for b in ln) - min(b["y0"] for b in ln),
                    )
                    for ln in _lines(boxes_in(f, *rect))
                ]
                for f in burst
            ]
            for before, now in pairwise(lines):
                was = [p for p, _, _ in before]
                old = [
                    i for i, (t, _, _) in enumerate(now) if t and any(_same_text(t, p) for p in was)
                ]
                new = [i for i, (t, _, _) in enumerate(now) if t and i not in old]
                if not (old and new):
                    continue
                if max(new) < min(old):
                    # a new top row takes the place of the top row before (the rows move down);
                    # a row above them all is the oldest row read again after a miss
                    cys = [cy for _, cy, _ in before]
                    gaps = [b - a for a, b in pairwise(cys)]
                    pitch = float(np.median(gaps)) if gaps else before[0][2]
                    if now[min(new)][1] >= min(cys) - FEED_NEWEST_SLOT * pitch:
                        votes["top"] += 1
                elif min(new) > max(old):
                    votes["bottom"] += 1
    top = votes["top"] >= max(FEED_NEWEST_VOTES, FEED_NEWEST_SHARE * sum(votes.values()))
    return ("top" if top else "bottom"), votes


def _banner_proposal(frames: list[dict[str, Any]], min_h: float) -> dict[str, Any] | None:
    """One centred banner region from tall, mostly alphabetic text boxes (``min_h``, the
    middle of the width and the height measured on each frame's picture, :func:`_picture`)."""

    def tall_box(f: dict[str, Any], b: dict[str, Any]) -> bool:
        p = _picture(f)
        return (
            b["y1"] - b["y0"] >= min_h * p.scale
            and p.x + 0.3 * p.w < (b["x0"] + b["x1"]) / 2 < p.x + 0.7 * p.w
            and p.y + 0.1 * p.h < (b["y0"] + b["y1"]) / 2 < p.y + 0.8 * p.h
            and _alpha_share([b["text"]]) >= 0.7
            and len(b["text"]) >= 5
        )

    tall = [(f, b) for f in frames for b in f["boxes"] if tall_box(f, b)]
    bursts = {(_src(f), f["burst"]) for f, _ in tall}
    if len(tall) < 3 or len(bursts) < 2:
        return None
    x0 = int(np.percentile([b["x0"] for _, b in tall], 10))
    x1 = int(np.percentile([b["x1"] for _, b in tall], 90))
    y0 = int(np.percentile([b["y0"] for _, b in tall], 10))
    y1 = int(np.percentile([b["y1"] for _, b in tall], 90))
    return {
        "kind": "banner",
        "x": x0,
        "y": y0,
        "w": x1 - x0,
        "h": y1 - y0,
        "score": round(len(bursts) / max(1, len(frames)) * 10, 3),
        "evidence": {
            "tall_boxes": len(tall),
            "bursts": len(bursts),
            "median_text_h": float(np.median([b["y1"] - b["y0"] for _, b in tall])),
            "samples": [b["text"] for _, b in tall[:8]],
        }
        | _picture_note(_common_picture(_picture(f) for f, _ in tall)),
    }


def _style_split(
    frames: list[dict[str, Any]], comp: tuple[int, int, int, int], g: Grid = GRID
) -> list[tuple[tuple[int, int, int, int], tuple[int, int]]]:
    """The grid rectangle ``comp`` cut into bands of one text style, top to bottom, each with
    the y span (reference px) it may grow to.

    Text of different kinds that sit side by side (stream chat over a battle log) is one
    connected group of dynamic cells (of grid ``g``). Its text boxes are binned into rows of
    :data:`STYLE_ROW` px (on the picture of the frames with text in it, from its top,
    :func:`_pxf`, #1571; on a smaller picture at least the :data:`STYLE_ROW_LINE`-th percentile
    of the smaller half of its boxes' heights, #1597, #1598); a new band starts where the
    median box height of a row differs from the band's by :data:`STYLE_JUMP` or more and the
    next row agrees with it (a lone row is noise). A band shorter than :data:`STYLE_MIN_ROWS`
    rows joins its neighbour.
    ``comp`` stays whole (one band, the whole span) when no style change is left, and when it is
    too large to be a HUD element (a quarter of the picture of the frames with text in it,
    :func:`_common_picture`; :func:`cluster_regions` drops it).
    """
    gx0, gy0, gx1, gy1 = comp
    x0, y0, x1, y1 = g.x(gx0), g.y(gy0), g.x(gx1), g.y(gy1)
    whole = [(comp, (0, REF_H))]
    inside: list[dict[str, Any]] = []
    seen = []  # the frames with text in comp: whose picture it is measured against
    for f in frames:
        bs = boxes_in(f, x0, y0, x1 - x0, y1 - y0)
        if bs:
            seen.append(f)
        inside += bs
    pic = _common_picture(_picture(f) for f in seen)
    if (x1 - x0) * (y1 - y0) > 0.25 * pic.w * pic.h:
        return whole
    step = row_size(_pxf(STYLE_ROW, pic), pic.scale, [b["y1"] - b["y0"] for b in inside])
    rows: dict[int, list[dict[str, Any]]] = {}
    for b in inside:
        rows.setdefault(round(((b["y0"] + b["y1"]) / 2 - pic.y) / step), []).append(b)
    keep = kept_rows({r: len(bs) for r, bs in rows.items()})
    if len(keep) < 2 * STYLE_MIN_ROWS:
        return whole
    height = {r: float(np.median([b["y1"] - b["y0"] for b in rows[r]])) for r in keep}
    bands = style_bands(keep, height)
    if len(bands) < 2:
        return whole
    cuts = [y0] + [round(pic.y + (a[-1] + b[0]) / 2 * step) for a, b in pairwise(bands)] + [y1]
    out = []
    for band, lo, hi in zip(bands, cuts, cuts[1:], strict=False):
        boxes = [b for r in band for b in rows[r]]
        bx0 = max(x0, min(b["x0"] for b in boxes))
        bx1 = min(x1, max(b["x1"] for b in boxes))
        by0 = max(lo, min(b["y0"] for b in boxes))
        by1 = min(hi, max(b["y1"] for b in boxes))
        rect = (g.col(bx0), g.row(by0), g.col_end(bx1), g.row_end(by1))
        out.append((rect, (lo, hi)))
    return out


def _row_count(bs: list[dict[str, Any]], pic: Picture) -> int:
    """Rows of a frame's boxes ``bs``: their centres in bins of :data:`ROW_BIN` px on the
    frame's picture ``pic`` (:func:`_pxf`), from its top (#1571)."""
    step = _pxf(ROW_BIN, pic)
    return len({round(((b["y0"] + b["y1"]) / 2 - pic.y) / step) for b in bs})


def cluster_regions(
    frames: list[dict[str, Any]], params: DiscoverParams
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Propose regions from OCR'd burst frames.

    Returns:
        (proposals, maps). Each proposal: ``{name, kind, x, y, w, h, score,
        evidence}`` in reference pixels; ``maps`` holds the per-cell grids and
        ``stats``. The grid is that of the gameplay frames' picture (:func:`grid_of`; ``maps``
        holds it as ``grid``).
    """
    game_frames = gameplay_frames(frames, params)
    menu = len(frames) - len(game_frames)
    grid = grid_of(game_frames)
    occ = np.zeros((grid.gh, grid.gw))
    change = np.zeros((grid.gh, grid.gw))
    pairs = np.zeros((grid.gh, grid.gw))
    burst_sets: dict[tuple[int, int], set] = {}
    by_burst: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for f in game_frames:
        bkey = (_src(f), f["burst"])
        by_burst.setdefault(bkey, []).append(f)
        seen = np.zeros((grid.gh, grid.gw), bool)
        for b in f["boxes"]:
            seen[_cells(b, grid)] = True
        occ += seen
        for row, col in zip(*np.nonzero(seen), strict=True):
            burst_sets.setdefault((int(row), int(col)), set()).add(bkey)
    bursts_hit = np.zeros((grid.gh, grid.gw))
    for cell, bs in burst_sets.items():
        bursts_hit[cell] = len(bs)
    for fl in by_burst.values():
        fl.sort(key=lambda f: f["k"])
        grids = []
        for f in fl:
            g: dict[tuple[int, int], str] = {}
            for b in f["boxes"]:
                ys, xs = _cells(b, grid)
                txt = _norm_text(b["text"])
                for yy in range(ys.start, ys.stop):
                    for xx in range(xs.start, xs.stop):
                        g[(yy, xx)] = g.get((yy, xx), "") + txt
            grids.append(g)
        for g0, g1 in pairwise(grids):
            for cell in set(g0) | set(g1):
                pairs[cell] += 1
                if g0.get(cell, "") != g1.get(cell, ""):
                    change[cell] += 1
    n = max(1, len(game_frames))
    n_bursts = max(1, len(by_burst))
    occ_rate = occ / n
    chg_rate = np.divide(change, pairs, out=np.zeros_like(change), where=pairs > 0)
    static = (occ_rate >= params.static_occupancy) & (chg_rate < params.static_change)
    # HUD text recurs at the same place across many bursts; world text (signs,
    # markers, sight ranges) shows up in one or two.
    recurring = bursts_hit >= max(params.min_hits, params.min_burst_share * n_bursts)
    dynamic = (
        recurring & (occ_rate >= params.min_occupancy) & (chg_rate >= params.min_change) & ~static
    )
    comps = _components(dynamic)
    n_comps = len(comps)
    parts = [part for comp in comps for part in _style_split(game_frames, comp, grid)]
    comps = [rect for rect, _ in parts]
    span = dict(parts)  # the y span a feed split off a taller group may grow to

    proposals: list[dict[str, Any]] = []
    for gx0, gy0, gx1, gy1 in comps:
        x0, y0, x1, y1 = grid.x(gx0), grid.y(gy0), grid.x(gx1), grid.y(gy1)
        c = grid.cell
        inside = []
        for f in game_frames:
            bs = [
                b
                for b in f["boxes"]
                if x0 - c <= (b["x0"] + b["x1"]) / 2 <= x1 + c
                and y0 - c <= (b["y0"] + b["y1"]) / 2 <= y1 + c
            ]
            if bs:
                inside.append((f, bs))
        if not inside:
            continue
        pic = _common_picture(_picture(f) for f, _ in inside)  # sides, middle, sizes: its
        if (x1 - x0) * (y1 - y0) > 0.25 * pic.w * pic.h:
            continue  # scattered text, not a HUD element
        small_h = SMALL_TEXT_H * pic.scale
        texts = [b["text"] for _, bs in inside for b in bs]
        heights = [b["y1"] - b["y0"] for _, bs in inside for b in bs]
        rows = [_row_count(bs, _picture(f)) for f, bs in inside]
        scores = _score_rows([bs for _, bs in inside])
        cx = ((x0 + x1) / 2 - pic.x) / pic.w
        med_h = float(np.median(heights))
        mean_rows = float(np.mean(rows))
        appear = len(inside) / n
        variety = _label_variety(texts)
        alpha = _alpha_share(texts)
        side = min(cx, 1 - cx) < SIDE_EDGE  # feeds hug the left/right edge
        icon_share, icon_bursts, icon_names, icon_both = _icon_lines(inside)
        # a feed of icon kill lines shows one or two rows, and its few names repeat
        icon_feed = (
            side
            and med_h < small_h
            and icon_share >= FEED_ICON_SHARE
            and icon_bursts >= FEED_ICON_BURSTS
            and icon_names >= FEED_ICON_NAMES
            and icon_both >= FEED_ICON_BOTH
        )
        if (variety < READOUT_VARIETY or alpha < READOUT_ALPHA) and not icon_feed:
            kind = "readout"  # gauges, compass, ammo: labels fixed, numbers change
        elif (mean_rows >= FEED_MIN_ROWS or icon_feed) and side and med_h < small_h:
            if scores >= FEED_SCORE_ROWS:
                kind = "popup"  # score popups: a value over a label, not read
            else:
                kind = "feed"
                y0, y1, grown = _grow_feed(game_frames, (x0, y0, x1, y1), med_h, len(inside))
                lo, hi = span[gx0, gy0, gx1, gy1]
                y0, y1 = max(y0, lo), min(y1, hi)
        elif med_h >= small_h and BANNER_CENTRE < cx < 1 - BANNER_CENTRE:
            kind = "banner"
        elif 0.5 - NOTICE_CENTRE < cx < 0.5 + NOTICE_CENTRE:
            kind = "notice"
        else:
            kind = "dynamic"
        score = float(
            chg_rate[gy0:gy1, gx0:gx1].mean()
            * appear
            * variety
            * len(set(map(_norm_text, texts))) ** 0.5
        )
        proposals.append(
            {
                "kind": kind,
                "x": x0,
                "y": y0,
                "w": x1 - x0,
                "h": y1 - y0,
                "score": round(score, 3),
                "evidence": {
                    "frames_with_text": len(inside),
                    "appear_rate": round(appear, 3),
                    "bursts": int(bursts_hit[gy0:gy1, gx0:gx1].max()),
                    "median_text_h": round(med_h, 1),
                    "mean_rows": round(mean_rows, 2),
                    "score_rows": round(scores, 3),
                    "icon_lines": round(icon_share, 3),
                    "icon_names": [icon_names, icon_both],
                    "icon_feed": icon_feed,
                    "label_variety": round(variety, 3),
                    "alpha_share": round(alpha, 3),
                    "change_rate": round(float(chg_rate[gy0:gy1, gx0:gx1].mean()), 3),
                    "samples": texts[:8],
                }
                | ({"grown_rows": grown} if kind == "feed" else {})
                | _picture_note(pic),
            }
        )
    if not any(p["kind"] == "banner" for p in proposals):
        ban = _banner_proposal(game_frames, SMALL_TEXT_H)
        if ban:
            proposals.append(ban)
    # readouts stay unread; the score slots in them (and anywhere else) are read on their own
    proposals += score_proposals(game_frames)
    order = {
        "feed": 0,
        "banner": 1,
        "notice": 2,
        "dynamic": 3,
        "readout": 4,
        "popup": 5,
        "score": 6,
    }
    proposals.sort(key=lambda p: (order.get(p["kind"], 9), -p["score"]))
    counts: dict[str, int] = {}
    for p in proposals:
        counts[p["kind"]] = counts.get(p["kind"], 0) + 1
        p["name"] = p["kind"] if counts[p["kind"]] == 1 else f"{p['kind']}{counts[p['kind']]}"
    stats = {
        "frames": len(frames),
        "menu_frames": menu,
        "gameplay_frames": len(game_frames),
        "bursts": n_bursts,
        "dynamic_cells": int(dynamic.sum()),
        "static_cells": int(static.sum()),
        "components": n_comps,
    }
    return proposals, {
        "stats": stats,
        "occ": occ_rate,
        "chg": chg_rate * recurring,
        "dynamic": dynamic,
        "static": static,
        "grid": grid,
    }


# --------------------------------------------------------------------------- outside notices


def _height_gated(r: Region) -> bool:
    """Regions the OCR layer reads only text at least ``min_text_h`` tall in: any
    det-gated region with ``min_text_h`` (its text detection drops shorter boxes) and
    big-text and banner regions with it (their interpretation skips shorter lines),
    such as the generic big-text check. Smaller text inside them is not read."""
    return r.min_text_h > 0 and (r.gate == "det" or r.kind in ("bigtext", "banner"))


def _is_covered(b: dict[str, Any], covered: tuple[Region, ...], scale: float = 1.0) -> bool:
    """Whether a region the OCR layer reads covers box ``b``: its centre lies in the
    region and, for a height-gated one (:func:`_height_gated`), it is tall enough (its
    ``min_text_h`` times ``scale``, the frame's picture scale, as the OCR read measures it)."""
    cx, cy, h = (b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2, b["y1"] - b["y0"]
    return any(
        r.x <= cx <= r.x + r.w
        and r.y <= cy <= r.y + r.h
        and (not _height_gated(r) or h >= r.min_text_h * scale)
        for r in covered
    )


def _static_key(text: str) -> str:
    return re.sub(r"\d", "", _norm_text(text))


def _same_text(a: str, b: str) -> bool:
    """Whether two :func:`_static_key` texts are one text read differently: the shorter
    one (:data:`NOTICE_SAME_MIN` characters or more) is part of the longer one, or they
    match by :data:`NOTICE_SAME_RATIO` with at most :data:`NOTICE_SAME_EDITS` characters
    of the two left unmatched (so "<phrase> <name>" with another name is another text)."""
    short, long = sorted((a, b), key=len)
    if len(short) >= NOTICE_SAME_MIN and short in long:
        return True
    if len(long) - len(short) > NOTICE_SAME_EDITS:  # at least this many left unmatched
        return False
    sm = SequenceMatcher(None, a, b, autojunk=False)
    matched = sum(m.size for m in sm.get_matching_blocks())
    return sm.ratio() >= NOTICE_SAME_RATIO and len(a) + len(b) - 2 * matched <= NOTICE_SAME_EDITS


def _text_groups(keys: list[str]) -> list[int]:
    """Line counts of the texts among ``keys`` (:func:`_static_key` per line, empty ones
    left out), with texts that :func:`_same_text` matches counted as one, largest first.
    Texts join the first group whose most frequent text they match, most frequent first."""
    reps: list[str] = []
    sizes: list[int] = []
    for key, n in sorted(Counter(k for k in keys if k).items(), key=lambda kv: (-kv[1], kv[0])):
        i = next((i for i, r in enumerate(reps) if _same_text(key, r)), None)
        if i is None:
            reps.append(key)
            sizes.append(n)
        else:
            sizes[i] += n
    return sorted(sizes, reverse=True)


def _steady(lines: list[dict[str, Any]], params: DiscoverParams) -> bool:
    """Whether a cluster's ``lines`` are a label, not a notice: one or two texts
    (:func:`_text_groups`) make up ``params.notice_steady_share`` of them, the cluster
    shows in more than ``params.notice_steady_bursts`` bursts per text and it stays: in
    at least ``params.notice_steady_frames`` of the frames of its bursts (a notice that
    recurs shows for a frame or so per burst)."""
    sizes = _text_groups([_static_key(ln["text"]) for ln in lines])
    total = sum(sizes)
    if not total:
        return False
    texts = next((k for k in (1, 2) if sum(sizes[:k]) >= params.notice_steady_share * total), None)
    bursts = len({ln["bkey"] for ln in lines})
    frames = len({ln["fid"] for ln in lines})
    return (
        texts is not None
        and bursts > params.notice_steady_bursts * texts
        and frames >= params.notice_steady_frames * params.burst_frames * bursts
    )


def _readout(text: str, max_chars: int) -> bool:
    """Whether a line is a gauge readout: at most ``max_chars`` letters and digits, with
    a digit or a word in mixed case (both cases, not capitalised; scripts without case
    have no mixed-case words)."""
    chars = [ch for ch in text if ch.isalnum()]
    if not chars or len(chars) > max_chars:
        return False
    if any(ch.isdigit() for ch in chars):
        return True
    words = re.findall(r"[^\W\d_]+", text)
    return any(
        any(c.isupper() for c in w) and any(c.islower() for c in w) and not w.istitle()
        for w in words
    )


def _frame_lines(boxes: list[dict[str, Any]]) -> list[dict[str, float | str]]:
    """Boxes of one frame joined into text lines: centres within half a text height
    and a gap of at most 1.5 text heights."""
    lines: list[dict[str, Any]] = []
    for b in sorted(boxes, key=lambda b: (b["x0"], b["y0"], b["text"])):
        h, cy = b["y1"] - b["y0"], (b["y0"] + b["y1"]) / 2
        for ln in lines:
            near = b["x0"] - ln["x1"] <= NOTICE_JOIN_GAP * max(h, ln["h"])
            if near and abs(cy - ln["cy"]) <= 0.5 * min(h, ln["h"]):
                ln["x1"] = max(ln["x1"], b["x1"])
                ln["y0"], ln["y1"] = min(ln["y0"], b["y0"]), max(ln["y1"], b["y1"])
                ln["hs"].append(h)
                ln["texts"].append(b["text"])
                break
        else:
            lines.append(
                {"x0": b["x0"], "x1": b["x1"], "y0": b["y0"], "y1": b["y1"], "cy": cy, "h": h}
                | {"hs": [h], "texts": [b["text"]]}
            )
    return [
        {
            "x0": ln["x0"],
            "x1": ln["x1"],
            "y0": ln["y0"],
            "y1": ln["y1"],
            "cy": (ln["y0"] + ln["y1"]) / 2,
            "cx": (ln["x0"] + ln["x1"]) / 2,
            "h": float(np.median(ln["hs"])),
            "text": " ".join(ln["texts"]).strip(),
        }
        for ln in lines
    ]


def _cluster_stats(lines: list[dict[str, Any]], n_frames: int) -> dict[str, Any]:
    """Evidence of a group of lines (``fid``, ``bkey`` and ``text`` per line)."""
    frames = {ln["fid"] for ln in lines}
    texts = {_static_key(ln["text"]) for ln in lines} - {""}
    spread = {
        "left": float(np.std([ln["x0"] for ln in lines])),
        "centre": float(np.std([ln["cx"] for ln in lines])),
        "right": float(np.std([ln["x1"] for ln in lines])),
    }
    # the steadiest edge is the anchor; a tie (one text) counts as centred
    anchor = min(spread, key=lambda a: (round(spread[a], 1), ("centre", "left", "right").index(a)))
    return {
        "bursts": len({ln["bkey"] for ln in lines}),
        "sources": len({ln["bkey"][0] for ln in lines}),
        "frames": len(frames),
        "distinct": len(texts),
        "share": round(len(frames) / max(1, n_frames), 3),
        "anchor": anchor,
        "median_text_h": round(float(np.median([ln["h"] for ln in lines])), 1),
    }


def _core_rect(lines: list[dict[str, Any]]) -> tuple[int, int, int, int]:
    """The 5th to 95th percentile of the line edges: ``(x0, y0, x1, y1)``."""
    return _edges_rect(_edges(lines))


def _edges(lines: list[dict[str, Any]]) -> np.ndarray:
    """Line edges and heights as rows ``(x0, y0, x1, y1, h)``."""
    return np.array([(ln["x0"], ln["y0"], ln["x1"], ln["y1"], ln["h"]) for ln in lines], float)


def _edges_rect(edges: np.ndarray) -> tuple[int, int, int, int]:
    """:func:`_core_rect` of :func:`_edges` rows."""
    x0, y0 = np.floor(np.percentile(edges[:, :2], 5, axis=0))
    x1, y1 = np.ceil(np.percentile(edges[:, 2:4], 95, axis=0))
    return int(x0), int(y0), int(x1), int(y1)


def _trim(
    rect: tuple[int, int, int, int], r: Region, keep: tuple[float, float]
) -> tuple[int, int, int, int] | None:
    """``rect`` cut so it no longer overlaps region ``r``: the largest of the four cuts
    that still holds the point ``keep``; None when none does."""
    x0, y0, x1, y1 = rect
    rx0, ry0, rx1, ry1 = r.x, r.y, r.x + r.w, r.y + r.h
    if rx0 >= x1 or rx1 <= x0 or ry0 >= y1 or ry1 <= y0:
        return rect
    cuts = [(x0, y0, x1, ry0), (x0, ry1, x1, y1), (x0, y0, rx0, y1), (rx1, y0, x1, y1)]
    ok = [
        c
        for c in cuts
        if c[0] < c[2] and c[1] < c[3] and c[0] <= keep[0] <= c[2] and c[1] <= keep[1] <= c[3]
    ]
    return max(ok, key=lambda c: (c[2] - c[0]) * (c[3] - c[1])) if ok else None


def _merge_stacked(clusters: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    """``clusters`` with the stacked lines of one notice merged: two clusters merge when
    their rectangles (:func:`_core_rect`) are within :data:`NOTICE_MERGE_GAP` times the
    larger median text height of each other vertically and overlap by
    :data:`NOTICE_MERGE_OVERLAP` of the narrower width horizontally.

    Each cluster's rectangle and height are computed once; after a merge (into the
    earlier cluster, lines in order) only the merged cluster is computed and checked
    again, so the work grows with the square of the clusters, not the cube. In order.
    """
    members = dict(enumerate(clusters))
    edges = {i: _edges(c) for i, c in members.items()}
    rect = {i: _edges_rect(e) for i, e in edges.items()}
    med = {i: float(np.median(e[:, 4])) for i, e in edges.items()}

    def stacked(i: int, j: int) -> bool:
        a, b = rect[i], rect[j]
        gap = max(a[1], b[1]) - min(a[3], b[3])
        overlap = min(a[2], b[2]) - max(a[0], b[0])
        return gap <= NOTICE_MERGE_GAP * max(med[i], med[j]) and (
            overlap >= NOTICE_MERGE_OVERLAP * min(a[2] - a[0], b[2] - b[0])
        )

    todo = deque(members)
    while todo:
        i = todo.popleft()
        if i not in members:
            continue  # merged into another one
        j = next((j for j in members if j != i and stacked(i, j)), None)
        if j is None:
            continue
        lo, hi = min(i, j), max(i, j)
        members[lo] = members[lo] + members.pop(hi)
        edges[lo] = np.concatenate((edges[lo], edges.pop(hi)))
        rect[lo] = _edges_rect(edges[lo])
        med[lo] = float(np.median(edges[lo][:, 4]))
        todo.appendleft(lo)  # only the merged cluster changed: check it again
    return list(members.values())


def notice_proposals(
    game_frames: list[dict[str, Any]],
    covered: tuple[Region, ...],
    params: DiscoverParams,
    static_mask: np.ndarray,
    existing: int = 0,
    grid: Grid = GRID,
) -> list[dict[str, Any]]:
    """Extra ``notice`` regions where text keeps appearing outside every covered region.

    Works on the OCR'd gameplay frames discovery already has (no OCR of its own):

    * A box is left over when its centre lies outside every region in ``covered``
      (inside a height-gated one, :func:`_height_gated`: a det-gated region with
      ``min_text_h`` or a big-text or banner region with it, such as the big-text
      check, also when it is shorter than the region's ``min_text_h``: that text is
      not read there), it is
      :data:`NOTICE_MIN_H` px to :data:`NOTICE_MAX_H` of the picture height tall (the
      frame's picture, :func:`_picture`; :data:`NOTICE_MIN_H` and ``min_text_h`` times its
      scale), its
      text (lower-cased, digits left out) is in fewer than
      :data:`NOTICE_STATIC_SHARE` of its source's gameplay frames and fewer than
      :data:`NOTICE_STATIC_CELLS` of its cells are static in ``static_mask`` (cells of ``grid``,
      :func:`cluster_regions`' ``maps["grid"]``).
    * Left-over boxes on one row of a frame are joined into lines; a line needs the
      OCR layer's notice letter rule (4+ letters, 60% letters).
    * Lines of different frames form a cluster when their centres are within half a
      text height, their heights within :data:`NOTICE_H_TOL` of each other and the
      left edge, right edge or centre within :data:`NOTICE_ANCHOR_PX` px (on the line's
      picture, :func:`_pxf`): a notice
      stays at a fixed screen anchor while its text changes. A line joins the
      matching cluster with the nearest centre (the first on a tie); clusters are
      looked up in bands of :data:`NOTICE_BAND` px, the most half a text height can
      reach.
    * A cluster needs ``params.notice_min_bursts`` bursts and :data:`NOTICE_MIN_FRAMES`
      frames, and fewer than :data:`NOTICE_SCOREBOARD_SHARE` of its frames with
      ``params.menu_jump`` times the source's median box count (a partial scoreboard).
    * A notice changes text. A cluster is a label (:func:`_steady`) when one or two
      texts, OCR variants counted as one (:func:`_text_groups`), make up
      ``params.notice_steady_share`` of its lines and it shows in more than
      ``params.notice_steady_bursts`` bursts per text, in at least
      ``params.notice_steady_frames`` of the frames of those bursts; it is a gauge when
      ``params.notice_readout_share`` of its lines are readouts (:func:`_readout`:
      ``params.notice_readout_chars`` letters and digits at most, with a digit or mixed
      case) of at most ``params.notice_readout_texts`` texts (digits left out).
    * Its rectangle spans the 5th to 95th percentile of the line edges; rectangles
      stacked within :data:`NOTICE_MERGE_GAP` text heights that overlap horizontally
      by :data:`NOTICE_MERGE_OVERLAP` merge, labels and gauges too; a merged rectangle
      is dropped when labels and gauges make up ``params.notice_steady_share`` of its
      lines (a block of menu labels). Padding: :data:`NOTICE_PAD_Y` px up and
      down (on the picture most of its frames show, :func:`_px`), :data:`NOTICE_PAD_X` of the
      width on the side(s) the text grows to (both for centred text, right for left-aligned,
      left for right-aligned). A rectangle
      over :data:`NOTICE_MAX_AREA` of the picture most of its frames show
      (:func:`_common_picture`) or taller than
      :data:`NOTICE_MAX_LINES` lines is dropped; overlaps with covered regions that
      are not height-gated are cut off.
    * The ``params.notice_max_regions`` best (bursts x distinct texts), less the
      ``existing`` outside regions the covered preset already has, are named
      ``extra_notice``, ``extra_notice2``, ... (never a name in ``covered``).

    Returns:
        Proposals ``{name, kind: "notice", x, y, w, h, score, evidence}`` (the
        final, padded rectangle; ``evidence["outside"]`` is True), best first.
    """
    if params.notice_max_regions <= existing or not game_frames:
        return []
    n_frames = len(game_frames)
    per_source: dict[str, list[dict[str, Any]]] = {}
    for f in game_frames:
        per_source.setdefault(_src(f), []).append(f)
    median = {s: float(np.median([len(f["boxes"]) for f in fs])) for s, fs in per_source.items()}
    static_texts: dict[str, set[str]] = {}
    for s, fs in per_source.items():
        seen: dict[str, int] = {}
        for f in fs:
            for key in {_static_key(b["text"]) for b in f["boxes"]} - {""}:
                seen[key] = seen.get(key, 0) + 1
        static_texts[s] = {k for k, c in seen.items() if c >= NOTICE_STATIC_SHARE * len(fs)}
    busy: set[str] = set()  # frames with a box-count jump (partial scoreboards)
    pics: dict[str, Picture] = {}  # frame id -> its picture
    fixed = bigtext_region()  # as ``covered`` carries it: HudPreset.all_regions() is unplaced
    placed: dict[Picture, tuple[Region, ...]] = {}  # picture -> ``covered`` read on it
    lines: list[dict[str, Any]] = []
    order = sorted(game_frames, key=lambda f: (_src(f), int(f["burst"]), int(f.get("k", 0))))
    for f in order:
        src = _src(f)
        if median[src] > 0 and len(f["boxes"]) >= params.menu_jump * median[src]:
            busy.add(str(f["id"]))
        pic = pics[str(f["id"])] = _picture(f)
        if pic not in placed:
            # the generic big-text check is read on each source's own picture (#1949)
            placed[pic] = tuple(bigtext_region(pic) if r == fixed else r for r in covered)
        cover = placed[pic]
        left = []
        for b in f["boxes"]:
            h = b["y1"] - b["y0"]
            if not NOTICE_MIN_H * pic.scale <= h <= NOTICE_MAX_H * pic.h or _is_covered(
                b, cover, pic.scale
            ):
                continue
            if _static_key(b["text"]) in static_texts[src]:
                continue
            if static_mask[_cells(b, grid)].mean() >= NOTICE_STATIC_CELLS:
                continue
            left.append(b)
        for ln in _frame_lines(left):
            if notice_letters(str(ln["text"])):
                lines.append(ln | {"fid": str(f["id"]), "bkey": (src, int(f["burst"]))})
    clusters: list[list[dict[str, Any]]] = []
    means: list[dict[str, float]] = []
    # cluster indices by band of their mean centre: a match is within half a text height
    # (at most NOTICE_BAND px), so only the line's band and its two neighbours can hold one
    bands: dict[int, set[int]] = {}
    for ln in lines:
        best = None
        anchor = _pxf(NOTICE_ANCHOR_PX, pics[ln["fid"]])  # on the line's picture (#1571)
        band = int(ln["cy"] // NOTICE_BAND)
        near = sorted(i for d in (-1, 0, 1) for i in bands.get(band + d, ()))
        for i in near:
            m = means[i]
            if (
                abs(ln["cy"] - m["cy"]) <= 0.5 * m["h"]
                and abs(ln["h"] - m["h"]) <= NOTICE_H_TOL * max(ln["h"], m["h"])
                and min(abs(ln[a] - m[a]) for a in ("x0", "x1", "cx")) <= anchor
            ) and (best is None or abs(ln["cy"] - m["cy"]) < abs(ln["cy"] - means[best]["cy"])):
                best = i
        if best is None:
            best = len(clusters)
            clusters.append([ln])
            means.append({a: float(ln[a]) for a in ("cy", "h", "x0", "x1", "cx")})
        else:
            bands[int(means[best]["cy"] // NOTICE_BAND)].discard(best)
            clusters[best].append(ln)
            n = len(clusters[best])
            for a in means[best]:
                means[best][a] += (ln[a] - means[best][a]) / n
        bands.setdefault(int(means[best]["cy"] // NOTICE_BAND), set()).add(best)
    candidates: list[list[dict[str, Any]]] = []
    why: dict[str, int] = {}
    for c in clusters:
        frames = {ln["fid"] for ln in c}
        checks = (
            ("bursts", len({ln["bkey"] for ln in c}) < params.notice_min_bursts),
            ("frames", len(frames) < NOTICE_MIN_FRAMES),
            ("scoreboard", len(frames & busy) >= NOTICE_SCOREBOARD_SHARE * len(frames)),
        )
        stop = next((name for name, hit in checks if hit), None)
        if stop is not None:
            why[stop] = why.get(stop, 0) + 1
            continue
        # a label or gauge line still merges with a stacked notice (a fixed heading over a
        # changing line) but is dropped on its own or when labels make up the merged one
        readouts = [
            _static_key(str(ln["text"]))
            for ln in c
            if _readout(str(ln["text"]), params.notice_readout_chars)
        ]
        gauge = (
            len(readouts) >= params.notice_readout_share * len(c)
            and len(_text_groups(readouts)) <= params.notice_readout_texts
        )
        fail = "steady" if _steady(c, params) else "readout" if gauge else None
        candidates.append([ln | {"fail": fail} for ln in c])
    kept: list[list[dict[str, Any]]] = []
    for c in _merge_stacked(candidates):
        fails = [ln["fail"] for ln in c if ln["fail"]]
        if len(fails) == len(c):
            why[fails[0]] = why.get(fails[0], 0) + 1
        elif len(fails) >= params.notice_steady_share * len(c):  # a block of labels
            why["labels"] = why.get("labels", 0) + 1
        else:
            kept.append(c)
    trims = tuple(r for r in covered if not _height_gated(r))
    out: list[dict[str, Any]] = []
    for c in kept:
        st = _cluster_stats(c, n_frames)
        x0, y0, x1, y1 = _core_rect(c)
        med_h = st["median_text_h"]
        if y1 - y0 > NOTICE_MAX_LINES * NOTICE_MERGE_GAP * med_h:
            why["tall"] = why.get("tall", 0) + 1
            continue
        keep = ((x0 + x1) / 2, (y0 + y1) / 2)
        pic = _common_picture(pics[ln["fid"]] for ln in c)
        pad_y = _px(NOTICE_PAD_Y, pic)
        pad = NOTICE_PAD_X * (x1 - x0)
        grow_left = pad if st["anchor"] in ("centre", "right") else 0
        grow_right = pad if st["anchor"] in ("centre", "left") else 0
        rect: tuple[int, int, int, int] | None = (
            max(0, round(x0 - grow_left)),
            max(0, y0 - pad_y),
            min(REF_W, round(x1 + grow_right)),
            min(REF_H, y1 + pad_y),
        )
        for r in trims:
            if rect is not None:
                rect = _trim(rect, r, keep)
        if rect is None:
            why["covered"] = why.get("covered", 0) + 1
            continue
        if (rect[2] - rect[0]) * (rect[3] - rect[1]) > NOTICE_MAX_AREA * pic.w * pic.h:
            why["large"] = why.get("large", 0) + 1
            continue
        samples = list(dict.fromkeys(str(ln["text"]) for ln in c))[:NOTICE_SAMPLES]
        out.append(
            {
                "kind": "notice",
                "x": rect[0],
                "y": rect[1],
                "w": rect[2] - rect[0],
                "h": rect[3] - rect[1],
                "score": float(st["bursts"] * st["distinct"]),
                "evidence": {"outside": True, **st, "samples": samples} | _picture_note(pic),
            }
        )
    out.sort(key=lambda p: (-p["score"], p["y"], p["x"]))
    out = out[: max(0, params.notice_max_regions - existing)]
    taken = {r.name for r in covered}
    k = 1
    for p in out:
        while (name := "extra_notice" if k == 1 else f"extra_notice{k}") in taken:
            k += 1
        p["name"] = name
        taken.add(name)
    logger.debug(
        "Outside notices: %d text lines outside %d covered regions, %d clusters, %d kept "
        "(dropped: %s), %d proposed",
        len(lines),
        len(covered),
        len(clusters),
        len(kept),
        ", ".join(f"{reason} {c}" for reason, c in sorted(why.items())) or "none",
        len(out),
    )
    return out


def notice_region(proposal: dict[str, Any]) -> dict[str, Any]:
    """The preset region entry of a :func:`notice_proposals` proposal: a ``notice``
    region on the det gate, every 3rd frame, detected at 0.6x for text of
    :data:`NOTICE_BIG_TEXT_H` px or more (times the scale of the picture it was found on,
    ``evidence["picture"]``), marked ``"origin": "outside"``."""
    pic = Picture.from_key(proposal["evidence"].get("picture"))
    big = proposal["evidence"]["median_text_h"] >= NOTICE_BIG_TEXT_H * pic.scale
    r = Region(
        proposal["name"],
        proposal["x"],
        proposal["y"],
        proposal["w"],
        proposal["h"],
        "notice",
        gate="det",
        every=3,
        det_scale=0.6 if big else 1.0,
    )
    return r.key() | {"origin": "outside"}


# --------------------------------------------------------------------------- output


# discovery's px limits on a picture inside a frame that is not 16:9 (``discovery.geometry`` of
# its preset, absent on 16:9 ones): 1: they follow the picture (#1571)
GEOMETRY_VERSION = 1


def stale_geometry(data: Any) -> bool:
    """Whether ``data`` is a discovered preset of footage that is not 16:9 whose
    ``discovery.geometry`` is not :data:`GEOMETRY_VERSION` (made before its px limits followed
    the picture, #1571); a 16:9 preset never is."""
    if not isinstance(data, dict) or data.get("source") != "discovered":
        return False
    disc = data.get("discovery")
    if not isinstance(disc, dict):
        return False
    res = disc.get("source_resolution")
    if disc.get("geometry") == GEOMETRY_VERSION or not isinstance(res, list) or len(res) != 2:
        return False
    try:
        w, h = float(res[0]), float(res[1])
    except (TypeError, ValueError):
        return False
    return h > 0 and not is_ref_aspect(w, h)


MAX_REGIONS = 6  # proposals_to_regions keeps at most this many regions (score regions aside)
REGION_PAD = 12  # px a proposal's region is padded by, on its picture (:func:`_padded`)


def proposals_to_regions(proposals: list[dict[str, Any]]) -> list[Region]:
    """Turn the best proposals into :class:`Region` objects (padded by :data:`REGION_PAD`,
    clipped).

    Every ``feed``, ``banner`` and ``notice`` proposal of :data:`MIN_REGION_SCORE` or more
    is a candidate; the :data:`MAX_REGIONS` slots go to the best feed, then the banners, then
    the notices by score, then the other feeds by score (a real second feed gets a slot when
    there is room). ``feed`` regions keep the det gate at full rate; banners and notices are
    sampled at a third of the OCR rate. ``dynamic`` proposals are left out
    unless nothing else was found. ``score`` proposals become ``score`` regions after
    them (:func:`score_region`), not counted in :data:`MAX_REGIONS`.
    """
    # every feed of MIN_REGION_SCORE or more: a strong feed (or chat scored as one) does not
    # drop a second real feed; the label step (apply_labels) sorts chat out (#1085 A145)
    ok = [
        p
        for p in proposals
        if p["kind"] in ("feed", "banner", "notice") and p["score"] >= MIN_REGION_SCORE
    ]
    # weak feeds (chat among them) must not take the slots of banners and notices: the best
    # feed, the banners, the notices by score, then the other feeds by score
    feeds = sorted((p for p in ok if p["kind"] == "feed"), key=lambda p: -p["score"])
    banners = [p for p in ok if p["kind"] == "banner"]
    notices = sorted((p for p in ok if p["kind"] == "notice"), key=lambda p: -p["score"])
    keep = feeds[:1] + banners + notices + feeds[1:]
    keep = keep or [p for p in proposals if p["kind"] not in ("readout", "popup", "score")]
    out = []
    for p in keep[:MAX_REGIONS]:
        kind = {"feed": "feed", "banner": "banner", "notice": "notice"}.get(p["kind"], "notice")
        out.append(_padded(p, kind))
    return out + [score_region(p) for p in proposals if p["kind"] == "score"]


def score_region(p: dict[str, Any]) -> Region:
    """The ``score`` region of a :func:`score_proposals` proposal: padded by
    :data:`REGION_PAD` px (on its picture, :func:`_padded`), read
    in full (detection and recognition) on every :data:`SCORE_EVERY`-th frame at
    :data:`SCORE_UPSCALE` x. When every value seen had one digit, the sides grow to at least
    one digit width (0.6 of the text height), so a later two-digit value is not clipped."""
    r = _padded(p, "score")
    if all(v < 10 for v in p.get("evidence", {}).get("values", [10])):
        pad = _px(REGION_PAD, _proposal_picture(p))
        dx = max(pad, round(0.6 * p["evidence"].get("median_text_h", p["h"])))
        x = max(0, p["x"] - dx)
        r = replace(r, x=x, w=min(REF_W - x, p["w"] + 2 * dx))
    return replace(r, gate="read", every=SCORE_EVERY, upscale=SCORE_UPSCALE)


def _proposal_picture(p: dict[str, Any]) -> Picture:
    """The picture proposal ``p`` was measured against (``evidence["picture"]``; FULL without)."""
    return Picture.from_key((p.get("evidence") or {}).get("picture"))


def _padded(p: dict[str, Any], kind: str, pad: int | None = None) -> Region:
    """The :class:`Region` of proposal ``p``, padded by ``pad`` px (None: :data:`REGION_PAD`
    on the picture it was measured against, :func:`_px`, #1571) and clipped to the frame."""
    if pad is None:
        pad = _px(REGION_PAD, _proposal_picture(p))
    x, y = max(0, p["x"] - pad), max(0, p["y"] - pad)
    w = min(REF_W - x, p["w"] + 2 * pad)
    h = min(REF_H - y, p["h"] + 2 * pad)
    return Region(p["name"], x, y, w, h, kind, gate="det", every=1 if kind == "feed" else 3)


def _overlap(a: Region, b: Region) -> int:
    """Area (reference px) where regions ``a`` and ``b`` overlap."""
    w = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    h = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    return max(0, w) * max(0, h)


def apply_labels(
    proposals: list[dict[str, Any]],
    labels: dict[str, dict[str, str]],
    regions: list[Region],
    extra_regions: list[dict[str, Any]],
) -> tuple[list[Region], list[dict[str, Any]]]:
    """Regions after the vision model's ``labels`` (name -> ``{"label", "model"}``,
    :mod:`cutpoint.events.feed_labels`).

    * ``kill_feed``: the proposal is a ``feed`` region (padded, full rate), put first; one that
      was a notice region of the outside text (``extra_regions``) leaves that list.
    * ``player_popup``: a ``feed``, ``notice`` or ``banner`` region (#1571) is a
      ``player_popup`` region (read as a notice is, every 3rd frame; its kill lines are the
      player's kills), an outside notice region too, and a score popup proposal (``popup``,
      no region of the rules) gets one (padded, #1534).
    * A rule-made ``feed`` region labelled ``chat`` is left out: chat is no kill feed and none
      of its text is HUD (#1479). One labelled anything else but ``kill_feed`` becomes a
      ``notice`` (read as text, not as kills); one labelled ``player_popup`` is that region.
    * A proposal whose label has ``"into"`` is a part of the HUD map's kill feed region of that
      name (:func:`cutpoint.events.hud_map.settle`, #1706): its region, a rule-made or an
      outside notice one, is left out.
    * Every other region stays as the rules made it. Each region keeps its model label as
      ``label`` in the preset (:func:`discover_regions`), ignored when it is read.
    """
    by_name = {p["name"]: p for p in proposals}
    parts = {n for n, v in labels.items() if v.get("into")}
    feeds = [
        n
        for n, v in labels.items()
        if v["label"] == "kill_feed" and n in by_name and n not in parts
    ]

    out: list[Region] = []
    for n in feeds:
        p = by_name[n]
        if p.get("evidence", {}).get("outside"):  # notice_proposals padded it already
            r = Region(p["name"], p["x"], p["y"], p["w"], p["h"], "feed", gate="det", every=1)
        else:
            r = _padded(p, "feed")
        # one read of the feed is enough
        if not any(_overlap(r, o) >= 0.6 * min(r.w * r.h, o.w * o.h) for o in out):
            out.append(r)
    popups = {n for n, v in labels.items() if v["label"] == "player_popup"}
    for r in regions:
        if r.name in feeds or r.name in parts:
            continue
        got = labels.get(r.name, {}).get("label")
        if r.kind == "feed" and got == "chat":
            continue
        if r.kind in ("feed", "notice", "banner") and got == "player_popup":
            r = replace(r, kind="player_popup", every=3)
        elif r.kind == "feed" and got not in (None, "kill_feed"):
            r = Region(r.name, r.x, r.y, r.w, r.h, "notice", gate=r.gate, every=3)
        out.append(r)
    have = {r.name for r in out}
    out += [
        _padded(by_name[n], "player_popup")
        for n in sorted(popups)
        if n in by_name and by_name[n]["kind"] == "popup" and n not in have
    ]
    extra = [
        e | ({"kind": "player_popup"} if e["name"] in popups else {})
        for e in extra_regions
        if e["name"] not in feeds and e["name"] not in parts
    ]
    return out, extra


def _on_reference(img: np.ndarray) -> np.ndarray:
    """A frame drawn where it sits in the reference (:func:`~cutpoint.events.regions.ref_map`),
    black around it."""
    import cv2  # noqa: PLC0415

    m = ref_map(img.shape[1], img.shape[0])
    x, y = round(m.ox), round(m.oy)
    w = min(REF_W - x, round(img.shape[1] * m.to_ref_x))
    h = min(REF_H - y, round(img.shape[0] * m.to_ref_y))
    out = np.zeros((REF_H, REF_W, 3), np.uint8)
    out[y : y + h, x : x + w] = cv2.resize(img, (w, h))
    return out


def _on_grid(cells: np.ndarray, grid: Grid) -> np.ndarray:
    """A per-cell map of ``grid`` as a reference-size image (cell values, nearest)."""
    import cv2  # noqa: PLC0415

    big = cv2.resize(
        cells, (grid.gw * grid.cell, grid.gh * grid.cell), interpolation=cv2.INTER_NEAREST
    )
    if grid == GRID:
        return big
    out = np.zeros((REF_H, REF_W), cells.dtype)
    h, w = min(REF_H - grid.oy, big.shape[0]), min(REF_W - grid.ox, big.shape[1])
    out[grid.oy : grid.oy + h, grid.ox : grid.ox + w] = big[:h, :w]
    return out


def write_overlay(
    frames: list[dict[str, Any]],
    frame_dir: Path,
    maps: dict[str, Any],
    proposals: list[dict[str, Any]],
    path: Path,
) -> None:
    """Mean gameplay frame + dynamic-text heat map + proposed rectangles."""
    import cv2  # noqa: PLC0415

    acc, n = None, 0
    for f in frames[:: max(1, len(frames) // 40)]:
        img = read_image(frame_dir / f["frame"])
        if img is None:
            continue
        img = _on_reference(img).astype(np.float32)
        acc = img if acc is None else acc + img
        n += 1
    base = (
        (acc / max(1, n) * 0.6).astype(np.uint8)
        if acc is not None
        else np.zeros((REF_H, REF_W, 3), np.uint8)
    )
    grid = maps.get("grid", GRID)
    heat = _on_grid((np.clip(maps["chg"] * (maps["occ"] > 0), 0, 1) * 255).astype(np.uint8), grid)
    colored = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    mask = heat > 20
    base[mask] = (0.5 * base[mask] + 0.5 * colored[mask]).astype(np.uint8)
    static = _on_grid(maps["static"].astype(np.uint8), grid).astype(bool)
    base[static] = (0.5 * base[static] + np.array([60, 60, 60])).astype(np.uint8)
    colors = {
        "feed": (0, 255, 0),
        "banner": (0, 200, 255),
        "notice": (255, 200, 0),
        "dynamic": (200, 200, 200),
        "score": (0, 128, 255),
    }
    for p in proposals:
        outside = p.get("evidence", {}).get("outside")
        c = (255, 0, 255) if outside else colors.get(p["kind"], (255, 255, 255))
        cv2.rectangle(base, (p["x"], p["y"]), (p["x"] + p["w"], p["y"] + p["h"]), c, 3)
        cv2.putText(
            base,
            f"{p['name']} {p['score']:.2f}",
            (p["x"] + 4, max(20, p["y"] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            c,
            2,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jpeg(path, base, 85)


def discover_regions(
    sources: list[Source],
    out_dir: Path,
    game: str,
    params: DiscoverParams | None = None,
    on_frame: Callable[[int, int], None] | None = None,
    covered: tuple[Region, ...] | None = None,
    outside: int = 0,
    labeler: Callable[[list[dict[str, Any]], list[dict[str, Any]], Path], dict[str, Any]]
    | None = None,
    keep_src_keys: set[str] | None = None,
    hud_mapper: Any = None,
    make_engine: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Run discovery on ``sources`` and write the proposal into ``out_dir``.

    Args:
        sources: Sources of one game (decoded at the sampled times only).
        out_dir: Folder for ``frames/``, ``ocr.jsonl``, ``overlay.jpg`` and
            ``proposal.json`` (usually ``<project>/discovery/<game>``).
        game: Preset key the proposal is for.
        params: Sampling / clustering parameters.
        on_frame: Called with (frames OCR'd or read from the cache, frames planned)
            as the sampling goes on.
        covered: The regions of the game's existing preset (with the big-text
            region, :meth:`~cutpoint.events.regions.HudPreset.all_regions`); None
            when it has none.
        outside: How many ``"origin": "outside"`` regions that preset already has;
            they count against ``params.notice_max_regions``.
        labeler: Names what each proposal is (:func:`cutpoint.events.feed_labels.make_labeler`;
            called with the proposals, the gameplay frames and their folder); None, or
            no labels: the rules above decide alone.
        keep_src_keys: Cluster only the OCR records of these sources (their ``src_key``,
            see :func:`_src`); the burst plan stays that of all ``sources``, so a run
            after one that read them all reads nothing again (the HUD fit check drops the
            sources of another game this way).
        hud_mapper: The vision HUD map (:func:`cutpoint.events.hud_map.make_mapper`; called
            with the proposals, the gameplay frames and their folder before ``labeler``, and
            its ``release()`` after it); None, or no map: as without it.
        make_engine: The OCR engine of the run, as for :func:`_ocr_frames`.

    Returns:
        The proposal: a preset dict (``game``, ``regions``, ``banner_phrases``,
        ``discovery`` stats, per-region evidence, the HUD fit check's reference
        grid of where the sources' edge text lands (``fit_ref``, see
        :mod:`cutpoint.events.game_fit`) and the ids of the OCR records
        the run used, ``frames``, since ``ocr.jsonl`` can still hold records of an earlier,
        incomplete run). Extra notice regions where text shows outside every covered region
        (:func:`notice_proposals`, marked ``"origin": "outside"``) are added to
        ``regions`` when ``covered`` is None (the discovered regions and the
        big-text region count as covered), else listed in ``suggested_regions``
        only, as are the ``score`` regions when the preset has none. When ``labeler`` labelled proposals, ``discovery.labels`` holds the labels (see
        :func:`apply_labels`); when the vision model answered (labels or a HUD map),
        ``discovery.label_v`` is :data:`~cutpoint.events.feed_labels.LABEL_VERSION`. When ``hud_mapper`` made a map, ``discovery.hud_map`` holds it
        (:mod:`cutpoint.events.hud_map`): the proposals it settled are labelled (and not asked
        about again), and its regions on no proposal are added, marked ``"origin": "vision"``.
        ``discovery.vision_incomplete`` names the steps a vision timeout left without answers
        (``hud_mapper.timed_out``: the HUD map, the feed labels); absent when none.
    """
    params = params or DiscoverParams()
    t0 = time.perf_counter()
    bursts = plan_bursts(sources, params.bursts)
    if keep_src_keys is None:
        logger.info(
            "Region discovery for %s: %d bursts x %d frames over %d source(s)",
            game,
            len(bursts),
            params.burst_frames,
            len(sources),
        )
    else:  # the counts of the kept sources: their frames were read by the run before
        logger.info(
            "Region discovery for %s again: %d bursts x %d frames over %d source(s), "
            "from the frames already read",
            game,
            sum(src_key(s) in keep_src_keys for s, _ in bursts),
            params.burst_frames,
            sum(src_key(s) in keep_src_keys for s in sources),
        )
    frames = _ocr_frames(
        bursts, params, out_dir / "frames", out_dir / "ocr.jsonl", on_frame, make_engine
    )
    if keep_src_keys is not None:
        frames = [f for f in frames if _src(f) in keep_src_keys]
    frames = _add_pictures(frames, sources, out_dir / "frames")
    proposals, maps = cluster_regions(frames, params)
    where = f"discovery {game}"
    regions = guard_regions(proposals_to_regions(proposals), where)
    game_frames = gameplay_frames(frames, params)
    # unplaced: notice_proposals places it on each frame's own picture, as the reader does
    cover = covered if covered is not None else (*regions, bigtext_region())
    # score popups are not read, but their labels are no notices either
    cover += tuple(_padded(p, "notice") for p in proposals if p["kind"] == "popup")
    # a preset's own score readout, or the one discovery suggests for it
    scores = [r for r in regions if r.kind == "score"]
    if covered is not None:
        cover += tuple(scores)
        if any(r.kind == "score" for r in covered):
            scores = []
    extra = notice_proposals(game_frames, cover, params, maps["static"], outside, maps["grid"])
    extra_regions = [notice_region(p) for p in extra]
    proposals += extra
    hud: dict[str, Any] | None = None
    settled: dict[str, dict[str, str]] = {}
    vision: list[Region] = []
    excl: list[tuple[int, int, int, int]] = []
    if (hud_mapper is not None or labeler) and make_engine is not None:
        getattr(make_engine, "release", lambda: None)()  # not loaded during the vision calls
    try:
        if hud_mapper is not None:
            hud = hud_mapper(proposals, game_frames, out_dir / "frames")
        if hud:
            from cutpoint.events import hud_map  # noqa: PLC0415 (it imports this module)

            taken = {p["name"] for p in proposals} | {r.name for r in regions}
            taken |= {e["name"] for e in extra_regions}
            settled, vision, excl = hud_map.settle(hud, proposals, taken)
        rest = [p for p in proposals if p["name"] not in settled]
        labels = labeler(rest, game_frames, out_dir / "frames") if labeler else {}
    finally:
        if hud_mapper is not None:
            hud_mapper.release()
    # the steps a vision timeout left without answers: the preset is discovered again (#1086)
    incomplete: list[str] = (
        hud_mapper.timed_out(out_dir / "frames")
        if hud_mapper is not None and hasattr(hud_mapper, "timed_out")
        else []
    )
    labels = settled | labels
    if labels:
        regions, extra_regions = apply_labels(proposals, labels, regions, extra_regions)
        regions = guard_regions(regions, where)
    if vision or excl:
        from cutpoint.events import hud_map  # noqa: PLC0415

        regions, extra_regions = hud_map.apply(
            regions, extra_regions, vision, excl, labels, game_frames
        )
        regions = guard_regions(regions, where)
    vision_names = {r.name for r in vision}
    from cutpoint.events import hud_map  # noqa: PLC0415 (it imports this module)

    # a region inside another of its kind only repeats its reads (#1083)
    regions = hud_map.drop_contained(regions, vision_names)
    extra_regions = [e for e in (guard_entry(e, where) for e in extra_regions) if e is not None]
    extra_labelled = [
        e | ({"label": labels[e["name"]]["label"]} if e["name"] in labels else {})
        for e in extra_regions
    ]
    info = probe(sources[0].io_path) if sources else None
    write_overlay(
        game_frames,
        out_dir / "frames",
        maps,
        proposals,
        out_dir / "overlay.jpg",
    )
    names = {r.name for r in regions if r.kind == "feed"}
    icon = any(p["evidence"].get("icon_feed") for p in proposals if p.get("name") in names)
    # a feed the model named has no kill words to learn: its icon lines are the kills
    icon = icon or any(labels.get(n, {}).get("label") == "kill_feed" for n in names)
    icon = icon or bool(names & vision_names)  # ...and so has one the HUD map pointed at
    feed_cfg: dict[str, Any] = {"row_notices": True} if icon else {}
    rects = [(r.x, r.y, r.w, r.h) for r in regions if r.kind == "feed"]
    newest, votes = feed_newest(game_frames, rects)
    if newest == "top":  # the feed parser reads the bottom row as the newest by default
        feed_cfg["newest"] = "top"
    from cutpoint.events.feed_labels import LABEL_VERSION  # noqa: PLC0415 (it imports this module)
    from cutpoint.events.hud_map import FEED_PARTS_VERSION  # noqa: PLC0415

    preset = {
        "game": game,
        "source": "discovered",
        "regions": [
            r.key()
            | ({"label": labels[r.name]["label"]} if r.name in labels else {})
            | ({"origin": "vision"} if r.name in vision_names else {})
            | ({"label": "kill_feed"} if r.name in vision_names and r.kind == "feed" else {})
            for r in regions
        ]
        + (extra_labelled if covered is None else []),
        "banner_phrases": [],
        # an icon feed's other rows ("Kip has left the game") are notices
        **({"feed": feed_cfg} if feed_cfg else {}),
        "discovery": {
            **maps["stats"],
            **({"feed_newest": votes} if rects else {}),
            **({"labels": labels} if labels else {}),
            # the vision model answered: labelled with this version (discover_run re-labels a
            # preset of an older one once)
            **({"label_v": LABEL_VERSION} if labels or hud else {}),
            # ...but a vision call timed out: discover_run discovers it again when the model
            # answers, and records no attempt (#1086)
            **({"vision_incomplete": incomplete} if incomplete else {}),
            **({"hud_map": hud} if hud else {}),
            # the map's kill feed took in the proposals it holds (discover_run discovers a
            # preset with an older one again once, #1706)
            **({"feed_parts": FEED_PARTS_VERSION} if hud else {}),
            "params": asdict(params),
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "source_resolution": [info.width, info.height] if info else None,
            "mapping": REF_VERSION,
            # non-16:9 footage: discovery's px limits follow the picture (#1571); a preset
            # without it is discovered again once (discover_run)
            **(
                {"geometry": GEOMETRY_VERSION}
                if info and info.height > 0 and not is_ref_aspect(info.width, info.height)
                else {}
            ),
            "proposals": proposals,
            "frames": [f["id"] for f in frames],  # this run's OCR records
        },
    }
    if covered is not None:  # a preset without a score readout is suggested the discovered one
        preset["suggested_regions"] = extra_labelled + [r.key() for r in scores]
    from cutpoint.events import game_fit  # noqa: PLC0415

    # where this game's edge text lands (edge-cell grid of its picture), for the HUD fit check;
    # its records carry their picture too, so its menu test picks these frames (#1591)
    fit_frames = gameplay_frames(frames, params)
    preset["discovery"]["fit_ref"] = game_fit.profile(fit_frames, params.min_score).ref()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache.save_json(out_dir / "proposal.json", preset)
    logger.info(
        "Discovery: %d gameplay / %d menu frames, %d proposals (%s) in %.0fs; overlay %s",
        maps["stats"]["gameplay_frames"],
        maps["stats"]["menu_frames"],
        len(proposals),
        ", ".join(f"{p['name']}@{p['x']},{p['y']} {p['w']}x{p['h']}" for p in proposals[:6]),
        time.perf_counter() - t0,
        out_dir / "overlay.jpg",
    )
    if extra:  # rectangles and counts only: OCR text stays in proposal.json
        logger.info(
            "Discovery: text shows outside the %s regions; %s %d extra notice region(s): %s",
            "preset's" if covered is not None else "discovered",
            "suggesting" if covered is not None else "adding",
            len(extra),
            ", ".join(
                f"{p['name']}@{p['x']},{p['y']} {p['w']}x{p['h']} "
                f"({p['evidence']['bursts']} bursts, {p['evidence']['frames']} frames)"
                for p in extra
            ),
        )
    return preset


# What stays in discovery/<game>/proposal.json only: OCR text samples (player names, chat lines)
# and the OCR record ids (source file names) never go into an installed preset (A647).
PROPOSAL_ONLY = ("proposals", "frames")


def installable(proposal: dict[str, Any]) -> dict[str, Any]:
    """The preset :func:`discover_regions` made, as it is installed: its ``discovery`` without
    :data:`PROPOSAL_ONLY` (``proposal.json`` keeps them)."""
    disc = proposal.get("discovery")
    if not isinstance(disc, dict):
        return proposal
    return proposal | {"discovery": {k: v for k, v in disc.items() if k not in PROPOSAL_ONLY}}


def proposal_frames(path: Path) -> list[str] | None:
    """The OCR record ids of the ``proposal.json`` at ``path`` (``discovery.frames``); None
    when it is missing, unreadable or has none."""
    data = cache.load_json(path) if path.is_file() else None
    disc = data.get("discovery") if isinstance(data, dict) else None
    ids = disc.get("frames") if isinstance(disc, dict) else None
    return [str(i) for i in ids] if isinstance(ids, list) else None


__all__ = [
    "DiscoverParams",
    "boxes_in",
    "cluster_regions",
    "discover_regions",
    "gameplay_frames",
    "installable",
    "notice_proposals",
    "notice_region",
    "proposal_frames",
    "read_ocr_samples",
    "score_proposals",
    "score_region",
    "score_value",
]
