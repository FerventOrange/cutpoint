"""Layer 1b: on-screen events (kill feed, round banners, notices) via OCR.

One sequential ffmpeg pass per source decodes only the bounding box of the
game's HUD regions at a low frame rate (the probed GPU decoder when it works) and
pipes raw BGR frames to numpy. Each region is OCR'd with RapidOCR (CPU) only
when its gate lets it through: the text layout RapidOCR detects changed ("det", which
skips the vast majority of frames) or on every frame the region is due ("read").

Events: ``{t, end, type, text, confidence, region, ...}`` with type one of
``kill`` (and the other feed verbs), ``banner``, ``notice``, ``bigtext``, ``multikill`` and
``score`` (a "score" region's number stepped by one,
:class:`~cutpoint.events.score_readout.ScoreTracker`).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np

from cutpoint import cache
from cutpoint.errors import FFmpegError, is_out_of_memory
from cutpoint.events import ocr_raw
from cutpoint.events.common import Source, layer_cache_path, rotation_key
from cutpoint.events.menu_rules import _union
from cutpoint.events.ocr_engine import OcrEngine
from cutpoint.events.ocr_read import (
    DET_SKIP_MAX_DIFF,
    DET_SKIP_SCALE,
    DET_SKIP_TILE,
    MIN_TEXT_SCORE,
    READ_GEOMETRY_VERSION,
    FrameRec,
    OcrInterpretation,
    OcrReader,
    effective_det_scale,
)
from cutpoint.events.picture import Picture, cached_picture, source_picture
from cutpoint.events.regions import (
    REF_VERSION,
    HudPreset,
    Region,
    game_key_for_path,
    is_ref_aspect,
    load_preset,
    ref_map,
    scaled,
)
from cutpoint.events.tracker import FUZZY, PERSIST_S
from cutpoint.ffmpeg_utils import READ_ERROR_RE, decode_raw, gpu_pass_for, probe
from cutpoint.imageio import write_png

logger = logging.getLogger(__name__)


@dataclass
class OcrParams:
    """Tunable parameters for :func:`detect_ocr_events` (all go into the cache key)."""

    fps: float = 3.0
    game: str = "auto"
    player_tags: tuple[str, ...] = ()  # config.json ``player_tags`` (or ``--player``)
    hwaccel: bool = True
    project: Path | None = None  # for project-local presets (not part of the key)
    # skip the det gate of a region that has not changed (DET_SKIP_*); config.json
    # ``ocr_det_skip`` or ``--ocr-det-skip``. In the raw read's key, so in the key through it
    det_skip: bool = False
    # the discovery asks the vision model for a HUD map (#1485); config.json ``hud_map`` or
    # ``--hud-map``. Not in the key: a map shows in the preset's regions, which are in the key
    hud_map: bool = True

    def key(self, game: str | None, preset: HudPreset | None = None) -> dict[str, Any]:
        """Cache key (hwaccel does not change results, so it is left out).

        :func:`detect_ocr_events` adds the hash of the raw read's key (``"raw"``,
        which includes the RapidOCR version), so results are read again after a
        RapidOCR upgrade.
        """
        key = {
            "fps": self.fps,
            "game": game,
            "tags": list(self.player_tags),
            "min_text_score": MIN_TEXT_SCORE,
            "fuzzy": FUZZY,
            "persist_s": PERSIST_S,
            "regions": [r.key() for r in (preset.all_regions() if preset else ())],
            "v": 4,  # 4: no built-in presets, no ``extra``
        }
        if preset is not None:
            key["preset"] = preset.key() | {"interp": GENERIC_VERSION}
        return key


# bump when the generic (JSON preset) interpretation changes; 7: menu frames give no
# events (:func:`menu_rules`), multi-word phrases and feed kill words match whole words only;
# 8: static screens are menus too (:func:`static_frames`); 9: menu frames keep feed sightings
# and kills, a static screen without new menu text must hold still MENU.static_bare_min_s;
# 10: new menu text is MENU.static_text_lines texts that stay for MENU.static_text_share of the part;
# 11: screens with MENU.text_lines lines of new text that stay, MENU.text_together first read together,
# are menus too (:func:`text_frames`)
# 12: "row_notices" feeds without team colours read icon kill lines ("name [icon] name",
# FeedParser._icon_line) and other rows as notices; icon kill events keep their most complete
# names and are dropped on menu frames
# 13: menu frames are recorded as stats["menu_spans"] (#440)
# 14: gaps up to MENU.menu_fill_s between box- or text-rule menu frames are menus too (#409)
# 15: a static screen without new menu text needs menu frames within MENU.static_anchor_s (#554)
# 16: feeds learned row forms from the footage, a clock-stamped log's wrapped rows are joined,
# the default kill words are generic only and player tags tolerate OCR variants
# (:func:`is_player`)
# 17: feeds learn nothing from the footage, so no kills learned at 16 are reused
# 18: a discovered feed region that reads like stream chat (:func:`chat_label`) gives no events
# 19: a chat row (:func:`_is_chat`) gives no kill, assist or crash on any feed, not only in a log
# 20: reads of one kill row are one kill (:func:`merge_kill_reads`), a banner text that stays on a
# screen is one banner (:func:`collapse_banner_bursts`), a recurring system line is no kill
# (:meth:`Interpreter.drop_notice_kills`) and tags match tighter and in glued names
# (:func:`player_side`)
# 21: banner bursts remove a phrase OCR reads the same wrong way at its best fuzzy
# match (:func:`collapse_banner_bursts`)
# 22: big-text lines that come back as short pop-ups all through a source are flagged
# ``announce`` (:func:`learn_announcements`), short lines with digits included
# 23: text-rule menu frames are further than MENU.static_feed_guard_s from feed activity (#858)
# 24: the rows a feed reads as notices are one line of new menu text at most, however many
# are on screen (:func:`feed_stacks`, #891)
# 25: ... but the rows a feed reads first in one frame are lines of their own (a screen's text in
# the feed's area, #891)
# 26: text in any script is compared by its letters and digits, not only A-Z and 0-9 (:func:`norm`,
# #1085 A137); ASCII text gives the same events, replayed from the raw OCR cache
# 27: the default kill words are killed, eliminated, destroyed and assist only, and a feed gets
# the vehicle groups of its names only with the preset's own ``kill_words`` (#1085 A143)
# 28: a frame that is not 16:9 maps to the reference with one scale, centred (#1265)
# 29: a killer's second kill with a clearly different victim is a kill of its own, and an event
# whose last sightings were on menu frames ends at its last sighting kept (#1479)
# 30: "player_popup" regions: their kill lines are the player's kills, paired with the feed's
# (:func:`~cutpoint.events.ocr_read.pair_popup_kills`, #1534)
# 31: a player_popup kill line with "by" and a name is a notice, not the player's kill (#1576)
# 33: lines that move on screen with no keep frame are no menu text (MenuParams.text_move_px,
# #1573)
# 34: one OCR box splits into an icon line's names at its widest gap only, at least
# ICON_GAP 1.2 crop heights, and not where terrain makes the coloured columns
# (:func:`~cutpoint.events.feed_parser.icon_split`, #1565)
# 35: an icon line is cut at its OCR characters' positions, not by width and spaces; text over
# the gap is no name, a gap characters run through is none, and a name is judged by its colour
# and its own gaps, not by its words, and the gap must hold a shape OCR did not read as
# letters (#1575)
# 36: the gap must hold a shape OCR did not read (#1575)
# 37: the same raw row read again with another cut stays one kill, and a line the coverage rule
# rejects is judged as before #1575 when an unspaced break lies in its gap (#1596)
# 38: reads of one icon line are also one kill when their names as cut by width are one line,
# as before #1575 (identity only; the names kept are those of the cut by positions, #1596)
# 39: the OCR read's score slots are SCORE_SLOT_PX times the picture's scale (#1590)
# 40: a discovered feed region at the chat rate keeps the events of its log rows (#1532)
# 41: a feed row's notice reads are merged into the kill read of the same row (#1600)
# 42: feed events first read inside a menu span are kept only when the feed changed (#1531)
# 43: the OCR read's menu test measures centre cover on the picture (#1593)
# 44: an icon feed's kill entry wrapped onto two rows (killer, group and a trailing part over
# the victim and a group) is one kill, not a notice (#1601)
# 45: icon kill names stop trimming at a hue-less character after a foreign-colour run (#1615)
# 46: each character of an unspaced script (Han, Kana, Thai, Lao, Khmer, Myanmar) is a word for
# kill words and phrases, a combining mark is part of its letter, camelCase splits in any script
# and names, texts, kill words and phrases compare without accents (#1095); ASCII text gives
# the same events
# 47: an icon line's bracket groups are its vehicles, pale text far over the gap at the start of
# its victim's name is left out, and "*TAG*" is a clan tag (#1349)
# 48: a feed region's chat rate counts the close OCR variants of one line once (#1611)
# 49: an icon line whose icon sits on a coloured plate, with no uncoloured gap, is cut at the
# widest step between its characters (:func:`~cutpoint.events.feed_parser.plate_split`, #1789)
# 50: plate_split needs the victim on its own plate and an uncoloured or distinct killer; its
# kills are dropped from regions that read like chat, may be chat or are too short to tell (#1789)
# 51: plate_split checks the names' colours only against a card in one colour again (50 rejected
# real kills); its kills are still dropped from regions that may be chat (#1789)
# 52: plate_split's kills are also dropped from a region whose kills are a tiny share of its
# merged lines, as a quiet chat panel read as a feed (#1793)
# 53: the rows of a feed region that read like chat are left out of the still-screen test (#1850)
# 54: the static and text menu rules run by the share of the picture inside black bars that the
# HUD area covers, not of the frame (#1665); 16:9 footage gives the same events
# 55: a big-text key on screen for most of its span or back at even gaps is no announcement
# (:func:`~cutpoint.events.tracker.learn_announcements`, #1909)
# 56: a still screen without menu text needs a menu frame of another rule near it, however long
# it holds still (#1875)
GENERIC_VERSION = 56
# Reads of a source whose part gave no frames before the cached result is kept as it is.
MAX_INCOMPLETE_READS = 2


# --------------------------------------------------------------------------- decoding


class OcrCancelled(BaseException):
    """A read with a ``cancel`` event was stopped: nothing after the last finished raw
    chunk is kept. A BaseException, so the read's ``except RuntimeError`` (a failed
    decode pass) never takes it for a decode error."""


def ocr_vf(fps: float, rect: tuple[int, int, int, int]) -> str:
    """The filter chain of the OCR decode: ``fps`` frames a second of ``rect`` (x, y, w, h)."""
    x, y, w, h = rect
    return f"fps={fps},crop={w}:{h}:{x}:{y}"


def iter_frames(
    path: Path,
    fps: float,
    rect: tuple[int, int, int, int],
    hw: bool,
    errors: list[str],
    start: float = 0.0,
    dur: float | None = None,
    cancel: threading.Event | None = None,
    exit_codes: list[int] | None = None,
):
    """Yield ``(t, frame)`` for the cropped rectangle; stderr lines go to ``errors``.

    Only ``[start, start + dur]`` is decoded when given; ``t`` is source time. With
    ``cancel`` (a background read), ffmpeg runs out of the console's reach of Ctrl+C and is
    killed once ``cancel`` is set (``decode_raw(isolate=True)``); ``exit_codes`` gets a
    non-zero exit of ffmpeg that the decode did not cause.

    Raises:
        RuntimeError: If ffmpeg produced no frames at all (an
            :class:`~cutpoint.errors.FFmpegError`; the caller may retry
            without hwaccel).
    """
    _x, _y, w, h = rect
    yield from decode_raw(
        path,
        size=(w, h),
        vf=ocr_vf(fps, rect),
        pix_fmt="bgr24",
        start=start if start > 0 else None,
        duration=dur,
        stamp_fps=fps,
        hwaccel="auto" if hw else None,
        fallback_cpu=False,  # the caller switches to the CPU for the remaining segments
        stderr_lines=errors,
        isolate=cancel is not None,
        cancel=cancel,
        exit_codes=exit_codes,
    )


def keep_segments(duration: float, avoid: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """``[0, duration]`` minus the ``avoid`` ranges (each widened by 2 s)."""
    segs = [(0.0, duration)]
    for a, b in sorted(avoid):
        a, b = max(0.0, a - 2.0), b + 2.0
        nxt = []
        for s0, s1 in segs:
            if b <= s0 or a >= s1:
                nxt.append((s0, s1))
                continue
            if a > s0:
                nxt.append((s0, a))
            if b < s1:
                nxt.append((b, s1))
        segs = nxt
    return [(a, b) for a, b in segs if b - a >= 1.0]


def readable_regions(
    regions: tuple[Region, ...], width: int, height: int, name: str
) -> tuple[Region, ...]:
    """The ``regions`` with a crop in a ``width`` x ``height`` frame; the others are left
    out with one WARNING each (a rectangle scaled outside the frame has an empty crop)."""
    out = []
    for r in regions:
        _, _, w, h = scaled(r, width, height)
        if w > 0 and h > 0:
            out.append(r)
        else:
            logger.warning(
                "%s: region %s@%d,%d %dx%d has no pixels in the %dx%d frame; skipped",
                name, r.name, r.x, r.y, r.w, r.h, width, height,
            )  # fmt: skip
    return tuple(out)


def _chunk(
    recs: list[FrameRec],
    regions: Sequence[Region],
    state: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> ocr_raw.Chunk:
    """Frame records (and the reader's state after them) as a raw OCR cache chunk."""
    index = {r.name: i for i, r in enumerate(regions)}
    images = {f"{rec.n}-{index[name]}": band for rec in recs for name, band in rec.bands.items()}
    if recs and recs[0].thumb is not None:
        arrays = arrays | {"thumbs": np.stack([cast(np.ndarray, rec.thumb) for rec in recs])}
    frames = [{"n": rec.n, "t": rec.t, "r": rec.regions} for rec in recs]
    return ocr_raw.Chunk(frames, state, images, arrays)


def _records(chunk: ocr_raw.Chunk, regions: Sequence[Region]) -> list[FrameRec]:
    """The frame records of a raw OCR cache chunk."""
    index = {r.name: i for i, r in enumerate(regions)}
    thumbs = chunk.arrays.get("thumbs")
    return [
        FrameRec(
            f["n"],
            f["t"],
            None if thumbs is None else thumbs[i],
            f["r"],
            {
                name: chunk.images[f"{f['n']}-{index[name]}"]
                for name, g in f["r"].items()
                if "rows" in g
            },
        )
        for i, f in enumerate(chunk.frames)
    ]


def _log_score_slots(src_name: str, stats: dict[str, Any]) -> None:
    """One INFO line naming the ``score`` spots of ``stats["score_slots"]`` that were turned
    off as counters, if any (fresh and cached results alike)."""
    off = [k for k, v in stats.get("score_slots", {}).items() if v.get("disabled")]
    if off:
        logger.info(
            "%s: score readout off for %s (a counter, not a score)",
            src_name,
            ", ".join(sorted(off)),
        )


def _raw_region_keys(regions: Sequence[Region]) -> list[dict[str, Any]]:
    """Region keys for :func:`ocr_raw.raw_key`.

    A "score" region is left out of the static-screen thumbnails (:func:`_still_rect`): keyed
    apart, so a read made before with it in them is read again. A "player_popup" region is read
    as a "notice" region is (only its interpretation differs): keyed as one, so the raw read of
    a notice region the vision model labels again is reused (#1534).
    """
    return [
        r.key()
        | ({"still": False} if r.kind == "score" else {})
        | ({"kind": "notice"} if r.kind == "player_popup" else {})
        for r in regions
    ]


# the raw read key of a frame that is not 16:9: its frame mapping and text geometry
_MAPPED = {"mapping": REF_VERSION, "geometry": READ_GEOMETRY_VERSION}


def _raw_store(src: Source, key: dict[str, Any], can_read: bool) -> ocr_raw.RawStore:
    """The raw OCR read of ``src`` for ``key`` (:func:`_keyed_raw_store`). A run that reads no
    footage (not ``can_read``) and finds no complete read there takes the latest complete one
    keyed with the mapping and read geometry (``_MAPPED``) and any picture and detection
    scales, or for a 16:9 frame with any detection scales, else the read made before the
    detection scales were keyed (``key`` alone, #1570): it cannot work out the picture a
    read was made with while that was not cached, or before another one was (#1560), nor the
    frame size the detection scales follow (#1570)."""
    store = _keyed_raw_store(src, key, can_read)
    if can_read or (store.meta() or {}).get("complete"):
        return store
    mapped = key | _MAPPED
    found = ocr_raw.latest_complete(src.cdir, mapped, "picture", ("det",)) or (
        ocr_raw.latest_complete(src.cdir, key, "det")
    )
    if found is not None:
        return found
    # a 16:9 frame below 1080p read before #1570 has only the read keyed without ``det``
    plain = ocr_raw.RawStore(src.cdir, key)
    old = plain.meta() or {}
    if (
        plain.folder != store.folder
        and old.get("complete")
        and is_ref_aspect(old["info"]["width"], old["info"]["height"])
    ):
        logger.info(
            "%s: replaying the read made before the detection scale changed; the next run "
            "that can read the footage reads it again",
            src.name,
        )
        return plain
    return store


def _det_key(key: dict[str, Any], size: tuple[int, int], pic: Picture | None) -> dict[str, Any]:
    """The raw read key's ``"det"`` entry (#1570): the detection scale of each region whose
    :func:`~cutpoint.events.ocr_read.effective_det_scale` differs from its own, by name; empty
    (no entry, the key of a read before #1570) for a frame at 1080p or above."""
    scale = ref_map(*size).to_px_y * (pic.scale if pic is not None else 1.0)
    det = {}
    for r in key["regions"]:
        eff = effective_det_scale(r["det_scale"], scale)
        if eff != r["det_scale"]:
            det[r["name"]] = eff
    return {"det": det} if det else {}


def _keyed_raw_store(src: Source, key: dict[str, Any], can_read: bool) -> ocr_raw.RawStore:
    """The raw OCR read of ``src`` for ``key``, keyed with the frame mapping as well
    (``"mapping"``: :data:`~cutpoint.events.regions.REF_VERSION`, ``"geometry"``:
    :data:`~cutpoint.events.ocr_read.READ_GEOMETRY_VERSION`) and the picture inside the
    frame (``"picture"``: :func:`~cutpoint.events.picture.source_picture`, whose scale the
    text-height limits follow, #1533) when the frame is not 16:9 (#1265): such a read made with
    another mapping or picture is read again, a 16:9 one is kept. The detection scales
    that follow the text's size (``"det"``, :func:`_det_key`, #1570) are keyed too, for a frame
    below 1080p or a picture smaller than it only. The frame size comes from the raw read's
    meta, else from a probe when the footage can be read (with neither, the key without the
    mapping, or with the cached picture's); the picture from its cache, else found when the
    footage can be read (without it, the key with the mapping only, which no read is made
    under)."""
    known = cached_picture(src)
    if known is not None:
        # the read of the cached picture: its frame size is in its meta, whichever detection
        # scales it was made with, so the one made with the scales now is found (not an older one)
        base = key | _MAPPED | {"picture": known.key()}
        mapped = ocr_raw.RawStore(src.cdir, base).meta()
        if mapped is None:
            # a letterboxed frame first read after #1570 has no read keyed without ``det``
            latest = ocr_raw.latest_complete(src.cdir, base, "det")
            mapped = latest.meta() if latest is not None else None
        if mapped is not None:
            size = mapped["info"]["width"], mapped["info"]["height"]
            return ocr_raw.RawStore(src.cdir, base | _det_key(key, size, known))
    plain = ocr_raw.RawStore(src.cdir, key)
    meta = plain.meta()
    if meta is not None:
        size = meta["info"]["width"], meta["info"]["height"]
    elif can_read:
        try:
            info = probe(src.io_path)
        except (FFmpegError, OSError):
            return plain  # the read reports it
        size = info.width, info.height
    else:
        return plain
    if is_ref_aspect(*size):
        return ocr_raw.RawStore(src.cdir, key | _det_key(key, size, None))
    pic = known or (source_picture(src, size) if can_read else None)
    extra = {"picture": pic.key()} if pic is not None else {}
    return ocr_raw.RawStore(src.cdir, key | _MAPPED | extra | _det_key(key, size, pic))


class _Report:
    """Calls ``on_progress`` with the share (0-1) of the source read at ``t``, at most once
    per percent."""

    def __init__(self, duration: float, on_progress: Callable[[float], None] | None) -> None:
        self.duration = duration
        self.on_progress = on_progress
        self.shown = -1  # the last percent reported

    def __call__(self, t: float) -> None:
        pct = int(100 * min(1.0, t / self.duration)) if self.duration > 0 else 0
        if self.on_progress is not None and pct > self.shown:
            self.shown = pct
            self.on_progress(pct / 100)


def _replay(
    raw: ocr_raw.RawStore,
    meta: dict[str, Any] | None,
    regions: Sequence[Region],
    interp: OcrInterpretation,
    report: _Report,
    cancel: threading.Event | None,
) -> tuple[int, ocr_raw.Chunk | None]:
    """Feed the finished raw chunks of ``meta`` (all of a complete read, or those an
    interrupted one left) to ``interp``; returns how many and the last one."""
    done, last = 0, None
    if meta is None:
        return done, last
    if meta.get("complete"):
        raw.touch()  # in use: another process's cleanup keeps it
    for chunk in raw.chunks(meta):
        if cancel is not None and cancel.is_set():
            raise OcrCancelled
        for rec in _records(chunk, regions):
            interp.add(rec)
            report(rec.t)
        done, last = done + 1, chunk
    return done, last


@dataclass
class _LiveRead:
    """A live OCR read of one source (:func:`_read_segments`): what it reads with, where it
    resumes (``seg``, ``idx``, ``read_errors``: the ``pos`` of the last raw chunk) and where it
    is (``frame_no``, decoder ``hw``, ``failed``, the raw cache ``writer``: None after a disk
    error)."""

    src: Source
    params: OcrParams
    regions: Sequence[Region]
    union: tuple[int, int, int, int]
    reader: OcrReader
    interp: OcrInterpretation
    stats: dict[str, Any]
    report: _Report
    info: dict[str, Any]  # width, height and duration, for the raw read's start
    done: int  # raw chunks replayed before
    writer: ocr_raw.RawStore | None
    debug_dir: Path | None
    cancel: threading.Event | None
    seg: int
    idx: int
    read_errors: int
    frame_no: int
    hw: Any
    failed: bool  # a segment gave no frames: the read stays incomplete
    pending: list[FrameRec] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)  # the decode errors of this pass
    all_errors: list[str] = field(default_factory=list)  # of the segments read

    def write(self, step: Callable[..., None], *args: Any) -> None:
        """A raw cache write; on a disk error the read goes on without the raw cache."""
        try:
            step(*args)
        except OSError as err:
            logger.warning("%s: raw OCR cache not written: %s", self.src.name, err)
            self.writer = None

    def flush(self, seg: int, idx: int) -> None:
        """Write the pending records as a chunk; the read resumes at frame ``idx`` of
        segment ``seg``. The first flush starts the raw read (an interrupt before it
        leaves no folder)."""
        if self.writer is not None and not self.writer.started:
            self.write(self.writer.start, self.done, self.info)
        if self.writer is None or not self.pending:
            return
        state, arrays = self.reader.state()
        n_errors = sum(bool(READ_ERROR_RE.search(e)) for e in self.all_errors + self.errors)
        at = {"seg": seg, "idx": idx, "frame_no": self.frame_no, "hw": self.hw}
        at |= {"hwaccel": self.stats["hwaccel"], "read_errors": self.read_errors + n_errors}
        at["failed"] = self.failed
        chunk = _chunk(self.pending, self.regions, {"reader": state, "pos": at}, arrays)
        self.write(self.writer.add, chunk)
        self.pending.clear()

    def save_crop(self, out: Path, t: float, r: Region, crop: np.ndarray) -> None:
        """Save the region crop of a new event as a PNG in ``out``."""
        out.mkdir(parents=True, exist_ok=True)
        write_png(out / f"{self.src.path.stem[-24:]}_{t:07.1f}_{r.name}.png", crop)

    def segment(self, si: int, seg_a: float, seg_b: float) -> bool:
        """Read segment ``si`` (``seg_a``-``seg_b``), from where the read resumes; a failed
        GPU decode is retried on the CPU, a failed CPU one marks the read ``failed``. False:
        nothing of it was left to read (its pass did not run)."""
        params, src, cancel = self.params, self.src, self.cancel
        k0 = self.idx if si == self.seg else 0  # frames of the segment already read
        start = seg_a + k0 / params.fps
        if start >= seg_b:
            return False
        by_name = {r.name: r for r in self.regions}
        duration = self.info["duration"]
        while True:
            self.errors.clear()
            exits: list[int] = []  # background: an ffmpeg exit it did not cause
            k = k0
            # "auto" decodes on the CPU when no GPU decoder fits this source: a failed CPU
            # pass is no GPU failure, and a plain retry would only repeat it
            gpu = self.hw and gpu_pass_for(src.io_path) is not None
            try:
                for t, frame in iter_frames(
                    src.io_path,
                    params.fps,
                    self.union,
                    self.hw,
                    self.errors,
                    start,
                    None if seg_b >= duration else seg_b - start,
                    cancel=cancel,
                    exit_codes=exits if cancel is not None else None,
                ):
                    if cancel is not None and cancel.is_set():
                        raise OcrCancelled
                    if k0:  # resumed: the time stamps of an uninterrupted read
                        t = seg_a + k / params.fps
                    k += 1
                    rec, crops = self.reader.read(self.frame_no, t, frame)
                    self.frame_no += 1
                    for name in self.interp.add(rec):
                        if self.debug_dir:
                            self.save_crop(self.debug_dir, t, by_name[name], crops[name])
                    if self.writer is not None:
                        self.pending.append(rec)
                        if len(self.pending) >= ocr_raw.CHUNK_FRAMES:
                            self.flush(si, k)
                    self.report(t)
                if cancel is not None and (cancel.is_set() or exits):
                    raise OcrCancelled  # killed on cancel, or stopped from outside
                self.stats["hwaccel"] = gpu
                return True
            except RuntimeError as err:
                if is_out_of_memory(err) and not isinstance(err, FFmpegError):
                    raise  # an OCR call short of memory is no failed decode (detect_ocr_events)
                if cancel is not None and (cancel.is_set() or exits or gpu):
                    # cancelled or stopped from outside, or a failed GPU pass: the read in
                    # its turn redoes it from the raw chunks (CPU retry, hwaccel stats) as a
                    # serial run would
                    raise OcrCancelled from err
                if k0 and k == k0 and start > seg_b - 1.0:
                    # resumed at the very end of the segment: nothing was left
                    logger.debug("%s: nothing left after %.1fs: %s", src.name, start, err)
                    return True
                if gpu:
                    logger.warning("%s: hwaccel decode failed (%s); retrying on CPU", src.name, err)
                    self.hw = False
                    continue
                logger.warning("%s: no frames in %.0f-%.0fs: %s", src.name, seg_a, seg_b, err)
                self.failed = True
                return True


def _read_segments(read: _LiveRead, segments: list[tuple[float, float]], tries: int) -> None:
    """Read the ``segments`` from where ``read`` resumes, then finish its raw cache (complete,
    or left incomplete when a part gave no frames: ``stats["incomplete"]`` counts the
    ``tries``)."""
    stats, name = read.stats, read.src.name
    for si, (seg_a, seg_b) in enumerate(segments):
        if si < read.seg:
            continue
        if read.segment(si, seg_a, seg_b):
            read.all_errors += read.errors
    read.errors.clear()
    read_errors = [e for e in read.all_errors if READ_ERROR_RE.search(e)]
    if read_errors:
        logger.warning(
            "%s: %d read errors during OCR decode (e.g. %s)",
            name,
            len(read_errors),
            read_errors[0],
        )
    stats["read_errors"] = read.read_errors + len(read_errors)
    if read.failed:
        stats["incomplete"] = tries + 1
    read.flush(len(segments), 0)
    if read.writer is not None and read.failed:
        logger.info("%s: raw OCR cache left incomplete (a part gave no frames)", name)
        read.write(read.writer.fail)
    elif read.writer is not None:
        read.write(read.writer.finish, {k: stats[k] for k in ("hwaccel", "read_errors")})


def _save(
    src: Source,
    cpath: Path,
    key: dict[str, Any],
    stats: dict[str, Any],
    interp: OcrInterpretation,
    t_start: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The events ``interp`` saw in the read (or replay), logged and cached under ``cpath``;
    returns (events, stats)."""
    stats["elapsed_s"] = round(time.perf_counter() - t_start, 2)
    events = interp.finish()
    if stats.get("replayed"):
        logger.info(
            "%s: %d OCR events, %d frames, replayed from the raw OCR cache: 0 live OCR calls "
            "(the cached read made %s), %.1fs",
            src.name,
            len(events),
            stats["frames"],
            stats["ocr_calls"],
            stats["elapsed_s"],
        )
    else:
        logger.info(
            "%s: %d OCR events, %d frames, OCR calls %s, %.1fs",
            src.name,
            len(events),
            stats["frames"],
            stats["ocr_calls"],
            stats["elapsed_s"],
        )
    if "det_skipped" in stats:
        skipped = sum(stats["det_skipped"].values())
        logger.info(
            "%s: det gate skipped on %d of %d region reads (unchanged since its last det call)",
            src.name,
            skipped,
            skipped + sum(stats["det_calls"].values()),
        )
    _log_score_slots(src.name, stats)
    cache.save_json(
        cpath, {"source": str(src.path), "params": key, "stats": stats, "events": events}
    )
    return events, stats


def detect_ocr_events(
    src: Source,
    params: OcrParams,
    engine: OcrEngine | None,
    force: bool = False,
    debug_dir: Path | None = None,
    avoid: list[tuple[float, float]] | None = None,
    on_progress: Callable[[float], None] | None = None,
    make_engine: Callable[[], OcrEngine] | None = None,
    cancel: threading.Event | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """OCR HUD events for one source (cached per source + parameters).

    What menu and scoreboard frames show is dropped (:func:`menu_rules`): every frame records the text boxes the "det" gates
    last detected in its regions other than feeds (a region keeps its boxes on
    the frames it is skipped) and the still run of the decoded HUD area without the
    "score" regions (:func:`_still_rect`, :func:`static_frames`; when that area is at least :attr:`MenuParams.static_min_area` of
    the picture), and after the pass the sightings in menu frames
    are forgotten.
    No OCR runs for this; ``stats["menu_frames"]`` counts them (``stats["menu_spans"]``:
    their ``[start, end]`` spans, :func:`~cutpoint.events.menu_spans.merge_menu_frames`), of which
    ``stats["static_frames"]`` held still and ``stats["text_frames"]`` showed many
    lines of new text that stay (:func:`text_frames`).

    The read (:class:`OcrReader`) and its interpretation (:class:`OcrInterpretation`)
    are apart: the reader's records go into a raw OCR cache
    (:mod:`cutpoint.events.ocr_raw`), so when only the interpretation changed (a
    :data:`GENERIC_VERSION` bump) the result is replayed from it in seconds, with
    no OCR call and no ``engine`` (``stats["replayed"]`` is then True; ``ocr_calls``
    are those of the cached read), and an interrupted read resumes after its last
    finished chunk.

    An out-of-memory error of an OCR call (:func:`~cutpoint.errors.is_out_of_memory`, not a
    failed decode) is raised as it is, also with ``cancel``: it is not retried here. The
    background reader (:mod:`cutpoint.events.ocr_prefetch`) hands such a read back to its
    turn; inline it stops the run.

    Args:
        src: Source video (read once, sequentially).
        params: OCR parameters.
        engine: Loaded OCR engine, or None to only read the caches.
        force: Ignore the cache and drop the raw OCR cache (read the footage again).
        debug_dir: If set, save the region crop of every new event as a PNG (the
            footage is always read then).
        avoid: Time ranges never decoded (bad sectors); part of the cache key.
        on_progress: Called with the share (0-1) of the source decoded so far,
            at most once per percent.
        make_engine: Instead of ``engine``: makes the engine only when the footage is
            read (a replay or a cache hit loads no OCR model).
        cancel: For a read in a background thread (:mod:`cutpoint.events.ocr_prefetch`):
            once set, the read stops at the next frame with :class:`OcrCancelled`, its
            ffmpeg killed and nothing committed after the last finished raw chunk. ffmpeg
            then runs isolated from Ctrl+C and is killed at once on ``cancel``. A pass
            that ffmpeg left with an exit the decode did not cause (the console's
            Ctrl+Break reaches every process group) and a failed GPU pass also raise
            :class:`OcrCancelled`, without committing the pass: the caller reads the
            source itself then, resuming from the raw chunks, as a serial run would.

    Returns:
        (events, stats).

    Raises:
        OcrCancelled: With ``cancel``: when it was set, ffmpeg was stopped from outside or a
            GPU pass failed.
    """
    game = game_key_for_path(str(src.path), params.game, params.project)
    preset = load_preset(game, params.project)
    regions = preset.all_regions() if preset else ()
    if not regions:
        if preset is not None:
            logger.info("%s: HUD preset %r has no usable region; skipping OCR", src.name, game)
        else:
            logger.info(
                "%s: no HUD preset for %r; skipping OCR (run with --discover-regions)",
                src.name,
                game,
            )
        return [], {"skipped": "no preset", "game": game}
    avoid = sorted(avoid or [])
    newest = str(preset.feed.get("newest", "bottom")) if preset is not None else "bottom"
    can_read = engine is not None or make_engine is not None
    raw = _raw_store(
        src,
        ocr_raw.raw_key(
            params.fps,
            _raw_region_keys(regions),
            newest,
            MIN_TEXT_SCORE,
            avoid,
            [DET_SKIP_SCALE, DET_SKIP_TILE, DET_SKIP_MAX_DIFF] if params.det_skip else None,
        )
        | rotation_key(src),
        can_read,
    )
    # text-height limits follow the picture's scale (1 for 16:9 footage)
    pic = Picture.from_key(raw.key.get("picture"))
    text_scale = pic.scale
    # the generic big-text region is read on the picture; the raw key above holds its
    # rectangle for a picture that fills the reference, and the picture's own key
    regions = preset.all_regions(pic) if preset else ()
    key = params.key(game, preset) | ({"avoid": avoid} if avoid else {})
    key["raw"] = cache.params_hash(raw.key)
    cpath = layer_cache_path(src.cdir, "ocr", key)
    tries = 0  # reads of this source that left a part unread
    if not force and not (debug_dir and can_read) and (hit := cache.load_json(cpath)) is not None:
        tries = int(hit.get("stats", {}).get("incomplete", 0))
        # a read that left a part unread is read again, but only once more: a part that
        # fails twice is taken as damaged
        if not (tries and tries < MAX_INCOMPLETE_READS and can_read):
            _log_score_slots(src.name, hit.get("stats", {}))
            return hit["events"], hit.get("stats", {})
    if force and can_read:  # without an engine nothing would read it again
        raw.drop()
    meta = None if debug_dir and can_read else raw.meta()
    if meta is not None and meta.get("failed"):
        meta = None  # a read with a part that gave no frames: read it all again
    if not can_read and not (meta and meta.get("complete")):
        return [], {"skipped": "not cached"}

    if meta is not None:
        width, height, duration = (meta["info"][k] for k in ("width", "height", "duration"))
    else:
        info = probe(src.io_path)
        width, height, duration = info.width, info.height, info.duration
    regions = readable_regions(regions, width, height, src.name)
    if not regions:
        return [], {"skipped": "no region in the frame", "game": game}
    rects = {r.name: scaled(r, width, height) for r in regions}
    union = _union(list(rects.values()))
    stats: dict[str, Any] = {"game": game, "hwaccel": False}
    if preset is not None and preset.path is not None:
        stats["preset"] = str(preset.path)
    interp = OcrInterpretation(
        src.name, params, preset, regions, (width, height), stats, text_scale, pic
    )
    t_start = time.perf_counter()
    segments = keep_segments(duration, avoid)
    report = _Report(duration, on_progress)
    # replay the finished raw chunks: all of a complete read, or those an interrupted one left
    done, last = _replay(raw, meta, regions, interp, report, cancel)
    if meta is not None and meta.get("complete") and done == meta["chunks"]:
        raw.touch()
        stats |= meta.get("stats", {})  # hwaccel and read errors of the read
        stats["replayed"] = True
    elif not can_read:  # a damaged raw read
        return [], {"skipped": "not cached"}
    else:
        if engine is None:
            assert make_engine is not None  # can_read
            engine = make_engine()
        reader = OcrReader(
            regions,
            rects,
            union,
            engine,
            params,
            ref_map(width, height).to_px_y,
            newest,
            (width, height),
            text_scale,
        )
        # where the read goes on: segment, frame in it, frame number, decoder, read errors
        pos: dict[str, Any] = {
            "seg": 0,
            "idx": 0,
            "frame_no": 0,
            "hw": params.hwaccel,
            "hwaccel": False,
            "read_errors": 0,
        }
        if last is not None:
            reader.restore(last.state["reader"], last.arrays)
            pos = last.state["pos"]
            stats["hwaccel"] = pos["hwaccel"]
            logger.info(
                "%s: resuming the OCR read after %d frames (raw OCR cache)",
                src.name,
                stats["frames"],
            )
        read = _LiveRead(
            src=src,
            params=params,
            regions=regions,
            union=union,
            reader=reader,
            interp=interp,
            stats=stats,
            report=report,
            info={"width": width, "height": height, "duration": duration},
            done=done,
            writer=raw if raw.writable() else None,
            debug_dir=debug_dir,
            cancel=cancel,
            seg=pos["seg"],
            idx=pos["idx"],
            read_errors=pos["read_errors"],
            frame_no=pos["frame_no"],
            hw=pos["hw"],
            failed=bool(pos.get("failed")),
        )
        _read_segments(read, segments, tries)
    return _save(src, cpath, key, stats, interp, t_start)
