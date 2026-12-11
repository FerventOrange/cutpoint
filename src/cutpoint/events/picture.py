"""Where a source's picture sits in the 1920x1080 reference (#1533).

A 16:9 frame fills the reference (:func:`~cutpoint.events.regions.ref_map`) and its picture is
the whole reference (:data:`FULL`): nothing is decoded or cached for it, black bars of its own
included. Any other frame is fitted whole and centred (#1265), and may hold a smaller picture
between black bars of its own (a 16:9 game letterboxed in a vertical recording). Its picture is
the part inside the rows and columns that stay black over a few frames
(:func:`cutpoint.category._bars`), as reference px. Discovery and the OCR read measure their
text-height, side, centre and area limits against it, so they mean the same on the picture as
on a 16:9 frame.

The rectangle is cached per source (its cache folder is keyed on path, size and mtime): the
first run that needs it (discovery from its sampled frames, else the OCR read from a few frames
it decodes) finds it, every later one reads it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cutpoint import cache
from cutpoint.category import _bars
from cutpoint.errors import FFmpegError
from cutpoint.events.common import Source, layer_cache_path
from cutpoint.events.regions import REF_H, REF_W, is_ref_aspect, ref_map
from cutpoint.ffmpeg_utils import grab_images

logger = logging.getLogger(__name__)

PICTURE_VERSION = 2  # the cached rectangle's format and rule (2: mapped at the source's size)
PICTURE_FRAMES = 12  # frames the OCR read decodes, spread over PICTURE_SPAN of the source
PICTURE_SPAN = (0.1, 0.9)
PICTURE_MIN_FRAMES = 4  # fewer: one dark frame would read as bars; the frame is the picture
PICTURE_WIDTH = 320  # frames are measured at this width
# bars leaving less than this share of the frame's height or width: all dark, no bars (a
# 2.39:1 game in a 9:16 frame keeps 0.24 of its height)
PICTURE_MIN = 0.15


@dataclass(frozen=True)
class Picture:
    """A picture's rectangle in reference px."""

    x: int
    y: int
    w: int
    h: int

    @property
    def scale(self) -> float:
        """The picture's height in the reference / 1080: text-height limits are this many
        times their value on a 16:9 frame."""
        return self.h / REF_H

    def key(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]

    @classmethod
    def from_key(cls, key: Any) -> Picture:
        """The picture of a :meth:`key`; :data:`FULL` for anything else (None, a 16:9 key)."""
        if isinstance(key, list | tuple) and len(key) == 4:
            try:
                x, y, w, h = (int(v) for v in key)
            except (TypeError, ValueError):
                return FULL
            if w > 0 and h > 0:
                return cls(x, y, w, h)
        return FULL


FULL = Picture(0, 0, REF_W, REF_H)


def frame_picture(width: int, height: int) -> Picture:
    """The whole ``width`` x ``height`` frame in the reference (:data:`FULL` for 16:9)."""
    return _ref_rect(width, height, (0, height), (0, width))


def _ref_rect(
    width: int, height: int, rows: tuple[float, float], cols: tuple[float, float]
) -> Picture:
    """Frame ``rows`` and ``cols`` (start, stop) of a ``width`` x ``height`` frame in the
    reference."""
    m = ref_map(width, height)
    whole = (
        round(m.ref_x(0)),
        round(m.ref_y(0)),
        round(m.ref_x(width)),
        round(m.ref_y(height)),
    )
    x0, x1 = max(whole[0], round(m.ref_x(cols[0]))), min(whole[2], round(m.ref_x(cols[1])))
    y0, y1 = max(whole[1], round(m.ref_y(rows[0]))), min(whole[3], round(m.ref_y(rows[1])))
    return Picture(x0, y0, x1 - x0, y1 - y0)


def find_picture(frames: Sequence[np.ndarray], size: tuple[int, int] | None = None) -> Picture:
    """The picture inside the black bars that stay over ``frames`` (BGR or grey, one size, of
    one source; :func:`cutpoint.category._bars`). A 16:9 frame is :data:`FULL`, bars or not;
    bars leaving less than :data:`PICTURE_MIN` of a side (all dark) or fewer than
    :data:`PICTURE_MIN_FRAMES` distinct frames (:func:`_distinct`) give the whole frame.
    ``size`` is the source's ``(width, height)`` when ``frames`` are scaled copies (their
    height is rounded, so the rectangle is mapped at the source's size); it never extends
    beyond the fitted frame."""
    h, w = frames[0].shape[:2]
    if is_ref_aspect(w, h):
        return FULL
    fw, fh = size if size is not None else (w, h)
    frames = _distinct(frames)
    if len(frames) < PICTURE_MIN_FRAMES:
        return frame_picture(fw, fh)
    luma = np.stack(
        [
            (0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]).astype(np.float32)
            if f.ndim == 3
            else f.astype(np.float32)
            for f in frames
        ]
    )
    rows, cols = _bars(luma)
    if rows.stop - rows.start < PICTURE_MIN * h or cols.stop - cols.start < PICTURE_MIN * w:
        return frame_picture(fw, fh)
    return _ref_rect(
        fw,
        fh,
        (rows.start * fh / h, rows.stop * fh / h),
        (cols.start * fw / w, cols.stop * fw / w),
    )


def _distinct(frames: Sequence[np.ndarray]) -> list[np.ndarray]:
    """``frames`` without repeats: on a clip shorter than a keyframe interval every grab is
    the same keyframe, and frames that never change hold every dark row "steady"."""
    seen: set[bytes] = set()
    out = []
    for f in frames:
        key = f.tobytes()
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def _cache_path(src: Source) -> Path:
    return layer_cache_path(src.cdir, "picture", {"v": PICTURE_VERSION})


def cached_picture(src: Source) -> Picture | None:
    """The picture cached for ``src`` (:func:`source_picture`), or None."""
    data = cache.load_json(_cache_path(src))
    if not isinstance(data, dict) or data.get("v") != PICTURE_VERSION:
        return None
    pic = Picture.from_key(data.get("picture"))
    return None if pic == FULL else pic  # FULL: unreadable (a non-16:9 picture never is)


def small(img: np.ndarray) -> np.ndarray:
    """``img`` scaled to :data:`PICTURE_WIDTH` wide (as it is when no wider)."""
    import cv2  # noqa: PLC0415

    h, w = img.shape[:2]
    if w <= PICTURE_WIDTH:
        return img
    return cv2.resize(
        img, (PICTURE_WIDTH, max(1, round(h * PICTURE_WIDTH / w))), interpolation=cv2.INTER_AREA
    )


def _decoded(src: Source) -> list[np.ndarray]:
    """:data:`PICTURE_FRAMES` frames spread over :data:`PICTURE_SPAN` of ``src`` (the
    keyframe at or before each time), :data:`PICTURE_WIDTH` wide; those that decode (none
    when the file is not there)."""
    import cv2  # noqa: PLC0415

    io = src.io_path
    if not io.is_file():
        return []
    lo, hi = PICTURE_SPAN
    out = []
    for k in range(PICTURE_FRAMES):
        t = max(0.0, src.duration) * (lo + (hi - lo) * k / max(1, PICTURE_FRAMES - 1))
        try:
            jpg = grab_images(io, t, width=PICTURE_WIDTH, quality=3, keyframe=True, timeout=60)
        except (FFmpegError, OSError) as err:
            logger.debug("%s: no frame at %.1fs for the picture rectangle: %s", src.name, t, err)
            continue
        img = cv2.imdecode(np.frombuffer(jpg[0], np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            out.append(img)
    return out


def source_picture(
    src: Source,
    size: tuple[int, int],
    frames: Callable[[], list[np.ndarray]] | None = None,
) -> Picture:
    """The picture of ``src``, a ``size`` (width, height, any scale) frame.

    16:9: :data:`FULL`, nothing read or written. Else the cached one, or the one
    :func:`find_picture` finds in ``frames()`` (discovery's sampled frames of the source),
    without them in frames decoded from it (:func:`_decoded`), cached. With fewer than
    :data:`PICTURE_MIN_FRAMES` distinct frames it is the whole frame, not cached (the next run
    tries again)."""
    if is_ref_aspect(*size):
        return FULL
    known = cached_picture(src)
    if known is not None:
        return known
    got = [small(f) for f in (frames() if frames is not None else _decoded(src))]
    got = _distinct([f for f in got if f.shape == got[0].shape] if got else [])
    if len(got) < PICTURE_MIN_FRAMES:
        return frame_picture(*size)
    pic = find_picture(got, size)
    try:
        cache.save_json(_cache_path(src), {"v": PICTURE_VERSION, "picture": pic.key()})
    except OSError as err:  # a read-only cache: found again next time
        logger.debug("%s: could not cache the picture rectangle: %s", src.name, err)
    whole = frame_picture(*size)
    if pic != whole:
        logger.info(
            "%s: picture inside black bars at %d,%d %dx%d of the reference (frame %d,%d %dx%d); "
            "HUD text limits follow it",
            src.name,
            *pic.key(),
            *whole.key(),
        )
    return pic


__all__ = [
    "FULL",
    "Picture",
    "cached_picture",
    "find_picture",
    "frame_picture",
    "source_picture",
]
