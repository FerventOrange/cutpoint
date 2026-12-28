"""Clip encoding: the common output format and frame-accurate re-encodes.

Used by ``cutpoint clips`` and ``cutpoint extend`` (and the audio fade by
``cutpoint assemble`` and the 360 renderer).
"""

from __future__ import annotations

import itertools
import logging
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from pathlib import Path, PurePath
from typing import Any, Protocol

import numpy as np

from cutpoint import ffmpeg_utils, folders, jsonout, state
from cutpoint import sound as sound_files
from cutpoint.audio_tracks import export_tracks
from cutpoint.config import LUT_SUFFIXES, get_config
from cutpoint.crop import Crop
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import (
    CAP_FACTOR,
    CAP_MIN_S,
    READ_ERROR_RE,
    FFmpegStalled,
    MediaInfo,
    VideoEncoder,
    Watch,
    clip_window,
    decode_raw,
    encode_with_fallback,
    ffmpeg_filters,
    ffprobe_json,
    has_soxr,
    map_in_steps,
    mix_head,
    probe,
    run,
    ts_clock,
    ts_placed,
    video_end,
)

logger = logging.getLogger(__name__)

CLIP_SHORT_S = 0.3  # an exported clip this much shorter than asked = truncated read
SAFE_END_MARGIN_S = 0.3  # trimmed re-encode stops this far before the failure
# Keyframes forced this far (s) from both ends of every clip, so ``assemble --transition fade``
# re-encodes a fade of up to 0.5 s (default 0.25 s) plus little more and stream-copies the rest
# (#463). One per end costs about 5% in clip size; longer fades use the clips' own keyframes.
EDGE_KEYFRAMES_S = (0.5,)

# Common audio of clips and assembled videos: 48 kHz stereo, AAC 192k. ``async=1`` makes the
# samples follow the timestamps from ``first_pts=0`` on: game captures (ShadowPlay) have gaps in
# their audio timestamps (Battlefield 6: 22.77 s of timestamps, 21.70 s of samples), which
# are filled with silence once they add up to ``min_hard_comp`` (one AAC frame), so clips and
# finals no longer come out short with the audio running ahead of the video (#476). Audio that
# starts after the video is no longer moved forward at the start of a clip; sources without gaps
# or delay (GoPro) give the same samples as before. The analysis audio and the waveform use the
# same settings (ffmpeg_utils.AUDIO_CLOCK, #1056): keep them in step.
A_FMT = (
    "aresample=48000:async=1:min_hard_comp=0.02:first_pts=0,"
    "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
)
AUDIO_OUT = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
SILENCE = "anullsrc=r=48000:cl=stereo"
# Audio this much shorter than its clip still covers it: below one AAC frame (21 ms at 48 kHz),
# the ms rounding of ``-t`` and stream ends, which leave the fade as it was. A shortfall of one
# whole AAC frame (21-23 ms) can cross it; harmless, as the fade then ends at the real audio end.
AUDIO_SHORT_S = 0.02


# Color (#289). HDR transfers (ffprobe ``color_transfer``) are tone-mapped to SDR Rec.709;
# a BT.2020 SDR source only changes primaries/matrix. Every other source keeps today's chain.
HDR_TRANSFERS = {"arib-std-b67": "HLG", "smpte2084": "PQ"}
BT2020_TRANSFERS = ("bt2020-10", "bt2020-12")
# Nominal peak of HLG (BT.2100 reference display); its tone map's peak is this over npl (#449).
HLG_PEAK_NITS = 1000
# Probed tags zscale takes as input values (same names as ffprobe's); others fall back to BT.2020.
_ZSCALE_PRIMARIES = ("bt709", "bt2020")
_ZSCALE_MATRICES = ("bt709", "bt2020nc", "bt2020c")
# Output tags of a converted clip, so players do not guess (other clips stay as they were).
BT709_TAGS = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
# BT.601 SDR (#290 stage 0.5): NVIDIA DVR captures (tv, smpte170m) and SD video hold BT.601
# data. Exported as it was, a cut-joined montage stream-copies it next to BT.709 clips under
# the first clip's tags, and players reading only those showed the BT.601 part up to ~33 codes
# off on saturated colours. A matrix tag of that family (smpte240m has its own matrix) is
# converted to BT.709. Without a matrix tag, players pick the matrix by size, and so does this:
# SD (below 720 lines and 1280 columns, so cropped widescreen HD such as 1280x536 is HD) is
# BT.601 (a BT.601 primaries tag names which one), HD is BT.709. The transfer tag never
# decides: BT.601 and BT.709 share the curve. HD without a matrix tag (OBS, editors) was
# exported without one; on real footage tagging it bt709 changed no frame (framemd5).
BT601_TAGS = ("smpte170m", "bt470bg", "smpte240m")
BT601_MAX_HEIGHT = 719
BT601_MAX_WIDTH = 1279
# Matrix only (fast=1: primaries and transfer are not re-mapped, as players treat BT.601 SDR).
# ``colorspace`` is in every ffmpeg since 3.1 and works in YUV: on BT.601 bars (lossless),
# decoded with the BT.709 matrix, the mean RGB error inside the bars was 0.17 codes (6.0
# unconverted) against 1.15 for ``scale=in_color_matrix=...`` (0.28 with accurate_rnd+
# full_chroma_int) and 0.17 for ``zscale`` (not in every build). It costs about 7 % wall time
# on 1080p60. It is explicit: recent ffmpeg (9.0.2 measured) converts by itself to match the
# output tags, but older builds would only re-tag the BT.601 data. Its input is tv range: the
# scale before it always outputs that (full-range BT.601 is narrowed there, as full-range
# BT.709 always was).
_BT601_TO_709 = "colorspace=all=bt709:iall={}:irange=tv:range=tv:fast=1"
# Tags HD frames without a matrix tag bt709 without touching a pixel. The output tags alone would not do:
# recent ffmpeg (9.0.2 measured) then converts the untagged frames as BT.601 (on bars: 7 codes
# mean, 22 max).
TAG_BT709 = "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709"
# Full-range frames to TV range, matrix and tags kept (UI proxies of full-range BT.601, #441).
TV_RANGE = "scale=out_range=tv"
# To the BT.601 full range every decoder reads a JPEG as (UI stills, #441); the input range is
# the frame's. The mjpeg encoder only re-tags: a BT.709 still was 7.4 codes off (mean RGB on
# bars, 32 max) in the UI, while its export was right.
_TO_JPEG = "colorspace=all=bt470bg:iall={}:range=pc:fast=1"
# Log/flat look of a 10-bit SDR source (one small frame, luma 0-1): mean HSV saturation
# below LOG_MAX_SATURATION, lifted blacks (1 % luma above LOG_MIN_BLACK), no near-white
# (99 % luma below LOG_MAX_WHITE) and still a picture (spread above LOG_MIN_SPREAD), so
# a black, white or uniform frame never counts.
LOG_MAX_SATURATION = 0.18
LOG_MIN_BLACK = 0.05
LOG_MAX_WHITE = 0.85
LOG_MIN_SPREAD = 0.15
_LOG_FRAME = (64, 36)
_HIGH_BIT_RE = re.compile(r"p0?1[0-6](?:le|be)?$")  # yuv420p10le, p010le, gbrp12le, ...

# Sources already reported this process (once per source, not once per clip).
_color_noted: set[str] = state.register_container(__name__, "_color_noted", set())


def color_kind(info: MediaInfo) -> str | None:
    """``"HLG"``, ``"PQ"`` or ``"BT.2020"`` when ``info`` needs an SDR Rec.709 conversion."""
    if info.color_transfer in HDR_TRANSFERS:
        return HDR_TRANSFERS[info.color_transfer]
    if (
        info.color_transfer in BT2020_TRANSFERS
        or info.color_primaries == "bt2020"
        or info.color_space in ("bt2020nc", "bt2020c")
    ):
        return "BT.2020"
    return None


def is_high_bit(info: MediaInfo) -> bool:
    """True for a 10-bit (or deeper) source, HDR included."""
    return bool(_HIGH_BIT_RE.search(info.pix_fmt or ""))


def is_high_bit_sdr(info: MediaInfo) -> bool:
    """True for a 10-bit (or deeper) source that gets no HDR or BT.2020 conversion
    (:func:`color_kind`): the sources :func:`warn_if_log` checks and whose log look
    :mod:`cutpoint.color` skips."""
    return is_high_bit(info) and not color_kind(info)


def sdr_filter(info: MediaInfo, filters: frozenset[str] | None = None) -> str:
    """Filters converting an HDR or BT.2020 source to SDR Rec.709, "" for any other source.

    HLG and PQ are linearised, tone-mapped (``tonemap``: mobius for HLG, hable for PQ) and
    re-encoded as BT.709 with ``zscale``; BT.2020 SDR only changes primaries and matrix. They
    go after the scale and before ``format=yuv420p``. ``filters`` is this ffmpeg's filter
    list (default :func:`~cutpoint.ffmpeg_utils.ffmpeg_filters`); without ``zscale`` (or
    ``tonemap``) a WARNING says so once per source and the chain stays as it was.
    """
    kind = color_kind(info)
    if kind is None:
        return ""
    have = ffmpeg_filters() if filters is None else filters
    need = ("zscale", "tonemap") if kind in ("HLG", "PQ") else ("zscale",)
    missing = [f for f in need if f not in have]
    if missing:
        _note(
            info,
            logging.WARNING,
            "%s is %s video but this ffmpeg has no %s filter: shown and exported without "
            "conversion to SDR Rec.709 (colors may look washed out). "
            "Use an ffmpeg build with zscale (libzimg)",
            info.path.name,
            kind,
            " or ".join(missing),
        )
        return ""
    pin = info.color_primaries if info.color_primaries in _ZSCALE_PRIMARIES else "bt2020"
    min_ = info.color_space if info.color_space in _ZSCALE_MATRICES else "bt2020nc"
    _note(info, logging.INFO, "%s is %s video: converting to SDR Rec.709", info.path.name, kind)
    if kind == "BT.2020":
        tin = info.color_transfer if info.color_transfer in BT2020_TRANSFERS else "bt709"
        return f"zscale=tin={tin}:pin={pin}:min={min_}:t=bt709:p=bt709:m=bt709:r=tv"
    # Every zscale names its input and output: a step reading untagged frames fails
    # ("no path between colorspaces"), and a zscale ``pin`` does not tag its output.
    # Reference: libplacebo bt.2390 (not used: it needs Vulkan), mean luma of 3 frames each.
    # PQ: at npl=100 diffuse white (203 nits) is linear 2.0 and hable rolls it off close to
    # the reference (Eclipse +1.4 %, Swan -0.6 %); the peak is 1000 nits unless the frames
    # carry light-level metadata. HLG (#449): the same chain was 16 % darker on a real phone
    # clip (Xiaomi 14T Pro). mobius at npl=203 (diffuse white is 1.0, peak 1000/203) keeps
    # midtones linear and came within 3 % (-2.7 %, mean luma error 1.6 % against 9.5 %).
    # mobius had looked milky (lifted shadows) at npl=100, which puts diffuse white at 2.0.
    # On PQ (Eclipse, Swan) the HLG chain was 15 % too bright, so PQ keeps hable (Jellyfin
    # HDR10: -21 % with hable and with libplacebo peak_detect=0, a dynamic-peak gap).
    # desat>0 greys bright colours. CPU cost: about 30 fps at 1080p (8 threads), so HDR sources export slower;
    # SDR sources never run it.
    # HLG agamma=0 (#454): zscale's default approximate gamma applies the HLG OOTF (gamma 1.2)
    # to R, G and B one by one instead of to luminance (BT.2100), which made HLG 16-19 % more
    # saturated (HSV) than the bt.2390 reference (Xiaomi, Swan->HLG). With agamma=0 zimg
    # scales by luminance: Xiaomi +1.3 %, and HLG and PQ copies of one clip now agree (Swan
    # 0.198/0.201, Eclipse 0.374/0.375). It halves the HLG chain's speed (about 45 to 25 fps
    # at 1080p); PQ keeps the default, its decode has no OOTF.
    if kind == "HLG":
        npl, exact = 203, ":agamma=0"
        tone = f"mobius:param=0.5:peak={HLG_PEAK_NITS / npl:.3f}:desat=0"
    else:
        npl, exact, tone = 100, "", "hable:desat=0"
    return (
        f"zscale=tin={info.color_transfer}:pin={pin}:min={min_}:t=linear:npl={npl}:p=bt709"
        f"{exact},"
        f"format=gbrpf32le,tonemap=tonemap={tone},"
        "zscale=tin=linear:pin=bt709:t=bt709:p=bt709:m=bt709:r=tv"
    )


def bt601_matrix(info: MediaInfo) -> str | None:
    """The BT.601-family matrix (an ffprobe name) of an SDR source, None for any other.

    The matrix tag decides. Without one, SD (:func:`is_sd`) is BT.601: the primaries tag's
    matrix when it is one of :data:`BT601_TAGS`, else ``smpte170m``; HD is BT.709.
    """
    if color_kind(info):
        return None
    if info.color_space:
        return info.color_space if info.color_space in BT601_TAGS else None
    if not is_sd(info):
        return None
    return info.color_primaries if info.color_primaries in BT601_TAGS else "smpte170m"


def is_sd(info: MediaInfo) -> bool:
    """True below 720 lines and 1280 columns of the stored picture (a rotated phone clip's
    before its turn), the size players read as BT.601 when untagged."""
    return info.stored_height <= BT601_MAX_HEIGHT and info.stored_width <= BT601_MAX_WIDTH


def bt709_filter(info: MediaInfo, filters: frozenset[str] | None = None) -> str:
    """Color filters making an exported clip BT.709; they go where :func:`sdr_filter`'s go.

    HDR and BT.2020 sources get :func:`sdr_filter` (``filters`` as there); BT.601 ones
    (:func:`bt601_matrix`) a matrix conversion, with one INFO line per source; HD without a
    matrix tag only :data:`TAG_BT709`. Anything else (BT.709 among it) gets "", the chain of
    before. A non-empty result means the clip takes :data:`BT709_TAGS`.
    """
    if color_kind(info):
        return sdr_filter(info, filters)
    matrix = bt601_matrix(info)
    if matrix:
        why = (
            f"tagged {info.color_space}"
            if info.color_space
            else f"no matrix tag, {info.width}x{info.height}"
        )
        _note(
            info, logging.INFO, "%s is BT.601 video (%s): converting to BT.709", info.path.name, why
        )
        return _BT601_TO_709.format(matrix)
    return "" if info.color_space else TAG_BT709


def preview_filter(info: MediaInfo, filters: frozenset[str] | None = None) -> str:
    """Color filters of a UI preview proxy: :func:`sdr_filter`'s, for full-range BT.601
    :data:`TV_RANGE` (#441).

    A BT.601 proxy keeps its matrix and tags, which players read (and SD without tags is
    BT.601 to them too); only full range is narrowed to the TV range of exports. Every other
    source gets :func:`sdr_filter`'s result, so its proxy keeps its name.
    """
    if bt601_matrix(info) and info.color_range == "pc":
        return TV_RANGE
    return sdr_filter(info, filters)


def still_filter(info: MediaInfo, filters: frozenset[str] | None = None) -> str:
    """Color filters of a JPEG still, so it shows what the source's export shows (#441).

    A JPEG is BT.601 full range to every decoder, and the encoder only re-tags other matrices.
    BT.709 sources (tagged, or HD without a matrix tag, as :func:`bt709_filter` reads them)
    and HDR or BT.2020 ones after their :func:`sdr_filter` are converted to the BT.601 matrix
    and full range; smpte240m to BT.601 as well. Other BT.601 sources (they already are) and
    an HDR source this ffmpeg cannot tone-map get "", the chain of before.
    """
    if color_kind(info):
        sdr = sdr_filter(info, filters)
        return f"{sdr},{_TO_JPEG.format('bt709')}" if sdr else ""
    matrix = bt601_matrix(info)
    if matrix:
        return _TO_JPEG.format(matrix) if matrix == "smpte240m" else ""
    return _TO_JPEG.format("bt709") if info.color_space in (None, "bt709") else ""


def filter_path(path: PurePath) -> str:
    """``path`` as a filter option value inside a filtergraph (``-filter_complex``).

    Forward slashes on Windows (``as_posix``; on POSIX a backslash is a file name character),
    then the two escaping levels of ffmpeg: the option value (``\\``, ``'``, ``:``, so a drive
    colon is not an option separator) and the filtergraph (``\\``, ``'``, ``[``, ``]``, ``,``,
    ``;``). Spaces need no escaping inside a value.
    """
    text = path.as_posix()
    for special in ("\\':", "\\'[],;"):
        text = "".join("\\" + c if c in special else c for c in text)
    return text


def lut_filter(path: PurePath, strength: float = 1.0) -> str | None:
    """Filters grading a BT.709 tv-range clip with the 3D LUT ``path`` (#290 stage 1), for
    :meth:`OutputFormat.video_filter`'s ``color`` after :func:`bt709_filter`'s; None at
    strength 0.

    The frames go to full-range RGB with the BT.709 matrix, through ``lut3d`` (tetrahedral)
    and back to BT.709 tv range. The matrix is explicit: an older ffmpeg's automatic
    conversion would use BT.601. The LUT is assumed to be made for the footage's log or flat
    profile (a GoPro Flat or Insta360 Log to Rec.709 LUT, say); Cutpoint cannot check that.
    Below strength 1 the graded frames are blended over the original at that opacity, in YUV
    (a linear mix, the same as one in RGB, on fewer samples). Strength 1 has no blend.
    The result is tagged BT.709 tv range (:data:`TAG_BT709`): ffmpeg 6.1's ``scale`` back to
    YUV leaves the matrix unset (9.0.2 sets it), and a BT.709 source gets no output tags.
    """
    if strength <= 0:
        return None
    to_rgb = "scale=in_color_matrix=bt709:in_range=tv:out_range=pc"
    grade = f"lut3d=file={filter_path(path)}:interp=tetrahedral"
    to_yuv = "scale=out_color_matrix=bt709:out_range=tv"
    tag = f"{TAG_BT709}:range=tv"
    if strength >= 1:
        return f"{to_rgb},{grade},{to_yuv},{tag}"
    return (
        f"split=2[lut_o][lut_i];[lut_i]{to_rgb},{grade},{to_yuv}[lut_g];"
        f"[lut_g][lut_o]blend=all_mode=normal:all_opacity={strength:g},{tag}"
    )


GRADE_KEYS = ("lut", "color")  # manifest.json keys of a graded clip (``color``: #290 stage 2)


class Grade(Protocol):
    """A clip's colour grade (#290), applied after the BT.709 conversion; :class:`Lut` is one.

    ``filter()`` is its video filter chain ("" for none); ``to_json()`` the manifest.json keys
    that record it, which :func:`grade_from_entry` reads back.
    """

    def filter(self) -> str: ...

    def to_json(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class Lut:
    """A ``--lut`` grade: an absolute LUT file and its ``--lut-strength`` (0-1)."""

    path: Path
    strength: float = 1.0

    def filter(self) -> str:
        """:func:`lut_filter` ("" at strength 0)."""
        return lut_filter(self.path, self.strength) or ""

    def to_json(self) -> dict[str, Any]:
        """manifest.json keys of a clip graded with it: ``lut`` and ``lut_strength``."""
        return {"lut": str(self.path), "lut_strength": self.strength}

    @classmethod
    def from_entry(cls, entry: dict[str, Any]) -> Lut | None:
        """The grade a manifest entry records (:meth:`to_json`), None for an ungraded clip."""
        if not entry.get("lut"):
            return None
        return cls(Path(entry["lut"]), float(entry.get("lut_strength", 1.0)))


def grade_from_entry(entry: dict[str, Any]) -> Grade | None:
    """The grade a manifest entry records (:meth:`Grade.to_json`), None for an ungraded clip:
    a ``--lut`` grade (:meth:`Lut.from_entry`) or a ``--color`` one
    (:meth:`cutpoint.color.AutoGrade.from_entry`, skipped ones included)."""
    from cutpoint.color import AutoGrade  # noqa: PLC0415 - it imports this module

    return Lut.from_entry(entry) or AutoGrade.from_entry(entry)


def check_lut(path: Path | str, strength: float = 1.0, what: str = "--lut") -> Lut:
    """Validate a LUT before any work: a readable ``.cube`` / ``.3dl`` file ffmpeg's
    ``lut3d`` loads, and a strength from 0 to 1.

    Returns:
        The :class:`Lut` with the absolute path.

    Raises:
        FileNotFoundError: If the file does not exist.
        jsonout.ArgumentError: If it is not a file, cannot be read, has another extension,
            ffmpeg cannot load it, or ``strength`` is outside 0-1.
    """
    path = Path(path).absolute()
    if not 0 <= strength <= 1:
        raise jsonout.ArgumentError(f"{what} strength {strength:g}: must be from 0 to 1")
    if path.suffix.lower() not in LUT_SUFFIXES:
        raise jsonout.ArgumentError(
            f"{what} {path}: not a LUT file (use {' or '.join(LUT_SUFFIXES)})"
        )
    if not path.exists():
        raise FileNotFoundError(f"{what} file not found: {path}")
    try:
        with path.open("rb") as f:
            f.read(1)
    except OSError as err:
        raise jsonout.ArgumentError(f"{what} {path}: cannot be read ({err})") from None
    # One tiny frame through lut3d: a malformed LUT fails now, not after hours of analysis.
    graph = f"color=s=16x16:d=0.04,format=gbrp,lut3d=file={filter_path(path)}"
    try:
        run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", graph, "-f", "null", "-"])
    except FFmpegError as err:
        raise jsonout.ArgumentError(f"{what} {path}: ffmpeg cannot load it ({err})") from None
    return Lut(path, strength)


def _note(info: MediaInfo, level: int, msg: str, *args: object) -> None:
    """Log ``msg`` once per source and level."""
    key = f"{level}:{info.path}"
    if key not in _color_noted:
        _color_noted.add(key)
        logger.log(level, msg, *args)


def log_stats(frame: np.ndarray) -> tuple[float, float, float]:
    """Mean HSV saturation and the 1 % and 99 % luma (all 0-1) of an RGB uint8 frame."""
    rgb = frame.reshape(-1, 3).astype(np.float32) / 255.0
    hi, lo = rgb.max(axis=1), rgb.min(axis=1)
    sat = np.where(hi > 0, (hi - lo) / np.maximum(hi, 1e-6), 0.0)
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    p1, p99 = np.percentile(luma, [1, 99])
    return float(sat.mean()), float(p1), float(p99)


def looks_log(saturation: float, black: float, white: float) -> bool:
    """True for flat stats: low saturation and compressed luma (see :func:`log_stats`)."""
    return (
        saturation < LOG_MAX_SATURATION
        and black > LOG_MIN_BLACK
        and white < LOG_MAX_WHITE
        and white - black > LOG_MIN_SPREAD
    )


def warn_if_log(src: Path, info: MediaInfo, at: float) -> None:
    """WARNING once per source when 10-bit SDR footage looks log/flat; never applies a LUT.

    Only 10-bit (or deeper) sources that get no HDR conversion are checked, with one
    64x36 frame of ``src`` at ``at`` s; a failed grab skips the check.
    """
    key = f"log:{src}"
    if key in _color_noted or not is_high_bit_sdr(info):
        return
    _color_noted.add(key)
    w, h = _LOG_FRAME
    frames = decode_raw(
        src,
        size=(w, h),
        vf=f"scale={w}:{h}:flags=area,format=rgb24",
        start=at,
        duration=1.0,
        hwaccel=None,
        timeout=60,
    )
    try:
        got = next(frames, None)
    except FFmpegError as err:
        logger.debug("log check of %s skipped: %s", src.name, err)
        return
    finally:
        frames.close()
    if got is None:
        return
    sat, black, white = log_stats(got[1])
    logger.debug("%s: saturation %.3f, luma %.3f-%.3f", src.name, sat, black, white)
    if looks_log(sat, black, white):
        message = (
            f"{src.name} looks like log/flat footage (10-bit, saturation {sat:.2f}, luma "
            f"{black:.2f}-{white:.2f}): clips keep that look; give your camera's LUT with "
            "--lut FILE or apply it in an editor for normal colors"
        )
        jsonout.log_warn("log_footage", message, [src], logger=logger)


def audio_fade_filter(
    dur: float,
    fade: float,
    audio: float | None = None,
    *,
    fade_in: bool = True,
    fade_out: bool = True,
) -> str:
    """``afade`` in/out for a clip of ``dur`` seconds ("" when ``fade`` is 0).

    ``audio`` is the audio the clip holds (s), None when unknown. Audio more than
    :data:`AUDIO_SHORT_S` shorter than the clip fades out at its own end (#250), not
    after it. The fade is at most a quarter of the clip (or of the shorter audio).
    Timestamps are reset first so ``st`` is relative to the clip start whatever the
    input seek produced. ``fade_in`` / ``fade_out`` False leave that side out ("" when both
    are left out).
    """
    if audio is not None and audio < dur - AUDIO_SHORT_S:
        dur = audio
    f = min(fade, dur / 4)
    if f <= 0.005 or not (fade_in or fade_out):
        return ""
    edges = [f"afade=t=in:st=0:d={f:.3f}:curve=qsin"] if fade_in else []
    if fade_out:
        edges.append(f"afade=t=out:st={max(0.0, dur - f):.3f}:d={f:.3f}:curve=qsin")
    return ",asetpts=PTS-STARTPTS," + ",".join(edges)


# ffmpeg 7 and later fail when a clip has no sound in its range; 6.1 leaves the stream out (#1955).
# With picture and sound in graphs of their own 9.0.2 may leave it out too (#2057).
# Any failure before the first packet ends with these lines too, e.g. a GPU encoder's. Every
# version also fails when it can decode none of the packets there.
_EMPTY_STREAM_RE = re.compile(
    r"Could not open encoder before EOF|received no packets|Decode error rate \S+ exceeds"
)

_NO_SOUND_WRITTEN = "its audio stream received no packets"


@state.register_cache
@cache
def _empty_sound_fails() -> bool:
    """Whether this ffmpeg fails on a clip without sound in its range: 7 and later, a git build
    or an unreadable version too."""
    try:
        version = ffmpeg_utils.run(["ffmpeg", "-hide_banner", "-version"], timeout=30)
    except FFmpegError:
        return True
    major = ffmpeg_utils.ffmpeg_major(version)
    return major is None or major >= 7


@dataclass
class ClipSound:
    """The audio of one clip's export: the source's, or silence (``silent``) when the source
    has no audio or none in the clip's range."""

    silent: bool = False
    # silent although it could not be told whether the range has sound (_unsure, #2070)
    unconfirmed: bool = False
    # silent although the source has sound there that could not be read (warn_if_unread, #2079)
    unread: bool = False
    # the clip's one retry after a stalled ffmpeg is used (#2088): for all of its exports
    stalled: bool = False
    # its sound is read from the recording's sound files (_file_sound, #1978): ``silent`` then
    # says that they have none in its range, ``unread`` that a track of its mix did not decode
    from_files: bool = False
    # from the files, where in the clip a track of its mix did not decode (``sound_damaged``)
    # and where the clip has no sound for a gap in them (``sound_gap``): _FileSound's
    damaged: tuple[tuple[int, float, float], ...] = ()
    gaps: tuple[tuple[float, float], ...] = ()

    @property
    def mark(self) -> str | None:
        """The manifest ``sound`` of the clip: ``"unreadable"`` (``sound_unreadable`` warning),
        ``"damaged"`` (``sound_damaged``), ``"unconfirmed"`` (``sound_unconfirmed`` warning) or
        None. The warnings exclude each other (a clip warned as unreadable is neither damaged
        nor unconfirmed: it is silent, a damaged one is not); unreadable is the strongest one."""
        if self.unread:
            return "unreadable"
        return "damaged" if self.damaged else "unconfirmed" if self.unconfirmed else None

    def run(
        self,
        once: Callable[[bool], str],
        heard: Callable[[], bool],
        quiet: Callable[[], bool] = lambda: False,
    ) -> str:
        """``once(False)``, the export as it is; when ffmpeg fails as it does on empty audio and
        ``heard()`` (by :func:`has_sound`) finds none, ``once(True)``, the one with silence.
        ``quiet()`` (:func:`_quiet_unconfirmed`) takes that failure for no sound where it cannot
        be told (``unconfirmed``), unless the silent run fails too: then it was not the sound
        (e.g. a GPU encoder's), and the next encoder tries the sound again. Returns ffmpeg's
        messages, of both runs."""
        text = ""
        if not self.silent:
            try:
                return once(False)
            except FFmpegError as err:
                if not _EMPTY_STREAM_RE.search(str(err)):
                    raise
                if quiet():
                    self.silent = self.unconfirmed = True
                    try:
                        return f"{err}\n{once(True)}"
                    except FFmpegError:
                        self.silent = self.unconfirmed = False
                        raise
                if heard():
                    raise
                text = f"{err}\n"
            self.silent = True
        return text + once(True)


def has_sound(inputs: list[str], af: str, video: bool = False) -> bool:
    """Whether the audio graph ``af`` (output ``[a]``) gives any sample of ``inputs`` (ffmpeg
    input arguments). True when ffmpeg fails for another reason than empty audio. ``video``:
    the export reads input 0's video too, so this does: in an MPEG-TS the clip's place depends
    on the streams read (:data:`~cutpoint.ffmpeg_utils.TS_CONTAINERS`)."""
    args = ["ffmpeg", "-v", "error", "-max_error_rate", "1", *inputs]
    args += ["-filter_complex", af, "-map", "[a]"]
    args += ["-map", "0:V:0", "-c:v", "copy"] if video else []
    try:
        out = run([*args, "-frames:a", "1", "-f", "framecrc", "-"])
    except FFmpegError as err:
        return not _EMPTY_STREAM_RE.search(str(err))
    return re.search(r"(?m)^0,", out) is not None


# Audio packets this close (s) to the ends of a clip do not tell that its sound is unreadable:
# the first ones of a track or after a seek decode to nothing in some codecs
UNREAD_EDGE_S = 0.2


def warn_if_unread(
    name: str, src: Path, info: MediaInfo, start: float, end: float, tracks: Sequence[int]
) -> bool:
    """Warn that the clip ``name``, ``start``-``end`` of ``src`` (``info``: of the file read for
    it), is silent because its sound could not be read: for a clip that got silence as no sample
    of the audio ``tracks`` was decoded, when they have packets there. A failed check is only
    logged (DEBUG). Returns whether it warned."""
    if not tracks:
        return False
    try:
        # ffprobe's parser drops packets without a frame header, but tells the time of each frame
        # where one packet holds many (MPEG-TS/PS)
        unread = any(
            _has_packets(info, start, end, tracks, opts) for opts in ((), ("-fflags", "+noparse"))
        )
    except (FFmpegError, OSError) as err:
        logger.debug("%s: audio packets not checked: %s", name, err)
        return False
    if unread:
        _warn_unread(name, src)
    return unread


def _warn_unread(name: str, src: Path) -> None:
    """The ``sound_unreadable`` warning of the clip ``name`` of ``src``."""
    message = f"{name} is silent: its sound in {src.name} could not be read"
    jsonout.log_warn("sound_unreadable", message, [src], logger=logger)


def _spot(a: float, b: float) -> str:
    """A stretch of a clip, ``a``-``b`` s from its start, as the warnings name it."""
    return f"{a:.1f} s" if f"{a:.1f}" == f"{b:.1f}" else f"{a:.1f}-{b:.1f} s"


def warn_damaged(name: str, src: Path, damaged: Sequence[tuple[int, float, float]]) -> None:
    """The ``sound_damaged`` warning of the clip ``name`` of ``src``: ``damaged`` (track, start,
    end in the clip, s; an end of inf: none of the track decodes) is silent there."""
    parts = []
    for i in dict.fromkeys(i for i, _a, _b in damaged):
        at = [(a, b) for k, a, b in damaged if k == i]
        if any(math.isinf(b) for _a, b in at):
            parts.append(f"audio track {i + 1} throughout (none of it decodes)")
        else:
            parts.append(f"audio track {i + 1} at {', '.join(_spot(a, b) for a, b in at)}")
    message = (
        f"{name}: part of its sound in {src.name} could not be decoded and is silent in the clip: "
        f"{'; '.join(parts)}"
    )
    jsonout.log_warn("sound_damaged", message, [src], logger=logger)


def warn_gaps(name: str, src: Path, gaps: Sequence[tuple[float, float]]) -> None:
    """The ``sound_gap`` warning of the clip ``name`` of ``src``: ``gaps`` (start, end in the
    clip, s) where it has no sound for a gap in the recording's (:attr:`_FileSound.gaps`)."""
    spots = ", ".join(f"{b - a:.1f} s at {a:.1f} s" for a, b in gaps)
    message = f"{name}: {src.name} has no sound for {spots} of the clip"
    jsonout.log_warn("sound_gap", message, [src], logger=logger)


def warn_unconfirmed(name: str, src: Path) -> None:
    """Warn that the clip ``name`` of ``src`` is silent though it could not be confirmed that
    the recording has no sound there (:attr:`ClipSound.unconfirmed`)."""
    message = (
        f"{name} is silent: Cutpoint cannot confirm that {src.name} (MPEG-TS/PS with several "
        "audio tracks) has no sound in its range. Check the clip; if that part of the recording "
        "is quiet, nothing needs doing"
    )
    jsonout.log_warn("sound_unconfirmed", message, [src], logger=logger)


def _has_packets(
    info: MediaInfo, start: float, end: float, tracks: Sequence[int], options: Sequence[str]
) -> bool:
    """Whether ffprobe, with ``options``, finds packets of the audio ``tracks`` in a clip, away
    from its ends (:data:`UNREAD_EDGE_S`)."""
    first, last = info.fstart + start, info.fstart + end
    # every stream: with the audio alone, a read after its end goes on to the file's end
    data = ffprobe_json(
        info.path,
        entries="stream=index,codec_type:packet=stream_index,pts_time,flags",
        options=("-read_intervals", f"{first:.3f}%{last:.3f}", *options),
    )
    audio = [s["index"] for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    used = {audio[i] for i in tracks if i < len(audio)}
    return any(
        p.get("stream_index") in used
        and "D" not in p.get("flags", "")  # cut away by the file's edit list
        and first + UNREAD_EDGE_S <= float(p.get("pts_time", "-inf")) <= last - UNREAD_EDGE_S
        for p in data.get("packets", [])
    )


def video_complete(sources: Iterable[MediaInfo], start: float, end: float, got: float) -> bool:
    """Whether ``got`` s of video are all a clip ``start``-``end`` of ``sources`` can have: up to
    its end, or to where a source's video ends, less :data:`CLIP_SHORT_S` or one source frame.
    For clips with a silent track, whose length hides a short video (#1952)."""
    if got >= end - start - CLIP_SHORT_S:
        return True
    infos = list(sources)
    last = min(end, *(video_end(i) for i in infos))
    frame = max(1 / float(i.fps) for i in infos)
    return got >= last - start - max(CLIP_SHORT_S, frame + 0.05)


def limiter_chain(limit_db: float, soxr: bool) -> str:
    """Oversampled (192 kHz) lookahead limiter at ``limit_db`` dBFS, back to 48 kHz afterwards
    (with soxr when ``soxr``, else ffmpeg's default resampler)."""
    lin = max(0.0625, 10 ** (limit_db / 20))
    resampler = ":resampler=soxr" if soxr else ""
    return (
        f"aresample=192000,alimiter=limit={lin:.4f}:attack=1:release=60:level=0:"
        f"latency=1,aresample=48000{resampler}"
    )


# Peak compression and clip leveling (#326, ``--compress-peaks``). Every clip of a set is
# measured (momentary loudness, BS.1770 blocks); the set's typical level is the median of
# its blocks that are not silence or room tone (above the pooled gated loudness minus
# PEAK_GATE_LU). An RMS compressor starts ``threshold`` dB above that level (set in LUFS;
# acompressor measures each channel's RMS, so on stereo it acts about 2-3 dB later), the same for
# every clip, so shouts, laughs into the mic and gunfire are pulled toward the speech of
# the whole set, not toward each clip's own (often near-silent) background. Each clip also
# gets a gain that moves its loudness after compression ``level`` of the way to the set's
# mean (at most ``max_boost`` up and ``max_cut`` down: a boost also lifts background noise).
# The gain goes before the compressor, so the bursts of a boosted clip are still caught.
# Measured on 12 clips of an R6 montage (gunfire, shouting), a voice-chat recording and
# GoPro wind, exported and assembled with --loudnorm (before #523, dynamic loudnorm; table
# in the #326 PR): the loudest
# moment above the speech level 12.2 dB -> 7.5 (light) / 5.2 (strong), 99th-percentile
# momentary loudness above speech 10.0 -> 5.9 / 2.8 dB, clip loudness spread 9.9 -> 4.3 /
# 4.7 LU, true peak unchanged (-2.2 / -2.0 dBTP). The cost: the quiet parts of boosted
# clips rise with them (commentary background +5.5 / +9.9 dB, +2.5 / +4.9 relative to
# speech); hence the boost caps. Attack 5 ms (1 ms caught 0.3 dB more, 20 ms let 0.7 dB
# more through); release 200 ms: a +19 dB burst recovers to within 1 dB 170-220 ms after
# it ends (500 ms ducks the next words for about half a second, 100 ms let 0.5 dB more by).
@dataclass(frozen=True)
class PeakPreset:
    """One ``--compress-peaks`` preset (see the comment above it)."""

    threshold: float  # dB above the set's typical loudness where compression starts
    ratio: float
    attack: float  # ms
    release: float  # ms
    level: float  # 0-1: share of the way each clip moves to the set's mean loudness
    max_boost: float  # dB
    max_cut: float  # dB


PEAK_PRESETS = {
    "light": PeakPreset(8.0, 3.0, 5.0, 200.0, 0.5, 6.0, 12.0),
    "strong": PeakPreset(4.0, 6.0, 5.0, 200.0, 1.0, 10.0, 20.0),
}
PEAK_GATE_LU = 20.0  # blocks this far below the pooled loudness are background, not "typical"
SILENT_LUFS = -70.0  # BS.1770 absolute gate
PEAK_THRESHOLD_MIN, PEAK_THRESHOLD_MAX = -60.0, -0.1  # dBFS acompressor accepts
# Container tag of a clip exported with compression (``assemble`` reads it, so a clip
# renamed during review is still not compressed twice).
PEAK_TAG = "cutpoint:compress_peaks"
# The limiter after a compressed clip's edge fade: AAC 192k adds up to +1.2 dB of true
# peak, so clips stay below about -1.8 dBTP.
CLIP_LIMIT_DB = -3.0
_GAIN_STEP = 0.25  # dB grid of the leveling search
_GAIN_SPAN = 40.0


def gated_loudness(blocks: np.ndarray) -> float | None:
    """BS.1770 integrated loudness of momentary ``blocks`` (LUFS), None when all are silent."""
    b = blocks[blocks > SILENT_LUFS]
    if b.size == 0:
        return None
    energy = 10 ** (b / 10)
    gated = energy[b > 10 * np.log10(energy.mean()) - 10]
    return float(10 * np.log10(gated.mean()))


def _compressed(blocks: np.ndarray, threshold: float, ratio: float) -> np.ndarray:
    """``blocks`` through the compressor's static curve (an estimate of its output)."""
    return np.where(blocks > threshold, threshold + (blocks - threshold) / ratio, blocks)


@dataclass(frozen=True)
class PeakPlan:
    """Compressor threshold and per-clip gains for one set of clips (:func:`plan_peaks`)."""

    preset: str
    threshold: float  # dB (RMS, dBFS) where the compressor starts
    gains: tuple[float | None, ...]  # dB per clip; None = the clip is left alone
    makeup: tuple[float | None, ...] = ()  # dB per clip after the compressor (:func:`plan_makeup`)

    def filter(self, i: int) -> str:
        """``,volume=...,acompressor=...[,volume=...]`` for clip ``i`` ("" when it is left
        alone); the last ``volume`` is its makeup gain."""
        gain = self.gains[i]
        if gain is None:
            return ""
        p = PEAK_PRESETS[self.preset]
        volume = f",volume={gain:.2f}dB" if gain else ""
        makeup = self.makeup[i] if self.makeup else None
        return (
            f"{volume},acompressor=threshold={10 ** (self.threshold / 20):.6f}:ratio={p.ratio:g}:"
            f"attack={p.attack:g}:release={p.release:g}:detection=rms:link=maximum"
            + (f",volume={makeup:.2f}dB" if makeup else "")
        )

    def measure_chain(self, i: int) -> str:
        """Clip ``i``'s gain and compressor, no makeup, after :data:`A_FMT` as in the export (a
        mono source reaches the compressor upmixed, 3 dB lower per channel), as a filter prefix
        ending in a comma (:func:`~cutpoint.ffmpeg_utils.clip_momentary` ``chain``; "" when it
        is left alone)."""
        return f"{A_FMT}{replace(self, makeup=()).filter(i)}," if self.gains[i] is not None else ""


def plan_peaks(
    preset: str,
    series: list[list[float]],
    durations: list[float],
    apply: list[bool] | None = None,
) -> PeakPlan | None:
    """Plan ``preset`` for clips with momentary loudness ``series``
    (:func:`~cutpoint.ffmpeg_utils.clip_momentary`) and ``durations`` (s).

    Every clip counts for the typical level and the mean; only clips with ``apply`` (default
    all) and audio above silence get a filter. Returns None when no clip gets one.
    """
    p = PEAK_PRESETS[preset]
    blocks = [np.asarray(s, dtype=float) for s in series]
    pooled = np.concatenate([np.zeros(0), *(b[b > SILENT_LUFS] for b in blocks)])
    whole = gated_loudness(pooled)
    if whole is None:
        return None
    threshold = float(np.median(pooled[pooled > whole - PEAK_GATE_LU])) + p.threshold
    # acompressor takes -60.2..0 dBFS only (near-silent or very loud footage would fail).
    threshold = min(PEAK_THRESHOLD_MAX, max(PEAK_THRESHOLD_MIN, threshold))
    loud = [gated_loudness(_compressed(b, threshold, p.ratio)) for b in blocks]
    heard = [(10 ** (v / 10), d) for v, d in zip(loud, durations, strict=True) if v is not None]
    target = 10 * np.log10(np.average([e for e, _ in heard], weights=[d for _, d in heard]))
    grid = np.arange(-_GAIN_SPAN, _GAIN_SPAN + _GAIN_STEP / 2, _GAIN_STEP)
    gains: list[float | None] = []
    for i, b in enumerate(blocks):
        if loud[i] is None or (apply is not None and not apply[i]):
            gains.append(None)
            continue
        # The gain whose compressed loudness is nearest the mean; of near-equal ones the
        # smallest (a heavily compressed clip hardly gets louder with more gain).
        cost = [
            abs((gated_loudness(_compressed(b + g, threshold, p.ratio)) or -120.0) - target)
            + 0.05 * abs(g)
            for g in grid
        ]
        full = float(grid[int(np.argmin(cost))])
        gains.append(round(max(-p.max_cut, min(p.max_boost, p.level * full)), 2))
    if all(g is None for g in gains):
        return None
    return PeakPlan(preset, round(threshold, 2), tuple(gains))


def plan_makeup(
    plan: PeakPlan, series: list[list[float]], compressed: list[list[float]]
) -> PeakPlan:
    """``plan`` with one makeup gain for the whole set, so the set keeps its loudness.

    ``series`` is each clip's momentary loudness as in :func:`plan_peaks`, ``compressed`` the
    same measured through :meth:`PeakPlan.measure_chain` (ignored for clips left alone). The
    makeup is the gain, after the compressor, that brings the set's integrated loudness (all
    clips pooled, so weighted by duration) back to that of ``series``. It is at most the
    preset's ``max_boost`` and at most ``max_boost`` minus the clip's own leveling gain, so the
    quiet parts of a clip never rise more than ``max_boost`` in all; at least ``-max_cut``.
    """
    p = PEAK_PRESETS[plan.preset]
    before = [np.asarray(s, dtype=float) for s in series]
    target = gated_loudness(np.concatenate([np.zeros(0), *before]))
    applied = [g is not None for g in plan.gains]
    if target is None or not any(applied):
        return replace(plan, makeup=tuple(None if g is None else 0.0 for g in plan.gains))
    after = [np.asarray(c if a else s, dtype=float)
             for s, c, a in zip(series, compressed, applied, strict=True)]  # fmt: skip

    def gains(m: float) -> list[float | None]:
        return [None if g is None else min(m, p.max_boost - g) for g in plan.gains]

    def loudness(m: float) -> float:
        shifted = [b + (g or 0.0) for b, g in zip(after, gains(m), strict=True)]
        return gated_loudness(np.concatenate([np.zeros(0), *shifted])) or -120.0

    grid = np.arange(-p.max_cut, p.max_boost + _GAIN_STEP / 2, _GAIN_STEP)
    best = float(grid[int(np.argmin([abs(loudness(m) - target) + 0.01 * abs(m) for m in grid]))])
    return replace(plan, makeup=tuple(None if g is None else round(g, 2) for g in gains(best)))


MEASURE_WORKERS = 4  # clips measured at once by plan_set (each is one ffmpeg child)


def plan_set(
    preset: str,
    measure: Callable[[int, str], list[float]],
    durations: list[float],
    apply: list[bool],
    baked: int | None = None,
) -> PeakPlan | None:
    """:func:`plan_peaks` and :func:`plan_makeup` for one set of clips, with one INFO line.

    ``measure(i, chain)`` is clip ``i``'s momentary loudness
    (:func:`~cutpoint.ffmpeg_utils.clip_momentary`; ``chain`` "" for the clip as it is, else
    :meth:`PeakPlan.measure_chain`, the clips that get a filter measured again through it);
    ``apply`` as in :func:`plan_peaks`. ``baked``: the clips with compression baked in, named
    in the INFO line (None: not named). Returns None (one INFO line) when no clip has audio
    above silence. The clips are measured :data:`MEASURE_WORKERS` at a time
    (:func:`~cutpoint.ffmpeg_utils.map_in_steps`): the first measurement that fails ends the
    plan with its error, those still queued never start, and a Ctrl+C is seen at once.
    """
    n = len(durations)
    series = map_in_steps(lambda i: measure(i, ""), range(n), MEASURE_WORKERS, first_error=True)
    plan = plan_peaks(preset, series, durations, apply)
    if plan is None:
        logger.info("Compress peaks: no clip has audio above silence")
        return None
    chains = [plan.measure_chain(i) for i in range(n)]
    compressed = map_in_steps(
        lambda i: measure(i, chains[i]) if chains[i] else [],
        range(n),
        MEASURE_WORKERS,
        first_error=True,
    )
    plan = plan_makeup(plan, series, compressed)
    logger.info(
        "Compress peaks (%s): compressor from %.1f dB RMS; clip gains %s; makeup %s"
        + ("" if baked is None else "; %d baked"),
        preset,
        plan.threshold,
        " ".join("-" if g is None else f"{g:+.1f}" for g in plan.gains),
        " ".join("-" if m is None else f"{m:+.1f}" for m in plan.makeup),
        *(() if baked is None else (baked,)),
    )
    return plan


_MAX_RATE = 1000  # fps: above it a number is no frame rate


def rate_json(fps: int | Fraction) -> int | str:
    """``fps`` as ffmpeg, manifest.json and the cache keys take it: the int when whole (30, as
    before #2186), else ``"n/d"`` (``"30000/1001"``: a Fraction is not JSON, a float not exact).
    """
    rate = Fraction(fps)
    return rate.numerator if rate.denominator == 1 else f"{rate.numerator}/{rate.denominator}"


def read_rate(value: object) -> int | Fraction:
    """The rate :func:`rate_json` wrote, and only that: a whole rate as an int (30), else the
    reduced ``"n/d"`` (``"30000/1001"``), up to 1000 fps. An int when whole.

    ``29.97``, ``"29.97"``, ``"1e2"``, ``" 30 "``, ``"30"``, ``"30/1"`` and ``"60000/1000"``
    are not read: the writer never makes them, and ``extend`` would write them back as they
    are. ``rate_json(read_rate(x)) == x`` for every ``x`` read.

    Raises:
        ValueError: If ``value`` is not a rate :func:`rate_json` writes.
    """
    rate: Fraction | None = None
    if isinstance(value, int) and not isinstance(value, bool):
        rate = Fraction(value) if value > 0 else None
    elif isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*/[1-9][0-9]*", value):
        rate = Fraction(value)
    if rate is None or rate > _MAX_RATE or rate_json(rate) != value:
        raise ValueError(f"not a frame rate: {value!r}")
    return rate.numerator if rate.denominator == 1 else rate


def track_timescale(fps: int | Fraction) -> int:
    """The video track time scale of a clip at ``fps``: 90000 when a frame is a whole number of
    its ticks (24, 25, 30000/1001, 30, 50, 60, ...), else the rate's numerator (24000/1001 and
    60000/1001: 1001 ticks a frame). Every frame is then one whole step after the one before,
    and the clips of one export share one time base, as ``assemble --transition fade`` needs to
    stream-copy them (#2186)."""
    rate = Fraction(fps)
    return 90000 if 90000 * rate.denominator % rate.numerator == 0 else rate.numerator


@dataclass(frozen=True)
class OutputFormat:
    """Common format every exported clip is normalised to. ``fps`` is a whole number or a
    Fraction (30000/1001)."""

    width: int
    height: int
    fps: int | Fraction

    @property
    def rate(self) -> int | str:
        """``fps`` as ffmpeg, manifest.json and the cache keys take it (:func:`rate_json`)."""
        return rate_json(self.fps)

    def video_filter(self, vertical: bool, crop: Crop | None = None, color: str = "") -> str:
        """Filter chain producing exactly this format from any input.

        ``crop`` is applied first (trimmed to the output aspect when close, so a
        bordered recording fills the frame), then the usual scale/pad. ``color``
        (:func:`bt709_filter`, then any :func:`lut_filter`) goes just before
        ``format=yuv420p``. ``fps`` comes before ``scale``: after it, ffmpeg 7.1 drops the
        last frame (#1899).
        """
        w, h = self.width, self.height
        pre = ""
        if crop is not None:
            box = crop if vertical else crop.fit_aspect(w / h)
            pre = f"crop={box.w}:{box.h}:{box.x}:{box.y},"
        if vertical:
            geo = f"crop='min(iw,ih*9/16)':'min(ih,iw*16/9)',scale={w}:{h}:out_range=tv"
        else:
            geo = (
                f"scale={w}:{h}:force_original_aspect_ratio=decrease:out_range=tv,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
            )
        color = f"{color}," if color else ""
        return f"{pre}fps={self.rate},{geo},setsar=1,{color}format=yuv420p"


# The rates an export keeps when every source has it (#2186); 30 and 60 come out of the rule
# for any other rate or a mix as well
KEPT_RATES = frozenset(
    {
        Fraction(24000, 1001),
        Fraction(24),
        Fraction(25),
        Fraction(30000, 1001),
        Fraction(50),
        Fraction(60000, 1001),
    }
)


def _fps_text(rate: Fraction) -> str:
    """``rate`` as a person reads it: 25, 29.97, 23.976."""
    return f"{float(rate):.3f}".rstrip("0").rstrip(".")


def export_rate(infos: Sequence[MediaInfo]) -> tuple[int | Fraction, str]:
    """``(frame rate, why)`` of an export of these sources' moments (#2186).

    When every source has the same (snapped, :func:`~cutpoint.ffmpeg_utils.snap_fps`) rate and
    it is one of :data:`KEPT_RATES`, the export keeps it, so no frame is repeated or dropped;
    otherwise (a mix, even 29.97 with 59.94, or a rate like 48 or 120) 60 if a source is above
    50 fps, else 30, as before. A variable rate counts as its average; a source without a
    readable rate was probed as 30. An int when whole (:func:`rate_json`).
    """
    rates = sorted({Fraction(i.fps) for i in infos})
    names = " and ".join(_fps_text(r) for r in rates)
    if len(rates) == 1 and rates[0] in KEPT_RATES:
        rate = rates[0]
        return (rate.numerator if rate.denominator == 1 else rate), f"every source is {names} fps"
    fps = 60 if rates[-1] > 50 else 30
    if len(rates) > 1:
        return fps, f"the sources are {names} fps"
    if rates[0] != fps:
        return fps, f"every source is {names} fps, not a rate an export keeps"
    return fps, f"every source is {names} fps"  # 30 or 60: the same either way


def choose_format(
    infos: list[MediaInfo], vertical: bool, weights: Sequence[float] | None = None
) -> OutputFormat:
    """Output size of a non-vertical export (vertical: always 1080x1920).

    The orientation is the one with most footage: ``weights`` (one per source, e.g. the
    length of the moments exported from it; default: each source's duration) are summed per
    orientation; portrait is height > width, a square source is landscape and a tie goes to
    landscape. The reference is the largest source of that orientation (short side, then long
    side); its short side is capped at 1080 and the long side follows its aspect (both even).
    A clip of the other orientation is padded to this size by the clip filter.

    The frame rate is :func:`export_rate`'s.
    """
    fps, _ = export_rate(infos)
    if vertical:
        return OutputFormat(width=1080, height=1920, fps=fps)
    ws = list(weights) if weights is not None else [i.duration for i in infos]
    portrait = [i for i in infos if i.height > i.width]
    share = sum(w for i, w in zip(infos, ws, strict=True) if i.height > i.width)
    rest = sum(w for i, w in zip(infos, ws, strict=True) if i.height <= i.width)
    pool = (portrait if share > rest else [i for i in infos if i.height <= i.width]) or infos
    ref = max(pool, key=lambda i: (min(i.width, i.height), max(i.width, i.height)))
    short, long_ = min(ref.width, ref.height), max(ref.width, ref.height)
    sh = min(short, 1080)
    sh -= sh % 2
    lg = round(sh * long_ / short / 2) * 2
    if ref.height > ref.width:
        return OutputFormat(width=sh, height=lg, fps=fps)
    return OutputFormat(width=lg, height=sh, fps=fps)


def _export(
    src: Path,
    info: MediaInfo,
    start: float,
    end: float,
    out: Path,
    fmt: OutputFormat,
    vertical: bool,
    crop: Crop | None,
    audio_fade: float,
    name: str,
    peaks: str = "",
    grade: Grade | None = None,
    *,
    sound: ClipSound,
) -> str:
    """Frame-accurate re-encode of [start, end] (absolute source time) straight into ``out``
    (no temporary name); ``name`` is for logs.

    ``audio_fade`` > 0 bakes a short audio fade-in/out into the clip (the
    video stays a hard cut), so a cut never slaps from sound to silence.
    ``peaks`` (:meth:`PeakPlan.filter`) compresses and levels the audio before the fade;
    a true-peak limiter (:data:`CLIP_LIMIT_DB`) then ends the chain.
    ``grade`` (:class:`Grade`, e.g. a :class:`Lut`) grades the video after the BT.709
    conversion. A failed auto-chosen GPU encode is redone on the CPU
    (:func:`encode_with_fallback`).

    The sound comes from the recording's sound files when they can be used (:func:`_file_sound`):
    one run, silent where they have no sound in the clip's range. A file removed before ffmpeg
    read it (by the cache limit) makes it read the source's sound instead, with one INFO line.
    From the source, a clip without any sound in its range is exported again with silence (but
    see :func:`_heard`); ``sound`` then says so (#1955).

    Returns:
        ffmpeg's stderr (check it for read errors; ffmpeg exits 0 after them).
    """
    warn_if_log(src, info, start)
    files = _file_sound(src, info, start, end, name, clips=True)
    sound.silent, sound.unconfirmed = info.audio_streams == 0, False
    sound.from_files = files is not None
    sound.damaged = sound.gaps = ()
    if files is not None:
        sound.silent = not files.spans
        sound.unread = sound.silent and files.undecodable
        if not sound.silent:
            sound.damaged, sound.gaps = files.damaged, files.gaps

    def encode(enc: VideoEncoder) -> str:
        nonlocal files
        if files is not None:
            try:
                return _encode(
                    enc, src, info, start, end, out, fmt, vertical, crop, audio_fade, peaks,
                    grade, sound.silent, name=name, sound=sound, files=files,
                )  # fmt: skip
            except FFmpegError:
                if files.present():
                    raise
                logger.info(
                    "%s: the sound files of %s were removed meanwhile; its sound is read from "
                    "the recording",
                    name,
                    src.name,
                )
                files = None
                sound.silent, sound.unread, sound.from_files = info.audio_streams == 0, False, False
                sound.damaged = sound.gaps = ()
        return sound.run(
            lambda silent: _encode(
                enc, src, info, start, end, out, fmt, vertical, crop, audio_fade, peaks, grade,
                silent=silent, name=name, sound=sound,
            ),
            lambda: _heard(src, info, start, end, audio_fade, peaks),
            lambda: _quiet_unconfirmed(src, info, start, end),
        )  # fmt: skip

    text = encode_with_fallback(encode, name)
    if files is None and not sound.silent and _probe_clip(out, name, src).audio_streams == 0:
        # ffmpeg 7+ may write no sound instead of failing when it has its own graph (#2057):
        # then as when it fails (ClipSound.run); 6.1 writes none where it has no sound
        quiet = _quiet_unconfirmed(src, info, start, end)
        if _empty_sound_fails() and not quiet and _heard(src, info, start, end, audio_fade, peaks):
            raise FFmpegError(f"ffmpeg wrote {name} without sound: {_NO_SOUND_WRITTEN}")
        sound.silent, sound.unconfirmed = True, quiet
        text += encode_with_fallback(encode, name)
    return text


def _probe_clip(path: Path, name: str, src: Path) -> MediaInfo:
    """:func:`probe` of the clip ``name`` ffmpeg wrote to ``path`` from ``src``. A clip without
    picture, which ffmpeg may write and exit 0, fails saying so."""
    try:
        return probe(path)
    except FFmpegError as err:
        try:
            streams = ffprobe_json(path, entries="stream=codec_type").get("streams") or []
        except FFmpegError:
            raise err from None
        if any(s.get("codec_type") == "video" for s in streams):
            raise
        raise FFmpegError(f"ffmpeg wrote no picture for {name} from {src.name}") from err


def _source_audio(
    src: Path,
    info: MediaInfo,
    start: float,
    end: float,
    audio_fade: float,
    peaks: str,
    tracks: tuple[int, ...] | None = None,
    *,
    input_idx: int = 0,
    digits: int = 3,
    video: bool = True,
) -> tuple[list[str], str]:
    """The input arguments and the audio graph of a clip with the source's audio, of ``tracks``
    (None: all it mixes). A 360 render reads the audio after its video inputs: ``input_idx`` is
    the place of the first input given here, ``digits`` the decimals of its seek, ``video`` whether
    the same input's picture is read. The arguments may hold ``-copyts``
    (:func:`~cutpoint.ffmpeg_utils.clip_window`): each video input then needs the filters of that
    window too."""
    dur = end - start
    audio = None if info.audio_duration is None else min(end, info.audio_duration) - start
    # several tracks are summed (e.g. ShadowPlay game + mic), duplicates left out, each on the
    # clock first so a track that starts later keeps its delay (mix_head, #1724)
    if tracks is None:
        tracks = _clip_tracks(src, info, start, end)
    window = clip_window(info, start, dur, tracks, video, digits)
    chain = _audio_chain(dur, audio_fade, audio, peaks)
    head = mix_head(tracks, input_idx, place=window.audio)
    return [*window.seek, "-i", str(src)], f"{head}{chain}[a]"


@dataclass(frozen=True)
class _FileSound:
    """A clip's sound from the recording's sound files (:func:`_file_sound`): the span of each
    track of its mix that has sound in its range (none: it is silent there), and whether a track
    of the mix has packets that did not decode (``undecodable``: no file). For an export
    (``clips`` of :func:`_file_sound`): where in the clip (track, start, end; s from its start)
    a track of its mix did not decode (``damaged``, :func:`cutpoint.sound.trouble`; an end of inf
    for a track of which none decodes) and where (start, end) the clip has no sound for a gap
    (``gaps``, :func:`_troubles`: each one stretch longer than :data:`GAP_WARN_S`)."""

    spans: tuple[sound_files.Span, ...]
    undecodable: bool
    damaged: tuple[tuple[int, float, float], ...] = ()
    gaps: tuple[tuple[float, float], ...] = ()

    def present(self) -> bool:
        """Whether the files of its spans are still there (the cache limit removes them)."""
        return all(s.file.exists() for s in self.spans)


# A sound file's read (``-t``) goes on this much (s) past its span, so that the rounding of the
# time to microseconds never cuts its last sample; ``atrim`` ends it to the sample
FILE_READ_MARGIN_S = 0.1
# A clip without sound for one stretch longer than this (s) where a track of its mix has a gap
# in its packets (and no other one sounds) gets the ``sound_gap`` warning (#1957)
GAP_WARN_S = 0.5


def _file_sound(
    src: Path,
    info: MediaInfo,
    start: float,
    end: float,
    name: str,
    *,
    tracks: Sequence[int] | None = None,
    digits: int = 3,
    clips: bool = False,
) -> _FileSound | None:
    """The sound of a clip ``start``-``end`` of ``src`` from its sound files, with the tracks it
    mixes (:func:`_clip_tracks`); None when its sound is read from the source: the files are off,
    not there or not to be used (:func:`cutpoint.sound.usable`), or a track of more than two
    channels has none the WAV format names (ffmpeg would guess their layout, and the downmix):
    that once per source at INFO (:func:`cutpoint.sound.unused`). ``tracks``: those instead, as
    they are; ``digits``: the decimals the range's ends are rounded to. ``clips``: for a flat
    clip's export or its peak plan, which also take the sound of a recording whose packets did
    not all decode (:func:`cutpoint.sound.for_clips`) and are told where (``damaged``, ``gaps``).

    A given ``tracks`` names each track at most once, each one of the recording's (else
    ValueError); empty, it gives no spans: silence. A track without a sound file gives no span;
    the sound counts as undecodable only when the files flag one of ``tracks`` ``undecodable``.
    """
    if not info.audio_streams:
        return None
    clocked = (sound_files.for_clips if clips else sound_files.usable)(src, info)
    if clocked is None:
        return None
    if tracks is None:
        tracks = _clip_tracks(src, info, start, end)
    else:
        n = len(clocked.files.tracks)
        for k, i in enumerate(tracks):
            if not 0 <= i < n or i in tracks[:k]:
                why = "out of range" if not 0 <= i < n else "given twice"
                raise ValueError(f"{src.name}: audio track index {i} {why} (of {n} tracks)")
    t0 = round(start, digits)
    t1 = t0 + round(end - start, digits)
    spans = []
    for i in tracks:
        track = clocked.files.tracks[i]
        if track.file is not None and track.channels > 2:
            try:
                mask = sound_files.channel_mask(track)
            except OSError:  # removed meanwhile
                sound_files.unused(src, f"the file of audio track {i + 1} is missing")
                return None
            if not mask:
                why = f"the file of audio track {i + 1} names no speakers for its channels"
                sound_files.unused(src, why)
                return None
        got = sound_files.span(clocked, i, t0, t1)
        if got is not None:
            spans.append(got)
    undecodable = any(clocked.files.tracks[i].flag == "undecodable" for i in tracks)
    damaged, gaps = _troubles(clocked, tracks, t0, t1) if clips else ((), ())
    logger.debug(
        "%s: sound of tracks %s from the sound files of %s (%d with sound in range; made with %s)",
        name,
        list(tracks),
        src.name,
        len(spans),
        clocked.files.libav,
    )
    return _FileSound(tuple(spans), undecodable, damaged, gaps)


def _troubles(
    clocked: sound_files.Clocked, tracks: Sequence[int], t0: float, t1: float
) -> tuple[tuple[tuple[int, float, float], ...], tuple[tuple[float, float], ...]]:
    """``damaged`` and ``gaps`` of :class:`_FileSound` for the range ``t0``-``t1`` of ffmpeg's
    clock, from :func:`cutpoint.sound.trouble` of each of ``tracks``.

    ``damaged``: per track, the part of its damaged stretches in the range. ``gaps``: each
    continuous stretch of the range longer than :data:`GAP_WARN_S` in which every track is
    silent and at least one of them has a gap (no packets, sound after it); a track is silent
    where its file has silence written for missing or damaged sound (``silence`` of
    :func:`cutpoint.sound.trouble`, not the sound decoded between errors), before its first
    sample and after its last one, and throughout without a file. Stretches are judged one by
    one, not summed: the jitter of a recorder's timestamps (many gaps of a frame or so, with
    sound between) is no gap of the clip. Neither is a gap in one track under the sound of
    another, nor a stretch where the tracks have only ended or not started yet."""
    a, b = t0 - clocked.shift, t1 - clocked.shift  # on the files' clock
    damaged: list[tuple[int, float, float]] = []
    silent: list[tuple[float, float]] = [(a, b)]  # where every track so far is silent
    gaps: list[tuple[float, float]] = []  # the gaps of any track
    for i in tracks:
        track = clocked.files.tracks[i]
        found = sound_files.trouble(track)
        for lo, hi in found.damaged:
            if lo < b and hi >= a:
                end = hi if math.isinf(hi) else min(hi, b) - a
                damaged.append((i, max(lo, a) - a, end))
        quiet = list(found.silence)
        if track.file is not None:
            quiet += [(-math.inf, track.start), (track.end, math.inf)]
            silent = _overlap(silent, quiet)
        gaps += found.gaps
    holes = [(lo, hi) for lo, hi in _overlap(silent, gaps) if hi - lo > GAP_WARN_S]
    return tuple(damaged), tuple((lo - a, hi - a) for lo, hi in holes)


_MEET_S = 2e-6  # two stretches of the sidecar's times this close meet (it rounds to 1 µs)


def _overlap(
    spans: Sequence[tuple[float, float]], other: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Where ``spans`` (apart, in order) and ``other`` (any) overlap: apart, in order. Those of
    ``other`` that overlap or meet (to :data:`_MEET_S`, the sidecar's rounding) are one."""
    merged: list[list[float]] = []
    for lo, hi in sorted(other):
        if merged and lo <= merged[-1][1] + _MEET_S:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    out = []
    for lo, hi in spans:
        for c, d in merged:
            if max(lo, c) < min(hi, d):
                out.append((max(lo, c), min(hi, d)))
    return out


def _file_audio(
    spans: Sequence[sound_files.Span],
    dur: float,
    audio_fade: float,
    peaks: str,
    input_idx: int = 1,
) -> tuple[list[str], str]:
    """The input arguments and the audio graph of a clip ``dur`` s long whose sound is ``spans``
    (:func:`cutpoint.sound.span`, at least one) of the sound files, read as inputs from
    ``input_idx`` on.

    Each file is read from a sample ``lo`` at most a few before its span whose time is a whole
    number of microseconds, as ffmpeg takes ``-ss`` (6 samples at 48 kHz, 441 at 44.1 kHz), so
    the read starts on that sample, also beside an input with ``-copyts`` (which keeps a WAV's
    times as they are: it starts at 0); ``atrim`` counts the samples it gets from there. A track
    whose sound starts in the clip is delayed by whole samples. Each is padded with silence to
    the clip's end, also one alone, and several are summed (``amix``, no normalisation, as
    :func:`~cutpoint.ffmpeg_utils.clocked_mix`): the audio is as long as the picture, its fade
    out at the clip's end, also where the sound ends before it (it stops there as abruptly as in
    the recording). Then :func:`_audio_chain`, as from the source."""
    inputs, head = _file_mix(spans, dur, input_idx)
    return inputs, f"{head},{_audio_chain(dur, audio_fade, dur, peaks)}[a]"


def _file_mix(
    spans: Sequence[sound_files.Span], dur: float, input_idx: int
) -> tuple[list[str], str]:
    """The input arguments and the filters of :func:`_file_audio` before :func:`_audio_chain`:
    the tracks read, placed, padded to the clip's end and summed (no trailing comma)."""
    inputs: list[str] = []
    heads: list[str] = []
    for n, s in enumerate(spans):
        grid = s.rate // math.gcd(s.rate, 10**6)
        lo = s.first // grid * grid
        at = lo * 10**6 // s.rate  # µs, exact
        length = (s.end - lo) / s.rate + FILE_READ_MARGIN_S
        inputs += ["-ss", f"{at // 10**6}.{at % 10**6:06d}", "-t", f"{length:.6f}"]
        inputs += ["-i", str(s.file)]
        head = f"[{input_idx + n}:a]atrim=start_sample={s.first - lo}:end_sample={s.end - lo},"
        head += "asetpts=N/SR/TB"
        if s.lead:
            head += f",adelay={s.lead}S:all=1,asetpts=N/SR/TB"
        if s.length < round(dur * s.rate):
            head += f",apad=whole_len={round(dur * s.rate)}"
        heads.append(head)
    if len(spans) == 1:
        return inputs, heads[0]
    pads = "".join(f"{h}[fs{n}];" for n, h in enumerate(heads))
    ins = "".join(f"[fs{n}]" for n in range(len(spans)))
    amix = f"amix=inputs={len(spans)}:normalize=0:duration=longest,asetpts=N/SR/TB"
    return inputs, f"{pads}{ins}{amix}"


def file_momentary(
    src: Path,
    info: MediaInfo,
    start: float,
    end: float,
    name: str,
    chain: str = "",
    *,
    watch: Watch | None = None,
    digits: int = 3,
    clips: bool = True,
) -> list[float] | None:
    """The momentary loudness of the clip ``name``, ``start``-``end`` of ``src``, for the peak
    plan, when its export takes its sound from the sound files (:func:`_file_sound`, the same
    decision): of the same samples, placed, padded and summed as :func:`_file_audio` has them,
    cut to the clip's length as the export's ``-t``, then ``chain``
    (:func:`~cutpoint.ffmpeg_utils.clip_momentary`'s), without reading the recording; ``[]``
    without running ffmpeg where the files have no sound in its range (the export is silent: a
    silent clip's blocks count for nothing in :func:`plan_peaks`). ``digits`` and ``clips`` as
    the export gives :func:`_file_sound` (a flat clip's: 3 and True; a 360 render's:
    :data:`cutpoint.pano.render.SOUND_DIGITS` and False).

    None when its sound is measured from the recording
    (:func:`~cutpoint.ffmpeg_utils.clip_momentary`): the export reads it from there, or a file
    was removed (by the cache limit) before ffmpeg read it, which the export then finds too and
    says (:func:`cutpoint.sound.usable`'s INFO line, once per source): nothing is said here, so
    the removal is told once, as without the peak plan. ``watch`` as in
    :func:`~cutpoint.ffmpeg_utils.clip_momentary`."""
    files = _file_sound(src, info, start, end, name, digits=digits, clips=clips)
    if files is None:
        return None
    if not files.spans:
        return []
    if not files.present():
        return None
    dur = end - start
    inputs, head = _file_mix(files.spans, dur, 0)
    # as long as the export's sound (its -t): a resampler between tracks of two rates adds some
    cut = f"atrim=duration={dur:.3f},"
    try:
        return ffmpeg_utils.graph_momentary(inputs, f"{head},{cut}{chain}", watch=watch)
    except FFmpegStalled:
        raise
    except FFmpegError:
        if files.present():
            raise
    return None


def _clip_tracks(src: Path, info: MediaInfo, start: float, end: float) -> tuple[int, ...]:
    """The audio tracks a clip mixes (:func:`~cutpoint.audio_tracks.export_tracks`)."""
    length = info.audio_duration or info.duration
    return export_tracks(src, info.audio_streams, length, (start, end - start))


def _heard(
    src: Path,
    info: MediaInfo,
    start: float,
    end: float,
    audio_fade: float,
    peaks: str,
    *,
    digits: int = 3,
    video: bool = True,
) -> bool:
    """Whether a clip may have sound in its range. Each track is read on its own, as ffmpeg fails
    on all of them when it cannot read one. Not looked for (True) where :func:`_unsure`.
    ``digits`` as in :func:`_source_audio`, ``video`` as in :func:`has_sound`."""
    if _unsure(src, info, start, end, video):
        return True
    tracks = _clip_tracks(src, info, start, end)
    return any(
        has_sound(
            *_source_audio(
                src, info, start, end, audio_fade, peaks, (i,), digits=digits, video=video
            ),
            video=video,
        )
        for i in tracks
    )


def _unsure(src: Path, info: MediaInfo, start: float, end: float, video: bool = True) -> bool:
    """Whether it cannot be told if a clip has sound in its range: in an MPEG-TS/PS with several
    tracks, unless a plain seek would put the read off (:func:`~cutpoint.ffmpeg_utils.ts_placed`),
    as ffmpeg placed a track read alone elsewhere where it was not read by the file's own
    timestamps (#1966). A read with the picture is by those timestamps since #2091; the verdict
    stays as it was, as whether that lets more clips be told has not been measured. ``video`` as
    in :func:`has_sound`."""
    if info.audio_streams < 2 or not ts_clock(info):
        return False
    return not ts_placed(info, _clip_tracks(src, info, start, end), video)


def _quiet_unconfirmed(src: Path, info: MediaInfo, start: float, end: float) -> bool:
    """Whether a clip that came out without sound is to be taken as one without sound in its
    range although that cannot be confirmed (:func:`_unsure`, #2070): when no packet of its
    tracks reaches into it (:func:`_packets_reach`). Such a packet, or a failed check, keeps it a
    failure, as sound may be there."""
    if not _unsure(src, info, start, end):
        return False
    tracks = _clip_tracks(src, info, start, end)
    try:
        return not _packets_reach(info, start, end, tracks)
    except (FFmpegError, OSError, IndexError, ValueError) as err:
        logger.debug("%s: audio packets not checked: %s", src.name, err)
        return False


# How far (s) before a clip the packet read of _packets_reach starts, and how far a packet may
# reach when ffprobe tells less: an MPEG-TS/PS PES read without the parser holds several frames
# but has the duration of one
QUIET_LEAD_S = 1.0
# How far (s) past a clip it goes on: it stops at the first packet of any stream past that, and
# the audio is muxed behind the picture (0.6 s in ffmpeg's MPEG-PS, 2.8 s with -muxdelay 3)
QUIET_SLACK_S = 10.0


def _packets_reach(info: MediaInfo, start: float, end: float, tracks: Sequence[int]) -> bool:
    """Whether a packet of the audio ``tracks`` has samples that may reach into a clip. Unlike
    :func:`_has_packets`, also at the clip's ends, as here a packet is the evidence that the clip
    may have sound (:func:`_quiet_unconfirmed`). A frame of the read with the parser reaches for
    its duration, :data:`QUIET_LEAD_S` without one or without a time of its own. A PES of the read
    without it (which may find what the parser drops) reaches up to the next one of its track
    within :data:`QUIET_LEAD_S` (that much when it is the last one or tells no duration), but no
    further than the end of the parser's frames that start in that span when there are any: so the last sound before a
    gap or a track's end counts as far as its samples go (#2070)."""
    frames = _audio_packets(info, start, end, tracks, ())
    pes = _audio_packets(info, start, end, tracks, ("-fflags", "+noparse"))
    first, last = info.fstart + start, info.fstart + end
    for index, found in frames.items():
        spans = [(at, at + (QUIET_LEAD_S if dur is None else dur)) for at, dur in found]
        for (at, dur), after in itertools.zip_longest(pes[index], pes[index][1:]):
            reach = QUIET_LEAD_S if dur is None or after is None else dur
            if after is not None:
                reach = max(reach, min(after[0] - at, QUIET_LEAD_S))
            inside = [e for a, e in spans if at <= a < at + reach]
            spans.append((at, max(inside) if inside else at + reach))
        if any(at <= last and until > first for at, until in spans):
            return True
    return False


def _audio_packets(
    info: MediaInfo, start: float, end: float, tracks: Sequence[int], options: Sequence[str]
) -> dict[int, list[tuple[float, float | None]]]:
    """The (time, duration) of each packet ffprobe, with ``options``, finds of the audio
    ``tracks`` around a clip, by stream, from :data:`QUIET_LEAD_S` before it to
    :data:`QUIET_SLACK_S` past it. Every stream is read, as ffprobe seeks by the first one read
    (with the audio alone, it may land after the clip where a track ended). A packet without a
    time has that of the one before it in its stream and no duration; without one, IndexError."""
    first, last = info.fstart + start, info.fstart + end
    data = ffprobe_json(
        info.path,
        entries="stream=index,codec_type:packet=stream_index,pts_time,duration_time,flags",
        # the file's times may start below 0 (a 33-bit wrap)
        options=(
            "-read_intervals",
            f"{first - QUIET_LEAD_S:.3f}%{last + QUIET_SLACK_S:.3f}",
            *options,
        ),
    )
    audio = [s["index"] for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    used = {audio[i] for i in tracks if i < len(audio)}
    spans: dict[int, list[tuple[float, float | None]]] = {i: [] for i in used}
    for p in data.get("packets", []):
        index = p.get("stream_index")
        if index not in used or "D" in p.get("flags", ""):
            continue
        pts, dur = p.get("pts_time", "N/A"), p.get("duration_time", "N/A")
        if pts == "N/A":
            spans[index].append((spans[index][-1][0], None))  # IndexError: no time yet
        else:
            spans[index].append((float(pts), None if dur == "N/A" else float(dur)))
    return spans


def _audio_chain(dur: float, audio_fade: float, audio: float | None, peaks: str) -> str:
    """The filters of a clip's audio after the mix (``audio`` as in :func:`audio_fade_filter`)."""
    chain = A_FMT + peaks + audio_fade_filter(dur, audio_fade, audio)
    return f"{chain},{limiter_chain(CLIP_LIMIT_DB, has_soxr())}" if peaks else chain


def edge_keyframes(enc: VideoEncoder, dur: float) -> list[str]:
    """``-force_key_frames`` at :data:`EDGE_KEYFRAMES_S` from the start and the end of a
    ``dur`` s clip (times inside it only).

    They must be IDR frames, as only those are keyframes in the MP4: NVENC needs
    ``-forced-idr 1``; libx264 (closed GOP) and VAAPI make every forced keyframe IDR. AMF
    makes them plain I frames (only the size cost), so it gets none: its clips keep only the
    encoder's own keyframes, which ``assemble`` reads instead (larger re-encoded windows, same
    result).
    """
    if enc.kind == "amf":
        return []
    times = sorted({t for d in EDGE_KEYFRAMES_S for t in (d, dur - d) if 0 < t < dur})
    if not times:
        return []
    idr = ["-forced-idr", "1"] if enc.kind == "nvenc" else []
    return ["-force_key_frames", ",".join(f"{t:.3f}" for t in times), *idr]


def _encode(
    enc: VideoEncoder,
    src: Path,
    info: MediaInfo,
    start: float,
    end: float,
    out: Path,
    fmt: OutputFormat,
    vertical: bool,
    crop: Crop | None,
    audio_fade: float,
    peaks: str = "",
    grade: Grade | None = None,
    silent: bool = False,
    *,
    name: str = "",
    sound: ClipSound | None = None,
    files: _FileSound | None = None,
) -> str:
    """One ffmpeg run of :func:`_export` with ``enc``; ``silent``: with silence as audio.
    ``name`` (default: ``out``'s) names the clip and ``sound`` holds its stall retry
    (:func:`_run_watched`). ``files``: the sound comes from the sound files
    (:func:`_file_audio`), the picture is read as for silence."""
    dur = end - start
    if files is not None and files.spans and not silent:
        window = clip_window(info, start, dur, ())
        audio, af = _file_audio(files.spans, dur, audio_fade, peaks)
        inputs, place = [*window.seek, "-i", str(src), *audio], window.video
    elif silent or info.audio_streams == 0:
        # the picture of the run with the source's audio: in an MPEG-TS/PS that is read by the
        # file's own timestamps whatever streams are read (clip_window)
        window = clip_window(info, start, dur, ())
        inputs, silence, place = [*window.seek, "-i", str(src)], "[1:a]", window.video
        if "-copyts" in window.seek:  # it holds for a lavfi input too: silence from the graph
            silence = f"{SILENCE}:d={dur:.3f},"
        else:
            inputs += ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", SILENCE]
        af = f"{silence}{_audio_chain(dur, audio_fade, None, peaks)}[a]"
    else:
        tracks = _clip_tracks(src, info, start, end)
        inputs, af = _source_audio(src, info, start, end, audio_fade, peaks, tracks)
        place = clip_window(info, start, dur, tracks).video
    color = bt709_filter(info)
    chain = ",".join(f for f in (color, grade.filter() if grade else "") if f)
    vf = f"[0:V:0]{place}{enc.chain(fmt.video_filter(vertical, crop, chain))}[v]"
    # ffmpeg 9.0.2 may never end when the picture and the sound share a graph (#1968, #2057)
    graphs = ["-filter_complex", vf, "-filter_complex", af]
    args = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        *inputs,
        *graphs,
        "-map",
        "[v]",
        "-map",
        "[a]",
        *enc.args(),
        *edge_keyframes(enc, dur),
        "-color_range",
        "tv",
        *(BT709_TAGS if color else []),
        "-fps_mode",
        "cfr",
        *AUDIO_OUT,
        "-t",
        f"{dur:.3f}",
        "-video_track_timescale",
        str(track_timescale(fmt.fps)),
        *(["-metadata", f"comment={PEAK_TAG}"] if peaks else []),
        "-movflags",
        "+faststart",
        str(out),
    ]
    return _run_watched(args, enc, src, dur, name or out.name, sound or ClipSound())


def _run_watched(
    args: list[str], enc: VideoEncoder, src: Path, dur: float, name: str, sound: ClipSound
) -> str:
    """``run(args)`` of the clip ``name`` (``dur`` s of ``src``) under the stall watchdog
    (#2088): ffmpeg is stopped after :func:`~cutpoint.ffmpeg_utils.stall_window` without CPU
    or disk activity, or after :data:`CAP_FACTOR` times ``dur`` (at least :data:`CAP_MIN_S`).
    The clip is exported once more after that, once in all its exports (``sound.stalled``):
    an auto-chosen GPU encode by :func:`encode_with_fallback` on the CPU, any other at once
    with the same command. One WARNING (``export_stalled``) says so.

    Raises:
        FFmpegStalled: If it stalled again (``final``, the text says what to do), or for the
            GPU retry (not ``final``).
    """
    watch = ffmpeg_utils.measure_watch(name, dur)
    try:
        return run(args, watch=watch)
    except FFmpegStalled as err:
        if err.final:
            raise
        if sound.stalled:
            raise _stalled_again(err, name, src) from err
        sound.stalled = True
        on_cpu = enc.kind != "cpu" and get_config().video_encoder == "auto"
        what = _stall_what(err, dur)
        again = "again on the CPU (libx264)" if on_cpu else "again"
        message = (
            f"{name}: ffmpeg {what} while exporting from {src.name}; it was stopped and the clip "
            f"is exported {again} (retried once)"
        )
        jsonout.log_warn("export_stalled", message, [src], logger=logger)
        if on_cpu:
            raise  # encode_with_fallback redoes it with libx264: that is the retry
    try:
        return run(args, watch=watch)
    except FFmpegStalled as err:
        if err.final:
            raise
        raise _stalled_again(err, name, src) from err


def measure_watched(
    measure: Callable[[Watch | None], list[float]], src: Path, dur: float, name: str
) -> list[float]:
    """``measure(watch)`` (a :func:`~cutpoint.ffmpeg_utils.clip_momentary` of ``dur`` s of
    ``src`` for the peak plan, clip ``name``) under the stall watchdog (#2088), run once more
    after a stall with one WARNING (``measure_stalled``). A measurement that fails stops the
    run (as :func:`plan_set` has it), so does one that stalls again.

    Raises:
        FFmpegStalled: If it stalled again (``final``, the text says what to do).
    """
    watch = ffmpeg_utils.measure_watch(name, dur)
    try:
        return measure(watch)
    except FFmpegStalled as err:
        if err.final:
            raise
        message = (
            f"{name}: ffmpeg {_stall_what(err, dur)} while measuring the loudness of "
            f"{src.name}; it was stopped and the measurement is run again (retried once)"
        )
        jsonout.log_warn("measure_stalled", message, [src], logger=logger)
    try:
        return measure(watch)
    except FFmpegStalled as err:
        if err.final:
            raise
        raise _stalled_again(err, name, src, measuring=True) from err


def _stall_what(err: FFmpegStalled, dur: float) -> str:
    """What ffmpeg did that got it stopped (:func:`_run_watched`)."""
    if err.kind == "stall":
        return f"showed no CPU or disk activity for {err.seconds:g} s"
    if err.seconds > CAP_MIN_S:
        return f"ran {err.seconds:,.0f} s, {CAP_FACTOR} times the clip's length,"
    return f"ran {err.seconds:,.0f} s, the time limit for a clip of {dur:g} s,"


def _stalled_again(
    err: FFmpegStalled, name: str, src: Path, measuring: bool = False
) -> FFmpegStalled:
    """The error of a clip whose ffmpeg stalled on its retry too (:func:`_run_watched`;
    ``measuring``: :func:`measure_watched`)."""
    if err.kind == "stall":
        what = f"{err.seconds:g} s without CPU or disk activity"
        longer = "To wait longer, set CUTPOINT_STALL_TIMEOUT=600; 0 turns this check off."
    else:
        what = f"over its time limit of {err.seconds:,.0f} s"
        longer = "CUTPOINT_STALL_TIMEOUT=0 turns this check off."
    task = "measuring the loudness of" if measuring else "on"
    kept = "" if measuring else ": clips already finished are kept"
    return FFmpegStalled(
        f"ffmpeg stopped making progress {task} {name} twice ({what}; source {src}). If the "
        "recording is on a network share or a disk that sleeps, copy it to a local disk and run "
        f"the command again{kept}. {longer}",
        kind=err.kind,
        seconds=err.seconds,
        final=True,
        code=jsonout.MEASURE_STALLED if measuring else jsonout.EXPORT_STALLED,
    )


def export_clip_checked(
    src: Path,
    info: MediaInfo,
    start: float,
    end: float,
    out: Path,
    fmt: OutputFormat,
    vertical: bool,
    crop: Crop | None = None,
    audio_fade: float = 0.0,
    peaks: str = "",
    grade: Grade | None = None,
    *,
    sound: ClipSound | None = None,
) -> dict[str, Any] | None:
    """Frame-accurate re-encode of [start, end] into ``out`` (:func:`_export`: ``audio_fade``,
    ``peaks`` and ``grade`` as there), guarded against silent truncation by read errors.

    If the clip comes out short, the read is retried once (marginal sectors
    sometimes read on a second try). A clip of full length is kept even when
    ffmpeg printed read-error lines (it is complete; the messages are recorded).
    If it is still short, the clip is re-encoded to end just before the failure so it
    ends cleanly instead of with mismatched audio/video. A clip with a silent track made for it
    or its sound from the sound files (which go on where the recording's read stopped) is judged
    by its video (:func:`video_complete`); the trimmed one reads the files only to its new end.
    For a silent clip :func:`warn_if_unread` tells when its
    sound could not be read; with sound from the sound files, the files tell it (a track of its
    mix whose packets did not decode), and nothing is read again. Every attempt writes to
    the temporary name; ``out`` only appears with the final result. ``sound`` (a new
    :class:`ClipSound`) is told how the export ended: ``unconfirmed`` stays set only for a clip
    that got the ``sound_unconfirmed`` warning (manifest ``"sound": "unconfirmed"``, #2079) and
    ``unread`` is set for one that got ``sound_unreadable`` (``"sound": "unreadable"``, #2079).
    A clip with sound from the files is warned of where a track of its mix did not decode
    (``sound_damaged``, ``"sound": "damaged"``) or has a gap (``sound_gap``; #1957), as the
    files of its last export (the trimmed one's range) say.

    Returns:
        None if the clip is complete and ffmpeg printed no read error, else a record for
        manifest.json with ``failure_time``, ``messages``, ``retried`` and the ``end`` used.
        ``failure_time`` is None when the clip is complete (``end`` is the requested end);
        otherwise the clip was trimmed to ``end``.
    """
    sound = ClipSound() if sound is None else sound
    with folders.atomic_output(out) as part:
        rec = _export_checked(
            src, info, start, end, part, fmt, vertical, crop, audio_fade, out, peaks, grade, sound
        )
    if sound.silent and info.audio_streams and sound.from_files:
        if sound.unread:  # the sound files have none in its range, and a track did not decode
            _warn_unread(out.name, src)
    elif sound.from_files:  # of the files' troubles in its range (of the trimmed one: its own)
        if sound.damaged:
            warn_damaged(out.name, src, sound.damaged)
        if sound.gaps:
            warn_gaps(out.name, src, sound.gaps)
    elif sound.silent and info.audio_streams:
        end = rec["end"] if rec else end
        tracks = _clip_tracks(src, info, start, end)
        if warn_if_unread(out.name, src, info, start, end, tracks):
            # its packets are there: unreadable, not unconfirmed
            sound.unread, sound.unconfirmed = True, False
        elif sound.unconfirmed:
            warn_unconfirmed(out.name, src)
    return rec


def _export_checked(
    src: Path,
    info: MediaInfo,
    start: float,
    end: float,
    part: Path,
    fmt: OutputFormat,
    vertical: bool,
    crop: Crop | None,
    audio_fade: float,
    out: Path,
    peaks: str = "",
    grade: Grade | None = None,
    sound: ClipSound | None = None,
) -> dict[str, Any] | None:
    """:func:`export_clip_checked` writing to ``part``; ``out`` names the clip in logs and
    ``sound`` is told whether it got silence."""
    expected = end - start
    sound = sound or ClipSound()
    messages: list[str] = []
    for attempt in (1, 2):
        text = _export(
            src, info, start, end, part, fmt, vertical, crop, audio_fade, out.name, peaks, grade,
            sound=sound,
        )  # fmt: skip
        made = _probe_clip(part, out.name, src)
        if sound.from_files and not sound.silent and not made.audio_streams:
            # the sound files always deliver: not a clip without sound (#2057 is of the source)
            raise FFmpegError(f"ffmpeg wrote {out.name} without sound: {_NO_SOUND_WRITTEN}")
        found = [m.strip() for m in READ_ERROR_RE.findall(text)]
        if sound.silent or sound.from_files:  # its sound runs on where the picture stops
            got = made.vstart + made.vduration
            long_enough = video_complete([info], start, end, got)
        else:
            got = made.duration
            long_enough = got >= expected - CLIP_SHORT_S
        if not found and long_enough:
            if attempt == 1:
                return None
            logger.warning("  %s: re-read succeeded on retry", out.name)
            return {"failure_time": None, "messages": messages, "retried": True, "end": end}
        if long_enough:  # complete, but ffmpeg reported read errors inside it: keep it
            messages = list(dict.fromkeys(messages + found))[:5]
            message = (
                f"{out.name} from {src.name} is complete but ffmpeg reported read errors inside "
                f"it: {'; '.join(messages)}"
            )
            jsonout.log_warn("read_errors_in_clip", message, [src], logger=logger)
            return {"failure_time": None, "messages": messages, "retried": attempt == 2, "end": end}
        messages = list(dict.fromkeys(messages + found))[:5]
        fail_t = start + got
        logger.warning("!" * 78)
        logger.warning(
            "READ ERROR exporting %s from %s at ~%.1f s (got %.2f of %.2f s)%s",
            out.name,
            src.name,
            fail_t,
            got,
            expected,
            "; retrying once" if attempt == 1 else "",
        )
        logger.warning("  ffmpeg: %s", "; ".join(messages) or "output shorter than requested")
        logger.warning("!" * 78)
    safe_end = max(start + 0.1, fail_t - SAFE_END_MARGIN_S)
    _export(
        src, info, start, safe_end, part, fmt, vertical, crop, audio_fade, out.name, peaks, grade,
        sound=sound,
    )  # fmt: skip
    message = (
        f"{out.name} from {src.name} trimmed to end at {safe_end:.2f} (before the unreadable "
        f"spot at ~{fail_t:.1f} s)"
    )
    logger.warning("  %s", message)
    jsonout.warn("read_error_trimmed", message, [src])
    return {
        "failure_time": round(fail_t, 3),
        "messages": messages,
        "retried": True,
        "end": round(safe_end, 3),
    }
