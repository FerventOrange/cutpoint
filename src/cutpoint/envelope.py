"""Audio envelope of a source for the UI's trim rail: the peak level per short bucket of time.

ffmpeg decodes the audio to mono 16-bit PCM at ``RATE`` Hz and writes it to a pipe;
:func:`read_peaks` folds it into one peak (0-1) per ``BASE_S`` seconds as it arrives, so a long
source costs a few bytes per bucket, never its decoded audio. :func:`shrink` then merges
neighbouring buckets (keeping the peak) until at most ``MAX_POINTS`` remain.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import IO

import numpy as np

from cutpoint.ffmpeg_utils import (
    AUDIO_CLOCK,
    PCM_MIX_CLOCK,
    MediaInfo,
    clocked_mix,
    ts_clock,
    video_clock_args,
)

RATE = 8000  # Hz: plenty for a level meter
BASE_S = 0.05  # seconds per bucket as decoded
MAX_POINTS = 6000  # buckets sent: 5 min at BASE_S, longer sources get coarser buckets
PER_BUCKET = round(RATE * BASE_S)  # samples
READ_BUCKETS = 4096  # buckets per read: about 3.2 MB of PCM at a time


def start_lost(info: MediaInfo, tracks: Sequence[int]) -> float:
    """How early (s) ffmpeg puts everything it reads of the whole of ``info``, when that is the
    video and the audio ``tracks``: it starts the clock of an MPEG-TS/PS at the earliest stream
    in use, so without a left-out track that starts first, the time until the next one is lost."""
    if not ts_clock(info):
        return 0.0
    first = min(info.vstart, *(info.astarts[i] for i in tracks))
    return first if first >= 5e-6 else 0.0  # as clip_window


def shift_args(later: float) -> list[str]:
    """ffmpeg arguments before an ``-i`` that put all of that input ``later`` (s)."""
    return ["-itsoffset", f"{later:.6f}"]


def ffmpeg_args(
    src: str, tracks: Sequence[int] = (), *, video: bool = False, before: Sequence[str] = ()
) -> list[str]:
    """ffmpeg arguments (first item the tool name) that write ``src``'s audio as raw mono
    16-bit little-endian PCM at ``RATE`` Hz to stdout. ``tracks``: the audio tracks to
    mix of a source with several (a game track and a separate mic), each on the clock first, so
    a track that starts later keeps its delay (#1724); empty for a source with one audio track.
    ``video``: also read the video and discard it, so an MPEG-TS/PS keeps the delay of audio
    that starts after the video (:func:`~cutpoint.ffmpeg_utils.ts_clock`, #1064). ``before``:
    arguments before the ``-i`` (:func:`shift_args`)."""
    # on the container's clock, so a gap in the timestamps is silence, not cut out (#1056)
    pick = (
        ["-filter_complex", f"{clocked_mix(tracks, clock=PCM_MIX_CLOCK)}[a]", "-map", "[a]"]
        if len(tracks) > 1
        else [*(("-map", f"0:a:{tracks[0]}") if tracks else ()), "-af", AUDIO_CLOCK]
    )
    return [
        "ffmpeg", "-v", "error", "-nostdin", *before, "-i", src, "-vn", *pick,
        *("-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1"),
        *(video_clock_args() if video else ()),
    ]  # fmt: skip


def read_peaks(stream: IO[bytes]) -> np.ndarray:
    """The peak level (0-1, float32) of each ``BASE_S`` bucket of the PCM read from ``stream``.
    The last bucket may be shorter than the others."""
    out: list[np.ndarray] = []
    rest = b""
    size = PER_BUCKET * 2 * READ_BUCKETS
    while chunk := stream.read(size):
        rest += chunk
        whole = len(rest) // 2 // PER_BUCKET * PER_BUCKET * 2
        if whole:
            out.append(_fold(np.frombuffer(rest[:whole], dtype="<i2")))
            rest = rest[whole:]
    tail = rest[: len(rest) // 2 * 2]
    if tail:
        out.append(_fold(np.frombuffer(tail, dtype="<i2")))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def _fold(pcm: np.ndarray) -> np.ndarray:
    """One peak per ``PER_BUCKET`` samples of ``pcm`` (a shorter last bucket included)."""
    mag = np.abs(pcm.astype(np.int32)) / 32768.0
    pad = -len(mag) % PER_BUCKET
    if pad:
        mag = np.concatenate([mag, np.zeros(pad)])
    return mag.reshape(-1, PER_BUCKET).max(axis=1).astype(np.float32)


def shrink(peaks: np.ndarray) -> tuple[float, list[float]]:
    """``(seconds per value, values)``: ``peaks`` with neighbours merged by their maximum until
    at most ``MAX_POINTS`` remain, values rounded to 3 decimals."""
    factor = max(1, -(-len(peaks) // MAX_POINTS))
    pad = -len(peaks) % factor
    if factor > 1:
        peaks = np.concatenate([peaks, np.zeros(pad, dtype=np.float32)]).reshape(-1, factor).max(1)
    return round(BASE_S * factor, 4), [round(float(x), 3) for x in peaks]
