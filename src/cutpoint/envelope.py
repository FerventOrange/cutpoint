"""Audio envelope of a source for the UI's trim rail: the peak level per short bucket of time.

ffmpeg decodes the audio to mono 16-bit PCM at ``RATE`` Hz and writes it to a pipe;
:func:`read_peaks` folds it into one peak (0-1) per ``BASE_S`` seconds as it arrives, so a long
source costs a few bytes per bucket, never its decoded audio. :func:`shrink` then merges
neighbouring buckets (keeping the peak) until at most ``MAX_POINTS`` remain.

A recording whose sound files can be used (:func:`usable_files`) has its PCM made from them
instead, every track mixed as :func:`cutpoint.sound.write_mix` mixes them, by a child process
(``python -m cutpoint.envelope <recording> <tracks>``, :func:`files_args`) that writes the same
PCM to its stdout, so it is run, timed and stopped as ffmpeg is. One that finds the files gone or
not to be used writes nothing and exits with :data:`FILES_GONE`.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import IO

import numpy as np

from cutpoint import cache, sound
from cutpoint.audio_tracks import TRACKS_CACHE, TRACKS_CACHE_VERSION
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import (
    AUDIO_CLOCK,
    PCM_MIX_CLOCK,
    clocked_mix,
    probe,
    timeline_read,
    video_clock_args,
)

logger = logging.getLogger(__name__)

RATE = 8000  # Hz: plenty for a level meter
BASE_S = 0.05  # seconds per bucket as decoded
MAX_POINTS = 6000  # buckets sent: 5 min at BASE_S, longer sources get coarser buckets
PER_BUCKET = round(RATE * BASE_S)  # samples
READ_BUCKETS = 4096  # buckets per read: about 3.2 MB of PCM at a time
FILES_GONE = 3  # exit code of the child of :func:`files_args`: the files cannot be used


def ffmpeg_args(
    src: str, tracks: int = 1, *, video: bool = False, picks: Sequence[int] | None = None
) -> list[str]:
    """ffmpeg arguments (first item the tool name) that write ``src``'s audio as raw mono
    16-bit little-endian PCM at ``RATE`` Hz to stdout. ``tracks``: the source's audio streams;
    2 or more are mixed as the analysis audio mixes them (a game track and a separate mic),
    each on the clock first, so a track that starts later keeps its delay (#1724).
    ``video``: also read the video and discard it, so an MPEG-TS/PS keeps the delay of audio
    that starts after the video (:func:`~cutpoint.ffmpeg_utils.ts_clock`, #1064).
    ``picks``: the tracks mixed (:func:`recorded_tracks`), every one of ``tracks`` by default."""
    chosen = tuple(range(tracks)) if picks is None else tuple(picks)
    # on the container's clock, so a gap in the timestamps is silence, not cut out (#1056)
    if len(chosen) > 1:
        mix = clocked_mix(chosen, clock=PCM_MIX_CLOCK)
        pick = ["-filter_complex", f"{mix}[a]", "-map", "[a]"]
    elif tracks > 1 and chosen:  # one track of several: the others copy it
        pick = ["-map", f"0:a:{chosen[0]}", "-af", AUDIO_CLOCK]
    else:
        pick = ["-af", AUDIO_CLOCK]
    return [
        "ffmpeg", "-v", "error", "-nostdin", "-i", src, "-vn", *pick,
        *("-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1"),
        *(video_clock_args() if video else ()),
    ]  # fmt: skip


def files_args(src: str, tracks: int) -> list[str]:
    """The command (first item the interpreter, this one) of the child that writes the PCM of
    :func:`ffmpeg_args` from the sound files of ``src``, its ``tracks`` audio streams mixed."""
    return [sys.executable, "-m", "cutpoint.envelope", src, str(tracks)]


def usable_files(src: Path, tracks: int) -> sound.Clocked | None:
    """The sound files of the recording ``src`` for its envelope, read as the UI's ffmpeg reads
    it (its timeline copy when it has one); None when its sound is read with ffmpeg: the files
    are off, not made or not to be used (:func:`cutpoint.sound.for_clips`), they were made from
    another file than that one (its timeline copy or the recording itself), whose clock may
    differ, or the recording now has another number of audio tracks than ``tracks`` (re-muxed
    since; both DEBUG)."""
    try:
        info = probe(src)
    except (FFmpegError, OSError):
        return None
    clocked = sound.for_clips(src, info)  # what the preview plays (the analysis' rule is usable)
    if clocked is None:
        return None
    if bool(clocked.files.read.get("timeline")) != timeline_read(info):
        made = "its timeline copy" if clocked.files.read.get("timeline") else "the recording"
        logger.debug("%s: waveform read with ffmpeg: its sound files are of %s", src.name, made)
        return None
    if info.audio_streams != tracks:
        logger.debug(
            "%s: waveform read from the recording: it has %d audio tracks, not %d",
            src.name,
            info.audio_streams,
            tracks,
        )
        return None
    return clocked


def recorded_tracks(src: Path, streams: int) -> tuple[int, ...]:
    """The audio tracks of ``src`` (of ``streams``) its preview and waveform mix: those its
    analysis recorded (:func:`cutpoint.audio_tracks.analysis_tracks`), so a track known to copy
    another is left out. Every track when it was not analysed, has one track, or the record is
    missing, unreadable or of another comparison; read from the cache only, nothing decoded."""
    every = tuple(range(streams))
    if streams < 2:
        return every
    try:
        cached = cache.load_json(cache.source_folder(src) / TRACKS_CACHE)
    except OSError:  # the recording cannot be read
        return every
    if not isinstance(cached, dict):
        return every
    found = cached.get("analysis")
    if not (
        cached.get("version") == TRACKS_CACHE_VERSION
        and cached.get("streams") == streams
        and isinstance(found, list)
        and found
        and all(type(i) is int and 0 <= i < streams for i in found)
    ):
        return every
    return tuple(sorted(set(found)))


def write_files_pcm(src: Path, tracks: int, out: IO[bytes]) -> bool:
    """Write to ``out`` what :func:`ffmpeg_args` writes for ``src``, from its sound files:
    every track mixed as :func:`cutpoint.sound.write_mix` mixes them, at ``RATE``. False when
    the files cannot be used (:func:`usable_files`: nothing written) or a file was removed
    while it was read (the cache limit: what was written is not to be used)."""
    clocked = usable_files(src, tracks)
    if clocked is None:
        return False
    blocks = sound.mix_blocks(clocked, recorded_tracks(src, tracks), RATE)
    try:
        for block in blocks:
            out.write(block.tobytes())
    except (FileNotFoundError, PermissionError):  # removed, or being removed (Windows)
        return False
    finally:
        blocks.close()
    out.flush()
    return True


def main(argv: list[str] | None = None) -> int:
    """``python -m cutpoint.envelope <recording> <tracks>``: :func:`write_files_pcm` to
    stdout; exit code 0, or :data:`FILES_GONE`."""
    src, tracks = sys.argv[1:] if argv is None else argv
    return 0 if write_files_pcm(Path(src), int(tracks), sys.stdout.buffer) else FILES_GONE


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


if __name__ == "__main__":
    sys.exit(main())
