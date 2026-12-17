"""A temporary copy of the audio tracks of an MPEG-TS/PS, for a mix (#1939).

``amix`` keeps the sound of every other track in memory while it waits for one that has ended or
starts late, up to the end of the file. The tracks of an MP4 or MKV are read from an input each
instead (:func:`~cutpoint.ffmpeg_utils.mix_apart`), but an MPEG-TS/PS needs all its streams in one
input to keep its clock. So its tracks are first put, on that clock, into a NUT file, whose
tracks can be read from an input each: a short part decoded, a long one as it is. The samples
stay the same, except after a place where the times of the recording jump back: no file can hold
that, and the sound after it comes up to 2 samples off.

Only the part that is read is copied, only when a track ends or starts far from the others, into
the source's cache folder. The file is removed when its last reader is done, or at the end of
:func:`keep_copies`; what a killed run left is removed by the next one. Without a copy (too little
space, a track ffmpeg cannot copy) the tracks are mixed as before, with the memory that takes.
"""

from __future__ import annotations

import logging
import shutil
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import NamedTuple

from cutpoint import cache, state
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import (
    APART_MIN_S,
    COPY_SHIFT_S,
    READ_ERROR_RE,
    MediaInfo,
    TrackCopy,
    ffprobe_json,
    mix_apart,
    run,
    sweep_tmp,
    track_starts,
    ts_clock,
    unique_tmp,
)

logger = logging.getLogger(__name__)

COPY_FILE = "mix-tracks.nut"  # in the source's cache folder, with the name of unique_tmp
# A track with a packet in the last seconds of the file does not keep the others waiting long
TAIL_S = 10.0
TAIL_TIMEOUT_S = 5.0
# Copied past the end of a limited read, which cuts at the sample itself
SPARE_S = 1.0
# A part up to this long (s) is stored decoded: after a seek the packets of a copy can get other
# times than the decoder gives their sound (one frame, 24 ms, in an MPEG-PS)
DECODED_MAX_S = 180.0
# Space a track may need: more than 16-bit stereo PCM takes, and 6 channels decoded; and what
# stays free beside the copy
TRACK_BYTES_PER_S = 250_000
DECODED_BYTES_PER_S = 1_200_000
FREE_RESERVE = 200_000_000


class _Entry:
    """One copy and its readers: made by the first, under ``lock``."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.users = 0
        self.path: Path | None = None
        self.start = ""  # where the copy starts (s, as ffprobe writes it)
        self.failed = False


class _Look(NamedTuple):
    """What ffprobe sees of the audio tracks of a file, by index."""

    known: frozenset[int]  # ffmpeg knows the sample rate: there is sound where it probes
    at_end: frozenset[int]  # a packet in the last TAIL_S


_LOCK = threading.Lock()
_ENTRIES: dict[tuple, _Entry] = state.register_container(__name__, "_ENTRIES", {})
_LOOKS: dict[tuple, _Look] = state.register_container(__name__, "_LOOKS", {})
_WARNED: set[str] = state.register_container(__name__, "_WARNED", set())
_keeping = 0  # open keep_copies()


@contextmanager
def tracks_apart(
    src: Path,
    info: MediaInfo,
    tracks: Sequence[int],
    start: float = 0.0,
    duration: float | None = None,
    *,
    output_limit: bool = False,
) -> Iterator[tuple[int, ...] | TrackCopy]:
    """How a mix of ``tracks`` of ``src`` from ``start`` for ``duration`` s (None: to the end)
    reads each from an input of its own: the ``apart`` of
    :func:`~cutpoint.ffmpeg_utils.mix_inputs` and :func:`~cutpoint.ffmpeg_utils.clocked_mix`;
    empty: from one input.

    ``output_limit``: the reader limits its output (``-t`` after ``-i``), not its input."""
    if not ts_clock(info):
        yield mix_apart(info, tracks, start, None if output_limit else duration)
        return
    if len(tracks) < 2 or not _waits(info, tracks):
        yield ()
        return
    key = (str(src), info.duration, tuple(tracks), start, duration)
    with _LOCK:
        entry = _ENTRIES.setdefault(key, _Entry())
        entry.users += 1
    try:
        with entry.lock:
            if entry.path is None and not entry.failed:
                _make(entry, src, info, tracks, start, duration)
        if entry.path is None:
            yield ()
        else:
            length = None if output_limit else duration
            yield TrackCopy(entry.path, entry.start, length)
    finally:
        with _LOCK:
            entry.users -= 1
        _drop_unused()


@contextmanager
def keep_copies() -> Iterator[None]:
    """Keep every copy until the block ends, for reads of the same part one after another."""
    global _keeping
    with _LOCK:
        _keeping += 1
    try:
        yield
    finally:
        with _LOCK:
            _keeping -= 1
        _drop_unused()


def _drop_unused() -> None:
    with _LOCK:
        if _keeping:
            return
        done = [k for k, e in _ENTRIES.items() if not e.users]
        paths = [_ENTRIES.pop(k).path for k in done]
    for path in paths:
        if path is not None:
            with suppress(OSError):  # still open somewhere (Windows): swept by a later run
                path.unlink(missing_ok=True)


def _waits(info: MediaInfo, tracks: Sequence[int]) -> bool:
    """Whether a mix of ``tracks`` waits long for one of them, and they can be copied. An
    MPEG-TS/PS does not tell where a track ends, so the end of the file is looked at; unsure
    counts as True."""
    look = _look(info)
    if not set(tracks) <= look.known:
        _warn(info.path, "one has no sound in the first seconds of the file")
        return False
    starts, known = track_starts(info, tracks)
    if not known or max(tracks) >= len(starts):
        return True
    picked = [starts[i] for i in tracks]
    return max(picked) - min(picked) >= APART_MIN_S or not set(tracks) <= look.at_end


def _look(info: MediaInfo) -> _Look:
    """:class:`_Look` of the file ``info`` is of, read once."""
    key = (str(info.path), info.duration)
    if key not in _LOOKS:
        tail = max(0.0, info.fstart + info.duration - TAIL_S)
        try:
            data = ffprobe_json(
                info.path,
                entries="stream=index,sample_rate:packet=stream_index,pts_time",
                options=("-select_streams", "a", "-read_intervals", f"{tail:.3f}%"),
                timeout=TAIL_TIMEOUT_S,
            )
        except FFmpegError as err:
            logger.debug("%s: end of the audio tracks not read: %s", info.path.name, err)
            return _Look(frozenset(range(info.audio_streams)), frozenset())
        streams = data.get("streams", [])
        # a seek can land well before the point asked for
        seen = {
            p.get("stream_index")
            for p in data.get("packets", [])
            if float(p.get("pts_time", "-inf")) >= tail
        }
        _LOOKS[key] = _Look(
            frozenset(n for n, s in enumerate(streams) if int(s.get("sample_rate") or 0)),
            frozenset(n for n, s in enumerate(streams) if s.get("index") in seen),
        )
    return _LOOKS[key]


def _warn(src: Path, reason: object) -> None:
    """Log that ``src`` is read without a copy: a warning once per recording."""
    logger.log(
        logging.DEBUG if str(src) in _WARNED else logging.WARNING,
        "%s: audio tracks not copied (%s); mixing them from the recording takes more memory",
        src.name,
        reason,
    )
    _WARNED.add(str(src))


def _make(
    entry: _Entry,
    src: Path,
    info: MediaInfo,
    tracks: Sequence[int],
    start: float,
    duration: float | None,
) -> None:
    """Copy the tracks for ``entry``; without success (logged), ``entry.failed``."""
    tmp: Path | None = None
    try:
        fixed = cache.source_dir(src) / COPY_FILE
        sweep_tmp(fixed)
        length = info.duration - start if duration is None else duration + SPARE_S
        decoded = duration is not None and duration <= DECODED_MAX_S
        need = length * len(tracks) * (DECODED_BYTES_PER_S if decoded else TRACK_BYTES_PER_S)
        if shutil.disk_usage(fixed.parent).free < need + FREE_RESERVE:
            raise FFmpegError(f"too little free space in {fixed.parent}")
        tmp = unique_tmp(fixed)
        args = ["ffmpeg", "-nostdin", "-y", "-v", "error"]
        args += ["-ss", f"{start:.3f}"] if start > 0 else []
        args += ["-t", f"{length:.3f}"] if duration is not None else []
        args += ["-i", str(src)]
        for i in tracks:
            args += ["-map", f"0:a:{i}"]
        # a copy with the packets before a seek, which the decoder needs; shifted, as NUT has no
        # negative times
        args += ["-c:a", "pcm_f32le"] if decoded else ["-c", "copy", "-copypriorss", "1"]
        args += ["-output_ts_offset", str(COPY_SHIFT_S), "-f", "nut", str(tmp)]
        # the other streams are read too: ffmpeg 6.1 starts the clock at the first one it reads
        # (not one that starts later or is empty, which a copy fails for)
        args += ["-map", "0:V:0?"]
        for i in sorted(_look(info).known - set(tracks)):
            args += ["-map", f"0:a:{i}"]
        args += ["-c", "copy", "-f", "null", "-"]
        if READ_ERROR_RE.search(run(args)):
            raise FFmpegError("the recording has a read error")
        first = ffprobe_json(tmp, show_format=True).get("format", {}).get("start_time")
        if first is None:
            raise FFmpegError("no sound in this part")
        entry.path, entry.start = tmp, str(first)
    except (FFmpegError, OSError) as err:
        entry.failed = True
        _warn(src, str(err).splitlines()[-1])
    finally:
        if entry.path is None and tmp is not None:
            with suppress(OSError):
                tmp.unlink(missing_ok=True)
