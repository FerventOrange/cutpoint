"""One sound file per audio track of a recording, on the recording's clock (#1978).

On unless ``CUTPOINT_SOUND_FILES=0``: ``analyze`` makes the files of each source and its readers
use them (#1978, step 3): the analysis WAV (:func:`write_mix`), the per-track WAVs of the audio
events and the short windows of the track comparison and the smart tails (:func:`read_window`),
through :func:`usable`, which says when a source's sound is read with ffmpeg instead; the flat
clip exports read a clip's sound from them too (step 4a: :func:`span`, in :mod:`cutpoint.encode`). They are
made in one PyAV pass over the packets (:func:`cutpoint.timing.walk`), which also writes the
timing map when it is missing (of an MP4/MOV it leaves the pictures unread when the file's index
can stand for them: :func:`cutpoint.timing.from_index`), and cached in the source's cache
folder::

    sound/track-<N>.wav   one per audio track N (ffmpeg's 0:a:N): 32-bit float WAV, RF64 when
                          over 4 GB, at the track's own rate and channel layout
    sound/sound.json      what the files hold (:class:`SoundFiles`); written last

The clock: a time ``t`` is ``pts - origin``, with the jumps of the stream's timestamps taken out
as the timing map finds them; ``origin`` is the earliest start of a picture or sound stream. A
source with a stream copy (:mod:`cutpoint.tsrepair`) is read from that copy. A track that starts
late has no leading silence: its first sample is at ``start_sample`` (in the sidecar). Where a
track has no sound (a pause, or packets that could not be decoded) the file has silence; a frame
more than :data:`HARD_S` off its place is moved there (silence added, or samples dropped), less
runs on, as ffmpeg's ``aresample=async=1:min_hard_comp=0.02`` does (``AUDIO_CLOCK``). Read from
a stream copy, the first frame after a join whose jump the copy took out (:data:`BREAK_S`) is
moved to its place whatever the offset (#2185). A track
without packets, or none that decode, gets no file; the sidecar says why. So does a track that
would write more than the space asked for (``too_long``, a placement bug: never written past it).

The readers stay on ffmpeg's clock, which ``-ss`` seeks on and the scene cuts, the OCR and the
exports still use: its time ``T`` counts from the container's start time (ffprobe's
``start_time``), so it is ``T - shift`` on the files' clock, ``shift = origin - start_time``
(:class:`Clocked`). The two differ by the AAC priming packet of an MP4 (about 23 ms: the files
count from its timestamp, ffmpeg from the first sample it keeps).
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import shutil
import struct
import threading
import time
import wave
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np

from cutpoint import cache, folders, paths, progress, stage, state, timing
from cutpoint.config import remap_source
from cutpoint.errors import FFmpegError, FolderBusyError
from cutpoint.ffmpeg_utils import AUDIO_CLOCK, probe, sweep_tmp, ts_clock, unique_tmp

if TYPE_CHECKING:
    from av.audio.frame import AudioFrame
    from av.audio.resampler import AudioResampler
    from av.audio.stream import AudioStream
    from av.packet import Packet

    from cutpoint.ffmpeg_utils import MediaInfo

logger = logging.getLogger(__name__)

# Version 2: a track longer than the recording plays gets no file (:data:`TOO_LONG`); files of
# version 1 (step 2, opt-in) are made again before the readers use them
VERSION = 2
FOLDER = "sound"  # in the source's cache folder (offset 0)
SIDECAR = "sound.json"
HARD_S = 0.02  # a frame this far off its place is moved there (AUDIO_CLOCK's min_hard_comp)
# Read from a stream copy (:mod:`cutpoint.tsrepair`), the frame at a join the copy took out
# (:data:`JOIN_AT_S`) is the first after it when its timestamp is more than this (s) from where
# the frame before it ends by its own timestamp (its time plus its samples): it is moved to its
# place however little it is off (#2185); a drop longer than the frame goes on into the next
# ones until the sound is on its place. Elsewhere, and in other reads, a frame runs on unless it
# is HARD_S off, as before: a recorder that stamps its sound as it comes can jitter by more than
# this within a run, and the copy keeps its timestamps (a lost packet too, as before). Above the
# copy's own rounding: Matroska rounds each timestamp to the millisecond, so two frames in a row
# are at most 1 ms off each other's end there (a program-stream or MPEG-TS copy keeps the 90 kHz
# stamps: less; #2197)
BREAK_S = 0.002
# How near (s) the end of the frame before it, by its own timestamp and from the track's first
# sample, a join must be for a frame to be the first after it: not a frame whose stamp jitters
# near one. The join's place comes from the timing map of the recording (:func:`_joins`): where
# the track's own sound ends before its jump, the picture's jumps since its start taken out as
# the copy takes them out. The two stamps are rounded to the ms; the copy's move differs from
# the picture's jump by a ms or so, and how it differed at a join is taken from that join into
# the later ones (:class:`_Writer`); a join no frame ended at carries nothing, so where the copy
# moved the sound by its own jump the later ones are looked for that far off. Under half a frame
# of AAC, MP2 or AC-3 (1024 samples at 48 kHz: 21.3 ms, the shortest), so one frame's end is near
# it
JOIN_AT_S = 0.005
# How far apart (s) the end, and the size, of a sound's jump and the picture's may be to be one
# join of the copy: they jump together, the sound and the picture of a part start and end
# within some ms of each other; joins are 0.1 s back or 10 s ahead at least (:mod:`timing`) and
# are paired in their order
JOIN_PAIR_S = 1.0
# ``"joins"`` in the ``read`` of a stream copy's files (:func:`_read_file`): version 1 places
# the first sound after a join (:data:`BREAK_S`, #2185). Files of a copy with another one are made
# again once (:func:`load`), and their analysis WAV (:func:`joins_before`); the files of other
# recordings, whose sound did not change, are kept
JOINS = 1
FREE_FACTOR = 1.05  # free space the files need, times their expected size
# Free space left after the files for the rest of a source's analysis: the analysis WAV (16 kHz
# 16-bit mono, 32 kB/s), the scene cut proxy (up to about 0.6 MB a second, its temp file has no
# check of its own), and a fixed part for transcripts, caches and the system (F1 of #1978)
RESERVE_PER_S = 0.6e6 + 32e3
RESERVE_BYTES = 1e9
LOCK_WAIT_S = 3600.0  # how long to wait for another run making the same files
LISTED = 1000  # gaps and errors listed per track at most (all are counted)
TOO_LONG = "too_long"  # the flag of a track that would write more than the space asked for
# How the error of a frame left out as its sound changed rate or channels begins (``_place``): it
# decoded, so the file lacks sound the recording has; every other error is a packet that did not
# decode (:func:`decode_errors_only`). The sidecar keeps only the message: read by this prefix
CHANGED = "the sound changed to "
PROGRESS_CALL_S = 0.5  # how often :func:`ensure` calls its ``progress`` at most
# what a clip export that could not make a source's files (:func:`for_export`) adds to the line
# that says why: it reads that source's sound as before the files
READ_INSTEAD = "; its sound is read from the recording"
_RECENT = 32  # packets remembered to give a decoded frame its packet's clock jump
MIX_RATE = 16000  # Hz of the analysis WAV (``audio16k.wav``) and the audio events' track WAVs
# analyze.CLOCK_FILE, the analysis WAV's record: ``"sound": VERSION``, ``"mix": MIX_VERSION`` and
# the ``read`` of the files when it was made from them (:func:`made_from`)
MIX_RECORD = "audio16k-clock.json"
# ``"mix"`` in that record. Version 2: the WAV is ffmpeg's to the sample (a start-up at its head
# and the rounding of its downmix differed before, #1978); one of version 1 (no ``"mix"``) is
# made again, and its transcript with it
MIX_VERSION = 2
# The files' clock and ffmpeg's further apart than this (s, beyond an AAC priming packet): a
# container whose start ffprobe and the packets do not agree on; its sound is read with ffmpeg
MAX_SHIFT_S = 0.5
BLOCK_S = 10.0  # :func:`write_mix` writes this much at a time (bounded memory)
LEAD_S = 0.01  # a read starts its resampler this much early, so its filter has run in
# ffmpeg's ``min_comp`` under ``async=1`` (s, a float there): AUDIO_CLOCK leaves a track's first
# frame at 0 when it is this close to it, else moves it to its place (:func:`_placed`)
MIN_COMP_S = float(np.float32(0.001))
# the frames ffmpeg's last resampler is given: an AAC decoder's, and those of MIX_END's
# ``asetnsamples``. Its 16-bit conversion can round a sample in a frame's last ``n % 16`` otherwise
# (on ARM, half to even there, half up in the rest), so :func:`write_mix` gives it the same ones
FRAME = 1024

# WAVE_FORMAT_EXTENSIBLE, 32-bit IEEE float; a JUNK chunk keeps room for RF64's ds64
_FLOAT_GUID = bytes.fromhex("0300000000001000800000aa00389b71")
_HEADER = 12 + 36 + 48 + 12 + 8  # RIFF, JUNK or ds64, fmt, fact, the data chunk's header
_MASK_AT = 12 + 36 + 8 + 20  # the speaker mask: after RIFF, JUNK or ds64, fmt's header and fields
_SPEAKERS = ("FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC", "BC", "SL", "SR", "TC", "TFL",
             "TFC", "TFR", "TBL", "TBC", "TBR")  # fmt: skip
_SCALE = {"s16": 2.0**15, "s32": 2.0**31, "s64": 2.0**63}


def enabled() -> bool:
    """Whether analysis makes and reads the sound files: on unless ``CUTPOINT_SOUND_FILES=0``."""
    return paths.env("SOUND_FILES") != "0"


@dataclass(frozen=True)
class SoundTrack:
    """One audio track: ``file`` holds its samples (None: ``flag`` says why there is none,
    ``"empty"`` or ``"undecodable"``), the first at ``start_sample`` of the recording's clock.
    ``gaps``: ``(t, s)`` where silence was added (``s`` > 0) or samples dropped (``s`` < 0);
    ``errors``: ``(t, message)`` of packets that did not decode (their time filled with
    silence); both on the recording's clock and listed up to :data:`LISTED`, all counted."""

    number: int  # ffmpeg's 0:a:<number>
    stream: int  # index among the file's streams
    codec: str
    file: Path | None
    flag: str | None
    rate: int
    channels: int
    layout: str
    start_sample: int
    samples: int
    gaps: tuple[tuple[float, float], ...] = ()
    gap_count: int = 0
    errors: tuple[tuple[float, str], ...] = ()
    error_count: int = 0

    @property
    def start(self) -> float:
        """Where its sound starts on the recording's clock (s)."""
        return self.start_sample / self.rate if self.rate else 0.0

    @property
    def end(self) -> float:
        """Where its sound ends on the recording's clock (s)."""
        return (self.start_sample + self.samples) / self.rate if self.rate else 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "track": self.number,
            "stream": self.stream,
            "codec": self.codec,
            "file": self.file.name if self.file else None,
            "flag": self.flag,
            "rate": self.rate,
            "channels": self.channels,
            "layout": self.layout,
            "start_sample": self.start_sample,
            "samples": self.samples,
            "gaps": [[round(t, 6), round(s, 6)] for t, s in self.gaps],
            "gap_count": self.gap_count,
            "errors": [[round(t, 6), m] for t, m in self.errors],
            "error_count": self.error_count,
        }


@dataclass(frozen=True)
class SoundFiles:
    """The sound files of a recording (``sound.json``). ``origin``: the time 0 of the
    recording's clock, on the read file's own clock (s); ``read``: which file was read
    (``timeline``: its stream copy) and its size, which they count for."""

    folder: Path
    origin: float
    plays_s: float
    tracks: tuple[SoundTrack, ...]
    read: dict[str, Any] = field(default_factory=dict)
    libav: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "libav": self.libav,
            "read": self.read,
            "origin": round(self.origin, 6),
            "plays_s": round(self.plays_s, 6),
            "tracks": [t.to_json() for t in self.tracks],
        }

    @classmethod
    def from_json(cls, folder: Path, data: Any) -> SoundFiles | None:
        if not isinstance(data, dict) or data.get("version") != VERSION:
            return None
        try:
            tracks = tuple(
                SoundTrack(
                    int(t["track"]),
                    int(t["stream"]),
                    str(t["codec"]),
                    folder / t["file"] if t["file"] else None,
                    t["flag"],
                    int(t["rate"]),
                    int(t["channels"]),
                    str(t["layout"]),
                    int(t["start_sample"]),
                    int(t["samples"]),
                    tuple((float(a), float(b)) for a, b in t["gaps"]),
                    int(t["gap_count"]),
                    tuple((float(a), str(b)) for a, b in t["errors"]),
                    int(t["error_count"]),
                )
                for t in data["tracks"]
            )
            return cls(
                folder,
                float(data["origin"]),
                float(data["plays_s"]),
                tracks,
                dict(data["read"]),
                dict(data["libav"]),
            )
        except (KeyError, TypeError, ValueError):
            return None


def _read_file(src: Path) -> tuple[Path, dict[str, Any]]:
    """The file the sound of ``src`` is read from (its stream copy when it has one, else the
    recording or its staged copy) and what identifies that read (of a copy also :data:`JOINS`)."""
    io = str(remap_source(src))
    path = Path(stage.staged_path(io))
    timeline = stage.timeline_copy(io) is not None
    read: dict[str, Any] = {"timeline": timeline, "size": path.stat().st_size}
    return path, (read | {"joins": JOINS}) if timeline else read


def joins_before(old: Any, read: dict[str, Any]) -> bool:
    """Whether ``old`` (the ``read`` of a sidecar or of the analysis WAV's record) is ``read``
    (of the files now) as files of a stream copy made with another :data:`JOINS` read it: the
    same copy, its sound after a join placed otherwise (#2185)."""
    return (
        isinstance(old, dict)
        and old.get("joins") != read.get("joins")
        and {**old, "joins": read.get("joins")} == read
        and read.get("timeline") is True
    )


def load(src: Path) -> SoundFiles | None:
    """The sound files of ``src`` when they are there and count for the file read now (the
    stream copy or not, its size, every file complete), else None."""
    return _load(src)[0]


def _load(src: Path) -> tuple[SoundFiles | None, str | None]:
    """:func:`load`, with why the files there are not to be used: None when they are, or when
    there are none (the recording was not analysed) or the recording cannot be read."""
    folder = cache.source_dir(src, create=False) / FOLDER
    data = cache.load_json(folder / SIDECAR)
    if data is None:
        return None, None
    found = SoundFiles.from_json(folder, data)
    if found is None:
        if isinstance(data, dict) and data.get("version") != VERSION:
            return None, "they were made by another version of Cutpoint"
        return None, "the list of them cannot be read"
    try:
        read = _read_file(src)[1]
    except OSError:
        return None, None
    if joins_before(found.read, read):
        return None, "they were made by another version of Cutpoint"
    if found.read != read:
        return None, "they were made from another copy of the recording"
    for t in found.tracks:
        if t.file is None:
            continue
        try:
            size = t.file.stat().st_size
        except OSError:
            return None, f"the file of audio track {t.number + 1} is missing"
        if size != _HEADER + 4 * t.channels * t.samples:
            return None, f"the file of audio track {t.number + 1} has the wrong size"
    return found, None


def ensure(
    src: Path,
    progress: Callable[[float], None] | None = None,
    *,
    then: str = "",
    waiting: Callable[[bool], None] | None = None,
    making: Callable[[], None] | None = None,
) -> SoundFiles | None:
    """The sound files of ``src`` (offset 0 only), made when missing or out of date; None when
    they cannot be made (a WARNING says why: the file cannot be read, too little free space;
    ``then`` ends it, :data:`READ_INSTEAD` for an export).
    ``progress`` gets the share of the file read so far (0-1) while they are made.

    One run at a time makes them (a lock beside the folder); another waits and uses its files:
    ``waiting`` gets True when this one starts to wait, False once it holds the lock after that;
    ``making`` is called when this one starts to make them (no other run made them meanwhile).
    """
    found = load(src)
    if found is not None:
        return found
    import av  # noqa: PLC0415 - loads the ffmpeg libraries
    from av.error import FFmpegError as AVError  # noqa: PLC0415

    cdir = cache.source_dir(src)
    try:
        with _lock(cdir, src, waiting):
            found = load(src)  # made by the run this one waited for
            if found is not None:
                return found
            if making is not None:
                making()
            return _make(src, cdir, av.library_versions, progress, then)
    except (AVError, OSError, FolderBusyError) as err:
        logger.warning("%s: no sound files made (%s)%s", src.name, err, then)
        return None


@contextlib.contextmanager
def _lock(cdir: Path, src: Path, waiting: Callable[[bool], None] | None = None) -> Iterator[None]:
    """Hold the lock of ``cdir``'s sound folder, waiting for another run that holds it
    (``waiting``: told True when the wait starts, False when the lock is taken after it)."""
    held = ExitStack()
    waiting_on = False
    deadline = time.monotonic() + LOCK_WAIT_S
    while True:
        try:
            held.enter_context(folders.swap_lock(cdir / FOLDER))
            break
        except FolderBusyError:
            if time.monotonic() >= deadline:
                raise
            if not waiting_on:
                waiting_on = True
                # the workspace's Jobs line reads the leading words (web/util.js soundReading)
                logger.info(
                    "Waiting for another run to read the sound of %s for its sound files", src.name
                )
                if waiting is not None:
                    waiting(True)
            time.sleep(0.2)
    if waiting is not None and waiting_on:
        waiting(False)
    with held:
        yield


def _make(
    src: Path,
    cdir: Path,
    versions: dict[str, tuple[int, ...]],
    progress: Callable[[float], None] | None = None,
    then: str = "",
) -> SoundFiles | None:
    """:func:`ensure` holding the lock: read every packet once and write the files."""
    import av  # noqa: PLC0415

    path, read = _read_file(src)
    folder = cdir / FOLDER
    drop_folder = False
    try:
        with folders.output_dir(folder):
            (folder / SIDECAR).unlink(missing_ok=True)  # the old files no longer count
            for old in folder.glob(
                "*.tmp.wav"
            ):  # of a run killed meanwhile: this one holds the lock
                old.unlink()
            known = timing.TimingMap.from_json(cache.load_json(cdir / timing.MAP_FILE))
            writers: dict[int, _Writer] = {}
            try:
                with av.open(str(path)) as media:
                    seconds = known.plays_s if known is not None else (media.duration or 0) / 1e6
                    needs = _needs(media.streams.audio, seconds)
                    if not _room(src, folder, sum(needs) + _reserve(seconds), then):
                        drop_folder = True
                        return None
                    if read["timeline"] and known is None:
                        logger.debug(
                            "%s: no timing map; the joins of its stream copy are not placed",
                            src.name,
                        )
                    for n, stream in enumerate(media.streams.audio):
                        # the cap only when the length is known (a container's duration can be an
                        # estimate, as of an MPEG-TS)
                        cap = needs[n] if known is not None and seconds > 0 else None
                        joins = _joins(known, n) if read["timeline"] else ()
                        writers[stream.index] = _Writer(n, stream, folder, cap, joins=joins)
                    pictures = _skip_pictures(src, path, media)
                    try:
                        found = _pass(src, path, media, writers, progress)
                        if pictures is not None:
                            both = {s.index: s for s in found.streams} | pictures
                            found = timing.TimingMap(tuple(both[i] for i in sorted(both)))
                        for w in writers.values():
                            w.close()
                    except ValueError as err:  # a decoder's frame PyAV cannot read: no files
                        drop_folder = True  # (no empty folder left behind, as for no room)
                        logger.warning(
                            "%s: no sound files made (%s: %s)%s",
                            src.name,
                            type(err).__name__,
                            err,
                            then,
                        )
                        logger.debug("sound files of %s", src, exc_info=True)
                        return None
                origin = min((s.start for s in found.streams), default=0.0)
                tracks = tuple(w.finish(origin) for w in writers.values())
            finally:
                for w in writers.values():
                    w.discard()
    finally:
        if drop_folder:  # no empty folder left behind (the lock file is beside it, not in it)
            with contextlib.suppress(OSError):
                folder.rmdir()
    libav = {"pyav": av.__version__} | {k: ".".join(map(str, v)) for k, v in versions.items()}
    files = SoundFiles(folder, origin, found.plays_s, tracks, read, libav)
    if not read["timeline"] and known is None:
        cache.save_json(cdir / timing.MAP_FILE, found.to_json())
    for old in folder.glob("track-*.wav"):
        if old not in {t.file for t in tracks}:
            old.unlink()
    cache.save_json(folder / SIDECAR, files.to_json())
    return files


def _joins(known: timing.TimingMap | None, number: int) -> tuple[tuple[float, float], ...]:
    """The joins a stream copy took out on the clock of its audio track ``number``, from the
    timing map ``known`` of the recording: per join, where the track's sound before it ends, from
    the track's first sample (s), and the break the copy leaves in the sound there (s, the
    sound's own jump less the one the copy takes out: the picture's). Only where the track and
    the picture jump together (:data:`JOIN_PAIR_S`, in order): a jump of one of them alone is no
    break of a few ms. The picture's jumps before each join are taken out, but not those before
    the track starts: a track that starts after a join is on the clock after it (before its
    first jump the track's clock only goes on, so a picture's jump that ends between its start
    and that jump is one in it). Without a picture that jumps, the first sound that does stands
    for it. Empty without the map."""
    if known is None:
        return ()
    sounds = [s for s in known.streams if s.kind == "audio"]
    if number >= len(sounds):
        return ()
    own = sounds[number]
    jumping = [s for s in known.streams if s.kind == "video" and s.jumps]
    moves = (jumping or [s for s in sounds if s.jumps] or [own])[0].jumps
    out: list[tuple[float, float]] = []
    first: int | None = None  # the picture's jump at the track's first join
    lead = 0.0  # the picture's jumps before that one, since the track started
    nxt = 0
    for end in own.jumps:
        i = next(
            (
                i
                for i in range(nxt, len(moves))
                if own.start < moves[i].before
                and abs(moves[i].before - end.before) <= JOIN_PAIR_S
                and abs(moves[i].size - end.size) <= JOIN_PAIR_S
            ),
            None,
        )
        if i is None:
            continue
        if first is None:
            first = i
            lead = sum(m.size for m in moves[:i] if own.start < m.before < end.before)
        moved = lead + sum(m.size for m in moves[first:i])
        out.append((end.before - moved - own.start, end.size - moves[i].size))
        nxt = i + 1
    return tuple(out)


def _skip_pictures(src: Path, path: Path, media: Any) -> dict[int, timing.StreamTiming] | None:
    """The timing of the picture streams of ``media`` (at ``path``) from the MP4/MOV index
    (:func:`cutpoint.timing.from_index`), its streams other than sound then left unread by the
    pass; None: the pass reads every packet (the log says why)."""
    from av.stream import Discard  # noqa: PLC0415

    try:
        pictures, why = timing.from_index(path, media)
    except Exception as err:  # noqa: BLE001 - only a shortcut: any surprise (a PyAV without
        # index_entries, say) reads every packet instead, never fails the sound files
        pictures, why = None, f"the index could not be read ({type(err).__name__}: {err})"
    if pictures is None:
        logger.debug("%s: sound files: every packet is read: %s", src.name, why)
        return None
    for stream in media.streams:
        if stream.type != "audio":
            stream.discard = Discard.all
    logger.debug(
        "%s: sound files: picture timing from the index, its packets left unread", src.name
    )
    return pictures


def _needs(streams: Any, seconds: float) -> list[int]:
    """The space (bytes) the file of each of ``streams`` asks for: ``seconds`` (how long the
    recording plays) of float samples, :data:`FREE_FACTOR` times."""
    return [
        round(
            FREE_FACTOR
            * 4
            * (s.codec_context.sample_rate or 48000)
            * (s.codec_context.channels or 2)
            * seconds
        )
        for s in streams
    ]


def _reserve(seconds: float) -> int:
    """What :func:`_room` keeps free after the files, for the rest of the analysis."""
    return round(RESERVE_PER_S * max(seconds, 0.0) + RESERVE_BYTES)


def _room(src: Path, folder: Path, need: int, then: str = "") -> bool:
    """Whether ``folder`` has ``need`` bytes free; a WARNING when not (``then`` ends it)."""
    free = shutil.disk_usage(folder).free
    if free >= need:
        return True
    logger.warning(
        "%s: no sound files made: too little free space in %s (%.2f GB free, %.2f GB needed)%s",
        src.name,
        folder.parent,
        free / 1e9,
        need / 1e9,
        then,
    )
    return False


def for_export(sources: Iterable[tuple[Path, MediaInfo]]) -> None:
    """Make the sound files of each of ``sources`` (the files read and their probes) that has
    sound but no files that count (:func:`load`: not analysed yet, removed by the cache limit,
    out of date), as the analysis makes them (:func:`ensure`), before a clip export plans,
    measures or encodes anything from it (#1978, step 4c), so all of its clips take their sound
    from the files; a source whose files are there is left alone, without a line. Each one made
    gets an INFO line, the analysis's progress lines while it is read and, in a running
    ``PROGRESS`` step (``edit``'s ``clips``), its share read in the step's ``detail``. One that
    cannot be made gets one WARNING saying why and that its sound is read from the recording
    (:data:`READ_INSTEAD`); the export goes on as without the files. Nothing with the files off
    (:func:`enabled`): the export is as before them. A Ctrl+C stops it (the files of a pass
    stopped midway never count: :func:`_make`)."""
    if not enabled():
        return
    seen: set[Path] = set()
    missing: list[Path] = []  # decided first: the lines count them
    for src, info in sources:
        if src in seen or not info.audio_streams:
            continue
        seen.add(src)
        try:
            if load(src) is not None:
                continue
        except OSError:  # an unreadable recording: the export says so as before
            continue
        missing.append(src)
    for k, src in enumerate(missing, 1):
        _make_for_export(src, f"{k} of {len(missing)}" if len(missing) > 1 else "")


def _make_for_export(src: Path, count: str = "") -> None:
    """:func:`for_export` of one source without files; ``count``: which of those made in this
    run it is (``2 of 5``; empty for the only one)."""
    run = progress.current()
    before = run.detail if run is not None else None
    what = f"reading the sound of {src.name}" + (f" ({count})" if count else "")
    made = False

    def making() -> None:  # not when another run made them while this one waited
        nonlocal made
        made = True
        # the workspace's Jobs line reads the leading words (web/util.js soundReading)
        logger.info(
            "Reading the sound of %s for its sound files (once%s)",
            src.name,
            f"; {count}" if count else "",
        )
        if run is not None:
            run.note(what)

    told = (lambda frac: run.update(detail=f"{what}: {frac:.0%}")) if run is not None else None
    wait = f"waiting for another run to read the sound of {src.name}"  # as _lock's INFO line
    waiting = (lambda on: run.note(wait if on else before)) if run is not None else None
    t0 = time.monotonic()
    try:
        files = ensure(src, told, then=READ_INSTEAD, waiting=waiting, making=making)
    except Exception as err:  # never stops the export (a read-only cache, say)
        logger.warning(
            "%s: no sound files made (%s: %s)%s", src.name, type(err).__name__, err, READ_INSTEAD
        )
        logger.debug("sound files of %s", src, exc_info=True)
        files = None
    if files is not None:
        took = time.monotonic() - t0
        if made:
            # any other line ends the workspace's Jobs status (web/util.js soundReading): keep
            # the capital S, its percent line is "  sound files of ..."
            logger.info("Sound files of %s made (%d s)", src.name, took)
        else:  # ends the Jobs status of a run that waited, in the same way
            logger.info("Sound files of %s made by another run", src.name)
    if run is not None:
        run.note(before)


def _pass(
    src: Path,
    path: Path,
    media: Any,
    writers: dict[int, _Writer],
    progress: Callable[[float], None] | None = None,
) -> timing.TimingMap:
    """Read every packet of ``media`` (at ``path``) once, feed the sound ones to ``writers``
    and return the timing map; ``progress`` gets the share of the file read."""
    size = max(path.stat().st_size, 1)
    pos = 0
    t0 = logged = called = time.monotonic()
    packets = timing.walk(media)
    while True:
        try:
            packet, offset = next(packets)
        except StopIteration as done:
            return done.value
        if packet.pos is not None and packet.pos > pos:
            pos = packet.pos
            if (now := time.monotonic()) - logged >= timing.PROGRESS_S:
                logged = now
                pct = int(pos / size * 100)
                # the workspace's Jobs line reads the leading words (web/util.js soundReading)
                logger.info("  sound files of %s: %d%% (%.0fs elapsed)", src.name, pct, now - t0)
            if progress is not None and now - called >= PROGRESS_CALL_S:
                called = now
                progress(min(1.0, pos / size))
        writer = writers.get(packet.stream_index)
        if writer is not None and packet.size:
            writer.feed(packet, offset)


class _Writer:
    """Decodes one audio track and writes its samples, in place, to a temp WAV; at most ``cap``
    bytes of them (None: no limit): a track that would write more stops there, flagged
    :data:`TOO_LONG`, and gets no file. ``joins``: read from a stream copy, the joins it took
    out (:func:`_joins`): the first frame after each is put on its place (:data:`BREAK_S`,
    :data:`JOIN_AT_S`); the gaps then list the samples dropped of each frame. How far the copy's
    clock was from a join's place there moves the later ones with it."""

    def __init__(
        self,
        number: int,
        stream: AudioStream,
        folder: Path,
        cap: int | None = None,
        *,
        joins: Sequence[tuple[float, float]] = (),
    ):
        self.cap = cap
        self.joins = list(joins)  # (place, break) of those not reached yet (:func:`_joins`)
        self.seen: float | None = None  # where a frame ended at the next join, with no break
        self.missed: list[float] = []  # joins no frame ended at (a debug line)
        self.due: float | None = None  # where the last frame placed ends by its own timestamp
        self.carry = False  # a drop at a join is longer than its frame: the next one is placed
        self.too_long = False
        self.number = number
        self.index = stream.index
        self.codec = stream.codec_context
        self.codec_name = self.codec.name
        self.dst = folder / f"track-{number}.wav"
        self.tmp: Path | None = None
        self.out: BinaryIO | None = None
        self.packets = 0
        self.recent: deque[tuple[int | None, float]] = deque(maxlen=_RECENT)
        self.offset = 0.0
        self.rate = self.codec.sample_rate or 0
        self.channels = self.codec.channels or 0
        self.layout = self.codec.layout.name if self.codec.channels else ""
        self.first: float | None = None  # the time of its first sample
        self.samples = 0
        self.gaps: list[tuple[float, float]] = []
        self.gap_count = 0
        self.errors: list[tuple[float, str]] = []
        self.error_count = 0
        self.mask = 0

    def feed(self, packet: Packet, offset: float) -> None:
        from av.error import FFmpegError as AVError  # noqa: PLC0415

        self.packets += 1
        self.offset = offset
        self.recent.append((packet.pts, offset))
        try:
            frames = self.codec.decode(packet)
        except AVError as err:
            at = None if packet.pts is None else packet.pts * float(packet.time_base) - offset
            self._error(at, str(err))
            return
        for frame in frames:
            self._place(frame)

    def close(self) -> None:
        """Decode what the decoder holds and finish the temp file."""
        from av.error import FFmpegError as AVError  # noqa: PLC0415

        if self.packets:
            try:
                frames = self.codec.decode(None)
            except AVError as err:
                self._error(None, str(err))
            else:
                for frame in frames:
                    self._place(frame)
        if self.out is not None:
            _finish_header(self.out, self.channels, self.rate, self.mask, self.samples)
            self.out.close()
            self.out = None

    def finish(self, origin: float) -> SoundTrack:
        """Move the temp file into place; the track as the sidecar lists it."""
        reached = 0 if self.seen is None else 1  # the next join, a frame ended at it
        missed = self.missed + [p for p, _ in self.joins[reached:]]
        if missed:  # a join placed wrong, or a frame lost at it: the sound ran on there
            logger.debug(
                "track %d: no frame ended at the joins of the stream copy at %s s from its start",
                self.number,
                ", ".join(f"{p:.3f}" for p in missed),
            )
        flag = "empty" if not self.packets else None if self.first is not None else "undecodable"
        if self.too_long:
            flag = TOO_LONG
        file = None
        if self.tmp is not None and flag is None:
            cache.retry_locked(partial(os.replace, self.tmp, self.dst), self.dst, "replace")
            self.tmp, file = None, self.dst
        start = 0 if self.first is None else round((self.first - origin) * self.rate)
        return SoundTrack(
            self.number,
            self.index,
            self.codec_name,
            file,
            flag,
            self.rate,
            self.channels,
            self.layout,
            start,
            self.samples if file else 0,
            tuple((t - origin, s) for t, s in self.gaps),
            self.gap_count,
            tuple((t - origin, m) for t, m in self.errors),
            self.error_count,
        )

    def discard(self) -> None:
        """Remove the temp file of a pass that failed (nothing once it is in place)."""
        if self.out is not None:
            with contextlib.suppress(OSError):
                self.out.close()
            self.out = None
        if self.tmp is not None:
            with contextlib.suppress(OSError):
                self.tmp.unlink(missing_ok=True)

    def _error(self, at: float | None, message: str) -> None:
        self.error_count += 1
        if len(self.errors) < LISTED:
            self.errors.append((self._here() if at is None else at, message))

    def _here(self) -> float:
        """The time of the next sample written (s, the read file's clock)."""
        return (self.first or 0.0) + (self.samples / self.rate if self.rate else 0.0)

    def _place(self, frame: AudioFrame) -> None:
        if not frame.samples:
            return
        at = None
        if frame.pts is not None and frame.time_base is not None:
            offset = next((o for p, o in reversed(self.recent) if p == frame.pts), self.offset)
            at = frame.pts * float(frame.time_base) - offset
        if self.first is None:
            self._open(frame, at)
        elif frame.sample_rate != self.rate or frame.layout.nb_channels != self.channels:
            self._error(at, f"{CHANGED}{frame.sample_rate} Hz {frame.layout.name}")
            return
        data = _samples(frame)
        due, self.due = self.due, None if at is None else at + frame.samples / frame.sample_rate
        if at is not None:
            off = at - self._here()
            # after a join, on its place to the sample (a smaller offset rounds to none)
            exact, self.carry = self.carry, False
            if not exact and due is not None and self.joins:
                exact = self._at_join(due - (self.first or 0.0), at - due)
            if off > HARD_S or (exact and round(off * self.rate) > 0):
                self._gap(off)
                self._silence(round(off * self.rate))
            elif off < -HARD_S or (exact and round(-off * self.rate) > 0):
                drop = round(-off * self.rate)
                self._gap(-(min(drop, len(data)) if exact else drop) / self.rate)
                self.carry = exact and drop > len(data)  # at a join: on into the next frame
                data = data[drop:]
        self._write(data)

    def _at_join(self, end: float, step: float) -> bool:
        """Whether the frame whose stamp is ``step`` (s) past the end of the one before it (at
        ``end``, by its stamp, from the track's first sample) is the first after the next join:
        that end at the join's place (:data:`JOIN_AT_S`) and a break (:data:`BREAK_S`), at a
        join where the map foresaw one: where the sound's jump is the picture's, a frame off
        there is a stamp off, and runs on. Each join is reached once; how far the copy's clock
        was from it there (with the break foreseen: none when the copy moved this sound by its
        own jump) moves the later ones."""
        while self.joins:
            place, foreseen = self.joins[0]
            if end < place - JOIN_AT_S:
                return False
            at = end <= place + JOIN_AT_S
            if at and abs(step) <= BREAK_S:
                self.seen = end  # at the join and no break: a frame after it may still be
                return False
            del self.joins[0]
            if at:
                off = end + step - place - foreseen
            elif self.seen is not None:
                off = self.seen - place - foreseen
            else:
                off = 0.0
                self.missed.append(place)
            self.joins = [(p + off, b) for p, b in self.joins]
            self.seen = None
            if at:
                return abs(foreseen) > BREAK_S
        return False

    def _open(self, frame: AudioFrame, at: float | None) -> None:
        self.rate = frame.sample_rate
        self.channels = frame.layout.nb_channels
        self.layout = frame.layout.name
        self.first = at if at is not None else 0.0
        names = [c.name for c in frame.layout.channels]
        if all(n in _SPEAKERS for n in names):
            self.mask = sum(1 << _SPEAKERS.index(n) for n in names)
        self.tmp = unique_tmp(self.dst)
        self.out = self.tmp.open("wb")
        self.out.write(bytes(_HEADER))

    def _gap(self, s: float) -> None:
        self.gap_count += 1
        if len(self.gaps) < LISTED:
            self.gaps.append((self._here(), s))

    def _silence(self, n: int) -> None:
        """Write ``n`` samples of silence, in blocks of at most 10 s (a long pause stays small)."""
        block = np.zeros((min(n, 10 * self.rate), self.channels), np.float32)
        while n > 0:
            k = min(n, len(block))
            self._write(block[:k])
            n -= k

    def _write(self, data: np.ndarray) -> None:
        if not len(data) or self.out is None or self.too_long:
            return
        if self.cap is not None and 4 * self.channels * (self.samples + len(data)) > self.cap:
            self.too_long = True
            return
        self.out.write(np.ascontiguousarray(data, "<f4").tobytes())
        self.samples += len(data)


def _samples(frame: AudioFrame) -> np.ndarray:
    """The samples of ``frame`` as float32 ``(samples, channels)`` in -1..1."""
    from av.audio.frame import format_dtypes  # noqa: PLC0415
    from av.audio.plane import AudioPlane  # noqa: PLC0415

    fmt = frame.format
    if fmt.is_planar:
        # plane by plane below the channel count: ``frame.planes`` (so ``to_ndarray``) counts
        # them up to an empty slot of libav's 8 and fails or misreads from 8 channels on
        dtype = np.dtype(format_dtypes[fmt.name])
        arr = np.stack(
            [
                np.frombuffer(AudioPlane(frame, i), dtype, count=frame.samples)
                for i in range(frame.layout.nb_channels)
            ],
            axis=1,
        )
    else:
        arr = frame.to_ndarray().reshape(-1, frame.layout.nb_channels)
    name = fmt.packed.name
    if name == "u8":
        return (arr.astype(np.float32) - 128.0) / 128.0
    if name in _SCALE:
        return (arr / _SCALE[name]).astype(np.float32)
    return arr.astype(np.float32, copy=False)


def _finish_header(out: BinaryIO, channels: int, rate: int, mask: int, samples: int) -> None:
    """Write the header of a float WAV of ``samples`` frames; RF64 when it is over 4 GB."""
    data = 4 * channels * samples
    riff = _HEADER - 8 + data
    big = riff > 0xFFFFFFFF
    head = b"RF64" if big else b"RIFF"
    head += struct.pack("<I", 0xFFFFFFFF if big else riff) + b"WAVE"
    if big:
        head += b"ds64" + struct.pack("<IQQQI", 28, riff, data, samples, 0)
    else:
        head += b"JUNK" + struct.pack("<I", 28) + bytes(28)
    head += b"fmt " + struct.pack(
        "<IHHIIHHHHI", 40, 0xFFFE, channels, rate, 4 * channels * rate, 4 * channels, 32, 22, 32,
        mask,
    ) + _FLOAT_GUID  # fmt: skip
    head += b"fact" + struct.pack("<II", 4, 0xFFFFFFFF if big else samples)
    head += b"data" + struct.pack("<I", 0xFFFFFFFF if big else data)
    assert len(head) == _HEADER
    out.seek(0)
    out.write(head)


def read(
    src: Path, track: int, t0: float, t1: float, *, rate: int | None = None, mono: bool = False
) -> np.ndarray:
    """The sound of track ``track`` (ffmpeg's 0:a:<track>) of ``src`` from ``t0`` to ``t1`` on
    the recording's clock, from its sound files: float32 ``(samples, channels)``, ``(samples,)``
    when ``mono`` (the channels averaged), at the track's rate or ``rate``; silence where the
    track has no sound (before its start, after its end, a track without a file).

    Raises:
        FileNotFoundError: When the files are not there (:func:`ensure` makes them).
        IndexError: When the recording has no such track.
    """
    files = load(src)
    if files is None:
        raise FileNotFoundError(f"{src.name}: no sound files (they are made by analyze)")
    t = files.tracks[track]
    own = t.rate or rate or 0
    if not own:
        raise ValueError(f"{src.name}: track {track} has no sample rate")
    channels = max(t.channels, 1)
    n = max(round((t1 - t0) * own), 0)
    out = np.zeros((n, channels), np.float32)
    first = round(t0 * own) - t.start_sample
    lo, hi = max(first, 0), min(first + n, t.samples)
    if t.file is not None and hi > lo:
        with t.file.open("rb") as f:
            f.seek(_HEADER + 4 * channels * lo)
            got = np.fromfile(f, "<f4", (hi - lo) * channels)
        out[lo - first : lo - first + len(got) // channels] = got.reshape(-1, channels)
    if mono:
        out = out.mean(axis=1, keepdims=True)
    if rate is not None and rate != own:
        out = _resample(out, own, rate, round((t1 - t0) * rate))
    return out[:, 0] if mono else out


def _resample(data: np.ndarray, rate: int, to: int, n: int) -> np.ndarray:
    """``data`` ``(samples, channels)`` at ``rate`` resampled to ``to``, ``n`` samples long."""
    import av  # noqa: PLC0415

    channels = data.shape[1]
    layout = {1: "mono", 2: "stereo"}.get(channels, f"{channels}c")
    frame = av.AudioFrame.from_ndarray(
        np.ascontiguousarray(data.reshape(1, -1)), format="flt", layout=layout
    )
    frame.sample_rate = rate
    resampler = av.AudioResampler(format="flt", layout=layout, rate=to)
    parts = [f.to_ndarray().reshape(-1, channels) for f in resampler.resample(frame)]
    parts += [f.to_ndarray().reshape(-1, channels) for f in resampler.resample(None)]
    got = np.concatenate(parts) if parts else np.zeros((0, channels), np.float32)
    out = np.zeros((n, channels), np.float32)
    out[: min(n, len(got))] = got[:n]
    return out


# --------------------------------------------------------------------------- the readers (step 3)
@dataclass(frozen=True)
class Clocked:
    """The sound files of a recording as the readers use them, on ffmpeg's clock: its time ``T``
    (``-ss``, from the container's start time) is ``T - shift`` on the files' clock."""

    files: SoundFiles
    shift: float  # origin - ffprobe's start_time (s)

    def live(self, numbers: Iterable[int]) -> tuple[int, ...]:
        """Those of the tracks ``numbers`` that have a file (an empty track has none)."""
        return tuple(i for i in numbers if self.files.tracks[i].file is not None)


# (source, why) of the INFO and WARNING lines :func:`usable` and :func:`unused` logged: once per
# process (the export's threads read the files of one source at once)
_TOLD: set[tuple[str, str]] = state.register_container(__name__, "_TOLD", set())
_TOLD_LOCK = threading.Lock()


def usable(src: Path, info: MediaInfo | None = None) -> Clocked | None:
    """The sound files of ``src`` for its readers (``info``: the probe of the file read, probed
    when needed); None when they are off (:func:`enabled`), not made, or must not be used: then
    every reader of the source reads it with ffmpeg, so the two are never mixed in one WAV.
    Files that are there but do not count for the file read now (:func:`load`): an INFO line
    (:func:`unused`); none at all (not analysed yet): no line.

    Not used (an INFO line, a WARNING for what looks like a fault): a track whose packets did
    not all decode (a WARNING when none did), one :data:`TOO_LONG`, another number of tracks
    than ffprobe sees, a start more than :data:`MAX_SHIFT_S` from ffmpeg's, or a recording read
    as it is whose timestamps jump in a container ffmpeg does not take jumps out of (MKV, MP4:
    the files have them out, ffmpeg's clock not). A track without any frame that decodes but
    no error either is left out of every read, with a WARNING."""
    return _usable(src, info, clips=False)


def for_clips(src: Path, info: MediaInfo | None = None) -> Clocked | None:
    """:func:`usable`, for the flat clip exports (#1978, step 4d): also when packets of a track
    did not decode, as the files have silence of their length there and every frame after them
    on its place (:func:`trouble` says where); not when more of them failed than the sidecar
    lists (:data:`LISTED`: where the rest are is not known), nor when its sound changed rate or
    channels (:func:`decode_errors_only`: the file lacks sound there). A track of which none
    decodes is left out, as there. The analysis and the previews read such a recording with ffmpeg."""
    return _usable(src, info, clips=True)


def _usable(src: Path, info: MediaInfo | None, *, clips: bool) -> Clocked | None:
    if not enabled():
        return None
    try:
        files, unfit = _load(src)
        if files is None:
            if unfit is not None:
                unused(src, unfit)
            return None
        info = info if info is not None else probe(src)
    except (OSError, FFmpegError):
        return None
    why, loud = _unusable(files, info, clips=clips)
    if why is not None:
        _tell(src, why, loud)
        return None
    for t in files.tracks:
        if t.flag == "undecodable":  # the other tracks are read from the files
            _tell(src, f"audio track {t.number + 1} has no sound that decodes; left out", True)
    return Clocked(files, files.origin - info.fstart)


def _first_time(src: Path, why: str) -> bool:
    """Whether ``why`` was not yet told of ``src`` in this process (it is now)."""
    with _TOLD_LOCK:
        if (str(src), why) in _TOLD:
            return False
        _TOLD.add((str(src), why))
        return True


def unused(src: Path, why: str) -> None:
    """Say once per process at INFO that the sound files of ``src`` cannot be used, ``why``."""
    if _first_time(src, why):
        logger.info(
            "%s: its sound files cannot be used (%s); its sound is read from the recording",
            src.name,
            why,
        )


def _tell(src: Path, why: str, loud: bool) -> None:
    """Say ``why`` of ``src`` once per process, a WARNING when ``loud``, else at INFO."""
    if _first_time(src, why):
        logger.log(logging.WARNING if loud else logging.INFO, "%s: %s", src.name, why)


def _unusable(
    files: SoundFiles, info: MediaInfo, *, clips: bool = False
) -> tuple[str | None, bool]:
    """Why the readers must not use ``files`` and what they do instead (None: they may use
    them), and whether that looks like a fault (a WARNING, not an INFO line); ``clips``: for the
    flat clip exports (:func:`for_clips`), which do use a track whose packets did not all decode
    (only the other readers are told they read it with ffmpeg then)."""
    ffmpeg = "; its sound is read with ffmpeg"
    if len(files.tracks) != info.audio_streams:
        why = f"PyAV reads {len(files.tracks)} audio tracks, ffprobe {info.audio_streams}"
        return why + ffmpeg, False
    for t in files.tracks:
        n = t.number + 1
        if t.flag == TOO_LONG:
            return f"audio track {n} came out longer than the recording{ffmpeg}", True
        if t.error_count and not (clips and decode_errors_only(t)):
            if t.flag == "undecodable":
                return f"audio track {n} could not be decoded{ffmpeg}", True
            if any(m.startswith(CHANGED) for _, m in t.errors):  # nothing failed to decode
                why = f"the sound of audio track {n} changes its sample rate or channel layout"
                return f"{why} during the recording{ffmpeg}", False
            why = f"{t.error_count} packet(s) of audio track {n} did not decode{ffmpeg}"
            if decode_errors_only(t) and _unusable(files, info, clips=True)[0] is None:
                why += ", but a flat clip export can take it from the sound files"
            return why, False
    shift = files.origin - info.fstart
    if abs(shift) > MAX_SHIFT_S:
        return f"its sound starts {shift:+.3f} s off the container's start time{ffmpeg}", False
    if not files.read.get("timeline") and not ts_clock(info):
        found = timing.TimingMap.from_json(cache.load_json(files.folder.parent / timing.MAP_FILE))
        if found is None:
            return f"its timing map is missing{ffmpeg}", False
        if any(s.jumps for s in found.streams):
            return f"its timestamps jump, which ffmpeg keeps in this container{ffmpeg}", False
    return None, False


def decode_errors_only(track: SoundTrack) -> bool:
    """Whether every error of ``track`` is a packet that did not decode, as its sidecar lists
    them (all of them, else it cannot be told; none for a track without a file is needed): its
    file has silence where it failed and the rest on its place. A frame left out as the sound
    changed rate or channels (:data:`CHANGED`) is sound the file does not hold."""
    if track.file is None:
        return True
    listed = len(track.errors) == track.error_count
    return listed and not any(m.startswith(CHANGED) for _, m in track.errors)


def made_from(record: Any, files: SoundFiles) -> bool:
    """Whether the analysis WAV's record (:data:`MIX_RECORD`) says it was made from ``files``:
    of this :data:`VERSION` and :data:`MIX_VERSION`, read from the same file (the stream copy or
    not, its size)."""
    return (
        isinstance(record, dict)
        and record.get("sound") == VERSION
        and record.get("mix") == MIX_VERSION
        and record.get("read") == files.read
    )


def mix_made(clocked: Clocked) -> bool:
    """Whether the analysis WAV of the source of ``clocked`` was made from its files."""
    return made_from(cache.load_json(clocked.files.folder.parent / MIX_RECORD), clocked.files)


def for_windows(src: Path, info: MediaInfo | None = None) -> Clocked | None:
    """:func:`usable`, for the short windows and the track comparison: only when the analysis
    WAV of ``src`` was made from the files, or is not made yet (``analyze`` makes it from them
    next), so a source's windows and its WAV always come from one reader."""
    clocked = usable(src, info)
    if clocked is None:
        return None
    wav = clocked.files.folder.parent / "audio16k.wav"
    return clocked if not wav.exists() or mix_made(clocked) else None


def pcm16(x: np.ndarray) -> np.ndarray:
    """Float samples as 16-bit PCM, rounded and clipped as ffmpeg converts them."""
    return np.clip(np.rint(x * 32768.0), -32768, 32767).astype("<i2")


def write_mix(
    clocked: Clocked,
    numbers: Sequence[int],
    dst: Path,
    *,
    duration: float | None = None,
    rate: int = MIX_RATE,
) -> float:
    """Write the sum of the tracks ``numbers`` of ``clocked`` to ``dst``: a 16-bit mono WAV at
    ``rate`` on ffmpeg's clock, from its 0 for as long as the last resampler makes it (at most
    ``duration``), with silence where a track has no sound, as
    :func:`cutpoint.ffmpeg_utils.extract_audio` makes it, to the sample. One track is made mono
    and resampled by one resampler for the whole file (:class:`_Mono`); several are each made
    mono at the rate of the first, summed in their order and the sum resampled by one
    (:class:`_Sum`), as ffmpeg's ``amix`` does; the last resampler makes the 16-bit samples,
    clipped, from frames of :data:`FRAME` samples as ffmpeg's are.
    Written to a temp file (:func:`~cutpoint.ffmpeg_utils.unique_tmp`, its growth can be
    watched) moved in place once complete. Returns the length written (s)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    sweep_tmp(dst)
    tmp = unique_tmp(dst)
    blocks = mix_blocks(clocked, numbers, rate, duration=duration)
    n = 0
    try:
        with wave.open(str(tmp), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            for block in blocks:
                w.writeframes(block.tobytes())
                n += len(block)
        tmp.replace(dst)
    except BaseException:
        with contextlib.suppress(OSError):  # still open (Windows, right after Ctrl+C)
            tmp.unlink(missing_ok=True)
        raise
    finally:
        blocks.close()
    return n / rate


def mix_blocks(
    clocked: Clocked, numbers: Sequence[int], rate: int, *, duration: float | None = None
) -> Generator[np.ndarray]:
    """The samples :func:`write_mix` writes, as 16-bit (``<i2``) blocks of :data:`BLOCK_S`
    (the last shorter), in order. The block size is part of the result: the mono reads and the
    last resampler are asked for these blocks and give it frames of :data:`FRAME` samples, whose
    16-bit conversion rounds differently on ARM otherwise; keep it as it is. Closing the
    iterator closes the files it reads."""
    live = [clocked.files.tracks[i] for i in clocked.live(numbers)]
    cap = None if duration is None else max(round(duration * rate), 0)
    if len(live) > 1:  # at the first one's rate, which ffmpeg's filters agree on for the sum
        at = live[0].rate
        monos = [_Sum([_Mono(t, clocked.shift, at, 0.0) for t in live], rate, pcm=True)]
    else:
        monos = [_Mono(t, clocked.shift, rate, 0.0, pcm=True, clock=True) for t in live]
    n = 0
    try:
        step = round(BLOCK_S * rate)
        for m in monos:  # one: as long as its resampler makes it, as ffmpeg's
            while cap is None or n < cap:
                hi = n + step if cap is None else min(n + step, cap)
                mix = m.take(n, hi)
                last = m.end()
                if last is not None and last < hi:
                    mix = mix[: max(last - n, 0)]
                yield mix.astype("<i2")
                n += len(mix)
                if last is not None and last <= n:
                    break
    finally:
        for m in monos:
            m.close()


def read_window(
    clocked: Clocked, numbers: Sequence[int], t0: float, duration: float, rate: int
) -> np.ndarray:
    """``duration`` s of each of the tracks ``numbers`` of ``clocked`` from ``t0`` on ffmpeg's
    clock, mono at ``rate`` as :func:`write_mix` makes them: float32 ``(tracks, samples)``, 0
    before a track's start, after its end and for a track without a file. Reads only the
    samples of the window (a window after a track's end reads nothing of it)."""
    n = max(round(duration * rate), 0)
    rows = np.zeros((len(numbers), n), np.float32)
    for row, i in enumerate(numbers):
        t = clocked.files.tracks[i]
        if t.file is None:
            continue
        mono = _Mono(t, clocked.shift, rate, t0)
        try:
            rows[row] = mono.take(0, n)
        finally:
            mono.close()
    return rows


@dataclass(frozen=True)
class Span:
    """The sound one track's file has in a range of ffmpeg's clock (:func:`span`): its samples
    ``first`` to ``end`` (``end`` not included; sample 0 is the file's first), which start
    ``lead`` samples after the range does (a track whose sound starts in it), all at ``rate``."""

    track: int  # ffmpeg's 0:a:<track>
    file: Path
    rate: int
    first: int
    end: int
    lead: int

    @property
    def length(self) -> int:
        """Samples from the range's start to the end of its sound."""
        return self.lead + self.end - self.first


def span(clocked: Clocked, track: int, t0: float, t1: float) -> Span | None:
    """The samples of track ``track`` of ``clocked`` (:func:`usable` of a source) from ``t0`` to
    ``t1`` (s) on ffmpeg's clock (``-ss``, from the container's start time), placed as
    :func:`read_window` places them; None when the track has no sound there: no file, or the
    range is before its start or after its end. Silence inside the file (a pause) counts as
    sound: the file has its samples."""
    t = clocked.files.tracks[track]
    if t.file is None or not t.rate:
        return None
    zero = _first(t, clocked.shift)  # the file's sample 0, in samples of ffmpeg's clock
    first = round(t0 * t.rate) - zero
    end = min(round(t1 * t.rate) - zero, t.samples)
    lead = max(-first, 0)
    first = max(first, 0)
    if end <= first:
        return None
    return Span(track, t.file, t.rate, first, end, lead)


# Errors of a track this close (s) to each other are one damaged stretch (:func:`trouble`, for
# the warning's wording); the silence written for them (a gap) starts within DAMAGE_NEAR_S of them
DAMAGE_JOIN_S = 1.0
DAMAGE_NEAR_S = 0.1
# Two gaps of a track this close (in its samples) are one stretch of silence: they abut (the
# sidecar rounds times to the microsecond); any sound between them keeps them apart
ABUT_SAMPLES = 2


@dataclass(frozen=True)
class Trouble:
    """Where a track's sound is not the recording's, on the recording's clock (s, ``(start,
    end)``): ``damaged`` where its packets did not decode (from its first error to its last one
    or the end of the silence written for them; from -inf to inf for a track of which none
    decodes), ``gaps`` where it has no packets but more sound after (silence added:
    :attr:`SoundTrack.gaps`; not the silence of a damaged stretch), ``silence`` where its file
    has silence written in place of sound: the gaps and the silence of the damaged stretches,
    not the sound decoded between errors. Abutting ones (:data:`ABUT_SAMPLES`) are joined."""

    damaged: tuple[tuple[float, float], ...]
    gaps: tuple[tuple[float, float], ...]
    silence: tuple[tuple[float, float], ...] = ()


def trouble(track: SoundTrack) -> Trouble:
    """The damaged stretches and the gaps of ``track``, from its listed errors and gaps (all of
    them where :func:`for_clips` uses its file). A stretch runs from its first error to its last
    one, or to the end of the silence written for them when longer."""
    if track.file is None:
        return Trouble(((-math.inf, math.inf),) if track.error_count else (), (), ())
    spans: list[list[float]] = []
    for t in sorted(t for t, _ in track.errors):
        if spans and t - spans[-1][1] <= DAMAGE_JOIN_S:
            spans[-1][1] = max(spans[-1][1], t)
        else:
            spans.append([t, t])
    gaps: list[tuple[float, float]] = []
    silence: list[tuple[float, float]] = []
    for g, s in track.gaps:
        if s <= 0:  # samples dropped: no sound is missing (and nothing joins two gaps)
            continue
        silence.append((g, g + s))
        near = next((d for d in spans if d[0] - DAMAGE_NEAR_S <= g <= d[1] + DAMAGE_NEAR_S), None)
        if near is not None:
            near[1] = max(near[1], g + s)
        else:
            gaps.append((g, g + s))
    tol = ABUT_SAMPLES / track.rate if track.rate else 0.0
    return Trouble(
        tuple((a, b) for a, b in spans), tuple(_joined(gaps, tol)), tuple(_joined(silence, tol))
    )


def _joined(spans: Iterable[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    """``spans`` in order, those that overlap or are at most ``tol`` apart joined."""
    out: list[list[float]] = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1] + tol:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(lo, hi) for lo, hi in out]


def channel_mask(track: SoundTrack) -> int:
    """The speaker mask in the header of the file of ``track`` (0: the channels have no names
    the WAV format knows, and a reader guesses their layout).

    Raises:
        OSError: When the file cannot be read.
    """
    assert track.file is not None
    with track.file.open("rb") as f:
        f.seek(_MASK_AT)
        return int(struct.unpack("<I", f.read(4))[0])


def _first(track: SoundTrack, shift: float) -> int:
    """Where the first sample of ``track`` is on ffmpeg's clock, in its samples."""
    return track.start_sample + round(shift * track.rate)


def _placed(track: SoundTrack, shift: float, rate: int) -> tuple[int, int]:
    """``(output sample, file sample)`` where a read of ``track`` from ffmpeg's 0 at ``rate``
    starts its resampler, so its samples are AUDIO_CLOCK's: a track whose first sample is up
    to :data:`MIN_COMP_S` off 0 starts at 0 (ffmpeg leaves it there); an earlier one starts on
    its first sample, the output before 0 dropped; a later one after whole samples of silence
    from 0, as ffmpeg inserts them, the resampler started on a sample of ffmpeg's (an output
    sample on a whole input sample) :data:`LEAD_S` or more before the sound, or at 0."""
    first = _first(track, shift)
    if abs(first) / track.rate <= MIN_COMP_S:
        return 0, 0
    if first < 0:
        return -(-first * rate // track.rate), 0
    grid = rate // math.gcd(rate, track.rate)
    at = max(math.floor((first / track.rate - LEAD_S) * rate) // grid * grid, 0)
    return at, at * track.rate // rate - first


_CLOCK: dict[str, str] = {
    k: v
    for k, _, v in (o.partition("=") for o in AUDIO_CLOCK.removeprefix("aresample=").split(":"))
}


class _Mono:
    """Track ``track`` as mono samples at ``rate`` on ffmpeg's clock, its sample 0 at ``t0``
    (s): :meth:`take` hands them out in order. It reads the track's file from shortly before
    its sound starts (or ``t0``) to its end, and nothing else; one resampler makes the mono
    downmix and the rate for the whole read, as ffmpeg's ``-ac 1`` for 16-bit output makes
    them (a stereo track: the mean of its channels). A sample ``k`` is the file's at time
    ``t0 + k / rate - shift``, to half an input sample. ``pcm``: 16-bit samples, its
    resampler given frames of :data:`FRAME` samples; ``clock``: from ffmpeg's 0, placed by its
    resampler as :data:`~cutpoint.ffmpeg_utils.AUDIO_CLOCK` places it, from its frames' times."""

    piece_s = BLOCK_S  # the most it reads at a time (s)

    def __init__(
        self,
        track: SoundTrack,
        shift: float,
        rate: int,
        t0: float,
        *,
        pcm: bool = False,
        clock: bool = False,
    ) -> None:
        self.track = track
        self.rate = rate
        self.pcm = pcm  # 16-bit samples (held as floats) its resampler converts, as ffmpeg's
        self.f: BinaryIO | None = None
        self.resampler: AudioResampler | None = None
        self.layout = "mono"
        # from ffmpeg's 0 by its resampler, as AUDIO_CLOCK: its frames timed on that clock
        self.first = _first(track, shift) if clock else None
        if self.first is not None:
            self.at, self.next = 0, 0
        elif t0 == 0:  # from ffmpeg's 0: placed as ffmpeg places it
            self.at, self.next = _placed(track, shift, rate)
        else:  # the first output sample made, LEAD_S before its sound or the read
            self.at = math.floor((max(track.start + shift, t0) - t0 - LEAD_S) * rate)
            x = (t0 + self.at / rate - shift) * track.rate - track.start_sample
            self.next = round(x)  # the next sample of the file to read (negative: before it)
        self.buf = np.zeros(0, np.float32)  # made, not handed out: the first at ``self.at``
        self.flushed = not track.samples

    def take(self, lo: int, hi: int) -> np.ndarray:
        """Samples ``lo`` to ``hi`` (``lo`` at least the ``hi`` of the call before)."""
        out = np.zeros(max(hi - lo, 0), np.float32)
        while not self.flushed and self.at + len(self.buf) < hi:
            self._feed(hi - self.at - len(self.buf))
        a, b = max(lo, self.at), min(hi, self.at + len(self.buf))
        if b > a:
            out[a - lo : b - lo] = self.buf[a - self.at : b - self.at]
        done = min(max(hi - self.at, 0), len(self.buf))
        self.buf, self.at = self.buf[done:], self.at + done
        return out

    def end(self) -> int | None:
        """Where its samples end (None: not known yet, after the last :meth:`take`)."""
        return self.at + len(self.buf) if self.flushed else None

    def close(self) -> None:
        if self.f is not None:
            self.f.close()
            self.f = None

    def _feed(self, want: int) -> None:
        """Read and convert enough of the file for about ``want`` more samples."""
        t = self.track
        if self.next >= t.samples:
            self._push(None)
            return
        m = math.ceil(want * t.rate / self.rate) + 64
        m = max(1, min(self._frames(m), t.samples - self.next))
        self._push(self._read(self.next, m))
        self.next += m

    def _frames(self, m: int) -> int:
        """``m`` capped at :attr:`piece_s`; for 16-bit samples, to the end of a :data:`FRAME`."""
        m = min(m, round(self.piece_s * self.track.rate))
        if self.pcm:
            m = max(-(-(self.next + m) // FRAME), 1) * FRAME - self.next
        return m

    def _read(self, lo: int, m: int) -> np.ndarray:
        """Samples ``lo`` to ``lo + m`` of the file, ``(m, channels)``; 0 before its first."""
        t = self.track
        channels = max(t.channels, 1)
        out = np.zeros((m, channels), np.float32)
        a, b = max(lo, 0), min(lo + m, t.samples)
        if b > a:
            if self.f is None:
                assert t.file is not None
                self.f = t.file.open("rb")
            self.f.seek(_HEADER + 4 * channels * a)
            got = np.fromfile(self.f, "<f4", (b - a) * channels)
            out[a - lo : a - lo + len(got) // channels] = got.reshape(-1, channels)
        return out

    def _push(self, data: np.ndarray | None) -> None:
        """Convert ``data`` (None: the end, what the resampler holds) and keep it."""
        t = self.track
        if data is not None and data.shape[1] == 1 and t.rate == self.rate and not self.pcm:
            self.buf = np.concatenate([self.buf, data[:, 0]])
            return
        if data is None and self.resampler is None:
            self.flushed = True
            return
        import av  # noqa: PLC0415

        if self.resampler is None:
            self._start()
        assert self.resampler is not None
        if data is None:
            self.flushed = True
            pieces: list[np.ndarray | None] = [None]
        else:
            if self.layout == "mono" and data.shape[1] > 1:
                data = data.mean(axis=1, keepdims=True)  # a layout PyAV has no name for
            cut = max(self.next // FRAME + 1, 1) * FRAME - self.next  # zeros before 0: in one
            pieces = list(np.split(data, range(cut, len(data), FRAME))) if self.pcm else [data]
        made = [self.buf]
        at = self.next
        for piece in pieces:
            frame = None
            if piece is not None:
                frame = av.AudioFrame.from_ndarray(
                    np.ascontiguousarray(piece, np.float32).reshape(1, -1), "flt", self.layout
                )
                frame.sample_rate = t.rate
                if self.first is not None:
                    frame.pts, frame.time_base = self.first + at, Fraction(1, t.rate)
                at += len(piece)
            made += [f.to_ndarray().reshape(-1) for f in self.resampler.resample(frame)]
        self.buf = np.concatenate(made).astype(np.float32, copy=False)

    def _start(self) -> None:
        """Make the resampler, for the layout of the track's file: its downmix scaled as for
        16-bit output (``rematrix_maxval=1``, as ffmpeg's ``-ac 1`` is), in float."""
        import av  # noqa: PLC0415

        t = self.track
        if t.channels > 1:
            try:
                if av.AudioLayout(t.layout).nb_channels == t.channels:
                    self.layout = t.layout
            except (ValueError, TypeError):
                pass
        self.resampler = av.AudioResampler(
            format="s16" if self.pcm else "flt",
            layout="mono",
            rate=self.rate,
            options={"rematrix_maxval": "1"} | (_CLOCK if self.first is not None else {}),
        )


class _Sum(_Mono):
    """The sum of ``monos`` (:class:`_Mono` of one rate from ffmpeg's 0) resampled to ``rate``
    by one resampler from its first sample: ffmpeg's mix of several tracks (each made mono at
    the first one's rate, ``amix`` adding them in their order, then one resampler), to the
    sample. As long as the longest of them, the first one sample longer (``MIX_FIRST_PAD``)."""

    piece_s = 1.0  # so each track's mono at that rate is held this long at most

    def __init__(self, monos: Sequence[_Mono], rate: int, *, pcm: bool = False) -> None:
        # its length is known once the monos have ended (:meth:`_feed`); 1 not to start ended
        mixed = SoundTrack(-1, -1, "", None, None, monos[0].rate, 1, "mono", 0, 1)
        super().__init__(mixed, 0.0, rate, 0.0, pcm=pcm)
        self.monos = monos
        self.last: int | None = None  # the sum's length, once known

    def close(self) -> None:
        for m in self.monos:
            m.close()

    def _feed(self, want: int) -> None:
        if self.last is not None and self.next >= self.last:
            self._push(None)
            return
        lo = self.next
        m = math.ceil(want * self.track.rate / self.rate) + 64
        m = max(1, self._frames(m))
        out = np.zeros((m, 1), np.float32)
        ends = []
        for mono in self.monos:
            out[:, 0] += mono.take(lo, lo + m)
            ends.append(mono.end())
        if self.last is None and all(e is not None for e in ends):
            self.last = max(e + (k == 0) for k, e in enumerate(ends) if e is not None)
        if self.last is not None:
            out = out[: max(min(m, self.last - lo), 0)]
        self._push(out if len(out) else None)
        self.next += len(out)
