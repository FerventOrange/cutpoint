"""One sound file per audio track of a recording, on the recording's clock (#1978, step 2).

Off unless ``CUTPOINT_SOUND_FILES=1``; nothing reads the files yet. They are made in one PyAV
pass over the packets (:func:`cutpoint.timing.walk`), which also writes the timing map when it
is missing, and cached in the source's cache folder::

    sound/track-<N>.wav   one per audio track N (ffmpeg's 0:a:N): 32-bit float WAV, RF64 when
                          over 4 GB, at the track's own rate and channel layout
    sound/sound.json      what the files hold (:class:`SoundFiles`); written last

The clock: a time ``t`` is ``pts - origin``, with the jumps of the stream's timestamps taken out
as the timing map finds them; ``origin`` is the earliest start of a picture or sound stream. A
source with a stream copy (:mod:`cutpoint.tsrepair`) is read from that copy. A track that starts
late has no leading silence: its first sample is at ``start_sample`` (in the sidecar). Where a
track has no sound (a pause, or packets that could not be decoded) the file has silence; a frame
more than :data:`HARD_S` off its place is moved there (silence added, or samples dropped), less
runs on, as ffmpeg's ``aresample=async=1:min_hard_comp=0.02`` does (``AUDIO_CLOCK``). A track
without packets, or none that decode, gets no file; the sidecar says why.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import struct
import time
from collections import deque
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np

from cutpoint import cache, folders, paths, stage, timing
from cutpoint.config import remap_source
from cutpoint.errors import FolderBusyError
from cutpoint.ffmpeg_utils import unique_tmp

if TYPE_CHECKING:
    from av.audio.frame import AudioFrame
    from av.audio.stream import AudioStream
    from av.packet import Packet

logger = logging.getLogger(__name__)

VERSION = 1
FOLDER = "sound"  # in the source's cache folder (offset 0)
SIDECAR = "sound.json"
HARD_S = 0.02  # a frame this far off its place is moved there (AUDIO_CLOCK's min_hard_comp)
FREE_FACTOR = 1.05  # free space the files need, times their expected size
LOCK_WAIT_S = 3600.0  # how long to wait for another run making the same files
LISTED = 1000  # gaps and errors listed per track at most (all are counted)
_RECENT = 32  # packets remembered to give a decoded frame its packet's clock jump

# WAVE_FORMAT_EXTENSIBLE, 32-bit IEEE float; a JUNK chunk keeps room for RF64's ds64
_FLOAT_GUID = bytes.fromhex("0300000000001000800000aa00389b71")
_HEADER = 12 + 36 + 48 + 12 + 8  # RIFF, JUNK or ds64, fmt, fact, the data chunk's header
_SPEAKERS = ("FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC", "BC", "SL", "SR", "TC", "TFL",
             "TFC", "TFR", "TBL", "TBC", "TBR")  # fmt: skip
_SCALE = {"s16": 2.0**15, "s32": 2.0**31, "s64": 2.0**63}


def enabled() -> bool:
    """Whether ``CUTPOINT_SOUND_FILES=1`` asks for the sound files."""
    return paths.env("SOUND_FILES") == "1"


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
    recording or its staged copy) and what identifies that read."""
    io = str(remap_source(src))
    path = Path(stage.staged_path(io))
    return path, {"timeline": stage.timeline_copy(io) is not None, "size": path.stat().st_size}


def load(src: Path) -> SoundFiles | None:
    """The sound files of ``src`` when they are there and count for the file read now (the
    stream copy or not, its size, every file complete), else None."""
    folder = cache.source_dir(src, create=False) / FOLDER
    found = SoundFiles.from_json(folder, cache.load_json(folder / SIDECAR))
    if found is None:
        return None
    try:
        if found.read != _read_file(src)[1]:
            return None
        for t in found.tracks:
            if t.file is not None and t.file.stat().st_size != _HEADER + 4 * t.channels * t.samples:
                return None
    except OSError:
        return None
    return found


def ensure(src: Path) -> SoundFiles | None:
    """The sound files of ``src`` (offset 0 only), made when missing or out of date; None when
    they cannot be made (a WARNING says why: the file cannot be read, too little free space).

    One run at a time makes them (a lock beside the folder); another waits and uses its files.
    """
    found = load(src)
    if found is not None:
        return found
    import av  # noqa: PLC0415 - loads the ffmpeg libraries
    from av.error import FFmpegError as AVError  # noqa: PLC0415

    cdir = cache.source_dir(src)
    try:
        with _lock(cdir, src):
            found = load(src)  # made by the run this one waited for
            return found if found is not None else _make(src, cdir, av.library_versions)
    except (AVError, OSError, FolderBusyError) as err:
        logger.warning("%s: no sound files made (%s)", src.name, err)
        return None


@contextlib.contextmanager
def _lock(cdir: Path, src: Path) -> Iterator[None]:
    """Hold the lock of ``cdir``'s sound folder, waiting for another run that holds it."""
    held = ExitStack()
    waiting = False
    deadline = time.monotonic() + LOCK_WAIT_S
    while True:
        try:
            held.enter_context(folders.swap_lock(cdir / FOLDER))
            break
        except FolderBusyError:
            if time.monotonic() >= deadline:
                raise
            if not waiting:
                waiting = True
                logger.info("%s: waiting for another run to finish its sound files", src.name)
            time.sleep(0.2)
    with held:
        yield


def _make(src: Path, cdir: Path, versions: dict[str, tuple[int, ...]]) -> SoundFiles | None:
    """:func:`ensure` holding the lock: read every packet once and write the files."""
    import av  # noqa: PLC0415

    path, read = _read_file(src)
    folder = cdir / FOLDER
    with folders.output_dir(folder):
        (folder / SIDECAR).unlink(missing_ok=True)  # the old files no longer count
        for old in folder.glob("*.tmp.wav"):  # of a run killed meanwhile: this one holds the lock
            old.unlink()
        known = timing.TimingMap.from_json(cache.load_json(cdir / timing.MAP_FILE))
        writers: dict[int, _Writer] = {}
        try:
            with av.open(str(path)) as media:
                seconds = known.plays_s if known is not None else (media.duration or 0) / 1e6
                if not _room(src, folder, media.streams.audio, seconds):
                    return None
                for n, stream in enumerate(media.streams.audio):
                    writers[stream.index] = _Writer(n, stream, folder)
                found = _pass(src, path, media, writers)
                for w in writers.values():
                    w.close()
            origin = min((s.start for s in found.streams), default=0.0)
            tracks = tuple(w.finish(origin) for w in writers.values())
        finally:
            for w in writers.values():
                w.discard()
    libav = {"pyav": av.__version__} | {k: ".".join(map(str, v)) for k, v in versions.items()}
    files = SoundFiles(folder, origin, found.plays_s, tracks, read, libav)
    if not read["timeline"] and known is None:
        cache.save_json(cdir / timing.MAP_FILE, found.to_json())
    for old in folder.glob("track-*.wav"):
        if old not in {t.file for t in tracks}:
            old.unlink()
    cache.save_json(folder / SIDECAR, files.to_json())
    return files


def _room(src: Path, folder: Path, streams: Any, seconds: float) -> bool:
    """Whether ``folder`` has room for the files of ``streams`` (``seconds``: how long the
    recording plays); a WARNING when not."""
    rate = sum(
        4 * (s.codec_context.sample_rate or 48000) * (s.codec_context.channels or 2)
        for s in streams
    )
    need = round(FREE_FACTOR * rate * seconds)
    free = shutil.disk_usage(folder).free
    if free >= need:
        return True
    logger.warning(
        "%s: no sound files made: too little free space in %s (%.1f GB free, %.1f GB needed)",
        src.name,
        folder.parent,
        free / 1e9,
        need / 1e9,
    )
    return False


def _pass(src: Path, path: Path, media: Any, writers: dict[int, _Writer]) -> timing.TimingMap:
    """Read every packet of ``media`` (at ``path``) once, feed the sound ones to ``writers``
    and return the timing map."""
    size = max(path.stat().st_size, 1)
    pos = 0
    t0 = logged = time.monotonic()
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
                logger.info("  sound files of %s: %d%% (%.0fs elapsed)", src.name, pct, now - t0)
        writer = writers.get(packet.stream_index)
        if writer is not None and packet.size:
            writer.feed(packet, offset)


class _Writer:
    """Decodes one audio track and writes its samples, in place, to a temp WAV."""

    def __init__(self, number: int, stream: AudioStream, folder: Path) -> None:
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
        flag = "empty" if not self.packets else None if self.first is not None else "undecodable"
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
            self._error(at, f"the sound changed to {frame.sample_rate} Hz {frame.layout.name}")
            return
        data = _samples(frame)
        if at is not None:
            off = at - self._here()
            if off > HARD_S:
                self._gap(off)
                self._silence(round(off * self.rate))
            elif off < -HARD_S:
                drop = round(-off * self.rate)
                self._gap(-drop / self.rate)
                data = data[drop:]
        self._write(data)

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
        if len(data) and self.out is not None:
            self.out.write(np.ascontiguousarray(data, "<f4").tobytes())
            self.samples += len(data)


def _samples(frame: AudioFrame) -> np.ndarray:
    """The samples of ``frame`` as float32 ``(samples, channels)`` in -1..1."""
    arr = frame.to_ndarray()
    fmt = frame.format
    arr = arr.T if fmt.is_planar else arr.reshape(-1, frame.layout.nb_channels)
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
