"""The timing map of a recording: where each picture and sound stream starts and ends, and where
its timestamps jump (#1978).

The map is read once from the recording's packets with PyAV, without decoding, and cached per
source as ``timing.json``. PyAV brings its own ffmpeg libraries, so the map is the same whichever
ffmpeg is installed. All times are seconds on the recording's own clock, as its packets carry
them: an MPEG-TS usually starts at 1.4 or more, and after a jump the clock has another offset.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Generator, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cutpoint import cache, stage
from cutpoint.config import remap_source
from cutpoint.errors import FFmpegError

if TYPE_CHECKING:
    from av.container import InputContainer
    from av.packet import Packet

logger = logging.getLogger(__name__)

VERSION = 1
MAP_FILE = "timing.json"  # in the source's cache folder
# What counts as a jump: the steps ffmpeg corrects when it reads an MPEG-TS/PS. A smaller gap
# ahead is a pause, which ffmpeg keeps.
BACK_S = 0.1
AHEAD_S = 10.0
PROGRESS_S = 10.0  # a scan logs its progress at most this often


@dataclass(frozen=True)
class Jump:
    """A place where the timestamps of a stream jump: its packets up to ``before`` (the end of
    the last one) are followed by one at ``after`` (decoding times, as ffmpeg compares them)."""

    before: float
    after: float

    @property
    def size(self) -> float:
        """How far the clock jumps (s); negative: back."""
        return self.after - self.before


@dataclass(frozen=True)
class StreamTiming:
    """One picture or sound stream: ``start`` is its first time, on the clock before its first
    jump; ``end`` its last, on the clock after its last jump."""

    index: int  # among the file's streams
    kind: str  # "video" or "audio"
    start: float
    end: float
    jumps: tuple[Jump, ...] = ()

    @property
    def jumped(self) -> float:
        """The sum of its jumps (s), those back negative."""
        return sum(j.size for j in self.jumps)

    def to_json(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "kind": self.kind,
            "start": round(self.start, 6),
            "end": round(self.end, 6),
            "jumps": [[round(j.before, 6), round(j.after, 6)] for j in self.jumps],
        }


@dataclass(frozen=True)
class TimingMap:
    """The picture and sound streams of a recording that have packets, by index."""

    streams: tuple[StreamTiming, ...]

    @property
    def plays_s(self) -> float:
        """How long the recording plays (s), from its earliest stream to the one that ends last,
        with the jumps taken out."""
        if not self.streams:
            return 0.0
        return max(s.end - s.jumped for s in self.streams) - min(s.start for s in self.streams)

    def to_json(self) -> dict[str, Any]:
        return {"version": VERSION, "streams": [s.to_json() for s in self.streams]}

    @classmethod
    def from_json(cls, data: Any) -> TimingMap | None:
        if not isinstance(data, dict) or data.get("version") != VERSION:
            return None
        try:
            return cls(
                tuple(
                    StreamTiming(
                        int(s["index"]),
                        str(s["kind"]),
                        float(s["start"]),
                        float(s["end"]),
                        tuple(Jump(float(a), float(b)) for a, b in s["jumps"]),
                    )
                    for s in data["streams"]
                )
            )
        except (KeyError, TypeError, ValueError):
            return None


def read(src: Path) -> TimingMap:
    """The timing map of ``src``, cached in its cache folder. A staged copy is read when there
    is one, never the stream copy of :mod:`cutpoint.tsrepair`.

    Raises:
        FFmpegError: When the file cannot be opened or read to its end (nothing is cached).
    """
    found = TimingMap.from_json(cache.load_json(cache.source_dir(src, create=False) / MAP_FILE))
    if found is not None:
        return found
    found = scan(Path(stage.staged_path(str(remap_source(src)), repaired=False)), src.name)
    cache.save_json(cache.source_dir(src) / MAP_FILE, found.to_json())
    return found


@dataclass
class _Track:
    """A stream during the scan. Its run is the part since its last jump."""

    kind: str
    start: float
    run_start: float
    last: float  # the last packet's decoding time
    next: float  # where the packet after it is due
    end: float
    jumps: list[Jump] = field(default_factory=list)
    offset: float = 0.0  # the sum of its jumps so far


def _jumps_ahead(track: _Track, at: float, others: Iterable[_Track]) -> bool:
    """Whether ``track`` going on at ``at`` is a jump of the clock, not a pause of this stream
    alone: more than :data:`AHEAD_S` in which no other stream plays either."""
    if at - track.next <= AHEAD_S:
        return False
    if track.jumps and track.jumps[-1].size < 0 and at >= track.jumps[-1].before - BACK_S:
        return True  # back to the clock it jumped back from: one damaged timestamp
    played = max(
        (min(o.end, at) - max(o.run_start, track.next) for o in others if o is not track),
        default=0.0,
    )
    return at - track.next - max(played, 0.0) > AHEAD_S


def walk(container: InputContainer) -> Generator[tuple[Packet, float], None, TimingMap]:
    """Every packet of ``container`` in file order, with how far its stream's clock has jumped
    so far (s, the sum of its jumps, back negative; 0 for a packet without a time or of a stream
    that is neither picture nor sound): its time minus that is on the clock it started on, with
    the jumps taken out. Returns the timing map once the packets are read.

    Raises:
        av.error.FFmpegError, OSError: When a packet cannot be read.
    """
    tracks: dict[int, _Track] = {}
    for packet in container.demux():
        kind = packet.stream.type
        dts, pts = packet.dts, packet.pts
        ts = dts if pts is None else pts
        track = tracks.get(packet.stream_index)
        if ts is None or kind not in ("video", "audio"):
            yield packet, track.offset if track is not None else 0.0
            continue
        base = float(packet.time_base)
        length = (packet.duration or 0) * base
        shown = ts * base
        if track is None:
            at = shown if dts is None else dts * base
            last = -math.inf if dts is None else at
            tracks[packet.stream_index] = _Track(kind, shown, at, last, at + length, shown + length)
            yield packet, 0.0
            continue
        if dts is None:  # an MKV's first pictures: their decoding time is not known
            track.end = max(track.end, shown + length)
            yield packet, track.offset
            continue
        at = dts * base
        if at < track.last - BACK_S or _jumps_ahead(track, at, tracks.values()):
            track.jumps.append(Jump(track.next, at))
            track.offset += at - track.next
            track.run_start = at
            track.end = -math.inf
        track.end = max(track.end, shown + length)
        if not track.jumps:
            track.start = min(track.start, shown)
        track.last = at
        track.next = at + length
        yield packet, track.offset
    return TimingMap(
        tuple(
            StreamTiming(i, t.kind, t.start, t.end, tuple(t.jumps))
            for i, t in sorted(tracks.items())
        )
    )


def scan(path: Path, name: str) -> TimingMap:
    """Read the timing map from every packet of ``path``; ``name`` is for the log.

    Raises:
        FFmpegError: When the file cannot be opened or read to its end.
    """
    import av  # noqa: PLC0415 - loads the ffmpeg libraries
    from av.error import FFmpegError as AVError  # noqa: PLC0415

    pos = 0
    t0 = logged = time.monotonic()
    try:
        size = path.stat().st_size
        with av.open(str(path)) as media:
            packets = walk(media)
            while True:
                try:
                    packet, _ = next(packets)
                except StopIteration as done:
                    return done.value
                if packet.pos is not None and packet.pos > pos:
                    pos = packet.pos
                    if (now := time.monotonic()) - logged >= PROGRESS_S:
                        logged = now
                        pct = int(pos / size * 100)
                        logger.info("  timing of %s: %d%% (%.0fs elapsed)", name, pct, now - t0)
    except (AVError, OSError) as err:
        raise FFmpegError(f"PyAV could not read the packets of {path}: {err}") from err
