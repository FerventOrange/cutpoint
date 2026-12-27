"""The timing map of a recording: where each picture and sound stream starts and ends, and where
its timestamps jump (#1978).

The map is read once from the recording's packets with PyAV, without decoding, and cached per
source as ``timing.json``. PyAV brings its own ffmpeg libraries, so the map is the same whichever
ffmpeg is installed. All times are seconds on the recording's own clock, as its packets carry
them: an MPEG-TS usually starts at 1.4 or more, and after a jump the clock has another offset.
"""

from __future__ import annotations

import bisect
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

# 2: a time a packet is shown at over AHEAD_S after its decoding time is no stream's end (#2198)
VERSION = 2
MAP_FILE = "timing.json"  # in the source's cache folder
# What counts as a jump: the steps ffmpeg corrects when it reads an MPEG-TS/PS. A smaller gap
# ahead is a pause, which ffmpeg keeps.
BACK_S = 0.1
AHEAD_S = 10.0
PROGRESS_S = 10.0  # a scan logs its progress at most this often
MOV = "mov"  # the MP4/MOV demuxer, as named in libavformat's "mov,mp4,m4a,3gp,3g2,mj2"
# What :func:`from_index` may read of the pictures (their first and last group): the larger of
# the two. 64 MB holds both groups of a 100 Mb/s recording with a keyframe every 2.5 s; a
# share of the file keeps the read small next to the whole file at any size.
ENDS_BYTES = 64_000_000
ENDS_SHARE = 0.05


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
    def from_json(cls, data: Any, *, current: bool = False) -> TimingMap | None:
        """The map stored in ``data``; ``current``: only one of this :data:`VERSION` (:func:`read`
        reads an older one again). An older one differs only for a recording with a packet
        shown over :data:`AHEAD_S` after it is decoded (#2198); the sound files take it as they
        were made with it."""
        versions = (VERSION,) if current else (1, VERSION)
        if not isinstance(data, dict) or data.get("version") not in versions:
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
    is one, never the stream copy of :mod:`cutpoint.tsrepair`. A map of an older version is
    read again.

    Raises:
        FFmpegError: When the file cannot be opened or read to its end (nothing is cached).
    """
    found = cache.load_json(cache.source_dir(src, create=False) / MAP_FILE)
    found = TimingMap.from_json(found, current=True)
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


def _until(shown: float, at: float, length: float) -> float:
    """Where a packet shown at ``shown`` and decoded at ``at`` ends, as its stream's end counts
    it. A picture shown over :data:`AHEAD_S` after it is decoded is not one put back a few frames
    but one stamped from elsewhere, as a demuxer stamps the last reference picture before a join
    from a picture after it (#2198): its decoding time stands for it, so that it does not seem
    to play over the join."""
    return (at if shown - at > AHEAD_S else shown) + length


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
            end = _until(shown, at, length)
            tracks[packet.stream_index] = _Track(kind, shown, at, last, at + length, end)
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
        track.end = max(track.end, _until(shown, at, length))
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


def from_index(path: Path, media: InputContainer) -> tuple[dict[int, StreamTiming] | None, str]:
    """The timing of the picture streams of the MP4/MOV ``media`` (opened from ``path``) as
    :func:`walk` finds it, without reading the pictures between their first and last group (of
    pictures, from one keyframe to the next): or None and why its packets must all be read.

    The file's index (its ``moov``) gives every packet's decoding time, so it says where
    :func:`walk` would find a jump: nowhere when each index goes on in time by at most
    :data:`AHEAD_S` (sound included: then no pause of a sound stream asks the picture whether
    it played meanwhile). Not in the index: the presentation times, of which :func:`walk` takes
    a picture stream's start (the earliest) and end (the latest, plus the picture's length; see
    :func:`_until`).
    Those are read from the packets of its first and its last group, at most
    :data:`ENDS_BYTES` or :data:`ENDS_SHARE` of the file in all. A fragmented MP4 (no full
    index), an edit list that leaves pictures out, an index past the end of the file (a cut
    one) or anything unexpected in those reads: None."""
    if MOV not in media.format.name.split(","):
        return None, f"its container ({media.format.name}) is read whole"
    videos = [s.index for s in media.streams if s.type == "video"]
    if not videos:
        return None, "it has no picture"
    size = path.stat().st_size
    for stream in media.streams:
        if stream.type in ("video", "audio") and (why := _index_doubt(stream, size)):
            return None, f"stream {stream.index}: {why}"
    budget = max(ENDS_BYTES, round(ENDS_SHARE * size))
    found: dict[int, StreamTiming] = {}
    for index in videos:
        got = _ends(path, index, budget)
        if isinstance(got, str):
            return None, f"stream {index}: {got}"
        found[index], used = got
        budget -= used
    return found, ""


def _index_doubt(stream: Any, size: int) -> str:
    """Why the index of ``stream`` (of a file of ``size`` bytes) cannot stand for its packets
    ("": it can).

    The packets of an MP4/MOV are its index entries, so the index of a sound stream needs no
    count: its ``frames`` counts samples, not entries, when the sound is PCM. A picture
    stream's count tells a fragmented MP4 (no full index), whose streams are fragmented alike.
    A sound index that ends over :data:`AHEAD_S` before the stream does could hide a pause."""
    entries = stream.index_entries
    if not len(entries) or (stream.type == "video" and len(entries) != stream.frames):
        return f"its index has {len(entries)} entries for {stream.frames} packets"
    base = float(stream.time_base)
    if (
        stream.type == "audio"
        and stream.start_time is not None
        and stream.duration
        and (stream.start_time + stream.duration - entries[len(entries) - 1].timestamp) * base
        > AHEAD_S
    ):
        return f"its index ends over {AHEAD_S:g} s before the stream does"
    last = None
    for e in entries:
        if e.pos + e.size > size:
            return "its index points past the end of the file"
        if stream.type == "video" and e.is_discard:
            return "its edit list leaves pictures out"
        if last is not None:
            if e.timestamp < last:
                return "its decoding times go back"
            if (e.timestamp - last) * base > AHEAD_S:
                return f"its decoding times leave a gap of over {AHEAD_S:g} s"
        last = e.timestamp
    return ""


def _ends(path: Path, index: int, budget: int) -> tuple[StreamTiming, int] | str:
    """The timing of picture stream ``index`` of ``path`` (an index :func:`_index_doubt`
    accepts) from the packets of its first and last group, and the bytes read; or why not: more
    than ``budget`` bytes, or a read that does not give the packets the index lists."""
    import av  # noqa: PLC0415
    from av.error import FFmpegError as AVError  # noqa: PLC0415
    from av.stream import Discard  # noqa: PLC0415

    try:
        with av.open(str(path)) as media:
            stream = media.streams[index]
            for other in media.streams:
                if other is not stream:
                    other.discard = Discard.all
            entries = stream.index_entries
            times = [e.timestamp for e in entries]
            keys = [i for i, e in enumerate(entries) if e.is_keyframe]
            if not keys:
                return "its index has no keyframe"
            head = keys[1] if len(keys) > 1 else len(times)  # the packets before the second
            tail = keys[-1] if keys[-1] > head else head
            if sum(e.size for e in entries[:head]) + sum(e.size for e in entries[tail:]) > budget:
                return f"its first and last groups of pictures are over {budget / 1e6:.0f} MB"
            ends = _Ends()
            if not ends.read(media.demux(stream), times, 0, head, budget):
                return "its first packets are not the ones its index lists"
            if tail < len(times):
                media.seek(times[tail], stream=stream, backward=True, any_frame=False)
                packets = media.demux(stream)
                if not ends.read(packets, times, None, len(times), budget, tail):
                    return "its last packets are not the ones its index lists"
    except (AVError, OSError) as err:
        return f"its first or last packets could not be read ({err})"
    return StreamTiming(index, "video", ends.start, ends.end), ends.used


@dataclass
class _Ends:
    """The earliest and latest times of the packets :func:`_ends` reads, as :func:`walk` takes
    them."""

    start: float = math.inf
    end: float = -math.inf
    used: int = 0  # bytes read

    def read(
        self,
        packets: Iterable[Packet],
        times: list[int],
        at: int | None,
        until: int,
        budget: int,
        latest: int | None = None,
    ) -> bool:
        """Take ``packets`` (of one stream) up to index entry ``until`` (not included), the
        first being entry ``at`` (None: any at or before ``latest``, as a seek lands); False
        when they are not the entries ``times`` lists, lack a time or go over ``budget``."""
        i = at
        for packet in packets:
            if i is not None and i >= until:
                break
            if packet.dts is None or packet.pts is None:
                return False
            if i is None:
                i = bisect.bisect_left(times, packet.dts)
                if latest is None or i > latest:
                    return False
            if i >= len(times) or packet.dts != times[i]:
                return False
            self.used += packet.size
            if self.used > budget:
                return False
            base = float(packet.time_base)
            shown, length = packet.pts * base, (packet.duration or 0) * base
            self.start = min(self.start, shown)
            self.end = max(self.end, _until(shown, packet.dts * base, length))
            i += 1
        return i is not None and i >= until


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
