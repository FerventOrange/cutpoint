"""Short MPEG-TS parts and their binary joins, the media of the tests on timestamp jumps, and
recordings whose frames show their number (the tests on seeks into them, #2091)."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from cutpoint import ffmpeg_utils
from cutpoint.ffmpeg_utils import find_tool, probe

PART_S = 4  # length of one part (s)


def make_part(
    d: Path,
    name: str,
    *,
    off: float = 0.0,
    audio: bool = True,
    fmt: str = "mpegts",
    tracks: int = 1,
) -> Path:
    """One short part; ``off`` shifts its timestamps (``-output_ts_offset``); ``tracks``
    audio tracks, each a sine of its own pitch."""
    out = d / name
    cmd = [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
           f"testsrc=size=128x96:rate=10:duration={PART_S}"]  # fmt: skip
    for i in range(tracks if audio else 0):
        cmd += ["-f", "lavfi", "-i",
                f"sine=frequency={440 * (i + 1)}:sample_rate=16000:duration={PART_S}"]  # fmt: skip
    cmd += ["-c:v", "mpeg2video" if fmt == "mpeg" else "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        if tracks > 1:
            cmd += ["-map", "0:v", *[a for j in range(tracks) for a in ("-map", f"{j + 1}:a")]]
        cmd += ["-c:a", "mp2" if fmt == "mpeg" else "aac", "-b:a", "32k"]
    cmd += ["-output_ts_offset", str(off), "-f", fmt, str(out)]
    subprocess.run(cmd, check=True)
    return out


def make_recording(
    out: Path,
    video_s: float,
    tracks: Sequence[tuple[float, float | None]],
    *,
    off: float = 0.0,
    channels: int = 1,
    rate: int = 16000,
    codec: str = "mp2",
    quiet: float = 0.0,
    bframes: bool = True,
) -> Path:
    """A recording of ``video_s`` seconds of picture and one sound track per ``(start, end)``,
    each a sine of its own pitch (440 Hz times its number from 1) with ``channels`` at ``rate``
    in ``codec``; its container is the suffix of ``out``; ``off`` shifts its timestamps. A track
    ``(start, None)`` lasts to the end of the picture; ``(0, 0)`` has the whole length with a
    pause from 1 s to 13 s (no packets there). ``quiet``: each track is silent for its first
    seconds (packets of silence, the sine starts after them). ``bframes=False``: a picture
    without B-frames, encoded on one thread so it is the same on every machine (for
    :func:`remux`)."""
    mpg = out.suffix == ".mpg"
    cmd = [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
           f"testsrc=size=128x96:rate=10:duration={video_s}"]  # fmt: skip
    graph = []
    for i, (start, end) in enumerate(tracks):
        pause = "" if end != 0 else "aselect='lt(t,1)+gte(t,13)',"
        pause += f"volume=0:enable='lt(t,{quiet})'," if quiet else ""
        sine = f"sine=frequency={440 * (i + 1)}:sample_rate={rate}"
        cmd += ["-f", "lavfi", "-i", f"{sine}:duration={(end or video_s) - start}"]
        graph.append(f"[{i + 1}:a]{pause}asetpts=PTS+{start}/TB[a{i}]")
    if graph:
        cmd += ["-filter_complex", ";".join(graph)]
    cmd += ["-map", "0:v", *[a for i in range(len(graph)) for a in ("-map", f"[a{i}]")]]
    cmd += ["-c:v", "mpeg2video" if mpg else "libx264", "-pix_fmt", "yuv420p", "-c:a", codec]
    cmd += [] if bframes else ["-bf", "0", "-threads", "1"]
    cmd += ["-ac", str(channels)] if graph else []
    cmd += ["-output_ts_offset", str(off), str(out)]
    subprocess.run(cmd, check=True)
    return out


def damage_timestamps(path: Path, pid: int, nth: int, shift_s: float) -> Path:
    """Move the timestamps of the ``nth`` (from 1) PES packet of ``pid`` in the MPEG-TS ``path``
    by ``shift_s``, as a bit error in them does."""
    data, seen = bytearray(path.read_bytes()), 0
    for p in range(0, len(data) - 187, 188):
        if (data[p + 1] & 0x1F) << 8 | data[p + 2] != pid or not data[p + 1] & 0x40:
            continue  # another stream, or no packet starts here
        i = p + 4 + (1 + data[p + 4] if data[p + 3] & 0x20 else 0)
        seen += 1
        if seen != nth:
            continue
        fields = {2: 1, 3: 2}.get(data[i + 7] >> 6, 0)  # PTS, or PTS and DTS
        for j in range(i + 9, i + 9 + 5 * fields, 5):
            b = data[j : j + 5]
            ts = (b[0] >> 1 & 7) << 30 | b[1] << 22 | (b[2] >> 1) << 15 | b[3] << 7 | b[4] >> 1
            v = (ts + round(shift_s * 90000)) % 2**33
            data[j : j + 5] = bytes([b[0] & 0xF1 | (v >> 30 & 7) << 1, v >> 22 & 255,
                                     (v >> 15 & 127) << 1 | 1, v >> 7 & 255, (v & 127) << 1 | 1])  # fmt: skip
        break
    path.write_bytes(data)
    return path


def fixed_dts(number: int, pts: int | None, dts: int | None, last: dict[int, int]) -> int:
    """The dts a packet of stream ``number`` is muxed with: its own, else its ``pts`` (decode
    order is presentation order in a picture without B-frames, as :func:`remux` requires).
    ``last`` holds the last dts per stream and is updated.

    Raises:
        ValueError: With neither a dts nor a pts, or a dts that does not increase strictly in
            its stream: nothing that would make the muxer guess or refuse reaches it.
    """
    if dts is None:
        if pts is None:
            raise ValueError(f"a packet of stream {number} has neither a dts nor a pts")
        dts = pts
    if number in last and dts <= last[number]:
        raise ValueError(f"stream {number}: dts {dts} does not follow {last[number]}")
    last[number] = dts
    return dts


def remux(src: Path, dst: Path, *, drop: int | None = None, zero: int | None = None) -> Path:
    """``src`` stream-copied to ``dst`` with PyAV: stream ``drop`` (its index in ``src``) keeps
    its track but none of its packets (an empty track), stream ``zero`` has each packet's bytes
    zeroed (an undecodable one).

    Only for a ``src`` made with ``bframes=False`` (a picture whose codec context reports
    B-frames is refused): an H.264 packet can still come out of an MKV without a dts (seen with
    CI's ffmpeg build); it gets its pts as dts (:func:`fixed_dts`), so the muxer never has to
    guess one, which it can reject (EINVAL; once on Windows CI, #1978).
    """
    import av  # noqa: PLC0415 - only the tests that remux load it

    with av.open(str(src)) as inp, av.open(str(dst), "w") as out:
        for s in inp.streams.video:
            if getattr(s.codec_context, "has_b_frames", 0):
                raise ValueError(f"{src.name}: its picture has B-frames; make it bframes=False")
        streams = {s.index: out.add_stream_from_template(s) for s in inp.streams}
        last: dict[int, int] = {}
        for packet in inp.demux():
            number = packet.stream.index
            if not packet.size or number == drop:
                continue
            packet.dts = fixed_dts(number, packet.pts, packet.dts, last)
            if number == zero:
                blank = av.Packet(bytes(packet.size))
                blank.pts, blank.dts, blank.time_base = packet.pts, packet.dts, packet.time_base
                packet = blank
            packet.stream = streams[number]
            out.mux(packet)
    return dst


def join_parts(out: Path, *parts: Path) -> Path:
    out.write_bytes(b"".join(p.read_bytes() for p in parts))
    return out


W, H = 96, 54  # size of a numbered recording
# Each frame shows its number in 12 bars, bit k in bar k (black 0, white 1)
NUMBERED = "geq=lum='255*mod(floor(({n})/pow(2,floor(X*12/W))),2)':cb=128:cr=128"
CLICKS = "aevalsrc='0.9*lt(mod(t-0.25,1),0.003)':s=48000"  # a click at every x.25 s


def numbered(
    out: Path, fps: int, length: float, *gop: str, lead: float = 0.0, first: int = 0
) -> Path:
    """A ``length`` s recording of numbered frames at ``fps`` with a click track, key frames
    only where ``gop`` puts them: an MPEG-TS of H.264, or an MPEG-PS of MPEG-2 for a ``.mpg``
    ``out``. ``lead``: the picture starts that long (s) after the sound; ``first``: the number
    of its first frame."""
    ps = out.suffix == ".mpg"
    vf = NUMBERED.format(n=f"N+{first}" if first else "N")
    vf = f"{vf},setpts=PTS+{lead}/TB" if lead else vf
    args = [find_tool("ffmpeg"), "-v", "error", "-y"]
    args += ["-f", "lavfi", "-i", f"color=gray:s={W}x{H}:r={fps}:d={length}"]
    args += ["-f", "lavfi", "-i", f"{CLICKS}:d={length}", "-vf", vf]
    args += ["-c:v", "mpeg2video", "-q:v", "2"] if ps else ["-c:v", "libx264"]
    args += [*gop, "-sc_threshold", "0", "-pix_fmt", "yuv420p"]
    args += ["-c:a", "mp2" if ps else "aac", str(out)]
    subprocess.run(args, check=True, timeout=120)
    return out


def number(frame: np.ndarray) -> int:
    """The number a grey ``W`` x ``H`` frame of a :func:`numbered` recording shows."""
    bars = frame[8:-8, [round((k + 0.5) * W / 12) for k in range(12)]].mean(axis=0) > 128
    return int(sum(int(b) << k for k, b in enumerate(bars)))


def numbers(path: Path) -> list[int]:
    """The number each frame of ``path`` shows."""
    args = [find_tool("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0:V:0"]
    args += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    data = subprocess.run(args, check=True, capture_output=True, timeout=120).stdout
    return [number(f) for f in np.frombuffer(data, np.uint8).reshape(-1, H, W)]


def keys(path: Path) -> list[float]:
    """The key frames of ``path`` (s, from the file's start, as ``-ss`` counts; an MPEG-PS
    packet without a pts by its dts)."""
    entries = "packet=pts_time,dts_time,flags"
    packets = ffmpeg_utils.ffprobe_json(path, entries=entries, streams="v:0")["packets"]
    fstart = probe(path).fstart
    times = (float(p.get("pts_time", p.get("dts_time"))) for p in packets if "K" in p["flags"])
    return sorted(t - fstart for t in times)
