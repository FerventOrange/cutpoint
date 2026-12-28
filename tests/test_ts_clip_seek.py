"""A clip of an MPEG-TS/PS starts on the frame at its start (#2091): its read starts at the key
frame before it (:func:`~cutpoint.ffmpeg_utils.key_seek`) and is cut by the file's own
timestamps; so is one of an MP4, MOV or MKV since #2194, and a clip of any other container is
read as before."""

from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from _tsmedia import H, W, join_parts, keys, numbered, numbers
from conftest import media_info, needs_ffmpeg
from cutpoint import encode, ffmpeg_utils, stage, tsrepair
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import ClipWindow, clip_window, find_tool, key_seek, last_key, probe

SR = 48000


def _clicks(path: Path) -> np.ndarray:
    """Sample indices where the clicks of ``path``'s first audio track start."""
    args = [find_tool("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0:a:0"]
    args += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    data = subprocess.run(args, check=True, capture_output=True, timeout=120).stdout
    return _click_starts(np.frombuffer(data, np.float32))


def _click_starts(samples: np.ndarray) -> np.ndarray:
    """Sample indices where the clicks of ``samples`` start."""
    loud = np.abs(samples) > 0.3
    return np.flatnonzero(loud & ~np.concatenate(([False], loud[:-1])))


@needs_ffmpeg
@pytest.mark.parametrize(
    ("fps", "gop", "after_key", "length"),
    [(60, ("-g", "120", "-bf", "2"), 1.0, 2.0), (25, (), 6.51, 3.0)],
    ids=["60 fps, key frames 2 s apart", "25 fps, 10 s apart, ending before the next"],
)
def test_a_ts_clip_starts_on_its_frame_not_the_next_key_frame(
    tmp_path, monkeypatch, fps, gop, after_key, length
):
    """#2091: an input seek into an MPEG-TS lands after the key frame before the clip, nothing
    is decoded up to the next one and ``-fps_mode cfr`` shows that one from the clip's start:
    the clip's head was a still of a later frame (or, on ffmpeg 9.0.2, the clip had no
    picture). Its sound was and is in place. The file starts at 1.4 s on its own clock, which
    ``-ss`` does not count with ``-copyts`` either."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = numbered(tmp_path / "rec.ts", fps, 22.0, *gop)
    info = probe(src)
    assert info.fstart > 1.0
    start = next(k for k in keys(src) if k > 9.0) + after_key
    out = tmp_path / "clip.mp4"
    fmt = encode.OutputFormat(W, H, fps)

    assert encode.export_clip_checked(src, info, start, start + length, out, fmt, False) is None

    got = numbers(out)
    # the frame shown at the start (on one at 1 s, a quarter frame before one at 6.51 s), or
    # the next when that is less than half a frame later: the one nearest it
    first = round((start - info.vstart) * fps)
    assert got == list(range(first, first + round(length * fps)))
    clicks = _clicks(src) / SR + info.astart  # s, from the file's start
    want = (next(c for c in clicks if c >= start) - start) * SR
    assert abs(_clicks(out)[0] - want) <= 48  # 1 ms: the same sample, give or take the AAC


def _frame_times(path: Path, copy: Path) -> dict[int, float]:
    """The time (s, from the file's start, as ``-ss`` counts) of each frame of the recording
    ``path`` read through its stream ``copy``, by the number the frame shows."""
    frames = ffmpeg_utils.ffprobe_json(path, entries="frame=pts_time", streams="v:0")["frames"]
    fstart = probe(path).fstart
    shown = (float(f["pts_time"]) - fstart for f in frames)
    return dict(zip(numbers(copy), shown, strict=True))


@needs_ffmpeg
@pytest.mark.parametrize(
    ("frame", "after"),
    [(30, 0.002), (30, 0.010), (300, 0.002), (300, 0.010)],
    ids=["2 ms after a frame", "10 ms after it", "after the join", "after the join, 10 ms"],
)
def test_a_clip_of_a_recording_read_through_its_copy_starts_on_the_frame_shown(
    tmp_path, monkeypatch, frame, after
):
    """#2190: a recording whose timestamps jump is read through its stream copy, an MKV, and a
    clip of it was read with a plain seek, which drops every frame before the clip: one cut 2 ms
    after a frame started on the next one, a frame late for half of all cuts. It starts on the
    frame shown at its start now, or on the next one when that is less than half a frame (8.3
    ms) later, as a clip of an ordinary TS does, also after the join; its frames run on to its
    end and its sound is where the plain seek put it (after the join that is not where a read of
    the whole copy has it: #2189)."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    parts = [numbered(tmp_path / f"{i}.ts", 60, 4.0, "-g", "60", first=240 * i) for i in (0, 1)]
    src = join_parts(tmp_path / "rec.ts", *parts)  # the second part's clock starts over
    tsrepair.prepare_sources([src])
    copy = Path(stage.timeline_copy(str(src)))
    info = probe(src)
    start = round(_frame_times(src, copy)[frame] + after, 3)
    out = tmp_path / "clip.mp4"
    fmt = encode.OutputFormat(W, H, 60)

    assert encode.export_clip_checked(src, info, start, start + 1.0, out, fmt, False) is None

    first = frame + (after > 0.5 / 60)
    assert numbers(out) == list(range(first, first + 60))
    assert ffmpeg_utils.timeline_read(info)  # the clip was read through the copy
    ref = [find_tool("ffmpeg"), "-v", "error", "-ss", f"{start:.3f}", "-t", "1", "-i", str(copy)]
    ref += ["-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    data = subprocess.run(ref, check=True, capture_output=True, timeout=120).stdout
    plain = _click_starts(np.frombuffer(data, np.float32))  # a plain seek of the copy
    assert abs(_clicks(out)[0] - plain[0]) <= 48  # 1 ms, the MKV's rounding (0.5 ms)


def test_a_clip_of_another_container_is_read_as_before(monkeypatch, tmp_path):
    """AVI, FLV and the like seek exactly: no key frame is looked for. The sound alone of an
    MP4, MOV or MKV is read so too; their picture is placed by the timestamps since #2194
    (tests/test_clip_start_frame.py)."""

    def probed(*_a, **_k):
        raise AssertionError("ffprobe was run")

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", probed)
    src = tmp_path / "v.avi"
    src.write_bytes(b"a")  # a file there: a key frame would be looked for in it
    for container in ("avi", "flv", "mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm"):
        info = media_info(src, container=container, audio_streams=2)
        picture = container in ("avi", "flv")
        for tracks, video in (((0, 1), picture), ((1,), picture), ((1,), False)):
            got = clip_window(info, 61.2345, 4.5, tracks, video)
            assert got == ClipWindow(["-ss", "61.234", "-t", "4.500"])


@pytest.mark.parametrize(
    ("packets", "key"),
    [
        ([{"pts_time": "9.0", "flags": "K__"}, {"pts_time": "11.0", "flags": "K__"}], 9.0),
        ([{"pts_time": "9.0", "flags": "K__"}, {"pts_time": "9.5", "flags": "__"}], 9.0),
        ([{"pts_time": "N/A", "dts_time": "9.4", "flags": "K_"}], 9.4),  # MPEG-PS: no pts
        ([{"pts_time": "N/A", "dts_time": "9.6", "flags": "K_"}], None),  # may be shown after
        ([{"pts_time": "10.0", "flags": "__"}, {"flags": "K__"}], None),
    ],
)
def test_the_key_frame_before_a_clip_is_found_in_ffprobes_packets(packets, key):
    assert last_key(packets, 10.0) == key


KEY = {"packets": [{"pts_time": "31.5", "flags": "K_"}]}
NONE = {"packets": []}


@pytest.mark.parametrize(
    ("answers", "start", "seek", "logged"),
    [
        ([KEY], 30.0, 28.0, False),
        ([FFmpegError("ffprobe timed out")], 30.0, 18.0, True),
        ([FFmpegError("ffprobe timed out")], 5.0, 0.0, True),
        ([NONE], 5.0, 0.0, True),  # read from the file's start: no wider read
        ([NONE, NONE, NONE], 100.0, 0.0, True),  # none up to the file's start (#2230)
        ([NONE] * 5, 1000.0, 940.0, True),  # none within KEY_SCAN_MAX_S: 60 s before (#2230)
        ([NONE, {"packets": [{"pts_time": "51.5", "flags": "K_"}]}], 100.0, 48.0, False),
    ],
)
def test_the_seek_of_a_ts_clip_is_before_its_key_frame_or_a_lead(
    monkeypatch, tmp_path, caplog, answers, start, seek, logged
):
    """In file time, from its start at 1.5 s; a failed or empty read gives a lead (DEBUG)."""
    reads: list[str] = []

    def probed(_path, *, options, **_k):
        reads.append(options[1])
        answer = answers[len(reads) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", probed)
    src = tmp_path / "rec.ts"
    src.write_bytes(b"")
    info = media_info(src, container="mpegts", fps=Fraction(10), fstart=1.5)
    caplog.set_level("DEBUG", logger=ffmpeg_utils.__name__)

    assert key_seek(info, start) == pytest.approx(seek)
    assert len(reads) == len(answers)
    assert reads[0] == f"{start + 1.5 - 12:.3f}%{start + 1.5 + 0.5:.3f}"
    assert bool(caplog.records) == logged


def test_the_key_frame_is_looked_for_in_the_file_ffmpeg_reads(monkeypatch, tmp_path):
    """A timeline copy and the recording (:func:`cutpoint.stage.unrepaired`) of one path are
    read for their own key frames, not each given the other's (#372)."""
    src, copy = tmp_path / "rec.ts", tmp_path / "copy.mkv"
    src.write_bytes(b"a")
    copy.write_bytes(b"bb")
    keys = {src: "21.5", copy: "26.5"}
    reads: list[Path] = []

    def probed(path, **_k):
        reads.append(path)
        return {"packets": [{"pts_time": keys[path], "flags": "K_"}]}

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", probed)
    info = media_info(src, container="mpegts", fps=Fraction(10), fstart=1.5)
    staged = {"to": copy}
    monkeypatch.setattr(stage, "staged_path", lambda p, **_k: str(staged["to"]))

    assert key_seek(info, 30.0) == pytest.approx(23.0)
    staged["to"] = src
    assert key_seek(info, 30.0) == pytest.approx(18.0)
    assert reads == [copy, src]


def test_a_ts_clip_reads_from_its_key_frame_in_file_time_and_cuts_on_the_files_clock(
    monkeypatch, tmp_path
):
    """``-ss`` counts from the file's start with ``-copyts`` too; the cuts are on its clock."""
    packets = [{"pts_time": "61.400000", "flags": "K__"}, {"pts_time": "62.4", "flags": "___"}]
    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", lambda *_a, **_k: {"packets": packets})
    src = tmp_path / "rec.ts"
    src.write_bytes(b"")
    info = media_info(src, container="mpegts", fps=Fraction(50), fstart=1.4)

    got = clip_window(info, 61.0, 2.5, (0,))

    assert got.seek == ["-copyts", "-ss", "58.000", "-t", "7.500"]
    assert got.video == "setpts='max(0,PTS-(62.400000)/TB)',tpad=stop=1:stop_mode=clone,"
    assert got.audio == "asetpts=PTS-(62.400000)/TB,atrim=0:2.500,"
