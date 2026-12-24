"""A clip of an MPEG-TS/PS starts on the frame at its start (#2091): its read starts at the key
frame before it (:func:`~cutpoint.ffmpeg_utils.key_seek`) and is cut by the file's own
timestamps; a clip of any other container is read as before."""

from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from _tsmedia import H, W, keys, numbered, numbers
from conftest import media_info, needs_ffmpeg
from cutpoint import encode, ffmpeg_utils, stage
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import ClipWindow, clip_window, find_tool, key_seek, last_key, probe

SR = 48000


def _clicks(path: Path) -> np.ndarray:
    """Sample indices where the clicks of ``path``'s first audio track start."""
    args = [find_tool("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0:a:0"]
    args += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    data = subprocess.run(args, check=True, capture_output=True, timeout=120).stdout
    loud = np.abs(np.frombuffer(data, np.float32)) > 0.3
    return np.flatnonzero(loud & ~np.concatenate(([False], loud[:-1])))


@needs_ffmpeg
@pytest.mark.parametrize(
    ("fps", "gop", "after_key", "length"),
    [(60, ("-g", "120", "-bf", "2"), 1.0, 2.0), (25, (), 6.5, 3.0)],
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
    first = (start - info.vstart) * fps  # the source frame at the start, give or take one
    assert len(got) == round(length * fps)
    assert abs(got[0] - first) <= 1, (got[0], first)
    assert got[30] - got[0] in (29, 30)  # it runs, not frozen
    clicks = _clicks(src) / SR + info.astart  # s, from the file's start
    want = (next(c for c in clicks if c >= start) - start) * SR
    assert abs(_clicks(out)[0] - want) <= 48  # 1 ms: the same sample, give or take the AAC


def test_a_clip_of_another_container_is_read_as_before(monkeypatch, tmp_path):
    """MP4, MOV, MKV and the like seek exactly: no key frame is looked for."""

    def probed(*_a, **_k):
        raise AssertionError("ffprobe was run")

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", probed)
    for container in ("mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm"):
        info = media_info(tmp_path / "v.mp4", container=container, audio_streams=2)
        for tracks, video in (((0, 1), True), ((1,), True), ((1,), False)):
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
        ([NONE, NONE], 100.0, 40.0, True),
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
