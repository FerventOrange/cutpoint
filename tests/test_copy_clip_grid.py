"""A clip of a picture on a millisecond clock (a recording read through its Matroska stream copy)
has its frames put back on their grid before ``fps`` (#2200): no frame sits on a slot's half
point, so none is shown twice and the next dropped."""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

import pytest

from _tsmedia import H, W, join_parts, numbered, numbers
from conftest import media_info, needs_ffmpeg
from cutpoint import encode, ffmpeg_utils, stage, tsrepair
from cutpoint.ffmpeg_utils import clip_window, probe

MS = Fraction(1, 1000)
PLAIN = "setpts='max(0,PTS-(11.000000)/TB)',tpad=stop=1:stop_mode=clone,"


def _copy_times(fps: Fraction, phase: float, n: int = 60) -> list[str]:
    """The ``pts_time`` of ``n`` frames from ``phase`` (s) at ``fps`` on a millisecond clock."""
    return [f"{round((phase + k / fps) * 1000) / 1000:.6f}" for k in range(n)]


def _window(monkeypatch, d: Path, frames: list[str], key: str = "10.021000", **over):
    """:func:`clip_window` of 1 s from 11 s of a recording read through its copy (``over``: its
    probe), with ffprobe answering the key frame ``key`` and the frame times ``frames``;
    ``(window, the ffprobe reads of frame times)``."""
    d.mkdir(exist_ok=True)
    src, copy = d / "rec.ts", d / "timeline.mkv"
    src.write_bytes(b"a")
    copy.write_bytes(b"b")
    reads: list[tuple] = []

    def probed(_path, *, entries, options, **_k):
        if entries == "packet=pts_time":
            reads.append(options)
            return {"packets": [{"pts_time": t} for t in frames]}
        return {"packets": [{"pts_time": key, "flags": "K__"}]}

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", probed)
    monkeypatch.setattr(stage, "staged_path", lambda *_a, **_k: str(copy))
    monkeypatch.setattr(stage, "timeline_copy", lambda *_a, **_k: str(copy))
    fields = {"container": "matroska,webm", "fps": Fraction(60), "vtime_base": MS}
    info = media_info(src, **(fields | {"constant_rate": True} | over))
    return clip_window(info, 11.0, 1.0, (0,)), reads


def test_a_copy_clip_puts_its_frames_on_the_grid_through_the_key_frame(monkeypatch, tmp_path):
    """60 fps on 1 ms: in ticks of 1/3000 s a frame is 50; the grid runs through 10.021333 s
    (tick 30064), where the frames' rounded times put it, not through the key frame's own
    10.021 (30063); the clip starts on frame 59 of it (11.004667 s, the one shown at 11 s)."""
    window, reads = _window(monkeypatch, tmp_path, _copy_times(Fraction(60), 10.021 + 1 / 3000))

    snapped = (
        "if(lte(abs(PTS-30064-round((PTS-30064)/50)*50),4.5),round((PTS-30064)/50)*50,PTS-30064)"
    )
    assert window.video == (
        f"settb=1/3000,setpts='max(0,{snapped}-2950)',tpad=stop=1:stop_mode=clone,"
    )
    assert window.audio == "asetpts=PTS-(11.000000)/TB,atrim=0:1.000,"  # the sound as before
    assert window.seek == ["-copyts", "-ss", "8.021", "-t", "5.979"]
    assert reads == [("-read_intervals", "10.021%+1")]


def test_the_grid_of_a_59_94_fps_copy_is_exact_in_integer_ticks(monkeypatch, tmp_path):
    """60000/1001 fps: a frame is exactly 1001 ticks of 1/60000 s, so a clip far from its key
    frame does not drift off the grid; every number of the expression is an integer."""
    fps = Fraction(60000, 1001)
    window, _ = _window(monkeypatch, tmp_path, _copy_times(fps, 10.0213), fps=fps)

    assert window.video.startswith("settb=1/60000,setpts='max(0,if(lte(abs(PTS-")
    assert "/1001)*1001" in window.video
    numbers_in = re.findall(r"\d+(?:\.\d+)?", window.video.split("tpad")[0])
    assert all("." not in n for n in numbers_in), numbers_in
    anchor = int(re.search(r"PTS-(\d+)-", window.video).group(1))
    assert abs(anchor - 10.0213 * 60000) <= 30  # within half a millisecond of the true grid


@pytest.mark.parametrize(
    ("over", "why"),
    [
        ({"container": "mpegts", "vtime_base": Fraction(1, 90000)}, "an ordinary TS: 90 kHz"),
        ({"container": "mpeg", "vtime_base": Fraction(1, 90000)}, "a program-stream copy"),
        ({"constant_rate": False}, "a variable frame rate: no grid"),
        ({"fps": Fraction(25)}, "25 fps: every frame on a millisecond already"),
        ({"vtime_base": None}, "no time base from ffprobe"),
    ],
)
def test_no_grid_where_the_frames_keep_their_own(monkeypatch, tmp_path, over, why):
    window, reads = _window(monkeypatch, tmp_path, _copy_times(Fraction(60), 10.0213), **over)

    assert window.video == PLAIN, why
    assert reads == []


def test_frames_off_the_grid_do_not_move_it(monkeypatch, tmp_path):
    """Frames of another grid (after a join, 5 ms later) are left out of where the grid runs;
    when the frames on it contradict each other, it runs through the key frame."""
    on = _copy_times(Fraction(60), 10.021 + 1 / 3000, 30)
    off = _copy_times(Fraction(60), 10.521 + 0.005, 30)
    window, _ = _window(monkeypatch, tmp_path / "a", on + off)
    assert "PTS-30064-" in window.video

    window, _ = _window(monkeypatch, tmp_path / "b", ["10.021000", "10.039000", "10.054000"])
    assert "PTS-30063-" in window.video


def test_the_probe_reads_the_clock_and_whether_the_rate_is_constant(monkeypatch, tmp_path):
    """A 59.94 fps Matroska copy: ffprobe gives both rates as 19001/317 (the muxer's rounded
    frame duration), which snaps to 60000/1001; a variable rate has another average."""

    def answer(r, avg, tb):
        stream = {"codec_type": "video", "width": 96, "height": 54, "codec_name": "h264"}
        stream |= {"r_frame_rate": r, "avg_frame_rate": avg, "time_base": tb}
        return {"streams": [stream], "format": {"format_name": "matroska,webm"}}

    for (r, avg, tb), want in [
        (("19001/317", "19001/317", "1/1000"), (MS, True, Fraction(60000, 1001))),
        (("60/1", "241/4", "1/1000"), (MS, False, Fraction(60))),
        (("25/1", "25/1", "1/90000"), (Fraction(1, 90000), True, Fraction(25))),
    ]:
        data = answer(r, avg, tb)
        monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", lambda *_a, _d=data, **_k: _d)
        info = ffmpeg_utils._probe(tmp_path / "v.mkv")
        assert (info.vtime_base, info.constant_rate, info.fps) == want
    assert ffmpeg_utils.frame_grid(info) is None  # 90 kHz


@needs_ffmpeg
@pytest.mark.slow
def test_a_copy_clip_at_a_tie_start_does_not_judder(tmp_path, monkeypatch):
    """#2200: a recording whose timestamps jump is read through its stream copy, a Matroska file
    whose timestamps are whole milliseconds (60 fps frames 16, 17 and 17 ms apart). A clip
    starting 25 ms (one and a half frames) before a frame put that frame on the half point of an
    ``fps`` slot: it was rounded into the next slot, the frame 16 ms later replaced it there and
    the emptied slot repeated the frame before, every third frame for the whole clip, for about
    one start in 25. The starts are taken from the copy's own frame times, three frames in a row
    (one period of the 16/17/17 pattern), before and after the join: each clip shows every frame
    once, in order, from the one shown at its start (within the copy's rounding)."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    parts = [numbered(tmp_path / f"{i}.ts", 60, 4.0, "-g", "60", first=240 * i) for i in (0, 1)]
    src = join_parts(tmp_path / "rec.ts", *parts)
    tsrepair.prepare_sources([src])
    copy = Path(stage.timeline_copy(str(src)))
    info = probe(src)
    assert ffmpeg_utils.timeline_read(info)  # read through the copy
    frames = ffmpeg_utils.ffprobe_json(copy, entries="frame=pts_time", streams="v:0")["frames"]
    times = dict(
        zip(numbers(copy), (float(f["pts_time"]) - info.fstart for f in frames), strict=True)
    )
    fmt = encode.OutputFormat(W, H, 60)
    for n in (31, 32, 33, 271, 272, 273):
        start = round(times[n] - 0.025, 3)  # frame n one and a half frames after it
        out = tmp_path / f"clip{n}.mp4"

        assert encode.export_clip_checked(src, info, start, start + 1.0, out, fmt, False) is None

        got = numbers(out)
        assert got[0] in (n - 2, n - 1), (n, got[:3])  # frame n - 1 is 8 or 9 ms after it
        assert got == list(range(got[0], got[0] + 60)), (n, start, got)
