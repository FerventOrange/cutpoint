"""A picture read from an MPEG-TS/PS (a still, a burst, a stream of frames) shows the frame
asked for (#2091): its read starts at the key frame before it
(:func:`~cutpoint.ffmpeg_utils.picture_seek`); a read of any other container is as before."""

from __future__ import annotations

import subprocess
from fractions import Fraction

import cv2
import numpy as np
import pytest

from _tsmedia import H, W, keys, number, numbered
from conftest import media_info, needs_ffmpeg
from cutpoint import ffmpeg_utils
from cutpoint.ffmpeg_utils import (
    cropdetect_at,
    decode_raw,
    decode_raw_args,
    grab_images,
    grab_images_args,
    probe,
)


def _shown(jpegs: list[bytes]) -> list[int]:
    """The number each still shows."""
    return [number(cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_GRAYSCALE)) for j in jpegs]


@needs_ffmpeg
@pytest.mark.parametrize(
    ("name", "fps", "gop", "after_key", "length"),
    [
        ("rec.ts", 60, ("-g", "120", "-bf", "2"), 1.0, 22.0),
        ("rec.mpg", 60, ("-g", "120", "-bf", "2"), 1.0, 22.0),
        ("rec.ts", 25, (), 6.5, 19.5),
    ],
    ids=["TS, key frames 2 s apart", "PS, 2 s apart", "TS, 10 s apart, none after"],
)
def test_a_ts_picture_is_the_frame_asked_for_not_the_next_key_frame(
    tmp_path, name, fps, gop, after_key, length
):
    """#2091: an input seek into an MPEG-TS/PS lands after the key frame before the time asked
    for, and nothing is decoded up to the next one: a still was that key frame (up to a key
    frame interval late, or none at all when no key frame follows), and a stream of frames
    stamped from its start was late by as much. A key frame still was the next key frame,
    not the one at or before the time. The file starts after 0 on its own clock."""
    src = numbered(tmp_path / name, fps, length, *gop)
    info = probe(src)
    assert info.fstart > 0.4
    key = next(k for k in keys(src) if k > 9.0)
    at = key + after_key
    frame = round((at - info.vstart) * fps)  # the source frame at ``at``

    [still] = _shown(grab_images(src, at, width=W))
    assert abs(still - frame) <= 1, (still, frame)
    [shown] = _shown(grab_images(src, at, width=W, keyframe=True))
    if info.vcodec == "mpeg2video":  # its key frames are not read alone: the frame at ``at``
        assert abs(shown - frame) <= 1, (shown, frame)
    else:
        assert shown == round((key - info.vstart) * fps)
    burst = _shown(grab_images(src, at, count=4, duration=2.0, fps="1/0.5", width=W))
    assert len(burst) == 4 and all(abs(d - fps / 2) <= 1 for d in np.diff(burst)), burst
    assert 0 <= burst[0] - frame <= fps // 4, (burst, frame)  # fps puts 0.25 s on frame 0
    got = list(decode_raw(src, size=(W, H), vf=f"fps={fps}", pix_fmt="gray", start=at,
                          duration=1.0, stamp_fps=fps, hwaccel=None))  # fmt: skip
    assert len(got) == fps
    for t, f in got:  # each frame shows the source frame at its stamp
        assert abs(number(f) - (t - info.vstart) * fps) <= 1, (t, number(f))


@needs_ffmpeg
@pytest.mark.parametrize("name", ["rec.ts", "rec.mpg"])
def test_every_picture_read_of_a_ts_whose_sound_starts_first_is_on_the_files_clock(tmp_path, name):
    """#1725: ffmpeg counts a picture read of an MPEG-TS/PS from the video when the sound
    starts first, so a read from the file's start was stamped early by the picture's delay,
    while a seeked read and a still are on the file's clock; a key-frame-only read seeked
    there was up to the file's start time late (and an MPEG-2 one a key frame interval more).
    Every read shows the frame at its stamp."""
    fps = 25
    src = numbered(tmp_path / name, fps, 10.0, "-g", "25", "-bf", "0", lead=0.5)
    info = probe(src)
    assert info.fstart > 0.4 and info.vstart > 0.4
    at = 5.3

    def read(**kw) -> list[tuple[float, int]]:
        got = decode_raw(src, size=(W, H), pix_fmt="gray", hwaccel=None, **kw)
        return [(t, number(f)) for t, f in got]

    whole = read(vf=f"fps={fps}", stamp_fps=fps, duration=7.0)
    whole = [(t, n) for t, n in whole if t >= info.vstart]  # frames before: the first one
    window = read(vf=f"fps={fps}", stamp_fps=fps, start=at, duration=1.0)
    inside = read(vf=f"fps={fps}", stamp_fps=fps, start=0.2, duration=1.0)  # before the picture
    keys = [(at + max(0.0, t), n) for t, n in read(start=at, keyframes_only=True, pts=True)]
    [still] = _shown(grab_images(src, at, width=W))
    for t, n in [*whole[::10], *window[::5], *inside[::5], *keys[:2], (at, still)]:
        assert abs(n - (t - info.vstart) * fps) <= 0.5, (t, n)


def test_a_picture_read_of_another_container_is_as_before(monkeypatch, tmp_path):
    """MP4, MKV and the like seek exactly: no key frame is looked for and every builder's
    arguments are what they were before #2091 and #1725."""

    def probed(*_a, **_k):
        raise AssertionError("ffprobe was run")

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", probed)
    src = tmp_path / "v.mp4"
    src.write_bytes(b"")
    seen: list[list[str]] = []

    def run(_tool, args, *_a):
        seen.append(args)
        return subprocess.CompletedProcess(args, 0, b"", b"")

    monkeypatch.setattr(ffmpeg_utils, "_exec", run)
    head = ["-hide_banner", "-v", "error"]
    seek = ["-ss", "61.234", "-i", str(src)]
    jpeg = ["-c:v", "mjpeg", "-f", "image2pipe", "-"]
    for container in ("mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm"):
        monkeypatch.setattr(ffmpeg_utils, "probe", lambda _p, c=container: media_info(container=c))
        assert grab_images_args(src, 61.2345, width=160, quality=5) == [
            *head, *seek, "-an", "-sn", "-vf", "scale=160:-2", "-frames:v", "1",
            "-c:v", "mjpeg", "-q:v", "5", "-f", "image2pipe", "-",
        ]  # fmt: skip
        assert grab_images_args(src, 61.2345, width=160, keyframe=True) == [
            *head, "-skip_frame", "nokey", "-noaccurate_seek", *seek, "-an", "-sn",
            "-vf", "scale=160:-2", "-fps_mode", "passthrough", "-frames:v", "1", *jpeg,
        ]  # fmt: skip
        assert grab_images_args(src, 61.2345, height=90, count=4, duration=2.0, fps="1/0.5") == [
            *head, *seek, "-t", "2.000", "-an", "-sn", "-vf", "fps=1/0.5,scale=-2:90",
            "-frames:v", "4", *jpeg,
        ]  # fmt: skip
        raw = decode_raw_args(src, hw=None, vf="fps=5,scale=8:8", start=61.2345, duration=3.2)
        assert raw == [
            "-hide_banner", "-nostats", "-v", "error", *seek, "-t", "3.200", "-an", "-sn", "-dn",
            "-vf", "fps=5,scale=8:8", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
        ]  # fmt: skip
        tail = ["-an", "-sn", "-dn", "-vf", "scale=8:8,showinfo", "-fps_mode", "passthrough"]
        tail += ["-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
        nokey = ["-hide_banner", "-nostats", "-v", "info", "-skip_frame", "nokey"]
        keyed = decode_raw_args(
            src, hw=None, vf="scale=8:8", start=61.2345, keyframes_only=True, pts=True
        )
        assert keyed == [*nokey, *seek, *tail]
        whole = decode_raw_args(src, hw=None, vf="scale=8:8", keyframes_only=True, pts=True)
        assert whole == [*nokey, "-i", str(src), *tail]
        assert cropdetect_at(src, 61.2345) is None
        assert seen.pop() == [
            "-hide_banner", "-nostats", *seek, "-frames:v", "30", "-an",
            "-vf", "cropdetect=limit=24:round=2:reset=0", "-f", "null", "-",
        ]  # fmt: skip


def test_a_ts_still_seeks_in_file_time_and_picks_on_the_files_clock(monkeypatch, tmp_path):
    """``-ss`` counts from the file's start with ``-copyts`` too; the frames are picked by
    the file's own timestamps: the one nearest to the time, or the key frame before it."""
    packets = [{"pts_time": "61.400000", "flags": "K__"}, {"pts_time": "62.4", "flags": "___"}]
    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", lambda *_a, **_k: {"packets": packets})
    src = tmp_path / "rec.ts"
    src.write_bytes(b"")
    info = media_info(src, container="mpegts", fps=Fraction(50), fstart=1.4)
    monkeypatch.setattr(ffmpeg_utils, "probe", lambda _p: info)

    exact = grab_images_args(src, 61.0, width=160)
    key = grab_images_args(src, 61.0, width=160, keyframe=True)

    seek = ["-copyts", "-ss", "58.000", "-i", str(src)]
    assert exact[exact.index("-copyts") : exact.index("-i") + 2] == seek
    vf = "trim=start=62.390000,setpts='max(0,PTS-(62.400000)/TB)',scale=160:-2"
    assert exact[exact.index("-vf") + 1] == vf
    assert key[key.index("-copyts") : key.index("-i") + 2] == seek
    assert key[key.index("-vf") + 1] == "trim=start=61.390000,scale=160:-2"


@needs_ffmpeg
def test_a_key_frame_grab_from_an_mpeg2_ps_is_the_frame_at_the_time_not_a_gop_earlier(tmp_path):
    """#2091: decoding key frames only, the MPEG-2 decoder gives each one under the next one's
    timestamp, so a key frame grab of an ``.mpg`` picked by time was a key frame interval
    before the one at or before the time. It is the frame at the time instead."""
    src = numbered(tmp_path / "rec.mpg", 25, 12.0, "-g", "48", "-bf", "2")
    info = probe(src)
    for at in (9.74, 10.22):
        frame = round((at - info.vstart) * 25)
        [got] = _shown(grab_images(src, at, width=W, keyframe=True))
        assert abs(got - frame) <= 1, (at, got, frame)
