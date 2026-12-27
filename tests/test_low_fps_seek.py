"""MPEG-TS recordings at very low frame rates (#2230): a clip or frame from the file's start or
inside a key frame interval of over a minute starts on its own frame, and a recording ffprobe's
default look does not size is probed once more, then refused with a plain error."""

from __future__ import annotations

import json
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import pytest

from _tsmedia import H, W, keys, numbered, numbers
from conftest import media_info, needs_ffmpeg, run_json, write
from cutpoint import encode, ffmpeg_utils
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import (
    LONG_PROBE,
    clip_window,
    grab_images,
    key_frame,
    picture_seek,
    probe,
)


def _export(src: Path, start: float, length: float, out: Path) -> list[int]:
    """The numbers of the frames of a clip of ``src`` from ``start``."""
    info = probe(src)
    fmt = encode.OutputFormat(W, H, int(info.fps))
    assert encode.export_clip_checked(src, info, start, start + length, out, fmt, False) is None
    return numbers(out)


@needs_ffmpeg
def test_a_clip_from_the_start_of_a_5_fps_ts_with_b_frames_starts_on_its_frame(
    tmp_path, monkeypatch
):
    """#2230: a clip whose key frame is the file's first one was read with ``-copyts -ss
    0.000``; ffmpeg seeks by dts to a little before the file's start time, after the first key
    frame's packet (its dts two frames before its pts: 0.4 s at 5 fps), and nothing was decoded
    up to the next key frame: the clip, and a frame taken there, showed frame 50 (10 s)."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = numbered(tmp_path / "rec.ts", 5, 14.0, "-g", "50", "-bf", "3")
    info = probe(src)
    entries = "packet=pts_time,dts_time,flags"
    first = ffmpeg_utils.ffprobe_json(src, entries=entries, streams="v:0")["packets"][0]
    assert info.fps == 5 and keys(src)[:2] == pytest.approx([info.vstart, info.vstart + 10])
    assert float(first["pts_time"]) - float(first["dts_time"]) == pytest.approx(0.4)  # B-frames

    assert _export(src, 0.37, 2.0, tmp_path / "clip.mp4") == list(range(2, 12))
    still = write(tmp_path / "still.png", grab_images(src, 0.37, width=W, fmt="png")[0])
    assert numbers(still) == [2]


@needs_ffmpeg
def test_a_clip_inside_a_key_frame_interval_of_over_a_minute_starts_on_its_frame(
    tmp_path, monkeypatch
):
    """#2230: the key frame before a clip was looked for at most 60 s back; at 4 fps with
    x264's 250 frames between key frames (62.5 s) a clip at 61.3 s was read from inside the
    interval and held frame 250 (62.5 s) for 1.25 s, five frames missing."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = numbered(tmp_path / "rec.ts", 4, 70.0, "-g", "250")
    assert keys(src) == pytest.approx([0.0, 62.5], abs=0.05)

    assert _export(src, 61.3, 2.0, tmp_path / "clip.mp4") == list(range(245, 253))


def _scan(monkeypatch, answers) -> list[str]:
    """Fake ffprobe: the key frame scans' ``-read_intervals`` (one answer each)."""
    reads: list[str] = []

    def probed(_path, *, options, **_k):
        reads.append(options[1])
        return answers[len(reads) - 1]

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", probed)
    return reads


def _ts(tmp_path: Path):
    src = write(tmp_path / "rec.ts", b"")
    return media_info(src, container="mpegts", fps=Fraction(4), fstart=1.5)


def _key(t: float) -> dict:
    """ffprobe's packets: one key frame at ``t`` (s, on the file's clock)."""
    return {"packets": [{"pts_time": f"{t}", "flags": "K_"}]}


NONE: dict = {"packets": []}


@pytest.mark.parametrize(
    ("key", "start", "seek"),
    [
        (1.5, 0.37, ["-t", "4.370"]),  # the file's first key frame: from the first packet
        (3.0, 2.0, ["-t", "6.000"]),  # one less than PLACE_SLACK_S after the file's start
        (31.5, 30.5, ["-ss", "28.000", "-t", "6.500"]),  # any other: as before
    ],
)
def test_a_ts_clip_whose_seek_is_at_the_files_start_is_not_seeked(
    monkeypatch, tmp_path, key, start, seek
):
    """#2230: ``-ss 0.000`` with ``-copyts`` missed the first key frame; no ``-ss`` reads from
    the first packet."""
    _scan(monkeypatch, [_key(key)])

    window = clip_window(_ts(tmp_path), start, 2.0, (0,))

    assert window.seek == ["-copyts", *seek]


@pytest.mark.parametrize(
    ("answers", "start", "found", "seek"),
    [
        ([NONE, NONE, _key(901.5)], 1000.0, 900.0, 898.0),  # in the first read past the minute
        ([NONE] * 4 + [_key(702.5)], 1000.0, 701.0, 699.0),  # 5 min before: KEY_SCAN_MAX_S
        ([NONE] * 5, 1000.0, None, 940.0),  # none within it: KEY_SCAN_WIDE_S before, as before
        ([NONE] * 5, 250.0, None, 0.0),  # none, and the file's start within it: from there
    ],
)
def test_the_key_frame_scan_widens_up_to_five_minutes_or_the_files_start(
    monkeypatch, tmp_path, answers, start, found, seek
):
    """#2230: with no key frame within KEY_SCAN_WIDE_S the read started 60 s before the clip,
    inside the interval. The scan reads twice as far back each time up to KEY_SCAN_MAX_S, only
    what it has not read (with PLACE_SLACK_S over); the first two reads are as before, and a
    recording with no key frame that far apart (intra refresh) is read as before, not decoded
    from its start."""
    reads = _scan(monkeypatch, answers)
    key, got = key_frame(_ts(tmp_path), start)

    assert (key, got) == (found, pytest.approx(seek))
    clock = start + 1.5
    leads = (12, 60, 120, 240, 300)
    spans = [(clock - 12, clock + 0.5), (clock - 60, clock + 0.5)]
    spans += [(clock - b, clock - a + 2.0) for a, b in pairwise(leads[1:])]
    assert reads == [f"{a:.3f}%{b:.3f}" for a, b in spans[: len(answers)]]


def _container(monkeypatch, name: str) -> None:
    """Fake ffprobe: every file is of the container ``name``, starting at 1.5 s."""
    fmt = {"format_name": name, "start_time": "1.5", "duration": "40"}
    stream = {"codec_type": "video", "width": W, "height": H, "avg_frame_rate": "4/1"}
    monkeypatch.setattr(
        ffmpeg_utils, "ffprobe_json", lambda *_a, **_k: {"format": fmt, "streams": [stream]}
    )


def test_a_ts_read_from_the_files_start_is_not_seeked(monkeypatch, tmp_path):
    """#2230: a frame at 0 of an MPEG-TS was read with a plain ``-ss 0.000`` (key frames only
    too), and the 360 render's window of a clip at its start with ``-copyts -ss 0.000``: both
    missed the first key frame as the clip's seek did. A frame of any other container is
    seeked as before."""
    _container(monkeypatch, "mpegts")
    src = write(tmp_path / "rec.ts", b"")
    nokey = ["-skip_frame", "nokey", "-noaccurate_seek"]

    assert picture_seek(src, 0.0) == ([], "")
    assert picture_seek(src, 0.0, keyframe=True) == (nokey, "")
    assert ffmpeg_utils.key_read(src, 0.0) == (nokey[:2], [], "")
    placed = ffmpeg_utils.placed_window(probe(src), 0.37, 2.0)
    assert placed.seek == ["-copyts", "-t", "4.370"]
    _container(monkeypatch, "mov,mp4,m4a,3gp,3g2,mj2")
    assert picture_seek(write(tmp_path / "rec.mp4", b""), 0.0) == (["-ss", "0.000"], "")


# ------------------------------------------------------------------------------------ probe
SIZED = {"codec_type": "video", "width": 320, "height": 240, "avg_frame_rate": "1/1"}
UNSIZED = {"codec_type": "video", "width": 0, "height": 0, "r_frame_rate": "90000/1"}


def _probes(monkeypatch, answers) -> list[tuple[str, ...]]:
    """Fake ffprobe: the ``options`` of each probe (one stream answer each, the last one
    after them)."""
    calls: list[tuple[str, ...]] = []

    def probed(_path, *, options=(), **_k):
        calls.append(tuple(options))
        stream = answers[min(len(calls), len(answers)) - 1] | {"index": 0}
        return {"format": {"duration": "40", "format_name": "mpegts"}, "streams": [stream]}

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", probed)
    return calls


@pytest.mark.parametrize(
    ("answers", "size"),
    [
        ([SIZED], (320, 240)),  # an ordinary file: one probe
        ([UNSIZED, SIZED], (320, 240)),  # the longer look sizes it
        ([{k: v for k, v in UNSIZED.items() if k != "width"}, SIZED], (320, 240)),  # no width
        ([UNSIZED, UNSIZED], None),
    ],
)
def test_a_recording_the_first_probe_does_not_size_is_probed_once_more_longer(
    monkeypatch, tmp_path, answers, size
):
    """#2230: a 1-2 fps MPEG-TS came 0x0 at 90000 fps from ffprobe's default look, and
    ``clips`` ended with a ZeroDivisionError reported as a bug."""
    calls = _probes(monkeypatch, answers)
    src = write(tmp_path / "rec.ts")

    if size is None:
        with pytest.raises(FFmpegError, match="its picture size could not be read"):
            probe(src)
    else:
        info = probe(src)
        assert (info.width, info.height, info.fps) == (*size, 1)
    assert calls == [(), LONG_PROBE][: len(answers)]


def test_clips_of_a_recording_that_cannot_be_sized_ends_with_a_plain_error(
    monkeypatch, home, tmp_path, capsys
):
    """#2230: not "Unexpected error, this is a bug in Cutpoint" (a ZeroDivisionError)."""
    _probes(monkeypatch, [UNSIZED])
    src = str(write(tmp_path / "rec.ts"))
    cands = [{"id": "h001", "source": src, "start": 1.0, "end": 3.0, "score": 90, "label": "a"}]
    hl = {"style": "action", "sources": [{"path": src, "duration": 40.0}], "candidates": cands}
    write(home / "projects" / "p" / "highlights.json", json.dumps(hl))

    code, doc = run_json(capsys, ["clips", "p", "--top", "1"])

    assert code == 1
    assert doc["error"]["message"] == f"Cannot read {src}: its picture size could not be read"
    assert "Traceback" not in capsys.readouterr().err


@needs_ffmpeg
def test_a_1_fps_ts_the_default_probe_cannot_size_is_sized_and_exports(tmp_path, monkeypatch):
    """#2230: a 1 fps H.264 TS with a key frame every 20 s probes 0x0 at 90000 fps by default
    (ffmpeg 6.1 and 9.0); the longer look sizes it and a clip of it is right."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = numbered(tmp_path / "rec.ts", 1, 60.0, "-g", "20")
    [first] = ffmpeg_utils.ffprobe_json(src, entries="stream=width", streams="v:0")["streams"]
    if first.get("width"):
        pytest.skip("this ffprobe sizes the file at its first look")

    info = probe(src)

    assert (info.width, info.height, info.fps) == (W, H, 1)
    assert _export(src, 12.3, 4.0, tmp_path / "clip.mp4") == [12, 13, 14, 15]
