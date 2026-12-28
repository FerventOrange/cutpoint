"""A clip of an MP4, MOV or MKV recording starts on the frame shown at its start (#2194): its read
starts at the key frame before it and is cut by the file's own timestamps, as a clip of an
MPEG-TS is (:func:`~cutpoint.ffmpeg_utils.key_placed`); a kind of file left out of it, and a file
in which no key frame is found, is read with a plain seek as before."""

from __future__ import annotations

import math
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from _tsmedia import CLICKS, NUMBERED, H, W, keys, numbered, numbers
from conftest import media_info, needs_ffmpeg
from cutpoint import encode, ffmpeg_utils
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import ClipWindow, clip_window, find_tool, probe

SR = 48000
PLAIN = ClipWindow(["-ss", "61.234", "-t", "4.500"])


def _frame_times(path: Path) -> list[tuple[int, float]]:
    """``(number, time)`` of each frame of ``path`` in the order shown (s, from the file's start,
    as ``-ss`` counts)."""
    frames = ffmpeg_utils.ffprobe_json(path, entries="frame=pts_time", streams="v:0")["frames"]
    fstart = probe(path).fstart
    shown = [float(f["pts_time"]) - fstart for f in frames]
    return list(zip(numbers(path), shown, strict=True))


def _shown(frames: list[tuple[int, float]], start: float, fps: int, count: int) -> list[int]:
    """The frame each of ``count`` frames of a clip at ``fps`` from ``start`` shows by the rule
    of a clip of an MPEG-TS: at each ``k / fps`` the last frame less than half a frame after it
    (the first one held where there is none before)."""
    slots = [(max(0, math.floor((t - start) * fps + 0.5)), n) for n, t in frames]
    first = slots[0][1]
    return [max(((s, n) for s, n in slots if s <= k), default=(0, first))[1] for k in range(count)]


def _clicks(path: Path, *seek: str) -> np.ndarray:
    """Sample indices where the clicks of ``path``'s first audio track start (``seek``: input
    options before it)."""
    args = [find_tool("ffmpeg"), "-v", "error", *seek, "-i", str(path), "-map", "0:a:0"]
    args += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    data = subprocess.run(args, check=True, capture_output=True, timeout=120).stdout
    loud = np.abs(np.frombuffer(data, np.float32)) > 0.3
    return np.flatnonzero(loud & ~np.concatenate(([False], loud[:-1])))


def _export(src: Path, start: float, out: Path, fps: int, length: float = 1.0) -> list[int]:
    """The numbers of the frames of a clip of ``src`` from ``start`` at ``fps``."""
    fmt = encode.OutputFormat(W, H, fps)
    assert (
        encode.export_clip_checked(src, probe(src), start, start + length, out, fmt, False) is None
    )
    return numbers(out)


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mov", "mkv"])
def test_a_clip_cut_2_ms_after_a_frame_starts_on_it_not_on_the_next_held_twice(
    tmp_path, monkeypatch, ext
):
    """#2194: a plain ``-ss`` dropped every frame before the cut, so a clip cut in the first
    half of a frame interval started on the next frame, shown twice (``[101, 101, 102, ...]``
    where frame 100 is on screen at the cut). The clip now starts on frame 100 and shows each
    frame once; its sound is where a plain seek puts it (within a millisecond)."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = numbered(tmp_path / f"rec.{ext}", 30, 6.0, "-g", "60")
    frames = dict(_frame_times(src))
    start = round(frames[100] + 0.002, 3)
    out = tmp_path / "clip.mp4"

    assert _export(src, start, out, 30) == list(range(100, 130))
    plain = _clicks(src, "-ss", f"{start:.3f}", "-t", "1.000")
    assert abs(int(_clicks(out)[0]) - int(plain[0])) <= 48


def _vfr(out: Path) -> Path:
    """A 6 s MP4 of numbered frames at 60 fps with every third one left out: frames 16.7 and
    33.3 ms apart in turn (a variable rate), with a click track."""
    vf = NUMBERED.format(n="N") + r",select='not(eq(mod(n\,3)\,2))'"
    args = [find_tool("ffmpeg"), "-v", "error", "-y"]
    args += ["-f", "lavfi", "-i", f"color=gray:s={W}x{H}:r=60:d=6"]
    args += ["-f", "lavfi", "-i", f"{CLICKS}:d=6", "-vf", vf, "-fps_mode", "vfr"]
    args += ["-c:v", "libx264", "-g", "120", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out)]
    subprocess.run(args, check=True, timeout=120)
    return out


@needs_ffmpeg
def test_a_variable_rate_clip_starts_on_the_frame_shown_at_its_start(tmp_path, monkeypatch):
    """A variable rate (phones, screen recordings): cut 2 ms after frame 151, which is shown for
    33 ms (frame 152 is left out), the clip shows 151 twice, then 153: the frames of the source
    as they are on screen, not frame 153 three times."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = _vfr(tmp_path / "rec.mp4")
    info = probe(src)
    assert not info.constant_rate
    frames = _frame_times(src)
    start = round(dict(frames)[151] + 0.002, 3)

    got = _export(src, start, tmp_path / "clip.mp4", 60)

    assert got[:3] == [151, 151, 153]
    assert got == _shown(frames, start, 60, 60)


def _shifted(src: Path, out: Path, *opts: str) -> Path:
    """``src`` stream-copied to ``out`` with ``opts`` around its input."""
    args = [find_tool("ffmpeg"), "-v", "error", "-y", *opts[:2], "-i", str(src), *opts[2:]]
    subprocess.run([*args, "-c", "copy", str(out)], check=True, timeout=120)
    return out


@needs_ffmpeg
@pytest.mark.parametrize(
    "opts",
    [
        ("-ss", "1.37"),  # an edit list that starts the picture after its first key frame
        ("-itsoffset", "0", "-output_ts_offset", "3"),  # an empty edit: the file starts at 3 s
    ],
    ids=["edit list into a GOP", "start time 3 s"],
)
def test_an_mp4_with_an_edit_list_starts_on_the_frame_shown(tmp_path, monkeypatch, opts):
    """Phones and cameras write edit lists, which ffmpeg applies as it reads the file: the
    frames before the edit are decoded but not shown (``D`` packets), an empty edit moves the
    file's start. The clip starts on the frame shown at its start all the same."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    raw = numbered(tmp_path / "raw.mp4", 30, 8.0, "-g", "60")
    src = _shifted(raw, tmp_path / "rec.mp4", *opts)
    frames = _frame_times(src)
    n = frames[90][0]
    start = round(dict(frames)[n] + 0.002, 3)

    assert _export(src, start, tmp_path / "clip.mp4", 30) == list(range(n, n + 30))


def _window(
    monkeypatch,
    tmp_path: Path,
    answer,
    container: str = "mov,mp4,m4a,3gp,3g2,mj2",
    tracks: tuple[int, ...] = (0, 1),
):
    """:func:`clip_window` of 4.5 s from 61.2345 s of a file of ``container`` whose key frame
    scan gets ``answer`` (ffprobe's packets, or an error to raise), of which the audio
    ``tracks`` are used; ``(window, scans)``."""
    tmp_path.mkdir(exist_ok=True)
    src = tmp_path / "v.mp4"
    src.write_bytes(b"a")
    scans: list[tuple[str, ...]] = []

    def probed(_path, *, options, **_k):
        scans.append(options)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", probed)
    info = media_info(src, container=container, fps=Fraction(30), audio_streams=2)
    return clip_window(info, 61.2345, 4.5, tracks), scans


KEY = {"packets": [{"pts_time": "60.000000", "flags": "K__"}]}


def test_an_mp4_clip_reads_from_its_key_frame_by_the_files_own_timestamps(monkeypatch, tmp_path):
    window, scans = _window(monkeypatch, tmp_path, KEY)

    assert window == ClipWindow(
        ["-copyts", "-ss", "59.999999", "-t", "7.735"],
        "setpts='max(0,PTS-(61.234000)/TB)',tpad=stop=1:stop_mode=clone,",
        "asetpts=PTS-(61.234000)/TB,atrim=0:4.500,",
    )
    assert scans == [("-read_intervals", "49.234%61.734")]


@pytest.mark.parametrize(
    ("container", "key", "tracks", "seek"),
    [
        ("mov,mp4,m4a,3gp,3g2,mj2", "60.000000", (0, 1), ["-ss", "59.999999", "-t", "7.735"]),
        ("matroska,webm", "60.000000", (0, 1), ["-ss", "59.999999", "-t", "7.735"]),
        ("mov,mp4,m4a,3gp,3g2,mj2", "61.000000", (0, 1), ["-ss", "59.000", "-t", "8.734"]),
        ("mov,mp4,m4a,3gp,3g2,mj2", "61.000000", (), ["-ss", "60.999999", "-t", "6.735"]),
        ("mpegts", "60.000000", (0, 1), ["-ss", "58.000", "-t", "9.734"]),
        ("mpegts", "61.000000", (), ["-ss", "59.000", "-t", "8.734"]),
    ],
    ids=[
        "mp4 1.2 s after its key frame",
        "mkv 1.2 s after its key frame",
        "mp4 0.2 s after it, with its sound",
        "mp4 0.2 s after it, without its sound",
        "mpegts",
        "mpegts without its sound",
    ],
)
def test_an_indexed_clip_is_read_from_its_key_frame_not_the_one_before(
    monkeypatch, tmp_path, container, key, tracks, seek
):
    """#2253: an MP4, MOV or MKV is seeked by its index to the key frame at or before the time
    asked for, so the read from 2 s before its key frame decoded the whole group of frames
    before it (a 2 s clip of a 4K 120 fps HEVC: 4.2 to 5.6 s against 2.4 s). It seeks to its
    key frame, to the microsecond, unless its sound is read and the clip starts less than
    KEY_SOUND_LEAD_S after it (the sound before is decoded first); an MPEG-TS is seeked by
    position and keeps the 2 s."""
    answer = {"packets": [{"pts_time": key, "flags": "K__"}]}
    window, _ = _window(monkeypatch, tmp_path, answer, container, tracks)

    assert window.seek == ["-copyts", *seek]


@pytest.mark.parametrize("container", ["matroska,webm", "mov,mp4,m4a,3gp,3g2,mj2"])
def test_a_kind_of_file_left_out_keeps_the_plain_seek(monkeypatch, tmp_path, container):
    """The escape hatch (#2194): a container taken out of ``KEY_PLACED_CONTAINERS`` is read as
    before, without a key frame scan; the other one is still placed."""
    kind = container.split(",")[0]
    kept = ffmpeg_utils.KEY_PLACED_CONTAINERS - {kind}
    monkeypatch.setattr(ffmpeg_utils, "KEY_PLACED_CONTAINERS", kept)

    window, scans = _window(monkeypatch, tmp_path / "a", KEY, container)
    assert (window, scans) == (PLAIN, [])

    other = {"mov": "mov,mp4,m4a,3gp,3g2,mj2", "matroska": "matroska,webm"}[next(iter(kept))]
    window, _ = _window(monkeypatch, tmp_path / "b", KEY, other)
    assert "-copyts" in window.seek


@pytest.mark.parametrize(
    "answer",
    [{"packets": []}, {"packets": [{"pts_time": "61.5", "flags": "K__"}]}, FFmpegError("timeout")],
    ids=["no packets", "no key frame before the clip", "the scan fails"],
)
def test_an_mp4_without_a_key_frame_found_is_read_plainly(monkeypatch, tmp_path, answer):
    """A broken index, a key frame scan that finds none or fails: the clip is read with a plain
    seek, as before #2194, not with a guessed lead (which an MPEG-TS gets)."""
    window, scans = _window(monkeypatch, tmp_path, answer)

    assert window == PLAIN
    assert scans  # it was looked for


def test_a_60_fps_mkv_on_its_millisecond_clock_is_put_on_its_frame_grid(monkeypatch, tmp_path):
    """The issue's comment: an ordinary 60 fps MKV (1 ms timestamps, 16, 17 and 17 ms apart) put
    a frame on the half point of an ``fps`` slot for about one start in 25 and juddered for the
    whole clip, as a Matroska copy did (#2200); read from its key frame, it gets that copy's
    grid."""
    src = tmp_path / "v.mkv"
    src.write_bytes(b"a")

    def probed(_path, *, entries, **_k):
        if entries == "packet=pts_time":
            return {"packets": [{"pts_time": f"{round(10 + k / 60, 3):.3f}"} for k in range(60)]}
        return {"packets": [{"pts_time": "10.000000", "flags": "K__"}]}

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", probed)
    fields = {"container": "matroska,webm", "fps": Fraction(60), "vtime_base": Fraction(1, 1000)}
    info = media_info(src, **fields, constant_rate=True)

    window = clip_window(info, 11.0, 1.0, (0,))

    assert window.video.startswith("settb=1/3000,setpts='max(0,if(lte(abs(PTS-30000-")
    assert window.seek == ["-copyts", "-ss", "9.999999", "-t", "4.000"]


def _toned(out: Path, *vargs: str) -> Path:
    """A 6 s recording of numbered frames at 30 fps, key frames 2 s apart, without B-frames
    (the sound is read from the key frame's own time), with a tone and a click every second as
    its sound: AAC without noise substitution, which decodes to the same samples from any
    start."""
    args = [find_tool("ffmpeg"), "-v", "error", "-y"]
    args += ["-f", "lavfi", "-i", f"color=gray:s={W}x{H}:r=30:d=6"]
    tone = CLICKS.replace("aevalsrc='", "aevalsrc='0.3*sin(2*PI*440*t)+")
    args += ["-f", "lavfi", "-i", f"{tone}:d=6", "-vf", NUMBERED.format(n="N")]
    args += ["-c:v", "libx264", "-g", "60", "-bf", "0", "-sc_threshold", "0", *vargs]
    args += ["-pix_fmt", "yuv420p", "-c:a", "aac", "-aac_pns", "0", str(out)]
    subprocess.run(args, check=True, timeout=120)
    return out


def _sound(path: Path) -> np.ndarray:
    """The samples of ``path``'s first audio track."""
    args = [find_tool("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0:a:0"]
    args += ["-ac", "1", "-f", "f32le", "-"]
    data = subprocess.run(args, check=True, capture_output=True, timeout=120).stdout
    return np.frombuffer(data, np.float32)


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
def test_a_clip_read_from_its_key_frame_has_the_frames_and_sound_of_the_read_before_it(
    tmp_path, monkeypatch, ext
):
    """#2253: read from its key frame instead of 2 s before it, a clip 0.6 s after the key
    frame shows the same frames and has the same sound: sample for sample in an MP4; in an MKV
    within the 1 ms of its clock, by which the sound of any two reads from different starts
    differs (8 samples between the reads from 2 and 4 s before, measured)."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = _toned(tmp_path / f"rec.{ext}")
    info = probe(src)
    key = next(k for k in keys(src) if k >= 3.9)
    start = round(key + 0.6 + 0.002, 3)
    window = clip_window(info, start, 1.0, (0,))
    assert window.seek[:3] == ["-copyts", "-ss", f"{key - 1e-6:.6f}"]

    got = _export(src, start, tmp_path / "clip.mp4", 30)
    sound = _sound(tmp_path / "clip.mp4")
    monkeypatch.setattr(ffmpeg_utils, "indexed_seek", lambda *_a, **_k: None)
    assert clip_window(info, start, 1.0, (0,)).seek[2] == f"{key - 2:.3f}"
    before = _export(src, start, tmp_path / "before.mp4", 30)
    slack = _sound(tmp_path / "before.mp4")

    assert got == before == _shown(_frame_times(src), start, 30, 30)
    assert len(sound) == len(slack)
    if ext == "mp4":
        assert np.array_equal(sound, slack)
    else:
        click, was = (int(np.flatnonzero(np.abs(x) > 0.75)[0]) for x in (sound, slack))
        assert abs(click - was) <= 48


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
@pytest.mark.parametrize("after", [0.0, 0.002], ids=["on the key frame", "2 ms after a frame"])
def test_a_clip_read_from_its_key_frame_starts_on_the_frame_shown_at_its_start(
    tmp_path, monkeypatch, ext, after
):
    """#2253: the read of a clip whose sound comes from elsewhere (the sound files) starts at
    its key frame however close to it the clip starts: cut on a key frame of an H.264 with
    B-frames, or 2 ms after the frame that follows it, the clip starts on that frame."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(ffmpeg_utils, "KEY_SOUND_LEAD_S", 0.0)  # as without its sound
    src = numbered(tmp_path / f"rec.{ext}", 30, 6.0, "-g", "60")
    frames = _frame_times(src)
    key = next(k for k in keys(src) if k >= 1.9)
    n = next(i for i, (_, t) in enumerate(frames) if t >= key - 1e-4) + (1 if after else 0)
    number, at = frames[n]
    start = round(at + after, 3)
    assert clip_window(probe(src), start, 1.0, (0,)).seek[2] == f"{key - 1e-6:.6f}"

    assert _export(src, start, tmp_path / "clip.mp4", 30) == list(range(number, number + 30))
