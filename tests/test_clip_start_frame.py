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
    fields = {"fps": Fraction(30), "audio_streams": 2, "constant_rate": True}
    info = media_info(src, container=container, **fields)
    return clip_window(info, 61.2345, 4.5, tracks), scans


KEY = {"packets": [{"pts_time": "60.000000", "flags": "K__"}]}


def test_an_mp4_clip_reads_from_its_key_frame_by_the_files_own_timestamps(monkeypatch, tmp_path):
    window, scans = _window(monkeypatch, tmp_path, KEY)

    assert window == ClipWindow(
        ["-copyts", "-ss", "58.000", "-t", "9.734"],
        "setpts='max(0,PTS-(61.234000)/TB)',tpad=stop=1:stop_mode=clone,",
        "asetpts=PTS-(61.234000)/TB,atrim=0:4.500,",
    )
    assert scans == [("-read_intervals", "49.234%61.734")]


@pytest.mark.parametrize(
    ("container", "key", "tracks", "seek"),
    [
        ("mov,mp4,m4a,3gp,3g2,mj2", "60.000000", (), ["-ss", "59.999999", "-t", "7.735"]),
        ("matroska,webm", "60.000000", (0, 1), ["-ss", "58.000", "-t", "9.734"]),
        ("mov,mp4,m4a,3gp,3g2,mj2", "60.000000", (0, 1), ["-ss", "58.000", "-t", "9.734"]),
        ("mov,mp4,m4a,3gp,3g2,mj2", "61.000000", (), ["-ss", "60.999999", "-t", "6.735"]),
        ("mpegts", "60.000000", (0, 1), ["-ss", "58.000", "-t", "9.734"]),
        ("mpegts", "61.000000", (), ["-ss", "59.000", "-t", "8.734"]),
        ("matroska,webm", "60.000000", (), ["-ss", "59.999999", "-t", "7.735"]),
        ("matroska,webm", "61.150000", (), ["-ss", "61.149999", "-t", "6.585"]),
    ],
    ids=[
        "mp4 1.2 s after its key frame, without its sound",
        "mkv 1.2 s after it, with its sound",
        "mp4 1.2 s after it, with its sound",
        "mp4 0.2 s after it, without its sound",
        "mpegts",
        "mpegts without its sound",
        "mkv 1.2 s after it, without its sound",
        "mkv 0.08 s after it, without its sound",
    ],
)
def test_an_indexed_clip_is_read_from_its_key_frame_not_the_one_before(
    monkeypatch, tmp_path, container, key, tracks, seek
):
    """#2253: an MP4, MOV or MKV is seeked by its index to the key frame at or before the time
    asked for, so the read from 2 s before its key frame decoded the whole group of frames
    before it (a 2 s clip of a 4K 120 fps HEVC: 4.2 to 5.6 s against 2.4 s). A read whose sound
    is not used (the sound files give it) seeks to its key frame, to the microsecond; one whose
    sound is used keeps the 2 s however far after its key frame the clip starts (#2256: an exact
    seek changed the sound of a real 4-channel AAC track 7.7 s after it), as does an MPEG-TS,
    seeked by position. An MKV is seeked the same at any distance from its key frame (no later
    seek for ffmpeg's B-frame shift of a Matroska seek: #2256)."""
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
    assert window.seek == ["-copyts", "-ss", "8.000", "-t", "6.000"]


def _silent(src: Path, out: Path) -> Path:
    """``src`` stream-copied to ``out`` without its sound: its clips are read with no audio
    track in use, as when the sound files give their sound."""
    args = [find_tool("ffmpeg"), "-v", "error", "-y", "-i", str(src), "-an", "-c", "copy"]
    subprocess.run([*args, str(out)], check=True, timeout=120)
    return out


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
    src = _silent(numbered(tmp_path / f"raw.{ext}", 30, 6.0, "-g", "60"), tmp_path / f"rec.{ext}")
    frames = _frame_times(src)
    key = next(k for k in keys(src) if k >= 1.9)
    n = next(i for i, (_, t) in enumerate(frames) if t >= key - 1e-4) + (1 if after else 0)
    number, at = frames[n]
    start = round(at + after, 3)
    assert clip_window(probe(src), start, 1.0, ()).seek[2] == f"{key - 1e-6:.6f}"

    assert _export(src, start, tmp_path / "clip.mp4", 30) == list(range(number, number + 30))


def _slack_export(src: Path, start: float, out: Path, monkeypatch) -> list[int]:
    """The frame numbers of a clip of ``src`` from ``start`` read from 2 s before its key frame
    (the read with the slack, :func:`~cutpoint.ffmpeg_utils.key_seek`)."""
    with monkeypatch.context() as m:
        m.setattr(ffmpeg_utils, "indexed_seek", lambda *_a, **_k: None)
        return _export(src, start, out, 30)


@needs_ffmpeg
@pytest.mark.parametrize("after", [0.2, 0.6])
def test_an_mkv_with_b_frames_read_without_its_sound_starts_on_the_frame_shown_at_its_start(
    tmp_path, monkeypatch, after
):
    """#2256: ffmpeg moves a seek in an MKV with B-frames 3/23 s earlier, so the seek to just
    before the key frame lands on the key frame before it (slower). The clip still starts on the
    frame shown at its start: its frames are those of the read from 2 s before."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    raw = numbered(tmp_path / "raw.mkv", 30, 6.0, "-g", "60")
    src = _silent(raw, tmp_path / "rec.mkv")
    info = probe(src)
    assert info.audio_streams == 0
    key = next(k for k in keys(src) if k >= 3.9)
    start = round(key + after, 3)
    assert clip_window(info, start, 1.0, ()).seek[1:3] == ["-ss", f"{key - 1e-6:.6f}"]

    got = _export(src, start, tmp_path / "clip.mp4", 30)
    before = _slack_export(src, start, tmp_path / "before.mp4", monkeypatch)
    assert got == before == _shown(_frame_times(src), start, 30, 30)


@needs_ffmpeg
def test_an_mkv_with_uneven_frames_keeps_the_frame_on_screen_at_the_cut(tmp_path, monkeypatch):
    """#2256: an MKV read without its sound was seeked 3/23 s after its key frame (to make up
    for ffmpeg's earlier seek with B-frames) when the clip started that and a frame later. An
    MKV always probes as constant rate, but its frames may be uneven: with the two frames at
    key+0.133 and key+0.167 missing, the frame at key+0.100 is on screen at a cut at key+0.17,
    began before that seek and was trimmed away: the clip opened on the next frame, twice
    (``[66, 66, 67, ...]`` for ``[63, 66, 67, ...]``). It now starts as the read from 2 s
    before."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = tmp_path / "rec.mkv"
    vf = NUMBERED.format(n="N") + r",select='not(between(mod(n\,60)\,4\,5))'"
    args = [find_tool("ffmpeg"), "-v", "error", "-y"]
    args += ["-f", "lavfi", "-i", f"color=gray:s={W}x{H}:r=30:d=6", "-vf", vf]
    args += ["-fps_mode", "passthrough", "-c:v", "libx264", "-x264-params", "keyint=600:bframes=2"]
    args += ["-force_key_frames", "expr:gte(t,n_forced*2)", "-sc_threshold", "0"]
    subprocess.run([*args, "-pix_fmt", "yuv420p", str(src)], check=True, timeout=120)
    info = probe(src)
    assert info.constant_rate and info.audio_streams == 0
    key = next(k for k in keys(src) if k >= 1.9)
    frames = _frame_times(src)
    n = next(i for i, (_, t) in enumerate(frames) if t >= key - 1e-4)
    after = [(number, round(t - key, 3)) for number, t in frames[n : n + 5]]
    assert after == [(60, 0.0), (61, 0.033), (62, 0.067), (63, 0.1), (66, 0.2)]  # the gap
    start = round(key + 0.17, 3)

    got = _export(src, start, tmp_path / "clip.mp4", 30)
    assert got[:2] == [63, 66]
    assert got == _slack_export(src, start, tmp_path / "before.mp4", monkeypatch)
