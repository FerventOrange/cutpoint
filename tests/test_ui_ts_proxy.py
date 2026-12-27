"""A range proxy of an MPEG-TS/PS starts on the frame at its ``lo``, not on the next key frame
(#2091); a proxy of any other container is built with the arguments it always had."""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from _tsmedia import join_parts, keys, make_part, numbered, numbers
from conftest import media_info, needs_ffmpeg
from cutpoint import ffmpeg_utils, stage, tsrepair, ui
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import find_tool, probe
from cutpoint.ui import media

SR = 48000
SCALE = "scale=-2:min(720\\,ih)"


def _before(real, out, audio_streams, *, encoder=None, color="", lo=None, hi=None):
    """``proxy_args`` as it was before #2091."""
    audio = (
        ["-filter_complex", f"{ffmpeg_utils.clocked_mix(range(audio_streams))}[a]", "-map", "[a]"]
        if audio_streams > 1
        else ["-map", "0:a:0?"]
    )
    codec = (
        [*encoder.args(media.PROXY_GPU_QUALITY)]
        + (media.PROXY_NVENC_RATE if encoder.kind == "nvenc" else [])
        if encoder
        else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-pix_fmt", "yuv420p"]
    )
    vf = f"{SCALE},{color},format=yuv420p" if color else SCALE
    if encoder:
        vf = encoder.chain(vf)
    start = ["-ss", f"{lo:.3f}"] if lo is not None else []
    length = ["-t", f"{hi - (lo or 0.0):.3f}"] if hi is not None else []
    return [
        "ffmpeg", "-y", "-nostdin", "-v", "error", *start, "-i", str(real), "-map", "0:V:0",
        *audio, "-vf", vf, *codec,
        *(media.BT709_TAGS if color and color != media.TV_RANGE else []), *length,
        "-g", "30", "-fpsmax", "30",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out),
    ]  # fmt: skip


@pytest.fixture
def fake_probe(monkeypatch, tmp_path):
    """A source file that probes as ``container``; ffprobe's packets are one key frame."""
    seen = []

    def make(container: str, name: str):
        src = tmp_path / name
        src.write_bytes(b"")
        info = media_info(src, container=container, fps=Fraction(30), fstart=1.4)
        packets = [{"pts_time": "19.400000", "flags": "K__"}, {"pts_time": "19.5", "flags": "___"}]

        def scan(*_a, **_k):
            seen.append(1)
            return {"packets": packets}

        for mod in (media, ffmpeg_utils):
            monkeypatch.setattr(mod, "probe", lambda _p: info)
        monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", scan)
        return src, seen

    return make


@pytest.mark.parametrize(
    ("container", "name"), [("mov,mp4,m4a,3gp,3g2,mj2", "v.mp4"), ("matroska,webm", "v.mkv")]
)
@pytest.mark.parametrize("streams", [1, 3])
@pytest.mark.parametrize("enc", [None, "nvenc"])
@pytest.mark.parametrize("window", [None, (19.0, 49.5)])
def test_a_proxy_of_another_container_has_the_arguments_it_always_had(
    fake_probe, container, name, streams, enc, window
):
    src, scans = fake_probe(container, name)
    encoder = ui.VideoEncoder(enc, None) if enc else None
    color = "zscale=t=bt709" if enc else ""
    lo, hi = window or (None, None)
    got = ui.proxy_args(src, Path("o.mp4"), streams, encoder=encoder, color=color, lo=lo, hi=hi)
    assert got == _before(src, "o.mp4", streams, encoder=encoder, color=color, lo=lo, hi=hi)
    assert not scans


@pytest.mark.parametrize(
    ("container", "name"),
    [("matroska,webm", "rec.ts"), ("mpegts", "rec.ts"), ("mpeg", "rec.mpg")],
    ids=["a Matroska copy", "an MPEG-TS copy", "an MPEG-PS copy"],
)
@pytest.mark.parametrize("streams", [1, 3])
@pytest.mark.parametrize("window", [None, (19.0, 49.5)])
def test_a_proxy_of_a_recording_read_through_its_copy_reads_the_copy(
    fake_probe, monkeypatch, container, name, streams, window
):
    """``probe`` is of the timeline copy and the proxy's ffmpeg reads the copy too: a Matroska
    one plainly, as always but from the copy; a range of a TS or PS one is placed by the copy's
    own timestamps (``-copyts``), as a range of any MPEG-TS/PS is."""
    src, scans = fake_probe(container, name)
    copy = src.with_name("timeline.copy")
    monkeypatch.setattr(stage, "timeline_copy", lambda _p: str(copy))
    lo, hi = window or (None, None)
    got = ui.proxy_args(src, Path("o.mp4"), streams, lo=lo, hi=hi)
    assert got[got.index("-i") + 1] == str(copy)
    if container == "matroska,webm" or window is None:
        assert got == _before(copy, "o.mp4", streams, lo=lo, hi=hi)
        assert not scans
    else:
        assert got[got.index("-i") - 3 : got.index("-i")] == ["-copyts", "-ss", "16.000"]


def test_a_ts_range_proxy_places_picture_and_sound_by_the_files_timestamps(fake_probe):
    """The picture is read from the key frame before ``lo`` and trimmed to the frame at it; each
    audio track is put on the same clock (``-copyts`` keeps the file's timestamps)."""
    src, _ = fake_probe("mpegts", "rec.ts")
    seek = ["-copyts", "-ss", "16.000"]
    head = "trim=start=20.383333,setpts='max(0,PTS-(20.400000)/TB)',"
    place = "asetpts=PTS-(20.400000)/TB,atrim=0:30.500,"
    one = ui.proxy_args(src, Path("o.mp4"), 1, lo=19.0, hi=49.5)
    assert one[one.index("-i") - 3 : one.index("-i") + 2] == [*seek, "-i", str(src)]
    assert one[one.index("-vf") + 1] == f"{head}{SCALE}"
    assert one[one.index("-filter_complex") + 1] == f"[0:a:0]{place[:-1]}[a]"
    assert one[one.index("-t") + 1] == "30.500"
    two = ui.proxy_args(src, Path("o.mp4"), 2, lo=19.0, hi=49.5)
    mix = ffmpeg_utils.clocked_mix(range(2), 0, place + ffmpeg_utils.AUDIO_CLOCK)
    assert two[two.index("-filter_complex") + 1] == f"{mix}[a]"
    none = ui.proxy_args(src, Path("o.mp4"), 0, lo=19.0, hi=49.5)
    assert "0:a:0?" in none and "-filter_complex" not in none
    enc = ui.VideoEncoder("vaapi", "/dev/dri/renderD128")
    gpu = ui.proxy_args(src, Path("o.mp4"), 1, encoder=enc, lo=19.0, hi=49.5)
    vf = gpu[gpu.index("-vf") + 1]
    assert vf.startswith(f"{head}{SCALE},") and vf.endswith("hwupload")
    whole = ui.proxy_args(src, Path("o.mp4"), 1)
    assert whole == _before(src, "o.mp4", 1)


def test_a_range_proxy_whose_source_cannot_be_probed_is_read_plainly(monkeypatch, tmp_path, caplog):
    """A preview never fails because of the key frame scan: today's arguments, logged."""

    def broken(_p):
        raise FFmpegError("no probe")

    monkeypatch.setattr(media, "probe", broken)
    src = tmp_path / "rec.ts"
    with caplog.at_level(logging.DEBUG, logger=media.logger.name):
        got = ui.proxy_args(src, Path("o.mp4"), 2, lo=19.0, hi=49.5)
    assert got == _before(src, "o.mp4", 2, lo=19.0, hi=49.5)
    assert "read plainly" in caplog.text


def test_a_range_proxy_whose_key_frame_scan_fails_reads_a_lead_before_lo(
    fake_probe, monkeypatch, caplog
):
    """The probe works, the scan does not: the helper reads from its lead before ``lo``, by
    timestamps, and logs it; the preview still builds."""
    src, _ = fake_probe("mpegts", "rec.ts")

    def broken(*_a, **_k):
        raise FFmpegError("no scan")

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", broken)
    with caplog.at_level(logging.DEBUG, logger=ffmpeg_utils.logger.name):
        got = ui.proxy_args(src, Path("o.mp4"), 1, lo=19.0, hi=49.5)
    assert got[got.index("-i") - 3 : got.index("-i")] == ["-copyts", "-ss", "7.000"]
    assert "key frames not read" in caplog.text


def _clicks(path: Path) -> np.ndarray:
    """Sample indices where the clicks of ``path``'s first audio track start."""
    args = [find_tool("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0:a:0"]
    args += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    data = subprocess.run(args, check=True, capture_output=True, timeout=120).stdout
    loud = np.abs(np.frombuffer(data, np.float32)) > 0.3
    return np.flatnonzero(loud & ~np.concatenate(([False], loud[:-1])))


@needs_ffmpeg
@pytest.mark.parametrize("streams", [1, 2])
def test_a_ts_range_proxy_starts_on_the_frame_at_lo_with_its_sound_in_place(tmp_path, streams):
    """#2091: an input seek into an MPEG-TS lands after the key frame before ``lo``, nothing is
    decoded up to the next one and the proxy's picture was frozen on that key frame's for up to
    a key frame interval, while its sound was exact."""
    src = numbered(tmp_path / "rec.ts", 25, 22.0, "-g", "50", "-bf", "2")
    if streams == 2:
        two = tmp_path / "two.ts"
        cmd = [find_tool("ffmpeg"), "-v", "error", "-y", "-i", str(src), "-map", "0:v"]
        cmd += ["-map", "0:a", "-map", "0:a", "-c", "copy", str(two)]
        subprocess.run(cmd, check=True, timeout=120)
        src = two
    info = probe(src)
    assert info.fstart > 1.0 and info.audio_streams == streams
    lo = next(k for k in keys(src) if k > 9.0) + 1.0
    out = tmp_path / "proxy.mp4"
    args = ui.proxy_args(src, out, streams, lo=lo, hi=lo + 4.0)
    subprocess.run([find_tool("ffmpeg"), *args[1:]], check=True, timeout=120)

    got = numbers(out)
    frame = (lo - info.vstart) * 25  # the source frame at ``lo``
    assert abs(got[0] - frame) <= 1, (got[0], frame)
    assert got[30] - got[0] in (29, 30)  # it runs, not frozen
    assert abs(len(got) - 100) <= 1
    clicks = _clicks(src) / SR + info.astart  # s, from the file's start
    want = (next(c for c in clicks if c >= lo) - lo) * SR  # where a plain input seek puts it
    assert abs(_clicks(out)[0] - want) <= 48  # 1 ms


def _streams(path: Path) -> tuple[set[str], float]:
    """The kinds of streams of ``path`` and its length (s)."""
    data = ffmpeg_utils.ffprobe_json(path, entries="stream=codec_type:format=duration")
    return {s["codec_type"] for s in data["streams"]}, float(data["format"]["duration"])


@needs_ffmpeg
def test_a_range_proxy_of_a_recording_read_through_a_ts_copy_is_not_empty(tmp_path, monkeypatch):
    """A recording at 601 s whose clock jumps back is read through a stream copy that starts at
    1.4 s, here an MPEG-TS one: a window placed by the copy's clock (``-copyts``) and run on the
    recording was an MP4 with no streams, exit 0, kept as a ready window. It reads the copy."""
    parts = [make_part(tmp_path, "a.ts", off=600.0), make_part(tmp_path, "b.ts", off=10.0)]
    src = join_parts(tmp_path / "rec.ts", *parts)
    tsrepair.prepare_sources([src])
    kept = Path(stage.timeline_copy(str(src)) or "")
    copy = tmp_path / "copy.ts"
    remux = [find_tool("ffmpeg"), "-v", "error", "-y", "-i", str(kept), "-map", "0"]
    subprocess.run([*remux, "-c", "copy", "-f", "mpegts", str(copy)], check=True, timeout=120)
    info = dataclasses.replace(probe(copy), path=src)
    with stage.unrepaired():
        original = probe(src).fstart
    assert ffmpeg_utils.ts_clock(info) and info.fstart < 10.0 < original  # 601 s against 1.5 s
    monkeypatch.setattr(stage, "timeline_copy", lambda _p: str(copy))
    monkeypatch.setattr(media, "probe", lambda _p: info)
    assert ffmpeg_utils.timeline_read(info)

    out = tmp_path / "window.mp4"
    args = ui.proxy_args(src, out, 1, lo=1.0, hi=3.0)
    assert args[args.index("-i") + 1] == str(copy)
    subprocess.run([find_tool("ffmpeg"), *args[1:]], check=True, timeout=120)

    kinds, length = _streams(out)
    assert kinds == {"video", "audio"}
    assert length == pytest.approx(2.0, abs=0.3)


@needs_ffmpeg
def test_a_range_proxy_after_a_join_shows_the_picture_played_there(tmp_path):
    """A joined MPEG-TS whose clock jumps back at 8 s is read through its timeline copy: a range
    proxy from after the join reads the copy and starts on the frame played there, as stills
    and exports do. (A real recording read itself there showed a picture 20 s off, or none;
    this short synthetic one is read right either way.)"""
    a = numbered(tmp_path / "a0.ts", 25, 8.0, "-g", "50")
    shifted = [find_tool("ffmpeg"), "-v", "error", "-y", "-i", str(a), "-c", "copy"]
    subprocess.run(
        [*shifted, "-output_ts_offset", "600", str(tmp_path / "a.ts")], check=True, timeout=120
    )
    b = numbered(tmp_path / "b.ts", 25, 8.0, "-g", "50", first=1000)
    src = join_parts(tmp_path / "rec.ts", tmp_path / "a.ts", b)
    tsrepair.prepare_sources([src])
    assert stage.timeline_copy(str(src))
    out = tmp_path / "window.mp4"
    args = ui.proxy_args(src, out, 1, lo=11.0, hi=14.0)
    subprocess.run([find_tool("ffmpeg"), *args[1:]], check=True, timeout=120)

    got = numbers(out)
    assert abs(got[0] - 1075) <= 2, got[:3]  # 3 s into the second part
    assert abs(len(got) - 75) <= 1


@pytest.mark.parametrize(
    ("copy_read", "proxy", "envelope"),
    [
        (False, "0123456789abcdef", "0123456789abcdef-{v}.json"),
        (True, None, "0123456789abcdef-{v}-c.json"),
    ],
    ids=["a recording read as it is", "a recording read through its copy"],
)
def test_only_the_previews_of_a_recording_read_through_its_copy_are_named_anew(
    copy_read, proxy, envelope
):
    """Its proxies and waveform made before read the recording itself (wrong after a join):
    they get names of their own, made once again; every other source keeps its names."""
    media = ui.Media()
    key = "0123456789abcdef"
    media.probed[key] = (False, 10.0, 1, "")
    if copy_read:
        media.copy_reads.add(key)
    named = media._proxy_key(key)
    assert named == (proxy or hashlib.sha1(f"{key}||copy-read".encode()).hexdigest()[:16])
    assert media._envelope_name(key, False, False, copy_read) == envelope.format(
        v=ui.ENVELOPE_VERSION
    )
    media.shutdown()


@needs_ffmpeg
def test_a_window_with_no_picture_is_a_failed_window_not_a_ready_one(tmp_path, monkeypatch):
    """An ffmpeg that exits 0 with an MP4 holding no stream (a read past the end of the source
    does) is reported as failed and not kept as the preview of that range."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = tmp_path / "src.mp4"
    cmd = [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=d=3:r=10"]
    subprocess.run([*cmd, "-c:v", "libx264", str(src)], check=True, timeout=120)
    project = tmp_path / "proj"
    project.mkdir()
    key = ui.Media.key(src) or ""
    handler = ui.Media()
    try:
        handler._build_window(ui.ProxyWindow(project, src, key, 5000, 5200, 0, ""))
    finally:
        handler.shutdown()
    folder = project / ui.UI_DIR / "proxy"
    assert not list(folder.glob("*.mp4"))
    assert handler.failed_windows(project, str(src), key) == [
        (5000, 5200, "ffmpeg wrote no picture")
    ]
