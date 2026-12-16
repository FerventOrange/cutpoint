"""Clips without any sound in their range get a silent track as long as the clip (#1955), and a
damaged spot is noticed although that track has full length (#1952). ffmpeg 7 and later fail on
such a clip, 6.1 leaves the audio stream out: the tests run as the ffmpeg here does and with
:func:`as_ffmpeg_7`."""

from __future__ import annotations

import itertools
import re
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from conftest import media_info, needs_ffmpeg
from cutpoint import assemble, encode, ffmpeg_utils
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import VideoEncoder, decode_pcm, find_tool, probe
from cutpoint.pano import project, render
from pano_helpers import x3clip

LENGTH = 12.0  # of every source (s)
CLIP = (5.0, 7.0)
CUT = 8.0  # where the damaged sources stop (s)
FMT = encode.OutputFormat(64, 48, 25)
PEAKS = encode.PeakPlan("light", -0.1, (0.0,)).filter(0)
Spans = tuple[tuple[float, float], ...]  # (start, end) of each track (s)

EMPTY_AUDIO = (
    "ffmpeg failed (exit 234):\n"
    "[aost#0:1/aac @ 0x5581] Could not open encoder before EOF\n"
    "[aost#0:1/aac @ 0x5581] Task finished with error code: -22 (Invalid argument)\n"
    "[out#0/mp4 @ 0x5582] Nothing was written into output file, because at least one of its "
    "streams received no packets."
)


def _make(
    out: Path, spans: Spans, *extra: str, rate: str = "25", video: float = LENGTH, vf: str = "null"
) -> Path:
    args = [find_tool("ffmpeg"), "-v", "error", "-y"]
    args += ["-f", "lavfi", "-i", f"testsrc=size=64x48:rate={rate}:duration={video}"]
    for tone, (start, end) in zip((440, 1000), spans, strict=False):
        args += ["-itsoffset", str(start), "-f", "lavfi"]
        args += ["-i", f"sine=f={tone}:d={end - start}:sample_rate=48000"]
    args += [a for i in range(len(spans) + 1) for a in ("-map", str(i))]
    args += ["-vf", vf, "-fps_mode", "vfr", "-c:v", "libx264", "-preset", "ultrafast"]
    args += ["-g", "10", "-pix_fmt", "yuv420p", "-c:a", "aac", *extra]
    subprocess.run([*args, str(out)], check=True)
    return out


def _cut_off(src: Path, at: float) -> Path:
    """``src`` ends in its data where the picture of ``at`` s starts, though its header says
    that it goes on."""
    packets = ffmpeg_utils.ffprobe_json(src, entries="packet=pts_time,pos", streams="v:0")
    pos = min(int(p["pos"]) for p in packets["packets"] if float(p["pts_time"]) >= at)
    out = src.with_stem(f"{src.stem}-cut")
    out.write_bytes(src.read_bytes()[:pos])
    return out


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """``source(ext, *spans)``: the generated file, made once; ``cut`` cuts it off at CUT."""
    folder = tmp_path_factory.mktemp("without-sound")
    made: dict[tuple, Path] = {}

    def get(ext: str, *spans: tuple[float, float], cut: bool = False) -> Path:
        key = (ext, spans)
        if key not in made:
            extra = ["-movflags", "+faststart"] if ext == "mp4" else []
            made[key] = _make(folder / f"{len(made)}.{ext}", spans, *extra)
        if cut and (*key, "cut") not in made:
            made[*key, "cut"] = _cut_off(made[key], CUT)
        return made[(*key, "cut") if cut else key]

    return get


def _as_ffmpeg_7(args, real, **kw) -> str:
    """``real(args)``, failing as ffmpeg 7 and later do when the audio comes out empty."""
    text = real(args, **kw)
    if "framecrc" in args:
        empty = not re.search(r"(?m)^0,", text)
    else:
        streams = ffmpeg_utils.ffprobe_json(args[-1], show_streams=True)["streams"]
        empty = "[a]" in args and all(s["codec_type"] != "audio" for s in streams)
    if empty:
        raise FFmpegError(EMPTY_AUDIO)
    return text


@pytest.fixture(params=["this ffmpeg", "as ffmpeg 7"])
def runs(request, monkeypatch) -> list[list[str]]:
    """The export's ffmpeg runs, flat and 360 (without the check for sound)."""
    calls: list[list[str]] = []
    real = ffmpeg_utils.run

    def run(args, **kw):
        if "framecrc" not in args:
            calls.append(args)
        return (
            real(args, **kw) if request.param == "this ffmpeg" else _as_ffmpeg_7(args, real, **kw)
        )

    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(encode, "run", run)
    monkeypatch.setattr(render, "run", run)
    monkeypatch.setattr(encode, "export_tracks", lambda _src, n, *_a, **_k: tuple(range(n)))
    return calls


def _export(src: Path, out: Path, clip=CLIP, fade: float = 0.0, peaks: str = ""):
    return encode.export_clip_checked(src, probe(src), *clip, out, FMT, False, None, fade, peaks)


def _check_silent(out: Path, length: float) -> None:
    got = probe(out)
    assert got.audio_streams == 1
    assert got.vduration == pytest.approx(length, abs=0.041)
    assert got.audio_duration == pytest.approx(length, abs=0.025)
    assert np.abs(decode_pcm(out, sr=16000)).max() <= 1


# --- silence -----------------------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ends", "ext", "fade", "peaks"),
    [
        ((4.0,), "mp4", 0.0, ""),
        ((4.0,), "mp4", 0.1, ""),
        ((4.0, 3.0), "mp4", 0.1, PEAKS),
        ((4.0,), "mkv", 0.1, PEAKS),
        ((4.0, 3.0), "mkv", 0.0, ""),
        ((4.0,), "ts", 0.0, ""),
        ((4.0, 3.0), "ts", 0.1, PEAKS),
    ],
)
def test_a_clip_after_the_sound_is_silent(source, tmp_path, runs, ends, ext, fade, peaks):
    out = tmp_path / "clip.mp4"
    assert _export(source(ext, *((0.0, e) for e in ends)), out, CLIP, fade, peaks) is None
    _check_silent(out, 2.0)
    assert len(runs) == 2


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ext", "clip"),
    [("mp4", (1.0, 1.4)), ("mkv", (10.0, 12.0)), ("ts", (1.0, 3.0)), ("ts", (10.0, 12.0))],
)
def test_a_clip_before_the_sound_a_short_one_and_one_at_the_end(source, tmp_path, runs, ext, clip):
    out = tmp_path / "clip.mp4"
    assert _export(source(ext, (6.5, 8.0)), out, clip) is None
    _check_silent(out, clip[1] - clip[0])


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
def test_a_clip_in_a_gap_of_the_sound_is_silent(tmp_path, runs, ext):
    parts = "between(t,0,3)+between(t,9,12)"
    src = _make(tmp_path / f"gap.{ext}", ((0.0, LENGTH),), "-af", f"aselect='{parts}'")
    out = tmp_path / "clip.mp4"
    assert _export(src, out) is None
    _check_silent(out, 2.0)


@needs_ffmpeg
def test_a_clip_with_sound_is_exported_once_as_before(source, tmp_path, runs):
    """Also one that holds only a little of it, whose audio keeps its own end."""
    for clip, length in (((1.0, 3.0), 2.0), ((3.5, 5.5), 0.5)):
        runs.clear()
        out = tmp_path / "clip.mp4"
        assert _export(source("mp4", (0.0, 4.0)), out, clip) is None
        assert len(runs) == 1
        assert encode.SILENCE not in runs[0]
        assert probe(out).audio_duration == pytest.approx(length, abs=0.05)
        assert np.abs(decode_pcm(out, sr=16000)).max() > 1000


@needs_ffmpeg
def test_sound_that_cannot_be_decoded_is_silence(source, tmp_path, runs):
    src = source("ts", (0.0, LENGTH))
    packets = ffmpeg_utils.ffprobe_json(src, entries="packet=pos", streams="a:0")["packets"]
    data = bytearray(src.read_bytes())
    pid = data[int(packets[0]["pos"]) + 1] & 0x1F, data[int(packets[0]["pos"]) + 2]
    for at in range(0, len(data), 188):  # the audio's TS packets lose what they carry
        if (data[at + 1] & 0x1F, data[at + 2]) == pid and not data[at + 1] & 0x40:
            data[at + 4 : at + 188] = bytes(184)
        elif (data[at + 1] & 0x1F, data[at + 2]) == pid:
            data[at + 40 : at + 188] = bytes(148)
    bad, out = tmp_path / "bad.ts", tmp_path / "clip.mp4"
    bad.write_bytes(data)

    rec = _export(bad, out)

    assert rec is None or rec["failure_time"] is None
    _check_silent(out, 2.0)


@needs_ffmpeg
@pytest.mark.parametrize("how", ["copy", "encode", "crossfade"])
def test_a_silent_clip_joins_with_others(source, tmp_path, runs, how):
    src = source("mp4", (0.0, 4.0))
    files = [tmp_path / f"{i}.mp4" for i in range(3)]
    for out, clip in zip(files, [(0.5, 2.5), CLIP, (1.0, 3.0)], strict=True):
        _export(src, out, clip, 0.1)
    infos, final = [probe(f) for f in files], tmp_path / "final.mp4"

    if how == "copy":
        assemble.concat_copy(files, final, infos)
    elif how == "encode":
        assemble.concat_reencode(files, infos, final)
    else:
        assemble.crossfade(files, infos, final, 0.2)

    length = 6.0 - (0.4 if how == "crossfade" else 0.0)
    got = probe(final)
    assert got.vduration == pytest.approx(length, abs=0.05)
    assert got.audio_duration == pytest.approx(length, abs=0.05)
    pcm = np.abs(decode_pcm(final, sr=16000))
    for t, sound in ((1.0, True), (length / 2, False), (length - 1.0, True)):
        assert (pcm[round((t - 0.25) * 16000) : round((t + 0.25) * 16000)].max() > 1000) == sound


@needs_ffmpeg
def test_the_loudness_of_a_span_without_sound_has_no_blocks(source):
    assert ffmpeg_utils.clip_momentary(source("mp4", (0.0, 4.0)), 1, 5.0, 2.0) == []


# --- a damaged spot ----------------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
@pytest.mark.parametrize("spans", [(), ((0.0, 4.0),)], ids=["no audio", "sound ended"])
def test_a_cut_off_recording_is_trimmed_and_reported(source, tmp_path, runs, spans, ext):
    out = tmp_path / "clip.mp4"
    rec = _export(source(ext, *spans, cut=True), out, (6.0, 10.0))

    assert rec is not None
    assert rec["failure_time"] == pytest.approx(CUT, abs=0.2)
    assert rec["retried"] is True
    assert rec["end"] == pytest.approx(rec["failure_time"] - encode.SAFE_END_MARGIN_S, abs=0.002)
    _check_silent(out, rec["end"] - 6.0)
    assert len(runs) == (6 if spans else 3)


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
@pytest.mark.parametrize("spans", [(), ((0.0, 4.0),)], ids=["no audio", "sound ended"])
@pytest.mark.parametrize("rate", ["1", "held"])
def test_low_and_variable_frame_rates_are_not_damage(tmp_path, runs, spans, ext, rate):
    vf = "select='not(between(t,5.5,8.5))'" if rate == "held" else "null"
    fps = "25" if rate == "held" else rate
    src = _make(tmp_path / f"src.{ext}", spans, rate=fps, vf=vf)
    for clip in ((4.5, 7.0), (9.5, 12.0)):
        assert _export(src, tmp_path / "clip.mp4", clip) is None


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv", "ts"])
def test_a_video_that_ends_before_the_audio_is_not_damage(tmp_path, runs, ext):
    parts = "between(t,0,3)+between(t,11,12)"
    src = _make(tmp_path / f"v.{ext}", ((0.0, LENGTH),), "-af", f"aselect='{parts}'", video=9.0)
    out = tmp_path / "clip.mp4"
    assert _export(src, out, (7.0, 10.0)) is None
    assert probe(out).audio_duration == pytest.approx(3.0, abs=0.025)


@pytest.mark.parametrize(
    ("fps", "last", "got", "complete"),
    [
        (25, 20.0, 5.0, True),
        (25, 20.0, 4.71, True),
        (25, 20.0, 4.6, False),
        (1, 20.0, 4.0, True),  # a frame of the source
        (1, 20.0, 3.0, False),
        (25, 13.0, 3.0, True),  # the video ends there
        (25, 13.0, 2.0, False),
    ],
)
def test_the_video_a_clip_can_have(fps, last, got, complete):
    info = media_info(duration=20.0, vduration=last, fps=Fraction(fps))
    assert encode.video_complete([info], 10.0, 15.0, got) is complete


@pytest.mark.parametrize(
    ("tags", "end"),
    [
        ({"DURATION": "00:00:09.500000000"}, 9.0),  # ffmpeg: the end on the file's clock
        ({"DURATION": "00:00:07.000000000", "_STATISTICS_TAGS": "DURATION"}, 8.0),  # a length
        ({}, 12.0),
    ],
)
def test_the_end_of_the_video_in_an_mkv(monkeypatch, tags, end):
    streams = [{"index": 0, "tags": {"DURATION": "00:00:11.000000000"}}, {"index": 1, "tags": tags}]
    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", lambda *_a, **_k: {"streams": streams})
    info = media_info(duration=12.0, container="matroska,webm", vindex=1, vstart=1.0, fstart=0.5)
    assert ffmpeg_utils.video_end(info) == pytest.approx(end)


# --- failures and encoders ---------------------------------------------------------------------


def _fake(monkeypatch, tmp_path, results, *, sound: bool):
    """Export a clip with ``run`` giving ``results`` in order (an error text is raised, None is
    a clip); returns the (encoder, silent) of each export run as they come."""
    calls: list[tuple[str, bool]] = []
    queue = iter(results)

    def run(args, **_kw):
        if "framecrc" in args:
            if not sound:
                raise FFmpegError(EMPTY_AUDIO)
            return "0, 0, 0, 1024, 4096, 0x1\n"
        calls.append((args[args.index("-c:v") + 1], encode.SILENCE in args))
        error = next(queue)
        if error:
            raise FFmpegError(error)
        Path(args[-1]).write_bytes(b"x")
        return ""

    monkeypatch.setattr(encode, "run", run)
    monkeypatch.setattr(encode, "probe", lambda p: media_info(Path(p), duration=2.0))
    monkeypatch.setattr(encode, "warn_if_log", lambda *_a: None)

    def export():
        info = media_info(tmp_path / "src.mp4")
        out = tmp_path / "clip.mp4"
        return encode.export_clip_checked(info.path, info, 0.0, 2.0, out, FMT, False)

    return export, calls


@pytest.fixture
def gpu(monkeypatch):
    """An NVENC found by "auto"."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "auto")
    monkeypatch.setattr(ffmpeg_utils, "video_encoder", lambda: VideoEncoder("nvenc"))
    monkeypatch.setattr(ffmpeg_utils, "_forget_probe", lambda _ident: None)
    ffmpeg_utils.forget_gpu_encode_failure()
    yield
    ffmpeg_utils.forget_gpu_encode_failure()


def test_silence_is_made_with_the_gpu_encoder_without_a_fallback(
    gpu, monkeypatch, tmp_path, caplog
):
    export, calls = _fake(monkeypatch, tmp_path, [EMPTY_AUDIO, None], sound=False)
    caplog.set_level("WARNING")
    assert export() is None
    assert calls == [("h264_nvenc", False), ("h264_nvenc", True)]
    assert caplog.records == []
    assert not ffmpeg_utils._gpu_off()


NVENC_FAILED = (
    "[h264_nvenc @ 0x1] No capable devices found\n"
    "[vost#0:0/h264_nvenc @ 0x2] Error while opening encoder\n" + EMPTY_AUDIO.split("\n", 1)[1]
)


def test_a_failed_gpu_encoder_never_silences_a_clip_with_sound(gpu, monkeypatch, tmp_path):
    """Its messages end as those of empty audio do."""
    export, calls = _fake(monkeypatch, tmp_path, [NVENC_FAILED, None], sound=True)
    assert export() is None
    assert calls == [("h264_nvenc", False), ("libx264", False)]


def test_a_failed_gpu_encoder_on_a_clip_without_sound(gpu, monkeypatch, tmp_path):
    results = [NVENC_FAILED, NVENC_FAILED, None]
    export, calls = _fake(monkeypatch, tmp_path, results, sound=False)
    assert export() is None
    assert calls == [("h264_nvenc", False), ("h264_nvenc", True), ("libx264", True)]


@pytest.mark.parametrize(
    ("error", "sound"),
    [("No space left on device", False), (f"Error reinitializing filters!\n{EMPTY_AUDIO}", True)],
)
def test_other_failures_stay_failures(monkeypatch, tmp_path, error, sound):
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    export, calls = _fake(monkeypatch, tmp_path, [error], sound=sound)
    with pytest.raises(FFmpegError) as got:
        export()
    assert str(got.value) == error
    assert calls == [("libx264", False)]


# --- 360 ---------------------------------------------------------------------------------------


def _render(src: Path, out: Path, start: float, end: float, **kw) -> dict:
    clip = x3clip(lrv=str(src), fps=25.0, frames=300, duration=LENGTH)
    path = {"keys": [{"t": t, "yaw": 10.0, "pitch": 0.0, "fov": 90.0} for t in (0.0, LENGTH)]}
    return render.render_segment(
        clip, path, start, end, out, fmt=render.Format360(64, 48, 25),
        src=project.RenderSource("sdk", (str(src),), "equirect", True, False, "test"), **kw,
    )  # fmt: skip


@needs_ffmpeg
@pytest.mark.parametrize(("fade", "peaks"), [(0.0, ""), (0.25, PEAKS)])
def test_a_360_clip_after_the_sound_is_silent(source, tmp_path, runs, fade, peaks):
    out = tmp_path / "clip.mp4"
    rec = _render(source("mp4", (0.0, 4.0)), out, *CLIP, audio_fade=fade, peaks=peaks)
    assert rec["read_error"] is None
    _check_silent(out, 2.0)
    assert len(runs) == 2


@needs_ffmpeg
def test_a_360_clip_with_sound_is_rendered_once(source, tmp_path, runs):
    assert _render(source("mp4", (0.0, 4.0)), tmp_path / "c.mp4", 1.0, 3.0)["read_error"] is None
    assert len(runs) == 1


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
@pytest.mark.parametrize("spans", [(), ((0.0, 4.0),)], ids=["no audio", "sound ended"])
def test_a_cut_off_360_recording_is_reported_and_ends_with_its_video(
    source, tmp_path, runs, spans, ext
):
    out = tmp_path / "clip.mp4"
    rec = _render(source(ext, *spans, cut=True), out, 6.0, 10.0)["read_error"]
    assert rec["failure_time"] == pytest.approx(CUT, abs=0.2)
    _check_silent(out, rec["end"] - 6.0)


def test_empty_audio_is_not_a_failure_of_the_360_gpu_decoder(monkeypatch, tmp_path, caplog):
    decoder = ffmpeg_utils.HwDecoder("cuda", None)
    calls: list[tuple[bool, bool]] = []
    results = itertools.chain([EMPTY_AUDIO], itertools.repeat(None))

    def run(args, **_kw):
        calls.append(("-hwaccel" in args, encode.SILENCE in args))
        if error := next(results):
            raise FFmpegError(error)
        Path(args[-1]).write_bytes(b"x")
        return ""

    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(render, "gpu_pass_for", lambda _p: decoder)
    monkeypatch.setattr(render, "has_sound", lambda *_a: False)
    monkeypatch.setattr(render, "run", run)
    monkeypatch.setattr(render, "probe", lambda p: media_info(Path(p), duration=2.0))
    caplog.set_level("WARNING")

    assert _render(tmp_path / "v.mp4", tmp_path / "c.mp4", *CLIP)["read_error"] is None
    assert calls == [(True, False), (True, True)]
    assert caplog.records == []
