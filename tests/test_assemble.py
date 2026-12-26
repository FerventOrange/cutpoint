"""assemble: cut joins keep the rebuilt audio on the stream-copied video (#235)."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from assemble_helpers import SHORT, export_clips
from conftest import media_info, needs_ffmpeg
from cutpoint import assemble, encode, ffmpeg_utils, jsonout, reset_state, sources, timeline
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import MediaInfo, VideoEncoder, find_tool


def _info(duration: float, vduration: float) -> MediaInfo:
    return media_info(
        Path("x.mp4"), duration, vduration=vduration, width=64, height=48, fps=Fraction(25)
    )


def test_cut_offsets_use_the_container_duration():
    infos = [_info(2.3, 2.0), _info(2.3, 2.0), _info(2.0, 2.0)]
    assert timeline.clip_offsets(infos) == pytest.approx([0.0, 2.3, 4.6])
    # xfade works on the video: crossfades use the video duration, not the container's
    assert timeline.clip_offsets(infos, 0.5) == pytest.approx([0.0, 1.5, 3.0])


def _clip(
    out: Path, video: float, audio: float, rate: str = "25", sr: int = 48000, channels: int = 1
) -> None:
    """A 64x48 clip (``rate`` fps, default 25) of ``video`` s whose audio (``sr`` Hz,
    ``channels``) runs ``audio`` s; no audio for ``audio`` 0."""
    sound = ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={sr}:duration={audio}",
             "-ac", str(channels), "-c:a", "aac"] if audio else []  # fmt: skip
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
         f"testsrc=size=64x48:rate={rate}:duration={video}", *sound, "-c:v", "libx264",
         "-pix_fmt", "yuv420p", str(out)],
        check=True,
    )  # fmt: skip


def _stream_durations(path: Path) -> dict[str, float]:
    out = subprocess.run(
        [find_tool("ffprobe"), "-v", "error", "-show_entries",
         "stream=codec_type,duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return {line.split(",")[0]: float(line.split(",")[1]) for line in out.split()}


@needs_ffmpeg
@pytest.mark.parametrize("baked", [0.25, 0.0], ids=["stream-copy", "audio-faded"])
def test_assemble_cut_audio_stays_on_video_when_clip_audio_runs_on(tmp_path, monkeypatch, baked):
    """The first two clips' audio runs 0.3 s past their 2 s of video. concat starts each
    next clip at 2.3 s, and the audio-faded join used to trim each audio piece to 2 s:
    6.6 s of video against 6.0 s of audio."""
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    names = ["001_a.mp4", "002_b.mp4", "003_c.mp4"]
    for name, audio in zip(names, [2.3, 2.3, 2.0], strict=True):
        _clip(clips_dir / name, 2.0, audio)
    entries = [
        {"file": n, "source": f"{n[4]}.mp4", "start": 0.0, "end": 2.0, "audio_fade": baked}
        for n in names
    ]
    (clips_dir / "manifest.json").write_text(json.dumps({"clips": entries}), encoding="utf-8")
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: None)  # no final.srt
    final = assemble.assemble(clips_dir)
    durations = _stream_durations(final)
    assert durations["video"] == pytest.approx(6.6, abs=0.04)
    assert durations["audio"] == pytest.approx(durations["video"], abs=0.04)  # one frame


@pytest.mark.parametrize(
    ("fade", "fps", "frames"),
    [
        (0.25, Fraction(25), 6),  # 6.25 frames
        (0.26, Fraction(25), 7),  # 6.5 frames: rounded half up
        (0.25, Fraction(30000, 1001), 7),  # 7.49 frames
        (0.02, Fraction(25), 1),  # under one frame: raised to one
        (5.0, Fraction(25), 22),  # at most 45% of the shortest clip (0.9 s)
    ],
)
def test_crossfade_duration_is_whole_frames_between_one_and_the_cap(fade, fps, frames):
    """xfade works in whole frames; acrossfade and final.srt must use the same fade (#243)."""
    infos = [replace(_info(2.0, 2.0), fps=fps), replace(_info(3.0, 3.0), fps=fps)]
    used = assemble.crossfade_duration(infos, fade)
    assert used == pytest.approx(frames / float(fps), abs=1e-12)


def test_crossfade_passes_one_fade_to_xfade_acrossfade_and_offsets(tmp_path, monkeypatch):
    graphs = []
    monkeypatch.setattr(assemble, "_encode", lambda graph, _out, _len: graphs.append(graph))
    fps = Fraction(24)
    infos = [replace(_info(2.0, 2.0), fps=fps) for _ in range(3)]
    files = [tmp_path / f"00{i}_x.mp4" for i in range(3)]
    fade = assemble.crossfade_duration(infos, 1 / 3)  # 8 frames: 0.333333..., not 0.333
    assert assemble.crossfade(files, infos, tmp_path / "final.mp4", fade) == fade
    lead = [o - 1 / 48 for o in timeline.clip_offsets(infos, fade)]  # half a frame early
    assert f"xfade=transition=fade:duration={fade:.6f}:offset={lead[1]:.6f}[vx1]" in graphs[0]
    assert f"duration={fade:.6f}:offset={lead[2]:.6f}[v]" in graphs[0]
    assert graphs[0].count(f"acrossfade=d={fade:.6f}[") == 2


def test_fade_join_without_room_falls_back_to_cuts(tmp_path, monkeypatch):
    joined = []
    monkeypatch.setattr(assemble, "concat_copy", lambda *a, **_: joined.append("cut"))
    monkeypatch.setattr(assemble, "crossfade", lambda *a, **_: joined.append("fade"))
    files = [tmp_path / "001_a.mp4", tmp_path / "002_b.mp4"]
    infos = [_info(2.0, 2.0), _info(0.08, 0.08)]
    join = assemble.JoinOptions(transition="fade", fade_dur=0.25, audio_fade=0.25)
    used = assemble._join(files, infos, tmp_path, tmp_path / "final.mp4", join)
    assert (used, joined) == (0.0, ["cut"])


def _cut_join(tmp_path, monkeypatch, infos, copy=None):
    """``_join`` with cuts over ``infos``; the joiner(s) it ran, the copy's ``copy`` side effect."""
    joined = []

    def fake_copy(*_a, **_k):
        joined.append("copy")
        if copy:
            copy()

    monkeypatch.setattr(assemble, "concat_copy", fake_copy)
    monkeypatch.setattr(assemble, "concat_reencode", lambda *a, **_: joined.append("reencode"))
    files = [tmp_path / f"00{n}_a.mp4" for n in range(len(infos))]
    join = assemble.JoinOptions(transition="cut", fade_dur=0.25, audio_fade=0.25)
    assemble._join(files, infos, tmp_path, tmp_path / "final.mp4", join)
    return joined


_AUDIO_ONLY = {"sample_rate": 44100, "channels": 1, "acodec": "mp3"}


@pytest.mark.parametrize(
    "other",
    [_AUDIO_ONLY, {"audio_streams": 0, "acodec": None}, {"audio_streams": 2}],
    ids=["format", "no-audio", "two-tracks"],
)
def test_cut_join_stream_copies_clips_that_differ_only_in_audio(tmp_path, monkeypatch, other):
    """#1238: concat_copy decodes each clip's audio anyway, so only the video must match."""
    infos = [media_info(), replace(media_info(), **other), media_info()]
    assert _cut_join(tmp_path, monkeypatch, infos) == ["copy"]


@pytest.mark.parametrize(
    "other",
    [{"width": 1280}, {"fps": Fraction(25)}, {"vindex": 1}, {"color_space": "bt470bg"}],
    ids=["size", "fps", "index", "colour"],
)
def test_cut_join_reencodes_clips_whose_video_differs(tmp_path, monkeypatch, caplog, other):
    infos = [media_info(), replace(media_info(), **other)]
    with caplog.at_level(logging.INFO, logger=assemble.logger.name):
        assert _cut_join(tmp_path, monkeypatch, infos) == ["reencode"]
    assert "Clip parameters differ; re-encoding instead of stream copy" in caplog.text


def test_cut_join_reencodes_when_the_copy_of_audio_differing_clips_fails(
    tmp_path, monkeypatch, caplog
):
    infos = [media_info(), replace(media_info(), **_AUDIO_ONLY)]

    def fail():
        raise FFmpegError("concat failed")

    with caplog.at_level(logging.INFO, logger=assemble.logger.name):
        assert _cut_join(tmp_path, monkeypatch, infos, fail) == ["copy", "reencode"]
    assert "Clip parameters differ; re-encoding instead of stream copy" in caplog.text
    with pytest.raises(FFmpegError):  # clips that share their audio too: the error stands
        _cut_join(tmp_path, monkeypatch, [media_info(), media_info()], fail)


@needs_ffmpeg
def test_assemble_cut_stream_copies_clips_that_differ_only_in_audio(tmp_path, monkeypatch, caplog):
    """#1238: a 44.1 kHz mono clip and one without audio no longer re-encode the video."""
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    _clip(clips_dir / "001_a.mp4", 2.0, 2.0, channels=2)
    _clip(clips_dir / "002_b.mp4", 2.0, 2.0, sr=44100)
    _clip(clips_dir / "003_c.mp4", 2.0, 0)
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: None)  # no final.srt
    with caplog.at_level(logging.INFO, logger=assemble.logger.name):
        final = assemble.assemble(clips_dir, join=assemble.JoinOptions(transition="cut"))
    assert "Clip parameters differ" not in caplog.text
    clips = sorted(clips_dir.glob("0*.mp4"))
    assert _frames(final) == sum(_frames(c) for c in clips)
    durations = _stream_durations(final)
    assert durations["audio"] == pytest.approx(durations["video"], abs=1024 / 48000)


def _frames(path: Path) -> int:
    out = subprocess.run(
        [find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return int(out)


@needs_ffmpeg
def test_assemble_short_crossfade_keeps_the_whole_video(tmp_path, monkeypatch):
    """xfade shorter than a frame (0.02 s at 25 fps) cut the video to 2.04 s of 3.96 s."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    for name in ("001_a.mp4", "002_b.mp4"):
        _clip(clips_dir / name, 2.0, 2.0)
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: None)  # no final.srt
    final = assemble.assemble(
        clips_dir, join=assemble.JoinOptions(transition="fade", fade_dur=0.02)
    )
    durations = _stream_durations(final)
    assert durations["video"] == pytest.approx(3.96, abs=0.04)
    assert durations["audio"] == pytest.approx(3.96, abs=0.04)


@needs_ffmpeg
@pytest.mark.parametrize("rate", ["30000/1001", "24"])
def test_assemble_crossfade_length_matches_the_srt_offsets(tmp_path, monkeypatch, rate):
    """0.25 s is 7.49 frames at 29.97 fps and 6 at 24: xfade used whole frames while
    acrossfade and final.srt used 0.25 s, so the video ran longer than both (#243)."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    for name in ("001_a.mp4", "002_b.mp4", "003_c.mp4"):
        _clip(clips_dir / name, 2.0, 2.0, rate)
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: None)  # no final.srt
    final = assemble.assemble(
        clips_dir, join=assemble.JoinOptions(transition="fade", fade_dur=0.25)
    )
    infos = [assemble.probe(f) for f in assemble.list_clips(clips_dir, exclude={final})]
    fade = assemble.crossfade_duration(infos, 0.25)
    predicted = timeline.clip_offsets(infos, fade)[-1] + infos[-1].vduration
    frame = 1 / float(Fraction(rate))
    durations = _stream_durations(final)
    assert durations["video"] == pytest.approx(predicted, abs=frame / 2)
    assert durations["audio"] == pytest.approx(predicted, abs=frame)


def test_crossfade_trims_each_clip_audio_to_its_video(tmp_path, monkeypatch):
    graphs = []
    monkeypatch.setattr(assemble, "_encode", lambda graph, _out, _len: graphs.append(graph))
    infos = [_info(2.14, 2.0), _info(2.0, 2.0)]  # the first clip's audio runs 3.5 frames on
    files = [tmp_path / "001_a.mp4", tmp_path / "002_b.mp4"]
    fade = assemble.crossfade_duration(infos, 0.25)
    assemble.crossfade(files, infos, tmp_path / "final.mp4", fade)
    graph = graphs[0]
    assert "[a0]apad,atrim=end=2.000000,asetpts=PTS-STARTPTS[at0]" in graph
    assert "[a1]apad,atrim=end=2.000000,asetpts=PTS-STARTPTS[at1]" in graph
    assert f"[at0][at1]acrossfade=d={fade:.6f}[a]" in graph


@needs_ffmpeg
def test_assemble_crossfade_audio_stays_on_video_when_clip_audio_runs_on(tmp_path, monkeypatch):
    """The first clip's audio runs 0.3 s past its 2 s of video. xfade follows the video
    and acrossfade used the whole audio: 3.76 s of video against 4.06 s of audio."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    _clip(clips_dir / "001_a.mp4", 2.0, 2.3)
    _clip(clips_dir / "002_b.mp4", 2.0, 2.0)
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: None)  # no final.srt
    final = assemble.assemble(
        clips_dir, join=assemble.JoinOptions(transition="fade", fade_dur=0.25)
    )
    durations = _stream_durations(final)
    assert durations["video"] == pytest.approx(3.76, abs=0.02)
    assert durations["audio"] == pytest.approx(durations["video"], abs=0.04)  # one frame


def _short_audio_clip(out: Path, tone: float, beep: bool = False) -> None:
    """A 2 s 64x48 25 fps BT.709 clip as an export leaves it (keyframes at 0.5 and 1.5 s,
    stereo AAC 48 kHz). The audio is a 440 Hz tone of ``tone`` s, or silence with a 0.1 s beep at
    1.0 s and one white frame at 1.0 s on black (``beep``). A ``tone`` under 2 s is the audio
    of a clip that outlasts its recording's sound: the export does not pad it."""
    bt709 = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
    if beep:
        picture = ("color=c=black:size=64x48:rate=25:duration=2,"
                   f"drawbox=w=64:h=48:color=white:t=fill:enable='eq(n,25)',{bt709}")  # fmt: skip
        sound = ("sine=frequency=1000:sample_rate=48000:duration=0.1,"
                 "aformat=channel_layouts=stereo,adelay=1000:all=1")  # fmt: skip
    else:
        picture = f"testsrc=size=64x48:rate=25:duration=2,{bt709}"
        sound = (
            f"sine=frequency=440:sample_rate=48000:duration={tone},aformat=channel_layouts=stereo"
        )
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", picture, "-f", "lavfi", "-i",
         sound, "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
         "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
         "-color_range", "tv", "-video_track_timescale", "90000", "-force_key_frames", "0.5,1.5",
         "-c:a", "aac", "-ar", "48000", "-t", "2", str(out)],
        check=True,
    )  # fmt: skip


def _flash_and_beep(path: Path) -> tuple[float, float]:
    """Seconds of the white frame (the first of video mean luma over 128) and of the beep
    (the first audio sample over a fifth of the peak after the flash less 0.3 s) in ``path``."""
    ffmpeg = find_tool("ffmpeg")
    video = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt",
         "gray", "-"], capture_output=True, check=True,
    ).stdout  # fmt: skip
    frames = np.frombuffer(video, np.uint8).reshape(-1, 48 * 64).mean(axis=1)
    flash = int(np.argmax(frames > 128)) / 25
    pcm = np.abs(_raw_pcm(path).astype(np.int32))
    start = int((flash - 0.3) * 48000)
    window = pcm[start : start + 96000]
    return flash, (start + int(np.argmax(window > window.max() / 5))) / 48000


@needs_ffmpeg
@pytest.mark.parametrize(
    ("transition", "audio", "copies"),
    [("cut", None, []), ("fade", None, [True, True]), ("fade", "cut", [True, True])],
    ids=["cut-join", "crossfade-copy", "fade-audio-cut"],
)
def test_assemble_short_audio_clip_does_not_shift_the_clip_after_it(
    tmp_path, monkeypatch, transition, audio, copies
):
    """A clip that outlasts its recording's sound has audio only as long as that sound (the
    export never pads it). The joins pad it to the clip's length (#242, #249): without it the
    next clip's audio moved earlier by the missing length, and its beep came before its flash.
    The beep of the third clip stays where it is with the full-sound middle clip too."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: None)  # no final.srt
    copied = []
    real_copy = assemble.crossfade_copy

    def spy(*args, **kwargs):
        copied.append(real_copy(*args, **kwargs))
        return copied[-1]

    monkeypatch.setattr(assemble, "crossfade_copy", spy)
    clips = tmp_path / "clips"
    clips.mkdir()
    _short_audio_clip(clips / "001_a.mp4", 2.0)
    _short_audio_clip(clips / "003_c.mp4", 0, beep=True)
    results = {}
    for name, tone in {"control": 2.0, "short": 0.3}.items():
        clips_dir = tmp_path / name
        clips_dir.mkdir()
        for kept in clips.iterdir():
            shutil.copy(kept, clips_dir)
        _short_audio_clip(clips_dir / "002_b.mp4", tone)
        join = assemble.JoinOptions(transition=transition, fade_dur=0.25, audio_transition=audio)
        final = assemble.assemble(clips_dir, join=join)
        flash, beep = _flash_and_beep(final)
        durations = _stream_durations(final)
        assert durations["audio"] == pytest.approx(durations["video"], abs=0.04)  # one frame
        results[name] = (beep - flash, durations["video"])
    assert copied == copies  # the path the row names
    control, short = results["control"][0], results["short"][0]
    tolerance = 0.002 + abs(control)  # what the join does to a clip with full sound
    assert abs(control) < 0.04  # the control keeps beep and flash in step to within a frame
    assert abs(short) <= tolerance
    assert results["short"][1] == pytest.approx(results["control"][1], abs=0.04)


_BUILDCONF = """configuration:
    --enable-gpl
    --enable-libsoxr
    --enable-libx264
"""


def test_buildconf_parser_finds_libsoxr():
    assert ffmpeg_utils.buildconf_has_soxr(_BUILDCONF)
    without = _BUILDCONF.replace("    --enable-libsoxr\n", "")
    assert not ffmpeg_utils.buildconf_has_soxr(without)
    assert not ffmpeg_utils.buildconf_has_soxr("    --disable-libsoxr\n")


def test_has_soxr_reads_buildconf_once(monkeypatch):
    calls = []
    monkeypatch.setattr(ffmpeg_utils, "run", lambda args, **_: calls.append(args) or _BUILDCONF)
    assert ffmpeg_utils.has_soxr()
    assert ffmpeg_utils.has_soxr()
    assert len(calls) == 1


def test_has_soxr_is_false_when_ffmpeg_fails(monkeypatch):
    def fail(_args, **_):
        raise FFmpegError("ffmpeg failed (exit 1):")

    monkeypatch.setattr(ffmpeg_utils, "run", fail)
    assert not ffmpeg_utils.has_soxr()


@pytest.mark.parametrize("soxr", [True, False])
def test_limiter_chain_uses_soxr_only_when_ffmpeg_has_it(soxr):
    graph = encode.limiter_chain(-1.0, soxr)
    assert "alimiter=limit=0.8913" in graph  # -1 dB as a linear limit
    # oversample, limit, then back down to 48 kHz as the last stage (with soxr only if available)
    assert (
        graph.index("aresample=192000") < graph.index("alimiter") < graph.index("aresample=48000")
    )
    assert graph.endswith(",aresample=48000:resampler=soxr" if soxr else ",aresample=48000")
    assert ("soxr" in graph) is soxr


@needs_ffmpeg
def test_limiter_chain_runs_on_this_ffmpeg():
    """Builds without libsoxr (gyan.dev essentials) failed: resampling engine unavailable."""
    graph = f"{assemble.LOUDNORM},{encode.limiter_chain(-1.0, ffmpeg_utils.has_soxr())}"
    ffmpeg_utils.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=d=0.5",
            "-af",
            graph,
            "-f",
            "null",
            "-",
        ]
    )


# --------------------------------------------------------------------------- short audio (#250)
FADE_NORMAL = (
    ",asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.250:curve=qsin,"
    "afade=t=out:st=1.250:d=0.250:curve=qsin"
)


@pytest.mark.parametrize("audio", [2.0, 1.49], ids=["long", "tol"])
def test_audio_fade_filter_is_unchanged_when_the_audio_covers_the_clip(audio):
    assert encode.audio_fade_filter(1.5, 0.25, audio) == FADE_NORMAL
    assert encode.audio_fade_filter(1.5, 0.25) == FADE_NORMAL


def test_audio_fade_filter_fades_out_at_the_end_of_shorter_audio():
    """A 1.0 s sound in a 1.5 s clip faded out from 1.25 s, after the sound had ended."""
    assert encode.audio_fade_filter(1.5, 0.25, 1.0) == (
        ",asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.250:curve=qsin,"
        "afade=t=out:st=0.750:d=0.250:curve=qsin"
    )
    # still at most a quarter, now of the audio; no audio left: no fade
    assert "afade=t=out:st=0.300:d=0.100" in encode.audio_fade_filter(1.5, 0.25, 0.4)
    assert encode.audio_fade_filter(1.5, 0.25, 0.0) == ""


def _export_graph(monkeypatch, info: MediaInfo, start: float, end: float) -> str:
    calls: list[list[str]] = []
    monkeypatch.setattr(encode, "run", lambda args, **_: calls.append(args) or "")
    fmt = encode.OutputFormat(64, 48, 25)
    encode._encode(VideoEncoder("cpu"), info.path, info, start, end, Path("o.mp4"), fmt,
                   False, None, 0.25)  # fmt: skip
    return calls[0][calls[0].index("-filter_complex") + 3]  # the sound's own graph


@pytest.mark.parametrize(
    ("audio_end", "fade_out"),
    [(None, "st=1.250"), (20.0, "st=1.250"), (11.0, "st=0.750")],
    ids=["unknown", "covers", "ends-early"],
)
def test_clip_export_fades_out_where_the_source_audio_ends(monkeypatch, audio_end, fade_out):
    info = media_info(Path("v.mp4"), 12.0, audio_duration=audio_end)
    assert f"afade=t=out:{fade_out}:d=0.250" in _export_graph(monkeypatch, info, 10.0, 11.5)


def test_assemble_fades_out_where_the_clip_audio_ends():
    chain = assemble._audio_chain(0, _info(1.5, 1.5), 0.25)
    assert chain.endswith(f"{FADE_NORMAL}[a0]")
    short = replace(_info(1.5, 1.5), audio_duration=1.0)
    assert "afade=t=out:st=0.750:d=0.250" in assemble._audio_chain(0, short, 0.25)


def _tail_peak_db(path: Path, seconds: float = 0.05) -> float:
    pcm = ffmpeg_utils.decode_pcm(path, sr=48000).astype(np.float64) / 32768
    return 20 * np.log10(np.abs(pcm[-int(48000 * seconds) :]).max() + 1e-9)


@needs_ffmpeg
def test_clip_export_fades_out_audio_that_ends_before_the_clip(tmp_path):
    """#250: a 1.0 s sine (-18.1 dB peak) in a clip of 1.5 s with a 0.25 s fade: its last
    50 ms were not faded, as the fade-out started at 1.25 s, after the audio."""
    src = tmp_path / "src.mp4"
    _clip(src, 1.5, 1.0)
    info = ffmpeg_utils.probe(src)
    assert info.audio_duration == pytest.approx(1.0, abs=0.03)
    out = tmp_path / "001.mp4"
    fmt = encode.OutputFormat(64, 48, 25)
    encode.export_clip_checked(src, info, 0.0, 1.5, out, fmt, False, audio_fade=0.25)
    assert _tail_peak_db(out) < -25.0


@needs_ffmpeg
def test_clip_export_keeps_late_starting_audio_audible_to_its_end(tmp_path):
    """F1: audio delayed 0.3 s (``-itsoffset``) ends 0.3 s after its stream duration; the last
    second's audio went silent at 0.72 s when the delay was ignored."""
    src = tmp_path / "late.mp4"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
         "testsrc=size=64x48:rate=25:duration=5", "-itsoffset", "0.3", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=48000:duration=5", "-t", "5", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)],
        check=True,
    )  # fmt: skip
    info = ffmpeg_utils.probe(src)
    assert info.audio_duration == pytest.approx(5.0, abs=0.05)
    out = tmp_path / "001.mp4"
    encode.export_clip_checked(src, info, 4.0, 5.0, out, encode.OutputFormat(64, 48, 25), False,
                       audio_fade=0.25)  # fmt: skip
    pcm = ffmpeg_utils.decode_pcm(out, sr=48000).astype(np.float64) / 32768
    window = pcm[int(48000 * 0.74) : int(48000 * 0.8)]
    assert 20 * np.log10(np.abs(window).max() + 1e-9) > -25.0  # still audible before the fade
    assert _tail_peak_db(out) < -25.0  # and faded out at the end


def _gap_clip(out: Path) -> None:
    """A 2.5 s 64x48 clip whose audio timestamps skip 1.0-1.5 s (a game capture's gap): 2.5 s
    of timestamps, 2.0 s of samples."""
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
         "testsrc=size=64x48:rate=25:duration=2.5", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=48000:samples_per_frame=1024:duration=2.5",
         "-filter_complex", "[1:a]aselect='not(between(t,1,1.5))'[a]", "-map", "0:v",
         "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out)],
        check=True,
    )  # fmt: skip


def _raw_pcm(path: Path) -> np.ndarray:
    """Samples as stored, gaps in the timestamps dropped (no AUDIO_CLOCK)."""
    out = subprocess.run([find_tool("ffmpeg"), "-v", "error", "-i", str(path), "-vn",
                          "-ac", "1", "-ar", "48000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout  # fmt: skip
    return np.frombuffer(out[: len(out) // 2 * 2], dtype="<i2")


def _db(pcm: np.ndarray, start: float, end: float) -> float:
    return 20 * np.log10(np.abs(pcm[int(48000 * start) : int(48000 * end)]).max() + 1e-9)


@needs_ffmpeg
def test_clip_export_fills_source_audio_timestamp_gaps_with_silence(tmp_path):
    """#476: the 0.5 s gap was dropped, so the clip's audio came out 0.5 s short and ran
    ahead of the video after the gap."""
    src = tmp_path / "gap.mp4"
    _gap_clip(src)
    assert len(_raw_pcm(src)) / 48000 < 2.1  # the gap is real
    out = tmp_path / "001.mp4"
    encode.export_clip_checked(src, ffmpeg_utils.probe(src), 0.0, 2.5, out,
                       encode.OutputFormat(64, 48, 25), False)  # fmt: skip
    pcm = _raw_pcm(out).astype(np.float64) / 32768
    assert len(pcm) / 48000 == pytest.approx(2.5, abs=0.03)
    assert _db(pcm, 1.05, 1.45) < -60.0  # the gap is silence
    assert _db(pcm, 1.55, 2.4) > -25.0  # and the tone after it is back on its time


@needs_ffmpeg
def test_assemble_fills_clip_audio_timestamp_gaps(tmp_path, monkeypatch):
    """#476: clips with gaps in their audio timestamps (exported before the fix) made a
    crossfade's audio 1 s short of its video."""
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    names = ["001_a.mp4", "002_b.mp4"]
    for name in names:
        _gap_clip(clips_dir / name)
    entries = [{"file": n, "source": "s.mp4", "start": 0.0, "end": 2.5} for n in names]
    (clips_dir / "manifest.json").write_text(json.dumps({"clips": entries}), encoding="utf-8")
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: None)  # no final.srt
    final = assemble.assemble(
        clips_dir, join=assemble.JoinOptions(transition="fade", audio_transition="crossfade")
    )
    video = _stream_durations(final)["video"]
    decoded = len(_raw_pcm(final)) / 48000
    assert decoded == pytest.approx(video, abs=0.04)  # one video frame


@needs_ffmpeg
def test_concat_copy_keeps_the_audio_of_clips_that_start_after_zero(tmp_path):
    """#476 F1: ``-copyts`` hands a clip's raw timestamps (here 2 s, ``-output_ts_offset``) to
    the audio chain; aligning them to 0 there padded 2 s of silence and trimmed the tone off."""
    files = [tmp_path / "001_a.mp4", tmp_path / "002_b.mp4"]
    for f in files:
        subprocess.run(
            [find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
             "testsrc=size=64x48:rate=25:duration=2", "-f", "lavfi", "-i",
             "sine=frequency=440:sample_rate=48000:duration=2", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-output_ts_offset", "2", str(f)],
            check=True,
        )  # fmt: skip
    out = tmp_path / "final.mp4"
    assemble.concat_copy(files, out, [ffmpeg_utils.probe(f) for f in files])
    pcm = ffmpeg_utils.decode_pcm(out, sr=48000).astype(np.float64) / 32768
    assert _db(pcm, 0.1, 1.9) > -25.0
    assert _db(pcm, 2.1, 3.9) > -25.0


def _captioned_assemble(
    monkeypatch, clips_dir: Path, loudnorm: bool, fail: bool = False
) -> tuple[jsonout.Result, Path, str]:
    """``assemble --captions`` of ``clips_dir`` with ffmpeg replaced; a transcription fails
    the test. Returns the result, the ASS file ffmpeg was given (``ass=`` in ``-vf``, relative
    to its ``cwd``) and its text, read during the encode. ``fail``: that encode raises
    :class:`FFmpegError`, which the assemble passes on."""
    burned: list[tuple[Path, str]] = []

    def join(files, infos, clips_dir, out, *a, **_kw):
        out.write_bytes(b"joined")
        return 0.0

    def run(args, cwd=None, **_kw):
        if "-vf" in args:
            value = re.search(r"ass=((?:\\.|[^\\,;])+)", args[args.index("-vf") + 1])
            assert value and cwd is not None, args
            # undo filter_path: the filtergraph escaping, then the option value's
            name = re.sub(r"\\(.)", r"\1", re.sub(r"\\(.)", r"\1", value[1]))
            ass = Path(cwd) / name
            burned.append((ass, ass.read_text(encoding="utf-8")))
            if fail:
                raise FFmpegError("encode failed")
        Path(args[-1]).write_bytes(b"v")

    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")  # no encoder probe
    monkeypatch.setattr(assemble, "probe", lambda p: media_info(Path(p), 3.0))
    monkeypatch.setattr(assemble, "peak_filters", lambda _d, files, *_a: [""] * len(files))
    monkeypatch.setattr(assemble, "_join", join)
    monkeypatch.setattr(assemble, "run", run)
    monkeypatch.setattr(assemble, "loudnorm_filter", lambda stage: "volume=0dB")
    monkeypatch.setattr(assemble, "measure_loudness", lambda path, *, watch=None: (-14.0, -2.0))
    monkeypatch.setattr(assemble, "caption_font", lambda: "Sans")
    monkeypatch.setattr(
        "cutpoint.transcribe.Transcriber.transcribe", lambda *a, **k: pytest.fail("transcribed")
    )
    options = assemble.JoinOptions(captions=True, loudnorm=loudnorm)
    if fail:
        with pytest.raises(FFmpegError, match="encode failed"), jsonout.run("assemble") as res:
            assemble.assemble(clips_dir, join=options)
    else:
        with jsonout.run("assemble") as res:
            assemble.assemble(clips_dir, join=options)
    assert len(burned) == 1, burned  # one encode burns the captions in
    return res, *burned[0]


@pytest.mark.parametrize("loudnorm", [False, True], ids=["plain", "loudnorm"])
def test_burned_in_captions_come_from_the_clips_subtitles_without_transcribing(
    tmp_path, monkeypatch, loudnorm
):
    clips_dir = tmp_path / "proj" / "clips"
    clips_dir.mkdir(parents=True)
    for name, text in (("001_a", "hello there"), ("002_b", "good bye")):
        (clips_dir / f"{name}.mp4").write_bytes(b"x")
        (clips_dir / f"{name}.srt").write_text(
            f"1\n00:00:00,500 --> 00:00:01,500\n{text}\n", encoding="utf-8"
        )
    res, _, ass = _captioned_assemble(monkeypatch, clips_dir, loudnorm)
    assert "HELLO THERE" in ass and "GOOD BYE" in ass  # write_ass upper-cases
    assert "0:00:03.50" in ass  # the second clip's cue, after the first clip's 3 s
    assert res.warnings == []


@pytest.mark.parametrize("loudnorm", [False, True], ids=["plain", "loudnorm"])
def test_the_staged_join_never_takes_a_name_that_is_in_use(tmp_path, monkeypatch, loudnorm):
    """``.final.stage.mp4`` is a name anyone may use in the project folder: main wrote over it
    and then deleted it."""
    clips_dir = tmp_path / "proj" / "clips"
    clips_dir.mkdir(parents=True)
    (clips_dir / "001_a.mp4").write_bytes(b"x")
    (clips_dir / "001_a.srt").write_text("1\n00:00:00,500 --> 00:00:01,500\nhi\n", "utf-8")
    mine = tmp_path / "proj" / ".final.stage.mp4"
    mine.write_bytes(b"MINE, the user's file")
    _captioned_assemble(monkeypatch, clips_dir, loudnorm)
    assert mine.read_bytes() == b"MINE, the user's file"
    assert [p.name for p in mine.parent.glob(".final*")] == [mine.name]  # its own one is gone


@pytest.mark.parametrize("fail", [False, True], ids=["encoded", "encode-fails"])
@pytest.mark.parametrize("loudnorm", [False, True], ids=["plain", "loudnorm"])
def test_burning_in_captions_never_touches_a_users_ass_file(tmp_path, monkeypatch, loudnorm, fail):
    """``assemble --captions`` overwrote a user's ``<out>.ass``: it wrote the captions to
    ``final.ass`` next to the video. They go to a temporary file of its own, removed after the
    encode, also when it fails."""
    proj = tmp_path / "proj"
    clips_dir = proj / "clips"
    clips_dir.mkdir(parents=True)
    (clips_dir / "001_a.mp4").write_bytes(b"x")
    (clips_dir / "001_a.srt").write_text("1\n00:00:00,500 --> 00:00:01,500\nhi\n", "utf-8")
    users = {proj / "final.ass": b"MY subtitles", proj / ".final.ass": b"MY hidden ones"}
    for path, data in users.items():
        path.write_bytes(data)
    _, burned, ass = _captioned_assemble(monkeypatch, clips_dir, loudnorm, fail)
    assert "HI" in ass and burned.parent == proj and burned not in users
    assert {p: p.read_bytes() for p in users} == users
    assert sorted(p.name for p in proj.iterdir() if p.suffix == ".ass") == [
        ".final.ass",
        "final.ass",
    ]


def test_a_clip_without_subtitles_gets_no_captions_and_one_warning(tmp_path, monkeypatch):
    clips_dir = tmp_path / "proj" / "clips"
    clips_dir.mkdir(parents=True)
    for name in ("001_a", "002_b", "003_c"):
        (clips_dir / f"{name}.mp4").write_bytes(b"x")
    (clips_dir / "002_b.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nhello there\n", encoding="utf-8"
    )
    res, _, ass = _captioned_assemble(monkeypatch, clips_dir, False)
    assert "HELLO THERE" in ass
    assert [(w["code"], w["files"]) for w in res.warnings] == [
        (
            "clips_without_captions",
            [str(clips_dir / "001_a.mp4"), str(clips_dir / "003_c.mp4")],
        )
    ]
    assert "001_a.mp4, 003_c.mp4" in res.warnings[0]["message"]


def test_a_clip_whose_source_has_no_cached_transcript_is_captioned_from_its_own_srt(
    tmp_path, monkeypatch
):
    clips_dir = tmp_path / "proj" / "clips"
    clips_dir.mkdir(parents=True)
    (clips_dir / "001_a.mp4").write_bytes(b"x")
    (clips_dir / "001_a.srt").write_text(
        "1\n00:00:00,500 --> 00:00:01,500\nhello there\n", encoding="utf-8"
    )
    entry = {"file": "001_a.mp4", "source": str(tmp_path / "gone.mp4"), "start": 0.0, "end": 3.0}
    (clips_dir / "manifest.json").write_text(json.dumps({"clips": [entry]}), encoding="utf-8")
    res, _, ass = _captioned_assemble(monkeypatch, clips_dir, False)
    assert "HELLO THERE" in ass
    assert res.warnings == []


def test_a_clips_own_long_subtitle_is_burned_in_as_short_captions(tmp_path, monkeypatch):
    clips_dir = tmp_path / "proj" / "clips"
    clips_dir.mkdir(parents=True)
    (clips_dir / "001_a.mp4").write_bytes(b"x")
    (clips_dir / "001_a.srt").write_text(
        "1\n00:00:00,500 --> 00:00:02,500\none two three four five six seven eight\n",
        encoding="utf-8",
    )
    _, _, ass = _captioned_assemble(monkeypatch, clips_dir, False)
    lines = [x.rsplit(",", 1)[1] for x in ass.splitlines() if x.startswith("Dialogue:")]
    assert lines == ["ONE TWO THREE FOUR", "FIVE SIX SEVEN EIGHT"]
    assert "0:00:00.50,0:00:01.50" in ass and "0:00:01.50,0:00:02.50" in ass
    final = (tmp_path / "proj" / "final.srt").read_text(encoding="utf-8")
    assert "one two three four five six seven eight" in final  # the subtitles keep the line


# --- assemble --audio-transition {cut,crossfade} ---


@pytest.mark.parametrize(
    ("transition", "audio", "refused"),
    [
        ("cut", "crossfade", True),
        ("cut", None, False),
        ("fade", "crossfade", False),
        ("fade", "cut", False),
        ("fade", "echo", True),
    ],
)
def test_check_transitions_refuses_only_an_audio_crossfade_at_cuts(transition, audio, refused):
    why = assemble.check_transitions(transition, audio)
    assert (why is not None) is refused
    if refused and audio == "crossfade":
        assert "--transition fade" in why


@pytest.mark.parametrize(
    ("fade", "fps", "cut"),
    [
        (0.5, Fraction(30), 7 / 30),  # 15 frames: the middle rounded down to 7
        (8 / 24, Fraction(24), 4 / 24),  # 8 frames: 4
        (1 / 25, Fraction(25), 0.0),  # one frame: cuts at its start
        (0.4, Fraction(0), 0.2),  # no frame rate: half the fade
    ],
)
def test_audio_cut_point_is_a_whole_frame_in_the_middle_of_the_fade(fade, fps, cut):
    assert assemble.audio_cut_point(fade, fps) == pytest.approx(cut, abs=1e-9)


def test_assemble_refuses_an_audio_crossfade_at_cuts_before_touching_anything(tmp_path):
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    with pytest.raises(ValueError, match="--transition fade"):
        assemble.assemble(
            clips_dir, join=assemble.JoinOptions(transition="cut", audio_transition="crossfade")
        )
    assert not (tmp_path / "final.mp4").exists()


def test_fade_with_audio_cut_joins_the_audio_at_the_cut_point(tmp_path, monkeypatch):
    graphs = []
    monkeypatch.setattr(assemble, "_encode", lambda graph, _out, _len: graphs.append(graph))
    fps = Fraction(24)
    infos = [replace(_info(2.1, 2.0), fps=fps) for _ in range(3)]
    files = [tmp_path / f"00{i}_x.mp4" for i in range(3)]
    fade = assemble.crossfade_duration(infos, 1 / 3)  # 8 frames
    cut = assemble.audio_cut_point(fade, fps)
    assert cut == pytest.approx(4 / 24)
    assemble.crossfade(files, infos, tmp_path / "final.mp4", fade, audio="cut")
    graph = graphs[0]
    edge = f"{assemble.CUT_FADE:.6f}"
    middle = 2.0 - fade + cut
    # first: from 0 to vduration - fade + cut, faded out at the cut only
    assert (
        f"[a0]apad,atrim=start=0.000000:end={middle:.6f},asetpts=PTS-STARTPTS,"
        f"afade=t=out:st={middle - assemble.CUT_FADE:.6f}:d={edge}[at0]" in graph
    )
    # middle: starts at the cut, ends at the next one, faded at both
    span = middle - cut
    assert (
        f"[a1]apad,atrim=start={cut:.6f}:end={middle:.6f},asetpts=PTS-STARTPTS,"
        f"afade=t=in:d={edge},afade=t=out:st={span - assemble.CUT_FADE:.6f}:d={edge}[at1]" in graph
    )
    # last: from the cut to its video's end, faded in only
    assert (
        f"[a2]apad,atrim=start={cut:.6f}:end=2.000000,asetpts=PTS-STARTPTS,"
        f"afade=t=in:d={edge}[at2]" in graph
    )
    assert "[at0][at1][at2]concat=n=3:v=0:a=1[a]" in graph
    assert "acrossfade" not in graph
    assert graph.count("xfade=transition=fade") == 2  # the video still crossfades


def test_fade_with_audio_cut_adds_the_edge_fades_of_clips_without_baked_ones(tmp_path, monkeypatch):
    graphs = []
    monkeypatch.setattr(assemble, "_encode", lambda graph, _out, _len: graphs.append(graph))
    monkeypatch.setattr(assemble, "baked_fades", lambda _d, files: [0.25, 0.0])
    infos = [_info(2.0, 2.0), _info(2.0, 2.0)]
    files = [tmp_path / "001_a.mp4", tmp_path / "002_b.mp4"]
    join = assemble.JoinOptions(
        transition="fade", fade_dur=0.25, audio_fade=0.3, audio_transition="cut"
    )
    used = assemble._join(files, infos, tmp_path, tmp_path / "final.mp4", join)
    assert used > 0
    assert "acrossfade" not in graphs[0]
    chains = {c.split("[a")[-1][0]: c for c in graphs[0].split(";") if c.endswith(("[a0]", "[a1]"))}
    assert "curve=qsin" not in chains["0"]  # baked: no edge fade added
    assert "afade=t=in:st=0:d=0.300:curve=qsin" in chains["1"]  # the 0.3 s edge fade
    assert "afade=t=out:st=1.700:d=0.300:curve=qsin" in chains["1"]


@needs_ffmpeg
def test_assemble_fade_with_audio_cut_keeps_audio_as_long_as_the_video(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    for name, audio in zip(("001_a.mp4", "002_b.mp4", "003_c.mp4"), (2.3, 2.0, 2.0), strict=True):
        _clip(clips_dir / name, 2.0, audio)
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: None)  # no final.srt
    final = assemble.assemble(
        clips_dir,
        join=assemble.JoinOptions(transition="fade", fade_dur=0.25, audio_transition="cut"),
    )
    infos = [assemble.probe(f) for f in assemble.list_clips(clips_dir, exclude={final})]
    fade = assemble.crossfade_duration(infos, 0.25)
    predicted = timeline.clip_offsets(infos, fade)[-1] + infos[-1].vduration
    durations = _stream_durations(final)
    assert durations["video"] == pytest.approx(predicted, abs=0.02)
    assert durations["audio"] == pytest.approx(durations["video"], abs=0.04)  # one frame
    kw = {"transition": "fade", "fade_dur": 0.25, "audio_transition": "cut"}
    fcpxml = assemble.assemble(
        clips_dir, final, join=assemble.JoinOptions(output_format="fcpxml", **kw)
    )
    assert "Audio Crossfade" not in fcpxml.read_text(encoding="utf-8")


def _mean_db(path: Path, start: float, dur: float) -> float:
    out = subprocess.run(
        [find_tool("ffmpeg"), "-hide_banner", "-nostats", "-ss", str(start), "-t", str(dur),
         "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    ).stderr  # fmt: skip
    return float(out.split("mean_volume:")[1].split("dB")[0])


@needs_ffmpeg
def test_loudnorm_gain_is_linear_when_the_peaks_do_not_fit(tmp_path):
    """A quiet part, a burst near 0 dBFS, a part 6 dB louder: the gain to -14 LUFS pushes the
    burst far over the ceiling, where ffmpeg's loudnorm left linear mode for dynamic (AGC)
    and re-levelled the two parts (#523). The gain stays linear; the limiter takes the burst."""
    src, out = tmp_path / "src.wav", tmp_path / "out.wav"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
         "aevalsrc=if(lt(t\\,4)\\,0.03\\,if(lt(t\\,4.3)\\,0.8\\,0.06))*sin(2*PI*440*t)"
         ":s=48000:d=8", str(src)],
        check=True,
    )  # fmt: skip
    limiter = encode.limiter_chain(assemble.LIMIT_START_DB, ffmpeg_utils.has_soxr())
    af = f"{assemble.loudnorm_filter(src)},{limiter}"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-i", str(src), "-af", af, str(out)], check=True
    )
    gap_in = _mean_db(src, 5, 3) - _mean_db(src, 0.5, 3)
    gap_out = _mean_db(out, 5, 3) - _mean_db(out, 0.5, 3)
    assert gap_in == pytest.approx(6.0, abs=0.15)
    assert gap_out == pytest.approx(gap_in, abs=0.2)


def _loudness_passes(monkeypatch, measured: list[tuple[float, float]]) -> list[float]:
    """``normalize_with_ceiling`` with ffmpeg replaced: each pass measures the next of
    ``measured``; returns the limiter ceiling of each pass."""
    ceilings: list[float] = []
    results = iter(measured)

    def post_process(stage, out, loudnorm, captions, limit_db, *rest, **kw):
        ceilings.append(limit_db)
        return None

    monkeypatch.setattr(assemble, "post_process", post_process)
    monkeypatch.setattr(assemble, "loudnorm_filter", lambda stage: "volume=0dB")
    monkeypatch.setattr(assemble, "measure_loudness", lambda path, *, watch=None: next(results))
    return ceilings


def test_loudness_pass_two_lowers_the_limiter_by_the_overshoot(monkeypatch, tmp_path):
    ceilings = _loudness_passes(monkeypatch, [(-14.0, -1.0), (-14.1, -1.6)])
    got = assemble.normalize_with_ceiling(tmp_path / "s.mp4", tmp_path / "f.mp4", None)
    assert got == (-14.1, -1.6)
    overshoot = -1.0 - assemble.TP_CEILING
    assert ceilings == pytest.approx(
        [assemble.LIMIT_START_DB, assemble.LIMIT_START_DB - overshoot - assemble.LIMIT_MARGIN_DB]
    )


def test_loudness_gives_up_after_the_last_pass_with_a_warning(monkeypatch, tmp_path, caplog):
    ceilings = _loudness_passes(monkeypatch, [(-14.0, -0.5)] * assemble.LIMIT_PASSES)
    got = assemble.normalize_with_ceiling(tmp_path / "s.mp4", tmp_path / "f.mp4", None)
    assert got == (-14.0, -0.5)
    assert len(ceilings) == assemble.LIMIT_PASSES
    assert ceilings == sorted(ceilings, reverse=True)  # each pass lower than the last
    assert [r.levelno for r in caplog.records if r.levelno >= logging.WARNING] == [logging.WARNING]


def test_a_true_peak_still_over_the_ceiling_is_a_json_warning_on_the_final(monkeypatch, tmp_path):
    _loudness_passes(monkeypatch, [(-14.0, -0.5)] * assemble.LIMIT_PASSES)
    final, part = tmp_path / "f.mp4", tmp_path / ".f.part.mp4"
    with jsonout.run("assemble") as res:
        assemble.normalize_with_ceiling(tmp_path / "s.mp4", final, None, part)
    assert [(w["code"], w["files"]) for w in res.warnings] == [
        ("true_peak_over_ceiling", [str(final)])  # the final, not the file being written
    ]


def test_a_final_well_below_the_loudness_target_warns(monkeypatch, tmp_path):
    _loudness_passes(monkeypatch, [(-16.5, -2.0)])
    with jsonout.run("assemble") as res:
        assemble.normalize_with_ceiling(tmp_path / "s.mp4", tmp_path / "f.mp4", None)
    assert [w["code"] for w in res.warnings] == ["loudness_below_target"]


@pytest.mark.parametrize(
    ("t", "text"),
    [(0.0, "0:00:00.00"), (61.234, "0:01:01.23"), (3725.5, "1:02:05.50"), (-1.0, "0:00:00.00")],
)
def test_ass_time(t, text):
    assert assemble._ass_time(t) == text


def test_an_other_format_from_an_earlier_run_is_warned_about(tmp_path, caplog):
    out = tmp_path / "final.mp4"
    (tmp_path / "final.fcpxml").write_text("old", encoding="utf-8")
    assemble._warn_earlier(out, "mp4")
    [record] = caplog.records
    assert record.levelno == logging.WARNING and "final.fcpxml" in record.getMessage()
    caplog.clear()
    assemble._warn_earlier(tmp_path / "final.fcpxml", "fcpxml")  # its own format: no warning
    assert caplog.records == []


# ---------------------------------------------------------------- per-join transitions (#768)
def _named(*names: str, duration: float = 4.0, **over) -> list[MediaInfo]:
    return [media_info(Path(n), duration, **over) for n in names]


def test_clip_offsets_with_a_join_list_follow_the_video_where_any_join_fades():
    infos = [_info(2.3, 2.0), _info(2.3, 2.0), _info(2.0, 2.0)]
    # a dissolve then a cut: the cut starts the clip where the video ends, not the container
    assert timeline.clip_offsets(infos, [0.5, 0.0]) == pytest.approx([0.0, 1.5, 3.5])
    assert timeline.clip_offsets(infos, [0.0, 0.5]) == pytest.approx([0.0, 2.0, 3.5])
    # every join a cut: the audio runs on into the next clip's start, as for a plain cut
    assert timeline.clip_offsets(infos, [0.0, 0.0]) == pytest.approx([0.0, 2.3, 4.6])


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{not json", "is not valid JSON"),
        ('{"joins": "cut"}', 'needs an object with a "joins" list'),
        ('[{"from": "a.mp4"}]', 'needs an object with a "joins" list'),
        ('{"joins": [{"from": "001_a.mp4", "transition": "cut"}]}', 'join 1 needs "from" and "to"'),
        ('{"joins": [{"from": 1, "to": "b.mp4", "transition": "cut"}]}', 'join 1 needs "from"'),
        (
            '{"joins": [{"from": "a.mp4", "to": "b.mp4", "transition": "cut"},'
            ' {"from": "b.mp4", "to": "c.mp4", "transition": "wipe"}]}',
            "join 2 has transition 'wipe'",
        ),
    ],
)
def test_read_joins_refuses_what_is_no_joins_file(tmp_path, content, message):
    file = tmp_path / "joins.json"
    file.write_text(content, encoding="utf-8")
    with pytest.raises(jsonout.ArgumentError, match="--joins") as err:
        assemble.read_joins(file)
    assert message in str(err.value)


def test_read_joins_reads_the_pairs_and_a_missing_file_is_not_found(tmp_path):
    file = tmp_path / "joins.json"
    entry = {"from": "001_a.mp4", "to": "002_b.mp4", "transition": "fade"}
    file.write_text(json.dumps({"joins": [entry]}), encoding="utf-8")
    assert assemble.read_joins(file) == [entry]
    with pytest.raises(FileNotFoundError):
        assemble.read_joins(tmp_path / "none.json")


def test_a_bad_joins_file_is_bad_args_in_the_json_envelope(home, tmp_path, capsys):
    from conftest import envelope  # noqa: PLC0415
    from cutpoint import cli  # noqa: PLC0415

    file = tmp_path / "joins.json"
    file.write_text('{"joins": [{"from": "a.mp4", "to": "b.mp4", "transition": "wipe"}]}')
    code = cli.main(["assemble", str(tmp_path / "clips"), "--joins", str(file), "--json"])
    doc = envelope(capsys.readouterr().out)
    assert code == 1 and doc["ok"] is False and doc["error"]["code"] == "bad_args"


def test_join_kinds_takes_adjacent_pairs_in_order_and_warns_once_per_unmatched():
    files = [Path(n) for n in ("001_a.mp4", "002_b.mp4", "003_c.mp4")]
    joins = [
        {"from": "002_b.mp4", "to": "003_c.mp4", "transition": "fade"},
        {"from": "002_b.mp4", "to": "001_a.mp4", "transition": "fade"},  # the other way round
        {"from": "001_a.mp4", "to": "003_c.mp4", "transition": "fade"},  # not next to each other
    ]
    with jsonout.run("assemble") as res:
        assert assemble.join_kinds(files, "cut", joins) == ["cut", "fade"]
    assert [w["code"] for w in res.warnings] == ["join_unmatched"] * 2
    assert res.warnings[1]["files"] == ["001_a.mp4", "003_c.mp4"]
    assert assemble.join_kinds(files, "cut", None) is None  # no joins: no per-join logic


def _exact_manifest(clips_dir: Path, names: list[str], exact: set[str]) -> list[Path]:
    clips_dir.mkdir(exist_ok=True)
    entries = []
    for name in names:
        (clips_dir / name).write_bytes(b"x")
        entries.append({"file": name, **({"exact": True} if name in exact else {})})
    (clips_dir / "manifest.json").write_text(json.dumps({"clips": entries}), encoding="utf-8")
    return [clips_dir / n for n in names]


def test_joins_into_and_out_of_an_exact_clip_are_hard_cuts(tmp_path):
    names = ["001_a.mp4", "002_word.mp4", "003_b.mp4", "004_c.mp4"]
    files = _exact_manifest(tmp_path, names, {"002_word.mp4"})
    assert assemble.exact_clips(tmp_path, files) == [False, True, False, False]
    assert assemble.hard_cuts(tmp_path, files, "fade", None) == ["cut", "cut", "fade"]
    kinds = ["fade", "fade", "cut"]  # per-join choices (--joins): the exact clip's still cut
    assert assemble.hard_cuts(tmp_path, files, "cut", kinds) == ["cut", "cut", "cut"]
    plain = _exact_manifest(tmp_path / "plain", names, set())
    assert assemble.hard_cuts(tmp_path / "plain", plain, "fade", None) is None  # nothing changes
    assert assemble.hard_cuts(tmp_path, files[1:2], "fade", None) is None  # one clip: no joins


def test_an_exact_clip_gets_at_most_the_short_edge_fade(tmp_path):
    files = _exact_manifest(tmp_path, ["001_a.mp4", "002_word.mp4"], {"002_word.mp4"})
    assert assemble._edge_fades(tmp_path, files, 0.25) == [0.25, 0.01]


@needs_ffmpeg
def test_assemble_cuts_hard_next_to_a_word_splice(tmp_path, monkeypatch):
    """A fade project with an exact clip: the join into it is a cut, so the final video is
    the clips' whole length (no crossfade overlap)."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    for name in ("001_a.mp4", "002_word.mp4"):
        _clip(clips_dir / name, 2.0, 2.0)
    entries = [
        {"file": "001_a.mp4", "source": "a.mp4", "start": 0.0, "end": 2.0},
        {"file": "002_word.mp4", "source": "a.mp4", "start": 3.0, "end": 5.0, "exact": True},
    ]
    (clips_dir / "manifest.json").write_text(json.dumps({"clips": entries}), encoding="utf-8")
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: None)  # no final.srt
    final = assemble.assemble(clips_dir, join=assemble.JoinOptions(transition="fade", fade_dur=0.5))
    assert _stream_durations(final)["video"] == pytest.approx(4.0, abs=0.05)
    for kind, mark in (("fcpxml", "Cross Dissolve"), ("otio", "Transition")):
        timeline = assemble.assemble(
            clips_dir,
            final,
            join=assemble.JoinOptions(output_format=kind, transition="fade", fade_dur=0.5),
        )
        assert mark not in timeline.read_text(encoding="utf-8"), kind  # a cut, no dissolve
    entries[1].pop("exact")  # the same clips without the splice: the dissolve is there
    (clips_dir / "manifest.json").write_text(json.dumps({"clips": entries}), encoding="utf-8")
    for kind, mark in (("fcpxml", "Cross Dissolve"), ("otio", "Transition")):
        timeline = assemble.assemble(
            clips_dir,
            final,
            join=assemble.JoinOptions(output_format=kind, transition="fade", fade_dur=0.5),
        )
        assert mark in timeline.read_text(encoding="utf-8"), kind


def test_a_join_without_room_becomes_a_cut_alone_and_is_reported():
    a, b, c = _named("a.mp4", "b.mp4", "c.mp4", duration=4.0)
    c = replace(c, duration=0.05, vduration=0.05)  # 45% of it is under one frame
    with jsonout.run("assemble") as res:
        got = assemble.join_fade([a, b, c], "cut", 0.2, ["fade", "fade"])
    assert got == pytest.approx([0.2, 0.0])
    assert [(w["code"], w["files"]) for w in res.warnings] == [
        ("join_no_room", [str(Path("b.mp4").absolute()), str(Path("c.mp4").absolute())])
    ]
    # nothing left to fade: the plain cut, not a list of zeros
    with jsonout.run("assemble"):
        assert assemble.join_fade([a, c], "cut", 0.2, ["fade"]) == 0.0


def test_a_crossfade_without_room_is_a_json_warning_naming_the_shortest_clip():
    a, b = _named("a.mp4", "b.mp4", duration=4.0)
    b = replace(b, duration=0.05, vduration=0.05)  # 45% of it is under one frame
    with jsonout.run("assemble") as res:
        assert assemble.join_fade([a, b], "fade", 0.2) == 0.0
    assert [(w["code"], w["files"]) for w in res.warnings] == [
        ("crossfade_no_room", [str(Path("b.mp4").absolute())])
    ]


def test_an_earlier_output_of_another_format_is_a_json_warning(tmp_path):
    final, old = tmp_path / "final.mp4", tmp_path / "final.otio"
    old.write_text("old", encoding="utf-8")  # no final.fcpxml: no warning for it
    with jsonout.run("assemble") as res:
        assemble._warn_earlier(final, "mp4")
    assert [(w["code"], w["files"]) for w in res.warnings] == [("earlier_output", [str(old)])]


def test_the_fade_length_ignores_clips_that_are_only_on_cut_joins():
    a, b, c = _named("a.mp4", "b.mp4", "c.mp4", duration=10.0)
    c = replace(c, duration=0.5, vduration=0.5)  # would cap a fade at 0.2 s
    assert assemble.join_fade([a, b, c], "cut", 1.0, ["fade", "cut"]) == pytest.approx([1.0, 0.0])
    assert assemble.join_fade([a, b, c], "cut", 1.0, ["fade", "fade"]) == pytest.approx(0.2)
    # joins that all fade take the plain value, as for --transition fade
    assert assemble.join_fade([a, b], "cut", 1.0, ["fade"]) == pytest.approx(1.0)


def test_the_json_joins_output_lists_the_asked_pairs_with_what_they_got():
    files = [Path(n) for n in ("001_a.mp4", "002_b.mp4", "003_c.mp4")]
    asked = [
        {"from": "001_a.mp4", "to": "002_b.mp4", "transition": "fade"},
        {"from": "002_b.mp4", "to": "003_c.mp4", "transition": "fade"},  # came out a cut
    ]
    with jsonout.run("assemble") as res:
        assemble._report_joins(files, asked, [0.2, 0.0])
    assert res.outputs["joins"] == [
        {"from": "001_a.mp4", "to": "002_b.mp4", "transition": "fade"},
        {"from": "002_b.mp4", "to": "003_c.mp4", "transition": "cut"},
    ]
    with jsonout.run("assemble") as res:
        assemble._report_joins(files, [asked[0]], [0.2, 0.2])  # unasked joins are not listed
        assert [j["to"] for j in res.outputs["joins"]] == ["002_b.mp4"]
    with jsonout.run("assemble") as res:
        assemble._report_joins(files, None, 0.0)
    assert "joins" not in res.outputs


def test_assemble_has_no_captions_model_option():
    from cutpoint import cli  # noqa: PLC0415

    with pytest.raises(SystemExit) as info:
        cli.build_parser().parse_args(["assemble", "clips", "--captions", "--model", "small"])
    assert info.value.code == 2
    assert not hasattr(assemble.JoinOptions(), "caption_model")


@pytest.mark.parametrize("join", ["copy", "reencode", "crossfade"])
def test_a_join_of_300_clips_reads_its_graph_from_a_file(tmp_path, monkeypatch, join):
    """#1480: each clip added an ``-i`` and a filter chain to the ffmpeg command, so about 100
    clips took it past the 32,767 characters Windows allows (error 206)."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    files = [tmp_path / "clips" / f"{n:03d}_a-long-dialogue-title-label.mp4" for n in range(300)]
    infos = [media_info(f, 3.0) for f in files]
    option = ffmpeg_utils.filter_script_args(Path("graph.txt"))[0]
    seen: list[tuple[str, Path, str]] = []

    def run(args, **_kw):
        script = Path(args[args.index(option) + 1])
        line = subprocess.list2cmdline(ffmpeg_utils.limit_protocols(args))
        seen.append((line, script, script.read_text(encoding="utf-8")))
        raise FFmpegError("ffmpeg failed")  # the script goes on a failure too

    monkeypatch.setattr(assemble, "run", run)
    out = tmp_path / "final.mp4"
    with pytest.raises(FFmpegError):
        if join == "copy":
            assemble.concat_copy(files, out, infos)
        elif join == "reencode":
            assemble.concat_reencode(files, infos, out)
        else:
            assemble.crossfade(files, infos, out, 0.5)
    [(line, script, graph)] = seen
    assert len(line) < 8000
    assert all(f.name in graph for f in files) and files[0].name not in line
    assert not script.exists()


@pytest.mark.parametrize(
    ("banner", "major"),
    [
        ("ffmpeg version 9.0.2-full_build-www.gyan.dev", 9),
        ("ffmpeg version n7.1", 7),
        ("ffmpeg version 6.1.1-3ubuntu5", 6),
        ("ffmpeg version 5.1.6-0+deb12u1", 5),
        ("ffmpeg version N-118000-gabc", None),
        ("ffmpeg version 2025-01-02-git-abc-full_build", None),
    ],
)
def test_ffmpeg_major_reads_release_versions_only(banner, major):
    assert ffmpeg_utils.ffmpeg_major(f"{banner} Copyright (c) 2000-2026 FFmpeg") == major


def test_the_graph_script_option_follows_the_ffmpeg_version(monkeypatch):
    """ffmpeg 6 has no ``-/filter_complex``; an ffmpeg whose version cannot be read counts as new,
    as ffmpeg 9 has no ``-filter_complex_script``."""
    script = Path("graph.txt")
    monkeypatch.setattr(ffmpeg_utils, "run", lambda *_a, **_k: "ffmpeg version 6.1.1-3ubuntu5")
    assert ffmpeg_utils.filter_script_args(script) == ["-filter_complex_script", str(script)]

    def fail(*_a, **_k):
        raise FFmpegError("ffmpeg failed")

    monkeypatch.setattr(ffmpeg_utils, "run", fail)
    reset_state()
    assert ffmpeg_utils.filter_script_args(script) == ["-/filter_complex", str(script)]


def _ffmpeg(*args: str) -> bytes:
    run = [find_tool("ffmpeg"), "-v", "error", "-y", *args]
    return subprocess.run(run, capture_output=True, check=True).stdout


def _first_frame(path: Path, width: int, height: int) -> np.ndarray:
    """The first frame of ``path`` as gray pixels, turned upright as ffmpeg turns an input.

    Read as a player shows it, through RGB with the file's matrix: a join converts an untagged
    SD clip to BT.709 (#290), which changes the luma of saturated colours, and ffmpeg 6.1 makes
    ``gray`` from the luma alone, whatever the matrix (#1730)."""
    args = ["-i", str(path), "-frames:v", "1", "-vf", "format=rgb24"]
    raw = _ffmpeg(*args, "-f", "rawvideo", "-pix_fmt", "gray", "-")
    return np.frombuffer(raw, np.uint8).reshape(height, width).astype(float)


@needs_ffmpeg
def test_a_join_keeps_the_levels_of_an_untagged_clip(tmp_path, monkeypatch):
    """#1730: a re-encoded join keeps TV range; it does not stretch it to full range."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    ramp = tmp_path / "ramp.mp4"  # untagged SD: the join converts it from BT.601 (#290)
    src = "color=gray:s=320x240:r=25:d=1,format=yuv420p,geq=lum='16+X*219/319':cb=128:cr=128"
    _ffmpeg("-f", "lavfi", "-i", src, "-c:v", "libx264", "-qp", "0", str(ramp))
    out = tmp_path / "final.mp4"
    assemble.concat_reencode([ramp], [ffmpeg_utils.probe(ramp)], out)
    assert ffmpeg_utils.probe(out).color_range == "tv"

    def luma(path: Path) -> np.ndarray:  # gray has no chroma: its luma is that of any matrix
        raw = _ffmpeg(
            "-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"
        )
        return np.frombuffer(raw, np.uint8)[: 320 * 240].reshape(240, 320).astype(float)

    got, want = luma(out).mean(axis=0), luma(ramp).mean(axis=0)
    assert want[0] < 18 and want[-1] > 233  # the ramp spans TV range
    assert np.abs(got - want).max() < 3


@needs_ffmpeg
@pytest.mark.parametrize("flip", [[], ["-display_hflip"]], ids=["turned", "mirrored"])
@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_a_join_turns_a_rotated_clip_upright_as_an_input_is(tmp_path, monkeypatch, angle, flip):
    """#1480: a join reads its clips in the graph (movie), whose frames come as stored. #1936: a
    matrix that mirrors was read as its angle only, so the clip was turned or left as stored."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    plain, turned = tmp_path / "plain.mp4", tmp_path / "turned.mp4"
    src = "testsrc2=s=320x240:r=25:d=1"
    _ffmpeg("-f", "lavfi", "-i", src, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(plain))
    _ffmpeg("-display_rotation", str(angle), *flip, "-i", str(plain), "-c", "copy", str(turned))
    files = [turned, plain]
    infos = [ffmpeg_utils.probe(f) for f in files]
    assert infos[0].mirrored == bool(flip)
    out = tmp_path / "final.mp4"
    assemble.concat_reencode(files, infos, out)
    size = (320, 240) if angle in (0, 180) else (240, 320)
    assert (ffmpeg_utils.probe(out).width, ffmpeg_utils.probe(out).height) == size
    got, want = _first_frame(out, *size), _first_frame(turned, *size)
    assert np.abs(got - want).mean() < 4 < np.abs(got - np.rot90(want, 2)).mean()


@needs_ffmpeg
def test_a_clip_that_starts_late_gives_the_frames_an_input_gives(tmp_path):
    """A clip whose container starts at 1.41 s and video at 1.43 s: read in the graph, it kept
    those timestamps, so the 24 fps of a join took other frames from it than from an -i."""
    clip = tmp_path / "late.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x120:r=30:d=2", "-f", "lavfi", "-i", "sine=d=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-output_ts_offset", "1.43",
            str(clip))  # fmt: skip
    info = ffmpeg_utils.probe(clip)
    assert info.fstart > 1.4 and info.vstart > 0
    ref = replace(info, fps=Fraction(24))
    hashes = [
        _ffmpeg(*inputs, "-filter_complex", assemble._video_chain(0, info, ref, from_input=found),
                "-map", "[v0]", "-f", "framemd5", "-").decode()
        for inputs, found in (([], False), (["-i", str(clip)], True))
    ]  # fmt: skip
    assert hashes[0] == hashes[1] and hashes[0].count("\n0,") == 48


@pytest.mark.parametrize("from_input", [False, True], ids=["movie", "input"])
def test_a_joins_video_filters_are_in_the_order_ffmpeg_7_1_needs(from_input):
    """#1881: ffmpeg 7.1's setpts drops the frame rate of its output until an fps sets one, so
    every crossfade failed (xfade: "current rate of 1/0 is invalid"). Its scale ends the stream
    where the last frame starts, so an fps after it dropped the last frame of each clip. And a
    frame's display matrix reaches the output, so the video of a rotated clip was turned twice."""
    info = replace(_info(2.0, 2.0), fstart=1.41, rotation=90)
    chain = assemble._video_chain(0, info, info, "trim=end_frame=9,", from_input=from_input)
    names = [re.split(r"[=\[]", f)[0] for f in re.split(r"(?<!\\),", chain.removeprefix("[0:V:0]"))]
    assert "setpts" in names and "scale" in names
    assert ("tpad" in names, "sidedata" in names) == (not from_input, not from_input)
    rated = whole = True  # the stream has a frame rate, and ends where its last frame ends
    for name in names:
        assert rated or name != "tpad"
        assert whole or name != "fps"
        rated = name == "fps" or (rated and name != "setpts")
        whole = whole and name != "scale"
    assert rated  # what xfade and concat get


@needs_ffmpeg
def test_a_join_reads_a_clip_whose_name_has_graph_characters(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    files = sorted(export_clips(tmp_path, spans=SHORT).glob("0*.mp4"))
    files[1] = files[1].rename(files[1].with_name("002_it's, a [test]; =%d.mp4"))
    infos = [ffmpeg_utils.probe(f) for f in files]
    copy, reencode = tmp_path / "copy.mp4", tmp_path / "reencode.mp4"
    assemble.concat_copy(files, copy, infos)
    assemble.concat_reencode(files, infos, reencode)
    assert _frames(copy) == _frames(reencode) == sum(_frames(f) for f in files)


def _rated(name: str, rate: str) -> MediaInfo:
    return media_info(Path(name), 2.0, fps=Fraction(rate))


@pytest.mark.parametrize(
    ("rates", "used", "found", "other"),
    [
        (["30", "60"], "30 fps", "30 fps: 1 clip, 60 fps: 1 clip", ["002.mp4"]),
        (["25", "30000/1001", "25"], "25 fps", "25 fps: 2 clips, 29.97 fps: 1 clip", ["002.mp4"]),
        (
            ["24000/1001", "25", "30", "25"],
            "23.976 fps",
            "23.976 fps: 1 clip, 25 fps: 2 clips, 30 fps: 1 clip",
            ["002.mp4", "003.mp4", "004.mp4"],
        ),
        (["30", "30", "30"], None, None, []),
    ],
    ids=["30+60", "25+29.97", "three-rates", "one-rate"],
)
def test_clips_of_different_frame_rates_get_one_warning_naming_the_rates(
    caplog, rates, used, found, other
):
    files = [Path(f"{n:03d}.mp4") for n in range(1, len(rates) + 1)]
    infos = [_rated(f.name, r) for f, r in zip(files, rates, strict=True)]
    with jsonout.run("assemble") as res, caplog.at_level(logging.WARNING):
        assemble._warn_mixed_rates(files, infos, timeline=False)
    if used is None:
        assert res.warnings == [] and not caplog.records
        return
    [w] = res.warnings
    assert w["code"] == "mixed_frame_rates"
    assert w["files"] == [str(Path(n).resolve()) for n in other]
    assert f"({found}); the video is at {used}, the rate of the first clip" in w["message"]
    assert "/1001" not in w["message"]
    assert [r.getMessage() for r in caplog.records] == [w["message"]]


@needs_ffmpeg
def test_a_folder_of_30_and_60_fps_clips_is_joined_at_the_first_rate_with_one_warning(
    tmp_path, monkeypatch, caplog
):
    """Clips of two rates in one folder (an old export, a clip added by hand): the video is at
    the first clip's rate, as always, and says so once, also in the ``--json`` warnings."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    _clip(clips_dir / "001_a.mp4", 1.0, 1.0, rate="30")
    _clip(clips_dir / "002_b.mp4", 1.0, 1.0, rate="60")
    with jsonout.run("assemble") as res, caplog.at_level(logging.WARNING):
        out = assemble.assemble(clips_dir, join=assemble.JoinOptions())
    assert ffmpeg_utils.probe(out).fps == 30
    [w] = res.warnings
    assert (w["code"], w["files"]) == ("mixed_frame_rates", [str(clips_dir / "002_b.mp4")])
    assert "(30 fps: 1 clip, 60 fps: 1 clip); the video is at 30 fps" in w["message"]
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == [
        w["message"]
    ]


@pytest.mark.parametrize("kind", ["fcpxml", "otio"])
def test_a_timeline_of_clips_at_two_rates_warns_once_and_says_what_it_does(
    tmp_path, monkeypatch, caplog, kind
):
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    for name in ("001_a", "002_b"):
        (clips_dir / f"{name}.mp4").write_bytes(b"x")
    rates = {"001_a.mp4": "25", "002_b.mp4": "30000/1001"}
    monkeypatch.setattr(assemble, "probe", lambda p: _rated(p.name, rates[p.name]))
    with jsonout.run("assemble") as res, caplog.at_level(logging.WARNING):
        assemble.assemble(clips_dir, join=assemble.JoinOptions(output_format=kind))
    [w] = [w for w in res.warnings if w["code"] == "mixed_frame_rates"]
    assert w["files"] == [str(clips_dir / "002_b.mp4")]
    assert "the timeline is at 25 fps, the rate of the first clip" in w["message"]
    assert "(25 fps: 1 clip, 29.97 fps: 1 clip)" in w["message"]
    assert "laid out by their length in seconds" in w["message"]
    assert len([r for r in caplog.records if "different frame rates" in r.getMessage()]) == 1
