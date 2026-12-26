"""A 360 clip takes its sound from the recording's sound files when they can be used, as a flat
clip does (#1978, step 5): the WAV inputs after the picture inputs, without the decoder's options
and without ``-copyts``; one run, the files' samples to the sample, silent without a check where
they have no sound in its range. Without usable files, or with ``CUTPOINT_SOUND_FILES=0``, every
command is the one that reads the recording's sound.

The recordings are made here (:mod:`_tsmedia`): each track a sine of its own pitch; the picture
is read as an equirect, the sound is the recording's (``clip.source``) whatever the picture."""

from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from _tsmedia import make_recording
from conftest import needs_ffmpeg
from cutpoint import encode, jsonout, sound
from cutpoint.ffmpeg_utils import FFmpegError, HwDecoder, VideoEncoder, find_tool, probe
from cutpoint.pano import project, render
from pano_helpers import x3clip
from test_clips_without_sound import CUT, _cut_off, _make

pytestmark = pytest.mark.slow

RATE = 48000
LENGTH = 12.0
FPS = 10.0  # of make_recording's picture
FMT = render.Format360(64, 48, 25)
INIT = {"h_fov": 90.0, "v_fov": 60.0}
ROT = "rorder=ryp:yaw=0.000:pitch=0.000:roll=0.000"
_HAS_SOUND, _FFPROBE_JSON = encode.has_sound, encode.ffprobe_json  # before `runs` forbids them


def _clip(src: Path):
    return x3clip(lrv=str(src), fps=FPS, frames=int(LENGTH * FPS), duration=LENGTH)


def _source(src: Path, mode: str = "sdk") -> project.RenderSource:
    if mode == "dfisheye":  # two lens files: the recording's picture twice
        return project.RenderSource("dfisheye", (str(src), str(src)), "dfisheye", False, True, "t")
    return project.RenderSource("sdk", (str(src),), "equirect", True, False, "test")


def _files(src: Path) -> sound.SoundFiles:
    made = sound.ensure(src)
    assert made is not None
    assert sound.usable(src) is not None
    return made


def _pcm_path(out: Path) -> Path:
    return out.with_name(f"{out.name}.pcm.mkv")


@pytest.fixture
def runs(monkeypatch) -> list[list[str]]:
    """The render's ffmpeg runs (each also made once more with float PCM sound, beside its
    output: :func:`_pcm`); no check may read the recording's sound (a ``framecrc`` run of
    :func:`~cutpoint.encode.has_sound`, an ``ffprobe`` of its packets)."""
    calls: list[list[str]] = []
    real = render.run

    def run(args, **kw):
        calls.append(list(args))
        text = real(args, **kw)
        if "aac" in args:
            pcm = list(args)
            at = pcm.index("aac")
            pcm[at : at + 3] = ["pcm_f32le"]  # no -b:a
            pcm[-1] = str(_pcm_path(Path(args[-1])))
            real(pcm, **kw)
        return text

    def no_check(*_a, **_k):
        raise AssertionError("the recording's sound was checked")

    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(render, "gpu_pass_for", lambda _path: None)
    monkeypatch.setattr(render, "run", run)
    monkeypatch.setattr(encode, "has_sound", no_check)
    monkeypatch.setattr(encode, "ffprobe_json", no_check)
    return calls


def _pcm(runs: list[list[str]]) -> np.ndarray:
    """The sound of the last render, before AAC: float ``(samples, 2)`` at 48 kHz."""
    made = _pcm_path(Path(next(r for r in reversed(runs) if "aac" in r)[-1]))
    args = [find_tool("ffmpeg"), "-v", "error", "-i", str(made), "-map", "0:a:0", "-f", "f32le"]
    raw = subprocess.run([*args, "-"], check=True, capture_output=True, timeout=120).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, 2)


def _render(
    src: Path, out: Path, start: float, end: float, fade: float = 0.0, picture: Path | None = None
) -> dict:
    """The 360 render of ``src``, its picture from ``picture`` (a stitched file) or ``src``."""
    path = {"keys": [{"t": t, "yaw": 10.0, "pitch": 0.0, "fov": 90.0} for t in (0.0, LENGTH)]}
    return render.render_segment(
        _clip(src), path, start, end, out, fmt=FMT, src=_source(picture or src), audio_fade=fade
    )


def _runs(src: Path, start: float, end: float, mode: str, tmp_path: Path) -> render._Runs:
    return render._ffmpeg_runs(
        _clip(src), _source(src, mode), start, end, FMT, INIT, ROT, None, 0.25, None, tmp_path,
        "", "c.mp4",
    )  # fmt: skip


def _inputs(args: list[str]) -> list[tuple[int, str]]:
    return [(i, args[i + 1]) for i, a in enumerate(args) if a == "-i"]


def _sound_graph(args: list[str]) -> str:
    return [args[i + 1] for i, a in enumerate(args) if a == "-filter_complex"][1]


@needs_ffmpeg
@pytest.mark.parametrize("mode", ["sdk", "dfisheye"])
@pytest.mark.parametrize("dec", [None, HwDecoder("cuda")], ids=["cpu", "cuda"])
@pytest.mark.parametrize("left_out", [False, True], ids=["two tracks", "late track alone"])
def test_the_command_reads_the_files_only_when_they_can_be_used(
    tmp_path, monkeypatch, mode, dec, left_out
):
    """Never analysed and ``CUTPOINT_SOUND_FILES=0``: the command as before, to the argument
    (the late track of a TS mixed alone: the sound and so the pictures placed with
    ``-copyts``). With the files: the pictures with their decoder's options and plain seek
    first, then one WAV input per track mixed, without any option of the decoder; no
    ``-copyts``."""
    monkeypatch.setattr(render, "gpu_pass_for", lambda _path: None)
    if left_out:
        monkeypatch.setattr(encode, "export_tracks", lambda *_a, **_k: (1,))
    src = make_recording(tmp_path / "a.ts", LENGTH, [(0.0, None), (6.5, None)], channels=2,
                         rate=RATE, codec="aac")  # fmt: skip
    enc, dst = VideoEncoder("cpu"), tmp_path / "c.mp4"

    def args() -> list[str]:
        return _runs(src, 5.0, 7.0, mode, tmp_path).args_for(enc, dec, dst)

    before = args()
    assert ("-copyts" in before) == left_out
    _files(src)
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    assert args() == before
    monkeypatch.delenv("CUTPOINT_SOUND_FILES")
    after = args()

    n = 2 if mode == "dfisheye" else 1
    inputs = _inputs(after)
    assert [p for _, p in inputs[:n]] == [str(src)] * n
    assert [Path(p).suffix for _, p in inputs[n:]] == [".wav"] * (1 if left_out else 2)  # last
    assert "-copyts" not in after and "-f" not in after[: inputs[-1][0]]  # no lavfi silence
    hw = dec.input_args() if dec else []
    for k, (at, _) in enumerate(inputs):
        if k < n:  # the decoder's options and the plain seek
            assert after[at - 4 - len(hw) : at] == [*hw, "-ss", "5.000000", "-t", "2.000"]
        else:
            assert after[at - 4] == "-ss" and after[at - 2] == "-t"
    assert after.count("-hwaccel") == (n if dec else 0)  # so none before a WAV input
    graph = _sound_graph(after)
    assert graph.startswith(f"[{n}:a]atrim=") and (f"[{n + 1}:a]atrim=" in graph) != left_out


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ext", "tracks", "clip"),
    [
        ("mp4", [(0.0, None)], (5.0, 7.0)),
        ("mp4", [(0.3, 4.0), (0.0, None)], (3.0, 5.0)),
        ("ts", [(0.0, None), (6.5, None)], (5.0, 7.0)),
    ],
    ids=["one track", "two tracks, one ends", "ts, late track"],
)
def test_the_360_clip_sound_is_the_samples_of_the_files(tmp_path, runs, ext, tracks, clip):
    """One render; each track's samples from where its span starts, a late one delayed by whole
    samples, a shorter one padded, summed: to the sample. The TS recording's picture comes from
    a stitched file (a 360 picture is never a TS; its one-GOP picture has no frame after a plain
    seek), its sound from the recording's files."""
    src = make_recording(tmp_path / f"a.{ext}", LENGTH, tracks, channels=2, rate=RATE, codec="aac")
    picture = make_recording(tmp_path / "stitched.mp4", LENGTH, []) if ext == "ts" else None
    _files(src)
    clocked = sound.usable(src)
    assert clocked is not None

    rec = _render(src, tmp_path / "clip.mp4", *clip, picture=picture)

    assert rec["read_error"] is None and rec["sound"] is None
    assert len(runs) == 1 and "-copyts" not in runs[0]
    spans = [sound.span(clocked, i, *clip) for i in range(len(tracks))]
    want = np.zeros((round((clip[1] - clip[0]) * RATE), 2), np.float32)
    for s in spans:
        assert s is not None
        with s.file.open("rb") as f:
            f.seek(sound._HEADER + 8 * s.first)
            got = np.fromfile(f, "<f4", 2 * (s.end - s.first)).reshape(-1, 2)
        want[s.lead : s.length] += got
    pcm = _pcm(runs)
    assert len(pcm) == len(want)
    np.testing.assert_array_equal(pcm, want)


@needs_ffmpeg
def test_the_fade_out_is_at_the_clip_end_where_the_files_sound_ends_before_it(tmp_path, runs):
    """The owner's export decision for 360 too: the audio as long as the picture, silent after
    the track's sound ends, the fade-out at the clip's end (not at the sound's, as from the
    recording: ``test_fade_out_ends_with_the_source_audio``)."""
    src = make_recording(tmp_path / "a.mp4", LENGTH, [(0.0, 4.0)], channels=2, rate=RATE,
                         codec="aac")  # fmt: skip
    _files(src)
    out = tmp_path / "clip.mp4"

    _render(src, out, 3.0, 5.0, fade=0.25)

    assert len(runs) == 1
    assert "afade=t=out:st=1.750:d=0.250" in _sound_graph(runs[0])
    assert probe(out).audio_duration == pytest.approx(2.0, abs=1024 / RATE)
    pcm = np.abs(_pcm(runs)).max(axis=1)
    assert pcm[RATE // 2 : RATE * 9 // 10].max() > 0.05  # the sound up to 1 s in
    assert pcm[RATE * 11 // 10 :].max() < 1e-4  # then silence to the clip's end


@needs_ffmpeg
@pytest.mark.parametrize(
    ("tracks", "undecodable", "mark", "codes"),
    [
        ([(6.5, 8.0)], False, None, []),
        ([(0.0, 4.0), (0.0, None)], True, "unreadable", ["sound_unreadable"]),
    ],
    ids=["no sound in range", "a track did not decode"],
)
def test_a_360_clip_without_sound_in_the_files_is_silent_at_once(
    tmp_path, runs, tracks, undecodable, mark, codes
):
    """One run with silence and no check of the recording's sound; the sidecar alone tells a
    clip of a track that did not decode (``sound_unreadable``, ``"sound": "unreadable"``); never
    ``"unconfirmed"``."""
    src = make_recording(tmp_path / "a.mp4", LENGTH, tracks, rate=RATE, codec="aac")
    files = _files(src)
    if undecodable:
        side = files.folder / sound.SIDECAR
        data = json.loads(side.read_text())
        data["tracks"][1].update(file=None, flag="undecodable", samples=0, error_count=0)
        side.write_text(json.dumps(data))
    clip = (1.0, 3.0) if not undecodable else (5.0, 7.0)
    out = tmp_path / "clip.mp4"

    with jsonout.run("clips") as res:
        rec = _render(src, out, *clip, fade=0.1)

    assert [w["code"] for w in res.warnings] == codes
    assert rec["sound"] == mark
    assert [encode.SILENCE in " ".join(r) for r in runs] == [True]
    got = probe(out)
    assert got.audio_streams == 1
    assert got.audio_duration == pytest.approx(2.0, abs=0.025)


@needs_ffmpeg
def test_sound_files_removed_before_the_render_are_not_a_failure(
    tmp_path, runs, monkeypatch, caplog
):
    """The cache limit removes sound files first: removed between the decision and ffmpeg's
    read, the clip is rendered once more with the recording's sound, by the command it had
    before, with the flat export's one INFO line."""
    src = make_recording(tmp_path / "a.mp4", LENGTH, [(0.0, None)], rate=RATE, codec="aac")
    files = _files(src)
    monkeypatch.setattr(encode, "ffprobe_json", encode.ffmpeg_utils.ffprobe_json)
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    _render(src, tmp_path / "clip.mp4", 5.0, 7.0)
    old = runs.pop()
    monkeypatch.delenv("CUTPOINT_SOUND_FILES")
    recorded = render.run

    def run(args, **kw):
        for t in files.tracks:
            if t.file is not None:
                t.file.unlink(missing_ok=True)
        return recorded(args, **kw)

    monkeypatch.setattr(render, "run", run)
    with caplog.at_level(logging.INFO, logger="cutpoint"):
        rec = _render(src, tmp_path / "clip.mp4", 5.0, 7.0)

    told = [(r.levelno, r.getMessage()) for r in caplog.records if "sound files" in r.getMessage()]
    assert told == [
        (
            logging.INFO,
            "clip.mp4: the sound files of a.mp4 were removed meanwhile; its sound is read from "
            "the recording",
        )
    ]
    assert len(runs) == 2 and any(a.endswith(".wav") for a in runs[0])
    assert runs[1] == old
    assert rec["read_error"] is None and rec["sound"] is None
    assert probe(tmp_path / "clip.mp4").audio_duration == pytest.approx(2.0, abs=0.025)


def _cut_picture(tmp_path: Path) -> Path:
    """A stitched picture that stops at :data:`CUT` s though its header says it goes on."""
    return _cut_off(_make(tmp_path / "stitched.mp4", (), "-movflags", "+faststart"), CUT)


def _apart(args: list[str]) -> tuple[float, dict[str, float], str]:
    """The output's ``-t``, each WAV input's ``-t`` and the sound graph of a render."""
    wavs = {Path(p).name: float(args[at - 1]) for at, p in _inputs(args) if p.endswith(".wav")}
    return float(args[len(args) - 1 - args[::-1].index("-t") + 1]), wavs, _sound_graph(args)


@needs_ffmpeg
def test_a_short_picture_is_rendered_again_with_the_files_decided_for_its_length(tmp_path, runs):
    """A picture that comes out short is rendered again as long as it is, its sound decided again
    for that range as a flat export is made again with its safe end: the fade-out at the new end,
    a track that ends before it padded to it, and no WAV read longer than the new range needs."""
    src = make_recording(tmp_path / "a.mp4", LENGTH, [(0.0, 7.0), (0.0, None)], rate=RATE,
                         codec="aac")  # fmt: skip
    _files(src)
    out = tmp_path / "clip.mp4"

    rec = _render(src, out, 5.0, 11.0, fade=0.25, picture=_cut_picture(tmp_path))

    assert rec["read_error"] is not None and rec["sound"] is None
    assert len(runs) == 2
    (long, long_wavs, _), (dur, wavs, graph) = _apart(runs[0]), _apart(runs[1])
    assert long == 6.0 and dur == pytest.approx(CUT - 5.0, abs=0.2)
    fade = re.search(r"afade=t=out:st=([\d.]+):d=0\.250", graph)
    assert fade is not None and float(fade[1]) == pytest.approx(dur - 0.25, abs=0.001)
    assert len(re.findall(r"apad=whole_len=(\d+)", graph)) == 1  # the track that ends at 7 s
    pad = re.search(r"apad=whole_len=(\d+)", graph)
    assert pad is not None and int(pad[1]) == pytest.approx(dur * RATE, abs=RATE * 0.001)
    margin = encode.FILE_READ_MARGIN_S + 1e-6
    assert wavs["track-1.wav"] <= dur + margin < long_wavs["track-1.wav"]
    assert wavs["track-0.wav"] == long_wavs["track-0.wav"] <= 2.0 + margin  # its sound ends


@needs_ffmpeg
def test_a_short_picture_without_sound_in_its_range_is_rendered_again_silent(tmp_path, runs):
    """The full range has sound (from 9 s), the short picture's range none: the second render
    is silent the files' way (silence, no check of the recording), without a mark or warning."""
    src = make_recording(tmp_path / "a.mp4", LENGTH, [(9.0, None)], rate=RATE, codec="aac")
    _files(src)
    out = tmp_path / "clip.mp4"

    with jsonout.run("clips") as res:
        rec = _render(src, out, 5.0, 11.0, fade=0.1, picture=_cut_picture(tmp_path))

    assert res.warnings == [] and rec["sound"] is None
    assert [any(a.endswith(".wav") for a in r) for r in runs] == [True, False]
    assert encode.SILENCE in " ".join(runs[1])
    got = probe(out)
    assert got.audio_streams == 1
    assert got.audio_duration == pytest.approx(rec["read_error"]["end"] - 5.0, abs=0.1)


@needs_ffmpeg
def test_sound_files_removed_before_the_short_render_are_not_a_failure(
    tmp_path, runs, monkeypatch, caplog
):
    """Removed by the cache limit after the first render, the files are not there when the short
    picture's render decides its sound again: it reads the recording's sound for the shorter
    range, with the line the export's decision gives then (once per source)."""
    src = make_recording(tmp_path / "a.mp4", LENGTH, [(0.0, None)], rate=RATE, codec="aac")
    files = _files(src)
    recorded = render.run

    def run(args, **kw):
        text = recorded(args, **kw)
        for t in files.tracks:  # after the first render
            if t.file is not None:
                t.file.unlink(missing_ok=True)
        return text

    monkeypatch.setattr(render, "run", run)
    out = tmp_path / "clip.mp4"
    with caplog.at_level(logging.INFO, logger="cutpoint"):
        rec = _render(src, out, 5.0, 11.0, picture=_cut_picture(tmp_path))

    told = [(r.levelno, r.getMessage()) for r in caplog.records if "sound files" in r.getMessage()]
    assert told == [
        (
            logging.INFO,
            "a.mp4: its sound files cannot be used (the file of audio track 1 is missing); its "
            "sound is read from the recording",
        )
    ]
    assert len(runs) == 2 and any(a.endswith(".wav") for a in runs[0])
    assert not any(a.endswith(".wav") for a in runs[1]) and str(src) in runs[1]
    assert encode.SILENCE not in " ".join(runs[1])
    assert rec["sound"] is None
    got = probe(out)
    assert got.audio_streams == 1
    assert got.audio_duration == pytest.approx(rec["read_error"]["end"] - 5.0, abs=0.1)


@needs_ffmpeg
def test_a_short_render_from_the_files_that_writes_no_sound_fails(tmp_path, runs, monkeypatch):
    """The short picture's render from the files is checked as the first one is: without its
    sound it fails, not kept as complete."""
    src = make_recording(tmp_path / "a.mp4", LENGTH, [(0.0, None)], rate=RATE, codec="aac")
    _files(src)
    recorded = render.run

    def mute_second(args, **kw):
        if len(runs) == 1:  # the first render made: ffmpeg writes the next one's picture only
            args = _mute(args)
        return recorded(args, **kw)

    monkeypatch.setattr(render, "run", mute_second)
    with pytest.raises(FFmpegError, match="without sound"):
        _render(src, tmp_path / "clip.mp4", 5.0, 11.0, picture=_cut_picture(tmp_path))
    assert len(runs) == 2


@needs_ffmpeg
@pytest.mark.parametrize(
    ("sound_from", "damage", "clip"),
    [
        ("none", "written shorter", (5.0, 11.0)),
        ("recording", "cut off", (5.0, 11.0)),
        ("files", "cut off", (5.0, 11.0)),
        ("recording", "stitched cut off", (5.0, 11.0)),
        ("none", None, (6.0, LENGTH + 0.04)),
    ],
    ids=[
        "silent, written shorter",
        "recording's sound",
        "sound files",
        "stitched, recording's sound",
        "healthy, to the end",
    ],
)
def test_a_clip_ends_where_either_lens_file_ends(tmp_path, runs, sound_from, damage, clip):
    """#1960: with the second lens file cut off at :data:`CUT` s (or written only that long), the
    clip kept its length, half of its picture standing still from there, and was not reported.
    It ends there now and is reported as a short picture (rendered again: its sound as long,
    faded out at the new end). So does a stitched picture cut off beside the recording's sound.
    Healthy lens files a frame apart (the first the longer), the clip to the first one's end:
    one render, no read error, every frame of the shorter one (the last held, not lost), and the
    sound a frame longer."""
    tone = ((0.0, LENGTH),) if sound_from == "recording" else ()
    first = _make(tmp_path / "lens0.mp4", tone, "-movflags", "+faststart", video=LENGTH + 0.04)
    second = _make(tmp_path / "lens1.mp4", tone, "-movflags", "+faststart",
                   video=CUT if damage == "written shorter" else LENGTH)  # fmt: skip
    second = _cut_off(second, CUT) if damage == "cut off" else second
    src = first
    if sound_from == "files":
        src = make_recording(tmp_path / "a.mp4", LENGTH, [(0.0, None)], rate=RATE, codec="aac")
        _files(src)
    path = {"keys": [{"t": t, "yaw": 10.0, "pitch": 0.0, "fov": 90.0} for t in (0.0, LENGTH)]}
    inputs = (str(first), str(second))
    lenses = project.RenderSource("dfisheye", inputs, "dfisheye", True, True, "t")
    if damage == "stitched cut off":  # the sound from the intact first file
        lenses = _source(_cut_picture(tmp_path))
    out = tmp_path / "clip.mp4"

    with jsonout.run("clips") as res:
        rec = render.render_segment(
            _clip(src), path, *clip, out, fmt=FMT, src=lenses, audio_fade=0.25
        )

    renders = [r for r in runs if "[v]" in r]
    got = probe(out)
    assert res.warnings == []
    if damage is None:
        assert rec["read_error"] is None and len(renders) == 1
        assert round(got.vduration * 25) == 150  # the second file's 6 s from 6 s on: none lost
        assert got.audio_duration == pytest.approx(got.vduration + 0.04, abs=0.005)
        graph = renders[0][renders[0].index("-filter_complex") + 1]
        assert "hstack=inputs=2:shortest=1,tpad=stop=1:stop_mode=clone,v360" in graph
        return
    err = rec["read_error"]
    assert err is not None and err["failure_time"] == err["end"]
    assert CUT - 2 / 25 - 0.01 <= err["end"] <= CUT + 0.01  # within a frame or two of the cut
    assert len(renders) == 2
    dur = float(renders[1][len(renders[1]) - 1 - renders[1][::-1].index("-t") + 1])
    assert dur == pytest.approx(err["end"] - clip[0], abs=0.001)
    assert got.vduration == pytest.approx(dur, abs=0.05)
    assert got.audio_duration == pytest.approx(dur, abs=0.05)
    if sound_from != "none":
        fade = re.search(r"afade=t=out:st=([\d.]+):d=0\.250", _sound_graph(renders[1]))
        assert fade is not None and float(fade[1]) == pytest.approx(dur - 0.25, abs=0.001)


@needs_ffmpeg
def test_a_short_lens_picture_before_the_recordings_sound_is_rendered_again_silent(
    tmp_path, runs, monkeypatch
):
    """#1960 (L1 of #2157): the recording's own sound starts at 9 s and the second lens file ends
    at 7.2 s. The render made again for 5-7.2 s has no sound in its range; ffmpeg left the empty
    stream out (6.1, and 9.0.2 with the sound in a graph of its own), so the clip had no audio
    stream at all. It is made again silent, as a clip wholly before the sound is: one audio
    stream as long as the picture, no mark, no warning."""
    monkeypatch.setattr(encode, "has_sound", _HAS_SOUND)  # the recording's sound is checked
    monkeypatch.setattr(encode, "ffprobe_json", _FFPROBE_JSON)
    fs = ("-movflags", "+faststart")
    first = _make(tmp_path / "lens0.mp4", ((9.0, LENGTH),), *fs, video=LENGTH + 0.04)
    second = _make(tmp_path / "lens1.mp4", (), *fs, video=7.2)
    path = {"keys": [{"t": t, "yaw": 10.0, "pitch": 0.0, "fov": 90.0} for t in (0.0, LENGTH)]}
    inputs = (str(first), str(second))
    lenses = project.RenderSource("dfisheye", inputs, "dfisheye", True, True, "t")
    out = tmp_path / "clip.mp4"

    with jsonout.run("clips") as res:
        rec = render.render_segment(_clip(first), path, 5.0, 11.0, out, fmt=FMT, src=lenses)

    err = rec["read_error"]
    assert err is not None and err["end"] == pytest.approx(7.2, abs=0.01)
    assert res.warnings == [] and rec["sound"] is None
    assert encode.SILENCE in " ".join([r for r in runs if "[v]" in r][-1])  # last: the silent one
    got = probe(out)
    assert got.audio_streams == 1
    assert got.audio_duration == pytest.approx(got.vduration, abs=0.04)


def _mute(args: list[str]) -> list[str]:
    """``args`` without the sound: ffmpeg writing the picture only."""
    args = list(args)
    at = [i for i, a in enumerate(args) if a == "-filter_complex"][1]
    del args[at : at + 2]
    at = args.index("[a]")
    del args[at - 1 : at + 1]
    return args


@needs_ffmpeg
def test_a_render_from_the_files_that_writes_no_sound_fails(tmp_path, runs, monkeypatch):
    """The files always deliver a clip's sound: a render without it is ffmpeg's fault, not a
    clip without sound (#2057), and fails instead of being rendered again silent."""
    src = make_recording(tmp_path / "a.mp4", LENGTH, [(0.0, None)], rate=RATE, codec="aac")
    _files(src)
    recorded = render.run

    def mute(args, **kw):  # ffmpeg writing the picture only
        args = list(args)
        at = [i for i, a in enumerate(args) if a == "-filter_complex"][1]
        del args[at : at + 2]
        at = args.index("[a]")
        del args[at - 1 : at + 1]
        return recorded(args, **kw)

    monkeypatch.setattr(render, "run", mute)
    with pytest.raises(FFmpegError, match="without sound"):
        _render(src, tmp_path / "clip.mp4", 5.0, 7.0)
    assert len(runs) == 1


@needs_ffmpeg
def test_a_start_off_the_millisecond_grid_reads_the_files_from_it(tmp_path, monkeypatch):
    """Pano's start is frame-exact to the microsecond (``digits=6``): the WAV read and its
    ``atrim`` start at that start's sample, not at the millisecond's."""
    monkeypatch.setattr(render, "gpu_pass_for", lambda _path: None)
    src = make_recording(tmp_path / "a.mp4", LENGTH, [(0.0, None)], rate=RATE, codec="aac")
    _files(src)
    clocked = sound.usable(src)
    assert clocked is not None
    start, end = 151 * 1001 / 30000, 7.0  # frame 151 at 29.97 fps: 5.038367 s
    t0 = round(start, 6)
    s = sound.span(clocked, 0, t0, t0 + round(end - start, 6))
    ms = sound.span(clocked, 0, round(start, 3), round(start, 3) + round(end - start, 3))
    assert s is not None and ms is not None and s.first != ms.first  # the digits matter here

    runs = _runs(src, start, end, "sdk", tmp_path)
    args = runs.args_for(VideoEncoder("cpu"), None, tmp_path / "c.mp4")

    assert runs.files is not None and runs.files.spans == (s,)
    at, wav = _inputs(args)[1]
    assert wav == str(s.file)
    lo = s.first // 6 * 6  # 48 kHz: a whole µs every 6 samples
    assert args[at - 4 : at] == ["-ss", f"{lo / RATE:.6f}", "-t", args[at - 1]]
    assert f"atrim=start_sample={s.first - lo}:end_sample={s.end - lo}" in _sound_graph(args)


@needs_ffmpeg
def test_sound_window_is_what_the_render_gives_file_sound(tmp_path, runs, monkeypatch):
    """``sound_window`` (for the peak plan) is the ``(read, info, start, end)`` of the render's
    ``_file_sound``, for a start off the millisecond grid."""
    src = make_recording(tmp_path / "a.mp4", LENGTH, [(0.0, None)], rate=RATE, codec="aac")
    _files(src)
    clip = x3clip(lrv=str(src), fps=30000 / 1001, frames=int(LENGTH * FPS), duration=LENGTH)
    start, end = 151 * 1001 / 30000, 6.0
    given: list[tuple] = []
    real = encode._file_sound

    def spy(read, info, a, b, *args, **kw):
        given.append((read, info.path, a, b))
        return real(read, info, a, b, *args, **kw)

    monkeypatch.setattr(render, "_file_sound", spy)
    path = {"keys": [{"t": t, "yaw": 10.0, "pitch": 0.0, "fov": 90.0} for t in (0.0, LENGTH)]}
    render.render_segment(
        clip, path, start, end, tmp_path / "c.mp4", fmt=FMT, src=_source(src), audio_fade=0.0
    )

    read, info, at, to = render.sound_window(clip, start, end)
    assert round(at, 3) != at  # off the millisecond grid
    assert given[0] == (read, info.path, at, to)
