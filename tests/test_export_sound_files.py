"""A flat clip takes its sound from the recording's sound files when they can be used (#1978,
step 4): one ffmpeg run per clip, the files' samples to the sample, silent without a check where
they have no sound in its range. Without usable files, or with ``CUTPOINT_SOUND_FILES=0``, the
export is the one that reads the recording's sound.

The recordings are made here (:mod:`_tsmedia`): each track a sine of its own pitch."""

from __future__ import annotations

import json
import logging
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from _tsmedia import make_recording
from conftest import needs_ffmpeg
from cutpoint import encode, jsonout, sound
from cutpoint.ffmpeg_utils import FFmpegError, find_tool, probe

pytestmark = pytest.mark.slow

FMT = encode.OutputFormat(64, 48, 25)
PEAKS = encode.PeakPlan("light", -0.1, (0.0,)).filter(0)
RATE = 48000


@pytest.fixture
def runs(monkeypatch) -> list[list[str]]:
    """The export's ffmpeg runs (each also made once more with float PCM sound, beside its
    output: :func:`_pcm`); no sound check may read the recording (``ffprobe`` of its packets)."""
    calls: list[list[str]] = []
    real = encode.run

    def run(args, **kw):
        calls.append(list(args))
        text = real(args, **kw)
        if "aac" in args:  # a clip's export
            pcm = list(args)
            at = pcm.index("aac")
            pcm[at : at + 3] = ["pcm_f32le"]  # no -b:a
            pcm[-1] = str(_pcm_path(Path(args[-1])))
            real(pcm, **kw)
        return text

    def no_check(*_a, **_k):
        raise AssertionError("the recording's sound was checked")

    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(encode, "run", run)
    monkeypatch.setattr(encode, "ffprobe_json", no_check)
    return calls


def _pcm_path(out: Path) -> Path:
    return out.with_name(f"{out.name}.pcm.mkv")


def _pcm(runs: list[list[str]]) -> np.ndarray:
    """The sound of the last clip run, before AAC: float ``(samples, 2)`` at 48 kHz."""
    made = _pcm_path(Path(next(r for r in reversed(runs) if "aac" in r)[-1]))
    args = [find_tool("ffmpeg"), "-v", "error", "-i", str(made), "-map", "0:a:0", "-f", "f32le"]
    raw = subprocess.run([*args, "-"], check=True, capture_output=True, timeout=120).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, 2)


def _export(src: Path, out: Path, clip, fade: float = 0.0, peaks: str = "", sound_=None):
    return encode.export_clip_checked(
        src, probe(src), *clip, out, FMT, False, None, fade, peaks, sound=sound_
    )


def _files(src: Path) -> sound.SoundFiles:
    made = sound.ensure(src)
    assert made is not None
    assert sound.usable(src) is not None
    return made


def _onset(x: np.ndarray) -> float:
    m = np.abs(x.mean(axis=1))
    return float(np.flatnonzero(m >= 0.5 * m.max())[0] / RATE)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ext", "tracks", "clip"),
    [
        ("mp4", [(0.0, None)], (5.001, 7.0)),
        ("ts", [(0.0, None), (6.5, None)], (5.0, 7.0)),
        ("mkv", [(0.3, 4.0), (0.0, None)], (3.0, 5.0)),
    ],
    ids=["mp4", "ts copyts, late track", "mkv, a track ends"],
)
def test_the_clip_sound_is_the_samples_of_the_files(tmp_path, runs, ext, tracks, clip):
    """Each track's samples from where its span starts, a late one delayed by whole samples, a
    shorter one padded, summed: to the sample, also beside a picture read with ``-copyts``
    (TS), which keeps the times of the files' reads as they are."""
    src = make_recording(tmp_path / f"a.{ext}", 12, tracks, channels=2, rate=RATE, codec="aac")
    _files(src)
    clocked = sound.usable(src)
    assert clocked is not None
    out = tmp_path / "clip.mp4"

    assert _export(src, out, clip) is None

    assert len(runs) == 1
    assert ("-copyts" in runs[0]) == (ext == "ts")
    spans = [sound.span(clocked, i, *clip) for i in range(len(tracks))]
    want = np.zeros((max(s.length for s in spans if s), 2), np.float32)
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
@pytest.mark.parametrize("ext", ["mp4", "mkv", "ts", "mpg"])
def test_a_late_track_starts_and_an_early_one_ends_where_the_recording_has_them(
    tmp_path, runs, ext
):
    """A track whose sound starts at 6.5 s is heard 1.5 s into a clip from 5 s; one that ends
    at 4 s ends about 1 s into a clip from 3 s, its fade with it (where the files' sound ends,
    not ffprobe's end of the track)."""
    codec = "mp2" if ext == "mpg" else "aac"
    src = make_recording(tmp_path / f"a.{ext}", 12, [(6.5, None)], rate=RATE, codec=codec)
    _files(src)
    _export(src, tmp_path / "late.mp4", (5.0, 7.0))
    assert _onset(_pcm(runs)) == pytest.approx(1.5, abs=0.001)

    src = make_recording(tmp_path / f"b.{ext}", 12, [(0.0, 4.0)], rate=RATE, codec=codec)
    _files(src)
    runs.clear()
    _export(src, tmp_path / "early.mp4", (3.0, 5.0), 0.1, PEAKS)
    assert len(runs) == 1
    pcm = np.abs(_pcm(runs)).max(axis=1)
    # what the decoder gives of the last frames: up to the end padding of an AAC encode (MKV, TS)
    assert 1.0 <= len(pcm) / RATE <= 1.05
    assert pcm[-RATE // 100 :].max() < 0.2 * pcm[RATE // 2 : RATE * 8 // 10].max()  # faded out


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ext", "tracks", "clip"),
    [
        ("ts", [(0.0, 4.0), (0.02, 4.0)], (5.0, 7.0)),
        ("mpg", [(0.0, 4.0), (0.02, 4.0)], (5.0, 7.0)),
        ("mp4", [(6.5, 8.0)], (1.0, 3.0)),
    ],
    ids=["ts", "mpg", "mp4 before the sound"],
)
def test_a_clip_without_sound_in_the_files_is_silent_at_once(tmp_path, runs, ext, tracks, clip):
    """#1966, #1976: a clip after the sound of a .ts/.mpg with several tracks no longer stops the
    export on ffmpeg 7 and later, nor is it silent with a warning that this cannot be confirmed:
    the files confirm it. One run with silence, no check of the recording's sound."""
    codec = "mp2" if ext == "mpg" else "aac"
    src = make_recording(tmp_path / f"a.{ext}", 12, tracks, rate=RATE, codec=codec)
    _files(src)
    out, said = tmp_path / "clip.mp4", encode.ClipSound()

    with jsonout.run("clips") as res:
        assert _export(src, out, clip, 0.1, PEAKS, said) is None

    assert res.warnings == []
    assert said.mark is None
    assert [encode.SILENCE in " ".join(r) for r in runs] == [True]
    got = probe(out)
    assert got.audio_streams == 1
    assert got.audio_duration == pytest.approx(clip[1] - clip[0], abs=0.025)


@needs_ffmpeg
def test_without_usable_files_the_export_is_the_one_before(tmp_path, runs, monkeypatch):
    """With ``CUTPOINT_SOUND_FILES=0``, and for a recording without sound files, a clip's runs are
    the ones that read the recording's sound, to the argument; with the files, the sound is read
    from them."""
    src = make_recording(tmp_path / "a.ts", 12, [(0.0, 4.0), (0.02, 4.0)], rate=RATE, codec="aac")
    monkeypatch.setattr(encode, "ffprobe_json", encode.ffmpeg_utils.ffprobe_json)  # as before

    def export() -> list[list[str]]:
        runs.clear()
        for name, clip in (("a.mp4", (1.0, 3.0)), ("b.mp4", (5.0, 7.0))):
            _export(src, tmp_path / name, clip)
        return list(runs)

    before = export()
    _files(src)
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    assert export() == before
    monkeypatch.delenv("CUTPOINT_SOUND_FILES")
    after = export()
    assert len(after) == 2  # one per clip; the second silent at once
    assert [any(a.endswith(".wav") for a in r) for r in after] == [True, False]
    assert len(before) > 2
    assert not any(a.endswith(".wav") for r in before for a in r)


@needs_ffmpeg
def test_sound_files_removed_before_the_run_are_not_a_failure(tmp_path, runs, monkeypatch, caplog):
    """The cache limit removes sound files first: removed between the check and ffmpeg's read,
    the clip reads the recording's sound instead, with one INFO line."""
    src = make_recording(tmp_path / "a.mp4", 12, [(0.0, None)], rate=RATE, codec="aac")
    files = _files(src)
    real = encode.run

    def run(args, **kw):
        for t in files.tracks:
            if t.file is not None:
                t.file.unlink(missing_ok=True)
        return real(args, **kw)

    monkeypatch.setattr(encode, "run", run)
    monkeypatch.setattr(encode, "ffprobe_json", encode.ffmpeg_utils.ffprobe_json)
    out = tmp_path / "clip.mp4"
    with caplog.at_level(logging.INFO, logger="cutpoint.encode"):
        assert _export(src, out, (5.0, 7.0)) is None

    told = [r for r in caplog.records if "sound files" in r.getMessage()]
    assert len(told) == 1
    assert told[0].levelno == logging.INFO
    assert probe(out).audio_duration == pytest.approx(2.0, abs=0.025)


def _cut_mp4(src: Path, share: float) -> None:
    """Point the chunks of ``src`` (an MP4) from ``share`` of its bytes on past its end, size and
    time kept:
    its sound files stay usable, its picture and sound cannot be read from there on."""
    data = bytearray(src.read_bytes())
    seen = src.stat()
    at = data.find(b"stco")
    while at >= 0:
        size, count = (
            struct.unpack_from(">I", data, at - 4)[0],
            struct.unpack_from(">I", data, at + 8)[0],
        )
        if size == 16 + 4 * count:
            for k in range(count):
                (off,) = struct.unpack_from(">I", data, at + 12 + 4 * k)
                if off > share * len(data):
                    struct.pack_into(">I", data, at + 12 + 4 * k, off + len(data))
        at = data.find(b"stco", at + 4)
    src.write_bytes(data)
    os.utime(src, ns=(seen.st_atime_ns, seen.st_mtime_ns))


@needs_ffmpeg
def test_a_clip_whose_picture_breaks_off_is_trimmed_though_its_sound_files_go_on(tmp_path, runs):
    """#1978 review: the sound files deliver all of a clip's sound where the recording's picture
    can no longer be read, so the clip is judged by its picture, as a silent one: retried, then
    trimmed before the spot with ``read_error_trimmed``, its picture and sound ending together."""
    src = make_recording(tmp_path / "a.mp4", 12, [(0.0, None)], rate=RATE, codec="aac")
    _files(src)
    _cut_mp4(src, 0.45)  # about 5.4 s into its 12 s
    assert sound.usable(src) is not None
    out = tmp_path / "clip.mp4"

    with jsonout.run("clips") as res:
        rec = _export(src, out, (5.0, 7.0))

    assert rec is not None
    assert rec["retried"] and rec["failure_time"] is not None
    assert 5.1 < rec["end"] < 6.9
    assert [w["code"] for w in res.warnings] == ["read_error_trimmed"]
    got = probe(out)
    picture = got.vstart + got.vduration
    assert picture == pytest.approx(rec["end"] - 5.0, abs=0.1)
    assert got.audio_duration == pytest.approx(picture, abs=0.1)


@needs_ffmpeg
def test_a_silent_clip_is_unreadable_when_the_files_say_a_track_did_not_decode(tmp_path, runs):
    """A track without a frame that decodes (and no decode error) has no file: a clip silent in
    the files whose mix has it gets ``sound_unreadable`` from the sidecar, without a probe."""
    src = make_recording(tmp_path / "a.mp4", 12, [(0.0, 4.0), (0.0, None)], rate=RATE, codec="aac")
    files = _files(src)
    side = files.folder / sound.SIDECAR
    data = json.loads(side.read_text())
    data["tracks"][1].update(file=None, flag="undecodable", samples=0, error_count=0)
    side.write_text(json.dumps(data))
    out, said = tmp_path / "clip.mp4", encode.ClipSound()

    with jsonout.run("clips") as res:
        assert _export(src, out, (5.0, 7.0), sound_=said) is None

    assert [w["code"] for w in res.warnings] == ["sound_unreadable"]
    assert said.mark == "unreadable"
    assert [encode.SILENCE in " ".join(r) for r in runs] == [True]


@needs_ffmpeg
def test_a_run_from_the_files_that_writes_no_sound_fails(tmp_path, runs, monkeypatch):
    """The files always deliver a clip's sound, so an output without it is ffmpeg's fault, not a
    clip without sound (#2057): the export fails instead of passing a mute clip."""
    src = make_recording(tmp_path / "a.mp4", 12, [(0.0, None)], rate=RATE, codec="aac")
    _files(src)
    recorded = encode.run

    def mute(args, **kw):  # ffmpeg writing the picture only
        args = list(args)
        at = next(
            i for i, a in enumerate(args) if a == "-filter_complex" and args[i + 1].endswith("[a]")
        )
        del args[at : at + 2]
        at = args.index("[a]")
        del args[at - 1 : at + 1]
        return recorded(args, **kw)

    monkeypatch.setattr(encode, "run", mute)
    with pytest.raises(FFmpegError, match="without sound"):
        _export(src, tmp_path / "clip.mp4", (5.0, 7.0))


@needs_ffmpeg
def test_ffmpeg_failing_on_files_still_there_fails_as_before(tmp_path, runs, monkeypatch):
    """Only files the cache limit removed send a clip back to the recording's sound: when
    ffmpeg fails while they are there, its error ends the export as it does reading the
    recording, after that one run."""
    src = make_recording(tmp_path / "a.mp4", 12, [(0.0, None)], rate=RATE, codec="aac")
    _files(src)
    tried: list[list[str]] = []

    def fail(args, **_kw):
        tried.append(list(args))
        raise FFmpegError("ffmpeg failed: something broke")

    monkeypatch.setattr(encode, "run", fail)
    with pytest.raises(FFmpegError) as now:
        _export(src, tmp_path / "clip.mp4", (5.0, 7.0))
    assert len(tried) == 1 and any(a.endswith(".wav") for a in tried[0])

    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    monkeypatch.setattr(encode, "ffprobe_json", encode.ffmpeg_utils.ffprobe_json)
    with pytest.raises(FFmpegError) as before:
        _export(src, tmp_path / "clip.mp4", (5.0, 7.0))
    assert str(now.value) == str(before.value)


@needs_ffmpeg
def test_a_track_whose_file_names_no_speakers_is_read_from_the_recording(
    tmp_path, runs, monkeypatch
):
    """PyAV writes an AAC 5.1(side) track (in any container) as six channels without a speaker
    mask, whose layout (and downmix) ffmpeg would guess: such a clip reads the recording's sound
    as before."""
    src = tmp_path / "a.mkv"
    pan = "pan=5.1(side)|c0=c0|c1=c0|c2=c0|c3=c0|c4=c0|c5=c0"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
         "testsrc=size=128x96:rate=10:duration=12", "-f", "lavfi", "-i",
         f"sine=frequency=440:sample_rate={RATE}:duration=12", "-af", pan, "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)],
        check=True, capture_output=True, timeout=120,
    )  # fmt: skip
    files = _files(src)
    assert files.tracks[0].channels == 6
    assert sound.channel_mask(files.tracks[0]) == 0
    monkeypatch.setattr(encode, "ffprobe_json", encode.ffmpeg_utils.ffprobe_json)

    def export() -> list[list[str]]:
        runs.clear()
        _export(src, tmp_path / "clip.mp4", (5.0, 7.0))
        return list(runs)

    now = export()
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    assert export() == now
    assert not any(a.endswith(".wav") for r in now for a in r)
