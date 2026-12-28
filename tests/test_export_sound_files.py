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
from types import SimpleNamespace

import numpy as np
import pytest

from _tsmedia import keys, make_recording
from conftest import needs_ffmpeg
from cutpoint import clips, encode, ffmpeg_utils, jsonout, sound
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


# One AAC frame (1024 samples at 48 kHz, s): how far an encoder may round a clip's sound
AAC_FRAME_S = 1024 / RATE


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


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
    (TS, and MP4 and MKV since #2194), which keeps the times of the files' reads as they are."""
    src = make_recording(tmp_path / f"a.{ext}", 12, tracks, channels=2, rate=RATE, codec="aac")
    _files(src)
    clocked = sound.usable(src)
    assert clocked is not None
    out = tmp_path / "clip.mp4"

    assert _export(src, out, clip) is None

    assert len(runs) == 1
    assert "-copyts" in runs[0]  # the picture by the file's own timestamps (#2194)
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
def test_with_the_sound_files_the_picture_is_read_from_its_own_key_frame(tmp_path, runs):
    """#2256: the read of a clip whose sound comes from the sound files leaves its own sound
    unused, so it seeks to just before the clip's key frame however soon after it the clip
    starts, not 2 s before it (which decoded the group of frames before); the sound is still the
    samples of the files."""
    raw = make_recording(
        tmp_path / "raw.mp4", 12, [(0.0, None)], channels=2, rate=RATE, codec="aac", bframes=False
    )
    src = tmp_path / "a.mp4"  # with a key frame every 2 s (x264 puts one in 25 s at 10 fps)
    args = [find_tool("ffmpeg"), "-v", "error", "-y", "-i", str(raw), "-c:a", "copy"]
    args += ["-c:v", "libx264", "-g", "20", "-bf", "0", "-threads", "1", str(src)]
    subprocess.run(args, check=True, timeout=120)
    _files(src)
    clocked = sound.usable(src)
    assert clocked is not None
    key = next(k for k in keys(src) if k >= 4)
    clip = (round(key + 0.001, 3), round(key + 2.001, 3))

    assert _export(src, tmp_path / "clip.mp4", clip) is None

    assert len(runs) == 1
    at = runs[0].index("-copyts")
    assert runs[0][at + 1 : at + 3] == ["-ss", f"{key - 1e-6:.6f}"]
    span = sound.span(clocked, 0, *clip)
    assert span is not None
    with span.file.open("rb") as f:
        f.seek(sound._HEADER + 8 * span.first)
        want = np.fromfile(f, "<f4", 2 * (span.end - span.first)).reshape(-1, 2)
    np.testing.assert_array_equal(_pcm(runs), want)


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv", "ts", "mpg"])
def test_a_late_track_starts_and_an_early_one_ends_where_the_recording_has_them(
    tmp_path, runs, ext
):
    """A track whose sound starts at 6.5 s is heard 1.5 s into a clip from 5 s; one that ends
    at 4 s ends about 1 s into a clip from 3 s (where the files' sound ends, not ffprobe's end of
    the track), unfaded, with silence after it to the clip's end, where the fade-out is."""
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
    assert len(pcm) / RATE == pytest.approx(2.0, abs=AAC_FRAME_S)
    assert probe(tmp_path / "early.mp4").audio_duration == pytest.approx(2.0, abs=AAC_FRAME_S)
    level = pcm[RATE // 2 : RATE * 8 // 10].max()
    # what the decoder gives of the last frames: up to the end padding of an AAC encode (MKV, TS)
    assert pcm[RATE * 95 // 100 : RATE].max() > 0.5 * level  # not faded where its sound ends
    assert _rms(pcm[RATE * 11 // 10 :]) < 1e-4  # silence from there to the clip's end
    af = runs[0][runs[0].index("-filter_complex", runs[0].index("-filter_complex") + 1) + 1]
    assert "afade=t=out:st=1.900:d=0.100" in af  # the fade-out at the clip's end


@needs_ffmpeg
def test_two_tracks_that_end_in_the_clip_run_to_its_end(tmp_path, runs):
    """Several tracks whose sound all ends inside the clip are padded to the clip's end too, not
    to the end of the one that goes on longest."""
    src = make_recording(tmp_path / "a.mp4", 12, [(0.0, 4.0), (0.0, 4.5)], rate=RATE, codec="aac")
    _files(src)
    out = tmp_path / "clip.mp4"

    assert _export(src, out, (3.0, 6.0)) is None

    assert len(runs) == 1
    pcm = np.abs(_pcm(runs)).max(axis=1)
    assert len(pcm) / RATE == pytest.approx(3.0, abs=AAC_FRAME_S)
    assert probe(out).audio_duration == pytest.approx(3.0, abs=AAC_FRAME_S)
    assert _rms(pcm[RATE * 16 // 10 :]) < 1e-4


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
    with caplog.at_level(logging.INFO, logger="cutpoint"):
        assert _export(src, out, (5.0, 7.0)) is None

    # the export's own line (_export: its ffmpeg run found them gone), nothing else
    told = [(r.levelno, r.getMessage()) for r in caplog.records if "sound files" in r.getMessage()]
    assert told == [
        (
            logging.INFO,
            "clip.mp4: the sound files of a.mp4 were removed meanwhile; its sound is read from "
            "the recording",
        )
    ]
    assert probe(out).audio_duration == pytest.approx(2.0, abs=0.025)


def _told(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if "sound files cannot be used" in r.getMessage()]


@needs_ffmpeg
def test_sound_files_of_the_wrong_size_are_told_once_per_source(
    tmp_path, runs, monkeypatch, caplog
):
    """A sound file cut short makes the files unusable: the clips read the recording's sound, and
    one INFO line, for the source and not per clip, says so and why."""
    src = make_recording(tmp_path / "a.mp4", 12, [(0.0, None)], rate=RATE, codec="aac")
    wav = _files(src).tracks[0].file
    assert wav is not None
    with wav.open("r+b") as f:
        f.truncate(wav.stat().st_size - 6)
    monkeypatch.setattr(encode, "ffprobe_json", encode.ffmpeg_utils.ffprobe_json)

    with caplog.at_level(logging.INFO, logger="cutpoint"):
        for name, clip in (("c1.mp4", (1.0, 3.0)), ("c2.mp4", (5.0, 7.0))):
            assert _export(src, tmp_path / name, clip) is None

    assert not any(a.endswith(".wav") for r in runs for a in r)
    told = _told(caplog)
    assert [r.levelno for r in told] == [logging.INFO]
    assert told[0].getMessage() == (
        "a.mp4: its sound files cannot be used (the file of audio track 1 has the wrong size); "
        "its sound is read from the recording"
    )


@needs_ffmpeg
def test_a_recording_never_analysed_says_nothing_of_sound_files(
    tmp_path, runs, monkeypatch, caplog
):
    """Without any sound files (not analysed yet) the clip reads the recording's sound quietly."""
    src = make_recording(tmp_path / "a.mp4", 12, [(0.0, None)], rate=RATE, codec="aac")
    monkeypatch.setattr(encode, "ffprobe_json", encode.ffmpeg_utils.ffprobe_json)

    with caplog.at_level(logging.DEBUG, logger="cutpoint"):
        assert _export(src, tmp_path / "clip.mp4", (5.0, 7.0)) is None

    assert not any("sound files" in r.getMessage() for r in caplog.records)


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
@pytest.mark.parametrize(
    ("tracks", "want"),
    [(None, [0]), (range(2), [0, 1]), ((), []), ((0, 0), "0 given twice"), ((2,), "2 out of")],
    ids=["the clip's", "given", "none: silence", "twice", "out of range"],
)
def test_given_tracks_are_read_as_they_are(tmp_path, monkeypatch, tracks, want):
    """``tracks`` replaces the clip's own (here only track 0, as of a duplicate track): each
    given track's span, none for none; an index given twice (it would be mixed twice, +6 dB) or
    not of the recording is refused."""
    src = make_recording(tmp_path / "a.mp4", 12, [(0.0, None), (0.0, None)], rate=RATE, codec="aac")
    _files(src)
    monkeypatch.setattr(encode, "_clip_tracks", lambda *_a: (0,))
    info = probe(src)
    if isinstance(want, str):
        with pytest.raises(ValueError, match=f"index {want}.* 2 tracks"):
            encode._file_sound(src, info, 5.0, 7.0, "clip", tracks=tracks)
        return
    got = encode._file_sound(src, info, 5.0, 7.0, "clip", tracks=tracks)
    assert got is not None
    assert [s.track for s in got.spans] == want


@needs_ffmpeg
def test_a_track_whose_file_names_no_speakers_is_read_from_the_recording(
    tmp_path, runs, monkeypatch, caplog
):
    """A track of more than two channels whose sound file names no speakers (mask 0: PyAV writes
    some, such as an AAC 5.1(side) track from some encoders, so) is read from the recording, as
    before: from the file ffmpeg would guess its layout, and so its downmix. The mask is written
    into the file here, as how a track reads back depends on the ffmpeg that encoded it."""
    src = make_recording(tmp_path / "a.mkv", 12, [(0.0, None)], channels=6, rate=RATE, codec="aac")
    track = _files(src).tracks[0]
    assert track.channels == 6 and track.file is not None
    with track.file.open("r+b") as f:  # same size: the files stay usable
        f.seek(sound._MASK_AT)
        f.write(struct.pack("<I", 0))
    assert sound.usable(src) is not None
    assert sound.channel_mask(track) == 0
    monkeypatch.setattr(encode, "ffprobe_json", encode.ffmpeg_utils.ffprobe_json)

    def export() -> list[list[str]]:
        runs.clear()
        _export(src, tmp_path / "clip.mp4", (5.0, 7.0))
        return list(runs)

    with caplog.at_level(logging.INFO, logger="cutpoint"):
        now = export()
        assert [r.getMessage() for r in _told(caplog)] == [
            "a.mkv: its sound files cannot be used (the file of audio track 1 names no speakers "
            "for its channels); its sound is read from the recording"
        ]
        monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
        caplog.clear()
        assert export() == now
        assert _told(caplog) == []
    assert not any(a.endswith(".wav") for r in now for a in r)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("ext", "tracks", "clip"),
    [
        ("mkv", [(0.0, None), (0.35, None)], (6.2, 8.2)),
        ("mp4", [(0.0, 4.0), (0.0, 4.5)], (3.0, 6.0)),
    ],
    ids=["mkv, late track", "mp4, the sound ends in the clip"],
)
def test_the_peak_loudness_is_that_of_the_exported_sound(
    tmp_path, runs, monkeypatch, ext, tracks, clip
):
    """#1978: the ``--compress-peaks`` loudness of a clip whose sound comes from the sound files
    is that of the sound its export makes before the compressor, as long as the clip (silence
    after the sound's end counts), measured without reading the recording."""
    src = make_recording(tmp_path / f"a.{ext}", 12, tracks, channels=2, rate=RATE, codec="aac")
    _files(src)
    _export(src, tmp_path / "clip.mp4", clip)
    made = _pcm_path(Path(next(r for r in reversed(runs) if "aac" in r)[-1]))
    want = ffmpeg_utils.graph_momentary(["-i", str(made)], "[0:a:0]")
    calls: list[list[str]] = []
    real = ffmpeg_utils.run

    def run(args, **kw):
        calls.append(list(args))
        return real(args, **kw)

    monkeypatch.setattr(ffmpeg_utils, "run", run)
    got = encode.file_momentary(src, probe(src), *clip, "clip.mp4")

    assert got is not None
    assert len(got) == pytest.approx(10 * (clip[1] - clip[0]), abs=1)

    def heard(series: list[float]) -> list[float]:
        # ebur128 may print a silent block after sound as nan, which is not read (no level)
        return [b for b in series if b > encode.SILENT_LUFS]

    assert len(heard(got)) == len(heard(want)) > 5
    np.testing.assert_allclose(heard(got), heard(want), atol=0.05)
    assert len(calls) == 1
    assert str(src) not in calls[0]


def _plans(src: Path, spans, pano: bool = False) -> list[SimpleNamespace]:
    info = probe(src)
    return [
        SimpleNamespace(src=src, info=info, start=a, end=b, name=f"{n:03d}.mp4", pano=pano)
        for n, (a, b) in enumerate(spans)
    ]


@needs_ffmpeg
def test_the_peak_plan_reads_the_recording_only_where_the_export_does(
    tmp_path, monkeypatch, caplog
):
    """The ``--compress-peaks`` plan measures a clip from the sound files when its export reads
    them, not at all where they have no sound (it is silent), and from the recording with
    ``CUTPOINT_SOUND_FILES=0``, for 360 clips, and when the files are removed by the cache limit
    before ffmpeg reads them (the one INFO line the export's check gives), with the same plan."""
    src = make_recording(tmp_path / "a.ts", 12, [(0.0, 8.0), (0.02, 8.0)], rate=RATE, codec="aac")
    files = _files(src)
    spans = [(1.0, 3.0), (4.0, 6.5), (9.0, 11.0)]  # the last after the sound
    calls: list[list[str]] = []
    real = ffmpeg_utils.run
    gone = False

    def run(args, **kw):
        calls.append(list(args))
        if gone:
            for t in files.tracks:
                if t.file is not None:
                    t.file.unlink(missing_ok=True)
        return real(args, **kw)

    monkeypatch.setattr(ffmpeg_utils, "run", run)

    def plan(pano: bool = False) -> tuple[list[str], list[float | None]]:
        calls.clear()
        return clips.peak_filters(_plans(src, spans, pano), "light")

    def read(call: list[str]) -> bool:
        return str(src) in call

    now = plan()
    assert calls and not any(read(c) for c in calls)
    assert len([c for c in calls if c.count("-i") == 2]) == len(calls)  # two tracks; none silent
    assert len(calls) <= 2 * 2  # two clips with sound, measured at most twice each
    assert now[1][2] is None  # the silent one gets no filter

    old = plan(pano=True)
    assert calls and all(read(c) for c in calls)
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    assert plan() == old
    assert all(read(c) for c in calls)
    monkeypatch.delenv("CUTPOINT_SOUND_FILES")

    gone = True
    monkeypatch.setattr(encode, "MEASURE_WORKERS", 1)  # the clips in order: which line is told
    with caplog.at_level(logging.INFO, logger="cutpoint"):
        assert plan() == old
    # the first clip's run finds the files gone and is measured from the recording without a
    # line; the next clip's check finds a file missing: sound.usable's line, as the export's
    # check would say it without the plan (once per source)
    told = [(r.levelno, r.getMessage()) for r in caplog.records if "sound files" in r.getMessage()]
    assert told == [
        (
            logging.INFO,
            "a.ts: its sound files cannot be used (the file of audio track 1 is missing); its "
            "sound is read from the recording",
        )
    ]
