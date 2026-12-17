"""The analysis audio and the waveform follow the container's clock: a forward gap in a TS's
timestamps is silence in them, not cut out (#1056), and audio that starts after the video starts
that late in them, in an MPEG-TS/PS too (#1064)."""

from __future__ import annotations

import os
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from _tsmedia import PART_S, join_parts, make_part
from conftest import ffmpeg_found, media_info
from cutpoint import analyze, cache, encode, envelope, ffmpeg_utils, stage, tsrepair
from cutpoint.ffmpeg_utils import (
    AUDIO_CLOCK,
    decode_pcm,
    decode_pcm_args,
    extract_audio,
    find_tool,
    probe,
    read_pcm_window,
    video_clock_args,
    wav_duration,
)
from cutpoint.sources import READ_ERRORS_FILE

pytestmark = [
    pytest.mark.ffmpeg,
    pytest.mark.skipif(not ffmpeg_found(), reason="ffmpeg not found"),
]

GAP = (PART_S + 0.5, 9 - 0.5)  # inside the silent stretch of gap5/gap5_2tr (s): 4 to 9


@pytest.fixture(scope="module")
def media(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("audio-clock-media")
    a, b = make_part(d, "a.ts"), make_part(d, "b.ts")
    a2 = make_part(d, "a2.ts", tracks=2)
    return {
        "normal": a,
        "back": join_parts(d / "back.ts", a, b),
        "small": join_parts(d / "small.ts", a, make_part(d, "s.ts", off=3.9)),
        "gap5": join_parts(d / "gap5.ts", a, make_part(d, "g.ts", off=9)),
        "gap5_2tr": join_parts(d / "gap5-2tr.ts", a2, make_part(d, "g2.ts", off=9, tracks=2)),
        # the audio starts 0.5 s after the video
        "delayed": _delay(a, d / "delayed.mkv"),
        "delayed_ts": _delay(a, d / "delayed.ts", "mpegts"),
        "delayed_ps": _delay(make_part(d, "p.mpg", fmt="mpeg"), d / "delayed.mpg", "mpeg"),
        "delayed_2tr": _delay(a2, d / "delayed-2tr.ts", "mpegts", tracks=2),
    }


def _delay(src: Path, out: Path, fmt: str | None = None, tracks: int = 1) -> Path:
    """A copy of ``src`` whose audio tracks start 0.5 s after its video."""
    maps = [a for i in range(tracks) for a in ("-map", f"1:a:{i}")]
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-y", "-i", str(src), "-itsoffset", "0.5",
         "-i", str(src), "-map", "0:v", *maps, "-c", "copy", *(["-f", fmt] if fmt else []),
         str(out)],
        check=True,
    )  # fmt: skip
    return out


def _samples(wav: Path) -> np.ndarray:
    with wave.open(str(wav), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)


def _rms(wav: Path, t0: float, t1: float) -> float:
    x = _samples(wav)[int(t0 * 16000) : int(t1 * 16000)]
    return float(np.sqrt(np.mean(x**2))) if len(x) else 0.0


def _extract(src: Path, tmp_path: Path, **kw) -> tuple[Path, float]:
    wav = tmp_path / "audio16k.wav"
    extract_audio(src, wav, probe(src), **kw)
    return wav, probe(src).duration


@pytest.mark.parametrize("name", ["gap5", "gap5_2tr"])
def test_a_gap_in_the_timestamps_is_silence_in_the_audio(media, tmp_path, name):
    wav, probed = _extract(media[name], tmp_path)

    assert probed > 2 * PART_S + 4  # the file plays the gap
    assert wav_duration(wav) == pytest.approx(probed, abs=0.05)
    assert _rms(wav, *GAP) < 5  # silent
    assert _rms(wav, 0.5, PART_S - 0.5) > 200  # the first part is sound
    assert _rms(wav, 9.5, 12.5) > 200  # and so is the part after the gap, at its own time


@pytest.mark.parametrize(
    ("name", "length"), [("normal", PART_S), ("back", 2 * PART_S), ("small", 2 * PART_S - 0.1)]
)
def test_audio_without_a_forward_gap_is_as_long_as_before(media, tmp_path, name, length):
    wav, _ = _extract(media[name], tmp_path)  # a backward jump: the probe says less than it plays

    assert wav_duration(wav) == pytest.approx(length, abs=0.5)
    assert _rms(wav, 0.5, PART_S - 0.5) > 200


def _onset(x: np.ndarray, t0: float = 0.0, rate: int = 16000) -> float:
    """Time (s) of the first loud sample of ``x``, which starts at ``t0``."""
    return t0 + int(np.argmax(np.abs(x) > 2000)) / rate


@pytest.mark.parametrize("name", ["delayed", "delayed_ts", "delayed_ps", "delayed_2tr"])
def test_audio_that_starts_after_the_video_starts_with_silence(media, tmp_path, name):
    info = probe(media[name])
    assert info.astart - info.vstart == pytest.approx(0.5, abs=0.05)
    wav, _ = _extract(media[name], tmp_path)

    assert _rms(wav, 0.0, 0.45) < 5
    assert _rms(wav, 0.7, 3.5) > 200
    assert _onset(_samples(wav)) == pytest.approx(0.5, abs=0.1)
    assert wav_duration(wav) == pytest.approx(0.5 + PART_S, abs=0.15)  # to the audio's end


def test_a_seeked_read_of_a_ts_keeps_the_delay(media, tmp_path):
    """#1064: an audio-only read starts the TS's clock where the audio starts, so a seek lands
    the delay late; the video read with it keeps the seek on the file's clock."""
    src = media["delayed_ts"]
    info = probe(src)
    wav, _ = _extract(src, tmp_path, start=0.2)

    assert _onset(_samples(wav), 0.2) == pytest.approx(0.5, abs=0.1)
    assert wav_duration(wav) == pytest.approx(0.5 + PART_S - 0.2, abs=0.15)
    got = np.frombuffer(read_pcm_window(src, info, 0.2, 2.2), dtype="<i2").astype(np.float64)
    assert _onset(got, 0.2) == pytest.approx(0.5, abs=0.1)
    assert len(got) == pytest.approx(2.0 * 16000, abs=0.05 * 16000)  # the window, no more


def test_only_a_ts_or_ps_read_reads_the_video_too(monkeypatch, tmp_path):
    """MP4, MKV and the rest keep the commands they had; a TS/PS gets the discarded video, with
    the window's length on it too."""
    calls: list[list[str]] = []
    monkeypatch.setattr(
        ffmpeg_utils, "run_progress", lambda args, *_a, **_k: calls.append(args) or None
    )
    monkeypatch.setattr(Path, "replace", lambda self, dst: dst)
    for container in ("mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm", "mpegts", "mpeg"):
        info = media_info(tmp_path / "v", 12.0, container=container)
        extract_audio(info.path, tmp_path / "audio16k.wav", info, tracks=(0,))
    plain = ["-map", "0:a:0", "-af", AUDIO_CLOCK, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"]
    assert [c[c.index("-vn") + 1 : -1] for c in calls[:2]] == [plain, plain]
    for c in calls[2:]:
        assert c[-len(video_clock_args()) :] == video_clock_args()
        assert c[c.index("-vn") + 1 : -1 - len(video_clock_args())] == plain

    assert "null" not in decode_pcm_args("v.mkv", sr=16000, start=1.0, duration=2.0)
    ts = decode_pcm_args("v.ts", sr=16000, start=1.0, duration=2.0, video=True)
    assert ts[-9:] == ["-map", "0:V:0?", "-c:v", "copy", "-t", "2.000", "-f", "null", "-"]
    assert ts[ts.index("-i") + 1 : ts.index("-i") + 4] == ["v.ts", "-t", "2.000"]
    assert "null" not in envelope.ffmpeg_args("a.mkv", (0, 1))
    assert envelope.ffmpeg_args("a.ts", (0, 1), video=True)[-len(video_clock_args()) :] == (
        video_clock_args()
    )


def test_a_seeked_extract_is_as_long_as_the_rest_of_the_file(media, tmp_path):
    start = 10.0  # past the gap
    wav, probed = _extract(media["gap5"], tmp_path, start=start)

    assert wav_duration(wav) == pytest.approx(probed - start, abs=0.15)
    assert _rms(wav, 0.2, 1.5) > 200


@pytest.mark.parametrize("name", ["gap5", "gap5_2tr"])
def test_the_window_fallback_is_at_the_same_time_as_the_wav(media, tmp_path, name):
    """#1290: a window decoded straight from the source (no cached WAV covers it) puts the
    sound after a timestamp gap where the analysis WAV puts it."""
    src = media[name]
    info = probe(src)
    wav, _ = _extract(src, tmp_path)
    t0, t1 = 7.0, 11.0  # the sound resumes at 9 s, inside the window
    want = _samples(wav)[int(t0 * 16000) : int(t1 * 16000)]
    got = np.frombuffer(read_pcm_window(src, info, t0, t1), dtype="<i2").astype(np.float64)

    def onset(x: np.ndarray) -> float:
        return t0 + int(np.argmax(np.abs(x) > 2000)) / 16000

    assert onset(want) == pytest.approx(9.0, abs=0.2)  # the WAV is on the container's clock
    assert onset(got) == pytest.approx(onset(want), abs=0.05)
    assert len(got) == pytest.approx(len(want), abs=0.05 * 16000)


def test_a_gap_is_no_read_error(media, tmp_path):
    src = media["gap5"]
    info = probe(src)
    wav = tmp_path / "audio16k.wav"
    res = extract_audio(src, wav, info)

    assert analyze.check_read(src, info, 0.0, wav, tmp_path, res) is None
    assert not (tmp_path / READ_ERRORS_FILE).exists()


def test_the_waveform_follows_the_clock_too(media):
    one = envelope.ffmpeg_args("a.ts")
    assert one[one.index("-af") + 1] == AUDIO_CLOCK
    two = envelope.ffmpeg_args("a.ts", (0, 1))
    graph = two[two.index("-filter_complex") + 1]
    assert graph == f"{ffmpeg_utils.clocked_mix((0, 1), clock=ffmpeg_utils.PCM_MIX_CLOCK)}[a]"
    done = subprocess.run(
        [find_tool("ffmpeg"), *envelope.ffmpeg_args(str(media["gap5"]))[1:]],
        capture_output=True, check=True,
    )  # fmt: skip
    seconds = len(done.stdout) / 2 / envelope.RATE
    assert seconds == pytest.approx(probe(media["gap5"]).duration, abs=0.1)


def test_the_waveform_of_a_ts_keeps_the_delay_of_its_audio(media):
    done = subprocess.run(
        [find_tool("ffmpeg"), *envelope.ffmpeg_args(str(media["delayed_ts"]), video=True)[1:]],
        capture_output=True, check=True,
    )  # fmt: skip
    pcm = np.frombuffer(done.stdout, dtype="<i2")
    assert _onset(pcm, rate=envelope.RATE) == pytest.approx(0.5, abs=0.1)


# --- caches made before the audio followed the clock --------------------------------------------


def _wav(path: Path, seconds: float) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * int(16000 * seconds))


def _old_cache(cdir: Path, wav_s: float, record: dict | None = None) -> None:
    """The folder of a run before the clock file: the WAV, what is made of it, an unrelated cache."""
    cdir.mkdir(parents=True, exist_ok=True)
    _wav(cdir / "audio16k.wav", wav_s)
    for name in ("loudness.json", "transcript-small.json", "fallback-transcript-small.json",
                 "events-audio-ab12.json", "voice-ab12.npz", "scenes-v3.json"):  # fmt: skip
        (cdir / name).write_text("x", encoding="utf-8")
    if record is not None:
        cache.save_json(cdir / READ_ERRORS_FILE, record)


LENGTH_ONLY = {"version": 1, "messages": [], "missing_s": 5.0, "audio_s": 20.0}
FFMPEG_ERROR = {"version": 1, "messages": ["Error during demuxing: Input/output error"]}


def test_a_wav_that_left_out_a_gap_is_made_again_with_what_came_of_it(tmp_path, caplog):
    cdir = tmp_path / "cdir"
    _old_cache(cdir, 20.0, LENGTH_ONLY)
    caplog.set_level("INFO", logger="cutpoint.analyze")

    analyze._audio_clock(Path("a.ts"), media_info(Path("a.ts"), 25.0), 0.0, cdir)

    assert sorted(p.name for p in cdir.iterdir()) == ["scenes-v3.json"]
    assert "left out 5.0 s where the timestamps jump; extracting it again" in caplog.text


def test_a_wav_of_full_length_is_kept_and_marked(tmp_path):
    cdir = tmp_path / "cdir"
    _old_cache(cdir, 25.0)
    before = {p.name for p in cdir.iterdir()}

    analyze._audio_clock(Path("a.ts"), media_info(Path("a.ts"), 25.0), 0.0, cdir)

    assert {p.name for p in cdir.iterdir()} == before | {analyze.CLOCK_FILE}
    assert cache.load_json(cdir / analyze.CLOCK_FILE) == {"version": analyze.CLOCK_VERSION}


def test_a_wav_cut_short_by_an_ffmpeg_error_is_kept_and_marked(tmp_path):
    cdir = tmp_path / "cdir"
    _old_cache(cdir, 20.0, FFMPEG_ERROR)
    before = {p.name for p in cdir.iterdir()}

    analyze._audio_clock(Path("a.ts"), media_info(Path("a.ts"), 25.0), 0.0, cdir)

    assert {p.name for p in cdir.iterdir()} == before | {analyze.CLOCK_FILE}
    assert cache.load_json(cdir / READ_ERRORS_FILE) == FFMPEG_ERROR


def test_a_recovered_part_is_measured_from_its_offset(tmp_path):
    cdir = tmp_path / "cdir"
    _old_cache(cdir, 15.0)  # a part from 10 s of a 25 s source

    analyze._audio_clock(Path("a.ts"), media_info(Path("a.ts"), 25.0), 10.0, cdir)

    assert (cdir / "audio16k.wav").exists()
    assert (cdir / analyze.CLOCK_FILE).exists()


def test_the_check_is_made_once(tmp_path):
    cdir = tmp_path / "cdir"
    _old_cache(cdir, 25.0)
    analyze._audio_clock(Path("a.ts"), media_info(Path("a.ts"), 25.0), 0.0, cdir)
    before = {p.name: p.stat().st_mtime_ns for p in cdir.iterdir()}

    # a probe that says the file is longer: the marked WAV is not judged again
    analyze._audio_clock(Path("a.ts"), media_info(Path("a.ts"), 40.0), 0.0, cdir)

    assert {p.name: p.stat().st_mtime_ns for p in cdir.iterdir()} == before


def test_without_a_wav_nothing_is_written(tmp_path):
    analyze._audio_clock(Path("a.ts"), media_info(Path("a.ts"), 25.0), 0.0, tmp_path)

    assert not list(tmp_path.iterdir())


def test_a_wav_that_cannot_be_removed_is_judged_again_next_run(monkeypatch, tmp_path):
    cdir = tmp_path / "cdir"
    _old_cache(cdir, 20.0, LENGTH_ONLY)
    unlink = Path.unlink

    def locked(self, missing_ok=False):
        if self.name == "audio16k.wav":
            raise PermissionError("in use")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", locked)
    analyze._audio_clock(Path("a.ts"), media_info(Path("a.ts"), 25.0), 0.0, cdir)
    assert (cdir / "audio16k.wav").exists()
    assert not (cdir / analyze.CLOCK_FILE).exists()

    monkeypatch.setattr(Path, "unlink", unlink)
    analyze._audio_clock(Path("a.ts"), media_info(Path("a.ts"), 25.0), 0.0, cdir)
    assert not (cdir / "audio16k.wav").exists()


def test_a_repaired_source_is_measured_by_the_probe_of_its_copy(media, tmp_path):
    """A source with a jump is read through its copy, so ``info`` is the copy's probe (8 s; the
    file itself says 4 s) and the WAV, 8 s long, is not short of it."""
    src = media["back"]
    cdir = tmp_path / "cdir"
    cdir.mkdir()
    extract_audio(src, cdir / "audio16k.wav", probe(src))
    assert tsrepair.prepare_sources([src])
    info = probe(src)  # redirected to the copy

    analyze._audio_clock(src, info, 0.0, cdir)

    assert wav_duration(cdir / "audio16k.wav") == pytest.approx(info.duration, abs=0.5)
    assert (cdir / analyze.CLOCK_FILE).exists()


def test_a_gap_free_wav_of_a_gap_source_is_kept(media, tmp_path):
    src = media["gap5"]
    cdir = tmp_path / "cdir"
    cdir.mkdir()
    extract_audio(src, cdir / "audio16k.wav", probe(src))

    analyze._audio_clock(src, probe(src), 0.0, cdir)

    assert (cdir / "audio16k.wav").exists()
    assert (cdir / analyze.CLOCK_FILE).exists()


# --- caches made before a TS's audio kept its delay (#1064) -------------------------------------

DELAYED_TS = {"container": "mpegts", "vstart": 0.0, "astart": 0.5}


def _marked_cache(cdir: Path, version: int | None = 1) -> set[str]:
    """A folder of a run that followed the clock (#1056) but read a TS's audio alone; its files."""
    _old_cache(cdir, 25.0)
    if version is not None:
        cache.save_json(cdir / analyze.CLOCK_FILE, {"version": version})
    return {p.name for p in cdir.iterdir()}


@pytest.mark.parametrize("version", [1, None])
def test_the_wav_of_a_ts_whose_audio_starts_late_is_made_again(tmp_path, caplog, version):
    cdir = tmp_path / "cdir"
    _marked_cache(cdir, version)
    caplog.set_level("INFO", logger="cutpoint.analyze")

    analyze._audio_clock(Path("a.ts"), media_info(Path("a.ts"), 25.0, **DELAYED_TS), 0.0, cdir)

    assert sorted(p.name for p in cdir.iterdir()) == ["scenes-v3.json"]
    assert "started 0.50 s early" in caplog.text


@pytest.mark.parametrize(
    "over",
    [
        {**DELAYED_TS, "astart": 0.05},  # a TS whose audio starts within CLOCK_DELAY_S
        {**DELAYED_TS, "vstart": 0.5, "astart": 0.0},  # audio first (#1725)
        {**DELAYED_TS, "container": "mpeg", "astart": 0.05},
        {**DELAYED_TS, "container": "matroska,webm"},  # MKV kept the delay all along
        {**DELAYED_TS, "container": "mov,mp4,m4a,3gp,3g2,mj2"},
    ],
)
def test_other_wavs_are_kept_and_marked(tmp_path, over):
    cdir = tmp_path / "cdir"
    before = _marked_cache(cdir)

    analyze._audio_clock(Path("a.ts"), media_info(Path("a.ts"), 25.0, **over), 0.0, cdir)

    assert {p.name for p in cdir.iterdir()} == before
    assert cache.load_json(cdir / analyze.CLOCK_FILE) == {"version": analyze.CLOCK_VERSION}


def test_a_ps_whose_audio_starts_late_is_made_again(tmp_path):
    cdir = tmp_path / "cdir"
    _marked_cache(cdir)
    info = media_info(Path("a.mpg"), 25.0, **{**DELAYED_TS, "container": "mpeg"})

    analyze._audio_clock(Path("a.mpg"), info, 0.0, cdir)

    assert not (cdir / "audio16k.wav").exists()


def test_a_wav_of_the_current_version_is_not_judged_again(tmp_path):
    cdir = tmp_path / "cdir"
    before = _marked_cache(cdir, analyze.CLOCK_VERSION)

    analyze._audio_clock(Path("a.ts"), media_info(Path("a.ts"), 25.0, **DELAYED_TS), 0.0, cdir)

    assert {p.name for p in cdir.iterdir()} == before


def _copy_made(monkeypatch, tmp_path, cdir, *, older):
    """A timeline copy next to the WAV in ``cdir``, older or newer than it (mtimes), read by
    :func:`stage.timeline_copy`; returns the names in ``cdir`` before the check."""
    before = _marked_cache(cdir)
    mkv = tmp_path / "timeline.mkv"
    mkv.write_bytes(b"")
    wav_time = (cdir / "audio16k.wav").stat().st_mtime
    copy_time = wav_time - 100 if older else wav_time + 100
    os.utime(mkv, (copy_time, copy_time))
    monkeypatch.setattr(stage, "timeline_copy", lambda path: str(mkv))
    return before


def test_a_repaired_ts_whose_wav_is_older_than_its_copy_is_kept(monkeypatch, tmp_path):
    """#1735: a joined TS read through its MKV timeline copy (``info`` is the copy's probe),
    which keeps the audio delay; a WAV older than the copy was read from the raw TS before the
    copy existed, so it is not extracted again here (the copy's read kept the delay)."""
    cdir = tmp_path / "cdir"
    before = _copy_made(monkeypatch, tmp_path, cdir, older=True)
    copy = {**DELAYED_TS, "container": "matroska,webm"}

    analyze._audio_clock(Path("a.ts"), media_info(Path("a.ts"), 25.0, **copy), 0.0, cdir)

    assert {p.name for p in cdir.iterdir()} == before
    assert cache.load_json(cdir / analyze.CLOCK_FILE) == {"version": analyze.CLOCK_VERSION}


def test_a_repaired_ts_whose_wav_is_older_than_its_copy_is_made_again(monkeypatch, tmp_path):
    """#1735 review: a WAV older than the copy may have been read from the raw TS before the
    copy existed, so it lost the audio delay; it is removed and extracted again, and no clock
    record is written until that extract."""
    cdir = tmp_path / "cdir"
    _copy_made(monkeypatch, tmp_path, cdir, older=False)
    copy = {**DELAYED_TS, "container": "matroska,webm"}

    analyze._audio_clock(Path("a.ts"), media_info(Path("a.ts"), 25.0, **copy), 0.0, cdir)

    assert not (cdir / "audio16k.wav").exists()
    assert not (cdir / analyze.CLOCK_FILE).exists()


def test_a_ts_extracted_now_keeps_the_delay_and_is_kept(media, tmp_path):
    src = media["delayed_ts"]
    cdir = tmp_path / "cdir"
    cdir.mkdir()
    extract_audio(src, cdir / "audio16k.wav", probe(src))
    analyze._write_clock(cdir)

    analyze._audio_clock(src, probe(src), 0.0, cdir)

    assert (cdir / "audio16k.wav").exists()


# --- tracks that start at different times (#1724) -----------------------------------------------

BEEP_S = 8.0  # on the second track, from the file's start


def _late_track(out: Path) -> Path:
    """A 12 s file with two audio tracks: a quiet tone from 0 s, under the onset threshold, and
    a track that starts 0.5 s later, silent but for a beep at :data:`BEEP_S`."""
    at = f"{BEEP_S - 0.5}\\,{BEEP_S - 0.3}"
    beep = f"aevalsrc='if(between(t\\,{at})\\,0.5*sin(2*PI*1000*t)\\,0)':d=11.5:s=48000"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-y",
         "-f", "lavfi", "-i", "testsrc=d=12:r=25:s=160x120",
         "-f", "lavfi", "-i", "sine=f=300:d=12:sample_rate=48000,volume=0.02",
         "-itsoffset", "0.5", "-f", "lavfi", "-i", beep,
         "-map", "0:v", "-map", "1:a", "-map", "2:a",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out)],
        check=True,
    )  # fmt: skip
    return out


@pytest.fixture(scope="module")
def late(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("late-track-media")
    return {fmt: _late_track(d / f"late.{fmt}") for fmt in ("mp4", "ts")}


@pytest.mark.parametrize("fmt", ["mp4", "ts"])
def test_a_track_that_starts_later_keeps_its_delay_in_the_wav(late, tmp_path, fmt):
    info = probe(late[fmt])
    assert info.astarts[1] - info.astarts[0] == pytest.approx(0.5, abs=0.05)
    wav, _ = _extract(late[fmt], tmp_path)

    assert _onset(_samples(wav)) == pytest.approx(BEEP_S, abs=0.03)


@pytest.mark.parametrize("start", [0.0, 0.2])
@pytest.mark.parametrize("fmt", ["mp4", "ts"])
def test_a_track_that_starts_later_keeps_its_delay_in_a_clip(late, tmp_path, fmt, start):
    src = late[fmt]
    out = tmp_path / "clip.mp4"
    encode.export_clip_checked(
        src, probe(src), start, 10.0, out, encode.OutputFormat(64, 48, 25), False
    )
    pcm = decode_pcm(out, sr=16000).astype(np.float64)

    assert _onset(pcm, start) == pytest.approx(BEEP_S, abs=0.03)


LATE_MP4 = {"audio_streams": 2, "astarts": (0.0, 0.5), "container": "mov,mp4,m4a,3gp,3g2,mj2"}


@pytest.mark.parametrize("version", [2, 1, None])
def test_the_wav_of_a_mix_with_a_later_track_is_made_again(tmp_path, caplog, version):
    cdir = tmp_path / "cdir"
    _marked_cache(cdir, version)
    caplog.set_level("INFO", logger="cutpoint.analyze")

    analyze._audio_clock(Path("a.mp4"), media_info(Path("a.mp4"), 25.0, **LATE_MP4), 0.0, cdir)

    assert sorted(p.name for p in cdir.iterdir()) == ["scenes-v3.json"]
    assert "put an audio track 0.50 s early" in caplog.text


@pytest.mark.parametrize(
    ("over", "offset", "tracks"),
    [
        (LATE_MP4, 0.0, (0,)),  # one track mixed: nothing to line up
        ({**LATE_MP4, "astarts": (0.0, 0.05)}, 0.0, None),  # within CLOCK_DELAY_S
        (LATE_MP4, 10.0, None),  # a part read from past both starts
        (DELAYED_TS, 0.0, None),  # a version 2 TS kept its delay (#1064): not judged again
    ],
)
def test_other_version_2_wavs_are_kept_and_marked(tmp_path, over, offset, tracks):
    cdir = tmp_path / "cdir"
    before = _marked_cache(cdir, 2)

    info = media_info(Path("a.ts"), 25.0, **over)
    analyze._audio_clock(Path("a.ts"), info, offset, cdir, tracks)

    assert {p.name for p in cdir.iterdir()} == before
    assert cache.load_json(cdir / analyze.CLOCK_FILE) == {"version": analyze.CLOCK_VERSION}


@pytest.mark.parametrize(
    ("layouts", "toned"),
    [
        (("stereo", "stereo"), 0),
        (("stereo", "mono"), 0),
        (("mono", "stereo"), 0),
        (("stereo", "mono"), 1),  # a mono tone after a stereo track: 3 dB quieter before
        (("mono", "stereo"), 1),  # a stereo tone after a mono track: 3 dB louder before
    ],
)
def test_each_track_of_a_mix_keeps_its_level_read_alone(tmp_path, layouts, toned):
    """The tracks of a mix are put on the clock one by one (#1724): each comes in at the level
    of its own downmix to mono read alone. Before, the downmix came after the sum, in the first
    track's layout, so with mixed layouts a later track was up to 3 dB off its level alone."""
    src = tmp_path / "tracks.mp4"
    audio = [
        f"sine=f=300:d=4:sample_rate=48000,aformat=channel_layouts={layout}"
        if i == toned
        else f"anullsrc=r=48000:cl={layout}"
        for i, layout in enumerate(layouts)
    ]
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-y",
         "-f", "lavfi", "-i", "testsrc=d=4:r=25:s=160x120",
         *[a for chain in audio for a in ("-f", "lavfi", "-i", chain)], "-t", "4",
         "-map", "0:v", "-map", "1:a", "-map", "2:a",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)],
        check=True,
    )  # fmt: skip
    one, _ = _extract(src, tmp_path / "one", tracks=(toned,))
    both, _ = _extract(src, tmp_path / "both", tracks=(0, 1))

    assert _rms(both, 0.5, 3.5) == pytest.approx(_rms(one, 0.5, 3.5), rel=0.02)


@pytest.mark.parametrize("fmt", ["mp4", "ts"])
def test_a_track_that_starts_later_keeps_its_delay_in_the_waveform(late, fmt):
    src = late[fmt]
    args = envelope.ffmpeg_args(str(src), (0, 1), video=ffmpeg_utils.ts_clock(probe(src)))
    done = subprocess.run([find_tool("ffmpeg"), *args[1:]], capture_output=True, check=True)
    pcm = np.frombuffer(done.stdout, dtype="<i2").astype(np.float64)

    assert _onset(pcm, rate=envelope.RATE) == pytest.approx(BEEP_S, abs=0.03)


@pytest.mark.parametrize("fmt", ["mp4", "ts"])
def test_a_track_that_starts_later_keeps_its_delay_in_the_preview_proxy(late, tmp_path, fmt):
    pytest.importorskip("fastapi")
    from cutpoint.ui.media import proxy_args  # noqa: PLC0415 - the ui extra

    out = tmp_path / "proxy.mp4"
    subprocess.run([find_tool("ffmpeg"), *proxy_args(late[fmt], out, (0, 1))[1:]], check=True)

    assert _onset(decode_pcm(out, sr=16000).astype(np.float64)) == pytest.approx(BEEP_S, abs=0.03)


def _codecs(fmt: str) -> list[str]:
    """Muxer arguments: an MPEG-PS gets codecs it holds, the others copy H.264 and AAC."""
    if fmt != "mpg":
        return ["-c", "copy"]
    return ["-c:v", "mpeg2video", "-g", "25", "-bf", "0", "-c:a", "mp2"]


EVENT_S = 3.0  # the flash and the beep of _left_out, on the file's clock


@pytest.fixture(scope="module")
def left_out(tmp_path_factory):
    """``left_out(fmt)``: 8 s with a flash and a beep at EVENT_S; the first audio track starts
    at 0, the video and the second track, its copy, at 0.5 s."""
    d = tmp_path_factory.mktemp("left-out-media")
    on = f"between(t,{EVENT_S},{EVENT_S}+0.19)"
    beep = f"aevalsrc='0.02*sin(1256*t)+0.5*sin(6283*t)*{on}':s=48000:d=8"
    picture = f"color=black:s=64x48:r=25:d=8,drawbox=c=white:t=fill:enable='{on}'"
    late = []
    for i, (graph, codec) in enumerate(((beep, "aac"), (picture, "libx264"), (beep, "aac"))):
        audio = codec == "aac"
        cut = f"{'a' if audio else ''}trim=start={0.5 if i else 0},"
        cut += f"{'a' if audio else ''}setpts=PTS-STARTPTS"
        part = d / f"part{i}.mkv"
        subprocess.run(
            [find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", f"{graph},{cut}",
             "-c:a" if audio else "-c:v", codec, *([] if audio else ["-g", "25", "-bf", "0"]),
             str(part)],
            check=True,
        )  # fmt: skip
        late += ["-itsoffset", "0.5" if i else "0", "-i", str(part)]

    def get(fmt: str) -> Path:
        out = d / f"src.{fmt}"
        maps = ["-map", "1:v", "-map", "0:a", "-map", "2:a", *_codecs(fmt)]
        subprocess.run([find_tool("ffmpeg"), "-v", "error", "-y", *late, *maps, out], check=True)
        return out

    return get


@pytest.mark.parametrize("lo", [None, 1.0, 2.5])
@pytest.mark.parametrize("fmt", ["mp4", "mkv", "ts", "mpg"])
def test_the_one_track_left_is_in_sync_and_on_the_clock_in_the_preview(left_out, tmp_path, fmt, lo):
    """#1959: ffmpeg 6.1 starts a TS at the earliest stream it reads; without the first track,
    which is left out, a window was 1.4 s off."""
    pytest.importorskip("fastapi")
    from cutpoint.ui.media import proxy_args  # noqa: PLC0415 - the ui extra

    out, hi = tmp_path / "proxy.mp4", None if lo is None else 6.0
    args = proxy_args(left_out(fmt), out, (1,), left_out=(0,), lo=lo, hi=hi)
    subprocess.run([find_tool("ffmpeg"), *args[1:]], check=True)

    want = EVENT_S - (lo or 0.0)
    assert _onset(decode_pcm(out, sr=16000).astype(np.float64)) == pytest.approx(want, abs=0.05)
    frames = subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-i", str(out),
         "-vf", "fps=25:start_time=0,scale=1:1,format=gray", "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    flash = int(np.argmax(np.frombuffer(frames, np.uint8) > 128)) / 25
    assert flash == pytest.approx(want, abs=0.05)


@pytest.mark.parametrize("fmt", ["mp4", "mkv", "ts", "mpg"])
def test_the_one_track_left_is_on_the_clock_in_the_waveform(left_out, fmt):
    src = left_out(fmt)
    args = envelope.ffmpeg_args(
        str(src), (1,), video=ffmpeg_utils.ts_clock(probe(src)), left_out=(0,)
    )
    done = subprocess.run([find_tool("ffmpeg"), *args[1:]], capture_output=True, check=True)
    pcm = np.frombuffer(done.stdout, dtype="<i2").astype(np.float64)

    assert _onset(pcm, rate=envelope.RATE) == pytest.approx(EVENT_S, abs=0.05)


@pytest.mark.parametrize("span", [(0, 3), (13, 16)], ids=["ended", "late"])
@pytest.mark.parametrize("fmt", ["mp4", "ts", "mpg"])
def test_a_window_without_any_sound_of_the_track_left_out_is_as_long_as_the_mix(
    tmp_path, fmt, span
):
    """#1959: the second track ends before the window from 8 to 11 s, or starts after it; its
    discarded output then gets no sound of the window."""
    pytest.importorskip("fastapi")
    from cutpoint.ui.media import proxy_args  # noqa: PLC0415 - the ui extra

    parts, src = tmp_path / "parts.mkv", tmp_path / f"src.{fmt}"
    start, end = span
    tone = "sine=440:r=48000:d="
    ffmpeg = [find_tool("ffmpeg"), "-v", "error"]
    subprocess.run(
        [*ffmpeg, "-f", "lavfi", "-i", "testsrc2=s=64x48:r=25:d=16", "-f", "lavfi", "-i",
         f"{tone}16", "-itsoffset", str(start), "-f", "lavfi", "-i", f"{tone}{end - start}",
         "-map", "0", "-map", "1", "-map", "2", "-c:v", "libx264", "-g", "25", "-bf", "0",
         "-c:a", "aac", str(parts)],
        check=True,
    )  # fmt: skip
    subprocess.run([*ffmpeg, "-i", str(parts), "-map", "0", *_codecs(fmt), str(src)], check=True)

    def window(name: str, tracks: tuple[int, ...], left_out: tuple[int, ...]) -> tuple[int, float]:
        """The pictures and the seconds of sound of the window."""
        out = tmp_path / name
        args = proxy_args(src, out, tracks, left_out=left_out, lo=8.0, hi=11.0)
        subprocess.run([find_tool("ffmpeg"), *args[1:]], check=True)
        sound = decode_pcm(out, sr=16000)
        assert np.abs(sound[4000:-4000]).max() > 1000
        pictures = subprocess.run(
            [*ffmpeg, "-i", str(out), "-vf", "scale=1:1,format=gray", "-f", "rawvideo", "-"],
            capture_output=True, check=True,
        ).stdout  # fmt: skip
        return len(pictures), len(sound) / 16000

    pictures, seconds = window("one.mp4", (0,), (1,))
    all_pictures, all_seconds = window("all.mp4", (0, 1), ())
    assert abs(pictures - all_pictures) <= 2
    assert seconds == pytest.approx(all_seconds, abs=0.05)
    assert seconds == pytest.approx(3.0, abs=0.1) and abs(pictures - 75) <= 2
