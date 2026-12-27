"""The analysis readers read the sound files (#1978, step 3): the analysis WAV, the audio
events' track WAVs, the short windows and the track comparison, on ffmpeg's ``-ss`` clock; a
source whose files cannot be used is read with ffmpeg, whole.

The recordings are made here (:mod:`_tsmedia`): each track a sine of its own pitch (440 Hz
times its number from 1), so a track is known by its pitch.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import tracemalloc
import wave
from pathlib import Path

import numpy as np
import pytest

from _tsmedia import fixed_dts, join_parts, make_recording, remux
from conftest import ffmpeg_found
from cutpoint import analyze, audio_tracks, cache, cacheprune, folders, sound, state, tsrepair
from cutpoint.ffmpeg_utils import (
    decode_tracks,
    extract_audio,
    extract_tracks,
    find_tool,
    probe,
    read_pcm_window,
)

pytestmark = [
    pytest.mark.ffmpeg,
    pytest.mark.skipif(not ffmpeg_found(), reason="ffmpeg not found"),
]
SR = sound.MIX_RATE


def _wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def _onset(x: np.ndarray, rate: int = SR) -> float:
    """Where ``x`` first reaches half its peak (s)."""
    return float(np.flatnonzero(np.abs(x) >= 0.5 * np.abs(x).max())[0] / rate)


def _pitch(x: np.ndarray, rate: int = SR) -> float:
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.argmax(spectrum) * rate / len(x))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def _stream_start(src: Path, n: int) -> float:
    """ffprobe's start time of audio track ``n`` of ``src``."""
    out = subprocess.run(
        [find_tool("ffprobe"), "-v", "error", "-select_streams", f"a:{n}",
         "-show_entries", "stream=start_time", "-of", "csv=p=0", str(src)],
        check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    return float(out.split()[0])


def _ffmpeg_mix(src: Path, dst: Path, tracks: list[int], monkeypatch) -> np.ndarray:
    """The analysis WAV ffmpeg makes of ``tracks`` (the switch off)."""
    with monkeypatch.context() as m:
        m.setenv("CUTPOINT_SOUND_FILES", "0")
        extract_audio(src, dst, probe(src), tracks=tracks)
    return _wav(dst)


def _without_track(good: Path, dst: Path, index: int, *, zeroed: bool = False) -> Path:
    """``good``'s audio with stream ``index`` empty (``zeroed``: its packets' bytes 0)."""
    if zeroed:
        return remux(good, dst, zero=index)
    return remux(good, dst, drop=index)


# --------------------------------------------------------------------------- the clock
def test_a_left_out_track_that_starts_first_does_not_move_the_mix(tmp_path):
    """#1971: a TS whose left-out copy (track 1) starts before the mixed track (track 2): the
    mix of track 2 has its sound where ffprobe puts that track on ffmpeg's clock."""
    src = make_recording(tmp_path / "a.ts", 6, [(0, None), (1.2, None)])
    info = probe(src)
    assert sound.ensure(src) is not None
    clocked = sound.usable(src, info)
    assert clocked is not None

    sound.write_mix(clocked, [1], tmp_path / "mix.wav")

    x = _wav(tmp_path / "mix.wav")
    # where ffprobe starts the track, plus where its sound starts in ffmpeg's decode of it
    # alone (the decoder's delay)
    alone = subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-i", str(src), "-map", "0:a:1", "-ar", str(SR),
         "-f", "f32le", "-"],
        check=True, capture_output=True,
    ).stdout  # fmt: skip
    delay = _onset(np.frombuffer(alone, "<f4"))
    expected = _stream_start(src, 1) - info.fstart + delay
    assert expected == pytest.approx(1.2, abs=0.1)
    assert _onset(x) == pytest.approx(expected, abs=0.025)
    assert round(_pitch(x[round((expected + 0.5) * SR) : round((expected + 1.5) * SR)]) / 440) == 2


def test_the_aac_priming_of_an_mp4_is_taken_out(tmp_path, monkeypatch):
    """#1978: the timing map counts the AAC priming packet (its start 1024 samples before 0), the
    decoder drops those samples: the files' clock is that much off ffmpeg's, which the readers
    take out; the tone starting at 1 s starts there in the mix as in ffmpeg's."""
    src = make_recording(tmp_path / "a.mp4", 4, [(0, None)], codec="aac", rate=48000, quiet=1.0)
    info = probe(src)
    assert sound.ensure(src) is not None
    clocked = sound.usable(src, info)
    assert clocked is not None
    assert clocked.shift == pytest.approx(-1024 / 48000, abs=0.002)

    sound.write_mix(clocked, [0], tmp_path / "mix.wav")

    ours = _wav(tmp_path / "mix.wav")
    theirs = _ffmpeg_mix(src, tmp_path / "ffmpeg.wav", [0], monkeypatch)
    assert _onset(ours) == pytest.approx(1.0, abs=0.005)
    assert _onset(ours) == pytest.approx(_onset(theirs), abs=0.001)
    n = min(len(ours), len(theirs))
    assert _rms(ours[:n] - theirs[:n]) < 0.05 * _rms(theirs)


@pytest.mark.parametrize(("ext", "channels"), [("mkv", 1), ("ts", 2), ("mpg", 2), ("mp4", 2)])
def test_the_mix_is_ffmpegs_for_a_mono_or_stereo_recording(tmp_path, monkeypatch, ext, channels):
    """#1978: the loudness the scores come from does not move for a plain mono or stereo
    recording: a stereo track is the mean of its channels, as ffmpeg's ``-ac 1``."""
    src = make_recording(tmp_path / f"a.{ext}", 4, [(0, None), (1, None)], channels=channels,
                         rate=48000)  # fmt: skip
    info = probe(src)
    assert sound.ensure(src) is not None
    clocked = sound.usable(src, info)
    assert clocked is not None

    sound.write_mix(clocked, [0, 1], tmp_path / "mix.wav")

    ours = _wav(tmp_path / "mix.wav")
    theirs = _ffmpeg_mix(src, tmp_path / "ffmpeg.wav", [0, 1], monkeypatch)
    assert abs(len(ours) - len(theirs)) <= 0.03 * SR
    n = min(len(ours), len(theirs))
    assert _rms(ours[:n]) == pytest.approx(_rms(theirs[:n]), rel=0.01)
    # an MKV's millisecond timestamps put a track up to a fraction of a ms elsewhere than
    # ffmpeg's resampler does: -20 dB at 880 Hz, nothing for loudness or words
    assert _rms(ours[:n] - theirs[:n]) < (0.15 if ext == "mkv" else 0.05) * _rms(theirs)


@pytest.mark.slow
def test_a_late_and_an_empty_track_mix_in_bounded_memory(tmp_path, monkeypatch):
    """#1972: a track that starts late is silence until it starts, an empty one is left out,
    and the mix of a minute of 48 kHz stereo reads each file a block at a time (the whole
    tracks would be 23 MB each)."""
    good = make_recording(tmp_path / "good.mkv", 60, [(0, None), (30, None), (0, None)],
                          channels=2, rate=48000, bframes=False)  # fmt: skip
    src = _without_track(good, tmp_path / "a.mkv", 3)
    files = sound.ensure(src)
    assert files is not None
    assert [t.flag for t in files.tracks] == [None, None, "empty"]
    clocked = sound.usable(src)
    assert clocked is not None
    assert clocked.live(range(3)) == (0, 1)
    reads = []
    real = sound._Mono._read
    monkeypatch.setattr(
        sound._Mono, "_read", lambda self, lo, m: reads.append(m) or real(self, lo, m)
    )

    tracemalloc.start()
    try:
        sound.write_mix(clocked, [0, 1, 2], tmp_path / "mix.wav")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert max(reads) <= sound.BLOCK_S * 48000
    assert peak < 16e6  # the two tracks whole: 46 MB
    x = _wav(tmp_path / "mix.wav")
    assert len(x) / SR == pytest.approx(60, abs=0.1)
    alone = x[10 * SR : 20 * SR]
    both = x[40 * SR : 50 * SR]
    assert round(_pitch(alone) / 440) == 1
    assert _rms(both) > 1.3 * _rms(alone)  # two tones, not in phase
    late = x - _wav(_mix_of(clocked, [0], tmp_path / "first.wav"))  # track 2 alone
    assert _onset(late) == pytest.approx(files.tracks[1].start + clocked.shift, abs=0.025)
    assert _onset(late) == pytest.approx(30, abs=0.1)


def _mix_of(clocked: sound.Clocked, numbers: list[int], dst: Path) -> Path:
    sound.write_mix(clocked, numbers, dst)
    return dst


# --------------------------------------------------------------------------- the readers
def test_the_other_readers_read_the_files_on_the_same_clock(tmp_path, monkeypatch):
    """#1978: the audio events' track WAVs, a window and the track comparison come from the
    files once the analysis WAV is made from them; each is what ffmpeg reads to a few ms."""
    src = make_recording(tmp_path / "a.mkv", 6, [(0, None), (2, 5)], channels=2, rate=48000)
    info = probe(src)
    assert sound.ensure(src) is not None
    clocked = sound.usable(src, info)
    assert clocked is not None
    cdir = cache.source_dir(src)
    sound.write_mix(clocked, [0, 1], cdir / "audio16k.wav")
    analyze._write_clock(cdir, clocked.files)
    calls = []
    real = sound.read_window
    monkeypatch.setattr(sound, "read_window", lambda *a: calls.append(a[2:]) or real(*a))

    dsts = {i: tmp_path / f"t{i}.wav" for i in range(2)}
    extract_tracks(src, dsts, info)
    window = np.frombuffer(read_pcm_window(src, info, 2.0, 4.0), "<i2") / 32768
    rows = decode_tracks(src, 2, sr=SR, start=1.0, duration=2.0) / 32768

    assert {(2.0, 2.0, SR), (1.0, 2.0, SR)} <= set(calls)
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    theirs = {i: tmp_path / f"f{i}.wav" for i in range(2)}
    extract_tracks(src, theirs, info)
    for i in range(2):
        a, b = _wav(dsts[i]), _wav(theirs[i])
        assert _onset(a) == pytest.approx(_onset(b), abs=0.005)
    old = np.frombuffer(read_pcm_window(src, info, 2.0, 4.0), "<i2") / 32768
    assert _rms(window) == pytest.approx(_rms(old), rel=0.02)
    old_rows = decode_tracks(src, 2, sr=SR, start=1.0, duration=2.0) / 32768
    assert rows.shape == old_rows.shape
    for i in range(2):
        assert _rms(rows[i]) == pytest.approx(_rms(old_rows[i]), rel=0.03)


def test_a_window_after_a_tracks_end_reads_nothing_of_it(tmp_path, monkeypatch):
    """#1969: a track comparison window after one track ended gives that track silence, and
    reads none of its file."""
    src = make_recording(tmp_path / "a.mkv", 30, [(0, None), (0, 5)])
    assert sound.ensure(src) is not None
    reads = []
    real = sound._Mono._read
    monkeypatch.setattr(
        sound._Mono,
        "_read",
        lambda self, lo, m: reads.append((self.track.number, m)) or real(self, lo, m),
    )

    rows = decode_tracks(src, 2, sr=SR, start=20.0, duration=5.0)

    assert rows.shape == (2, 5 * SR)
    assert np.abs(rows[0]).max() > 1000
    assert np.abs(rows[1]).max() == 0
    assert all(n == 0 for n, _ in reads)


def test_the_track_comparison_records_its_reader_and_is_made_again_once(tmp_path, monkeypatch):
    """#1978: ``audio-tracks.json`` says which reader compared the tracks; one made by ffmpeg
    is made again once the files can be read, then kept."""
    src = make_recording(tmp_path / "a.mkv", 6, [(0, None), (0, None)])
    info = probe(src)
    cfile = cache.source_dir(src) / audio_tracks.TRACKS_CACHE

    with monkeypatch.context() as m:
        m.setenv("CUTPOINT_SOUND_FILES", "0")
        analyze.source_tracks(src, info)
    assert json.loads(cfile.read_text(encoding="utf-8"))["reader"] == "ffmpeg"
    assert sound.ensure(src) is not None
    state.reset_state()
    analyze.source_tracks(src, info)
    record = json.loads(cfile.read_text(encoding="utf-8"))
    assert (record["reader"], record["sound"]) == ("sound", sound.VERSION)
    mtime = cfile.stat().st_mtime_ns
    state.reset_state()
    analyze.source_tracks(src, info)
    assert cfile.stat().st_mtime_ns == mtime


# --------------------------------------------------------------------------- the fallback
def _undecodable(tmp_path: Path) -> Path:
    good = make_recording(tmp_path / "good.mkv", 4, [(0, None), (0, None)], bframes=False)
    return _without_track(good, tmp_path / "a.mkv", 2, zeroed=True)


def _errors(src: Path) -> None:
    """The sidecar of ``src`` says a packet of its second track did not decode."""
    sidecar = cache.source_dir(src) / sound.FOLDER / sound.SIDECAR
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    data["tracks"][1]["error_count"] = 1
    cache.save_json(sidecar, data)


@pytest.mark.parametrize("case", ["no files", "off", "decode errors", "undecodable", "no space"])
def test_a_source_whose_files_cannot_be_used_is_read_with_ffmpeg_whole(
    tmp_path, monkeypatch, caplog, case
):
    """#1978: the whole source goes to ffmpeg's readers, never one track from the files and
    another from ffmpeg: its analysis WAV is ffmpeg's to the bit, and recorded as such."""
    caplog.set_level(logging.INFO)
    if case == "undecodable":
        src = _undecodable(tmp_path)
    else:
        src = make_recording(tmp_path / "a.mkv", 4, [(0, None), (1, None)])
    if case == "no space":
        monkeypatch.setattr(sound.shutil, "disk_usage", lambda _p: type("U", (), {"free": 10})())
    if case != "no files":
        sound.ensure(src)
    if case == "decode errors":
        _errors(src)
    if case == "off":
        monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    info = probe(src)
    cdir = cache.source_dir(src)
    clocked = analyze._mix_files(src, info, 0, (0, 1))
    assert clocked is None
    if case == "undecodable":  # ffmpeg's extract fails on it, as before the files
        warned = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert any("audio track 2 could not be decoded" in r.getMessage() for r in warned)
        return
    reference = _ffmpeg_mix(src, tmp_path / "ffmpeg.wav", [0, 1], monkeypatch)

    _res, used = analyze._extract(src, src, cdir / "audio16k.wav", info, 0, (0, 1), clocked)

    assert used is None
    assert np.array_equal(_wav(cdir / "audio16k.wav"), reference)
    if case == "decode errors":
        assert "did not decode; its sound is read with ffmpeg" in caplog.text


def test_an_undecodable_track_without_errors_is_left_out_with_a_warning(tmp_path, caplog):
    """#1978: a track that has packets but no frame and no error either is left out of the mix
    (a WARNING naming it) and the rest is read from the files."""
    src = _undecodable(tmp_path)
    assert sound.ensure(src) is not None
    sidecar = cache.source_dir(src) / sound.FOLDER / sound.SIDECAR
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    data["tracks"][1]["error_count"] = 0
    data["tracks"][1]["errors"] = []
    cache.save_json(sidecar, data)

    clocked = sound.usable(src)

    assert clocked is not None
    assert clocked.live(range(2)) == (0,)
    assert "audio track 2 has no sound that decodes; left out" in caplog.text


def test_a_failed_mix_falls_back_to_ffmpeg_and_says_so(tmp_path, monkeypatch, caplog):
    """#1978: an unexpected error making the WAV from the files is a WARNING; ffmpeg makes all
    of it, and the record keeps the next run from trying again with the same files."""
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    assert sound.ensure(src) is not None
    info = probe(src)
    cdir = cache.source_dir(src)

    def broken(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(sound, "write_mix", broken)
    clocked = analyze._mix_files(src, info, 0, (0,))
    _res, used = analyze._extract(src, src, cdir / "audio16k.wav", info, 0, (0,), clocked)
    analyze._write_clock(cdir, None, failed=True)

    assert used is None
    assert "could not be made from the sound files (RuntimeError: boom)" in caplog.text
    assert (cdir / "audio16k.wav").is_file()
    analyze._audio_clock(src, info, 0, cdir, (0,), clocked)
    assert (cdir / "audio16k.wav").is_file()


def test_a_recovered_part_is_read_with_ffmpeg(tmp_path):
    """#1978: a part read from an offset (recovered after damage) keeps ffmpeg's reader."""
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    assert sound.ensure(src) is not None
    info = probe(src)

    assert analyze._mix_files(src, info, 0, (0,)) is not None
    assert analyze._mix_files(src, info, 2.0, (0,)) is None


# --------------------------------------------------------------------------- old caches
def _old_wav(cdir: Path, record: dict | None) -> None:
    cdir.mkdir(parents=True, exist_ok=True)
    with wave.open(str(cdir / "audio16k.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(bytes(2 * 4 * SR))
    (cdir / "loudness.json").write_text("{}", encoding="utf-8")
    if record is not None:
        cache.save_json(cdir / analyze.CLOCK_FILE, record)


@pytest.mark.parametrize("record", [{"version": analyze.CLOCK_VERSION}, None, {"version": 3}])
def test_with_the_switch_on_a_wav_of_ffmpeg_is_made_again(tmp_path, caplog, record):
    """#1978 (the owner's "remake all once"): with the switch on and usable files, a WAV not
    made from them goes with every cache made from it."""
    caplog.set_level(logging.INFO)
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    files = sound.ensure(src)
    assert files is not None
    info = probe(src)
    cdir = cache.source_dir(src)
    _old_wav(cdir, record)

    analyze._audio_clock(src, info, 0, cdir, (0,), analyze._mix_files(src, info, 0, (0,)))

    assert not (cdir / "audio16k.wav").exists()
    assert not (cdir / "loudness.json").exists()
    assert "was not made from the sound files" in caplog.text


def test_a_wav_made_from_the_files_is_kept_with_the_switch_on_or_off(tmp_path, monkeypatch):
    """#1978: a WAV made from these files is kept; with the switch off both kinds are kept."""
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    files = sound.ensure(src)
    assert files is not None
    info = probe(src)
    cdir = cache.source_dir(src)
    made = {"sound": sound.VERSION, "mix": sound.MIX_VERSION, "read": files.read}
    _old_wav(cdir, {"version": analyze.CLOCK_VERSION, **made})

    analyze._audio_clock(src, info, 0, cdir, (0,), analyze._mix_files(src, info, 0, (0,)))
    assert (cdir / "audio16k.wav").exists()

    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    assert analyze._mix_files(src, info, 0, (0,)) is None
    analyze._audio_clock(src, info, 0, cdir, (0,), None)
    assert (cdir / "audio16k.wav").exists()
    _old_wav(cdir, {"version": analyze.CLOCK_VERSION})
    analyze._audio_clock(src, info, 0, cdir, (0,), None)
    assert (cdir / "audio16k.wav").exists()
    # made by the mix before it was ffmpeg's to the sample (no "mix"): kept too with the switch
    # off, and with it on when the files cannot be used or were pruned
    older = {"version": analyze.CLOCK_VERSION, "sound": sound.VERSION, "read": files.read}
    _old_wav(cdir, older)
    analyze._audio_clock(src, info, 0, cdir, (0,), None)
    assert (cdir / "audio16k.wav").exists()
    monkeypatch.delenv("CUTPOINT_SOUND_FILES")
    shutil.rmtree(files.folder)  # pruned: no files to make it from
    assert analyze._mix_files(src, info, 0, (0,)) is None
    analyze._audio_clock(src, info, 0, cdir, (0,), None)
    assert (cdir / "audio16k.wav").exists()


def test_a_wav_of_other_files_is_made_again(tmp_path, caplog):
    """#1978: a WAV made from files of another version, or of another read of the source, or
    by the mix before it was ffmpeg's to the sample (no ``"mix"``), is not reused."""
    caplog.set_level(logging.INFO)
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    files = sound.ensure(src)
    assert files is not None
    info = probe(src)
    cdir = cache.source_dir(src)
    clocked = analyze._mix_files(src, info, 0, (0,))
    made = {"version": analyze.CLOCK_VERSION, "sound": sound.VERSION, "mix": sound.MIX_VERSION}
    for record in (
        {**made, "sound": sound.VERSION - 1, "read": files.read},
        {**made, "read": {**files.read, "size": 1}},
        {"version": analyze.CLOCK_VERSION, "sound": sound.VERSION, "read": files.read},
    ):
        caplog.clear()
        _old_wav(cdir, record)
        analyze._audio_clock(src, info, 0, cdir, (0,), clocked)
        assert not (cdir / "audio16k.wav").exists()
        earlier = "was made from the sound files by an earlier version" in caplog.text
        assert earlier == ("mix" not in record)


def test_a_wav_of_a_stream_copys_files_before_joins_is_made_again_alone(
    tmp_path, monkeypatch, caplog
):
    """#2185: an analysis WAV made from a stream copy's files before the sound after a join
    was placed does not keep analyze from making the files again, and then goes alone: its
    transcript and the rest made from it are kept (a few ms apart)."""
    caplog.set_level(logging.INFO)
    a = make_recording(tmp_path / "a.ts", 4, [(0, None)], off=100)
    b = make_recording(tmp_path / "b.ts", 4, [(0, None)], off=0)
    src = join_parts(tmp_path / "joined.ts", a, b)
    tsrepair.prepare_sources([src])
    files = sound.ensure(src)
    assert files is not None and files.read["joins"] == sound.JOINS
    info = probe(src)
    cdir = cache.source_dir(src)
    wav = cdir / "audio16k.wav"
    monkeypatch.setattr(analyze, "cached_transcript", lambda _tr, _cdir: wav)
    old = {k: v for k, v in files.read.items() if k != "joins"}
    made = {"version": analyze.CLOCK_VERSION, "sound": sound.VERSION, "mix": sound.MIX_VERSION}
    _old_wav(cdir, {**made, "read": files.read})
    assert analyze._mix_cached(cdir, wav, None)
    _old_wav(cdir, {**made, "read": old})
    (cdir / "transcript-small.json").write_text("{}", encoding="utf-8")
    cache.save_json(cdir / analyze.READ_ERRORS_FILE, {"errors": 0})
    assert not analyze._mix_cached(cdir, wav, None)  # so analyze makes the files first

    analyze._audio_clock(src, info, 0, cdir, (0,), analyze._mix_files(src, info, 0, (0,)))

    assert not wav.exists() and not (cdir / analyze.CLOCK_FILE).exists()
    assert not (cdir / analyze.READ_ERRORS_FILE).exists()
    assert (cdir / "loudness.json").exists() and (cdir / "transcript-small.json").exists()
    assert "made from sound files placed by another version" in caplog.text


def test_a_wav_of_a_stream_copys_old_files_that_cannot_go_keeps_its_caches(tmp_path, monkeypatch):
    """#2185 (review F3): when that WAV cannot be removed (open in another program), its record
    and its read-error record stay, so the second check of the run does not take it for
    ffmpeg's and remove its transcript and loudness with it, and the run uses it as it was."""
    a = make_recording(tmp_path / "a.ts", 4, [(0, None)], off=100)
    b = make_recording(tmp_path / "b.ts", 4, [(0, None)], off=0)
    src = join_parts(tmp_path / "joined.ts", a, b)
    tsrepair.prepare_sources([src])
    files = sound.ensure(src)
    assert files is not None
    info = probe(src)
    cdir = cache.source_dir(src)
    old = {k: v for k, v in files.read.items() if k != "joins"}
    made = {"version": analyze.CLOCK_VERSION, "sound": sound.VERSION, "mix": sound.MIX_VERSION}
    _old_wav(cdir, {**made, "read": old})
    (cdir / "transcript-small.json").write_text("{}", encoding="utf-8")
    cache.save_json(cdir / analyze.READ_ERRORS_FILE, {"errors": 0})
    real = Path.unlink

    def locked(self, *args, **kwargs):
        if self.name == "audio16k.wav":
            raise PermissionError(13, "in use")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked)
    for _ in range(2):  # before the tracks are picked and after, as analyze checks it
        analyze._audio_clock(src, info, 0, cdir, (0,), analyze._mix_files(src, info, 0, (0,)))

    assert (cdir / "audio16k.wav").exists() and (cdir / analyze.CLOCK_FILE).exists()
    assert (cdir / analyze.READ_ERRORS_FILE).exists()
    assert (cdir / "loudness.json").exists() and (cdir / "transcript-small.json").exists()


# --------------------------------------------------------------------------- the write cap
def test_a_track_longer_than_the_recording_plays_gets_no_file(tmp_path, monkeypatch, caplog):
    """#1978: a track that would write more than the space asked for stops there, flagged
    ``too_long``; the source is then read with ffmpeg (a WARNING)."""
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None), (0, None)])
    real = sound._needs
    monkeypatch.setattr(
        sound, "_needs", lambda s, sec: [n // (1 + i * 3) for i, n in enumerate(real(s, sec))]
    )
    sound.ensure(src)  # writes the timing map first
    (cache.source_dir(src) / sound.FOLDER / sound.SIDECAR).unlink()

    files = sound.ensure(src)

    assert files is not None
    assert [t.flag for t in files.tracks] == [None, sound.TOO_LONG]
    assert files.tracks[1].file is None
    assert not (cache.source_dir(src) / sound.FOLDER / "track-1.wav").exists()
    assert sound.usable(src) is None
    assert "audio track 2 came out longer than the recording" in caplog.text


def test_without_a_known_length_no_cap_is_applied(tmp_path, monkeypatch):
    """#1978: the cap needs the length the recording plays (its timing map): without one (a
    container's duration may be an estimate) nothing is cut."""
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    monkeypatch.setattr(sound, "_needs", lambda s, sec: [1 for _ in s])
    monkeypatch.setattr(sound, "_room", lambda *a: True)
    assert not (cache.source_dir(src) / "timing.json").exists()

    files = sound.ensure(src)

    assert files is not None
    assert [t.flag for t in files.tracks] == [None]


def test_making_the_files_reports_progress(tmp_path, monkeypatch):
    """#1978: ``ensure`` hands the share read to its callback, so the percentage moves."""
    monkeypatch.setattr(sound, "PROGRESS_CALL_S", 0.0)
    src = make_recording(tmp_path / "a.mkv", 8, [(0, None)])
    seen: list[float] = []

    assert sound.ensure(src, seen.append) is not None

    assert seen
    assert all(0 <= f <= 1 for f in seen)
    assert seen == sorted(seen)


# --------------------------------------------------------------------------- the cache
def test_a_stream_copy_leaves_sound_files_another_run_holds(tmp_path, caplog):
    """#1978: the stale caches of a repaired TS go when its copy is made, the sound files only
    holding their lock: while another run holds it they stay (they no longer count then, being
    of the raw read)."""
    src = make_recording(tmp_path / "a.ts", 4, [(0, None)])
    assert sound.ensure(src) is not None
    cdir = cache.source_dir(src)
    (cdir / "scenes.json").write_text("{}", encoding="utf-8")
    held, release = threading.Event(), threading.Event()

    def other_run():
        with folders.swap_lock(cdir / sound.FOLDER):
            held.set()
            release.wait(10)

    thread = threading.Thread(target=other_run)
    thread.start()
    assert held.wait(10), "the other run never took the lock"
    try:
        tsrepair._drop_stale_caches(cdir)
        assert not (cdir / "scenes.json").exists()
        assert (cdir / sound.FOLDER / sound.SIDECAR).is_file()
    finally:
        release.set()
        thread.join()

    tsrepair._drop_stale_caches(cdir)
    assert not (cdir / sound.FOLDER).exists()
    assert not folders.lock_path(cdir / sound.FOLDER).exists()


def test_the_cache_cap_removes_sound_files_first(tmp_path, monkeypatch):
    """#1978 (the owner's "limit removes them first"): over the cap, the sound files of the
    least recently used folders go before any folder; each folder keeps its place."""
    root = tmp_path / "cache"
    old, new = root / "old-1234567890ab", root / "new-1234567890ab"
    for i, d in enumerate((old, new)):
        (d / sound.FOLDER).mkdir(parents=True)
        (d / sound.FOLDER / "track-0.wav").write_bytes(bytes(400_000))
        (d / sound.FOLDER / sound.SIDECAR).write_text("{}", encoding="utf-8")
        (d / "audio16k.wav").write_bytes(bytes(100_000))
        stamp = 1_700_000_000 + i * 1000
        for p in (*d.rglob("*"), d):
            os.utime(p, (stamp, stamp))
    monkeypatch.setattr(cacheprune.paths, "cache_dir", lambda: root)
    monkeypatch.setattr(cacheprune, "_source_cache_folders", lambda _root, _report: [old, new])
    before = old.stat().st_mtime

    report = cacheprune.cap(700_000)

    assert [r.path for r in report.sound] == [old / sound.FOLDER]
    assert not (old / sound.FOLDER).exists()
    assert (new / sound.FOLDER / "track-0.wav").is_file()
    assert (old / "audio16k.wav").is_file()
    assert report.removed == []
    assert old.stat().st_mtime == before


# --------------------------------------------------------------------------- review round 1
@pytest.mark.parametrize(("factor", "made"), [(0.99, False), (1.01, True)])
def test_the_files_leave_room_for_the_rest_of_the_analysis(
    tmp_path, monkeypatch, caplog, factor, made
):
    """#1978 F1: the files are made only when the drive keeps room for the analysis after them
    (the WAV, the scene proxy, a fixed part); else the source is read with ffmpeg, a WARNING."""
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    sound.ensure(src)  # its timing map: the length the space is asked for
    (cache.source_dir(src) / sound.FOLDER / sound.SIDECAR).unlink()
    asked = []
    real = sound._room
    monkeypatch.setattr(
        sound, "_room", lambda s, f, need, *a: asked.append(need) or real(s, f, need)
    )
    free = [10**12]
    monkeypatch.setattr(sound.shutil, "disk_usage", lambda _p: type("U", (), {"free": free[0]})())
    sound.ensure(src)
    (cache.source_dir(src) / sound.FOLDER / sound.SIDECAR).unlink()
    (need,) = asked
    assert need > sound.RESERVE_BYTES + 4 * sound.RESERVE_PER_S * 0.9
    free[0] = factor * need

    files = sound.ensure(src)

    assert (files is not None) is made
    assert (sound.usable(src) is not None) is made
    assert ("too little free space" in caplog.text) is not made


def test_files_gone_after_usable_fall_back_to_ffmpeg(tmp_path, monkeypatch):
    """#1978 F3: the files removed between :func:`sound.usable` and their read (a cache cap,
    another run): each reader returns ffmpeg's result instead of failing."""
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    info = probe(src)
    assert sound.ensure(src) is not None
    clocked = sound.usable(src, info)
    assert clocked is not None
    cdir = cache.source_dir(src)
    with monkeypatch.context() as m:
        m.setenv("CUTPOINT_SOUND_FILES", "0")
        theirs = read_pcm_window(src, info, 1.0, 2.0)
        rows_theirs = decode_tracks(src, 1, sr=SR, start=1.0, duration=1.0)
        extract_tracks(src, {0: tmp_path / "f.wav"}, info)
    sound.write_mix(clocked, [0], cdir / "audio16k.wav")
    analyze._write_clock(cdir, clocked.files)
    monkeypatch.setattr(sound, "usable", lambda *_a: clocked)  # as checked just before
    (cdir / sound.FOLDER / "track-0.wav").unlink()

    assert read_pcm_window(src, info, 1.0, 2.0) == theirs
    assert np.array_equal(decode_tracks(src, 1, sr=SR, start=1.0, duration=1.0), rows_theirs)
    extract_tracks(src, {0: tmp_path / "t.wav"}, info)
    assert np.array_equal(_wav(tmp_path / "t.wav"), _wav(tmp_path / "f.wav"))


def test_a_cached_wav_of_the_files_does_not_make_them_again(tmp_path, monkeypatch):
    """#1978 F4: once the WAV made from the files and its transcript are cached, a cache cap
    that pruned the files does not make every analyze decode the source again."""
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    cdir = cache.source_dir(src)
    made = {"sound": sound.VERSION, "mix": sound.MIX_VERSION, "read": {}}
    _old_wav(cdir, {"version": analyze.CLOCK_VERSION, **made})
    wav = cdir / "audio16k.wav"
    transcript: list[Path | None] = [None]
    monkeypatch.setattr(analyze, "cached_transcript", lambda _tr, _cdir: transcript[0])

    assert not analyze._mix_cached(cdir, wav, None)  # no transcript yet: made
    transcript[0] = wav
    assert analyze._mix_cached(cdir, wav, None)
    cache.save_json(cdir / analyze.CLOCK_FILE, {"version": 5, "sound_failed": sound.VERSION})
    assert analyze._mix_cached(cdir, wav, None)
    for record in ({"version": analyze.CLOCK_VERSION}, None):  # ffmpeg's: made, to remake it
        (cdir / analyze.CLOCK_FILE).unlink(missing_ok=True)
        if record:
            cache.save_json(cdir / analyze.CLOCK_FILE, record)
        assert not analyze._mix_cached(cdir, wav, None)


def test_windows_follow_the_reader_of_the_wav(tmp_path, monkeypatch):
    """#1978 F5: when the cached WAV is ffmpeg's (the files failed for it, or an old one kept),
    the windows and the track comparison are read with ffmpeg too: one reader per source."""
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    info = probe(src)
    assert sound.ensure(src) is not None
    cdir = cache.source_dir(src)
    assert sound.for_windows(src, info) is not None  # no WAV yet: analyze makes it from them
    _old_wav(cdir, {"version": analyze.CLOCK_VERSION, "sound_failed": sound.VERSION})
    calls = []
    monkeypatch.setattr(sound, "read_window", lambda *a: calls.append(a))

    assert sound.for_windows(src, info) is None
    read_pcm_window(src, info, 1.0, 2.0)
    decode_tracks(src, 1, sr=SR, start=1.0, duration=1.0)
    assert not calls
    clocked = sound.usable(src, info)
    analyze._write_clock(cdir, clocked.files)
    assert sound.for_windows(src, info) is not None


# --------------------------------------------------------------------------- review round 2
def test_the_first_run_after_the_upgrade_picks_the_tracks_from_the_files_once(
    tmp_path, home, monkeypatch
):
    """#1978 G3: an old WAV and track comparison of ffmpeg's that picked other tracks: one run
    removes the WAV before the tracks are picked, compares them from the files and makes the
    WAV from those with that pick; the next run changes nothing (speech recognition once)."""
    from conftest import StubTranscriber  # noqa: PLC0415
    from cutpoint.styles import get_style  # noqa: PLC0415

    calls = []

    class Counting(StubTranscriber):
        def transcribe(self, wav):
            calls.append(wav)
            return super().transcribe(wav)

    monkeypatch.setattr(analyze, "Transcriber", Counting)
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = make_recording(tmp_path / "a.mkv", 6, [(0, None), (2, None)])

    def run(name: str) -> None:
        analyze.analyze(
            src, get_style("funny"), tmp_path / name, vision=False, use_scenes=False,
            skip=["reactions", "keyframes", "crashes", "dialogue"],
        )  # fmt: skip
        state.reset_state()

    with monkeypatch.context() as m:
        m.setenv("CUTPOINT_SOUND_FILES", "0")
        run("old")
    cdir = cache.source_dir(src)
    # as if ffmpeg's comparison had left track 2 out
    cache.save_json(
        cdir / audio_tracks.TRACKS_CACHE,
        {"version": audio_tracks.TRACKS_CACHE_VERSION, "streams": 2, "tracks": [0],
         "reader": "ffmpeg"},
    )  # fmt: skip
    cache.save_json(cdir / analyze.MIX_FILE, {"tracks": [0]})
    calls.clear()

    run("new")

    record = json.loads((cdir / analyze.CLOCK_FILE).read_text(encoding="utf-8"))
    assert record["sound"] == sound.VERSION
    compared = json.loads((cdir / audio_tracks.TRACKS_CACHE).read_text(encoding="utf-8"))
    assert (compared["reader"], compared["tracks"]) == ("sound", [0, 1])
    assert not (cdir / analyze.MIX_FILE).exists()  # every track mixed
    assert len(calls) == 1
    mtime = (cdir / "audio16k.wav").stat().st_mtime_ns

    run("again")

    assert len(calls) == 1
    assert (cdir / "audio16k.wav").stat().st_mtime_ns == mtime


def test_a_cached_wav_of_older_sound_files_makes_them_again(tmp_path, monkeypatch):
    """#1978 G4: a WAV's record of another sound VERSION, or of the mix before it was
    ffmpeg's to the sample (no ``"mix"``), does not stop the files being made."""
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    cdir = cache.source_dir(src)
    wav = cdir / "audio16k.wav"
    monkeypatch.setattr(analyze, "cached_transcript", lambda _tr, _cdir: wav)
    for key in ("sound", "sound_failed"):
        mix = {"mix": sound.MIX_VERSION} if key == "sound" else {}
        _old_wav(cdir, {"version": analyze.CLOCK_VERSION, key: sound.VERSION - 1, **mix})
        assert not analyze._mix_cached(cdir, wav, None)
        _old_wav(cdir, {"version": analyze.CLOCK_VERSION, key: sound.VERSION, **mix})
        assert analyze._mix_cached(cdir, wav, None)
    _old_wav(cdir, {"version": analyze.CLOCK_VERSION, "sound": sound.VERSION})
    assert not analyze._mix_cached(cdir, wav, None)


# --------------------------------------------------------------------------- the remux helper
def test_the_remux_gives_every_packet_a_dts_the_muxer_takes():
    """#1978 (CI on PR #2040): whichever ffmpeg made the fixture, a packet without a dts gets
    its pts; one without either, or a dts that does not increase in its stream, is refused
    before the muxer sees it (it would guess, or fail with EINVAL)."""
    last: dict[int, int] = {}
    assert fixed_dts(0, 0, None, last) == 0
    assert fixed_dts(0, 100, None, last) == 100
    assert fixed_dts(1, 0, -10, last) == -10  # each stream on its own
    assert fixed_dts(0, 200, 200, last) == 200
    assert last == {0: 200, 1: -10}
    with pytest.raises(ValueError, match="neither a dts nor a pts"):
        fixed_dts(0, None, None, last)
    with pytest.raises(ValueError, match="does not follow"):
        fixed_dts(0, 150, None, last)
    with pytest.raises(ValueError, match="does not follow"):
        fixed_dts(1, -10, -10, last)


def test_the_remux_refuses_a_picture_with_b_frames(tmp_path):
    """#1978: :func:`remux` takes only fixtures made with ``bframes=False``."""
    good = make_recording(tmp_path / "good.mkv", 2, [(0, None)])

    with pytest.raises(ValueError, match="B-frames"):
        remux(good, tmp_path / "a.mkv")
