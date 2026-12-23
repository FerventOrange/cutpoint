"""Tests for duplicate audio tracks in clip exports (#365) and the analysis audio (#685):
detection, cache, filter graphs."""

from __future__ import annotations

import logging
import subprocess
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from conftest import media_info, needs_ffmpeg, write
from cutpoint import analyze, audio_tracks, cache, encode, errors, ffmpeg_utils, scenes
from cutpoint.ffmpeg_utils import MediaInfo, VideoEncoder, find_tool, measure_loudness
from cutpoint.styles import get_style

RNG = np.random.default_rng(365)
GAME = RNG.normal(0, 0.1, 8000)
MIC = RNG.normal(0, 0.1, 8000)
SILENT = np.zeros(8000)


def _windows(*tracks: np.ndarray, n: int = 3) -> list[np.ndarray]:
    """``n`` windows holding the same ``tracks`` (rows)."""
    return [np.stack(tracks)] * n


# -- detection --------------------------------------------------------------------------


def test_identical_tracks_become_one():
    assert audio_tracks.kept_tracks(_windows(GAME, GAME, GAME, GAME, GAME)) == (0,)


def test_a_near_copy_counts_as_a_duplicate():
    """Coding noise 40 dB down and a 0.3 dB level change (a re-encoded copy)."""
    near = GAME * 10 ** (-0.3 / 20) + RNG.normal(0, 0.001, GAME.size)
    assert audio_tracks.kept_tracks(_windows(GAME, near)) == (0,)


def test_distinct_tracks_are_all_kept():
    assert audio_tracks.kept_tracks(_windows(GAME, MIC)) == (0, 1)
    # a copy of the game track after a distinct mic: only the copy goes
    assert audio_tracks.kept_tracks(_windows(GAME, MIC, GAME)) == (0, 1)


def test_the_same_waveform_at_another_level_is_kept():
    assert audio_tracks.kept_tracks(_windows(GAME, GAME * 0.5)) == (0, 1)  # -6 dB


def test_a_silent_track_is_kept():
    assert audio_tracks.kept_tracks(_windows(GAME, SILENT)) == (0, 1)
    assert audio_tracks.same_window(SILENT, SILENT) is None


def test_one_differing_window_keeps_the_track():
    """A mic that copies the game track except where it talks is not a duplicate. Game and
    mic at the same level: only the waveform differs."""
    assert audio_tracks.same_window(GAME, MIC) is False
    same = np.stack([GAME, GAME])
    talk = np.stack([GAME, GAME + MIC])
    assert audio_tracks.kept_tracks([same, same, talk]) == (0, 1)
    # windows where both are silent are no evidence: the loud one decides
    quiet = np.stack([SILENT, SILENT])
    assert audio_tracks.kept_tracks([quiet, same, quiet]) == (0,)
    assert audio_tracks.kept_tracks([quiet, quiet]) == (0, 1)


def _ending_in_silence(seconds: float = 5.0) -> np.ndarray:
    """``(2, samples)`` of ``int16``: the same sound on both tracks for 2 s, then zeros."""
    pcm = np.zeros((2, int(seconds * audio_tracks.SR)), dtype=np.int16)
    sound = np.random.default_rng(3).normal(0, 3000, 2 * audio_tracks.SR)
    pcm[:, : len(sound)] = sound.astype(np.int16)
    return pcm


def test_a_voice_in_the_last_moment_of_a_span_keeps_its_track():
    """After silence, a voice on the later track alone in the last 0.3 s is in no later
    window, so it counts however short it is (#1761). That track has all the sound of the
    first one, which is left out (#1889)."""
    pcm = _ending_in_silence()
    assert audio_tracks.kept_tracks(audio_tracks.chunks(pcm)) == (0,)
    n = int(0.3 * audio_tracks.SR)
    pcm[1, -n:] = np.random.default_rng(4).normal(0, 3000, n).astype(np.int16)
    assert audio_tracks.kept_tracks(audio_tracks.chunks(pcm)) == (1,)


def test_the_first_samples_of_a_late_copy_do_not_keep_it():
    """A copy that starts at the end of a chunk with a few samples of its own (a resampler's
    edge) is compared over more in the next one, and left out (#1761)."""
    sr, start = audio_tracks.SR, int(audio_tracks.CHUNK_S * audio_tracks.SR) - 5
    game = np.random.default_rng(5).normal(0, 3000, start + 4 * sr).astype(np.int16)
    late = np.where(np.arange(len(game)) < start, 0, game).astype(np.int16)
    late[start : start + 5] = -game[start : start + 5]
    assert audio_tracks.kept_tracks(audio_tracks.chunks(np.stack([game, late]))) == (0,)


def _noise(seconds: float, seed: int, db: float = -20.0) -> np.ndarray:
    """``seconds`` of noise at ``db`` (RMS, dBFS), at the rate tracks are compared at."""
    n = int(seconds * audio_tracks.SR)
    return np.random.default_rng(seed).normal(0, 10 ** (db / 20), n)


def _chosen(*tracks: np.ndarray) -> tuple[int, ...]:
    """The tracks kept of these, each followed by zeros up to 1 s past the longest."""
    size = max(len(t) for t in tracks) + audio_tracks.SR
    pcm = np.stack([np.pad(t, (0, size - len(t))) for t in tracks])
    return audio_tracks.kept_tracks(audio_tracks.chunks((pcm * 32767).astype(np.int16)))


def test_the_track_with_the_sound_of_the_others_is_kept_whichever_comes_first():
    """#1889: of copies that end apart, the longest one alone."""
    game, sr = _noise(9.0, 1), audio_tracks.SR
    assert _chosen(game[: 4 * sr], game) == (1,)
    assert _chosen(game, game[: 4 * sr]) == (0,)
    assert _chosen(game[: 3 * sr], game[: 6 * sr], game) == (2,)
    assert _chosen(game[: 4 * sr], game, _noise(9.0, 2), game) == (1, 2)


@pytest.mark.parametrize("apart", [0.02, 0.06, 0.2, 0.6])
def test_copies_that_end_a_little_apart_are_one_track(apart: float):
    """The longer one, so its last moment is kept too, also when it is quiet (#1889)."""
    game = _noise(9.0, 1)
    short = game[: len(game) - int(apart * audio_tracks.SR)]
    game[len(short) :] *= 0.1
    assert _chosen(short, game) == (1,)
    assert _chosen(game, short) == (0,)


def test_copies_that_each_miss_a_few_frames_are_one_track():
    """One starts 0.02 s late, the other ends 0.06 s early: mixing both would double the rest."""
    game, sr = _noise(9.0, 1), audio_tracks.SR
    late = np.where(np.arange(len(game)) < int(0.02 * sr), 0, game)
    assert len(_chosen(game[: -int(0.06 * sr)], late)) == 1


def test_a_track_comes_back_when_the_copy_that_replaced_it_goes():
    """Voice in three amounts: 2 copies 1 and 1 copies 0, but 2 differs too much from 0, so once
    1 is left out the voice of 2 is in no other track (#1889)."""
    game, voice = _noise(9.0, 1), _noise(9.0, 2)
    assert _chosen(game, game + 0.15 * voice, game + 0.29 * voice) == (0, 2)


def test_tracks_with_sound_of_their_own_all_stay():
    game, sr = _noise(9.0, 1), audio_tracks.SR
    voice = np.zeros_like(game)
    voice[5 * sr : 6 * sr] = _noise(1.0, 2)
    late = np.where(np.arange(len(game)) < 3 * sr, 0, game)
    assert _chosen(game[: 6 * sr], late) == (0, 1)  # sound at 0-6 s and at 3-9 s
    assert _chosen(game, (game + voice)[: 7 * sr]) == (0, 1)  # a voice, then an early end
    assert _chosen(game[: 4 * sr], _noise(9.0, 2)) == (0, 1)


@pytest.mark.parametrize("second", [False, True])
def test_a_voice_14_db_under_the_game_is_never_left_out(second: bool):
    """A track of game and voice next to one of the game alone, or next to one that ends
    early: the voice is in the mix whichever comes first."""
    game, sr = _noise(9.0, 1), audio_tracks.SR
    talk = game + _noise(9.0, 2, db=-34.0)
    for other in (game, game[: 4 * sr]):
        assert int(second) in _chosen(*((other, talk) if second else (talk, other)))


def _later(x: np.ndarray, ms: float) -> np.ndarray:
    """``x`` moved ``ms`` later, in fractions of a sample (around its ends)."""
    turn = np.exp(-2j * np.pi * np.fft.rfftfreq(len(x), 1 / audio_tracks.SR) * ms / 1000)
    return np.fft.irfft(np.fft.rfft(x) * turn, len(x))


@pytest.mark.parametrize(
    ("ms", "kept"),
    [(0.25, (0,)), (0.5, (0,)), (1.0, (0,)), (-1.0, (0,)), (2.0, (0, 1)), (-2.0, (0, 1))],
)
def test_copies_up_to_1_ms_apart_are_one_track(ms: float, kept: tuple[int, ...]):
    """#1897: a container rounds the times of a track, so its copy is read a little off."""
    game = _noise(9.0, 1)
    assert _chosen(game, _later(game, ms)) == kept


@pytest.mark.parametrize("ms", [0.5, 1.0, -1.0])
def test_a_shifted_copy_with_little_sound_before_silence_is_one_track(ms: float):
    """0.15 s of sound in the last chunk, or before and after gaps of digital silence, is enough
    to align the two (#1897)."""
    game = _noise(9.15, 1)
    assert _chosen(game, _later(game, ms)) == (0,)
    gate = np.ones(len(game))
    for start, stop in ((1.15, 1.8), (3.65, 4.35), (6.15, 7.35)):
        gate[int(start * audio_tracks.SR) : int(stop * audio_tracks.SR)] = 0
    moved = np.roll(gate, int(ms * audio_tracks.SR / 1000))
    assert _chosen(game * gate, _later(game, ms) * moved) == (0,)


def test_a_deep_sound_2_ms_late_is_no_copy():
    """Moved by the 1 ms allowed, sound this deep would be close enough to the other (#1897)."""
    spectrum = np.fft.rfft(_noise(9.0, 1))
    freq = np.fft.rfftfreq(9 * audio_tracks.SR, 1 / audio_tracks.SR)
    deep = np.fft.irfft(np.where((freq > 22) & (freq < 28), spectrum, 0))
    deep *= 0.1 / np.std(deep)
    assert _chosen(deep, _later(deep, 2.0)) == (0, 1)
    assert _chosen(deep, _later(deep, 1.0)) == (0,)


@pytest.mark.parametrize(
    ("ms", "under"),
    [(0.0, 14), *((ms, under) for ms in (0.25, 0.5, 1.0) for under in (14, 16, 20))],
)
@pytest.mark.parametrize("seed", [2, 3, 4])
def test_a_quiet_voice_over_a_game_heard_a_little_late_stays(ms: float, under: int, seed: int):
    """A microphone that also picks up the game, its voice ``under`` dB under it (#1897)."""
    game = _noise(9.0, 1)
    mic = _later(game, ms) + _noise(9.0, seed, db=-20.0 - under)
    assert 1 in _chosen(game, mic) and 0 in _chosen(mic, game)


def _with_burst(x: np.ndarray, at: float, seconds: float) -> np.ndarray:
    """``x`` with another sound from ``at`` (s) on that swells and fades, 18 dB under -20 dBFS."""
    burst = _noise(seconds, 2) * np.hanning(int(seconds * audio_tracks.SR))
    burst *= 10 ** (-38 / 20) / np.sqrt(np.mean(burst**2))
    start, out = int(at * audio_tracks.SR), x.copy()
    out[start : start + len(burst)] += burst
    return out


@pytest.mark.parametrize("seconds", [0.1, 0.3])
def test_a_short_sound_over_a_game_heard_a_little_late_stays(seconds: float):
    """It is little of the energy of its chunk, but not of its own 50 ms (#1897)."""
    game = _noise(9.0, 1)
    late = _later(game, 0.5)
    assert _chosen(game, late) == (0,)
    for at in (4.3, 8.99 - seconds):  # the second one is in the last frames of the sound
        talk = _with_burst(late, at, seconds)
        assert _chosen(game, talk) == _chosen(talk, game) == (0, 1)


def test_every_short_frame_counts():
    """The last 20 ms of the sound, and 50 ms across the border of two frames (#1897)."""
    sr = audio_tracks.SR
    game = _noise(9.0, 1)
    end, between = _later(game, 0.5), _later(game, 0.5)
    end[-160:] += _noise(0.02, 2, db=-30.0)
    start = 4 * sr + 16 + 1000
    between[start : start + 400] += _noise(0.05, 2, db=-36.0)
    assert _chosen(game, end) == _chosen(game, between) == (0, 1)


@pytest.mark.parametrize("ms", [0.0, 0.5])
def test_a_short_sound_after_the_silent_first_frame_stays(ms: float):
    """The second look, without that frame, checks the short frames too (#1897), also of tracks
    that need no alignment."""
    sr, frame = audio_tracks.SR, 170
    game = _noise(9.0, 1)
    late = np.where(np.arange(len(game)) < sr, 0, _later(game, ms))
    late[sr : sr + frame] *= 0.01
    assert _chosen(game, late) == (0,)
    assert _chosen(game, _with_burst(late, 1.2, 0.1)) == (0, 1)


@pytest.mark.parametrize("ms", [0.5, 1.0])
def test_a_late_copy_with_coding_noise_and_pauses_is_one_track(ms: float):
    """Noise as measured in AAC copies of speech and music at 192 kb/s: 27 dB under the sound,
    but 17 dB in its quiet moments, which count as no more than 10 dB under the chunk (#1897)."""
    game = _noise(9.0, 1)
    pause = np.arange(len(game)) % 4000 > 2400  # 0.2 s in every 0.5 s
    game[pause] *= 10 ** (-25 / 20)
    noise = _noise(9.0, 2) * np.where(pause, 10 ** (-42 / 20), 10 ** (-27 / 20))
    late = _later(game + noise, ms)
    assert _chosen(game, late) == _chosen(late, game) == (0,)


def test_the_silent_first_frame_of_a_late_copy_does_not_keep_it():
    """The first AAC frame of a late track is almost silent (#1897), wherever a chunk cuts it; a
    sound of its own there keeps the track."""
    sr, frame = audio_tracks.SR, 170
    game = _noise(9.0, 1)
    for start in (sr // 2, sr, sr - 100):
        late = np.where(np.arange(len(game)) < start, 0, game)
        late[start : start + frame] = _noise(1.0, 2, db=-55.0)[:frame]
        assert _chosen(game, late) == (0,)
        talk = late + np.where(np.arange(len(game)) < start + frame, 0, _noise(9.0, 3, db=-36.0))
        assert 1 in _chosen(game, talk)  # a voice 16 dB under it after that frame
        for db in (-14.0, -35.0):  # the second one is 15 dB under the game
            late[start : start + frame] = _noise(1.0, 2, db=db)[:frame]
            assert _chosen(game, late) == (0, 1)


def test_windows_spread_across_the_source_and_fit_short_ones():
    starts = audio_tracks.window_starts(600.0)
    assert starts[0] > 0 and starts[-1] + audio_tracks.WINDOW_S <= 600.0
    assert audio_tracks.window_starts(2.0) == [0.0]


def test_single_and_missing_sources_mix_every_track(monkeypatch, tmp_path):
    def fail(*_a, **_k):
        raise AssertionError("no decode expected")

    monkeypatch.setattr(audio_tracks, "decode_tracks", fail)
    assert audio_tracks.export_tracks(tmp_path / "missing.mp4", 1) == (0,)
    assert audio_tracks.export_tracks(tmp_path / "missing.mp4", 3) == (0, 1, 2)
    assert audio_tracks.export_tracks(tmp_path / "missing.mp4", 0) == ()


def test_no_decodable_window_mixes_every_track_and_is_not_cached(monkeypatch, tmp_path):
    src = tmp_path / "bad.mp4"
    src.write_bytes(b"x")

    def fail(*_a, **_k):
        raise errors.FFmpegError("read error")

    monkeypatch.setattr(audio_tracks, "decode_tracks", fail)
    assert audio_tracks.export_tracks(src, 2, 30.0) == (0, 1)
    assert not (cache.source_dir(src) / audio_tracks.TRACKS_CACHE).exists()


@pytest.mark.parametrize("version", [2, 5])
def test_a_comparison_cached_by_an_older_version_is_made_again(monkeypatch, tmp_path, version):
    """A file made before tracks were compared by timestamp (2, #1761) or aligned (5, #1897) is
    not trusted."""
    src = tmp_path / "old.mp4"
    src.write_bytes(b"x")
    cfile = cache.source_dir(src) / audio_tracks.TRACKS_CACHE
    cache.save_json(cfile, {"version": version, "streams": 2, "tracks": [0]})
    pcm = (np.stack([GAME, MIC]) * 32767).astype(np.int16)
    monkeypatch.setattr(audio_tracks, "decode_tracks", lambda *_a, **_k: pcm)
    assert audio_tracks.export_tracks(src, 2, 30.0) == (0, 1)
    assert cache.load_json(cfile)["version"] == audio_tracks.TRACKS_CACHE_VERSION


def _talking_mic(monkeypatch, tmp_path, *talks: tuple[float, float]) -> list[tuple]:
    """A 120 s source: track 2 = track 1 plus a mic that talks only in ``talks`` (s), all
    between the windows the source is compared on. Returns the clip-span decodes."""
    src = tmp_path / "s.mp4"
    src.write_bytes(b"x")
    sr = audio_tracks.SR
    game = np.random.default_rng(1).normal(0, 0.1, 120 * sr)
    mic = np.random.default_rng(2).normal(0, 0.1, 120 * sr)
    talk = game.copy()
    for t0, t1 in talks:
        talk[int(t0 * sr) : int(t1 * sr)] += mic[int(t0 * sr) : int(t1 * sr)]
    tracks = (np.stack([game, talk]) * 32767).astype(np.int16)
    spans: list[tuple] = []

    def decode(_src, _n, *, sr, start, duration, timeout=None):
        if duration != audio_tracks.WINDOW_S:
            spans.append((start, duration, timeout))
        return tracks[:, int(start * sr) : int((start + duration) * sr)]

    monkeypatch.setattr(audio_tracks, "decode_tracks", decode)
    for t in audio_tracks.window_starts(120.0):  # the fixture must miss every window
        assert all(t1 <= t or t0 >= t + audio_tracks.WINDOW_S for t0, t1 in talks)
    assert audio_tracks.export_tracks(src, 2, 120.0) == (0,)
    return spans


def test_a_dropped_track_is_kept_for_a_clip_where_it_differs(monkeypatch, tmp_path):
    """F1: the mic talks at 41-43 s only; clips elsewhere still leave the copy out."""
    spans = _talking_mic(monkeypatch, tmp_path, (41.0, 43.0))
    src = tmp_path / "s.mp4"
    assert audio_tracks.export_tracks(src, 2, 120.0, (40.0, 5.0)) == (0, 1)
    assert audio_tracks.export_tracks(src, 2, 120.0, (50.0, 10.0)) == (0,)
    assert audio_tracks.export_tracks(src, 2, 120.0, (40.0, 5.0)) == (0, 1)  # memoised
    assert [s[:2] for s in spans] == [(40.0, 5.0), (50.0, 10.0)]


def test_a_short_callout_inside_a_long_clip_keeps_the_track(monkeypatch, tmp_path):
    """F4: 0.8 s of mic in a 50 s clip; compared as one window the copy still looked alike."""
    _talking_mic(monkeypatch, tmp_path, (35.0, 35.8))
    src = tmp_path / "s.mp4"
    assert audio_tracks.export_tracks(src, 2, 120.0, (10.0, 50.0)) == (0, 1)
    assert audio_tracks.export_tracks(src, 2, 120.0, (36.0, 10.0)) == (0,)


def test_a_clip_shorter_than_a_window_is_compared_too(monkeypatch, tmp_path):
    """A 0.3 s clip over the mic keeps its track; one over the copy leaves it out (#1761)."""
    _talking_mic(monkeypatch, tmp_path, (41.0, 43.0))
    src = tmp_path / "s.mp4"
    assert audio_tracks.export_tracks(src, 2, 120.0, (42.0, 0.3)) == (0, 1)
    assert audio_tracks.export_tracks(src, 2, 120.0, (50.0, 0.3)) == (0,)


def test_a_clip_is_compared_to_its_end(monkeypatch, tmp_path):
    """F5: a 90 s clip with the mic at 75-85 s; only its first minute was compared."""
    spans = _talking_mic(monkeypatch, tmp_path, (75.0, 85.0))
    assert audio_tracks.export_tracks(tmp_path / "s.mp4", 2, 120.0, (5.0, 90.0)) == (0, 1)
    assert spans == [(5.0, 90.0, 90.0)]  # the whole span; the timeout grows with it


def test_the_analysis_keeps_a_track_that_differs_between_the_windows(monkeypatch, tmp_path):
    """#685 F1: the windows hear two copies, the mic talks at 75-77 s: the analysis audio
    keeps it, checked in spans across the whole source, stopping once it is back."""
    monkeypatch.setattr(audio_tracks, "ANALYSIS_SPAN_S", 50.0)
    spans = _talking_mic(monkeypatch, tmp_path, (75.0, 77.0))
    src = tmp_path / "s.mp4"
    assert audio_tracks.analysis_tracks(src, 2, 120.0) == (0, 1)
    assert [s[:2] for s in spans] == [(0.0, 50.0), (49.0, 50.0)]  # overlapping, then done
    assert audio_tracks.export_tracks(src, 2, 120.0) == (0,)  # exports check their own span
    cached = cache.load_json(cache.source_dir(src) / audio_tracks.TRACKS_CACHE)
    assert cached["tracks"] == [0] and cached["analysis"] == [0, 1]
    audio_tracks._KEPT.clear()
    spans.clear()
    assert audio_tracks.analysis_tracks(src, 2, 120.0) == (0, 1)
    assert spans == []  # cached


def test_the_analysis_leaves_out_a_copy_everywhere(monkeypatch, tmp_path):
    monkeypatch.setattr(audio_tracks, "ANALYSIS_SPAN_S", 50.0)
    spans = _talking_mic(monkeypatch, tmp_path)
    assert audio_tracks.analysis_tracks(tmp_path / "s.mp4", 2, 120.0) == (0,)
    assert [s[:2] for s in spans] == [(0.0, 50.0), (49.0, 50.0), (98.0, 22.0)]


@pytest.mark.parametrize(
    ("length", "silent"),
    [(120.0, (49.0, 99.0)), (98.7, (98.0, 98.7))],  # the second span; the 0.7 s last span
)
def test_a_silent_span_brings_no_track_back(monkeypatch, tmp_path, length, silent):
    """#685 F4: silence on every track proves no difference; the analysis keeps the copies
    out, and so does an export of a silent clip (#1889)."""
    monkeypatch.setattr(audio_tracks, "ANALYSIS_SPAN_S", 50.0)
    sr = audio_tracks.SR
    game = (np.random.default_rng(1).normal(0, 0.1, int(length * sr)) * 32767).astype(np.int16)
    game[int(silent[0] * sr) : int(silent[1] * sr)] = 0
    tracks = np.stack([game, game, game])
    spans: list[tuple] = []

    def decode(_src, _n, *, sr, start, duration, timeout=None):
        spans.append((start, round(duration, 3)))
        return tracks[:, int(start * sr) : int((start + duration) * sr)]

    monkeypatch.setattr(audio_tracks, "window_starts", lambda _d: [10.0, 30.0])  # sound there
    monkeypatch.setattr(audio_tracks, "decode_tracks", decode)
    src = write(tmp_path / "s.mp4")
    assert audio_tracks.export_tracks(src, 3, length) == (0,)
    spans.clear()
    assert audio_tracks.analysis_tracks(src, 3, length) == (0,)
    span = (silent[0], round(silent[1] - silent[0], 3))
    assert span in spans  # checked, silent on every track
    assert audio_tracks.export_tracks(src, 3, length, span) == (0,)


def _heard_early(monkeypatch, tmp_path, *tracks: np.ndarray) -> tuple[Path, list[tuple]]:
    """A 120 s source of ``tracks`` (each then silent to the end) and the spans decoded from
    it, windows left out. The first window starts at 8.5 s."""
    sr = audio_tracks.SR
    pcm = np.stack([np.pad(t, (0, 120 * sr - len(t))) for t in tracks])
    pcm = (pcm * 32767).astype(np.int16)
    spans: list[tuple] = []

    def decode(_src, _n, *, sr, start, duration, timeout=None):
        if duration != audio_tracks.WINDOW_S:
            spans.append((start, duration))
        return pcm[:, int(start * sr) : int((start + duration) * sr)]

    monkeypatch.setattr(audio_tracks, "ANALYSIS_SPAN_S", 50.0)
    monkeypatch.setattr(audio_tracks, "decode_tracks", decode)
    return write(tmp_path / "s.mp4"), spans


def test_a_copy_silent_in_every_window_is_left_out(monkeypatch, tmp_path, caplog):
    """#1889: a first track that ends before the first window copies the second one up to there:
    both were mixed, 6 dB too loud. Checked again in the next run too (from the cache)."""
    caplog.set_level(logging.INFO, logger="cutpoint.audio_tracks")
    game = _noise(120.0, 1)
    src, spans = _heard_early(monkeypatch, tmp_path, game[: 8 * audio_tracks.SR], game)
    assert audio_tracks.export_tracks(src, 2, 120.0) == (0, 1)  # the windows cannot tell
    cfile = cache.source_dir(src) / audio_tracks.TRACKS_CACHE
    assert cache.load_json(cfile)["undecided"] == [0]
    audio_tracks._KEPT.clear()
    assert audio_tracks.window_tracks(src, 2, 120.0, (1.0, 6.0)) == (0,)  # the same sound there
    assert audio_tracks.export_tracks(src, 2, 120.0, (1.0, 6.0)) == (0,)
    assert audio_tracks.export_tracks(src, 2, 120.0, (5.0, 6.0)) == (1,)  # over the end of one
    assert "at 1.0s: tracks with the same sound here; mixing track 1" in caplog.text
    assert "sound of its own" not in caplog.text
    assert audio_tracks.analysis_tracks(src, 2, 120.0) == (1,)
    assert cache.load_json(cfile)["undecided"] == [0]  # heard: exports still check their span
    audio_tracks._KEPT.clear()
    assert audio_tracks.export_tracks(src, 2, 120.0, (1.0, 6.0)) == (0,)
    audio_tracks._KEPT.clear()
    spans.clear()
    assert audio_tracks.analysis_tracks(src, 2, 120.0) == (1,)
    assert audio_tracks.window_tracks(src, 2, 120.0, (1.0, 6.0)) == (1,)
    assert spans == []  # cached


def test_a_voice_silent_in_every_window_stays(monkeypatch, tmp_path):
    """Another sound than the game's, and a track with no sound at all, are kept (#1889); the
    check of a voice stops where it is heard."""
    game, sr = _noise(120.0, 1), audio_tracks.SR
    src, spans = _heard_early(monkeypatch, tmp_path, _noise(6.0, 2), game)
    assert audio_tracks.export_tracks(src, 2, 120.0, (1.0, 6.0)) == (0, 1)
    spans.clear()
    assert audio_tracks.analysis_tracks(src, 2, 120.0) == (0, 1)
    assert spans == [(0.0, 50.0)]
    audio_tracks._KEPT.clear()
    cache.source_dir(src).joinpath(audio_tracks.TRACKS_CACHE).unlink()
    src, _ = _heard_early(monkeypatch, tmp_path, np.zeros(sr), game)
    assert audio_tracks.analysis_tracks(src, 2, 120.0) == (0, 1)


@pytest.mark.parametrize("fails", [False, True])
def test_a_track_silent_everywhere_is_checked_once(monkeypatch, tmp_path, fails):
    """Once the whole source was read, no export checks a silent track again, in this run or the
    next (#1889); a span that failed may hold its sound, so then they do."""
    src, spans = _heard_early(monkeypatch, tmp_path, np.zeros(1), _noise(120.0, 1))
    if fails:
        _fail_at_49(monkeypatch)
    assert audio_tracks.analysis_tracks(src, 2, 120.0) == (0, 1)
    for _run in range(2):
        spans.clear()
        assert audio_tracks.export_tracks(src, 2, 120.0, (1.0, 6.0)) == (0, 1)
        assert spans == ([(1.0, 6.0)] if fails else [])
        audio_tracks._KEPT.clear()
    cached = cache.load_json(cache.source_dir(src) / audio_tracks.TRACKS_CACHE)
    assert cached.get("undecided") == ([0] if fails else None)


def test_one_silent_track_does_not_settle_another_one_heard(monkeypatch, tmp_path):
    """Tracks 1 and 2 are silent in the windows; 2 copies the game early, so it stays checked."""
    game = _noise(120.0, 1)
    early = game[: 8 * audio_tracks.SR]
    src, _ = _heard_early(monkeypatch, tmp_path, game, np.zeros(1), early)
    assert audio_tracks.analysis_tracks(src, 3, 120.0) == (0, 1)
    audio_tracks._KEPT.clear()
    assert audio_tracks.export_tracks(src, 3, 120.0, (1.0, 6.0)) == (0, 1)


def test_tracks_heard_in_the_windows_are_not_checked_again(monkeypatch, tmp_path):
    src, spans = _heard_early(monkeypatch, tmp_path, _noise(120.0, 1), _noise(120.0, 2))
    assert audio_tracks.export_tracks(src, 2, 120.0, (1.0, 6.0)) == (0, 1)
    assert audio_tracks.analysis_tracks(src, 2, 120.0) == (0, 1)
    assert spans == []
    assert "undecided" not in cache.load_json(cache.source_dir(src) / audio_tracks.TRACKS_CACHE)


def _fail_at_49(monkeypatch) -> None:
    """Make the analysis span at 49 s fail to decode."""
    decode = audio_tracks.decode_tracks

    def flaky(src, n, *, sr, start, duration, timeout=None):
        if start == 49.0:
            raise errors.FFmpegError("timed out")
        return decode(src, n, sr=sr, start=start, duration=duration, timeout=timeout)

    monkeypatch.setattr(audio_tracks, "decode_tracks", flaky)


def test_a_track_is_not_dropped_while_a_span_is_unread(monkeypatch, tmp_path):
    """Silent in the windows and a copy where it was read: it may have sound of its own in the
    span that failed, so it stays for this run (#1889)."""
    game = _noise(120.0, 1)
    src, _ = _heard_early(monkeypatch, tmp_path, game[: 8 * audio_tracks.SR], game)
    decode = audio_tracks.decode_tracks
    _fail_at_49(monkeypatch)
    assert audio_tracks.analysis_tracks(src, 2, 120.0) == (0, 1)
    audio_tracks._KEPT.clear()
    monkeypatch.setattr(audio_tracks, "decode_tracks", decode)
    assert audio_tracks.analysis_tracks(src, 2, 120.0) == (1,)


@pytest.mark.parametrize(
    ("longer", "talk"),
    [(False, 55), (True, 55), (True, 68)],  # between two windows; over the one at 68.5 s
)
def test_a_mic_stays_while_a_span_is_unread_next_to_a_copy(monkeypatch, tmp_path, longer, talk):
    """As above with a copy of the game already left out, and with that copy going on ``longer``
    than the game, so that it takes its place (#1889), also when a window heard the mic."""
    sr = audio_tracks.SR
    game = _noise(120.0, 1)
    first = game[: 115 * sr] if longer else game
    mic = np.zeros(120 * sr)
    mic[: 8 * sr] = game[: 8 * sr]
    mic[talk * sr : (talk + 4) * sr] = _noise(4.0, 2)  # in the span that fails
    src, _ = _heard_early(monkeypatch, tmp_path, first, game, mic)
    decode = audio_tracks.decode_tracks
    _fail_at_49(monkeypatch)
    assert audio_tracks.export_tracks(src, 3, 120.0) == (0, 2)
    mixed = (1, 2) if longer else (0, 2)
    assert audio_tracks.analysis_tracks(src, 3, 120.0) == mixed
    audio_tracks._KEPT.clear()
    monkeypatch.setattr(audio_tracks, "decode_tracks", decode)
    assert audio_tracks.analysis_tracks(src, 3, 120.0) == mixed


def _windows_read(monkeypatch, *fail: float) -> list[float]:
    """The starts of the windows read from now on; decodes that start at ``fail`` (s) fail."""
    decode, read = audio_tracks.decode_tracks, []

    def noted(src, n, *, sr, start, duration, timeout=None):
        if duration == audio_tracks.WINDOW_S:
            read.append(start)
        if start in fail:
            raise errors.FFmpegError("timed out")
        return decode(src, n, sr=sr, start=start, duration=duration, timeout=timeout)

    monkeypatch.setattr(audio_tracks, "decode_tracks", noted)
    return read


def test_no_window_is_read_again_once_every_track_differs(monkeypatch, tmp_path):
    """The first span fails, the second one has the talk that tells the tracks apart (#1897)."""
    monkeypatch.setattr(audio_tracks, "ANALYSIS_SPAN_S", 50.0)
    _talking_mic(monkeypatch, tmp_path, (62.0, 64.0))
    read = _windows_read(monkeypatch, 0.0)
    assert audio_tracks.analysis_tracks(tmp_path / "s.mp4", 2, 120.0) == (0, 1)
    assert read == []


def test_windows_are_read_again_only_as_far_as_needed(monkeypatch, tmp_path):
    """After a span that failed: not the window that failed before, and none after the one at
    68.5 s, where the mic settles the last pair (#1897)."""
    sr = audio_tracks.SR
    game = _noise(120.0, 1)
    talk, mic = game.copy(), np.zeros(120 * sr)
    talk[41 * sr : 43 * sr] += _noise(2.0, 2)
    mic[68 * sr : 72 * sr] = _noise(4.0, 3)
    src, _ = _heard_early(monkeypatch, tmp_path, game, talk, mic)
    read = _windows_read(monkeypatch, 28.5, 49.0)
    assert audio_tracks.export_tracks(src, 3, 120.0) == (0, 2)
    assert read == audio_tracks.window_starts(120.0)
    read.clear()
    assert audio_tracks.analysis_tracks(src, 3, 120.0) == (0, 1, 2)
    assert read == [8.5, 48.5, 68.5]


def test_a_track_brought_back_is_named_so_in_the_log(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="cutpoint.audio_tracks")
    _talking_mic(monkeypatch, tmp_path, (41.0, 43.0))
    assert audio_tracks.export_tracks(tmp_path / "s.mp4", 2, 120.0, (40.0, 5.0)) == (0, 1)
    assert "a track left out has sound of its own here; mixing tracks 1, 2" in caplog.text


def test_a_failed_span_is_not_cached(monkeypatch, tmp_path):
    """#685 F5: a span that fails to decode leaves the result for this run only; the next
    run checks the source again."""
    monkeypatch.setattr(audio_tracks, "ANALYSIS_SPAN_S", 50.0)
    spans = _talking_mic(monkeypatch, tmp_path)
    decode = audio_tracks.decode_tracks

    def flaky(src, n, *, sr, start, duration, timeout=None):
        if start == 49.0:
            raise errors.FFmpegError("timed out")
        return decode(src, n, sr=sr, start=start, duration=duration, timeout=timeout)

    monkeypatch.setattr(audio_tracks, "decode_tracks", flaky)
    src = tmp_path / "s.mp4"
    assert audio_tracks.analysis_tracks(src, 2, 120.0) == (0,)
    assert audio_tracks.analysis_tracks(src, 2, 120.0) == (0,)  # memoised for this run
    assert [s[:2] for s in spans] == [(0.0, 50.0), (98.0, 22.0)]
    assert "analysis" not in cache.load_json(cache.source_dir(src) / audio_tracks.TRACKS_CACHE)
    audio_tracks._KEPT.clear()
    monkeypatch.setattr(audio_tracks, "decode_tracks", decode)
    spans.clear()
    assert audio_tracks.analysis_tracks(src, 2, 120.0) == (0,)
    assert [s[:2] for s in spans] == [(0.0, 50.0), (49.0, 50.0), (98.0, 22.0)]  # again
    cached = cache.load_json(cache.source_dir(src) / audio_tracks.TRACKS_CACHE)
    assert cached["analysis"] == [0]


def test_the_analysis_says_when_nothing_was_compared(monkeypatch, tmp_path):
    def fail(*_a, **_k):
        raise errors.FFmpegError("read error")

    monkeypatch.setattr(audio_tracks, "decode_tracks", fail)
    src = write(tmp_path / "bad.mp4")
    assert audio_tracks.analysis_tracks(src, 2, 30.0) is None
    assert audio_tracks.analysis_tracks(tmp_path / "missing.mp4", 2, 30.0) is None
    assert audio_tracks.analysis_tracks(src, 1, 30.0) == (0,)
    assert audio_tracks.export_tracks(src, 2, 30.0) == (0, 1)  # exports mix every track


def test_chunks_overlap_and_cover_the_span():
    sr = audio_tracks.SR
    pcm = np.zeros((2, int(2.7 * sr)), dtype=np.int16)
    got = [c.shape[1] / sr for c in audio_tracks.chunks(pcm)]
    assert got == [1.0, 1.0, 1.0, 1.0, 0.7]  # starts 0, 0.5, 1, 1.5, 2; the 0.2 s tail left out
    assert [c.shape[1] for c in audio_tracks.chunks(pcm[:, : sr // 4])] == []


def test_a_failed_comparison_is_memoised(monkeypatch, tmp_path):
    """F2: the fallback to every track is not recomputed (export and peak plan agree)."""
    src = tmp_path / "s.mp4"
    src.write_bytes(b"x")
    calls: list[float] = []

    def fail(_src, _n, *, sr, start, duration, timeout=None):
        calls.append(start)
        raise errors.FFmpegError("read error")

    monkeypatch.setattr(audio_tracks, "decode_tracks", fail)
    assert audio_tracks.export_tracks(src, 2, 30.0) == (0, 1)
    n = len(calls)
    assert audio_tracks.export_tracks(src, 2, 30.0, (1.0, 2.0)) == (0, 1)
    assert len(calls) == n


# -- filter graphs ----------------------------------------------------------------------


def _audio_graph(monkeypatch, streams: int, kept: tuple[int, ...] | None = None) -> str:
    calls: list[list[str]] = []
    monkeypatch.setattr(encode, "run", lambda args, **_: calls.append(args) or "")
    if kept is not None:
        monkeypatch.setattr(encode, "export_tracks", lambda *_a: kept)
    info = media_info(Path("v.mp4"), 12.0, audio_streams=streams)
    fmt = encode.OutputFormat(64, 48, 25)
    encode._encode(VideoEncoder("cpu"), info.path, info, 1.0, 2.0, Path("o.mp4"), fmt,
                   False, None, 0.0)  # fmt: skip
    graph = calls[0][calls[0].index("-filter_complex") + 1]
    return graph.split(";", 1)[1]


def test_clip_export_audio_graph_per_track_selection(monkeypatch):
    a_fmt = encode.A_FMT
    # single track: the graph as before #365, and no track comparison
    assert _audio_graph(monkeypatch, 1) == f"[0:a:0]{a_fmt}[a]"
    # nothing to compare (no such file): every track, as before #365, each on the clock (#1724)
    assert _audio_graph(monkeypatch, 2) == f"{ffmpeg_utils.clocked_mix((0, 1))},{a_fmt}[a]"
    # duplicates left out: the kept track alone, as a single-track source
    assert _audio_graph(monkeypatch, 5, (0,)) == f"[0:a:0]{a_fmt}[a]"
    # distinct tracks are still summed at full level
    assert _audio_graph(monkeypatch, 3, (0, 2)) == (
        f"{ffmpeg_utils.clocked_mix((0, 2))},{a_fmt}[a]"
    )


def test_clip_momentary_measures_the_tracks_the_export_mixes(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(ffmpeg_utils, "run", lambda args, **_: calls.append(args) or "")
    seen: list[tuple] = []

    def tracks(_src, _n, duration=None, span=None):
        seen.append(span)
        return (0,)

    monkeypatch.setattr(audio_tracks, "export_tracks", tracks)
    monkeypatch.setattr(ffmpeg_utils, "probe", lambda p: media_info(p, audio_streams=4))
    ffmpeg_utils.clip_momentary(Path("v.mp4"), 4, 1.0, 2.0)
    assert seen == [(1.0, 2.0)]  # the clip's span, as the export checks it
    assert calls[0][calls[0].index("-filter_complex") + 1] == "[0:a:0]ebur128=peak=none"


# -- real ffmpeg ------------------------------------------------------------------------


def _extract_args(monkeypatch, streams: int, kept: tuple[int, ...] | None = None) -> list[str]:
    """The ffmpeg arguments of the analysis audio extract between ``-vn`` and ``-ac``."""
    calls: list[list[str]] = []
    monkeypatch.setattr(
        ffmpeg_utils,
        "run_progress",
        lambda args, *_a, **_k: calls.append(args) or write(Path(args[-1])),
    )
    if kept is not None:
        monkeypatch.setattr(audio_tracks, "analysis_tracks", lambda *_a, **_k: kept)
    info = media_info(Path("v.mp4"), 12.0, audio_streams=streams)
    ffmpeg_utils.extract_audio(info.path, Path("cache/audio16k.wav"), info)
    args = calls[0]
    return args[args.index("-vn") + 1 : args.index("-ac")]


def test_analysis_audio_mixes_the_tracks_exports_mix(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    clock = ffmpeg_utils.AUDIO_CLOCK  # on the container's clock (#1056)
    clock16 = f"{clock}:rematrix_maxval=1"  # each track at its level read alone (#1724)
    # single track: the command line as before #685
    assert _extract_args(monkeypatch, 1) == ["-map", "0:a:0", "-af", clock]
    # every track differs: summed as before #685, each put on the clock first (#1724)
    assert _extract_args(monkeypatch, 3, (0, 1, 2)) == [
        "-filter_complex", f"{ffmpeg_utils.clocked_mix((0, 1, 2), clock=clock16)}[a]",
        "-map", "[a]",
    ]  # fmt: skip
    # copies left out: the kept track alone, or the kept ones summed at full level
    assert _extract_args(monkeypatch, 5, (0,)) == ["-map", "0:a:0", "-af", clock]
    assert _extract_args(monkeypatch, 3, (0, 2)) == [
        "-filter_complex",
        f"[0:a:0]{clock16},apad=pad_len=1[ck0_0];[0:a:2]{clock16}[ck0_2];"
        "[ck0_0][ck0_2]amix=inputs=2:normalize=0:duration=longest,"
        "asetnsamples=n=1024:p=0,asetpts=N/SR/TB,aselect='gt(n+samples_n,1)'[a]",
        "-map", "[a]",
    ]  # fmt: skip


def test_audio_window_fallback_mixes_the_analysis_tracks(monkeypatch, tmp_path):
    """#685 F7: the cached analysis tracks when there are any, else the window's own export
    check; never a decode of the whole source."""
    seen: list[dict] = []
    monkeypatch.setattr(
        ffmpeg_utils, "decode_pcm", lambda *_a, **k: seen.append(k) or np.zeros(0, np.int16)
    )
    spans = _talking_mic(monkeypatch, tmp_path, (75.0, 77.0))
    src = tmp_path / "s.mp4"
    info = media_info(src, 120.0, audio_streams=2)
    ffmpeg_utils.read_pcm_window(src, info, 10.0, 20.0)  # no analysis yet: this window only
    ffmpeg_utils.read_pcm_window(src, info, 74.0, 78.0)
    assert [s[:2] for s in spans] == [(10.0, 10.0), (74.0, 4.0)]
    assert [k["tracks"] for k in seen] == [(0,), (0, 1)]
    assert audio_tracks.analysis_tracks(src, 2, 120.0) == (0, 1)
    audio_tracks._KEPT.clear()  # the next run: the analysis tracks come from the disk cache
    spans.clear()
    ffmpeg_utils.read_pcm_window(src, info, 10.0, 20.0)
    assert spans == [] and seen[-1]["tracks"] == (0, 1)
    assert ffmpeg_utils.decode_pcm_args("v.mp4", sr=16000, tracks=(1,))[-11:-7] == [
        "-map", "0:a:1", "-af", ffmpeg_utils.AUDIO_CLOCK,
    ]  # fmt: skip


def _cdir(tmp_path: Path) -> Path:
    """A cache folder with every analysis cache, audio and visual."""
    cdir = tmp_path / "cache"
    for name in (
        "audio16k.wav",
        "loudness.json",
        "transcript-small.json",
        "transcript-small-en.json",
        "events-audio-ab12.json",
        "voice-ab12.npz",
        scenes.SCENES_FILE,
        "events-ocr-ab12.json",
        "visual-ab12.npz",
        "audio-tracks.json",
    ):
        write(cdir / name)  # fmt: skip
    return cdir


AUDIO_DERIVED = {"audio16k.wav", "loudness.json", "transcript-small.json",
                 "transcript-small-en.json", "events-audio-ab12.json", "voice-ab12.npz"}  # fmt: skip


def test_a_wav_with_every_track_keeps_its_caches(tmp_path):
    cdir = _cdir(tmp_path)
    before = {f.name: f.stat().st_mtime_ns for f in cdir.iterdir()}
    analyze._audio_mix(Path("a.mp4"), cdir, (0,), 1)  # one track
    analyze._audio_mix(Path("a.mp4"), cdir, (0, 1, 2), 3)  # all distinct
    assert {f.name: f.stat().st_mtime_ns for f in cdir.iterdir()} == before


def test_a_wav_made_with_copies_is_analysed_again_once(tmp_path):
    cdir = _cdir(tmp_path)
    analyze._audio_mix(Path("a.mp4"), cdir, (0,), 5)
    names = {f.name for f in cdir.iterdir()}
    assert not names & AUDIO_DERIVED  # the hot WAV and everything made from it
    assert {
        scenes.SCENES_FILE,
        "events-ocr-ab12.json",
        "visual-ab12.npz",
        "audio-tracks.json",
    } < names
    assert cache.load_json(cdir / analyze.MIX_FILE) == {"tracks": [0]}
    for name in AUDIO_DERIVED:  # the new WAV and its caches
        write(cdir / name)
    analyze._audio_mix(Path("a.mp4"), cdir, (0,), 5)
    assert {f.name for f in cdir.iterdir()} > AUDIO_DERIVED
    # other kept tracks than the WAV was made with (a new comparison): made again
    analyze._audio_mix(Path("a.mp4"), cdir, (0, 3), 5)
    assert not {f.name for f in cdir.iterdir()} & AUDIO_DERIVED
    assert cache.load_json(cdir / analyze.MIX_FILE) == {"tracks": [0, 3]}
    for name in AUDIO_DERIVED:
        write(cdir / name)
    analyze._audio_mix(Path("a.mp4"), cdir, (0, 1, 2, 3, 4), 5)  # every track again
    assert not {f.name for f in cdir.iterdir()} & (AUDIO_DERIVED | {analyze.MIX_FILE})


def test_a_wav_of_the_track_kept_before_is_made_again(monkeypatch, tmp_path):
    """#1889: version 3 kept the first track, which ends early, and the analysis WAV mixes it.
    The longer copy is chosen now, so that WAV and its caches go, once."""
    src = write(tmp_path / "a.mp4")
    cdir = _cdir(tmp_path)
    cache.save_json(cdir / analyze.MIX_FILE, {"tracks": [0]})
    old = {"version": 3, "streams": 2, "tracks": [0], "analysis": [0]}
    cache.save_json(cache.source_dir(src) / audio_tracks.TRACKS_CACHE, old)
    sr = audio_tracks.SR
    pcm = (np.stack([_noise(30.0, 1)] * 2) * 32767).astype(np.int16)
    pcm[0, 15 * sr :] = 0
    monkeypatch.setattr(
        audio_tracks,
        "decode_tracks",
        lambda *_a, start, duration, **_k: pcm[:, int(start * sr) : int((start + duration) * sr)],
    )
    info = media_info(src, 30.0, audio_streams=2)
    assert analyze._analysis_tracks(src, src, info, cdir) == (1,)
    assert not {f.name for f in cdir.iterdir()} & AUDIO_DERIVED
    assert cache.load_json(cdir / analyze.MIX_FILE) == {"tracks": [1]}
    for name in AUDIO_DERIVED:
        write(cdir / name)
    assert analyze._analysis_tracks(src, src, info, cdir) == (1,)
    assert {f.name for f in cdir.iterdir()} > AUDIO_DERIVED


def test_an_uncompared_source_keeps_its_cached_audio(monkeypatch, tmp_path):
    """#685 F2: when the tracks cannot be compared, the WAV's recorded tracks are used and
    nothing is removed (no re-extract too hot, then again on the next good run)."""
    cdir = _cdir(tmp_path)
    cache.save_json(cdir / analyze.MIX_FILE, {"tracks": [0]})
    before = {f.name: f.stat().st_mtime_ns for f in cdir.iterdir()}
    monkeypatch.setattr(analyze, "source_tracks", lambda *_a: None)
    info = media_info(Path("a.mp4"), 10.0, audio_streams=5)
    assert analyze._analysis_tracks(Path("a.mp4"), Path("a.mp4"), info, cdir) == (0,)
    assert {f.name: f.stat().st_mtime_ns for f in cdir.iterdir()} == before
    for bad in ({"tracks": [0, 7]}, {"tracks": []}, ["x"]):  # no valid record: every track
        cache.save_json(cdir / analyze.MIX_FILE, bad)
        assert analyze._analysis_tracks(Path("a.mp4"), Path("a.mp4"), info, cdir) == (
            0, 1, 2, 3, 4,
        )  # fmt: skip
    assert {f.name for f in cdir.iterdir()} > AUDIO_DERIVED


def test_a_cache_that_cannot_be_removed_is_retried(monkeypatch, tmp_path, caplog):
    """#685 F3: a WAV open in another program (Windows) stays; the record is not written, so
    the next run removes it."""
    cdir = _cdir(tmp_path)
    unlink = Path.unlink

    def locked(self, missing_ok=False):
        if self.name == "audio16k.wav":
            raise PermissionError("in use")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", locked)
    caplog.set_level(logging.INFO, logger="cutpoint.analyze")
    analyze._audio_mix(Path("a.mp4"), cdir, (0,), 5)
    names = {f.name for f in cdir.iterdir()}
    assert names & AUDIO_DERIVED == {"audio16k.wav"}
    assert analyze.MIX_FILE not in names
    assert "could not remove audio16k.wav" in caplog.text
    assert "extracting it again" not in caplog.text  # the old WAV is kept
    caplog.clear()
    monkeypatch.setattr(Path, "unlink", unlink)
    analyze._audio_mix(Path("a.mp4"), cdir, (0,), 5)
    assert "extracting it again" in caplog.text
    assert not {f.name for f in cdir.iterdir()} & AUDIO_DERIVED
    assert cache.load_json(cdir / analyze.MIX_FILE) == {"tracks": [0]}


class _Stop(Exception):
    pass


def test_a_derived_cache_that_cannot_be_removed_keeps_the_wav(monkeypatch, tmp_path, caplog):
    """#685 F6: a voice cache open in another program stays, and so does the WAV it was made
    from (removed last), so the new WAV is never paired with a stale cache."""
    cdir = _cdir(tmp_path)
    unlink = Path.unlink

    def locked(self, missing_ok=False):
        if self.name == "voice-ab12.npz":
            raise PermissionError("in use")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", locked)
    caplog.set_level(logging.INFO, logger="cutpoint.analyze")
    analyze._audio_mix(Path("a.mp4"), cdir, (0,), 5)
    names = {f.name for f in cdir.iterdir()}
    assert names & AUDIO_DERIVED == {"audio16k.wav", "voice-ab12.npz"}
    assert analyze.MIX_FILE not in names
    assert "could not remove voice-ab12.npz" in caplog.text
    assert "extracting it again" not in caplog.text  # the old WAV is kept
    caplog.clear()
    monkeypatch.setattr(Path, "unlink", unlink)
    analyze._audio_mix(Path("a.mp4"), cdir, (0,), 5)
    assert "extracting it again" in caplog.text
    assert not {f.name for f in cdir.iterdir()} & AUDIO_DERIVED
    assert cache.load_json(cdir / analyze.MIX_FILE) == {"tracks": [0]}


@pytest.mark.parametrize(("streams", "kept"), [(1, (0,)), (3, (0, 1, 2)), (3, (0,))])
def test_analyze_source_extracts_the_kept_tracks(tmp_path, monkeypatch, streams, kept):
    src = write(tmp_path / "a.mp4")
    info = MediaInfo(src, 100.0, 100.0, 640, 360, Fraction(30), "yuv420p", "h264", streams,
                     "aac", 16000, 1)  # fmt: skip
    cdir = tmp_path / "cache"
    for name in (
        "audio16k.wav",
        analyze.CLOCK_FILE,
        "loudness.json",
        "transcript-m.json",
    ):  # earlier
        write(cdir / name, "[[0.0], [0.0]]" if name == "loudness.json" else "[]")
    monkeypatch.setattr(analyze, "probe", lambda path: info)
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")  # ffmpeg's extract, faked here (#1978)
    monkeypatch.setattr(analyze.cache, "source_dir", lambda s, off=0.0: cdir)
    monkeypatch.setattr(analyze, "source_tracks", lambda s, i: kept)
    extracts: list[tuple] = []
    monkeypatch.setattr(
        analyze, "extract_audio", lambda *a, **k: extracts.append(k["tracks"]) or write(a[1])
    )
    monkeypatch.setattr(analyze, "check_read", lambda *a: None)
    monkeypatch.setattr(analyze, "_loudness", lambda wav, cdir: (np.zeros(1), np.zeros(1)))

    class Tr:
        model_name = "m"
        language = None

        def transcribe(self, wav):
            raise _Stop  # transcribed again: the rest of the analysis is not needed here

    stale = len(kept) < streams
    try:
        analyze.analyze_source(src, get_style("funny"), Tr(), False, None, {})
    except _Stop:
        assert stale
    else:
        assert not stale  # the cached transcript is used
    assert extracts == ([kept] if stale else [])
    assert (cdir / analyze.MIX_FILE).exists() == stale
    assert (cdir / "audio16k.wav").exists()  # the same name either way
    assert (cdir / analyze.CLOCK_FILE).exists()  # marked as following the clock


def _source(path: Path, *tracks: str) -> Path:
    """4 s 64x48 video with one AAC track per lavfi audio source in ``tracks``."""
    ins = ["-f", "lavfi", "-i", "testsrc=size=64x48:rate=25:duration=4"]
    maps = ["-map", "0:v"]
    for i, t in enumerate(tracks, 1):
        ins += ["-f", "lavfi", "-i", t]
        maps += ["-map", f"{i}:a"]
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-y", *ins, *maps, "-t", "4", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
        check=True,
    )  # fmt: skip
    return path


GAME_SRC = "anoisesrc=color=pink:amplitude=0.4:seed=1:duration=4:sample_rate=48000"
MIC_SRC = "anoisesrc=color=pink:amplitude=0.4:seed=2:duration=4:sample_rate=48000"


@pytest.mark.slow
@needs_ffmpeg
def test_real_tracks_are_compared_and_cached(monkeypatch, tmp_path):
    dup = _source(tmp_path / "dup.mp4", GAME_SRC, GAME_SRC, GAME_SRC)
    mixed = _source(tmp_path / "mixed.mp4", GAME_SRC, MIC_SRC, GAME_SRC)
    assert audio_tracks.export_tracks(dup, 3) == (0,)
    assert audio_tracks.export_tracks(mixed, 3) == (0, 1)
    cached = cache.load_json(cache.source_dir(dup) / audio_tracks.TRACKS_CACHE)
    assert cached == {"version": audio_tracks.TRACKS_CACHE_VERSION, "streams": 3, "tracks": [0],
                      "reader": "ffmpeg"}  # fmt: skip

    def fail(*_a, **_k):
        raise AssertionError("cached: no decode expected")

    audio_tracks._KEPT.clear()
    monkeypatch.setattr(audio_tracks, "decode_tracks", fail)
    assert audio_tracks.export_tracks(dup, 3) == (0,)


@pytest.mark.slow
@needs_ffmpeg
def test_real_mic_between_the_windows_is_kept_for_its_clip(tmp_path):
    """F1: a 30 s source compared on 1-4, 6-9, ... s; the mic on track 2 talks at 4.2-5.8 s.

    Lossless PCM: two AAC encoders whose input differed for a while drift apart for the rest
    of the file, so with AAC the tracks would not count as copies anywhere."""
    talk = "volume=enable='between(t,4.2,5.8)':volume=1,volume=enable='not(between(t,4.2,5.8))':volume=0"
    src = tmp_path / "talk.mov"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
         "testsrc=size=64x48:rate=25:duration=30", "-f", "lavfi", "-i",
         GAME_SRC.replace("duration=4", "duration=30"), "-f", "lavfi", "-i",
         MIC_SRC.replace("duration=4", "duration=30"), "-filter_complex",
         f"[1:a]asplit=2[g1][g2];[2:a]{talk}[m];[g2][m]amix=inputs=2:normalize=0[gm]",
         "-map", "0:v", "-map", "[g1]", "-map", "[gm]", "-t", "30", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", str(src)],
        check=True,
    )  # fmt: skip
    assert audio_tracks.export_tracks(src, 2) == (0,)
    assert audio_tracks.export_tracks(src, 2, span=(3.5, 3.0)) == (0, 1)
    assert audio_tracks.export_tracks(src, 2, span=(10.0, 3.0)) == (0,)


@pytest.mark.slow
@needs_ffmpeg
def test_duplicate_tracks_export_at_single_track_loudness(tmp_path):
    """Acceptance of #365: 3 identical tracks summed came out 9.5 dB louder, clipped."""
    single = _source(tmp_path / "single.mp4", GAME_SRC)
    dup = _source(tmp_path / "dup.mp4", GAME_SRC, GAME_SRC, GAME_SRC)
    game_mic = _source(tmp_path / "gm.mp4", GAME_SRC, MIC_SRC)
    fmt = encode.OutputFormat(64, 48, 25)
    levels = {}
    for src in (single, dup, game_mic):
        out = tmp_path / f"out-{src.name}"
        encode.export_clip_checked(src, ffmpeg_utils.probe(src), 0.5, 3.5, out, fmt, False)
        levels[src.name] = measure_loudness(out)
    (i1, tp1), (i3, tp3) = levels["single.mp4"], levels["dup.mp4"]
    assert abs(i3 - i1) <= 1.0
    assert tp3 <= tp1 + 0.5 and tp3 < 0.0
    # game + mic: two distinct tracks of equal level, still summed (about +3 LU)
    assert levels["gm.mp4"][0] - i1 == pytest.approx(3.0, abs=1.0)


def _wav_rms_db(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)
    return 10 * np.log10(np.mean((pcm / 32768.0) ** 2) + 1e-24)


@pytest.mark.slow
@needs_ffmpeg
def test_duplicate_tracks_analyse_at_single_track_level(tmp_path):
    """Acceptance of #685: 3 identical tracks summed into the analysis WAV came out 9.5 dB
    hotter; a game and a mic track are still both summed."""
    single = _source(tmp_path / "single.mp4", GAME_SRC)
    dup = _source(tmp_path / "dup.mp4", GAME_SRC, GAME_SRC, GAME_SRC)
    game_mic = _source(tmp_path / "gm.mp4", GAME_SRC, MIC_SRC)
    levels = {}
    for src in (single, dup, game_mic):
        wav = tmp_path / f"{src.stem}.wav"
        ffmpeg_utils.extract_audio(src, wav, ffmpeg_utils.probe(src))
        levels[src.stem] = _wav_rms_db(wav)
    assert levels["dup"] == pytest.approx(levels["single"], abs=0.5)
    # two distinct tracks of equal level: about +3 dB
    assert levels["gm"] - levels["single"] == pytest.approx(3.0, abs=1.0)


def _late_source(
    path: Path,
    offset: float,
    second: str,
    length: int = 4,
    first: str = GAME_SRC,
    codec: str = "pcm_s16le",
) -> Path:
    """``length`` s video with ``first`` (sound from 0) and a second track ``second`` that
    starts ``offset`` s late on the timeline."""
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-y",
         "-f", "lavfi", "-i", f"testsrc=size=64x48:rate=25:duration={length}",
         "-f", "lavfi", "-i", first,
         "-itsoffset", str(offset), "-f", "lavfi", "-i", second,
         "-map", "0:v", "-map", "1:a", "-map", "2:a", "-t", str(length),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", codec, "-b:a", "256k", str(path)],
        check=True,
    )  # fmt: skip
    return path


@pytest.mark.slow
@needs_ffmpeg
@pytest.mark.parametrize(
    ("ext", "late"),
    [("mkv", 0.5), ("mkv", 1.0), ("mkv", 3.333), ("mkv", 40.0), ("mp4", 1.0), ("mp4", 40.0)],
)
def test_a_late_aac_copy_is_left_out_wherever_it_is_read(tmp_path, ext, late):
    """#1897: its times are rounded, so it is read up to 1 ms off, by another amount at each
    position, and its first frame is almost silent. The same with a voice 14 dB under it stays."""
    length = int(late) + 8
    game = GAME_SRC.replace("duration=4", f"duration={length}")
    voice = MIC_SRC.replace("duration=4", f"duration={length}")
    cut = f"atrim=start={late},asetpts=PTS-STARTPTS"
    copy = _late_source(tmp_path / f"c.{ext}", late, f"{game},{cut}", length, game, "aac")
    talk = f"{game}[g];{voice},volume=-14dB[v];[g][v]amix=inputs=2:normalize=0,{cut}"
    mic = _late_source(tmp_path / f"v.{ext}", late, talk, length, game, "aac")
    for src, kept in ((copy, (0,)), (mic, (0, 1))):
        assert audio_tracks.export_tracks(src, 2, float(length)) == kept
        assert audio_tracks.analysis_tracks(src, 2, float(length)) == kept
        for start in (late - 0.3, late, late + 0.5, late + 1.37, late + 3.0):
            assert audio_tracks.export_tracks(src, 2, float(length), (start, 2.5)) == kept


@pytest.mark.slow
@needs_ffmpeg
def test_a_track_starting_late_is_compared_by_timestamp(tmp_path):
    """A copy of a track that starts 0.5 s late on the timeline is a duplicate, for the whole
    source and for a clip span over its start, and the same samples at another time are not
    (#1761): amerge lined the tracks up by sample count, so the later track was compared
    shifted, and the silence before it started counted as a difference."""
    late = f"{GAME_SRC},atrim=start=0.5,asetpts=PTS-STARTPTS"
    src = _late_source(tmp_path / "late.mkv", 0.5, late)
    assert audio_tracks.export_tracks(src, 2) == (0,)
    assert audio_tracks.export_tracks(src, 2, span=(0.0, 2.0)) == (0,)
    shifted = _late_source(tmp_path / "shifted.mkv", 0.5, GAME_SRC, length=3)
    assert audio_tracks.export_tracks(shifted, 2, 3.0) == (0, 1)


@pytest.mark.slow
@needs_ffmpeg
def test_a_late_track_is_compared_whatever_the_container_says_of_its_start(tmp_path):
    """A copy that starts 5.5 s late in an MKV is left out although ffprobe reports its start
    as 0, so the silence before it is not counted against it (#1761)."""
    game = GAME_SRC.replace("duration=4", "duration=12")
    late = f"{game},atrim=start=5.5,asetpts=PTS-STARTPTS"
    src = _late_source(tmp_path / "far.mkv", 5.5, late, length=12, first=game)
    assert audio_tracks.export_tracks(src, 2, 12.0) == (0,)


@pytest.mark.slow
@needs_ffmpeg
def test_a_late_track_with_a_voice_of_its_own_is_kept_in_a_ts(tmp_path):
    """In an MPEG-TS the tracks start at 1.0 and 1.5 s; the second one has a voice at 1.5-2.4 s
    that the first lacks. It is kept in a clip span over it and in the analysis audio, as
    samples of the late track that are not padding are never skipped (#1761)."""
    sr, length = 48000, 60
    rng = np.random.default_rng(1)
    game = np.convolve(rng.normal(0, 0.1, length * sr + 47), np.ones(48) / 48, "valid") * 4
    voice = np.zeros_like(game)
    voice[int(1.5 * sr) : int(2.4 * sr)] = rng.normal(0, 0.1, int(0.9 * sr))
    cmd = [find_tool("ffmpeg"), "-v", "error", "-y",
           "-f", "lavfi", "-i", f"testsrc=size=64x48:rate=25:duration={length}"]  # fmt: skip
    for i, (start, pcm) in enumerate(((1.0, game), (1.5, game + voice)), 1):
        with wave.open(str(tmp_path / f"t{i}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes((pcm[int(start * sr) :] * 32767).astype("<i2").tobytes())
        cmd += ["-itsoffset", str(start), "-i", str(tmp_path / f"t{i}.wav")]
    src = tmp_path / "voice.ts"
    cmd += ["-map", "0:v", "-map", "1:a", "-map", "2:a", "-t", str(length), "-ac", "2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "s302m", "-strict", "-2", str(src)]  # fmt: skip
    subprocess.run(cmd, check=True)
    assert audio_tracks.export_tracks(src, 2, float(length), span=(0.0, 3.0)) == (0, 1)
    assert audio_tracks.analysis_tracks(src, 2, float(length)) == (0, 1)


def _ending_source(path: Path, codec: str, *tracks: tuple[int, float]) -> Path:
    """A 30 s video with one ``codec`` track per ``(seed, end)``: the noise of ``seed`` at
    -20 dBFS up to ``end`` (s)."""
    sr, cmd = 48000, [find_tool("ffmpeg"), "-v", "error", "-y"]
    cmd += ["-f", "lavfi", "-i", "testsrc=size=64x48:rate=25:duration=30"]
    maps = ["-map", "0:v"]
    for i, (seed, end) in enumerate(tracks, 1):
        noise = np.random.default_rng(seed).normal(0, 1, 30 * sr + 7)
        pcm = np.convolve(noise, np.ones(8) / 8, "valid") * 8**0.5 * 0.1  # mostly under 4 kHz
        with wave.open(str(path.with_suffix(f".{i}.wav")), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes((pcm[: int(end * sr)] * 32767).astype("<i2").tobytes())
        cmd += ["-i", str(path.with_suffix(f".{i}.wav"))]
        maps += ["-map", f"{i}:a"]
    cmd += [*maps, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", codec, "-b:a", "128k"]
    subprocess.run([*cmd, str(path)], check=True)
    return path


def _levels(pcm: np.ndarray, *spans: tuple[float, float]) -> list[float]:
    """RMS (dBFS) of 16 kHz ``pcm`` over each of ``spans`` (s)."""
    x = pcm.astype(np.float64) / 32768.0
    parts = [x[int(a * 16000) : int(b * 16000)] for a, b in spans]
    return [10 * np.log10(np.mean(p**2) + 1e-24) if len(p) else -240.0 for p in parts]


@pytest.mark.slow
@needs_ffmpeg
@pytest.mark.parametrize(
    ("codec", "tracks", "kept", "over"),
    [
        ("pcm_s16le", [(1, 15), (1, 30)], (1,), 0.0),  # the first ends early
        ("pcm_s16le", [(1, 10), (1, 20), (1, 30)], (2,), 0.0),
        ("pcm_s16le", [(1, 15), (1, 30), (2, 30), (1, 30)], (1, 2), 3.0),  # a microphone too
        ("aac", [(1, 30), (1, 15)], (0,), 0.0),  # the second ends early
    ],
)
def test_the_longest_of_the_copies_is_mixed_alone(tmp_path, codec, tracks, kept, over):
    """#1889: a copy that ends early is left out, whichever comes first: the analysis WAV and a
    clip over its end have the sound of one copy to their end (``over`` dB with the
    microphone), not none after it and not twice it before."""
    src = _ending_source(tmp_path / "s.mov", codec, *tracks)
    info = ffmpeg_utils.probe(src)
    n = len(tracks)
    assert audio_tracks.export_tracks(src, n, info.duration) == kept
    for span in ((2.0, 4.0), (13.0, 5.0), (22.0, 5.0)):
        assert audio_tracks.export_tracks(src, n, info.duration, span) == kept
    assert audio_tracks.analysis_tracks(src, n, info.duration) == kept
    wav = tmp_path / "a.wav"
    ffmpeg_utils.extract_audio(src, wav, info)
    assert ffmpeg_utils.wav_duration(wav) == pytest.approx(30.0, abs=0.1)
    full = ffmpeg_utils.decode_pcm(wav, sr=16000)
    alone = ffmpeg_utils.decode_pcm(src, sr=16000, tracks=(kept[0],))
    spans = ((2.0, 9.0), (11.0, 14.0), (16.0, 19.0), (21.0, 29.0))
    want = [db + over for db in _levels(alone, *spans)]
    assert _levels(full, *spans) == pytest.approx(want, abs=0.5)
    out = tmp_path / "clip.mp4"
    fmt = encode.OutputFormat(64, 48, 25)
    encode.export_clip_checked(src, info, 13.0, 18.0, out, fmt, False)
    before, after = _levels(ffmpeg_utils.decode_pcm(out, sr=16000), (0.5, 1.5), (3.0, 4.5))
    assert before == pytest.approx(after, abs=1.0) and after > -30.0


@pytest.mark.slow
@needs_ffmpeg
@pytest.mark.parametrize("codec", ["pcm_s16le", "aac"])
def test_real_copies_that_end_a_few_frames_apart_are_one_track(monkeypatch, tmp_path, codec):
    """The first ends 0.06 s before its copy: one of them is mixed, in the analysis the one that
    goes on to the end; the next run reads that choice from the cache (#1889)."""
    src = _ending_source(tmp_path / "s.mov", codec, (1, 29.94), (1, 30))
    assert audio_tracks.export_tracks(src, 2, 30.0) == (0,)
    assert audio_tracks.export_tracks(src, 2, 30.0, (25.0, 5.0)) == (1,)
    assert audio_tracks.analysis_tracks(src, 2, 30.0) == (1,)

    def fail(*_a, **_k):
        raise AssertionError("cached: no decode expected")

    audio_tracks._KEPT.clear()
    monkeypatch.setattr(audio_tracks, "decode_tracks", fail)
    assert audio_tracks.analysis_tracks(src, 2, 30.0) == (1,)


@pytest.mark.slow
@needs_ffmpeg
def test_real_tracks_are_decoded_to_the_end_of_the_longest(tmp_path):
    """A track is 0 after its end, so a window over it or past it is still compared (#1889)."""
    src = _ending_source(tmp_path / "s.mov", "pcm_s16le", (1, 15), (1, 30))
    sr = audio_tracks.SR
    for start, sound in ((13.0, 2 * sr), (20.0, 0)):
        pcm = audio_tracks.decode_tracks(src, 2, sr=sr, start=start, duration=4.0)
        assert pcm.shape == (2, 4 * sr)
        assert pcm[1].any() and not pcm[0, sound + 80 :].any()
        assert pcm[0, :sound].any() == (sound > 0)
