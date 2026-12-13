"""Audio events of each track of a multi-track source, merged with the mix's (#1709)."""

from __future__ import annotations

import logging
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import needs_ffmpeg
from cutpoint import cache
from cutpoint.events import audio_events
from cutpoint.events.audio_events import AudioParams, cached_audio_events, merge_track_events
from cutpoint.events.common import AudioPart, Source, layer_cache_path

SR = 16000
DUR = 60.0
LAUGH = (30.0, 32.0)  # where the quiet voice laughs


def _labels() -> list[str]:
    """527 AudioSet names: the groups' labels first, the rest filler."""
    names = [lab for g in audio_events.DEFAULT_GROUPS for lab in g.labels]
    return names + [f"other {i}" for i in range(527 - len(names))]


class TonalDetector:
    """A stand-in for PANNs: Laughter is how tonal a 10 ms frame is (the largest spectral bin's
    share of its power, less a noise floor), so a pure tone reads as laughter at any level and
    loud noise drowns it; every other class reads 0. Records each waveform's peak."""

    device = "cpu"

    def __init__(self) -> None:
        self.col = _labels().index("Laughter")
        self.peaks: list[float] = []

    def framewise(self, batch: list[np.ndarray]) -> list[np.ndarray]:
        out = []
        for x in batch:
            self.peaks.append(float(np.abs(x).max()) if len(x) else 0.0)
            n = int(len(x) / audio_events.MODEL_SR / audio_events.FRAME_S)
            frames = x[: n * 320].reshape(n, 320)
            power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
            total = power.sum(axis=1)
            share = np.divide(power.max(axis=1), total, out=np.zeros(n), where=total > 0)
            probs = np.zeros((n, 527), dtype=np.float32)
            probs[:, self.col] = np.maximum(0.0, share - 0.2)  # noise stays at 0
            out.append(probs)
        return out


def _noise(db: float, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 10 ** (db / 20), int(DUR * SR))


def _tone(db: float, span: tuple[float, float] = LAUGH) -> np.ndarray:
    """A 1 kHz tone at ``db`` (peak dBFS) over ``span``, silence elsewhere."""
    t = np.arange(int(DUR * SR)) / SR
    x = 10 ** (db / 20) * np.sin(2 * np.pi * 1000 * t)
    return np.where((t >= span[0]) & (t < span[1]), x, 0.0)


def _write(path: Path, x: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return path


@pytest.fixture
def source(tmp_path: Path, monkeypatch):
    """``make(tracks)``: a source whose analysis WAV mixes ``tracks`` (arrays, summed), with
    probe, track selection and per-track extraction faked; returns the source and the calls
    to ``extract_tracks`` (the track indices of each). ``parts``: the ``(offset, duration)``
    of each audio part (a ``--recover`` source), one of the whole source by default;
    ``make.reads`` gets the ``(start, duration)`` of each extract."""
    monkeypatch.setattr(audio_events, "load_labels", _labels)
    extracted: list[list[int]] = []
    reads: list[tuple[float, float | None]] = []

    def cut(x: np.ndarray, start: float, dur: float) -> np.ndarray:
        return x[int(start * SR) : int((start + dur) * SR)]

    def make(
        tracks: list[np.ndarray],
        mixed: tuple[int, ...] | None = None,
        parts: tuple[tuple[float, float], ...] = ((0.0, DUR),),
    ):
        cdir = tmp_path / "cache"
        audio = [
            AudioPart(off, _write(cdir / f"audio16k-{k}.wav", cut(sum(tracks), off, dur)), dur)
            for k, (off, dur) in enumerate(parts)
        ]
        info = SimpleNamespace(audio_streams=len(tracks), duration=DUR)
        monkeypatch.setattr(audio_events, "probe", lambda p: info)
        monkeypatch.setattr(audio_events, "source_tracks", lambda p, i: mixed)

        def extract(io, dsts, info, start=0.0, duration=None):
            extracted.append(sorted(dsts))
            reads.append((start, duration))
            for i, dst in dsts.items():
                _write(dst, cut(tracks[i], start, DUR if duration is None else duration))

        monkeypatch.setattr(audio_events, "extract_tracks", extract)
        src = Source(tmp_path / "a.mp4", DUR, cdir, audio)
        return src, extracted

    make.reads = reads  # type: ignore[attr-defined]
    return make


def _laughs(events: list[dict]) -> list[dict]:
    return [e for e in events if e["label"] == "Laughter"]


def test_a_laugh_only_on_a_quiet_track_is_found(source, caplog):
    game, voice = _noise(-10, 1), _tone(-45)
    src, extracted = source([game, voice])
    with caplog.at_level(logging.INFO, logger=audio_events.logger.name):
        mix_only = audio_events._classify(
            src, TonalDetector(), AudioParams(), audio_events._classes(AudioParams())
        )
        events = audio_events.detect_audio_events(src, TonalDetector(), AudioParams())
    assert _laughs(mix_only) == []  # the game drowns it in the mix
    (laugh,) = _laughs(events)
    assert laugh["track"] == 2 and LAUGH[0] - 0.5 <= laugh["t"] < LAUGH[1]
    assert extracted == [[0, 1]]  # both tracks in one read
    assert not list(src.cdir.glob(".audio-tracks-*"))  # the temporary WAVs are gone
    assert any("1 of 1 audio events are from one track" in r.getMessage() for r in caplog.records)
    saved = cache.load_json(layer_cache_path(src.cdir, "audio", AudioParams().key()))
    assert saved["tracks_v"] == audio_events.TRACKS_VERSION and saved["tracks"] == [0, 1]
    assert cached_audio_events(src, AudioParams()) == events


def test_a_silent_track_is_not_run(source, caplog):
    game, voice, silent = _noise(-10, 1), _tone(-45), np.zeros(int(DUR * SR))
    src, _ = source([game, voice, silent])
    det = TonalDetector()
    with caplog.at_level(logging.INFO, logger=audio_events.logger.name):
        events = audio_events.detect_audio_events(src, det, AudioParams())
    assert [e["track"] for e in _laughs(events)] == [2]
    assert min(det.peaks) > 0  # the mix and tracks 1 and 2 only: no block of the silent one
    assert any("audio track 3 silent" in r.getMessage() for r in caplog.records)


def test_a_track_left_out_of_the_mix_is_not_run_on_its_own(source):
    game, copy = _noise(-10, 1), _noise(-10, 1)
    src, extracted = source([game, copy], mixed=(0,))  # the mix leaves the copy out
    audio_events.detect_audio_events(src, TonalDetector(), AudioParams())
    assert extracted == []


def test_a_single_track_source_runs_the_mix_only(source):
    src, extracted = source([_tone(-20)])
    det = TonalDetector()
    events = audio_events.detect_audio_events(src, det, AudioParams())
    assert extracted == [] and len(det.peaks) == 1  # one block: the mix
    (laugh,) = _laughs(events)
    assert "track" not in laugh
    saved = cache.load_json(layer_cache_path(src.cdir, "audio", AudioParams().key()))
    assert saved["tracks"] == []


def test_a_laugh_in_the_mix_and_on_its_track_is_one_event(source):
    src, _ = source([_tone(-20), np.zeros(int(DUR * SR))])
    events = audio_events.detect_audio_events(src, TonalDetector(), AudioParams())
    assert len(_laughs(events)) == 1


def test_merging_keeps_the_most_confident_of_overlapping_events_of_one_label():
    def ev(t, end, conf, label="Laughter", **kw):
        return {"t": t, "end": end, "label": label, "confidence": conf, **kw}

    mix = [ev(10, 12, 0.2), ev(40, 41, 0.3, "Scream")]
    tracks = [
        ev(11, 13, 0.5, track=2),  # the same laugh, clearer on its track
        ev(40.5, 41.5, 0.9, track=1),  # a laugh over the scream: another label, kept
        ev(50, 51, 0.1, track=2),  # only on its track
        ev(10, 12, 0.2, track=1),  # a tie with the mix's: the mix's is kept
    ]
    got = merge_track_events(mix + tracks)
    assert [(e["t"], e["label"], e.get("track")) for e in got] == [
        (11, "Laughter", 2),
        (40, "Scream", None),
        (40.5, "Laughter", 1),
        (50, "Laughter", 2),
    ]
    assert merge_track_events([ev(10, 12, 0.2), ev(10, 12, 0.2, track=1)]) == [ev(10, 12, 0.2)]


def test_an_older_cache_is_a_miss_only_for_a_multi_track_source(source):
    src, _ = source([_noise(-10, 1), _tone(-45)])
    cpath = layer_cache_path(src.cdir, "audio", AudioParams().key())
    old = [{"t": 1.0, "end": 2.0, "type": "audio", "label": "Scream", "confidence": 0.3}]
    cache.save_json(cpath, {"source": str(src.path), "params": {}, "events": old})
    assert cached_audio_events(src, AudioParams()) is None  # its tracks are detected again
    assert audio_events.detect_audio_events(src, None, AudioParams()) == old  # read as it is
    single, _ = source([_tone(-20)])
    assert cached_audio_events(single, AudioParams()) == old


def test_a_failed_track_read_keeps_the_mix_events(source, monkeypatch, caplog):
    from cutpoint.errors import FFmpegError  # noqa: PLC0415

    src, _ = source([_tone(-20), _noise(-10, 2)])

    def fail(*a, **k):
        raise FFmpegError("broken")

    monkeypatch.setattr(audio_events, "extract_tracks", fail)
    with caplog.at_level(logging.WARNING, logger=audio_events.logger.name):
        events = audio_events.detect_audio_events(src, TonalDetector(), AudioParams())
    assert all("track" not in e for e in events)
    assert any("could not be read one by one" in r.getMessage() for r in caplog.records)
    assert not any("also run one by one" in r.getMessage() for r in caplog.records)
    assert not list(src.cdir.glob(".audio-tracks-*"))
    assert cached_audio_events(src, AudioParams()) is None  # the next run reads the tracks again


def test_each_audio_part_is_read_from_its_offset(source):
    game, voice = _noise(-10, 1), _tone(-45, (45.0, 47.0))  # the laugh in the second part
    src, _ = source([game, voice], parts=((0.0, 20.0), (40.0, 20.0)))
    events = audio_events.detect_audio_events(src, TonalDetector(), AudioParams())
    assert source.reads == [(0.0, 20.0), (40.0, 20.0)]
    (laugh,) = _laughs(events)
    assert laugh["track"] == 2 and 44.5 <= laugh["t"] < 47.0


def test_a_temporary_track_folder_of_a_dead_run_is_removed(source, monkeypatch):
    src, _ = source([_noise(-10, 1), _tone(-45)])
    host = cache.host_tag()
    dead = src.cdir / f"{audio_events.TRACK_TMP_PREFIX}999999.{host}.abc"
    live = src.cdir / f"{audio_events.TRACK_TMP_PREFIX}1000.{host}.abc"
    other = src.cdir / f"{audio_events.TRACK_TMP_PREFIX}999999.0000beef.abc"  # another computer
    for d in (dead, live, other):
        (d / "part0-track1.wav").parent.mkdir(parents=True)
        (d / "part0-track1.wav").write_bytes(b"x")
    monkeypatch.setattr(audio_events.procs, "pid_alive", lambda pid, *_a: pid == 1000)
    audio_events.detect_audio_events(src, TonalDetector(), AudioParams())
    assert not dead.exists() and live.exists() and other.exists()


@pytest.mark.slow
@needs_ffmpeg
def test_real_tracks_are_extracted_one_wav_each(tmp_path):
    from cutpoint.ffmpeg_utils import extract_tracks, find_tool, probe  # noqa: PLC0415

    src = tmp_path / "two.mkv"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-y",
         "-f", "lavfi", "-i", "testsrc=size=64x48:rate=25:duration=4",
         "-f", "lavfi", "-i", "sine=frequency=1000:duration=4:sample_rate=48000",
         "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
         "-map", "0:v", "-map", "1:a", "-map", "2:a", "-t", "4",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", str(src)],
        check=True,
    )  # fmt: skip
    dsts = {0: tmp_path / "t0.wav", 1: tmp_path / "t1.wav"}
    extract_tracks(src, dsts, probe(src), start=1.0, duration=2.0)
    for i, dst in dsts.items():
        with wave.open(str(dst), "rb") as w:
            assert (w.getnchannels(), w.getframerate()) == (1, SR)
            assert w.getnframes() == pytest.approx(2 * SR, abs=SR // 50)
            peak = np.abs(np.frombuffer(w.readframes(w.getnframes()), "<i2")).max()
        assert (peak > 1000) == (i == 0)  # the tone on its own, the silent track silent
