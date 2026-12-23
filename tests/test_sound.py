"""One sound file per audio track on the recording's clock (#1978, step 2): made unless
``CUTPOINT_SOUND_FILES=0``. What reads them is tested in ``test_sound_readers.py``.

The recordings are made here (:mod:`_tsmedia`): each track a sine of its own pitch, so a track
is known by its pitch.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path

import av
import numpy as np
import pytest

from _tsmedia import join_parts, make_recording
from conftest import StubTranscriber, ffmpeg_found
from cutpoint import analyze, cache, folders, sound, timing, tsrepair
from cutpoint.ffmpeg_utils import find_tool
from cutpoint.styles import get_style

pytestmark = [
    pytest.mark.ffmpeg,
    pytest.mark.skipif(not ffmpeg_found(), reason="ffmpeg not found"),
]
FRAME = 1152  # samples of an MP2 frame: what a start or end may be off by


def _pitch(x: np.ndarray, rate: int) -> float:
    """The loudest frequency of ``x`` (Hz)."""
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.argmax(spectrum) * rate / len(x))


def _ffmpeg_track(src: Path, n: int, rate: int) -> np.ndarray:
    """ffmpeg's 0:a:<n> of ``src``, mono at ``rate`` (read whole: a seek can miss a late
    track of an MPEG-TS)."""
    out = subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-i", str(src), "-map", f"0:a:{n}",
         "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"],
        check=True, capture_output=True,
    ).stdout  # fmt: skip
    return np.frombuffer(out, "<f4")


def _folder(src: Path) -> Path:
    return cache.source_dir(src, create=False) / sound.FOLDER


@pytest.mark.parametrize("ext", ["ts", "mpg", "mkv", "mp4"])
@pytest.mark.parametrize(("channels", "rate"), [(1, 16000), (2, 48000)], ids=["mono", "stereo"])
def test_each_track_starts_and_ends_on_the_recordings_clock(tmp_path, ext, channels, rate):
    """A late track starts late (no leading silence in its file), a short one ends early; each
    file is the track ffmpeg calls 0:a:<n> (an MPEG-PS may list them in another order than
    they were made: known by their pitch), at its own rate and channels."""
    made = [(0, 6), (2, 6), (0, 3)]  # (start, end) of the track of pitch 440 Hz times 1, 2, 3
    src = make_recording(tmp_path / f"a.{ext}", 6, [(0, None), (2, None), (0, 3)],
                         channels=channels, rate=rate)  # fmt: skip

    files = sound.ensure(src)

    assert files is not None
    video = next(s for s in timing.read(src).streams if s.kind == "video")
    shift = video.start - files.origin  # where the picture starts on the recording's clock
    assert [t.number for t in files.tracks] == [0, 1, 2]
    pitches = [round(_pitch(_ffmpeg_track(src, n, 8000), 8000) / 440) for n in range(3)]
    assert sorted(pitches) == [1, 2, 3]
    for t in files.tracks:
        start, end = made[pitches[t.number] - 1]
        assert (t.rate, t.channels, t.flag, t.error_count) == (rate, channels, None, 0)
        assert t.file is not None and t.file.name == f"track-{t.number}.wav"
        assert t.start == pytest.approx(shift + start, abs=FRAME / rate)
        assert t.end == pytest.approx(shift + end, abs=FRAME / rate)
        x = sound.read(src, t.number, t.start + 0.25, t.start + 0.75)
        assert x.shape == (round(0.5 * rate), channels)
        assert round(_pitch(x[:, 0], rate) / 440) == pitches[t.number]


def test_a_pause_is_silence_and_listed(tmp_path, monkeypatch):
    """The 12 s pause is written in blocks of at most 10 s (a long pause stays small in memory)."""
    src = make_recording(tmp_path / "a.ts", 16, [(0, 0)])
    written = []
    real = sound._Writer._write
    monkeypatch.setattr(
        sound._Writer, "_write", lambda self, d: written.append(len(d)) or real(self, d)
    )

    files = sound.ensure(src)

    assert files is not None
    (t,) = files.tracks
    assert max(written) <= 10 * t.rate
    assert t.end == pytest.approx(16, abs=0.15)
    assert t.gap_count == 1
    (at, length), = t.gaps  # fmt: skip
    assert (at, length) == (pytest.approx(1, abs=0.1), pytest.approx(12, abs=0.1))
    assert np.abs(sound.read(src, 0, 0.2, 0.8, mono=True)).max() > 0.05
    assert np.abs(sound.read(src, 0, 2, 12, mono=True)).max() == 0
    assert np.abs(sound.read(src, 0, 13.5, 15, mono=True)).max() > 0.05


def test_read_gives_silence_outside_the_track_and_resamples(tmp_path):
    src = make_recording(tmp_path / "a.mkv", 4, [(2, None)])
    files = sound.ensure(src)
    assert files is not None
    (t,) = files.tracks

    x = sound.read(src, 0, 0, 4, rate=8000, mono=True)

    assert x.shape == (32000,)
    assert np.abs(x[: round((t.start - 0.05) * 8000)]).max() == 0
    assert round(_pitch(x[round(t.start * 8000) + 800 : 30000], 8000)) == pytest.approx(440, abs=8)
    assert np.abs(sound.read(src, 0, 5, 6)).max() == 0


def test_the_files_count_until_the_sidecar_or_a_file_says_otherwise(tmp_path, monkeypatch):
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    first = sound.ensure(src)
    assert first is not None
    passes = []
    monkeypatch.setattr(sound, "_pass", lambda *a, real=sound._pass: passes.append(1) or real(*a))

    assert sound.ensure(src) == first
    sidecar = _folder(src) / sound.SIDECAR
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    cache.save_json(sidecar, {**data, "version": sound.VERSION + 1})
    assert sound.load(src) is None
    assert sound.ensure(src) is not None
    with (_folder(src) / "track-0.wav").open("ab") as f:  # a file cut or grown since
        f.write(bytes(8))
    assert sound.load(src) is None
    assert sound.ensure(src) is not None
    cache.save_json(sidecar, {**data, "read": {**data["read"], "size": 1}})  # another file read
    assert sound.ensure(src) is not None

    assert len(passes) == 3
    assert json.loads(sidecar.read_text(encoding="utf-8"))["libav"]["pyav"] == av.__version__


def test_the_same_pass_writes_a_missing_timing_map(tmp_path, monkeypatch):
    src = make_recording(tmp_path / "a.ts", 4, [(0, None)])
    scans = []
    monkeypatch.setattr(timing, "scan", lambda *a: scans.append(a))

    sound.ensure(src)
    found = timing.read(src)

    assert not scans
    assert [s.kind for s in found.streams] == ["video", "audio"]


def test_a_joined_recording_is_read_from_its_stream_copy(tmp_path):
    """The files made before the copy are dropped with the copy's stale caches; then they are
    made from the copy, on its clock; both reads span the 8 s the recording plays."""
    a = make_recording(tmp_path / "a.ts", 4, [(0, None)], off=100)
    b = make_recording(tmp_path / "b.ts", 4, [(0, None)], off=0)
    src = join_parts(tmp_path / "joined.ts", a, b)
    timing.read(src)  # as a run does first (tsrepair.prepare_sources)
    before = sound.ensure(src)
    assert before is not None
    assert before.read["timeline"] is False
    (t,) = before.tracks  # read from the jumping timestamps, each part placed by its offset
    assert t.end - t.start == pytest.approx(8, abs=0.15)
    assert all(abs(s) < 0.1 for _, s in t.gaps)

    tsrepair.prepare_sources([src])
    assert not (_folder(src) / sound.SIDECAR).exists()
    files = sound.ensure(src)

    assert files is not None
    assert files.read["timeline"] is True
    (t,) = files.tracks
    assert t.end - t.start == pytest.approx(8, abs=0.15)
    assert all(abs(s) < 0.1 for _, s in t.gaps)  # the first part's last frame overlaps a little


def test_the_space_asked_for_is_the_played_length_not_the_jumped_clock(tmp_path, monkeypatch):
    """The clock jump inflates the container's duration; the room asked for is that of the 8 s
    the recording plays (its timing map, read first in a run): mono, 16 kHz, 4 bytes a sample."""
    a = make_recording(tmp_path / "a.ts", 4, [(0, None)], off=100)
    b = make_recording(tmp_path / "b.ts", 4, [(0, None)], off=0)
    src = join_parts(tmp_path / "joined.ts", a, b)
    timing.read(src)
    need = sound.FREE_FACTOR * 8 * 16000 * 1 * 4 + sound._reserve(8)  # and the analysis after
    free = [0.97 * need]
    monkeypatch.setattr(sound.shutil, "disk_usage", lambda _p: type("U", (), {"free": free[0]})())

    assert sound.ensure(src) is None
    free[0] = 1.03 * need
    assert sound.ensure(src) is not None


def test_a_second_run_waits_for_the_files(tmp_path):
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    cdir = cache.source_dir(src)
    held, release = threading.Event(), threading.Event()

    def other_run():
        with folders.swap_lock(cdir / sound.FOLDER):
            held.set()
            release.wait(10)

    thread = threading.Thread(target=other_run)
    thread.start()
    held.wait(10)
    threading.Timer(0.5, release.set).start()
    t0 = time.monotonic()
    files = sound.ensure(src)
    thread.join()

    assert files is not None
    assert time.monotonic() - t0 >= 0.4


def test_a_failed_pass_leaves_no_files_that_count(tmp_path, monkeypatch, caplog):
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None), (0, None)])
    assert sound.ensure(src) is not None
    cache.save_json(_folder(src) / sound.SIDECAR, {"version": 0})  # out of date: made again
    real = sound._Writer.feed

    def fail(self, packet, offset):
        if self.packets > 20:
            raise OSError(28, "No space left on device")
        real(self, packet, offset)

    monkeypatch.setattr(sound._Writer, "feed", fail)

    assert sound.ensure(src) is None
    assert "no sound files made" in caplog.text
    assert not (_folder(src) / sound.SIDECAR).exists()
    assert not list(_folder(src).glob("*.tmp*"))
    assert sound.load(src) is None


def test_too_little_free_space_skips_the_files(tmp_path, monkeypatch, caplog):
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    monkeypatch.setattr(sound.shutil, "disk_usage", lambda _p: type("U", (), {"free": 1000})())

    assert sound.ensure(src) is None
    assert "too little free space" in caplog.text
    assert not list(_folder(src).glob("*.wav"))


def test_lost_sound_in_a_damaged_mkv_is_a_listed_gap(tmp_path):
    """#1957: the middle of the file zeroed; the sound there is silence, listed as a gap, and the
    sound after it stays in place."""
    src = make_recording(tmp_path / "a.mkv", 20, [(0, None)])
    data = bytearray(src.read_bytes())
    lo, hi = int(len(data) * 0.45), int(len(data) * 0.55)
    data[lo:hi] = bytes(hi - lo)
    src.write_bytes(data)

    files = sound.ensure(src)

    assert files is not None
    (t,) = files.tracks
    assert t.end == pytest.approx(20, abs=0.15)
    assert t.gap_count + t.error_count >= 1
    lost = sum(s for _, s in t.gaps)
    assert lost > 1
    assert np.abs(sound.read(src, 0, 18, 19, mono=True)).max() > 0.05


def test_an_undecodable_track_gets_no_file_and_is_flagged(tmp_path):
    good = make_recording(tmp_path / "good.mkv", 4, [(0, None), (0, None)])
    src = tmp_path / "a.mkv"
    with av.open(str(good)) as inp, av.open(str(src), "w") as out:
        streams = {s.index: out.add_stream_from_template(s) for s in inp.streams}
        for packet in inp.demux():
            if not packet.size:
                continue
            index = packet.stream.index
            if index == 2:  # the second track: its bytes zeroed
                zeroed = av.Packet(bytes(packet.size))
                zeroed.pts, zeroed.dts = packet.pts, packet.dts
                zeroed.time_base = packet.time_base
                packet = zeroed
            packet.stream = streams[index]
            out.mux(packet)

    files = sound.ensure(src)

    assert files is not None
    first, second = files.tracks
    assert (first.flag, first.error_count) == (None, 0)
    assert first.file is not None
    assert (second.flag, second.file, second.samples) == ("undecodable", None, 0)
    assert second.error_count >= 1
    assert not (_folder(src) / "track-1.wav").exists()
    assert np.abs(sound.read(src, 1, 0, 1)).max() == 0


def test_a_track_without_packets_is_flagged_empty(tmp_path):
    good = make_recording(tmp_path / "good.mkv", 4, [(0, None), (0, None)])
    src = tmp_path / "a.mkv"
    with av.open(str(good)) as inp, av.open(str(src), "w") as out:
        streams = {s.index: out.add_stream_from_template(s) for s in inp.streams}
        for packet in inp.demux():
            if packet.size and packet.stream.index != 2:
                packet.stream = streams[packet.stream.index]
                out.mux(packet)

    files = sound.ensure(src)

    assert files is not None
    assert [t.flag for t in files.tracks] == [None, "empty"]


def test_the_switch_is_on_unless_0(monkeypatch):
    """#1978 step 3: on by default; ``0`` turns it off (any other value leaves it on)."""
    assert sound.enabled()
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    assert not sound.enabled()
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "1")
    assert sound.enabled()


def test_analyze_makes_the_files_unless_off_and_its_output_stays(tmp_path, home, monkeypatch):
    """#1978 step 3: with the switch on (the default) the analysis WAV is made from the files;
    for a plain mono recording it is ffmpeg's sound at its level, the candidates the same."""
    monkeypatch.setattr(analyze, "Transcriber", StubTranscriber)
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = make_recording(tmp_path / "a.mkv", 6, [(0, None), (2, None)])

    def run(name: str) -> tuple[np.ndarray, list]:
        proj = tmp_path / name
        analyze.analyze(
            src, get_style("funny"), proj, vision=False, use_scenes=False,
            skip=["reactions", "keyframes", "crashes", "dialogue"],
        )  # fmt: skip
        hl = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
        wav = cache.source_dir(src) / "audio16k.wav"
        with wave.open(str(wav), "rb") as w:  # ffmpeg's header is longer than 44 bytes
            pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(int)
        return pcm, hl["candidates"]

    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    off = run("off")
    assert not _folder(src).exists()
    shutil.rmtree(cache.source_dir(src))
    monkeypatch.delenv("CUTPOINT_SOUND_FILES")
    on = run("on")

    assert (_folder(src) / sound.SIDECAR).is_file()
    assert sorted(p.name for p in _folder(src).glob("*.wav")) == ["track-0.wav", "track-1.wav"]
    record = json.loads((cache.source_dir(src) / analyze.CLOCK_FILE).read_text(encoding="utf-8"))
    assert record["sound"] == sound.VERSION
    assert abs(len(on[0]) - len(off[0])) <= 0.03 * 16000  # where the last frame ends
    n = min(len(on[0]), len(off[0]))
    a, b = on[0][:n].astype(float), off[0][:n].astype(float)
    # the same loudness on the 0.1 s grid of the scores (an MKV's millisecond timestamps put
    # the sound a fraction of a ms elsewhere than ffmpeg does, which a sample compare would see)
    blocks = n // 1600 * 1600
    loud_a = np.sqrt(np.mean(a[:blocks].reshape(-1, 1600) ** 2, axis=1))
    loud_b = np.sqrt(np.mean(b[:blocks].reshape(-1, 1600) ** 2, axis=1))
    assert np.abs(loud_a - loud_b).max() < 0.03 * loud_b.max()
    assert on[1] == off[1]


def test_an_unexpected_failure_of_the_files_warns_and_the_analysis_goes_on(
    tmp_path, home, monkeypatch, caplog
):
    monkeypatch.setattr(analyze, "Transcriber", StubTranscriber)
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    src = make_recording(tmp_path / "a.mkv", 6, [(0, None)])

    def broken(*_a):
        raise RuntimeError("boom")

    monkeypatch.setattr(sound, "_make", broken)
    proj = tmp_path / "proj"
    analyze.analyze(
        src, get_style("funny"), proj, vision=False, use_scenes=False,
        skip=["reactions", "keyframes", "crashes", "dialogue"],
    )  # fmt: skip

    warnings = [r for r in caplog.records if "no sound files made" in r.getMessage()]
    assert len(warnings) == 1
    assert warnings[0].levelname == "WARNING"
    assert "a.mkv" in warnings[0].getMessage() and "RuntimeError: boom" in warnings[0].getMessage()
    assert (proj / "highlights.json").is_file()
    assert not (_folder(src) / sound.SIDECAR).exists()


def test_too_little_space_leaves_no_empty_sound_folder(tmp_path, monkeypatch, caplog):
    """#1978 (Windows measurements of PR #2040): skipped for lack of space, no empty ``sound/``
    stays behind, and the WARNING shows enough digits to tell the two numbers apart."""
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])
    monkeypatch.setattr(sound, "_reserve", lambda _s: 10**9)
    monkeypatch.setattr(sound.shutil, "disk_usage", lambda _p: type("U", (), {"free": 0.99e9})())

    assert sound.ensure(src) is None

    assert not _folder(src).exists()
    assert "(0.99 GB free, 1.00 GB needed)" in caplog.text  # was "(1.0 GB free, 1.0 GB needed)"
