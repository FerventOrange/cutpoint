"""One sound file per audio track on the recording's clock (#1978, step 2): made unless
``CUTPOINT_SOUND_FILES=0``. What reads them is tested in ``test_sound_readers.py``.

The recordings are made here (:mod:`_tsmedia`): each track a sine of its own pitch, so a track
is known by its pitch.
"""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import threading
import time
import wave
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
from av.audio.frame import format_dtypes
from av.audio.plane import AudioPlane

from _tsmedia import join_parts, make_recording, remux
from conftest import StubTranscriber, ffmpeg_found
from cutpoint import analyze, cache, clipresume, encode, folders, sound, timing, tsrepair
from cutpoint.encode import OutputFormat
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


def test_a_joined_recording_is_read_from_its_stream_copy(tmp_path, monkeypatch):
    """The files made before the copy are dropped with the copy's stale caches; then they are
    made from the copy, on its clock; both reads span the 8 s the recording plays. Only the read
    of the copy places the sound after its join (#2185): read as it is, the recording's jump is
    no join the copy took out."""
    given = []
    real = sound._Writer.__init__
    monkeypatch.setattr(
        sound._Writer, "__init__", lambda w, *a, **k: given.append(k["joins"]) or real(w, *a, **k)
    )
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
    assert given == [()] and timing.read(src).streams[1].jumps  # a jump, but not a copy's

    tsrepair.prepare_sources([src])
    assert not (_folder(src) / sound.SIDECAR).exists()
    files = sound.ensure(src)

    assert files is not None
    assert files.read["timeline"] is True
    (t,) = files.tracks
    assert t.end - t.start == pytest.approx(8, abs=0.15)
    assert all(abs(s) < 0.1 for _, s in t.gaps)  # the first part's last frame overlaps a little
    assert len(given) == 2 and len(given[1]) == 1


def test_a_stream_copy_read_without_a_timing_map_logs_that_its_joins_are_not_placed(
    tmp_path, monkeypatch, caplog
):
    a = make_recording(tmp_path / "a.ts", 4, [(0, None)], off=100)
    b = make_recording(tmp_path / "b.ts", 4, [(0, None)], off=0)
    src = join_parts(tmp_path / "joined.ts", a, b)
    tsrepair.prepare_sources([src])
    (cache.source_dir(src, create=False) / timing.MAP_FILE).unlink()  # a copy made from a log
    given = []
    real = sound._Writer.__init__
    monkeypatch.setattr(
        sound._Writer, "__init__", lambda w, *a, **k: given.append(k["joins"]) or real(w, *a, **k)
    )
    caplog.set_level("DEBUG", logger="cutpoint.sound")

    files = sound.ensure(src)

    assert files is not None and files.read["timeline"] is True
    assert given == [()]
    assert "joined.ts: no timing map; the joins of its stream copy are not placed" in caplog.text


RATE, SAMPLES = 48000, 1024  # of the frames given to a writer below


def _run_frames(
    *runs: tuple[int, int], jitter: dict[int, float] | None = None
) -> list[av.AudioFrame]:
    """Mono frames of :data:`SAMPLES` at :data:`RATE` with an MKV's millisecond timestamps: per
    run ``(start, frames)`` (``start`` in ms) that many frames in a row, each sample holding
    where it is due (its sample of the clock, plus 1, times 2**-20; exact in a float).
    ``jitter``: ms added to the time of the frames of these numbers (from 0, over all runs)
    before it is rounded, as a recorder's stamps can be off."""
    out = []
    for start, n in runs:
        for k in range(n):
            first = start * RATE // 1000 + k * SAMPLES  # the sample it is due at
            due = (first + 1 + np.arange(SAMPLES)) * 2.0**-20
            frame = av.AudioFrame.from_ndarray(due.astype(np.float32)[None, :], "flt", "mono")
            frame.sample_rate = RATE
            off = (jitter or {}).get(len(out), 0.0)
            frame.pts, frame.time_base = round(first * 1000 / RATE + off), Fraction(1, 1000)
            out.append(frame)
    return out


def _written(folder: Path, frames: list[av.AudioFrame], *, joins: tuple[tuple[float, float], ...]):
    """The samples and the track a writer makes of ``frames`` (of a stream copy that took out
    ``joins``: :func:`cutpoint.sound._joins`), each the frame its stand-in decoder gives for one
    packet."""
    codec = SimpleNamespace(name="aac", sample_rate=RATE, channels=1,
                            layout=av.AudioLayout("mono"),
                            decode=lambda packet: [packet.frame] if packet is not None else [])  # fmt: skip
    writer = sound._Writer(0, SimpleNamespace(index=1, codec_context=codec), folder, joins=joins)
    for f in frames:
        writer.feed(SimpleNamespace(pts=f.pts, time_base=f.time_base, frame=f), 0.0)
    writer.close()
    track = writer.finish(0.0)
    assert track.file is not None
    return np.fromfile(track.file, "<f4", offset=sound._HEADER), track


@pytest.mark.parametrize("early", [12, 30], ids=["under-a-frame", "over-a-frame"])
def test_after_a_join_of_a_stream_copy_the_sound_is_on_its_timestamps(tmp_path, early):
    """#2185: at a join of a recording read through its stream copy the sound's own gap was some
    ms off the picture's, and the copy's timestamps say so; a frame was moved to its place only
    when over 20 ms off, so less ran on into everything after the join: clips from the sound
    files were up to 20 ms off the picture. The sound after each join is now on its timestamps
    (late: silence of that length; early: that many samples dropped, also more than a frame),
    the offset never carried on; the clips get no ``sound_gap`` for such a gap. A stamp off by
    a few ms near a join (before it, or after it once it is placed) is no join: it runs on."""
    # 640 ms each; the second resumes 7 ms late, the third ``early`` ms (a frame: 21.3) early
    third = 1287 - early
    frames = _run_frames((0, 30), (647, 30), (third, 30), jitter={28: 2.5, 33: 3})

    data, track = _written(tmp_path, frames, joins=((0.64, 0.007), (1.287, -early / 1000)))

    half_ms = RATE // 2000  # the stamps' rounding: a frame is placed on its stamp, to the sample
    assert track.start_sample == 0
    assert len(data) == pytest.approx((third + 640) * RATE // 1000, abs=half_ms)
    sounding = np.flatnonzero(data)
    assert len(data) - len(sounding) == 7 * RATE // 1000  # the silence added, all of it
    due = np.rint(data[sounding] * 2.0**20) - 1
    assert np.abs(sounding - due).max() <= half_ms  # every sample on its timestamp
    (at, added), *dropped = [(round(t, 4), s) for t, s in track.gaps]
    assert (at, round(added, 4)) == (0.64, 0.007)
    assert {t for t, _ in dropped} == {1.287}
    assert sum(s for _, s in dropped) == pytest.approx(-early / 1000, abs=0.0005)
    end = len(data) / RATE
    files = sound.SoundFiles(tmp_path, 0.0, end, (track,))
    damaged, gaps = encode._troubles(sound.Clocked(files, 0.0), [0], 0.0, end)
    assert (damaged, gaps) == ((), ())


@pytest.mark.parametrize(
    ("runs", "jitter", "joins"),
    [
        (((0, 30), (640, 31)), None, ((0.64, 0.0),)),  # a copy's continuous run at a join
        (((0, 30), (647, 30), (1282, 30)), None, ()),  # another read: a few ms still runs on
        # a copy whose recorder stamps its sound off, within a run (away from its join)
        (((0, 400),), {k: (3, -3)[k // 4 % 2] for k in range(1, 400, 4)}, ((20.0, 0.0),)),
        (((0, 200),), {50: 3}, ((20.0, 0.0),)),
        (((0, 200),), {50: -3}, ((20.0, 0.0),)),
        (((0, 200),), {k: (1.5, -1.5)[k % 2] for k in range(200)}, ((20.0, 0.0),)),
        (((0, 200),), {k: (2, -2)[k % 2] for k in range(200)}, ((20.0, 0.0),)),
        # a join with no break in the sound: a stamp off soon after it, or right at it
        (((0, 30), (640, 30)), {35: 3}, ((0.64, 0.0),)),
        (((0, 30), (640, 30)), {30: 3}, ((0.64, 0.0),)),
    ],
    ids=[
        "copy-continuous",
        "other-read-breaks",
        "copy-jitter-3ms",
        "copy-one-late",
        "copy-one-early",
        "copy-alternating-1.5ms",
        "copy-alternating-2ms",
        "copy-join-without-a-break",
        "copy-join-without-a-break-stamp-off-at-it",
    ],
)
def test_sound_runs_on_where_the_break_rule_does_not_apply(tmp_path, runs, jitter, joins):
    """#2185: the timestamps of a continuous run (an MKV's, rounded to the millisecond, at a join
    or jittering away from one), and those of a read other than a stream copy's, leave the frames
    one after another as before: the file is the frames' samples in a row, nothing added or
    dropped."""
    frames = _run_frames(*runs, jitter=jitter)

    data, track = _written(tmp_path, frames, joins=joins)

    assert data.tobytes() == np.concatenate([f.to_ndarray()[0] for f in frames]).tobytes()
    assert (track.gaps, track.gap_count) == ((), 0)


JITTER = {
    "every-4th-3ms": {k: (3, -3)[k // 4 % 2] for k in range(1, 60, 4)},
    "one-late": {28: 3},
    "one-early": {27: -3},
    "alternating-1.5ms": {k: (1.5, -1.5)[k % 2] for k in range(60)},
    "alternating-2ms": {k: (2, -2)[k % 2] for k in range(60)},
}


@pytest.mark.parametrize("jitter", JITTER.values(), ids=JITTER.keys())
@pytest.mark.parametrize("gap", [7, -12], ids=["late", "early"])
def test_at_a_join_in_jittering_stamps_only_the_frame_after_it_moves(tmp_path, gap, jitter):
    """#2185: stamps of a copy that jitter before and after a join leave that join to the
    frame after it, on its stamp; every other frame runs on."""
    frames = _run_frames((0, 30), (640 + gap, 30), jitter=jitter)

    data, track = _written(tmp_path, frames, joins=((0.64, gap / 1000),))

    # the frame after the join as stamped, on the clock of the first one's stamp
    moved = round((frames[30].pts - frames[0].pts - 640) * RATE / 1000)
    samples = [f.to_ndarray()[0] for f in frames]
    head, tail = np.concatenate(samples[:30]), np.concatenate(samples[30:])
    expected = [head, np.zeros(moved, np.float32), tail] if moved > 0 else [head, tail[-moved:]]
    assert data.tobytes() == np.concatenate(expected).tobytes()
    start = frames[0].pts / 1000
    assert [(round(t - start, 4), round(s * RATE)) for t, s in track.gaps] == [(0.64, moved)]


def test_how_the_copy_moved_the_sound_at_a_join_carries_into_the_later_ones(tmp_path):
    """#2185: the map foresees a break of 7 ms at the first join, but the copy moved this sound
    by its own jump there (no break): its later stamps are 7 ms earlier than the map says, and
    the second join is found and placed there."""
    frames = _run_frames((0, 30), (640, 30), (1268, 30))  # the second join 12 ms early

    data, track = _written(tmp_path, frames, joins=((0.64, 0.007), (1.287, -0.012)))

    samples = np.concatenate([f.to_ndarray()[0] for f in frames])
    drop = 12 * RATE // 1000
    assert (
        data.tobytes()
        == np.concatenate([samples[: 60 * SAMPLES], samples[60 * SAMPLES + drop :]]).tobytes()
    )
    assert [(round(t, 4), round(s, 4)) for t, s in track.gaps] == [(1.28, -0.012)]


def _map(*streams: tuple[str, float, tuple[tuple[float, float], ...]]) -> timing.TimingMap:
    """A timing map of ``(kind, start, jumps as (before, after))`` streams; each ends at 1000."""
    return timing.TimingMap(
        tuple(
            timing.StreamTiming(n, kind, start, 1000.0, tuple(timing.Jump(*j) for j in jumps))
            for n, (kind, start, jumps) in enumerate(streams)
        )
    )


@pytest.mark.parametrize(
    ("known", "number", "joins"),
    [
        # two jumps ahead: the second on the clock less the first
        (_map(("video", 0, ((10, 30), (50, 80))), ("audio", 0, ((9.985, 30), (49.99, 80.005)))),
         0, ((9.985, 0.015), (29.99, 0.015))),
        # a jump back: the clock starts again
        (_map(("video", 0, ((100, 0),)), ("audio", 0, ((99.99, 0.004),))), 0, ((99.99, 0.014),)),
        # a jump that returns
        (_map(("video", 0, ((10, 1010), (1020, 20))),
              ("audio", 0, ((10.005, 1010), (1020.004, 20)))),
         0, ((10.005, -0.005), (20.004, -0.004))),
        # a track that starts after a join (W5, F7): the join before it is not its own
        (_map(("video", 0, ((10, 30), (50, 80))), ("audio", 0, ((9.99, 30), (50, 80))),
              ("audio", 35, ((50.01, 80),))),
         1, ((15.01, -0.01),)),
        (_map(("video", 0, ((100, 200), (300, 400))), ("audio", 205, ((299.91, 400),))),
         0, ((94.91, 0.09),)),
        # the picture has a jump the sound lacks: no join there, but the copy took it out
        (_map(("video", 0, ((10, 30), (50, 80))), ("audio", 0, ((50.01, 80),))),
         0, ((30.01, -0.01),)),
        # the sound has a jump the picture lacks (stamps that jump away and back): no join
        (_map(("video", 0, ((10, 30),)), ("audio", 0, ((5, 505), (505.5, 5.5), (9.99, 30)))),
         0, ((9.99, 0.01),)),
        # two joins 0.29 s apart
        (_map(("video", 0, ((10, 30), (30.29, 60))), ("audio", 0, ((10, 30.007), (30.3, 60)))),
         0, ((10, 0.007), (10.3, -0.01))),
        # no picture: the first sound that jumps stands for it; a track without jumps has none
        (_map(("audio", 0, ((10, 30),)), ("audio", 0, ((10.01, 30),))), 1, ((10.01, -0.01),)),
        (_map(("audio", 0, ((10, 30),)), ("audio", 0, ((10.01, 30),))), 0, ((10, 0.0),)),
        (_map(("video", 0, ((10, 30),)), ("audio", 0, ())), 0, ()),
        (None, 0, ()),
    ],
    ids=[
        "two-ahead",
        "back",
        "returns",
        "late-track",
        "late-track-ahead",
        "picture-only-jump",
        "sound-only-jumps",
        "joins-0.29s-apart",
        "no-picture-second",
        "no-picture-first",
        "no-sound-jump",
        "no-map",
    ],
)  # fmt: skip
def test_the_joins_of_a_stream_copy_from_the_timing_map(known, number, joins):
    """#2185: where each join is on a track's clock, from its first sample, with the break the
    copy leaves in its sound there."""
    found = sound._joins(known, number)
    assert [p for j in found for p in j] == pytest.approx([p for j in joins for p in j], abs=1e-9)
    assert len(found) == len(joins)


def test_the_files_of_a_stream_copy_are_made_again_once_and_no_others(tmp_path, monkeypatch):
    """#2185: files of a stream copy made before its sound after a join was placed are made
    again once, and its interrupted clips are not taken over; another recording keeps both."""
    a = make_recording(tmp_path / "a.ts", 4, [(0, None)], off=100)
    b = make_recording(tmp_path / "b.ts", 4, [(0, None)], off=0)
    src = join_parts(tmp_path / "joined.ts", a, b)
    tsrepair.prepare_sources([src])
    plain = make_recording(tmp_path / "plain.mkv", 4, [(0, None)])
    files = sound.ensure(src)
    assert files is not None and sound.ensure(plain) is not None
    ((join, _),) = sound._joins(timing.read(src), 0)  # on the sound's clock, from its start
    ((at, _),) = files.tracks[0].gaps  # where the sound after it was put on its place
    assert join == pytest.approx(at - files.tracks[0].start, abs=0.002)
    sidecar = _folder(src) / sound.SIDECAR
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    assert data["read"] == {"timeline": True, "size": data["read"]["size"], "joins": sound.JOINS}
    assert "joins" not in json.loads((_folder(plain) / sound.SIDECAR).read_text("utf-8"))["read"]
    old = {k: v for k, v in data["read"].items() if k != "joins"}
    cache.save_json(sidecar, {**data, "read": old})  # as the version before made them
    passes = []
    monkeypatch.setattr(sound, "_pass", lambda *a, real=sound._pass: passes.append(1) or real(*a))

    assert sound._load(src) == (None, "they were made by another version of Cutpoint")
    assert sound.ensure(src) is not None
    assert sound.ensure(src) is not None and sound.ensure(plain) is not None
    assert len(passes) == 1
    fmt = OutputFormat(1280, 720, 30)
    keys = [clipresume.clip_key(s, 0, 2, fmt, False, None, 0.25, "", None) for s in (src, plain)]
    monkeypatch.setattr(sound, "JOINS", sound.JOINS + 1)
    again = [clipresume.clip_key(s, 0, 2, fmt, False, None, 0.25, "", None) for s in (src, plain)]
    assert again[0] != keys[0] and again[1] == keys[1]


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
    assert held.wait(10), "the other run never took the lock"
    t0 = time.monotonic()  # before the timer starts: the release comes 0.5 s after t0 or later
    threading.Timer(0.5, release.set).start()
    files = sound.ensure(src)
    elapsed = time.monotonic() - t0  # ensure's own wait, before the join (which waits too)
    assert release.is_set(), "ensure returned while the other run held the lock"
    thread.join()

    assert files is not None
    assert elapsed >= 0.4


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
    good = make_recording(tmp_path / "good.mkv", 4, [(0, None), (0, None)], bframes=False)
    src = remux(good, tmp_path / "a.mkv", zero=2)  # the second track: its bytes zeroed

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
    good = make_recording(tmp_path / "good.mkv", 4, [(0, None), (0, None)], bframes=False)
    src = remux(good, tmp_path / "a.mkv", drop=2)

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


def _mp4(out: Path, *args: str, audio: str = "") -> Path:
    """A 20 s MP4/MOV (the suffix of ``out``) of a picture with a keyframe every second and a
    440 Hz AAC track; ``audio``: filters on the sound (e.g. an ``aselect`` that drops packets,
    their timestamps keeping the hole); ``args``: more output options."""
    cmd = [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
           "testsrc=size=128x96:rate=10:duration=20", "-f", "lavfi", "-i",
           "sine=frequency=440:sample_rate=16000:duration=20"]  # fmt: skip
    if audio:
        cmd += ["-filter_complex", f"[1:a]{audio}[a]", "-map", "0:v", "-map", "[a]"]
    cmd += ["-c:v", "libx264", "-g", "10", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "32k"]
    subprocess.run([*cmd, *args, str(out)], check=True)
    return out


def _made(src: Path) -> tuple[dict[str, bytes], dict, dict]:
    """The track files, sidecar and timing map :func:`sound.ensure` makes of ``src``."""
    files = sound.ensure(src)
    assert files is not None
    side = json.loads((_folder(src) / sound.SIDECAR).read_text(encoding="utf-8"))
    side.pop("folder", None)
    found = json.loads((_folder(src).parent / timing.MAP_FILE).read_text(encoding="utf-8"))
    return {f.name: f.read_bytes() for f in sorted(_folder(src).glob("track-*.wav"))}, side, found


@pytest.mark.parametrize(
    ("name", "args", "audio"),
    [
        ("a.mp4", (), ""),
        ("faststart.mp4", ("-movflags", "+faststart"), ""),
        ("a.mov", ("-timecode", "01:00:00:00"), ""),  # with a timecode (data) track
        ("late.mp4", (), "adelay=500"),
        ("dropout.mp4", (), "aselect='lt(t,5)+gte(t,8)'"),  # 3 s without sound packets
        # PCM: an index entry per piece of a chunk, while the stream counts samples (#2040 F1)
        ("pcm.mov", ("-c:a", "pcm_s16le"), ""),
        ("pcm-be.mp4", ("-c:a", "pcm_s16be"), ""),
        ("prores.mov", ("-c:v", "prores_ks", "-c:a", "pcm_s24le"), ""),
    ],
)
def test_an_mp4_leaves_its_pictures_unread_and_its_files_are_those_of_a_full_read(
    tmp_path, monkeypatch, name, args, audio
):
    """The picture's timing comes from the index and its first and last groups of pictures; the
    files, the sidecar and the timing map are those of the pass that reads every packet."""
    src = _mp4(tmp_path / name, *args, audio=audio)
    whole = shutil.copy(src, tmp_path / f"whole-{name}")
    taken = []
    real = timing.from_index
    monkeypatch.setattr(timing, "from_index", lambda p, m: taken.append(real(p, m)) or taken[-1])
    fast = _made(src)
    monkeypatch.setattr(timing, "from_index", lambda p, m: (None, "forced"))

    assert taken[0][0] is not None, taken[0][1]
    assert fast == _made(Path(whole))
    if audio.startswith("aselect"):
        (t,) = fast[1]["tracks"]
        assert t["gaps"][0][1] == pytest.approx(3, abs=0.1)


def test_the_pictures_of_an_mp4_are_not_read_past_their_first_and_last_group(tmp_path, monkeypatch):
    """PR #2040: the one pass read every packet of an MP4, so the whole file (910 of 910 MB of
    an action-cam recording) where ffmpeg's -vn reads the sound chunks only (159 MB). Of 200
    pictures, the pass sees at most those PyAV reads when it opens the file, and only the first
    and the last group of 10 are read for the picture's timing."""
    src = _mp4(tmp_path / "a.mp4")
    walked: list[str] = []
    real_walk, real_read = timing.walk, timing._Ends.read

    def walk(media):
        packets = real_walk(media)
        while True:
            try:
                packet, offset = next(packets)
            except StopIteration as done:
                return done.value
            if packet.size:
                walked.append(packet.stream.type)
            yield packet, offset

    ends: list[int] = []

    def read(self, packets, *a, **k):
        def counted():
            for p in packets:
                ends.append(1)
                yield p

        return real_read(self, counted(), *a, **k)

    monkeypatch.setattr(timing, "walk", walk)
    monkeypatch.setattr(timing._Ends, "read", read)

    assert sound.ensure(src) is not None
    assert walked.count("audio") > 300
    assert walked.count("video") <= 20
    # each read takes one packet more than it keeps; a seek may land a group early
    assert len(ends) <= 3 * 10 + 2


@pytest.mark.parametrize(
    ("name", "args", "audio", "why"),
    [
        ("frag.mp4", ("-movflags", "frag_keyframe+empty_moov"), "", "entries for"),
        ("a.mkv", (), "", "(matroska,webm) is read whole"),
        ("a.ts", (), "", "(mpegts) is read whole"),
        ("dropout.mp4", (), "aselect='lt(t,5)+gte(t,17)'", "a gap of over 10 s"),  # 12 s
    ],
)
def test_a_file_the_index_cannot_stand_for_is_read_whole(tmp_path, name, args, audio, why):
    src = _mp4(tmp_path / name, *args, audio=audio)
    with av.open(str(src)) as media:
        found, reason = timing.from_index(src, media)

    assert found is None
    assert why in reason


def test_a_cut_an_edited_or_a_large_group_of_pictures_is_read_whole(tmp_path, monkeypatch):
    """An MP4 cut short (its index points past its end), one whose edit list starts within a
    group of pictures (the pictures before are packets the full pass reads, marked to be
    dropped), and first and last groups of pictures over the size allowed."""
    src = _mp4(tmp_path / "a.mp4", "-movflags", "+faststart")
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(src.read_bytes()[: src.stat().st_size * 95 // 100])
    edited = tmp_path / "edited.mp4"
    subprocess.run([find_tool("ffmpeg"), "-v", "error", "-ss", "1.5", "-i", str(src),
                    "-c", "copy", str(edited)], check=True)  # fmt: skip

    def why(path: Path) -> str:
        with av.open(str(path)) as media:
            found, reason = timing.from_index(path, media)
        assert found is None
        return reason

    assert "past the end of the file" in why(cut)
    assert "leaves pictures out" in why(edited)
    monkeypatch.setattr(timing, "ENDS_BYTES", 1000)
    monkeypatch.setattr(timing, "ENDS_SHARE", 0.0)
    assert "groups of pictures are over" in why(src)


def test_a_failure_to_read_the_index_reads_every_packet(tmp_path, monkeypatch, caplog):
    """The index is only a shortcut: an unexpected error in it (a PyAV without
    ``index_entries``, say) gives the files of the full read, with a debug line saying why."""
    src = _mp4(tmp_path / "a.mp4")
    whole = shutil.copy(src, tmp_path / "whole.mp4")

    def fail(path, media):
        raise AttributeError("'Stream' object has no attribute 'index_entries'")

    monkeypatch.setattr(timing, "from_index", fail)
    caplog.set_level("DEBUG", logger="cutpoint.sound")
    failed = _made(src)
    monkeypatch.setattr(timing, "from_index", lambda p, m: (None, "forced"))

    assert "the index could not be read (AttributeError" in caplog.text
    assert failed == _made(Path(whole))


def _planar_frame(fmt: str, layout: str, samples: int = 16) -> av.AudioFrame:
    """A planar frame of ``samples`` per channel, channel ``c``'s sample ``n`` = ``c + n / 100``
    (as the format holds it), the planes written one by one (``frame.planes`` fails from 8)."""
    frame = av.AudioFrame(format=fmt, layout=layout, samples=samples)
    dtype = np.dtype(format_dtypes[fmt])
    for c in range(frame.layout.nb_channels):
        plane = AudioPlane(frame, c)
        values = (c + np.arange(samples) / 100) * (1 if dtype.kind == "f" else 10)
        plane.update(values.astype(dtype).tobytes().ljust(plane.buffer_size, b"\0"))
    return frame


@pytest.mark.parametrize("fmt", ["fltp", "s16p", "s32p", "dblp", "u8p"])
@pytest.mark.parametrize("layout", ["stereo", "5.1"])
def test_a_planar_frame_of_up_to_7_channels_reads_as_before(layout, fmt):
    """Nothing changes below 8 channels: the samples are those of ``frame.to_ndarray()``."""
    frame = _planar_frame(fmt, layout)
    plain = frame.to_ndarray().T
    name = frame.format.packed.name
    want = (
        (plain.astype(np.float32) - 128.0) / 128.0
        if name == "u8"
        else (plain / sound._SCALE[name]).astype(np.float32)
        if name in sound._SCALE
        else plain.astype(np.float32)
    )
    got = sound._samples(frame)

    assert got.dtype == np.float32
    assert got.tobytes() == want.tobytes()


@pytest.mark.parametrize(("layout", "channels"), [("7.1", 8), ("hexadecagonal", 16)])
def test_a_planar_frame_of_8_or_more_channels_is_read_plane_by_plane(layout, channels):
    """PyAV counts a frame's planes up to an empty slot of libav's array of 8 pointers: with 8
    channels there is none, so ``to_ndarray()`` raised "plane index 8 out of range for 8 planes"
    and a recording with a 7.1 track got no sound files (analysis fell back to ffmpeg)."""
    got = sound._samples(_planar_frame("fltp", layout))

    assert got.shape == (16, channels)
    want = np.arange(channels)[None, :] + np.arange(16)[:, None] / 100
    assert np.array_equal(got, want.astype(np.float32))


PITCHES = (300, 450, 600, 100, 900, 1050, 1200, 1350)  # Hz; the LFE one low as AAC keeps it


def _eight_channels(tmp_path: Path, layout: str = "7.1") -> Path:
    """A 6 s MP4 with a 7.1 AAC track, each channel a tone of its own pitch (``PITCHES``)."""
    tones = "|".join(f"0.1*sin(2*PI*{hz}*t)" for hz in PITCHES)
    out = tmp_path / "a.mp4"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
         "testsrc2=s=320x180:r=30:d=6", "-f", "lavfi", "-i",
         f"aevalsrc='{tones}':s=48000:d=6:c={layout}",
         "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-b:a", "384k", str(out)],
        check=True, timeout=120,
    )  # fmt: skip
    return out


def test_a_track_of_8_channels_gets_its_sound_file(tmp_path):
    """A 7.1 AAC track (OBS's) got no sound file: PyAV could not read an 8-channel planar frame
    ("plane index 8 out of range for 8 planes") and the analysis read the whole recording with
    ffmpeg. Its file now holds the decoder's samples, channel for channel, and a 7.1 WAV header."""
    src = _eight_channels(tmp_path)

    files = sound.ensure(src)

    assert files is not None
    (track,) = files.tracks
    assert (track.channels, track.layout) == (8, "7.1")
    assert track.file is not None
    raw = track.file.read_bytes()[: sound._HEADER]
    fmt = raw.index(b"fmt ") + 8  # the format chunk: tag, channels, rate, ..., mask at 20
    assert struct.unpack_from("<HI", raw, fmt + 2) == (8, 48000)
    assert struct.unpack_from("<I", raw, fmt + 20) == (0x63F,)  # FL FR FC LFE BL BR SL SR
    ours = np.fromfile(track.file, "<f4", offset=sound._HEADER).reshape(-1, 8)
    resampler = av.AudioResampler(format="flt", layout="7.1", rate=48000)
    theirs = []
    with av.open(str(src)) as media:
        for frame in media.decode(audio=0):
            theirs += [f.to_ndarray().reshape(-1, 8) for f in resampler.resample(frame)]
    theirs = np.concatenate(theirs)
    n = min(len(ours), len(theirs))
    assert n > 5 * 48000
    assert np.array_equal(ours[:n], theirs[:n])
    assert [round(_pitch(ours[:, c], 48000)) for c in range(8)] == list(PITCHES)  # in order


def test_a_decode_that_raises_a_value_error_makes_no_files_and_warns(tmp_path, monkeypatch, caplog):
    """``ensure`` promised None and a WARNING when the files cannot be made, but a ValueError of
    the decoding (PyAV's "plane index 8 out of range") escaped it."""
    src = make_recording(tmp_path / "a.mkv", 4, [(0, None)])

    def broken(frame):
        raise ValueError("plane index 8 out of range for 8 planes")

    monkeypatch.setattr(sound, "_samples", broken)

    assert sound.ensure(src) is None
    assert "a.mkv: no sound files made (ValueError: plane index 8 out of range" in caplog.text
    assert sound.load(src) is None
    assert not list(_folder(src).glob("*.tmp*"))
    assert not _folder(src).exists()
