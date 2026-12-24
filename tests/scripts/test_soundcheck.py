"""``scripts/soundcheck.py`` (#1978 step 2): the report comparing a recording's sound files with
the current readers."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from _tsmedia import make_recording
from conftest import ffmpeg_found, load_script
from cutpoint import ffmpeg_utils
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import find_tool

pytestmark = pytest.mark.script
soundcheck = load_script("soundcheck")
SR = soundcheck.SR


def _reader(x: np.ndarray):
    def read(t0: float, t1: float) -> np.ndarray:
        out = np.zeros(round((t1 - t0) * SR), np.float32)
        first = round(t0 * SR)
        lo, hi = max(first, 0), min(first + len(out), len(x))
        if hi > lo:
            out[lo - first : hi - first] = x[lo:hi]
        return out

    return read


def test_compare_finds_how_late_the_reader_has_the_sound():
    rng = np.random.default_rng(7)
    ours = (rng.standard_normal(6 * SR) * 0.1).astype(np.float32)
    ours[4 * SR :] = 0  # silent from 4 s
    theirs = np.concatenate([np.zeros(480, np.float32), ours[:-480]])  # 30 ms later

    found = soundcheck.compare(_reader(ours), _reader(theirs), 0.0, 6.0)

    assert found["offset_ms"] == pytest.approx(30, abs=0.1)
    assert found["residual_db"] < -60
    assert found["mismatch_s"] == 0
    assert found["end_ms"] == pytest.approx(0, abs=100)


def test_compare_lists_sound_the_other_lacks():
    rng = np.random.default_rng(8)
    ours = (rng.standard_normal(6 * SR) * 0.1).astype(np.float32)
    theirs = ours.copy()
    theirs[2 * SR : 3 * SR] = 0  # a second lost

    found = soundcheck.compare(_reader(ours), _reader(theirs), 0.0, 6.0)

    assert found["offset_ms"] == 0
    assert found["mismatch"] == [[2.0, 3.0]]
    assert not soundcheck._ok(found)


@pytest.mark.ffmpeg
@pytest.mark.skipif(not ffmpeg_found(), reason="ffmpeg not found")
@pytest.mark.parametrize("ext", ["mkv", "mp4"])
def test_the_report_of_a_recording_with_one_whole_track(tmp_path, ext, capsys):
    src = make_recording(tmp_path / f"a.{ext}", 4, [(0, None)])

    code = soundcheck.main([str(src), "--json"])
    report = json.loads(capsys.readouterr().out)

    assert set(report) >= {"file", "container", "versions", "probe", "sound", "rows", "verdict",
                           "origin_vs_fstart_ms", "plays_vs_probed_s"}  # fmt: skip
    assert set(report["versions"]) == {"ffmpeg", "pyav", "pyav_ffmpeg", "libav"}
    assert report["sound"]["error"] is None
    assert report["plays_vs_probed_s"] == pytest.approx(0, abs=0.1)
    steps = {r["step"] for r in report["rows"]}
    assert steps == {"extract_tracks", "extract_audio", "analysis", "decode_pcm",
                     "read_pcm_window", "decode_tracks"}  # fmt: skip
    (made,) = [r for r in report["rows"] if r["step"] == "analysis"]
    assert made["residual_db"] <= soundcheck.RESIDUAL_OK_DB  # #1978: the WAV is the files' sum
    assert all(r["error"] is None and r["wall_s"] > 0 for r in report["rows"])
    (whole,) = [r for r in report["rows"] if r["step"] == "extract_tracks"]
    assert whole["offset_ms"] == pytest.approx(0, abs=1)
    assert whole["start_ms"] == pytest.approx(0, abs=100)
    assert whole["end_ms"] == pytest.approx(0, abs=100)
    assert code == (0 if report["verdict"] == "agree" else 1)


@pytest.mark.ffmpeg
@pytest.mark.skipif(not ffmpeg_found(), reason="ffmpeg not found")
def test_a_window_is_compared_where_the_reader_read_it(tmp_path):
    # 133 pictures at 30 fps: 1/4 and 1/2 of 4.4333 s are not a whole ms (the readers seek to
    # one), 3/4 is 3.325 s, half-way between two samples at 44.1 kHz; white noise, sample-exact
    src = tmp_path / "noise.mov"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
         "testsrc=size=128x96:rate=30:duration=4.4333334", "-f", "lavfi", "-i",
         "anoisesrc=r=44100:a=0.3:d=4.4333334:seed=3", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "pcm_s16le", str(src)],
        check=True,
    )  # fmt: skip

    report = soundcheck.check(src)

    windows = [r for r in report["rows"] if r["length_s"] == soundcheck.WINDOW_S]
    assert {r["step"] for r in windows} == {"decode_pcm", "read_pcm_window", "decode_tracks"}
    assert [(r["step"], r["t0"], r["offset_ms"]) for r in windows if r["offset_ms"]] == []
    assert all(r["residual_db"] <= -40 for r in windows), windows


def test_the_text_report_has_a_row_per_comparison():
    report = {
        "file": "a.ts",
        "container": "mpegts",
        "versions": {"ffmpeg": "6.1.1", "pyav": "19", "pyav_ffmpeg": "9.0.2", "libav": {}},
        "probe": {"duration": 4.0, "fstart": 1.4, "tracks": 1},
        "sound": {"wall_s": 0.2, "peak_mb": 50.0, "error": None, "plays_s": 4.0, "tracks": []},
        "origin_vs_fstart_ms": 0.0,
        "rows": [{"step": "extract_tracks", "track": 0, "t0": 0.0, "offset_ms": 0.0}],
        "verdict": "agree",
    }

    out = soundcheck.text(report)

    assert "extract_tracks" in out.splitlines()[-2]
    assert out.endswith("verdict: agree")


def test_a_file_ffprobe_cannot_read_is_reported_not_raised(tmp_path, monkeypatch, capsys):
    """#1978 (Windows measurements of PR #2040): a truncated MP4 whose moov atom is lost: the
    report says it is unreadable, in text and JSON, and the exit code is not 0."""

    def broken(_path):
        raise FFmpegError("ffprobe failed on a.mp4: moov atom not found")

    monkeypatch.setattr(ffmpeg_utils, "probe", broken)
    src = tmp_path / "a.mp4"
    src.write_bytes(bytes(100))

    assert soundcheck.main([str(src), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "unreadable"
    assert "moov atom not found" in report["error"]
    assert soundcheck.main([str(src)]) == 1
    assert "verdict: unreadable" in capsys.readouterr().out


def test_the_level_is_the_rms_and_a_poor_fit_marks_the_gain():
    """#1978 (Windows measurements of PR #2040): sound locally off by a few ms lowers the
    least-squares fit, not the loudness: ``level_db`` stays about 0 and ``gain_ok`` is false."""
    sr = soundcheck.SR
    t = np.arange(40 * sr) / sr
    ours = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    theirs = ours.copy()
    for k in range(0, 40, 2):  # every other second a quarter period late (a local offset)
        lo, hi = k * sr, (k + 1) * sr
        theirs[lo:hi] = 0.3 * np.sin(2 * np.pi * 1000 * (t[lo:hi] - 0.00025))

    def reader(x):
        def read(t0, t1):
            n = round((t1 - t0) * sr)
            out = np.zeros(n, np.float32)
            first = round(t0 * sr)
            a, b = max(first, 0), min(first + n, len(x))
            if b > a:
                out[a - first : b - first] = x[a:b]
            return out

        return read

    row = soundcheck.compare(reader(ours), reader(theirs), 0.0, 40.0)

    assert row["level_db"] == pytest.approx(0, abs=0.05)
    assert row["gain_ok"] is False
    same = soundcheck.compare(reader(ours), reader(ours), 0.0, 40.0)
    assert same["gain_ok"] is True and same["level_db"] == pytest.approx(0, abs=1e-3)
