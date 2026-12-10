"""#1634: ``analyze --recover`` of a file cut off mid-way, where the resume point has no data."""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import StubTranscriber, needs_ffmpeg, write
from cutpoint import analyze, cache, jsonout
from cutpoint.ffmpeg_utils import MediaInfo, find_tool, read_window_ok
from cutpoint.styles import get_style


@pytest.fixture
def cut_off(tmp_path) -> Path:
    """A 30 s testsrc+sine mp4 (index first, ``+faststart``) cut to 40% of its bytes: the index
    lists samples past the cut, so ffmpeg reads to the end of the data without a message."""
    full = tmp_path / "full.mp4"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
         "testsrc=size=160x120:rate=10:duration=30", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=48000:duration=30", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", "-shortest",
         str(full)],
        check=True,
    )  # fmt: skip
    data = full.read_bytes()
    out = tmp_path / "videos" / "cut.mp4"
    out.parent.mkdir()
    out.write_bytes(data[: int(len(data) * 0.4)])
    return out


@needs_ffmpeg
def test_a_spot_past_the_data_of_a_cut_off_file_is_not_readable(cut_off):
    assert read_window_ok(cut_off, 2.0) is True
    assert read_window_ok(cut_off, 25.0) is False
    assert analyze.find_resume_point(cut_off, fail_t=10.0, duration=30.0) is None


@needs_ffmpeg
def test_a_recovered_part_without_audio_is_skipped_not_a_crash(
    home, cut_off, tmp_path, monkeypatch, caplog
):
    """Guard alone: a probe that wrongly says readable still leaves an empty part, which
    ``analyze_source`` skips instead of failing on its loudness."""
    monkeypatch.setattr(analyze, "Transcriber", StubTranscriber)
    caplog.set_level("WARNING")
    res = analyze.analyze_source(
        cut_off, get_style("funny"), StubTranscriber(), False, None, {}, offset=25.0, recover=True
    )
    assert res.signals is None
    assert res.duration == 0
    assert "nothing readable from" in caplog.text


@pytest.fixture
def recovering(home, tmp_path, monkeypatch):
    """A copy of test_analyze's ``recovering``: ``analyze.analyze(recover=True)`` of one source
    with ``analyze_source`` faked; the first part reports ``state.record``, the recovered part
    (resume point 136) is empty (no signals)."""
    video = write(tmp_path / "videos" / "a.mp4")
    proj = tmp_path / "proj"
    state = SimpleNamespace(video=video, proj=proj, seen=[], record={})

    def fake_source(src, style, tr, use_scenes, max_cand, timings, offset=0.0, **kw):
        state.seen.append(offset)
        info = MediaInfo(
            src, 300.0, 300.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None
        )
        if offset:
            return analyze.SourceResult(src, info, offset, 0.0, [], [], None, None)
        n = 3000
        ps = analyze.PartSignals(n, {"loudness": np.zeros(n)}, [], [], [], [], [])
        return analyze.SourceResult(src, info, 0.0, 300.0, [], [], dict(state.record), ps)

    monkeypatch.setattr(analyze, "Transcriber", StubTranscriber)
    monkeypatch.setattr(analyze, "analyze_source", fake_source)
    monkeypatch.setattr(analyze, "read_window_ok", lambda src, t: t >= 133.0)
    monkeypatch.setattr(analyze, "has_telemetry", lambda src, timeout=60: False)
    state.go = lambda: analyze.analyze(
        video, get_style("funny"), proj, recover=True, use_scenes=False, layers=False
    )
    return state


def test_an_empty_recovered_part_is_dropped_and_the_run_says_it_could_not_recover(recovering):
    recovering.record = {"failure_time": 100.0, "source": "a.mp4"}
    with jsonout.run("analyze") as result:
        recovering.go()  # does not raise
    assert recovering.seen == [0.0, 136.0]
    (path,) = recovering.proj.parent.rglob(analyze.READ_ERRORS_FILE)
    rec = json.loads(path.read_text())
    assert rec["resumed_at"] is None
    assert rec["unreadable_until"] is None
    assert "lost_s" not in rec
    (warning,) = [w for w in result.warnings if w["code"] == "read_stopped_early"]
    assert "could not recover" in warning["message"]
    assert "resumed at" not in warning["message"]
    assert cache.load_json(path) == rec
