"""A track of an MKV or MPEG-TS/PS that starts after the part of the file ffprobe reads is reported
to start with the others: its first packet tells the true start, so the analysis audio and the
preview made before #1724 are made again (#1878)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from conftest import media_info, needs_ffmpeg
from cutpoint import analyze, cache, ffmpeg_utils
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import find_tool, probe, track_starts
from cutpoint.ui import media as ui_media

MKV, TS, MP4 = "matroska,webm", "mpegts", "mov,mp4,m4a,3gp,3g2,mj2"
LATE = {"mkv": 5.5, "ts": 8.0, "mpg": 9.0, "mp4": 5.5}


def _late_file(out: Path, late: float) -> Path:
    """A 10 s file with two audio tracks, the second starting ``late`` s after the first."""
    mpg = out.suffix == ".mpg"
    codecs = (
        ["-c:v", "mpeg2video", "-c:a", "mp2"]
        if mpg
        else ["-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac"]
    )
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-y",
         "-f", "lavfi", "-i", "testsrc=d=10:r=25:s=64x48",
         "-f", "lavfi", "-i", "sine=f=300:d=10:sample_rate=48000",
         "-itsoffset", str(late),
         "-f", "lavfi", "-i", f"sine=f=1000:d={10 - late}:sample_rate=48000",
         "-map", "0:v", "-map", "1:a", "-map", "2:a",
         *codecs, "-pix_fmt", "yuv420p", str(out)],
        check=True,
    )  # fmt: skip
    return out


@pytest.fixture(scope="module")
def late(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("late-start-media")
    return {fmt: _late_file(d / f"late.{fmt}", s) for fmt, s in LATE.items()}


@pytest.fixture
def reads(monkeypatch) -> list[str | None]:
    """The ``-select_streams`` of each packet read, which still runs."""
    seen: list[str | None] = []
    real = ffmpeg_utils.ffprobe_json

    def spy(path, **kw):
        if "packet" in (kw.get("entries") or ""):
            seen.append(kw.get("streams"))
        return real(path, **kw)

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", spy)
    return seen


def _fake_packets(monkeypatch, first: dict[str, str | Exception | None]) -> list[str]:
    """Answer packet reads from ``first`` (stream -> pts_time, None: no packet); the streams read."""
    seen: list[str] = []

    def fake(_path, *, streams, options, timeout, **_kw):
        assert options == ("-read_intervals", "%+#1")  # one packet, never the whole track
        assert timeout is not None and timeout <= ffmpeg_utils.TRACK_STARTS_TIMEOUT_S
        seen.append(streams)
        got = first[streams]
        if isinstance(got, Exception):
            raise got
        return {"packets": [{"pts_time": got}] if got is not None else []}

    monkeypatch.setattr(ffmpeg_utils, "ffprobe_json", fake)
    return seen


def _info(container: str = MKV, starts: tuple[float, ...] = (0.0, 0.0), **over):
    return media_info(
        Path("a.mkv"), 25.0, container=container, audio_streams=len(starts), astarts=starts, **over
    )


def _cache(cdir: Path, version: int) -> None:
    """The folder of an earlier run: its analysis WAV marked with ``version``."""
    cdir.mkdir()
    (cdir / "audio16k.wav").write_bytes(b"old")
    (cdir / "transcript-small.json").write_text("x", encoding="utf-8")
    cache.save_json(cdir / analyze.CLOCK_FILE, {"version": version})


# --- real files ---------------------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("fmt", ["mkv", "ts", "mpg"])
def test_offset_lost_sees_a_track_ffprobe_reports_with_the_others(late, fmt):
    assert analyze._offset_lost(probe(late[fmt]), 0.0, None) == pytest.approx(LATE[fmt], abs=0.1)


@needs_ffmpeg
@pytest.mark.parametrize("fmt", ["mkv", "ts", "mpg"])
def test_the_preview_of_a_late_track_gets_a_new_key_read_once(late, reads, fmt):
    media = ui_media.Media()
    key = media.key(late[fmt])
    assert key
    media.info(late[fmt], key)

    assert media._proxy_key(key) != key
    asked = len(reads)
    for _ in range(3):  # what a page asks: the answer is remembered
        media.info(late[fmt], key)
        media._proxy_key(key)
    assert len(reads) == asked <= 2


@needs_ffmpeg
def test_an_mp4_with_a_late_track_is_not_read(late, reads):
    info = probe(late["mp4"])
    assert analyze._offset_lost(info, 0.0, None) == pytest.approx(LATE["mp4"], abs=0.1)
    assert track_starts(info) == (info.astarts, True)
    assert reads == []


@needs_ffmpeg
@pytest.mark.parametrize("version", [2, 3])
def test_the_old_wav_is_made_again_once_then_reused(late, tmp_path, reads, version):
    src, cdir = late["mkv"], tmp_path / "cdir"
    info = probe(src)
    _cache(cdir, version)

    analyze._audio_clock(src, info, 0.0, cdir)
    assert list(cdir.iterdir()) == []

    (cdir / "audio16k.wav").write_bytes(b"new")  # the extract that follows
    analyze._write_clock(cdir)
    reads.clear()
    analyze._audio_clock(src, info, 0.0, cdir)
    assert (cdir / "audio16k.wav").read_bytes() == b"new"
    assert reads == []


# --- which files are read -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("info", "tracks"),
    [
        (_info(MP4), None),
        (_info("avi"), None),
        (_info(MKV, (0.0,)), None),
        (_info(MKV, ()), None),
        (_info(TS), (1,)),  # one track mixed
    ],
)
def test_other_files_cost_no_read_and_keep_their_caches(monkeypatch, tmp_path, info, tracks):
    seen = _fake_packets(monkeypatch, {})
    cdir = tmp_path / "cdir"
    _cache(cdir, 3)

    analyze._audio_clock(Path("a.mkv"), info, 0.0, cdir, tracks)

    assert seen == []
    assert (cdir / "audio16k.wav").exists() and (cdir / "transcript-small.json").exists()
    assert cache.load_json(cdir / analyze.CLOCK_FILE) == {"version": analyze.CLOCK_VERSION}


@pytest.mark.parametrize("container", [MP4, MKV, TS])
def test_a_version_3_wav_with_a_reported_delay_was_judged_right(monkeypatch, tmp_path, container):
    """Version 3 made the WAV of a reported later track again already: the bump keeps it."""
    seen = _fake_packets(monkeypatch, {})
    cdir = tmp_path / "cdir"
    _cache(cdir, 3)

    analyze._audio_clock(Path("a.mkv"), _info(container, (0.0, 3.0)), 0.0, cdir)

    assert seen == []
    assert (cdir / "audio16k.wav").exists()


def test_only_the_mixed_tracks_reported_with_the_first_are_read(monkeypatch):
    seen = _fake_packets(monkeypatch, {"a:0": "1.4", "a:3": "9.4"})
    info = _info(TS, (0.0, 0.0, 2.0, 0.0), fstart=1.4)

    starts, complete = track_starts(info, (0, 2, 3))
    assert starts == pytest.approx((0.0, 0.0, 2.0, 8.0)) and complete
    assert seen == ["a:0", "a:3"]


def test_tracks_that_all_start_late_are_not_apart(monkeypatch):
    _fake_packets(monkeypatch, {"a:0": "8.0", "a:1": "8.02"})
    assert analyze._offset_lost(_info(), 0.0, None) == 0.0


# --- a read that fails --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "err", [FFmpegError("ffprobe timed out after 5s on a.mkv"), OSError("gone")]
)
def test_a_failed_read_falls_back_to_the_reported_start(monkeypatch, tmp_path, caplog, err):
    _fake_packets(monkeypatch, {"a:0": "0.0", "a:1": err})
    cdir = tmp_path / "cdir"
    _cache(cdir, 2)

    analyze._audio_clock(Path("a.mkv"), _info(), 0.0, cdir)

    assert (cdir / "audio16k.wav").exists()
    assert "could not read where audio track 2 starts" in caplog.text
    monkeypatch.setattr(ui_media, "probe", lambda _path: _info())
    media = ui_media.Media()
    assert media.info(tmp_path / "a.mkv", "k") is not None
    assert media._proxy_key("k") == "k"


def test_a_failed_read_does_not_make_the_other_track_look_apart(monkeypatch):
    _fake_packets(monkeypatch, {"a:0": "8.0", "a:1": FFmpegError("timed out")})
    assert not analyze._offset_lost(_info(), 0.0, None)


def test_a_failed_read_is_tried_again_by_the_next_run(monkeypatch, tmp_path):
    """The old WAV stays in use, unmarked, with its transcript, however often the read fails
    (one try per run); a later good read has it made again."""
    cdir = tmp_path / "cdir"
    _cache(cdir, 3)
    before = {f.name: f.read_bytes() for f in cdir.iterdir()}
    for _ in range(2):
        seen = _fake_packets(monkeypatch, {"a:0": FFmpegError("timed out")})
        analyze._audio_clock(Path("a.mkv"), _info(), 0.0, cdir)
        assert seen == ["a:0"]
        assert {f.name: f.read_bytes() for f in cdir.iterdir()} == before

    _fake_packets(monkeypatch, {"a:0": "0.0", "a:1": "5.5"})
    analyze._audio_clock(Path("a.mkv"), _info(), 0.0, cdir)
    assert list(cdir.iterdir()) == []


def test_a_late_track_is_enough_when_another_cannot_be_read(monkeypatch):
    _fake_packets(monkeypatch, {"a:0": "0.0", "a:1": "5.5", "a:2": FFmpegError("timed out")})
    assert analyze._offset_lost(_info(starts=(0.0, 0.0, 0.0)), 0.0, None) == 5.5


def test_a_track_without_packets_does_not_hide_a_late_one(monkeypatch):
    _fake_packets(monkeypatch, {"a:0": "0.0", "a:1": None, "a:2": "5.5"})
    assert track_starts(_info(starts=(0.0, 0.0, 0.0))) == ((0.0, 0.0, 5.5), True)


@needs_ffmpeg
def test_a_read_past_the_limit_is_stopped(late, monkeypatch, caplog):
    monkeypatch.setattr(ffmpeg_utils, "TRACK_STARTS_TIMEOUT_S", 0.0)
    info = probe(late["mkv"])

    assert track_starts(info) == (info.astarts, False)
    assert "timed out" in caplog.text


# --- the preview is reused after a restart ------------------------------------------------------


@pytest.mark.parametrize("probed", [False, True])
@pytest.mark.parametrize("read_fails", [False, True])
def test_the_new_preview_survives_the_next_runs_cleanup(monkeypatch, tmp_path, read_fails, probed):
    """The cleanup of a later run must not take the preview of a late-track source, named by the
    key with the mark, for a leftover: not when it has not probed the source yet, nor when the
    read of the tracks' starts fails in that run."""
    _fake_packets(monkeypatch, {"a:0": "0.0", "a:1": "5.5"})
    monkeypatch.setattr(ui_media, "probe", lambda _path: _info())
    src = tmp_path / "a.mkv"
    src.write_bytes(b"x")
    first = ui_media.Media()
    content = first.key(src)
    assert content
    first.info(src, content)
    folder = tmp_path / "proj" / ui_media.UI_DIR / "proxy"
    folder.mkdir(parents=True)
    old, new = folder / f"{content}.mp4", folder / f"{first._proxy_key(content)}.mp4"
    other = folder / f"{'0' * 16}.mp4"  # of a source that left
    for f in (old, new, other):
        f.write_bytes(b"x")
        os.utime(f, (1e9, 1e9))

    if read_fails:
        _fake_packets(monkeypatch, {"a:0": FFmpegError("timed out")})
    later = ui_media.Media()
    if probed:
        later.info(src, content)
    later.prune_proxies(tmp_path / "proj", [str(src)])

    # after a failed read nothing tells which of the two is right: both stay
    kept = {old.name, new.name} if read_fails else {new.name}
    assert {f.name for f in folder.iterdir()} == kept
