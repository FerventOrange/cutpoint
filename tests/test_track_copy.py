"""The temporary copy of an MPEG-TS/PS's audio tracks for a mix (#1939): when it is made, that it
keeps the samples, and that it never stays behind."""

from __future__ import annotations

import logging
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest

from conftest import media_info, needs_ffmpeg
from cutpoint import cache, ffmpeg_utils, track_copy
from cutpoint.errors import FFmpegError
from cutpoint.ffmpeg_utils import ChildScope, TrackCopy, find_tool, probe
from cutpoint.track_copy import keep_copies, tracks_apart
from cutpoint.ui import media


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    """``recordings(ext)``: 24 s; track 0 starts 1.2 s before the rest, track 1 ends at 8 s."""
    folder = tmp_path_factory.mktemp("recordings")

    def get(ext: str) -> Path:
        out = folder / f"r.{ext}"
        if not out.exists():
            args = [find_tool("ffmpeg"), "-v", "error", "-y", "-itsoffset", "1.2", "-f", "lavfi"]
            args += ["-i", "testsrc=size=64x48:rate=25:duration=22.8"]
            for tone, start, length in ((440, 0, 24), (1000, 1.2, 6.8), (2300, 1.3, 22.7)):
                args += ["-itsoffset", str(start), "-f", "lavfi"]
                args += ["-i", f"sine=f={tone}:d={length}:r=48000"]
            args += [a for i in range(4) for a in ("-map", str(i))]
            args += ["-c:v", "mpeg2video", "-g", "5", "-c:a", "mp2", "-output_ts_offset", "40000"]
            subprocess.run([*args, str(out)], check=True)
        return out

    return get


@pytest.fixture
def recording(recordings, monkeypatch) -> Path:
    monkeypatch.setattr(track_copy, "TAIL_S", 4.0)
    return recordings("ts")


@pytest.fixture
def copies(monkeypatch) -> list[list[str]]:
    """The commands that made a copy."""
    made: list[list[str]] = []
    real = track_copy.run
    monkeypatch.setattr(track_copy, "run", lambda args: made.append(args) or real(args))
    return made


def _left() -> list[Path]:
    return list(cache.cache_root().rglob("*.nut"))


def _pcm(src: Path, tracks, apart, start: float = 0.0, length: float | None = None) -> bytes:
    """A mix of ``tracks`` as the readers make it, all streams read without a copy."""
    span = ["-ss", str(start), "-t", str(length)] if length else []
    args = [find_tool("ffmpeg"), "-v", "error", *ffmpeg_utils.mix_inputs(src, tracks, apart, *span)]
    args += ["-filter_complex", f"{ffmpeg_utils.clocked_mix(tracks, apart=apart)}[a]"]
    args += ["-map", "[a]", "-ac", "1", "-ar", "48000", "-f", "s16le", "-"]
    if not apart:
        args += ["-map", "0:v"]
        args += [a for i in range(3) if i not in tracks for a in ("-map", f"0:a:{i}")]
        args += ["-c", "copy", "-f", "null", "-"]
    return subprocess.run(args, capture_output=True, check=True).stdout


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["ts", "mpg"])
@pytest.mark.parametrize("tracks", [(0, 1, 2), (1, 2)], ids=["all", "the first left out"])
@pytest.mark.parametrize("span", [(0.0, None), (5.04, 7.5), (11.3, 4.0)])
def test_the_copy_keeps_the_samples(recordings, monkeypatch, ext, tracks, span):
    """Also without the track that starts first: ffmpeg 6.1 takes its clock from what it reads."""
    monkeypatch.setattr(track_copy, "TAIL_S", 4.0)
    src = recordings(ext)

    with tracks_apart(src, probe(src), tracks, *span) as apart:
        assert isinstance(apart, TrackCopy)
        assert apart.path.parent == cache.source_dir(src)
        got = _pcm(src, tracks, apart, *span)

    assert np.frombuffer(got, "<i2").any()
    assert got == _pcm(src, tracks, (), *span)
    assert _left() == []


@needs_ffmpeg
def test_every_reader_uses_the_copy_and_removes_it(recording, tmp_path, monkeypatch, copies):
    tracks = (0, 1)
    monkeypatch.setattr("cutpoint.audio_tracks.export_tracks", lambda *_a, **_k: tracks)
    monkeypatch.setattr("cutpoint.audio_tracks.window_tracks", lambda *_a, **_k: tracks)
    info = probe(recording)

    def read() -> tuple:
        wav = tmp_path / "a.wav"
        ffmpeg_utils.extract_audio(recording, wav, info, tracks=tracks)
        window = ffmpeg_utils.read_pcm_window(recording, info, 5.0, 12.0)
        return wav.read_bytes(), window, ffmpeg_utils.clip_momentary(recording, 3, 5.0, 7.0)

    with_copy = read()
    assert len(copies) == 3
    assert _left() == []
    monkeypatch.setattr(track_copy, "_waits", lambda *_a: False)
    assert read() == with_copy
    assert len(copies) == 3


@needs_ffmpeg
def test_only_tracks_that_end_far_from_the_file_are_copied(recording, copies):
    info = probe(recording)
    with tracks_apart(recording, info, (0, 2)) as apart:
        assert apart == ()
    with tracks_apart(recording, info, (1,)) as apart:
        assert apart == ()
    assert copies == []


@pytest.mark.parametrize(
    ("starts", "read", "at_end", "waits"),
    [
        ((0.0, 1.0), True, {0, 1}, False),
        ((0.0, 61.0), True, {0, 1}, True),
        ((0.0, 0.0), False, {0, 1}, True),
        ((0.0, 0.0), True, {1}, True),
    ],
)
def test_a_mix_waits_for_a_late_or_ended_track(monkeypatch, starts, read, at_end, waits):
    monkeypatch.setattr(track_copy, "track_starts", lambda *_a: (starts, read))
    monkeypatch.setattr(track_copy, "_look", lambda _info: track_copy._Look({0, 1}, at_end))
    info = media_info(duration=3600.0, audio_streams=2, container="mpegts", astarts=starts)
    assert track_copy._waits(info, (0, 1)) == waits


@needs_ffmpeg
@pytest.mark.parametrize("cause", ["no space", "copy fails", "read error", "no sound"])
def test_without_a_copy_the_recording_is_read(recording, monkeypatch, caplog, cause):
    start = 0.0
    if cause == "no space":
        monkeypatch.setattr(track_copy, "FREE_RESERVE", 10**18)
    elif cause == "no sound":
        start = 23.99
        monkeypatch.setattr(track_copy, "ffprobe_json", lambda *_a, **_k: {"format": {}})
        monkeypatch.setattr(track_copy, "_waits", lambda *_a: True)
    else:

        def run(args):
            Path(args[args.index("nut") + 1]).write_bytes(b"half")
            if cause == "copy fails":
                raise FFmpegError("Could not write header")
            return "Input/output error"

        monkeypatch.setattr(track_copy, "run", run)

    with (
        caplog.at_level(logging.WARNING),
        tracks_apart(recording, probe(recording), (0, 1), start) as apart,
    ):
        assert apart == ()
    assert "audio tracks not copied" in caplog.text
    assert _left() == []


@needs_ffmpeg
@pytest.mark.parametrize("sound", ["late", "none"])
def test_a_track_ffmpeg_does_not_find_at_the_start(tmp_path, copies, caplog, sound):
    """It knows no sample rate for it. In the mix: no copy, with one line in the log, not
    one per clip. Left out of the mix, it is in the way of nothing."""
    src = tmp_path / "late.ts"
    args = [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi"]
    args += ["-i", "testsrc=size=64x48:rate=25:duration=90", "-itsoffset", "70", "-f", "lavfi"]
    args += ["-i", "sine=d=20:r=48000", "-f", "lavfi", "-i", "sine=f=1000:d=90:r=48000"]
    args += ["-f", "lavfi", "-i", "sine=f=2300:d=10:r=48000"]
    args += [a for i in range(4) for a in ("-map", str(i))]
    subprocess.run([*args, "-c:v", "mpeg2video", "-c:a", "aac", str(src)], check=True)
    if sound == "none":  # cut off before the track starts
        data = src.read_bytes()
        src.write_bytes(data[: len(data) // 188 // 2 * 188])
    info = probe(src)

    with caplog.at_level(logging.WARNING):
        for start in (0.0, 60.0):
            with tracks_apart(src, info, (0, 1), start) as apart:
                assert apart == ()

    assert copies == []
    assert caplog.text.count("no sound in the first seconds") == 1
    for span in ((0.0, None), (5.0, 12.0)):
        with tracks_apart(src, info, (1, 2), *span) as apart:
            assert isinstance(apart, TrackCopy)
            got = _pcm(src, (1, 2), apart, *span)
        part = ["-ss", str(span[0]), "-t", str(span[1])] if span[1] else []
        alone = [find_tool("ffmpeg"), "-v", "error", *part, "-i", str(src)]
        alone += ["-filter_complex", f"{ffmpeg_utils.clocked_mix((1, 2))}[a]", "-map", "[a]"]
        alone += ["-ac", "1", "-ar", "48000", "-f", "s16le", "-", "-map", "0:v", "-c", "copy"]
        alone += ["-f", "null", "-"]
        assert got == subprocess.run(alone, capture_output=True, check=True).stdout
    assert _left() == []


@needs_ffmpeg
@pytest.mark.parametrize("error", [KeyboardInterrupt, FFmpegError])
def test_an_interrupted_or_failed_read_leaves_no_copy(recording, monkeypatch, error):
    with (
        pytest.raises(error),
        keep_copies(),
        tracks_apart(recording, probe(recording), (0, 1)),
    ):
        assert len(_left()) == 1
        raise error
    assert _left() == []

    def stopped(args):
        Path(args[args.index("nut") + 1]).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(track_copy, "run", stopped)
    with pytest.raises(KeyboardInterrupt), tracks_apart(recording, probe(recording), (0, 1)):
        pass
    assert _left() == []


@needs_ffmpeg
def test_reads_of_the_same_part_share_a_copy(recording, copies):
    """At the same time (a parallel export) and, in keep_copies, one after another."""
    info, gate = probe(recording), threading.Barrier(4)
    paths: list[Path] = []

    def read(start: float) -> None:
        with tracks_apart(recording, info, (0, 1), start, 5.0) as apart:
            assert isinstance(apart, TrackCopy)
            gate.wait(30)
            assert apart.path.stat().st_size > 0
            paths.append(apart.path)

    threads = [threading.Thread(target=read, args=(s,)) for s in (1.0, 1.0, 2.0, 2.0)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert len(paths) == 4
    assert len(set(paths)) == len(copies) == 2
    assert _left() == []

    with keep_copies():
        for _ in range(2):
            with tracks_apart(recording, info, (0, 1), 3.0, 5.0):
                pass
        assert len(_left()) == 1
    assert len(copies) == 3
    assert _left() == []


@needs_ffmpeg
def test_a_stopped_preview_makes_no_copy(recording, copies):
    scope = ChildScope()
    scope.kill()
    with media._mix_apart(recording, 3, scope) as apart:
        assert apart == ()
    assert _left() == []
