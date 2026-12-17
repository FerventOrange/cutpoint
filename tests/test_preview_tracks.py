"""The window preview, the whole preview and the waveform of a source whose copied audio track is
left out (#1959): picture and sound are where the file has them, whatever the left-out track does,
and nothing of it is read."""

from __future__ import annotations

import json
import subprocess
import threading
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")

from conftest import media_info, needs_ffmpeg, patch_ui
from cutpoint import tsrepair, ui
from cutpoint.ffmpeg_utils import AUDIO_CLOCK, decode_pcm, find_tool, probe
from cutpoint.ui import media as media_module
from test_clips_without_sound import LENGTH, LOUD, _copied, _damage, _emptied, _gray

LIMIT_S = 120.0  # then ffmpeg is killed, so a hang fails its own test
WINDOW = (5.0, 8.0)


class Previews:
    """Builds the previews of a source with a ``Media``; ``calls``: the ffmpeg commands."""

    def __init__(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.media, self.project = ui.Media(), project
        self.calls: list[list[str]] = []
        self.seek_off = 0.0
        self.spawn = media_module.spawn
        project.mkdir()
        patch_ui(monkeypatch, "spawn", self._spawn)
        monkeypatch.setattr(self.media, "_gpu_encoder", lambda: None)

    def _spawn(self, args: list[str], **kw: object):
        self.calls.append(args)
        args = list(args)
        if self.seek_off:
            at = args.index("-ss") + 1
            args[at] = f"{float(args[at]) + self.seek_off:.3f}"
        return self.spawn(args, **kw)

    def mix(self, *tracks: int) -> None:
        """The audio tracks to mix."""
        self.media._mix_tracks = lambda *_a, **_k: tracks

    def window(self, src: Path, span: tuple[float, float] = WINDOW) -> Path:
        lo, hi = (round(t * 100) for t in span)
        win = ui.ProxyWindow(self.project, src, "a" * 16, lo, hi, probe(src).audio_streams, "")
        self.media._build_window(win)
        assert not self.media.window_failures
        return self.project / "ui" / "proxy" / f"{win.name}.mp4"

    def whole(self, src: Path) -> Path:
        proxy = self.project / "ui" / "proxy" / f"{'b' * 16}.mp4"
        self.media._build(self.project, src, proxy, "b" * 16, probe(src).audio_streams)
        assert proxy.is_file()
        return proxy

    def wave(self, src: Path) -> np.ndarray:
        """The level (0-1) of each 0.05 s."""
        out = self.project / "wave.json"
        self.media._write_envelope(self.project, src, probe(src).audio_streams, out)
        return np.array(json.loads(out.read_text(encoding="utf-8"))["peaks"])


@pytest.fixture
def previews(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Previews]:
    made = Previews(tmp_path / "project", monkeypatch)
    limit = threading.Timer(LIMIT_S, made.media.shutdown)
    limit.start()
    yield made
    limit.cancel()
    made.media.shutdown()


@pytest.fixture(scope="module")
def copied(tmp_path_factory):
    """``copied(ext, lead)``: the file of ``_copied``, made once: the first audio track starts
    ``lead`` (s) before the picture and the second one, its copy."""
    folder, made = tmp_path_factory.mktemp("copied"), {}

    def get(ext: str, lead: float) -> Path:
        if (ext, lead) not in made:
            made[ext, lead] = _copied(folder / f"{lead}.{ext}", lead)
        return made[ext, lead]

    return get


def check(src: Path, out: Path, start: float, end: float) -> None:
    """``out`` shows and plays what ``src`` has from ``start`` to ``end`` (s), at its times."""
    frames, got = _gray(src), _gray(out)
    times = probe(src).vstart + np.arange(len(frames)) / 25
    assert len(got) == pytest.approx((end - start) * 25, abs=2)
    first = 0 if start else 25  # before the first picture of the file, that one is shown
    near = [np.abs(frames - frame).mean(axis=(1, 2)).argmin() for frame in got[first:]]
    off = times[near] - start - np.arange(first, len(got)) / 25
    assert np.abs(off).max() < 0.15, np.round(off, 2)
    level = np.abs(decode_pcm(out, sr=16000).astype(np.int32))
    assert len(level) / 16000 == pytest.approx(end - start, abs=0.1)
    assert start + np.argmax(level > 5000) / 16000 == pytest.approx(LOUD, abs=0.06)


def check_all(previews: Previews, src: Path, kept: int = 1) -> None:
    """The three of ``src`` with only its audio track ``kept``, each made by one run of ffmpeg
    that reads no other track."""
    previews.mix(kept)
    check(src, previews.window(src), *WINDOW)
    check(src, previews.whole(src), 0.0, LENGTH)
    peaks = previews.wave(src)
    assert len(peaks) * 0.05 == pytest.approx(LENGTH, abs=0.15)
    assert np.argmax(peaks > 0.15) * 0.05 == pytest.approx(LOUD, abs=0.11)
    maps = [[b for a, b in pairwise(args) if a == "-map"] for args in previews.calls]
    ts = src.suffix in (".ts", ".mpg")  # there the waveform reads the video too
    picture, sound = "0:V:0", f"0:a:{kept}"
    assert maps == [[picture, sound], [picture, sound], [sound, *(["0:V:0?"] if ts else [])]]


@needs_ffmpeg
@pytest.mark.parametrize("lead", [0.02, 0.5])
@pytest.mark.parametrize("ext", ["ts", "mpg", "mkv", "mp4"])
def test_the_left_out_track_starts_first(previews, copied, ext, lead):
    check_all(previews, copied(ext, lead))


@needs_ffmpeg
@pytest.mark.parametrize("broken", ["ended", "late", "empty", "damaged"])
@pytest.mark.parametrize("ext", ["ts", "mpg", "mkv", "mp4"])
def test_the_left_out_track_is_broken(previews, copied, tmp_path, ext, broken):
    if broken == "empty" and ext != "ts":
        pytest.skip("only made for a TS")
    kept = 0 if (ext, broken) == ("mpg", "late") else 1  # listed in the order they start there
    if broken == "ended":  # before the window
        src = _copied(tmp_path / f"ended.{ext}", 0.02, (0.0, 4.0))
    elif broken == "late":  # after it
        src = _copied(tmp_path / f"late.{ext}", 0.0, (9.0, LENGTH))
    elif broken == "empty":
        src = _emptied(copied(ext, 0.02), 0)
    else:
        src = _damage(copied(ext, 0.02), 4.0, zeros=True)
    check_all(previews, src, kept)


@needs_ffmpeg
@pytest.mark.parametrize("early", [True, False], ids=["early", "late"])
@pytest.mark.parametrize("ext", ["ts", "mpg"])
def test_a_window_is_in_place_however_ffmpeg_seeks(previews, copied, ext, early):
    """Versions of ffmpeg seek off by the file's start time in such a file, or do not."""
    src = copied(ext, 0.5)
    previews.mix(1)
    previews.seek_off = -probe(src).fstart if early else probe(src).fstart
    check(src, previews.window(src), *WINDOW)


@needs_ffmpeg
@pytest.mark.parametrize("off", [36000.0, 2**33 / 90000 - 4], ids=["10 h", "wrapped"])
def test_previews_far_into_the_clock(previews, copied, tmp_path, off):
    src = tmp_path / "far.ts"
    cmd = [find_tool("ffmpeg"), "-v", "error", "-i", str(copied("ts", 0.5)), "-map", "0"]
    cmd += ["-c", "copy", "-output_ts_offset", f"{off:.6f}", str(src)]
    subprocess.run(cmd, check=True, timeout=LIMIT_S)
    check_all(previews, src)


@needs_ffmpeg
def test_a_recording_whose_timestamps_jump_mixes_every_track(previews, copied, tmp_path):
    """One delay for the whole file would be right only until the first jump."""
    one = copied("ts", 0.5)
    src = tmp_path / "joined.ts"
    src.write_bytes(one.read_bytes() * 2)
    previews.mix(1)
    pcm = np.abs(decode_pcm(previews.whole(src), sr=16000).astype(np.int32))
    peaks = previews.wave(src)
    previews.mix(0, 1)
    previews.whole(src)
    whole, wave, main = previews.calls
    assert whole == main
    assert "-itsoffset" not in wave and "[0:a:0]" in wave[wave.index("-filter_complex") + 1]
    second = round((LENGTH + 1) * 16000)  # the quiet start of the second part
    at = second / 16000 + np.argmax(pcm[second:] > 5000) / 16000
    assert at == pytest.approx(LENGTH + LOUD, abs=0.15)
    second = round((LENGTH + 1) / 0.05)
    assert (second + np.argmax(peaks[second:] > 0.15)) * 0.05 == pytest.approx(at, abs=0.11)


@pytest.mark.parametrize(
    ("container", "kept", "starts", "placed"),
    [
        ("mov,mp4,m4a,3gp,3g2,mj2", (1,), (0.0, 0.5), False),
        ("matroska,webm", (0, 2), (0.5, 0.0, 0.5), False),
        ("mpegts", (), (0.5,), False),
        ("mpeg", (0, 1), (0.5, 0.5), False),
        ("mpegts", (1,), (0.5, 0.0), False),
        ("mpegts", (1,), (0.0, 0.5), True),
        ("mpeg", (1, 2), (0.0, 0.02, 0.5), True),
    ],
)
def test_only_a_left_out_track_that_starts_first_changes_how_a_source_is_read(
    previews, monkeypatch, tmp_path, container, kept, starts, placed
):
    info = media_info(
        tmp_path / "v", LENGTH, container=container, audio_streams=len(starts),
        astarts=starts, vstart=0.5, fstart=1.4,
    )  # fmt: skip
    patch_ui(monkeypatch, "probe", lambda _path: info)
    checked: list[Path] = []
    verdict = tsrepair.Verdict(0, LENGTH, LENGTH, False)
    monkeypatch.setattr(tsrepair, "check", lambda src, _info: checked.append(src) or verdict)
    previews.mix(*kept)
    out = tmp_path / "o.mp4"

    tracks, window = previews.media._placed_tracks(
        info.path, len(starts), previews.media.scope, (5.0, 3.0)
    )
    assert tracks == kept
    args = ui.proxy_args(info.path, out, tracks, place=window, color="hdr", lo=5.0, hi=8.0)
    plain = ui.proxy_args(info.path, out, tracks, color="hdr", lo=5.0, hi=8.0)
    assert (args == plain) != placed
    if placed:
        assert "-copyts" in args[: args.index("-i")]
        vf, before = args[args.index("-vf") + 1], plain[plain.index("-vf") + 1]
        assert vf == f"setpts=PTS-(6.400000)/TB,trim=0:3.000,{before}"
        sound = args[args.index("-af" if len(kept) == 1 else "-filter_complex") + 1]
        clock = f"asetpts=PTS-(6.400000)/TB,atrim=0:3.000,{AUDIO_CLOCK}"
        assert sound.count(clock) == len(kept)

    tracks, whole = previews.media._placed_tracks(info.path, len(starts), previews.media.scope)
    lead = f"{min(0.5, *(starts[i] for i in kept)):.6f}" if placed else ""
    assert tracks == kept
    assert whole == (media_module.ClipWindow(["-itsoffset", lead]) if placed else None)
    assert checked == ([info.path] if placed else [])


def test_a_source_that_cannot_be_placed_mixes_every_track(previews, monkeypatch, tmp_path):
    def fail(_path: Path) -> None:
        raise OSError("gone")

    patch_ui(monkeypatch, "probe", fail)
    previews.mix(1)
    assert previews.media._placed_tracks(tmp_path / "v.ts", 2, previews.media.scope) == (
        (0, 1),
        None,
    )
