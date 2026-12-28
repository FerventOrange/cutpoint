"""#2186: an export keeps its sources' frame rate when every source has the same one and it is
24000/1001, 24, 25, 30000/1001, 50 or 60000/1001; any other rate or a mix exports at 30 or 60,
as before. ``extend`` keeps the folder's rate; a resumed ``clips`` run keeps its own."""

from __future__ import annotations

import json
import logging
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from _tsmedia import numbered, numbers
from conftest import media_info, needs_ffmpeg
from cutpoint import cli, clips, encode, extend, ffmpeg_utils, folders, planning
from cutpoint.encode import export_rate
from cutpoint.ffmpeg_utils import find_tool, snap_fps
from cutpoint.pano.render import Format360

if TYPE_CHECKING:
    from cutpoint.pano.render import PanoExporter

F = Fraction
NTSC24, NTSC30, NTSC60 = F(24000, 1001), F(30000, 1001), F(60000, 1001)


def _info(fps, name: str = "v.mp4"):
    return media_info(Path(name), 60.0, fps=F(fps))


@pytest.mark.parametrize(
    ("rates", "expected"),
    [
        # the six rates an export keeps, one source or several of the same rate
        ((NTSC24,), NTSC24),
        ((24,), 24),
        ((25,), 25),
        ((NTSC30,), NTSC30),
        ((50,), 50),  # 30 before #2186
        ((NTSC60,), NTSC60),
        ((25, 25, 25), 25),
        ((NTSC30, NTSC30), NTSC30),
        # 30 and 60 come out either way
        ((30,), 30),
        ((60,), 60),
        ((30, 30), 30),
        # Q1: any other rate as before: 30, or 60 above 50 fps
        ((48,), 30),
        ((15,), 30),
        ((100,), 60),
        ((F(120000, 1001),), 60),
        ((120,), 60),
        ((240,), 60),
        # Q2: a mix, even within one family, as before
        ((NTSC30, NTSC60), 60),
        ((NTSC24, 24), 30),
        ((25, NTSC30), 30),
        ((25, 50), 30),
        ((50, 60), 60),
        ((30, NTSC30), 30),
        # Q7 (unchanged): a source without a readable rate is probed as 30, so it mixes
        ((25, 30), 30),
    ],
)
def test_the_rule(rates, expected):
    fps, _ = export_rate([_info(r) for r in rates])
    assert fps == expected
    # whole rates stay ints: manifest.json, the clip keys and --reuse equality as before
    assert type(fps) is (int if F(expected).denominator == 1 else Fraction)
    assert encode.choose_format([_info(r) for r in rates], False).fps == expected
    assert encode.choose_format([_info(r) for r in rates], True).fps == expected


def test_a_variable_rate_counts_as_its_snapped_average():
    """Q4: a phone's VFR file averaging 36000/1201 fps is probed as 29.97 and kept."""
    assert export_rate([_info(snap_fps(F(36000, 1201)))])[0] == NTSC30


@pytest.mark.parametrize(
    ("rates", "line"),
    [
        ((NTSC30, NTSC30), "Frame rate 30000/1001: every source is 29.97 fps"),
        ((25,), "Frame rate 25: every source is 25 fps"),
        ((NTSC30, 25), "Frame rate 30: the sources are 25 and 29.97 fps"),
        ((NTSC24, NTSC60), "Frame rate 60: the sources are 23.976 and 59.94 fps"),
        ((48,), "Frame rate 30: every source is 48 fps, not a rate an export keeps"),
        ((120,), "Frame rate 60: every source is 120 fps, not a rate an export keeps"),
        ((30, 30), "Frame rate 30: every source is 30 fps"),
        ((60,), "Frame rate 60: every source is 60 fps"),
        ((30, NTSC30), "Frame rate 30: the sources are 29.97 and 30 fps"),
    ],
)
def test_one_info_line_says_the_rate_and_why(caplog, rates, line):
    caplog.set_level(logging.INFO, logger="cutpoint")
    infos = {f"s{k}.mp4": _info(r) for k, r in enumerate(rates)}
    clips._export_format(infos, None, False, None)
    assert [r.getMessage() for r in caplog.records if "Frame rate" in r.getMessage()] == [line]


class _Pano:
    """The 360 exporter as ``_export_format`` sees it."""

    def __init__(self, handled: tuple[str, ...]):
        self.handled, self.fmt = handled, Format360()

    def handles(self, source: str) -> bool:
        return source in self.handled


@pytest.mark.parametrize(
    ("flat", "expected"),
    [
        (None, NTSC30),  # an X3-only export (its proxy probed at 29.97): 30 before #2186
        (NTSC30, NTSC30),
        (25, 30),  # Q3: the 360 source counts: mixed, not 25 (the 360 render would drop frames)
    ],
)
def test_360_sources_count(flat, expected):
    infos = {"x3.lrv": _info(NTSC30, "x3.lrv")}
    if flat is not None:
        infos["flat.mp4"] = _info(flat, "flat.mp4")
    pano = _Pano(("x3.lrv",))
    fmt = clips._export_format(infos, cast("PanoExporter", pano), False, None)
    assert fmt.fps == expected
    assert pano.fmt.fps == expected
    assert (fmt.width, fmt.height) == (1920, 1080)


# -- clips, extend and resume ---------------------------------------------------------------------

NAMES = ["001_a.mp4", "002_b.mp4", "003_c.mp4", "004_d.mp4"]


class _Encoder:
    """Fake export_clip_checked: records each clip's name and rate; ``stop_at`` raises Ctrl+C
    before that clip."""

    def __init__(self, monkeypatch, stop_at: str | None = None) -> None:
        self.encoded: list[tuple[str, object]] = []
        self.stop_at = stop_at
        monkeypatch.setattr(clips, "export_clip_checked", self)
        monkeypatch.setattr(extend, "export_clip_checked", self)

    def __call__(self, src, info, start, end, out, fmt, *_a, **_kw):
        if out.name == self.stop_at:
            raise KeyboardInterrupt
        self.encoded.append((out.name, fmt.fps))
        out.write_bytes(f"clip {out.name} {start:.2f}".encode())


@pytest.fixture
def ntsc_project(home, monkeypatch):
    """A project whose one source probes at 29.97 fps, four moments in seg.json."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(ffmpeg_utils.time, "sleep", lambda _s: None)
    probe = lambda p: media_info(Path(p), fps=NTSC30)  # noqa: E731
    monkeypatch.setattr(clips, "probe", probe)
    monkeypatch.setattr(extend, "probe", probe)
    monkeypatch.setattr(planning.sources, "readable_range", lambda src, t, d: (0.0, d))
    project = home / "projects" / "p"
    project.mkdir(parents=True)
    src = project / "src.mp4"
    src.write_bytes(b"x")
    segs = [
        {"source": str(src), "start": i * 5.0, "end": i * 5.0 + 2, "label": n[4]}
        for i, n in enumerate(NAMES)
    ]
    (project / "seg.json").write_text(json.dumps(segs), encoding="utf-8")
    return project


def _clips(project: Path, *extra: str) -> int:
    return cli.main(["clips", "p", "--segments", str(project / "seg.json"), *extra])


def _manifest_rate(clips_dir: Path):
    return json.loads((clips_dir / "manifest.json").read_text(encoding="utf-8"))["format"]["fps"]


def test_extend_keeps_the_folders_rate(ntsc_project, monkeypatch):
    """(C): ``clips`` of 29.97 fps sources exports at 30000/1001; ``extend`` re-exports a folder
    at the rate its manifest records, that one or the 30 of a folder an older version made."""
    project, clips_dir = ntsc_project, ntsc_project / "clips"
    enc = _Encoder(monkeypatch)
    assert _clips(project) == 0
    assert enc.encoded == [(n, NTSC30) for n in NAMES]
    assert _manifest_rate(clips_dir) == "30000/1001"
    argv = ["extend", str(clips_dir), "--seconds", "1", "--no-speech-aware"]

    enc = _Encoder(monkeypatch)
    assert cli.main([*argv, "--out", str(project / "longer")]) == 0
    assert enc.encoded == [(n, NTSC30) for n in NAMES]
    assert _manifest_rate(project / "longer") == "30000/1001"

    enc = _Encoder(monkeypatch)  # `clips --force` (from 30: the test after this one)
    assert _clips(project, "--force") == 0
    assert enc.encoded == [(n, NTSC30) for n in NAMES]
    assert _manifest_rate(clips_dir) == "30000/1001"

    manifest = json.loads((clips_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["format"]["fps"] = 30  # as 0.8 wrote it for these sources
    (clips_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    enc = _Encoder(monkeypatch)
    assert cli.main([*argv, "--out", str(project / "old_longer")]) == 0
    assert enc.encoded == [(n, 30) for n in NAMES]
    assert _manifest_rate(project / "old_longer") == 30


def test_clips_force_on_a_folder_made_at_30_chooses_the_rate_anew(ntsc_project, monkeypatch):
    """(C): ``clips --force`` into a folder an older version made at 30 for these 29.97 fps
    sources does not take the folder's rate: every clip is encoded again at 30000/1001. (A
    hand-edited manifest would make ``--force`` refuse the folder, so the old one is made by
    a run with the old choice.)"""
    project, clips_dir = ntsc_project, ntsc_project / "clips"
    with monkeypatch.context() as m:
        m.setattr(clips, "export_rate", lambda infos: (30, "as before"), raising=False)
        enc = _Encoder(m)
        assert _clips(project) == 0
        assert enc.encoded == [(n, 30) for n in NAMES]
    assert _manifest_rate(clips_dir) == 30

    enc = _Encoder(monkeypatch)
    assert _clips(project, "--force") == 0
    assert enc.encoded == [(n, NTSC30) for n in NAMES]
    assert _manifest_rate(clips_dir) == "30000/1001"


def test_a_resumed_clips_run_keeps_its_rate(ntsc_project, monkeypatch):
    project = ntsc_project
    _Encoder(monkeypatch, stop_at="003_c.mp4")
    assert _clips(project) == 130
    again = _Encoder(monkeypatch)
    assert _clips(project) == 0
    assert again.encoded == [(n, NTSC30) for n in NAMES[2:]]  # the first two taken over
    assert _manifest_rate(project / "clips") == "30000/1001"


def test_clips_finished_at_the_old_rate_are_encoded_again(ntsc_project, monkeypatch):
    """A run interrupted before #2186 rendered these sources at 30: its resume record holds no
    rate, only each clip's key; the keys no longer match, so the clips are encoded again at
    30000/1001 instead of being taken over at 30 (no crash, no mixed folder)."""
    project = ntsc_project
    with monkeypatch.context() as m:
        m.setattr(clips, "export_rate", lambda infos: (30, "as before"), raising=False)
        _Encoder(m, stop_at="003_c.mp4")
        assert _clips(project) == 130
    assert (folders.resume_path(project / "clips") / "resume.json").is_file()
    again = _Encoder(monkeypatch)
    assert _clips(project) == 0
    assert again.encoded == [(n, NTSC30) for n in NAMES]
    assert not folders.resume_path(project / "clips").exists()


# -- real ffmpeg ----------------------------------------------------------------------------------


def _rate(path: Path) -> Fraction:
    out = subprocess.run(
        [find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True, timeout=120,
    ).stdout  # fmt: skip
    return Fraction(out.strip())


@pytest.mark.slow
@needs_ffmpeg
def test_a_2997_fps_clip_shows_each_source_frame_once(home, monkeypatch):
    """#2186: a clip of a 29.97 fps recording was exported at 30 fps, so one frame in about
    33 s was shown twice. The 35 s clip below holds 1049 source frames: at 30 fps it is 1050
    frames, so at least one had to repeat. Now it is 30000/1001, each frame once, in order."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    project = home / "projects" / "p"
    project.mkdir(parents=True)
    src = numbered(project / "src.mp4", "30000/1001", 37.0)  # type: ignore[arg-type]
    seg = project / "seg.json"
    seg.write_text(json.dumps([{"source": str(src), "start": 1.0, "end": 36.0}]), "utf-8")
    assert cli.main(["clips", "p", "--segments", str(seg)]) == 0
    (clip,) = (project / "clips").glob("*.mp4")
    assert _rate(clip) == NTSC30
    shown = numbers(clip)
    # source frame n is at n * 1001/30000 s: 30 (1.001 s) to 1078 (35.97 s) lie in [1, 36]
    assert shown == list(range(30, 1079))
    assert _manifest_rate(project / "clips") == "30000/1001"
