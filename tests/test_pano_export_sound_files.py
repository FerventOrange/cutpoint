"""A 360 clip's export makes the recording's sound files first when they are missing, as a flat
export does, and measures its ``--compress-peaks`` loudness from them over the window its render
reads (``pano.render.sound_window``), with the render's decision on them (#1978). With
``CUTPOINT_SOUND_FILES=0`` nothing is made and the recording is read, as before.

The recordings are made here (:mod:`_tsmedia`): a sine per track; the 360 clip's proxy (``.lrv``,
an MP4 by another name) is one, its picture rendered as an equirect; the director is replaced."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from _tsmedia import make_recording
from conftest import needs_ffmpeg, write
from cutpoint import clips, encode, extend, ffmpeg_utils, sound
from cutpoint.boundaries import SpeechSettings
from cutpoint.ffmpeg_utils import probe
from cutpoint.pano import candidates as C
from cutpoint.pano import director as D
from cutpoint.pano import project as P
from cutpoint.pano import render as R
from pano_helpers import INSV, LRV, x3clip

pytestmark = [pytest.mark.slow, pytest.mark.ffmpeg]

LENGTH = 12.0
FPS = 30000 / 1001  # the clip's frame rate: a planned start is moved up to a whole frame
CLIP = (5.0369, 7.0)  # planned: its frame (151) starts at 5.038367 s, off the millisecond grid
MAKING = "Reading the sound of"


@pytest.fixture
def pano360(home: Path, tmp_path: Path, monkeypatch) -> SimpleNamespace:
    """A project with one X3 clip whose proxy is a synthetic two-track recording, never
    analysed (no sound files); the path planning is replaced, the render is real (CPU)."""
    footage = tmp_path / "footage"
    for name in INSV:
        write(footage / name, "x")
    made = make_recording(footage / "proxy.mp4", LENGTH, [(0.0, None), (0.0, None)],
                          channels=2, rate=48000, codec="aac")  # fmt: skip
    lrv = made.rename(footage / LRV)
    clip = x3clip(lrv=str(lrv), insv=[str(footage / n) for n in INSV], fps=FPS,
                  frames=int(LENGTH * FPS), duration=LENGTH)  # fmt: skip
    project = home / "projects" / "p"
    project.mkdir(parents=True)
    P.save(project, [clip])

    def plan_path(_project, _clip, start, end, *_a):
        keys = [{"t": t, "yaw": 10.0, "pitch": 0.0, "fov": 90.0} for t in (0.0, LENGTH)]
        return {"version": D.PATH_VERSION, "keys": keys, "planned": {"start": start,
                "end": end}}, False, None  # fmt: skip

    def resolve(c, prefer="auto"):  # the proxy's own picture, as an equirect
        return P.RenderSource("sdk", (c.source,), "equirect", True, False, "test")

    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(C, "plan_path", plan_path)
    monkeypatch.setattr(R, "resolve_source", resolve)
    monkeypatch.setattr(R, "gpu_pass_for", lambda _path: None)
    return SimpleNamespace(project=project, lrv=lrv, clip=clip)


@pytest.fixture
def runs(monkeypatch) -> list[list[str]]:
    """Every ffmpeg run of the render and of the measurements, as given."""
    calls: list[list[str]] = []

    def record(real):
        def run(args, **kw):
            calls.append([str(a) for a in args])
            return real(args, **kw)

        return run

    monkeypatch.setattr(R, "run", record(R.run))
    monkeypatch.setattr(ffmpeg_utils, "run", record(ffmpeg_utils.run))
    return calls


def _export(pano360: SimpleNamespace) -> Path:
    segs = [{"source": str(pano360.lrv), "start": CLIP[0], "end": CLIP[1], "label": "a"}]
    sel = clips.Selection(segments=write(pano360.project / "seg.json", json.dumps(segs)))
    options = clips.ExportOptions(smart_tail_on=False, speech_aware=False, compress_peaks="light")
    return clips.export_clips(pano360.project, selection=sel, options=options, force=True)


def _inputs(run: list[str]) -> list[str]:
    return [run[i + 1] for i, a in enumerate(run) if a == "-i"]


def _renders(runs: list[list[str]]) -> list[list[str]]:
    return [r for r in runs if "aac" in r]


def _measures(runs: list[list[str]]) -> list[list[str]]:
    return [r for r in runs if any("ebur128" in a for a in r)]


def _making(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(MAKING)]


@needs_ffmpeg
@pytest.mark.parametrize("off", [False, True], ids=["files on", "CUTPOINT_SOUND_FILES=0"])
def test_a_360_export_makes_the_missing_sound_files_and_reads_them(
    pano360, runs, caplog, monkeypatch, off
):
    """Never analysed: the one line, the files made for the file the render reads (the proxy,
    keyed as the export's rows are: ``sound_window``'s ``read``), and the render and every
    measurement read the WAVs, never the proxy's sound. ``CUTPOINT_SOUND_FILES=0``: nothing made
    and no line, the render and the measurements read the proxy as before."""
    if off:
        monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    with caplog.at_level(logging.INFO, logger="cutpoint"):
        _export(pano360)

    read = R.sound_window(pano360.clip, *CLIP)[0]
    assert read == pano360.lrv
    (render,) = _renders(runs)
    measures = _measures(runs)
    assert measures
    if off:
        assert _making(caplog) == []
        assert sound.load(read) is None
        assert _inputs(render) == [str(read)] * 2  # the picture, then its sound
        assert all(_inputs(r) == [str(read)] for r in measures)
        return
    assert _making(caplog) == [f"{MAKING} {LRV} for its sound files (once)"]
    assert sound.usable(read) is not None
    assert _inputs(render)[0] == str(read)  # the picture
    assert [Path(i).suffix for i in _inputs(render)[1:]] == [".wav", ".wav"]
    for r in measures:
        assert [Path(i).suffix for i in _inputs(r)] == [".wav", ".wav"], r


def _plan(pano360: SimpleNamespace, pano: bool = True) -> SimpleNamespace:
    """A plan of :data:`CLIP` with the fields ``peak_filters`` reads."""
    lrv = pano360.lrv
    return SimpleNamespace(name="001_a.mp4", entry={"source": str(lrv)}, src=lrv,
                           info=probe(lrv), start=CLIP[0], end=CLIP[1], pano=pano)  # fmt: skip


def _contains(run: list[str], part: list[str]) -> bool:
    return any(run[i : i + len(part)] == part for i in range(len(run) - len(part) + 1))


@needs_ffmpeg
def test_the_360_peak_plan_measures_the_window_the_render_reads(pano360, runs):
    """From the files: each measurement reads the WAVs at the seek and length, and trims them
    to the samples, of ``sound_window``'s start (a whole frame of the clip) and end with the
    render's six digits; not the planned start's millisecond read a flat clip would have."""
    lrv = pano360.lrv
    assert sound.ensure(lrv) is not None
    exporter = R.PanoExporter(pano360.project, pano360.project / "clips")

    clips.peak_filters([_plan(pano360)], "light", exporter)

    read, info, at, to = R.sound_window(pano360.clip, *CLIP)
    files = encode._file_sound(read, info, at, to, "x", digits=R.SOUND_DIGITS)
    assert files is not None and len(files.spans) == 2
    inputs, head = encode._file_mix(files.spans, to - at, 0)
    flat = encode._file_sound(lrv, info, *CLIP, "x", clips=True)
    assert flat is not None and encode._file_mix(flat.spans, CLIP[1] - CLIP[0], 0)[0] != inputs
    measures = _measures(runs)
    assert measures and len(measures) == len(runs)
    for r in measures:
        assert _contains(r, inputs), r
        graph = r[r.index("-filter_complex") + 1]
        assert graph.startswith(f"{head},atrim=duration={to - at:.3f},"), graph


@needs_ffmpeg
def test_the_360_peak_plan_reads_the_recording_where_the_render_does(pano360, runs):
    """Files a flat clip's export takes (a packet that did not decode, listed) but a 360 render
    does not (``sound.usable``): the 360 clip is measured from the proxy, as it is rendered; the
    flat measurement of the same span reads the WAVs."""
    lrv = pano360.lrv
    made = sound.ensure(lrv)
    assert made is not None
    side = made.folder / sound.SIDECAR
    data = json.loads(side.read_text(encoding="utf-8"))
    data["tracks"][1].update(errors=[[1.0, "a packet that did not decode"]], error_count=1)
    side.write_text(json.dumps(data), encoding="utf-8")
    read, info, at, to = R.sound_window(pano360.clip, *CLIP)
    assert encode._file_sound(read, info, at, to, "x", digits=R.SOUND_DIGITS) is None
    exporter = R.PanoExporter(pano360.project, pano360.project / "clips")

    clips.peak_filters([_plan(pano360)], "light", exporter)
    assert _measures(runs) and all(_inputs(r) == [str(lrv)] for r in _measures(runs))

    runs.clear()
    clips.peak_filters([_plan(pano360, pano=False)], "light", exporter)
    assert _measures(runs)
    assert all(all(i.endswith(".wav") for i in _inputs(r)) for r in _measures(runs))


@needs_ffmpeg
def test_extend_makes_them_for_a_360_clip_too(pano360, runs, caplog, monkeypatch):
    """``extend`` of 360 clips exported without the files (switched off) makes them before it
    measures or renders, for the file the render reads, and reads its sound from them."""
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")
    out = _export(pano360)
    monkeypatch.delenv("CUTPOINT_SOUND_FILES")
    runs.clear()
    parallel = extend.ParallelExport(
        clips.parallel_workers, clips.warm_source_checks, clips.export_pool, clips.peak_filters
    )

    with caplog.at_level(logging.INFO, logger="cutpoint"):
        extend.extend_clips(out, extend.Padding(0.5, 0.5), speech=SpeechSettings(enabled=False),
                            parallel=parallel)  # fmt: skip

    assert _making(caplog) == [f"{MAKING} {LRV} for its sound files (once)"]
    assert sound.usable(pano360.lrv) is not None
    (render,) = _renders(runs)
    assert [Path(i).suffix for i in _inputs(render)[1:]] == [".wav", ".wav"]
    assert _measures(runs)
    for r in _measures(runs):
        assert all(i.endswith(".wav") for i in _inputs(r)), r
