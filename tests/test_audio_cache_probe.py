"""The audio layer loads PANNs only for a source it must detect (#370)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from cutpoint import cache, jsonout
from cutpoint.events import audio_events, pipeline, sheets
from cutpoint.events.audio_events import AudioParams, cached_audio_events
from cutpoint.events.common import AudioPart, Source, layer_cache_path
from events_fakes import stub_run_events


class _Stop(Exception):
    pass


def _source(tmp_path: Path, name: str, audio: bool = True) -> Source:
    parts = [AudioPart(0.0, tmp_path / f"{name}.wav", 60.0)] if audio else []
    return Source(
        path=tmp_path / f"{name}.mp4", duration=60.0, cdir=tmp_path / name, audio_parts=parts
    )


def _cache(src: Source, events: list) -> None:
    cpath = layer_cache_path(src.cdir, "audio", AudioParams().key())
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cache.save_json(cpath, {"source": str(src.path), "params": {}, "events": events})


@pytest.fixture
def run(tmp_path: Path, monkeypatch):
    """``run_events`` with the audio layer only over ``srcs``; returns the detector count
    and the ``(source, det, force)`` calls to ``detect_audio_events``. Stops after the audio layer."""

    def go(srcs: list[Source], force: tuple[str, ...] = (), layers: tuple[str, ...] = ("audio",)):
        stub_run_events(monkeypatch, srcs)
        made: list[object] = []

        class Det:
            device = "cpu"

            def __init__(self):
                made.append(self)

            def close(self):
                pass

        calls: list[tuple[str, object, bool]] = []

        def detect(s, det, params, force=False):
            calls.append((s.name, det, force))
            return [{"t": 1.0, "end": 2.0, "type": "audio", "label": "laugh"}]

        def stop(project, sources):
            raise _Stop  # the audio layer is done: the rest of the run is not needed

        monkeypatch.setattr(pipeline, "PannsDetector", Det)
        monkeypatch.setattr(pipeline, "detect_audio_events", detect)
        monkeypatch.setattr(sheets, "write_visual_sheets", stop)
        with pytest.raises(_Stop):
            pipeline.run_events(tmp_path, layers=layers, force=force, discover=False, sheets=True)
        return made, calls

    return go


def test_cached_audio_events_tells_a_miss_from_an_empty_hit(tmp_path: Path):
    src = _source(tmp_path, "a")
    assert cached_audio_events(src, AudioParams()) is None
    _cache(src, [])
    assert cached_audio_events(src, AudioParams()) == []
    assert audio_events.detect_audio_events(src, None, AudioParams()) == []


def test_a_cached_empty_result_loads_no_detector(tmp_path: Path, run):
    srcs = [_source(tmp_path, "a"), _source(tmp_path, "b")]
    for s in srcs:
        _cache(s, [])
    made, calls = run(srcs)
    assert made == [] and calls == []


def test_a_cache_miss_loads_the_detector_once(tmp_path: Path, run):
    srcs = [_source(tmp_path, n) for n in "abc"]
    _cache(srcs[1], [])  # b is cached (empty); a and c are misses
    made, calls = run(srcs)
    assert len(made) == 1
    assert calls == [("a.mp4", made[0], True), ("c.mp4", made[0], True)]


def test_force_detects_a_cached_source(tmp_path: Path, run):
    src = _source(tmp_path, "a")
    _cache(src, [])
    made, calls = run([src], force=("audio",))
    assert len(made) == 1 and calls == [("a.mp4", made[0], True)]


def test_a_source_without_audio_loads_no_detector(tmp_path: Path, run, caplog):
    caplog.set_level(logging.WARNING, logger="cutpoint.events.pipeline")
    made, calls = run([_source(tmp_path, "a", audio=False)])
    assert made == [] and calls == []
    assert "a.mp4: no cached 16 kHz audio" in caplog.text


def test_a_bad_ollama_port_loses_only_the_vlm_layer(tmp_path: Path, run, monkeypatch, caplog):
    """#825: a bad port in OLLAMA_HOST must not stop the other layers."""
    monkeypatch.setenv("OLLAMA_HOST", "myhost:99999")
    caplog.set_level(logging.WARNING, logger="cutpoint.events.pipeline")
    with jsonout.run("events") as result:
        _made, calls = run([_source(tmp_path, "a")], layers=("audio", "vlm"))
    assert len(calls) == 1  # the audio layer ran
    assert "vision model not usable" in caplog.text and "invalid port" in caplog.text
    assert [w["code"] for w in result.warnings] == ["vlm_unavailable"]
    assert "invalid port" in result.warnings[0]["message"]


def test_a_bad_ollama_port_without_the_vlm_layer_gives_no_vlm_warning(
    tmp_path: Path, run, monkeypatch
):
    monkeypatch.setenv("OLLAMA_HOST", "myhost:99999")
    with jsonout.run("events") as result:
        _made, calls = run([_source(tmp_path, "a")], layers=("audio",))
    assert len(calls) == 1
    assert [w["code"] for w in result.warnings] == []


@pytest.fixture
def run_stats(tmp_path: Path, monkeypatch):
    """``run_events`` with the audio layer only; returns the ``stats`` of the ``events.json``
    it wrote."""

    def go(srcs: list[Source]) -> dict:
        stub_run_events(monkeypatch, srcs)
        monkeypatch.setattr(pipeline, "load_preset", lambda *a: None)

        class Det:
            device = "cuda"

            def close(self):
                pass

        monkeypatch.setattr(pipeline, "PannsDetector", Det)
        j, _ = pipeline.run_events(tmp_path, layers=("audio",), discover=False, cached_ocr=False)
        return json.loads(j.read_text(encoding="utf-8"))["stats"]

    return go


def test_audio_device_is_the_device_of_this_run(tmp_path: Path, run_stats):
    """``stats.audio_device`` names the device PANNs ran on in this run, like
    ``stats.voice.device`` and ``stats.visual.device``: a run that only reads cached audio
    events loads no detector, so the key is absent."""
    src = _source(tmp_path, "a")
    assert run_stats([src])["audio_device"] == "cuda"  # a cache miss: PANNs runs
    _cache(src, [])
    assert "audio_device" not in run_stats([src])


def test_a_cached_audio_layer_unloads_no_ollama_model(tmp_path: Path, run, monkeypatch):
    # A160: the user's Ollama models stay loaded when the audio layer loads nothing; PANNs'
    # memory guard frees them only when memory is short
    from cutpoint.events import common  # noqa: PLC0415

    unloads: list[object] = []
    monkeypatch.setattr(common, "unload_ollama", lambda *a, **k: unloads.append(a) or [])
    srcs = [_source(tmp_path, "a")]
    _cache(srcs[0], [])
    made, calls = run(srcs)
    assert made == [] and calls == [] and unloads == []
    assert not hasattr(pipeline, "unload_ollama")


def test_run_events_leaves_the_callers_parameters_as_they_were(tmp_path: Path, monkeypatch):
    # A149/A162: the model, project and wording set during the run go to copies
    from cutpoint.events.killfeed import OcrParams  # noqa: PLC0415
    from cutpoint.events.vlm_windows import VlmParams  # noqa: PLC0415

    srcs = [_source(tmp_path, "a")]
    _cache(srcs[0], [])
    stub_run_events(monkeypatch, srcs)

    def stop(project, sources):
        raise _Stop

    monkeypatch.setattr(sheets, "write_visual_sheets", stop)
    ocr, vlm = OcrParams(game="auto"), VlmParams(max_windows=None)
    before = (repr(ocr), repr(vlm))
    with pytest.raises(_Stop):
        pipeline.run_events(
            tmp_path, layers=("audio",), ocr=ocr, vlm=vlm, discover=False, sheets=True
        )
    assert (repr(ocr), repr(vlm)) == before
    assert ocr.project is None and vlm.model == ""


@pytest.mark.parametrize(
    ("kind", "layers", "force", "only", "says", "visual_forced"),
    [
        (None, None, ("audio", "visual"), (), "--force visual: this run does not run that", None),
        (None, None, ("audio", "overlay"), (), "--force overlay: this run does not run that", None),
        ("action-cam", None, ("audio", "visual"), (), None, True),
        (None, ("audio", "visual"), ("audio", "visual"), (), None, True),
        (None, None, ("audio",), (), None, None),
        ("action-cam", None, ("crash",), ("a*",), "so it is not run with --only", False),
        ("action-cam", None, ("crash",), (), None, False),
    ],
    ids=[
        "visual-outside-the-set",
        "overlay-off-by-default",
        "action-cam",
        "layers-names-it",
        "audio-in-the-set",
        "crash-with-only",
        "crash-without-only",
    ],
)
def test_force_of_a_layer_the_run_does_not_run_is_a_warning(
    tmp_path, monkeypatch, caplog, kind, layers, force, only, says, visual_forced
):
    """#1228: `--force audio visual` on a project that does not run `visual` forced audio and
    said nothing about visual; the layer is named once, before any layer runs."""
    from cutpoint.events import sheets as sheets_mod  # noqa: PLC0415
    from cutpoint.events import visual  # noqa: PLC0415

    src = _source(tmp_path, "a")
    stub_run_events(monkeypatch, [src], {"style_kind": kind} if kind else None)
    forced: dict[str, bool] = {}

    class Det:
        device = "cpu"

        def close(self):
            pass

    def detect(s, det, params, force=False):
        forced["audio"] = force
        return []

    def run_layer(sources, params, force=False, **kw):
        forced["visual"] = force
        return {}

    def stop(project, sources):
        raise _Stop

    monkeypatch.setattr(pipeline, "PannsDetector", Det)
    monkeypatch.setattr(pipeline, "detect_audio_events", detect)
    monkeypatch.setattr(pipeline, "_vision_client", lambda *a, **k: (None, False, False))
    monkeypatch.setattr(pipeline, "_voice_layer", lambda *a: None)
    monkeypatch.setattr(pipeline, "_crash_layer", lambda *a, **k: stop(None, None))
    monkeypatch.setattr("cutpoint.analyze._cuda", lambda: False)
    monkeypatch.setattr("cutpoint.events.voice.needs_run", lambda *a, **k: False)
    monkeypatch.setattr(visual, "run_layer", run_layer)
    monkeypatch.setattr(sheets_mod, "write_visual_sheets", stop)
    caplog.set_level(logging.WARNING, logger="cutpoint.events.pipeline")
    with jsonout.run("events") as result, pytest.raises(_Stop):
        pipeline.run_events(
            tmp_path, layers=layers, force=force, only=only, discover=False, sheets=True
        )
    warned = [w for w in result.warnings if w["code"] == "force_layer_not_run"]
    assert len(warned) == (1 if says else 0)
    assert caplog.text.count("--force") == len(warned)
    if says:
        assert says in warned[0]["message"]
    assert forced.get("visual") is visual_forced
