"""``cutpoint rerank``: a project re-ranked with another style from its caches (#902).

Synthetic projects only: stand-in source files with hand-written caches (loudness, transcript,
scene cuts) and a made-up highlights.json and events.json. No ranking pins a score, so the
tests hold in Cutpoint full and lite alike.
"""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from conftest import envelope
from cutpoint import (
    activity,
    analyze,
    cache,
    cli,
    folders,
    jsonout,
    projectdelete,
    projectfiles,
    reanalyze,
    rerank,
    runstate,
    vision_step,
)
from cutpoint.assistant.providers import AUTO_SERVER_MODEL
from cutpoint.errors import FolderBusyError, NeedsAnalyzeError, StaleRankingError
from cutpoint.events import eventtypes
from cutpoint.events.audio_events import AudioParams
from cutpoint.ffmpeg_utils import MediaInfo
from cutpoint.scenes import LONG_FILE_S, SCENES_FILE, scores_scenes
from cutpoint.sources import TRANSCRIPT_MODELS
from cutpoint.styles import get_style, style_name
from cutpoint.transcribe import transcript_name

SPAN = 240.0
WORDS = ("haha", "no", "way", "that", "worked", "go", "nice", "wow", "okay", "run")


# --------------------------------------------------------------------------- fixtures
def write_caches(src: Path, *, loud: bool = True, said: bool = True, scenes: bool = True) -> None:
    """The caches an analysis leaves for ``src``: loudness with a peak every 40 s, a word every
    0.4 s in 6-word bursts every 7 s, a scene cut every 20 s."""
    cdir = cache.source_dir(src)
    t = np.arange(1, int(SPAN * 10) + 1) * 0.1
    if loud:
        m = np.full(t.size, -32.0)
        for i, c in enumerate(np.arange(20.0, SPAN - 10, 40.0)):
            m += (8.0 + i) * np.exp(-(((t - c) / 1.5) ** 2))
        cache.save_json(cdir / "loudness.json", {"t": t.round(2).tolist(), "m": m.tolist()})
    if said:
        segs = []
        for k, a in enumerate(np.arange(3.0, SPAN - 5, 7.0)):
            ws = [
                {
                    "word": WORDS[(k + i) % len(WORDS)],
                    "start": float(a + 0.4 * i),
                    "end": float(a + 0.4 * i + 0.3),
                    "probability": 0.9,
                }
                for i in range(6)
            ]
            text = " ".join(w["word"] for w in ws)
            segs.append({"start": ws[0]["start"], "end": ws[-1]["end"], "text": text, "words": ws})
        cache.save_json(cdir / transcript_name(TRANSCRIPT_MODELS[0]), segs)
    if scenes:
        cache.save_json(cdir / SCENES_FILE, [float(x) for x in np.arange(10.0, SPAN, 20)])


def make_project(
    home: Path,
    tmp_path: Path,
    n: int = 2,
    style: str = "gaming",
    layers: tuple[str, ...] = ("audio", "ocr"),
    **settings: Any,
) -> Path:
    """Project ``p`` of ``n`` sources with their caches, analysed (re-ranked once) with
    ``style``; its events.json lists ``layers``."""
    srcs = []
    for i in range(n):
        src = tmp_path / "footage" / f"s{i}.mp4"
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(b"x")
        write_caches(src)
        srcs.append(src)
    project = home / "projects" / "p"
    project.mkdir(parents=True)
    st = get_style(style)
    hl = {
        "version": 1,
        "style": st.name,
        "style_kind": st.kind,
        "style_base": st.base,
        "created": None,
        "settings": {
            "scenes": True,
            "whisper_model": TRANSCRIPT_MODELS[0],
            "vision_requested": False,
            "inputs": [str(s) for s in srcs],
            "must_include_crash": st.must_include_crash,
            **settings,
        },
        "timings": {"total_s": 900.0},
        "suggested_top": 0,
        "sources": [
            {"path": str(s), "duration": SPAN, "width": 1920, "height": 1080, "fps": 30.0}
            for s in srcs
        ],
        "candidates": [],
    }
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    ev = {"settings": {"layers": list(layers)}, "sources": [str(s) for s in srcs], "events": []}
    (project / "events.json").write_text(json.dumps(ev), encoding="utf-8")
    seeded = rerank.ranked(project, hl, st)
    seeded["settings"].pop("reranked", None)
    if "ollama_url" in settings:  # as given: an older file may keep a login (A639)
        seeded["settings"]["ollama_url"] = settings["ollama_url"]
    (project / "highlights.json").write_text(json.dumps(seeded), encoding="utf-8")
    return project


@pytest.fixture(autouse=True)
def lite_layers(monkeypatch):
    """No events extra (as in CI): the layer check plans nothing unless a test says so."""
    monkeypatch.setattr(rerank, "_events_extra", lambda: False)


def read(project: Path) -> dict[str, Any]:
    return json.loads((project / "highlights.json").read_text(encoding="utf-8"))


def features_of(project: Path, style: str) -> set[str]:
    return {m.feature for m in rerank.readiness(project, read(project), get_style(style)).missing}


def ids(hl: dict[str, Any]) -> list[str]:
    return [c["id"] for c in hl["candidates"]]


# --------------------------------------------------------------------------- readiness
def test_a_project_with_every_cache_is_ready(home, tmp_path):
    project = make_project(home, tmp_path)
    for style in ("gaming", "funny", "commentary", "action", "sport"):
        assert rerank.readiness(project, read(project), get_style(style)).ready, style


def test_load_takes_a_file_without_style(home, tmp_path):
    """#1015: a bare {"sources": [...]} file loads; one without sources still does not."""
    project = tmp_path / "bare"
    project.mkdir()
    (project / "highlights.json").write_text('{"sources": []}', encoding="utf-8")
    raw, hl = rerank.load(project)
    assert hl == {"sources": []} and raw
    (project / "highlights.json").write_text('{"style": "funny"}', encoding="utf-8")
    with pytest.raises(ValueError, match="records no analysis"):
        rerank.load(project)


def test_a_360_project_needs_analyze(home, tmp_path):
    project = make_project(home, tmp_path)
    (project / "pano.json").write_text("{}", encoding="utf-8")
    assert "360" in features_of(project, "funny")


def test_an_action_cam_style_needs_analyze(home, tmp_path):
    project = make_project(home, tmp_path)
    assert features_of(project, "action-cam") == {"action_cam"}


def test_a_change_of_style_kind_needs_analyze(home, tmp_path):
    project = make_project(home, tmp_path)
    hl = read(project)
    hl["style_kind"] = "action-cam"
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    assert features_of(project, "funny") == {"style_kind"}


@pytest.mark.parametrize("entry", [{"offset": 120.0}, {"read_errors": [{"failure_time": 60}]}])
def test_a_source_read_in_parts_needs_analyze(home, tmp_path, entry):
    project = make_project(home, tmp_path)
    hl = read(project)
    hl["sources"][1].update(entry)
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    (missing,) = rerank.readiness(project, hl, get_style("funny")).missing
    assert (missing.feature, missing.source) == ("recovered", hl["sources"][1]["path"])


def test_an_offline_source_needs_analyze_and_leaves_no_cache_folder(home, tmp_path):
    project = make_project(home, tmp_path)
    gone = Path(read(project)["sources"][0]["path"])
    gone.unlink()
    before = sorted(cache.cache_root().iterdir())
    (missing,) = rerank.readiness(project, read(project), get_style("funny")).missing
    assert (missing.feature, missing.source) == ("offline", str(gone))
    assert sorted(cache.cache_root().iterdir()) == before


def test_an_offline_refusal_asks_to_reconnect_the_footage(home, tmp_path):
    project = make_project(home, tmp_path)
    style = get_style("funny")
    gone = rerank.Missing("offline", "a.mp4 is not reachable", "a.mp4")
    only = str(rerank._refused(project, style, [gone]))
    assert "Reconnect the footage and run the rerank again" in only
    assert "--analyze" not in only
    both = str(rerank._refused(project, style, [gone, rerank.Missing("loudness", "no loudness")]))
    assert "Reconnect the footage, then run: " in both and "--analyze" in both


def test_source_dir_without_create_names_the_folder_only(home, tmp_path):
    src = tmp_path / "new.mp4"
    src.write_bytes(b"x")
    folder = cache.source_dir(src, create=False)
    assert not folder.exists()
    assert cache.source_dir(src) == folder and folder.is_dir()


@pytest.mark.parametrize(("kind", "kept"), [("loudness", {"said": True}), ("transcript", {})])
def test_missing_loudness_or_transcript_needs_analyze(home, tmp_path, monkeypatch, kind, kept):
    project = make_project(home, tmp_path)
    src = Path(read(project)["sources"][0]["path"])
    cdir = cache.source_dir(src)
    for f in cdir.glob("loudness.json" if kind == "loudness" else "transcript-*.json"):
        f.unlink()
    monkeypatch.setattr(rerank, "_has_audio", lambda s: True)
    (missing,) = rerank.readiness(project, read(project), get_style("funny")).missing
    assert (missing.feature, missing.source) == (kind, str(src))


def test_a_source_without_audio_needs_no_loudness_or_transcript(home, tmp_path, monkeypatch):
    project = make_project(home, tmp_path)
    cdir = cache.source_dir(Path(read(project)["sources"][0]["path"]))
    for f in [*cdir.glob("loudness.json"), *cdir.glob("transcript-*.json")]:
        f.unlink()
    monkeypatch.setattr(rerank, "_has_audio", lambda s: False)
    assert rerank.readiness(project, read(project), get_style("funny")).ready


@pytest.mark.parametrize("scenes", [True, False])
def test_a_source_with_nothing_cached_needs_analyze(home, tmp_path, monkeypatch, scenes):
    """No audio and no scene cuts (scene detection off, or a source too long for edge
    windows): cached_grid_parts has nothing to build its grid from."""
    project = make_project(home, tmp_path, scenes=scenes)
    hl = read(project)
    if scenes:
        hl["sources"][0]["duration"] = LONG_FILE_S + 60.0
        (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    src = Path(hl["sources"][0]["path"])
    for f in cache.source_dir(src).iterdir():
        f.unlink()
    monkeypatch.setattr(rerank, "_has_audio", lambda s: False)
    assert features_of(project, "funny") == ({"scenes"} if scenes else {"caches"})
    if not scenes:
        (missing,) = rerank.readiness(project, read(project), get_style("funny")).missing
        assert (missing.feature, missing.source) == ("caches", str(src))
    assert [p.index for p in analyze.cached_grid_parts(read(project), get_style("funny"))] == [1]


def test_ranked_never_drops_a_source_without_a_grid(home, tmp_path, monkeypatch):
    project = make_project(home, tmp_path)
    hl = read(project)
    real = analyze.cached_grid_parts
    monkeypatch.setattr(analyze, "cached_grid_parts", lambda h, st: real(h, st)[1:])
    with pytest.raises(NeedsAnalyzeError) as got:
        rerank.ranked(project, hl, get_style("funny"))
    assert got.value.missing == [
        {
            "feature": "caches",
            "detail": "s0.mp4 has no cached loudness, transcript or scene cuts to build a ranking from",
            "source": hl["sources"][0]["path"],
        }
    ]


def test_a_source_with_a_later_part_read_in_parts_needs_analyze(home, tmp_path):
    """A122: the first entry of a source is clean but a later one has an offset; it gets no
    grid (cached_grid_parts skips every part of it), so readiness names it as recovered."""
    project = make_project(home, tmp_path)
    hl = read(project)
    hl["sources"].append({**hl["sources"][0], "offset": 120.0, "analyzed_s": 120.0})
    (missing,) = rerank.readiness(project, hl, get_style("funny")).missing
    assert (missing.feature, missing.source) == ("recovered", hl["sources"][0]["path"])
    assert [p.index for p in analyze.cached_grid_parts(hl, get_style("funny"))] == [1]


def test_readiness_names_every_source_cached_grid_parts_gives_no_grid(home, tmp_path, monkeypatch):
    """A122: one rule (analyze.cached_sources) for both: recovered, offline, no length and
    nothing cached (scene detection off) are each named, and only those lack a grid."""
    project = make_project(home, tmp_path, n=5, scenes=False)
    hl = read(project)
    srcs = [e["path"] for e in hl["sources"]]
    hl["sources"][0]["read_errors"] = [{"failure_time": 60}]
    Path(srcs[1]).unlink()
    del hl["sources"][2]["duration"]
    for f in cache.source_dir(Path(srcs[3])).iterdir():
        f.unlink()
    monkeypatch.setattr(rerank, "_has_audio", lambda s: False)
    style = get_style("funny")
    gaps = [(m.feature, m.source) for m in rerank.readiness(project, hl, style).missing]
    assert gaps == [
        ("recovered", srcs[0]),
        ("offline", srcs[1]),
        ("length", srcs[2]),
        ("caches", srcs[3]),
    ]
    assert [p.index for p in analyze.cached_grid_parts(hl, style)] == [4]
    assert [(c.index, c.gap) for c in analyze.cached_sources(hl, style)] == [
        (0, "recovered"),
        (1, "offline"),
        (2, "length"),
        (3, "caches"),
        (4, None),
    ]


def test_ranked_refuses_a_source_whose_cache_files_cannot_be_read(home, tmp_path):
    """Readiness looks for the cache files only; files there that do not load leave the source
    no grid, and ranked refuses it rather than drop its candidates."""
    project = make_project(home, tmp_path)
    hl = read(project)
    src = Path(hl["sources"][0]["path"])
    for f in cache.source_dir(src).iterdir():
        f.write_text("{not json", encoding="utf-8")
    style = get_style("gaming")  # weighs scenes: no edge windows stand in for the cuts
    assert rerank.readiness(project, hl, style).ready
    with pytest.raises(NeedsAnalyzeError) as got:
        rerank.ranked(project, hl, style)
    assert [(m["feature"], m["source"]) for m in got.value.missing] == [("caches", str(src))]


def test_scenes_are_needed_only_by_a_style_that_weighs_them(home, tmp_path):
    project = make_project(home, tmp_path)
    src = Path(read(project)["sources"][0]["path"])
    (cache.source_dir(src) / SCENES_FILE).unlink()
    assert scores_scenes(get_style("gaming"))
    assert not scores_scenes(get_style("funny"))
    assert features_of(project, "gaming") == {"scenes"}  # weighs scenes: a full pass
    assert features_of(project, "funny") == set()  # edge windows, decoded when needed


def test_a_long_source_needs_its_full_scene_pass_for_any_style(home, tmp_path):
    project = make_project(home, tmp_path)
    hl = read(project)
    hl["sources"][0]["duration"] = LONG_FILE_S + 60.0  # no edge windows that long
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    (cache.source_dir(Path(hl["sources"][0]["path"])) / SCENES_FILE).unlink()
    assert features_of(project, "funny") == {"scenes"}


def test_scenes_off_needs_no_scene_pass(home, tmp_path):
    project = make_project(home, tmp_path, scenes=False)
    src = Path(read(project)["sources"][0]["path"])
    (cache.source_dir(src) / SCENES_FILE).unlink()
    assert features_of(project, "gaming") == set()


def test_an_event_layer_the_style_plans_and_did_not_run_needs_analyze(home, tmp_path, monkeypatch):
    project = make_project(home, tmp_path)  # gameplay layers: audio, ocr
    monkeypatch.setattr(rerank, "_events_extra", lambda: True)
    plan = analyze.LayerPlan(
        layers={"crashes": ("crash",), "reactions": ("audio", "voice"), "keyframes": ("visual",)}
    )
    game = analyze.LayerPlan(layers={"reactions": ("audio",), "keyframes": ("ocr",)})
    asked: list[str] = []

    def plan_layers(style, sources, skip, cat=None, visual_index=False, cuda=None, quiet=False):
        asked.append(cat)
        assert sources == []  # no telemetry probe of the sources
        return game if cat == "gameplay" else plan

    monkeypatch.setattr(analyze, "plan_layers", plan_layers)
    got = features_of(project, "action")
    assert got == {"layer:voice", "layer:visual", "layer:crash"}
    assert asked == ["action", "action"]  # the plan with a GPU assumed, then the real one
    asked.clear()
    assert (
        features_of(project, "funny") == set()
    )  # gameplay: audio and ocr ran, the first plan is covered
    assert asked == ["gameplay"]


def test_the_chat_only_light_index_never_needs_analyze(home, tmp_path, monkeypatch):
    """#989: an older project analyzed without a GPU has no light frame index, and no ranking
    reads it: rerank must not ask for an analysis because of it."""
    project = make_project(home, tmp_path)
    monkeypatch.setattr(rerank, "_events_extra", lambda: True)
    plan = analyze.LayerPlan(layers={"keyframes": ("visual_light",), "crashes": ("crash",)})
    monkeypatch.setattr(analyze, "plan_layers", lambda *a, **k: plan)
    assert features_of(project, "action") == {"layer:crash"}


def test_a_style_with_overlays_needs_no_overlay_layer_rerank_asks_no_analyze(
    home, tmp_path, monkeypatch
):
    """#1485: the overlay layer is off by default, so a project without it is ready for a style
    that looks for overlays (commentary: lower-thirds)."""
    project = make_project(home, tmp_path, layers=("audio", "ocr"))
    monkeypatch.setattr(rerank, "_events_extra", lambda: True)
    monkeypatch.setattr(analyze, "EVENTS_MODULES", ("json",))
    assert features_of(project, "commentary") == set()


@pytest.fixture
def events_run(monkeypatch):
    """``run_events`` of a project made by :func:`make_project`, its detectors faked: a layer
    that runs finds and caches nothing but empty results; a layer left out reads what the
    earlier runs cached. ``go(project, layers, only=(), cached_ocr=True, audio=None, ...)``:
    ``audio``: other audio thresholds (a cache miss for a layer left out); ``silent``: file
    names without audio; ``no_preset``: the OCR finds no HUD preset; ``voice_fails``, ``visual_fails``: file
    names whose voice or visual layer fails; ``crash_fails``: the crash layer raises, in a stage that
    suppresses errors as ``analyze``'s does."""
    import contextlib  # noqa: PLC0415

    from cutpoint import crash  # noqa: PLC0415
    from cutpoint.events import audio_events, pipeline, visual, voice  # noqa: PLC0415
    from cutpoint.events.common import layer_cache_path  # noqa: PLC0415
    from events_fakes import stub_run_events  # noqa: PLC0415

    ocr_cached: set[tuple[str, int]] = set()
    voiced: set[tuple[str, int]] = set()
    seen: set[tuple[str, int]] = set()  # sources with a visual layer

    def key(s) -> tuple[str, int]:  # a replaced file has nothing cached
        return s.path.name, s.path.stat().st_size

    def detect_audio(s, det, params, force=False):
        cpath = layer_cache_path(s.cdir, "audio", params.key())
        if det is not None and s.audio_parts:
            cache.save_json(cpath, {"events": [], "tracks_v": audio_events.TRACKS_VERSION})
        return (cache.load_json(cpath) or {}).get("events", [])

    @contextlib.contextmanager
    def quiet(name):
        with contextlib.suppress(RuntimeError):
            yield

    def go(
        project,
        layers,
        only=(),
        cached_ocr=True,
        audio=None,
        silent=(),
        no_preset=False,
        voice_fails=(),
        visual_fails=(),
        crash_fails=False,
    ):
        srcs = [
            SimpleNamespace(
                path=Path(s["path"]),
                name=Path(s["path"]).name,
                cdir=cache.source_dir(Path(s["path"])),
                audio_parts=[] if Path(s["path"]).name in silent else [1],
                io_path=Path(s["path"]),
            )
            for s in read(project)["sources"]
        ]

        def detect_ocr(s, params, engine, make_engine=None, **kw):
            if no_preset:
                return [], {"skipped": "no preset"}
            if make_engine is None and key(s) not in ocr_cached:
                return [], {"skipped": "not cached"}
            ocr_cached.add(key(s))
            return [], {}

        def run_voice(part, params, force=False, det=None, errors=None):
            for s in part:
                if s.name in voice_fails:
                    (errors if errors is not None else []).append(RuntimeError("voice broke"))
                else:
                    voiced.add(key(s))
            return {}

        def run_visual(part, params, force=False, bad=None, handoff=None, errors=None, redo=False):
            for s in part:
                if s.name in visual_fails:
                    (errors if errors is not None else []).append(RuntimeError("visual broke"))
                else:
                    seen.add(key(s))
            return {}

        def detect_project(project, **kw):
            if crash_fails:
                raise RuntimeError("crash broke")
            (project / "crashes.json").write_text("{}", encoding="utf-8")

        stub_run_events(monkeypatch, srcs, read_highlights=True)
        monkeypatch.setattr(pipeline, "has_cached_events", audio_events.has_cached_events)
        monkeypatch.setattr(pipeline, "has_no_audio", audio_events.has_no_audio)
        monkeypatch.setattr(pipeline, "detect_audio_events", detect_audio)
        monkeypatch.setattr(
            pipeline, "PannsDetector", lambda: SimpleNamespace(device="cpu", close=lambda: None)
        )
        monkeypatch.setattr(pipeline, "detect_ocr_events", detect_ocr)
        monkeypatch.setattr(voice, "run_layer", run_voice)
        monkeypatch.setattr(
            voice,
            "needs_run",
            lambda part, params, force=False: any(key(s) not in voiced for s in part),
        )
        monkeypatch.setattr(visual, "run_layer", run_visual)
        monkeypatch.setattr(pipeline, "_has_visual", lambda s, params: key(s) in seen)
        monkeypatch.setattr(pipeline, "_has_voice", lambda s: key(s) in voiced)
        monkeypatch.setattr(crash, "detect_project", detect_project)
        monkeypatch.setattr(pipeline, "game_key_for_path", lambda *a: "none")
        monkeypatch.setattr(pipeline, "load_preset", lambda *a: None)
        monkeypatch.setattr(pipeline, "select_windows", lambda *a, **k: [])
        monkeypatch.setattr(pipeline, "describe_windows", lambda *a, **k: ([], {"cached": 0}))
        monkeypatch.setattr(pipeline, "kept_dialogue", lambda *a: [])
        pipeline.run_events(
            project,
            layers=layers,
            only=only,
            audio=audio,
            discover=False,
            cached_ocr=cached_ocr,
            stage=quiet,
        )

    go.forget = lambda: (voiced.clear(), seen.clear())  # the caches were pruned
    return go


@pytest.fixture
def planned(monkeypatch):
    """A style that plans the audio and ocr layers on a machine with the events extra."""
    monkeypatch.setattr(rerank, "_events_extra", lambda: True)
    plan = analyze.LayerPlan(layers={"reactions": ("audio",), "keyframes": ("ocr",)})
    monkeypatch.setattr(analyze, "plan_layers", lambda *a, **k: plan)


def layers_missing(project: Path, style: str = "funny") -> set[str]:
    return {f for f in features_of(project, style) if f.startswith("layer:")}


def test_a_partial_events_run_keeps_the_layers_that_ran_before(home, tmp_path, planned, events_run):
    """#1873: events --layers overlay after a full analysis: audio and ocr still count."""
    project = make_project(home, tmp_path, layers=())
    events_run(project, ("audio", "ocr", "vlm"))
    assert layers_missing(project) == set()
    events_run(project, ("overlay",))
    ev = json.loads((project / "events.json").read_text(encoding="utf-8"))
    assert ev["settings"]["layers"] == ["overlay"]  # the last run's
    assert layers_missing(project) == set()
    events_run(project, ("audio",))
    assert layers_missing(project) == set()  # a plain run of fewer layers too


def test_a_layer_that_never_ran_still_needs_analyze(home, tmp_path, planned, events_run):
    project = make_project(home, tmp_path, layers=())
    events_run(project, ("audio",), cached_ocr=False)
    events_run(project, ("overlay",), cached_ocr=False)
    assert layers_missing(project) == {"layer:ocr"}


def test_a_layer_that_ran_for_some_sources_only_is_not_counted(home, tmp_path, planned, events_run):
    project = make_project(home, tmp_path, layers=())
    events_run(project, ("audio", "ocr"), only=("s0.mp4",))
    assert layers_missing(project) == {"layer:audio", "layer:ocr"}
    events_run(project, ("audio",), only=("s1.mp4",))
    assert layers_missing(project) == {"layer:audio", "layer:ocr"}  # the file holds s1 only


def test_a_run_on_some_sources_drops_the_events_of_the_others(home, tmp_path, planned, events_run):
    """#1873: events.json after ``--only`` holds the events of those sources only, so the
    layers of the others are not in it."""
    project = make_project(home, tmp_path, layers=())
    events_run(project, ("audio", "ocr", "vlm"))
    assert layers_missing(project) == set()
    events_run(project, ("overlay",), only=("s0.mp4",))
    assert layers_missing(project) == {"layer:audio", "layer:ocr"}


def test_a_replaced_source_has_its_layers_run_again(home, tmp_path, planned, events_run):
    project = make_project(home, tmp_path, layers=())
    events_run(project, ("audio", "ocr"))
    Path(read(project)["sources"][0]["path"]).write_bytes(b"a longer file")
    assert layers_missing(project) == {"layer:audio", "layer:ocr"}  # (its caches are gone too)
    events_run(project, ("audio",))
    assert layers_missing(project) == {"layer:ocr"}  # the old ocr run is not carried over


def test_ocr_left_out_without_its_cached_read_is_not_counted(home, tmp_path, planned, events_run):
    """#1873: ``analyze --style action`` runs the layers with ``cached_ocr`` off: no OCR
    events are read, so a style that needs them is not ready."""
    project = make_project(home, tmp_path, layers=())
    events_run(project, ("audio", "ocr"))
    assert layers_missing(project) == set()
    events_run(project, ("audio",), cached_ocr=False)
    assert layers_missing(project) == {"layer:ocr"}
    events_run(project, ("audio",))  # the cached read is there again
    assert layers_missing(project) == set()


def test_audio_left_out_with_other_thresholds_is_not_counted(home, tmp_path, planned, events_run):
    """#1873: the cached audio events are keyed on the thresholds: another set finds none."""
    project = make_project(home, tmp_path, layers=())
    events_run(project, ("audio", "ocr"))
    events_run(project, ("overlay",), audio=replace(AudioParams(), merge_gap_s=1.5))
    assert layers_missing(project) == {"layer:audio"}


def test_an_events_json_without_layers_ran_is_read_as_before(home, tmp_path, planned, events_run):
    """#1873: an older file has no per-source record: its layers count as before. A later run
    records what it found itself."""
    project = make_project(home, tmp_path, layers=("audio",))
    ev = json.loads((project / "events.json").read_text(encoding="utf-8"))
    assert "layers_ran" not in ev["settings"]
    assert features_of(project, "funny") == {"layer:ocr"}
    events_run(project, ("ocr",))  # the audio cache is not there (the old file's run is gone)
    assert layers_missing(project) == {"layer:audio"}


@pytest.fixture
def planned_all(monkeypatch):
    """A style that plans the audio, voice, ocr and crash layers."""
    monkeypatch.setattr(rerank, "_events_extra", lambda: True)
    plan = analyze.LayerPlan(
        layers={"reactions": ("audio", "voice"), "keyframes": ("ocr",), "crashes": ("crash",)}
    )
    monkeypatch.setattr(analyze, "plan_layers", lambda *a, **k: plan)


def test_ocr_without_a_hud_preset_counts_only_where_it_ran(home, tmp_path, planned, events_run):
    """#1873: a run that never ran the OCR layer has no entry for it; one that ran and found no
    preset has, and a later run without the layer keeps it."""
    project = make_project(home, tmp_path, layers=())
    events_run(project, ("audio",), no_preset=True)
    assert layers_missing(project) == {"layer:ocr"}  # never ran
    events_run(project, ("audio", "ocr"), no_preset=True)
    assert layers_missing(project) == set()  # ran, nothing to read it with
    events_run(project, ("overlay",), no_preset=True)
    assert layers_missing(project) == set()  # ocr: its entry stays; audio: its cache is read
    events_run(project, ("overlay",), no_preset=True, only=("s0.mp4",))
    assert layers_missing(project) == {"layer:audio", "layer:ocr"}  # s1 is not in the file


def test_a_source_without_audio_keeps_its_audio_entry(home, tmp_path, planned, events_run):
    project = make_project(home, tmp_path, layers=())
    events_run(project, ("audio", "ocr"), silent=("s1.mp4",))
    assert layers_missing(project) == set()
    events_run(project, ("overlay",), silent=("s1.mp4",))
    assert layers_missing(project) == set()  # s0's cache is read, s1 has nothing to read
    events_run(project, ("overlay",), silent=("s1.mp4",), only=("s0.mp4",))
    assert layers_missing(project) == {"layer:audio", "layer:ocr"}


def test_a_failed_voice_layer_is_not_counted(home, tmp_path, planned_all, events_run):
    project = make_project(home, tmp_path, layers=())
    events_run(project, ("audio", "ocr", "voice"), voice_fails=("s1.mp4",))
    assert layers_missing(project) == {"layer:voice", "layer:crash"}
    events_run(project, ("overlay",), voice_fails=("s1.mp4",))
    assert layers_missing(project) == {"layer:voice", "layer:crash"}  # not carried on
    events_run(project, ("voice",))
    assert layers_missing(project) == {"layer:crash"}  # now it has grids for both
    events_run(project, ("overlay",))
    assert layers_missing(project) == {"layer:crash"}  # and a later run keeps them


def test_a_failed_visual_layer_is_not_counted(home, tmp_path, monkeypatch, events_run):
    monkeypatch.setattr(rerank, "_events_extra", lambda: True)
    plan = analyze.LayerPlan(layers={"keyframes": ("visual",)})
    monkeypatch.setattr(analyze, "plan_layers", lambda *a, **k: plan)
    project = make_project(home, tmp_path, layers=())
    events_run(project, ("visual",), visual_fails=("s0.mp4",))
    assert layers_missing(project) == {"layer:visual"}
    events_run(project, ("overlay",))
    assert layers_missing(project) == {"layer:visual"}
    events_run(project, ("visual",))
    events_run(project, ("overlay",))
    assert layers_missing(project) == set()


@pytest.fixture
def planned_cam(monkeypatch):
    """A style that plans the audio, voice, ocr, visual and crash layers."""
    monkeypatch.setattr(rerank, "_events_extra", lambda: True)
    plan = analyze.LayerPlan(
        layers={
            "reactions": ("audio", "voice"),
            "keyframes": ("ocr", "visual"),
            "crashes": ("crash",),
        }
    )
    monkeypatch.setattr(analyze, "plan_layers", lambda *a, **k: plan)


FULL = ("audio", "ocr", "voice", "visual", "crash")


def test_voice_and_visual_caches_that_are_gone_are_not_counted(
    home, tmp_path, planned_cam, events_run
):
    """#1873: a pruned cache holds no results any more, whatever an earlier run recorded."""
    project = make_project(home, tmp_path, layers=())
    events_run(project, FULL)
    assert layers_missing(project) == set()
    events_run(project, ("overlay",))
    assert layers_missing(project) == set()  # the caches are there
    events_run(project, ("audio", "ocr"))  # a talk style's analysis
    assert layers_missing(project) == set()
    events_run.forget()
    events_run(project, ("audio",))
    assert layers_missing(project) == {"layer:voice", "layer:visual"}


def test_an_older_events_json_does_not_count_pruned_caches(home, tmp_path, planned_cam, events_run):
    project = make_project(home, tmp_path, layers=())
    events_run(project, FULL)
    path = project / "events.json"

    def older() -> None:  # as a file from before layers_ran
        ev = json.loads(path.read_text(encoding="utf-8"))
        del ev["settings"]["layers_ran"]
        ev["settings"]["layers"] = list(FULL)
        path.write_text(json.dumps(ev), encoding="utf-8")

    older()
    events_run(project, ("overlay",))
    assert layers_missing(project) == set()
    older()
    events_run.forget()
    events_run(project, ("overlay",))
    assert layers_missing(project) == {"layer:voice", "layer:visual"}


def test_the_caches_of_sources_outside_the_run_are_looked_at_too(
    home, tmp_path, planned_cam, events_run
):
    project = make_project(home, tmp_path, layers=())
    events_run(project, FULL)
    events_run.forget()
    events_run(project, ("audio", "ocr"), only=("s0.mp4",))
    ev = json.loads((project / "events.json").read_text(encoding="utf-8"))
    assert "voice" not in ev["settings"]["layers_ran"]
    assert "visual" not in ev["settings"]["layers_ran"]


def test_a_crash_layer_that_failed_is_not_counted(home, tmp_path, planned_all, events_run):
    project = make_project(home, tmp_path, layers=())
    events_run(project, ("audio", "ocr", "voice", "crash"), crash_fails=True)
    assert layers_missing(project) == {"layer:crash"}  # the stage kept the error from the run
    events_run(project, ("audio", "ocr", "voice", "crash"))
    assert layers_missing(project) == set()
    events_run(project, ("overlay",))
    assert layers_missing(project) == set()
    (project / "crashes.json").unlink()  # its result is gone
    events_run(project, ("overlay",))
    assert layers_missing(project) == {"layer:crash"}


def test_an_older_events_json_of_some_sources_counts_no_layer(home, tmp_path, planned):
    """#1873: an events.json without layers_ran, made with --only: its layers are not those of
    the other sources."""
    project = make_project(home, tmp_path, layers=("audio", "ocr"))
    path = project / "events.json"
    ev = json.loads(path.read_text(encoding="utf-8"))
    both = ev["sources"]
    ev["sources"] = both[:1]
    path.write_text(json.dumps(ev), encoding="utf-8")
    assert features_of(project, "funny") == {"layer:audio", "layer:ocr"}
    ev["sources"] = [
        s.replace("/footage/", "//footage/") for s in both
    ]  # the same files, spelled otherwise
    path.write_text(json.dumps(ev), encoding="utf-8")
    assert features_of(project, "funny") == set()


def test_no_events_extra_needs_no_layer(home, tmp_path):
    project = make_project(home, tmp_path, layers=())
    assert features_of(project, "action") == set()


def test_dialogue_never_read_is_a_note_only(home, tmp_path):
    project = make_project(home, tmp_path, style="funny", layers=("audio",))
    got = rerank.readiness(project, read(project), get_style("gaming"))
    assert got.ready
    (note,) = got.notes
    assert "Dialogue was never read" in note
    ev = json.loads((project / "events.json").read_text(encoding="utf-8"))
    ev["events"] = [{"kind": "text", "type": "dialogue", "source": "x", "start": 1.0}]
    (project / "events.json").write_text(json.dumps(ev), encoding="utf-8")
    assert rerank.readiness(project, read(project), get_style("gaming")).notes == []
    assert rerank.readiness(project, read(project), get_style("funny")).notes == []


def test_an_injected_cuda_answer_is_used_instead_of_torch(home, tmp_path, monkeypatch):
    project = make_project(home, tmp_path)  # gameplay layers: audio, ocr
    monkeypatch.setattr(rerank, "_events_extra", lambda: True)
    monkeypatch.setattr(analyze, "EVENTS_MODULES", ())  # the extra is "installed"
    monkeypatch.setattr(analyze.event_paths, "missing_files", lambda layers: [])  # models there

    def boom() -> bool:
        raise AssertionError("torch's own CUDA check ran")

    monkeypatch.setattr(analyze, "_cuda", boom)
    calls: list[int] = []

    def probe() -> bool:
        calls.append(1)
        return False

    miss = rerank.readiness(project, read(project), get_style("action"), probe).missing
    assert calls, "the injected CUDA answer was never asked"
    assert "layer:visual" not in {m.feature for m in miss}  # no GPU: the visual layer is skipped


# --------------------------------------------------------------------------- ranking and ids
def test_each_ranking_starts_a_new_warning_run(home, tmp_path, monkeypatch):
    # #1226: the ui preview calls ranked() in the long-running process
    calls: list[int] = []
    monkeypatch.setattr(eventtypes, "new_run", lambda: calls.append(1))
    project = make_project(home, tmp_path)
    hl = read(project)
    calls.clear()
    for _ in range(2):
        rerank.ranked(project, hl, get_style("funny"))
    assert len(calls) == 2


def test_the_preview_equals_the_saved_ranking_and_writes_nothing(home, tmp_path):
    project = make_project(home, tmp_path)
    files = {p.name: p.read_bytes() for p in project.iterdir()}
    preview = rerank.rerank(project, get_style("funny"), dry_run=True)
    assert not preview.saved and preview.backup is None
    assert {p.name: p.read_bytes() for p in project.iterdir()} == files  # nothing written
    saved = rerank.rerank(project, get_style("funny"))
    assert saved.saved
    assert saved.after["candidates"] == preview.after["candidates"]
    assert saved.after["suggested_top"] == preview.after["suggested_top"]
    assert read(project)["candidates"] == preview.after["candidates"]
    assert read(project)["style"] == "funny"


def test_the_backup_of_an_old_file_keeps_no_ollama_login(home, tmp_path):
    """A639 (F1): an older highlights.json with a login: neither the new file nor the backup
    (which Undo brings back) keeps it, and the backup is the one settings.rerank_backup names."""

    project = make_project(home, tmp_path, ollama_url="http://alice:s3c@ret@myhost:11434")
    res = rerank.rerank(project, get_style("commentary"))
    kept = (project / projectfiles.RERANK_BACKUP).read_bytes()
    for raw in (kept, (project / "highlights.json").read_bytes()):
        assert b"s3c" not in raw and b"alice" not in raw
    assert json.loads(kept)["settings"]["ollama_url"] == "http://myhost:11434"
    assert res.after["settings"]["rerank_backup"] == reanalyze.backup_digest(kept)


def test_a_save_over_a_file_with_an_ollama_login_is_sealed_as_saved(home, tmp_path):
    """A639: the saved file (without the login) matches its seal, so Undo stays offered."""
    project = make_project(home, tmp_path, ollama_url="http://user:pass@host:11434")
    res = rerank.rerank(project, get_style("commentary"))
    saved = read(project)
    assert saved["settings"]["ollama_url"] == "http://host:11434"
    assert saved["settings"][rerank.UNDO]["seal"] == rerank.seal(saved)
    assert res.after["settings"]["ollama_url"] == "http://host:11434"


def test_save_keeps_the_earlier_file_as_the_backup(home, tmp_path):
    project = make_project(home, tmp_path)
    before = (project / "highlights.json").read_bytes()
    res = rerank.rerank(project, get_style("commentary"))
    assert res.backup == project / projectfiles.RERANK_BACKUP
    assert (project / projectfiles.RERANK_BACKUP).read_bytes() == before
    rerank.rerank(project, get_style("funny"))  # one backup: the file just before
    assert json.loads((project / projectfiles.RERANK_BACKUP).read_bytes())["style"] == "commentary"


def test_swap_round_trip_restores_each_ranking_and_writes_as_save_json(home, tmp_path):
    """swap: Undo puts the ranking before back (ids and candidates), Redo the re-ranked one;
    highlights.json holds the bytes cache.save_json writes for its object (A412)."""
    project = make_project(home, tmp_path)
    first = read(project)
    second = rerank.rerank(project, get_style("funny")).after
    found = rerank.undo_target(project, read(project))
    assert found is not None and found[0]["style"] == "gaming" and found[1] is False
    base = reanalyze.backup_digest((project / "highlights.json").read_bytes())
    before, now, undone = rerank.swap(project, base)
    assert undone is True and before["style"] == "funny" and now["style"] == "gaming"
    assert ids(read(project)) == ids(first) and read(project)["candidates"] == first["candidates"]
    raw = (project / "highlights.json").read_bytes()
    assert raw == cache.json_bytes(read(project))
    cache.save_json(tmp_path / "saved.json", read(project))
    assert raw == (tmp_path / "saved.json").read_bytes()
    assert rerank.undo_target(project, read(project))[1] is True  # the next swap is a Redo
    _, now, undone = rerank.swap(project, reanalyze.backup_digest(raw))
    assert undone is False and ids(read(project)) == ids(second)
    assert read(project)["candidates"] == second["candidates"]
    assert not [f for f in project.iterdir() if f.suffix == ".tmp"]


def test_swap_refuses_a_stale_base_and_has_nothing_without_a_backup(home, tmp_path):
    project = make_project(home, tmp_path)
    raw = (project / "highlights.json").read_bytes()
    assert rerank.swap(project, reanalyze.backup_digest(raw)) is None  # never re-ranked
    rerank.rerank(project, get_style("funny"))
    with pytest.raises(StaleRankingError):
        rerank.swap(project, "not-the-key")


def test_json_bytes_is_what_save_json_writes(tmp_path):
    data = {"a": "line\nbreak", "b": ["é", 1.5, None], "c": {"d": True}}
    cache.save_json(tmp_path / "x.json", data)
    assert (tmp_path / "x.json").read_bytes() == cache.json_bytes(data)


def test_the_same_style_keeps_every_id(home, tmp_path):
    project = make_project(home, tmp_path)
    hl = read(project)
    res = rerank.rerank(project, get_style("gaming"))
    assert ids(res.after) == ids(hl)
    assert [c["start"] for c in res.after["candidates"]] == [c["start"] for c in hl["candidates"]]
    assert res.after["settings"]["last_candidate_id"] == hl["settings"]["last_candidate_id"]


def test_unchanged_spans_keep_their_id_and_new_ones_come_after_the_last(home, tmp_path):
    project = make_project(home, tmp_path)
    preview = rerank.rerank(project, get_style("funny"), dry_run=True).after
    target = preview["candidates"][2]  # a span the funny ranking has
    hl = read(project)
    hl["candidates"][0].update(
        id="h007", source=target["source"], start=target["start"], end=target["end"]
    )
    hl["candidates"] = [hl["candidates"][0]] + [
        c for c in hl["candidates"][1:] if c["id"] != "h007"
    ]
    hl["settings"]["last_candidate_id"] = 500  # ids up to here were given once
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    after = rerank.rerank(project, get_style("funny")).after
    by_span = {reanalyze.span_key(c): c["id"] for c in after["candidates"]}
    assert by_span[reanalyze.span_key(target)] == "h007"
    others = sorted(int(i[1:]) for i in ids(after) if i != "h007")
    assert others == list(range(501, 501 + len(after["candidates"]) - 1))
    assert after["settings"]["last_candidate_id"] == 500 + len(after["candidates"]) - 1
    assert len(set(ids(after))) == len(after["candidates"])


def _by_span(hl: dict[str, Any]) -> dict[tuple[str, float, float], str]:
    return {reanalyze.span_key(c): c["id"] for c in hl["candidates"]}


def _a_to_b(home: Path, tmp_path: Path) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """A gaming project re-ranked to funny: the project, the gaming ranking and the funny one
    (which drops gaming spans and adds spans of its own)."""
    project = make_project(home, tmp_path)
    a = read(project)
    b = rerank.rerank(project, get_style("funny")).after
    assert set(_by_span(a)) - set(_by_span(b)), "funny drops no gaming span"
    assert b["settings"]["last_candidate_id"] > a["settings"]["last_candidate_id"]
    return project, a, b


def test_switching_style_and_back_restores_the_ids(home, tmp_path):
    """#1005: gaming -> funny -> gaming gives every gaming span its gaming id back, from the
    backup for the spans funny dropped; last_candidate_id stays where funny took it."""
    project, a, b = _a_to_b(home, tmp_path)
    preview = rerank.rerank(project, get_style("gaming"), dry_run=True).after
    back = rerank.rerank(project, get_style("gaming")).after
    assert back["candidates"] == preview["candidates"]  # the preview gives the ids back too
    assert back["settings"]["last_candidate_id"] == preview["settings"]["last_candidate_id"]
    assert back["settings"]["rerank_backup"] == preview["settings"]["rerank_backup"]
    assert back["settings"]["rerank_backup"] == reanalyze.backup_digest(
        (project / projectfiles.RERANK_BACKUP).read_bytes()
    )
    assert _by_span(back) == _by_span(a)
    assert back["settings"]["last_candidate_id"] == b["settings"]["last_candidate_id"]
    assert json.loads((project / projectfiles.RERANK_BACKUP).read_bytes())["style"] == "funny"


def test_a_backup_id_another_span_has_is_not_given_again(home, tmp_path):
    """#1005: the current ranking's ids come first; a backup id it gives to another span is
    not reused, and the span that had it there gets a new id."""
    project, a, b = _a_to_b(home, tmp_path)
    dropped = next(k for k in _by_span(a) if k not in _by_span(b))
    taken = _by_span(a)[dropped]
    other = next(c for c in a["candidates"] if reanalyze.span_key(c) != dropped)
    kept = b["candidates"][0]  # the funny ranking names another gaming span with that id
    kept.update(id=taken, source=other["source"], start=other["start"], end=other["end"])
    (project / "highlights.json").write_text(json.dumps(b), encoding="utf-8")
    back = rerank.rerank(project, get_style("gaming")).after
    got = _by_span(back)
    assert got[reanalyze.span_key(kept)] == taken
    assert int(got[dropped][1:]) > b["settings"]["last_candidate_id"]
    assert len(set(got.values())) == len(back["candidates"])


@pytest.mark.parametrize("backup", [b"{not json", b'{"candidates": [{"id": "h001"}]}', b"[]"])
def test_a_backup_that_cannot_be_read_is_ignored(home, tmp_path, backup):
    project, _, b = _a_to_b(home, tmp_path)
    (project / projectfiles.RERANK_BACKUP).write_bytes(backup)
    back = rerank.rerank(project, get_style("gaming")).after
    got, was, last = _by_span(back), _by_span(b), b["settings"]["last_candidate_id"]
    for key, i in got.items():  # funny's ids kept, the spans only gaming had are new
        assert i == was[key] if key in was else int(i[1:]) > last
    assert len(set(got.values())) == len(back["candidates"])


def test_a_linked_backup_with_other_ids_for_a_shared_span_is_ignored(home, tmp_path):
    """#1005 review F2: highlights.json numbered anew by hand, its link to the backup kept: a
    span both files have has another id in each, so the backup is stale and gives no id
    back."""
    project, a, b = _a_to_b(home, tmp_path)
    shared = a["candidates"][0]
    b["candidates"].append(
        {**b["candidates"][-1], **{k: shared[k] for k in ("source", "start", "end")}}
    )
    for n, c in enumerate(b["candidates"], 1):  # renumbered from h001, the shared span too
        c["id"] = f"h{n:03d}"
    assert _by_span(b)[reanalyze.span_key(shared)] != shared["id"]
    (project / "highlights.json").write_text(json.dumps(b), encoding="utf-8")
    back = rerank.rerank(project, get_style("gaming")).after
    got, was = _by_span(back), _by_span(b)
    last = max(b["settings"]["last_candidate_id"], a["settings"]["last_candidate_id"])
    for key, i in got.items():  # no id from the backup: kept from b, or new
        assert i == was[key] if key in was else int(i[1:]) > last
    assert len(set(got.values())) == len(back["candidates"])


def _renumbered(b: dict[str, Any], *, linked: bool) -> dict[str, Any]:
    """``b`` as a fresh analysis would leave it: numbered from h001, one moment dropped since
    (its id free again) and, unless ``linked``, no link to the backup."""
    fresh = json.loads(json.dumps(b))
    fresh["candidates"] = fresh["candidates"][:-1]
    for n, c in enumerate(fresh["candidates"], 1):
        c["id"] = f"h{n:03d}"
    fresh["settings"]["last_candidate_id"] = len(fresh["candidates"]) + 1
    if not linked:
        fresh["settings"].pop("rerank_backup")
    return fresh


@pytest.mark.parametrize("linked", [False, True])
def test_a_backup_the_ranking_is_not_linked_to_gives_no_id(home, tmp_path, linked):
    """#1005 review F5: after a fresh analysis (no settings.rerank_backup) that shares no span
    with the backup, the backup gives no id back, even an id that is free again. The same
    file still linked to it (the control) does."""
    project, a, b = _a_to_b(home, tmp_path)
    fresh = _renumbered(b, linked=linked)
    (project / "highlights.json").write_text(json.dumps(fresh), encoding="utf-8")
    back = rerank.rerank(project, get_style("gaming")).after
    got, was = _by_span(back), _by_span(fresh)
    restored = {k: i for k, i in got.items() if k not in was and _by_span(a).get(k) == i}
    assert bool(restored) is linked
    if not linked:
        last = fresh["settings"]["last_candidate_id"]
        assert all(i == was[k] if k in was else int(i[1:]) > last for k, i in got.items())
    assert len(set(got.values())) == len(back["candidates"])


def test_a_plain_reanalyze_keeps_the_link_to_the_backup(home, tmp_path, monkeypatch):
    """#1005 review F5: the re-analysis of cutpoint events between two reranks records the
    link again, so the backup still gives ids back; rerank --analyze links its own backup."""
    project, _, b = _a_to_b(home, tmp_path)
    got = _captured_analyze(monkeypatch)
    reanalyze.reanalyze(project)
    assert got["rerank_backup"] == b["settings"]["rerank_backup"]
    monkeypatch.setattr(
        rerank, "readiness", lambda *x: rerank.Readiness([rerank.Missing("x", "y")])
    )
    raw = (project / "highlights.json").read_bytes()
    rerank.rerank(project, get_style("gaming"), analyze_missing=True)
    assert got["rerank_backup"] == reanalyze.backup_digest(raw)
    assert (project / projectfiles.RERANK_BACKUP).read_bytes() == raw


def test_rerank_analyze_restores_the_ids_from_the_backup_it_replaces(home, tmp_path, monkeypatch):
    """#1005 with --analyze: the backup before this rerank's own (gaming) gives the ids back;
    last_candidate_id stays where funny took it."""
    project, a, b = _a_to_b(home, tmp_path)
    monkeypatch.setattr(
        rerank, "readiness", lambda *x: rerank.Readiness([rerank.Missing("x", "y")])
    )
    got = _captured_analyze(monkeypatch)
    rerank.rerank(project, get_style("gaming"), analyze_missing=True)
    assert json.loads((project / projectfiles.RERANK_BACKUP).read_bytes())["style"] == "funny"
    assert got["last_candidate_id"] == b["settings"]["last_candidate_id"]
    assert {k: i for k, i in got["ids"].items() if k in _by_span(a)} == _by_span(a)
    assert {k: i for k, i in got["ids"].items() if k in _by_span(b)} == _by_span(b)


def test_the_new_style_replaces_the_style_fields(home, tmp_path):
    project = make_project(home, tmp_path)
    after = rerank.rerank(project, get_style("commentary")).after
    style = get_style("commentary")
    assert (after["style"], after["style_kind"], after["style_base"]) == (
        "commentary",
        style.kind,
        style.base,
    )
    st = after["settings"]
    assert st["weights"] == style.weights and st["target_total"] == style.target_total
    assert st["reranked"] == {"from": "gaming", "requested": None}
    assert st["style_requested"] == "commentary"
    assert after["timings"]["total_s"] == 900.0 and "rerank_s" in after["timings"]
    assert {c["source_index"] for c in after["candidates"]} <= {0, 1}


def test_an_auto_project_keeps_its_detection_and_records_the_choice(home, tmp_path):
    detection = {"category": "gameplay", "emphasis": "hype", "style": "gaming"}
    project = make_project(home, tmp_path, style_requested="auto")
    hl = read(project)
    hl["detection"] = detection
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    after = rerank.rerank(project, get_style("funny")).after
    assert after["detection"] == detection
    assert after["settings"]["style_requested"] == "funny"
    assert after["settings"]["reranked"] == {"from": "gaming", "requested": "auto"}


def test_an_analyze_override_of_must_include_crash_is_kept(home, tmp_path):
    project = make_project(home, tmp_path, must_include_crash=0.9)
    after = rerank.rerank(project, get_style("action")).after
    assert after["settings"]["must_include_crash"] == 0.9
    plain = make_project(home / "other", tmp_path / "other")
    assert rerank.rerank(plain, get_style("action")).after["settings"]["must_include_crash"] == (
        get_style("action").must_include_crash
    )


def test_a_save_with_the_previewed_key_writes(home, tmp_path):
    project = make_project(home, tmp_path)
    token = reanalyze.backup_digest((project / "highlights.json").read_bytes())
    res = rerank.rerank(project, get_style("funny"), expect=token)
    assert res.saved and read(project)["style"] == "funny"
    assert (project / projectfiles.RERANK_BACKUP).exists()


def test_a_save_with_a_stale_key_raises_before_any_write(home, tmp_path):
    project = make_project(home, tmp_path)
    token = reanalyze.backup_digest((project / "highlights.json").read_bytes())
    rerank.rerank(project, get_style("commentary"))  # another ranking ran meanwhile
    files = {p.name: p.read_bytes() for p in project.iterdir()}
    with pytest.raises(StaleRankingError):
        rerank.rerank(project, get_style("funny"), expect=token)
    assert {p.name: p.read_bytes() for p in project.iterdir()} == files
    assert read(project)["style"] == "commentary"


def test_a_stale_key_is_the_stale_error_code():
    assert jsonout.error_code(StaleRankingError("x")) == "stale"


def test_a_save_waits_for_no_other_run_but_a_preview_reads(home, tmp_path):
    project = make_project(home, tmp_path)
    with folders.swap_lock(project / runstate.LOCK_NAME, project):
        assert rerank.rerank(project, get_style("funny"), dry_run=True).after["style"] == "funny"
    lock = folders.lock_path(project / runstate.LOCK_NAME)
    lock.write_text(json.dumps({"pid": 1, "host": "elsewhere", "token": "t"}), encoding="utf-8")
    with pytest.raises(FolderBusyError):
        rerank.rerank(project, get_style("funny"))
    assert read(project)["style"] == "gaming"


# --------------------------------------------------------------------------- refused, --analyze
def test_refused_names_the_missing_features_and_the_command(home, tmp_path):
    project = make_project(home, tmp_path)
    with pytest.raises(NeedsAnalyzeError) as got:
        rerank.rerank(project, get_style("action-cam"))
    err = got.value
    assert err.command == "cutpoint rerank p --style action-cam --analyze"
    assert [m["feature"] for m in err.missing] == ["action_cam"]
    assert err.command in str(err)
    assert not (project / projectfiles.RERANK_BACKUP).exists()


def test_analyze_runs_reanalyze_with_the_style_when_refused(home, tmp_path, monkeypatch):
    project = make_project(home, tmp_path)
    before = (project / "highlights.json").read_bytes()
    called: list[Any] = []

    def fake_reanalyze(p: Path, style=None, *, backup=None, rerank_backup=None) -> Path:
        called.append((p, style.name))
        assert (
            p / projectfiles.RERANK_BACKUP
        ).read_bytes() == before  # written before analyze replaces it
        hl = read(p)
        hl.update(style=style.name, candidates=[])
        (p / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
        return p / "highlights.json"

    monkeypatch.setattr(reanalyze, "reanalyze", fake_reanalyze)
    with pytest.raises(NeedsAnalyzeError):  # a preview never analyzes
        rerank.rerank(project, get_style("action-cam"), dry_run=True, analyze_missing=True)
    assert called == []
    res = rerank.rerank(project, get_style("action-cam"), analyze_missing=True)
    assert called == [(project, "action-cam")]
    assert res.analyzed and res.saved and res.after["style"] == "action-cam"
    assert (project / projectfiles.RERANK_BACKUP).read_bytes() == before


def test_a_360_project_names_360_analyze_and_analyze_refuses_it(home, tmp_path, monkeypatch):
    project = make_project(home, tmp_path)
    (project / "pano.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(reanalyze, "reanalyze", lambda *a, **k: pytest.fail("analyzed"))
    with pytest.raises(NeedsAnalyzeError) as got:
        rerank.rerank(project, get_style("funny"), analyze_missing=True)
    assert got.value.command == "cutpoint 360 analyze p --style funny"
    assert got.value.command in str(got.value)
    assert not (project / projectfiles.RERANK_BACKUP).exists()
    assert rerank.analyze_command(project, get_style("action-cam")) == (
        "cutpoint 360 analyze p --style action-cam"
    )
    args = cli.build_parser().parse_args(["360", "analyze", "p", "--style", "funny"])
    assert (args.project, args.style) == ("p", "funny")


def test_analyze_is_not_run_when_the_fast_path_can(home, tmp_path, monkeypatch):
    project = make_project(home, tmp_path)
    monkeypatch.setattr(reanalyze, "reanalyze", lambda *a, **k: pytest.fail("analyzed"))
    assert not rerank.rerank(project, get_style("funny"), analyze_missing=True).analyzed


def _captured_analyze(monkeypatch) -> dict[str, Any]:
    got: dict[str, Any] = {}

    def fake(target, style, out_dir, **kw):
        got.update(kw, style=style, target=target)
        return out_dir / "highlights.json"

    monkeypatch.setattr(analyze, "analyze", fake)
    return got


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True])
def test_an_unusable_earlier_total_is_not_passed_on(home, tmp_path, monkeypatch, bad):
    """#1479: a re-rank and a re-analysis take the earlier timings.total_s only when it is a
    finite time above 0."""
    project = make_project(home, tmp_path)
    hl = read(project)
    hl["timings"]["total_s"] = bad
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    seen: list[Any] = []
    real = analyze.rank_parts
    monkeypatch.setattr(
        analyze, "rank_parts", lambda *a, **k: seen.append(k["earlier_total_s"]) or real(*a, **k)
    )
    rerank.rerank(project, get_style("commentary"), dry_run=True)
    got = _captured_analyze(monkeypatch)
    reanalyze.reanalyze(project)
    assert seen[0] is None and got["earlier_total_s"] is None


def test_reanalyze_with_a_style_runs_its_layers_and_records_the_choice(home, tmp_path, monkeypatch):
    detection = {"category": "gameplay", "emphasis": "hype"}
    project = make_project(home, tmp_path, style_requested="auto")
    hl = read(project)
    hl["detection"] = detection
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    got = _captured_analyze(monkeypatch)
    reanalyze.reanalyze(project, get_style("funny"))
    assert got["style"].name == "funny"
    assert got["layers"] is True
    assert got["reranked"] == {"from": "gaming", "requested": "auto"}
    assert got["detection"] == detection  # kept as a record; the layers follow the style


def test_reanalyze_with_a_style_passes_the_earlier_ids(home, tmp_path, monkeypatch):
    project = make_project(home, tmp_path)
    hl = read(project)
    hl["settings"]["last_candidate_id"] = 300
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    got = _captured_analyze(monkeypatch)
    reanalyze.reanalyze(project, get_style("funny"))
    assert got["ids"] == {reanalyze.span_key(c): c["id"] for c in hl["candidates"]}
    assert got["last_candidate_id"] == 300
    got.clear()
    reanalyze.reanalyze(project)  # e.g. cutpoint events: the ids kept too (#1006)
    assert got["ids"] == {reanalyze.span_key(c): c["id"] for c in hl["candidates"]}
    assert got["last_candidate_id"] == 300


def test_rerank_analyze_keeps_the_ids_of_unchanged_spans(run, monkeypatch):
    """#902 F1: the analysis --analyze runs keeps the id of an unchanged span and gives a new
    span the next id after settings.last_candidate_id, as the fast path does."""
    run.go("funny")  # one candidate, 10-20 s
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    (only,) = hl["candidates"]
    only["id"] = "h007"
    hl["settings"]["last_candidate_id"] = 40
    (run.proj / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")

    def two(src, style, tr, use_scenes, max_cand, timings, **kw):
        info = MediaInfo(
            src, 60.0, 60.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None
        )
        cands = [
            analyze.Candidate(src, 10.0, 20.0, 15.0, 1.0, {"loudness": 1.0}, score=50.0),
            analyze.Candidate(src, 30.0, 40.0, 35.0, 1.0, {"loudness": 1.0}, score=60.0),
        ]
        return analyze.SourceResult(src, info, 0.0, 60.0, cands, [], None)

    monkeypatch.setattr(analyze, "analyze_source", two)
    monkeypatch.setattr(
        rerank, "readiness", lambda *a: rerank.Readiness([rerank.Missing("x", "y")])
    )
    res = rerank.rerank(run.proj, get_style("commentary"), analyze_missing=True)
    assert res.analyzed
    after = read(run.proj)
    by_start = {c["start"]: c["id"] for c in after["candidates"]}
    assert by_start == {10.0: "h007", 30.0: "h041"}
    assert after["settings"]["last_candidate_id"] == 41
    assert rerank.changes(res.before, res.after) == (["h041"], [])


def test_the_ranks_shown_leave_out_moments_in_an_ad() -> None:
    """P1 (#1862): ``rerank --dry-run``'s top N counted moments in an ad that no automatic pick
    takes; they are left out of the ranks and of ``was``, as ``select_moments`` does."""
    dropped = {"ad_status": "dropped"}
    after = {"candidates": [{"id": "h001", **dropped}, {"id": "h002"}, {"id": "h003"}]}
    before = {"candidates": [{"id": "h004", **dropped}, {"id": "h003"}, {"id": "h002"}]}
    got = [(r["rank"], r["id"], r["was"]) for r in rerank.rows(after, 2, before)]
    assert got == [(1, "h002", 2), (2, "h003", 1)]
    assert rerank.changes(before, after) == (["h001"], ["h004"])  # the spans: all of them


def test_a_plain_reanalyze_keeps_the_ids_and_never_lowers_the_last(run, monkeypatch):
    """#1006: the re-analysis of cutpoint events keeps the id of an unchanged span, gives a
    new span the next id after settings.last_candidate_id and never lowers it."""
    run.go("funny")  # one candidate, 10-20 s
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    (only,) = hl["candidates"]
    only["id"] = "h007"
    hl["settings"]["last_candidate_id"] = 40
    (run.proj / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    reanalyze.reanalyze(run.proj)
    after = read(run.proj)
    assert [c["id"] for c in after["candidates"]] == ["h007"]
    assert after["settings"]["last_candidate_id"] == 40

    def two(src, style, tr, use_scenes, max_cand, timings, **kw):
        info = MediaInfo(
            src, 60.0, 60.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None
        )
        cands = [
            analyze.Candidate(src, 10.0, 20.0, 15.0, 1.0, {"loudness": 1.0}, score=50.0),
            analyze.Candidate(src, 30.0, 40.0, 35.0, 1.0, {"loudness": 1.0}, score=60.0),
        ]
        return analyze.SourceResult(src, info, 0.0, 60.0, cands, [], None)

    monkeypatch.setattr(analyze, "analyze_source", two)
    reanalyze.reanalyze(run.proj)
    after = read(run.proj)
    assert {c["start"]: c["id"] for c in after["candidates"]} == {10.0: "h007", 30.0: "h041"}
    assert after["settings"]["last_candidate_id"] == 41


def test_a_fresh_analyze_into_a_project_keeps_the_ids_and_never_lowers_the_last(run, monkeypatch):
    """#1009: analyze/edit again into a project (no ids given) keeps the id of an unchanged
    span, gives a new span the next id after settings.last_candidate_id, never lowers it."""
    run.go("funny")  # one candidate, 10-20 s
    hl = read(run.proj)
    (only,) = hl["candidates"]
    only["id"] = "h007"
    hl["settings"]["last_candidate_id"] = 40
    (run.proj / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    run.go("funny", layers=False)
    after = read(run.proj)
    assert [c["id"] for c in after["candidates"]] == ["h007"]
    assert after["settings"]["last_candidate_id"] == 40

    def two(src, style, tr, use_scenes, max_cand, timings, **kw):
        info = MediaInfo(
            src, 60.0, 60.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None
        )
        cands = [
            analyze.Candidate(src, 10.0, 20.0, 15.0, 1.0, {"loudness": 1.0}, score=50.0),
            analyze.Candidate(src, 30.0, 40.0, 35.0, 1.0, {"loudness": 1.0}, score=60.0),
        ]
        return analyze.SourceResult(src, info, 0.0, 60.0, cands, [], None)

    monkeypatch.setattr(analyze, "analyze_source", two)
    run.go("funny", layers=False)
    after = read(run.proj)
    assert {c["start"]: c["id"] for c in after["candidates"]} == {10.0: "h007", 30.0: "h041"}
    assert after["settings"]["last_candidate_id"] == 41


def test_a_fresh_analyze_gives_a_span_its_id_from_the_linked_backup(run, monkeypatch):
    """#1009 review F1: analyze again into a re-ranked project: a span highlights.json lacks
    gets its id from the backup it is linked to, and the backup's last id counts."""
    run.go("funny")  # one candidate, 10-20 s
    hl = read(run.proj)
    (only,) = hl["candidates"]
    only["id"] = "h007"
    hl["settings"]["last_candidate_id"] = 40
    backup = {
        "candidates": [
            {**only, "id": "h007"},
            {**only, "id": "h009", "start": 30.0, "end": 40.0},
        ],
        "settings": {"last_candidate_id": 60},
    }
    raw = json.dumps(backup).encode()
    (run.proj / projectfiles.RERANK_BACKUP).write_bytes(raw)
    hl["settings"]["rerank_backup"] = reanalyze.backup_digest(raw)
    (run.proj / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")

    def two(src, style, tr, use_scenes, max_cand, timings, **kw):
        info = MediaInfo(
            src, 60.0, 60.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None
        )
        cands = [
            analyze.Candidate(src, 10.0, 20.0, 15.0, 1.0, {"loudness": 1.0}, score=50.0),
            analyze.Candidate(src, 30.0, 40.0, 35.0, 1.0, {"loudness": 1.0}, score=60.0),
        ]
        return analyze.SourceResult(src, info, 0.0, 60.0, cands, [], None)

    monkeypatch.setattr(analyze, "analyze_source", two)
    run.go("funny", layers=False)
    after = read(run.proj)
    assert {c["start"]: c["id"] for c in after["candidates"]} == {10.0: "h007", 30.0: "h009"}
    assert after["settings"]["last_candidate_id"] >= 60


def _spans(monkeypatch, *spans: tuple[float, float]) -> None:
    def fake(src, style, tr, use_scenes, max_cand, timings, **kw):
        info = MediaInfo(
            src, 60.0, 60.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None
        )
        cands = [
            analyze.Candidate(src, a, b, (a + b) / 2, 1.0, {"loudness": 1.0}, score=50.0)
            for a, b in spans
        ]
        return analyze.SourceResult(src, info, 0.0, 60.0, cands, [], None)

    monkeypatch.setattr(analyze, "analyze_source", fake)


def _link_backup(proj: Path, raw: bytes, *, link: bool = True) -> None:
    (proj / projectfiles.RERANK_BACKUP).write_bytes(raw)
    hl = read(proj)
    if link:
        hl["settings"]["rerank_backup"] = reanalyze.backup_digest(raw)
    (proj / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")


def test_a_fresh_analyze_carries_the_link_so_a_second_one_still_gets_backup_ids(
    run,
    monkeypatch,
):
    """#1009 (W1): action -> rerank -> analyze -> analyze: the backup keeps giving its ids."""
    run.go("funny")  # one candidate, 10-20 s
    hl = read(run.proj)
    hl["candidates"][0]["id"] = "h014"
    hl["settings"]["last_candidate_id"] = 14
    (run.proj / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    backup = {
        "candidates": [
            {**hl["candidates"][0], "id": "h001", "start": 50.0, "end": 58.0},
            {**hl["candidates"][0], "id": "h002", "start": 30.0, "end": 40.0},
        ],
        "settings": {"last_candidate_id": 2},
    }
    raw = json.dumps(backup).encode()
    _link_backup(run.proj, raw)
    _spans(monkeypatch, (10.0, 20.0))
    run.go("funny", layers=False)  # the style the rerank went to, analysed fresh
    after = read(run.proj)
    assert after["settings"]["rerank_backup"] == reanalyze.backup_digest(raw)
    _spans(monkeypatch, (10.0, 20.0), (30.0, 40.0))
    run.go("funny", layers=False)
    after = read(run.proj)
    assert {c["start"]: c["id"] for c in after["candidates"]}[30.0] == "h002"


def test_action_rerank_sport_analyze_sport_analyze_action_gives_the_original_ids(
    run,
    monkeypatch,
):
    """#1009 (W1), the whole chain for real: action analysed, a real rerank to sport, a fresh
    analyze as sport, a fresh analyze as action: the action spans get their first ids back."""
    action = [(10.0, 20.0), (30.0, 40.0), (50.0, 58.0)]
    sport = [(5.0, 9.0), (22.0, 27.0)]
    write_caches(run.video)
    _spans(monkeypatch, *action)
    run.go("action", layers=False)
    first = {c["start"]: c["id"] for c in read(run.proj)["candidates"]}
    assert sorted(first.values()) == ["h001", "h002", "h003"]
    rerank.rerank(run.proj, get_style("sport"))
    assert (run.proj / projectfiles.RERANK_BACKUP).exists()
    assert "rerank_backup" in read(run.proj)["settings"]
    _spans(monkeypatch, *sport)
    run.go("sport", layers=False)
    assert "rerank_backup" in read(run.proj)["settings"]  # carried on
    _spans(monkeypatch, *action)
    run.go("action", layers=False)
    assert {c["start"]: c["id"] for c in read(run.proj)["candidates"]} == first


def test_a_fresh_analyze_records_no_link_for_a_stale_or_unlinked_backup(run, monkeypatch):
    run.go("funny")
    _link_backup(run.proj, b"{}", link=False)
    run.go("funny", layers=False)
    assert "rerank_backup" not in read(run.proj)["settings"]
    hl = read(run.proj)
    hl["settings"]["rerank_backup"] = "0123456789abcdef"  # not this backup's digest
    (run.proj / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    run.go("funny", layers=False)
    assert "rerank_backup" not in read(run.proj)["settings"]


@pytest.mark.parametrize(
    "raw",
    ["not json", "[1, 2]", '{"no": "analysis"}', b"\xff\xfe", '{"candidates": [1, "x", null]}'],
)
def test_a_fresh_analyze_over_an_unreadable_highlights_numbers_from_h001(run, raw):
    """The fresh analysis the error of a broken file asks for rewrites it (bad candidates too)."""
    run.go("funny")
    path = run.proj / "highlights.json"
    path.write_bytes(raw if isinstance(raw, bytes) else raw.encode())
    run.go("funny", layers=False)
    after = read(run.proj)
    assert [c["id"] for c in after["candidates"]] == ["h001"]
    assert after["settings"]["last_candidate_id"] == 1


def test_reanalyze_of_a_reranked_project_keeps_the_users_style(home, tmp_path, monkeypatch):
    project = make_project(home, tmp_path, style_requested="auto")
    hl = read(project)
    hl["detection"] = {"category": "gameplay"}
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    rerank.rerank(project, get_style("funny"))
    got = _captured_analyze(monkeypatch)
    reanalyze.reanalyze(project)  # e.g. cutpoint events
    assert got["style"].name == "funny"
    assert got["reranked"] == {"from": "gaming", "requested": "auto"}
    assert got["detection"] == {"category": "gameplay"}
    assert got["layers"] is False


def test_reanalyze_of_a_360_project_with_a_style_leaves_the_layers(home, tmp_path, monkeypatch):
    project = make_project(home, tmp_path)
    (project / "pano.json").write_text("{}", encoding="utf-8")
    got = _captured_analyze(monkeypatch)
    reanalyze.reanalyze(project, get_style("action-cam"))
    assert got["layers"] is False and got["crash_moments"] is False


def test_reanalyze_refuses_a_candidate_that_is_not_an_object(home, tmp_path, monkeypatch):
    """crashes, events and rerank --analyze re-analyse: a clean error, not an AttributeError."""
    project = make_project(home, tmp_path)
    path = project / "highlights.json"
    path.write_text(json.dumps({**read(project), "candidates": ["x"]}), encoding="utf-8")
    got = _captured_analyze(monkeypatch)
    with pytest.raises(ValueError, match=r"candidate 1 is not an object; re-run `cutpoint anal"):
        reanalyze.reanalyze(project)
    assert got == {}  # stopped before analyzing


def test_a_plain_reanalyze_is_unchanged(home, tmp_path, monkeypatch):
    project = make_project(home, tmp_path)
    got = _captured_analyze(monkeypatch)
    reanalyze.reanalyze(project)
    assert got["style"].name == "gaming"
    assert got["layers"] is False and got["reranked"] is None and got["detection"] is None


# --------------------------------------------------------------------------- the command
def _json(capsys, argv: list[str]) -> tuple[int, dict]:
    code = cli.main([*argv, "--json"])
    return code, envelope(capsys.readouterr().out)


def test_rerank_json_preview(home, tmp_path, capsys):
    project = make_project(home, tmp_path)
    code, doc = _json(capsys, ["rerank", "p", "--style", "funny", "--dry-run", "--top", "3"])
    assert code == 0 and doc["ok"] and doc["command"] == "rerank"
    out = doc["outputs"]
    assert doc["project"] == str(project)
    assert out["saved"] is False and out["backup"] is None and out["analyzed"] is False
    assert (out["style"], out["from"]) == ("funny", "gaming")
    assert len(out["top"]) == len(out["before"]) == 3
    assert set(out["top"][0]) == {"rank", "id", "source", "start", "end", "score", "label", "was"}
    assert out["candidates"] > 0 and isinstance(out["suggested_top"], int)
    assert out["highlights"] == str(project / "highlights.json")
    assert read(project)["style"] == "gaming"


def test_rerank_json_save(home, tmp_path, capsys):
    project = make_project(home, tmp_path)
    code, doc = _json(capsys, ["rerank", "p", "--style", "commentary"])
    assert code == 0 and doc["outputs"]["saved"] is True
    assert doc["outputs"]["backup"] == str(project / projectfiles.RERANK_BACKUP)
    assert read(project)["style"] == "commentary"


def test_rerank_json_needs_analyze(home, tmp_path, capsys):
    make_project(home, tmp_path)
    code, doc = _json(capsys, ["rerank", "p", "--style", "action-cam"])
    assert code == 1 and not doc["ok"]
    assert doc["error"]["code"] == "needs_analyze"
    assert doc["outputs"]["missing"] == [
        {"feature": "action_cam", "detail": doc["outputs"]["missing"][0]["detail"], "source": None}
    ]
    assert doc["outputs"]["analyze_command"] == "cutpoint rerank p --style action-cam --analyze"


def test_rerank_without_a_project_is_not_found(home, capsys):
    code, doc = _json(capsys, ["rerank", "nothing", "--style", "funny"])
    assert code == 1 and doc["error"]["code"] == "not_found"


@pytest.mark.parametrize("dry_run", [True, False])
def test_rerank_refuses_a_candidate_that_is_not_an_object(home, tmp_path, capsys, dry_run):
    project = make_project(home, tmp_path)
    path = project / "highlights.json"
    path.write_text(json.dumps({**read(project), "candidates": [1, "x", None]}), encoding="utf-8")
    before = path.read_bytes()
    code, doc = _json(capsys, ["rerank", "p", "--style", "funny", *(["--dry-run"] * dry_run)])
    assert code == 1 and doc["error"] == {
        "code": "error",
        "message": f"{path}: candidate 1 is not an object; re-run `cutpoint analyze` to rewrite it",
    }
    assert path.read_bytes() == before and not (project / projectfiles.RERANK_BACKUP).exists()


def test_rerank_refuses_auto_and_dry_run_with_analyze(home, capsys):
    with pytest.raises(SystemExit) as got:
        cli.main(["rerank", "p", "--style", "auto"])
    assert got.value.code == 2
    with pytest.raises(SystemExit) as got:
        cli.main(["rerank", "p", "--style", "funny", "--dry-run", "--analyze"])
    assert got.value.code == 2


def test_rerank_prints_the_new_ranking(home, tmp_path, capsys):
    make_project(home, tmp_path)
    assert cli.main(["rerank", "p", "--style", "funny", "--dry-run", "--top", "2"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("gaming -> funny (preview, nothing saved")
    assert len(out) == 4  # header, counts, two moments


def _strip_style(project: Path) -> str:
    hl = read(project)
    for key in ("style", "style_base", "style_kind", "detection"):
        hl.pop(key, None)
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    fallback = style_name(hl)
    assert fallback != "gaming"
    return fallback


def test_rerank_prints_the_fallback_style_of_a_file_without_style(home, tmp_path, capsys):
    """#1015: no "None -> funny" for a file that records no style."""
    fallback = _strip_style(make_project(home, tmp_path))
    assert cli.main(["rerank", "p", "--style", "funny", "--dry-run", "--top", "2"]) == 0
    assert capsys.readouterr().out.splitlines()[0].startswith(f"{fallback} -> funny (preview")


def test_rerank_json_from_is_the_fallback_style(home, tmp_path, capsys):
    fallback = _strip_style(make_project(home, tmp_path))
    code, doc = _json(capsys, ["rerank", "p", "--style", "funny", "--dry-run", "--top", "2"])
    assert code == 0 and doc["outputs"]["from"] == fallback


def test_rerank_record_uses_the_fallback_style(home, tmp_path):
    project = make_project(home, tmp_path)
    fallback = _strip_style(project)
    hl = read(project)
    assert "style" not in hl
    assert reanalyze.rerank_record(hl, get_style("funny")) == {"from": fallback, "requested": None}
    hl["settings"]["reranked"] = {"from": "x", "requested": None}
    assert reanalyze.rerank_record(hl, get_style(fallback)) == {"from": "x", "requested": None}


def test_a_source_with_nothing_cached_says_what_is_missing(home, tmp_path, monkeypatch):
    project = make_project(home, tmp_path, scenes=False)
    src = Path(read(project)["sources"][0]["path"])
    for f in cache.source_dir(src).iterdir():
        f.unlink()
    monkeypatch.setattr(rerank, "_has_audio", lambda s: False)
    with pytest.raises(NeedsAnalyzeError) as got:
        rerank.ranked(project, read(project), get_style("funny"))
    assert "s0.mp4 has no cached loudness, transcript or scene cuts" in str(got.value)
    assert "nothing cached" not in str(got.value)


def test_a_source_without_a_length_says_so(home, tmp_path):
    project = make_project(home, tmp_path)
    hl = read(project)
    for e in hl["sources"]:
        e.pop("duration", None)
        e.pop("analyzed_s", None)
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    miss = rerank.readiness(project, read(project), get_style("funny")).missing
    assert miss and {m.feature for m in miss} == {"length"}
    assert "s0.mp4 records no length (duration) in highlights.json" in miss[0].detail
    with pytest.raises(NeedsAnalyzeError) as got:
        rerank.ranked(project, read(project), get_style("funny"))
    assert "records no length (duration)" in str(got.value)
    assert "no cached loudness" not in str(got.value)


# --------------------------------------------------------------------------- vision, cache only
def test_a_hosted_unset_model_is_resolved_before_the_cached_ratings(home, tmp_path, monkeypatch):
    """#902 F6: a hosted Vision provider whose model is unset (the AUTO_SERVER_MODEL
    placeholder) is checked (a model list, no frames) so the ratings are looked up under the
    model it resolves to; the rater itself is never asked."""
    project = make_project(home, tmp_path)
    hl = read(project)
    hl["settings"]["vision_requested"] = True
    looked_up: list[str] = []
    checks: list[int] = []

    class Via:
        model = AUTO_SERVER_MODEL

        def available(self):
            checks.append(1)
            self.model = "served-model"
            return True

    class Rater:
        cache_only = False
        hits = asked = missed = 0
        stats = dict.fromkeys(
            ("calls", "grab_s", "load_s", "prompt_s", "reply_s", "prompt_tokens", "reply_tokens"), 0
        )
        provider_name = "hosted"
        consent_needed = None

        def __init__(self, **_):
            self.via = Via()
            self.model = self.via.model

        def available(self):
            pytest.fail("a re-rank asks no model")

        def cached(self, src, start, end, base, **kw):
            looked_up.append(self.model)
            hit = self.model == "served-model"
            return SimpleNamespace(score=8.0, label="nice") if hit else None

        def rate(self, src, start, end, base, **kw):
            assert self.cache_only
            res = self.cached(src, start, end, base)
            if res is not None:
                self.hits += 1
            return res

        def unload(self):
            pass

    monkeypatch.setattr(vision_step, "VisionRater", Rater)
    after = rerank.ranked(project, hl, get_style("funny"))
    assert checks == [1]
    assert looked_up and set(looked_up) == {"served-model"}
    assert after["settings"]["vision_used"] is True
    assert after["settings"]["vision"]["model"] == "served-model"


@pytest.mark.parametrize(
    ("context", "vision_context", "want"),
    [
        (None, ..., None),
        ("chest mount", ..., "chest mount"),  # a file without vision_context: settings.context
        # review F2: the words the ratings were made with, after crashes/profile --context
        ("helmet cam", "chest mount", "chest mount"),
        (None, "chest mount", "chest mount"),
        ("helmet cam", None, None),  # review F4: rated without words (null recorded)
    ],
)
def test_a_rerank_rates_with_the_context_the_analysis_recorded(
    home, tmp_path, monkeypatch, context, vision_context, want
):
    """#1068: the cached ratings are looked up under the keys of the prompts with the words
    the analysis rated with (``settings.vision_context``), else ``settings.context``."""
    project = make_project(home, tmp_path)
    hl = read(project)
    hl["settings"]["vision_requested"] = True
    if context:
        hl["settings"]["context"] = context
    if vision_context is not ...:  # ...: no key (null: rated without words)
        hl["settings"]["vision_context"] = vision_context
    raters: list[Any] = []
    monkeypatch.setattr(vision_step, "VisionRater", _context_rater(raters))
    new = rerank.ranked(project, hl, get_style("funny"))
    assert raters and all(r.context == want for r in raters)
    # a re-rank keeps the recorded words as they are
    assert new["settings"].get("vision_context", ...) == vision_context
    assert new["settings"].get("context") == context


@pytest.mark.parametrize("key", ["missing", "null"])
def test_recorded_words_keep_the_ratings_made_without_words(home, tmp_path, monkeypatch, key):
    """Review F4: ``crashes``/``profile --context`` on a project rated without words (null
    settings.vision_context) records the words, and a plain rerank still looks the ratings up
    without them. An older file without settings.vision_context loads too: its rerank looks
    them up under the new words (rated again by a re-analysis)."""
    project = make_project(home, tmp_path)
    hl = read(project)
    hl["settings"].update(vision_requested=True, vision_used=True)
    hl["settings"].pop("context", None)
    hl["settings"].pop("vision_context", None)
    if key == "null":
        hl["settings"]["vision_context"] = None
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    assert activity.record_context(project, "Y")
    hl = read(project)
    want = None if key == "null" else "Y"
    assert hl["settings"]["context"] == "Y"
    assert hl["settings"].get("vision_context", "Y") == want
    raters: list[Any] = []
    monkeypatch.setattr(vision_step, "VisionRater", _context_rater(raters))
    rerank.ranked(project, hl, get_style("funny"))
    assert raters and all(r.context == want for r in raters)


def _context_rater(raters: list[Any]) -> type:
    """A fake VisionRater that keeps each instance, to read the context rank_parts set."""

    class Rater:
        cache_only = False
        hits = asked = missed = 0
        stats = dict.fromkeys(
            ("calls", "grab_s", "load_s", "prompt_s", "reply_s", "prompt_tokens", "reply_tokens"), 0
        )
        provider_name = "ollama"
        consent_needed = None
        model = "m"

        def __init__(self, **_):
            self.context = "unset"
            self.via = None
            raters.append(self)

        def available(self):
            return True

        def cached(self, *a, **k):
            return None

        def rate(self, *a, **k):
            return None

        def unload(self):
            pass

    return Rater


def test_rerank_analyze_that_fails_keeps_the_earlier_undo(home, tmp_path, monkeypatch):
    """A121: the backup is the one before the failed run, not the ranking it never replaced."""
    project, _, _ = _a_to_b(home, tmp_path)
    before = (project / projectfiles.RERANK_BACKUP).read_bytes()
    monkeypatch.setattr(
        rerank, "readiness", lambda *x: rerank.Readiness([rerank.Missing("x", "y")])
    )

    def boom(*args, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(reanalyze, "reanalyze", boom)
    with pytest.raises(KeyboardInterrupt):
        rerank.rerank(project, get_style("gaming"), analyze_missing=True)
    assert (project / projectfiles.RERANK_BACKUP).read_bytes() == before


def test_a_failure_after_analyze_saved_highlights_keeps_the_new_backup(home, tmp_path, monkeypatch):
    project = make_project(home, tmp_path)
    raw = (project / "highlights.json").read_bytes()

    def saves_then_fails(p: Path, style=None, *, backup=None, rerank_backup=None) -> Path:
        hl = read(p)
        hl.update(style=style.name, candidates=[])
        (p / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
        raise KeyboardInterrupt

    monkeypatch.setattr(reanalyze, "reanalyze", saves_then_fails)
    with pytest.raises(KeyboardInterrupt):
        rerank.rerank(project, get_style("action-cam"), analyze_missing=True)
    assert (project / projectfiles.RERANK_BACKUP).read_bytes() == raw


def test_readiness_logs_nothing_at_info_about_missing_model_files(
    home, tmp_path, monkeypatch, caplog
):
    project = make_project(home, tmp_path)  # gameplay layers: audio, ocr
    monkeypatch.setattr(rerank, "_events_extra", lambda: True)
    monkeypatch.setattr(analyze, "EVENTS_MODULES", ())
    monkeypatch.setattr(analyze.event_paths, "missing_files", lambda layers: [("panns", "x")])
    with caplog.at_level("INFO"):
        rerank.readiness(project, read(project), get_style("action"), lambda: False)
    assert "Model files are missing" not in caplog.text


# --------------------------------------------------------------------------- a killed save
def half_saved(project: Path) -> bytes:
    """A save a kill stopped midway: highlights.json has other bytes, its backup the old ones
    (returned)."""
    hl = project / "highlights.json"
    old = hl.read_bytes()
    hl.rename(project / "highlights.json.0123abcd.bak")
    hl.write_bytes(old.replace(b'"gaming"', b'"halfway"', 1))
    (project / cache.SAVING).write_text('{"names": ["highlights.json"]}', encoding="utf-8")
    return old


@pytest.mark.parametrize("dry_run", [False, True])
def test_rerank_reads_the_ranking_the_heal_restored(home, tmp_path, dry_run):
    project = make_project(home, tmp_path)
    old = half_saved(project)
    res = rerank.rerank(project, get_style("funny"), dry_run=dry_run)
    assert res.before == json.loads(old)
    assert not (project / cache.SAVING).exists()
    assert not [f for f in project.iterdir() if f.suffix == ".bak"]


def test_swap_reads_the_ranking_the_heal_restored(home, tmp_path):
    project = make_project(home, tmp_path)
    rerank.rerank(project, get_style("funny"))
    raw = (project / "highlights.json").read_bytes()
    assert half_saved(project) == raw
    got = rerank.swap(project, reanalyze.backup_digest(raw))  # stale without the heal
    assert got is not None and got[0] == json.loads(raw)


def test_a_ranking_the_swap_cannot_put_back_is_kept_where_no_heal_removes_it(
    home, tmp_path, monkeypatch, caplog
):
    """Both renames fail: the temp file holding the ranking before gets a name the next rerank's
    heal never matches, named in a WARNING; project delete trashes it with the project."""
    project = home / "projects" / "p"
    project.mkdir(parents=True)
    (project / "highlights.json").write_bytes(b"current")
    real = Path.replace

    def flaky(self: Path, target: Any) -> Path:
        if Path(target).name == projectfiles.RERANK_BACKUP:
            raise OSError("disk trouble")
        return real(self, target)

    def no_save(*a: Any, **k: Any) -> None:
        raise OSError("still disk trouble")

    monkeypatch.setattr(Path, "replace", flaky)
    monkeypatch.setattr(cache, "save_bytes", no_save)
    with caplog.at_level("WARNING", logger="cutpoint"), pytest.raises(OSError, match="disk"):
        rerank._swap_files(project, b"restored", b"kept ranking", b"current")
    monkeypatch.undo()
    (kept,) = project.glob("highlights.before-rerank.kept-*.json")
    assert kept.read_bytes() == b"kept ranking"
    assert str(kept) in caplog.text
    assert not [f for f in project.iterdir() if f.suffix == ".tmp"]
    with cache.hold_outputs(project, (projectfiles.HIGHLIGHTS, projectfiles.RERANK_BACKUP)):
        pass
    assert kept.read_bytes() == b"kept ranking"
    assert kept in projectdelete.make_plan(project).items


@pytest.mark.parametrize("took", [137.0, 2.0])
def test_an_analysis_again_keeps_the_earlier_total(home, tmp_path, monkeypatch, took):
    """#1543: rerank --analyze runs analyze with the earlier total_s; its own time is
    rerank_s."""
    project = make_project(home, tmp_path)
    hl = read(project)
    hl["timings"].update(total_s=3.0)
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    monkeypatch.setattr(analyze.time, "perf_counter", lambda: took)
    monkeypatch.setattr(analyze, "report_highlights", lambda *a, **k: None)
    held = SimpleNamespace(commit=lambda: None)
    analyze._write_outputs(
        hl,
        None,
        [],
        "",
        hl["timings"],
        0.0,
        3.0,
        None,
        held,
        project,  # type: ignore[arg-type]
    )
    saved = read(project)["timings"]
    assert saved["total_s"] == 3.0 and saved["rerank_s"] == took
