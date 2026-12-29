"""``analyze`` steps: reactions, keyframes and crashes in a fixed order, the progress lines,
``--skip``, the layer plan and the single atomic write of highlights.json."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import signal
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

import cutpoint.actioncam as actioncam
from analyze_steps_helpers import last_states, progress_lines
from conftest import envelope, run_json, set_config, write
from cutpoint import (
    activity,
    analyze,
    cache,
    category,
    cli,
    config,
    crash,
    default_fit,
    features,
    ffmpeg_utils,
    insta360,
    jsonout,
    paths,
    progress,
    reanalyze,
    scenes,
    scorer,
    telemetry,
    transcribe,
    vision,
    vision_record,
    vision_step,
)
from cutpoint.errors import FFmpegError
from cutpoint.events import cli as events_cli
from cutpoint.events import common, pipeline, report, scoring
from cutpoint.events import paths as event_paths
from cutpoint.ffmpeg_utils import MediaInfo
from cutpoint.styles import get_style
from events_fakes import stub_run_events

_REAL_RUN_EVENTS = pipeline.run_events  # the `run` fixture replaces it by a fake

REAL_CUDA = analyze._cuda


def plan(**layers) -> analyze.LayerPlan:
    return analyze.LayerPlan(layers=layers)


# ----------------------------------------------------------------- the steps and their lines
def test_a_full_run_emits_every_step_in_order_and_ends_done(run, capsys):
    run.plan = plan(reactions=("audio", "voice"), keyframes=("visual",), crashes=("crash",))
    run.go("action", vision=True)
    got = progress_lines(capsys)
    assert {g["total"] for g in got} == {8}
    started = [g["step"] for g in got if g["state"] == "running"]
    # the dialogue reader is for open-list styles (gaming) only: the action style skips it;
    # the ads step has no speech to read here
    ran = [s for s in progress.ANALYZE_STEPS if s not in ("dialogue", "ads")]
    assert list(dict.fromkeys(started)) == ran
    states = {s: g["state"] for s, g in last_states(got).items()}
    assert states == dict.fromkeys(progress.ANALYZE_STEPS, "done") | {
        "dialogue": "skipped",
        "ads": "skipped",
    }
    assert last_states(got)["ads"]["detail"] == "no speech to read"
    assert "open-list" in last_states(got)["dialogue"]["detail"]
    assert run.layers_seen == ["audio", "voice", "visual", "crash"]
    assert run.rated == 1


def test_events_run_once_with_all_planned_layers_before_highlights_exist(run):
    run.plan = plan(reactions=("audio",), keyframes=("ocr",))
    run.go()
    ((project, layers, kw),) = run.events_calls
    assert project == run.proj and layers == ("audio", "ocr")
    assert kw["cached_ocr"] is False
    assert kw["llm"] == activity.AUTO  # profile discovery: any local Ollama, quietly
    assert kw["discover_hint"] == analyze.DISCOVER_HINT  # no --no-discover on analyze
    assert (run.proj / "events.json").is_file()
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["candidates"][0]["id"] == "h001"


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ({"ollama_url": "http://10.0.0.5:11434", "ollama_model": "qwen3.5:9b"},
         ("http://10.0.0.5:11434", "qwen3.5:9b")),
        ({}, (None, None)),  # none given: run_events reads config.json and the environment
    ],
)  # fmt: skip
def test_the_ollama_options_reach_the_event_layers(run, given, expected):
    """#660: analyze --ollama-url/--ollama-model reach run_events (the VLM layer)."""
    run.plan = plan(reactions=("audio",))
    run.go(**given)
    ((_project, _layers, kw),) = run.events_calls
    assert (kw["ollama_url"], kw["ollama_model"]) == expected


def test_skipped_steps_carry_the_plan_reasons(run, capsys):
    run.plan = analyze.LayerPlan(
        skipped={
            "reactions": "events extra not installed",
            "keyframes": "left out by --skip or analysis.skip",
            "crashes": "not action-cam footage",
        }
    )
    run.go()
    final = last_states(progress_lines(capsys))
    assert run.events_calls == []
    assert [(s, final[s]["state"], final[s]["detail"]) for s in progress.ANALYZE_STEPS[1:4]] == [
        ("reactions", "skipped", "events extra not installed"),
        ("keyframes", "skipped", "left out by --skip or analysis.skip"),
        ("crashes", "skipped", "not action-cam footage"),
    ]
    assert final["vision"]["state"] == "skipped"
    assert "vision is off" in final["vision"]["detail"]
    assert final["transcribe"]["state"] == final["ranking"]["state"] == "done"


class _consent_rater:
    consent_needed = "no consent"

    def __init__(self, **_):
        pass

    def warn_consent(self):
        return "needs consent"


def test_vision_is_skipped_when_ollama_is_unreachable(run, capsys):
    run.vision_ok = False
    run.go(vision=True)
    with_warning = last_states(progress_lines(capsys))["vision"]
    assert with_warning["state"] == "skipped"
    assert "not reachable" in with_warning["detail"]
    assert (run.proj / "highlights.json").is_file()
    assert run.rated == 0
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["settings"]["vision"] == {"rated": 0, "stopped": "unavailable"}  # #1034


def test_vision_without_consent_records_the_stop(run, monkeypatch):
    """#1034: a provider without consent rates nothing; settings.vision says why."""
    monkeypatch.setattr(vision_step, "VisionRater", _consent_rater)
    run.go(vision=True)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["settings"]["vision"] == {"rated": 0, "stopped": "consent"}


def test_vision_is_skipped_on_a_bad_ollama_port(run, capsys, monkeypatch):
    """#825: a bad port in OLLAMA_HOST skips the vision step with a warning, not a failure."""
    monkeypatch.setattr(
        vision_step, "VisionRater", vision.VisionRater
    )  # the real one parses the URL
    monkeypatch.setenv("OLLAMA_HOST", "myhost:99999")
    with jsonout.run("analyze") as result:
        run.go(vision=True)
    got = last_states(progress_lines(capsys))["vision"]
    assert got["state"] == "skipped" and "invalid port" in got["detail"]
    codes = [w["code"] for w in result.warnings]
    assert "vision_unavailable" in codes and "step_failed" not in codes
    assert (run.proj / "highlights.json").is_file()


def test_vision_uses_the_cached_ratings_when_ollama_is_unreachable(run, capsys):
    """#413: Ollama down, but the top candidate has a cached rating: the vision step runs on
    the cache."""
    run.vision_ok, run.vision_cached = False, True
    run.go(vision=True)
    assert last_states(progress_lines(capsys))["vision"]["state"] == "done"
    assert run.rated == 1
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    (cand,) = hl["candidates"]
    assert cand["signals"]["vision"] == 8.0
    assert hl["settings"]["vision_used"] is True
    assert hl["settings"]["vision"].items() >= {"requested": 1, "failed": 0, "uncached": 0}.items()


def test_vision_counts_the_candidates_without_a_cached_rating(run, monkeypatch):
    """#413: two candidates, only the first has a cached rating. The settings
    count the miss; an online run has no ``uncached`` key."""

    def two(src, style, tr, use_scenes, max_cand, timings, **kw):
        info = MediaInfo(
            src, 60.0, 60.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None
        )
        cands = [
            analyze.Candidate(src, 10.0, 20.0, 15.0, 1.0, {"loudness": 1.0}, score=60.0),
            analyze.Candidate(src, 30.0, 40.0, 35.0, 1.0, {"loudness": 1.0}, score=50.0),
        ]
        return analyze.SourceResult(src, info, 0.0, 60.0, cands, [], None)

    class Rater:
        cache_only = False
        hits = asked = missed = 0
        stats = dict.fromkeys(
            ("calls", "grab_s", "load_s", "prompt_s", "reply_s", "prompt_tokens", "reply_tokens"), 0
        )
        model = "m"
        provider_name = "ollama"
        consent_needed = None

        def __init__(self, **_):
            pass

        def available(self):
            return run.vision_ok

        def cached(self, src, start, end, base, activity=None, transcript=None, laughter=False):
            hit = not self.cache_only or start == 10.0
            return SimpleNamespace(score=8.0, label="nice") if hit else None

        def rate(self, src, start, end, base, activity=None, transcript=None, laughter=False):
            res = self.cached(src, start, end, base)
            if res is None:
                self.missed += 1
            return res

        def unload(self):
            pass

    monkeypatch.setattr(analyze, "analyze_source", two)
    monkeypatch.setattr(vision_step, "VisionRater", Rater)
    run.vision_ok = False
    run.go(vision=True, vision_top=2)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["settings"]["vision_used"] is True
    assert hl["settings"]["vision"].items() >= {"requested": 2, "failed": 0, "uncached": 1}.items()
    assert hl["settings"]["vision"]["stopped"] == "unavailable"  # #1034: partly cached

    run.vision_ok = True  # online: nothing is "uncached"
    run.go(vision=True, vision_top=2)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["settings"]["vision"].items() >= {"requested": 2, "failed": 0}.items()
    assert hl["settings"]["vision"]["stopped"] is None


def _two_candidates(src, style, tr, use_scenes, max_cand, timings, **kw):
    info = MediaInfo(
        src, 60.0, 60.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None
    )
    cands = [
        analyze.Candidate(src, 10.0, 20.0, 15.0, 1.0, {"loudness": 1.0}, score=60.0),
        analyze.Candidate(src, 30.0, 40.0, 35.0, 1.0, {"loudness": 1.0}, score=50.0),
    ]
    return analyze.SourceResult(src, info, 0.0, 60.0, cands, [], None)


def _timed_rater(timed: bool):
    """A rater whose first candidate comes from the cache and whose second is asked (one call
    of 3 s load, 1 s prompt, 2 s reply, 100 and 20 tokens); ``timed`` False leaves the stats 0."""

    class Rater:
        cache_only = False
        asked = missed = 0
        model = "qwen-test"
        provider_name = "ollama"
        consent_needed = None

        def __init__(self, **_):
            self.hits = 0
            self.stats = dict.fromkeys(("calls", "grab_s", "load_s", "prompt_s", "reply_s"), 0) | {
                "prompt_tokens": 0,
                "reply_tokens": 0,
            }

        def available(self):
            return True

        def cached(self, *a, **k):
            return None

        def rate(self, src, start, end, base, **k):
            if start == 10.0:
                self.hits += 1
                return SimpleNamespace(score=9.0, label="cached one")
            if timed:
                self.stats |= {
                    "calls": 1, "grab_s": 0.25, "load_s": 3.0, "prompt_s": 1.0, "reply_s": 2.0,
                    "prompt_tokens": 100, "reply_tokens": 20,
                }  # fmt: skip
            return SimpleNamespace(score=4.0, label="asked one")

        def unload(self):
            pass

    return Rater


@pytest.mark.usefixtures("pinned_prior")
def test_the_vision_settings_carry_the_run_stats(run, monkeypatch):
    """#909: settings.vision has every stat key, the cached ratings are counted apart from the
    calls."""
    monkeypatch.setattr(analyze, "analyze_source", _two_candidates)
    monkeypatch.setattr(vision_step, "VisionRater", _timed_rater(True))
    run.go(vision=True, vision_top=2)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    v = hl["settings"]["vision"]
    assert set(v) == {
        "requested", "failed", "rated", "cached", "calls", "vision_s", "pre_vision_s", "grab_s",
        "load_s", "prompt_s", "reply_s", "prompt_tokens", "reply_tokens", "model", "provider",
        "cut", "band_k", "rated_by_kind", "centre", "stopped", "skipped_by_limit", "clamped",
    }  # fmt: skip
    assert (v["requested"], v["failed"], v["rated"]) == (2, 0, 2)
    # both moments fit the edit's target: the cut is after the 2nd, k = band_k(2) = 2
    assert (v["cut"], v["band_k"]) == (2, 2)
    assert v["rated_by_kind"] == {"frames": 2}
    # (9 + 4 + 3 * 3.2) / 5: two frames ratings, shrunk toward the prior
    assert v["centre"] == {"speech": None, "frames": 4.52}
    assert (v["skipped_by_limit"], v["clamped"]) == (0, 0)
    assert v["stopped"] is None
    assert (v["cached"], v["calls"]) == (1, 1)  # the hit is not a call
    assert (v["grab_s"], v["load_s"], v["prompt_s"], v["reply_s"]) == (0.25, 3.0, 1.0, 2.0)
    assert (v["prompt_tokens"], v["reply_tokens"]) == (100, 20)
    assert (v["model"], v["provider"]) == ("qwen-test", "ollama")
    assert v["vision_s"] >= 0 and v["pre_vision_s"] >= 0


def test_a_rerank_is_marked_in_the_vision_settings(run, monkeypatch):
    """#909: on a re-rank (earlier_total_s given) settings.vision says so; a first run is not
    marked."""
    monkeypatch.setattr(analyze, "analyze_source", _two_candidates)
    monkeypatch.setattr(vision_step, "VisionRater", _timed_rater(True))

    def vision_run(**kw):
        run.go(vision=True, vision_top=2, **kw)
        return json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))

    assert "rerank" not in vision_run()["settings"]["vision"]

    hl = vision_run(earlier_total_s=12.0)
    assert hl["settings"]["vision"]["rerank"] is True
    assert hl["timings"]["total_s"] == 12.0 and "rerank_s" in hl["timings"]


def test_the_vision_stats_do_not_change_the_ranking(run, monkeypatch):
    """#909 is timing only: the scores, labels and order are the same whatever the stats say."""
    monkeypatch.setattr(analyze, "analyze_source", _two_candidates)
    out = {}
    for timed in (False, True):
        monkeypatch.setattr(vision_step, "VisionRater", _timed_rater(timed))
        run.go(vision=True, vision_top=2)
        hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
        out[timed] = [(c["id"], c["start"], c["score"], c["label"]) for c in hl["candidates"]]
    assert out[False] == out[True]
    assert [c[1] for c in out[True]] == [10.0, 30.0]  # the 9.0 rated one stays first


def test_without_layers_no_event_step_runs(run, capsys):
    run.plan = plan(reactions=("audio",))
    run.go(layers=False)  # reanalyze / 360 analyze: events.json reused as it is
    assert run.events_calls == []
    assert progress_lines(capsys) == []  # not a progress run at all
    assert (run.proj / "highlights.json").is_file()


def test_the_events_json_rescores_the_ranking(run, monkeypatch):
    run.plan = plan(reactions=("audio",))
    run.go()
    ev = {
        "created": "t",
        "events": [
            {"source": str(run.video), "kind": "audio", "label": "Laughter",
             "confidence": 1.0, "start": 12.0, "end": 14.0},
        ],
    }  # fmt: skip
    write(run.proj / "events.json", json.dumps(ev))
    monkeypatch.setattr(pipeline, "run_events", lambda *a, **k: None)  # keep the file written
    run.go()
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    cand = hl["candidates"][0]
    assert cand["score"] > cand["score_pre_events"] == 50.0


# ----------------------------------------------------------------- transcribe pct
def test_transcribe_pct_is_the_extract_then_whisper(run, capsys, monkeypatch):
    """analyze_source reports its source's share done; the loop shows it in the step's pct
    and never lowers it (a recovered part's extract starts again at its offset)."""
    monkeypatch.setattr(progress, "MIN_INTERVAL_S", 0.0)  # every update is a line
    fake = analyze.analyze_source

    def source(src, *a, report=None, **kw):
        assert report is not None  # progress is on
        for done in (0.05, 0.1, 0.55, 1.0, 0.1):  # extract, Whisper, then a lower value
            report(done)
        return fake(src, *a, **kw)

    monkeypatch.setattr(analyze, "analyze_source", source)
    run.go()
    lines = [g for g in progress_lines(capsys) if g["step"] == "transcribe"]
    assert [(g["state"], g["pct"]) for g in lines] == [
        ("running", None),
        ("running", 0),
        ("running", 5),
        ("running", 10),
        ("running", 55),
        ("running", 100),
        ("done", 100),
    ]
    assert {g["detail"] for g in lines[1:-1]} == {run.video.name}


class _Stop(Exception):
    pass


@pytest.mark.parametrize(
    "offset, cached_wav, want",
    [
        (0.0, False, [0.05, 0.1, 0.55, 1.0]),
        (50.0, False, [0.075, 0.1, 0.775, 1.0]),  # a recovered part: the source's second half
        (0.0, True, [0.55, 1.0]),  # the WAV is cached: no extract to watch
    ],
)
def test_analyze_source_reports_extract_then_whisper(
    tmp_path, monkeypatch, offset, cached_wav, want
):
    src = write(tmp_path / "a.mp4")
    info = MediaInfo(src, 100.0, 100.0, 640, 360, Fraction(30), "yuv420p", "h264", 1, "aac",
                     16000, 1)  # fmt: skip
    monkeypatch.setattr(analyze, "probe", lambda path: info)
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")  # ffmpeg's extract, faked here (#1978)
    monkeypatch.setattr(analyze.cache, "source_dir", lambda s, off=0.0: tmp_path / "cache")
    if cached_wav:
        write(tmp_path / "cache" / "audio16k.wav")
        write(tmp_path / "cache" / analyze.CLOCK_FILE)

    @contextlib.contextmanager
    def watch(wav, seconds, report):
        assert seconds == 100.0 - offset
        report(0.5)
        report(1.0)
        yield

    monkeypatch.setattr(analyze, "_watch_extract", watch)
    monkeypatch.setattr(analyze, "extract_audio", lambda *a, **k: write(a[1]))
    monkeypatch.setattr(analyze, "check_read", lambda *a: None)
    monkeypatch.setattr(analyze, "wav_duration", lambda wav: 50.0)  # the fake WAV is no WAV
    monkeypatch.setattr(analyze, "_loudness", lambda wav, cdir: (np.zeros(1), np.zeros(1)))

    class Tr:
        model_name = "m"
        language = None

        def transcribe(self, wav, on_progress=None):
            on_progress(0.5)
            on_progress(1.0)
            raise _Stop  # the rest of the analysis is not needed here

    got: list[float] = []
    with pytest.raises(_Stop):
        analyze.analyze_source(
            src, get_style("funny"), Tr(), False, None, {}, offset=offset, report=got.append
        )
    assert got == pytest.approx(want)


def test_whisper_reports_each_segment_end_as_it_is_decoded(tmp_path, monkeypatch):
    seen: list[float] = []

    def segments():  # faster-whisper decodes lazily: progress comes as segments are yielded
        for end in (10.0, 40.0, 100.0):
            seen.append(end)
            yield SimpleNamespace(start=end - 5, end=end, text=" hi", avg_logprob=-0.1,
                                  no_speech_prob=0.0, compression_ratio=1.0, words=[])  # fmt: skip

    model = SimpleNamespace(
        transcribe=lambda audio, **kw: (segments(), SimpleNamespace(duration=100.0))
    )
    monkeypatch.setattr(transcribe, "load_wav", lambda wav: None)
    monkeypatch.setattr(transcribe, "load_model", lambda *_a: model)  # each load (#2081)
    tr = transcribe.Transcriber(model="tiny")
    got: list[tuple[float, list[float]]] = []
    out = tr.transcribe(tmp_path / "a.wav", lambda frac: got.append((frac, list(seen))))
    assert [g[0] for g in got] == [0.1, 0.4, 1.0]
    assert [len(g[1]) for g in got] == [1, 2, 3]  # each report before the next decode
    assert len(out) == 3
    assert len(tr.transcribe(tmp_path / "a.wav")) == 3  # the callback is optional


def test_whisper_stores_each_word_probability(tmp_path, monkeypatch):
    words = [
        SimpleNamespace(start=0.0, end=0.4, word=" hello", probability=0.98765),
        SimpleNamespace(start=0.5, end=0.9, word=" world", probability=0.5),
    ]
    seg = SimpleNamespace(start=0.0, end=1.0, text=" hello world", avg_logprob=-0.1,
                          no_speech_prob=0.0, compression_ratio=1.0, words=words)  # fmt: skip
    model = SimpleNamespace(
        transcribe=lambda audio, **kw: (iter([seg]), SimpleNamespace(duration=1.0))
    )
    monkeypatch.setattr(transcribe, "load_wav", lambda wav: None)
    tr = transcribe.Transcriber(model="tiny")
    tr._model = model
    got = tr.transcribe(tmp_path / "a.wav")[0]["words"]
    assert [(w["word"], w["probability"]) for w in got] == [("hello", 0.988), ("world", 0.5)]


def test_an_update_that_changes_nothing_writes_no_line(monkeypatch, capsys):
    monkeypatch.setenv(progress.ENV, "1")
    monkeypatch.setattr(progress, "MIN_INTERVAL_S", 0.0)
    with progress.run(("transcribe",)) as steps:
        steps.start("transcribe", "a.mp4")
        for pct in (5, 5, 5.4, 6, 6):
            steps.update(pct)
    got = [(g["state"], g["pct"]) for g in progress_lines(capsys)]
    assert got == [("running", None), ("running", 5), ("running", 6), ("done", 100)]


def test_no_extract_watch_without_progress(run, monkeypatch):
    monkeypatch.delenv(progress.ENV)
    seen = []
    fake = analyze.analyze_source

    def source(src, *a, report=None, **kw):
        seen.append(report)
        return fake(src, *a, **kw)

    monkeypatch.setattr(analyze, "analyze_source", source)
    run.go()
    assert seen == [None]  # no poller thread when nobody reads the lines


def test_watch_extract_reports_the_growing_temp_wav(tmp_path, monkeypatch):
    monkeypatch.setattr(analyze, "EXTRACT_POLL_S", 0.01)
    wav = tmp_path / "audio16k.wav"
    tmp = ffmpeg_utils.unique_tmp(wav)  # what extract_audio writes
    got: list[float] = []
    seconds = 10.0
    tmp.write_bytes(b"\0" * analyze.WAV_HEADER)
    with analyze._watch_extract(wav, seconds, got.append):
        for k in range(1, 5):  # 2.5 s, 5 s, 7.5 s, 10 s of audio written
            # append like ffmpeg does; rewriting the file lets the poller see it truncated
            with tmp.open("ab") as f:
                f.write(b"\0" * int(2.5 * analyze.WAV_BYTES_PER_S))
            deadline = time.monotonic() + 2.0
            while (not got or got[-1] < k / 4) and time.monotonic() < deadline:
                time.sleep(0.005)
    assert got == sorted(got) and got[-1] == 1.0
    assert {0.25, 0.5, 0.75, 1.0} <= set(got)


def test_whisper_progress_is_passed_only_on_a_transcript_cache_miss(tmp_path):
    calls = []

    def whisper(wav, on_progress=None):
        on_progress(1.0)
        return [{"start": 0, "end": 1}]

    tr = SimpleNamespace(model_name="m", language=None, transcribe=whisper)
    assert analyze._transcript(tmp_path / "a.wav", tmp_path, tr, calls.append)
    assert calls == [1.0]
    analyze._transcript(tmp_path / "a.wav", tmp_path, tr, calls.append)
    assert calls == [1.0]  # cached: Whisper does not run


@pytest.mark.parametrize("cached", [0, 2])
def test_transcribe_says_how_many_sources_are_cached_on_a_rerun(run, capsys, cached):
    """#109: "transcribe: N/M done, continuing" (the step's PROGRESS detail) only
    when transcripts of this model are cached; a fresh run looks as before."""
    videos = [run.video, write(run.video.with_name("b.mp4")), write(run.video.with_name("c.mp4"))]
    for v in videos[:cached]:
        write(cache.source_dir(v) / transcribe.transcript_name("stub"), "[]")
    write(cache.source_dir(videos[2]) / transcribe.transcript_name("other"), "[]")  # other model
    analyze.analyze(
        run.video.parent,
        get_style("funny"),
        run.proj,
        vision=False,
        use_scenes=False,
        layers=True,
    )
    text = "transcribe: 2/3 done, continuing"
    details = [g["detail"] for g in progress_lines(capsys) if g["step"] == "transcribe"]
    assert (text in details) is bool(cached)


def test_cached_transcripts_without_a_transcriber_counts_none(tmp_path):
    """#109: no transcriber (stubbed out by callers that fail analyze early) counts 0
    cached transcripts, so no "continuing" line, instead of failing on ``model_name``."""
    assert analyze._cached_transcripts([write(tmp_path / "a.mp4")], None) == 0


# ----------------------------------------------------------------- failures
def test_a_layer_failure_fails_its_step_warns_and_the_later_steps_run(run, capsys):
    run.plan = plan(reactions=("audio", "voice"), keyframes=("visual",), crashes=("crash",))
    run.fail = "visual"
    with jsonout.run("analyze") as res:
        run.go("action")
    got = progress_lines(capsys)
    final = last_states(got)
    assert final["reactions"]["state"] == "done"
    assert final["keyframes"]["state"] == "failed"
    assert "model blew up" in final["keyframes"]["detail"]
    assert final["crashes"]["state"] == "done"  # still ran
    assert final["ranking"]["state"] == "done"
    assert run.layers_seen == ["audio", "voice", "visual", "crash"]
    assert [w["code"] for w in res.warnings] == ["step_failed"]
    assert "Keyframes failed: model blew up" in res.warnings[0]["message"]
    assert (run.proj / "highlights.json").is_file()


def test_a_failed_visual_index_on_gameplay_leaves_the_hud_text_step_done(run, capsys):
    run.plan = analyze.LayerPlan(layers={"keyframes": ("visual", "ocr")}, game=True)
    run.fail = "visual"
    with jsonout.run("analyze") as res:
        run.go("gaming", visual_index=True)
    final = last_states(progress_lines(capsys))
    assert final["keyframes"]["state"] == "done"
    assert run.layers_seen == ["visual", "ocr"]
    assert [w["code"] for w in res.warnings] == ["step_failed"]


def test_analyze_json_reports_a_failed_step_as_a_warning_not_an_error(run, capsys):
    """Through ``cli.main``: a failed layer is a ``step_failed`` warning; the run succeeds."""
    run.plan = plan(reactions=("audio", "voice"), keyframes=("visual",))
    run.fail = "visual"

    code, doc = run_json(capsys, ["analyze", str(run.video), "--style", "action", "--out", "s"])

    assert code == 0 and doc["ok"] is True and doc["error"] is None
    [warning] = [w for w in doc["warnings"] if w["code"] == "step_failed"]
    assert "Keyframes failed: model blew up" in warning["message"]
    assert Path(doc["outputs"]["highlights"]).is_file()


def test_a_failure_of_the_events_run_itself_skips_its_steps_and_goes_on(run, capsys, monkeypatch):
    run.plan = plan(reactions=("audio",), keyframes=("ocr",))

    def boom(project, *, layers, stage, **kw):
        with stage("audio"):
            pass
        raise OSError("disk full")

    monkeypatch.setattr(pipeline, "run_events", boom)
    with jsonout.run("analyze") as res:
        run.go()
    final = last_states(progress_lines(capsys))
    assert final["reactions"]["state"] == "failed"  # the step running when it stopped
    assert "disk full" in final["reactions"]["detail"]
    assert final["keyframes"]["state"] == "skipped"
    assert final["keyframes"]["detail"] == "not run: an earlier step failed"
    assert final["ranking"]["state"] == "done"
    assert [w["code"] for w in res.warnings] == ["step_failed"]


def test_an_events_error_before_its_first_layer_keeps_transcribe_done(run, capsys, monkeypatch):
    """F3: run_events fails before any stage: the transcription stays done and the first
    planned step carries the failure."""
    run.plan = plan(reactions=("audio",), keyframes=("ocr",))

    def boom(project, **kw):
        raise ValueError("No footage of proj is reachable")

    monkeypatch.setattr(pipeline, "run_events", boom)
    with jsonout.run("analyze") as res:
        run.go()
    final = last_states(progress_lines(capsys))
    assert (final["transcribe"]["state"], final["transcribe"]["pct"]) == ("done", 100)
    assert final["reactions"]["state"] == "failed"
    assert "No footage" in final["reactions"]["detail"]
    assert final["keyframes"]["state"] == "skipped"
    assert final["ranking"]["state"] == "done"
    assert [w["code"] for w in res.warnings] == ["step_failed"]


def test_an_early_events_error_blames_the_first_step_in_step_order(run, capsys, monkeypatch):
    """F10: plan_layers adds crashes first; the failure still goes to reactions."""
    run.plan = plan(crashes=("crash",), reactions=("audio", "voice"))

    def boom(project, **kw):
        raise ValueError("No footage of proj is reachable")

    monkeypatch.setattr(pipeline, "run_events", boom)
    run.go("action")
    final = last_states(progress_lines(capsys))
    assert final["reactions"]["state"] == "failed"
    assert final["crashes"]["state"] == "skipped"
    assert final["crashes"]["detail"] == "not run: an earlier step failed"


@pytest.mark.parametrize("doc", ["[]", '{"settings": null}', '{"settings": {"ocr": null}}'])
def test_ocr_options_ignore_a_malformed_events_json(run, doc):
    """F11: a malformed events.json falls back to the defaults instead of stopping."""
    write(run.proj / "events.json", doc)
    run.plan = plan(keyframes=("ocr",))
    run.go()
    ((_, _, kw),) = run.events_calls
    assert kw["ocr"].game == "auto" and kw["ocr"].player_tags == config.player_tags()


def test_a_run_stopping_error_fails_the_step_with_its_text(run, capsys, monkeypatch):
    def unreadable(*a, **k):
        raise RuntimeError("a.mp4 is unreadable")

    monkeypatch.setattr(analyze, "analyze_source", unreadable)
    with pytest.raises(RuntimeError):
        run.go()
    last = progress_lines(capsys)[-1]
    assert (last["step"], last["state"], last["detail"]) == (
        "transcribe", "failed", "a.mp4 is unreadable",
    )  # fmt: skip
    assert not (run.proj / "highlights.json").exists()


def test_no_input_fails_the_first_step(run, capsys, tmp_path):
    with pytest.raises(FileNotFoundError):
        analyze.analyze(tmp_path / "empty", get_style("funny"), run.proj, layers=True)
    last = progress_lines(capsys)[-1]
    assert (last["step"], last["state"]) == ("transcribe", "failed")


# ----------------------------------------------------------------- highlights.json
def test_stale_pre_events_copy_is_removed_only_after_the_final_write(run, monkeypatch):
    """F4: ranked with events, the old highlights.pre-events.json goes, but only once
    highlights.json is written."""
    pre = write(run.proj / "highlights.pre-events.json", "{}")
    write(run.proj / "events.json", json.dumps({"events": [], "created": "t"}))
    monkeypatch.setattr(pipeline, "run_events", lambda *a, **k: None)  # keep events.json
    seen = []
    save = analyze.cache.save_json

    def spy(path, data, **kw):
        if Path(path).name == "highlights.json":
            seen.append(pre.exists())
        save(path, data, **kw)

    monkeypatch.setattr(analyze.cache, "save_json", spy)
    run.plan = plan(reactions=("audio",))
    run.go(vision=True)
    assert seen == [True] and not pre.exists()


def test_a_cancel_in_vision_keeps_the_pre_events_copy(run):
    pre = write(run.proj / "highlights.pre-events.json", "{}")
    run.plan = plan(reactions=("audio",))
    run.cancel, run.fail = True, "vision"
    with pytest.raises(KeyboardInterrupt):
        run.go(vision=True)
    assert pre.exists()


def test_without_events_the_pre_events_copy_stays(run):
    pre = write(run.proj / "highlights.pre-events.json", "{}")
    run.go()  # no layers planned, no events.json
    assert pre.exists()


def _laugh_events(run) -> str:
    return json.dumps({
        "created": "t",
        "events": [
            {"source": str(run.video), "kind": "audio", "label": "Laughter",
             "confidence": 1.0, "start": 12.0, "end": 14.0},
        ],
    })  # fmt: skip


@pytest.mark.usefixtures("pinned_prior")
def test_vision_blends_into_the_analysis_score_then_the_events_apply_again(run, monkeypatch):
    """F5a: with events.json, the vision rating is blended into score_pre_events and the
    event boost is added on top of the blended score."""
    run.plan = plan(reactions=("audio",))
    write(run.proj / "events.json", _laugh_events(run))
    monkeypatch.setattr(pipeline, "run_events", lambda *a, **k: None)  # keep the file written
    run.go()
    (plain,) = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))["candidates"]
    boost = plain["score"] - plain["score_pre_events"]
    assert boost > 0 and plain["score_pre_events"] == 50.0
    run.go(vision=True)
    (cand,) = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))["candidates"]
    w = get_style("funny").vision_weight
    assert (
        cand["signals"]["vision"] == 8.0
        and cand["label"] == plain["label"] == "loud-moment"
        and cand["vision_label"] == "nice"
    )
    # #909: the lone frames rating is centred: (8 + 4 * 3.2) / 5 = 4.16, so 8 becomes
    # 5 + 8 - 4.16 = 8.84 and the blend is 50 * (1 + 0.3 * (8.84 - 5) / 5) = 61.52
    centre = (8.0 + 4 * vision.RATING_PRIOR["other", "frames"]) / 5
    assert centre == pytest.approx(4.16)
    assert cand["vision_rated"]["centre"] == 4.16 and cand["vision_rated"]["kind"] == "frames"
    assert cand["score_pre_events"] == pytest.approx(
        50.0 * (1 + w * (5 + 8.0 - centre - 5) / 5), abs=0.05
    )
    assert cand["score_pre_events"] == 61.5  # funny: vision_weight 0.3
    assert cand["score"] == pytest.approx(cand["score_pre_events"] + boost, abs=0.15)


def test_the_grids_of_the_run_reach_both_rescores_and_the_nominees_keep_their_ratings(
    run, monkeypatch
):
    """The signal grids of this run feed the events' nominees at the ranking and again after
    the vision step; a nominee is rated, keeps the rating through the second rescore, gets a
    fresh id, and of two nominees that tie on the floored score the one the grids like more
    ranks first."""
    sig = {k: np.zeros(6001) for k in ("loudness", "speech", "laughter", "scene", "continuity")}
    sig["loudness"] += 0.3 * np.exp(-(((np.arange(6001) * 0.1 - 100.0) / 1.0) ** 2))
    signals = analyze.PartSignals(6001, sig, [], [], [], [], [])

    def source(src, style, tr, use_scenes, max_cand, timings, **kw):
        info = MediaInfo(
            src, 600.0, 600.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None
        )
        cand = analyze.Candidate(src, 10.0, 20.0, 15.0, 1.0, {"loudness": 1.0}, score=50.0)
        return analyze.SourceResult(src, info, 0.0, 600.0, [cand], [], None, signals)

    monkeypatch.setattr(analyze, "analyze_source", source)
    monkeypatch.setattr(pipeline, "run_events", lambda *a, **k: None)
    seen = []
    real = analyze.rescore

    def rescore(hl, ev, project, parts=None):
        seen.append(parts)
        return real(hl, ev, project, parts)

    monkeypatch.setattr(analyze, "rescore", rescore)  # the ranking's
    monkeypatch.setattr(vision_step, "rescore", rescore)  # the one after the vision step
    run.go("gaming")  # no events.json yet: the rescore does not run
    kills = [
        {"source": str(run.video), "start": t, "end": t + 3, "kind": "ocr", "type": "kill",
         "label": "Ash > Bob", "player": True, "player_kill": True, "player_death": False,
         "teamkill": False}
        for t in (300.0, 100.0)
    ]  # fmt: skip
    write(run.proj / "events.json", json.dumps({"created": "t", "events": kills}))
    seen.clear()
    run.go("gaming", vision=True)
    assert len(seen) == 2  # the ranking and after the vision step
    for parts in seen:
        assert [(g.source, g.index, g.offset, g.duration) for g in parts] == [
            (run.video, 0, 0.0, 600.0)
        ]
        assert parts[0].signals is signals
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    cands = hl["candidates"]
    assert [c["id"] for c in cands] == ["h001", "h002", "h003"]
    assert hl["settings"]["last_candidate_id"] == 3
    noms = [c for c in cands if scoring.is_nominated(c)]
    assert len(noms) == 2
    assert all(c["signals"]["vision"] == 8.0 for c in noms)  # rated, and kept by the rescore
    # the same boost and floor; the kill on the loudness bump ranks above the one that is not
    assert noms[0]["score"] == noms[1]["score"]
    assert noms[0]["grid_score"] > noms[1]["grid_score"]
    assert noms[0]["start"] < 100.0 < noms[0]["end"]


def test_a_style_without_an_open_list_gets_no_nominee_and_the_same_suggested_top_on_both_paths(
    run, monkeypatch
):
    """Kills nothing covers nominate no window under a style that does not go past its usual
    list, and the suggestion is the one of a run without events, on the analyze path and when
    ``cutpoint events`` rescores the file afterwards."""
    from cutpoint import default_fit  # noqa: PLC0415

    monkeypatch.setattr(default_fit, "FIT_SHARE", 1.0)  # fixture moments are long for their target

    sig = {k: np.zeros(6001) for k in ("loudness", "speech", "laughter", "scene", "continuity")}
    signals = analyze.PartSignals(6001, sig, [], [], [], [], [])  # grids: a nominee could be scored

    def source(src, style, tr, use_scenes, max_cand, timings, **kw):
        info = MediaInfo(
            src, 600.0, 600.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None
        )
        cands = [
            analyze.Candidate(src, t, t + 30.0, t + 15.0, 1.0, {"loudness": 1.0}, score=s)
            for t, s in ((10.0, 60.0), (200.0, 50.0), (400.0, 40.0))
        ]
        return analyze.SourceResult(src, info, 0.0, 600.0, cands, [], None, signals)

    def saved() -> dict:
        return json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))

    monkeypatch.setattr(analyze, "analyze_source", source)
    monkeypatch.setattr(pipeline, "run_events", lambda *a, **k: None)
    run.go("action")  # no events.json yet
    plain = saved()
    assert len(plain["candidates"]) == 3 and plain["suggested_top"] == 2
    kills = [
        {"source": str(run.video), "start": t, "end": t + 3, "kind": "ocr", "type": "kill",
         "label": "Ash > Bob", "player": True, "player_kill": True, "player_death": False,
         "teamkill": False}
        for t in (120.0, 330.0)
    ]  # fmt: skip
    write(run.proj / "events.json", json.dumps({"created": "t", "events": kills}))
    run.go("action")
    for hl in (saved(), (scoring.rescore_highlights(run.proj), saved())[1]):
        assert [c["id"] for c in hl["candidates"]] == ["h001", "h002", "h003"]
        assert not any(scoring.is_nominated(c) for c in hl["candidates"])
        assert hl["suggested_top"] == plain["suggested_top"]


@pytest.mark.parametrize(("layers", "prepared"), [(True, 2), (False, 1)])
def test_ski_features_are_prepared_again_after_the_layers(run, monkeypatch, layers, prepared):
    """F5b: ski candidates come from the feature grid; it is built again once this run's
    layers wrote events.json, and only once without layers."""
    calls = []
    cam = SimpleNamespace(telemetry={str(run.video): object()}, unreadable=[])
    monkeypatch.setattr(actioncam, "prepare", lambda *a, **k: calls.append(a) or cam)
    monkeypatch.setattr(analyze, "probe", lambda path: SimpleNamespace(duration=60.0))
    picked = []

    def pick(r, style, max_candidates, timings, ctx):
        picked.append(ctx)
        return r.candidates

    monkeypatch.setattr(analyze, "pick_candidates", pick)
    run.plan = plan(reactions=("audio", "voice"), crashes=("crash",))
    run.go("action-cam", layers=layers)
    assert len(calls) == prepared
    assert len(run.events_calls) == int(layers)
    assert len(picked) == 1  # the candidates are picked once, from the last features


@pytest.mark.parametrize(
    ("configured", "tags"),
    [
        ([], ("PlayerOne", "PlayerTwo")),
        (["ConfigName"], ("ConfigName",)),  # config.json wins for the tags
    ],
)
def test_ocr_options_of_the_last_events_run_are_reused(home, run, caplog, configured, tags):
    """Follow-up A: `cutpoint events --player ... --game ...` stays in effect on a
    re-analyze; player_tags in config.json, when set, wins over the saved tags."""
    set_config(home, player_tags=configured)
    settings = {"ocr": {"tags": ["PlayerOne", "PlayerTwo"], "game": "somegame"}}
    write(run.proj / "events.json", json.dumps({"events": [], "settings": settings}))
    run.plan = plan(keyframes=("ocr",))
    caplog.set_level("INFO", logger=analyze.logger.name)
    run.go()
    ((_, _, kw),) = run.events_calls
    assert kw["ocr"].player_tags == tags
    assert kw["ocr"].game == "somegame"
    assert "PlayerOne" not in caplog.text  # the names themselves are not logged


@pytest.mark.parametrize(
    ("given", "configured", "recorded", "want"),
    [
        (["Ash"], [], [], ("Ash",)),
        (["Ash", "Bo"], ["Cfg"], ["Old"], ("Ash", "Bo")),  # --player replaces config and record
        ([], ["Cfg"], ["Old"], ("Cfg",)),  # without it, as before: config.json first
        ([], [], ["Old"], ("Old",)),  # then the last events run's
    ],
)
def test_analyze_player_reaches_the_events_step_as_events_player_does(
    home, run, given, configured, recorded, want
):
    """`analyze --player` gives the OCR layer the tags `events --player` would, and the OCR
    prefetch reads with the same ones."""
    set_config(home, player_tags=configured)
    if recorded:
        settings = {"ocr": {"tags": recorded, "game": "auto"}}
        write(run.proj / "events.json", json.dumps({"events": [], "settings": settings}))
    assert analyze._ocr_options(run.proj, given, log=False)[0] == want  # what the prefetch reads
    run.plan = plan(keyframes=("ocr",))
    run.go(player=tuple(given))
    ((_, _, kw),) = run.events_calls
    assert kw["ocr"].player_tags == want


@pytest.mark.parametrize(
    ("configured", "recorded", "given", "want"),
    [
        ([], ["Old"], [], ("Old",)),  # the analysis's name stays for a plain events run
        (["Cfg"], ["Old"], [], ("Cfg",)),  # config.json first, as for analyze
        ([], ["Old"], ["Ash"], ("Ash",)),
        ([], [], [], ()),
    ],
)
def test_events_without_player_reads_the_last_runs_tags(
    home, run, monkeypatch, configured, recorded, given, want
):
    """After `analyze --player X` a plain `cutpoint events` credits the same name (it used to
    read with no tags and write that into events.json)."""
    import argparse  # noqa: PLC0415

    set_config(home, player_tags=configured)
    if recorded:
        write(run.proj / "events.json", json.dumps({"settings": {"ocr": {"tags": recorded}}}))
    seen: list = []

    def run_events(project, **kw):
        seen.append(kw["ocr"].player_tags)
        raise _Ran

    monkeypatch.setattr("cutpoint.events.pipeline.run_events", run_events)
    parser = argparse.ArgumentParser()
    events_cli.add_arguments(parser)
    argv = [str(run.proj), *(a for name in given for a in ("--player", name))]
    with pytest.raises(_Ran):
        events_cli.run_args(parser.parse_args(argv))
    assert seen == [want]


@pytest.mark.parametrize("command", ["analyze", "events"])
@pytest.mark.parametrize("configured", [[], ["Cfg"]])
@pytest.mark.parametrize("record", [[], ["Old"]])
@pytest.mark.parametrize(
    ("given", "name"),
    [(None, "record"), ("", "none"), ("Ash", "Ash")],
    ids=["absent", "empty", "name"],
)
def test_player_absent_empty_or_a_name_with_and_without_a_record(
    home, run, monkeypatch, command, configured, record, given, name
):
    """Absent: the record is reused; `--player ""`: it is not (config.json's still apply) and the
    run writes none; a name replaces it. Config.json's player_tags come before the record."""
    import argparse  # noqa: PLC0415

    set_config(home, player_tags=configured)
    if record:
        write(run.proj / "events.json", json.dumps({"settings": {"ocr": {"tags": record}}}))
    want = {"record": tuple(configured or record), "none": tuple(configured), "Ash": ("Ash",)}[name]
    flag = [] if given is None else [given]
    if command == "analyze":
        run.plan = plan(keyframes=("ocr",))
        run.go(player=tuple(flag))
        ((_, _, kw),) = run.events_calls
        seen = kw["ocr"].player_tags
    else:
        got: list = []

        def run_events(project, **kw):
            got.append(kw["ocr"].player_tags)
            raise _Ran

        monkeypatch.setattr("cutpoint.events.pipeline.run_events", run_events)
        parser = argparse.ArgumentParser()
        events_cli.add_arguments(parser)
        argv = [str(run.proj), *(["--player", given] if given is not None else [])]
        with pytest.raises(_Ran):
            events_cli.run_args(parser.parse_args(argv))
        seen = got[0]
    assert seen == want  # what the OCR read, which run_events writes as settings.ocr.tags


@pytest.mark.parametrize("command", ["analyze", "events"])
@pytest.mark.parametrize(
    ("flag", "want"),
    [([], ["Old"]), (["Ash"], ["Ash"]), ([""], [])],
    ids=["absent", "name", "empty"],
)
def test_events_json_records_the_names_the_run_used(home, run, monkeypatch, command, flag, want):
    """What events.json holds after the run: the flag's names, the earlier record when the flag
    is left out, none after an explicit empty value (written as `--player=`)."""
    run.go()  # a project to read
    write(run.proj / "events.json", json.dumps({"settings": {"ocr": {"tags": ["Old"]}}}))
    monkeypatch.setattr(pipeline, "run_events", _REAL_RUN_EVENTS)
    src = SimpleNamespace(
        path=run.video, name=run.video.name, io_path=run.video, duration=10.0,
        cdir=run.proj / "cache", audio_parts=[],
    )  # fmt: skip
    stub_run_events(monkeypatch, [src], read_highlights=True)
    if command == "analyze":
        run.plan = plan(reactions=("audio",))
        run.go(player=tuple(flag))
    else:
        argv = ["events", str(run.proj), "--layers", "audio", "--no-rescore"]
        assert cli.main([*argv, *(f"--player={n}" for n in flag)]) == 0
    doc = json.loads((run.proj / "events.json").read_text(encoding="utf-8"))
    assert doc["settings"]["ocr"]["tags"] == want


def test_ocr_options_default_without_an_earlier_events_run(run):
    run.plan = plan(keyframes=("ocr",))
    run.go()
    ((_, _, kw),) = run.events_calls
    assert kw["ocr"].game == "auto"
    assert kw["ocr"].player_tags == config.player_tags()


@pytest.mark.parametrize(
    ("reason", "note"),
    [
        (analyze.SKIP_NO_CUDA, "no CUDA GPU for the keyframes step"),
        (analyze.SKIP_OPTION, "keyframes left out by --skip or analysis.skip"),
        (None, None),  # keyframes ran (or the style has none): the usual advice
    ],
)
def test_the_crash_layer_learns_why_there_is_no_visual_layer(run, monkeypatch, reason, note):
    """Follow-up B: inside analyze, crashes.json's no_visual_layer warning says why."""
    seen = []

    def events(project, **kw):
        seen.append(crash._NO_VISUAL_REASON.get())

    monkeypatch.setattr(pipeline, "run_events", events)
    run.plan = analyze.LayerPlan(
        layers={"crashes": ("crash",)}, skipped={"keyframes": reason} if reason else {}
    )
    run.go("action")
    assert seen == [note]
    assert crash._NO_VISUAL_REASON.get() is None  # reset after the run


def test_with_the_light_index_the_crash_layer_still_hears_no_cuda(run, monkeypatch):
    """#989: the light frame index runs in the keyframes step, but crashes.json still has no
    visual layer, and its warning says why."""
    seen = []

    def events(project, **kw):
        seen.append((crash._NO_VISUAL_REASON.get(), kw["layers"]))

    monkeypatch.setattr(pipeline, "run_events", events)
    run.plan = analyze.LayerPlan(
        layers={"keyframes": ("visual_light",), "crashes": ("crash",)},
        no_visual=analyze.SKIP_NO_CUDA,
    )
    run.go("action")
    assert seen == [("no CUDA GPU for the keyframes step", ("visual_light", "crash"))]


def test_highlights_json_is_written_once_atomically(run):
    run.plan = plan(reactions=("audio",), keyframes=("ocr",))
    run.go(vision=True)
    assert run.saves.count("highlights.json") == 1
    assert [p.name for p in run.proj.iterdir() if p.name.startswith(".")] == []  # no temp left


@pytest.mark.parametrize("where", ["reactions", "ranking-vision"])
def test_a_cancel_leaves_the_previous_highlights_json_byte_identical(run, capsys, where):
    old = b'{"style": "old", "candidates": []}\n'
    write(run.proj / "highlights.json", old)
    run.old = old
    run.plan = plan(reactions=("audio",))
    run.cancel = True
    if where == "reactions":
        run.fail = "audio"
    else:
        run.fail = "vision"
    with pytest.raises(KeyboardInterrupt):
        run.go(vision=where != "reactions")
    assert (run.proj / "highlights.json").read_bytes() == old
    assert "highlights.json" not in run.saves
    last = progress_lines(capsys)[-1]
    assert last["state"] == "failed" and last["detail"] == "cancelled"
    assert last["step"] == ("reactions" if where == "reactions" else "vision")


# ----------------------------------------------------------------- transcript.txt
SPEECH = [
    {"start": 1.0, "end": 2.5, "text": "Here we go."},
    {"start": 4.0, "end": 5.0, "text": "again"},
]


def test_transcript_txt_is_written_at_the_end_and_the_layers_read_it_in_memory(run):
    run.segments = SPEECH
    run.plan = plan(reactions=("audio",))
    run.go()
    want = f"# {run.video}\n[a.mp4 00:00:01.0-00:00:02.5] Here we go.\n"
    want += "[a.mp4 00:00:04.0-00:00:05.0] again\n"
    assert (run.proj / "transcript.txt").read_text(encoding="utf-8") == want
    (seen,) = run.transcripts  # before transcript.txt exists
    assert [t["text"] for t in seen] == ["Here we go.", "again"]
    assert seen == common.load_transcript_lines(run.proj)  # same as from the file after
    assert [p.name for p in run.proj.iterdir() if p.name.startswith("transcript.txt.")] == []


def test_without_layers_the_transcript_is_still_written(run):
    run.go()
    assert (run.proj / "transcript.txt").read_text(encoding="utf-8") == (
        f"# {run.video}\n(no speech)\n"
    )


def test_pending_transcript_is_parsed_only_inside_the_block(tmp_path):
    write(tmp_path / "transcript.txt", "[a.mp4 00:00:01.0-00:00:02.0] file\n")
    text = "# a.mp4\n[a.mp4 00:00:03.0-00:00:04.0] memory\n"
    with common.pending_highlights(tmp_path, {"sources": []}, text):
        assert [t["text"] for t in common.load_transcript_lines(tmp_path)] == ["memory"]
    assert [t["text"] for t in common.load_transcript_lines(tmp_path)] == ["file"]
    with common.pending_highlights(tmp_path, {"sources": []}):  # no text: the file
        assert [t["text"] for t in common.load_transcript_lines(tmp_path)] == ["file"]


# ----------------------------------------------------------------- held result files (#408)
ALL_LAYERS = {"reactions": ("audio",), "keyframes": ("visual",), "crashes": ("crash",)}
LAUGH = {"source": "", "kind": "audio", "type": "audio", "label": "Laughter",
         "confidence": 1.0, "start": 12.0, "end": 14.0}  # fmt: skip
OLD_FILES = {
    "events.json": b'{"events": [], "old": true}\r\n',
    "events.txt": b"# old events\r\n",
    "crashes.json": b'{"crashes": [], "old": true}\n',
    "crash_check/c001_old_5.jpg": b"old sheet",
    "activity.json": b'{"name": "old"}',
    "telemetry.json": b'{"old": true}',
    "action_cam_features/old-0123abcd.npz": b"old features",
}


def tree(folder: Path) -> dict[str, bytes]:
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def test_hold_outputs_keeps_writes_and_deletions_in_memory_until_commit(tmp_path):
    keep = write(tmp_path / "a.json", '{"v": "old"}')
    gone = write(tmp_path / "sheets" / "old.jpg", b"jpg")
    other = tmp_path / "other.json"
    with cache.hold_outputs(tmp_path, ["a.json", "new.txt", "sheets", "sub"]) as held:
        cache.save_json(keep, {"v": "new"})
        cache.save_bytes(tmp_path / "new.txt", b"text\r\n")
        cache.save_bytes(tmp_path / "sub" / "x.bin", b"x", parents=True)
        cache.remove(gone)
        cache.save_json(other, {"v": 1})  # not held: written at once
        assert keep.read_text(encoding="utf-8") == '{"v": "old"}' and gone.is_file()
        assert not (tmp_path / "new.txt").exists() and not (tmp_path / "sub").exists()
        assert cache.load_json(keep) == {"v": "new"} == cache.read_json(keep)
        assert cache.load_json(gone) is None
        with pytest.raises(FileNotFoundError):
            cache.read_json(gone)
        assert cache.load_json(other) == {"v": 1}
        held.commit()
        direct = tmp_path / "direct.json"
        cache.save_json(direct, {"v": "new"})
        assert keep.read_bytes() == direct.read_bytes()  # what save_json writes itself
        cache.save_json(keep, {"v": "after"})  # committed: no longer held
    assert json.loads(keep.read_text(encoding="utf-8")) == {"v": "after"}
    assert (tmp_path / "new.txt").read_bytes() == b"text\r\n"
    assert (tmp_path / "sub" / "x.bin").read_bytes() == b"x" and not gone.exists()
    with cache.hold_outputs(tmp_path, ["a.json"]):  # left without a commit: dropped
        cache.save_json(keep, {"v": "dropped"})
    assert json.loads(keep.read_text(encoding="utf-8")) == {"v": "after"}
    assert cache.load_json(keep) == {"v": "after"}


@pytest.mark.parametrize("fail", ["stage", "rename", "cancel+rename"])
def test_a_failed_commit_leaves_the_project_untouched(tmp_path, monkeypatch, fail):
    """F1: every file is staged before anything is deleted or renamed; a failure while
    staging (the second file) leaves the old tree byte-identical, with no temp file or new
    folder. A failed rename restores every old file and removes the temp files; with a Ctrl+C
    before it, the KeyboardInterrupt follows the error. The signal handlers are put back."""
    write(tmp_path / "a.json", b'{"v": "old"}')
    write(tmp_path / "sheets" / "old.jpg", b"jpg")
    old = tree(tmp_path)
    calls = []
    real_mode, real_replace = cache.match_mode, cache.os.replace

    def mode(tmp, target):
        calls.append(target.name)
        if fail == "stage" and len(calls) == 2:
            raise OSError("disk full")
        real_mode(tmp, target)

    def replace(src, dst):
        if Path(dst).name == "x.bin":
            if fail == "cancel+rename":
                signal.raise_signal(signal.SIGINT)
            raise OSError("locked")
        real_replace(src, dst)

    monkeypatch.setattr(cache, "match_mode", mode)
    if fail != "stage":
        monkeypatch.setattr(cache.os, "replace", replace)
    before = {s: signal.getsignal(s) for s in cache._INTERRUPTS}
    with cache.hold_outputs(tmp_path, ["a.json", "sheets", "sub"]) as held:
        cache.save_json(tmp_path / "a.json", {"v": "new"})
        cache.save_bytes(tmp_path / "sub" / "deep" / "x.bin", b"x")
        cache.remove(tmp_path / "sheets" / "old.jpg")
        if fail == "cancel+rename":
            with pytest.raises(KeyboardInterrupt) as got:
                held.commit()
            assert isinstance(got.value.__context__, OSError)
            assert str(got.value.__context__) == "locked"
        else:
            with pytest.raises(OSError, match="disk full" if fail == "stage" else "locked"):
                held.commit()
    assert {s: signal.getsignal(s) for s in cache._INTERRUPTS} == before
    leftovers = [p.name for p in tmp_path.rglob("*.tmp")]
    assert leftovers == []
    if fail == "stage":
        assert calls == ["a.json", "x.bin"]
    assert tree(tmp_path) == old and not (tmp_path / "sub").exists()  # all old, new folder gone


def test_a_rename_that_fails_in_the_commit_puts_every_old_file_back(tmp_path, monkeypatch):
    """#1480: the third rename fails: every file has its old bytes, the deleted one still
    exists and no temp or backup file is left."""
    for name in ["a.json", "b.json", "c.json"]:
        write(tmp_path / name, b'{"v": "old"}')
    write(tmp_path / "sheets" / "old.jpg", b"jpg")
    old = tree(tmp_path)
    real_replace, renames = cache.os.replace, []

    def replace(src, dst):
        renames.append(Path(dst).name)
        if len(renames) == 3:
            raise OSError("disk error")
        real_replace(src, dst)

    monkeypatch.setattr(cache.os, "replace", replace)
    with cache.hold_outputs(tmp_path, ["a.json", "b.json", "c.json", "sheets"]) as held:
        for name in ["a.json", "b.json", "c.json"]:
            cache.save_json(tmp_path / name, {"v": "new"})
        cache.remove(tmp_path / "sheets" / "old.jpg")
        with pytest.raises(OSError, match="disk error"):
            held.commit()
    assert renames[:3] == ["a.json", "b.json", "c.json"]  # then the restores
    assert tree(tmp_path) == old
    assert [p.name for p in tmp_path.rglob("*") if p.suffix in {".tmp", ".bak"}] == []


def test_the_target_exists_at_every_rename_of_the_swap(tmp_path, monkeypatch):
    """Each file is backed up by a link and replaced in one rename: it never goes missing."""
    write(tmp_path / "a.json", b'{"v": "old"}')
    write(tmp_path / "b.json", b'{"v": "old"}')
    real_replace, missing = cache.os.replace, []

    def replace(src, dst):
        if Path(dst).name in {"a.json", "b.json"} and not Path(dst).exists():
            missing.append(Path(dst).name)
        real_replace(src, dst)

    monkeypatch.setattr(cache.os, "replace", replace)
    with cache.hold_outputs(tmp_path, ["a.json", "b.json"]) as held:
        cache.save_json(tmp_path / "a.json", {"v": "new"})
        cache.save_json(tmp_path / "b.json", {"v": "new"})
        held.commit()
    assert missing == []
    assert sorted(tree(tmp_path)) == ["a.json", "b.json"]  # no backup left


def test_a_backup_is_a_copy_where_links_fail(tmp_path, monkeypatch):
    write(tmp_path / "a.json", b'{"v": "old"}')

    def no_link(src, dst):
        raise OSError("no links on this filesystem")

    monkeypatch.setattr(cache.os, "link", no_link)
    real_replace = cache.os.replace

    def replace(src, dst):
        if Path(dst).name == "a.json":
            raise OSError("disk error")
        real_replace(src, dst)

    monkeypatch.setattr(cache.os, "replace", replace)
    with cache.hold_outputs(tmp_path, ["a.json"]) as held:
        cache.save_json(tmp_path / "a.json", {"v": "new"})
        with pytest.raises(OSError, match="disk error"):
            held.commit()
    assert tree(tmp_path) == {"a.json": b'{"v": "old"}'}


def test_the_next_hold_restores_a_missing_file_from_its_backup_and_deletes_stale_ones(
    tmp_path, caplog
):
    """A run killed in the swap left backups: with the marker every file goes back to its
    backup, in a held folder too; one that is not a held name is left alone."""
    write(tmp_path / cache.SAVING, b"")  # the save stopped midway
    write(tmp_path / "a.json.0123abcd.bak", b"old a")
    write(tmp_path / "b.json", b"b")
    write(tmp_path / "b.json.89abcdef.bak", b"older b")
    write(tmp_path / "sheets" / "s.jpg.01234567.bak", b"old s")
    write(tmp_path / "other.json.0123abcd.bak", b"not held")
    with (
        caplog.at_level("INFO", logger="cutpoint"),
        cache.hold_outputs(tmp_path, ["a.json", "b.json", "sheets"]),
    ):
        pass
    assert tree(tmp_path) == {
        "a.json": b"old a", "b.json": b"older b", "sheets/s.jpg": b"old s",
        "other.json.0123abcd.bak": b"not held",
    }  # fmt: skip
    assert len([r for r in caplog.records if "Restored" in r.getMessage()]) == 3


def test_a_save_killed_between_two_replacements_is_undone_as_a_whole(tmp_path, monkeypatch):
    """The first file got its new bytes, the second not, and nothing could be restored: the
    next hold puts both back to the old ones and leaves no backup, temp file or marker."""
    write(tmp_path / "a.json", b"old a")
    write(tmp_path / "b.json", b"old b")
    real_replace, calls = cache.os.replace, []

    def replace(src, dst):
        calls.append(Path(dst).name)
        if len(calls) > 1:  # the 2nd rename and every restore fail: as if the process died
            raise OSError("killed")
        real_replace(src, dst)

    monkeypatch.setattr(cache.os, "replace", replace)
    with cache.hold_outputs(tmp_path, ["a.json", "b.json"]) as held:
        cache.save_json(tmp_path / "a.json", {"v": "new"})
        cache.save_json(tmp_path / "b.json", {"v": "new"})
        with pytest.raises(OSError, match="killed"):
            held.commit()
    monkeypatch.undo()
    assert (tmp_path / "a.json").read_bytes() != b"old a"  # the mixed state
    with cache.hold_outputs(tmp_path, ["other.json"]):  # another hold's heal covers them too
        pass
    assert tree(tmp_path) == {"a.json": b"old a", "b.json": b"old b"}


def test_a_killed_save_removes_the_files_it_created_and_its_temp_files(tmp_path):
    write(tmp_path / "a.json", b"new a")  # replaced, its backup is below
    write(tmp_path / "a.json.0123abcd.bak", b"old a")
    write(tmp_path / "sub" / "new.json", b"created by the save")
    write(tmp_path / "b.json.k3x9_q2z.tmp", b"half")
    doc = {
        "names": ["a.json", "sub"],
        "created": ["sub/new.json"],
        "temps": ["b.json.k3x9_q2z.tmp"],
    }
    write(tmp_path / cache.SAVING, json.dumps(doc).encode())
    with cache.hold_outputs(tmp_path, ["a.json", "sub"]):
        pass
    assert tree(tmp_path) == {"a.json": b"old a"}


def test_a_kill_while_a_good_save_drops_its_backups_leaves_the_new_files(tmp_path, monkeypatch):
    """The marker goes first: a kill after it (at the first backup) is no half-done save."""
    write(tmp_path / "a.json", b"old a")
    write(tmp_path / "b.json", b"old b")
    real_drop = cache._drop

    def drop(path):
        if path.suffix == ".bak":
            raise SystemExit
        real_drop(path)

    monkeypatch.setattr(cache, "_drop", drop)
    with cache.hold_outputs(tmp_path, ["a.json", "b.json"]) as held:
        cache.save_json(tmp_path / "a.json", {"v": "new"})
        cache.save_json(tmp_path / "b.json", {"v": "new"})
        with pytest.raises(SystemExit):
            held.commit()
    monkeypatch.undo()
    with cache.hold_outputs(tmp_path, ["a.json", "b.json"]):
        pass
    assert sorted(tree(tmp_path)) == ["a.json", "b.json"]
    assert all(json.loads(v) == {"v": "new"} for v in tree(tmp_path).values())


def test_a_heal_that_cannot_restore_keeps_only_the_names_and_removes_empty_new_folders(
    tmp_path, monkeypatch
):
    write(tmp_path / "a.json", b"new a")
    write(tmp_path / "a.json.0123abcd.bak", b"old a")
    write(tmp_path / "crash_check" / "c001.jpg", b"made by the save")
    doc = {"names": ["a.json", "crash_check"], "created": ["crash_check/c001.jpg"], "temps": []}
    write(tmp_path / cache.SAVING, json.dumps(doc).encode())
    real_replace = cache.os.replace

    def replace(src, dst):
        if Path(src).suffix == ".bak":
            raise OSError("locked")
        real_replace(src, dst)

    monkeypatch.setattr(cache.os, "replace", replace)
    with cache.hold_outputs(tmp_path, ["a.json"]):
        pass
    monkeypatch.undo()
    assert not (tmp_path / "crash_check").exists()  # the empty folder of a created file went
    assert json.loads((tmp_path / cache.SAVING).read_text("utf-8")) == {
        "names": ["a.json", "crash_check"]
    }
    write(tmp_path / "crash_check" / "c002.jpg", b"newer, not the save's")
    with cache.hold_outputs(tmp_path, ["a.json"]):
        pass
    assert tree(tmp_path) == {"a.json": b"old a", "crash_check/c002.jpg": b"newer, not the save's"}


def test_a_heal_removes_the_temp_files_of_a_kill_while_staging(tmp_path):
    """No marker yet: the temp files of its own names (exact naming) go, other files stay."""
    write(tmp_path / "a.json.k3x9_q2z.tmp", b"half")
    write(tmp_path / "sheets" / "s.jpg.abcd1234.tmp", b"half")
    write(tmp_path / "a.download.tmp", b"mine")
    write(tmp_path / "other.json.k3x9_q2z.tmp", b"not held")
    with cache.hold_outputs(tmp_path, ["a.json", "sheets"]):
        pass
    assert sorted(tree(tmp_path)) == ["a.download.tmp", "other.json.k3x9_q2z.tmp"]


def test_a_heal_of_a_kill_while_staging_removes_the_folders_staging_made(tmp_path):
    """Staging made sheets/new/ for a temp file: the heal drops the temp and the empty folders
    up to the project folder, not a folder that still holds a file."""
    write(tmp_path / "sheets" / "new" / "s.jpg.abcd1234.tmp", b"half")
    write(tmp_path / "kept" / "x.jpg.abcd1234.tmp", b"half")
    write(tmp_path / "kept" / "x.jpg", b"old")
    with cache.hold_outputs(tmp_path, ["sheets", "kept"]):
        pass
    assert tree(tmp_path) == {"kept/x.jpg": b"old"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kept"]


def test_a_marker_that_cannot_be_updated_never_stops_the_hold(tmp_path, monkeypatch, caplog):
    """A restore fails and so does the marker's rewrite: a WARNING, and the hold goes on."""
    write(tmp_path / "a.json", b"new a")
    write(tmp_path / "a.json.0123abcd.bak", b"old a")
    write(tmp_path / cache.SAVING, b'{"names": ["a.json"]}')
    real_replace, real_write = cache.os.replace, Path.write_bytes

    def replace(src, dst):
        if Path(src).suffix == ".bak":
            raise OSError("locked")
        real_replace(src, dst)

    def write_bytes(self, data):
        if self.name == cache.SAVING:
            raise OSError("read-only")
        return real_write(self, data)

    monkeypatch.setattr(cache.os, "replace", replace)
    monkeypatch.setattr(Path, "write_bytes", write_bytes)
    with caplog.at_level("WARNING", logger="cutpoint"), cache.hold_outputs(tmp_path, ["a.json"]):
        pass
    monkeypatch.undo()
    assert any("Could not update" in r.getMessage() for r in caplog.records)
    assert (tmp_path / cache.SAVING).is_file()  # the next heal still restores a.json
    with cache.hold_outputs(tmp_path, ["a.json"]):
        pass
    assert tree(tmp_path) == {"a.json": b"old a"}


def test_heal_project_restores_what_the_marker_names_and_is_a_no_op_without_one(tmp_path):
    write(tmp_path / "a.json.0123abcd.bak", b"old a")  # no marker: a finished save's leftover
    cache.heal_project(tmp_path)
    assert tree(tmp_path) == {"a.json.0123abcd.bak": b"old a"}
    write(tmp_path / "a.json", b"half")
    write(tmp_path / cache.SAVING, b'{"names": ["a.json"]}')
    cache.heal_project(tmp_path)
    assert tree(tmp_path) == {"a.json": b"old a"}


def test_the_marker_is_there_for_every_rename_and_gone_after_a_good_save(tmp_path, monkeypatch):
    write(tmp_path / "a.json", b"old")
    real_replace, seen = cache.os.replace, []

    def replace(src, dst):
        seen.append((tmp_path / cache.SAVING).is_file())
        real_replace(src, dst)

    monkeypatch.setattr(cache.os, "replace", replace)
    with cache.hold_outputs(tmp_path, ["a.json"]) as held:
        cache.save_json(tmp_path / "a.json", {"v": "new"})
        held.commit()
    assert seen == [True]
    assert sorted(tree(tmp_path)) == ["a.json"]


def test_a_rollback_that_cannot_restore_keeps_the_marker_and_the_next_hold_restores(
    tmp_path, monkeypatch
):
    write(tmp_path / "x.json", b"old x")
    write(tmp_path / "y.json", b"old y")
    real_unlink, real_replace = Path.unlink, cache.os.replace

    def unlink(self, missing_ok=False):
        if self.name == "y.json":
            raise OSError("locked")
        real_unlink(self, missing_ok=missing_ok)

    def replace(src, dst):
        if Path(src).suffix == ".bak":
            raise OSError("cannot restore")
        real_replace(src, dst)

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(cache.os, "replace", replace)
    with cache.hold_outputs(tmp_path, ["x.json", "y.json"]) as held:
        cache.remove(tmp_path / "x.json")
        cache.remove(tmp_path / "y.json")
        with pytest.raises(OSError, match="locked"):
            held.commit()
    monkeypatch.undo()
    assert (tmp_path / cache.SAVING).is_file() and not (tmp_path / "x.json").exists()
    with cache.hold_outputs(tmp_path, ["x.json", "y.json"]):
        pass
    assert tree(tmp_path) == {"x.json": b"old x", "y.json": b"old y"}


def test_another_holds_heal_also_restores_what_the_killed_save_held(tmp_path):
    """A killed save of a.json, then a hold of other names (a rerank): its heal restores a.json
    too, so the marker it removes does not turn a.json's backup into a deletion."""
    write(tmp_path / cache.SAVING, b'["a.json", "sheets"]')
    write(tmp_path / "a.json.0123abcd.bak", b"old a")
    with cache.hold_outputs(tmp_path, ["highlights.json"]):
        pass
    assert tree(tmp_path) == {"a.json": b"old a"}
    with cache.hold_outputs(tmp_path, ["a.json"]):  # the analyze run after it
        pass
    assert tree(tmp_path) == {"a.json": b"old a"}


@pytest.mark.parametrize("marker", ["{", "[" * 100_000 + "]" * 100_000], ids=["garbled", "deep"])
def test_a_marker_nested_too_deeply_is_an_unreadable_one(tmp_path, marker):
    """It leaves the hold's own names: the backup of one goes back over its file."""
    write(tmp_path / cache.SAVING, marker.encode())
    write(tmp_path / "a.json.0123abcd.bak", b"old a")
    with cache.hold_outputs(tmp_path, ["a.json"]):
        pass
    assert tree(tmp_path) == {"a.json": b"old a"}


@pytest.mark.parametrize(
    "listed", ['["../outside", "/abs", "C:\\\\x", "../outside/y.json", 5, ""]', '"abc"', "{}"]
)
def test_a_marker_never_sends_the_heal_outside_the_folder(tmp_path, listed):
    """The names in a marker are not trusted: nothing outside the held folder is touched and
    the hold does not raise; a marker that is no list leaves the hold's own names."""
    folder = tmp_path / "proj"
    write(folder / cache.SAVING, listed)
    write(tmp_path / "outside" / "y.json.0123abcd.bak", b"outside")
    write(tmp_path / "outside.0123abcd.bak", b"sibling")
    write(folder / "a.json.0123abcd.bak", b"old a")
    before = tree(tmp_path / "outside"), (tmp_path / "outside.0123abcd.bak").read_bytes()
    with cache.hold_outputs(folder, ["a.json"]):
        pass
    assert (tree(tmp_path / "outside"), (tmp_path / "outside.0123abcd.bak").read_bytes()) == before
    assert tree(folder) == {"a.json": b"old a"}


def test_without_the_marker_a_backup_is_deleted_not_restored(tmp_path):
    """A file a finished save deleted on purpose is not brought back by a stray backup."""
    write(tmp_path / "a.json.0123abcd.bak", b"old a")
    with cache.hold_outputs(tmp_path, ["a.json"]):
        pass
    assert tree(tmp_path) == {}


def test_a_file_a_save_deletes_stays_deleted_and_no_marker_is_left(tmp_path):
    write(tmp_path / "a.json", b"old")
    write(tmp_path / "b.json", b"old")
    with cache.hold_outputs(tmp_path, ["a.json", "b.json"]) as held:
        cache.remove(tmp_path / "a.json")
        cache.save_json(tmp_path / "b.json", {"v": "new"})
        held.commit()
    assert sorted(tree(tmp_path)) == ["b.json"]
    with cache.hold_outputs(tmp_path, ["a.json", "b.json"]):  # the next run's heal
        pass
    assert sorted(tree(tmp_path)) == ["b.json"]


def test_a_failed_save_removes_the_marker_after_the_rollback(tmp_path, monkeypatch):
    write(tmp_path / "a.json", b"old")

    def replace(src, dst):
        raise OSError("disk error")

    monkeypatch.setattr(cache.os, "replace", replace)
    with cache.hold_outputs(tmp_path, ["a.json"]) as held:
        cache.save_json(tmp_path / "a.json", {"v": "new"})
        with pytest.raises(OSError, match="disk error"):
            held.commit()
    assert tree(tmp_path) == {"a.json": b"old"}


def test_a_rollback_goes_on_when_a_new_file_cannot_be_removed(tmp_path, monkeypatch):
    """The 3rd rename fails and removing an installed new file raises PermissionError: every
    old file is still put back."""
    for name in ["a.json", "b.json"]:
        write(tmp_path / name, b'{"v": "old"}')
    old = tree(tmp_path)
    real_replace, real_unlink, renames = cache.os.replace, Path.unlink, []

    def replace(src, dst):
        renames.append(Path(dst).name)
        if len(renames) == 3:
            raise OSError("disk error")
        real_replace(src, dst)

    def unlink(self, missing_ok=False):
        if self.name == "n1.json":
            raise PermissionError("locked")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(cache.os, "replace", replace)
    monkeypatch.setattr(Path, "unlink", unlink)
    with cache.hold_outputs(tmp_path, ["a.json", "n1.json", "b.json"]) as held:
        for name in ["a.json", "n1.json", "b.json"]:
            cache.save_json(tmp_path / name, {"v": "new"})
        with pytest.raises(OSError, match="disk error"):
            held.commit()
    monkeypatch.undo()
    got = tree(tmp_path)
    assert {k: got[k] for k in old} == old
    assert sorted(got) == ["a.json", "b.json", "n1.json"]  # n1.json could not be removed


@pytest.mark.parametrize("sig", ["SIGINT", "SIGBREAK", "SIGTERM"])
def test_a_cancel_during_the_commit_renames_every_file_then_interrupts(tmp_path, monkeypatch, sig):
    """Ctrl+C (or the CLI's Ctrl+Break, or its SIGTERM on POSIX) arriving between two renames
    waits for the last one: the project gets the whole new set, then KeyboardInterrupt, and
    the handlers are put back."""
    if sig not in {"SIGINT", "SIGBREAK" if os.name == "nt" else "SIGTERM"}:
        pytest.skip(f"the CLI does not stop on {sig} here")
    write(tmp_path / "a.json", b'{"v": "old"}')
    write(tmp_path / "b.json", b'{"v": "old"}')
    write(tmp_path / "sheets" / "old.jpg", b"jpg")
    signum, real_replace = getattr(signal, sig), cache.os.replace
    renamed = []

    def replace(src, dst):
        if not renamed:  # a cancel after the deletion, before a rename
            signal.raise_signal(signum)
        real_replace(src, dst)
        renamed.append(Path(dst).name)

    monkeypatch.setattr(cache.os, "replace", replace)
    with contextlib.ExitStack() as stack:
        if sig != "SIGINT":
            stack.enter_context(cli._stop_signal_as_interrupt())
        before = {s: signal.getsignal(s) for s in cache._INTERRUPTS}
        with cache.hold_outputs(tmp_path, ["a.json", "b.json", "sheets"]) as held:
            cache.save_json(tmp_path / "a.json", {"v": "new"})
            cache.save_json(tmp_path / "b.json", {"v": "new"})
            cache.remove(tmp_path / "sheets" / "old.jpg")
            with pytest.raises(KeyboardInterrupt):
                held.commit()
        assert {s: signal.getsignal(s) for s in cache._INTERRUPTS} == before
    assert renamed == ["a.json", "b.json"]
    assert sorted(tree(tmp_path)) == ["a.json", "b.json"]
    for name in renamed:
        assert json.loads((tmp_path / name).read_text(encoding="utf-8")) == {"v": "new"}


def test_a_commit_off_the_main_thread_defers_nothing(tmp_path, monkeypatch):
    """signal.signal works only on the main thread: elsewhere the commit runs as it is."""
    before, seen, errors = signal.getsignal(signal.SIGINT), [], []
    real_replace = cache.os.replace

    def replace(src, dst):
        seen.append(signal.getsignal(signal.SIGINT))
        real_replace(src, dst)

    def commit():
        try:
            held.commit()
        except BaseException as err:  # noqa: BLE001 - reported to the test below
            errors.append(err)

    monkeypatch.setattr(cache.os, "replace", replace)
    with cache.hold_outputs(tmp_path, ["a.json"]) as held:
        cache.save_json(tmp_path / "a.json", {"v": "new"})
        thread = threading.Thread(target=commit)
        thread.start()
        thread.join()
    assert errors == [] and seen == [before]
    assert json.loads((tmp_path / "a.json").read_text(encoding="utf-8")) == {"v": "new"}


def test_result_files_are_written_at_the_end_and_read_from_memory_meanwhile(run, monkeypatch):
    write(run.proj / "crash_check" / "c001_old_5.jpg", b"old sheet")
    run.segments = SPEECH
    run.events = [{**LAUGH, "source": str(run.video)}]
    run.plan = plan(**ALL_LAYERS)
    seen = []
    real = analyze.rescore

    def rescore(hl, ev, project, parts=None):
        seen.append((ev["events"], (project / "events.json").exists()))
        return real(hl, ev, project, parts)

    monkeypatch.setattr(analyze, "rescore", rescore)
    run.go("action")
    assert seen == [(run.events, False)]  # this run's events, before events.json exists
    (cand,) = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))["candidates"]
    assert cand["score"] > cand["score_pre_events"] == 50.0
    got = tree(run.proj)
    assert sorted(got) == [
        "activity.json", "crash_check/c001_a_10.jpg", "crashes.json", "events.json",
        "events.txt", "highlights.json", "transcript.txt",
    ]  # fmt: skip
    assert json.loads(got["events.json"])["events"] == run.events
    assert json.loads(got["crashes.json"])["crashes"][0]["t0"] == 10.0
    assert json.loads(got["activity.json"])["name"] == "puddle-hop"
    assert got["crash_check/c001_a_10.jpg"][:2] == b"\xff\xd8"  # a JPEG
    # events.txt as write_text gave it: the transcript and the event, text mode's endings
    want = [
        "# events.txt: transcript lines interleaved with detected events.",
        "# AUDIO = PANNs sound events (confidence, duration); OCR = on-screen HUD text;",
        "# VLM WINDOW = Vision model summary of a window (hl = highlight 0-10);",
        "# VLM = moment inside a window. Times are source time.",
        "# DIALOGUE = talk a text model marked (kind, strength, duration).",
        "# AD = an ad or sponsor read a text model marked (duration); it scores nothing.",
        "",
        f"# {run.video}",
        "[a.mp4 00:00:01.0-00:00:02.5] Here we go.",
        "[a.mp4 00:00:04.0-00:00:05.0] again",
        "[a.mp4 00:00:12.0] AUDIO: Laughter (1.00, 2.0s)",
        "",
    ]
    assert got["events.txt"] == os.linesep.join(want).encode("utf-8")


def test_the_standalone_writers_still_write_at_once(tmp_path, monkeypatch):
    """`cutpoint events` and `crashes` run no hold: their files are on disk at once, the
    sheet with the bytes cv2.imwrite gave."""
    jpath, tpath = report.write_outputs(tmp_path, ["a.mp4"], [], [], [], {}, {}, {})
    assert json.loads(jpath.read_text(encoding="utf-8"))["events"] == []
    assert tpath.read_bytes().startswith(b"# events.txt")
    images = []
    frames = (np.array([1.5]), np.full((1, 24, 32, 3), 90, np.uint8))
    monkeypatch.setattr(crash, "decode_window", lambda *a, **k: frames)
    c = {"source": "a.mp4", "t0": 1.0, "t1": 2.0, "caption": "c001"}
    sheet = crash.write_sheet(c, tmp_path / "crash_check" / "c.jpg")
    assert sheet is not None and sheet.is_file()
    real_encode = cv2.imencode

    def encode(ext, img, opts):
        images.append(img)
        return real_encode(ext, img, opts)

    monkeypatch.setattr(cv2, "imencode", encode)
    crash.write_sheet(c, tmp_path / "again.jpg")
    plain = tmp_path / "plain.jpg"
    cv2.imwrite(str(plain), images[0], [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert sheet.read_bytes() == plain.read_bytes() == (tmp_path / "again.jpg").read_bytes()


@pytest.mark.parametrize(
    ("where", "earlier"),
    [
        ("audio", True),
        ("visual", False),
        ("crash", True),
        ("write", False),
        ("ranking", True),
        ("vision", False),
    ],
)
def test_a_cancel_at_any_step_leaves_the_result_files_as_they_were(
    run, monkeypatch, where, earlier
):
    """A cancel in reactions, keyframes, crashes, the events write, ranking or vision: the
    earlier result files stay byte-identical and a first run leaves no project folder."""
    old = {**OLD_FILES, "highlights.json": b'{"style": "old", "candidates": []}'}
    if earlier:
        for name, data in old.items():
            write(run.proj / name, data)
        run.old = old["highlights.json"]
    run.events = [{**LAUGH, "source": str(run.video)}]
    run.plan = plan(**ALL_LAYERS)
    run.fail, run.cancel = where, True
    if where == "ranking":

        def rescore(*a):
            raise KeyboardInterrupt

        monkeypatch.setattr(analyze, "rescore", rescore)
    with pytest.raises(KeyboardInterrupt):
        run.go("action", vision=where == "vision")
    if earlier:
        assert tree(run.proj) == old
    else:
        assert not run.proj.exists()


def test_a_cancel_during_the_final_commit_leaves_every_result_file_new(run, monkeypatch):
    """Ctrl+C between the renames of the final commit: transcript.txt and highlights.json
    are new too, with events.json and the rest, then the run is cancelled."""
    old = {
        **OLD_FILES,
        "highlights.json": b'{"style": "old", "candidates": []}',
        "highlights.pre-events.json": b"{}",
        "transcript.txt": b"[a.mp4 00:00:00.0-00:00:01.0] old\r\n",
    }
    for name, data in old.items():
        write(run.proj / name, data)
    run.old = old["highlights.json"]
    run.segments = SPEECH
    run.events = [{**LAUGH, "source": str(run.video)}]
    run.plan = plan(**ALL_LAYERS)
    real_replace, renamed = cache.os.replace, []

    def replace(src, dst):
        if not renamed:
            signal.raise_signal(signal.SIGINT)
        real_replace(src, dst)
        renamed.append(Path(dst).name)

    monkeypatch.setattr(cache.os, "replace", replace)
    with pytest.raises(KeyboardInterrupt):
        run.go("action")
    assert renamed[-1] == "highlights.json"
    got = tree(run.proj)
    assert sorted(got) == [
        "action_cam_features/old-0123abcd.npz", "activity.json", "crash_check/c001_a_10.jpg",
        "crashes.json", "events.json", "events.txt", "highlights.json", "telemetry.json",
        "transcript.txt",
    ]  # fmt: skip
    for name in ["activity.json", "crashes.json", "events.json", "events.txt"]:
        assert got[name] != old[name]
    assert json.loads(got["highlights.json"])["candidates"][0]["id"] == "h001"
    assert b"Here we go." in got["transcript.txt"]


@pytest.mark.parametrize(("crashes", "want"), [(True, "puddle-hop"), (False, "generic")])
def test_action_cam_candidates_are_picked_with_the_projects_activity_prompts(
    run, monkeypatch, crashes, want
):
    """F3: the ranking step scores the beauty / people features (``actioncam.layer_features``,
    ``frame_scores``) with the captions of the activity.json the crash step wrote."""
    cam = SimpleNamespace(telemetry={str(run.video): object()}, unreadable=[])
    monkeypatch.setattr(actioncam, "prepare", lambda *a, **k: cam)
    monkeypatch.setattr(analyze, "probe", lambda path: SimpleNamespace(duration=60.0))
    seen = []

    def pick(r, style, max_candidates, timings, ctx):
        seen.append(activity.active_prompts().name)
        return r.candidates

    monkeypatch.setattr(analyze, "pick_candidates", pick)
    run.plan = plan(crashes=("crash",)) if crashes else plan()
    run.go("action-cam", layers=crashes)
    assert seen == [want]
    assert activity.active_prompts() == activity.default_prompts()


def test_an_action_cam_analysis_records_what_the_overlay_layer_did(run, monkeypatch):
    """#1776: action-cam has no bonus stage, which recorded ``settings.overlays``."""
    cam = SimpleNamespace(telemetry={str(run.video): object()}, unreadable=[])
    monkeypatch.setattr(actioncam, "prepare", lambda *a, **k: cam)
    monkeypatch.setattr(analyze, "probe", lambda path: SimpleNamespace(duration=60.0))
    monkeypatch.setattr(analyze, "pick_candidates", lambda r, *a: r.candidates)
    did = {"v": 2, "kinds": ["gauge"], "model": "m", "calls": 3, "events": {"gauge_peak": 4}}
    stats = {"overlays": did | {"regions": [{"name": "gauge1", "kind": "gauge"}]}}
    write(run.proj / "events.json", json.dumps({"events": [], "windows": [], "stats": stats}))
    run.go("action-cam", layers=False)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["settings"]["overlays"] == did | {"confirmed": ["gauge"]}


@pytest.mark.parametrize("cancel", [False, True])
def test_ski_features_and_telemetry_json_are_written_at_the_end(run, monkeypatch, cancel):
    """The stale features go and the new ones and telemetry.json come only when the run
    completes; the second actioncam.prepare reads this run's crashes.json from memory."""
    for name in ("telemetry.json", "action_cam_features/old-0123abcd.npz"):
        write(run.proj / name, OLD_FILES[name])
    monkeypatch.setattr(analyze, "probe", lambda path: SimpleNamespace(duration=60.0))
    monkeypatch.setattr(actioncam, "extract", lambda src, duration: None)  # no telemetry
    seen = []

    def pick(r, style, max_candidates, timings, ctx):
        seen.append((len(ctx.crashes), (run.proj / "crashes.json").exists()))
        grid = np.zeros(5, np.float32)
        actioncam.save_features(ctx.project, r.source, 0.0, 60.0, {"speed": grid}, grid, grid, [])
        assert not actioncam.features_path(run.proj, r.source).exists()
        return r.candidates

    monkeypatch.setattr(analyze, "pick_candidates", pick)
    run.plan = plan(crashes=("crash",))
    run.fail, run.cancel = ("vision" if cancel else None), cancel
    with pytest.raises(KeyboardInterrupt) if cancel else contextlib.nullcontext():
        run.go("action-cam", vision=cancel)
    assert seen == [(1, False)]
    got = tree(run.proj)
    if cancel:
        assert got == {
            k: OLD_FILES[k] for k in ("telemetry.json", "action_cam_features/old-0123abcd.npz")
        }
        return
    new = actioncam.features_path(run.proj, run.video)
    assert "action_cam_features/old-0123abcd.npz" not in got
    assert actioncam.load_features(new)["features"]["speed"].tolist() == [0.0] * 5
    assert json.loads(got["telemetry.json"])["sources"] == {str(run.video): None}


# ----------------------------------------------------------------- action-cam without telemetry (#939)
FELL_BACK = {"from": "action-cam", "reason": "no telemetry"}


def _cam_run(run, monkeypatch, telemetry: dict[str, bool], extracted: dict[str, bool]):
    """``run`` over the sources of ``telemetry`` (the stream probe per source name);
    ``extracted`` says which ones actioncam.prepare reads telemetry from."""
    by_name = dict(telemetry)
    monkeypatch.setattr(analyze, "has_telemetry", lambda src, timeout=60: by_name[src.name])
    monkeypatch.setattr(analyze, "probe", lambda path: SimpleNamespace(duration=60.0))
    prepared = []

    def prepare(sources, durations, project, **kw):
        prepared.append(sources)
        return SimpleNamespace(
            telemetry={str(s): object() if extracted.get(s.name) else None for s in sources},
            unreadable=[],
        )

    monkeypatch.setattr(actioncam, "prepare", prepare)
    monkeypatch.setattr(analyze, "pick_candidates", lambda r, *a, **k: r.candidates)
    videos = [run.video] + [write(run.video.parent / n) for n in telemetry if n != run.video.name]
    return videos, prepared


def _no_telemetry_warnings(res) -> list[dict]:
    return [w for w in res.warnings if w["code"] == analyze.NO_TELEMETRY_WARNING]


def test_action_cam_without_any_telemetry_runs_as_action(run, monkeypatch, caplog):
    """#939: no source has telemetry, so the analysis runs as action (scenes on, its layer
    category) and records the request; one warning names every source."""
    videos, prepared = _cam_run(run, monkeypatch, {"a.mp4": False, "b.mp4": False}, {})
    scenes = []
    real_source = analyze.analyze_source

    def source(src, style, tr, use_scenes, *a, **k):
        scenes.append((style.name, use_scenes))
        return real_source(src, style, tr, use_scenes, *a, **k)

    monkeypatch.setattr(analyze, "analyze_source", source)
    with caplog.at_level(logging.WARNING), jsonout.run("analyze") as res:
        analyze.analyze(videos, get_style("action-cam"), run.proj, vision=False, layers=True)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert (hl["style"], hl["style_kind"]) == ("action", get_style("action").kind)
    st = hl["settings"]
    assert (st["style_requested"], st["style_fallback"], st["scenes"]) == (
        "action-cam",
        FELL_BACK,
        True,
    )
    assert "mask_friends" not in st and "detection" not in hl
    assert scenes == [("action", True)] * 2 and prepared == [] and run.cats == [None]
    [warning] = _no_telemetry_warnings(res)
    assert warning["files"] == [str(v) for v in videos]
    assert "so the action style was used" in warning["message"]
    assert warning["message"] in [r.getMessage() for r in caplog.records]  # also a WARNING line
    assert not (run.proj / "telemetry.json").exists()


def test_action_cam_whose_telemetry_cannot_be_read_runs_as_action(run, monkeypatch, caplog):
    """Every source has telemetry but every read fails: as without telemetry, with a WARNING
    naming the files, nothing cached (no telemetry.json) and a record that says why."""
    videos, _ = _cam_run(run, monkeypatch, {"a.mp4": True, "b.mp4": True}, {})
    raised = []

    def prepare(sources, durations, project, *, raise_if_all_failed=True):
        raised.append(raise_if_all_failed)
        return SimpleNamespace(
            telemetry={str(s): None for s in sources}, unreadable=[str(s) for s in sources]
        )

    monkeypatch.setattr(actioncam, "prepare", prepare)
    with caplog.at_level(logging.WARNING), jsonout.run("analyze") as res:
        analyze.analyze(videos, get_style("action-cam"), run.proj, vision=False, layers=True)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    st = hl["settings"]
    assert hl["style"] == "action" and st["style_requested"] == "action-cam"
    assert st["style_fallback"] == {"from": "action-cam", "reason": "telemetry not read"}
    assert st["scenes"] is True and raised == [False]
    [warning] = _no_telemetry_warnings(res)
    assert warning["files"] == [str(v) for v in videos]
    assert "could be read from any source (a.mp4, b.mp4)" in warning["message"]
    assert warning["message"] in [r.getMessage() for r in caplog.records]  # also a WARNING line
    assert not (run.proj / "telemetry.json").exists()


def test_a_360_project_still_raises_when_every_telemetry_read_fails(run, monkeypatch):
    """No fallback without ``telemetry_fallback`` (``360 analyze``): the read error stays."""
    videos, _ = _cam_run(run, monkeypatch, {"a.mp4": True}, {})
    raised = []

    def prepare(sources, durations, project, *, raise_if_all_failed=True):
        raised.append(raise_if_all_failed)
        raise OSError("Input/output error")

    monkeypatch.setattr(actioncam, "prepare", prepare)
    with pytest.raises(OSError, match="Input/output"):
        analyze.analyze(
            videos, get_style("action-cam"), run.proj, vision=False, telemetry_fallback=False
        )
    assert raised == [True]


def test_a_fallen_back_style_keeps_the_must_include_crash_it_was_given(run, monkeypatch):
    _cam_run(run, monkeypatch, {"a.mp4": False}, {})
    from dataclasses import replace  # noqa: PLC0415

    run.go(replace(get_style("action-cam"), must_include_crash=0.8))
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["style"] == "action" and hl["settings"]["must_include_crash"] == 0.8


def user_style(name: str, base: str) -> dict:
    """A schema-1 style file named ``name`` over ``base``."""
    return {"schema": 1, "name": name, "base": base, "source": "hand"}


def test_an_action_cam_style_file_falls_back_and_is_named(run, monkeypatch, home):
    """A style file over action-cam falls back too; the warning and the record name it."""
    styles = home / "styles"
    write(styles / "trail.json", json.dumps(user_style("trail", "action-cam")))
    _cam_run(run, monkeypatch, {"a.mp4": False}, {})
    assert get_style("trail").kind == "action-cam"
    with jsonout.run("analyze") as res:
        run.go("trail")
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["style"] == "action"
    assert hl["settings"]["style_requested"] == "trail"
    assert hl["settings"]["style_fallback"] == {"from": "trail", "reason": "no telemetry"}
    [warning] = _no_telemetry_warnings(res)
    assert "trail (an action-cam style)" in warning["message"]


def test_a_project_with_some_telemetry_stays_action_cam_and_names_the_rest(run, monkeypatch):
    videos, prepared = _cam_run(run, monkeypatch, {"a.mp4": True, "b.mp4": False}, {"a.mp4": True})
    with jsonout.run("analyze") as res:
        analyze.analyze(videos, get_style("action-cam"), run.proj, vision=False, use_scenes=False)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["style"] == "action-cam" and "style_fallback" not in hl["settings"]
    assert "style_requested" not in hl["settings"] and len(prepared) == 1
    [warning] = _no_telemetry_warnings(res)
    assert warning["files"] == [str(videos[1])]
    assert warning["message"].startswith("1 source(s) have no camera telemetry")
    assert "rank with the moments of the sources that have it" in warning["message"]


def test_features_by_source_of_an_action_cam_run_follows_each_sources_telemetry(run, monkeypatch):
    """#960 end to end: the sources' own sets are known only after the ranking step picks from
    them, so ``settings.features_by_source`` names the telemetry-less source's smaller set."""
    videos, _ = _cam_run(run, monkeypatch, {"a.mp4": True, "b.mp4": False}, {"a.mp4": True})
    full = SimpleNamespace(meta={"gps_samples": 10}, grid={"wind": np.zeros(1)})
    monkeypatch.setattr(
        actioncam,
        "prepare",
        lambda sources, durations, project, **kw: SimpleNamespace(
            telemetry={str(s): full if s.name == "a.mp4" else None for s in sources},
            unreadable=[],
        ),
    )

    def pick(r, style, max_candidates, timings, cam_ctx):
        r.avail = actioncam.source_available(features.available(), cam_ctx.telemetry[str(r.source)])
        return r.candidates

    monkeypatch.setattr(analyze, "pick_candidates", pick)
    analyze.analyze(videos, get_style("action-cam"), run.proj, vision=False, use_scenes=False)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["style"] == "action-cam"
    install = features.available()
    assert hl["settings"]["features_by_source"] == {
        str(videos[0]): sorted(install),
        str(videos[1]): sorted(install - frozenset(actioncam.TELEMETRY_FEATURES)),
    }
    assert hl["settings"]["features_available"] == sorted(install)


def _mixed_part(tmp_path, monkeypatch, src: Path, telemetry: bool):
    """Candidates of one 60 s action-cam source of a project where ``a.mp4`` has telemetry
    (a jump) and ``b.mp4`` none (light laughter and talk, under the fixed pick floor)."""
    from cutpoint.telemetry import DT, Telemetry, paint_spans  # noqa: PLC0415

    n = 600
    z = np.zeros(n)
    grid = {k: z.copy() for k in ("crash", "carve", "wind", "vibration", "indoor", "faces")}
    grid |= {"gps_ok": np.ones(n), "speed_kmh": np.full(n, 30.0)}
    grid |= {"still_mask": z.copy(), "lift_mask": z.copy()}
    grid["airtime"] = paint_spans(n, [(20.0, 21.0, 1.0)])
    events = [{"type": "airtime", "t": 20.0, "end": 21.0, "air_s": 1.0}]
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    tel = Telemetry(
        source=str(a), duration=n * DT, grid=grid, events=events, meta={"gps_samples": n}
    )
    monkeypatch.setattr(actioncam, "layer_features", lambda *_a, **_k: {})
    ctx = actioncam.ActionCamContext(
        project=tmp_path / "proj",
        telemetry={str(a): tel, str(b): None} if telemetry else {str(a): tel},
        speed_ref=np.array([]),
    )
    sig = {k: z.copy() for k in ("loudness", "speech", "laughter", "scene", "continuity")}
    if src == b:
        sig["laughter"] = paint_spans(n, [(30.0, 31.0, 0.3)])  # 0.015 weighted
        sig["speech"] = paint_spans(n, [(50.0, 51.0, 0.5)])  # 0.01 weighted
    ps = analyze.PartSignals(n, sig, [], [], [], [], [])
    res = analyze.SourceResult(src, None, 0.0, n * DT, [], [], None, ps)
    return analyze.pick_candidates(res, get_style("action-cam"), None, {}, ctx)


def _as_before(monkeypatch):
    """The scoring before #950: every source over the project's features, the fixed floor."""
    monkeypatch.setattr(actioncam, "source_available", lambda avail, tel: avail)


def _imu_only_part(tmp_path, monkeypatch):
    """Candidates of ``c.mp4``, a 60 s source with IMU telemetry only (no GPS rows, no wind
    meter, as an Insta360 X3 file), in a project with a full-telemetry ``a.mp4`` and a
    ``b.mp4`` without telemetry: a jump and light laughter just under the fixed pick floor."""
    from cutpoint.telemetry import DT, Telemetry, paint_spans  # noqa: PLC0415

    n = 600
    z = np.zeros(n)
    grid = {k: z.copy() for k in ("crash", "carve", "wind", "vibration", "indoor", "faces")}
    grid |= {"gps_ok": z.copy(), "speed_kmh": np.full(n, np.nan)}
    grid |= {"still_mask": z.copy(), "lift_mask": z.copy()}
    grid["airtime"] = paint_spans(n, [(20.0, 21.0, 0.5)])
    events = [{"type": "airtime", "t": 20.0, "end": 21.0, "air_s": 0.5}]
    a, b, c = (tmp_path / f"{x}.mp4" for x in "abc")
    full = Telemetry(str(a), n * DT, dict(grid), meta={"gps_samples": n})
    imu = Telemetry(str(c), n * DT, grid, events=events, meta={"gps_samples": 0})
    monkeypatch.setattr(actioncam, "layer_features", lambda *_a, **_k: {})
    ctx = actioncam.ActionCamContext(
        project=tmp_path / "proj",
        telemetry={str(a): full, str(b): None, str(c): imu},
        speed_ref=np.array([]),
    )
    sig = {k: z.copy() for k in ("loudness", "speech", "laughter", "scene", "continuity")}
    sig["laughter"] = paint_spans(n, [(40.0, 41.0, 0.38)])  # 0.019 weighted
    ps = analyze.PartSignals(n, sig, [], [], [], [], [])
    res = analyze.SourceResult(c, None, 0.0, n * DT, [], [], None, ps)
    return analyze.pick_candidates(res, get_style("action-cam"), None, {}, ctx)


def test_an_imu_only_source_is_scored_over_its_own_features(tmp_path, monkeypatch):
    """#959: a source with telemetry but no GPS rows and no wind reading leaves only
    ``speed`` out of its divisor, and its pick floor scales by the same ratio, so its
    laughter under the fixed floor is a candidate and its jump scores higher than before."""
    style = get_style("action-cam")
    w, avail = style.weights, scorer.available_for()
    own = (frozenset(features.REGISTRY) if avail is None else avail) - {"speed"}
    now = _imu_only_part(tmp_path, monkeypatch)
    assert sorted(c.kind for c in now) == ["airtime", "social"]
    for c in now:
        assert 0.0 < c.score <= 100.0
        assert c.score == features.to_score(c.peak, w, own)
    _as_before(monkeypatch)
    [before] = _imu_only_part(tmp_path, monkeypatch)
    jump = next(c for c in now if c.kind == "airtime")
    assert before.kind == "airtime" and before.peak == jump.peak
    assert jump.score > before.score == features.to_score(before.peak, w, avail)


def test_full_and_no_telemetry_sources_score_as_on_main(tmp_path, monkeypatch):
    """#959: the full-telemetry and the no-telemetry source of a mixed project keep the
    picks and scores they had on main (e8cad80): the scoring is rebuilt here from main's
    ``source_available`` (telemetry or not), so the check holds in every edition."""
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    now = {s: _digest(_mixed_part(tmp_path, monkeypatch, s, telemetry=True)) for s in (a, b)}
    assert now[a] and now[b]

    real = actioncam.source_available

    def on_main(avail, tel):
        return avail if tel is not None else real(avail, None)

    monkeypatch.setattr(actioncam, "source_available", on_main)
    then = {s: _digest(_mixed_part(tmp_path, monkeypatch, s, telemetry=True)) for s in (a, b)}
    assert now == then


def _digest(cands) -> list[tuple]:
    return [(c.start, c.end, c.peak_t, c.peak, c.kind, c.score, c.signals) for c in cands]


def test_a_telemetry_source_of_a_mixed_project_scores_as_before(tmp_path, monkeypatch):
    """#950: the source with telemetry gets exactly the picks and scores it got before,
    with or without a sibling without telemetry, and the unscaled pick floor."""
    a = tmp_path / "a.mp4"
    floors = []
    real_pick = actioncam.pick

    def spy(*args, **kwargs):
        floors.append(kwargs.get("floor", actioncam.PICK_FLOOR))
        return real_pick(*args, **kwargs)

    monkeypatch.setattr(actioncam, "pick", spy)
    now = _digest(_mixed_part(tmp_path, monkeypatch, a, telemetry=True))
    assert floors == [0.02] and floors == [actioncam.PICK_FLOOR]
    alone = _digest(_mixed_part(tmp_path, monkeypatch, a, telemetry=False))
    assert now == alone and now
    w, avail = get_style("action-cam").weights, scorer.available_for()
    assert [d[5] for d in now] == [features.to_score(d[3], w, avail) for d in now]


def test_a_source_without_telemetry_gives_moments_that_reach_the_default_edit(
    tmp_path, monkeypatch
):
    """#950: the no-telemetry source of a mixed project picked nothing (the fixed floor);
    now it gives candidates, scored over its own features (at most 100), and some of them
    are in the default edit (``suggested_top``)."""
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    style = get_style("action-cam")
    jump = _mixed_part(tmp_path, monkeypatch, a, telemetry=True)
    talk = _mixed_part(tmp_path, monkeypatch, b, telemetry=True)
    assert {c.kind for c in talk} == {"social", "speech"}
    own = actioncam.source_available(scorer.available_for(), None)
    for c in talk:
        assert 0.0 < c.score <= 100.0
        assert c.score == features.to_score(c.peak, style.weights, own)
    records = [{"source": str(c.source), "start": c.start, "end": c.end, "score": c.score}
               for c in jump + talk]  # fmt: skip
    edit = default_fit.fit_target(records, style.target_total)
    assert any(r["source"] == str(b) for r in edit)
    _as_before(monkeypatch)
    assert _mixed_part(tmp_path, monkeypatch, b, telemetry=True) == []


def test_telemetry_that_cannot_be_read_warns_without_falling_back(run, monkeypatch):
    """The stream is there, the extraction finds nothing: action-cam, with the warning."""
    _cam_run(run, monkeypatch, {"a.mp4": True}, {"a.mp4": False})
    with jsonout.run("analyze") as res:
        run.go("action-cam")
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["style"] == "action-cam" and "style_fallback" not in hl["settings"]
    [warning] = _no_telemetry_warnings(res)
    assert warning["files"] == [str(run.video)]


def test_the_rerank_of_one_json_run_warns_once(run, monkeypatch, caplog):
    """Review F1: analyze then its re-rank (``360 analyze``, ``edit --events``) in one
    ``--json`` command give one warning and one WARNING line."""
    _cam_run(run, monkeypatch, {"a.mp4": True}, {"a.mp4": False})
    with caplog.at_level(logging.WARNING), jsonout.run("analyze") as res:
        run.go("action-cam")
        reanalyze.reanalyze(run.proj)
    [warning] = _no_telemetry_warnings(res)
    assert [r.getMessage() for r in caplog.records].count(warning["message"]) == 1


def test_full_telemetry_gives_no_warning(run, monkeypatch):
    _cam_run(run, monkeypatch, {"a.mp4": True}, {"a.mp4": True})
    with jsonout.run("analyze") as res:
        run.go("action-cam")
    assert _no_telemetry_warnings(res) == []


def test_360_never_falls_back(run, monkeypatch):
    """``360 analyze`` (telemetry_fallback False) stays action-cam on footage without it."""
    _, prepared = _cam_run(run, monkeypatch, {"a.mp4": False}, {})
    with jsonout.run("analyze") as res:
        run.go("action-cam", telemetry_fallback=False)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["style"] == "action-cam" and "style_fallback" not in hl["settings"]
    assert len(prepared) == 1
    [warning] = _no_telemetry_warnings(res)  # still told: the sources have none
    assert warning["files"] == [str(run.video)]


def test_other_styles_never_probe_for_telemetry(run, monkeypatch):
    monkeypatch.setattr(analyze, "has_telemetry", lambda *a, **k: pytest.fail("probed"))
    with jsonout.run("analyze") as res:
        run.go("action")
    assert _no_telemetry_warnings(res) == []


def test_a_fallen_back_project_re_runs_with_its_request(run, monkeypatch):
    """reanalyze asks for the requested style again: the probe decides as before and the
    request stays recorded."""
    _cam_run(run, monkeypatch, {"a.mp4": False}, {})
    run.go("action-cam")
    reanalyze.reanalyze(run.proj)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["style"] == "action"
    assert (hl["settings"]["style_requested"], hl["settings"]["style_fallback"]) == (
        "action-cam",
        FELL_BACK,
    )


def test_analyze_json_reports_the_fallback(run, monkeypatch, capsys):
    _cam_run(run, monkeypatch, {"a.mp4": False}, {})
    argv = ["analyze", str(run.video), "--style", "action-cam", "--out", "s"]
    code, doc = run_json(capsys, argv)
    assert code == 0 and doc["ok"] is True and doc["outputs"]["style"] == "action"
    [warning] = [w for w in doc["warnings"] if w["code"] == "action_cam_no_telemetry"]
    assert warning["files"] == [str(run.video)]


def test_edit_style_action_cam_finishes_on_footage_without_telemetry(run, monkeypatch, capsys):
    """``edit --style action-cam`` goes through the same analysis: it runs as action and
    the edit reaches its clips and final video."""
    from cutpoint import edit  # noqa: PLC0415

    _cam_run(run, monkeypatch, {"a.mp4": False}, {})
    seen = []

    def export(project, **kw):
        seen.append(json.loads((project / "highlights.json").read_text(encoding="utf-8")))
        clips = write(project / "clips" / "001_a.mp4").parent
        return clips

    def assemble(clips_dir, out=None, **kw):
        return write(clips_dir.parent / "final.mp4", b"final")

    monkeypatch.setattr(edit, "export_clips", export)
    monkeypatch.setattr(edit, "assemble", assemble)
    argv = ["edit", str(run.video), "--style", "action-cam", "--no-vision", "--out", "e"]
    code, doc = run_json(capsys, argv)
    assert code == 0 and doc["ok"] is True
    [hl] = seen
    assert hl["style"] == "action" and hl["candidates"]
    assert hl["settings"]["style_fallback"] == FELL_BACK
    assert "action_cam_no_telemetry" in [w["code"] for w in doc["warnings"]]


# ----------------------------------------------------------------- background OCR (#375)
class FakePrefetch:
    """``_ocr_prefetch``'s reader: records offers, the reader ``run_events`` gets, and
    whether the project folder still existed when it was closed."""

    def __init__(self, proj: Path) -> None:
        self.proj = proj
        self.offers: list[tuple[str, float, bool]] = []
        self.closed_with_folder: bool | None = None
        self.closed_early: bool | None = None
        self.probe = lambda: None
        self.waits: dict[str, float] = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.closed_with_folder is None:  # the first close
            self.closed_with_folder = self.proj.is_dir()
            self.closed_early = self.probe()

    def offer(self, src, duration, ok):
        self.offers.append((Path(src).name, duration, ok))


@pytest.fixture
def prefetched(run, monkeypatch):
    """``run`` with a fake OCR prefetch; ``run.read_error`` / ``run.device`` shape the
    transcription the fake ``analyze_source`` reports."""
    pre = FakePrefetch(run.proj)
    # closed after the layers ran, before ranking ends with highlights.json
    pre.probe = lambda: bool(run.events_calls) and "highlights.json" not in run.saves
    run.pre, run.read_error, run.device = pre, None, "cuda"
    monkeypatch.setattr(analyze, "_ocr_prefetch", lambda *a: pre)
    inner = analyze.analyze_source

    def analyze_source(src, style, tr, *a, read_checked=None, **kw):
        tr.device = run.device
        res = inner(src, style, tr, *a, **kw)
        res.read_error = run.read_error
        if read_checked is not None:
            read_checked(res.info, run.read_error)
        return res

    monkeypatch.setattr(analyze, "analyze_source", analyze_source)
    return run


@pytest.mark.parametrize(
    ("device", "read_error", "ok"),
    [("cuda", None, True), ("cpu", None, False), ("cuda", {"failure_time": 30.0}, False)],
)
def test_sources_are_offered_to_the_ocr_prefetch(prefetched, device, read_error, ok):
    prefetched.plan = plan(reactions=("audio",), keyframes=("ocr",))
    prefetched.device, prefetched.read_error = device, read_error
    prefetched.go("gaming")
    assert prefetched.pre.offers == [("a.mp4", 60.0, ok)]
    (_, _, kw) = prefetched.events_calls[0]
    assert kw["prefetch"] is prefetched.pre
    assert prefetched.pre.closed_early  # stopped once the layers are done


def test_a_style_without_scenes_turns_them_off_for_the_source(prefetched, monkeypatch):
    """The style's own ``use_scenes`` is applied before the sources are transcribed."""
    from dataclasses import replace  # noqa: PLC0415

    prefetched.plan = plan(reactions=("audio",), keyframes=("ocr",))
    seen = []
    inner = analyze.analyze_source

    def source(src, style, tr, use_scenes, *a, **kw):
        seen.append(use_scenes)
        return inner(src, style, tr, use_scenes, *a, **kw)

    monkeypatch.setattr(analyze, "analyze_source", source)
    prefetched.go(replace(get_style("gaming"), use_scenes=False), use_scenes=True)
    assert seen == [False]
    assert _hl(prefetched)["settings"]["scenes"] is False


def test_the_ocr_prefetch_stops_before_a_cancelled_run_cleans_up(prefetched):
    prefetched.plan = plan(reactions=("audio",), keyframes=("ocr",))
    prefetched.fail, prefetched.cancel = "audio", True
    with pytest.raises(KeyboardInterrupt):
        prefetched.go("gaming")
    assert prefetched.pre.closed_with_folder is True  # output_dir's cleanup comes after


# ----------------------------------------------------------------- --skip and analysis.skip
@pytest.mark.parametrize(
    ("cfg", "argv", "skip"),
    [
        (None, [], ()),
        (["crashes"], [], ("crashes",)),
        (["crashes", "crashes", "reactions"], [], ("crashes", "reactions")),  # de-duplicated
        (["crashes"], ["--skip", "keyframes"], ("keyframes",)),  # the option wins
    ],
)
def test_config_analysis_skip_is_the_default(home, tmp_path, monkeypatch, cfg, argv, skip):
    if cfg is not None:
        set_config(home, analysis={"skip": cfg})
    video = write(tmp_path / "a.mp4")
    seen: list = []
    monkeypatch.setattr(analyze, "analyze", lambda *a, **kw: seen.append(kw["skip"]))
    assert cli.main(["analyze", str(video), "--out", "p", *argv]) == 0
    assert seen == [skip]
    assert config.analysis_skip() == tuple(dict.fromkeys(cfg or ()))


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"analysis": []}, "analysis must be an object"),
        ({"analysis": {"skip": "crashes"}}, "analysis.skip must be a list"),
        ({"analysis": {"skip": ["ranking"]}}, "analysis.skip has 'ranking'"),
    ],
)
def test_config_analysis_skip_is_validated(home, data, message):
    set_config(home, **data)
    with pytest.raises(ValueError, match=message):
        config.get_config()


# ----------------------------------------------------------------- plan_layers
@pytest.fixture
def env(monkeypatch):
    """A machine with the events extra, every model file, CUDA and no telemetry."""
    state = SimpleNamespace(cuda=True, telemetry=False, missing=[], modules=("json",))
    monkeypatch.setattr(analyze, "EVENTS_MODULES", state.modules)
    monkeypatch.setattr(analyze, "_cuda", lambda: state.cuda)
    monkeypatch.setattr(analyze, "has_telemetry", lambda src: state.telemetry)
    monkeypatch.setattr(
        event_paths,
        "missing_files",
        lambda layers: [(c, Path(c)) for c, ls in state.missing if set(ls) & set(layers)],
    )
    return state


def planned(style: str, skip=()):
    p = analyze.plan_layers(get_style(style), [Path("a.mp4")], skip)
    return p.layers, p.skipped


@pytest.mark.parametrize(
    ("style", "layers", "skipped"),
    [
        ("funny", {"reactions": ("audio",), "keyframes": ("ocr",)}, {"crashes"}),
        ("gaming", {"reactions": ("audio",), "keyframes": ("ocr",)}, {"crashes"}),
        (
            "action",
            {
                "reactions": ("audio", "voice"),
                "keyframes": ("visual",),
                "crashes": ("crash",),
            },
            set(),
        ),
        # #1485: the overlay layer is off by default: no keyframe layer for talk
        ("commentary", {"reactions": ("audio",)}, {"crashes", "keyframes"}),
    ],
)
def test_plan_by_style(env, style, layers, skipped):
    got, why = planned(style)
    assert got == layers and set(why) == skipped
    if "crashes" in why:
        assert why["crashes"] == "not action-cam footage"


@pytest.mark.parametrize("visual_index", [False, True])
def test_plan_never_runs_the_overlay_layer(env, visual_index):
    """#1485: the layer runs only with ``cutpoint events --layers overlay``, for any style."""
    for style in ("gaming", "funny", "action", "sport", "action-cam", "commentary"):
        p = analyze.plan_layers(get_style(style), [Path("a.mp4")], (), None, visual_index)
        assert "overlay" not in p.all_layers(), style


@pytest.mark.parametrize(
    ("style", "cat", "keyframes", "crashes"),
    [
        ("funny", category.GENERAL, ("visual",), True),  # funny on camera footage: no HUD OCR
        ("action", category.GAMEPLAY, ("ocr",), False),
        ("commentary", category.TALK, None, False),  # #1485: no overlay layer by default
        ("funny", category.ACTION, ("visual",), True),  # action footage: visual layer and crashes
    ],
)
def test_plan_follows_the_detected_category_not_the_style(env, style, cat, keyframes, crashes):
    p = analyze.plan_layers(get_style(style), [Path("a.mp4")], (), cat)
    assert p.layers.get("keyframes") == keyframes and ("crashes" in p.layers) == crashes
    assert p.game == (cat == category.GAMEPLAY)


@pytest.mark.parametrize(
    ("style", "off", "on"),
    [
        ("gaming", ("ocr",), ("ocr", "visual")),  # the index first, the HUD text after it
        ("funny", ("ocr",), ("ocr", "visual")),
        ("commentary", None, ("visual",)),
        ("action", ("visual",), ("visual",)),  # the option changes nothing
        ("sport", ("visual",), ("visual",)),
        ("action-cam", ("visual",), ("visual",)),
    ],
)
def test_plan_visual_index_is_opt_in_for_the_styles_without_it(env, style, off, on):
    for want, flag in ((off, False), (on, True)):
        p = analyze.plan_layers(get_style(style), [Path("a.mp4")], (), None, flag)
        assert p.layers.get("keyframes") == want
    assert (
        analyze.plan_layers(get_style(style), [Path("a.mp4")], ()).layers.get("keyframes") == off
    )  # the default is off


def test_plan_visual_index_follows_the_skip_option(env):
    p = analyze.plan_layers(get_style("gaming"), [Path("a.mp4")], ("keyframes",), None, True)
    assert "keyframes" not in p.layers and p.skipped["keyframes"] == analyze.SKIP_OPTION


def test_plan_visual_index_without_cuda_is_the_light_index_after_the_hud_text(env):
    """#989: without CUDA the visual index is the light frame index (CLIP on the CPU, chat
    only), after the HUD text."""
    env.cuda = False
    p = analyze.plan_layers(get_style("gaming"), [Path("a.mp4")], (), None, True)
    assert p.layers["keyframes"] == ("ocr", "visual_light") and "keyframes" not in p.skipped
    assert p.no_visual == analyze.SKIP_NO_CUDA
    talk = analyze.plan_layers(get_style("commentary"), [Path("a.mp4")], (), None, True)
    assert talk.layers["keyframes"] == ("visual_light",) and "keyframes" not in talk.skipped


@pytest.mark.parametrize(
    ("style", "keyframes"),
    [("gaming", ("ocr",)), ("funny", ("ocr",)), ("commentary", None)],
)
def test_plan_without_cuda_gives_no_light_index_where_a_gpu_writes_none(env, style, keyframes):
    """Q5 option (a): only where a GPU run indexes (here: no --visual-index)."""
    env.cuda = False
    assert (
        analyze.plan_layers(get_style(style), [Path("a.mp4")], ()).layers.get("keyframes")
        == keyframes
    )


@pytest.mark.parametrize(
    ("style", "cat", "keyframes"),
    [
        ("sport", None, ("visual_light",)),  # the sport style is action footage
        ("action-cam", None, ("visual_light",)),
        ("funny", "general", ("visual_light",)),
        ("commentary", "general", ("visual_light",)),
        ("funny", "gameplay", ("ocr",)),
    ],
)
def test_plan_without_cuda_plans_the_light_index_for_the_footage_a_gpu_indexes(
    env, style, cat, keyframes
):
    """#989: by the footage category (sport via action, general), not only the style."""
    env.cuda = False
    p = analyze.plan_layers(get_style(style), [Path("a.mp4")], (), cat)
    assert p.layers["keyframes"] == keyframes
    assert (p.no_visual == analyze.SKIP_NO_CUDA) is ("visual_light" in keyframes)


def test_plan_light_index_without_clip_files_is_left_out(env):
    env.cuda, env.missing = False, [("visual", ["visual_light"])]
    p = analyze.plan_layers(get_style("gaming"), [Path("a.mp4")], (), None, True)
    assert p.layers["keyframes"] == ("ocr",)
    got, why = planned("action")
    assert "keyframes" in why and "keyframes" not in got  # no overlay layer to keep it


def test_plan_visual_index_without_clip_files_keeps_the_hud_text(env):
    env.missing = [("visual", ["visual"])]
    p = analyze.plan_layers(get_style("gaming"), [Path("a.mp4")], (), None, True)
    assert p.layers["keyframes"] == ("ocr",) and "keyframes" not in p.skipped


def test_plan_visual_index_without_the_events_extra_is_skipped_like_the_rest(env, monkeypatch):
    monkeypatch.setattr(analyze, "EVENTS_MODULES", ("no_such_module_xyz",))
    p = analyze.plan_layers(get_style("commentary"), [Path("a.mp4")], (), None, True)
    assert not p.layers and p.skipped["keyframes"] == analyze.SKIP_NO_EXTRA


def test_analyze_hands_the_option_to_the_plan(run):
    run.go("gaming")
    run.go("gaming", visual_index=True)
    assert run.indexes == [False, True]


def test_plan_ski_is_action_footage(env):
    got, _ = planned("action-cam")
    assert got["crashes"] == ("crash",) and got["keyframes"] == ("visual",)


def test_plan_telemetry_turns_crashes_on_for_any_style(env):
    env.telemetry = True
    got, why = planned("funny")
    assert got["crashes"] == ("crash",) and got["reactions"] == ("audio", "voice")
    assert got["keyframes"] == ("ocr",) and why == {}


def test_plan_without_cuda_writes_the_light_index_in_place_of_the_clip_keyframes(env):
    env.cuda = False
    p = analyze.plan_layers(get_style("action"), [Path("a.mp4")], ())
    assert p.layers["keyframes"] == ("visual_light",) and "keyframes" not in p.skipped
    assert p.no_visual == analyze.SKIP_NO_CUDA  # the crashes step still says why
    assert p.layers["crashes"] == ("crash",)
    assert planned("funny")[0]["keyframes"] == ("ocr",)  # HUD text needs no CUDA
    assert planned("action", skip=("keyframes",))[1]["keyframes"] == analyze.SKIP_OPTION


def test_plan_cuda_check_uses_torch(env, monkeypatch):
    monkeypatch.undo()  # the real _cuda
    for on in (True, False):
        fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda on=on: on))
        monkeypatch.setitem(sys.modules, "torch", fake)
        assert analyze._cuda() is on


@pytest.mark.parametrize("broken", ["import", "call"])
def test_plan_a_broken_torch_counts_as_no_cuda(env, monkeypatch, broken):
    """F2: torch that fails to load (a missing DLL) or to answer leaves keyframes out
    instead of failing the analysis."""
    monkeypatch.setattr(analyze, "_cuda", REAL_CUDA)
    if broken == "import":
        monkeypatch.setitem(sys.modules, "torch", None)  # import raises ImportError
    else:

        def dll_error():
            raise OSError("[WinError 126] c10.dll could not be loaded")

        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
            is_available=dll_error)))  # fmt: skip
    got, why = planned("action")
    assert got["keyframes"] == ("visual_light",) and "keyframes" not in why
    assert got["crashes"] == ("crash",)


def test_plan_skip_option_leaves_steps_out(env):
    got, why = planned("action", skip=("reactions", "crashes"))
    assert got == {"keyframes": ("visual",)}
    assert why == dict.fromkeys(("reactions", "crashes"), "left out by --skip or analysis.skip")
    # skipping crashes drops the voice layer
    assert planned("action", skip=("crashes",))[0]["reactions"] == ("audio",)


def test_plan_everything_skipped_is_an_empty_plan(env):
    got, why = planned("action", skip=analyze.SKIPPABLE)
    assert got == {} and set(why) == set(analyze.SKIPPABLE)


def test_plan_without_the_events_extra_skips_every_step(env, monkeypatch):
    monkeypatch.setattr(analyze, "EVENTS_MODULES", ("no_such_module_for_cutpoint_tests",))
    got, why = planned("action")
    assert got == {}
    assert why == dict.fromkeys(("reactions", "keyframes", "crashes"), "events extra not installed")


def test_plan_without_the_extra_still_reports_the_steps_not_wanted(env, monkeypatch):
    monkeypatch.setattr(analyze, "EVENTS_MODULES", ("no_such_module_for_cutpoint_tests",))
    _got, why = planned("funny")  # commentary has no keyframe layer
    assert why["crashes"] == "not action-cam footage"
    assert why["reactions"] == "events extra not installed"


def test_plan_missing_voice_files_keep_the_other_reaction_layers(env):
    env.missing = [("voice", ("voice",))]
    got, why = planned("action")
    assert got["reactions"] == ("audio",) and "reactions" not in why


def test_plan_missing_model_files_skip_that_step_only(env):
    env.missing = [("panns", ("ocr",))]
    got, why = planned("funny")
    assert got == {"reactions": ("audio",)}
    assert why["keyframes"].startswith("model files missing (cutpoint setup --only panns")


# ----------------------------------------------------------------- has_telemetry
@pytest.fixture
def probe_env(monkeypatch):
    state = SimpleNamespace(imu=None, streams=[], error=None)
    monkeypatch.setattr(insta360, "imu_source", lambda p: state.imu)

    def fake_probe(path, **kw):
        if state.error:
            raise state.error
        return {
            "streams": [{"index": i, "codec_tag_string": t} for i, t in enumerate(state.streams)]
        }

    monkeypatch.setattr(telemetry, "ffprobe_json", fake_probe)
    return state


@pytest.mark.parametrize(
    ("imu", "streams", "error", "want"),
    [
        (Path("x_00_.insv"), [], None, True),  # Insta360 trailer: no probe needed
        (None, ["avc1", "mp4a", "gpmd"], None, True),  # GoPro GPMF track
        (None, ["avc1", "mp4a"], None, False),
        (None, [], FFmpegError("bad file"), False),
        (None, [], OSError("gone"), False),
    ],
)
def test_has_telemetry(probe_env, imu, streams, error, want):
    probe_env.imu, probe_env.streams, probe_env.error = imu, streams, error
    assert telemetry.has_telemetry(Path("a.mp4")) is want


# ----------------------------------------------------------------- common / scoring helpers
def test_pending_highlights_is_visible_only_inside_the_block(tmp_path):
    write(tmp_path / "highlights.json", json.dumps({"sources": [], "from": "file"}))
    data = {"sources": [], "from": "memory"}
    with common.pending_highlights(tmp_path, data):
        assert common.load_highlights(tmp_path) is data
        assert common.load_highlights(tmp_path / "." / "") is data  # same folder, any spelling
    assert common.load_highlights(tmp_path)["from"] == "file"


def test_pending_highlights_is_removed_when_the_block_raises(tmp_path):
    write(tmp_path / "highlights.json", json.dumps({"sources": []}))
    with pytest.raises(RuntimeError), common.pending_highlights(tmp_path, {"sources": ["x"]}):
        raise RuntimeError
    assert common.load_highlights(tmp_path) == {"sources": []}


def test_rescore_in_memory_equals_rescore_highlights(tmp_path, monkeypatch):
    monkeypatch.setattr(scoring, "segments", lambda src, language=None: [])
    src = str(tmp_path / "a.mp4")
    cands = [
        {"id": "h001", "source": src, "start": 10.0, "end": 20.0, "score": 40.0, "signals": {}},
        {"id": "h002", "source": src, "start": 100.0, "end": 110.0, "score": 60.0, "signals": {}},
    ]
    hl = {"style": "funny", "settings": {"target_total": 15}, "candidates": cands,
          "suggested_top": 1}  # fmt: skip
    ev = {
        "created": "2026-01-01T00:00:00",
        "events": [
            {
                "source": src,
                "kind": "audio",
                "label": "Laughter",
                "confidence": 0.9,
                "start": 12.0,
                "end": 13.0,
            },
        ],
        "windows": [],
    }
    proj = tmp_path / "proj"
    write(proj / "highlights.json", json.dumps(hl))
    write(proj / "events.json", json.dumps(ev))
    changed_disk = scoring.rescore_highlights(proj)
    memory = json.loads(json.dumps(hl))
    changed_mem = scoring.rescore(memory, ev, proj)
    on_disk = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
    assert changed_mem == changed_disk == 1
    assert memory == on_disk
    boosted = next(c for c in memory["candidates"] if c["id"] == "h001")
    assert boosted["score"] > 40.0 and boosted["score_pre_events"] == 40.0


def test_a_highlights_file_without_style_or_candidates_rescores_without_raising(
    tmp_path, monkeypatch
):
    """#1015: ``cutpoint events`` on a bare {"sources": [...]} file: no KeyError, a sane file."""
    monkeypatch.setattr(scoring, "segments", lambda src, language=None: [])
    src = str(tmp_path / "a.mp4")
    ev = {
        "created": "2026-01-01T00:00:00",
        "events": [
            {"source": src, "kind": "audio", "label": "Laughter", "confidence": 0.9,
             "start": 12.0, "end": 13.0},
        ],
        "windows": [],
    }  # fmt: skip
    proj = tmp_path / "proj"
    write(proj / "highlights.json", json.dumps({"sources": [{"path": src}]}))
    write(proj / "events.json", json.dumps(ev))
    assert scoring.rescore_highlights(proj) == 0
    saved = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
    assert saved["candidates"] == []
    assert saved["sources"] == [{"path": src}]
    assert saved["settings"]["events_rescored"] == ev["created"]


def test_a_detected_gaming_file_without_candidates_keeps_its_nominee(tmp_path, monkeypatch):
    """Nominees of an open-list style are not lost when ``candidates`` is missing."""
    from cutpoint import scorer  # noqa: PLC0415
    from event_candidates_helpers import SRC, events_of, feed, grid  # noqa: PLC0415

    monkeypatch.setattr(scoring, "segments", lambda src, language=None: [])
    hl = {"sources": [{"path": SRC}], "detection": {"style": "gaming"}}
    scorer.rescore_events(hl, events_of([feed(100.0)]), tmp_path, [grid()])
    assert len([c for c in hl["candidates"] if scoring.is_nominated(c)]) == 1


# ----------------------------------------------------------------- cached OCR and pct
@pytest.mark.parametrize(("layers", "ocr_updates"), [((), 0), (("ocr",), 2)])
def test_only_a_running_ocr_layer_reports_pct(tmp_path, monkeypatch, layers, ocr_updates):
    """Follow-up C: reading cached OCR events (``--skip keyframes`` on a game style) sends
    no pct to whatever step is running."""
    srcs = [SimpleNamespace(path=tmp_path / f"{n}.mp4", name=f"{n}.mp4") for n in "ab"]
    stub_run_events(monkeypatch, srcs)
    monkeypatch.setattr(pipeline, "OcrEngine", lambda: None)
    monkeypatch.setattr(pipeline, "load_preset", lambda *a: None)
    updates: list = []
    monkeypatch.setattr(progress, "update", lambda *a, **k: updates.append(a))
    calls = []

    def ocr_events(s, *a, **k):
        calls.append(s.name)
        if len(calls) == 2:
            raise _Stop  # both sources read: the rest of the run is not needed
        return [], {}

    monkeypatch.setattr(pipeline, "detect_ocr_events", ocr_events)
    with pytest.raises(_Stop):
        pipeline.run_events(tmp_path, layers=layers, cached_ocr=True, discover=False)
    assert calls == ["a.mp4", "b.mp4"]
    assert len(updates) == ocr_updates


# ----------------------------------------------------------------- --style auto (#513)
GAME_PROBE = {"handler": "VideoHandle", "frames": 16, "hud_static": 0.01, "static_share": 0.05}
CAMERA_PROBE = {"make": "Apple", "frames": 16, "hud_static": 0.0, "static_share": 0.0}


@pytest.fixture
def probed(run, monkeypatch):
    """``run`` with the footage probe faked: ``run.probe`` is the SourceProbe fields."""
    run.probe, run.probes = dict(GAME_PROBE), []

    def fake(src, vision=None):
        run.probes.append(src)
        return category.SourceProbe(str(src), 60.0, False, **run.probe)

    monkeypatch.setattr(category, "probe_source", fake)
    return run


def _hl(run) -> dict:
    return json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))


def test_style_auto_records_the_style_it_chose_and_why(probed, capsys):
    code, doc = run_json(capsys, ["analyze", str(probed.video), "--style", "auto", "--out", "s"])
    assert code == 0 and doc["warnings"] == []
    hl = json.loads(Path(doc["outputs"]["highlights"]).read_text(encoding="utf-8"))
    assert hl["style"] == doc["outputs"]["style"] == "gaming"
    assert hl["settings"]["style_requested"] == "auto"
    det = hl["detection"]
    assert det == doc["outputs"]["detection"]
    assert (det["category"], det["emphasis"], det["style"], det["fallback"]) == (
        "gameplay", "hype", "gaming", None,
    )  # fmt: skip
    assert [s["path"] for s in det["sources"]] == [str(probed.video)]
    assert probed.cats == ["gameplay"]


@pytest.mark.parametrize(
    ("score", "style", "named"),
    [
        # leans to gameplay (some HUD evidence): the best guess's style
        ((category.GAMEPLAY_MIN + category.GAMEPLAY_SURE) / 2, "gaming", "Gameplay"),
        # leans to nothing: the General style (#896)
        ((category.GENERAL_SURE + category.GAMEPLAY_MIN) / 2, "action", "General"),
    ],
)
def test_an_ambiguous_detection_follows_its_best_guess_and_warns(
    probed, capsys, monkeypatch, score, style, named
):
    monkeypatch.setattr(category, "gameplay_score", lambda p: (score, ["screen recorder tags"]))
    code, doc = run_json(capsys, ["analyze", str(probed.video), "--style", "auto", "--out", "s"])
    assert code == 0
    det = doc["outputs"]["detection"]
    assert det["ambiguous"] is True and det["fallback"] == style == doc["outputs"]["style"]
    [warning] = doc["warnings"]
    assert warning["code"] == "style_ambiguous" and warning["files"] == [str(probed.video)]
    assert f"using the {named} style ({style})" in warning["message"]
    assert probed.cats == [None]  # the fallback style plans its own layers


_PLAN_LAYERS = analyze.plan_layers  # the real one (the ``run`` fixture fakes it)
_UNSURE_GENERAL = (category.GENERAL_SURE + category.GAMEPLAY_MIN) / 2
_UNSURE_GAMEPLAY = (category.GAMEPLAY_MIN + category.GAMEPLAY_SURE) / 2


def _footage(probed, monkeypatch, footage: str) -> None:
    """Fake the probe so the detection finds ``footage`` (talk, unsure-general,
    unsure-gameplay or gameplay)."""
    if footage == "talk":  # camera footage, mostly speech (test_talk_is_decided_...)
        monkeypatch.setattr(category, "TALK_MIN_S", 30.0)
        probed.probe = dict(CAMERA_PROBE)
        words = [{"start": float(t), "end": t + 0.9, "word": "so"} for t in range(50)]
        probed.segments = [{"start": 0.0, "end": 50.0, "text": "so", "words": words}]
    elif footage != "gameplay":
        score = _UNSURE_GENERAL if footage == "unsure-general" else _UNSURE_GAMEPLAY
        monkeypatch.setattr(category, "gameplay_score", lambda p: (score, ["recorder tags"]))


def _planned_layers(probed, monkeypatch, cat: str | None) -> dict:
    """What the real plan_layers plans for the ``funny`` style and the recorded ``cat`` on a
    machine with the events extra, every model file and CUDA, and no telemetry."""
    monkeypatch.setattr(analyze, "EVENTS_MODULES", ("json",))
    monkeypatch.setattr(event_paths, "missing_files", lambda layers: [])
    monkeypatch.setattr(analyze, "_cuda", lambda: True)
    monkeypatch.setattr(analyze, "has_telemetry", lambda *a, **k: False)
    return _PLAN_LAYERS(get_style("funny"), [probed.video], (), cat).layers


@pytest.mark.parametrize(
    ("footage", "cat", "keyframes", "crashes"),
    [
        ("talk", "talk", None, False),  # no HUD OCR on talk
        ("unsure-general", "general", ("visual",), True),  # General's layers, not gameplay's
        ("unsure-gameplay", "gameplay", ("ocr",), False),  # the best guess is gameplay
        ("gameplay", "gameplay", ("ocr",), False),
    ],
)
def test_funny_detection_plans_the_layers_of_the_footage(
    probed, monkeypatch, footage, cat, keyframes, crashes
):
    """funny-moments planned gameplay layers (HUD OCR, discovery) on any footage: with the
    emphasis ``funny`` the style is funny for every category, and the detected category (an
    unsure one: gameplay if that is the best guess, else General) plans the layers."""
    _footage(probed, monkeypatch, footage)
    probed.go(analyze.AutoRequest("funny"))
    hl = _hl(probed)
    assert hl["style"] == "funny" and hl["detection"]["emphasis"] == "funny"
    assert probed.cats == [cat]
    layers = _planned_layers(probed, monkeypatch, probed.cats[0])
    assert layers.get("keyframes") == keyframes and ("crashes" in layers) == crashes


def test_talk_is_decided_after_transcription(probed, monkeypatch):
    """General footage long enough for talk waits for the transcript: mostly speech makes it
    commentary, and the transcript signals wait for that style."""
    monkeypatch.setattr(category, "TALK_MIN_S", 30.0)
    probed.probe = dict(CAMERA_PROBE)
    words = [{"start": float(t), "end": t + 0.9, "word": "so"} for t in range(50)]
    probed.segments = [{"start": 0.0, "end": 50.0, "text": "so", "words": words}]
    seen = []
    real = analyze.analyze_source
    monkeypatch.setattr(
        analyze, "analyze_source", lambda *a, **kw: seen.append(kw) or real(*a, **kw)
    )
    probed.go(analyze.AutoRequest("hype"))
    hl = _hl(probed)
    assert hl["style"] == "commentary" and hl["detection"]["category"] == "talk"
    assert [(kw["pick"], kw["text"]) for kw in seen] == [(False, False)]
    assert probed.cats == ["talk"]


def test_an_explicit_style_never_probes(run, capsys, monkeypatch):
    """No frame probe and no HUD text check (OCR) with an explicit style."""
    monkeypatch.setattr(category, "probe_source", lambda src, vision=None: pytest.fail("probed"))
    monkeypatch.setattr(category, "text_probe", lambda *a: pytest.fail("OCR check"))
    run.go("gaming")
    code, doc = run_json(capsys, ["analyze", str(run.video), "--style", "gaming", "--out", "s"])
    assert code == 0 and "detection" not in doc["outputs"]


def test_sources_of_two_categories_warn_in_the_json_envelope(probed, capsys, monkeypatch):
    other = write(probed.video.parent / "b.mp4")
    fields = {str(probed.video): GAME_PROBE, str(other): CAMERA_PROBE}
    monkeypatch.setattr(
        category,
        "probe_source",
        lambda src, vision=None: category.SourceProbe(str(src), 60.0, False, **fields[str(src)]),
    )
    code, doc = run_json(
        capsys, ["analyze", str(probed.video.parent), "--style", "auto", "--out", "s"]
    )
    assert code == 0
    [warning] = [w for w in doc["warnings"] if w["code"] == "style_sources_disagree"]
    assert len(warning["files"]) == 1 and warning["files"][0] in fields
    assert set(doc["outputs"]["detection"]["scores"].values()) >= {0.5}


def test_reanalyze_keeps_the_detection_and_never_probes_again(probed, monkeypatch):
    probed.go(analyze.AutoRequest("hype"))
    before = _hl(probed)
    monkeypatch.setattr(
        category, "probe_source", lambda src, vision=None: pytest.fail("probed again")
    )
    reanalyze.reanalyze(probed.proj)
    after = _hl(probed)
    assert after["style"] == "gaming" and after["detection"] == before["detection"]
    assert after["settings"]["style_requested"] == "auto"


def test_reanalyze_of_an_unsure_funny_detection_plans_general_layers(probed, monkeypatch):
    """funny-moments planned gameplay layers (HUD OCR, discovery) on any footage: a re-analysis
    with the layers (``rerank --analyze`` to the same style) of an unsure funny detection that
    leans to general plans General's layers from the record, not the funny style's
    (gameplay's)."""
    _footage(probed, monkeypatch, "unsure-general")
    probed.go(analyze.AutoRequest("funny"))
    det = _hl(probed)["detection"]
    assert (det["category"], det["fallback"], det["emphasis"]) == ("general", "funny", "funny")
    probed.cats.clear()
    probed.old = (probed.proj / "highlights.json").read_bytes()
    reanalyze.reanalyze(probed.proj, get_style("funny"))
    assert _hl(probed)["style"] == "funny" and probed.cats == ["general"]


# ------------------------------------------------------------ --vision-detect-all (#1069)
@pytest.mark.parametrize(
    ("kw", "style", "flag"),
    [
        ({"vision_detect_all": True}, analyze.AutoRequest("hype"), True),
        ({"vision_detect_all": False}, analyze.AutoRequest("hype"), None),
        ({}, analyze.AutoRequest("hype"), None),
        ({"vision_detect_all": True}, "gaming", None),  # an explicit style detects nothing
    ],
)
def test_vision_detect_all_is_recorded_only_when_on_and_the_style_is_auto(probed, kw, style, flag):
    probed.go(style, vision=None, **kw)
    st = _hl(probed)["settings"]
    assert st.get("vision_detect_all") is flag
    assert "vision_detect_all" not in st or flag is True
    if style == "gaming":
        assert "detection" not in _hl(probed)
    else:
        assert (_hl(probed)["detection"].get("vision_detect_all") is True) is (flag is True)


def test_vision_detect_all_reaches_the_probes_of_the_detection(probed, monkeypatch):
    asked = []
    monkeypatch.setattr(
        category,
        "probe_source",
        lambda src, vision=None: (
            asked.append(vision and vision.every_source)
            or category.SourceProbe(str(src), 60.0, False, **GAME_PROBE)
        ),
    )
    probed.go(analyze.AutoRequest("hype"), vision=None, vision_detect_all=True)
    assert asked == [True]
    asked.clear()
    probed.go(analyze.AutoRequest("hype"), vision=None)
    assert asked == [False]


def test_vision_detect_all_off_with_the_detections_vision_off_asks_as_today(probed, monkeypatch):
    asked = []
    monkeypatch.setattr(
        category,
        "probe_source",
        lambda src, vision=None: (
            asked.append(vision) or category.SourceProbe(str(src), 60.0, False, **GAME_PROBE)
        ),
    )
    probed.go(analyze.AutoRequest("hype"), vision_detect=False, vision_detect_all=True)
    assert asked == [None]  # no vision client at all
    assert "vision_detect_all" not in _hl(probed)["detection"]
    assert "vision_detect_all" not in _hl(probed)["settings"]  # the --no-vision-detect guard


@pytest.mark.parametrize(
    ("cfg", "argv", "rated", "footage", "frames"),
    [
        ({}, [], False, True, True),  # the defaults: no rating, the detection's vision on
        ({}, ["--vision"], True, True, True),
        ({}, ["--no-vision"], False, True, True),  # the breaking change: the detection stays on
        ({}, ["--vision", "--no-vision-detect"], True, False, False),  # the rating unaffected
        ({"vision": False}, [], False, True, True),  # an old config.json: the rating only
        ({"vision_detect": False}, ["--vision-detect"], False, True, True),  # the flag wins
    ],
)
def test_the_rating_and_the_detections_vision_are_two_switches(
    probed, home, capsys, monkeypatch, cfg, argv, rated, footage, frames
):
    """--vision / --no-vision / "vision" turn only the per-moment rating on or off;
    --vision-detect / --no-vision-detect / "vision_detect" (default on) decide whether new
    frames go to a vision model for the detection: the footage check of --style auto
    (``footage``), and the HUD map, its top-up, the feed labels and the overlay reads
    (``frames``, in this run and in the later ``events`` / ``resume`` that follow the record).
    Breaking change: --no-vision (and "vision": false) no longer turns the detection's off."""
    set_config(home, **cfg)
    probed.plan = analyze.LayerPlan(layers={"keyframes": ("ocr",)}, game=True)
    clients = []
    monkeypatch.setattr(
        category,
        "probe_source",
        lambda src, vision=None: (
            clients.append(vision) or category.SourceProbe(str(src), 60.0, False, **GAME_PROBE)
        ),
    )
    argv = ["analyze", str(probed.video), "--style", "auto", "--out", "s", *argv]
    code, doc = run_json(capsys, argv)
    assert code == 0, doc["error"]
    hl = json.loads(Path(doc["outputs"]["highlights"]).read_text(encoding="utf-8"))
    assert (probed.rated > 0) is rated
    assert [c is not None for c in clients] == [footage]
    [(_, _, kw)] = probed.events_calls
    now = not pipeline.vision_detect_off(kw["vision_detect"], hl)
    later = not pipeline.vision_detect_off(None, hl)
    assert (now, later) == (frames, frames)


def test_reanalyze_keeps_vision_detect_all_and_never_probes_again(probed, monkeypatch):
    probed.go(analyze.AutoRequest("hype"), vision=None, vision_detect_all=True)
    before = _hl(probed)
    assert before["settings"]["vision_detect_all"] is True
    monkeypatch.setattr(
        category, "probe_source", lambda src, vision=None: pytest.fail("probed again")
    )
    reanalyze.reanalyze(probed.proj)
    after = _hl(probed)
    assert after["settings"]["vision_detect_all"] is True
    assert after["detection"] == before["detection"]


def test_reanalyze_without_vision_detect_all_records_none(probed):
    probed.go(analyze.AutoRequest("hype"), vision=None)
    reanalyze.reanalyze(probed.proj)
    assert "vision_detect_all" not in _hl(probed)["settings"]


# ----------------------------------------------------------------- per-source timings (#725)
@pytest.mark.parametrize("cached", [True, False])
def test_analyze_source_times_each_stage_and_flags_a_cached_source(tmp_path, monkeypatch, cached):
    src = write(tmp_path / "a.mp4")
    info = MediaInfo(src, 100.0, 100.0, 640, 360, Fraction(30), "yuv420p", "h264", 1, "aac",
                     16000, 1)  # fmt: skip
    cdir = tmp_path / "cache"
    if cached:
        write(cdir / "audio16k.wav")
        write(cdir / analyze.CLOCK_FILE)
        write(cdir / "transcript-m.json", "[]")
    monkeypatch.setattr(analyze, "probe", lambda path: info)
    monkeypatch.setenv("CUTPOINT_SOUND_FILES", "0")  # ffmpeg's extract, faked here (#1978)
    monkeypatch.setattr(analyze.cache, "source_dir", lambda s, off=0.0: cdir)
    monkeypatch.setattr(analyze, "extract_audio", lambda *a, **k: write(a[1]))
    monkeypatch.setattr(analyze, "check_read", lambda *a: None)
    monkeypatch.setattr(analyze, "_loudness", lambda wav, cdir: (np.zeros(1), np.zeros(1)))
    monkeypatch.setattr(scenes, "scene_cuts", lambda *a, **k: [])

    class Tr:
        model_name = "m"
        language = None

        def transcribe(self, wav, on_progress=None):
            return []

    timings: dict = {}
    res = analyze.analyze_source(src, get_style("gaming"), Tr(), True, None, timings)
    assert set(res.stages) == {*analyze.SOURCE_STAGES, "cached"}
    assert res.stages["cached"] is cached
    assert all(res.stages[k] >= 0 for k in analyze.SOURCE_STAGES)
    assert {"audio_extract_s", "loudness_s", "transcribe_s", "scenes_s"} <= set(timings)


def test_source_timings_lists_each_part_with_the_ocr_wait_on_the_first(tmp_path):
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    info = MediaInfo(a, 60.0, 60.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None)

    def result(path, offset=0.0, cached=False):
        stages = {"probe_s": 0.1, "scenes_s": 2.0, "cached": cached}
        return analyze.SourceResult(path, info, offset, 60.0, [], [], None, stages=stages)

    pre = SimpleNamespace(waits={str(a): 1.234})
    got = analyze._source_timings([result(a), result(a, 30.0), result(b, cached=True)], pre)
    assert [(g["source"], g.get("offset"), g["ocr_wait_s"], g["cached"]) for g in got] == [
        (str(a), None, 1.23, False),
        (str(a), 30.0, 0.0, False),
        (str(b), None, 0.0, True),
    ]
    assert all(g[k] >= 0 for g in got for k in (*analyze.SOURCE_STAGES, "ocr_wait_s"))
    assert got[0]["scenes_s"] == 2.0 and got[0]["loudness_s"] == 0.0
    assert analyze._source_timings([result(a)], None)[0]["ocr_wait_s"] == 0.0


def test_highlights_json_has_the_per_source_timings(prefetched):
    run = prefetched
    run.plan = plan(keyframes=("ocr",))
    run.pre.waits = {str(run.video): 0.5}  # keyed as the real OcrPrefetch.take() keys it
    run.go()
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    (rec,) = hl["timings"]["sources"]
    assert rec["source"] == hl["sources"][0]["path"]
    assert rec["cached"] is False and rec["ocr_wait_s"] == 0.5
    assert {"total_s", "events_s"} <= set(hl["timings"])  # the sums stay


# ----------------------------------------------------------------- vision with speech
def _speech_run(run, monkeypatch, transcript, rating=8.0):
    """``run`` with a recording rater: every ``cached``/``rate`` call keeps its ``transcript``
    keyword; the one candidate (score 50) has ``transcript`` and the rater rates ``rating``."""
    calls: list[tuple[str, object]] = []

    def one(src, style, tr, use_scenes, max_cand, timings, **kw):
        info = MediaInfo(
            src, 60.0, 60.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None
        )
        cand = analyze.Candidate(
            src, 10.0, 20.0, 15.0, 1.0, {"loudness": 1.0}, score=50.0, transcript=transcript
        )
        return analyze.SourceResult(src, info, 0.0, 60.0, [cand], [], None)

    class Rater:
        cache_only = False
        hits = asked = missed = 0
        stats = dict.fromkeys(
            ("calls", "grab_s", "load_s", "prompt_s", "reply_s", "prompt_tokens", "reply_tokens"), 0
        )
        model = "m"
        provider_name = "ollama"
        consent_needed = None

        def __init__(self, **_):
            pass

        def available(self):
            return run.vision_ok

        def cached(self, src, start, end, base, activity=None, transcript=None, laughter=False):
            calls.append(("cached", transcript))
            return SimpleNamespace(score=rating, label="nice")

        def rate(self, src, start, end, base, activity=None, transcript=None, laughter=False):
            calls.append(("rate", transcript))
            return SimpleNamespace(score=rating, label="nice")

        def unload(self):
            pass

    monkeypatch.setattr(analyze, "analyze_source", one)
    monkeypatch.setattr(vision_step, "VisionRater", Rater)
    return calls


def _only_candidate(run):
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    (cand,) = hl["candidates"]
    return cand


def test_the_candidates_speech_goes_to_rate_and_to_both_cached_lookups(run, monkeypatch):
    said = "No way, that was close"
    calls = _speech_run(run, monkeypatch, said)
    run.go(vision=True, vision_top=1)  # online: the resume lookup, then the rating
    assert calls == [("cached", said), ("rate", said)]
    assert _only_candidate(run)["transcript"] == said

    calls.clear()
    run.vision_ok = False  # offline: the lookup before the step, and the one of the step
    run.go(vision=True, vision_top=1)
    assert [n for n, _ in calls].count("cached") >= 1  # the offline lookup has speech too
    assert [t for _, t in calls] == [said] * len(calls)


@pytest.mark.usefixtures("pinned_prior")
def test_a_rating_with_speech_is_centred_on_its_own_kind_not_lifted(run, monkeypatch):
    """#909: the speech prompt rates higher than the frames-only one, so each kind is centred
    on its own mean (here shrunk toward its prior, one rating of 5), not lowered by 1.9."""
    weight = get_style("funny").vision_weight
    assert weight > 0
    _speech_run(run, monkeypatch, "Wow, look at that", rating=5.9)
    run.go(vision=True, vision_top=1)
    cand = _only_candidate(run)
    centre = (5.9 + 4 * vision.RATING_PRIOR["other", "speech"]) / 5  # 5.26
    assert centre == pytest.approx(5.26)
    assert cand["vision_rated"]["kind"] == "speech" and cand["vision_rated"]["centre"] == 5.26
    assert cand["score"] == vision_record.vision_blend(
        50.0, 5 + 5.9 - centre, weight
    )  # 5.64 -> 51.92
    assert cand["score"] == 51.9
    assert cand["signals"]["vision"] == 5.9  # the raw rating

    # a frames-only rating the same distance above its prior ends at the same score
    _speech_run(run, monkeypatch, "", rating=4.0)
    run.go(vision=True, vision_top=1)
    other = _only_candidate(run)
    assert other["vision_rated"]["kind"] == "frames" and other["vision_rated"]["centre"] == 3.36
    assert other["score"] == cand["score"]


@pytest.mark.usefixtures("pinned_prior")
@pytest.mark.parametrize(
    ("style", "said", "rating", "kind", "centre", "centred"),
    [
        ("funny", "Wow", 1.0, "speech", 4.28, 1.72),  # a low rating stays low, never negative
        ("funny", "Wow", 8.0, "speech", 5.68, 7.32),
        ("funny", "   \n ", 8.0, "frames", 4.16, 8.84),  # no words: the frames-only prompt
        ("funny", "<<>>", 8.0, "frames", 4.16, 8.84),  # only brackets: no words
        ("funny", None, 8.0, "frames", 4.16, 8.84),
        ("action-cam", "Wow", 8.0, "frames", 4.16, 8.84),  # action-cam never sends speech
    ],
)
def test_the_prompt_kind_is_speech_only_when_there_are_words(
    style, said, rating, kind, centre, centred
):
    """One rating is centred on (r + 4 * prior) / 5 of its kind; the centre becomes 5."""
    weight = get_style(style).vision_weight
    cand = {
        "source": "a.mp4", "start": 1.0, "end": 5.0, "score": 50.0, "label": "x",
        "signals": {}, "transcript": said,
    }  # fmt: skip

    class Rater:
        cache_only = True
        hits = asked = missed = 0
        stats = dict.fromkeys(
            ("calls", "grab_s", "load_s", "prompt_s", "reply_s", "prompt_tokens", "reply_tokens"), 0
        )
        model = "m"
        provider_name = "ollama"

        def rate(self, *a, **k):
            return SimpleNamespace(score=rating, label="nice")

        def unload(self):
            pass

    out = vision_step._rate_vision([cand], Rater(), get_style(style), None, 0)
    assert out.used is True and out.by_kind == {kind: 1}
    assert out.centres == {kind: pytest.approx(centre)}
    assert cand["vision_rated"]["kind"] == kind and cand["vision_rated"]["centre"] == centre
    assert cand["score"] == vision_record.vision_blend(50.0, centred, weight)
    assert cand["signals"]["vision"] == rating


# ----------------------------------------------------------------- HUD OCR det skip (#807)
class _Ran(Exception):
    """run_events was reached."""


def _events_det_skip(project: Path, monkeypatch, *argv: str) -> bool:
    """The ``det_skip`` a ``cutpoint events <project> ...`` run gives its OCR layer."""
    import argparse  # noqa: PLC0415

    seen: list = []

    def run_events(project, **kw):
        seen.append(kw["ocr"].det_skip)
        raise _Ran

    monkeypatch.setattr("cutpoint.events.pipeline.run_events", run_events)
    parser = argparse.ArgumentParser()
    events_cli.add_arguments(parser)
    with pytest.raises(_Ran):
        events_cli.run_args(parser.parse_args([str(project), *argv]))
    return seen[0]


def test_events_reads_ocr_as_the_analysis_did(home, run, monkeypatch) -> None:
    run.plan = plan(reactions=("audio",), keyframes=("ocr",))
    run.go("gaming")
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert "ocr_det_skip" not in hl["settings"]  # off: highlights.json as before
    assert _events_det_skip(run.proj, monkeypatch, "--layers", "vlm") is False
    # config on does not change it: the analysis read without the skip
    set_config(home, ocr_det_skip=True)
    assert _events_det_skip(run.proj, monkeypatch, "--layers", "vlm") is False
    set_config(home, ocr_det_skip=False)

    run.go("gaming", ocr_det_skip=True)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["settings"]["ocr_det_skip"] is True
    # no flag, config off: the analysis's setting, so the cached OCR read is found
    assert _events_det_skip(run.proj, monkeypatch, "--layers", "vlm") is True
    assert _events_det_skip(run.proj, monkeypatch) is True
    assert _events_det_skip(run.proj, monkeypatch, "--no-ocr-det-skip") is False
    # a re-rank keeps it
    reanalyze.reanalyze(run.proj)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["settings"]["ocr_det_skip"] is True


# ------------------------------------------------------- the vision HUD map's switch (#1485)
def _mapped(run) -> bool:
    """The ``hud_map`` the last run's OCR layer got."""
    return run.events_calls[-1][2]["ocr"].hud_map


def test_an_analysis_with_the_hud_map_off_records_it_and_a_re_analysis_keeps_it(run) -> None:
    run.plan = plan(reactions=("audio",), keyframes=("ocr",))
    run.go("gaming")
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert "hud_map_off" not in hl["settings"] and _mapped(run) is True  # on: as before
    run.go("gaming", hud_map=False)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["settings"]["hud_map_off"] is True and _mapped(run) is False
    # a re-rank keeps it (its settings are those its analysis ran with)
    reanalyze.reanalyze(run.proj)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["settings"]["hud_map_off"] is True


def test_a_re_analysis_without_the_entry_follows_the_config(home, run) -> None:
    run.plan = plan(reactions=("audio",), keyframes=("ocr",))
    run.go("gaming")  # no entry (as an older project)
    reanalyze.reanalyze(run.proj)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert "hud_map_off" not in hl["settings"]  # config on (the default): stays on
    set_config(home, hud_map=False)
    reanalyze.reanalyze(run.proj)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert hl["settings"]["hud_map_off"] is True  # config off: the re-analysis ran without


def test_prefetch_and_layers_get_the_same_ocr_params(run, monkeypatch) -> None:
    from cutpoint.events import ocr_prefetch  # noqa: PLC0415

    made: list = []

    def prefetch(project, sources, params, batch_size=0):
        made.append(params)
        return FakePrefetch(project)

    monkeypatch.setattr(analyze, "EVENTS_MODULES", ())
    monkeypatch.setattr(event_paths, "missing_files", lambda *a: [])
    monkeypatch.setattr(ocr_prefetch, "enabled", lambda: True)
    monkeypatch.setattr(ocr_prefetch, "OcrPrefetch", prefetch)
    run.plan = plan(reactions=("audio",), keyframes=("ocr",))
    run.go("gaming", ocr_det_skip=True)
    ((_project, _layers, kw),) = run.events_calls
    (pre,) = made
    assert pre.det_skip is True and kw["ocr"].det_skip is True
    assert pre == kw["ocr"]  # else the prefetch's read is thrown away


# ----------------------------------------------------------------- the vision band (#909)
class _Clock:
    """A fake clock: it moves only when the fake model is asked (a call takes ``call_s``)."""

    now = 0.0


def _twelve(src, style, tr, use_scenes, max_cand, timings, **kw):
    """Twelve 9 s moments 40 s apart, scored 90, 89, ... 79: the funny style (60 s target)
    takes the first six, so the cut is after the sixth (index 5) and k = 2."""
    info = MediaInfo(
        src, 600.0, 600.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None
    )
    cands = [
        analyze.Candidate(
            src, 40.0 * (i + 1), 40.0 * (i + 1) + 9.0, 40.0 * (i + 1) + 4.0, 1.0,
            {"loudness": 1.0}, score=90.0 - i,
        )
        for i in range(12)
    ]  # fmt: skip
    return analyze.SourceResult(src, info, 0.0, 600.0, cands, [], None)


def _start(rank: int) -> float:
    """Start second of the moment ranked ``rank`` (0 is the best) in :func:`_twelve`."""
    return 40.0 * (rank + 1)


@pytest.fixture
def band_run(run, monkeypatch):
    """``run`` over :func:`_twelve` with a fake model that rates every moment ``rating`` (10),
    or ``ratings[start]`` when given, takes ``call_s`` (10) seconds of the fake clock per call
    (``slow[start]`` when given), fails the starts in ``fail`` (None, as at a request's
    timeout) and answers the start times in ``cached`` for free. The vision step runs on the
    fake clock. ``asked`` lists, in order, the starts the model was asked about."""
    state = SimpleNamespace(
        asked=[], cached=set(), rating=10.0, ratings={}, call_s=10.0, slow={}, fail=set()
    )
    _Clock.now = 0.0

    class Rater:
        cache_only = False
        asked = missed = 0
        model = "m"
        provider_name = "ollama"
        consent_needed = None

        def __init__(self, **_):
            self.hits = 0
            self.stats = dict.fromkeys(
                ("calls", "grab_s", "load_s", "prompt_s", "reply_s", "prompt_tokens",
                 "reply_tokens"), 0
            )  # fmt: skip

        def available(self):
            return True

        def cached(self, src, start, *a, **k):
            if start in state.cached:
                return SimpleNamespace(score=state.ratings.get(start, state.rating), label="nice")
            return None

        def rate(self, src, start, *a, **k):
            if start in state.cached:
                self.hits += 1
            else:
                state.asked.append(start)
                self.stats["calls"] += 1
                _Clock.now += state.slow.get(start, state.call_s)
                if start in state.fail:
                    return None
            return SimpleNamespace(score=state.ratings.get(start, state.rating), label="nice")

        def unload(self):
            pass

    real = vision_step._rate_vision

    def rate_vision(order, rater, style, activity, batch_size, *, clock=None):
        return real(order, rater, style, activity, batch_size, clock=lambda: _Clock.now)

    monkeypatch.setattr(analyze, "analyze_source", _twelve)
    monkeypatch.setattr(vision_step, "VisionRater", Rater)
    monkeypatch.setattr(vision_step, "_rate_vision", rate_vision)

    def load() -> dict:
        return json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))

    def go(**kw):
        run.go(vision=True, **kw)
        hl = load()
        return hl, hl["settings"]["vision"]

    state.run, state.go, state.load = run, go, load
    return state


def _rated_starts(hl) -> list[float]:
    return sorted(c["start"] for c in hl["candidates"] if c["signals"].get("vision") is not None)


def test_vision_rates_the_edit_and_the_band_below_its_cut_closest_first(band_run):
    hl, v = band_run.go()
    # the edit takes ranks 0-5 (6 x 9 s <= 60 s): cut 6, k = band_k(6) = 2, so ranks 0-7
    assert (v["cut"], v["band_k"], v["requested"], v["rated"]) == (6, 2, 8, 8)
    # the last pick, the first below, the pick before, the second below, then the other picks
    assert band_run.asked == [_start(r) for r in (5, 6, 4, 7, 3, 2, 1, 0)]
    assert _rated_starts(hl) == [_start(r) for r in range(8)]
    assert len(hl["candidates"]) == 12  # the rest stay as they were


def test_vision_top_caps_the_band_keeping_the_moments_closest_to_the_cut(band_run):
    _, v = band_run.go(vision_top=3)
    assert band_run.asked == [_start(5), _start(6), _start(4)]
    assert (v["requested"], v["rated"]) == (3, 3)
    assert (v["cut"], v["band_k"]) == (6, 2)


def _scores(hl) -> dict[float, float]:
    return {c["start"]: c["score"] for c in hl["candidates"]}


def test_a_slow_and_a_fast_model_rate_the_same_moments(band_run):
    """#1708: the moments rated depend on the ranking, not on the model's speed. 8 calls of
    110 s (880 s, no limit on the total) rate the whole band, as 8 calls of 1 s do."""
    band_run.call_s = 1.0
    fast, v_fast = band_run.go()
    band_run.asked, band_run.call_s = [], 110.0
    slow, v_slow = band_run.go()
    assert _rated_starts(fast) == _rated_starts(slow) == [_start(r) for r in range(8)]
    assert _scores(fast) == _scores(slow)
    for v in (v_fast, v_slow):
        assert (v["rated"], v["requested"], v["skipped_by_limit"], v["stopped"]) == (8, 8, 0, None)


def test_a_cache_warm_run_rates_the_same_moments_as_a_cold_one(band_run):
    """#1708: cached ratings change nothing about which moments are rated. A cold run of 8
    calls of 40 s rates the whole band; a run with three of them cached does too."""
    band_run.call_s = 40.0
    cold, _ = band_run.go()
    band_run.asked, band_run.cached = [], {_start(5), _start(6), _start(4)}
    warm, v = band_run.go()
    assert band_run.asked == [_start(r) for r in (7, 3, 2, 1, 0)]  # the rest asked again
    assert _rated_starts(cold) == _rated_starts(warm) == [_start(r) for r in range(8)]
    assert _scores(cold) == _scores(warm)
    assert (v["cached"], v["calls"], v["rated"], v["stopped"]) == (3, 5, 8, None)


def test_a_stuck_call_stops_the_rating_and_warns(band_run, caplog):
    """#1708: one call over VISION_CALL_LIMIT_S (120 s; rank 4, third in line, takes 130 s)
    keeps its rating, then the model is asked no more. A cached rating is still taken after it
    (rank 3, fifth in line). One WARNING says the run's scores can differ; settings.vision
    records it."""
    band_run.slow = {_start(4): 130.0}
    band_run.cached = {_start(3)}
    with (
        caplog.at_level(logging.WARNING, logger="cutpoint.vision_step"),
        jsonout.run("analyze") as result,
    ):
        hl, v = band_run.go()
    assert band_run.asked == [_start(5), _start(6), _start(4)]
    assert _rated_starts(hl) == sorted(_start(r) for r in (5, 6, 4, 3))
    assert (v["rated"], v["requested"], v["skipped_by_limit"]) == (4, 8, 4)
    assert v["stopped"] == "stuck_call"
    want = "vision model stuck: a call took over 120 s; 4 of 8 moments rated, the other 4 stay"
    assert [r.levelno for r in caplog.records if want in r.getMessage()] == [logging.WARNING]
    assert [w["code"] for w in result.warnings if want in w["message"]] == ["vision_unavailable"]


def test_a_call_that_fails_at_its_timeout_also_stops_the_rating(band_run):
    """#1708: a request that runs out of its 300 s HTTP timeout (rank 4, third in line, gives
    no rating) is a stuck call too: the five moments after it are not asked about."""
    band_run.slow = {_start(4): 300.0}
    band_run.fail = {_start(4)}
    hl, v = band_run.go()
    assert band_run.asked == [_start(5), _start(6), _start(4)]
    assert _rated_starts(hl) == [_start(5), _start(6)]
    assert (v["failed"], v["skipped_by_limit"], v["rated"]) == (1, 5, 2)
    assert v["stopped"] == "stuck_call"


def test_a_rerank_is_recorded_as_one(band_run):
    _, v = band_run.go(earlier_total_s=1000.0)
    assert v["rerank"] is True and v["stopped"] is None
    _, v = band_run.go()
    assert "rerank" not in v


def _twelve_long3(*args, **kw):
    """:func:`_twelve` with rank 3 39 s long: the edit (60 s) skips it for its length and takes
    ranks 0-2 and 4-6, so the cut is after rank 6 and rank 3 is not rated."""
    res = _twelve(*args, **kw)
    res.candidates[3].end = res.candidates[3].start + 39.0
    return res


def test_a_moment_the_edit_skipped_above_the_cut_is_no_neighbour(band_run, monkeypatch):
    """#909: rank 3, skipped by the edit for its length, is not rated and is marked
    ``vision_skipped``. The clamp does not count it: a top rating on the band below it (ranks
    0-2 rated 0) lifts those moments past its 87 and the low-rated ones above it fall under
    it. The unrated moment under the band (rank 9) still bounds every rated one."""
    monkeypatch.setattr(analyze, "analyze_source", _twelve_long3)
    band_run.ratings = {_start(r): 0.0 for r in (0, 1, 2)}  # so 10 is above the centre
    hl, v = band_run.go()
    assert (v["cut"], v["band_k"], v["requested"]) == (7, 2, 8)
    by_start = {c["start"]: c for c in hl["candidates"]}
    skipped = by_start[_start(3)]
    assert skipped["signals"]["vision"] is None and skipped["score"] == 87.0
    assert skipped["vision_skipped"] == [skipped["start"], skipped["end"]]
    assert [c["start"] for c in hl["candidates"] if "vision_skipped" in c] == [_start(3)]
    for rank in (4, 5, 6, 7, 8):
        c = by_start[_start(rank)]
        assert c["signals"]["vision"] == 10.0
        assert c["score"] == c["vision_rated"]["blended"] > skipped["score"]  # passed it
    for rank in (0, 1, 2):
        assert by_start[_start(rank)]["score"] < skipped["score"]  # fell under it
    below = by_start[_start(9)]  # unrated, under the band: still a neighbour
    assert below["signals"]["vision"] is None
    assert all(by_start[_start(r)]["score"] >= below["score"] for r in range(9) if r != 3)


def test_the_rescore_after_vision_keeps_the_skipped_mark_of_a_moment_the_edit_skipped(
    band_run, monkeypatch
):
    """#909: with an events.json the vision step ends in ``rescore_events``, not the plain
    clamp. Rank 3, skipped by the edit for its length, keeps its ``vision_skipped`` span through
    it (the ranking without the ratings does not take it), and the rated ranks 4-8 pass it."""
    monkeypatch.setattr(analyze, "analyze_source", _twelve_long3)
    band_run.ratings = {_start(r): 0.0 for r in (0, 1, 2)}
    kill = {
        "source": str(band_run.run.video), "start": 590.0, "end": 593.0, "kind": "ocr",
        "type": "kill", "label": "Ash > Bob", "player": True, "player_kill": True,
        "player_death": False, "teamkill": False,
    }  # fmt: skip
    write(band_run.run.proj / "events.json", json.dumps({"created": "t", "events": [kill]}))
    hl, v = band_run.go()
    assert hl["settings"]["events_rescored"] == "t"  # the rescore ran, not the plain clamp
    assert (v["cut"], v["requested"]) == (7, 8)
    by_start = {c["start"]: c for c in hl["candidates"]}
    skipped = by_start[_start(3)]
    assert skipped["signals"]["vision"] is None
    assert skipped["vision_skipped"] == [skipped["start"], skipped["end"]]
    assert [c["start"] for c in hl["candidates"] if "vision_skipped" in c] == [_start(3)]
    for rank in (4, 5, 6, 7, 8):
        c = by_start[_start(rank)]
        assert c["signals"]["vision"] == 10.0
        assert c["score"] > skipped["score"]  # passed it


def _tied(src, style, tr, use_scenes, max_cand, timings, **kw):
    """A 40 s moment (90), S at 100-112 s and T at 20-32 s tied at 60 (S first in the list),
    P (58, 5 s), U (57) and four more below (40 ... 37). The funny edit (60 s) takes the 40 s
    moment, one of S and T (both do not fit), and P: the other one is above the cut, skipped."""
    info = MediaInfo(
        src, 600.0, 600.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None
    )
    spans = [
        (200.0, 40.0, 90.0),
        (100.0, 12.0, 60.0),
        (20.0, 12.0, 60.0),
        (300.0, 5.0, 58.0),
        (400.0, 9.0, 57.0),
    ] + [(450.0 + 30.0 * i, 9.0, 40.0 - i) for i in range(4)]
    cands = [
        analyze.Candidate(src, a, a + n, a + n / 2, 1.0, {"loudness": 1.0}, score=s)
        for a, n, s in spans
    ]  # fmt: skip
    return analyze.SourceResult(src, info, 0.0, 600.0, cands, [], None)


def test_moments_that_tie_before_vision_are_taken_alike_by_analyze_and_its_rescore(
    band_run, monkeypatch
):
    """#949: S and T tie at 60 and the list has S first. Analyze and the rescore after vision
    both take the edit in :func:`cutpoint.scorer.edit_rank_key` order: T (earlier start) is
    taken, S skipped and marked, and the rescore keeps the mark, so U, rated up, passes S
    instead of being held under T's 60. A re-rank changes nothing."""
    from cutpoint import default_fit  # noqa: PLC0415

    monkeypatch.setattr(default_fit, "FIT_SHARE", 1.0)  # fixture moments are long for their target
    monkeypatch.setattr(analyze, "analyze_source", _tied)
    band_run.ratings = dict.fromkeys((200.0, 100.0, 20.0, 300.0), 0.0)  # U and the rest: 10
    kill = {
        "source": str(band_run.run.video), "start": 590.0, "end": 593.0, "kind": "ocr",
        "type": "kill", "label": "Ash > Bob", "player": True, "player_kill": True,
        "player_death": False, "teamkill": False,
    }  # fmt: skip
    write(band_run.run.proj / "events.json", json.dumps({"created": "t", "events": [kill]}))
    hl, _ = band_run.go()
    assert hl["settings"]["events_rescored"] == "t"  # the rescore ran, not the plain clamp
    by_start = {c["start"]: c for c in hl["candidates"]}
    skipped = by_start[100.0]
    assert skipped["signals"]["vision"] is None and skipped["score"] == 60.0
    assert [c["start"] for c in hl["candidates"] if "vision_skipped" in c] == [100.0]
    assert by_start[20.0]["signals"]["vision"] == 0.0  # T was in the edit, so rated
    u = by_start[400.0]
    assert u["signals"]["vision"] == 10.0
    assert u["score"] == u["vision_rated"]["blended"] > skipped["score"]  # passed S

    analyzed = json.loads(json.dumps(hl))
    ev = json.loads((band_run.run.proj / "events.json").read_text(encoding="utf-8"))
    for _ in range(2):
        scorer.rescore_events(hl, ev, band_run.run.proj)
        assert hl == analyzed


def test_a_weak_pick_above_a_skipped_moment_can_leave_the_edit(band_run, monkeypatch):
    """#909: rank 0, a pick above rank 3 (skipped by the edit for its length), rated 0 while
    the rest get 10: the skipped moment no longer holds it, so it falls below the cut and out
    of the edit, held only by the first unrated moment under the band (rank 9)."""
    monkeypatch.setattr(analyze, "analyze_source", _twelve_long3)
    band_run.ratings = {_start(0): 0.0}
    hl, _ = band_run.go()
    by_start = {c["start"]: c for c in hl["candidates"]}
    weak, skipped, floor = by_start[_start(0)], by_start[_start(3)], by_start[_start(9)]
    assert weak["score"] < skipped["score"]
    assert weak["score"] >= floor["score"]
    picks = default_fit.fit_target(hl["candidates"], 60.0)
    assert _start(0) not in [c["start"] for c in picks]


def test_an_unrated_pick_is_still_a_neighbour(band_run, monkeypatch):
    """With ``--vision-top 3`` only ranks 6, 7 and 5 are rated: the picks left unrated (ranks
    0-2 and 4) bound them as before; only rank 3, which the edit skipped, does not count."""
    monkeypatch.setattr(analyze, "analyze_source", _twelve_long3)
    hl, _ = band_run.go(vision_top=3)
    assert band_run.asked == [_start(6), _start(7), _start(5)]
    by_start = {c["start"]: c for c in hl["candidates"]}
    order = [c["start"] for c in hl["candidates"]]
    pick = by_start[_start(4)]
    assert pick["signals"]["vision"] is None and "vision_skipped" not in pick
    for rank in (5, 6, 7):
        c = by_start[_start(rank)]
        assert c["vision_rated"]["blended"] > pick["score"]  # the blend alone would pass it
        assert c["score"] <= pick["score"]  # the clamp holds it under
        assert order.index(_start(rank)) > order.index(_start(4))
    assert "vision_skipped" in by_start[_start(3)]


def test_a_weak_pick_falls_below_the_cut(band_run):
    """#909: the whole edit is rated, so a pick the model rates low can drop out of it. Rank 5,
    the last pick but one, rated 0 while the rest get 10, falls under ranks 6 and 7 below the
    cut, held only by the first unrated moment under the band (rank 8)."""
    band_run.ratings = {_start(5): 0.0}
    hl, v = band_run.go()
    assert v["requested"] == 8
    order = [c["start"] for c in hl["candidates"]]
    by_start = {c["start"]: c for c in hl["candidates"]}
    weak, floor = by_start[_start(5)], by_start[_start(8)]
    assert floor["signals"]["vision"] is None
    assert order.index(_start(5)) > order.index(_start(7))  # past the two below the cut
    assert weak["score"] >= floor["score"]  # the unrated moment under the band bounds it
    picks = default_fit.fit_target(hl["candidates"], 60.0)
    assert _start(5) not in [c["start"] for c in picks]  # out of the edit
    assert _start(6) in [c["start"] for c in picks]


@pytest.mark.parametrize(
    ("style", "cat"),
    [
        ("action", category.ACTION),
        ("sport", category.ACTION),
        ("action-cam", category.ACTION_CAM),
        ("gaming", category.GAMEPLAY),
        ("commentary", category.TALK),
    ],
)
def test_an_explicit_style_runs_the_layers_of_its_category(env, style, cat):
    assert analyze.layer_category(get_style(style)) == cat


def test_action_footage_plans_the_layers_of_action_footage(env):
    p = analyze.plan_layers(get_style("commentary"), [Path("a.mp4")], (), category.ACTION)
    assert p.layers == {
        "reactions": ("audio", "voice"),
        "keyframes": ("visual",),
        "crashes": ("crash",),
    }
    assert not p.game


def test_features_by_source_names_each_sources_divisor_set(tmp_path, monkeypatch):
    """#960: full-telemetry, IMU-only and no-telemetry sources of one project record three
    different sets in ``settings.features_by_source``; ``features_available`` stays the
    install's. Built from the install's set, so it holds in every edition."""
    a, b, c = (tmp_path / f"{x}.mp4" for x in "abc")
    seen: list[frozenset | None] = []
    real = analyze.describe_candidates

    def spy(cands, style, ps, offset, avail=None):
        seen.append(avail)
        return real(cands, style, ps, offset, avail)

    monkeypatch.setattr(analyze, "describe_candidates", spy)
    picked: list[analyze.SourceResult] = []
    real_pick = analyze.pick_candidates

    def wrap(res, *args, **kwargs):
        out = real_pick(res, *args, **kwargs)
        picked.append(res)
        return out

    monkeypatch.setattr(analyze, "pick_candidates", wrap)
    _mixed_part(tmp_path, monkeypatch, a, telemetry=True)
    _mixed_part(tmp_path, monkeypatch, b, telemetry=True)
    _imu_only_part(tmp_path, monkeypatch)
    install = features.available()
    full_set, none_set, imu_set = seen
    assert full_set == install
    assert imu_set == install - {"speed"} and "speed" in install
    assert none_set == install - frozenset(actioncam.TELEMETRY_FEATURES)
    got = analyze._features_by_source(picked)
    assert got == {
        str(a): sorted(install),
        str(b): sorted(none_set),
        str(c): sorted(imu_set),
    }
    assert len({tuple(v) for v in got.values()}) == 3


def test_a_source_not_picked_from_records_the_install_features(tmp_path):
    res = analyze.SourceResult(tmp_path / "a.mp4", None, 0.0, 60.0, [], [], None)
    assert analyze._features_by_source([res]) == {str(res.source): sorted(features.available())}


def test_highlights_records_the_built_in_base_of_the_style(run):
    """The base is written next to the style name: a built-in style is its own base, a user
    style (over sport) records sport, with no style library needed to read it back."""
    analyze.analyze([run.video], get_style("gaming"), run.proj, vision=False, layers=True)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert (hl["style"], hl["style_base"]) == ("gaming", "gaming")
    write(paths.styles_dir() / "trailride.json", json.dumps(user_style("trailride", "sport")))
    analyze.analyze([run.video], get_style("trailride"), run.proj, vision=False, layers=True)
    hl = json.loads((run.proj / "highlights.json").read_text(encoding="utf-8"))
    assert (hl["style"], hl["style_base"]) == ("trailride", "sport")


def test_a_deleted_user_style_degrades_to_its_recorded_base(run, capsys, monkeypatch):
    """The file wins: after `style delete`, `events` (crash rebuild and rescore) and the
    re-analysis run with the recorded built-in base (gaming), no error."""
    from cutpoint import stylefiles  # noqa: PLC0415

    write(paths.styles_dir() / "mine.json", json.dumps(user_style("mine", "gaming")))
    run.go("mine")
    assert (_hl(run)["style"], _hl(run)["style_base"]) == ("mine", "gaming")
    stylefiles.delete("mine")

    def run_events(project, **kw):
        lines = common.load_transcript_lines(project)
        return report.write_outputs(project, [str(run.video)], [], [], lines, {}, {}, {})

    monkeypatch.setattr("cutpoint.events.pipeline.run_events", run_events)
    capsys.readouterr()
    argv = ["events", str(run.proj), "--no-vlm", "--layers", "audio", "voice", "crash", "--json"]
    code = cli.main(argv)
    doc = envelope(capsys.readouterr().out)
    assert code == 0 and doc["error"] is None
    hl = _hl(run)
    assert (hl["style"], hl["style_base"]) == ("mine", "gaming")  # the file is not rewritten
    assert all("score_pre_events" in c for c in hl["candidates"])  # the rescore ran
    reanalyze.reanalyze(run.proj)
    hl = _hl(run)
    gaming = get_style("gaming")
    assert (hl["style"], hl["style_base"], hl["style_kind"]) == ("gaming", "gaming", gaming.kind)
    assert hl["candidates"]


def test_a_deleted_user_style_without_a_recorded_base_is_a_clear_error(
    run, capsys, monkeypatch, caplog
):
    """An older file (no style_base) of a deleted style: one ERROR line, no traceback."""
    from cutpoint import stylefiles  # noqa: PLC0415

    write(paths.styles_dir() / "mine.json", json.dumps(user_style("mine", "gaming")))
    run.go("mine")
    hl = _hl(run)
    del hl["style_base"]
    cache.save_json(run.proj / "highlights.json", hl)
    stylefiles.delete("mine")
    with pytest.raises(ValueError, match=r"'mine' .* not in the style library \(deleted\?\)"):
        reanalyze.reanalyze(run.proj)

    def run_events(project, **kw):
        lines = common.load_transcript_lines(project)
        return report.write_outputs(project, [str(run.video)], [], [], lines, {}, {}, {})

    monkeypatch.setattr("cutpoint.events.pipeline.run_events", run_events)
    capsys.readouterr()
    caplog.clear()
    code = cli.main(["events", str(run.proj), "--no-vlm", "--layers", "audio", "--json"])
    doc = envelope(capsys.readouterr().out)
    assert code == 1 and doc["error"]["code"] == "error"
    assert "'mine' of this analysis is not in the style library" in doc["error"]["message"]
    [error] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert error.getMessage() == doc["error"]["message"] and error.exc_info is None


def _fell_back(run, requested: str) -> None:
    """Make highlights.json an action-cam run that fell back to action (#939)."""
    hl = _hl(run)
    hl["settings"]["style_requested"] = requested
    hl["settings"]["style_fallback"] = {"from": requested, "to": "action"}
    cache.save_json(run.proj / "highlights.json", hl)


def test_reanalyze_of_a_fallback_from_a_deleted_style_keeps_the_recorded_style(run):
    """An action-cam fallback whose requested style (a user style) was deleted re-runs the
    recorded style (action), and no fallback any more."""
    run.go("action")
    _fell_back(run, "mycam")
    reanalyze.reanalyze(run.proj)
    hl = _hl(run)
    assert (hl["style"], hl["style_base"]) == ("action", "action")
    assert "style_fallback" not in hl["settings"]


def test_reanalyze_of_a_fallback_from_a_broken_style_file_raises_its_error(run):
    """A requested style whose file is there but unusable is no deleted style: its error."""
    run.go("action")
    _fell_back(run, "mycam")
    write(paths.styles_dir() / "mycam.json", "{not json")
    with pytest.raises(ValueError, match="Cannot read learned style"):
        reanalyze.reanalyze(run.proj)
    assert _hl(run)["settings"]["style_requested"] == "mycam"  # the project is left as it was


# ----------------------------------------------------------------- --context (#1068)
def test_the_context_is_recorded_one_line_and_only_when_given(run):
    run.go()
    assert "context" not in _hl(run)["settings"]
    run.go(context="  \n ")
    assert "context" not in _hl(run)["settings"]
    run.go(context="  downhill mtb,\n chest   mount ")
    assert _hl(run)["settings"]["context"] == "downhill mtb, chest mount"


def test_the_context_reaches_the_footage_question_and_the_event_layers(probed, monkeypatch):
    seen: list[dict] = []
    real = category.detect
    monkeypatch.setattr(category, "detect", lambda *a, **kw: seen.append(kw) or real(*a, **kw))
    probed.plan = plan(reactions=("audio",), crashes=("crash",))
    probed.go(analyze.AutoRequest("hype"), context=" chest   mount ")
    assert [kw["context"] for kw in seen] == ["chest mount"]
    ((_project, _layers, kw),) = probed.events_calls
    assert kw["context"] == "chest mount"
    seen.clear()
    probed.events_calls.clear()
    probed.go(analyze.AutoRequest("hype"))
    assert [kw["context"] for kw in seen] == [None]
    assert probed.events_calls[0][2]["context"] is None


def test_the_context_reaches_the_dialogue_reader(run, monkeypatch):
    got: list[Any] = []

    def reader(backend, spoken, steps, timings, ran, context=None):
        got.append(context)
        return lambda audio: []

    # the run frees the backend the dialogue and ads steps share
    monkeypatch.setattr(
        analyze, "_dialogue_backend", lambda *a: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(analyze, "_dialogue_reader", reader)
    run.plan = plan(reactions=("audio",))
    # the ads step reads with the same backend: left out here (tests/test_ads_step.py)
    run.go("gaming", context="raid night", skip=("ads",))
    run.go("gaming", skip=("ads",))
    assert got == ["raid night", None]


def test_the_dialogue_reader_hands_the_context_to_read_all(monkeypatch):
    from cutpoint.events import dialogue  # noqa: PLC0415

    got: dict[str, Any] = {}

    def read_all(transcripts, audio, backend, on_progress=None, *, context=None, close=True):
        got["context"] = context
        return []

    monkeypatch.setattr(dialogue, "read_all", read_all)
    steps = SimpleNamespace(update=lambda *a: None)
    read = analyze._dialogue_reader(object(), {}, steps, {}, [], "raid night")
    assert read([]) == [] and got["context"] == "raid night"


def test_a_reanalysis_keeps_the_recorded_context(run):
    run.go(context="chest mount")
    run.old = None
    reanalyze.reanalyze(run.proj)
    assert _hl(run)["settings"]["context"] == "chest mount"


def test_the_rating_prompts_get_the_recorded_context(run, monkeypatch):
    """rank_parts sets the rater's context from settings, so ratings are keyed by it."""
    raters: list[Any] = []
    base = vision_step.VisionRater

    class Rater(base):
        def __init__(self, **kw):
            super().__init__(**kw)
            raters.append(self)

    monkeypatch.setattr(vision_step, "VisionRater", Rater)
    run.go(vision=True, context="chest mount")
    run.go(vision=True)
    assert [r.context for r in raters] == ["chest mount", None]


def test_an_analysis_records_the_words_it_rated_with(run):
    """Review F2/F4: settings.vision_context, the words of the rating prompts (a re-rank
    looks the cached ratings up with them); null when rated without words."""
    run.go(vision=True, context="chest mount")
    assert _hl(run)["settings"]["vision_context"] == "chest mount"
    run.go(vision=True)
    assert "vision_context" in _hl(run)["settings"]
    assert _hl(run)["settings"]["vision_context"] is None
    run.go(context="chest mount")  # no vision step: nothing was rated with them
    assert "vision_context" not in _hl(run)["settings"]


def test_a_reanalysis_keeps_the_projects_activity_json_over_the_recorded_context(run):
    """Review F1: a re-analysis hands the recorded settings.context to the event layers as
    not given, so the crash step keeps the project's activity.json (``crashes --activity``)
    instead of choosing a profile from the words; the analysis still records them."""
    run.plan = plan(reactions=("audio",), crashes=("crash",))
    run.go(context="chest mount")
    assert run.events_calls[0][2]["context"] == "chest mount"
    assert (run.proj / "activity.json").is_file()
    run.events_calls.clear()
    run.old = (run.proj / "highlights.json").read_bytes()
    reanalyze.reanalyze(run.proj, get_style("funny"))  # a style given: the event layers run
    ((_project, _layers, kw),) = run.events_calls
    assert kw["context"] is None
    assert _hl(run)["settings"]["context"] == "chest mount"
