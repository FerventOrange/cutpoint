"""Crashes are moments (#486, decision B): crashes.json crashes become candidates in every
style, forced ones at or above ``must_include_crash`` and weaker ones ranked like any moment."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import StubTranscriber, media_info, write
from cutpoint import (
    analyze,
    cache,
    config,
    crash,
    crash_moments,
    mix,
    reanalyze,
    scenes,
    scorer,
    ui,
)
from cutpoint.events import scoring
from cutpoint.events.menu_spans import drop_menu_time
from cutpoint.sources import source_words
from cutpoint.styles import ACTION_CAM, STYLES, get_style, load_learned
from cutpoint.telemetry import DT

N = 2400  # 240 s
SRC = Path("a.mp4")
TRANSCRIPT_NOW = crash.transcript_now  # the real one, which _untranscribed replaces


def result(sig: dict[str, np.ndarray] | None = None) -> analyze.SourceResult:
    sig = sig or {k: np.zeros(N) for k in ("loudness", "speech", "laughter", "scene")}
    ps = analyze.PartSignals(N, sig, [], [], [], [], [])
    return analyze.SourceResult(SRC, None, 0.0, N * DT, [], [], None, ps)


def record(cid: str, t: float, conf: float, source: Path = SRC) -> dict[str, Any]:
    return {
        "source": str(source), "id": cid, "t0": t, "t1": t + 1.5, "confidence": conf,
        "scores": {"telemetry": 0.8}, "transcript_stamp": crash.words_stamp(None),
        "clip": {"start": t - 5, "end": t + 8, "reaction": {"start": t + 8, "end": t + 13}},
    }  # fmt: skip


@pytest.fixture(autouse=True)
def _untranscribed(monkeypatch):
    """Every source here is untranscribed, as when its crashes were found."""
    monkeypatch.setattr(crash, "transcript_now", lambda src, language: crash.words_stamp(None))


def cand(start: float, end: float, score: float = 50.0) -> analyze.Candidate:
    return analyze.Candidate(SRC, start, end, (start + end) / 2, 0.5, {}, score=score)


def test_a_learned_preset_still_overrides_must_include_crash(tmp_path):
    path = tmp_path / "mine.json"
    doc = {"schema": 1, "name": "mine", "base": "action", "source": "hand"}
    path.write_text(json.dumps({**doc, "must_include_crash": 0.8}), "utf-8")
    assert load_learned(path).must_include_crash == 0.8


@pytest.mark.parametrize("style", ["action", "sport", "gaming"])
def test_a_confident_crash_and_its_reaction_replace_the_moments_they_overlap(style):
    r = result()
    r.candidates = [cand(96.0, 104.0), cand(200.0, 208.0)]
    crashes = {"crashes": [record("c1", 100.0, 0.9)]}
    crash_moments.add_crash_candidates([r], get_style(style), crashes)
    forced = [c for c in r.candidates if c.must_include]
    assert [c.label_hint for c in forced] == ["crash", "crash reaction"]
    assert all(c.kind == "crash" and c.event["id"] == "c1" for c in forced)
    assert all(c.score == 90.0 for c in forced)  # its confidence
    assert [(c.start, c.end) for c in r.candidates if not c.must_include] == [(200.0, 208.0)]


def test_a_weak_crash_without_a_moment_is_a_candidate_scored_from_the_grids():
    sig = {k: np.zeros(N) for k in ("loudness", "speech", "laughter", "scene")}
    sig["loudness"][int(150 / DT) : int(152 / DT)] = 0.8
    r = result(sig)
    crashes = {"crashes": [record("c1", 50.0, 0.9), record("c2", 150.0, 0.55)]}
    crash_moments.add_crash_candidates([r], get_style("action"), crashes)
    [weak] = [c for c in r.candidates if c.event and c.event["id"] == "c2"]
    assert not weak.must_include and weak.kind == "crash" and weak.label_hint == "crash"
    assert (weak.start, weak.end) == (145.0, 158.0)  # its planned clip, no reaction
    assert 0 < weak.score < 90  # the style's score of its span, not the confidence
    assert weak.signals["loudness"] == pytest.approx(0.8)


def test_a_weak_crash_marks_the_moment_it_overlaps_most():
    r = result()
    host, other = cand(140.0, 150.0, 40.0), cand(155.0, 170.0, 30.0)
    r.candidates = [host, other]
    crash_moments.add_crash_candidates(
        [r], get_style("sport"), {"crashes": [record("c2", 147.0, 0.5)]}
    )
    assert len(r.candidates) == 2  # no new candidate
    assert host.event["id"] == "c2" and other.event is None
    assert (host.start, host.end, host.score, host.must_include) == (140.0, 150.0, 40.0, False)
    rec = analyze.candidate_record(host, 0, get_style("sport"))
    assert (rec["crash_confidence"], rec["crash_forced"]) == (0.5, False)
    assert "must_include" not in rec


def test_crashes_below_the_project_floor_and_of_other_sources_are_left_out():
    r = result()
    crashes = {
        "crashes": [
            record("c1", 50.0, 0.9),
            record("c2", 150.0, 0.5),  # below 0.6 x 0.9
            record("c3", 200.0, 0.95, Path("b.mp4")),
        ]
    }
    crash_moments.add_crash_candidates([r], get_style("action"), crashes)
    assert {c.event["id"] for c in r.candidates} == {"c1"}


def test_must_include_crash_0_forces_none_but_keeps_the_crash_moment():
    r = result()
    style = replace(get_style("action"), must_include_crash=0.0)
    crash_moments.add_crash_candidates([r], style, {"crashes": [record("c1", 50.0, 0.9)]})
    assert [(c.label_hint, c.must_include) for c in r.candidates] == [("crash", False)]


def test_a_forced_crash_record_has_the_additive_keys():
    r = result()
    crash_moments.add_crash_candidates(
        [r], get_style("action"), {"crashes": [record("c1", 50.0, 0.9)]}
    )
    rec = analyze.candidate_record(r.candidates[0], 0, get_style("action"))
    assert rec["must_include"] is True and rec["kind"] == "crash"
    assert rec["crash"]["id"] == "c1" and rec["label_source"] == "crash"
    assert (rec["crash_confidence"], rec["crash_forced"]) == (0.9, True)


def test_no_crashes_json_adds_nothing():
    r = result()
    r.candidates = [cand(10.0, 20.0)]
    for doc in (None, {}, {"crashes": [{"source": "a.mp4"}]}):
        crash_moments.add_crash_candidates([r], get_style("action"), doc)
    assert len(r.candidates) == 1 and r.candidates[0].event is None


def test_action_cam_forced_crashes_keep_their_ski_record_plus_the_new_keys():
    style = get_style(ACTION_CAM)
    c = analyze.Candidate(SRC, 95.0, 108.0, 100.0, 0.72, {}, kind="wipeout", must_include=True)
    c.event = {"type": "crash", "id": "c1", "t": 100.0, "end": 101.5, "confidence": 0.72}
    rec = analyze.candidate_record(c, 0, style)
    assert rec["must_include"] is True and rec["crash"] is c.event and rec["kind"] == "wipeout"
    assert (rec["crash_confidence"], rec["crash_forced"]) == (0.72, True)


def test_the_shared_crash_floor():
    assert crash.crash_floor([]) == 0.2
    assert crash.crash_floor([0.1, 0.3]) == 0.2
    assert crash.crash_floor([0.5, 0.9]) == pytest.approx(0.54)


def test_mix_uses_the_shared_floor(monkeypatch):
    seen = []
    real = crash.crash_floor
    monkeypatch.setattr(mix, "crash_floor", lambda xs: seen.append(list(xs)) or real([]))
    mix.crash_candidates([record("c1", 50.0, 0.9)])
    assert seen == [[0.9]]


def test_the_rail_leaves_out_crashes_below_the_shared_floor(tmp_path):
    crashes = [record("c1", 50.0, 0.9), record("c2", 150.0, 0.5), record("c3", 200.0, 0.6)]
    cache.save_json(tmp_path / "crashes.json", {"crashes": crashes})
    out = ui._crash_events(tmp_path, [])
    assert [e["start"] for e in out] == [50.0, 200.0]  # 0.5 < max(0.2, 0.6 x 0.9)


def test_a_crash_of_a_replaced_source_is_not_used(tmp_path):
    video = tmp_path / "a.mp4"
    video.write_bytes(b"old take")
    stored = {**record("c1", 50.0, 0.9, video), "fingerprint": config.source_fingerprint(video)}
    r = result()
    r.source = video
    crash_moments.add_crash_candidates([r], get_style("action"), {"crashes": [stored]})
    assert {c.event["id"] for c in r.candidates} == {"c1"}
    video.write_bytes(b"another take, other bytes")
    r = result()
    r.source = video
    crash_moments.add_crash_candidates([r], get_style("action"), {"crashes": [stored]})
    assert r.candidates == []


def _say(video: Path, text: str) -> Path:
    """Cache a transcript of ``video`` (one word, ``text``); returns its file."""
    word = {"start": 51.0, "end": 51.5, "word": text}
    seg = {"start": 51.0, "end": 51.5, "text": text, "words": [word]}
    path = cache.source_dir(video) / "transcript-small.json"
    cache.save_json(path, [seg])
    return path


OLD, NEW = 1_700_000_000, 1_700_000_100  # file times (s) of the older and the newer file


@pytest.mark.parametrize(
    ("stamped", "retranscribed", "transcript_newer", "used"),
    [
        (True, False, False, True),
        (True, True, False, False),
        (False, False, False, True),
        (False, False, True, False),
        (False, False, None, True),  # no cached transcript: nothing shows a change
    ],
    ids=[
        "stamped-same",
        "stamped-changed",
        "unstamped-older-transcript",
        "unstamped-newer",
        "unstamped-untranscribed",
    ],
)
def test_a_crash_found_from_an_old_transcript_is_not_used(
    tmp_path, monkeypatch, stamped, retranscribed, transcript_newer, used
):
    """Results made from an old transcript were reused after the transcript was made again:
    a crash of crashes.json made a moment though its source's transcript had changed. A crash
    without a stamp (an older crashes.json) is used while no cached transcript is newer."""
    monkeypatch.setattr(crash, "transcript_now", TRANSCRIPT_NOW)
    video = write(tmp_path / "a.mp4")
    transcript = _say(video, "hello")
    stored = record("c1", 50.0, 0.9, video)
    if stamped:
        stored["transcript_stamp"] = crash.words_stamp(source_words(video))
    else:
        del stored["transcript_stamp"]
    if retranscribed:
        transcript = _say(video, "goodbye")
    crashes = tmp_path / "crashes.json"
    cache.save_json(crashes, {"crashes": [stored]})
    if transcript_newer is None:
        transcript.unlink()
    else:
        newer, older = (transcript, crashes) if transcript_newer else (crashes, transcript)
        os.utime(newer, (NEW, NEW))
        os.utime(older, (OLD, OLD))
    r = result()
    r.source = video
    crash_moments.add_crash_candidates([r], get_style("action"), crash.load_crashes(tmp_path))
    assert {c.event["id"] for c in r.candidates} == ({"c1"} if used else set())


def test_the_rail_leaves_out_a_crash_of_a_replaced_source(tmp_path):
    """Issue #1496: the UI rail showed the crashes of a source file replaced at the same path."""
    video = tmp_path / "a.mp4"
    video.write_bytes(b"old take")
    stored = {**record("c1", 50.0, 0.9, video), "fingerprint": config.source_fingerprint(video)}
    cache.save_json(tmp_path / "crashes.json", {"crashes": [stored]})
    assert [e["start"] for e in ui._crash_events(tmp_path, [])] == [50.0]
    video.write_bytes(b"another take, other bytes")
    assert ui._crash_events(tmp_path, []) == []


def test_a_crash_without_a_usable_reaction_is_skipped():
    bad = record("c1", 50.0, 0.9)
    bad["clip"]["reaction"] = {"text": "no times"}
    no_reaction = record("c2", 150.0, 0.9)
    del no_reaction["clip"]["reaction"]
    assert [c["id"] for c in crash_moments._crash_entries({"crashes": [bad, no_reaction]})] == [
        "c2"
    ]


def _analyze_with_crash(tmp_path, monkeypatch, **kw: Any) -> tuple[Path, dict[str, Any]]:
    write(tmp_path / "a.mp4")
    monkeypatch.setattr(
        analyze,
        "probe",
        lambda path: media_info(
            path, 60.0, width=640, height=360, audio_streams=0,
            acodec=None, sample_rate=None, channels=None,
        ),
    )  # fmt: skip
    monkeypatch.setattr(analyze, "Transcriber", StubTranscriber)
    proj = tmp_path / "proj"
    src = tmp_path / "a.mp4"
    proj.mkdir()
    cache.save_json(proj / "crashes.json", {"crashes": [record("c1", 20.0, 0.9, src)]})
    analyze.analyze(src, get_style("action"), proj, vision=False, use_scenes=False, **kw)
    return proj, json.loads((proj / "highlights.json").read_text(encoding="utf-8"))


def test_analyze_puts_a_forced_crash_first_and_records_the_threshold(home, tmp_path, monkeypatch):
    _, hl = _analyze_with_crash(tmp_path, monkeypatch)
    first = hl["candidates"][0]
    assert first["id"] == "h001" and first["must_include"] is True
    assert (first["crash_forced"], first["crash_confidence"], first["kind"]) == (True, 0.9, "crash")
    assert first["crash"]["id"] == "c1"
    assert hl["settings"]["must_include_crash"] == 0.6
    assert "crash_moments" not in hl["settings"]


def test_a_360_analysis_makes_no_crash_moments_and_reanalyze_keeps_that(
    home, tmp_path, monkeypatch
):
    proj, hl = _analyze_with_crash(tmp_path, monkeypatch, crash_moments=False)
    assert not any("crash" in c for c in hl["candidates"])
    assert hl["settings"]["crash_moments"] is False
    reanalyze.reanalyze(proj)
    again = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
    assert not any("crash" in c for c in again["candidates"])
    # a 360 project analysed before crash_moments was recorded: pano.json says it is one
    del again["settings"]["crash_moments"]
    cache.save_json(proj / "highlights.json", again)
    cache.save_json(proj / "pano.json", {"clips": []})
    reanalyze.reanalyze(proj)
    older = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
    assert not any("crash" in c for c in older["candidates"])
    assert older["settings"]["crash_moments"] is False


def test_a_dialogue_stretch_does_not_widen_a_forced_crash_moment():
    forced = {"source": "a.mp4", "start": 10.0, "end": 20.0, "score": 90.0, "must_include": True}
    other = {"source": "a.mp4", "start": 22.0, "end": 26.0, "score": 40.0}
    cands = [forced, other]
    stretch = {"kind": "text", "type": scoring.DIALOGUE_TYPE, "start": 15.0, "end": 30.0}
    scoring.widen_for_dialogue(cands, {"a.mp4": [stretch]})
    assert cands[0] is forced and (forced["start"], forced["end"]) == (10.0, 20.0)
    assert "widened_from" not in forced


def test_a_dialogue_stretch_does_not_widen_a_moment_across_a_forced_crash():
    forced = {"source": "a.mp4", "start": 10.0, "end": 20.0, "score": 90.0, "must_include": True}
    other = {"source": "a.mp4", "start": 22.0, "end": 26.0, "score": 40.0}
    clear = {"source": "a.mp4", "start": 100.0, "end": 104.0, "score": 40.0}
    cands = [forced, other, clear]
    stretches = [
        {"kind": "text", "type": scoring.DIALOGUE_TYPE, "start": 15.0, "end": 30.0},
        {"kind": "text", "type": scoring.DIALOGUE_TYPE, "start": 98.0, "end": 110.0},
    ]
    handled: set[tuple[str, float, float]] = set()
    scoring.widen_for_dialogue(cands, {"a.mp4": stretches}, handled=handled)
    assert (other["start"], other["end"]) == (22.0, 26.0) and "widened_from" not in other
    assert handled == {("a.mp4", 98.0, 110.0)}  # the crash's stretch is left to nominate
    assert (clear["start"], clear["end"]) == (98.0, 110.0)


def test_rescore_events_keeps_a_forced_crash_first(tmp_path):
    def c(cid: str, score: float, forced: bool = False) -> dict[str, Any]:
        return {
            "id": cid, "source": "a.mp4", "start": 0.0, "end": 5.0, "score": score,
            "signals": {}, "must_include": forced,
        }  # fmt: skip

    hl = {"style": "action", "settings": {}, "candidates": [c("h001", 80), c("h002", 20, True)]}
    scorer.rescore_events(hl, {"events": [], "windows": []}, tmp_path)
    assert [x["id"] for x in hl["candidates"]] == ["h002", "h001"]


def test_menu_time_does_not_drop_a_forced_crash_moment():
    forced = {"source": "/v/a.mp4", "start": 10.0, "end": 20.0, "score": 90.0, "must_include": True}
    plain = {**forced, "start": 30.0, "end": 40.0, "must_include": False}
    hl = {"style": "gaming", "settings": {}, "candidates": [forced, plain]}
    ev = {"sources": ["/v/a.mp4"], "stats": {"ocr": {"a.mp4": {"menu_spans": [[0, 50]]}}}}
    drop_menu_time(hl, ev)
    assert hl["candidates"] == [forced]


def test_the_ui_offers_crashes_become_moments_for_every_style(tmp_path):
    names = ("gaming", "action", "commentary", ACTION_CAM)
    assert [ui._style_crash(s) for s in names] == [0.6] * 4
    assert ui._style_crash("auto") == 0.6  # auto picks a built-in style
    assert ui._style_crash("nope") is None
    hl = {"style": "gaming", "settings": {"must_include_crash": 0.4}}
    assert ui.analyze_options(tmp_path, {"style": "gaming"}, hl)["must_include_crash"] == 0.4
    hl["settings"]["must_include_crash"] = 0.6  # the style's own: no flag
    assert ui.analyze_options(tmp_path, {"style": "gaming"}, hl)["must_include_crash"] is None


def test_the_analyze_field_is_renamed_and_the_crashes_kind_has_a_chip():
    html = (ui.WEB_DIR / "index.html").read_text(encoding="utf-8")
    assert ">Crashes become moments at</label>" in html and "Must-include crash" not in html
    assert 'data-kind="crash" aria-pressed="false">Crashes</button>' in html


# ---- a `cutpoint events` re-run rebuilds the crash moments (#847)
def _moments(proj: Path) -> list[dict[str, Any]]:
    hl = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
    keys = (
        "id",
        "start",
        "end",
        "kind",
        "must_include",
        "crash",
        "crash_confidence",
        "crash_forced",
    )
    return [{k: c.get(k) for k in keys} for c in hl["candidates"]]


def _analyzed(tmp_path, monkeypatch) -> tuple[Path, dict[str, Any]]:
    """:func:`_analyze_with_crash`, with a cache for the grids the events re-run builds from
    (this footage has no audio, so analyze cached none)."""
    proj, hl = _analyze_with_crash(tmp_path, monkeypatch)
    cache.save_json(cache.source_dir(tmp_path / "a.mp4") / scenes.SCENES_FILE, [])
    return proj, hl


def _set_crashes(proj: Path, *crashes: dict[str, Any]) -> None:
    cache.save_json(proj / "crashes.json", {"crashes": list(crashes)})


def _without_ids(moments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in m.items() if k != "id"} for m in moments]


def test_an_events_rerun_rebuilds_the_crash_moments_as_reanalyze_does(home, tmp_path, monkeypatch):
    proj, _ = _analyzed(tmp_path, monkeypatch)
    src = tmp_path / "a.mp4"
    # c1 goes, a forced c2 and a weak c3 come
    _set_crashes(proj, record("c2", 40.0, 0.7, src), record("c3", 58.0, 0.5, src))
    assert crash_moments.rebuild_crash_moments(proj) is True
    rebuilt = _moments(proj)
    found = {m["crash"]["id"] for m in rebuilt if m["crash"]}
    assert found == {"c2", "c3"}
    forced = [m for m in rebuilt if m["must_include"]]
    assert forced and all(m["crash_forced"] and m["crash_confidence"] == 0.7 for m in forced)
    reanalyze.reanalyze(proj)
    assert _without_ids(_moments(proj)) == _without_ids(rebuilt)


def test_an_events_rerun_rebuilds_a_file_without_style_with_the_fallback_style(
    home, tmp_path, monkeypatch
):
    """No `style`: the recorded base decides, the rebuild is not skipped (#1015)."""
    proj, hl = _analyzed(tmp_path, monkeypatch)
    hl["style_base"] = hl.pop("style")
    cache.save_json(proj / "highlights.json", hl)
    _set_crashes(proj, record("c2", 40.0, 0.7, tmp_path / "a.mp4"))
    assert crash_moments.rebuild_crash_moments(proj) is True
    assert {m["crash"]["id"] for m in _moments(proj) if m["crash"]} == {"c2"}


def test_a_bare_file_without_style_or_duration_is_left_alone(tmp_path):
    """A hand-made file (no style, no source length): no grids, so nothing to rebuild."""
    cache.save_json(tmp_path / "highlights.json", {"sources": [{"path": str(tmp_path / "a.mp4")}]})
    _set_crashes(tmp_path, record("c1", 20.0, 0.9))
    assert crash_moments.rebuild_crash_moments(tmp_path) is False


def test_an_events_rerun_changes_nothing_the_second_time(home, tmp_path, monkeypatch):
    proj, _ = _analyzed(tmp_path, monkeypatch)
    src = tmp_path / "a.mp4"
    assert crash_moments.rebuild_crash_moments(proj) is False  # crashes.json as analyze read it
    _set_crashes(proj, record("c1", 20.0, 0.9, src), record("c2", 40.0, 0.95, src))
    assert crash_moments.rebuild_crash_moments(proj) is True
    once = _moments(proj)
    assert crash_moments.rebuild_crash_moments(proj) is False
    assert _moments(proj) == once
    ids = [m["id"] for m in once]
    assert len(ids) == len(set(ids))


def test_a_crash_rerun_marks_ad_time_as_reanalyze_does(home, tmp_path, monkeypatch):
    """#1862: the crash moments' re-rank undoes the ad trims, marks them again and lists the
    dropped moments after the scored ones, as a re-rank from the caches does; a forced crash
    moment is only marked."""
    proj, _ = _analyzed(tmp_path, monkeypatch)
    src = str(tmp_path / "a.mp4")
    rows = [
        {"source": src, "start": a, "end": b, "kind": "text", "type": "ad", "confidence": None,
         "label": "ad", "title": "", "description": "a paid read for Brand X"}
        for a, b in ((0.0, 30.0), (45.0, 60.0))
    ]  # fmt: skip
    ev = {"sources": [src], "events": rows, "created": "t", "windows": []}
    cache.save_json(proj / "events.json", ev)
    # c1 goes, a forced c2 and a weak c3 come (so the file is written)
    _set_crashes(proj, record("c2", 40.0, 0.7, src), record("c3", 58.0, 0.5, src))
    keys = ("start", "end", "must_include", "ad_status", "ad_share", "ad_spans", "ad_trimmed_from")

    def marks() -> list[dict[str, Any]]:
        hl = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
        return [{k: c.get(k) for k in keys} for c in hl["candidates"]]

    assert crash_moments.rebuild_crash_moments(proj) is True
    rebuilt = marks()
    assert crash_moments.rebuild_crash_moments(proj) is False  # the same marks: not written
    forced = [m for m in rebuilt if m["must_include"]]
    assert forced and all(m["ad_status"] is None and m["ad_share"] for m in forced)
    dropped = [i for i, m in enumerate(rebuilt) if m["ad_status"] == "dropped"]
    assert dropped, rebuilt
    assert dropped == list(range(len(rebuilt) - len(dropped), len(rebuilt)))
    reanalyze.reanalyze(proj)
    assert marks() == rebuilt


def test_an_events_rerun_lists_equal_scores_in_tie_key_order(home, tmp_path, monkeypatch):
    proj, hl = _analyzed(tmp_path, monkeypatch)
    base = hl["candidates"][0]
    late, early = ({**base, "id": i, "start": s, "end": s + 5, "score": 50.0} for i, s in
                   (("h001", 30.0), ("h002", 10.0)))  # fmt: skip
    for c in (late, early):
        c.pop("must_include", None)
        for k in crash_moments.CRASH_MARKS:
            c.pop(k, None)
        c["kind"] = "moment"
    hl["candidates"] = [late, early]
    cache.save_json(proj / "highlights.json", hl)
    _set_crashes(proj, record("c2", 45.0, 0.5, tmp_path / "a.mp4"))  # a change, so it writes
    assert crash_moments.rebuild_crash_moments(proj) is True
    tied = [(m["start"], m["end"]) for m in _moments(proj) if m["kind"] != crash_moments.CRASH_KIND]
    assert tied == [(10.0, 15.0), (30.0, 35.0)]


def test_new_crash_moments_continue_from_last_candidate_id(home, tmp_path, monkeypatch):
    proj, hl = _analyzed(tmp_path, monkeypatch)
    src = tmp_path / "a.mp4"
    before = {m["id"] for m in _moments(proj)}
    hl["settings"]["last_candidate_id"] = 40
    cache.save_json(proj / "highlights.json", hl)
    _set_crashes(proj, record("c1", 20.0, 0.9, src), record("c2", 45.0, 0.95, src))
    crash_moments.rebuild_crash_moments(proj)
    new = {m["id"] for m in _moments(proj)} - before
    assert new and all(int(i[1:]) > 40 for i in new)
    saved = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
    assert saved["settings"]["last_candidate_id"] >= max(int(i[1:]) for i in new)


def test_an_events_rerun_leaves_360_and_crash_moments_false_projects_alone(
    home, tmp_path, monkeypatch
):
    proj, hl = _analyzed(tmp_path, monkeypatch)
    src = tmp_path / "a.mp4"
    _set_crashes(proj, record("c2", 40.0, 0.95, src))
    hl["settings"]["crash_moments"] = False
    cache.save_json(proj / "highlights.json", hl)
    off = (proj / "highlights.json").read_bytes()
    assert crash_moments.rebuild_crash_moments(proj) is False
    assert (proj / "highlights.json").read_bytes() == off
    del hl["settings"]["crash_moments"]
    cache.save_json(proj / "highlights.json", hl)
    cache.save_json(proj / "pano.json", {"clips": []})
    assert crash_moments.rebuild_crash_moments(proj) is False


def test_an_events_rerun_leaves_action_cam_to_its_scorer(tmp_path):
    cache.save_json(
        tmp_path / "highlights.json",
        {"style": ACTION_CAM, "settings": {}, "sources": [], "candidates": []},
    )
    _set_crashes(tmp_path, record("c1", 20.0, 0.9))
    assert crash_moments.rebuild_crash_moments(tmp_path) is False


def test_recorded_style_of_a_deleted_style_is_its_base_with_the_crash_threshold(caplog):
    """A style missing from the library (deleted) degrades to its recorded built-in base, with
    one INFO line; the recorded --must-include-crash still applies."""
    hl = {"style": "gone", "style_base": "action", "settings": {"must_include_crash": 0.8}}
    with caplog.at_level(logging.INFO):
        style = reanalyze.recorded_style(hl)
    assert style == replace(get_style("action"), must_include_crash=0.8)
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (
            logging.INFO,
            "Style 'gone' is not in the style library (deleted?); using its base 'action'",
        )
    ]


def test_a_file_without_style_takes_the_fallback_style_and_its_crash_threshold():
    """No `style`: the recorded base, else the detection's style, else action (never gaming);
    the recorded --must-include-crash applies, and restyled tells no override from the
    fallback style's own threshold (#1015)."""
    hl = {"style_base": "sport", "settings": {"must_include_crash": 0.8}}
    assert reanalyze.recorded_style(hl) == replace(get_style("sport"), must_include_crash=0.8)
    hl = {"detection": {"style": "commentary"}, "settings": {}}
    assert reanalyze.recorded_style(hl) == get_style("commentary")
    bare = {"settings": {"must_include_crash": get_style("action").must_include_crash}}
    assert reanalyze.recorded_style(bare) == get_style("action")
    assert reanalyze.restyled(bare, get_style("funny")) is get_style("funny")  # same as its own
    bare["settings"]["must_include_crash"] = 0.9
    assert reanalyze.restyled(bare, get_style("funny")).must_include_crash == 0.9


@pytest.mark.parametrize("base", [None, "gone", ["gaming"]])
def test_recorded_style_without_a_built_in_base_names_the_missing_style(tmp_path, base):
    """An older file (no style_base) or junk: a clear error naming the style, not a KeyError;
    rebuild_crash_moments raises it too (the CLI makes it an ERROR line)."""
    hl = {"style": "gone", "sources": [], "candidates": []}
    if base is not None:
        hl["style_base"] = base
    with pytest.raises(ValueError, match=r"'gone' of this analysis is not in the style library"):
        reanalyze.recorded_style(hl)
    cache.save_json(tmp_path / "highlights.json", hl)
    with pytest.raises(ValueError, match="run 'cutpoint analyze' again with another --style"):
        crash_moments.rebuild_crash_moments(tmp_path)


def test_the_events_command_rebuilds_the_crash_moments_before_it_rescores(tmp_path, monkeypatch):
    import argparse  # noqa: PLC0415

    from cutpoint.events import cli as events_cli  # noqa: PLC0415

    calls: list[str] = []
    monkeypatch.setattr(crash_moments, "rebuild_crash_moments", lambda p: calls.append("rebuild"))
    monkeypatch.setattr(scoring, "rescore_highlights", lambda p: calls.append("rescore"))
    monkeypatch.setattr(events_cli, "project_kind", lambda hl: "gaming")
    monkeypatch.setattr("cutpoint.events.common.load_highlights", lambda p: {"style": "gaming"})
    monkeypatch.setattr(
        "cutpoint.events.pipeline.run_events",
        lambda *a, **k: (tmp_path / "events.json", tmp_path / "events.txt"),
    )
    ap = argparse.ArgumentParser()
    events_cli.add_arguments(ap)
    args = ap.parse_args([str(tmp_path)])
    events_cli.run_args(args)
    assert calls == ["rebuild", "rescore"]


def _menu(proj: Path, src: Path, *spans: list[float]) -> None:
    ev = {"sources": [str(src)], "events": [], "windows": []}
    ev["stats"] = {"ocr": {src.name: {"menu_spans": [list(s) for s in spans]}}}
    cache.save_json(proj / "events.json", ev)


def _state(proj: Path) -> tuple[list[tuple[Any, ...]], Any]:
    hl = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
    rows = sorted(
        (c["id"], c["start"], c["end"], json.dumps(c["signals"].get("vision")))
        for c in hl["candidates"]
    )
    return rows, hl["settings"].get("last_candidate_id")


@pytest.mark.parametrize("span", [(38.0, 43.0), (38.0, 60.0)], ids=["trimmed", "dropped"])
def test_menu_time_on_a_weak_crash_moment_keeps_repeat_runs_stable(
    home, tmp_path, monkeypatch, span
):
    proj, _ = _analyzed(tmp_path, monkeypatch)
    src = tmp_path / "a.mp4"
    _set_crashes(proj, record("c1", 20.0, 0.9, src), record("c2", 45.0, 0.55, src))
    _menu(proj, src, span)
    crash_moments.rebuild_crash_moments(proj)
    scoring.rescore_highlights(proj)  # trims or drops the weak one (not must-include)
    hl = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
    weak = [c for c in hl["candidates"] if (c.get("crash") or {}).get("id") == "c2"]
    if span == (38.0, 43.0):
        assert [(c["start"], c["end"]) for c in weak] == [(43.0, 53.0)]
        weak[0]["signals"]["vision"] = {"score": 7, "label": "wipe"}  # rated after the trim
        cache.save_json(proj / "highlights.json", hl)
    else:
        assert weak == []
    once = _state(proj)
    for _ in range(2):  # the events re-runs that follow
        assert crash_moments.rebuild_crash_moments(proj) is False
        scoring.rescore_highlights(proj)
        assert _state(proj) == once


def test_rebuilt_crash_moments_of_a_deleted_style_are_trimmed_as_its_base(
    home, tmp_path, monkeypatch
):
    """The menu-time trim of a rebuilt crash moment uses the recorded base of a deleted
    style (its min_len), so the moment is trimmed, not left whole."""
    proj, hl = _analyzed(tmp_path, monkeypatch)
    src = tmp_path / "a.mp4"
    assert hl["style"] in STYLES  # a built-in style: renamed below to one not in the library
    cache.save_json(proj / "highlights.json", {**hl, "style": "gone", "style_base": hl["style"]})
    _set_crashes(proj, record("c1", 20.0, 0.9, src), record("c2", 45.0, 0.55, src))
    _menu(proj, src, (38.0, 43.0))
    crash_moments.rebuild_crash_moments(proj)
    got = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
    weak = [c for c in got["candidates"] if (c.get("crash") or {}).get("id") == "c2"]
    assert [(c["start"], c["end"]) for c in weak] == [(43.0, 53.0)]


def test_a_widened_candidate_alone_is_no_change(home, tmp_path, monkeypatch):
    proj, hl = _analyzed(tmp_path, monkeypatch)
    hl["candidates"].append(
        {
            "id": "h003", "source": hl["sources"][0]["path"], "source_index": 0,
            "start": 40.0, "end": 50.0, "duration": 10.0, "score": 30.0, "signals": {},
            "label": "talk", "widened_from": {"start": 42.0, "end": 46.0},
        }
    )  # fmt: skip
    cache.save_json(proj / "highlights.json", hl)
    saved = (proj / "highlights.json").read_bytes()
    assert crash_moments.rebuild_crash_moments(proj) is False
    assert (proj / "highlights.json").read_bytes() == saved


def test_a_nominated_candidate_hosts_no_crash_as_in_a_reanalysis(home, tmp_path, monkeypatch):
    proj, hl = _analyzed(tmp_path, monkeypatch)
    src = tmp_path / "a.mp4"
    nominee = {
        "id": "h003", "source": hl["sources"][0]["path"], "source_index": 0,
        "start": 40.0, "end": 50.0, "duration": 10.0, "score": 30.0,
        "signals": {"events": {"nominated": ["laughter"]}}, "label": "laugh",
        "crash": {"id": "old"}, "crash_confidence": 0.5, "crash_forced": False,
    }  # fmt: skip
    hl["candidates"].append(nominee)
    cache.save_json(proj / "highlights.json", hl)
    _set_crashes(proj, record("c1", 20.0, 0.9, src), record("c2", 45.0, 0.55, src))
    assert crash_moments.rebuild_crash_moments(proj) is True
    after = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))["candidates"]
    [nom] = [c for c in after if c["id"] == "h003"]
    assert not any(k in nom for k in crash_moments.CRASH_MARKS)
    [weak] = [c for c in after if (c.get("crash") or {}).get("id") == "c2"]
    assert weak["kind"] == "crash" and (weak["start"], weak["end"]) == (40.0, 53.0)
