"""Clip planning steps: select_moments, Padding / pad, speech_pass, plan_clips, import layout."""

from __future__ import annotations

import ast
import json
import logging
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

import cutpoint
from conftest import media_info, stamp_manifest, write
from cutpoint import (
    boundaries,
    cache,
    clips,
    config,
    extend,
    folders,
    jsonout,
    planning,
    tsrepair,
)
from cutpoint.encode import OutputFormat
from cutpoint.events.tails import EventTailSettings
from cutpoint.ffmpeg_utils import MediaInfo
from cutpoint.planning import Padding, manifest_parts, pad, select_moments, speech_pass
from cutpoint.styles import get_style
from cutpoint.tail import TailSettings
from export_helpers import install_fake_export
from planning_helpers import SRC_A, SRC_B, _moment


# -- select_moments ------------------------------------------------------------------
def _project(tmp_path: Path, cands: list[dict[str, Any]], **extra: Any) -> Path:
    project = tmp_path / "proj"
    project.mkdir()
    data = {"style": "ski", "candidates": cands, **extra}
    (project / "highlights.json").write_text(json.dumps(data), encoding="utf-8")
    return project


def _cand(cid: str, score: float, duration: float = 10.0, **extra: Any) -> dict[str, Any]:
    return {
        "id": cid, "source": f"{cid}.mp4", "start": 0.0, "end": duration, "score": score,
        "duration": duration, **extra,
    }  # fmt: skip


def test_select_moments_rejects_non_object_candidates(tmp_path: Path) -> None:
    project = _project(tmp_path, [1, "x", None])
    with pytest.raises(ValueError, match=r"highlights\.json: candidate 1 is not an object.*re-run"):
        select_moments(project)


def test_select_moments_top_by_score(tmp_path):
    project = _project(tmp_path, [_cand("a", 1), _cand("b", 3), _cand("c", 2)])
    chosen, style = select_moments(project, top=2)
    assert [c["id"] for c in chosen] == ["b", "c"]
    assert style == "ski"


def test_select_moments_suggested_top_then_default_5(tmp_path):
    cands = [_cand(f"c{i}", i) for i in range(8)]
    project = _project(tmp_path, cands, suggested_top=3)
    assert len(select_moments(project)[0]) == 3
    (project / "highlights.json").write_text(json.dumps({"candidates": cands}), encoding="utf-8")
    chosen, style = select_moments(project)
    assert len(chosen) == 5 and style == "action"  # no style recorded: auto's, not gaming


@pytest.mark.parametrize(
    ("recorded", "want"),
    [
        ({}, "action"),  # auto's style for unclear footage (#1002)
        ({"style_base": "sport"}, "sport"),
        ({"detection": {"style": "commentary"}}, "commentary"),
        ({"style_base": "zz-unknown", "detection": {"style": "funny"}}, "funny"),
        ({"style_base": "sport", "detection": {"style": "commentary"}}, "sport"),
        ({"detection": {"style": "zz-unknown"}}, "action"),
    ],
)
def test_select_moments_of_a_file_without_style_uses_what_it_records(tmp_path, recorded, want):
    project = tmp_path / "proj"
    project.mkdir()
    data = {"candidates": [_cand("a", 1)], **recorded}
    (project / "highlights.json").write_text(json.dumps(data), encoding="utf-8")
    assert select_moments(project)[1] == want


def test_select_moments_ids_keep_their_order(tmp_path):
    project = _project(tmp_path, [_cand("a", 1), _cand("b", 3), _cand("c", 2)])
    chosen, _ = select_moments(project, ids=["a", "c"])
    assert [c["id"] for c in chosen] == ["a", "c"]
    with pytest.raises(ValueError, match="Unknown ids: zz"):
        select_moments(project, ids=["a", "zz"])


def _span(cid, score, start, end, source="a.mp4"):
    return _cand(cid, score, end - start, source=source, start=start, end=end)


def test_select_moments_skips_a_candidate_inside_a_picked_one(tmp_path):
    project = _project(
        tmp_path,
        [_span("long", 9, 100, 400), _span("short", 8, 150, 160), _span("far", 7, 500, 510)],
    )
    chosen, _ = select_moments(project, top=2)
    assert [c["id"] for c in chosen] == ["long", "far"]  # the skipped one uses no slot
    chosen, _ = select_moments(project, max_total=1000)
    assert [c["id"] for c in chosen] == ["long", "far"]


def test_select_moments_keeps_overlapping_candidates_of_other_sources(tmp_path):
    project = _project(
        tmp_path, [_span("long", 9, 100, 400), _span("short", 8, 150, 160, source="b.mp4")]
    )
    assert [c["id"] for c in select_moments(project, top=2)[0]] == ["long", "short"]
    assert [c["id"] for c in select_moments(project, ids=["short", "long"])[0]] == ["short", "long"]


def test_select_moments_ids_drop_a_later_id_overlapping_an_earlier_one(tmp_path, caplog):
    project = _project(
        tmp_path,
        [_span("short", 9, 150, 160), _span("long", 8, 100, 400), _span("far", 7, 500, 510)],
    )
    with caplog.at_level("WARNING"), jsonout.run("clips") as session:
        chosen, _ = select_moments(project, ids=["long", "far", "short"])
    assert [c["id"] for c in chosen] == ["long", "far"]  # the later-named one goes
    [warn] = [w for w in session.warnings if w["code"] == "overlapping_ids_dropped"]
    assert warn["message"] == (
        "--ids: left out short (overlaps long), so no stretch is exported twice"
    )
    assert warn["message"] in caplog.text


def test_select_moments_ids_keep_touching_spans_without_a_warning(tmp_path):
    project = _project(tmp_path, [_span("a", 9, 100, 110), _span("b", 8, 110, 120)])
    with jsonout.run("clips") as session:
        chosen, _ = select_moments(project, ids=["b", "a"])
    assert [c["id"] for c in chosen] == ["b", "a"]
    assert session.warnings == []


def test_select_moments_never_skips_an_overlapping_must_include_crash(tmp_path):
    cands = [
        dict(_span("c1", 9, 100, 140), must_include=True),
        dict(_span("c2", 8, 110, 130), must_include=True),
    ]
    project = _project(tmp_path, cands)
    assert [c["id"] for c in select_moments(project, max_total=180)[0]] == ["c1", "c2"]
    assert [c["id"] for c in select_moments(project, top=3)[0]] == ["c1", "c2"]


def test_select_moments_keeps_candidates_that_overlap_only_at_the_edge(tmp_path):
    project = _project(tmp_path, [_span("a", 9, 100, 110.3), _span("b", 8, 109.8, 120)])
    assert [c["id"] for c in select_moments(project, top=2)[0]] == ["a", "b"]


def test_select_moments_max_total_takes_the_short_one_when_the_long_does_not_fit(tmp_path):
    project = _project(tmp_path, [_span("long", 9, 100, 400), _span("short", 8, 150, 160)])
    chosen, _ = select_moments(project, max_total=60)
    assert [c["id"] for c in chosen] == ["short"]


def test_select_moments_must_include_added_and_kept_past_max_total(tmp_path):
    cands = [
        _cand("a", 5, 30),
        _cand("b", 4, 30),
        _cand("crash", 0.1, 20, must_include=True),
    ]
    project = _project(tmp_path, cands)
    chosen, _ = select_moments(project, top=1)
    assert [c["id"] for c in chosen] == ["a", "crash"]
    # max_total: the crash goes first and stays; the rest fill what is left
    chosen, _ = select_moments(project, max_total=50)
    assert [c["id"] for c in chosen] == ["a", "crash"]
    chosen, _ = select_moments(project, max_total=10)
    assert [c["id"] for c in chosen] == ["crash"]


def test_select_moments_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"highlights\.json"):
        select_moments(tmp_path)
    project = _project(tmp_path, [_cand("a", 1, 30)])
    with pytest.raises(ValueError, match="No moments selected"):
        select_moments(project, max_total=5)


# -- Padding / pad -------------------------------------------------------------------
def test_padding_from_args_and_override():
    assert Padding.from_args(2.0, None, 5.0) == Padding(2.0, 5.0)
    assert Padding.from_args(None, None, None) == Padding(0.0, 0.0)
    assert not Padding().active and Padding(0, 1).active
    base = Padding(2.0, 2.0)
    assert base.override({}) is base
    assert base.override({"extend": 4}) == Padding(4.0, 4.0)
    assert base.override({"extend": 4, "extend_end": 1}) == Padding(4.0, 1.0)
    assert base.override({"extend_start": 0}) == Padding(0.0, 2.0)
    with pytest.raises(ValueError, match="negative"):
        Padding(-1, 0)


def test_pad_applies_and_records(readable):
    start, end, rec = pad(Path("v.mp4"), media_info(), 10.0, 20.0, Padding(2.0, 3.0))
    assert (start, end) == (8.0, 23.0)
    assert rec == {
        "requested": {"start": 2.0, "end": 3.0},
        "applied": {"start": 2.0, "end": 3.0},
    }


def test_pad_clamps_to_source_and_readable_part(readable):
    start, end, rec = pad(Path("v.mp4"), media_info(duration=25.0), 1.0, 24.0, Padding(4.0, 4.0))
    assert (start, end) == (0.0, 25.0)
    assert rec["clamped"] == ["start", "end"]
    readable[0] = (5.0, 21.0)  # recovered part starting at 5 s, read error at 21 s
    start, end, rec = pad(Path("v.mp4"), media_info(), 6.0, 20.0, Padding(4.0, 4.0))
    assert (start, end) == (5.0, 21.0)
    assert rec["applied"] == {"start": 1.0, "end": 1.0}
    # never shorter than the clip, even past the readable end
    start, end, _ = pad(Path("v.mp4"), media_info(), 6.0, 22.0, Padding(0.0, 4.0))
    assert end == 22.0


def test_pad_past_last_readable_point_only_extends_forward(readable):
    readable[0] = (0.0, 30.0)
    start, end, _ = pad(Path("v.mp4"), media_info(), 40.0, 50.0, Padding(4.0, 4.0))
    assert (start, end) == (40.0, 54.0)


# -- speech_pass ---------------------------------------------------------------------
@dataclass
class _Plan:
    name: str
    entry: dict[str, Any]
    src: Path
    info: MediaInfo
    start: float
    end: float
    keep: tuple[float, float]


def _plan(name: str, start: float, end: float, **entry: Any) -> _Plan:
    e = {"source": "D:\\v.mp4", **entry}
    return _Plan(name, e, Path("v.mp4"), media_info(), start, end, (start, end))


def test_speech_pass_moves_end_out_of_an_utterance(speech_env):
    project, calls = speech_env
    plans = [_plan("a.mp4", 5.0, 12.0)]
    recs = speech_pass(plans, boundaries.SpeechSettings(), project, fit_end=lambda e: True)
    assert plans[0].start == 5.0
    assert plans[0].end == pytest.approx(14.4)  # utterance end + breath
    assert recs["a.mp4"]["end"]["moved"] > 0
    assert len(calls["maps"]) == 1 and calls["words"] == [Path("v.mp4")]


def test_speech_pass_respects_opt_outs_and_fixed_ends(speech_env):
    project, _ = speech_env
    # apart: a clip inside another of its source is left out (the opt-out one too, #1467)
    plans = [_plan("off.mp4", 5.0, 12.0, speech_aware=False)]
    recs = speech_pass(
        plans, boundaries.SpeechSettings(), project, fit_end=lambda e: "tail" not in e
    )
    assert (plans[0].start, plans[0].end) == (5.0, 12.0)
    assert "off.mp4" not in recs
    plans = [_plan("fixed.mp4", 5.0, 12.5, tail=1.0)]
    speech_pass(plans, boundaries.SpeechSettings(), project, fit_end=lambda e: "tail" not in e)
    assert plans[0].end == 12.5  # fit_end False: the out point stays


def test_speech_pass_per_clip_cap_and_hi_clamp(speech_env):
    project, _ = speech_env
    plans = [_plan("a.mp4", 5.0, 12.0, speech_max_extend=1.0)]
    speech_pass(plans, boundaries.SpeechSettings(), project, fit_end=lambda e: True)
    assert plans[0].end <= 13.0 + 1e-6  # utterance would need 2.4 s > 1 s cap

    plans = [_plan("b.mp4", 5.0, 12.0)]
    seen = []

    def clamp(plan, hi):
        seen.append((plan.name, hi))
        return 13.0

    speech_pass(plans, boundaries.SpeechSettings(), project, fit_end=lambda e: True, hi_clamp=clamp)
    assert seen == [("b.mp4", 100.0)]
    assert plans[0].end <= 13.0


def test_speech_pass_disabled_and_shared_words_cache(speech_env):
    project, calls = speech_env
    plans = [_plan("a.mp4", 5.0, 12.0)]
    off = boundaries.SpeechSettings(enabled=False)
    assert speech_pass(plans, off, project, fit_end=lambda e: True) == {}
    assert (plans[0].start, plans[0].end) == (5.0, 12.0) and not calls["maps"]

    cache = {Path("v.mp4"): [{"start": 1.0, "end": 2.0, "word": "hi"}]}
    plans = [_plan("a.mp4", 5.0, 12.0), _plan("b.mp4", 20.0, 30.0)]
    speech_pass(
        plans, boundaries.SpeechSettings(), project, fit_end=lambda e: True, words_cache=cache
    )
    assert calls["words"] == []  # cached words used, one map per source
    assert len(calls["maps"]) == 1 and calls["maps"][0][1] == cache[Path("v.mp4")]


def test_speech_pass_rejects_duplicate_names(speech_env):
    project, _ = speech_env
    plans = [_plan("a.mp4", 5.0, 12.0), _plan("a.mp4", 20.0, 30.0)]
    with pytest.raises(ValueError, match=r"Duplicate clip names: a\.mp4"):
        speech_pass(plans, boundaries.SpeechSettings(), project, fit_end=lambda e: True)


# -- extend's speech-pass policy -------------------------------------------------------
def test_extend_hi_clamp_stays_before_read_error_but_never_cuts():
    early = _plan("a.mp4", 5.0, 18.0, read_error={"end": 20.0})
    assert extend._hi_clamp(early, 30.0) == 20.0
    late = _plan("b.mp4", 5.0, 22.0, read_error={"end": 20.0})
    assert extend._hi_clamp(late, 30.0) == 22.0
    assert extend._hi_clamp(_plan("c.mp4", 5.0, 18.0), 30.0) == 30.0


def test_speech_pass_with_extend_clamp_respects_read_error(speech_env):
    project, _ = speech_env
    plans = [_plan("a.mp4", 5.0, 12.0, read_error={"end": 13.0})]  # utterance runs to 14 s
    speech_pass(
        plans,
        boundaries.SpeechSettings(),
        project,
        fit_end=lambda e: not extend._fixed_tail(e),
        hi_clamp=extend._hi_clamp,
    )
    assert 12.0 <= plans[0].end <= 13.0


def test_plan_clips_names_tails_padding_and_crop(plan_env):
    run, calls = plan_env
    ordered = [
        _moment("c2", SRC_A, 30.0, 40.0, label="Big Jump!"),
        _moment("c1", SRC_A, 41.0, 45.0, label="landing", tail=3.0),
        _moment("c3", SRC_B, 20.0, 60.0, label="end", crop="none"),
    ]
    plans = run(ordered, padding=Padding(1.0, 1.0), crop="640:480:0:0")
    assert [p.name for p in plans] == ["001_big-jump.mp4", "002_landing.mp4", "003_end.mp4"]
    assert [p.entry["id"] for p in plans] == ["c2", "c1", "c3"]
    assert [p.src for p in plans] == [Path("a.mp4"), Path("a.mp4"), Path("b.mp4")]
    first, fixed, last = plans
    assert first.tail.reason == "smart tail off" and first.keep == (30.0, 40.0)
    assert (first.start, first.end) == (29.0, 40.5)  # padded after the tail, shared with the next
    assert fixed.tail.reason == "fixed tail 3s" and fixed.keep == (41.0, 48.0)
    assert fixed.start == 40.5
    assert last.keep == (20.0, 50.0) and last.end == 50.0  # clamped to the source
    assert str(first.crop) == "640:480:0:0" and first.crop_source == "cli"
    assert last.crop is None and last.crop_source == "segment"
    assert all(p.speech is None and not p.pano for p in plans)
    assert calls["words"] == [] and calls["maps"] == []  # tails off, speech off: no reads


def test_padding_is_split_where_clips_of_one_source_touch(plan_env):
    run, _ = plan_env
    ordered = [
        _moment("a", SRC_A, 10.0, 20.0),
        _moment("b", SRC_A, 20.0, 30.0),
        _moment("c", SRC_A, 50.0, 60.0),
        _moment("d", SRC_A, 61.0, 70.0),
    ]
    a, b, c, d = run(ordered, padding=Padding(0.0, 0.5))
    assert (a.start, a.end) == (10.0, 20.0)  # no padding where the next clip starts
    assert (b.start, b.end) == (20.0, 30.5)
    assert (c.start, c.end) == (50.0, 60.5)  # the gap holds both paddings: untouched
    assert d.start == 61.0
    assert a.pad_rec["applied"]["end"] == 0.0 and a.pad_rec["clamped"] == ["end"]
    (solo,) = run([_moment("s", SRC_A, 80.0, 90.0)], padding=Padding(0.0, 0.5))
    assert solo.end == 90.5  # an isolated clip still gets its padding
    first, second = run(ordered[2:], padding=Padding(1.0, 1.0))  # a 1 s gap, 1 s each side
    assert first.end == 60.5 and second.start == 60.5


def test_padding_stops_at_a_neighbour_without_padding(plan_env):
    run, _ = plan_env
    a, b = run(
        [
            _moment("a", SRC_A, 10.0, 20.0, sticky_start=True, sticky_end=True),
            _moment("b", SRC_A, 20.0, 30.0),
        ],
        padding=Padding(0.5, 0.5),
    )
    assert (a.start, a.end) == (10.0, 20.0) and b.start == 20.0
    a, x, b = run(
        [
            _moment("a", SRC_A, 10.0, 20.0),
            _moment("x", SRC_A, 20.0, 21.0, extend=0),
            _moment("b", SRC_A, 21.0, 30.0),
        ],
        padding=Padding(0.5, 0.5),
    )
    assert (x.start, x.end) == (20.0, 21.0)
    assert a.end == 20.0 and b.start == 21.0


def test_plan_clips_tail_stops_at_next_moment_of_same_source(plan_env):
    run, _ = plan_env
    ordered = [_moment("a", SRC_A, 10.0, 20.0, tail=8.0), _moment("b", SRC_A, 24.0, 30.0)]
    plans = run(ordered)
    assert plans[0].end == 24.0 and plans[0].tail.extension == 4.0
    assert plans[1].end == 30.0


def test_plan_clips_speech_pass_and_opt_out(plan_env):
    run, calls = plan_env
    ordered = [
        _moment("a", SRC_A, 5.0, 12.0),
        _moment("b", SRC_B, 5.0, 12.0, speech_aware=False),
    ]
    plans = run(ordered, speech=boundaries.SpeechSettings())
    assert plans[0].keep == (5.0, 12.0)
    assert plans[0].end == pytest.approx(14.4)  # out of the utterance
    assert plans[0].speech["end"]["moved"] > 0
    assert (plans[1].end, plans[1].speech) == (12.0, None)
    assert calls["words"] == [Path("a.mp4")]


def test_an_exact_segment_is_cut_at_its_own_edges(plan_env, tmp_path):
    """A word splice ("exact": true) gets no tail, padding or speech-aware move, also with all
    of them on: a 0.3 s word inside an utterance stays 0.3 s."""
    run, calls = plan_env
    (tmp_path / "a.mp4").write_bytes(b"x")
    seg_file = tmp_path / "segments.json"
    seg_file.write_text(
        json.dumps(
            [
                {"source": "a.mp4", "start": 10.5, "end": 10.8, "exact": True, "tail": 4.0},
                {"source": "a.mp4", "start": 5.0, "end": 12.0, "extend": 1.0},
            ]
        ),
        encoding="utf-8",
    )
    word, plain = clips.load_segments(seg_file)
    word["source"] = SRC_A  # the planning inputs of plan_env
    assert word["exact"] is True and "tail" not in word and "extend" not in word
    assert {k: word[k] for k in clips.EXACT_KEYS} == clips.EXACT_KEYS
    assert "exact" not in plain
    plans = run(
        [word],
        tail=TailSettings(enabled=True),
        speech=boundaries.SpeechSettings(),
        padding=Padding(1.0, 1.0),
    )
    assert (plans[0].start, plans[0].end) == (10.5, 10.8) and plans[0].speech is None
    assert calls["words"] == []  # no speech pass read for it
    assert planning.exact_fade(word, 0.25) == planning.EXACT_AUDIO_FADE_S
    assert planning.exact_fade(plain, 0.25) == 0.25
    assert planning.exact_fade(word, 0.0) == 0.0  # never more than the export's own fade


def test_load_segments_rejects_an_exact_that_is_not_true_or_false(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"x")
    seg_file = tmp_path / "segments.json"
    seg_file.write_text(json.dumps([{"source": "a.mp4", "start": 1, "end": 2, "exact": "yes"}]))
    with pytest.raises(ValueError, match="Segment 1: exact must be true or false"):
        clips.load_segments(seg_file)


def test_plan_clips_honour_min_start_and_max_end(plan_env):
    run, _ = plan_env
    seg = _moment("a", SRC_A, 10.0, 20.0, tail=8.0, min_start=9.0, max_end=23.0)
    plans = run([seg], padding=Padding(2.0, 2.0))
    assert (plans[0].start, plans[0].end) == (9.0, 23.0)  # tail and padding capped
    plans = run([_moment("b", SRC_A, 5.0, 12.0, max_end=13.0)], speech=boundaries.SpeechSettings())
    assert 12.0 <= plans[0].end <= 13.0  # not out of the utterance to 14.4


def test_a_plain_moment_s_bounds_stop_at_the_exact_moments_of_its_source():
    """#1426: no further into an exact moment than the plain one already is; an exact moment
    inside it adds no limit, a tighter bound of its own wins, other sources are left alone."""
    x = {"exact": True}
    ordered = [
        _moment("a", SRC_A, 5.0, 8.0, **x),
        _moment("in", SRC_A, 6.0, 7.0),  # inside a: its own edges
        _moment("next", SRC_A, 8.5, 10.0, min_start=8.6),  # its own bound is tighter
        _moment("over", SRC_A, 7.5, 12.0),  # overlaps a: the overlap stays, no deeper
        _moment("whole", SRC_A, 1.0, 13.0),  # holds a whole: no limit from a
        _moment("b", SRC_A, 12.5, 14.0, **x),
        _moment("other", SRC_B, 4.0, 9.0),
    ]
    held = {m["id"]: m for m in clips._held_at_exact(ordered)}
    bounds = {k: {b: m[b] for b in clips.BOUND_KEYS if b in m} for k, m in held.items()}
    assert bounds == {
        "a": {},
        "in": {"min_start": 6.0, "max_end": 7.0},
        "next": {"min_start": 8.6, "max_end": 12.5},
        "over": {"min_start": 7.5, "max_end": 12.5},
        "whole": {"max_end": 13.0},
        "b": {},
        "other": {},
    }
    assert held["a"] is ordered[0] and held["other"] is ordered[6]
    assert "max_end" not in ordered[1]  # changed moments are copies


EXACT = {"exact": True, **clips.EXACT_KEYS}


def _names(plans: list[clips.ClipPlan]) -> dict[str, tuple[float, float]]:
    return {p.name: (p.start, p.end) for p in plans}


@pytest.mark.parametrize("speech", [False, True])
def test_a_plain_moment_inside_an_exact_one_of_its_source_gets_no_plan(
    plan_env, caplog, capsys, speech
):
    """#1427: the exact clip shows its footage; the plan leaves it out and names both, with
    Speech-aware cuts on or off. An exact moment's edges touching counts as inside."""
    run, _ = plan_env
    ordered = [
        _moment("w", SRC_A, 5.03, 8.44, label="w", **EXACT),
        _moment("p", SRC_A, 6.39, 7.33, label="p"),
        _moment("edge", SRC_A, 5.03, 8.44, label="edge"),  # the same range: inside too
    ]
    with caplog.at_level("WARNING"), jsonout.run("clips") as session:
        plans = run(ordered, speech=boundaries.SpeechSettings(enabled=speech))
    assert _names(plans) == {"001_w.mp4": (5.03, 8.44)}
    assert "Dropped 002_p.mp4: its range lies inside the exact clip 001_w.mp4" in caplog.text
    assert "Dropped 003_edge.mp4: its range lies inside the exact clip 001_w.mp4" in caplog.text
    [warn] = [w for w in session.warnings if w["code"] == "nested_clip_dropped"]
    assert warn["message"] == (
        "2 clip(s) lie inside an exact clip of the same source and were left out: "
        "002_p.mp4, 003_edge.mp4"
    )


def test_a_plain_moment_partly_over_an_exact_one_is_kept_and_held_at_it(plan_env, caplog):
    """Only a moment wholly inside goes; one reaching out of the exact clip is kept, its padding
    stopped at its own edge inside it (#1426), and one in another source is kept whole."""
    run, _ = plan_env
    ordered = [
        _moment("w", SRC_A, 5.0, 8.0, label="w", **EXACT),
        _moment("over", SRC_A, 7.5, 12.0, label="over"),
        _moment("other", SRC_B, 6.0, 7.0, label="other"),  # inside w's times, another source
    ]
    with caplog.at_level("WARNING"):
        plans = run(ordered, padding=Padding(1.0, 1.0))
    assert _names(plans) == {
        "001_w.mp4": (5.0, 8.0),
        "002_over.mp4": (7.5, 13.0),
        "003_other.mp4": (5.0, 8.0),
    }
    assert "Dropped" not in caplog.text


def test_an_exact_moment_inside_an_exact_one_is_kept(plan_env, caplog):
    run, _ = plan_env
    ordered = [
        _moment("w", SRC_A, 5.0, 8.0, label="w", **EXACT),
        _moment("n", SRC_A, 6.0, 7.0, label="n", **EXACT),
    ]
    with caplog.at_level("WARNING"):
        plans = run(ordered)
    assert _names(plans) == {"001_w.mp4": (5.0, 8.0), "002_n.mp4": (6.0, 7.0)}
    assert "Dropped" not in caplog.text


def test_a_plain_moment_spanning_two_touching_exact_ones_is_kept(plan_env, caplog):
    run, _ = plan_env
    ordered = [
        _moment("a", SRC_A, 5.0, 7.0, label="a", **EXACT),
        _moment("b", SRC_A, 7.0, 9.0, label="b", **EXACT),
        _moment("span", SRC_A, 6.0, 8.0, label="span"),
    ]
    with caplog.at_level("WARNING"):
        plans = run(ordered)
    assert sorted(_names(plans)) == ["001_a.mp4", "002_b.mp4", "003_span.mp4"]
    assert "Dropped" not in caplog.text


def test_a_plain_moment_inside_a_plain_one_is_still_left_to_the_speech_pass(plan_env, caplog):
    run, _ = plan_env
    ordered = [_moment("o", SRC_A, 5.0, 20.0, label="o"), _moment("i", SRC_A, 6.0, 7.0, label="i")]
    with caplog.at_level("WARNING"):
        plans = run(ordered, speech=boundaries.SpeechSettings())
    assert list(_names(plans)) == ["001_o.mp4"]
    assert "Dropped 002_i.mp4: its range lies inside 001_o.mp4 (a cut would split" in caplog.text
    assert "exact clip" not in caplog.text


NESTED_MSG = "clip(s) lie inside a longer clip of the same source and were left out: "


def _nested_warnings(session) -> list[str]:
    return [w["message"] for w in session.warnings if w["code"] == "nested_clip_dropped"]


@pytest.mark.parametrize("speech", [False, True])
@pytest.mark.parametrize("inner_first", [False, True])
def test_a_plain_moment_inside_a_plain_one_is_left_out_whatever_speech_aware(
    plan_env, caplog, speech, inner_first
):
    """#1435: o 10-20 and i 12-15 of one source; with Speech-aware cuts off the speech pass
    never ran, so i was exported and 3 s played twice. Both settings now leave i out with one
    nested_clip_dropped warning, whatever the order; the longer clip stays."""
    run, _ = plan_env
    o, i = _moment("o", SRC_A, 10.0, 20.0, label="o"), _moment("i", SRC_A, 12.0, 15.0, label="i")
    ordered = [i, o] if inner_first else [o, i]
    with caplog.at_level("WARNING"), jsonout.run("clips") as session:
        plans = run(ordered, speech=boundaries.SpeechSettings(enabled=speech))
    outer, inner = ("002_o.mp4", "001_i.mp4") if inner_first else ("001_o.mp4", "002_i.mp4")
    assert [p.name for p in plans] == [outer]
    why = "a cut would split the longer clip" if speech else "it shows that footage"
    assert f"Dropped {inner}: its range lies inside {outer} ({why})" in caplog.text
    assert caplog.text.count("Dropped") == 1
    assert _nested_warnings(session) == [f"1 {NESTED_MSG}{inner}"]
    if not speech:
        assert (plans[0].start, plans[0].end) == (10.0, 20.0)


def test_a_plain_moment_opted_out_of_speech_aware_inside_a_plain_one_is_left_out(plan_env, caplog):
    """With the pass on, a row of ``"speech_aware": false`` is not in it; the drop still
    applies, once."""
    run, _ = plan_env
    ordered = [
        _moment("o", SRC_A, 30.0, 40.0, label="o"),
        _moment("i", SRC_A, 32.0, 35.0, label="i", speech_aware=False),
    ]
    with caplog.at_level("WARNING"), jsonout.run("clips") as session:
        plans = run(ordered, speech=boundaries.SpeechSettings())
    assert [p.name for p in plans] == ["001_o.mp4"]
    assert caplog.text.count("Dropped") == 1
    assert _nested_warnings(session) == [f"1 {NESTED_MSG}002_i.mp4"]


@pytest.mark.parametrize(
    ("inner", "dropped"),
    [
        ((10.0, 15.0), True),  # touching the outer start: inside
        ((15.0, 20.0), True),  # touching the outer end: inside
        ((9.9999995, 15.0), True),  # within separate's 1e-6 of the outer start
        ((9.99, 15.0), False),  # beyond it: a partial overlap
        ((20.0, 25.0), False),  # touching edges side by side
        ((15.0, 25.0), False),  # a partial overlap stays as it is
    ],
)
def test_nesting_with_speech_aware_off_matches_the_speech_pass_rule(
    plan_env, caplog, inner, dropped
):
    run, _ = plan_env
    ordered = [_moment("o", SRC_A, 10.0, 20.0, label="o"), _moment("i", SRC_A, *inner, label="i")]
    with caplog.at_level("WARNING"), jsonout.run("clips") as session:
        plans = run(ordered)
    if dropped:
        assert [p.name for p in plans] == ["001_o.mp4"]
        assert _nested_warnings(session) == [f"1 {NESTED_MSG}002_i.mp4"]
    else:
        assert _names(plans) == {"001_o.mp4": (10.0, 20.0), "002_i.mp4": inner}
        assert "Dropped" not in caplog.text and not _nested_warnings(session)
    off = [
        boundaries.ClipBounds(n, "k", s, e, s, e, 0.0, 100.0, None)
        for n, (s, e) in (("o", (10.0, 20.0)), ("i", inner))
    ]
    assert [c.name for c in boundaries.separate(off)] == (["i"] if dropped else [])


def test_identical_plain_moments_with_speech_aware_off_drop_the_later_one(plan_env, caplog):
    """#1448: the same range twice played twice; the later row is left out, with the warning."""
    run, _ = plan_env
    ordered = [
        _moment("a", SRC_A, 10.0, 20.0, label="a"),
        _moment("b", SRC_A, 10.0, 20.0, label="b"),
    ]
    with caplog.at_level("WARNING"), jsonout.run("clips") as session:
        plans = run(ordered)
    assert _names(plans) == {"001_a.mp4": (10.0, 20.0)}
    assert caplog.text.count("Dropped 002_b.mp4") == 1
    assert _nested_warnings(session) == [f"1 {NESTED_MSG}002_b.mp4"]


def test_identical_plain_moments_with_speech_aware_on_are_left_to_the_pass(plan_env, caplog):
    run, _ = plan_env
    ordered = [
        _moment("a", SRC_A, 10.0, 20.0, label="a"),
        _moment("b", SRC_A, 10.0, 20.0, label="b"),
    ]
    with caplog.at_level("WARNING"), jsonout.run("clips") as session:
        plans = run(ordered, speech=boundaries.SpeechSettings())
    assert not _nested_warnings(session)
    assert "Dropped" not in caplog.text
    assert len(plans) == 2


def test_identical_plain_moments_one_opted_out_drop_the_later_one(plan_env, caplog):
    run, _ = plan_env
    ordered = [
        _moment("a", SRC_A, 10.0, 20.0, label="a"),
        _moment("b", SRC_A, 10.0, 20.0, label="b", speech_aware=False),
    ]
    with caplog.at_level("WARNING"), jsonout.run("clips") as session:
        plans = run(ordered, speech=boundaries.SpeechSettings())
    assert [p.name for p in plans] == ["001_a.mp4"]
    assert _nested_warnings(session) == [f"1 {NESTED_MSG}002_b.mp4"]


def test_three_identical_plain_moments_leave_one(plan_env, caplog):
    run, _ = plan_env
    ordered = [_moment(n, SRC_A, 10.0, 20.0, label=n) for n in "abc"]
    with caplog.at_level("WARNING"), jsonout.run("clips") as session:
        plans = run(ordered)
    assert [p.name for p in plans] == ["001_a.mp4"]
    assert caplog.text.count("Dropped") == 2
    [msg] = _nested_warnings(session)
    assert msg.startswith(f"2 {NESTED_MSG}") and "002_b.mp4" in msg and "003_c.mp4" in msg


def test_a_plain_moment_inside_a_plain_one_of_another_source_is_kept(plan_env, caplog):
    run, _ = plan_env
    ordered = [_moment("o", SRC_A, 10.0, 20.0, label="o"), _moment("i", SRC_B, 12.0, 15.0)]
    with caplog.at_level("WARNING"):
        plans = run(ordered)
    assert len(plans) == 2 and "Dropped" not in caplog.text


def test_padding_that_nests_a_plain_moment_drops_it_with_speech_aware_off(plan_env, caplog):
    """As in the speech pass, the planned (padded) ranges are compared: o 9-21 holds i 11-19."""
    run, _ = plan_env
    ordered = [_moment("o", SRC_A, 10.0, 20.0, label="o"), _moment("i", SRC_A, 12.0, 18.0)]
    with caplog.at_level("WARNING"):
        plans = run(ordered, padding=Padding(1.0, 1.0))
    assert _names(plans) == {"001_o.mp4": (9.0, 21.0)}


def test_exact_and_plain_nesting_are_each_dropped_once_with_speech_aware_off(plan_env, caplog):
    """p lies inside the exact w and the plain o: left out once, as inside w (#1427); i lies
    inside o only. One warning of each kind; an exact row inside a plain one stays."""
    run, _ = plan_env
    ordered = [
        _moment("o", SRC_A, 4.0, 20.0, label="o"),
        _moment("w", SRC_A, 5.0, 8.0, label="w", **EXACT),
        _moment("p", SRC_A, 6.0, 7.0, label="p"),
        _moment("i", SRC_A, 12.0, 13.0, label="i"),
    ]
    with caplog.at_level("WARNING"), jsonout.run("clips") as session:
        plans = run(ordered)
    assert [p.name for p in plans] == ["001_o.mp4", "002_w.mp4"]
    assert caplog.text.count("Dropped 003_p.mp4") == 1
    assert caplog.text.count("Dropped 004_i.mp4") == 1
    assert _nested_warnings(session) == [
        "1 clip(s) lie inside an exact clip of the same source and were left out: 003_p.mp4",
        f"1 {NESTED_MSG}004_i.mp4",
    ]


def test_plan_clips_errors(plan_env):
    run, _ = plan_env
    with pytest.raises(ValueError, match=r"x: 60\.00-70\.00 is outside b\.mp4"):
        run([_moment("x", SRC_B, 60.0, 70.0)])
    with pytest.raises(ValueError, match=r"does not fit a\.mp4"):
        run([_moment("y", SRC_A, 1.0, 5.0)], crop="1920:1080:8:0")


def _edges(on: bool) -> clips.EdgeSettings:
    """Edge settings with the smart tail and the speech pass ``on`` or off, no event tails."""
    return clips.EdgeSettings(
        TailSettings(enabled=on),
        EventTailSettings(enabled=False),
        boundaries.SpeechSettings(enabled=on),
    )


def test_render_and_manifest_after_read_error(plan_env, monkeypatch, tmp_path, caplog):
    run, _ = plan_env
    plans = run(
        [_moment("a", SRC_A, 10.0, 20.0, tail=3.0), _moment("b", SRC_B, 5.0, 9.0, tail=1.0)]
    )
    assert [p.end for p in plans] == [23.0, 10.0]
    err = {"failure_time": 21.5, "messages": [], "retried": True, "end": 21.0}
    calls = []

    def fake_checked(src, info, start, end, out, *a, **_kw):
        calls.append(out)
        return err if out.name == plans[0].name else None

    monkeypatch.setattr(clips, "export_clip_checked", fake_checked)
    fmt = OutputFormat(1920, 1080, 30)
    options = clips.ExportOptions(audio_fade=0.25)
    results = clips.render_clips(plans, tmp_path, fmt=fmt, options=options)
    assert [r.out for r in results] == calls == [tmp_path / p.name for p in plans]
    assert (results[0].end, results[0].read_error) == (21.0, err)
    assert (results[1].end, results[1].read_error) == (10.0, None)

    caplog.set_level(logging.INFO, logger="cutpoint.clips")
    clips.write_manifest(
        tmp_path,
        tmp_path,
        plans,
        results,
        order="segments",
        style=get_style("gaming"),
        fmt=fmt,
        options=options,
        edges=_edges(False),
    )
    entries = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["clips"]
    first = entries[0]
    assert (first["start"], first["end"], first["duration"]) == (10.0, 21.0, 11.0)
    assert first["read_error"] == err
    assert first["pick"] == {"start": 10.0, "end": 23.0}
    assert "read_error" not in entries[1] and entries[1]["end"] == 10.0
    # 3 s + 1 s of tail, minus the 2 s the read error cut off
    assert "Smart tail added 2.0s over 2 of 2 clips" in caplog.messages


# -- clips refused after the first join of a recording without its stream copy (#2197) -------
JOIN_S = 30.0


def _no_copy(tmp_path: Path, join: float = JOIN_S, repeats: bool = False) -> tuple[str, str]:
    """``(a joined recording whose stream copy could not be made, its first join at ``join``,
    another recording)``, as their verdicts are saved (:func:`cutpoint.tsrepair.refusal`)."""
    joined, other = tmp_path / "rec.ts", tmp_path / "other.ts"
    for path in (joined, other):
        path.write_bytes(b"x")
    verdict = tsrepair.Verdict(1, 40.0, 80.0, True, True).to_json()
    refused = {"from_s": join, "why": "ffmpeg failed: boom", "repeats": repeats}
    cache.save_json(
        cache.source_dir(joined) / tsrepair.TIMELINE_FILE, {**verdict, "refused": refused}
    )
    return str(joined), str(other)


def _plan_no_copy(ordered: list[dict[str, Any]], tmp_path: Path, **kw: Any) -> list[clips.ClipPlan]:
    paths = {m["source"]: Path(m["source"]) for m in ordered}
    kw.setdefault("speech", boundaries.SpeechSettings(enabled=False))
    return clips.plan_clips(
        ordered,
        tmp_path,
        io_paths=paths,
        infos={s: media_info(p, duration=40.0) for s, p in paths.items()},
        tail=TailSettings(enabled=False),
        events=None,
        event_settings=EventTailSettings(enabled=False),
        **kw,
    )


def test_clips_that_reach_the_first_join_of_a_recording_without_its_copy_get_no_plan(
    plan_env, tmp_path, caplog
):
    """#2197: read as it is, such a recording's clips from its first join on would stop short,
    fail as outside it or show a frozen picture. A clip that reaches the join (or starts at it,
    or lies after it, also past the length the file says) is left out, each named in its own
    ``clip_after_join_refused`` warning; one that ends at the join, and another recording's
    clips, are planned."""
    joined, other = _no_copy(tmp_path)
    ordered = [
        _moment("b", joined, 10.0, 20.0, label="before"),
        _moment("e", joined, 24.0, JOIN_S, label="ends_at"),
        _moment("s", joined, JOIN_S, 33.0, label="starts_at"),
        _moment("x", joined, 28.0, 35.0, label="across"),
        _moment("p", joined, 50.0, 60.0, label="past"),  # past the 40 s the file says
        _moment("o", other, 32.0, 36.0, label="other"),
    ]
    with caplog.at_level("WARNING"), jsonout.run("clips") as session:
        plans = _plan_no_copy(ordered, tmp_path)

    assert _names(plans) == {
        "001_before.mp4": (10.0, 20.0),
        "002_ends-at.mp4": (24.0, JOIN_S),
        "006_other.mp4": (32.0, 36.0),
    }
    refused = [w for w in session.warnings if w["code"] == "clip_after_join_refused"]
    assert [w["message"].split(":")[0] for w in refused] == [
        "Refused 003_starts-at.mp4", "Refused 004_across.mp4", "Refused 005_past.mp4"
    ]  # fmt: skip
    assert refused[0]["message"] == (
        "Refused 003_starts-at.mp4: it reaches the first join of rec.ts (at 30.00 s), and no "
        "correct stream copy of that recording could be made (ffmpeg failed: boom), so nothing "
        "from that join on is exported until the copy can be made"
    )
    assert all(w["files"] == [joined] for w in refused)
    assert "Refused 005_past.mp4" in caplog.text


def test_a_nested_drop_and_a_refusal_in_one_run(plan_env, tmp_path):
    """Both drops in one plan: an exact clip's inner moment and a moment after the join."""
    joined, other = _no_copy(tmp_path)
    ordered = [
        _moment("w", other, 5.0, 8.0, label="w", **EXACT),
        _moment("i", other, 6.0, 7.0, label="i"),
        _moment("b", joined, 10.0, 20.0, label="before"),
        _moment("a", joined, 31.0, 35.0, label="after"),
    ]
    with jsonout.run("clips") as session:
        plans = _plan_no_copy(ordered, tmp_path)

    assert list(_names(plans)) == ["001_w.mp4", "003_before.mp4"]
    codes = sorted(w["code"] for w in session.warnings)
    assert codes == ["clip_after_join_refused", "nested_clip_dropped"]


@pytest.mark.parametrize("pad", [0.5, 3.0])
def test_padding_of_a_clip_before_the_first_join_of_a_recording_without_its_copy_stops_there(
    plan_env, tmp_path, pad
):
    """The owner's choice: a moment that ends before the join keeps its clip; its padding stops
    at the join (recorded as its ``max_end``), with no warning; its start padding stays."""
    joined, _ = _no_copy(tmp_path)

    with jsonout.run("clips") as session:
        (plan,) = _plan_no_copy(
            [_moment("a", joined, 20.0, 29.5, label="a")], tmp_path, padding=Padding(2.0, pad)
        )

    assert (plan.start, plan.end) == (18.0, min(29.5 + pad, JOIN_S))
    assert plan.entry["max_end"] == JOIN_S
    assert not session.warnings


def test_the_speech_pass_of_a_clip_before_the_first_join_stops_there(plan_env, tmp_path):
    """An out point inside an utterance (10-14 s here) that runs over the join is not moved past
    it: the clip ends at the join at most, and is exported."""
    joined, _ = _no_copy(tmp_path, join=13.0)

    with jsonout.run("clips") as session:
        (plan,) = _plan_no_copy(
            [_moment("a", joined, 9.0, 12.0, label="a")],
            tmp_path,
            speech=boundaries.SpeechSettings(enabled=True),
        )

    assert plan.end <= 13.0
    assert not session.warnings


# -- import layout (B5) --------------------------------------------------------------
PKG = Path(cutpoint.__file__).resolve().parent


def _module_name(path: Path) -> str:
    rel = path.relative_to(PKG.parent).with_suffix("")
    parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
    return ".".join(parts)


def _import_graph() -> dict[str, set[str]]:
    """``{module: cutpoint modules it imports}``, counting lazy (function-level) imports."""
    graph: dict[str, set[str]] = {}
    for path in PKG.rglob("*.py"):
        name = _module_name(path)
        deps: set[str] = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                if node.module.startswith("cutpoint"):
                    deps.add(node.module)
                    deps.update(f"{node.module}.{a.name}" for a in node.names)
            elif isinstance(node, ast.Import):
                deps.update(a.name for a in node.names if a.name.startswith("cutpoint"))
        graph[name] = deps
    return {m: {d for d in deps if d in graph and d != m} for m, deps in graph.items()}


def test_planning_and_encode_do_not_import_commands():
    graph = _import_graph()
    for low in ("cutpoint.planning", "cutpoint.encode"):
        assert not graph[low] & {"cutpoint.clips", "cutpoint.extend"}, low
    assert "cutpoint.clips" not in graph["cutpoint.extend"]


@pytest.mark.slow
def test_clip_modules_import_on_their_own():
    """Each module imports first, with no cutpoint module loaded (an import cycle fails)."""
    script = (
        "import importlib, sys\n"
        "for m in ('cutpoint.extend', 'cutpoint.clips', 'cutpoint.planning', 'cutpoint.encode'):\n"
        "    for k in [k for k in sys.modules if k == 'cutpoint' or k.startswith('cutpoint.')]:\n"
        "        del sys.modules[k]\n"
        "    importlib.import_module(m)\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=120)


def test_load_segments_keeps_kind_category_and_drops_an_empty_one(tmp_path: Path) -> None:
    video = tmp_path / "a.mp4"
    video.write_bytes(b"")
    seg = tmp_path / "segments.json"
    items = [
        {"source": "a.mp4", "start": 1, "end": 4, "kind": "laughter", "category": "social"},
        {"source": "a.mp4", "start": 5, "end": 8, "kind": ""},
    ]
    seg.write_text(json.dumps(items), encoding="utf-8")
    first, second = clips.load_segments(seg)
    assert (first["kind"], first["category"]) == ("laughter", "social")
    assert "kind" not in second


@pytest.mark.parametrize("preset", ["off", "light"])
def test_manifest_records_compress_peaks_only_where_applied(plan_env, tmp_path, preset):
    run, _ = plan_env
    plans = run([_moment("a", SRC_A, 10.0, 20.0), _moment("b", SRC_B, 5.0, 9.0)])
    results = [clips.RenderResult(tmp_path / p.name, p.end, None, None, None) for p in plans]
    peaks = [",acompressor=x", ""] if preset != "off" else ["", ""]
    for plan, peak in zip(plans, peaks, strict=True):
        plan.peak = peak
    clips.write_manifest(
        tmp_path, tmp_path, plans, results, order="segments", style=get_style("gaming"),
        fmt=OutputFormat(1920, 1080, 30), options=clips.ExportOptions(compress_peaks=preset),
        edges=_edges(False),
    )  # fmt: skip
    doc = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    entries = doc["clips"]
    if preset == "off":
        assert "compress_peaks" not in doc
        assert all("compress_peaks" not in e for e in entries)
    else:
        assert doc["compress_peaks"] == "light"
        assert entries[0]["compress_peaks"] == "light" and "compress_peaks" not in entries[1]


@pytest.mark.parametrize(
    ("extra_a", "extra_b", "on", "tails", "speech"),
    [
        ({}, {}, True, True, True),
        ({}, {}, False, False, False),  # the run turned them off
        ({"smart_tail": False, "speech_aware": False}, {"tail": 2.0, "speech_aware": False},
         True, False, False),
        ({"smart_tail": False}, {"speech_aware": False}, True, True, True),
    ],
)  # fmt: skip
def test_manifest_header_says_whether_smart_tail_and_speech_were_applied(
    plan_env, tmp_path, extra_a, extra_b, on, tails, speech
):
    """The header's ``enabled`` is off when every segment turned the step off ("smart_tail":
    false or a fixed "tail"; "speech_aware": false), not only the run's setting; the clips'
    records are unchanged."""
    run, _ = plan_env
    plans = run(
        [_moment("a", SRC_A, 10.0, 20.0, **extra_a), _moment("b", SRC_B, 5.0, 9.0, **extra_b)]
    )
    results = [clips.RenderResult(tmp_path / p.name, p.end, None, None, None) for p in plans]
    clips.write_manifest(
        tmp_path, tmp_path, plans, results, order="segments", style=get_style("gaming"),
        fmt=OutputFormat(1920, 1080, 30), options=clips.ExportOptions(), edges=_edges(on),
    )  # fmt: skip
    doc = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert doc["smart_tail"]["enabled"] is tails
    assert doc["speech_aware"] == boundaries.SpeechSettings().to_json() | {"enabled": speech}
    a, b = doc["clips"]
    assert ("speech_aware" in a, "speech_aware" in b) == (
        "speech_aware" in extra_a,
        "speech_aware" in extra_b,
    )


# -- a project whose user style was deleted ---------------------------------------------
def _deleted_style_project(home: Path, **extra: Any) -> Path:
    project = home / "projects" / "p"
    src = write(project / "src.mp4")
    hl = {
        "style": "gone",
        "candidates": [
            {
                "id": "h001",
                "source": str(src),
                "start": 0.0,
                "end": 2.0,
                "score": 9.0,
                "duration": 2.0,
                "label": "a",
            }
        ],
        **extra,
    }
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    return project


def _fake_export(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``clips`` run without ffmpeg: probe and the encoder faked, no transcript or audio."""
    monkeypatch.setattr(clips, "probe", media_info)
    install_fake_export(monkeypatch, clips, content=b"n")
    monkeypatch.setattr(clips.sources, "source_words", lambda _src, _lang=None: None)
    monkeypatch.setattr(clips.sources, "audio_window", lambda *a: None)


def test_clips_of_a_deleted_user_style_use_its_recorded_base(home, monkeypatch):
    """The style is gone from the library: clips reads the base the file records (its playback
    order and tails), and does not rewrite highlights.json."""
    project = _deleted_style_project(home, style_base="commentary")
    before = (project / "highlights.json").read_bytes()
    _fake_export(monkeypatch)
    clips.export_clips(
        project, selection=clips.Selection(top=1), options=clips.ExportOptions(speech_aware=False)
    )
    doc = json.loads((project / "clips" / "manifest.json").read_text(encoding="utf-8"))
    base = get_style("commentary")
    assert doc["order"] == base.default_order == "chronological"
    assert doc["smart_tail"]["style"] == "commentary"
    assert doc["smart_tail"]["tail_min"] == base.tail_min
    assert (project / "highlights.json").read_bytes() == before


def test_clips_of_a_deleted_user_style_without_a_recorded_base_is_a_clear_error(
    home, monkeypatch, capsys, caplog
):
    """An older file (no style_base): one ERROR line, exit 1, nothing exported."""
    from cutpoint import cli  # noqa: PLC0415

    project = _deleted_style_project(home)
    _fake_export(monkeypatch)
    code = cli.main(["clips", str(project), "--top", "1"])
    assert code == 1
    [error] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert "'gone' of this analysis is not in the style library" in error.getMessage()
    assert "run 'cutpoint analyze' again with another --style" in error.getMessage()
    assert error.exc_info is None
    assert not (project / "clips").exists()


def test_select_moments_max_total_takes_a_candidate_without_duration(tmp_path):
    """A101: the span gives the length, as without --max-total."""
    cands = [
        {"id": "a", "source": "a.mp4", "score": 2, "start": 0.0, "end": 10.0},
        {"id": "b", "source": "a.mp4", "score": 1, "start": 20.0, "end": 45.0},
    ]
    chosen, _ = select_moments(_project(tmp_path, cands), top=2, max_total=30)
    assert [c["id"] for c in chosen] == ["a"]


def test_manifest_parts_rejects_other_shapes():
    fmt = {"width": 1, "height": 1, "fps": 30}
    assert manifest_parts({"format": fmt, "clips": [{"file": "a.mp4"}]}, need_format=True) == (
        fmt,
        [{"file": "a.mp4"}],
    )
    assert manifest_parts({"clips": []}) == ({}, [])
    for bad in ([], {"clips": {}}, {"clips": [{"x": 1}]}, {"format": 5, "clips": []}):
        with pytest.raises(ValueError, match="not a clips manifest"):
            manifest_parts(bad)
    with pytest.raises(ValueError, match="not a clips manifest"):
        manifest_parts({"clips": []}, need_format=True)
    ranged = {"clips": [{"file": "a.mp4", "source": "s", "start": 1, "end": 2.5}]}
    assert manifest_parts(ranged, need_range=True)[1] == ranged["clips"]
    for entry in ({"file": "a.mp4"}, {"file": "a.mp4", "source": "s", "start": 1}):
        with pytest.raises(ValueError, match=r"m\.json is not a clips manifest"):
            manifest_parts({"clips": [entry]}, need_range=True, path=Path("m.json"))


def test_speech_pass_drops_a_clip_inside_a_longer_one(speech_env, caplog):
    """A102: nested picks of one source keep the outer clip whole and warn."""
    project, _ = speech_env
    plans = [_plan("long.mp4", 10.0, 40.0), _plan("inner.mp4", 12.0, 16.0)]
    plans[0].keep, plans[1].keep = (12.0, 38.0), (13.0, 15.0)
    with caplog.at_level("WARNING"):
        speech_pass(plans, boundaries.SpeechSettings(), project, fit_end=lambda e: True)
    assert [p.name for p in plans] == ["long.mp4"]
    assert plans[0].start <= 10.0 and plans[0].end >= 40.0
    assert "inner.mp4" in caplog.text and "long.mp4" in caplog.text


def test_partly_overlapping_clips_are_still_cut_apart():
    a = boundaries.ClipBounds("a", "k", 10.0, 20.0, 12.0, 18.0, 0.0, 100.0, None)
    b = boundaries.ClipBounds("b", "k", 16.0, 30.0, 18.0, 28.0, 0.0, 100.0, None)
    assert boundaries.separate([a, b]) == []
    assert a.end == b.start and 10.0 < a.end < 30.0


def test_export_clips_takes_a_list_shaped_highlights_file(tmp_path):
    """A229: no AttributeError on the .get of a list."""
    project = tmp_path / "proj"
    write(project / "highlights.json", "[1]")
    with pytest.raises(Exception) as err:  # whatever it says, not a traceback of .get
        clips.export_clips(project)
    assert not isinstance(err.value, AttributeError)


# -- replace_plan / warn_kept: what clips --force and extend may replace -----------------
# Each edge case runs once as clips (no clip_sources) and once as extend (clip_sources: every
# source of the clips folder's manifest); both must give the same plan.
MODES = {"clips": lambda _keys: None, "extend": lambda keys: keys}


def _clips_folder(tmp_path: Path, listed: list[dict[str, Any]] | None) -> Path:
    out = tmp_path / "clips"
    out.mkdir()
    if listed is not None:
        manifest = {"generator": planning.MANIFEST_GENERATOR, "clips": listed}
        write(out / "manifest.json", json.dumps(manifest))
    return out


def _keys(*paths: Path) -> set[Any]:
    return folders.source_keys((str(p), p, []) for p in paths)


@pytest.mark.parametrize("mode", MODES)
def test_replace_plan_replaces_only_what_an_earlier_run_made(tmp_path, mode):
    out = _clips_folder(
        tmp_path,
        [{"file": "001_a.mp4", "srt": "001_a.srt"}, {"file": "002_b.mp4", "srt": "002_b.srt"}],
    )
    for n in ("001_a.mp4", "001_a.srt", "002_b.mp4", "050_mine.mp4", "050_mine.srt", "notes.txt"):
        write(out / n, n)
    stamp_manifest(out)
    write(out / ".003_c.part.mp4", "a leftover of a hard-killed run, or the user's")
    write(out / "003_c.srt", "the user's")
    src = write(tmp_path / "footage.mp4", "source")
    plan = planning.replace_plan(
        out, ["001_a.mp4", "003_c.mp4"], _keys(src), clip_sources=MODES[mode](_keys(src))
    )
    # 002_b is not written again: the new manifest.json no longer lists it, so it goes too
    assert sorted(plan.replace) == ["001_a.mp4", "001_a.srt", "002_b.mp4"]
    assert plan.kept == ["050_mine.mp4"] and plan.kept_sources == []
    assert plan.had_manifest is True and plan.renamed == {}
    assert plan.protected_srts == {config.path_key("003_c.srt", out)}


@pytest.mark.parametrize("mode", MODES)
def test_replace_plan_never_replaces_a_source_in_the_folder(tmp_path, mode):
    out = _clips_folder(tmp_path, [{"file": "001_a.mp4"}, {"file": "002_b.mp4"}])
    listed_src = write(out / "002_b.mp4", "a listed clip used as a source")
    src = write(out / "footage.mp4", "source")
    write(out / "001_a.mp4", "old")
    stamp_manifest(out)
    keys = _keys(src, listed_src)
    plan = planning.replace_plan(out, ["001_a.mp4"], keys, clip_sources=MODES[mode](keys))
    assert plan.replace == ["001_a.mp4"]
    assert plan.kept_sources == ["002_b.mp4", "footage.mp4"] and plan.kept == []
    with pytest.raises(ValueError, match="reads it as a source"):
        planning.replace_plan(out, ["footage.mp4"], keys, clip_sources=MODES[mode](keys))


@pytest.mark.parametrize("mode", MODES)
def test_replace_plan_names_a_clip_renamed_during_review(tmp_path, mode):
    out = _clips_folder(tmp_path, [{"file": "001_a.mp4", "size": 7}])
    write(out / "099_mine.mp4", "renamed")  # 7 bytes, and 001_a.mp4 is gone
    stamp_manifest(out)
    plan = planning.replace_plan(out, ["001_b.mp4"], set(), clip_sources=MODES[mode](set()))
    assert plan.kept == ["099_mine.mp4"] and plan.renamed == {"099_mine.mp4": "001_a.mp4"}


@pytest.mark.parametrize("mode", MODES)
def test_replace_plan_stops_before_replacing_what_cutpoint_did_not_make(tmp_path, mode):
    out = _clips_folder(tmp_path, [{"file": "001_a.mp4"}])
    write(out / "002_mine.mp4", "added by hand")
    stamp_manifest(out)
    clip_sources = MODES[mode](set())
    with pytest.raises(FileExistsError, match=r"Cannot replace 002_mine.mp4 .*so it is yours"):
        planning.replace_plan(out, ["002_mine.mp4"], set(), clip_sources=clip_sources)
    write(out / "manifest.json", json.dumps({"generator": "another tool", "clips": []}))
    with pytest.raises(FileExistsError, match="Cutpoint cannot tell that they are its own"):
        planning.replace_plan(out, ["001_a.mp4"], set(), clip_sources=clip_sources)


@pytest.mark.parametrize("mode", MODES)
def test_replace_plan_without_a_manifest_keeps_all(tmp_path, mode, caplog):
    out = _clips_folder(tmp_path, None)
    for n in ("001_a.mp4", "001_a.srt", "002_b.srt"):
        write(out / n, n)
    write(out / ".001_a.part.mp4", "leftover")
    clip_sources = MODES[mode](set())
    plan = planning.replace_plan(out, ["002_b.mp4"], set(), clip_sources=clip_sources)
    assert plan.replace == [] and plan.kept == ["001_a.mp4"]
    assert plan.had_manifest is False
    assert plan.protected_srts == {config.path_key("002_b.srt", out)}
    assert "has no readable manifest.json" in caplog.text
    with pytest.raises(FileExistsError, match=r"Cannot replace 001_a.mp4 .*so it is yours"):
        planning.replace_plan(out, ["001_a.mp4"], set(), clip_sources=clip_sources)


@pytest.mark.parametrize("mode", MODES)
def test_replace_plan_of_a_missing_folder_is_empty(tmp_path, mode):
    plan = planning.replace_plan(
        tmp_path / "new", ["001_a.mp4"], set(), clip_sources=MODES[mode](set())
    )
    assert plan == planning.ReplacePlan([], [], [], True, set(), {})


def test_replace_plan_names_a_source_of_the_clips_as_one_only_in_extend(tmp_path):
    """extend: a source of a clip it does not re-export is named as a kept source; not read
    this run, it is protected no further than clips --force protects it."""
    out = _clips_folder(tmp_path, [{"file": "001_a.mp4"}])
    other = write(out / "other.mp4", "source of a clip not re-exported")
    stamp_manifest(out)
    as_clips = planning.replace_plan(out, ["001_a.mp4"], set())
    assert as_clips.kept == ["other.mp4"] and as_clips.kept_sources == []
    as_extend = planning.replace_plan(out, ["001_a.mp4"], set(), clip_sources=_keys(other))
    assert as_extend.kept == [] and as_extend.kept_sources == ["other.mp4"]


def test_warn_kept_warns_kept_sources_and_kept_clips(tmp_path, caplog, capsys):
    out = tmp_path / "clips"
    plan = planning.ReplacePlan(
        [], ["footage.mp4"], ["099_mine.mp4"], True, set(), {"099_mine.mp4": "001_a.mp4"}
    )
    with caplog.at_level(logging.WARNING), jsonout.run("clips") as result:
        planning.warn_kept(out, plan, "a source of these clips is never replaced;")
    hint = "assemble includes them, so move them out if they are not part of the edit"
    sources_msg = (
        f"Kept footage.mp4 in {out.absolute()}: a source of these clips is never replaced; {hint}"
    )
    clips_msg = (
        f"Kept 099_mine.mp4 in {out.absolute()}: Cutpoint exported 099_mine.mp4 as 001_a.mp4 "
        f"(renamed during review); {hint}"
    )
    assert caplog.messages == [sources_msg, clips_msg]
    assert result.envelope()["warnings"] == [
        {"code": "kept_sources", "message": sources_msg, "files": [str(out / "footage.mp4")]},
        {"code": "kept_clips", "message": clips_msg, "files": [str(out / "099_mine.mp4")]},
    ]
    caplog.clear()
    planning.warn_kept(out, planning.ReplacePlan([], [], [], True, set(), {}), "unused")
    assert caplog.messages == []


@pytest.mark.parametrize("join", [30.0, 40.0], ids=["exact clip refused", "exact clip kept"])
def test_a_refused_exact_clip_does_not_swallow_the_moment_inside_it(plan_env, tmp_path, join):
    """#2197: an exact clip 25-35 s that reaches the join (30 s) is refused, so the plain moment
    26-28 s inside it, which reaches no join, is exported: before, it was dropped as nested
    first and its footage was in neither clip. Under an exact clip that is kept (join 40 s), it
    is still dropped as nested."""
    joined, _ = _no_copy(tmp_path, join=join)
    ordered = [
        _moment("x", joined, 25.0, 35.0, label="exact", **EXACT),
        _moment("p", joined, 26.0, 28.0, label="plain"),
    ]
    with jsonout.run("clips") as session:
        plans = _plan_no_copy(ordered, tmp_path)

    codes = [w["code"] for w in session.warnings]
    if join == 30.0:
        assert _names(plans) == {"002_plain.mp4": (26.0, 28.0)}
        assert codes == ["clip_after_join_refused"]
    else:
        assert list(_names(plans)) == ["001_exact.mp4"]
        assert codes == ["nested_clip_dropped"]


def test_the_last_check_refuses_a_planned_clip_that_still_reaches_the_join(plan_env, tmp_path):
    """The guard after planning: the tails, padding and speech pass stop at the join, so no plan
    should end past it; one built so (the guard reached directly) is refused with its warning,
    not exported or dropped unsaid."""
    joined, _ = _no_copy(tmp_path)
    (plan,) = _plan_no_copy([_moment("a", joined, 20.0, 29.0, label="a")], tmp_path)
    late = replace(plan, name="002_late.mp4", end=JOIN_S + 0.1)
    plans, gone = [plan, late], {}
    refusal = tsrepair.refusal(Path(joined))
    assert refusal is not None

    with jsonout.run("clips") as session:
        clips._refuse_past_join(plans, {joined: refusal}, gone)

    assert [p.name for p in plans] == [plan.name]
    assert gone == {"002_late.mp4": joined}
    assert [w["message"].split(":")[0] for w in session.warnings] == ["Refused 002_late.mp4"]


@pytest.mark.parametrize("again_at", [0.0, 8.0], ids=["starts over", "back to 8 s"])
def test_after_a_jump_back_clips_are_refused_from_the_first_time_that_occurs_again(
    plan_env, tmp_path, again_at
):
    """W1 (#2197): after a jump back a seek can land after the join, so clips are refused from
    the earliest time that occurs again: all of them when the times start over, else those that
    reach that time (8 s here; the join is later); one ending before it is planned."""
    joined, _ = _no_copy(tmp_path, join=again_at, repeats=True)
    ordered = [_moment("a", joined, 2.0, 6.0, label="a"), _moment("b", joined, 7.0, 9.0, label="b")]

    with jsonout.run("clips") as session:
        if not again_at:
            with pytest.raises(ValueError, match="No clip could be exported: all 2 clip"):
                _plan_no_copy(ordered, tmp_path)
        else:
            plans = _plan_no_copy(ordered, tmp_path)
            assert _names(plans) == {"001_a.mp4": (2.0, 6.0)}

    messages = [w["message"] for w in session.warnings if w["code"] == "clip_after_join_refused"]
    if not again_at:
        assert all("the timestamps of rec.ts start over at its first join" in m for m in messages)
        assert len(messages) == 2
    else:
        assert messages == [
            "Refused 002_b.mp4: it reaches 8.00 s of rec.ts, whose timestamps from there on occur "
            "again after its first join, and no correct stream copy of that recording could be "
            "made (ffmpeg failed: boom), so nothing from there on is exported until the copy can "
            "be made"
        ]
