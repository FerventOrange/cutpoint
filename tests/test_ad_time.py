"""Ad time in highlight candidates (#1862, ``cutpoint.events.ad_time``): moments in an ad read
are trimmed or dropped from the automatic picks, and the marks are undone and made again on
every re-rank."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import StubTranscriber, write
from cutpoint import boundaries, cache, clips, planning
from cutpoint.ad_mark import is_ad_dropped
from cutpoint.events import dialogue, scoring
from cutpoint.events.ad_time import mark_ad_time, restore_ad_trim
from cutpoint.planning import Padding
from cutpoint.styles import get_style
from cutpoint.tail import TailSettings
from planning_helpers import SRC_A

SRC = "/footage/rec.mp4"


def cand(start: float, end: float, src: str = SRC, **more: Any) -> dict[str, Any]:
    return {
        "id": f"h{int(start):03d}",
        "source": src,
        "start": start,
        "end": end,
        "duration": round(end - start, 3),
        "score": 40.0,
        "transcript": "old words",
        **more,
    }


def ad(start: float, end: float, reason: str = "a paid read for Brand X", src: str = SRC):
    return {
        "source": src, "start": start, "end": end, "kind": "text", "type": "ad",
        "confidence": None, "label": "ad", "title": "", "description": reason,
    }  # fmt: skip


def hl_of(*cands: dict[str, Any], style: str = "gaming") -> dict[str, Any]:
    return {"style": style, "settings": {}, "candidates": list(cands)}


def ev_of(*rows: dict[str, Any]) -> dict[str, Any]:
    return {"sources": [SRC], "events": list(rows)}


@pytest.mark.parametrize(
    ("style", "span", "ads", "status", "kept"),
    [
        ("gaming", (10, 40), [(0, 15)], "trimmed", (15, 40)),  # over the start
        ("gaming", (10, 40), [(35, 60)], "trimmed", (10, 35)),  # over the end
        ("gaming", (10, 40), [(10.5, 21)], "trimmed", (21, 40)),  # 0.5 s in: the rest is longer
        ("gaming", (10, 40), [(0, 15), (35, 60)], "trimmed", (15, 35)),  # both edges: the middle
        ("gaming", (10, 60), [(15, 25), (32, 42)], "trimmed", (42, 60)),  # two inside: beside
        ("gaming", (10, 60), [(12, 22), (45, 58)], "trimmed", (22, 45)),  # two inside: between
        ("gaming", (10, 40), [(0, 25)], "dropped", (10, 40)),  # half of it: dropped
        ("commentary", (10, 40), [(0, 22)], "dropped", (10, 40)),  # 18 s left, under 20
        ("gaming", (10, 40), [(15, 25)], "trimmed", (25, 40)),  # middle: the later side
        ("gaming", (10, 40), [(28, 38)], "trimmed", (10, 28)),  # middle: the earlier side
        ("commentary", (0, 40), [(12, 28)], "dropped", (0, 40)),  # 12 s each side, under 20
    ],
    ids=[
        "edge-start",
        "edge-end",
        "just-after-start",
        "both-edges",
        "two-inside-beside",
        "two-inside-between",
        "drop-at-share",
        "trim-under-min-len",
        "middle-later",
        "middle-earlier",
        "middle-both-short",
    ],
)
def test_a_moment_in_an_ad_is_trimmed_or_dropped(style, span, ads, status, kept) -> None:
    c = cand(*span)
    hl = hl_of(c, style=style)
    assert mark_ad_time(hl, ev_of(*(ad(a, b) for a, b in ads))) == 1
    assert (c["ad_status"], c["start"], c["end"]) == (status, *kept)
    assert c["duration"] == round(kept[1] - kept[0], 3)
    assert 0 < c["ad_share"] <= 1 and c["ad_spans"][0]["reason"] == "a paid read for Brand X"
    assert is_ad_dropped(c) == (status == "dropped")
    if status == "trimmed":
        assert c["ad_trimmed_from"] == {
            "start": span[0], "end": span[1], "transcript": "old words", "transcript_unsure": None,
        }  # fmt: skip
    else:
        assert "ad_trimmed_from" not in c
    # F1: a trimmed edge at an ad is a bound equal to it, so no extension goes back into the ad
    held = {"min_start": kept[0]} if status == "trimmed" and kept[0] > span[0] else {}
    if status == "trimmed" and kept[1] < span[1]:
        held["max_end"] = kept[1]
    assert {k: c[k] for k in ("min_start", "max_end") if k in c} == held
    assert len(hl["candidates"]) == 1  # never deleted


@pytest.mark.parametrize(
    ("extra", "status"),
    [
        ({"style": "gone", "style_base": "commentary"}, "dropped"),  # the base's 20 s: 18 left
        ({"style": "gone"}, "trimmed"),  # no base: the shortest built-in floor
    ],
    ids=["recorded-base", "no-base"],
)
def test_a_deleted_style_trims_as_its_base_else_the_shortest_floor(extra, status) -> None:
    """D3: a style no longer in the library: its recorded ``style_base``; without one, the
    smallest ``min_len`` of the built-in styles, never a refused trim."""
    c = cand(10, 40)
    hl = {"settings": {}, "candidates": [c], **extra}
    mark_ad_time(hl, ev_of(ad(0, 22)))
    assert c["ad_status"] == status


@pytest.mark.parametrize(
    "more",
    [{"must_include": True}, {"crash": True, "crash_forced": True}, {"pool": "visual"}],
    ids=["must-include", "crash-forced", "visual-pool"],
)
def test_a_forced_or_pool_moment_is_only_marked(more) -> None:
    c = cand(10, 40, **more)
    before = copy.deepcopy(c)
    assert mark_ad_time(hl_of(c), ev_of(ad(0, 25))) == 0
    assert c.pop("ad_share") == 0.5 and c.pop("ad_spans") == [
        {"start": 0, "end": 25, "reason": "a paid read for Brand X"}
    ]
    assert c == before


def test_without_ad_rows_nothing_changes() -> None:
    """Acceptance (a) at the rule: no ad row, other rows, a short row or other sources."""
    hl = hl_of(cand(10, 40), cand(50, 70))
    before = copy.deepcopy(hl)
    rows = [{"source": SRC, "start": 0, "end": 60, "kind": "text", "type": "dialogue"},
            ad(10, 15), ad(0, 100, src="/footage/other.mp4")]  # fmt: skip
    assert mark_ad_time(hl, {"sources": [SRC], "events": rows}) == 0
    assert mark_ad_time(hl, None) == 0 and hl == before


def test_the_marks_do_not_depend_on_the_order_of_the_rows() -> None:
    """Acceptance (c); overlapping rows count their seconds once."""
    rows = [ad(0, 12, "a"), ad(5, 18, "b"), ad(62, 75, "c"), ad(36, 46, "d")]
    one, two = hl_of(cand(10, 40), cand(50, 70)), hl_of(cand(10, 40), cand(50, 70))
    mark_ad_time(one, ev_of(*rows))
    mark_ad_time(two, ev_of(*reversed(rows)))
    assert one == two
    assert [(c["ad_status"], c["start"], c["end"]) for c in one["candidates"]] == [
        ("trimmed", 18, 36), ("trimmed", 50, 62),
    ]  # fmt: skip
    assert one["candidates"][0]["ad_share"] == 0.4  # 8 + 4 of 30 s


def test_restore_then_mark_again_gives_the_same_result() -> None:
    """The bounds a trim adds go with it, and a bound the moment had comes back as it was."""
    rows = ev_of(ad(0, 15), ad(45, 60))
    hl = hl_of(cand(10, 40, transcript_unsure=[[0, 0.2]], max_end=41.5), cand(42, 50))
    untouched = copy.deepcopy(hl)
    mark_ad_time(hl, rows)
    marked = copy.deepcopy(hl)
    assert (marked["candidates"][0]["min_start"], marked["candidates"][0]["max_end"]) == (15, 41.5)
    assert restore_ad_trim(hl["candidates"]) == 1
    assert hl == untouched
    mark_ad_time(hl, rows)
    assert hl == marked


def test_a_widened_dialogue_moment_is_trimmed_and_restored() -> None:
    """The ad is cut from the widened span (the style's min_len), and undoing the ad trim, then
    the widening, gives the moment's own span back."""
    widened = cand(5, 60, widened_from={"start": 20, "end": 30, "transcript": "own words"})
    hl = hl_of(widened)
    mark_ad_time(hl, ev_of(ad(0, 25)))
    assert (widened["ad_status"], widened["start"], widened["end"]) == ("trimmed", 25, 60)
    restore_ad_trim(hl["candidates"])
    scoring.restore_widened(hl["candidates"])
    assert (widened["start"], widened["end"], widened["transcript"]) == (20, 30, "own words")
    assert not any(k.startswith("ad_") for k in widened)


def _row(start: float, end: float, **more: Any) -> dict[str, Any]:
    return {"id": "r", "source": SRC, "start": start, "end": end, "label": "m", **more}


@pytest.mark.parametrize(
    ("row", "got"),
    [
        (_row(40, 65), {"max_end": 65}),  # added after the trim: held at the ad
        (_row(40, 80), {"end": 65, "max_end": 65, "ad_cut": True}),  # saved before: follows
        (_row(40, 80, sticky_end=True), {}),  # its edge at the ad was dragged: as saved
        # a plain edge in the ad (a roll would be sticky): Cutpoint's, so the trim wins
        (_row(40, 70), {"end": 65, "max_end": 65, "ad_cut": True}),
        (_row(40, 70, sticky_end=True), {}),  # that edge rolled into the ad: the user's wins
        (_row(40, 70, exact=True), {}),  # an exact edge in the ad: as saved
        # a plain edge past the ad (the row covers it): the longer side is cut at the bound too
        (_row(40, 100), {"end": 65, "max_end": 65, "ad_cut": True}),
        (_row(40, 100, sticky_end=True), {}),  # dragged past the ad: kept
        (_row(40, 100, exact=True), {}),  # exact past the ad: kept
        (_row(70, 75), {}),  # wholly in the ad: nothing would be left, as saved
        (_row(40.0004, 80.0004), {"end": 65, "max_end": 65, "ad_cut": True}),  # 3 decimals
        (_row(40, 80, sticky_start=True), {"end": 65, "max_end": 65, "ad_cut": True}),
        (_row(40, 80, exact=True), {}),  # a word splice: its own edges
        # the smart edges toggle moves no edge: the row still follows the trim (review F1)
        (
            _row(40, 80, smart_tail=False, speech_aware=False),
            {"end": 65, "max_end": 65, "ad_cut": True},
        ),
        (_row(40, 65, max_end=64.0), {"max_end": 64.0}),  # a tighter bound of its own stays
    ],
    ids=[
        "after-trim",
        "saved-before",
        "ad-edge-dragged",
        "plain-edge-in-ad",
        "ad-edge-rolled",
        "exact-edge-in-ad",
        "plain-edge-past-ad",
        "sticky-edge-past-ad",
        "exact-edge-past-ad",
        "wholly-in-ad",
        "rounded",
        "other-edge-dragged",
        "exact",
        "smart-edges-off",
        "tighter-own",
    ],
)
def test_a_sequence_row_of_a_trimmed_moment_is_held_out_of_its_ad(row, got) -> None:
    """#1862: a row of a trimmed moment gets the bound at its ad; an untouched edge of a row
    saved before the trim follows it, and so does a plain edge in the ad; an edge the user made
    (sticky, exact) stays, and a bound it lies past is left out (no error)."""
    from cutpoint.ad_mark import ad_bounds, ad_row_warnings, ad_rows_by_id  # noqa: PLC0415

    c = cand(40, 80)
    mark_ad_time(hl_of(c), ev_of(ad(65, 90)))
    by_id = ad_rows_by_id([c, {**cand(0, 9), "ad_status": "dropped"}], lambda *s: repr(s))
    assert set(by_id) == {repr((SRC, 40.0, 65.0)), repr((SRC, 40.0, 80.0)), repr((SRC, 0.0, 9.0))}
    row["id"] = repr((SRC, 40.0, 80.0) if row["end"] != 65 else (SRC, 40.0, 65.0))
    assert ad_bounds(row, by_id) == got
    planned = [{**row, **ad_bounds(row, by_id)}]
    warned = [code for code, _ in ad_row_warnings([row], planned, by_id)]
    assert warned == (["ad_cut_in_sequence"] if got.get("ad_cut") else [])
    dropped = _row(0, 9, id=repr((SRC, 0.0, 9.0)))  # a moment dropped as an ad: as saved
    assert ad_bounds(dropped, by_id) == {}
    assert [w[0] for w in ad_row_warnings([dropped], [dropped], by_id)] == ["ad_in_pick"]
    assert ad_bounds(row, ad_rows_by_id([cand(40, 80)], lambda *s: repr(s))) == {}  # no ad


@pytest.mark.parametrize(
    ("row", "got"),
    [
        (_row(50, 80), {"min_start": 50}),  # added as trimmed: held at the ad
        (_row(40, 80), {"start": 50, "min_start": 50, "ad_cut": True}),  # saved before: follows
        (_row(45, 80), {"start": 50, "min_start": 50, "ad_cut": True}),  # plain, in the ad
        (_row(45, 80, sticky_start=True), {}),  # dragged or trimmed into the ad: as saved
        (_row(45, 80, exact=True), {}),  # cut where asked: as saved
        (_row(42, 47), {}),  # wholly in the ad: nothing would be left, as saved
        # the row covers the whole ad: a plain start is cut at the bound, a sticky one is kept
        (_row(20, 80), {"start": 50, "min_start": 50, "ad_cut": True}),
        (_row(20, 80, sticky_start=True), {}),
    ],
    ids=[
        "after-trim",
        "saved-before",
        "plain-in-ad",
        "sticky",
        "exact",
        "wholly-in-ad",
        "plain-past-ad",
        "sticky-past-ad",
    ],
)
def test_a_plain_start_in_the_ad_before_a_trimmed_moment_follows_the_trim(row, got) -> None:
    """#1862, the start's side: a row of the moment 40-80 trimmed to 50-80 by an ad at 30-50,
    by the moment's id now (an ``add`` of it); a plain start in the ad is Cutpoint's (an add's
    edge moved out of a dialogue stretch, or asked there without ``exact``): the trim wins."""
    from cutpoint.ad_mark import ad_bounds, ad_row_warnings, ad_rows_by_id  # noqa: PLC0415

    c = cand(40, 80)
    mark_ad_time(hl_of(c), ev_of(ad(30, 50)))
    assert (c["start"], c["min_start"], "max_end" in c) == (50, 50, False)
    by_id = ad_rows_by_id([c], lambda *s: repr(s))
    row["id"] = repr((SRC, 40.0, 80.0) if row["start"] == 40 else (SRC, 50.0, 80.0))
    assert ad_bounds(row, by_id) == got
    planned = [{**row, **ad_bounds(row, by_id)}]
    warned = [code for code, _ in ad_row_warnings([row], planned, by_id)]
    assert warned == (["ad_cut_in_sequence"] if got.get("ad_cut") else [])
    assert ad_bounds(row, {}) == {}  # no ad marks: nothing laid over the row


def test_the_real_path_of_a_source_is_resolved_once_per_plan(monkeypatch) -> None:
    """Review F4 (#1862): a piece of no moment's id is matched by its source's real path, which
    goes to the disk on Windows; many rows of one source ask it once."""
    import os  # noqa: PLC0415

    from cutpoint.ad_mark import ad_bounds, ad_rows_by_id  # noqa: PLC0415

    c = cand(40, 80)
    mark_ad_time(hl_of(c), ev_of(ad(65, 90)))
    calls: list[str] = []
    real = os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda p: calls.append(str(p)) or real(p))
    by_id = ad_rows_by_id([c], lambda *s: repr(s))
    rows = [_row(40 + i * 0.01, 70 + i * 0.01, id=f"r{i}") for i in range(50)]
    got = [ad_bounds(r, by_id) for r in rows]
    assert calls == [str(SRC)]
    assert all(g == {"end": 65, "max_end": 65, "ad_cut": True} for g in got)


def test_a_row_at_a_span_another_moment_has_now_is_that_moment_s() -> None:
    """Review F2 (#1862): a moment trimmed from 100-140 beside a must-include moment at 100-140:
    a row at 100-140 is the must-include one's, never moved by the other's trim."""
    from cutpoint.ad_mark import ad_bounds, ad_rows_by_id  # noqa: PLC0415

    trimmed, forced = cand(100, 140), cand(100, 140, must_include=True)
    mark_ad_time(hl_of(trimmed, forced), ev_of(ad(125, 160)))
    assert (trimmed["ad_status"], "ad_status" in forced) == ("trimmed", False)
    for cands in ([trimmed, forced], [forced, trimmed]):
        by_id = ad_rows_by_id(cands, lambda *s: repr(s))
        row = _row(100, 140, id=repr((SRC, 100.0, 140.0)))
        assert ad_bounds(row, by_id) == {}
        assert by_id[repr((SRC, 100.0, 125.0))] is trimmed  # a row added after the trim: held
    assert ad_rows_by_id([cand(10, 20)], lambda *s: pytest.fail("no ad mark: no id")) == {}


SPEECH_ON = {"tail": TailSettings(), "speech": boundaries.SpeechSettings()}


@pytest.mark.parametrize(
    ("span", "ad_at", "kw", "edges"),
    [
        ((40, 80), (65, 90), {"padding": Padding(4.0, 4.0)}, (36, 65)),
        ((0, 20), (12, 30), SPEECH_ON, None),  # speech 10-14 runs on into the read
        ((30, 60), (20, 40), {"padding": Padding(4.0, 4.0)}, (40, 64)),
    ],
    ids=["extend-into-ad-after", "smart-tail-and-speech-into-ad", "lead-in-into-ad-before"],
)
def test_a_trimmed_moment_never_grows_back_into_its_ad(
    plan_env, monkeypatch, tmp_path, span, ad_at, kw, edges
) -> None:
    """F1 (#1862): a trimmed moment's export (padding, the smart tail, the speech pass), its
    manifest entry and ``extend`` of it stayed out of the ad only while they did not extend it;
    with ``--extend 4`` the moment 40-80 with an ad at 65 exported 65-69 of the ad."""
    run, _ = plan_env

    def audio(src, info, t0, t1):  # a quiet room: the tail ends where speech does
        return np.full(int((t1 - t0) * 16000), 1e-4, dtype=np.float32), t0

    monkeypatch.setattr(planning.sources, "audio_window", audio)
    c = cand(*span, src=SRC_A)
    mark_ad_time(hl_of(c), {"sources": [SRC_A], "events": [ad(*ad_at, src=SRC_A)]})
    assert c["ad_status"] == "trimmed"
    (plan,) = run([c], **kw)
    if edges is not None:
        assert (plan.start, plan.end) == edges
    assert not (ad_at[0] < plan.end and plan.start < ad_at[1])  # no second of the ad
    entry = clips._entry(plan, clips.RenderResult(tmp_path / "x.mp4", plan.end), 0.0)
    more = Padding(9.0, 9.0)
    start, end, _ = planning.pad(plan.src, plan.info, entry["start"], entry["end"], more, entry)
    assert not (ad_at[0] < end and start < ad_at[1])  # extend <clips_dir> reads the manifest
    video = tmp_path / "a.mp4"
    video.touch()
    bounds = {k: c[k] for k in ("min_start", "max_end") if k in c}
    row = {"source": str(video), "start": c["start"], "end": c["end"], **bounds}
    assert clips.segment_moments([row], tmp_path)[0]["start"] == c["start"]  # a row passes


def analyse(tmp_path, monkeypatch) -> tuple[Path, Callable[[], dict[str, Any]]]:
    """A project of one recording with three moments, and an analysis of it (no model, no
    layers) that returns its highlights.json."""
    from cutpoint import analyze  # noqa: PLC0415
    from cutpoint.events import pipeline  # noqa: PLC0415
    from cutpoint.ffmpeg_utils import MediaInfo  # noqa: PLC0415

    video = write(tmp_path / "videos" / "a.mp4")
    proj = tmp_path / "proj"

    def fake_analyze_source(src, style, tr, use_scenes, max_cand, timings, **kw):
        info = MediaInfo(
            src, 100.0, 100.0, 640, 360, Fraction(30), "yuv420p", "h264", 0, None, None, None
        )
        cands = [
            analyze.Candidate(src, a, b, a + 2, 1.0, {"loudness": 1.0}, score=score)
            for a, b, score in ((10.0, 20.0, 50.0), (30.0, 50.0, 40.0), (60.0, 72.0, 30.0))
        ]
        return analyze.SourceResult(src, info, 0.0, 100.0, cands, [], None)

    monkeypatch.setattr(analyze, "Transcriber", StubTranscriber)
    monkeypatch.setattr(analyze, "analyze_source", fake_analyze_source)
    monkeypatch.setattr(analyze, "plan_layers", lambda *a: analyze.LayerPlan())
    monkeypatch.setattr(pipeline, "run_events", lambda *a, **k: pytest.fail("no layers"))

    def run() -> dict[str, Any]:
        analyze.analyze(video, get_style("gaming"), proj, vision=False, use_scenes=False)
        return json.loads((proj / "highlights.json").read_text(encoding="utf-8"))

    return proj, run


def spans(hl: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [(c["id"], c["start"], c["end"], c.get("ad_status")) for c in hl["candidates"]]


def test_a_moment_keeps_its_id_when_ads_are_found_in_it(tmp_path, home, monkeypatch) -> None:
    """Step 2: analysed without ad rows, then with: the trimmed and the dropped moment keep
    their ids (the dropped one listed last), and so on every later run, the events re-rank
    too; ``last_candidate_id`` does not go down; events.json is only read (acceptance f)."""
    proj, run = analyse(tmp_path, monkeypatch)
    before = run()
    assert spans(before) == [
        ("h001", 10, 20, None), ("h002", 30, 50, None), ("h003", 60, 72, None),
    ]  # fmt: skip
    src = before["candidates"][0]["source"]
    rows = [ad(25, 38, src=src), ad(55, 80, src=src)]
    events = proj / "events.json"
    write(events, json.dumps({"sources": [src], "events": rows, "created": "t", "windows": []}))
    raw = events.read_bytes()
    after = run()
    assert spans(after) == [
        ("h001", 10, 20, None), ("h002", 38, 50, "trimmed"), ("h003", 60, 72, "dropped"),
    ]  # fmt: skip
    assert after["settings"]["last_candidate_id"] == 3 and after["suggested_top"] == 2
    assert spans(run()) == spans(after)
    scoring.rescore_highlights(proj)
    again = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
    assert spans(again) == spans(after)
    assert again["candidates"][1]["ad_trimmed_from"]["start"] == 30
    assert events.read_bytes() == raw


def test_a_trimmed_moment_gets_the_transcript_of_what_is_left(tmp_path, home) -> None:
    path = write(tmp_path / "v.mp4")
    video = str(path)
    words = [
        {"word": " buy", "start": 11.0, "end": 11.5, "probability": 0.9},
        {"word": " go", "start": 16.0, "end": 16.3, "probability": 0.2},
        {"word": " now", "start": 17.0, "end": 17.3, "probability": 0.9},
    ]
    segment = {"start": 11.0, "end": 17.3, "text": "buy go now", "words": words}
    cache.save_json(cache.source_dir(path) / "transcript-small.json", [segment])
    c = cand(10, 40, src=video)
    mark_ad_time(hl_of(c), {"sources": [video], "events": [ad(0, 15, src=video)]})
    assert (c["start"], c["transcript"], c["transcript_unsure"]) == (15, "go now", [(0, 0.2)])
    assert c["ad_trimmed_from"]["transcript"] == "old words"


# --------------------------------------------------------------------------- picks


def project_of(tmp_path: Path, cands: list[dict[str, Any]], **more: Any) -> Path:
    proj = tmp_path / "proj"
    proj.mkdir(exist_ok=True)
    data = {"style": "gaming", "settings": {"target_total": 60}, "candidates": cands, **more}
    (proj / "highlights.json").write_text(json.dumps(data), encoding="utf-8")
    return proj


def three(src: str = SRC) -> list[dict[str, Any]]:
    """The best moment dropped as an ad, the second trimmed, the third untouched."""
    return [
        {**cand(10, 20, src), "id": "h001", "score": 90.0, "ad_status": "dropped"},
        {**cand(30, 40, src), "id": "h002", "score": 80.0, "ad_status": "trimmed"},
        {**cand(50, 60, src), "id": "h003", "score": 70.0},
    ]


@pytest.mark.parametrize(
    ("kw", "picked"),
    [
        ({}, ["h002", "h003"]),  # the default fit
        ({"top": 2}, ["h002", "h003"]),
        ({"max_total": 60.0}, ["h002", "h003"]),
        ({"ids": ["h001", "h003"]}, ["h001", "h003"]),  # named: the user's pick
    ],
    ids=["default", "top", "max-total", "ids"],
)
def test_an_automatic_pick_leaves_out_moments_in_an_ad(tmp_path, kw, picked) -> None:
    from cutpoint.planning import select_moments  # noqa: PLC0415

    chosen, _ = select_moments(project_of(tmp_path, three()), **kw)
    assert [c["id"] for c in chosen] == picked
    assert chosen[0]["start"] == (10 if "ids" in kw else 30)  # as stored, never trimmed again


@pytest.mark.parametrize("left", [0, 1], ids=["all-dropped", "one-left"])
def test_a_ranking_all_in_ads_says_why_nothing_was_picked(tmp_path, left) -> None:
    """D2: every moment dropped: the empty-selection error says why and what to do; one moment
    left is picked, no error."""
    from cutpoint.planning import select_moments  # noqa: PLC0415

    cands = [{**c, "ad_status": "dropped"} for c in three()]
    for c in cands[:left]:
        del c["ad_status"]
    proj = project_of(tmp_path, cands)
    if left:
        assert [c["id"] for c in select_moments(proj)[0]] == ["h001"]
        # F2: a length cap no moment fits is not the ads rule's doing: the plain error
        with pytest.raises(ValueError, match=r"^No moments selected$"):
            select_moments(proj, max_total=5.0)
        return
    with pytest.raises(ValueError, match=r"every moment .* ad .*`cutpoint clips <project> --ids"):
        select_moments(proj)
    with pytest.raises(ValueError, match="--skip ads"):
        select_moments(proj, top=2)


def test_named_or_hand_picked_moments_in_an_ad_give_one_warning(tmp_path) -> None:
    """``--ids`` naming marked moments and a ``--segments`` file over ad rows: one ``ad_in_pick``
    each, with the ids or the share; a project's sequence gets none."""
    from cutpoint import clips, jsonout  # noqa: PLC0415

    video = str(write(tmp_path / "a.mp4"))
    proj = project_of(tmp_path, three(video))
    rows = [ad(0, 15, src=video), ad(100, 115, src=video)]
    (proj / "events.json").write_text(json.dumps(ev_of(*rows)), encoding="utf-8")
    picked = tmp_path / "picked.json"
    spans = [{"source": video, "start": 10, "end": 30}, {"source": video, "start": 50, "end": 60}]
    # F4: 0.05 s of an ad is under MIN_AD_PICK_S (no "1% ad" for a rounding hair), 0.125 s is not
    spans += [{"source": video, "start": s, "end": 120} for s in (114.95, 114.875)]
    picked.write_text(json.dumps(spans), encoding="utf-8")
    style = get_style("gaming")
    runs = [
        clips.Selection(ids=["h003", "h001", "h002"]),
        clips.Selection(segments=picked),
        clips.Selection(segments=spans),  # a project's sequence
        clips.Selection(),  # automatic
    ]
    got = []
    for selection in runs:
        with jsonout.run("clips") as res:
            ordered, _ = clips._ordered_moments(proj, style, selection)
        got.append([(w["code"], w["message"]) for w in res.warnings])
    message = "moment(s) in an ad or sponsor read"
    assert got == [  # F5: the trimmed h002 is stored outside its ad: not named
        [("ad_in_pick", f"--ids names 1 {message}, exported as stored: h001 (dropped)")],
        [("ad_in_pick", f"--segments has 2 {message}, not trimmed: segment 1 (25% ad), "
                        "segment 4 (2% ad)")],
        [],
        [],
    ]  # fmt: skip
    assert sorted(m["id"] for m in ordered) == ["h002", "h003"]


def test_the_360_director_warns_of_moments_in_an_ad_as_clips_does(tmp_path) -> None:
    """``360 director --ids`` and ``--segments`` pick through the same warning (one per run)."""
    from argparse import Namespace  # noqa: PLC0415

    from cutpoint import jsonout  # noqa: PLC0415
    from cutpoint.pano import cli as pano_cli  # noqa: PLC0415

    video = str(write(tmp_path / "a.mp4"))
    proj = project_of(tmp_path, three(video))
    (proj / "events.json").write_text(json.dumps(ev_of(ad(0, 15, src=video))), encoding="utf-8")
    picked = tmp_path / "picked.json"
    picked.write_text(json.dumps([{"source": video, "start": 10, "end": 30}]), encoding="utf-8")
    runs = [
        Namespace(segments=None, top=None, ids=["h001", "h003"]),
        Namespace(segments=str(picked), top=None, ids=None),
        Namespace(segments=None, top=None, ids=None),  # automatic
    ]
    got = []
    for a in runs:
        with jsonout.run("360") as res:
            pano_cli._selected_segments(proj, a)
        got.append([w["message"].split(":")[0] for w in res.warnings if w["code"] == "ad_in_pick"])
    message = "moment(s) in an ad or sponsor read"
    assert got == [
        [f"--ids names 1 {message}, exported as stored"],
        [f"--segments has 1 {message}, not trimmed"],
        [],
    ]


def test_old_project_files_without_ad_fields_crash_nothing(tmp_path, home) -> None:
    """Acceptance (b): a non-dict ``settings.ads``, a hand-edited ``ad_trimmed_from`` and no
    ``ad_*`` field: the events re-rank, the picks and the moments list run; the list passes
    the ``ad_*`` fields through unchanged."""
    from cutpoint.moments import moments_view  # noqa: PLC0415
    from cutpoint.planning import select_moments  # noqa: PLC0415

    cands = [cand(10, 20), {**cand(30, 40), "ad_trimmed_from": "edited", "ad_share": 0.2}]
    proj = project_of(tmp_path, cands, settings={"target_total": 60, "ads": "old"})
    (proj / "events.json").write_text(
        json.dumps({"sources": [SRC], "events": [ad(10, 15)],  # under MIN_AD_S: no ad
                    "created": "t", "windows": []}), encoding="utf-8",
    )  # fmt: skip
    view = moments_view(json.loads((proj / "highlights.json").read_text(encoding="utf-8")))
    assert view is not None and view["candidates"][1]["ad_trimmed_from"] == "edited"
    scoring.rescore_highlights(proj)
    hl = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
    assert [(c["start"], c["end"]) for c in hl["candidates"]] == [(10, 20), (30, 40)]
    assert not any(k.startswith("ad_") for c in hl["candidates"] for k in c)
    assert len(select_moments(proj)[0]) == 2


def test_without_ad_rows_the_ranking_is_byte_identical(tmp_path, home, monkeypatch) -> None:
    """Acceptance (a): an analysis and an events re-rank of a project whose events.json has no
    ad row give the same highlights.json with the ads rule as without it (its calls stubbed
    out, the sort and fit as on main)."""
    from cutpoint import ad_mark, analyze, default_fit  # noqa: PLC0415

    def ranked(root: Path) -> dict[str, Any]:
        root.mkdir()
        proj, run = analyse(root, monkeypatch)
        hl = run()
        src = hl["candidates"][0]["source"]
        bit = {"what_happens": "a bit", "first_line": 0, "last_line": 1, "kind": "funny",
               "rating": 7, "start": 25.0, "end": 45.0}  # fmt: skip
        talk = dialogue.to_events(src, [bit], None, "hosted", "m")
        ev = {"sources": [src], "events": talk, "created": "t", "windows": []}
        write(proj / "events.json", json.dumps(ev))
        run()
        scoring.rescore_highlights(proj)
        out = json.loads((proj / "highlights.json").read_text(encoding="utf-8"))
        out.pop("timings", None)
        return out

    with_rule = ranked(tmp_path / "with")
    for mod in (analyze, scoring):
        monkeypatch.setattr(mod, "mark_ad_time", lambda *a: 0)
    monkeypatch.setattr(scoring, "restore_ad_trim", lambda cands: 0)
    monkeypatch.setattr(ad_mark, "is_ad_dropped", lambda c: False)
    monkeypatch.setattr(default_fit, "is_ad_dropped", lambda c: False)
    without = ranked(tmp_path / "without")

    def text(hl: dict[str, Any]) -> str:  # the run's folder and clock aside
        out = json.dumps(hl, sort_keys=True).replace("without", "with")
        return re.sub(r"\d{4}-\d\d-\d\dT[\d:.]+", "<time>", out)

    assert text(with_rule) == text(without)
    assert with_rule["candidates"] and "ad_status" not in json.dumps(with_rule)
