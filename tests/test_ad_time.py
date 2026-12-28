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

import pytest

from conftest import StubTranscriber, write
from cutpoint import cache
from cutpoint.ad_mark import is_ad_dropped
from cutpoint.events import dialogue, scoring
from cutpoint.events.ad_time import mark_ad_time, restore_ad_trim
from cutpoint.styles import get_style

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
    rows = ev_of(ad(0, 15), ad(45, 60))
    hl = hl_of(cand(10, 40, transcript_unsure=[[0, 0.2]]), cand(42, 50))
    untouched = copy.deepcopy(hl)
    mark_ad_time(hl, rows)
    marked = copy.deepcopy(hl)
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
        return
    with pytest.raises(ValueError, match=r"No moments selected: every moment .* ad .*--ids.*"):
        select_moments(proj)
    with pytest.raises(ValueError, match="--skip ads"):
        select_moments(proj, top=2)


def test_named_or_hand_picked_moments_in_an_ad_give_one_warning(tmp_path) -> None:
    """``--ids`` naming marked moments and a ``--segments`` file over ad rows: one ``ad_in_pick``
    each, with the ids or the share; a project's sequence gets none."""
    from cutpoint import clips, jsonout  # noqa: PLC0415

    video = str(write(tmp_path / "a.mp4"))
    proj = project_of(tmp_path, three(video))
    rows = [ad(0, 15, src=video)]
    (proj / "events.json").write_text(json.dumps(ev_of(*rows)), encoding="utf-8")
    picked = tmp_path / "picked.json"
    spans = [{"source": video, "start": 10, "end": 30}, {"source": video, "start": 50, "end": 60}]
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
    assert got == [
        [("ad_in_pick", f"--ids names 2 {message}, exported as stored: h001 (dropped), h002 "
                        "(trimmed)")],
        [("ad_in_pick", f"--segments has 1 {message}, not trimmed: segment 1 (25% ad)")],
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
