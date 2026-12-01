"""An op that makes a row exact never makes a clip next to it play footage twice (#1409).

An exact row takes no part in the export's separation of overlapping clips, so a clip it was
separated from would get its raw range back. The clip keeps the edges it had (pinned, exact),
a row the export hid that would play now goes, and an edge the op set that runs into a pinned
clip is an error. Every test plans on the real :class:`edges.EdgePlanner` over the generated
10 s video; the words are invented.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

import pytest

from conftest import needs_ffmpeg, run_json, write
from cutpoint import sources
from cutpoint.assistant import edges, ops
from cutpoint.boundaries import EPS

SAID = [
    {"word": "w", "start": s, "end": e}
    for s, e in [(1.0, 1.5), (1.6, 2.0), (5.0, 5.5), (5.6, 6.0), (7.1, 7.6)]
]
SHORTEN_LINE = (
    "Shortened the opening of the edit by 1 s (1 s asked): shortened 1; 1 clip next to it keeps "
    "its edges; removed 1 hidden clip."
)


@pytest.fixture
def planner(video: Path, home: Path, monkeypatch: pytest.MonkeyPatch) -> edges.EdgePlanner:
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: SAID)
    p = home / "projects" / "p"
    write(p / "highlights.json", json.dumps({"style": "action", "candidates": []}))
    return edges.EdgePlanner(p, resolve=Path)


def row(rid: str, src: Path, start: float, end: float, **kw: Any) -> dict[str, Any]:
    return {"id": rid, "source": str(src), "start": start, "end": end, "label": rid, **kw}


def overlapping(video: Path) -> list[dict[str, Any]]:
    """c1 0.5-8.5 and d 3.0-9.6 (planned 0.5-6.05 and 6.05-9.6) and "in", hidden inside both."""
    return [row("c1", video, 0.5, 8.5), row("d", video, 3.0, 9.6), row("in", video, 3.2, 3.8)]


def apply(rows: list[dict[str, Any]], op: dict[str, Any], planner: Any, *paths: Path):
    durations = ops.Durations({str(p): 10.0 for p in paths}, lambda _p: None)
    return ops.apply_ops(rows, [op], [], durations, planner=planner)


def visible(planner: edges.EdgePlanner, rows: list[dict[str, Any]]) -> dict[str, tuple]:
    """``{id: (source, start, end)}`` of the rows the export plays, as planned."""
    plan = planner.plan(rows)
    return {
        r["id"]: (r["source"], *plan[r["id"]])
        for r in rows
        if plan[r["id"]][1] - plan[r["id"]][0] > EPS
    }


def replayed(planner: edges.EdgePlanner, rows: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Pairs of rows whose planned footage overlaps (played twice)."""
    shown = sorted(visible(planner, rows).items(), key=lambda kv: (kv[1][0], kv[1][1]))
    return [
        (a, b)
        for i, (a, (sa, _a0, a1)) in enumerate(shown)
        for b, (sb, b0, _b1) in shown[i + 1 :]
        if sa == sb and a1 - b0 > 0.01
    ]


def total(planner: edges.EdgePlanner, rows: list[dict[str, Any]]) -> float:
    return sum(e - s for _src, s, e in visible(planner, rows).values())


def spans(rows: list[dict[str, Any]]) -> dict[str, tuple]:
    return {r["id"]: (round(r["start"], 3), round(r["end"], 3), bool(r.get("exact"))) for r in rows}


@needs_ffmpeg
def test_the_overlap_is_planned_apart_and_the_inner_row_hidden(planner, video) -> None:
    rows = overlapping(video)
    assert visible(planner, rows) == {
        "c1": (str(video), 0.5, 6.05),
        "d": (str(video), 6.05, 9.6),
    }
    assert total(planner, rows) == pytest.approx(9.1)


@needs_ffmpeg
def test_exact_shorten_keeps_the_neighbour_where_the_total_alone_hid_the_replay(
    planner, video
) -> None:
    """On main the cut went to 7.0 and d grew back to 3.0-9.6, as much as the cut: the total
    said 1 s while 7.0-8.5 played twice."""
    before = overlapping(video)
    out = apply(
        before, {"op": "shorten", "seconds": 1.0, "from": "start", "exact": True}, planner, video
    )
    assert out.error is None
    assert spans(out.after) == {"c1": (1.5, 6.05, True), "d": (6.05, 9.6, True)}
    assert replayed(planner, out.after) == []
    assert total(planner, before) - total(planner, out.after) == pytest.approx(1.0, abs=0.05)
    assert out.adjustments == [SHORTEN_LINE]
    assert out.range_removed == ["in"]


@needs_ffmpeg
def test_exact_trim_stops_the_edge_it_did_not_set_at_the_pinned_neighbour(planner, video) -> None:
    before = overlapping(video)
    out = apply(before, {"op": "trim", "id": "c1", "start": 1.0, "exact": True}, planner, video)
    assert out.error is None
    assert spans(out.after) == {"c1": (1.0, 6.05, True), "d": (6.05, 9.6, True)}
    assert replayed(planner, out.after) == []
    assert total(planner, out.after) == pytest.approx(8.6)  # 0.5 s less, as asked; main: 14.1
    assert out.adjustments == ["Trimmed: 1 clip next to it keeps its edges; removed 1 hidden clip."]
    assert out.range_removed == ["in"]
    assert [d["changes"] for d in out.diff if d["id"] == "in"] == [["removed"]]


@needs_ffmpeg
def test_a_neighbour_that_grows_as_much_as_the_cut_is_pinned_too(planner, video) -> None:
    """No footage twice and the same total on main: d grew back over 3.0-6.05, what c1 gave up."""
    before = overlapping(video)[:2]
    out = apply(before, {"op": "trim", "id": "c1", "end": 3.0, "exact": True}, planner, video)
    assert out.error is None
    assert spans(out.after) == {"c1": (0.5, 3.0, True), "d": (6.05, 9.6, True)}
    assert total(planner, out.after) == pytest.approx(2.5 + 3.55)  # main: 9.1, as before
    assert out.adjustments == ["Trimmed: 1 clip next to it keeps its edges."]


@needs_ffmpeg
def test_an_edge_the_op_set_into_a_pinned_neighbour_is_refused(planner, video) -> None:
    out = apply(
        overlapping(video), {"op": "trim", "id": "c1", "end": 7.5, "exact": True}, planner, video
    )
    assert out.error == f"op 1 (trim c1): {ops.REPLAYS}"
    assert out.error.endswith(
        "the exact clip would play footage a clip next to it already plays; move its edge out "
        "of that clip, or leave exact out"
    )


@needs_ffmpeg
def test_pinning_one_neighbour_pins_the_next_one_it_frees(planner, video) -> None:
    before = [row("a", video, 0.5, 4.0), row("b", video, 3.0, 7.0), row("c", video, 6.0, 9.6)]
    plan = planner.plan(before)
    out = apply(before, {"op": "trim", "id": "a", "start": 1.0, "exact": True}, planner, video)
    assert out.error is None
    after = spans(out.after)
    assert after["b"] == (*plan["b"], True) and after["c"] == (*plan["c"], True)
    assert after["a"] == (1.0, plan["a"][1], True)
    assert replayed(planner, out.after) == []
    assert out.adjustments == ["Trimmed: 2 clips next to them keep their edges."]


@needs_ffmpeg
def test_an_exact_cut_range_split_goes_through_without_replaying(planner, video) -> None:
    """main refused it: the second piece's raw end and d's raw start made the edit longer."""
    before = overlapping(video)
    out = apply(
        before, {"op": "cut_range", "edit_from": 2.0, "edit_to": 3.0, "exact": True}, planner, video
    )
    assert out.error is None
    assert replayed(planner, out.after) == []
    assert total(planner, before) - total(planner, out.after) == pytest.approx(1.0, abs=0.05)
    assert out.adjustments == [
        "Cut 0:02.0\u20130:03.0 of the edit: shortened 1, split 1; 1 s cut; 1 clip next to it "
        "keeps its edges; removed 1 hidden clip."
    ]
    assert out.range_removed == ["in"]
    assert spans(out.after)["d"] == (6.05, 9.6, True)


@needs_ffmpeg
def test_without_an_overlap_nothing_is_pinned_and_nothing_planned(
    planner, video, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = [row("a", video, 0.5, 3.0), row("b", video, 6.0, 8.0)]
    calls = []
    plan = planner.plan
    monkeypatch.setattr(planner, "plan", lambda rows, **kw: calls.append(1) or plan(rows, **kw))
    out = apply(before, {"op": "trim", "id": "a", "start": 1.0, "exact": True}, planner, video)
    assert out.error is None and calls == []
    assert spans(out.after) == {"a": (1.0, 3.0, True), "b": (6.0, 8.0, False)}
    assert out.adjustments == []


@needs_ffmpeg
def test_a_clip_of_another_source_is_left_as_it_is(planner, video, tmp_path) -> None:
    other = tmp_path / "videos" / "other.mp4"
    shutil.copy(video, other)
    before = [*overlapping(video)[:2], row("e", other, 3.0, 9.6)]
    out = apply(
        before, {"op": "trim", "id": "c1", "start": 1.0, "exact": True}, planner, video, other
    )
    assert out.error is None
    assert spans(out.after)["e"] == (3.0, 9.6, False)
    assert spans(out.after)["d"] == (6.05, 9.6, True)
    assert out.adjustments == ["Trimmed: 1 clip next to it keeps its edges."]


@needs_ffmpeg
def test_sequence_apply_saves_the_pinned_neighbour_as_an_exact_row(
    planner, video, home, tmp_path, capsys
) -> None:
    p = planner.project
    hl = {"style": "action", "sources": [{"path": str(video), "duration": 10.0}], "candidates": []}
    write(p / "highlights.json", json.dumps(hl))
    write(p / "ui" / "review.json", json.dumps({"segments": overlapping(video)[:2]}))
    items = write(
        tmp_path / "ops.json", json.dumps([{"op": "trim", "id": "c1", "start": 1.0, "exact": True}])
    )
    code, doc = run_json(capsys, ["sequence", "apply", "p", str(items)])
    assert code == 0, doc["error"]
    assert doc["outputs"]["adjustments"] == ["Trimmed: 1 clip next to it keeps its edges."]
    assert (doc["outputs"]["length_before"], doc["outputs"]["length"]) == (9.1, 8.6)
    saved = json.loads((p / "ui" / "review.json").read_text(encoding="utf-8"))["segments"]
    assert spans(saved) == {"c1": (1.0, 6.05, True), "d": (6.05, 9.6, True)}


@needs_ffmpeg
def test_no_exact_op_plans_a_source_second_twice(planner, video) -> None:
    """Seeded: random overlapping rows, one exact op each; it is refused or replays nothing."""
    rng = random.Random(1409)
    went = 0
    for _ in range(20):
        rows = []
        for i in range(rng.randint(2, 4)):
            a = round(rng.uniform(0.0, 8.0), 2)
            rows.append(row(f"r{i}", video, a, round(min(10.0, a + rng.uniform(0.8, 5.0)), 2)))
        if replayed(planner, rows):
            continue  # the export itself cuts them apart; only exact ops are asked here
        pick = rng.choice(rows)
        kind = rng.choice(["trim", "shorten", "cut_range"])
        if kind == "trim":
            edge = rng.choice(["start", "end"])
            t = round(rng.uniform(pick["start"], pick["end"]), 2)
            op = {"op": "trim", "id": pick["id"], edge: t, "exact": True}
        elif kind == "shorten":
            mode = rng.choice(["start", "end", "each", "evenly"])
            op = {
                "op": "shorten",
                "seconds": round(rng.uniform(0.3, 2.0), 2),
                "from": mode,
                "exact": True,
            }
        else:
            a = round(rng.uniform(0.0, total(planner, rows) - 0.5), 2)
            op = {
                "op": "cut_range",
                "edit_from": a,
                "edit_to": a + 0.5 + rng.random(),
                "exact": True,
            }
        out = apply(rows, op, planner, video)
        if out.error is None:
            went += 1
            assert replayed(planner, out.after) == [], (rows, op, out.after)
    assert went >= 10
