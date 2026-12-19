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
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import FakeProvider, call, run
from conftest import needs_ffmpeg, run_json, write
from cutpoint import sources
from cutpoint.assistant import edges, ops, session
from cutpoint.boundaries import EPS, SpeechSettings
from cutpoint.clips import inside_exact
from cutpoint.events.tails import EventTailSettings
from cutpoint.styles import STYLES
from cutpoint.tail import TailSettings

SAID = [
    {"word": "w", "start": s, "end": e}
    for s, e in [(1.0, 1.5), (1.6, 2.0), (5.0, 5.5), (5.6, 6.0), (7.1, 7.6)]
]
SHORTEN_LINE = (
    "Shortened the opening of the edit by 1 s (1 s asked): shortened 1; 1 clip next to it keeps "
    "its edges."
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


def apply(
    rows: list[dict[str, Any]],
    op: Any,
    planner: Any,
    *paths: Path,
    length: float = 10.0,
    moments: list[dict[str, Any]] | None = None,
):
    """``op`` (or a list of ops) applied to ``rows`` of ``paths``, each ``length`` s long, with
    the analysis ``moments`` ``add`` takes."""
    durations = ops.Durations({str(p): length for p in paths}, lambda _p: None)
    many = op if isinstance(op, list) else [op]
    return ops.apply_ops(rows, many, moments or [], durations, planner=planner)


def visible(
    planner: edges.EdgePlanner, rows: list[dict[str, Any]], plan: dict | None = None
) -> dict[str, tuple]:
    """``{id: (source, start, end)}`` of the rows the export plays, as planned (``plan``: the
    plan of ``rows`` when already made)."""
    plan = plan if plan is not None else planner.plan(rows)
    return {
        r["id"]: (r["source"], *plan[r["id"]])
        for r in rows
        if plan[r["id"]][1] - plan[r["id"]][0] > EPS
    }


def replayed(
    planner: edges.EdgePlanner, rows: list[dict[str, Any]], plan: dict | None = None
) -> list[tuple[str, str]]:
    """Pairs of rows whose planned footage overlaps (played twice)."""
    shown = sorted(visible(planner, rows, plan).items(), key=lambda kv: (kv[1][0], kv[1][1]))
    return [
        (a, b)
        for i, (a, (sa, _a0, a1)) in enumerate(shown)
        for b, (sb, b0, _b1) in shown[i + 1 :]
        if sa == sb and a1 - b0 > 0.01
    ]


def total(
    planner: edges.EdgePlanner, rows: list[dict[str, Any]], plan: dict | None = None
) -> float:
    return sum(e - s for _src, s, e in visible(planner, rows, plan).values())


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
    # "in" stays, inside the exact c1: the export leaves it out (#1427)
    assert spans(out.after) == {
        "c1": (1.5, 6.05, True),
        "d": (6.05, 9.6, True),
        "in": (3.2, 3.8, False),
    }
    assert replayed(planner, out.after) == []
    assert total(planner, before) - total(planner, out.after) == pytest.approx(1.0, abs=0.05)
    assert out.adjustments == [SHORTEN_LINE]
    assert out.range_removed == []


@needs_ffmpeg
def test_exact_trim_stops_the_edge_it_did_not_set_at_the_pinned_neighbour(planner, video) -> None:
    before = overlapping(video)
    out = apply(before, {"op": "trim", "id": "c1", "start": 1.0, "exact": True}, planner, video)
    assert out.error is None
    # "in" stays, inside the exact c1: the export leaves it out (#1427)
    assert spans(out.after) == {
        "c1": (1.0, 6.05, True),
        "d": (6.05, 9.6, True),
        "in": (3.2, 3.8, False),
    }
    assert replayed(planner, out.after) == []
    assert total(planner, out.after) == pytest.approx(8.6)  # 0.5 s less, as asked; main: 14.1
    assert out.adjustments == ["Trimmed: 1 clip next to it keeps its edges."]
    assert out.range_removed == []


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


def counted(planner: edges.EdgePlanner, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The planner's plan calls from now on, one item each."""
    calls: list[int] = []
    plan = planner.plan
    monkeypatch.setattr(planner, "plan", lambda rows, **kw: calls.append(1) or plan(rows, **kw))
    return calls


def test_near_s_reaches_past_every_edge_move_of_the_export() -> None:
    """A trim plans only within NEAR_S: farther than the smart tail, the event tail, the
    speech-aware end and the lead back to speech can move edges together, by their defaults
    and every built-in style's."""
    tail = max(TailSettings().tail_max, *(s.tail_max for s in STYLES.values()))
    extend = max(SpeechSettings().max_extend, *(s.speech_max_extend for s in STYLES.values()))
    lead = max(SpeechSettings().max_lead, *(s.speech_max_lead for s in STYLES.values()))
    assert tail + EventTailSettings().max_ext + extend + lead <= ops.NEAR_S


@needs_ffmpeg
def test_a_trim_far_from_every_other_row_of_its_source_plans_nothing(
    planner, video, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = [row("a", video, 0.5, 3.0), row("b", video, 3.0 + ops.NEAR_S + 1, 70.0 + ops.NEAR_S)]
    calls = counted(planner, monkeypatch)
    trim = {"op": "trim", "id": "a", "start": 1.0, "exact": True}
    out = apply(before, trim, planner, video, length=200.0)
    assert out.error is None and calls == []
    assert spans(out.after)["a"] == (1.0, 3.0, True) and out.adjustments == []


@needs_ffmpeg
def test_a_near_row_the_export_never_cut_at_it_is_left_as_it_is(
    planner, video, monkeypatch: pytest.MonkeyPatch
) -> None:
    """a plans 0.5-4.88 (a smart tail) and b 6.0-9.1: they never met, so one plan of the rows
    before is all it takes."""
    before = [row("a", video, 0.5, 3.0), row("b", video, 6.0, 8.0)]
    calls = counted(planner, monkeypatch)
    out = apply(before, {"op": "trim", "id": "a", "start": 1.0, "exact": True}, planner, video)
    assert out.error is None and len(calls) == 1
    assert spans(out.after) == {"a": (1.0, 3.0, True), "b": (6.0, 8.0, False)}
    assert out.adjustments == []


@needs_ffmpeg
def test_a_smart_tail_cut_at_the_row_does_not_grow_back_over_it(planner, video) -> None:
    """No raw overlap: r2 5.86-7.28 plans 6.1-7.44, its tail cut where r1 starts (#1411 R1).
    r1 still starting at 7.44, the planner holds r2's tail there and r2 stays plain (#1426)."""
    before = [row("r2", video, 5.86, 7.28), row("r1", video, 7.44, 8.93)]
    plan = planner.plan(before)
    out = apply(before, {"op": "trim", "id": "r1", "end": 7.61, "exact": True}, planner, video)
    assert out.error is None
    assert spans(out.after)["r2"] == (5.86, 7.28, False)
    assert planner.plan(out.after)["r2"] == plan["r2"]
    assert replayed(planner, out.after) == [] and out.adjustments == []


@needs_ffmpeg
@pytest.mark.parametrize("start", [7.5, 8.0])
def test_a_tail_only_cut_at_the_row_grows_to_its_new_start_and_stays_plain(
    planner, video, start
) -> None:
    """No raw overlap: r1 starting later, r2's smart tail (6.1-7.44 before) runs on to r1's new
    start, as after a plain trim, and stops there: r2 stays plain, no line (#1430)."""
    before = [row("r2", video, 5.86, 7.28), row("r1", video, 7.44, 8.93)]
    out = apply(before, {"op": "trim", "id": "r1", "start": start, "exact": True}, planner, video)
    assert out.error is None
    assert spans(out.after) == {"r2": (5.86, 7.28, False), "r1": (start, 8.93, True)}
    assert planner.plan(out.after)["r2"] == (planner.plan(before)["r2"][0], start)
    assert replayed(planner, out.after) == [] and pair_depths(planner, out.after) == {}
    assert out.adjustments == []


@needs_ffmpeg
@pytest.mark.parametrize(
    "op",
    [
        {"op": "trim", "id": "r0", "start": 2.5, "exact": True},
        {"op": "cut_range", "edit_from": 0.7, "edit_to": 2.45, "exact": True},
    ],
)
def test_a_lead_held_back_by_the_row_does_not_grow_back_over_it(planner, video, op) -> None:
    """No raw overlap: r1 5.41-10.0 would lead back to 4.85 once r0 is exact (#1411 R1); the
    planner holds its lead at r0's end, so r1 stays plain and keeps its plan (#1426)."""
    before = [row("r0", video, 1.97, 5.06), row("r1", video, 5.41, 10.0)]
    plan = planner.plan(before)
    out = apply(before, op, planner, video)
    assert out.error is None
    assert spans(out.after)["r1"] == (5.41, 10.0, False)
    assert planner.plan(out.after)["r1"] == plan["r1"]
    assert replayed(planner, out.after) == []
    assert not any("keeps its edges" in line for line in out.adjustments)


@needs_ffmpeg
def test_an_edge_set_into_a_neighbours_tail_goes_through(planner, video) -> None:
    """r0 1.22-5.31 plans to 6.52 with its tail: r1's start moved 0.72 s earlier lands in that
    tail, not in r0's own range. Refused before (r0 was pinned at 6.52); the export now stops
    r0's tail at r1's new start, so r0 stays plain and nothing plays twice (#1430)."""
    before = [row("r0", video, 1.22, 5.31), row("r1", video, 6.52, 9.86)]
    out = apply(
        before, {"op": "trim", "id": "r1", "start_delta": -0.72, "exact": True}, planner, video
    )
    assert out.error is None and out.adjustments == []
    assert spans(out.after) == {"r0": (1.22, 5.31, False), "r1": (5.8, 9.86, True)}
    assert planner.plan(out.after)["r0"][1] <= 5.8 + 1e-6
    assert replayed(planner, out.after) == [] and pair_depths(planner, out.after) == {}


@needs_ffmpeg
def test_an_edge_set_into_a_neighbours_own_range_is_refused(planner, video) -> None:
    """r1's start moved into r0's raw range (3.0-5.31 plays in r0): refused as before."""
    before = [row("r0", video, 1.22, 5.31), row("r1", video, 6.52, 9.86)]
    out = apply(before, {"op": "trim", "id": "r1", "start": 4.5, "exact": True}, planner, video)
    assert out.error == f"op 1 (trim r1): {ops.REPLAYS}"
    assert ops.REPLAYS_EXACT == (
        "the exact clip would play footage a clip next to it already plays; move its edge out "
        "of that clip"
    )


@needs_ffmpeg
def test_a_cut_through_a_neighbours_tail_stays_cut(planner, video) -> None:
    """r0 1.0-2.47 plans to 3.58 with its tail; the cut (edit 2.2-2.93) takes 3.2-3.58 of that
    tail and r1's start up to 3.93. Grown to r1's new start, r0 would play the cut stretch
    again. Kept at its edges (before #1461), it played 3.2-3.58 itself: r0 is exact up to where
    the cut starts, and the edit is the 0.73 s asked shorter (#1461)."""
    before = [
        row("r0", video, 1.0, 2.47),
        row("r1", video, 3.58, 4.85),
        row("r2", video, 5.39, 7.17),
        row("r3", video, 8.33, 9.9),
    ]
    op = {"op": "cut_range", "edit_from": 2.2, "edit_to": 2.934722, "exact": True}
    out = apply(before, op, planner, video)
    assert out.error is None
    after = spans(out.after)
    assert after["r0"] == (1.0, pytest.approx(3.2, abs=1e-3), True)
    assert after["r1"] == (pytest.approx(3.935, abs=1e-3), 4.85, True)
    assert after["r2"] == (5.39, 7.17, False) and after["r3"] == (8.33, 9.9, False)
    assert total(planner, before) - total(planner, out.after) == pytest.approx(0.735, abs=0.01)
    assert plays_cut(planner, before, out, 2.2, 2.934722) == []
    assert replayed(planner, out.after) == [] and pair_depths(planner, out.after) == {}
    assert out.adjustments == ["Cut 0:02.2\u20130:02.9 of the edit: shortened 2; 0.7 s cut."]


@needs_ffmpeg
def test_a_cut_into_a_rows_padded_lead_keeps_the_lead_before_it(planner, video) -> None:
    """With 1 s pads r1 2.56-4.45 plans to 4.725, where r2 5.21-7.56 starts its lead. The cut
    (edit 4.83-6.162) starts 0.275 s into r2: r2 keeps that lead (4.725-5.0, exact) and plays
    again from 6.332 to its planned end, so the edit is exactly the 1.332 s asked shorter.
    Before #1464 the cut took the lead back to 4.725 and r2 ended at its raw end (1.607 s). r1
    stays plain, held at r2's exact piece; r3, whose raw start overlapped r2, keeps its
    edges."""
    padded = planner.timed(
        edges.Timing(options=edges.ExportOptions(extend_start=1.0, extend_end=1.0))
    )
    before = [
        row("r0", video, 0.17, 2.17, exact=True),
        row("r1", video, 2.56, 4.45),
        row("r2", video, 5.21, 7.56),
        row("r3", video, 7.55, 8.96),
    ]
    op = {"op": "cut_range", "edit_from": 4.83, "edit_to": 6.162078, "exact": True}
    out = apply(before, op, padded, video)
    assert out.error is None
    after = spans(out.after)
    piece = next(rid for rid in after if rid not in {r["id"] for r in before})
    assert after["r1"] == (2.56, 4.45, False)
    assert after["r2"] == (4.725, 5.0, True)
    assert after[piece] == (pytest.approx(6.332, abs=1e-3), 7.555, True)
    assert after["r3"] == (7.555, 9.96, True)
    assert total(padded, before) - total(padded, out.after) == pytest.approx(1.332, abs=0.01)
    assert plays_cut(padded, before, out, 4.83, 6.162078) == []
    assert replayed(padded, out.after) == []


def padded_no_tail(planner: edges.EdgePlanner) -> Any:
    """``planner`` with 1.5 s pads and no smart tail: the pads overlap the rows next to them."""
    return planner.timed(
        edges.Timing(
            smart_tail=False, options=edges.ExportOptions(extend_start=1.5, extend_end=1.5)
        )
    )


@needs_ffmpeg
def test_a_cut_keeps_the_pads_it_did_not_set_and_its_neighbours_plain(planner, video) -> None:
    """The cut (edit 5.28-6.161) takes r1's end and r2's start. The exact pieces keep r1's lead
    (3.33-3.72) and r2's tail (8.17-8.4), edges the op did not set (before #1464 they dropped
    them and r0 and r3 grew over them, #1430 R2): r0 and r3 stay plain and keep their plans,
    the edit gets the 0.88 s asked shorter, and nothing plays twice."""
    padded = padded_no_tail(planner)
    before = [
        row("r0", video, 1.48, 2.94),
        row("r1", video, 3.72, 5.56),
        row("r2", video, 5.48, 8.17),
        row("r3", video, 8.63, 9.9),
    ]
    op = {"op": "cut_range", "edit_from": 5.28, "edit_to": 6.161, "exact": True}
    plan0 = padded.plan(before)
    out = apply(before, op, padded, video)
    assert out.error is None
    after = spans(out.after)
    assert after["r0"] == (1.48, 2.94, False) and after["r3"] == (8.63, 9.9, False)
    assert after["r1"] == (3.33, pytest.approx(5.28, abs=1e-3), True)
    assert after["r2"] == (pytest.approx(6.161, abs=1e-3), 8.4, True)
    plan = padded.plan(out.after)
    assert (plan["r0"], plan["r3"]) == (plan0["r0"], plan0["r3"])
    assert total(padded, before) - total(padded, out.after) == pytest.approx(0.881, abs=0.01)
    assert replayed(padded, out.after) == [] and pair_depths(padded, out.after) == {}
    assert not any("keeps its edges" in a or "keep their edges" in a for a in out.adjustments)


@needs_ffmpeg
def test_a_cut_that_took_almost_nothing_now_takes_what_it_asked(planner, video) -> None:
    """The cut (edit 3.4-3.883) takes r2's padded lead up to 4.053. Once r2 is exact, r0 and
    r1 would run on to r2's new start over what the cut took and the edit would get no
    shorter: refused since #1430 R2. They keep their edges now, so the cut takes 3.535-4.053
    and nothing of it plays (#1433). r2 keeps its planned end, past its raw 5.97 (#1464)."""
    padded = padded_no_tail(planner)
    before = [
        row("r0", video, 1.67, 2.57),
        row("r1", video, 1.98, 3.33),
        row("r2", video, 3.74, 5.97),
        row("r3", video, 6.02, 7.42),
    ]
    op = {"op": "cut_range", "edit_from": 3.4, "edit_to": 3.883, "exact": True}
    plan0 = padded.plan(before)
    out = apply(before, op, padded, video)
    assert out.error is None
    after = spans(out.after)
    assert after["r0"] == (*plan0["r0"], True) and after["r1"] == (*plan0["r1"], True)
    assert after["r2"] == (pytest.approx(4.053, abs=1e-3), 6.01, True)
    assert after["r3"] == (6.02, 7.42, False)
    assert total(padded, before) - total(padded, out.after) == pytest.approx(0.518, abs=0.01)
    assert replays_cut(padded, before, out, 3.4, 3.883) == []
    assert replayed(padded, out.after) == []
    assert out.adjustments == [
        "Cut 0:03.4\u20130:03.9 of the edit: shortened 1; 0.5 s cut; 2 clips next to them keep "
        "their edges."
    ]


def test_a_longer_cut_suggests_exact_only_to_an_op_without_it() -> None:
    """The refusal of a cut that makes the edit longer names "exact": true only when the op did
    not give it (#1430)."""
    head = (
        "op 1 (cut_range): cutting 0.7 s there makes the exported video longer (the export "
        "keeps a tail on each piece); "
    )
    assert str(ops._longer("op 1 (cut_range)", 0.7)) == head + (
        'cut a longer stretch, remove the clip, or give "exact": true to cut at exactly these times'
    )
    assert str(ops._longer("op 1 (cut_range)", 0.7, exact=True)) == head + (
        "cut a longer stretch or remove the clip"
    )


@needs_ffmpeg
def test_an_exact_row_moved_again_into_a_neighbour_is_refused(planner, video) -> None:
    """The second exact trim of a row in one proposal, or a trim of a row already exact."""
    before = [row("r2", video, 5.86, 7.28), row("r1", video, 7.44, 8.93)]
    first = {"op": "trim", "id": "r1", "start": 7.5, "exact": True}
    again = {"op": "trim", "id": "r1", "start": 7.0, "exact": True}
    refused = f"op 2 (trim r1): {ops.REPLAYS_EXACT}"  # exact before op 2: no "leave exact out"
    assert apply(before, [first, again], planner, video).error == refused
    done = apply(before, first, planner, video).after
    plain = {"op": "trim", "id": "r1", "start": 7.0}  # r1 is exact: no flag needed
    assert apply(done, plain, planner, video).error == f"op 1 (trim r1): {ops.REPLAYS_EXACT}"
    later = apply(done, {"op": "trim", "id": "r1", "start": 7.8}, planner, video)
    assert later.error is None and replayed(planner, later.after) == []


def deep(video: Path) -> list[dict[str, Any]]:
    """Two exact rows that already overlap by 0.62 s (7.55-8.17) and a row far from them."""
    return [
        row("r1", video, 3.28, 8.17, exact=True),
        row("r2", video, 7.55, 9.07, exact=True),
        row("far", video, 0.2, 1.4),
    ]


@needs_ffmpeg
@pytest.mark.parametrize(
    ("op", "refused"),
    [
        ({"op": "trim", "id": "r2", "start_delta": -0.28}, True),  # the repro: 0.62 -> 0.9 s
        ({"op": "trim", "id": "r1", "end_delta": 0.3}, True),  # the other row's edge
        ({"op": "trim", "id": "r1", "end": 8.5, "exact": True}, True),
        ({"op": "trim", "id": "r2", "start_delta": 0.2}, False),  # shrinks it
        ({"op": "trim", "id": "r2", "end_delta": -0.5}, False),  # keeps it
        ({"op": "trim", "id": "r1", "start_delta": 0.5}, False),  # keeps it
        ({"op": "trim", "id": "far", "end": 1.2, "exact": True}, False),  # not the pair's
    ],
)
def test_only_the_overlap_two_exact_rows_had_before_the_op_is_left(
    planner, video, op, refused
) -> None:
    """The layout's own overlap is not the op's, but an op that deepens it replays (#1413)."""
    before = deep(video)
    out = apply(before, op, planner, video)
    if refused:
        assert out.error == f"op 1 (trim {op['id']}): {ops.REPLAYS_EXACT}"
        return
    assert out.error is None
    was = min(before[0]["end"], before[1]["end"]) - max(before[0]["start"], before[1]["start"])
    r1, r2 = (next(r for r in out.after if r["id"] == x) for x in ("r1", "r2"))
    assert min(r1["end"], r2["end"]) - max(r1["start"], r2["start"]) <= was + 1e-6


@needs_ffmpeg
def test_a_deeper_overlap_into_a_plain_row_is_refused(planner, video) -> None:
    """An exact row that already overlaps a plain one (exact rows are not separated) may not
    move further into it (#1413)."""
    before = [row("r1", video, 3.28, 8.17, exact=True), row("r2", video, 7.55, 9.07)]
    plan = planner.plan(before)
    assert plan["r2"][0] < 8.17  # the layout plays 7.55-8.17 twice already
    out = apply(before, {"op": "trim", "id": "r1", "end_delta": 0.3}, planner, video)
    assert out.error == f"op 1 (trim r1): {ops.REPLAYS_EXACT}"
    kept = apply(before, {"op": "trim", "id": "r1", "end_delta": -0.3}, planner, video)
    assert kept.error is None


def deepest(planner: edges.EdgePlanner, rows: list[dict[str, Any]], src: str) -> float:
    """The most footage of ``src`` two planned rows play twice, in seconds."""
    shown = sorted((s, e) for x, s, e in visible(planner, rows).values() if x == src)
    return max(
        (min(a[1], b[1]) - b[0] for i, a in enumerate(shown) for b in shown[i + 1 :]),
        default=0.0,
    )


@needs_ffmpeg
@pytest.mark.parametrize(
    "rows",
    [
        [("t", 0.5, 6.0, False), ("r1", 5.2, 8.17, True), ("r2", 7.55, 9.07, True)],
        [("t", 0.5, 7.9, False), ("r2", 7.55, 9.07, True)],
    ],
)
def test_tighten_never_deepens_an_overlap_the_layout_had(
    planner, video, rows, monkeypatch: pytest.MonkeyPatch
) -> None:
    """t plans into the exact rows already; its piece after the pause keeps that depth (#1413).
    That piece can be 1.15 s: the smallest piece is lowered so that it is cut."""
    monkeypatch.setattr(ops.tighten, "MIN_PIECE_S", 0.5)
    before = [row(r, video, a, b, **({"exact": True} if x else {})) for r, a, b, x in rows]
    out = apply(before, {"op": "tighten", "mode": "every_pause"}, planner, video)
    assert out.error is None and out.adjustments[0].startswith("Tightened 1 clip")
    assert deepest(planner, out.after, str(video)) <= deepest(planner, before, str(video)) + 1e-3


@needs_ffmpeg
def test_sequence_apply_refuses_a_deeper_overlap(planner, video, tmp_path, capsys) -> None:
    p = planner.project
    hl = {"style": "action", "sources": [{"path": str(video), "duration": 10.0}], "candidates": []}
    write(p / "highlights.json", json.dumps(hl))
    write(p / "ui" / "review.json", json.dumps({"segments": deep(video)}))
    items = write(
        tmp_path / "ops.json", json.dumps([{"op": "trim", "id": "r2", "start_delta": -0.28}])
    )
    code, doc = run_json(capsys, ["sequence", "apply", "p", str(items)])
    assert (code, doc["error"]["code"]) == (1, "bad_args")
    assert doc["error"]["message"].endswith(ops.REPLAYS_EXACT)
    saved = json.loads((p / "ui" / "review.json").read_text(encoding="utf-8"))["segments"]
    assert spans(saved) == spans(deep(video))


@needs_ffmpeg
def test_shorten_each_never_plays_two_overlapping_rows_it_made_exact_twice(planner, video) -> None:
    before = [row("r0", video, 0.53, 3.83), row("r1", video, 1.05, 5.55)]
    out = apply(
        before, {"op": "shorten", "seconds": 1.64, "from": "each", "exact": True}, planner, video
    )
    assert out.error is None
    assert replayed(planner, out.after) == []
    got = total(planner, before) - total(planner, out.after)
    assert out.adjustments[0].startswith(f"Shortened 2 clips by {ops._amount(got)} s in all")


@needs_ffmpeg
def test_keep_range_never_plays_two_overlapping_rows_it_made_exact_twice(planner, video) -> None:
    """main kept 4.5 s of the 1 s asked, 1.05 s of it twice."""
    before = [
        row("r0", video, 4.81, 6.87),
        row("r1", video, 5.69, 9.65),
        row("r2", video, 6.18, 10.0),
    ]
    out = apply(
        before,
        {"op": "keep_range", "edit_from": 2.22, "edit_to": 3.27, "exact": True},
        planner,
        video,
    )
    assert out.error is None
    assert replayed(planner, out.after) == []
    assert total(planner, out.after) == pytest.approx(1.05, abs=0.05)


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


def random_op(rng: random.Random, rows: list[dict[str, Any]], planner: Any) -> dict[str, Any]:
    """An exact trim (absolute or delta edges), shorten, cut_range or keep_range of ``rows``."""
    pick = rng.choice(rows)
    kind = rng.choice(["trim", "trim", "shorten", "cut_range", "keep_range"])
    if kind == "trim":
        op: dict[str, Any] = {"op": "trim", "id": pick["id"], "exact": True}
        for edge in rng.sample(["start", "end"], rng.randint(1, 2)):
            if rng.random() < 0.5:
                op[edge] = round(rng.uniform(pick["start"], pick["end"]), 2)
            else:
                op[f"{edge}_delta"] = round(rng.uniform(-1.0, 0.3), 2)
        return op
    if kind == "shorten":
        mode = rng.choice(["start", "end", "each", "evenly"])
        return {
            "op": "shorten",
            "seconds": round(rng.uniform(0.3, 2.0), 2),
            "from": mode,
            "exact": True,
        }
    a = round(rng.uniform(0.0, total(planner, rows) - 0.5), 2)
    return {"op": kind, "edit_from": a, "edit_to": a + 0.5 + rng.random(), "exact": True}


@needs_ffmpeg
def test_no_exact_op_plans_a_source_second_twice(planner, video) -> None:
    """Seeded: random rows (some exact), one exact op each; it is refused or replays nothing."""
    rng = random.Random(1409)
    went = 0
    for _ in range(24):
        rows = []
        for i in range(rng.randint(2, 4)):
            a = round(rng.uniform(0.0, 8.0), 2)
            end = round(min(10.0, a + rng.uniform(0.6, 5.0)), 2)
            rows.append(
                row(f"r{i}", video, a, end, **({"exact": True} if rng.random() < 0.15 else {}))
            )
        if replayed(planner, rows):
            continue  # exact rows of the layout itself overlap: nothing to keep
        op = random_op(rng, rows, planner)
        out = apply(rows, op, planner, video)
        if out.error is None:
            went += 1
            assert replayed(planner, out.after) == [], (rows, op, out.after)
    assert went >= 10


@needs_ffmpeg
def test_no_tighten_plans_a_source_second_twice(planner, video) -> None:
    """Seeded: a clip over the long pause (2.0-5.0) and clips mostly after it, whose leads and
    tails meet it, some exact; tighten splits clips into exact pieces and replays nothing
    (#1406 with _pin_neighbours)."""
    rng = random.Random(1406)
    went = 0
    for _ in range(16):
        rows = [row("t", video, round(rng.uniform(0.0, 1.9), 2), round(rng.uniform(5.1, 8.0), 2))]
        for i in range(rng.randint(1, 3)):
            a = round(rng.uniform(0.0, 8.0) if i == 0 else rng.uniform(4.5, 9.0), 2)
            end = round(min(10.0, a + rng.uniform(0.3, 3.0)), 2)
            exact = {"exact": True} if rng.random() < 0.15 else {}
            rows.append(row(f"r{i}", video, a, end, **exact))
        if replayed(planner, rows):
            continue
        op: dict[str, Any] = {
            "op": "tighten",
            "mode": "every_pause",
            "max_pause": round(rng.uniform(0.6, 1.05), 2),
        }
        if rng.random() < 0.3:
            op["ids"] = [rng.choice(rows)["id"]]
        out = apply(rows, op, planner, video)
        if out.error is None:
            went += 1
            assert replayed(planner, out.after) == [], (rows, op, out.after)
    assert went >= 5


def inside(video: Path) -> list[dict[str, Any]]:
    """A plain row r2 inside the exact r1: the export leaves r2 out (#1427)."""
    return [row("r1", video, 5.03, 8.44, exact=True), row("r2", video, 6.39, 7.33)]


def hiding(video: Path) -> list[dict[str, Any]]:
    """r1 hides r2 (inside it), which ends past the exact r3 (#1421)."""
    return [
        row("r1", video, 1.52, 4.5),
        row("r2", video, 1.84, 4.4),
        row("r3", video, 1.81, 4.32, exact=True),
    ]


def buried(video: Path) -> list[dict[str, Any]]:
    """r1 hides r2 (inside it), which lies inside the exact r3 too (#1427)."""
    return [
        row("r1", video, 1.52, 4.37),
        row("r2", video, 1.84, 4.0),
        row("r3", video, 1.81, 4.32, exact=True),
    ]


def pair_depths(planner: edges.EdgePlanner, rows: list[dict[str, Any]]) -> dict[tuple, float]:
    """``{(a, b): seconds}`` of footage two planned rows of a source play twice, one of them
    exact (more than 1 ms)."""
    plan = planner.plan(rows)
    out = {}
    for i, a in enumerate(rows):
        for b in rows[i + 1 :]:
            pa, pb = plan[a["id"]], plan[b["id"]]
            if a["source"] != b["source"] or not (a.get("exact") or b.get("exact")):
                continue
            if min(pa[1] - pa[0], pb[1] - pb[0]) <= EPS:
                continue  # hidden: plays nothing
            depth = min(pa[1], pb[1]) - max(pa[0], pb[0])
            if depth > 1e-3:
                out[(a["id"], b["id"])] = depth
    return out


@needs_ffmpeg
def test_a_plain_trim_out_of_an_exact_row_is_refused(planner, video) -> None:
    """r2's end at 9.0, past r1, would bring it back at 6.39-9.0: 2.05 s of r1 twice."""
    before = inside(video)
    out = apply(before, {"op": "trim", "id": "r2", "end": 9.0}, planner, video)
    assert out.error == f"op 1 (trim r2): {ops.REPLAYS_PLAIN}"
    assert ops.REPLAYS_PLAIN == (
        "the clip would play footage an exact clip next to it already plays; move its edge out "
        "of that clip"
    )


@needs_ffmpeg
@pytest.mark.parametrize(
    "op",
    [
        {"op": "trim", "id": "r2", "start_delta": 0.2},
        {"op": "trim", "id": "r2", "end_delta": -0.3},
        {"op": "trim", "id": "r2", "start_delta": -0.53},  # #1421's repro, still inside r1
    ],
)
def test_a_plain_trim_that_stays_inside_an_exact_row_goes_through_and_plays_nothing(
    planner, video, op
) -> None:
    """The export leaves r2 out before and after the trim, as a clip inside a plain one."""
    before = inside(video)
    out = apply(before, op, planner, video)
    assert out.error is None and out.adjustments == []
    assert set(visible(planner, out.after)) == {"r1"}
    assert pair_depths(planner, out.after) == {}
    assert not next(r for r in out.after if r["id"] == "r2").get("exact")


@needs_ffmpeg
def test_a_remove_takes_the_clip_it_hid_into_an_exact_row_with_it(planner, video) -> None:
    """#1421's repro: removing r1 brought r2 back over r3, playing r3's footage twice."""
    out = apply(hiding(video), {"op": "remove", "id": "r1"}, planner, video)
    assert out.error is None
    assert spans(out.after) == {"r3": (1.81, 4.32, True)}
    assert out.adjustments == ["Also removed 1 hidden clip."]
    assert out.range_removed == ["r2"]


@needs_ffmpeg
def test_a_remove_leaves_a_clip_inside_an_exact_row_left_out(planner, video) -> None:
    """r2 lies inside the exact r3 too: without r1 the export still leaves it out (#1427)."""
    out = apply(buried(video), {"op": "remove", "id": "r1"}, planner, video)
    assert out.error is None
    assert spans(out.after) == {"r2": (1.84, 4.0, False), "r3": (1.81, 4.32, True)}
    assert out.adjustments == [] and out.range_removed == []
    assert set(visible(planner, out.after)) == {"r3"}


@needs_ffmpeg
def test_a_keep_range_that_removes_the_hiding_clip_takes_the_hidden_one_too(planner, video) -> None:
    before = hiding(video)
    a, b = planner.plan(before)["r1"]  # r1 plays first; keep a stretch of r3, after it
    out = apply(
        before,
        {"op": "keep_range", "edit_from": b - a + 0.5, "edit_to": b - a + 1.0, "exact": True},
        planner,
        video,
    )
    assert out.error is None
    assert spans(out.after) == {"r3": (1.81, 4.32, True)}
    assert sorted(out.range_removed) == ["r1", "r2"]


@needs_ffmpeg
def test_a_remove_pins_a_clip_that_would_grow_into_an_exact_row(planner, video) -> None:
    """b was cut where a's padding met it; without a it would lead back into the exact w."""
    before = [
        row("a", video, 0.5, 4.0),
        row("b", video, 3.0, 7.0),
        row("w", video, 2.0, 3.8, exact=True),
    ]
    plan = planner.plan(before)
    out = apply(before, {"op": "remove", "id": "a"}, planner, video)
    assert out.error is None
    assert spans(out.after)["b"] == (*plan["b"], True)
    assert out.adjustments == ["1 clip next to it keeps its edges."]
    assert (
        pair_depths(planner, out.after).get(("b", "w"), 0.0)
        <= pair_depths(planner, before).get(("b", "w"), 0.0) + 1e-3
    )


@needs_ffmpeg
def test_a_plain_remove_far_from_every_exact_row_plans_nothing(
    planner, video, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = [
        row("a", video, 0.5, 4.0),
        row("b", video, 3.0, 7.0),
        row("w", video, 7.0 + ops.NEAR_S + 1, 70.0 + ops.NEAR_S, exact=True),
    ]
    calls = counted(planner, monkeypatch)
    out = apply(before, {"op": "remove", "id": "a"}, planner, video, length=200.0)
    assert out.error is None and calls == [] and out.adjustments == []
    trim = apply(
        before, {"op": "trim", "id": "b", "start_delta": -0.5}, planner, video, length=200.0
    )
    assert trim.error is None and calls == [] and trim.adjustments == []


@needs_ffmpeg
def test_plain_ops_without_exact_rows_are_left_as_they_were(planner, video) -> None:
    before = hiding(video)[:2]
    out = apply(before, {"op": "remove", "id": "r1"}, planner, video)
    assert out.error is None and out.adjustments == []
    assert spans(out.after) == {"r2": (1.84, 4.4, False)}


@needs_ffmpeg
def test_sequence_apply_refuses_a_plain_trim_into_an_exact_row(
    planner, video, tmp_path, capsys
) -> None:
    p = planner.project
    hl = {"style": "action", "sources": [{"path": str(video), "duration": 10.0}], "candidates": []}
    write(p / "highlights.json", json.dumps(hl))
    write(p / "ui" / "review.json", json.dumps({"segments": inside(video)}))
    items = write(tmp_path / "ops.json", json.dumps([{"op": "trim", "id": "r2", "end": 9.0}]))
    code, doc = run_json(capsys, ["sequence", "apply", "p", str(items)])
    assert (code, doc["error"]["code"]) == (1, "bad_args")
    assert doc["error"]["message"].endswith(ops.REPLAYS_PLAIN)
    saved = json.loads((p / "ui" / "review.json").read_text(encoding="utf-8"))["segments"]
    assert spans(saved) == spans(inside(video))


@needs_ffmpeg
def test_sequence_apply_removes_the_hidden_clip_with_the_one_that_hid_it(
    planner, video, tmp_path, capsys
) -> None:
    p = planner.project
    hl = {"style": "action", "sources": [{"path": str(video), "duration": 10.0}], "candidates": []}
    write(p / "highlights.json", json.dumps(hl))
    write(p / "ui" / "review.json", json.dumps({"segments": hiding(video)}))
    items = write(tmp_path / "ops.json", json.dumps([{"op": "remove", "id": "r1"}]))
    code, doc = run_json(capsys, ["sequence", "apply", "p", str(items)])
    assert code == 0, doc["error"]
    assert doc["outputs"]["adjustments"] == ["Also removed 1 hidden clip."]
    saved = json.loads((p / "ui" / "review.json").read_text(encoding="utf-8"))["segments"]
    assert spans(saved) == {"r3": (1.81, 4.32, True)}


def any_op(rng: random.Random, rows: list[dict[str, Any]], planner: Any) -> dict[str, Any]:
    """A plain or exact trim, remove, shorten, cut_range or keep_range of ``rows``."""
    kind = rng.choice(["trim", "trim", "remove", "range"])
    pick = rng.choice(rows)
    if kind == "remove":
        return {"op": "remove", "id": pick["id"]}
    if kind == "trim" and rng.random() < 0.6:
        edge = rng.choice(["start", "end"])
        return {"op": "trim", "id": pick["id"], f"{edge}_delta": round(rng.uniform(-1.0, 0.5), 2)}
    op = random_op(rng, rows, planner)
    if rng.random() < 0.5 and op["op"] != "trim":
        op.pop("exact")
    return op


def origin_of(rows: list[dict[str, Any]], r: dict[str, Any]) -> dict[str, Any] | None:
    """The row of ``rows`` ``r`` is, or the one its piece came from."""
    return next((x for x in rows if x["id"] == r["id"]), None) or next(
        (
            x
            for x in rows
            if x["source"] == r["source"]
            and x["label"] == r["label"]
            and x["start"] <= r["start"] + 1e-6
            and r["end"] <= x["end"] + 1e-6
        ),
        None,
    )


@needs_ffmpeg
def test_no_op_deepens_an_overlap_with_an_exact_row(planner, video) -> None:
    """Seeded: random rows with exact ones that may already overlap others; each op is refused
    or plays no pair with an exact row more twice than their rows did before (#1421)."""
    rng = random.Random(1421)
    went = deep_layouts = 0
    for _ in range(40):
        rows = []
        for i in range(rng.randint(2, 4)):
            a = round(rng.uniform(0.0, 8.0), 2)
            end = round(min(10.0, a + rng.uniform(0.6, 5.0)), 2)
            rows.append(
                row(f"r{i}", video, a, end, **({"exact": True} if rng.random() < 0.35 else {}))
            )
        was = pair_depths(planner, rows)
        deep_layouts += bool(was)
        plan0 = planner.plan(rows)
        op = any_op(rng, rows, planner)
        out = apply(rows, op, planner, video)
        if out.error is not None:
            continue
        went += 1
        for (a, b), depth in pair_depths(planner, out.after).items():
            ra, rb = (next(r for r in out.after if r["id"] == x) for x in (a, b))
            oa, ob = origin_of(rows, ra), origin_of(rows, rb)
            if oa is None or ob is None or oa["id"] == ob["id"]:
                continue
            pa, pb = plan0[oa["id"]], plan0[ob["id"]]
            before = min(pa[1], pb[1]) - max(pa[0], pb[0])
            if min(pa[1] - pa[0], pb[1] - pb[0]) <= EPS:
                before = 0.0
            assert depth <= max(before, 0.0) + 2e-3, (rows, op, out.after, (a, b))
    assert went >= 15 and deep_layouts >= 5


def test_a_remove_line_says_it_for_many_pinned_clips() -> None:
    """After a plain remove the clips are next to the removed one, so "it", not "them" (#1421)."""
    pins = ops._Pins(pinned=["b", "c"])
    assert ops._removed_line(pins) == ["2 clips next to it keep their edges."]


# -- the planner stops a plain row at an exact row (#1426) --------------------------------


def timed(planner: edges.EdgePlanner, smart: bool, speech: bool) -> edges.TimedPlanner:
    return planner.timed(edges.Timing(smart_tail=smart, speech_aware=speech))


@needs_ffmpeg
@pytest.mark.parametrize("smart", [True, False])
@pytest.mark.parametrize("speech", [True, False])
def test_a_plain_row_inside_an_exact_row_is_left_out(
    planner, video, smart, speech, caplog: pytest.LogCaptureFixture
) -> None:
    """#1427's repro: p 6.39-7.33 inside the exact w 5.03-8.44 played 6.39-7.33 twice. Under
    every setting the export leaves p out, as a clip inside a plain one: zero length, with the
    reason a dropped clip has, and a WARNING naming both clips."""
    rows = inside(video)
    plan, reasons = timed(planner, smart, speech).explain(rows)
    assert plan == {"r1": (5.03, 8.44), "r2": (6.39, 6.39)}
    assert reasons["r2"] == "inside another clip"
    assert "Dropped 002_r2.mp4: its range lies inside the exact clip 001_r1.mp4" in caplog.text


@needs_ffmpeg
def test_a_lead_stops_at_an_exact_piece_an_op_made(planner, video) -> None:
    """#1424's seed 12: an exact cut_range leaves r1 as the exact piece 4.851-5.02; r0 5.55-6.73
    led 0.169 s into it. Now r0 starts at 5.55 and the op replays nothing."""
    rows = [row("r0", video, 5.55, 6.73), row("r1", video, 4.851, 5.02, exact=True)]
    assert planner.plan(rows)["r0"][0] == 5.55
    before = [row("r0", video, 5.55, 6.73), row("r1", video, 3.36, 5.02)]
    out = apply(before, {"op": "cut_range", "edit_from": 1.52, "edit_to": 2.92, "exact": True},
                planner, video)  # fmt: skip
    assert out.error is None
    assert replayed(planner, out.after) == []
    assert pair_depths(planner, out.after) == {}


@needs_ffmpeg
@pytest.mark.parametrize("smart", [True, False])
def test_a_speech_aware_lead_stops_at_an_exact_row(planner, video, smart) -> None:
    """q 5.3-6.5 led back to 4.85 (into the word at 5.0-5.5) over the exact x 4.0-5.2."""
    rows = [row("x", video, 4.0, 5.2, exact=True), row("q", video, 5.3, 6.5)]
    assert timed(planner, smart, True).plan(rows)["q"][0] == 5.3
    assert replayed(planner, rows) == []


@needs_ffmpeg
@pytest.mark.parametrize(("smart", "end"), [(True, 5.9), (False, 5.8)])
def test_a_speech_aware_end_stops_at_an_exact_row(planner, video, smart, end) -> None:
    """q 4.0-5.8 ended at 6.4 (past the word at 5.6-6.0) inside the exact x 5.9-8.0; it may
    still grow up to x (its smart tail does)."""
    rows = [row("q", video, 4.0, 5.8), row("x", video, 5.9, 8.0, exact=True)]
    assert timed(planner, smart, True).plan(rows)["q"] == (4.0, end)
    assert replayed(planner, rows) == []


@needs_ffmpeg
def test_an_exact_row_inside_a_plain_row_sets_no_limit(planner, video) -> None:
    """Growing q does not deepen the overlap with x, which q holds whole: q plans as alone."""
    alone = planner.plan([row("q", video, 1.0, 8.0)])["q"]
    rows = [row("q", video, 1.0, 8.0), row("x", video, 3.0, 4.0, exact=True)]
    assert planner.plan(rows)["q"] == alone == (1.0, 9.1)


def walled(video: Path) -> list[dict[str, Any]]:
    """The exact x 5.0-8.4 and a plain row p far before it (#1425)."""
    return [row("p", video, 0.5, 2.0), row("x", video, 5.0, 8.4, exact=True)]


def moment(mid: str, src: Path, start: float, end: float) -> dict[str, Any]:
    return {"id": mid, "source": str(src), "start": start, "end": end, "label": mid, "score": 50}


@needs_ffmpeg
@pytest.mark.parametrize(
    ("span", "op"),
    [
        ((6.0, 9.0), {"op": "add", "id": "m"}),  # the repro: 6.0-8.4 of x twice
        ((6.0, 7.0), {"op": "add", "id": "m"}),  # wholly inside x
        ((3.0, 6.0), {"op": "add", "id": "m", "at": 1}),  # its end into x
        ((6.0, 9.0), {"op": "add", "id": "m", "exact": True}),  # exact without edges: plain
        ((6.0, 9.0), {"op": "add", "id": "m", "start": 6.2}),  # its own edges, moved a little
    ],
)
def test_a_plain_add_that_plays_an_exact_rows_footage_is_refused(planner, video, span, op) -> None:
    out = apply(walled(video), op, planner, video, moments=[moment("m", video, *span)])
    assert out.error == f"op 1 (add m): {ops.REPLAYS_PLAIN}"
    assert out.after is None


@needs_ffmpeg
@pytest.mark.parametrize("span", [(8.4, 9.6), (3.0, 5.0)])
def test_a_plain_add_that_meets_an_exact_rows_edge_goes_through(planner, video, span) -> None:
    out = apply(
        walled(video), {"op": "add", "id": "m"}, planner, video, moments=[moment("m", video, *span)]
    )
    assert out.error is None and out.adjustments == []
    assert spans(out.after)["m"] == (*span, False)
    assert pair_depths(planner, out.after) == {}


@needs_ffmpeg
def test_a_plain_add_over_an_exact_row_of_another_source_goes_through(
    planner, video, tmp_path
) -> None:
    other = tmp_path / "videos" / "other.mp4"
    shutil.copy(video, other)
    out = apply(
        walled(video),
        {"op": "add", "id": "m"},
        planner,
        video,
        other,
        moments=[moment("m", other, 6.0, 9.0)],
    )
    assert out.error is None and out.adjustments == []
    assert spans(out.after)["m"] == (6.0, 9.0, False)


@needs_ffmpeg
@pytest.mark.parametrize(
    "op",
    [
        {"op": "add_range", "source": "{v}", "start": 6.0, "end": 9.0},
        {"op": "add", "id": "m", "start": 6.0, "end": 9.0, "exact": True},
    ],
)
def test_an_exact_add_over_an_exact_row_is_left_to_the_exact_rules(planner, video, op) -> None:
    """An exact add is not a plain row: the plain add's rule leaves it alone (#1425)."""
    op = {k: (str(video) if v == "{v}" else v) for k, v in op.items()}
    out = apply(walled(video), op, planner, video, moments=[moment("m", video, 6.0, 9.0)])
    assert out.error is None
    added = next(r for r in out.after if r["id"] not in ("p", "x"))
    assert (added["start"], added["end"], added.get("exact")) == (6.0, 9.0, True)


@needs_ffmpeg
@pytest.mark.parametrize(
    "first",
    [
        {"op": "remove", "id": "x"},
        {"op": "trim", "id": "x", "end": 5.9, "exact": True},
    ],
)
def test_a_plain_add_after_an_op_that_takes_the_exact_row_away_goes_through(
    planner, video, first
) -> None:
    """The ops apply in order: the add is checked against the rows the op before it left."""
    moments = [moment("m", video, 6.0, 9.0)]
    out = apply(walled(video), [first, {"op": "add", "id": "m"}], planner, video, moments=moments)
    assert out.error is None
    assert spans(out.after)["m"] == (6.0, 9.0, False)
    assert pair_depths(planner, out.after) == {}
    late = apply(walled(video), [{"op": "add", "id": "m"}, first], planner, video, moments=moments)
    assert late.error == f"op 1 (add m): {ops.REPLAYS_PLAIN}"


@needs_ffmpeg
def test_sequence_apply_refuses_a_plain_add_into_an_exact_row(
    planner, video, tmp_path, capsys
) -> None:
    p = planner.project
    hl = {
        "style": "action",
        "sources": [{"path": str(video), "duration": 10.0}],
        "candidates": [{**moment("h001", video, 6.0, 9.0), "label": "late"}],
    }
    write(p / "highlights.json", json.dumps(hl))
    write(p / "ui" / "review.json", json.dumps({"segments": walled(video)}))
    before = (p / "ui" / "review.json").read_bytes()
    items = write(tmp_path / "ops.json", json.dumps([{"op": "add", "id": "h001"}]))
    code, doc = run_json(capsys, ["sequence", "apply", "p", str(items)])
    assert (code, doc["error"]["code"]) == (1, "bad_args")
    assert doc["error"]["message"] == f"op 1 (add h001): {ops.REPLAYS_PLAIN}"
    assert (p / "ui" / "review.json").read_bytes() == before


def plain_add_layouts(seed: int, planner: Any, video: Path) -> tuple[int, int]:
    """Seeded: random rows (some exact) and a moment that may overlap them; a plain add of it
    after an optional other op is refused or plays none of an exact row's footage, and no pair
    with an exact row plays more twice than the rows before the add did. ``(went, refused)``."""
    rng = random.Random(seed)
    went = refused = 0
    for _ in range(25):
        rows = []
        for i in range(rng.randint(1, 4)):
            a = round(rng.uniform(0.0, 8.0), 2)
            end = round(min(10.0, a + rng.uniform(0.6, 5.0)), 2)
            rows.append(
                row(f"r{i}", video, a, end, **({"exact": True} if rng.random() < 0.4 else {}))
            )
        a = round(rng.uniform(0.0, 8.5), 2)
        m = moment("m", video, a, round(min(10.0, a + rng.uniform(0.6, 4.0)), 2))
        add: dict[str, Any] = {"op": "add", "id": "m", "at": rng.randint(1, len(rows) + 1)}
        if rng.random() < 0.2:
            add["exact"] = True  # without edges: still a plain row
        many = [any_op(rng, rows, planner), add] if rng.random() < 0.3 else [add]
        first = apply(rows, many[:-1], planner, video) if len(many) > 1 else None
        if first is not None and first.error is not None:
            continue
        given = first.after if first is not None else rows
        out = apply(rows, many, planner, video, moments=[m])
        if out.error is not None:
            assert out.error.endswith(ops.REPLAYS_PLAIN), (rows, many, out.error)
            refused += 1
            continue
        went += 1
        was = {frozenset(k): v for k, v in pair_depths(planner, given).items()}
        for pair, depth in pair_depths(planner, out.after).items():
            limit = 0.0 if "m" in pair else was.get(frozenset(pair), 0.0)
            assert depth <= limit + 2e-3, (rows, many, out.after, pair)
    return went, refused


@needs_ffmpeg
def test_no_plain_add_plays_an_exact_rows_footage(planner, video) -> None:
    went, refused = plain_add_layouts(1425, planner, video)
    assert went >= 5 and refused >= 3


@needs_ffmpeg
@pytest.mark.parametrize(
    ("span", "refused"),
    [
        ((4.0, 7.0), False),  # the edges the row had: the layout's overlap, as with a move
        ((4.0, 6.0), False),  # shallower than it had
        ((4.0, 7.9), True),  # deeper into x than it had
    ],
)
def test_a_row_removed_and_added_back_keeps_the_overlap_it_had(
    planner, video, span, refused
) -> None:
    """The overlap a row had with an exact row before the proposal is not the add's (#1425)."""
    rows = [*walled(video), row("m", video, 4.0, 7.0)]
    rows.insert(1, rows.pop())  # p, m, x
    moved = apply(rows, {"op": "move", "id": "m", "to": 3}, planner, video)
    assert moved.error is None
    back = [{"op": "remove", "id": "m"}, {"op": "add", "id": "m", "at": 3}]
    out = apply(rows, back, planner, video, moments=[moment("m", video, *span)])
    if refused:
        assert out.error == f"op 2 (add m): {ops.REPLAYS_PLAIN}"
    else:
        assert out.error is None
        assert spans(out.after)["m"] == (*span, False)


FLOAT_S = 1e-9  # an overlap of exactly ``tol`` is within it, despite float noise (#1714)


def replays_cut(
    planner: Any,
    before: list[dict[str, Any]],
    out: Any,
    first: float,
    last: float,
    plans: tuple[dict, dict] | None = None,
    tol: float = 2e-3,
) -> list[tuple[str, float, float]]:
    """The rows of ``out.after`` whose planned range plays footage the cut of edit seconds
    ``first``-``last`` took out of another row (what a row of ``before`` played there and its
    own rows after no longer play), as ``(id, start, end)`` of the overlap (#1433). ``plans``:
    the plans of ``before`` and ``out.after`` when already made; ``tol``: the least overlap
    named."""
    plan0, plan = plans or (planner.plan(before), planner.plan(out.after))
    parents = {r["id"]: r["label"] for r in out.after}  # a split piece keeps its row's label
    taken = []
    for r, (e0, e1) in zip(before, ops.amounts.edit_map(before, plan0), strict=True):
        a, b = max(first, e0), min(last, e1)
        if b - a <= 1e-3:
            continue
        ps = plan0[r["id"]][0]
        lo, hi = ps + a - e0, ps + b - e0
        own = sorted(plan[x["id"]] for x in out.after if parents.get(x["id"]) == r["id"])
        for s, e in own:  # what its own rows still play is not taken
            if s > lo:
                taken.append((r["id"], r["source"], lo, min(s, hi)))
            lo = max(lo, e)
        if lo < hi:
            taken.append((r["id"], r["source"], lo, hi))
    return [
        (x["id"], max(a, plan[x["id"]][0]), min(b, plan[x["id"]][1]))
        for x in out.after
        for rid, src, a, b in taken
        if x["source"] == src
        and parents.get(x["id"]) != rid
        and min(b, plan[x["id"]][1]) - max(a, plan[x["id"]][0]) > tol + FLOAT_S
    ]


def plays_cut(
    planner: Any,
    before: list[dict[str, Any]],
    out: Any,
    first: float,
    last: float,
    plans: tuple[dict, dict] | None = None,
    tol: float = 2e-3,
) -> list[tuple[str, float, float]]:
    """The rows of ``out.after`` whose planned range plays footage the exact cut of edit seconds
    ``first``-``last`` took, the row it took it from included (a planned tail or lead it took:
    #1461): what a row of ``before`` played there, unless it is an exact row the cut left whole;
    as ``(id, start, end)`` of the overlap. ``plans``: the plans of ``before`` and ``out.after``
    when already made; ``tol``: the least overlap named (an op takes a cut edge within
    ``ops.EDGE_S`` of a clip's edge as at it)."""
    plan0, plan = plans or (planner.plan(before), planner.plan(out.after))
    kept = {r["id"]: r for r in out.after}
    taken = []
    for r, (e0, e1) in zip(before, ops.amounts.edit_map(before, plan0), strict=True):
        a, b = max(first, e0), min(last, e1)
        if b - a > 1e-3 and not (r.get("exact") and kept.get(r["id"]) == r):
            ps = plan0[r["id"]][0]
            taken.append((r["source"], ps + a - e0, ps + b - e0))
    return [
        (x["id"], max(a, plan[x["id"]][0]), min(b, plan[x["id"]][1]))
        for x in out.after
        for src, a, b in taken
        if x["source"] == src
        and min(b, plan[x["id"]][1]) - max(a, plan[x["id"]][0]) > tol + FLOAT_S
    ]


@needs_ffmpeg
def test_an_exact_cut_that_removes_a_row_keeps_its_footage_out(planner, video) -> None:
    """r0 0.36-2.58 plans to 3.07, where r1 starts; the cut (edit 2.71-4.0, from r0's planned
    end) removes r1 whole and makes r2 exact from 4.68. r0's tail, no longer held by r1, would
    run on to 4.68 over r1's footage: r0 keeps its edges instead, and the cut footage stays out
    (#1433). The cut started at edit 2.23 before #1461, in r0's tail, which r0 then kept."""
    before = [
        row("r0", video, 0.36, 2.58),
        row("r1", video, 3.07, 3.86),
        row("r2", video, 4.18, 5.3),
    ]
    plan0 = planner.plan(before)
    out = apply(
        before,
        {"op": "cut_range", "edit_from": 2.71, "edit_to": 4.0, "exact": True},
        planner,
        video,
    )
    assert out.error is None
    after = spans(out.after)
    assert "r1" not in after and after["r2"][2] is True
    assert after["r0"] == (*(round(t, 3) for t in plan0["r0"]), True)
    assert planner.plan(out.after)["r0"] == plan0["r0"]
    assert replays_cut(planner, before, out, 2.71, 4.0) == []
    assert plays_cut(planner, before, out, 2.71, 4.0) == []
    assert replayed(planner, out.after) == []
    assert any("1 clip next to it keeps its edges" in line for line in out.adjustments)


@needs_ffmpeg
def test_an_exact_cut_of_a_whole_row_alone_keeps_its_footage_out(planner, video) -> None:
    """The cut takes r1's whole planned range and nothing of r0 or r2, so no row is made exact:
    r0's tail would still fill the gap r1 left. r0 keeps its edges (#1433)."""
    before = [
        row("r0", video, 0.36, 2.58),
        row("r1", video, 3.07, 3.86),
        row("r2", video, 4.18, 5.3),
    ]
    edit = ops.amounts.edit_map(before, planner.plan(before))
    first, last = edit[1]
    op = {"op": "cut_range", "edit_from": first, "edit_to": last, "exact": True}
    out = apply(before, op, planner, video)
    assert out.error is None
    assert "r1" not in spans(out.after)
    assert replays_cut(planner, before, out, first, last) == []
    assert replayed(planner, out.after) == []


LAYOUTS = 80
TAIL_LAYOUTS = 15
MORE_S = 0.1  # the most an exact cut may take beyond what it asked (#1464)


def layout(rng: random.Random, video: Path) -> list[dict[str, Any]]:
    """2 to 4 random rows of ``video``, about 15% of them exact."""
    rows = []
    for i in range(rng.randint(2, 4)):
        a = round(rng.uniform(0.0, 8.5), 2)
        end = round(min(10.0, a + rng.uniform(0.4, 2.5)), 2)
        rows.append(row(f"r{i}", video, a, end, **({"exact": True} if rng.random() < 0.15 else {})))
    return rows


def tail_or_lead(
    rows: list[dict[str, Any]], plan: dict[str, tuple[float, float]]
) -> list[tuple[float, float]]:
    """The edit seconds of each plain row's planned tail (past its end) and lead (before its
    start) of more than 0.15 s."""
    out = []
    for r, (e0, e1) in zip(rows, ops.amounts.edit_map(rows, plan), strict=True):
        ps, pe = plan[r["id"]]
        if r.get("exact") or e1 <= e0:
            continue
        if pe - r["end"] > 0.15:
            out.append((e1 - (pe - r["end"]), e1))
        if r["start"] - ps > 0.15:
            out.append((e0, e0 + r["start"] - ps))
    return out


def lead_of(
    rows: list[dict[str, Any]], plan: dict[str, tuple[float, float]]
) -> list[tuple[float, float]]:
    """Per row, the edit seconds of a plain row's planned lead (before its start) of more than
    0.15 s; ``(0, 0)`` for the others."""
    out = []
    for r, (e0, e1) in zip(rows, ops.amounts.edit_map(rows, plan), strict=True):
        ps = plan[r["id"]][0]
        lead = r["start"] - ps
        out.append((e0, e0 + lead) if not r.get("exact") and e1 > e0 and lead > 0.15 else (0, 0))
    return out


def plays_new(
    before: list[dict[str, Any]], plan0: dict, after: list[dict[str, Any]], plan: dict
) -> list[str]:
    """The plain rows of ``after`` that play footage no row of ``before`` played."""
    out = []
    for r in after:
        s, e = plan[r["id"]]
        if r.get("exact") or e - s <= EPS:
            continue
        was = sorted(
            plan0[x["id"]]
            for x in before
            if x["source"] == r["source"] and plan0[x["id"]][1] > plan0[x["id"]][0]
        )
        at, new = s, 0.0
        for a, b in was:
            new += max(0.0, min(a, e) - at) if a > at else 0.0
            at = max(at, b)
        new += max(0.0, e - at)
        if new > 0.01:
            out.append(r["id"])
    return out


@needs_ffmpeg
def test_no_exact_cut_plays_footage_it_cut(planner, video) -> None:
    """Seeded, as the probe of #1433: random rows (some exact), one exact cut_range each, half
    of them over a whole row (an exact one where there is one) and a little of its neighbours;
    no row plays footage the cut took, out of another row or out of its own planned tail or
    lead (#1461). Then cuts inside a plain row's planned tail or lead only: each goes through
    and takes at least what it asked (#1461). Either way it takes at most 0.1 s more than it
    asked: an exact piece keeps its planned lead or tail at an edge the cut did not set (#1464).
    Last, with 1.5 s pads, cuts from inside a plain row's lead into its body: each is refused,
    or no plain row plays footage the edit did not have and it cuts what it asked within 0.1 s
    (#1464 R1)."""
    rng = random.Random(1437)
    went = 0
    for _ in range(LAYOUTS):
        rows = layout(rng, video)
        plan0 = planner.plan(rows)
        if replayed(planner, rows, plan0):
            continue
        t0 = total(planner, rows, plan0)
        if rng.random() < 0.5:
            edit = ops.amounts.edit_map(rows, plan0)
            shown = [(r, s) for r, s in zip(rows, edit, strict=True) if s[1] > s[0]]
            e0, e1 = rng.choice([s for r, s in shown if r.get("exact")] or [s for _r, s in shown])
            a = round(max(0.0, e0 - rng.uniform(0.0, 0.6)), 2)
            b = round(e1 + rng.uniform(0.0, 0.6), 2)
        else:
            a = round(rng.uniform(0.0, total(planner, rows, plan0) - 0.5), 2)
            b = round(a + 0.5 + rng.uniform(0.0, 2.0), 2)
        out = apply(
            rows, {"op": "cut_range", "edit_from": a, "edit_to": b, "exact": True}, planner, video
        )
        if out.error is None:
            went += 1
            plan = planner.plan(out.after)
            assert replays_cut(planner, rows, out, a, b, (plan0, plan)) == [], (rows, a, b)
            assert plays_cut(planner, rows, out, a, b, (plan0, plan)) == [], (rows, a, b)
            assert replayed(planner, out.after, plan) == [], (rows, a, b, out.after)
            cut = t0 - total(planner, out.after, plan)
            assert cut <= min(b, t0) - a + MORE_S, (rows, a, b, out.after)
    assert went >= LAYOUTS // 2
    rng = random.Random(1461)
    tails = 0
    while tails < TAIL_LAYOUTS:
        rows = layout(rng, video)
        plan0 = planner.plan(rows)
        found = tail_or_lead(rows, plan0)
        if replayed(planner, rows, plan0) or not found:
            continue
        tails += 1
        x0, x1 = rng.choice(found)
        a = round(rng.uniform(x0, x1 - 0.12), 3)
        b = round(rng.uniform(a + 0.1, x1), 3)
        out = apply(
            rows, {"op": "cut_range", "edit_from": a, "edit_to": b, "exact": True}, planner, video
        )
        assert out.error is None, (rows, a, b, out.error)
        plan = planner.plan(out.after)
        assert plays_cut(planner, rows, out, a, b, (plan0, plan)) == [], (rows, a, b)
        assert replayed(planner, out.after, plan) == [], (rows, a, b, out.after)
        cut = total(planner, rows, plan0) - total(planner, out.after, plan)
        assert b - a - 1e-3 <= cut <= b - a + MORE_S, (rows, a, b, out.after)
    # cuts from inside a padded lead into the clip's body: refused, or no clip plays footage
    # the edit did not have and the cut is what it asked within 0.1 s (#1464 R1)
    padded = padded_no_tail(planner)
    rng = random.Random(1469)
    leads = refused = 0
    while leads < TAIL_LAYOUTS:
        rows = layout(rng, video)
        plan0 = padded.plan(rows)
        found = [
            (x0, x1, e1)
            for (x0, x1), (_e0, e1) in zip(
                lead_of(rows, plan0), ops.amounts.edit_map(rows, plan0), strict=True
            )
            if x1 > x0
        ]
        if replayed(padded, rows, plan0) or not found:
            continue
        leads += 1
        x0, x1, e1 = rng.choice(found)
        a = round(rng.uniform(x0, x1 - 0.12), 3)
        b = round(rng.uniform(x1, e1), 3)
        out = apply(
            rows, {"op": "cut_range", "edit_from": a, "edit_to": b, "exact": True}, padded, video
        )
        if out.error is not None:
            assert ops.NEW_FOOTAGE in out.error or ops.REPLAYS in out.error, (rows, a, b, out.error)
            refused += 1
            continue
        plan = padded.plan(out.after)
        assert plays_new(rows, plan0, out.after, plan) == [], (rows, a, b, out.after)
        assert plays_cut(padded, rows, out, a, b, (plan0, plan)) == [], (rows, a, b)
        assert replayed(padded, out.after, plan) == [], (rows, a, b, out.after)
        cut = total(padded, rows, plan0) - total(padded, out.after, plan)
        assert b - a - MORE_S <= cut <= b - a + MORE_S, (rows, a, b, out.after)
    assert refused < leads


@needs_ffmpeg
def test_an_exact_cut_that_removes_an_exact_row_keeps_its_footage_out(planner, video) -> None:
    """The cut (edit 2.96-3.58) removes the exact r2 4.54-4.97 whole. r0 5.14-5.98, whose lead
    stopped at r2, would lead back over r2's footage: it keeps its edges (#1433 R1)."""
    before = [
        row("r0", video, 5.14, 5.98),
        row("r1", video, 1.7, 3.41),
        row("r2", video, 4.54, 4.97, exact=True),
    ]
    plan0 = planner.plan(before)
    op = {"op": "cut_range", "edit_from": 2.96, "edit_to": 3.58, "exact": True}
    out = apply(before, op, planner, video)
    assert out.error is None
    assert "r2" not in spans(out.after)
    plan = planner.plan(out.after)
    assert plan["r0"][0] >= 4.97 - 1e-3 and plan["r0"] == plan0["r0"]
    assert replays_cut(planner, before, out, 2.96, 3.58) == []
    assert replayed(planner, out.after) == []


@needs_ffmpeg
def test_an_exact_shorten_that_removes_a_row_keeps_its_footage_out(
    planner, video, tmp_path
) -> None:
    """Shortening 1.55 s from the start removes r0 2.42-4.36 whole; r1 1.87-2.33, whose tail
    stopped at r0, would run on over r0's footage: it keeps its edges (#1433 R1)."""
    other = tmp_path / "videos" / "other.mp4"
    shutil.copy(video, other)
    before = [
        row("r0", video, 2.42, 4.36),
        row("r1", video, 1.87, 2.33),
        row("r2", video, 5.63, 7.15),
        row("s0", other, 0.5, 2.0),
        row("s1", other, 3.0, 4.5),
    ]
    plan0 = planner.plan(before)
    op = {"op": "shorten", "seconds": 1.55, "from": "start", "exact": True}
    out = apply(before, op, planner, video, other)
    assert out.error is None
    assert "r0" not in spans(out.after)
    gone = plan0["r0"]
    for rid, (src, s, e) in visible(planner, out.after).items():
        if src == str(video):
            assert min(e, gone[1]) - max(s, gone[0]) <= 2e-3, (rid, (s, e), gone)
    assert replayed(planner, out.after) == []


@needs_ffmpeg
def test_an_exact_cut_inside_a_rows_tail_keeps_the_rest_of_the_tail(planner, video) -> None:
    """r0 1.0-2.47 plans to 3.58 with its smart tail; the cut (edit 1.8-2.3) takes 2.8-3.3 of
    that tail only. Left plain, r0 planned the tail back and the cut footage played, or the cut
    was refused as making the edit longer (#1461): r0 is exact up to 2.8 now, and the rest of
    its tail (3.3-3.58) is an exact piece of its own, so the edit is the 0.5 s asked shorter
    (before #1464 that rest went with the cut: 0.78 s)."""
    before = [
        row("r0", video, 1.0, 2.47),
        row("r1", video, 3.58, 4.85),
        row("r2", video, 5.39, 7.17),
        row("r3", video, 8.33, 9.9),
    ]
    op = {"op": "cut_range", "edit_from": 1.8, "edit_to": 2.3, "exact": True}
    out = apply(before, op, planner, video)
    assert out.error is None
    after = spans(out.after)
    piece = next(rid for rid in after if rid not in {r["id"] for r in before})
    assert after == {
        "r0": (1.0, 2.8, True),
        piece: (3.3, 3.58, True),
        "r1": (3.58, 4.85, False),
        "r2": (5.39, 7.17, False),
        "r3": (8.33, 9.9, False),
    }
    assert total(planner, before) - total(planner, out.after) == pytest.approx(0.5, abs=0.01)
    assert plays_cut(planner, before, out, 1.8, 2.3) == []
    assert replayed(planner, out.after) == []
    assert out.adjustments == [
        "Cut 0:01.8\u20130:02.3 of the edit: shortened 1, split 1; 0.5 s cut."
    ]


@needs_ffmpeg
def test_an_exact_cut_inside_a_lead_that_frees_a_neighbours_tail_pins_it(planner, video) -> None:
    """With 1.5 s pads r0 3.0-4.0 plans 2.1-5.5 and r1 7.0-8.0 plans from 6.1; the cut (edit
    3.6-4.0) takes 6.3-6.7 of r1's lead. r1 keeps the lead before it (6.1-6.3) and its padded
    tail (#1464), so r0's tail, which the export stopped at 5.5, would run on to 6.1 over
    footage the edit never played: refused before #1705, r0 keeps its planned edges now. Before
    #1464 the rest of the lead and r1's padded tail went too (2.1 s cut of the 0.4 s asked).
    Cutting the whole lead (edit 3.4-4.0) goes through: r0's tail meets the cut footage, so it
    keeps its edges (#1461), and the edit is the 0.6 s asked shorter."""
    padded = padded_no_tail(planner)
    before = [row("r0", video, 3.0, 4.0), row("r1", video, 7.0, 8.0)]
    op = {"op": "cut_range", "edit_from": 3.6, "edit_to": 4.0, "exact": True}
    out = apply(before, op, padded, video)
    assert out.error is None, out.error
    after = spans(out.after)
    piece = next(rid for rid in after if rid not in ("r0", "r1"))
    assert after == {"r0": (2.1, 5.5, True), "r1": (6.1, 6.3, True), piece: (6.7, 9.5, True)}
    assert total(padded, before) - total(padded, out.after) == pytest.approx(0.4, abs=0.01)
    assert plays_cut(padded, before, out, 3.6, 4.0) == []
    assert out.adjustments == [
        "Cut 0:03.6\u20130:04.0 of the edit: shortened 1, split 1; 0.4 s cut; 1 clip next to "
        "it keeps its edges."
    ]
    op = {"op": "cut_range", "edit_from": 3.4, "edit_to": 4.0, "exact": True}
    out = apply(before, op, padded, video)
    assert out.error is None
    assert spans(out.after) == {"r0": (2.1, 5.5, True), "r1": (6.7, 9.5, True)}
    assert total(padded, before) - total(padded, out.after) == pytest.approx(0.6, abs=0.01)
    assert plays_cut(padded, before, out, 3.4, 4.0) == []
    assert replayed(padded, out.after) == []
    assert out.adjustments == [
        "Cut 0:03.4\u20130:04.0 of the edit: shortened 1; 0.6 s cut; 1 clip next to it keeps "
        "its edges."
    ]


@needs_ffmpeg
def test_an_exact_cut_in_a_padded_tail_cuts_only_what_it_asked(planner, video) -> None:
    """With 1.5 s pads r0 1.0-2.0 plans 0.0-3.5; the exact cut (edit 3.0-3.4) takes 3.0-3.4 of
    its tail. r0 keeps its lead (0.0-1.0), an edge no cut touched, and the tail after the cut
    is an exact piece (3.4-3.5): 0.4 s cut, as asked. Before #1464 the lead went too, and the
    line said 1.5 s "as an exact clip drops its lead or tail" (#1461 R1)."""
    padded = padded_no_tail(planner)
    before = [row("r0", video, 1.0, 2.0), row("r1", video, 6.0, 7.0)]
    op = {"op": "cut_range", "edit_from": 3.0, "edit_to": 3.4, "exact": True}
    out = apply(before, op, padded, video)
    assert out.error is None
    after = spans(out.after)
    piece = next(rid for rid in after if rid not in {r["id"] for r in before})
    assert after == {"r0": (0.0, 3.0, True), piece: (3.4, 3.5, True), "r1": (6.0, 7.0, False)}
    assert total(padded, before) - total(padded, out.after) == pytest.approx(0.4, abs=0.01)
    assert out.adjustments == [
        "Cut 0:03.0\u20130:03.4 of the edit: shortened 1, split 1; 0.4 s cut."
    ]


@needs_ffmpeg
@pytest.mark.parametrize(
    ("side", "after"),
    [("start", {"r0": (1.6, 4.0, True)}), ("end", {"r2": (7.7, 8.4, True)})],
)
def test_an_exact_shorten_keeps_the_planned_edge_it_did_not_set(planner, video, side, after):
    """r0 1.0-2.5 plans to 4.0 with its tail, r2 7.5-9.0 from 7.7. Shortening the opening (or
    the close) by 0.6 s exactly cuts r0's start (r2's end) and keeps its planned tail (lead):
    0.6 s cut, as asked. Before #1464 the exact clip dropped it too (1.6 s or 0.4 s cut)."""
    before = [row("r0", video, 1.0, 2.5), row("r1", video, 4.0, 6.0), row("r2", video, 7.5, 9.0)]
    op = {"op": "shorten", "seconds": 0.6, "from": side, "exact": True}
    out = apply(before, op, planner, video)
    assert out.error is None
    assert {k: v for k, v in spans(out.after).items() if v[2]} == after
    assert total(planner, before) - total(planner, out.after) == pytest.approx(0.6, abs=0.01)
    assert replayed(planner, out.after) == []
    assert out.adjustments == [
        f"Shortened the {'opening' if side == 'start' else 'close'} of the edit by 0.6 s "
        "(0.6 s asked): shortened 1."
    ]


@needs_ffmpeg
@pytest.mark.parametrize("last", [4.5, 4.7, 5.0, 6.0, 6.8])
def test_an_exact_cut_from_a_lead_into_the_clip_pins_the_neighbour_that_runs_on(
    planner, video, last
) -> None:
    """With 1.5 s pads r0 3.0-4.0 plays 2.1-5.5 and r1 7.0-8.0 plays 6.1-9.5. A cut from inside
    r1's lead (edit 3.6) into its body leaves r1 an exact stub of that lead (6.1-6.3); r0's
    tail, held at 5.5 by r1's lead before, would run on to 6.1 over footage the edit never
    played. That was refused (#1464 R1); r0 keeps its planned edges now (pinned) and the cut
    takes what was asked (#1705)."""
    padded = padded_no_tail(planner)
    before = [row("r0", video, 3.0, 4.0), row("r1", video, 7.0, 8.0)]
    plan0 = padded.plan(before)
    op = {"op": "cut_range", "edit_from": 3.6, "edit_to": last, "exact": True}
    out = apply(before, op, padded, video)
    assert out.error is None, out.error
    after = spans(out.after)
    assert after["r0"] == (2.1, 5.5, True) and after["r1"] == (6.1, 6.3, True)
    rest = {rid: v for rid, v in after.items() if rid not in ("r0", "r1")}
    assert list(rest.values()) == ([] if last >= 6.8 else [(round(last + 2.7, 3), 9.5, True)])
    plan = padded.plan(out.after)
    assert plays_new(before, plan0, out.after, plan) == []
    assert plays_cut(padded, before, out, 3.6, last, (plan0, plan)) == []
    assert replays_cut(padded, before, out, 3.6, last, (plan0, plan)) == []
    assert replayed(padded, out.after, plan) == []
    took = total(padded, before, plan0) - total(padded, out.after, plan)
    assert took == pytest.approx(last - 3.6, abs=0.01)
    assert len(out.adjustments) == 1 and out.adjustments[0].endswith(
        "; 1 clip next to it keeps its edges."
    ), out.adjustments


def refusal(op: dict[str, Any], seconds: float, start: float | None = None) -> str:
    """The NEW_FOOTAGE refusal of ``op``; ``start``: the edit second a cut is told to start at
    (None: only a remove op)."""
    keep = op["op"] == "keep_range"
    fix = (
        ops.KEEP_FIX
        if keep
        else ops.CUT_FIX
        if start is None
        else ops.CUT_FIX_START.format(at=start)
    )
    return f"op 1 ({op['op']}): {'keeping' if keep else 'cutting'} {seconds:.1f} s {ops.NEW_FOOTAGE}{fix}"


def goes_through(pl: Any, before: list[dict[str, Any]], op: dict[str, Any], *paths: Path) -> Any:
    out = apply(before, op, pl, *paths)
    assert out.error is None, (op, out.error)
    assert replayed(pl, out.after) == [], op
    if op.get("exact"):  # a plain cut may let a tail run on: the export's own edges
        assert not ops._plays_new(before, pl.plan(before), out.after, pl.plan(out.after)), op
    return out


@pytest.fixture
def pinning_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pinning a clip that runs on over new footage fails (as for a clip that played nothing
    before): the op that needs it is refused with NEW_FOOTAGE and its advice (#1705)."""
    real = ops._pin_new

    def refuse(before, planned, after, planner, pins):
        rows, got = real(before, planned, after, planner, pins)
        if got.pinned:
            got.refused = True
            return after, got
        return rows, got

    monkeypatch.setattr(ops.walls, "_pin_new", refuse)


@needs_ffmpeg
def test_each_remedy_the_new_footage_advice_names_goes_through(
    planner, video, tmp_path, pinning_fails
):
    """The advice of the refusal (#1465 F4, #1469), on three layouts that refuse when the clip
    that runs on cannot be pinned (``pinning_fails``; #1705 pins it otherwise).

    - F1, 1.5 s pads: r1 7.0-8.0 plans 6.1-9.5 (edit 3.4-6.8) with a padded lead; the exact
      piece of that lead a cut from inside it leaves lets r0's tail run on from 5.5.
    - Default timing: r2 5.75-7.54 plans 6.1-9.1 (edit 5.12-8.12), its start moved later for
      speech; the exact piece from 6.1 lets r4's tail run on from 5.75.
    - Default timing: a cut over r1 and r2 pins r0 exact at its planned 6.1-8.18, and r3's tail
      runs on from 5.48 to 6.1; no start helps there, so only a remove op is named.

    Moving only edit_to (to the clip's end) is still refused; each remedy named goes through.
    A keep that ends inside r1 is refused the same way; keeping none of r1 goes through."""
    padded = padded_no_tail(planner)
    f1 = [row("r0", video, 3.0, 4.0), row("r1", video, 7.0, 8.0)]
    cut = {"op": "cut_range", "edit_from": 3.6, "edit_to": 4.5, "exact": True}
    assert apply(f1, cut, padded, video).error == refusal(cut, 0.9, 3.4)
    assert apply(f1, {**cut, "edit_to": 6.8}, padded, video).error == refusal(cut, 3.2, 3.4)
    out = goes_through(padded, f1, {**cut, "edit_from": 3.4}, video)
    assert spans(out.after) == {"r0": (2.1, 5.5, True), "r1": (7.2, 9.5, True)}
    out = goes_through(padded, f1, {"op": "remove", "id": "r1"}, video)
    assert [r["id"] for r in out.after] == ["r0"]
    keep = {"op": "keep_range", "edit_from": 0.0, "edit_to": 4.5, "exact": True}
    assert apply(f1, keep, padded, video).error == refusal(keep, 4.5)
    out = goes_through(padded, f1, {**keep, "edit_to": 3.4}, video)
    assert [r["id"] for r in out.after] == ["r0"]

    other = tmp_path / "other.mp4"
    shutil.copy(video, other)
    rows = [
        row("r0", other, 4.06, 5.5),
        row("r1", video, 1.64, 3.05),
        row("r2", video, 5.75, 7.54),
        row("r3", other, 1.71, 3.52),
        row("r4", video, 3.74, 5.69),
    ]
    assert planner.plan(rows)["r2"] == pytest.approx((6.1, 9.1), abs=0.01)
    for first in (6.54, 6.92, 7.5):  # each to r2's end: 6.54-8.12 is its whole tail
        cut = {"op": "cut_range", "edit_from": first, "edit_to": 8.12, "exact": True}
        assert apply(rows, cut, planner, video, other).error == refusal(cut, 8.12 - first, 5.12)
    out = goes_through(planner, rows, {**cut, "edit_from": 5.12}, video, other)
    assert "r2" not in spans(out.after)
    out = goes_through(planner, rows, {**cut, "edit_from": 5.12, "edit_to": 7.0}, video, other)
    assert spans(out.after)["r2"] == (7.98, 9.1, True)
    out = goes_through(planner, rows, {"op": "remove", "id": "r2"}, video, other)
    assert "r2" not in spans(out.after)

    rows = [
        row("r0", video, 5.8, 7.98),
        row("r1", other, 1.0, 2.84),
        row("r2", video, 8.18, 10.0),
        row("r3", video, 4.84, 5.36),
        row("r4", other, 1.26, 2.99),
    ]
    for first, last in ((3.926, 6.67), (2.08, 6.67), (2.08, 7.78)):
        cut = {"op": "cut_range", "edit_from": first, "edit_to": last, "exact": True}
        assert apply(rows, cut, planner, video, other).error == refusal(cut, last - first), cut
    for rid in ("r1", "r2"):
        out = goes_through(planner, rows, {"op": "remove", "id": rid}, video, other)
        assert rid not in spans(out.after)


@needs_ffmpeg
def test_a_turn_gives_the_model_the_new_footage_refusal_and_then_its_reply(
    planner, video, pinning_fails
):
    """Through a chat turn (a scripted model), with r0 that cannot be pinned (#1705): the exact
    cut that frees r0's tail is rejected and the model is told why and what to do instead; its
    next proposal, which starts the cut where r1 begins as the advice says, goes through. A
    model that proposes the refused cut again ends the turn with the refusal as the reply the
    user reads."""
    padded = padded_no_tail(planner)
    rows = [row("r0", video, 3.0, 4.0), row("r1", video, 7.0, 8.0)]

    def project() -> session.Project:
        durations = ops.Durations({str(video): 10.0}, lambda _p: None)
        return session.Project(rows, list(rows), durations, "", "key0", edges=padded)

    bad = {"op": "cut_range", "edit_from": 3.6, "edit_to": 4.0, "exact": True}
    said = refusal(bad, 0.4, 3.4)
    good = {**bad, "edit_from": 3.4}
    fake = FakeProvider([call("propose_edit", summary="Cut", ops=[op]) for op in (bad, good)])
    turn = run(fake, "cut those words", proj=project())
    assert turn.status == "done", turn.error
    told = fake.requests[1]["messages"][-1]
    assert told["role"] == "tool" and said in told["content"], told
    assert "proposal rejected" in told["content"]
    events = turn.view()["events"]
    assert [e["kind"] for e in events] == ["rejected", "proposal"]
    assert said in events[0]["text"]
    assert spans(events[1]["after"]) == {"r0": (2.1, 5.5, True), "r1": (6.7, 9.5, True)}

    fake = FakeProvider([call("propose_edit", summary="Cut", ops=[bad])] * 4)
    turn = run(fake, "cut those words", proj=project())
    last = turn.view()["events"][-1]
    assert last["kind"] == "reply" and said in last["text"], last


@needs_ffmpeg
def test_an_exact_range_edge_on_a_clip_boundary_leaves_that_clip_as_it_is(
    planner, video, tmp_path
) -> None:
    """An exact range op whose edge lands on a clip boundary (within the planner's rounding)
    takes nothing of the clip on the other side, so it stays plain and keeps its edges. Before,
    keeping the whole of the F1 edit (0-6.8) made r1 exact and was refused, and cutting r3's
    start (edit 8.12-8.25 of the speech-moved layout) made r2 exact, which let r4's tail run on
    from 5.75 to 6.1: refused."""
    padded = padded_no_tail(planner)
    f1 = [row("r0", video, 3.0, 4.0), row("r1", video, 7.0, 8.0)]
    keep = {"op": "keep_range", "edit_from": 0.0, "edit_to": 6.8, "exact": True}
    out = goes_through(padded, f1, keep, video)
    assert out.after == f1
    other = tmp_path / "other.mp4"
    shutil.copy(video, other)
    rows = [
        row("r0", other, 4.06, 5.5),
        row("r1", video, 1.64, 3.05),
        row("r2", video, 5.75, 7.54),
        row("r3", other, 1.71, 3.52),
        row("r4", video, 3.74, 5.69),
    ]
    cut = {"op": "cut_range", "edit_from": 8.12, "edit_to": 8.25, "exact": True}
    out = goes_through(planner, rows, cut, video, other)
    after = {r["id"]: r for r in out.after}
    assert after["r2"] == rows[2]
    assert after["r3"]["exact"] and after["r3"]["start"] == pytest.approx(2.23, abs=0.01)


@needs_ffmpeg
def test_an_exact_cut_keeps_a_clip_its_neighbour_would_hide(planner, video) -> None:
    """The cut (edit 1.396-2.555) takes r1 only. r0, pinned exact at its planned 7.655-8.655,
    wholly contains r2's raw 8.02-8.65, which the export would hide (#1427): r2 keeps its
    planned edges, plays on and the cut is what was asked within 0.1 s (#1466)."""
    padded = padded_no_tail(planner)
    before = [
        row("r0", video, 7.48, 8.33),
        row("r1", video, 6.1, 7.83),
        row("r2", video, 8.02, 8.65),
    ]
    plan0 = padded.plan(before)
    op = {"op": "cut_range", "edit_from": 1.396, "edit_to": 2.555, "exact": True}
    out = apply(before, op, padded, video)
    assert out.error is None, out.error
    plan = padded.plan(out.after)
    assert "r2" in visible(padded, out.after, plan)
    assert not hidden_by_exact(out.after, before)
    assert replayed(padded, out.after, plan) == []
    cut = total(padded, before, plan0) - total(padded, out.after, plan)
    assert 2.555 - 1.396 - 1e-3 <= cut <= 2.555 - 1.396 + MORE_S, (cut, out.after)
    assert "2 clips next to them keep their edges" in out.adjustments[0], out.adjustments
    assert spans(out.after)["r2"] == (8.655, 10.0, True), out.after


@needs_ffmpeg
@pytest.mark.parametrize(
    ("rows", "op", "hidden"),
    [
        (
            [(1.22, 5.31), (6.52, 9.86)],
            {"op": "trim", "id": "r1", "start": 1.0, "exact": True},
            "r0",
        ),
        (
            [(1.0, 3.0), (3.5, 4.2), (6.0, 8.0)],
            {"op": "trim", "id": "r0", "end": 4.5, "exact": True},
            "r1",
        ),
    ],
)
def test_an_exact_trim_may_grow_over_a_clip(planner, video, rows, op, hidden) -> None:
    """An exact trim that grows over a whole plain clip goes through as before: the clip is
    hidden and its footage plays inside the trimmed one (#1466: only footage the op would lose
    keeps its clip)."""
    before = [row(f"r{i}", video, s, e) for i, (s, e) in enumerate(rows)]
    out = apply(before, op, planner, video)
    assert out.error is None, out.error
    assert hidden not in visible(planner, out.after)  # hidden, as before
    assert not spans(out.after)[hidden][2]  # and not pinned
    assert replayed(planner, out.after) == []


def rest_taken(line: str) -> float:
    """The seconds an op's ``line`` says its edges moved to take the rest of a clip."""
    return sum(abs(float(m)) for m in re.findall(rf"moved ([-+][\d.]+) s {ops.TAKE_REST}", line))


def hidden_by_exact(after: list[dict[str, Any]], before: list[dict[str, Any]]) -> list[str]:
    """The ids of the plain rows of ``after`` the export hides inside an exact row (#1427) that
    were not hidden that way in ``before``."""
    was = {before[i]["id"] for i in inside_exact(before)}
    return [after[i]["id"] for i in inside_exact(after) if after[i]["id"] not in was]


@needs_ffmpeg
def test_no_exact_cut_hides_a_clip_it_did_not_ask_for(planner, video) -> None:
    """Seeded: random rows (some exact), one exact cut_range or keep_range each, on the plain
    planner and the padded one without tails. No plain row that played before is hidden inside
    an exact row afterwards unless the op removed it, or the cut is what was asked within
    0.1 s (#1466). Half of the layouts are three clips like the case above, jittered: the cut
    pins one, which then covers another. Every op takes what it asked within 0.1 s, plus the
    rest of a clip its line says it took (an exact cut leaves no clip under 0.1 s), and takes
    out no footage that another row, or the row it came from, plays after it (0.01 s: an edge
    that close to a clip's edge is at it) (#1694)."""
    padded = padded_no_tail(planner)
    rng = random.Random(1466)
    went = 0
    for n in range(LAYOUTS * 5):
        use = padded if n % 3 else planner
        rows = layout(rng, video)
        if rng.random() < 0.5:  # three clips of the case above, jittered: an exact cut pins one
            jit = [round(rng.uniform(-0.3, 0.3), 2) for _ in range(6)]  # that then covers another
            base = [(7.48, 8.33), (6.1, 7.83), (8.02, 8.65)]
            rows = [
                row(f"r{k}", video, round(s0 + jit[2 * k], 2), round(e0 + jit[2 * k + 1], 2))
                for k, (s0, e0) in enumerate(base)
            ]
        plan0 = use.plan(rows)
        if replayed(use, rows, plan0):
            continue
        t0 = total(use, rows, plan0)
        edit = ops.amounts.edit_map(rows, plan0)
        shown = [s for s in edit if s[1] > s[0]]
        e0, e1 = rng.choice(shown)
        if rng.random() < 0.5:
            a = round(max(0.0, e0 - rng.uniform(0.0, 0.6)), 2)
            b = round(min(t0, e1 + rng.uniform(0.0, 0.6)), 2)
        else:
            a = round(rng.uniform(0.0, t0 - 0.5), 2)
            b = round(min(t0, a + 0.5 + rng.uniform(0.0, 2.0)), 2)
        keep = rng.random() < 0.4
        if b - a < 0.3:
            continue
        name = "keep_range" if keep else "cut_range"
        out = apply(rows, {"op": name, "edit_from": a, "edit_to": b, "exact": True}, use, video)
        if out.error is not None:
            continue
        went += 1
        plan = use.plan(out.after)
        assert replayed(use, out.after, plan) == [], (name, rows, a, b, out.after)
        gone = {r["id"] for r in rows} - {r["id"] for r in out.after}
        seen = visible(use, rows, plan0)  # what played before
        shows = visible(use, out.after, plan)
        hid = [i for i in hidden_by_exact(out.after, rows) if i not in gone and i in seen]
        hid += [i for i in seen if i not in gone and i not in shows and i not in hid]
        took = t0 - total(use, out.after, plan)
        asked = (t0 - (b - a)) if keep else (b - a)
        assert took <= asked + MORE_S + rest_taken(out.adjustments[-1]), (
            name,
            rows,
            a,
            b,
            hid,
            out.after,
            out.adjustments,
        )
        for x0, x1 in [(0.0, a), (b, t0)] if keep else [(a, b)]:
            if x1 - x0 > 1e-3:
                got = (plan0, plan)
                assert replays_cut(use, rows, out, x0, x1, got, tol=0.01) == [], (name, rows, a, b)
                assert plays_cut(use, rows, out, x0, x1, got, tol=0.01) == [], (name, rows, a, b)
        assert plays_new(rows, plan0, out.after, plan) == [], (name, rows, a, b, out.after)
    assert went >= LAYOUTS


@needs_ffmpeg
def test_an_exact_cut_keeps_a_clip_its_padded_neighbour_would_swallow(planner, video) -> None:
    """With 1.5 s pads, the cut (edit 0.84-1.88) takes r0's 4.34-5.38 and leaves its exact
    piece 5.38-5.705. That piece holds r1's and r2's leads at 5.705, so r1's padded range lies
    inside r2's and the export dropped it; r2's speech-moved start then left 5.705-6.1 out and
    the cut took 1.435 s (#1694). r1 and r2 keep their planned edges: the cut is the 1.04 s
    asked."""
    padded = padded_no_tail(planner)
    before = [
        row("r0", video, 5.0, 5.7),
        row("r1", video, 5.71, 6.66),
        row("r2", video, 6.67, 8.83),
    ]
    plan0 = padded.plan(before)
    out = apply(
        before,
        {"op": "cut_range", "edit_from": 0.84, "edit_to": 1.88, "exact": True},
        padded,
        video,
    )
    assert out.error is None, out.error
    after = spans(out.after)
    assert after["r1"] == (*plan0["r1"], True) and after["r2"] == (*plan0["r2"], True)
    plan = padded.plan(out.after)
    assert total(padded, before, plan0) - total(padded, out.after, plan) == pytest.approx(
        1.04, abs=0.01
    )
    assert plays_cut(padded, before, out, 0.84, 1.88, (plan0, plan)) == []
    assert replayed(padded, out.after, plan) == []
    assert out.adjustments == [
        "Cut 0:00.8\u20130:01.9 of the edit: shortened 1, split 1; 1 s cut; 2 clips next to them "
        "keep their edges."
    ]


@needs_ffmpeg
def test_a_clip_separated_from_a_pinned_neighbour_keeps_its_edges(planner, video) -> None:
    """With 1.5 s pads, the cut (edit 5.69-7.7) takes r2's end and the 0.08 s left of it. r0
    is pinned at its planned 6.165-7.625; r1, separated from r0 at 7.625 before, was not and
    its speech-aware start moved to 7.7, so the cut took 2.165 s (#1694). r1 keeps its planned
    edges too: the cut is the 2.01 s asked and the rest of r2 the line names."""
    padded = padded_no_tail(planner)
    before = [
        row("r0", video, 6.33, 7.8),
        row("r1", video, 7.45, 9.47),
        row("r2", video, 3.72, 5.11),
    ]
    plan0 = padded.plan(before)
    out = apply(
        before, {"op": "cut_range", "edit_from": 5.69, "edit_to": 7.7, "exact": True}, padded, video
    )
    assert out.error is None, out.error
    after = spans(out.after)
    assert after["r0"] == (*plan0["r0"], True) and after["r1"] == (*plan0["r1"], True)
    plan = padded.plan(out.after)
    took = total(padded, before, plan0) - total(padded, out.after, plan)
    assert took == pytest.approx(2.09, abs=0.01)
    assert rest_taken(out.adjustments[0]) == pytest.approx(0.1)
    assert plays_cut(padded, before, out, 5.69, 7.7, (plan0, plan)) == []
    assert replayed(padded, out.after, plan) == []
    assert out.adjustments == [
        "Cut 0:05.7\u20130:07.8 of the edit (end moved +0.1 s to take the rest of a clip): "
        "shortened 1; 2.1 s cut; 2 clips next to them keep their edges."
    ]


@needs_ffmpeg
def test_a_cut_ending_5_ms_into_a_clip_leaves_that_clip_whole(planner, video) -> None:
    """With 1.5 s pads, the cut (edit 6.02-7.47) removes r2 and ends 5 ms before r1's planned
    end: within ``ops.EDGE_S``, so r1 is not cut and keeps its planned edges, pinned. The 5 ms
    is all ``plays_cut`` names, under its 0.01 s tolerance; the cut is what was asked (#1694)."""
    padded = padded_no_tail(planner)
    before = [
        row("r0", video, 3.29, 5.74),
        row("r1", video, 7.57, 8.29),
        row("r2", video, 6.07, 7.39),
    ]
    plan0 = padded.plan(before)
    out = apply(
        before,
        {"op": "cut_range", "edit_from": 6.02, "edit_to": 7.47, "exact": True},
        padded,
        video,
    )
    assert out.error is None, out.error
    after = spans(out.after)
    assert "r2" not in after and after["r1"] == (*plan0["r1"], True)
    plan = padded.plan(out.after)
    took = total(padded, before, plan0) - total(padded, out.after, plan)
    assert took == pytest.approx(1.45, abs=0.01)
    assert plays_cut(padded, before, out, 6.02, 7.47, (plan0, plan), tol=0.01) == []
    assert replays_cut(padded, before, out, 6.02, 7.47, (plan0, plan), tol=0.01) == []
    assert replayed(padded, out.after, plan) == []


@needs_ffmpeg
@pytest.mark.parametrize(
    ("padded", "mode", "seconds", "rows", "pinned", "line"),
    [
        (
            True,
            "start",
            2.71,
            [(7.14, 8.63), (6.83, 7.54), (2.17, 4.01)],
            {"r1": (6.1, 7.34), "r2": (0.67, 5.42)},
            "Shortened the opening of the edit by 2.7 s (2.7 s asked): removed 1 clip; 2 clips "
            "next to them keep their edges.",
        ),
        (
            True,
            "end",
            1.54,
            [(0.09, 1.5), (1.74, 3.7)],
            {"r0": (0.0, 1.62)},
            "Shortened the close of the edit by 1.5 s (1.5 s asked): shortened 1; 1 clip next "
            "to it keeps its edges.",
        ),
        (
            True,
            "each",
            0.45,
            [(5.67, 7.87), (3.46, 5.43)],
            {},
            "Shortened 2 clips by 0.9 s in all (0.9 s asked, 0.5 s each).",
        ),
        (
            True,
            "evenly",
            3.33,
            [(5.2, 7.31), (0.27, 0.88), (3.44, 5.02), (7.39, 8.33)],
            {"r0": (5.11, 7.35)},
            "Shortened 3 clips by 3.3 s in all (3.3 s asked); 1 clip next to it keeps its edges.",
        ),
        (
            False,
            "each",
            0.36,
            [(6.35, 6.87), (1.71, 3.94), (0.54, 1.45), (5.33, 6.63)],
            {},
            "Shortened 3 clips and removed 1 by 1.1 s in all (1.1 s asked, 0.4 s each).",
        ),
    ],
)
def test_an_exact_shorten_never_lets_a_clip_run_on_over_new_footage(
    planner, video, padded, mode, seconds, rows, pinned, line
) -> None:
    """Cases of the probe of #1702. Each clip the shorten makes exact no longer holds back the
    tail or lead of the plain clip next to it, which ran on over footage the edit did not have
    (on the padded planner without tails, or the plain one), and the shorten took less than
    asked: 2.4 of 2.71 s, 0.4 of 0.9 s, 1.1 of 1.54 s, 3.0 of 3.33 s and 0.7 of 1.08 s. Such a
    clip keeps its planned edges now (pinned) and each takes what was asked."""
    use = padded_no_tail(planner) if padded else planner
    before = [row(f"r{i}", video, s, e) for i, (s, e) in enumerate(rows)]
    plan0 = use.plan(before)
    op = {"op": "shorten", "seconds": seconds, "from": mode, "exact": True}
    out = apply(before, op, use, video)
    assert out.error is None, out.error
    after = spans(out.after)
    for rid, edge in pinned.items():
        assert after[rid] == (*(round(t, 3) for t in plan0[rid]), True) == (*edge, True)
    plan = use.plan(out.after)
    assert plays_new(before, plan0, out.after, plan) == []
    assert replayed(use, out.after, plan) == []
    asked = seconds * (len(visible(use, before, plan0)) if mode == "each" else 1)  # each clip
    took = total(use, before, plan0) - total(use, out.after, plan)
    assert took == pytest.approx(asked, abs=ops.amounts.tolerance(asked))
    assert out.adjustments == [line]


@needs_ffmpeg
@pytest.mark.parametrize(
    ("padded", "seconds", "rows", "line"),
    [
        (
            True,
            0.52,
            [(8.41, 9.4), (2.58, 3.51), (6.57, 8.78)],
            "Shortened 2 clips by 1 s in all (1 s asked, 0.5 s each).",
        ),
        (
            True,
            0.66,
            [(7.51, 8.13), (6.67, 8.11), (8.18, 8.51), (5.56, 6.46)],
            "Shortened 4 clips by 2.6 s in all (2.6 s asked, 0.7 s each).",
        ),
        (
            False,
            0.64,
            [(5.28, 7.47), (3.34, 5.6), (1.43, 2.73)],
            "Shortened 3 clips by 1.9 s in all (1.9 s asked, 0.6 s each).",
        ),
        (
            True,
            0.52,
            [(2.44, 3.28), (3.63, 5.26), (5.87, 7.97), (3.34, 5.76)],
            "Shortened 3 clips and removed 1 by 1.6 s in all (1.6 s asked, 0.5 s each).",
        ),
        (
            False,
            0.97,
            [(7.49, 8.7), (5.55, 7.27), (8.55, 8.44)],
            "Shortened 2 clips and removed 1 by 1.9 s in all (1.9 s asked, 1 s each).",
        ),
        (
            True,
            0.9,
            [(7.6, 8.39), (6.61, 8.26), (8.48, 9.14)],
            "Shortened 3 clips by 2.7 s in all (2.7 s asked, 0.9 s each).",
        ),
        (
            True,
            0.56,
            [(7.88, 8.08), (5.74, 7.5), (8.51, 9.14)],
            "Shortened 3 clips by 1.7 s in all (1.7 s asked, 0.6 s each).",
        ),
        (
            True,
            0.6,
            [(2.69, 4.11), (4.7, 6.05)],
            "Shortened 2 clips by 1.2 s in all (1.2 s asked, 0.6 s each).",
        ),
        (
            True,
            0.89,
            [(3.03, 3.51), (5.89, 6.96), (4.57, 6.43), (3.56, 5.06)],
            "Shortened 4 clips by 3.6 s in all (3.6 s asked, 0.9 s each).",
        ),
        (
            True,
            0.62,
            [(2.27, 4.0), (7.23, 9.33), (0.04, 2.23), (6.51, 8.06)],
            "Shortened 4 clips by 2.5 s in all (2.5 s asked, 0.6 s each).",
        ),
        (
            True,
            0.87,
            [(6.93, 8.41), (6.1, 7.24), (8.03, 9.13), (5.19, 6.87)],
            "Shortened 4 clips by 3.5 s in all (3.5 s asked, 0.9 s each).",
        ),
        (
            True,
            0.85,
            [(7.46, 7.92), (6.52, 7.88), (7.99, 8.52), (4.54, 6.39)],
            "Shortened 4 clips by 3.4 s in all (3.4 s asked, 0.8 s each).",
        ),
        (
            True,
            0.85,
            [(7.54, 8.29), (6.58, 7.51), (8.4, 8.53), (5.38, 6.97)],
            "Shortened 4 clips by 3.4 s in all (3.4 s asked, 0.8 s each).",
        ),
    ],
)
def test_an_exact_shorten_from_each_blames_no_speech_for_a_clip_next_to_it(
    planner, video, padded, seconds, rows, line
) -> None:
    """Cases of the probe of #1704, found before #1702: cutting one clip let the plain clip next
    to it grow back over the cut, so the clip came short and the line blamed speech (an exact
    cut never snaps to speech), as in "Shortened 3 clips by 2 s in all, of the 2.6 s asked
    (0.7 s each; clip 1 came 0.7 s short in all; the rest would cut into speech); 1 clip next to
    it keeps its edges." Such a clip keeps its planned edges now: each clip gives what was asked
    and the line names no shortfall and no reason."""
    use = padded_no_tail(planner) if padded else planner
    before = [row(f"r{i}", video, s, e) for i, (s, e) in enumerate(rows)]
    op = {"op": "shorten", "seconds": seconds, "from": "each", "exact": True}
    out = apply(before, op, use, video)
    assert out.error is None, out.error
    assert out.adjustments == [line]


@needs_ffmpeg
def test_an_exact_shorten_keeps_a_tail_from_growing_over_what_it_cut(planner, video) -> None:
    """With 1.5 s pads r0 5.48-7.82 plays 4.28-9.32, after r1 (2.13-4.28) and r2. Shortening the
    opening by 3.43 s exactly cuts r0 to start at 7.71. r1's tail, held at 4.28 by r0 before,
    grew over 4.28-4.58 of what the shorten cut off r0, so it took 3.13 s (#1702). r1 keeps its
    planned edges now: the shorten takes the 3.43 s asked."""
    padded = padded_no_tail(planner)
    before = [
        row("r0", video, 5.48, 7.82),
        row("r1", video, 2.26, 3.08),
        row("r2", video, 0.89, 1.5),
    ]
    plan0 = padded.plan(before)
    op = {"op": "shorten", "seconds": 3.43, "from": "start", "exact": True}
    out = apply(before, op, padded, video)
    assert out.error is None, out.error
    after = spans(out.after)
    assert after["r0"] == (7.71, 9.32, True)
    assert after["r1"] == (*(round(t, 3) for t in plan0["r1"]), True) == (2.13, 4.28, True)
    plan = padded.plan(out.after)
    took = total(padded, before, plan0) - total(padded, out.after, plan)
    assert took == pytest.approx(3.43, abs=0.01)
    assert replays_cut(padded, before, out, 0.0, took, (plan0, plan), tol=0.01) == []
    assert plays_cut(padded, before, out, 0.0, took, (plan0, plan), tol=0.01) == []
    assert plays_new(before, plan0, out.after, plan) == []
    assert out.adjustments == [
        "Shortened the opening of the edit by 3.4 s (3.4 s asked): shortened 1; 1 clip next to "
        "it keeps its edges."
    ]


@needs_ffmpeg
def test_no_exact_shorten_plays_footage_the_edit_did_not_have(planner, video) -> None:
    """Seeded, as the probe of #1702: random rows (some exact), one exact shorten each, from the
    start, the end, each clip or evenly, on the plain planner and the padded one without tails.
    No plain row plays footage the edit did not have: a clip whose tail or lead would run on to a
    row the shorten made exact keeps its planned edges, pinned, and nothing plays twice. From the
    start or end, no row plays footage the shorten took out of another row (0.01 s: an edge
    that close to a clip's edge is at it): a neighbour's tail or lead does not grow back over
    what it cut off a clip. Nor out of its own row, while every plain row plays what it did
    before (else the stretch taken is not the first or last seconds of the edit: a plain
    row's speech-aware edge may move once the clip next to it is gone). Half of the layouts
    are three clips that overlap, jittered."""
    padded = padded_no_tail(planner)
    rng = random.Random(1702)
    went = 0
    for n in range(LAYOUTS * 4):
        use = padded if n % 2 else planner
        rows = layout(rng, video)
        if rng.random() < 0.5:
            jit = [round(rng.uniform(-0.3, 0.3), 2) for _ in range(6)]
            base = [(7.48, 8.33), (6.1, 7.83), (8.02, 8.65)]
            rows = [
                row(f"r{k}", video, round(s0 + jit[2 * k], 2), round(e0 + jit[2 * k + 1], 2))
                for k, (s0, e0) in enumerate(base)
            ]
        plan0 = use.plan(rows)
        if replayed(use, rows, plan0):
            continue
        t0 = total(use, rows, plan0)
        mode = rng.choice(ops.SHORTEN_FROM)
        seconds = round(rng.uniform(0.2, 1.0 if mode == "each" else 0.6 * t0), 2)
        op = {"op": "shorten", "seconds": seconds, "from": mode, "exact": True}
        out = apply(rows, op, use, video)
        if out.error is not None:
            continue
        went += 1
        plan = use.plan(out.after)
        assert plays_new(rows, plan0, out.after, plan) == [], (op, rows, out.after)
        assert replayed(use, out.after, plan) == [], (op, rows, out.after)
        took = t0 - total(use, out.after, plan)
        kept = all(  # every plain row plays what it did before
            r.get("exact") or plan[r["id"]] == pytest.approx(plan0[r["id"]], abs=1e-3)
            for r in out.after
        )
        for x0, x1 in {"start": [(0.0, took)], "end": [(t0 - took, t0)]}.get(mode, []):
            got = (plan0, plan)
            assert replays_cut(use, rows, out, x0, x1, got, tol=0.01) == [], (op, rows)
            if kept:
                assert plays_cut(use, rows, out, x0, x1, got, tol=0.01) == [], (op, rows)
    assert went >= LAYOUTS * 3


@needs_ffmpeg
@pytest.mark.parametrize(
    ("timing", "rows", "op", "line"),
    [
        (
            "padded",
            [(5.65, 7.21), (0.15, 2.19), (3.55, 5.08), (3.68, 5.58)],
            ("cut_range", 0.481, 2.276),
            "Cut 0:00.5\u20130:02.3 of the edit: shortened 1, split 1; 1.8 s cut; 2 clips next "
            "to them keep their edges.",
        ),
        (
            "padded",
            [(2.14, 3.9), (7.12, 9.05)],
            ("keep_range", 0.0, 5.75),
            "Kept 0:00.0\u20130:05.8 of the edit: shortened 1; 5.8 s kept; 1 clip next to it "
            "keeps its edges.",
        ),
        (
            "padded",
            [(7.31, 9.4), (0.2, 2.49), (0.42, 1.58), (3.76, 4.29)],
            ("cut_range", 3.716, 6.681),
            "Cut 0:03.7\u20130:06.7 of the edit: removed 1 clip, shortened 2; 3 s cut; 1 clip "
            "next to it keeps its edges.",
        ),
        (
            "plain",
            [(4.56, 5.44), (5.61, 7.79)],
            ("cut_range", 1.831, 3.641),
            "Cut 0:01.8\u20130:03.6 of the edit: shortened 1, split 1; 1.8 s cut; 1 clip next "
            "to it keeps its edges.",
        ),
        (
            "nosmart",
            [(0.98, 1.76), (1.9, 3.9)],
            ("cut_range", 1.38, 1.9),
            "Cut 0:01.4\u20130:01.9 of the edit: shortened 1, split 1; 0.5 s cut; 1 clip next "
            "to it keeps its edges.",
        ),
        (
            "nosmart",
            [(3.31, 3.96), (3.11, 5.22), (0.16, 1.15), (1.77, 3.27)],
            ("keep_range", 2.762, 5.29),
            "Kept 0:02.8\u20130:05.3 of the edit: removed 1 clip, shortened 1; 2.5 s kept; 2 "
            "clips next to them keep their edges.",
        ),
        (
            "padded",
            [(5.22, 5.9), (5.9, 8.12), (2.7, 4.71), (2.67, 3.22)],
            ("cut_range", 2.746, 3.219),
            "Cut 0:02.7\u20130:03.2 of the edit: shortened 1, split 1; 0.5 s cut; 3 clips next "
            "to them keep their edges.",
        ),
        (
            "padded",
            [(6.54, 7.83), (3.49, 4.41), (6.62, 7.81), (6.82, 8.76)],
            ("cut_range", 4.875, 7.006),
            "Cut 0:04.9\u20130:07.0 of the edit: shortened 1, split 1; 2.1 s cut; 2 clips next "
            "to them keep their edges; removed 1 hidden clip.",
        ),
        (
            "nosmart",
            [(5.69, 7.41), (2.0, 4.44), (3.65, 5.1), (7.66, 10.0)],
            ("cut_range", 0.697, 1.537),
            "Cut 0:00.7\u20130:01.6 of the edit: shortened 1; 0.9 s cut; 2 clips next to them "
            "keep their edges.",
        ),
        # the cut starts 0.01 s (EDGE_S) before r0's end: r0 stays whole, its last 10 ms counted
        # as at the edge, not as cut footage (#1714)
        (
            "nosmart",
            [(0.27, 0.78), (1.92, 4.27), (7.55, 7.95), (4.8, 7.07)],
            ("cut_range", 0.5, 3.1),
            "Cut 0:00.5\u20130:03.1 of the edit: removed 2 clips, shortened 1; 2.6 s cut.",
        ),
        # pinned alone, the clip that ran on frees a neighbour the export had kept apart from
        # it, which would play into it (#1694): that neighbour is pinned too
        ("plain", [(6.37, 7.65), (3.89, 6.28), (3.52, 4.86), (6.18, 6.71)], ("cut_range", 0.39, 2.016), None),
        ("plain", [(5.76, 7.24), (2.07, 3.21), (4.45, 5.47), (3.88, 4.79)], ("cut_range", 0.983, 2.751), None),
        ("padded", [(2.27, 3.6), (3.42, 4.17), (0.84, 2.51), (6.56, 8.22)], ("cut_range", 5.551, 7.84), None),
        ("padded", [(5.17, 5.68), (7.13, 8.81), (5.7, 8.06), (3.26, 4.16)], ("cut_range", 6.429, 7.24), None),
        ("padded", [(3.15, 4.11), (3.91, 5.11), (1.46, 2.12), (5.9, 8.27)], ("cut_range", 8.33, 10.78), None),
    ],
)  # fmt: skip
def test_an_exact_range_op_pins_a_clip_that_would_run_on_over_new_footage(
    planner, video, timing, rows, op, line
) -> None:
    """Cases of the probe of #1705: each exact cut or keep made a clip exact (a piece, or a
    clip pinned) that held back a plain clip's tail or lead, which ran on over footage the edit
    did not have, and was refused (NEW_FOOTAGE). Such a clip keeps its planned edges now
    (pinned), and so does each neighbour pinning it frees, until none is left: no clip plays
    footage the edit did not have, footage the op took or footage twice, and the op takes what
    was asked within 0.1 s."""
    use = {
        "plain": planner,
        "padded": padded_no_tail(planner),
        "nosmart": timed(planner, False, True),
    }[timing]
    before = [row(f"r{i}", video, s, e) for i, (s, e) in enumerate(rows)]
    plan0 = use.plan(before)
    t0 = total(use, before, plan0)
    kind, first, last = op
    out = apply(
        before, {"op": kind, "edit_from": first, "edit_to": last, "exact": True}, use, video
    )
    assert out.error is None, out.error
    plan = use.plan(out.after)
    assert plays_new(before, plan0, out.after, plan) == []
    assert replayed(use, out.after, plan) == []
    last = min(last, t0)
    for x0, x1 in [(first, last)] if kind == "cut_range" else [(0.0, first), (last, t0)]:
        if x1 - x0 > 1e-3:
            assert plays_cut(use, before, out, x0, x1, (plan0, plan), tol=0.01) == []
            assert replays_cut(use, before, out, x0, x1, (plan0, plan), tol=0.01) == []
    asked = last - first if kind == "cut_range" else t0 - (last - first)
    took = t0 - total(use, out.after, plan)
    assert took == pytest.approx(asked, abs=MORE_S)
    if line is not None:
        assert out.adjustments == [line]
    else:
        assert re.search(
            r"; \d clips? next to (it|them) keeps? (its|their) edges", out.adjustments[0]
        )
