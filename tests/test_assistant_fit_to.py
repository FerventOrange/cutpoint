"""AI Chat's ``fit_to`` op (#1370): the whole edit fitted to a length by code. Over it, the
plain clips with the lowest moment scores go first when the cut is large, then a shorten takes
the rest evenly; under it, the plain ends move later within their room. The worlds are
invented: raw ranges (no planner) or :class:`PurePlanner` over invented words and events."""

from __future__ import annotations

from typing import Any

import pytest

from assistant_helpers import A, B
from cutpoint.assistant import amounts, ops
from test_assistant_cut_range import PurePlanner
from test_assistant_output import TimedPlanner

STARTS = (10.0, 50.0, 90.0, 130.0, 170.0)  # five 20 s clips of A, scores 10 to 50


def world(score: dict[str, float] | None = None) -> tuple[list[dict], list[dict]]:
    rows = [
        {"id": f"k{n}", "source": A, "start": s, "end": s + 20.0, "label": f"k{n}"}
        for n, s in enumerate(STARTS, 1)
    ]
    cands = [{**r, "score": (score or {}).get(r["id"], 10.0 * n)} for n, r in enumerate(rows, 1)]
    return rows, cands


def durations() -> ops.Durations:
    return ops.Durations({A: 300.0, B: 30.0}, lambda _p: None)


def fit(rows: list[dict], seconds: float, cands: list[dict], planner: Any = None, *more: dict):
    op = {"op": "fit_to", "seconds": seconds}
    return ops.apply_ops(rows, [*more, op], cands, durations(), planner=planner)


def length(rows: list[dict], planner: Any = None) -> float:
    return amounts.edit_map(rows, planner.plan(rows) if planner is not None else None)[-1][1]


def within(got: float, seconds: float) -> bool:
    """At or just under the length asked."""
    return seconds - amounts.tolerance(seconds) - 0.05 <= got <= seconds + 0.05


def test_over_the_length_a_small_cut_shortens_every_clip_and_removes_none() -> None:
    rows, cands = world()
    out = fit(rows, 90.0, cands)  # 100 s: 10 s off, under a quarter of the edit
    assert out.error is None, out.error
    assert [r["id"] for r in out.after] == [r["id"] for r in rows]
    assert within(length(out.after), 90.0)
    line = out.adjustments[0]
    assert line.startswith("Fit the edit to 90 s: shortened 5 by ") and "now " in line, line
    assert out.range_removed == []


def test_over_the_length_a_big_cut_removes_the_lowest_scores_then_shortens() -> None:
    rows, cands = world()
    out = fit(rows, 50.0, cands)  # 100 s to 50 s: k1 (10) and k2 (20) go, then a shorten
    assert out.error is None, out.error
    assert [r["id"] for r in out.after] == ["k3", "k4", "k5"]
    assert out.range_removed == ["k1", "k2"]  # not the "you removed N clips" guard's
    assert within(length(out.after), 50.0)
    line = out.adjustments[0]
    assert line.startswith(
        "Fit the edit to 50 s: removed 2 clips with the lowest scores, shortened 3 by "
    ), line


def test_a_tie_of_scores_removes_the_later_clip() -> None:
    rows, cands = world({"k2": 10.0, "k4": 10.0, "k1": 90.0, "k3": 90.0, "k5": 90.0})
    out = fit(rows, 75.0, cands)  # 100 s: one 20 s clip goes, the later of the two tied
    assert out.error is None, out.error
    assert out.range_removed[0] == "k4"


def test_exact_clips_sticky_edges_and_unscored_clips_are_never_removed() -> None:
    rows, cands = world()
    rows[0] = {**rows[0], "exact": True}
    rows[1] = {**rows[1], "sticky_start": True}
    cands = [c for c in cands if c["id"] != "k3"]  # no moment score
    out = fit(rows, 50.0, cands)
    assert out.error is None, out.error
    assert set(out.range_removed) <= {"k4", "k5"}
    after = {r["id"]: r for r in out.after}
    assert after["k1"] == rows[0]  # exact: as it is
    assert after["k2"]["start"] == rows[1]["start"] and after["k2"]["sticky_start"] is True


def test_a_sticky_edge_stays_and_its_clip_gives_at_the_other_edge() -> None:
    rows, cands = world()
    rows = [{**r, "sticky_end": True} for r in rows]
    out = fit(rows, 90.0, cands)
    assert out.error is None, out.error
    for old, new in zip(rows, out.after, strict=True):
        assert new["end"] == old["end"] and new["sticky_end"] is True
    assert within(length(out.after), 90.0)


def test_under_the_length_the_ends_move_later_within_their_room_and_stay_plain() -> None:
    rows, cands = world()
    out = fit(rows, 130.0, cands)  # 100 s: 30 s more, 10 s of room per end
    assert out.error is None, out.error
    assert within(length(out.after), 130.0)
    for old, new in zip(rows, out.after, strict=True):
        assert new["start"] == old["start"]
        assert old["end"] <= new["end"] <= old["end"] + ops.MAX_GROW_S + 1e-6
        assert "sticky_end" not in new  # plain, as Auto-fill's
    assert out.adjustments[0].startswith("Fit the edit to 130 s: lengthened 5 clips by ")


def test_under_the_length_with_too_little_room_says_how_short_it_is() -> None:
    rows, cands = world()
    out = fit(rows, 200.0, cands)  # 50 s of room at most
    assert out.error is None, out.error
    assert length(out.after) == pytest.approx(150.0, abs=0.01)
    assert out.adjustments[0] == (
        "Fit the edit to 150 s, of the 200 s asked (50 s short: no clip has more room; add "
        "moments): lengthened 5 clips by 50 s in all."
    )
    exact = [{**r, "exact": True} for r in rows]
    assert fit(exact, 200.0, cands).error == (
        "op 1 (fit_to): the edit is 100 s, 100 s short of the 200 s asked, and no clip has room "
        "to lengthen; add moments"
    )


def test_an_edit_already_within_the_tolerance_is_an_error() -> None:
    rows, cands = world()
    assert fit(rows, 101.0, cands).error == (
        "op 1 (fit_to): the edit is already 100 s, within the 101 s asked"
    )
    assert fit(rows, 0.0, cands).error == (
        "op 1 (fit_to): needs seconds, the length of the whole edit (at least 0.1 s)"
    )


def test_a_fit_blocked_by_exact_clips_and_dialogue_says_what_it_reached() -> None:
    """k1-k3 exact, k4 and k5 mostly a dialogue stretch and without a moment score: nothing
    can go, only the free room outside the stretches is cut, and the line says so. The shorten
    of the whole 50 s cuts nothing here, so fit_to asks for less, halving until one cuts."""
    rows, cands = world()
    rows = [{**r, "exact": True} for r in rows[:3]] + rows[3:]
    events = {A: [{"kind": "text", "type": "dialogue", "source": A, "start": s + 4, "end": s + 17}
                  for s in STARTS[3:]]}  # fmt: skip
    planner = PurePlanner({}, events, 300.0)
    out = fit(rows, 50.0, cands[:3], planner)
    assert out.error is None, out.error
    assert out.range_removed == []
    line = out.adjustments[0]
    assert line.startswith("Fit the edit to "), line
    assert ", of the 50 s asked (the rest would cut into a dialogue stretch or exact clips)" in line
    for old, new in zip(rows[3:], out.after[3:], strict=True):  # each keeps its stretch whole
        assert new["start"] <= old["start"] + 4 - 0.1 and new["end"] >= old["start"] + 17


def test_fit_to_measures_with_the_planner_it_is_given() -> None:
    """With smart tails the ends are 2 s later: 110 s; without them 100 s. Each fit lands at
    the length asked as that planner plans it, as a proposal with a set_output timing does."""
    rows, cands = world()
    on, off = TimedPlanner(), TimedPlanner().timed(TimedPlanner().timing.with_output(
        {"smart_tail": False}))  # fmt: skip
    for planner in (on, off):
        out = fit(rows, 80.0, cands, planner)
        assert out.error is None, out.error
        assert within(length(out.after, planner), 80.0)


def test_fit_to_after_other_ops_of_the_proposal_counts_their_rows() -> None:
    rows, cands = world()
    out = fit(rows, 70.0, cands, None, {"op": "remove", "id": "k5"})  # 80 s after the remove
    assert out.error is None, out.error
    assert "k5" not in {r["id"] for r in out.after}
    assert within(length(out.after), 70.0)


def test_removing_stops_at_the_first_clip_that_would_take_the_edit_under_the_length() -> None:
    """80 s to 45 s: the lowest score (big, 60 s) would leave 20 s, so nothing is removed, not
    the next clips in score order, and the three are shortened evenly."""
    rows = [
        {"id": "big", "source": A, "start": 10.0, "end": 70.0, "label": "big"},
        {"id": "s1", "source": A, "start": 100.0, "end": 110.0, "label": "s1"},
        {"id": "s2", "source": A, "start": 130.0, "end": 140.0, "label": "s2"},
    ]
    scores = {"big": 1.0, "s1": 5.0, "s2": 9.0}
    cands = [{**r, "score": scores[r["id"]]} for r in rows]
    out = fit(rows, 45.0, cands)
    assert out.error is None, out.error
    assert out.range_removed == [] and [r["id"] for r in out.after] == ["big", "s1", "s2"]
    assert within(length(out.after), 45.0)
    assert all(r["end"] - r["start"] < 60.0 for r in out.after[:1])


def test_a_single_clip_is_shortened_to_the_length() -> None:
    rows, cands = world()
    out = fit(rows[:1], 5.0, cands[:1])
    assert out.error is None, out.error
    assert out.range_removed == [] and len(out.after) == 1
    assert within(length(out.after), 5.0)


def test_a_tiny_length_removes_all_but_the_best_clip_and_shortens_it() -> None:
    rows = [
        {"id": f"t{n:02d}", "source": A, "start": 10.0 + 14 * n, "end": 18.0 + 14 * n, "label": "t"}
        for n in range(20)
    ]
    cands = [{**r, "score": float(n)} for n, r in enumerate(rows)]
    out = fit(rows, 1.0, cands)
    assert out.error is None, out.error
    assert len(out.range_removed) == 19 and [r["id"] for r in out.after] == ["t19"]
    assert within(length(out.after), 1.0)
