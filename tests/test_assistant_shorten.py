"""The shorten op's properties over seeded worlds (#1354 PR B): the amount it states and
cuts, the clips it names, the edges it keeps and where its cuts land. The worlds and ops are
those of test_assistant_cut_range.py."""

from __future__ import annotations

import random
import re
from typing import Any

import pytest

from assistant_helpers import A, B
from conftest import load_script
from cutpoint.assistant import amounts, ops
from test_assistant_cut_range import (
    SHORTEN_KINDS,
    PurePlanner,
    in_words,
    random_op,
    said,
    snapped_within_the_bound,
    world,
)
from test_assistant_tighten import Planner, total, word

SHORT = re.compile(r"; (clips? [\d, and]+) came [\d.]+ s short in all")
BY = re.compile(r" by ([\d.]+) s(?: in all)?[ ,(]")
MOVED = re.compile(r" (?:starts?|ends?) moved [^;(]*\(([^)]*)\)")


@pytest.mark.parametrize("talky", [False, True], ids=["gaps", "talky"])
@pytest.mark.parametrize("kind", SHORTEN_KINDS)
@pytest.mark.parametrize("seed", range(25))
def test_shorten_cuts_the_amount_within_tolerance_or_says_what_was_asked(
    seed: int, kind: str, talky: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The planned amount a shorten cuts is the one its line states, to the tenth; it is within
    :func:`amounts.tolerance` of the one asked, or the line says "of the N s asked". From each
    clip: every clip not exact loses its seconds within their tolerance, or less and the line
    names it by its edit position among those that came short; none is removed. From the start
    or end, no clip moves its other edge (its end for the opening, its start for the close),
    and a move the line names is the planned edge's from the one the amount asks for, within
    RANGE_SNAP_S (a farther one is left to the amount's "of the N s asked").
    As for the range ops, no planned edge that is not exact falls inside a word and each cut
    moves at most RANGE_SNAP_S from where it was asked (into a span only when no side is
    that close)."""
    planner, seq, moments = world(seed, talky)
    total = amounts.edit_map(seq, planner.plan(seq))[-1][1]
    op = random_op(kind, random.Random(seed * 31 + len(kind)), seq, moments, total)
    snaps: list[amounts.Cut] = []
    real = amounts.snap
    monkeypatch.setattr(amounts, "snap", lambda *a, **kw: snaps.append(real(*a, **kw)) or snaps[-1])
    d = ops.Durations({A: planner.length, B: 30.0}, lambda _p: None)
    out = ops.apply_ops(seq, [op], moments, d, planner=planner)
    if out.error:
        assert "cuts nothing as exported" in out.error, out.error
        return
    assert in_words(planner, out.after or []) == [], (op, out.adjustments)
    snapped_within_the_bound(planner, snaps)
    got = total - amounts.edit_map(out.after, planner.plan(out.after))[-1][1]
    asked = op["seconds"] * (len(seq) if op["from"] == "each" else 1)
    line = out.adjustments[0]
    assert got > 0 and abs(float(BY.search(line)[1]) - got) <= 0.051, line
    if op["from"] == "each":
        named = SHORT.search(line)
        short = {int(n) for n in re.findall(r"\d+", named[1])} if named else set()
        before, after = planner.plan(seq), planner.plan(out.after)
        assert [r["id"] for r in out.after] == [r["id"] for r in seq], line
        tol = amounts.tolerance(op["seconds"])
        for pos, row in enumerate(seq, 1):
            if row.get("exact"):
                assert out.after[pos - 1] == row
                continue
            lost = (before[row["id"]][1] - before[row["id"]][0]) - (
                after[row["id"]][1] - after[row["id"]][0]
            )
            if pos in short:
                assert lost < op["seconds"] - tol + 0.051, (pos, lost, line)
            else:
                assert abs(lost - op["seconds"]) <= tol + 0.051, (pos, lost, line)
        assert (f"({ops._amount(asked)} s asked" in line) is not short, line
    elif abs(got - asked) <= amounts.tolerance(asked):
        assert f"({ops._amount(asked)} s asked" in line, line
    else:
        assert f", of the {ops._amount(asked)} s asked" in line, line
    assert set(out.range_removed) <= {r["id"] for r in seq}
    if op["from"] in ("start", "end"):
        other = "end" if op["from"] == "start" else "start"
        was = {r["id"]: r for r in seq}
        assert [r[other] for r in out.after] == pytest.approx(
            [was[r["id"]][other] for r in out.after], abs=1e-3
        ), line
        moves = [float(m) for g in MOVED.findall(line) for m in re.findall(r"[-+][\d.]+", g)]
        assert all(abs(m) <= amounts.RANGE_SNAP_S + 0.05 for m in moves), line


def no_room_world() -> tuple[PurePlanner, list[list[dict]]]:
    """Invented sequences with no free room: clips that are speech to their planned edges, and
    rows at the export's minimum length."""
    words = said(10.0, *([0.4] * 40), gap=0.0) + said(30.0, *([0.4] * 20), gap=0.0)
    whole = [{"id": "a", "source": A, "start": 10.0, "end": 26.0, "label": "x"}]
    two = [
        {"id": "a", "source": A, "start": 10.0, "end": 18.0, "label": "x"},
        {"id": "b", "source": A, "start": 30.0, "end": 38.0, "label": "y"},
    ]
    least = [
        {"id": "a", "source": A, "start": 10.0, "end": 10.0 + ops.MIN_EXPORT_S, "label": "x"},
        {"id": "b", "source": A, "start": 30.0, "end": 38.0, "label": "y"},
    ]
    return PurePlanner({A: words}, {A: []}, 200.0), [whole, two, least]


@pytest.mark.parametrize("exact", [None, True, False])
@pytest.mark.parametrize("mode", ["start", "end", "each", "evenly"])
@pytest.mark.parametrize("seconds", [0.1, 1.0, 5.0])
def test_shorten_with_no_free_room_gives_a_result_or_an_error_text(
    mode: str, exact: bool | None, seconds: float
) -> None:
    """No clip has free room (speech to the planned edges, rows at MIN_EXPORT_S): the settle
    probes an amount of 0 or less; it ends in a result or an error text, never a division by
    zero (``from: evenly`` and ``exact: true`` was one)."""
    planner, sequences = no_room_world()
    d = ops.Durations({A: 200.0, B: 30.0}, lambda _p: None)
    op = {"op": "shorten", "seconds": seconds, "from": mode}
    if exact is not None:
        op["exact"] = exact
    for seq in sequences:
        for plan in (planner, None):
            out = ops.apply_ops(seq, [op], [], d, planner=plan)
            assert out.error or out.after is not None, (seq, op)


def test_settle_probing_a_zero_or_negative_shift_does_not_divide() -> None:
    """``amounts.settle`` with a cut that gives the same planned seconds at every shift (no
    slope) ends with the best try, not an exception."""
    found = amounts.settle(lambda shift: (shift, 0.0), 2.0, 0.1)
    assert found is not None and found[1] == 0.0


# -- to: each clip's length, ids: the clips it shortens (#1369) ----------------------------------


def to_world() -> list[dict]:
    """Five invented clips of A, 20 s each but the fourth (8 s), no words: all free room."""
    rows = [
        {"id": f"k{n}", "source": A, "start": s, "end": s + 20.0, "label": f"k{n}"}
        for n, s in enumerate((10.0, 50.0, 90.0, 130.0, 170.0), 1)
    ]
    rows[3]["end"] = rows[3]["start"] + 8.0
    return rows


def shorten_to(**op) -> ops.Outcome:
    d = ops.Durations({A: 300.0, B: 30.0}, lambda _p: None)
    return ops.apply_ops(to_world(), [{"op": "shorten", **op}], [], d)


def lengths(out: ops.Outcome) -> list[float]:
    return [round(r["end"] - r["start"], 1) for r in out.after]


def test_shorten_to_makes_each_clip_that_long_and_leaves_a_shorter_one_as_it_is() -> None:
    out = shorten_to(to=12)
    assert out.error is None, out.error
    assert lengths(out) == [12.0, 12.0, 12.0, 8.0, 12.0]  # never lengthened
    assert out.adjustments == [
        "Shortened 4 clips by 32 s in all (32 s asked, to 12 s each, clip 4 was left as it is, "
        "already 12 s or shorter)."
    ]


def test_shorten_ids_scopes_the_clips_it_shortens() -> None:
    one = shorten_to(to=12, ids=["k2"])
    assert lengths(one) == [20.0, 12.0, 20.0, 8.0, 20.0]
    assert one.adjustments == ["Shortened 1 clip by 8 s in all (8 s asked, to 12 s each)."]
    some = shorten_to(seconds=3, ids=["k1", "k3"])  # evenly over those two
    assert lengths(some) == [18.5, 20.0, 18.5, 8.0, 20.0]


@pytest.mark.parametrize(
    ("op", "error"),
    [
        (
            {"to": 12, "seconds": 3},
            "give seconds (to take off) or to (each clip's length), not both",
        ),
        ({"to": 12, "from": "each"}, "to is each clip's length; leave from out"),
        ({"to": 0.05}, "to must be at least 0.1 s"),
        ({"to": 25}, "no clip is longer than 25 s; a shorten never lengthens"),
        ({"to": 12, "ids": ["k4"]}, "no clip is longer than 12 s; a shorten never lengthens"),
        ({"to": 5, "ids": ["zz"]}, "not in the sequence: zz"),
        ({"to": 5, "ids": []}, "ids must be a list of moment ids in the sequence"),
    ],
)
def test_shorten_to_and_ids_errors(op: dict, error: str) -> None:
    assert shorten_to(**op).error == f"op 1 (shorten): {error}"


@pytest.mark.parametrize(
    "op",
    [{"seconds": 5}, {"seconds": 5, "from": "start"}, {"seconds": 5, "from": "each"}, {"to": 25}],
    ids=["evenly", "start", "each", "to"],
)
def test_a_shorten_never_cuts_a_whole_dialogue_stretch_out_of_a_clip_that_stays(op: dict) -> None:
    """D2 (step 2b): a clip 20-50 s plays the stretch 21-24 s whole; its end lies in a stretch
    that runs past it. Main cut the start to 25 s, leaving the stretch out of a clip that stays;
    the menus cut only before the stretch, give less, and say what kept the rest."""
    talk = [word(15.0 + 0.5 * k, 15.4 + 0.5 * k) for k in range(90)]
    planner = Planner({A: talk}, {A: [(21.0, 24.0, "dialogue"), (35.0, 55.0, "dialogue")]})
    rows = [{"id": "c", "source": A, "start": 20.0, "end": 50.0, "label": "c"}]
    durations = ops.Durations({A: 2000.0}, lambda _p: None)
    out = ops.apply_ops(rows, [{"op": "shorten", **op}], [], durations, planner=planner)
    assert out.error is None and out.after is not None, out.error
    (row,) = out.after
    assert row["start"] <= 21.0 and row["end"] == 50.0, row
    assert "the rest would cut into a dialogue stretch" in out.adjustments[0], out.adjustments


def test_a_shorten_from_the_start_keeps_a_stretch_across_touching_clips_in_one_piece() -> None:
    """Touching clips (step 2b, as #1995): A (20-38 s) and B (38-56 s) share the stretch 36-40 s.
    Shortening the opening by A's 18 s removed A alone on main, splitting the stretch; A goes
    only with B, so A's start is cut instead, short of the stretch."""
    talk = [word(15.0 + 0.5 * k, 15.4 + 0.5 * k) for k in range(90)]
    planner = Planner({A: talk}, {A: [(36.0, 40.0, "dialogue")]})
    rows = [
        {"id": "A", "source": A, "start": 20.0, "end": 38.0, "label": "A"},
        {"id": "B", "source": A, "start": 38.0, "end": 56.0, "label": "B"},
    ]
    durations = ops.Durations({A: 2000.0}, lambda _p: None)
    op = {"op": "shorten", "seconds": 18, "from": "start"}
    out = ops.apply_ops(rows, [op], [], durations, planner=planner)
    assert out.error is None and out.after is not None, out.error
    got = {r["id"]: r for r in out.after}
    assert set(got) == {"A", "B"}
    assert 20.0 < got["A"]["start"] <= 36.0 and got["A"]["end"] == 38.0
    assert got["B"] == rows[1]


def _pair_and_c(**a: Any) -> list[dict[str, Any]]:
    """A (20-28 s) and B (28-48 s) touch and share a dialogue stretch (26-30 s); C is 60-80 s."""
    return [
        {"id": "A", "source": A, "start": 20.0, "end": 28.0, "label": "A", **a},
        {"id": "B", "source": A, "start": 28.0, "end": 48.0, "label": "B"},
        {"id": "C", "source": A, "start": 60.0, "end": 80.0, "label": "C"},
    ]


def _talk_planner() -> Planner:
    talk = [word(15.0 + 0.5 * k, 15.4 + 0.5 * k) for k in range(140)]
    return Planner({A: talk}, {A: [(26.0, 30.0, "dialogue")]})


def test_a_shorten_from_the_start_takes_all_a_clip_gives_then_the_next() -> None:
    """Review of #1999 (F2): 10 s from the start. A and B go only together (28 s, too much), so
    A's start gives all it can, short of the stretch; B's start is in the stretch and gives
    nothing; C gives the rest. C is never cut while A is left as it was."""
    rows = _pair_and_c()
    durations = ops.Durations({A: 2000.0}, lambda _p: None)
    op = {"op": "shorten", "seconds": 10, "from": "start"}
    planner = _talk_planner()
    out = ops.apply_ops(rows, [op], [], durations, planner=planner)
    assert out.error is None and out.after is not None, out.error
    got = {r["id"]: r for r in out.after}
    assert 25.0 < got["A"]["start"] <= 26.0 and got["A"]["end"] == 28.0
    assert got["B"] == rows[1]
    assert 60.0 < got["C"]["start"] < 66.0 and got["C"]["end"] == 80.0
    took = total(rows, planner) - total(out.after, planner)
    assert took == pytest.approx(10.0, abs=amounts.tolerance(10.0)), took
    assert out.adjustments[0].startswith("Shortened the opening of the edit by "), out.adjustments


def test_an_exact_shorten_from_the_start_takes_no_touching_group() -> None:
    """Review of #1999 (F3): an exact shorten cuts where it is asked, stretches or not, so the
    touching pair is no group: 10 s from the start removes A (8 s) and cuts B's start exactly,
    as main did."""
    rows = _pair_and_c()
    durations = ops.Durations({A: 2000.0}, lambda _p: None)
    op = {"op": "shorten", "seconds": 10, "from": "start", "exact": True}
    out = ops.apply_ops(rows, [op], [], durations, planner=_talk_planner())
    assert out.error is None and out.after is not None, out.error
    got = {r["id"]: r for r in out.after}
    assert set(got) == {"B", "C"} and out.range_removed == ["A"]
    assert 29.5 <= got["B"]["start"] <= 30.6 and got["B"].get("exact")  # main: 30.5
    assert got["C"] == rows[2]


class _Follows(Planner):
    """A :class:`Planner` whose row ``who`` is planned at ``alone`` once the row ``gone`` is out of
    the rows (an edge a shorten cut, sticky, stays where it is cut): a neighbour's planned edge
    that moves when the clip next to it is removed."""

    def __init__(self, words, spans, who: str, gone: str, alone: tuple[float, float], edges=None):
        super().__init__(words, spans, edges)
        self.who, self.gone, self.alone = who, gone, alone

    def plan(self, rows):
        out = super().plan(rows)
        if self.who in out and all(r["id"] != self.gone for r in rows):
            (r,) = (r for r in rows if r["id"] == self.who)
            out[self.who] = (
                r["start"] if r.get("sticky_start") else self.alone[0],
                r["end"] if r.get("sticky_end") else self.alone[1],
            )
        return out


def test_a_shorten_from_the_start_cuts_inside_a_clips_planned_edges_when_one_is_near() -> None:
    """Review of #1999 (F2, as shorten_near seed 9): A goes, and B (row 40-65 s, planned 40-60 s)
    is then planned to 65 s. The start cut nearest what is left is at the pause just past B's
    planned end (60.2 s), which would play only footage B did not; it was the one cut tried, so B
    was passed over and D cut, though the pause at 59.7 s is inside B's planned edges. The menu
    offers no cut past them: B gives what it can inside them and the op lands."""
    talk = [word(30.0, 59.6), word(59.8, 60.1), word(60.3, 80.0)]  # pauses after 59.6 and 60.1
    planner = _Follows({A: talk}, {}, "B", "A", (40.0, 65.0), {"B": (40.0, 60.0)})
    rows = [
        {"id": "A", "source": A, "start": 10.0, "end": 20.0, "label": "A"},
        {"id": "B", "source": A, "start": 40.0, "end": 65.0, "label": "B"},
        {"id": "D", "source": A, "start": 100.0, "end": 140.0, "label": "D"},
    ]
    durations = ops.Durations({A: 2000.0}, lambda _p: None)
    op = {"op": "shorten", "seconds": 25.2, "from": "start"}
    out = ops.apply_ops(rows, [op], [], durations, planner=planner)
    assert out.error is None and out.after is not None, out.error
    b, d = out.after
    assert out.range_removed == ["A"]
    assert 59.6 <= b["start"] <= 59.8 and b["end"] == 65.0, b
    assert d == rows[2]
    took = total(rows, planner) - total(out.after, planner)
    assert took == pytest.approx(25.2, abs=amounts.tolerance(25.2)), took


def test_an_exact_shorten_from_the_start_cuts_past_a_rows_own_end_inside_its_planned_one() -> None:
    """Review of #1999 (F7, as shorten_near seed 572): A (10 s) goes and B (33-40 s, planned
    33-48 s) gives the other 12 s exactly, its start at 45 s: past its own end, inside the
    planned one an exact row keeps. As on main; the menus stopped B short of its own end."""
    rows = [
        {"id": "A", "source": A, "start": 20.0, "end": 30.0, "label": "A"},
        {"id": "B", "source": A, "start": 33.0, "end": 40.0, "label": "B"},
    ]
    planner = Planner({A: []}, {}, {"B": (33.0, 48.0)})
    durations = ops.Durations({A: 2000.0}, lambda _p: None)
    op = {"op": "shorten", "seconds": 22, "from": "start", "exact": True}
    out = ops.apply_ops(rows, [op], [], durations, planner=planner)
    assert out.error is None and out.after is not None, out.error
    (b,) = out.after
    assert out.range_removed == ["A"]
    assert b["start"] == pytest.approx(45.0, abs=1e-3) and b["end"] == 48.0 and b.get("exact"), b
    assert out.adjustments[0].startswith("Shortened the opening of the edit by 22 s (22 s asked)")


def test_a_clip_that_fits_is_cut_instead_when_removing_it_takes_more_than_is_left() -> None:
    """Review of #1999 (F8): A (8 s) fits in the 10 s asked, but once it is gone B is planned
    from 44 s, not 40 s: removing A takes 12 s. A is cut instead, giving all it can, and B gives
    the rest at its start."""
    planner = _Follows({A: []}, {}, "B", "A", (44.0, 60.0))
    rows = [
        {"id": "A", "source": A, "start": 20.0, "end": 28.0, "label": "A"},
        {"id": "B", "source": A, "start": 40.0, "end": 60.0, "label": "B"},
    ]
    durations = ops.Durations({A: 2000.0}, lambda _p: None)
    out = ops.apply_ops(rows, [{"op": "shorten", "seconds": 10, "from": "start"}], [], durations,
                        planner=planner)  # fmt: skip
    assert out.error is None and out.after is not None, out.error
    a, b = out.after
    assert out.range_removed == []
    assert a["id"] == "A" and 20.0 < a["start"] < 28.0 and a["end"] == 28.0, a
    assert b["id"] == "B" and 40.0 < b["start"] < 44.0 and b["end"] == 60.0, b
    took = total(rows, planner) - total(out.after, planner)
    assert took == pytest.approx(10.0, abs=amounts.tolerance(10.0)), took


def test_a_clip_whose_every_cut_is_refused_passes_the_rest_to_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review of #1999 (F8), "take part, then next": from the start, every cut of A is refused
    (as a guard or pin refuses one that would replay or play new footage; refused here by a
    stub). A gives nothing, so B gives the 5 s. With A alone named, nothing can give: the error
    says a cut was refused."""
    real = ops._cut_at

    def refuse_a(rows, cuts, *a, **kw):
        if any(rows[i]["id"] == "A" for i, _side in cuts):
            return None
        return real(rows, cuts, *a, **kw)

    monkeypatch.setattr(ops.length, "_cut_at", refuse_a)
    rows = [
        {"id": "A", "source": A, "start": 20.0, "end": 30.0, "label": "A"},
        {"id": "B", "source": A, "start": 40.0, "end": 60.0, "label": "B"},
    ]
    planner = Planner({A: []})
    durations = ops.Durations({A: 2000.0}, lambda _p: None)
    op = {"op": "shorten", "seconds": 5, "from": "start"}
    out = ops.apply_ops(rows, [op], [], durations, planner=planner)
    assert out.error is None and out.after is not None, out.error
    a, b = out.after
    assert a == rows[0]
    assert b["start"] == pytest.approx(45.0, abs=amounts.tolerance(5.0)) and b["end"] == 60.0, b
    alone = ops.apply_ops(rows, [{**op, "ids": ["A"]}], [], durations, planner=planner)
    assert alone.error == f"op 1 (shorten): {ops.REPLAYS}"


@pytest.mark.script
@pytest.mark.parametrize(
    ("seed", "near"),
    [(9, amounts.tolerance(59.63)), (572, 0.05), (519, 0.05), (195, 1e-3)],
    ids=["seed9-plain-start", "seed572-exact-start", "seed519-exact-end", "seed195-exact-end"],
)
def test_near_shortens_from_the_reviews_of_1999_land(seed: int, near: float) -> None:
    """Review of #1999 on fit_eval's ``shorten_near`` worlds. Seed 9 (F2): c08 was passed over,
    its one cut tried just past its planned end, and the op came 3.8 s short. Seeds 572 and 519
    (F7, exact): main lands each to the hundredth, the exact share's cut past a row's own edge
    (519: past c07's own start, and the clip next to it pinned gives seconds of its own).
    Seed 195 (exact, from the end): a try 2.2 s over is asked again, not taken as landed."""
    fe = load_script("fit_eval")
    rows, cands, said_, events, *_ = fe.near_world(seed)
    planner = fe.make_planner("near", said_, events)
    op = fe.shorten_op(seed, rows, planner.plan(rows))
    durations = ops.Durations({A: 8000.0}, lambda _p: None)
    out = ops.apply_ops(rows, [op], cands, durations, planner=planner)
    assert out.error is None and out.after is not None, out.error
    took = total(rows, planner) - total(out.after, planner)
    assert took == pytest.approx(op["seconds"], abs=near), (op, out.adjustments)
