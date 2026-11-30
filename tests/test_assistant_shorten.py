"""The shorten op's properties over seeded worlds (#1354 PR B): the amount it states and
cuts, the clips it names, the edges it keeps and where its cuts land. The worlds and ops are
those of test_assistant_cut_range.py."""

from __future__ import annotations

import random
import re

import pytest

from assistant_helpers import A, B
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
