"""AI Chat ``shorten`` keeps dialogue stretches and events whole at both edges (#1692): on a
plain row, a start or end cut the snap leaves deep inside one moves back to the span's own
edge, so the clip plays it whole and gives up less; a span that begins before the clip's
planned start (or ends past its planned end) leaves that edge where it is. Exact shortens cut
where they are asked.

The words and events are invented; :class:`PurePlanner` plans them with the export's own pure
functions. One clip 10-40 s of source A over talk that runs on from 10 to 70 s, a sentence
every 2.9 s; it plans to 10-42.88 s.
"""

from __future__ import annotations

from typing import Any

import pytest

from assistant_helpers import A
from cutpoint.assistant import amounts, ops
from test_assistant_cut_range import PurePlanner, said

ROW = {"id": "r1", "source": A, "start": 10.0, "end": 40.0, "label": "x"}
OTHER = {"id": "r2", "source": A, "start": 75.0, "end": 90.0, "label": "y"}  # after the talk
PLAIN = ["each", "evenly"]


def talk(a: float, b: float) -> list[dict[str, Any]]:
    """Invented words from ``a`` to ``b``: sentences of six 0.4 s words, 0.1 s apart."""
    out: list[dict[str, Any]] = []
    t = a
    while t < b:
        out += said(t, *[0.4] * 6, gap=0.1)
        t = out[-1]["end"] + 0.1
    return out


def dialogue(a: float, b: float) -> dict[str, Any]:
    return {"kind": "text", "type": "dialogue", "source": A, "start": a, "end": b}


def event(a: float, b: float) -> dict[str, Any]:
    return {"kind": "audio", "label": "Cheering", "confidence": 0.5, "source": A, "start": a,
            "end": b}  # fmt: skip


TALK = talk(10.0, 70.0)


def planner_for(events: list[dict[str, Any]]) -> PurePlanner:
    return PurePlanner({A: TALK}, {A: events}, 100.0)


def shorten(events: list[dict[str, Any]], rows: list[dict[str, Any]], **kw: Any):
    """``(outcome, held)``: a 4 s shorten of ``rows``, and the spans a cut keeps whole."""
    planner = planner_for(events)
    held = amounts.guards(s for s in planner.protected(A) if s[2] != "utterance")
    durations = ops.Durations({A: 100.0}, lambda _p: None)
    op = {"op": "shorten", "seconds": 4, **kw}
    return ops.apply_ops(rows, [op], [], durations, planner=planner), held


def row(out: Any, rid: str = "r1") -> dict[str, Any]:
    return next(r for r in out.after if r["id"] == rid)


def inside_any(t: float, held: list[amounts.Guard]) -> bool:
    return amounts.inside(t, held) is not None


def in_a_word(t: float) -> bool:
    return any(w["start"] < t < w["end"] for w in TALK)


def clean_edge(t: float, held: list[amounts.Guard]) -> None:
    """``t`` lies in no word and no span a cut keeps whole."""
    assert not in_a_word(t) and not inside_any(t, held), (t, held)


# a long dialogue stretch over the planned end: no end cut can leave it, so the start gives.
# The first span starts in the word 11.0-11.4 s (with its lead breath, at 11.1 s)
STARTS = {
    "dialogue": [dialogue(11.25, 30.0), dialogue(32.0, 65.0)],
    "event": [event(11.25, 29.0), dialogue(32.0, 65.0)],
}


@pytest.mark.parametrize("mode", PLAIN)
@pytest.mark.parametrize("kind", ["dialogue", "event"])
def test_a_start_cut_inside_a_span_moves_back_to_the_span_start(kind: str, mode: str) -> None:
    """The start goes back to the span's start and, as that is in a word, to the gap before
    it (10.9-11.0 s): the span plays whole and no word is cut. The clip gives less, and the
    line says what kept the rest."""
    events = STARTS[kind]
    out, held = shorten(events, [ROW], **{"from": mode})
    assert out.error is None, out.error
    first = held[0]
    assert first[2] == (kind,) and first[0] > ROW["start"] and in_a_word(first[0])
    r = row(out)
    assert ROW["start"] < r["start"] <= first[0] and r["start"] == pytest.approx(10.95)
    clean_edge(r["start"], held)
    planned = planner_for(events).plan(out.after)["r1"]
    assert planned[0] == pytest.approx(r["start"]) and not in_a_word(planned[0])
    assert r["end"] == ROW["end"] and r.get("sticky_start") and not r.get("sticky_end")
    line = out.adjustments[0]
    assert ops.KEPT_WHOLE[kind] in line and " of the 4 s asked" in line, line  # it gave less
    if mode == "each":  # the end it could not cut is in the dialogue stretch over it
        assert "the rest would cut into a dialogue stretch)" in line, line


@pytest.mark.parametrize("mode", PLAIN)
@pytest.mark.parametrize("kind", ["dialogue", "event"])
def test_an_end_cut_inside_a_span_moves_out_to_the_span_end(kind: str, mode: str) -> None:
    """The end cut at 38.88 s is over 3 s from either side of the span: the snap leaves it
    there, and it moves to the span's end (dialogue stretches now as events since #1488), here
    in the word 42.0-42.4 s, so to the gap after it, short of the planned end 42.88 s. That
    gives less than the 4 s asked: what is missing comes from the start, at a sentence end
    outside every span."""
    events = [dialogue(30.0, 41.7)] if kind == "dialogue" else [event(30.0, 40.2)]
    out, held = shorten(events, [ROW], **{"from": mode})
    assert out.error is None, out.error
    (span,) = held
    assert span[2] == (kind,) and in_a_word(span[1])
    r = row(out)
    assert span[1] <= r["end"] < 42.88 and r["end"] == pytest.approx(42.45)
    assert r.get("sticky_end")
    clean_edge(r["end"], held)
    planned = planner_for(events).plan(out.after)["r1"]
    assert planned[1] == pytest.approx(r["end"]) and not in_a_word(planned[1])
    assert r["start"] == ROW["start"] or not inside_any(r["start"], held)


@pytest.mark.parametrize("mode", PLAIN)
def test_a_shorten_that_can_only_cut_into_spans_never_takes_more_than_asked(mode: str) -> None:
    """One clip whose start lies in a dialogue stretch that began before it and whose end
    cuts land in another stretch: evenly used to take 11 s of the 4 s asked (the end at the
    second stretch's start); now it takes at most the amount and its tolerance, or nothing."""
    events = [dialogue(5.0, 30.0), dialogue(32.0, 65.0)]
    out, _held = shorten(events, [ROW], **{"from": mode})
    if out.error is not None:
        assert "cuts nothing" in out.error
        return
    planner = planner_for(events)
    before, after = planner.plan([ROW])["r1"], planner.plan(out.after)["r1"]
    got = (before[1] - before[0]) - (after[1] - after[0])
    assert got <= 4 + amounts.tolerance(4), out.adjustments


@pytest.mark.parametrize("mode", ["start", "end"])
@pytest.mark.parametrize("events", [STARTS["dialogue"], STARTS["event"], [dialogue(25.0, 47.0)]])
def test_from_the_start_or_end_no_moved_edge_lies_inside_a_span(
    events: list[dict[str, Any]], mode: str
) -> None:
    out, held = shorten(events, [ROW, OTHER], **{"from": mode})
    if out.error is not None:  # every cut there splits a span: nothing cut
        assert "cuts nothing" in out.error
        return
    for r in out.after:
        was = ROW if r["id"] == "r1" else OTHER
        for side in ("start", "end"):
            if r[side] != was[side]:
                assert not inside_any(r[side], held), (r, held)


@pytest.mark.parametrize("mode", PLAIN)
def test_a_span_that_starts_before_the_clip_leaves_its_start_as_it_is(mode: str) -> None:
    """The dialogue stretch from 5 s starts before the clip: moving the start back to it would
    grow the clip, so its start stays, the row is unchanged and not sticky, and the other clip
    gives."""
    out, held = shorten([dialogue(5.0, 30.0), dialogue(32.0, 65.0)], [ROW, OTHER], **{"from": mode})
    assert out.error is None, out.error
    assert held[0][0] < ROW["start"]
    assert row(out) == ROW
    assert row(out, "r2")["end"] < OTHER["end"]


@pytest.mark.parametrize("events", [STARTS["dialogue"], STARTS["event"], [dialogue(30.0, 42.0)]])
def test_an_exact_shorten_cuts_where_it_is_asked(events: list[dict[str, Any]]) -> None:
    out, held = shorten(events, [ROW], exact=True)
    assert out.error is None, out.error
    r = row(out)
    assert r["exact"] and r["start"] == ROW["start"]
    assert r["end"] == pytest.approx(42.88 - 4)  # in the span: exact cuts are not moved
    assert inside_any(r["end"], held)
    assert not r.get("sticky_start") and not r.get("sticky_end")
