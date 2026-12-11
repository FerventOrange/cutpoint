"""Score readout of the OCR layer (split from ``killfeed.py``, #1085 A347):
:class:`ScoreTracker` turns a "score" region's numbers into ``score`` events.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np

from cutpoint.events.discover import SCORE_SLOT_PX, score_value
from cutpoint.events.regions import RefMap

# Score readout (:class:`ScoreTracker`): the number in a "score" region (a round score, a
# counter; :func:`~cutpoint.events.discover.score_value`) is read per slot (boxes whose centres
# lie within half of SCORE_SLOT_PX across, scaled to the game picture). A value counts once read SCORE_CONFIRM times in a
# row at SCORE_MIN_CONF or more. A change is an event when the new value is one more or one
# less than the old, the old one held SCORE_HOLD_S, and the HUD showed no number for at most
# SCORE_MAX_GAP_S between them; each slot keeps the direction of its first change (a counter
# that counts down is fine, a step back afterwards is no event). Anything else is taken as the
# new value silently (a reset between matches). A value that comes back within SCORE_HOLD_S is
# a misread. A slot whose value changes more often than every SCORE_HOLD_S (median) or that
# shows more than SCORE_MAX_VALUES values is no score (a clock, ammo): no events from it.
# A move up of more than the rule's step (a try and its conversion, tennis 0 to 15,
# :func:`_score_jumps`) is an event too when the number is plausible: the new value
# held SCORE_HOLD_S, was read SCORE_JUMP_READS times or more and did not fall back within
# SCORE_MAX_GAP_S. A score never drops by several points: a drop of more than the step in the
# slot's direction is always implausible, as is a move up that does not hold or falls back. One
# odd move (a misread that held, a skipped change) is ignored on its own; a slot is no score once
# SCORE_MAX_ODD_JUMPS such moves are seen: a count of items (gadgets placed, charges used) that
# drops by several at a time or jumps back and forth is no round score (#872).
SCORE_CONFIRM = 2
SCORE_MIN_CONF = 0.7
SCORE_HOLD_S = 15.0
SCORE_MAX_GAP_S = 60.0
SCORE_MAX_VALUES = 12
SCORE_JUMP_READS = 4
SCORE_MAX_ODD_JUMPS = 3


@dataclass(frozen=True)
class ScoreRules:
    """The rules of one :class:`ScoreTracker` that differ by HUD. The defaults are the
    gameplay HUD's (a change of one, 1-2 digits, :data:`SCORE_MAX_VALUES`). An overlay
    scoreboard (#1069, :data:`OVERLAY_SCORE_RULES`) counts a change of 1 to ``max_step``
    points at once (a try, a three-pointer), reads up to ``digits`` digits and has no value
    cap (``max_values`` None: a basketball score shows a hundred values); a move by more
    than ``max_step`` in the slot's direction is an event when it is plausible (a try and its
    conversion, tennis 0 to 15), and repeated implausible ones mark a count of items, no score
    (:func:`_score_jumps`). With ``increase_only`` the direction is up from the start: a
    drop (21 to 0 at a new match or period) is a reset, never an event nor a jump."""

    max_step: int = 1
    digits: int = 2
    max_values: int | None = SCORE_MAX_VALUES
    increase_only: bool = False


GAMEPLAY_SCORE_RULES = ScoreRules()
OVERLAY_SCORE_RULES = ScoreRules(max_step=6, digits=3, max_values=None, increase_only=True)


@dataclass
class _ScoreRun:
    """Reads of one value in a row (:class:`ScoreTracker`)."""

    value: int
    first: float
    last: float
    n: int
    conf: float  # the sum of the reads' confidences

    def held(self) -> float:
        return self.last - self.first


def _score_runs(reads: list[tuple[float, int, float]]) -> list[_ScoreRun]:
    """The confirmed values of one slot in time order: runs of :data:`SCORE_CONFIRM` reads or
    more of one value (each within :data:`SCORE_MAX_GAP_S` of the last), runs of one value
    joined across the misreads between them, and a value that comes back within
    :data:`SCORE_HOLD_S` joined across the other one (a misread too)."""
    runs: list[_ScoreRun] = []
    for t, v, c in reads:
        last = runs[-1] if runs else None
        if last is not None and last.value == v and t - last.last <= SCORE_MAX_GAP_S:
            last.last, last.n, last.conf = t, last.n + 1, last.conf + c
        else:
            runs.append(_ScoreRun(v, t, t, 1, c))
    out: list[_ScoreRun] = []
    for r in (r for r in runs if r.n >= SCORE_CONFIRM):
        if out and out[-1].value == r.value and r.first - out[-1].last <= SCORE_MAX_GAP_S:
            out[-1] = _join(out[-1], r)
        else:
            out.append(r)
    i = 1
    while i < len(out) - 1:
        a, b, c = out[i - 1 : i + 2]
        if a.value == c.value and b.held() < SCORE_HOLD_S and c.first - a.last <= SCORE_MAX_GAP_S:
            out[i - 1 : i + 2] = [_join(a, c)]
            i = max(1, i - 1)
        else:
            i += 1
    return out


def _join(a: _ScoreRun, b: _ScoreRun) -> _ScoreRun:
    return _ScoreRun(a.value, a.first, b.last, a.n + b.n, a.conf + b.conf)


class ScoreTracker:
    """The score readout of "score" regions: their reads per slot during the pass
    (:meth:`see`), the changes of the value as ``score`` events at its end (:meth:`finish`,
    rules at :data:`SCORE_SLOT_PX`, scaled by ``scale``: the game picture's)."""

    def __init__(self, rules: ScoreRules | None = None, scale: float = 1.0) -> None:
        self.rules = rules or ScoreRules()
        # half a slot's width (reference px): SCORE_SLOT_PX follows the picture
        self._half = SCORE_SLOT_PX / 2 if scale == 1 else SCORE_SLOT_PX * scale / 2
        self.reads: dict[tuple[str, int], list[tuple[float, int, float]]] = {}
        self._slots: dict[str, list[float]] = {}  # per region the slots' centre x (reference px)

    def see(
        self,
        t: float,
        region: str,
        items: list[tuple[list, str, float]],
        ref: tuple[float, float, RefMap],
    ) -> None:
        """Record the numbers of one read of ``region`` at ``t`` (``ref``: the crop's left and
        top in frame px and the frame's :class:`~cutpoint.events.regions.RefMap`): per slot the
        surest one."""
        rx, _, m = ref
        best: dict[int, tuple[int, float]] = {}
        for box, text, score in items:
            v = score_value(text, self.rules.digits)
            if v is None or score < SCORE_MIN_CONF:
                continue
            cx = m.ref_x(rx + (min(p[0] for p in box) + max(p[0] for p in box)) / 2)
            slot = self._slot(region, cx)
            if slot not in best or score > best[slot][1]:
                best[slot] = (v, float(score))
        for slot, (v, c) in best.items():
            self.reads.setdefault((region, slot), []).append((t, v, c))

    def _slot(self, region: str, cx: float) -> int:
        """The slot of a number centred at ``cx`` (reference px): the first one within half
        of :data:`SCORE_SLOT_PX` (scaled to the picture), or a new one there; named by its centre x."""
        xs = self._slots.setdefault(region, [])
        for x in xs:
            if abs(cx - x) <= self._half:
                return round(x)
        xs.append(cx)
        return round(cx)

    def finish(self, menu: set[float]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """The ``score`` events of the pass, reads at the ``menu`` frame times left out,
        and per slot (``<region>@<x>``) its ``reads``, ``values``, ``changes`` and whether it
        was ``disabled`` (no score: it changes too often, shows too many values or jumped
        implausibly, :func:`_score_jumps`)."""
        events: list[dict[str, Any]] = []
        stats: dict[str, Any] = {}
        rules = self.rules
        cap = rules.max_values
        for (region, slot), reads in self.reads.items():
            runs = _score_runs([r for r in reads if r[0] not in menu])
            spans = [b.first - a.first for a, b in pairwise(runs)]
            disabled = (
                (cap is not None and len({r.value for r in runs}) > cap)
                or (len(spans) >= 2 and float(np.median(spans)) < SCORE_HOLD_S)
                or _score_jumps(runs, rules)[1] >= SCORE_MAX_ODD_JUMPS
            )
            found = [] if disabled else _score_changes(runs, region, slot, rules)
            events += found
            stats[f"{region}@{slot}"] = {
                "reads": len(reads),
                "values": len({r.value for r in runs}),
                "changes": len(found),
                "disabled": disabled,
            }
        return events, stats


def _in_play(a: _ScoreRun, b: _ScoreRun) -> bool:
    """Whether the change from ``a`` to ``b`` happened in play: ``a`` held
    :data:`SCORE_HOLD_S` and at most :data:`SCORE_MAX_GAP_S` passed until ``b``."""
    return a.held() >= SCORE_HOLD_S and b.first - a.last <= SCORE_MAX_GAP_S


def _direction(runs: list[_ScoreRun], rules: ScoreRules) -> int:
    """The slot's direction: +1 with ``increase_only``, else the sign of its first in-play
    change of 1 to ``rules.max_step`` (:func:`_in_play`); 0 while unknown."""
    if rules.increase_only:
        return 1
    return next(
        (
            1 if b.value > a.value else -1
            for a, b in pairwise(runs)
            if 1 <= abs(b.value - a.value) <= rules.max_step and _in_play(a, b)
        ),
        0,
    )


def _score_jumps(
    runs: list[_ScoreRun], rules: ScoreRules = GAMEPLAY_SCORE_RULES
) -> tuple[set[int], int]:
    """``(plausible, odd)``: the moves of one slot's value by more than ``rules.max_step``
    (:class:`ScoreRules`) in its direction (:func:`_direction`, none while unknown), at most
    :data:`SCORE_MAX_GAP_S` after the old value; ``plausible`` holds the indices of the new
    values of those that are plausible, ``odd`` counts the others that held
    :data:`SCORE_HOLD_S` (a shorter one is a misread). Only a move up can be plausible: a score
    that drops by more than ``max_step`` is always an odd jump. A move up is plausible when
    the new value held :data:`SCORE_HOLD_S`, was read :data:`SCORE_JUMP_READS` times or more
    and did not fall back to the old value (within ``max_step``) within :data:`SCORE_MAX_GAP_S`.
    The old value need not have held here: menus and the HUD hidden between rounds leave it
    few reads."""
    step = _direction(runs, rules)
    plausible: set[int] = set()
    odd = 0
    for i, (a, b) in enumerate(pairwise(runs), 1):
        if (b.value - a.value) * step <= rules.max_step or b.first - a.last > SCORE_MAX_GAP_S:
            continue
        back = (
            i + 1 < len(runs)
            and abs(runs[i + 1].value - a.value) <= rules.max_step
            and runs[i + 1].first - b.first <= SCORE_MAX_GAP_S
        )
        if step > 0 and b.held() >= SCORE_HOLD_S and b.n >= SCORE_JUMP_READS and not back:
            plausible.add(i)
        elif b.held() >= SCORE_HOLD_S:  # a shorter one is a misread, ignored
            odd += 1
    return plausible, odd


def _score_changes(
    runs: list[_ScoreRun], region: str, slot: int, rules: ScoreRules = GAMEPLAY_SCORE_RULES
) -> list[dict[str, Any]]:
    """The ``score`` events of one slot's confirmed values: at the last
    read of the old value, ending at the first read of the new one; a change is 1 to
    ``rules.max_step`` points (:class:`ScoreRules`), or a plausible jump (:func:`_score_jumps`);
    up only with ``increase_only``."""
    out = []
    max_step = rules.max_step
    step = 1 if rules.increase_only else 0  # the slot's direction (+1 or -1), once set
    jumps = _score_jumps(runs, rules)[0]
    for i, (a, b) in enumerate(pairwise(runs), 1):
        d = b.value - a.value
        gap = b.first - a.last
        if not _in_play(a, b) or not (1 <= abs(d) <= max_step or i in jumps):
            continue  # a reset or a misread: the new value counts from here
        if step and (d > 0) != (step > 0):
            continue  # a step back
        step = 1 if d > 0 else -1
        out.append(
            {
                "t": round(a.last, 2),
                "end": round(b.first, 2),
                "type": "score",
                "text": f"{a.value} > {b.value}",
                "confidence": round(min(a.conf / a.n, b.conf / b.n), 3),
                "region": region,
                "before": a.value,
                "after": b.value,
                "seen_at": round(b.first, 2),
                "gap_s": round(gap, 2),
                "slot": slot,
            }
        )
    return out
