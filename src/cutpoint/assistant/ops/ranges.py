"""Range ops: ``cut_range`` and ``keep_range`` (:func:`_range`, with :func:`_cut_fix`, the advice
of an exact cut it refuses), the cut a range op makes in the rows (:func:`_cut_rows`,
:class:`_Cuts`), where its edges go (:class:`_Places`), and the row a range op makes
(:func:`_range_row`).

Moved out of ``ops`` unchanged; every name here that callers use is importable from
:mod:`cutpoint.assistant.ops` too. :class:`OpsError`, :data:`KEPT_WHOLE` and the small helpers below it (:func:`_number`,
:func:`_whole`, :func:`_first_or_last`, :func:`_at_error`, :func:`_widened`, :func:`_snap_why`,
:func:`_holds`) are shared with the rest of ``ops``, which imports them from here.
:data:`REPLAYS`, :func:`_merge` and :func:`_amount` moved here from ``length.py``, which imports
this module and so cannot be imported by it; :func:`_longer` is shared with ``tighten.py``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from cutpoint.assistant import amounts
from cutpoint.assistant.ops.walls import (
    _guard_walls,
    _pin_neighbours,
    _Pins,
    _plays_new,
    _removed_spans,
    _settle_pins,
)
from cutpoint.clips import MIN_EXPORT_S, too_short
from cutpoint.config import source_path
from cutpoint.segments import LABEL_MAX, ROW_FLAGS

if TYPE_CHECKING:
    from cutpoint.assistant.ops import Planner


class OpsError(ValueError):
    """An op or the sequence it gives breaks a rule; the message is for the model."""


# What a range op's edge was moved out of, in its line for the user
KEPT_WHOLE = {
    "dialogue": "a dialogue stretch",
    "event": "an event and its reaction",
}


def _number(op: dict[str, Any], key: str, where: str) -> float | None:
    v = op.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise OpsError(f"{where}: {key} must be a number of seconds")
    return float(v)


def _whole(v: Any) -> Any:
    """``v`` as an int when it is a whole number given as an int, a float (``3.0``) or a string
    of digits (``"3"``); anything else (bool, fraction, other text) as it is."""
    if isinstance(v, float) and math.isfinite(v) and v == int(v):
        return int(v)
    if isinstance(v, str) and v.isascii() and v.isdigit():
        return int(v)
    return v


def _first_or_last(at: int | None, count: int) -> int:
    """An add's checked ``at`` (None or a whole number from 0) in a sequence of ``count`` rows,
    as a position from 1: 0 is the first, as a model counting from 0 means it; none, or past
    the end, is the last."""
    if at == 0:
        return 1
    return at if at is not None and at <= count + 1 else count + 1


def _at_error(count: int) -> str:
    """The error of a bad ``at`` in a sequence of ``count`` rows."""
    return f"at must be a position from 1 to {count + 1}, or left out to add it last"


def _widened(start: float, end: float, duration: float | None) -> tuple[float, float]:
    """``start``-``end`` widened to :data:`MIN_EXPORT_S` around its middle, kept within 0 and
    ``duration`` (when known; a source shorter than that keeps what it has)."""
    # the end from the rounded start, so the range is MIN_EXPORT_S to the millisecond
    start = round((start + end) / 2 - MIN_EXPORT_S / 2, 3)
    end = round(start + MIN_EXPORT_S, 3)
    if start < 0:
        start, end = 0.0, MIN_EXPORT_S
    if duration is not None and end > duration:
        start, end = max(0.0, round(duration - MIN_EXPORT_S, 3)), duration
    return start, end


def _range_row(
    op: dict[str, Any],
    rows: list[dict[str, Any]],
    durations: Mapping[str, float | None],
    where: str,
) -> tuple[int, dict[str, Any]]:
    """``(index, row)`` of an ``add_range`` op: an exact row of ``source`` from ``start`` to
    ``end`` with a new id, to insert at ``at`` (last by default). A range shorter than
    :data:`MIN_EXPORT_S` (Whisper times a short word such as "a" at 0.05 s) is widened to it
    around its middle, within the source."""
    source = op.get("source")
    if not isinstance(source, str) or source not in durations:
        raise OpsError(f"{where}: source is not a file of this project")
    where = f"{where[:-1]} {source_path(source).name})"
    start, end = _number(op, "start", where), _number(op, "end", where)
    if start is None or end is None:
        raise OpsError(f"{where}: needs start and end, in seconds of the source")
    if start < 0 or end < start:
        raise OpsError(f"{where}: needs 0 <= start <= end (got {start:g}-{end:g})")
    if too_short(start, end):
        start, end = _widened(start, end, durations[source])
    at = _whole(op.get("at"))
    if at is not None and (isinstance(at, bool) or not isinstance(at, int) or at < 0):
        raise OpsError(f"{where}: {_at_error(len(rows))}")
    at = _first_or_last(at, len(rows))
    label = op.get("label")
    if label is not None and not isinstance(label, str):
        raise OpsError(f"{where}: label must be text")
    stamp = f"{source}|{round(start, 3)}|{round(end, 3)}"
    base = "r" + hashlib.sha256(stamp.encode("utf-8")).hexdigest()[:10]
    taken = {row["id"] for row in rows}
    sid, n = base, 1
    while sid in taken:  # the same range again: a repeat
        n += 1
        sid = f"{base}-{n}"
    row = {
        "id": sid,
        "source": source,
        "start": start,
        "end": end,
        "label": (label or "").strip()[:LABEL_MAX] or "words",
        "exact": True,
    }
    return at - 1, row


class _Places:
    """Where a range op's cut in a source goes (:meth:`place`): onto a found word,
    out of a dialogue stretch or an event, else to a pause (:func:`amounts.snap`); exactly where
    asked with ``exact``. The words and spans of each source are read once."""

    def __init__(
        self, planner: Planner | None, words: Sequence[tuple[str, float]], exact: bool
    ) -> None:
        self.planner, self.words, self.exact = planner, words, exact
        self._seen: dict[str, tuple[list[amounts.Guard], amounts.Talk]] = {}

    def _read(self, source: str) -> tuple[list[amounts.Guard], amounts.Talk]:
        if source not in self._seen:
            kept = self.planner.protected(source) if self.planner is not None else []
            said = self.planner.words(source) if self.planner is not None else []
            # speech that runs on is cut at its pauses: only dialogue and events are kept whole
            spans = amounts.guards(s for s in kept if s[2] != "utterance")
            self._seen[source] = (spans, amounts.Talk.of(said))
        return self._seen[source]

    def talk(self, source: str) -> amounts.Talk:
        """The words of ``source``."""
        return self._read(source)[1]

    def held(self, source: str) -> list[amounts.Guard]:
        """The dialogue stretches and events of ``source`` a cut keeps whole, with breaths."""
        return self._read(source)[0]

    def place(self, source: str, t: float) -> amounts.Cut:
        """The cut asked at ``t`` (source seconds) of ``source``."""
        if self.exact:
            return amounts.Cut(t, t, exact=True)
        spans, talk = self._read(source)
        return amounts.snap(t, spans, (w for s, w in self.words if s == source), talk)


def _snap_why(c: amounts.Cut) -> str:
    """Why a cut edge moved: out of the spans it fell in, to a pause, or onto a found word."""
    if c.kinds:
        return f"to keep {' and '.join(KEPT_WHOLE[k] for k in c.kinds)} whole"
    return "onto a found word" if c.exact else c.why


EDGE_S = 0.01  # a range edge this close to a clip's edge is at it: the planner's rounding


TAKE_REST = "to take the rest of a clip"


EXACT_WHOLE = "as an exact clip is kept whole"


@dataclass
class _Cuts:
    """What :func:`_cut_rows` did: ``counts`` of rows removed, shortened, split and left whole
    (exact), ``moves``: per cut edge (edit seconds) how far the user is told it moved and why
    (a snap, the rest of a clip taken, an exact clip kept), and ``held``: the planned seconds of
    the cut kept on purpose (less those cut beyond it)."""

    counts: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(("removed", "shortened", "split", "whole"), 0)
    )
    moves: dict[float, tuple[float, str]] = field(default_factory=dict)
    held: float = 0.0
    pieces: dict[str, str] = field(default_factory=dict)  # a split piece's id -> its row's id
    pins: _Pins = field(default_factory=lambda: _Pins())


def _holds(outer: dict[str, Any], inner: dict[str, Any]) -> bool:
    """Whether the row ``outer`` contains the range of the row ``inner`` (same source)."""
    return (
        outer is not inner
        and outer["source"] == inner["source"]
        and outer["start"] <= inner["start"] + 1e-6
        and inner["end"] <= outer["end"] + 1e-6
    )


def _cut_rows(
    rows: list[dict[str, Any]],
    edges: Mapping[str, tuple[float, float]] | None,
    spans: list[tuple[float, float]],
    parts: list[tuple[float, float]],
    place: Callable[[str, float], amounts.Cut],
    tol: float,
    durations: Mapping[str, float | None],
    where: str,
    exact: bool | None,
) -> tuple[list[dict[str, Any]], _Cuts]:
    """``rows`` (at ``spans`` in edit time, planned at ``edges``) without the edit-time
    ``parts``. A row's pieces that are left keep its own edges; a new edge is the planned
    position ``place`` moves it to, never outside the row's raw range, and exact only with the
    op's ``exact`` (then it may be in the row's planned tail or lead, and a row such a cut took
    only a tail or lead of is exact too: #1461; an exact piece's edge no cut set is the row's
    planned one, so it keeps its lead or tail there: #1464). A piece under
    :data:`MIN_EXPORT_S` goes, unless it held more than ``tol`` or is what a keep keeps:
    then a snap's edge goes to the span's other side, or (not with ``exact``) the piece keeps
    the least of the row (the planned stretch is the export's tail or lead). The first piece
    keeps the row's id. A row the export drops (inside another clip) stays only inside a row
    left."""
    out: list[dict[str, Any] | None] = []  # None: a hidden row, decided once the others are cut
    hidden: list[dict[str, Any]] = []
    info = _Cuts()
    for row, (e0, e1) in zip(rows, spans, strict=True):
        size = e1 - e0
        if size <= 0:
            out.append(None)
            hidden.append(row)
            continue
        # (start, end, the cut edge at its start, at its end): None for the row's own edge
        whole: tuple[float, float, float | None, float | None] = (0.0, size, None, None)
        pieces = [whole]
        for x0, x1 in parts:
            c0, c1 = x0 - e0, x1 - e0
            pieces = [
                q
                for p0, p1, h, t in pieces
                for q in (
                    [(p0, p1, h, t)]
                    if c1 <= p0 + EDGE_S or c0 >= p1 - EDGE_S  # at most at the edge: not cut
                    else [(p0, c0, h, x0)] * (c0 > p0 + 1e-6) + [(c1, p1, x1, t)] * (c1 < p1 - 1e-6)
                )
            ]
        if pieces == [whole]:
            out.append(row)
            continue
        if not pieces:
            info.counts["removed"] += 1
            continue
        if row.get("exact"):  # a word splice is never cut into: the cut ends at its edges
            info.counts["whole"] += 1
            info.held += size - sum(p[1] - p[0] for p in pieces)
            for p0, p1, h, t in pieces:
                if h is not None:
                    info.moves[h] = (-p0, EXACT_WHOLE)
                if t is not None:
                    info.moves[t] = (size - p1, EXACT_WHOLE)
            out.append(row)
            continue
        ps, pe = (edges or {}).get(row["id"], (row["start"], row["end"]))
        # an exact piece plays what the edit showed of the row: not the raw range the export
        # cut at a neighbour or moved out of speech (#1409), and its planned lead and tail at an
        # edge no cut set (#1464). Its cut edge stays where the cut is, also in the planned tail
        # or lead (#1461)
        lo, hi = (ps, pe) if exact else (row["start"], row["end"])
        floor, ceil = (-math.inf, math.inf) if exact else (row["start"], row["end"])
        made: list[tuple[float, float]] = []
        for p0, p1, h, t in pieces:
            head = place(row["source"], ps + p0) if h is not None else None
            tail = place(row["source"], ps + p1) if t is not None else None
            start = max(head.t, floor) if head is not None else lo
            end = min(tail.t, ceil) if tail is not None else hi
            kept = p1 - p0 > tol or (h is not None and t is not None)  # a keep is kept
            if too_short(start, end) and kept:  # a snap took the rest: stop short
                if head is not None and head.other is not None and head.other < head.t:
                    head = amounts.Cut(head.asked, head.other, kinds=head.kinds)
                    start = max(head.t, row["start"])
                if tail is not None and tail.other is not None and tail.other > tail.t:
                    tail = amounts.Cut(tail.asked, tail.other, kinds=tail.kinds)
                    end = min(tail.t, row["end"])
            # it is in the export's tail or lead: the least of the row that brings it (an exact
            # piece has no tail: that least would play what the cut took, #1461)
            if too_short(start, end) and kept and not exact:
                start = max(row["start"], min(start, row["end"] - MIN_EXPORT_S))
                end = min(row["end"], max(end, start + MIN_EXPORT_S))
            if too_short(start, end):  # the rest goes with the cut
                info.held -= p1 - p0
                if h is not None:
                    info.moves[h] = (p1 - p0, TAKE_REST)
                if t is not None:
                    info.moves[t] = (p0 - p1, TAKE_REST)
                continue
            for c, x in ((head, h), (tail, t)):
                if c is not None and x is not None:  # a snap is bounded: settled like a tail
                    info.moves[x] = (c.t - c.asked, _snap_why(c))
            made.append((start, end))
        joined: list[tuple[float, float]] = []
        for piece in made:  # pieces a snap brought together are one again
            if joined and piece[0] <= joined[-1][1] + 1e-6:
                joined[-1] = (joined[-1][0], max(joined[-1][1], piece[1]))
            else:
                joined.append(piece)
        if not joined:
            info.counts["removed"] += 1
            continue
        # an exact cut that took only the planned tail or lead (#1461) makes the row exact too:
        # left plain, the export would plan that tail or lead back
        if joined == [(row["start"], row["end"])] and not exact:
            out.append(row)
            continue
        mark = {"exact": True} if exact else {}  # a found word moves the edge, not the row's tails
        out.append({**row, "start": joined[0][0], "end": joined[0][1], **mark})
        info.counts["shortened"] += 1
        for start, end in joined[1:]:
            label = row.get("label") if isinstance(row.get("label"), str) else None
            op = {"source": row["source"], "start": start, "end": end, "label": label}
            taken = [*rows, *(r for r in out if r is not None)]
            piece = _range_row(op, taken, durations, where)[1]
            info.pieces[piece["id"]] = row["id"]
            if not exact:
                piece.pop("exact")  # an internal piece: the export plans its edges as the row's
            # the row's own edge settings (#1467); _unstick keeps a sticky edge only where it was;
            # a tightened clip's part stays one of its pieces (#1780)
            piece.update({k: row[k] for k in (*ROW_FLAGS, "piece_of") if k in row})
            out.append(piece)
            info.counts["split"] += 1
    left = [r for r in out if r is not None]
    behind = iter(hidden)
    final: list[dict[str, Any]] = []
    for r in out:
        if r is None:
            r = next(behind)
            if not any(_holds(k, r) for k in left):  # its clip went: the footage goes too
                info.counts["removed"] += 1
                continue
        final.append(r)
    return final, info


# an exact edge that runs into a clip next to it; a row exact before the op cannot leave it out
REPLAYS_EXACT = (
    "the exact clip would play footage a clip next to it already plays; move its edge out of "
    "that clip"
)
REPLAYS = f"{REPLAYS_EXACT}, or leave exact out"


def _merge(pins: _Pins, more: _Pins) -> _Pins:
    """A new :class:`_Pins`: ``pins`` with what :func:`_guard_walls` did after them (``more``);
    neither is changed, as fits tried side by side share their pins."""
    return _Pins(
        [*pins.pinned, *more.pinned],
        [*pins.dropped, *more.dropped],
        pins.refused or more.refused,
        [*pins.clash, *more.clash],
    )


def _amount(t: float) -> str:
    """Seconds an op cut or kept, for the user: in tenths, without a ``.0``."""
    shown = f"{t:.1f}"
    return shown[:-2] if shown.endswith(".0") else shown


def _range(
    rows: list[dict[str, Any]],
    op: dict[str, Any],
    where: str,
    durations: Mapping[str, float | None],
    planner: Planner | None,
    words: Sequence[tuple[str, float]],
    removed: list[str],
) -> tuple[list[dict[str, Any]], str]:
    """``(rows, line)`` after a ``cut_range`` or ``keep_range`` op: the rows cut as the op asks
    (see the module's docstring; the ids it removes join ``removed``) and the user's line on it
    (edit positions, no ids or names)."""
    cut = op["op"] == "cut_range"
    for key, aliases in (("edit_from", ("from", "start")), ("edit_to", ("to", "end"))):
        given = next((k for k in (key, *aliases) if op.get(k) is not None), key)
        op = {**op, key: op.get(given)}  # a small model's from/to or start/end
    first, last = _number(op, "edit_from", where), _number(op, "edit_to", where)
    if first is None or last is None:
        raise OpsError(f"{where}: needs edit_from and edit_to, in seconds of the edited video")
    exact = op.get("exact")
    if exact is not None and not isinstance(exact, bool):
        raise OpsError(f"{where}: exact must be true or false")
    edges = planner.plan(rows) if planner is not None else None
    spans = amounts.edit_map(rows, edges)
    total = spans[-1][1] if spans else 0.0
    if not 0 <= first < last:
        said = (
            f"{where}: edit_from must be 0 or more and before edit_to, both seconds of the edited video "
            f"(0-{total:.1f}); got {first:g}-{last:g}."
        )
        if total > 0:
            n = 60 if total >= 120 else max(1, int(total // 2))
            said += (
                f" The first {n:g} s is edit_from 0, edit_to {n:g}; the last {n:g} s is "
                f"edit_from {total - n:.1f}, edit_to {total:.1f}"
            )
        raise OpsError(said)
    if first >= total:
        raise OpsError(f"{where}: edit_from {first:g} is past the end of the edit ({total:.1f} s)")
    last = min(last, total)
    asked = last - first if cut else total - (last - first)
    tol = amounts.tolerance(asked if cut else last - first)  # of what the user asked for
    # the edge that settles the amount: the end, unless it is the video's; shift > 0 cuts more
    movable = 1 if last < total else 0 if first > 0 else None
    sign = (1.0 if movable == 1 else -1.0) * (1.0 if cut else -1.0)
    # how close the settling edge may come to the other one: a keep keeps half of its stretch
    least = MIN_EXPORT_S if cut else max(MIN_EXPORT_S, (last - first) / 2)
    place = _Places(planner, words, bool(exact)).place

    def attempt(
        shift: float,
    ) -> tuple[tuple[list[dict[str, Any]], _Cuts, float, float, float], float]:
        """The rows cut with the movable edge ``shift`` further in (never past the other edge),
        the ends used and what was cut; settled on what was cut less what the edges keep on
        purpose (snaps, exact rows): only the export's own tails move the edge further."""
        a, b = first, last
        if movable == 1:
            b = min(max(last + sign * shift, first + least), total)
        elif movable == 0:
            a = max(min(first + sign * shift, last - least), 0.0)
        parts = [(a, b)] if cut else [(0.0, a), (b, total)]
        out, info = _cut_rows(rows, edges, spans, parts, place, tol, durations, where, exact)
        if exact:  # rows made exact leave the export's separation: their neighbours are pinned
            gone = _removed_spans(rows, out, edges, info.pieces, spans, parts)
            out, info.pins = _pin_neighbours(rows, out, planner, edges, info.pieces, gone)
            if info.pins.refused:
                raise OpsError(f"{where}: {REPLAYS}")
            # a clip that runs on over new footage keeps its planned edges (#1705)
            settled = _settle_pins(rows, out, planner, edges, info.pieces, gone)
            if settled is not None:
                out, info.pins = settled[0], _merge(info.pins, settled[1])
        # the rows it cut or removed next to an exact row it left whole (#1421)
        out, more = _guard_walls(rows, out, planner, edges, info.pieces)
        info.pins = _merge(info.pins, more)
        plan = planner.plan(out) if planner is not None else None
        # a plain clip ran on that could not be pinned (#1464)
        if exact and _plays_new(rows, edges, out, plan):
            raise OpsError(
                f"{where}: {'cutting' if cut else 'keeping'} {last - first:.1f} s {NEW_FOOTAGE}"
                + (
                    _cut_fix(rows, op, spans, first, where, durations, planner, words)
                    if cut
                    else KEEP_FIX
                )
            )
        after = amounts.edit_map(out, plan)
        got = total - (after[-1][1] if after else 0.0)
        return (out, info, a, b, got), got + info.held

    def valid(tried: tuple[Any, ...]) -> bool:  # a cut never makes the edit longer
        return not cut or tried[4] > 0

    if exact or movable is None:
        settled = attempt(0.0)
        settled = settled if valid(settled[0]) else None
    else:
        settled = amounts.settle(attempt, asked, tol, valid=valid)
    if settled is None:
        raise _longer(where, asked, bool(exact))
    (out, info, a, b, got), *_ = settled
    kept_ids = {r["id"] for r in out}
    removed += [r["id"] for r in rows if r["id"] not in kept_ids]
    parts_said = info.pins.said()
    said, shown, whys = [], [], []
    for side, wanted, at in (("start", first, a), ("end", last, b)):
        moved, why = info.moves.get(at, (0.0, ""))
        shown.append(wanted + moved)  # snaps and clip edges only: the settle shift is below
        if abs(moved) >= 0.05:
            said.append(f"{side} moved {moved:+.1f} s {why}")
            whys += [why] * (why not in whys and why.startswith("to keep"))
    if shown[1] - shown[0] < 0.05:  # both edges snapped to one point: the asked range stays
        ends = (info.moves.get(a, (0.0, "")), info.moves.get(b, (0.0, "")))
        whys = whys or [w for _m, w in ends if w][:1]
        shown, said = (
            [first, last],
            [" ".join(["both edges moved", *whys[:1]]) + ", onto one point"],
        )
    n = info.counts
    parts = [f"removed {n['removed']} clip{'s' * (n['removed'] != 1)}"] if n["removed"] else []
    parts += [f"{w} {n[w]}" for w in ("shortened", "split") if n[w]]
    if n["whole"]:
        parts.append(f"left {n['whole']} exact clip{'s' * (n['whole'] != 1)} whole")
    done = got if cut else total - got
    amount = f"{_amount(done)} s {'cut' if cut else 'kept'}"
    if abs(done - (last - first)) > tol:
        amount += f" of the {_amount(last - first)} s asked"
    fine = shown[1] - shown[0] < 10
    # the amount against the range stated, as the line shows both (so the range and the clause
    # add up to the amount shown): what the settling edge and the export's own tails and clip
    # ends added (positive: more cut, or more kept)
    gap = float(_amount(done)) - (_shown(shown[1], fine) - _shown(shown[0], fine))
    if abs(gap) >= GAP_SHOWN_S:
        settled = (b - last if movable == 1 else first - a) * (1.0 if cut else -1.0)
        settled = settled if cut else -settled
        export = done - (shown[1] - shown[0]) - settled
        why = (
            "as the settling edge moved"
            if abs(settled) >= abs(export)
            else "as the export keeps tails"
            if (export > 0) != cut
            else "as the export moves clip ends"
        )
        amount += f" ({_amount(abs(gap))} s {'more' if gap > 0 else 'less'}, {why})"
    line = (
        f"{'Cut' if cut else 'Kept'} {_clock(shown[0], fine)}\u2013{_clock(shown[1], fine)} "
        "of the edit"
        + (f" ({'; '.join(said)})" if said else "")
        + f": {', '.join(parts) or 'no clip changed'}; {amount}"
        + "".join(f"; {x}" for x in parts_said)
        + "."
    )
    return out, line


GAP_SHOWN_S = 0.5  # an amount this far from the range stated says why
# an exact range op after which a plain clip's tail or lead, no longer held back by the clip
# the op made exact, runs on over footage the edit did not play (#1464)
NEW_FOOTAGE = (
    "there makes a clip next to it play footage the edit did not have (its tail or lead runs "
    "on to a clip the op left exact)"
)
# what to do instead. The clip left exact is a piece of the clip the op cuts that keeps a planned
# edge the op did not set (a padded lead, or a start moved for speech), or a clip next to the
# cut that the op pinned. A remove op always goes through; a cut that starts where the clip it
# starts in begins only when that piece freed the neighbour, so it is named only when it was
# tried. Leaving exact out is not offered: a plain cut of a planned lead is refused, advising
# exact (#1469 F3)
CUT_FIX = "; remove the clip it cuts with a remove op"
CUT_FIX_START = (
    "; start the cut at edit_from {at:g}, where the clip it cuts begins, or remove that clip "
    "with a remove op"
)
KEEP_FIX = "; keep none of the clip it cuts (end or start the keep where that clip begins or ends)"


def _cut_fix(
    rows: list[dict[str, Any]],
    op: dict[str, Any],
    spans: list[tuple[float, float]],
    first: float,
    where: str,
    durations: Mapping[str, float | None],
    planner: Planner | None,
    words: Sequence[tuple[str, float]],
) -> str:
    """The advice of an exact cut refused as :data:`NEW_FOOTAGE`: the cut started where the clip
    it starts in begins when that goes through, else a remove op."""
    e0 = next((a for a, b in spans if a + EDGE_S < first < b), None)
    if e0 is None:
        return CUT_FIX
    at = round(e0, 2)
    try:
        _range(rows, {**op, "edit_from": at}, where, durations, planner, words, [])
    except OpsError:
        return CUT_FIX
    return CUT_FIX_START.format(at=at)


def _longer(where: str, asked: float, exact: bool = False) -> OpsError:
    """The error of a cut of ``asked`` seconds that would make the exported video longer; it
    suggests ``"exact": true`` only to an op whose cuts are not exact (a tighten's always
    are: #1430)."""
    return OpsError(
        f"{where}: cutting {asked:.1f} s there makes the exported video longer (the export "
        "keeps a tail on each piece); "
        + (
            "cut a longer stretch or remove the clip"
            if exact
            else 'cut a longer stretch, remove the clip, or give "exact": true to cut at '
            "exactly these times"
        )
    )


def _shown(t: float, fine: bool = False) -> float:
    """``t`` edit seconds as :func:`_clock` shows them."""
    return round(t * 10) / 10 if fine else float(round(t))


def _clock(t: float, fine: bool = False) -> str:
    """``m:ss`` of ``t`` seconds of the edited video, ``m:ss.s`` when ``fine``."""
    if fine:
        tenths = round(t * 10)
        return f"{tenths // 600}:{tenths % 600 // 10:02d}.{tenths % 10}"
    s = round(t)
    return f"{s // 60}:{s % 60:02d}"
