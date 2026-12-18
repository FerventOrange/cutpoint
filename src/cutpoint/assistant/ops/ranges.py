"""Range ops' rows: the cut a range op makes in the rows (:func:`_cut_rows`, :class:`_Cuts`),
where its edges go (:class:`_Places`), and the row a range op makes (:func:`_range_row`).

Moved out of ``ops`` unchanged; every name here that callers use is importable from
:mod:`cutpoint.assistant.ops` too. :func:`_range` and :func:`_cut_fix` stay in ``ops``: they
call :func:`_settle_pins`, which calls :func:`_pin_new`, and tests patch that one on ``ops``.
:class:`OpsError`, :data:`KEPT_WHOLE` and the small helpers below it (:func:`_number`,
:func:`_whole`, :func:`_first_or_last`, :func:`_at_error`, :func:`_widened`, :func:`_snap_why`,
:func:`_holds`) are shared with the rest of ``ops``, which imports them from here.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from cutpoint.assistant import amounts
from cutpoint.assistant.ops.walls import _Pins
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
