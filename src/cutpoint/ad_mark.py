"""The ads rule's mark on a candidate (:mod:`cutpoint.events.ad_time`): its ``ad_status``.

Stdlib only, so the default fit, the planning, the vision step and the AI Chat's offers import it
without a cycle through :mod:`cutpoint.events`.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

TRIMMED = "trimmed"  # the ``ad_status`` of a moment cut down to the part outside the ads
DROPPED = "dropped"  # the ``ad_status`` of a moment left out of the automatic picks


def is_ad_dropped(c: Mapping[str, Any]) -> bool:
    """Whether the candidate ``c`` lies in an ad and no automatic pick takes it."""
    return c.get("ad_status") == DROPPED


# a stored row edge within this of the span the trim started from is that edge untouched: rows
# keep 3 decimals (cutpoint.segments.check_segments), so half of their last place
SAME_EDGE_S = 0.0005


class AdRows(dict[str, Mapping[str, Any]]):
    """:func:`ad_rows_by_id`'s map, with what a row of no moment's id is matched by: the ids
    every candidate answers to (``taken``) and the trimmed candidates by their source's real
    path (``trimmed``)."""

    def __init__(self) -> None:
        super().__init__()
        self.taken: set[str] = set()
        self.trimmed: list[tuple[str, Mapping[str, Any]]] = []
        self._real: dict[str, str] = {}  # source string -> real path: the disk is asked once

    def real(self, source: str) -> str:
        """The real path of ``source``, resolved at most once per distinct string (on Windows
        it goes to the disk, and a plan asks it for every row of no moment's id)."""
        if (found := self._real.get(source)) is None:
            found = self._real[source] = os.path.realpath(source)
        return found


def ad_rows_by_id(
    cands: Iterable[Mapping[str, Any]], page_id: Callable[[str, float, float], str]
) -> AdRows:
    """The candidates of ``cands`` (all of the analysis') a sequence row can follow into or out
    of an ad (trimmed or dropped) by the page id of their span (``page_id``:
    :func:`cutpoint.segments.moment_id`); a trimmed one also by that of its span before the
    trim (a row saved before it), unless another candidate has that span now: the row is that
    one's. ``page_id`` runs once per candidate, and once more per trimmed one."""
    out = AdRows()
    cands = list(cands)
    if not any(c.get("ad_status") in (TRIMMED, DROPPED) for c in cands):
        return out  # no ad marks: no page id worked out (projects without ads cost nothing)
    taken = out.taken  # every candidate's current id, marked or not
    old: list[tuple[str, Mapping[str, Any]]] = []
    for c in cands:
        try:
            now = page_id(str(c["source"]), float(c["start"]), float(c["end"]))
            taken.add(now)
            status = c.get("ad_status")
            if status not in (TRIMMED, DROPPED):
                continue
            out[now] = c
            was = c.get("ad_trimmed_from")
            if status == TRIMMED and isinstance(was, Mapping):
                old.append((page_id(str(c["source"]), float(was["start"]), float(was["end"])), c))
            if status == TRIMMED:
                out.trimmed.append((out.real(str(c["source"])), c))
        except (KeyError, TypeError, ValueError):  # edited by hand: no row follows it
            continue
    for rid, c in old:
        if rid not in taken:
            out[rid] = c
    taken |= {rid for rid, _ in old}
    return out


def _cut_from(row: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]]) -> Any:
    """The trimmed moment a plain row of no moment's id was cut from (a ``cut_range`` /
    ``keep_range`` piece, #1862): the one trimmed candidate of its source it overlaps; None
    for an exact row (an ``add_range``'s: its own edges), none or several."""
    if not isinstance(by_id, AdRows) or not by_id.trimmed or row.get("exact") is True:
        return None
    if str(row.get("id")) in by_id.taken:
        return None  # a moment's own row: no other moment's bounds
    try:
        real, a, b = by_id.real(str(row["source"])), float(row["start"]), float(row["end"])
        hits = [
            c
            for src, c in by_id.trimmed
            if src == real and min(b, float(c["end"])) > max(a, float(c["start"]))
        ]
    except (KeyError, TypeError, ValueError):  # edited by hand: as saved
        return None
    return hits[0] if len(hits) == 1 else None


def ad_bounds(row: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """What a sequence ``row`` is planned with (#1862), laid over it at read time and never
    stored: for a row of a trimmed candidate (``by_id``: :func:`ad_rows_by_id`; a plain piece a
    range op cut of it with a new id is its row too, :func:`_cut_from`) its
    ``min_start`` / ``max_end`` (each never looser than the row's own), so no automatic
    lengthening goes back into the ad. An edge of a row saved before the trim that is still
    the old edge and untouched (not sticky, not ``exact``) follows the
    trim (new ``start`` / ``end``, ``ad_cut: True``), and so does any other such edge that lies
    in the ad: only the user sets a sticky or exact edge, so a plain one there is Cutpoint's
    (an ``add``'s edge moved out of a dialogue stretch, a ``fit_to`` lengthening), unless that
    would leave the row nothing. An edge the user moved or marked stays, and a bound it already
    lies past is left out. Any other row: ``{}``."""
    c = by_id.get(str(row.get("id")))
    if c is None:  # a piece a range op cut with a new id: its moment's bounds
        c = _cut_from(row, by_id)
    if c is None or c.get("ad_status") != TRIMMED:
        return {}
    was = c.get("ad_trimmed_from")
    was = was if isinstance(was, Mapping) else {}
    # the user's edges: an exact row's, a sticky one, or one moved off the old edge (below); the
    # smart edges toggle moves no edge, so a row with it off still follows the trim
    own = row.get("exact") is True
    out: dict[str, Any] = {}
    for edge, far, key, sticky, side in (
        ("start", "end", "min_start", "sticky_start", 1.0),
        ("end", "start", "max_end", "sticky_end", -1.0),
    ):
        bound = c.get(key)
        if not isinstance(bound, int | float):  # no ad on that side
            continue
        at = float(row[edge])
        other = float(out.get(far, row[far]))  # the row's other edge, as planned so far
        old = was.get(edge)
        untouched = not own and row.get(sticky) is not True
        if untouched and isinstance(old, int | float) and abs(at - old) <= SAME_EDGE_S:
            at = out[edge] = float(c[edge])  # the trimmed edge, as stored on the candidate
        elif untouched and (bound - at) * side > 0 and (other - bound) * side > 0:
            at = out[edge] = float(bound)  # a plain edge in the ad: the trim wins (#1862)
        if (bound - at) * side <= 0:  # at or inside the bound: hold there
            mine = row.get(key)
            tighter = isinstance(mine, int | float) and (mine - bound) * side > 0
            out[key] = mine if tighter else bound
    if "start" in out or "end" in out:
        out["ad_cut"] = True
    return out


def _clock(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def ad_row_warnings(
    saved: Sequence[Mapping[str, Any]],
    planned: Sequence[Mapping[str, Any]],
    by_id: Mapping[str, Mapping[str, Any]],
) -> list[tuple[str, str]]:
    """The ``(code, message)`` WARNINGs of an export of the sequence rows ``saved`` as
    ``planned`` (each with :func:`ad_bounds` laid over it): ``ad_cut_in_sequence`` for the rows
    shortened to leave an ad out, ``ad_in_pick`` for those of moments dropped as ads (exported
    as saved, an explicit pick as ``--ids``). One of each at most."""
    cut, dropped = [], []
    for i, (s, p) in enumerate(zip(saved, planned, strict=True), 1):
        old, new = (float(s["start"]), float(s["end"])), (float(p["start"]), float(p["end"]))
        if old != new:
            cut.append(f"row {i} {_clock(old[0])}-{_clock(old[1])} to {_clock(new[0])}-"
                       f"{_clock(new[1])}")  # fmt: skip
        c = by_id.get(str(s.get("id")))
        if c is not None and is_ad_dropped(c):
            dropped.append(f"row {i}")
    out = []
    if cut:
        out.append((
            "ad_cut_in_sequence",
            f"The sequence has {len(cut)} row(s) shortened to leave an ad or sponsor read out "
            f"(the saved sequence is unchanged): {', '.join(cut)}",
        ))  # fmt: skip
    if dropped:
        out.append((
            "ad_in_pick",
            f"The sequence has {len(dropped)} moment(s) in an ad or sponsor read, exported as "
            f"stored: {', '.join(dropped)}",
        ))  # fmt: skip
    return out
