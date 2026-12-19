"""Clip-edge protection: what an op does to the clips next to an exact row.

An exact row is not separated from its neighbours as the export separates plain ones, so an op
that makes or moves one pins the plain clips that would play footage twice
(:func:`_pin_neighbours`), and :func:`_guard_walls` stops an op that would play more of an exact
row a plain clip runs into. :func:`_settle_pins` then pins each plain clip that runs on over
footage the edit did not have (:func:`_pin_new`). Moved out of ``ops`` unchanged; every name here
that callers use is importable from :mod:`cutpoint.assistant.ops` too.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from cutpoint.boundaries import EPS
from cutpoint.clips import inside_exact, too_short

if TYPE_CHECKING:
    from cutpoint.assistant.ops import Planner

NEW_FOOTAGE_S = 0.01  # footage a plain clip may newly play: the planner's rounding


def _plays_new(
    before: list[dict[str, Any]],
    planned: Mapping[str, tuple[float, float]] | None,
    after: list[dict[str, Any]],
    plan: Mapping[str, tuple[float, float]] | None,
) -> bool:
    """Whether a plain row of ``after`` (planned at ``plan``) plays footage no row of
    ``before`` (planned at ``planned``) played."""
    if planned is None or plan is None:
        return False
    for r in after:
        if r.get("exact") or r["id"] not in plan:
            continue
        s, e = plan[r["id"]]
        if e - s <= EPS:  # hidden: plays nothing
            continue
        was = sorted(
            planned[x["id"]]
            for x in before
            if x["source"] == r["source"]
            and x["id"] in planned
            and planned[x["id"]][1] - planned[x["id"]][0] > EPS
        )
        new, at = 0.0, s
        for a, b in was:
            if a > at:
                new += max(0.0, min(a, e) - at)
            at = max(at, b)
            if at >= e:
                break
        new += max(0.0, e - at)
        if new > NEW_FOOTAGE_S:
            return True
    return False


@dataclass
class _Pins:
    """What :func:`_pin_neighbours` did: the ids it ``pinned`` at their planned edges, the
    hidden rows it ``dropped``, and whether an edge the op set reaches into a pinned clip
    (``refused``: the op must not go through)."""

    pinned: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    refused: bool = False
    clash: list[str] = field(default_factory=list)  # the made rows that would replay footage

    def said(self) -> list[str]:
        """The parts of the op's line for the user on it (none when nothing was pinned)."""
        n, h = len(self.pinned), len(self.dropped)
        out = []
        if n:
            out.append(
                "1 clip next to it keeps its edges"
                if n == 1
                else f"{n} clips next to them keep their edges"
            )
        if h:
            out.append(f"removed {h} hidden clip{'s' * (h != 1)}")
        return out


def _removed_spans(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    planned: Mapping[str, tuple[float, float]] | None,
    parents: Mapping[str, str],
    spans: list[tuple[float, float]],
    parts: list[tuple[float, float]],
) -> list[tuple[str, float, float]]:
    """The source ranges ``(source, start, end)`` an exact range op took out of the edit: of
    each plain row of ``before`` it removed or made exact (its pieces in ``after``: ``parents``)
    and each exact row it removed whole (#1433),
    the footage it played before (at ``planned``) that its rows in ``after`` no longer cover,
    only where that footage meets the source range of the edit-time ``parts`` the op asked
    (``before`` at ``spans`` in edit time), or of a row removed whole."""
    asked: list[tuple[str, float, float]] = []  # the asked parts, in source seconds
    for r, (e0, e1) in zip(before, spans, strict=True):
        ps = (planned or {}).get(r["id"], (r["start"], r["end"]))[0]
        for x0, x1 in parts:
            a, b = max(x0, e0), min(x1, e1)
            if b - a > 1e-6:
                asked.append((r["source"], ps + a - e0, ps + b - e0))
    left: dict[str, list[tuple[float, float]]] = {}
    for r in after:
        left.setdefault(parents.get(r["id"], r["id"]), []).append((r["start"], r["end"]))
    kept = {r["id"]: r for r in after}
    out = []
    for r in before:
        rid = r["id"]
        ps, pe = (planned or {}).get(rid, (r["start"], r["end"]))
        # an exact row the op left pieces of kept its footage; one removed whole did not
        if (
            (r.get("exact") and rid in left)
            or pe - ps <= EPS
            or (rid in kept and not kept[rid].get("exact"))
        ):
            continue
        gone = []
        at = ps
        for a, b in sorted(left.get(rid, [])):
            if a > at:
                gone.append((at, min(a, pe)))
            at = max(at, b)
        if at < pe:
            gone.append((at, pe))
        out += [
            (r["source"], a, b)
            for a, b in gone
            if rid not in left
            or any(s == r["source"] and _touch((a, b), (c, d)) for s, c, d in asked)
        ]
    return [(src, a, b) for src, a, b in out if b - a > 1e-3]


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return _depth(a, b) > 1e-3


def _depth(a: tuple[float, float], b: tuple[float, float]) -> float:
    """How far two ranges overlap (below 0: the gap between them)."""
    return min(a[1], b[1]) - max(a[0], b[0])


def _deeper(now: tuple[tuple[float, float], ...], was: tuple[tuple[float, float], ...]) -> bool:
    """Whether the pair of ranges ``now`` overlaps more than the pair ``was`` did: only the
    overlap the layout had before an op is not the op's (#1413)."""
    return _depth(*now) > max(_depth(*was), 0.0) + 1e-3


def _touch(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Whether two ranges overlap or meet (the export cut one at the other's edge)."""
    return min(a[1], b[1]) - max(a[0], b[0]) > -2e-3


# How close a row must come to a trimmed exact row before the trim plans the sequence: farther
# than the export moves an edge of the built-in styles (smart and event tails, speech-aware
# moves); a row farther away can neither have been cut at it nor grow into it
NEAR_S = 60.0


def _pin_neighbours(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    planner: Planner | None,
    planned: Mapping[str, tuple[float, float]] | None = None,
    parents: Mapping[str, str] | None = None,
    cut: Sequence[tuple[str, float, float]] = (),
) -> tuple[list[dict[str, Any]], _Pins]:
    """``after`` (an op's rows; ``before`` the rows it was given, planned at ``planned``) with
    no footage played twice once the op made or moved exact rows (#1409). An exact row takes no
    part in the export's separation of clips (``boundaries.separate``), so a clip that was cut
    at it, or at the row it came from (``parents``: a split piece's row), would get its footage
    back: every visible clip of its source whose planned edges change and whose raw range
    overlapped that row, or whose planned range now overlaps a made or pinned row deeper than
    before, is pinned at its planned edges before the op (exact there), until none is left
    (pinning one frees its other neighbours: one whose raw range overlapped a pinned row and
    whose planned edges change is pinned too, #1694). A clip only its tail or lead met stays plain: the
    export stops those at an exact row (``clips._held_at_exact``, #1430), unless its planned
    range met ``cut`` (the source ranges a range op took out, :func:`_removed_spans`: only what
    the cut asked took, or a row it removed whole): grown to the row's new edge it would play
    the cut footage again. So is any clip whose planned range now overlaps ``cut`` deeper than
    before, made row or not: a tail or lead that filled the gap a removed row left (#1433). A row the export hid before that
    would play now goes. An edge of a made row the op did not set (still its row's raw edge)
    that runs into a pinned or another made row stops at its row's planned edge; then any
    overlap left sets ``refused``. A plain clip that played before and lies wholly inside a
    made or pinned exact row (the export would hide it: ``clips.inside_exact``, #1427) is pinned
    at its planned edges too, so it keeps playing (#1466), unless a made row grew over it
    (its range is not within the planned range of the row it came from). So is a plain clip
    that played before which the export now hides otherwise (inside a plain neighbour whose
    lead or tail an exact row holds back) while no other row plays its footage (#1694). The rows are planned when ``cut``
    has a range, else only when another row of a made row's source meets it or its row (raw
    or planned, with ``planned``; else within :data:`NEAR_S`)."""
    pins = _Pins()
    if planner is None:
        return after, pins
    was = {r["id"]: r for r in before}
    made: dict[str, dict[str, Any]] = {}  # made exact or moved by the op -> the row it came from
    for r in after:
        origin = was.get(r["id"]) or was.get((parents or {}).get(r["id"], ""))
        if (
            r.get("exact")
            and origin is not None
            and (
                not origin.get("exact")
                or (origin["start"], origin["end"]) != (r["start"], r["end"])
            )
        ):
            made[r["id"]] = origin
    # the sources of the made rows and of the footage a range op took out: a removed row's
    # neighbour can grow back over it with no row made exact (#1433)
    sources = {r["source"] for r in after if r["id"] in made} | {s for s, _a, _b in cut}

    def raw(r: dict[str, Any]) -> tuple[float, float]:
        return (r["start"], r["end"])

    def met(plan: Mapping[str, tuple[float, float]] | None, gap: float) -> bool:
        """Whether another row of a made row's source comes within ``gap`` of it or its row,
        by raw ranges (and planned ones, with ``plan``)."""
        for r in after:
            origin = made.get(r["id"])
            if origin is None:
                continue
            mine = [
                raw(r),
                raw(origin),
                *([plan[origin["id"]]] if plan and origin["id"] in plan else []),
            ]
            for x in (*after, *before):
                if x["source"] != r["source"] or x["id"] in (r["id"], origin["id"]):
                    continue
                theirs = [raw(x), *([plan[x["id"]]] if plan and x["id"] in plan else [])]
                if any(min(a[1], b[1]) - max(a[0], b[0]) > -gap for a in mine for b in theirs):
                    return True
        return False

    if not cut and (not made or not met(planned, 2e-3 if planned is not None else NEAR_S)):
        return after, pins  # nothing near them: no plan
    plan0 = planned if planned is not None else planner.plan(before)
    if not cut and planned is None and not met(plan0, 2e-3):
        return after, pins
    # rows whose raw range overlapped a made row's row before: the export separated them, and
    # cut at it they would get footage back. A row only its tail or lead met is held at the
    # made row by the planner (clips._held_at_exact, #1426), as after a plain trim (#1430)
    held = {
        x["id"]
        for x in before
        for o in made.values()
        if x["id"] != o["id"] and x["source"] == o["source"] and _overlap(raw(o), raw(x))
    }
    # a row whose tail or lead met it and that met footage the range op took out stays where it
    # was: grown to the made row's new edge, the cut would play again (#1430)
    held |= {
        x["id"]
        for x in before
        for o in made.values()
        if x["id"] != o["id"]
        and x["source"] == o["source"]
        and any(
            _touch(a, b)
            for a in (raw(o), plan0.get(o["id"], raw(o)))
            for b in (raw(x), plan0.get(x["id"], raw(x)))
        )
        and any(s == x["source"] and _touch(plan0.get(x["id"], raw(x)), (a, b)) for s, a, b in cut)
    }

    def before_at(x: dict[str, Any]) -> tuple[float, float]:
        """Where the row ``x`` (or the row it came from) played before the op."""
        o = made.get(x["id"], x)
        return plan0.get(o["id"], raw(o))

    def unplayed(r: dict[str, Any], span: tuple[float, float], plan: dict) -> bool:
        """Whether no other row of ``r``'s source plays some of ``span`` at ``plan``."""
        at, left = span[0], 0.0
        for a, b in sorted(
            plan[x["id"]] for x in rows if x is not r and x["source"] == r["source"]
        ):
            left += max(0.0, min(a, span[1]) - at)
            at = max(at, b)
        return left + max(0.0, span[1] - at) > NEW_FOOTAGE_S

    rows = [dict(r) for r in after]
    for _ in range(len(rows) + 1):  # each round pins or drops a row, or stops
        plan = planner.plan(rows)
        guards = [r for r in rows if r["id"] in made or r["id"] in pins.pinned]
        inner = inside_exact(rows)
        # a plain clip the export now hides inside a made or pinned exact row keeps playing: it
        # is pinned at its planned edges (#1466)
        # unless a made row grew over it on purpose: the clip then plays inside that row
        covered = set()
        for i, j in inner.items():
            cover, clip = rows[j], rows[i]
            if cover["id"] in pins.pinned:
                covered.add(clip["id"])
            elif cover["id"] in made:
                own = plan0.get(made[cover["id"]]["id"], raw(made[cover["id"]]))
                if own[0] - 1e-6 <= clip["start"] and clip["end"] <= own[1] + 1e-6:
                    covered.add(clip["id"])
        changed = False
        out = []
        for k, r in enumerate(rows):
            sid, src = r["id"], r["source"]
            if r.get("exact") or src not in sources or sid not in plan0:
                out.append(r)
                continue
            now, old = plan[sid], plan0[sid]
            # a clip the export now hides that played footage no other row plays now (dropped
            # inside a plain neighbour whose lead an exact row holds back, #1694) is pinned too;
            # one hidden inside an exact row is ``covered``'s (a made row may grow over it)
            lost = now[1] - now[0] <= EPS and k not in inner and unplayed(r, old, plan)
            if (sid in covered or lost) and old[1] - old[0] > EPS:
                out.append({**r, "start": old[0], "end": old[1], "exact": True})
                pins.pinned.append(sid)
                changed = True
                continue
            if now[1] - now[0] <= EPS:  # hidden: plays nothing
                out.append(r)
                continue
            if old[1] - old[0] <= EPS:  # hidden before, it would play now
                pins.dropped.append(sid)
                changed = True
                continue
            moved = abs(now[0] - old[0]) > 1e-3 or abs(now[1] - old[1]) > 1e-3
            # also a row the export separated from a row pinned since: pinned, that row no
            # longer holds it where it played (a speech-aware move can take footage, #1694)
            separated = moved and (
                sid in held
                or any(
                    g["id"] in pins.pinned
                    and g["source"] == src
                    and _overlap(raw(was[g["id"]]), raw(r))
                    for g in guards
                )
            )
            # a tail or lead that grows over footage the cut took plays it again (#1433)
            regrown = any(s == src and _deeper((now, (a, b)), (old, (a, b))) for s, a, b in cut)
            if (
                separated
                or regrown
                or any(  # the overlap the layout had before is not the op's, more is
                    g["source"] == src and _deeper((raw(g), now), (before_at(g), old))
                    for g in guards
                )
            ):
                out.append({**r, "start": old[0], "end": old[1], "exact": True})
                pins.pinned.append(sid)
                changed = True
                continue
            out.append(r)
        rows = out
        if not changed:
            break
    # the made and pinned rows and the exact rows the op left as they are
    walls = [r for r in rows if r.get("exact") and r["source"] in sources]

    def meets(r: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """The walls ``r`` plays more footage of than its row did before the op (the layout's
        own overlap is not the op's, but more of it is: #1413)."""
        for w in walls:
            same = w is not r and w["source"] == r["source"]
            now = ((w["start"], w["end"]), (r["start"], r["end"]))
            if same and _deeper(now, (before_at(w), before_at(r))):
                yield w

    clamped = set()  # rows the clamp below made shorter (a range wrong as asked: _check's)
    for r in walls:
        origin = made.get(r["id"])
        if origin is None or not any(meets(r)):
            continue
        own = plan0.get(origin["id"], (origin["start"], origin["end"]))
        span = (r["start"], r["end"])
        if abs(r["end"] - origin["end"]) <= 1e-6:  # an edge the op did not set stops where
            r["end"] = min(r["end"], own[1])  # it was planned
        if abs(r["start"] - origin["start"]) <= 1e-6:
            r["start"] = max(r["start"], own[0])
        if (r["start"], r["end"]) != span:
            clamped.add(r["id"])
    pins.clash = [
        r["id"]
        for r in walls
        if r["id"] in made
        and (any(meets(r)) or (r["id"] in clamped and too_short(r["start"], r["end"])))
    ]
    pins.refused = bool(pins.clash)
    return rows, pins


def _guard_walls(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    planner: Planner | None,
    planned: Mapping[str, tuple[float, float]] | None = None,
    parents: Mapping[str, str] | None = None,
    edited: frozenset[str] = frozenset(),
) -> tuple[list[dict[str, Any]], _Pins]:
    """``after`` (an op's rows; ``before`` the rows it was given, planned at ``planned``) with
    no plain row playing more of an exact row's footage than it did before the op (#1421). The
    export does not separate a plain row from an exact one, so an op on plain rows next to an
    exact row the op left as it is (a wall) can make one play into it: a row the export hid
    before goes, a row the op changed (or its piece, ``parents``) is pinned within its planned
    edges before the op, any other row at them (exact there), until none is left; a row in
    ``edited`` (its edges set by the op, or a plain row it added: #1425) sets ``refused``. The
    overlap the layout had before is not the op's, more is (#1413). Rows are planned only when
    a wall of a changed row's source comes within :data:`NEAR_S` of it."""
    pins = _Pins()
    if planner is None:
        return after, pins
    was = {r["id"]: r for r in before}
    parents = parents or {}

    def raw(r: dict[str, Any]) -> tuple[float, float]:
        return (r["start"], r["end"])

    def origin(r: dict[str, Any]) -> dict[str, Any] | None:
        return was.get(r["id"]) or was.get(parents.get(r["id"], ""))

    def untouched(r: dict[str, Any]) -> bool:
        o = was.get(r["id"])
        return o is not None and bool(o.get("exact")) and raw(o) == raw(r)

    walls = [r for r in after if r.get("exact") and untouched(r)]
    if not walls:
        return after, pins
    now_ids = {r["id"] for r in after}
    changed = [(r["source"], raw(r)) for r in before if r["id"] not in now_ids]
    for r in after:
        o = origin(r)
        if o is None or raw(o) != raw(r) or bool(o.get("exact")) != bool(r.get("exact")):
            changed += [(r["source"], raw(r)), *([(o["source"], raw(o))] if o else [])]
    if not any(
        w["source"] == src and _depth(raw(w), span) > -NEAR_S
        for src, span in changed
        for w in walls
    ):
        return after, pins  # nothing changed near a wall: no plan
    plan0 = planned if planned is not None else planner.plan(before)
    rows = [dict(r) for r in after]
    for _ in range(len(rows) + 1):  # each round pins or drops a row, or stops
        plan = planner.plan(rows)
        moved = False
        out = []
        for r in rows:
            o = origin(r)
            now = plan.get(r["id"], raw(r))
            added = o is None and r["id"] in edited  # a plain row the op added (#1425)
            if r.get("exact") or (o is None and not added) or now[1] - now[0] <= EPS:
                out.append(r)  # an exact row, a range row the op made, or one the export hides
                continue
            # a row the op added played nothing before: any overlap is the op's
            old = plan0.get(o["id"], raw(o)) if o is not None else (now[0], now[0])
            if not any(
                w["source"] == r["source"] and _deeper((raw(w), now), (raw(w), old)) for w in walls
            ):
                out.append(r)
                continue
            if o is None or r["id"] in edited:  # the op added or moved it into the wall
                pins.clash.append(r["id"])
                pins.refused = True
                return after, pins
            moved = True
            same = o["id"] == r["id"] and raw(o) == raw(r)  # a neighbour: its edges before
            span = old if same else (max(now[0], old[0]), min(now[1], old[1]))
            if old[1] - old[0] <= EPS or too_short(*span):  # hidden before, it would play now
                pins.dropped.append(r["id"])
                continue
            pinned = {**r, "start": span[0], "end": span[1], "exact": True}
            out.append(pinned)
            walls.append(pinned)
            pins.pinned.append(r["id"])
        rows = out
        if not moved:
            break
    return rows, pins


def _pin_new(
    before: list[dict[str, Any]],
    planned: Mapping[str, tuple[float, float]] | None,
    after: list[dict[str, Any]],
    planner: Planner | None,
    pins: _Pins,
) -> tuple[list[dict[str, Any]], _Pins]:
    """``after`` with each plain row that plays footage no row of ``before`` played (at
    ``planned``; :func:`_plays_new`: its tail or lead runs on to a row an exact op made
    exact) pinned at its planned edges before the op, until none is left (#1702). ``pins``
    gets the rows pinned, or ``refused`` when such a row played nothing before."""
    if planner is None or planned is None:
        return after, pins
    rows = list(after)
    for _ in range(len(rows) + 1):  # each round pins a row, or stops
        plan = planner.plan(rows)
        new = [k for k, r in enumerate(rows) if _plays_new(before, planned, [r], plan)]
        if not new:
            return rows, pins
        for k in new:
            r = rows[k]
            s, e = planned.get(r["id"], (0.0, 0.0))
            if e - s <= EPS:  # it played nothing before: no edges to keep
                pins.refused = True
                return after, pins
            rows[k] = {**r, "start": s, "end": e, "exact": True}
            pins.pinned.append(r["id"])
    pins.refused = True
    return after, pins


def _settle_pins(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    planner: Planner | None,
    planned: Mapping[str, tuple[float, float]] | None,
    parents: Mapping[str, str] | None = None,
    cut: Sequence[tuple[str, float, float]] = (),
) -> tuple[list[dict[str, Any]], _Pins] | None:
    """``after`` (an exact op's rows once :func:`_pin_neighbours` ran; ``before`` the rows it
    was given, planned at ``planned``) with each plain row that runs on over footage the edit
    did not have pinned (:func:`_pin_new`), then each neighbour such a pin frees
    (:func:`_pin_neighbours` with ``parents`` and ``cut``: pinned exact, the row no longer
    holds a clip the export separated from it, #1694), until none is left (#1705). ``(rows,
    pins)`` with the rows pinned and dropped, or None when a row cannot be pinned so."""
    rows, pins = after, _Pins()
    for _ in range(len(after) + 1):  # each round pins a row, or stops
        new, more = _pin_new(before, planned, rows, planner, _Pins())
        if more.refused:
            return None
        if not more.pinned:
            return rows, pins
        rows, freed = _pin_neighbours(before, new, planner, planned, parents, cut)
        if freed.refused:
            return None
        pins.pinned += more.pinned + freed.pinned
        pins.dropped += freed.dropped
    return None
