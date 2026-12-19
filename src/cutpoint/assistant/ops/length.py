"""Length ops: ``shorten`` (:func:`_shorten`, its walk :func:`_shortened`) and ``fit_to``
(:func:`_fit_to`: which clips it keeps, how it cuts them or makes them longer, the fit it picks),
with the cuts both make in the rows (:func:`_cut_at`) and the lines they give.

Moved out of ``ops`` unchanged; every name here that callers use is importable from
:mod:`cutpoint.assistant.ops` too. :data:`MAX_GROW_S`, :data:`REPLAYS`, :func:`_merge`,
:func:`_amount`, :func:`_snapped`, :func:`_score` and :class:`_Given` are shared with the rest of
``ops``, which imports them from here.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from cutpoint.assistant import amounts, cutmenu
from cutpoint.assistant.ops.claims import LENGTH_EPS
from cutpoint.assistant.ops.ranges import KEPT_WHOLE, OpsError, _holds, _number, _snap_why
from cutpoint.assistant.ops.walls import _guard_walls, _pin_neighbours, _Pins, _settle_pins
from cutpoint.assistant.window import TOLERANCE as ABOUT_TOLERANCE
from cutpoint.clips import MIN_EXPORT_S, too_short

if TYPE_CHECKING:
    from cutpoint.assistant.ops import Planner, Snap, StickyEdge

SHORTEN_FROM = ("start", "end", "each", "evenly")  # where a shorten op takes its seconds


MAX_GROW_S = 10.0  # a trim moves an edge outward by at most this much per proposal
FIT_REMOVE_SHARE = 0.25  # fit_to removes clips first when it cuts more than this share of the edit
FIT_UNDER_SHARE = 0.9  # a fit outside the window ends under the length if this much of it is left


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


def _shorten(
    rows: list[dict[str, Any]],
    op: dict[str, Any],
    where: str,
    planner: Planner | None,
    words: Sequence[tuple[str, float]],
    removed: list[str],
    name: Callable[[str], str] = str,
) -> tuple[list[dict[str, Any]], str, set[StickyEdge]]:
    """``(rows, line, sticky)`` after a ``shorten`` op (see the module's docstring; the ids it
    removes join ``removed``): the user's line on it (amounts and counts, no ids or names) and
    the edges it moved on plain rows, which are sticky (#1488; :func:`_unstick` keeps them)."""
    run = _shortened(rows, op, where, planner, words, name)
    removed += run.info.removed + run.info.pins.dropped
    line = _shorten_line(
        run.mode, run.seconds, run.asked, run.got, run.tol, run.info, run.why, run.each, run.to
    )  # fmt: skip
    return run.out, line, run.info.sticky


@dataclass
class _Run:
    """What :func:`_shortened` made: the rows ``out`` and what its line tells (``seconds`` and
    ``to`` as given, ``asked`` in all, ``got``, and what the rest would cut into, ``why``)."""

    out: list[dict[str, Any]]
    info: _Shortened
    mode: str
    seconds: float
    to: float | None
    asked: float
    got: float
    tol: float
    why: list[str]
    each: _Each


def _shortened(
    rows: list[dict[str, Any]],
    op: dict[str, Any],
    where: str,
    planner: Planner | None,
    words: Sequence[tuple[str, float]],
    name: Callable[[str], str] = str,
) -> _Run:
    """A ``shorten`` op on ``rows`` (see the module's docstring), nothing reported yet. The cuts
    are chosen by menus (:mod:`cutmenu`): evenly, :func:`cutmenu.shorten` over the clips it may
    shorten; from each clip or to a length, :func:`cutmenu.each`; from the start or end, the
    clips that fit in what is left go and the next gives the rest at its first edge
    (:func:`cutmenu.shorten` over that edge alone); a clip that gives all it can short of the
    rest keeps that cut, and the next clip gives the rest."""
    seconds = _number(op, "seconds", where)
    to = _number(op, "to", where)
    if seconds is not None and to is not None:
        raise OpsError(f"{where}: give seconds (to take off) or to (each clip's length), not both")
    if to is None and (seconds is None or seconds <= 0):
        raise OpsError(
            f"{where}: needs seconds, how many seconds to take off (more than 0), or to, each "
            "clip's length"
        )
    if to is not None and op.get("from") is not None:
        raise OpsError(f"{where}: to is each clip's length; leave from out")
    if to is not None and to < MIN_EXPORT_S:
        raise OpsError(f"{where}: to must be at least {MIN_EXPORT_S:g} s")
    mode = "each" if to is not None else op.get("from") if op.get("from") is not None else "evenly"
    if mode not in SHORTEN_FROM:
        raise OpsError(f"{where}: from must be one of {', '.join(SHORTEN_FROM)}")
    exact = op.get("exact")
    if exact is not None and not isinstance(exact, bool):
        raise OpsError(f"{where}: exact must be true or false")
    ids = op.get("ids")
    if ids is not None:
        if not isinstance(ids, list) or not ids or not all(isinstance(x, str) for x in ids):
            raise OpsError(f"{where}: ids must be a list of moment ids in the sequence")
        unknown = [x for x in ids if all(r["id"] != x for r in rows)]
        if unknown:
            raise OpsError(f"{where}: not in the sequence: {', '.join(map(name, unknown))}")
    chosen = set(ids) if ids is not None else None
    if planner is not None:  # the menus and the checks plan the same rows again
        planner = _PlanCache(planner)
    edges = planner.plan(rows) if planner is not None else None
    spans = amounts.edit_map(rows, edges)
    total = spans[-1][1] if spans else 0.0
    sizes = [e - s for s, e in spans]

    # the clips it may shorten, in edit order: not exact, not dropped by the export, named
    open_ = [
        i
        for i, r in enumerate(rows)
        if not r.get("exact") and sizes[i] > 0 and (chosen is None or r["id"] in chosen)
    ]
    if not open_:
        raise OpsError(f"{where}: no clip to shorten (exact clips are cut where they are)")
    # each clip's seconds to lose (from each clip): the same, or what it has past to
    per = seconds or 0.0
    amount: dict[int, float] = {i: per if to is None else sizes[i] - to for i in open_}
    if to is not None and all(amount[i] <= LENGTH_EPS for i in open_):
        raise OpsError(
            f"{where}: no clip is longer than {_amount(to)} s; a shorten never lengthens"
        )
    asked = sum(max(0.0, amount[i]) for i in open_) if mode == "each" else seconds or 0.0
    if to is None and asked >= total - 1e-6:
        raise OpsError(
            f"{where}: {_amount(asked)} s is the whole edit ({total:.1f} s) or more; remove clips "
            "or shorten by less"
        )
    tol = amounts.tolerance(asked)
    exact = bool(op.get("exact"))
    named = {rows[i]["id"] for i in open_}
    refused = [False]  # a cut the walls or pins refused (#1409, #1421)

    def pinned(row: Mapping[str, Any], _side: str) -> bool:
        return row["id"] not in named

    made_cuts: dict[int, dict[tuple[int, str], amounts.Cut]] = {}  # by id of the rows made

    def made_by(
        drop: Sequence[str] = (),
        fixed: Mapping[tuple[int, str], amounts.Cut] | None = None,
        base: Sequence[Mapping[str, Any]] | None = None,
    ) -> Callable[..., tuple[list[dict[str, Any]], _Shortened] | None]:
        """The rows of the cuts the menus chose (by index into ``base``, the rows they were
        shown: by default ``rows`` less ``drop``), with the cuts ``fixed`` (by index into
        ``rows``) made too and the rows ``drop`` names removed (:func:`_cut_at`, on the op's
        own planned edges)."""
        index = {r["id"]: k for k, r in enumerate(rows)}
        shown = base if base is not None else [r for r in rows if r["id"] not in drop]
        at = [index[r["id"]] for r in shown]

        def make(
            cuts: Mapping[tuple[int, str], amounts.Cut], _edges: Any
        ) -> tuple[list[dict[str, Any]], _Shortened] | None:
            every = {**(fixed or {}), **{(at[i], side): c for (i, side), c in cuts.items()}}
            got = _cut_at(rows, every, edges, planner, exact, drop)
            refused[0] |= got is None
            if got is not None:
                made_cuts[id(got[0])] = every
            return got

        return make

    def length(rs: list[dict[str, Any]]) -> float:
        now = amounts.edit_map(rs, planner.plan(rs) if planner is not None else None)
        return now[-1][1] if now else 0.0

    def why_short(out: list[dict[str, Any]], missing: float, held: cutmenu.Pinned) -> list[str]:
        """What the rest would cut into (#1768, #1805): the dialogue stretches, events and speech
        that keep the clips of ``out`` with edges not ``held`` from giving ``missing`` seconds
        more (:func:`cutmenu.blocked`; an exact cut is held by none of them), exact clips, clips
        at their shortest; speech when nothing else is known."""
        stops = cutmenu.Blocked() if exact else cutmenu.blocked(out, planner, words, missing, held)
        room = cutmenu.room(rows, planner, words, pinned, exact)
        why = [KEPT_WHOLE[k] for k in KEPT_WHOLE if k in stops.kinds]
        why += ["exact clips"] * any(r.get("exact") for r in rows)
        why += ["clips at their shortest"] * (stops.shortest or asked > room + 1e-6)
        why += ["speech"] * (stops.talk or not why)
        return why

    nothing = f"{where}: shortening by {_amount(asked)} s cuts nothing as exported" + (
        "; remove a clip"
        if exact
        else " (every cut falls in an event or dialogue kept whole, or leaves a clip too short); "
        'remove a clip, or give "exact": true'
    )

    def fail() -> OpsError:
        return OpsError(f"{where}: {REPLAYS}" if refused[0] else nothing)

    whole: list[int] = []  # each: the clips too short to lose their seconds, left as they are
    gave: dict[int, float] = {}  # each: the planned seconds each clip took off
    why: list[str] = []
    if mode == "evenly":  # never more than the amount past a pause or span (no other clip's)
        most = asked + max(tol, amounts.RANGE_SNAP_S)
        made = cutmenu.shorten(
            rows, planner, words, (total - asked - tol, total - asked + tol), total - asked,
            made_by(), pinned, exact=exact, aimed=True,
        )  # fmt: skip
        able = [m for m in made if 1e-6 < total - m.total <= most + 1e-6]
        if not able:
            raise fail()
        best = min(able, key=lambda m: abs(total - m.total - asked))
        out, info, got = best.out, best.info, total - best.total
        if got < asked - tol:
            why = why_short(out, asked - got, pinned)
    elif mode == "each":
        asks: dict[int, float] = {}
        for i in open_:
            x = amount[i]
            # it would be gone, or (to) is that short already: as it is
            if (sizes[i] < x + MIN_EXPORT_S) if to is None else x <= LENGTH_EPS:
                whole.append(i)
            else:
                asks[i] = x
        each_cut = cutmenu.each(rows, planner, words, asks, made_by(), pinned, exact)
        if each_cut is None:
            raise fail()
        out, info, got = each_cut.out, each_cut.info, total - each_cut.total
        after = planner.plan(out) if planner is not None else None
        now = {r["id"]: r for r in out}
        for i in asks:
            r = now[rows[i]["id"]]
            a, b = (after or {}).get(r["id"], (r["start"], r["end"]))
            gave[i] = sizes[i] - max(0.0, b - a)
        short = {rows[i]["id"] for i, x in asks.items() if gave[i] < x - amounts.tolerance(x)}
        if short:
            missing = sum(asks[i] - gave[i] for i in asks if rows[i]["id"] in short)
            why = why_short(out, missing, lambda r, _side: r["id"] not in short)
    else:  # from the start or end, clip by clip in walk order (#1999): a clip that fits in what
        # is left goes (with the touching clips that share a dialogue stretch with it, #1995, not
        # for an exact one); the next is cut short at its first edge, as near what is left as its
        # cuts go, and when it gives all it can short of that, the next gives the rest, until it
        # lands or no clip is left; one that gives nothing passes it on
        side = "start" if mode == "start" else "end"
        walk = open_ if mode == "start" else open_[::-1]
        # an exact shorten cuts where it is asked, stretches or not: no touching groups
        groups = {} if exact else {x: g for g in cutmenu.joined(rows, edges, planner) for x in g}
        drop: list[str] = []
        fixed: dict[
            tuple[int, str], amounts.Cut
        ] = {}  # the cuts of the clips that gave all they could
        left, k = asked, 0
        found: tuple[list[dict[str, Any]], _Shortened] | None = None
        passed = False  # a clip passed the rest on as every cut of it was refused
        while k < len(walk) and left > tol:
            i = walk[k]
            group = groups.get(rows[i]["id"], (rows[i]["id"],))
            run = walk[k : k + len(group)]
            size = sum(sizes[j] for j in run)
            if {rows[j]["id"] for j in run} == set(group) and size <= left + tol:
                # it fits in what is left: it goes, unless that takes more than is left as
                # planned (a neighbour's planned edge may move once it is gone, or stay pinned
                # next to a clip made exact), when it is cut instead
                gone = made_by([*drop, *(rows[j]["id"] for j in run)], fixed)({}, None)
                after = asked - (total - length(gone[0])) if gone is not None else left - size
                if after >= -tol:
                    drop += [rows[j]["id"] for j in run]
                    left = after
                    k += len(run)
                    continue
            cur = [r for r in rows if r["id"] not in drop]
            if fixed:  # the clips cut before as they are now
                now_rows = made_by(drop, fixed)({}, None)
                if now_rows is None:
                    raise fail()
                cur = now_rows[0]
            now_s = length(cur)
            left = asked - (total - now_s)  # what the clips before gave, as planned
            if left <= tol:
                break
            allow = left + max(amounts.tolerance(left), amounts.RANGE_SNAP_S)
            refused[0] = False
            # the cut stays inside the clip's own planned edges: a neighbour gone may let the
            # export plan the clip further out, and a cut there would give it new footage (an
            # exact cut goes where it is asked, its neighbours pinned); the menu offers no cut
            # past them, so the clip gives what it can inside them, nearest what is left
            ps, pe = (edges or {}).get(rows[i]["id"], (rows[i]["start"], rows[i]["end"]))
            cut_rows, held = made_by(drop, fixed, cur), _first_edge(rows[i]["id"], side)
            made = cutmenu.shorten(
                cur, planner, words, (now_s - left - tol, now_s - left + tol), now_s - left,
                cut_rows, held, exact=exact, aimed=True, from_aim=True, pauses=True,
                within=None if exact else {rows[i]["id"]: (ps, pe)},
            )  # fmt: skip
            before = {id(c) for c in fixed.values()}  # the cuts of the clips before
            if exact and made and all(abs(now_s - m.total - left) > 1e-3 for m in made):
                # an exact cut pins the clip next to it, which may give seconds of its own past
                # the cut's: ask again, aimed by what the nearest try gave past its cut
                near = min(made, key=lambda m: abs(now_s - m.total - left))
                cut = [c for c in near.info.cuts if id(c) not in before]
                if cut:
                    ns, ne = planner.plan(cur)[rows[i]["id"]] if planner is not None else (ps, pe)
                    own = cut[0].t - ns if side == "start" else ne - cut[0].t
                    want = left - (now_s - near.total - own)
                    if abs(want - left) > 1e-3 and want > 0.0:
                        made += cutmenu.shorten(
                            cur, planner, words, (now_s - want - tol, now_s - want + tol),
                            now_s - want, cut_rows, held, exact=True, aimed=True, from_aim=True,
                            pauses=True,
                        )  # fmt: skip
            able = [  # this clip's cut inside its own planned edges
                m
                for m in made
                if 1e-6 < now_s - m.total <= allow + 1e-6
                and (
                    exact
                    or all(
                        ps - 1e-6 <= c.t <= pe + 1e-6 for c in m.info.cuts if id(c) not in before
                    )
                )
            ]
            if able:
                best = min(able, key=lambda m: (round(abs(now_s - m.total - left), 3), -m.total))
                found = (best.out, best.info)
                if exact or abs(now_s - best.total - left) <= tol:  # exact: the first seconds
                    break
                # all it gives short of what is left: kept, and the next clip gives the rest
                fixed = dict(made_cuts.get(id(best.out), fixed))
                left = asked - (total - best.total)
                found = None
            else:  # it gives nothing (every cut of it refused, or none it may make): the next
                # clip gives the rest
                passed |= refused[0]
            k += 1
        refused[0] |= passed  # nothing cut at all: the error says a cut was refused
        if found is None:
            found = made_by(drop, fixed)({}, None) if drop or fixed else None
            if found is None:
                raise fail()
        out, info = found
        got = total - length(out)
        if got <= 1e-6 or not (info.shortened or info.removed):
            raise fail()
        if abs(got - asked) > tol:
            why = why_short(out, max(0.0, asked - got), _first_edge(None, side, named))
    order = [r["id"] for r in out]
    each = _Each(  # by edit position
        whole=[order.index(rows[i]["id"]) + 1 for i in whole],
        short=[
            (order.index(rows[i]["id"]) + 1, amount[i] - gave[i])
            for i in gave
            if gave[i] < amount[i] - amounts.tolerance(amount[i])
        ],
        why=why if mode == "each" else [],
    )
    return _Run(out, info, mode, seconds or 0.0, to, asked, got, tol, why, each)


def _first_edge(
    rid: str | None, side: str, named: Collection[str] = ()
) -> Callable[[Mapping[str, Any], str], bool]:
    """Which clip edges a shorten from the start (``side`` "start") or end may not move: all but
    ``side`` of the row ``rid``, or with no ``rid`` all but ``side`` of the rows ``named``."""

    def pinned(row: Mapping[str, Any], at: str) -> bool:
        return at != side or (row["id"] != rid if rid is not None else row["id"] not in named)

    return pinned


@dataclass
class _Shortened:
    """What a ``shorten`` try did: the ids it ``removed``, how many rows it ``shortened``, and
    each cut edge it moved (``cuts``, with its ``sides``: start or end)."""

    removed: list[str] = field(default_factory=list)
    shortened: int = 0
    cuts: list[amounts.Cut] = field(default_factory=list)
    sides: list[str] = field(default_factory=list)
    pins: _Pins = field(default_factory=lambda: _Pins())  # neighbours pinned, hidden rows gone
    sticky: set[StickyEdge] = field(default_factory=set)  # the edges of plain rows it cut


@dataclass
class _Each:
    """What a ``shorten`` from each clip left short, by edit position: the clips too short to
    lose their seconds (``whole``), those that lost less (``short``: position, seconds
    missing) and why they did."""

    whole: list[int] = field(default_factory=list)
    short: list[tuple[int, float]] = field(default_factory=list)
    why: list[str] = field(default_factory=list)


def _shorten_line(
    mode: str,
    seconds: float,
    asked: float,
    got: float,
    tol: float,
    info: _Shortened,
    why_short: Sequence[str] = (),
    each: _Each | None = None,
    to: float | None = None,
) -> str:
    """The user's line on a ``shorten`` op: what it shortened and removed, the planned amount
    against the one asked (from each clip, or to each clip's length ``to``: the clips left as
    they are and those that came short of their seconds, by edit position), and where its edges
    moved to a pause or out of a span."""
    n, gone = info.shortened, len(info.removed)
    each = each or _Each()
    notes = [f"{_amount(seconds)} s each"] if mode == "each" and to is None else []
    notes += [f"to {_amount(to)} s each"] if to is not None else []
    if each.whole:
        were = "was" if len(each.whole) == 1 else "were"
        reason = (
            f"already {_amount(to)} s or shorter"
            if to is not None
            else f"too short to lose {_amount(seconds)} s"
        )
        notes.append(
            f"{_positions(each.whole)} {were} left as {'it is' if were == 'was' else 'they are'}"
            f", {reason}"
        )
    if each.short:
        notes.append(
            f"{_positions([p for p, _m in each.short])} came "
            f"{_amount(sum(m for _p, m in each.short))} s short in all"
        )
    if mode != "each":
        near = abs(got - asked) <= tol
    else:  # a clip already short enough is as asked
        near = not (each.short or (each.whole and to is None))
    if near:
        asked_s = f" ({', '.join([f'{_amount(asked)} s asked', *notes])})"
    else:
        why = list(each.why if mode == "each" else why_short)
        notes += [f"the rest would cut into {' or '.join(why)}"] if why else []
        asked_s = f", of the {_amount(asked)} s asked" + (f" ({'; '.join(notes)})" if notes else "")
    if mode in ("start", "end"):
        part = "opening" if mode == "start" else "close"
        done = [f"removed {gone} clip{'s' * (gone != 1)}"] if gone else []
        done += [f"shortened {n}"] if n else []
        line = f"Shortened the {part} of the edit by {_amount(got)} s{asked_s}: {', '.join(done)}"
    else:
        also = f" and removed {gone}" if gone else ""
        line = f"Shortened {n} clip{'s' * (n != 1)}{also} by {_amount(got)} s in all{asked_s}"
    return line + "".join(f"; {x}" for x in _moves_said(mode, info)) + "."


def _moves_said(mode: str, info: _Shortened) -> list[str]:
    """The parts of a shorten's line on where its edges moved (to a pause, out of a span) and
    on the clips it pinned or removed hidden."""
    moves: dict[tuple[str, str], list[float]] = {}
    for side, c in zip(info.sides, info.cuts, strict=True):
        if mode in ("start", "end") and abs(c.t - c.asked) > amounts.RANGE_SNAP_S:
            continue  # the amount says how far the planned edit is from the one asked
        if abs(c.t - c.asked) >= 0.05:
            moves.setdefault((side, _snap_why(c)), []).append(c.t - c.asked)
    said = []
    for (side, reason), by in sorted(moves.items(), key=lambda m: -len(m[1]))[:3]:
        shown = ", ".join(f"{d:+.1f} s" for d in by[:3]) + (", ..." if len(by) > 3 else "")
        said.append(f"{len(by)} {side}{'s' * (len(by) != 1)} moved {reason} ({shown})")
    return [*said, *info.pins.said()]


def end_room(row: Mapping[str, Any], first: Mapping[str, Any], duration: float | None) -> float:
    """Seconds the end of ``row`` may still move later in a proposal: up to :data:`MAX_GROW_S`
    past the end of ``first`` (the row before the proposal, else the moment's own), never past
    its source's ``duration`` (when known). Auto-fill's lengthening
    (:mod:`cutpoint.assistant.topup`) and ``fit_to`` both stay within it."""
    room = float(first["end"]) + MAX_GROW_S - float(row["end"])
    if duration is not None:
        room = min(room, float(duration) - float(row["end"]))
    return room


@dataclass(frozen=True)
class _Given:
    """What ``fit_to`` needs of :func:`_apply` besides the rows: the moments (scores, own
    ranges), the rows before the proposal, the source durations and where a later end snaps."""

    cands: Mapping[str, dict[str, Any]]
    origin: Mapping[str, dict[str, Any]]
    durations: Mapping[str, float | None]
    snap: Snap | None


@dataclass
class _Fit:
    """One way ``fit_to`` tried over the length: its rows ``out`` and their planned length
    ``now``, the clips it removed (``gone``), the shorten it ran, how many clips it lengthened
    and by how much in all (``longer``), what the walls pinned or removed hidden, and the
    attempt it came from (``rank``: earlier, fewer clips removed, preferred)."""

    out: list[dict[str, Any]]
    now: float
    gone: list[str] = field(default_factory=list)
    run: _Run | None = None
    longer: tuple[int, float] = (0, 0.0)
    pins: _Pins = field(default_factory=lambda: _Pins())
    rank: int = 0
    kept: float = 0.0  # the moment scores of the units it keeps, in all

    def changed(self) -> bool:
        return bool(self.gone or self.run is not None or self.longer[0])


@dataclass(frozen=True)
class _Unit:
    """What ``fit_to`` may remove as one: a plain scored clip, or every piece of one tightened
    clip (``piece_of``, #1780), by the clip's moment score; ``size`` is its planned length and
    ``at`` the position of its first row."""

    ids: tuple[str, ...]
    score: float
    size: float
    at: int


class _PlanCache:
    """A :class:`Planner` that plans each list of rows once, for one ``fit_to`` op: the same
    rows (every field, in the same order) get a copy of the plan they got before. Everything
    else is the planner's own."""

    def __init__(self, planner: Planner):
        self._planner = planner
        self._plans: dict[tuple[tuple[tuple[str, str], ...], ...], dict[str, tuple[float, float]]]
        self._plans = {}

    def plan(self, rows: Sequence[dict[str, Any]]) -> dict[str, tuple[float, float]]:
        key = tuple(tuple(sorted((k, repr(v)) for k, v in r.items())) for r in rows)
        if key not in self._plans:
            self._plans[key] = dict(self._planner.plan(rows))
        return dict(self._plans[key])

    def protected(self, source: str) -> list[tuple[float, float, str]]:
        return self._planner.protected(source)

    def sounds(self, source: str) -> list[tuple[float, float, str]]:
        return self._planner.sounds(source)

    def words(self, source: str) -> list[dict[str, Any]]:
        return self._planner.words(source)

    def phrase_end(self, source: str, t: float) -> float:
        return self._planner.phrase_end(source, t)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._planner, name)


def _fit_to(
    rows: list[dict[str, Any]],
    op: dict[str, Any],
    where: str,
    planner: Planner | None,
    words: Sequence[tuple[str, float]],
    removed: list[str],
    given: _Given,
) -> tuple[list[dict[str, Any]], str, set[StickyEdge]]:
    """``(rows, line, sticky)`` after a ``fit_to`` op (see the module's docstring; the ids it
    removes join ``removed``): the user's line on it and the edges its shorten moved, sticky as
    a shorten's are."""
    seconds = _number(op, "seconds", where)
    if seconds is None or seconds < MIN_EXPORT_S:
        raise OpsError(
            f"{where}: needs seconds, the length of the whole edit (at least {MIN_EXPORT_S:g} s)"
        )
    bound = op.get("bound", "exact")
    if bound not in amounts.FIT_BOUNDS:
        raise OpsError(f"{where}: bound must be one of {', '.join(amounts.FIT_BOUNDS)}")
    if not rows:
        raise OpsError(f"{where}: the sequence is empty; add moments first")
    if planner is not None:  # the ladder and the cuts plan the same rows many times (#1884)
        planner = _PlanCache(planner)

    def total_of(rs: list[dict[str, Any]]) -> float:
        spans = amounts.edit_map(rs, planner.plan(rs) if planner is not None else None)
        return spans[-1][1] if spans else 0.0

    total = total_of(rows)
    low, high = amounts.fit_window(seconds, bound)
    if low <= total <= high:
        raise OpsError(
            f"{where}: the edit is already {_amount(total)} s, within the {_amount(seconds)} s "
            "asked"
        )
    tol = amounts.tolerance(seconds)
    aim = seconds + tol / 2 if bound == "at_least" else seconds - tol / 2
    asked = f"{_amount(seconds)} s"
    if total < low:
        return _fit_longer(rows, where, planner, given, removed, total_of, (total, aim, seconds),
                           (low, high))  # fmt: skip

    def inside(f: _Fit) -> bool:
        return low - 1e-6 <= f.now <= high + 1e-6

    def why_short(rs: list[dict[str, Any]], now: float, cut: set[StickyEdge]) -> list[str]:
        """What the rest of the fit would cut into, for its line (#1768, #1805): the dialogue
        stretches, events and speech that keep a plain clip of ``rs``, as the fit leaves them,
        from giving more (:func:`cutmenu.blocked`; the edges the fit cut, ``cut``, may move on),
        exact clips, clips at their shortest, and the edges the user set; speech when nothing
        else is known."""

        def pinned(r: Mapping[str, Any], side: str) -> bool:
            return _sticky(r, side) and (r["source"], side, round(r[side], 6)) not in cut

        stops = cutmenu.blocked(rs, planner, words, now - seconds, pinned)
        why = [KEPT_WHOLE[k] for k in KEPT_WHOLE if k in stops.kinds]
        why += ["exact clips"] * any(r.get("exact") for r in rs)
        why += ["clips at their shortest"] * stops.shortest
        set_by_user = any(r.get("sticky_start") or r.get("sticky_end") for r in rows)
        why += ["speech"] * (stops.talk or not (why or set_by_user))
        why += ["clips with edges you set"] * set_by_user
        return why

    def shorter(f: _Fit) -> list[_Fit]:
        """``f`` cut by the menus (:func:`cutmenu.shorten`, sticky edges kept): the cut in the
        window nearest the aim, else the closest that stays over it (``f`` itself without one)
        and, as a cut lands at a pause and the window can fall between two, the closest under
        it."""
        made = cutmenu.shorten(
            f.out, planner, words, (low, high), aim,
            lambda cuts, edges: _cut_at(f.out, cuts, edges, planner), _sticky,
        )  # fmt: skip
        found = [
            replace(f, out=m.out, now=m.total, run=_Run(
                m.out, m.info, "evenly", f.now - m.total, None, f.now - m.total,
                f.now - m.total, tol, [], _Each(),
            ))
            for m in made
        ]  # fmt: skip
        if landed := [x for x in found if inside(x)]:
            return [min(landed, key=lambda x: abs(x.now - aim))]
        over = min((x for x in found if x.now > high), key=lambda x: x.now, default=f)
        under = max((x for x in found if x.now < low), key=lambda x: x.now, default=None)
        return [over, *([under] if under is not None else [])]

    def grown(f: _Fit) -> _Fit:
        """``f`` under the window with its plain ends lengthened back up (:func:`_lengthened`),
        else as it is."""
        if f.now >= low - 1e-6:
            return f
        got = _lengthened(f.out, planner, given, total_of, (f.now, aim, low, high))
        if got is None or got[1] <= f.now + LENGTH_EPS:
            return f
        by = (_longer_count(f.out, got[0]), got[1] - f.now)
        return replace(f, out=got[0], now=got[1], longer=by, pins=_merge(f.pins, got[2]))

    def fits(f: _Fit) -> list[_Fit]:
        """The ways to fit ``f``: shortened when over the window, then lengthened back when
        under it."""
        return [grown(x) for x in (shorter(f) if f.now > high else [f])]

    def without(units: Sequence[_Unit], rank: int) -> _Fit:
        """``rows`` without ``units`` (in that order), each removed as a clip is, guarded."""
        out, gone, pins, kept = rows, [], _Pins(), every
        for u in units:
            trial, more = _guard_walls(out, [r for r in out if r["id"] not in u.ids], planner)
            if more.refused:
                continue
            out, gone, pins, kept = trial, [*gone, *u.ids], _merge(pins, more), kept - u.score
        return _Fit(out, total_of(out), gone, pins=pins, rank=rank, kept=kept)

    # Keep the best that fit (#1781): on a ladder of keep budgets, from shorten-only (a cut of
    # at most FIT_REMOVE_SHARE) down to the length itself, the best units are kept while they
    # fit and the rest removed; with the lowest-first removal of #1741 that makes the kept sets
    # tried, the best kept score first, each shortened or lengthened into the window: the first
    # that lands keeps the most score of any that can
    edges = planner.plan(rows) if planner is not None else None
    spans = amounts.edit_map(rows, edges)
    sizes = {r["id"]: e - s for r, (s, e) in zip(rows, spans, strict=True)}
    units = _fit_units(rows, sizes, given.cands, cutmenu.joined(rows, edges, planner))
    every = sum(u.score for u in units)
    fixed = total - sum(u.size for u in units)
    widest = high / (1 - FIT_REMOVE_SHARE)  # what a shorten of at most the share takes in
    budgets = [math.inf] if total - aim <= FIT_REMOVE_SHARE * total else []
    budgets += [widest, (widest + high) / 2, high]
    sets: dict[frozenset[str], list[_Unit]] = {}
    for budget in budgets:
        dropped = [] if budget == math.inf else _keep_best(units, fixed, budget)
        if budget != math.inf and not dropped and math.inf not in budgets:
            continue  # a cut over the share removes some: never shorten-only
        sets.setdefault(frozenset(i for u in dropped for i in u.ids), dropped)
    out, now, gone, pins = _fit_remove(rows, planner, given.cands, total_of, total, aim, seconds)
    lowest = [u for u in units if set(u.ids) <= set(gone)]
    sets.setdefault(frozenset(gone), lowest)
    # the most score kept first (the least removed), then the fewest units removed
    order = sorted(
        enumerate(sets.values(), 1), key=lambda x: (sum(u.score for u in x[1]), len(x[1]), x[0])
    )
    tried: list[_Fit] = []
    for rank, dropped in order:
        if dropped is lowest:  # #1741's removal, with the pins its guards set
            made = _Fit(out, now, gone, pins=pins, rank=rank,
                        kept=every - sum(u.score for u in lowest))  # fmt: skip
        else:
            made = without(dropped, rank)
        tried += fits(made)
        if any(inside(f) for f in tried):
            break
    best = _fit_pick(tried, inside, (seconds, low, high, bound))
    if not best.changed():
        why = why_short(rows, total, set())
        raise OpsError(
            f"{where}: fitting the edit to {asked} cuts nothing (every cut would cut into "
            f"{' or '.join(dict.fromkeys(why))}); remove clips"
        )
    run, now = best.run, best.now
    if run is not None:
        removed += run.info.removed + run.info.pins.dropped
    removed += best.gone + best.pins.dropped
    n = len({_piece_parent(rows, i) for i in best.gone})
    done = [f"removed {n} clip{'s' * (n != 1)}, keeping the best that fit"] if n else []
    if run is not None and run.info.shortened:
        k = run.info.shortened
        done.append(f"shortened {k} by {_amount(run.got)} s in all")
    if best.longer[0]:
        k = best.longer[0]
        done.append(f"lengthened {k} clip{'s' * (k != 1)} by {_amount(best.longer[1])} s in all")
    said = [*best.pins.said(), *(_moves_said("evenly", run.info) if run is not None else [])]
    tail = "".join(f"; {x}" for x in said) + "."
    sticky = run.info.sticky if run is not None else set()
    if inside(best):
        return (
            best.out,
            f"Fit the edit to {asked}: {', '.join(done)}; now {_amount(now)} s{tail}",
            sticky,
        )
    if now < low:
        line = (
            f"Fit the edit to {_amount(now)} s, of the {asked} asked ({_amount(seconds - now)} s "
            f"short: no clip has more room; add moments): {', '.join(done)}{tail}"
        )
        return best.out, line, sticky
    why = why_short(best.out, now, sticky)
    line = (
        f"Fit the edit to {_amount(now)} s, of the {asked} asked (the rest would cut into "
        f"{' or '.join(dict.fromkeys(why))}): {', '.join(done)}{tail}"
    )
    return best.out, line, sticky


def _fit_pick(
    tried: list[_Fit],
    inside: Callable[[_Fit], bool],
    window: tuple[float, float, float, str],
) -> _Fit:
    """The fit ``fit_to`` keeps of ``tried`` (``window``: the length asked, the window's low and
    high, the bound). In the window: the best kept score, then the fewest removed, then the
    earliest attempt. Else by the bound: at most, the closest at or under; at least, the closest at
    or over; about, the nearest within :data:`cutpoint.assistant.window.TOLERANCE`; exact, the closest at or
    under when it keeps :data:`FIT_UNDER_SHARE` of the length, else the nearer of that one and
    the closest over (under on a tie)."""
    seconds, low, high, bound = window
    if found := [f for f in tried if inside(f)]:
        return min(found, key=lambda f: (-f.kept, len(f.gone), f.rank))
    under = max((f for f in tried if f.now <= high), key=lambda f: f.now, default=None)
    over = min((f for f in tried if f.now > high), key=lambda f: f.now, default=None)
    if bound == "at_most":
        return under or over or tried[0]
    if bound == "at_least":
        least = min((f for f in tried if f.now >= low), key=lambda f: f.now, default=None)
        return least or under or tried[0]
    if bound == "about":
        share = ABOUT_TOLERANCE * seconds
        near = [f for f in tried if abs(f.now - seconds) <= share] or tried
        return min(near, key=lambda f: (abs(f.now - seconds), f.now > seconds))
    if under is None or over is None or under.now >= FIT_UNDER_SHARE * seconds:
        return under or over or tried[0]
    return under if seconds - under.now <= over.now - seconds else over


def _piece_parent(rows: list[dict[str, Any]], rid: str) -> str:
    """The clip a row ``rid`` of ``rows`` was tightened from (``piece_of``), else ``rid``."""
    row = next((r for r in rows if r["id"] == rid), None)
    parent = row.get("piece_of") if row is not None else None
    return parent if isinstance(parent, str) else rid


def _fit_units(
    rows: list[dict[str, Any]],
    sizes: Mapping[str, float],
    cands: Mapping[str, dict[str, Any]],
    joined: Sequence[tuple[str, ...]] = (),
) -> list[_Unit]:
    """The units of ``rows`` that ``fit_to`` may remove: each plain clip with a moment score,
    and the pieces of each tightened clip (``piece_of``) as one, by that clip's score, while
    none has a sticky edge and all are there; the clips of each group of ``joined`` (touching
    clips that share a dialogue stretch, :func:`cutmenu.joined`) as one, by the best score of
    them, while each could go on its own. Other exact clips, clips with a sticky edge, clips
    the export drops and clips without a score stay."""

    def score(cid: str) -> float | None:
        v = (cands.get(cid) or {}).get("score")
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    units: list[_Unit] = []
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        if r.get("sticky_start") or r.get("sticky_end"):
            continue
        if isinstance(r.get("piece_of"), str):  # a piece, or a part a range op cut of one
            groups.setdefault(r["piece_of"], []).append(i)
            continue
        if r.get("exact"):
            continue
        s = score(r["id"])
        if sizes[r["id"]] > 0 and s is not None:
            units.append(_Unit((r["id"],), s, sizes[r["id"]], i))
    for parent, idx in groups.items():
        s = score(parent)
        # a piece the user set an edge on (sticky) keeps the whole clip
        if s is None or len(idx) != sum(r.get("piece_of") == parent for r in rows):
            continue
        size = sum(max(0.0, sizes[rows[i]["id"]]) for i in idx)
        if size > 0:
            units.append(_Unit(tuple(rows[i]["id"] for i in idx), s, size, idx[0]))
    for group in joined:  # a shared stretch goes or stays whole: its clips as one unit
        alone = [u for u in units if len(u.ids) == 1 and u.ids[0] in group]
        units = [u for u in units if not set(u.ids) & set(group)]
        if len(alone) == len(group):
            ids = tuple(u.ids[0] for u in sorted(alone, key=lambda u: u.at))
            units.append(_Unit(ids, max(u.score for u in alone), sum(u.size for u in alone),
                               min(u.at for u in alone)))  # fmt: skip
    return units


def _keep_best(units: list[_Unit], fixed: float, budget: float) -> list[_Unit]:
    """The units to remove so the rest fit ``budget`` seconds next to ``fixed`` seconds that
    always stay: the best score first is kept, one that does not fit in the room left is
    skipped and the next tried, and never every clip (the best one stays); the removed ones,
    the lowest score first (of two as low, the later)."""
    used, dropped, kept = fixed, [], 0
    ordered = sorted(units, key=lambda u: (-u.score, u.at))
    for u in ordered:
        if used + u.size <= budget + 1e-6:
            used += u.size
            kept += 1
        else:
            dropped.append(u)
    if not kept and fixed <= 0 and ordered:
        dropped.remove(ordered[0])
    return sorted(dropped, key=lambda u: (u.score, -u.at))


def _sticky(row: Mapping[str, Any], side: str) -> bool:
    """Whether ``row``'s ``side`` is sticky: ``fit_to`` keeps it where it is."""
    return row.get(f"sticky_{side}") is True


def _cut_at(
    rows: list[dict[str, Any]],
    cuts: Mapping[tuple[int, str], amounts.Cut],
    edges: Mapping[str, tuple[float, float]] | None,
    planner: Planner | None,
    exact: bool = False,
    drop: Sequence[str] = (),
) -> tuple[list[dict[str, Any]], _Shortened] | None:
    """``rows`` with the plain clip edges ``cuts`` names (by row index and side) moved to their
    cuts, as ``fit_to``'s and ``shorten``'s cuts make them (``edges``: the rows' planned edges):
    each sticky (#1488); of two cuts of a clip that meet, the one that gives more, and none if
    that one alone leaves no clip; the rows ``drop`` names removed whole; a row the export drops
    stays only inside a row left, and the rows next to an exact one are guarded
    (:func:`_guard_walls`). ``exact``: the rows cut are made exact, at their planned edges where
    they are not cut (#1464), not sticky, and their neighbours are pinned as after an exact range
    op (:func:`_pin_neighbours`, :func:`_settle_pins`). None when a guard or pin refuses."""
    info = _Shortened()
    by_row: dict[int, dict[str, amounts.Cut]] = {}
    for (i, side), c in cuts.items():
        by_row.setdefault(i, {})[side] = c
    sizes = [e - s for s, e in amounts.edit_map(rows, edges)]
    out: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        if row["id"] in drop:
            info.removed.append(row["id"])
            continue
        mine = by_row.get(i, {})
        ps, pe = (edges or {}).get(row["id"], (row["start"], row["end"]))
        own = {"start": ps, "end": pe} if exact else {}  # an exact row keeps its planned edges
        new = {**row, **own, **{side: c.t for side, c in mine.items()}}
        if mine and too_short(new["start"], new["end"]):  # they met: the larger cut stays
            side = max(mine, key=lambda x: mine[x].t - ps if x == "start" else pe - mine[x].t)
            mine = {side: mine[side]}
            new = {**row, **own, side: mine[side].t}
            if too_short(new["start"], new["end"]):
                mine, new = {}, row
        if not mine:
            out.append(row)
            continue
        for side, c in mine.items():
            if not exact:  # a plain row's cut edge stays where it is cut (#1488)
                new[f"sticky_{side}"] = True
                info.sticky.add((row["source"], side, round(c.t, 6)))
            info.cuts.append(c)
            info.sides.append(side)
        if exact:
            new["exact"] = True
        info.shortened += 1
        out.append(new)
    hidden = {r["id"] for r, size in zip(rows, sizes, strict=True) if size <= 0}
    left = [r for r in out if r["id"] not in hidden]
    kept = []
    for r in out:
        if r["id"] in hidden and not any(_holds(k, r) for k in left):
            info.removed.append(r["id"])
            continue
        kept.append(r)
    if exact and edges is not None:  # rows made exact leave the export's separation
        # the footage of the rows removed whole stays out (#1433), and so does what was cut off a
        # row shortened: a neighbour's tail or lead must not grow back over it, as after an exact
        # range op (_removed_spans, #1702)
        gone = [(r["source"], *edges[r["id"]]) for r in rows if r["id"] in info.removed]
        now = {r["id"]: r for r in kept}
        for r in rows:
            new = now.get(r["id"])
            if new is None or new is r or r["id"] not in edges:
                continue
            ps, pe = edges[r["id"]]
            gone += [(r["source"], ps, new["start"])] * (new["start"] > ps + 1e-3)
            gone += [(r["source"], new["end"], pe)] * (new["end"] < pe - 1e-3)
        kept, info.pins = _pin_neighbours(rows, kept, planner, edges, cut=gone)
        if not info.pins.refused:  # a clip that runs on over new footage is pinned (#1702)
            settled = _settle_pins(rows, kept, planner, edges, cut=gone)
            if settled is None:
                info.pins.refused = True
            else:
                kept, info.pins = settled[0], _merge(info.pins, settled[1])
        if info.pins.refused:
            return None
    kept, more = _guard_walls(rows, kept, planner, edges)
    info.pins = _merge(info.pins, more)
    return None if info.pins.refused else (kept, info)


def _removable(
    rows: list[dict[str, Any]], planner: Planner | None, cands: Mapping[str, dict[str, Any]]
) -> list[tuple[str, ...]]:
    """The ids of the clips ``fit_to`` may remove, in the order it removes them, each with the
    clips that go with it: the lowest moment score first (of two as low, the later); touching
    clips that share a dialogue stretch (:func:`cutmenu.joined`) go together, by the best score
    of them, and only when each could go on its own. Exact clips, pieces of a tightened clip,
    clips with a sticky edge, clips the export drops and clips with no moment score stay."""
    edges = planner.plan(rows) if planner is not None else None
    sizes = {r["id"]: e - s for r, (s, e) in zip(rows, amounts.edit_map(rows, edges), strict=True)}

    def scored(r: dict[str, Any]) -> bool:
        v = (cands.get(r["id"]) or {}).get("score")
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    able = [
        (i, r)
        for i, r in enumerate(rows)
        if not r.get("exact")
        and not isinstance(r.get("piece_of"), str)  # a piece goes only with its clip (#1780)
        and not r.get("sticky_start")
        and not r.get("sticky_end")
        and sizes[r["id"]] > 0
        and scored(r)
    ]
    ok = {r["id"]: (i, _score(cands.get(r["id"]))) for i, r in able}
    groups: list[tuple[str, ...]] = []
    taken: set[str] = set()
    for group in cutmenu.joined(rows, edges, planner):
        taken.update(group)
        if all(x in ok for x in group):
            groups.append(group)
    groups += [(x,) for x in ok if x not in taken]

    def order(group: tuple[str, ...]) -> tuple[float, int]:
        return max(ok[x][1] for x in group), -max(ok[x][0] for x in group)

    return sorted(groups, key=order)


def _fit_remove(
    rows: list[dict[str, Any]],
    planner: Planner | None,
    cands: Mapping[str, dict[str, Any]],
    total_of: Callable[[list[dict[str, Any]]], float],
    total: float,
    aim: float,
    seconds: float,
) -> tuple[list[dict[str, Any]], float, list[str], _Pins]:
    """``(rows, length, removed ids, pins)`` of ``fit_to`` over the length: while what is left
    to cut is more than :data:`FIT_REMOVE_SHARE` of the edit, the plain clip with the lowest
    moment score goes (:func:`_removable`), one at a time, each only while the edit stays at
    least ``seconds`` long."""
    out, now = rows, total
    gone: list[str] = []
    pins = _Pins()
    if now - aim <= FIT_REMOVE_SHARE * now:
        return out, now, gone, pins
    for ids in _removable(rows, planner, cands):
        if now - aim <= FIT_REMOVE_SHARE * now:
            break
        trial, more = _guard_walls(out, [x for x in out if x["id"] not in ids], planner)
        if more.refused:
            continue
        length = total_of(trial)
        if length < seconds - 1e-6:  # it would go under the length asked: stop removing there
            break
        out, now = trial, length
        gone.extend(ids)
        pins = _merge(pins, more)
    return out, now, gone, pins


# a lengthening tried: its rows, their length and the clips the walls pinned
_Tried = tuple[list[dict[str, Any]], float, _Pins]


def _longer_count(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> int:
    """How many clips of ``before`` end later in ``after``."""
    was = {r["id"]: r for r in before}
    return sum(r["id"] in was and r["end"] > was[r["id"]]["end"] + 1e-6 for r in after)


def _lengthened(
    rows: list[dict[str, Any]],
    planner: Planner | None,
    given: _Given,
    total_of: Callable[[list[dict[str, Any]]], float],
    lengths: tuple[float, float, float, float],
) -> _Tried | None:
    """``(rows, length, pins)`` with the ends of the plain clips of ``rows`` (not exact, no
    sticky end) moved later within their room (:func:`end_room`, never into an exact clip of
    their source after them), each snapped to the end of its phrase: one at a time, the least
    room first, each its share of what is left, until the edit (``lengths``: its length now,
    the one it aims at, and the low and high of the window, :func:`amounts.fit_window`) is in
    the window, never over its high. None when no end has room."""
    total, aim, low, high = lengths
    grow: dict[int, float] = {}
    spans = amounts.edit_map(rows, planner.plan(rows) if planner is not None else None)
    for i, r in enumerate(rows):
        if r.get("exact") or r.get("sticky_end") or spans[i][1] <= spans[i][0]:
            continue
        first = given.origin.get(r["id"]) or given.cands.get(r["id"]) or r
        room = end_room(r, first, given.durations.get(r["source"]))
        walls = [
            x["start"]
            for x in rows
            if x.get("exact") and x["source"] == r["source"] and x["start"] >= r["end"] - 1e-6
        ]
        room = min([room, *(w - r["end"] for w in walls)])
        if room > LENGTH_EPS:
            grow[i] = room
    if not grow:
        return None
    cur, now, pins = rows, total, _Pins()

    def tried(
        shift: float, r: dict[str, Any], room: float, share: float, cur: list[dict[str, Any]]
    ) -> tuple[_Tried | None, float]:
        x = min(room, max(0.0, share + shift))
        new = {**r, "end": round(r["end"] + x, 3)}
        if given.snap is not None:  # to its phrase end, within its room
            new["end"] = max(
                new["end"], min(_snapped(new, given.snap, given.durations), r["end"] + room)
            )
        out = [new if c["id"] == r["id"] else c for c in cur]
        out, more = _guard_walls(cur, out, planner, edited=frozenset((r["id"],)))
        if more.refused:
            return None, 0.0
        t = total_of(out)
        return (out, t, more), t - total_of(cur)

    # each clip in turn, the least room first, takes its share of what is left (what one clip
    # cannot take, the clips after it share); then, as a planned end can jump (to an event's
    # tail), each in turn what is still missing
    order = sorted(grow, key=lambda i: grow[i])
    for k, i in [*enumerate(order), *((len(order) - 1, i) for i in order)]:
        share = (aim - now) / (len(order) - k)
        if now >= low + amounts.FIT_SLACK_S or share <= LENGTH_EPS:
            break
        r = next((c for c in cur if c["id"] == rows[i]["id"]), None)
        if r is None:  # a hidden clip a guard removed
            continue
        room = grow[i] - (r["end"] - rows[i]["end"])  # less what this op lengthened it by
        if room <= LENGTH_EPS:
            continue
        found = amounts.settle(
            lambda shift, r=r, room=room, share=share, cur=cur: tried(shift, r, room, share, cur),
            share,
            amounts.tolerance(share),
            valid=lambda t: t is not None and t[1] <= high,
        )
        if found is not None and found[0] is not None and found[0][1] > now + LENGTH_EPS:
            cur, now, more = found[0]
            pins = _merge(pins, more)
    return cur, now, pins


def _fit_longer(
    rows: list[dict[str, Any]],
    where: str,
    planner: Planner | None,
    given: _Given,
    removed: list[str],
    total_of: Callable[[list[dict[str, Any]]], float],
    lengths: tuple[float, float, float],
    window: tuple[float, float],
) -> tuple[list[dict[str, Any]], str, set[StickyEdge]]:
    """``fit_to`` under the length (``lengths``: the edit's now, the one it aims at and the one
    asked; ``window``: :func:`amounts.fit_window`): the ends of the plain clips move later
    (:func:`_lengthened`). Their ends stay plain, as Auto-fill's. It adds no moment (Auto-fill
    does, in the chat). An error when no end can move."""
    total, aim, seconds = lengths
    low, high = window
    short = f"{_amount(seconds - total)} s short of the {_amount(seconds)} s asked"
    got = _lengthened(rows, planner, given, total_of, (total, aim, low, high))
    if got is None:
        raise OpsError(
            f"{where}: the edit is {_amount(total)} s, {short}, and no clip has room to "
            "lengthen; add moments"
        )
    out, now, pins = got
    if now <= total + LENGTH_EPS:
        raise OpsError(
            f"{where}: the edit is {_amount(total)} s, {short}, and no clip end can move later "
            "without going over it; add moments"
        )
    removed += pins.dropped
    n = _longer_count(rows, out)
    done = f"lengthened {n} clip{'s' * (n != 1)} by {_amount(now - total)} s in all"
    tail = "".join(f"; {x}" for x in pins.said()) + "."
    if now >= low - 1e-6:
        return (
            out,
            f"Fit the edit to {_amount(seconds)} s: {done}; now {_amount(now)} s{tail}",
            set(),
        )
    line = (
        f"Fit the edit to {_amount(now)} s, of the {_amount(seconds)} s asked "
        f"({_amount(seconds - now)} s short: no clip has more room; add moments): {done}{tail}"
    )
    return out, line, set()


def _positions(positions: Sequence[int]) -> str:
    """``clip 2`` or ``clips 2, 4 and 5``: edit positions for the user."""
    if len(positions) == 1:
        return f"clip {positions[0]}"
    shown = [str(p) for p in positions]
    return f"clips {', '.join(shown[:-1])} and {shown[-1]}"


def _amount(t: float) -> str:
    """Seconds an op cut or kept, for the user: in tenths, without a ``.0``."""
    shown = f"{t:.1f}"
    return shown[:-2] if shown.endswith(".0") else shown


def _snapped(row: dict[str, Any], snap: Snap, durations: Mapping[str, float | None]) -> float:
    """The end of ``row`` (just moved later) at the end of the phrase it lands in, never past
    the source's end."""
    end = row["end"]
    try:
        end = max(end, float(snap(row["source"], end)))
    except (TypeError, ValueError, KeyError):  # an end that cannot be snapped stays as it is
        return end
    duration = durations.get(row["source"])
    return min(end, duration) if duration is not None else end


def _score(cand: dict[str, Any] | None) -> float:
    v = (cand or {}).get("score")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0
