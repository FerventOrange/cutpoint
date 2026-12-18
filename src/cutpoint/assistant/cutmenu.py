"""Shortening a sequence by menus: every place each clip edge can be cut, and the planned seconds
each cut gives, worked out once, so a cut to a length is chosen by arithmetic, not by trying
amounts and planning each try (``fit_to``, #1884; the ``shorten`` op in all its modes).

An edge a shorten cuts is sticky (#1488): the export adds nothing past it and does not move it,
so a cut gives its planned edge less where it cuts. A clip edge's :class:`Menu` lists every
place its cut can land as the shorten's cut rule places it (:func:`amounts.snap`, then out of a
dialogue stretch or an event to the side that keeps it, #1692), with the seconds each gives:
either side of each gap between words, steps through long silences and free room, the sides of
the dialogue stretches and events, the found words. A clip that stays keeps every dialogue
stretch it plays whole: no entry cuts one out of it (it may still be removed whole). A dialogue
stretch that runs across the edge of two touching clips is one piece: neither clip cuts its part
of it (:func:`joined` makes the two one unit to remove). An event may be cut out whole; nothing
is cut inside either.

:func:`shorten` takes one entry per edge so the planned length lands in a window. A subset sum
over the clips (bitsets, exact to :data:`Q` seconds), each clip one item whose choices are the
pairs of its end and start entries that leave it a clip, says which amounts can be reached at
all. Each clip takes the pair nearest its share that still lets the amount be reached, in edit
order, and what it gives short of its share passes on to the clips after it. The shares are the
shorten's even rule (:func:`shares`): the clips' free room first, then the rest of each clip in
proportion; a clip that cannot give its share passes the rest on to the others. One plan checks
the result. Where it differs from the arithmetic (a neighbour's plan moved, or a clip's two cuts
met), the seconds measured replace the predicted ones and the choice is made again. With
``aimed`` each edge's menu also holds the cut its share asks for, so a clip with room anywhere
gives its share to the hundredth. :func:`each` gives each clip its own amount instead (a shorten
from each clip, or to a length): the pair nearest it that cuts at most it and its tolerance.

An exact cut (``exact``) goes where it is asked: no snap, no move out of a span, and no stretch
kept; its menus step through the whole clip (:data:`EXACT_STEP`) besides the share asked.

:func:`blocked` says what keeps the clips of a sequence from giving more: the cut rule asked
for a little more at each edge that may still move.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from cutpoint.assistant import amounts
from cutpoint.boundaries import EPS, SpeechSettings
from cutpoint.clips import MIN_EXPORT_S, too_short

if TYPE_CHECKING:
    from cutpoint.assistant.ops import Planner

Q = 0.002  # seconds per bit of the subset sum
FREE_STEP = 0.25  # steps through a clip's free head and tail (no word there: any point is a cut)
GAP_STEP = 0.2  # steps through a long silence between words (a cut may go anywhere in it)
EXACT_STEP = 1.0  # steps through a clip an exact cut may cut anywhere
NEAR_S = 10.0  # the words and spans this far around a clip decide where its cuts land
REPAIRS = 3  # choices made again after a plan disagreed with the arithmetic
WIDTHS = (1.0, 3.0, 8.0, math.inf)  # how far past its share an edge may give, tried in turn
MISS_S = 0.02  # a planned length this far from the arithmetic one is measured
CHAIN_GAP_S = SpeechSettings().chain_gap  # a silence at least this long is no pause in speech
SIDES = ("end", "start")  # a clip gives from its end first, then from its start

Key = tuple[int, str]  # a clip edge: the row's index and "start" or "end"
Pinned = Callable[[Mapping[str, Any], str], bool]  # whether a row's edge may not move
# a source as read: its guarded spans, its words in time order and their starts, its longest
# word, and its dialogue stretches
_Read = tuple[
    list[amounts.Guard], list[dict[str, Any]], list[float], float, list[tuple[float, float]]
]


@dataclass
class Entry:
    """One place a clip edge can be cut: the cut (None: the edge as it is) and the planned seconds
    it takes off the edit, ``measured`` once a plan gave them."""

    give: float
    cut: amounts.Cut | None = None
    measured: bool = False


@dataclass
class Menu:
    """The places one clip edge (``key``) can be cut, the edge as it is first."""

    key: Key
    entries: list[Entry]

    @property
    def most(self) -> float:
        return max(e.give for e in self.entries)


@dataclass(frozen=True)
class _Pair:
    """One choice of a clip: its end's entry and its start's, and the seconds they give."""

    give: float
    end: Entry
    start: Entry


@dataclass(frozen=True)
class _Item:
    """A clip as one item of the subset sum: its row index and its pairs (:func:`_pairs`)."""

    i: int
    entries: list[_Pair]

    @property
    def most(self) -> float:
        return max(p.give for p in self.entries)


@dataclass(frozen=True)
class _Near:
    """What decides where a clip's cuts land: the dialogue stretches and events around it (with
    their breaths, :func:`amounts.guards`), its words, the found words, and the dialogue stretches
    it plays whole."""

    held: list[amounts.Guard]
    talk: amounts.Talk
    hits: list[float]
    whole: list[tuple[float, float]]


class _Sources:
    """The words and spans of each source, read once, and sliced around a clip so each snap
    looks only at what can reach it: a cut lands at most :data:`amounts.RANGE_SNAP_S` from where
    it is asked, and a landing outside the clip is no cut."""

    def __init__(self, planner: Planner | None, words: Sequence[tuple[str, float]]) -> None:
        self.planner, self.words = planner, words
        self._read: dict[str, _Read] = {}

    def _of(self, source: str) -> _Read:
        if source not in self._read:
            kept = self.planner.protected(source) if self.planner is not None else []
            said = self.planner.words(source) if self.planner is not None else []
            said = sorted(said, key=lambda w: float(w["start"]))
            # speech that runs on is cut at its pauses: only dialogue and events are kept whole
            spans = [s for s in kept if s[2] != "utterance"]
            longest = max((float(w["end"]) - float(w["start"]) for w in said), default=0.0)
            self._read[source] = (
                amounts.guards(spans),
                said,
                [float(w["start"]) for w in said],
                longest,
                [(s, e) for s, e, kind in spans if kind == "dialogue"],
            )
        return self._read[source]

    def dialogue(self, source: str) -> list[tuple[float, float]]:
        """The dialogue stretches of ``source``."""
        return self._of(source)[4]

    def near(self, source: str, start: float, end: float) -> _Near:
        """What decides the cuts of a clip planned from ``start`` to ``end`` of ``source``."""
        guards, said, starts, longest, dialogue = self._of(source)
        lo, hi = start - NEAR_S, end + NEAR_S
        i = bisect.bisect_left(starts, lo - longest)
        j = bisect.bisect_right(starts, hi)
        words = [w for w in said[i:j] if float(w["end"]) > lo]
        return _Near(
            held=[g for g in guards if g[1] > lo and g[0] < hi],
            talk=amounts.Talk.of(words),
            hits=[t for s, t in self.words if s == source and lo < t < hi],
            whole=[(s, e) for s, e in dialogue if s >= start - 1e-3 and e <= end + 1e-3],
        )


@dataclass(frozen=True)
class _Clip:
    """A clip the cut may shorten: its row index, planned edges, its row's own edges (``raw``)
    and planned length, the most it can give (down to :data:`MIN_EXPORT_S`), its free head and
    tail (none at an edge that may not move) and the edges that may move."""

    i: int
    start: float
    end: float
    raw: tuple[float, float]
    size: float
    most: float
    head: float
    tail: float
    free: tuple[str, ...]
    near: _Near
    exact: bool = False
    pauses: bool = False  # a cut may also go to any pause between words as it is
    within: tuple[float, float] | None = None  # where its cuts may land, when bounded

    def place(self, t: float, side: str) -> amounts.Cut:
        """The cut of the clip's ``side`` asked at ``t``, as a shorten places it: snapped
        (:func:`amounts.snap`), then out of a dialogue stretch or event it falls in to the side
        that keeps it in the clip, off a word (#1692); exactly at ``t`` when ``exact``."""
        if self.exact:
            return amounts.Cut(t, t, exact=True)
        near = self.near
        c = amounts.snap(t, near.held, near.hits, near.talk)
        held = amounts.inside(c.t, near.held)
        if held is None:
            return c
        first = side == "start"
        at = amounts.off_word(held[0] if first else held[1], near.talk, before=first)
        return replace(c, t=at, kinds=held[2])

    def why(self, c: amounts.Cut) -> amounts.Cut:
        """``c`` with why it sits where it does, as :func:`amounts.snap` tells it: at a pause
        (one where a sentence ends, or before the speech starts) when it is in one."""
        if c.why or c.kinds or c.exact:
            return c
        for a, b, ends in self.near.talk.gaps:
            if a - EPS <= c.t <= b + EPS:
                why = "at a pause between words"
                if ends:
                    why = "to end a sentence" if math.isfinite(a) else "before the speech starts"
                return replace(c, why=why)
        return c

    def gives(self, t: float, side: str) -> float:
        """The planned seconds a cut of ``side`` at ``t`` takes off the edit."""
        return t - self.start if side == "start" else self.end - t

    def drops(self, t: float, side: str) -> bool:
        """Whether a cut of ``side`` at ``t`` leaves out of the clip a dialogue stretch it plays
        whole."""
        if side == "start":
            return any(t > s + 1e-3 for s, _e in self.near.whole)
        return any(t < e - 1e-3 for _s, e in self.near.whole)

    def keeps(self, t: float, side: str) -> bool:
        """Whether a cut of ``side`` at ``t`` leaves the row a clip with its other own edge (which
        may lie inside the planned one; an exact cut keeps the planned one, as the row is made
        exact at its planned edges) and lands ``within`` its bound."""
        if self.within is not None and not (self.within[0] - 1e-6 <= t <= self.within[1] + 1e-6):
            return False
        a, b = (self.start, self.end) if self.exact else self.raw
        if side == "start":
            return not too_short(t, b)
        return not too_short(a, t)

    def asked(self, side: str, give: float) -> float:
        """Where a cut of ``side`` that gives ``give`` planned seconds is asked."""
        return self.start + give if side == "start" else self.end - give

    def split(self, x: float) -> dict[str, float]:
        """``x`` planned seconds off the clip by edge, as an even shorten takes them: its free
        tail first, then its free head, then speech from its end (from its start when its end
        may not move)."""
        off_end = min(x, self.tail)
        off_start = min(x - off_end, self.head)
        speech = x - off_end - off_start
        if "end" in self.free:
            off_end += speech
        else:
            off_start += speech
        return {"start": off_start, "end": off_end}


def _shared(
    rows: Sequence[dict[str, Any]],
    edges: Mapping[str, tuple[float, float]] | None,
    sources: _Sources,
) -> dict[int, list[tuple[float, float, int]]]:
    """For each row of ``rows`` (by index), its parts of the dialogue stretches it shares with a
    touching row of its source (as planned, ``edges``): ``(start, end, the other row)`` for each
    stretch that runs across the edge of the two and that neither plays whole."""
    spans = amounts.edit_map(rows, edges)
    by_source: dict[str, list[tuple[float, float, int]]] = {}
    for i, row in enumerate(rows):
        if spans[i][1] - spans[i][0] > 0:
            a, b = (edges or {}).get(row["id"], (row["start"], row["end"]))
            by_source.setdefault(row["source"], []).append((a, b, i))
    out: dict[int, list[tuple[float, float, int]]] = {}
    for source, placed in by_source.items():
        dialogue = sources.dialogue(source)
        placed.sort()
        for k, (a1, b1, i) in enumerate(placed):
            for a2, b2, j in placed[k + 1 :]:
                if a2 > b1 + 1e-3:  # starts after this one ends: no later one touches it
                    break
                for s, e in dialogue:
                    across = s < min(b1, b2) + 1e-3 and e > max(a1, a2) - 1e-3
                    if not across or (s >= a1 - 1e-3 and e <= b1 + 1e-3):
                        continue  # not at their edge, or played whole by the first
                    if s >= a2 - 1e-3 and e <= b2 + 1e-3:
                        continue  # played whole by the second
                    if s < b1 and e > a1:
                        out.setdefault(i, []).append((max(s, a1), min(e, b1), j))
                    if s < b2 and e > a2:
                        out.setdefault(j, []).append((max(s, a2), min(e, b2), i))
    return out


def joined(
    rows: Sequence[dict[str, Any]],
    edges: Mapping[str, tuple[float, float]] | None,
    planner: Planner | None,
) -> list[tuple[str, ...]]:
    """The ids of the rows of ``rows`` that share a dialogue stretch across their touching edges
    (:func:`_shared`), each group in edit order: a fit removes or keeps such rows together."""
    shared = _shared(rows, edges, _Sources(planner, ()))
    parent = list(range(len(rows)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, parts in shared.items():
        for _s, _e, j in parts:
            parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in shared:
        groups.setdefault(root(i), []).append(i)
    return [tuple(rows[i]["id"] for i in sorted(g)) for g in groups.values() if len(g) > 1]


def _clips(
    rows: Sequence[dict[str, Any]],
    edges: Mapping[str, tuple[float, float]] | None,
    sources: _Sources,
    pinned: Pinned,
    exact: bool = False,
    pauses: bool = False,
    within: Mapping[str, tuple[float, float]] | None = None,
) -> list[_Clip]:
    """The clips of ``rows`` a cut may shorten, in edit order: not exact, played, with an edge
    that may move; their parts of a dialogue stretch shared with a touching clip are kept as a
    stretch they play whole. ``exact``: the cuts go where they are asked; ``pauses``: also to
    any pause between words, not snapped; ``within``: by row id, where its cuts may land."""
    spans = amounts.edit_map(rows, edges)
    shared = _shared(rows, edges, sources)
    out: list[_Clip] = []
    for i, row in enumerate(rows):
        size = spans[i][1] - spans[i][0]
        free = tuple(side for side in ("start", "end") if not pinned(row, side))
        if row.get("exact") or size <= 0 or not free:
            continue
        start, end = (edges or {}).get(row["id"], (row["start"], row["end"]))
        near = sources.near(row["source"], start, end)
        if i in shared:
            near = replace(near, whole=[*near.whole, *((s, e) for s, e, _j in shared[i])])
        most = max(0.0, min(size, end - start) - MIN_EXPORT_S)
        head, tail = amounts.free_room(near.talk, start, end, near.held)
        head = min(head, most) if "start" in free else 0.0
        tail = min(tail, most) if "end" in free else 0.0
        raw = (float(row["start"]), float(row["end"]))
        bound = (within or {}).get(row["id"])
        out.append(
            _Clip(i, start, end, raw, size, most, head, tail, free, near, exact, pauses, bound)
        )
    return out


def _points(clip: _Clip) -> list[float]:
    """Where a cut of ``clip`` can be asked so that every place the cut rule can put it is met:
    either side of each gap between words, steps inside a long silence, the sides and middle of
    each dialogue stretch and event, the found words, steps through the free head and tail and
    their far ends."""
    a0, b0, near = clip.start, clip.end, clip.near
    out: set[float] = set()

    def add(t: float) -> None:
        if a0 < t < b0:
            out.add(round(t, 4))

    for a, b, _ends in near.talk.gaps:
        inset = min(2 * EPS, (b - a) / 2) if math.isfinite(b - a) else 2 * EPS
        for t in (a + inset, b - inset):
            if math.isfinite(t):
                add(t)
        lo, hi = max(a, a0), min(b, b0)
        if b - a >= CHAIN_GAP_S:
            t = lo + GAP_STEP
            while t < hi:
                add(t)
                t += GAP_STEP
    for g0, g1, _kinds in near.held:
        for t in (g0 - 1e-3, g1 + 1e-3, (g0 + g1) / 2):
            add(t)
    for t in near.hits:
        add(t)
    add(a0 + clip.head)  # the shortest cut of the free head and of the free tail
    add(b0 - clip.tail)
    if clip.exact:  # a cut anywhere: steps through the clip
        for k in range(1, int((b0 - a0) / EXACT_STEP) + 1):
            add(a0 + k * EXACT_STEP)
    k = 1
    while k * FREE_STEP < max(clip.head, clip.tail):
        if k * FREE_STEP < clip.head:
            add(a0 + k * FREE_STEP)
        if k * FREE_STEP < clip.tail:
            add(b0 - k * FREE_STEP)
        k += 1
    return sorted(out)


def _entry(clip: _Clip, side: str, t: float) -> Entry | None:
    """The entry of ``clip``'s ``side`` for a cut asked at ``t``, as the cut rule places it;
    None when it cuts nothing, more than the clip has, leaves no clip, leaves out a dialogue
    stretch the clip plays whole or lands in a word or a span (not for an exact cut)."""
    c = clip.place(t, side)
    give = clip.gives(c.t, side)
    if give <= 1e-3 or give > clip.most + 1e-6 or not clip.keeps(c.t, side):
        return None
    if clip.exact:
        return Entry(give, c)
    if clip.drops(c.t, side):
        return None
    if clip.near.talk.in_word(c.t):  # a pause between words that a longer word covers
        return None
    if amounts.inside(c.t, clip.near.held) is not None:  # off a word, into a guard
        return None
    return Entry(give, c)


def _pauses(clip: _Clip) -> list[amounts.Cut]:
    """Cuts at each pause between the words of ``clip`` as it is, off the words on either side
    (``clip.pauses``: a shorten from the start or end cuts there too, not only where the snap
    goes); none in a dialogue stretch or an event."""
    out: list[amounts.Cut] = []
    for a, b, _ends in clip.near.talk.gaps if clip.pauses and not clip.exact else ():
        inset = min(2 * EPS, (b - a) / 2) if math.isfinite(b - a) else 2 * EPS
        for t in (a + inset, b - inset):
            if clip.start < t < clip.end and amounts.inside(t, clip.near.held) is None:
                out.append(clip.why(amounts.Cut(t, t)))
    return out


def _menus(clip: _Clip) -> list[Menu]:
    """A menu for each edge of ``clip`` that may move and has a place to cut (main's cut rule
    places a clip's start and its end each on its own)."""
    points = _points(clip)
    pauses = _pauses(clip)
    out: list[Menu] = []
    for side in SIDES:
        if side not in clip.free:
            continue
        entries, seen = [Entry(0.0)], set()
        for t in points:
            e = _entry(clip, side, t)
            if e is None or e.cut is None or round(e.cut.t, 3) in seen:
                continue
            seen.add(round(e.cut.t, 3))
            entries.append(e)
        for c in pauses:
            give = clip.gives(c.t, side)
            if round(c.t, 3) in seen or give <= 1e-3 or give > clip.most + 1e-6:
                continue
            if not clip.keeps(c.t, side) or clip.drops(c.t, side) or clip.near.talk.in_word(c.t):
                continue
            seen.add(round(c.t, 3))
            entries.append(Entry(give, c))
        if len(entries) > 1:
            out.append(Menu((clip.i, side), sorted(entries, key=lambda e: e.give)))
    return out


def _aimed(clip: _Clip, menus: dict[Key, Menu], aims: Mapping[Key, float]) -> None:
    """Add to the menus of ``clip`` (made one where an edge has none) the cut each edge's share
    (``aims``) asks for, where the cut rule allows it."""
    for side in SIDES:
        key = (clip.i, side)
        x = aims.get(key, 0.0)
        if side not in clip.free or x <= 1e-3:
            continue
        e = _entry(clip, side, clip.asked(side, x))
        menu = menus.setdefault(key, Menu(key, [Entry(0.0)]))
        if (
            e is not None
            and e.cut is not None
            and all(m.cut is None or abs(m.cut.t - e.cut.t) > 5e-4 for m in menu.entries)
        ):
            menu.entries = sorted([*menu.entries, e], key=lambda m: m.give)
    for side in SIDES:
        if (clip.i, side) in menus and len(menus[(clip.i, side)].entries) < 2:
            del menus[(clip.i, side)]


def shares(clips: Sequence[_Clip], amount: float) -> dict[Key, float]:
    """The planned seconds of ``amount`` each clip edge gives, as an even shorten shares them:
    the clips' free room first, in proportion; past it the rest of each clip, in proportion; each
    clip's part by :meth:`_Clip.split`."""
    free = {c.i: min(c.head + c.tail, c.most) for c in clips}
    rest = {c.i: c.most - free[c.i] for c in clips}
    f_all, r_all = sum(free.values()), sum(rest.values())
    out: dict[Key, float] = {}
    for c in clips:
        if amount <= f_all:
            x = max(0.0, amount) * free[c.i] / f_all if f_all > 0 else 0.0
        else:
            more = min(amount - f_all, r_all)
            x = free[c.i] + (more * rest[c.i] / r_all if r_all > 0 and more > 0 else 0.0)
        for side, part in c.split(x).items():
            if side in c.free:
                out[(c.i, side)] = part
    return out


def _targets(
    clips: Sequence[_Clip], menus: Mapping[Key, Menu], amount: float
) -> tuple[list[Key], dict[Key, float]]:
    """The edges in the order they take their share (edit order, each clip's end first) and what
    each aims to give of ``amount``: its share (:func:`shares`) and what an edge before it could
    not give, up to the most its menu gives; then what is still missing from the edges with room
    left, in order."""
    want = shares(clips, amount)
    order = [(c.i, side) for c in clips for side in SIDES if side in c.free]
    out: dict[Key, float] = {}
    owed = 0.0
    for key in order:
        x = want.get(key, 0.0) + owed
        out[key] = min(x, menus[key].most) if key in menus else 0.0
        owed = x - out[key]
    for key in order:
        if owed <= 1e-9:
            break
        if key in menus:
            more = min(owed, menus[key].most - out[key])
            out[key] += more
            owed -= more
    return [k for k in order if k in menus], out


def _pairs(clip: _Clip, menus: Mapping[Key, Menu], aims: Mapping[Key, float]) -> _Item | None:
    """``clip`` as one item: each pair of an entry of its end's menu and one of its start's (the
    edge as it is when it has none) that gives at most what the clip has and leaves it a clip;
    of pairs that give the same (to :data:`Q`), the one nearest each edge's share (``aims``).
    None when no pair cuts anything."""
    none = [Entry(0.0)]
    ends = menus[(clip.i, "end")].entries if (clip.i, "end") in menus else none
    starts = menus[(clip.i, "start")].entries if (clip.i, "start") in menus else none
    aim_e, aim_s = aims.get((clip.i, "end"), 0.0), aims.get((clip.i, "start"), 0.0)
    best: dict[int, tuple[float, _Pair]] = {}
    for e in ends:
        for st in starts:
            give = e.give + st.give
            if give > clip.most + 1e-6:
                continue
            if e.cut is not None and st.cut is not None and too_short(st.cut.t, e.cut.t):
                continue  # the two cuts meet or cross
            b, off = round(give / Q), abs(e.give - aim_e) + abs(st.give - aim_s)
            if b not in best or off < best[b][0]:
                best[b] = (off, _Pair(give, e, st))
    if len(best) < 2:
        return None
    return _Item(clip.i, sorted((p for _off, p in best.values()), key=lambda p: p.give))


def _reach(items: Sequence[_Item], top: int) -> list[int]:
    """Bitsets of the amounts each tail of ``items`` can give (bit k: k * Q seconds, up to bit
    ``top``): item k for ``items[k:]``."""
    mask = (1 << (top + 1)) - 1
    reach = [0] * len(items) + [1]
    for k in range(len(items) - 1, -1, -1):
        after, r = reach[k + 1], 0
        for g in {round(p.give / Q) for p in items[k].entries}:
            r |= after << g
        reach[k] = r & mask
    return reach


def _nearest(bits: int, lo: int, hi: int, aim: int) -> int | None:
    """The set bit of ``bits`` in ``lo``..``hi`` nearest ``aim`` (of two as near, the lower)."""
    if hi < lo:
        return None
    aim = min(max(aim, lo), hi)
    below = (bits & ((1 << (aim + 1)) - 1)) >> lo
    down = lo + below.bit_length() - 1 if below else None
    above = (bits >> aim) & ((1 << (hi - aim + 1)) - 1)
    up = aim + (above & -above).bit_length() - 1 if above else None
    if down is None or up is None:
        return down if up is None else up
    return down if aim - down <= up - aim else up


def _choose(
    items: Sequence[_Item], reach: Sequence[int], s: int, aims: Mapping[Key, float]
) -> dict[Key, Entry]:
    """An entry per clip edge, giving ``s`` bits in all: in order, each clip's pair nearest its
    aim (its edges' shares and what the clips before it gave short of theirs) that leaves an
    amount the clips after it can give."""
    out: dict[Key, Entry] = {}
    owed = 0.0
    for k, item in enumerate(items):
        aim = aims.get((item.i, "end"), 0.0) + aims.get((item.i, "start"), 0.0) + owed
        able = [
            p
            for p in item.entries
            if (g := round(p.give / Q)) <= s and (reach[k + 1] >> (s - g)) & 1
        ]
        pick = min(able, key=lambda p: (abs(p.give - aim), p.give))
        out[(item.i, "end")], out[(item.i, "start")] = pick.end, pick.start
        owed = aim - pick.give
        s -= round(pick.give / Q)
    return out


@dataclass
class Made[T]:
    """One cut :func:`shorten` made: the rows, their planned length, what ``cut`` said of it and
    whether the plan disagreed with the arithmetic (``missed``)."""

    out: list[dict[str, Any]]
    total: float
    info: T
    missed: bool = False


def shorten[T](
    rows: list[dict[str, Any]],
    planner: Planner | None,
    words: Sequence[tuple[str, float]],
    window: tuple[float, float],
    aim: float,
    cut: Callable[
        [Mapping[Key, amounts.Cut], Mapping[str, tuple[float, float]] | None],
        tuple[list[dict[str, Any]], T] | None,
    ],
    pinned: Pinned,
    exact: bool = False,
    aimed: bool = False,
    from_aim: bool = False,
    pauses: bool = False,
    within: Mapping[str, tuple[float, float]] | None = None,
) -> list[Made[T]]:
    """The cuts tried to bring ``rows`` to a planned length in ``window`` (low, high), near
    ``aim``: the last one in it when one lands there; else the closest that stays over it and
    the closest under it. ``cut`` makes the rows of the cuts chosen, by edge (with the rows'
    planned edges), or None when it may not; edges ``pinned`` stay. ``exact``: each cut where it
    is asked; ``aimed``: each edge may also take the cut its share asks for; ``from_aim``: the
    cuts are told as moved from where their share asked for them (else only where they land
    there); ``pauses``: a cut may also go to any pause between words as it is; ``within``: by row
    id, where its cuts may land (no entry past it is offered). Nothing when no clip can be cut."""
    low, high = window
    edges = planner.plan(rows) if planner is not None else None
    spans = amounts.edit_map(rows, edges)
    total = spans[-1][1] if spans else 0.0
    clips = _clips(rows, edges, _Sources(planner, words), pinned, exact, pauses, within)
    by_i = {c.i: c for c in clips}
    menus = {m.key: m for c in clips for m in _menus(c)}
    if not menus and not aimed:
        return []
    if aimed:  # each edge's own share, then what it takes of what others could not give
        for want in (shares(clips, total - aim), None):
            want = want if want is not None else _targets(clips, menus, total - aim)[1]
            for c in clips:
                _aimed(c, menus, want)
    if not menus:
        return []
    order, aims = _targets(clips, menus, total - aim)
    full = [menus[k] for k in order]
    cut_clips = [c for c in clips if any((c.i, side) in menus for side in SIDES)]
    tried: list[Made[T]] = []
    seen: set[tuple[tuple[Key, float], ...]] = set()

    def shown(key: Key, e: Entry) -> amounts.Cut:
        """The cut ``e`` as the line tells it: the edge's own share asked and snapped, when it
        lands there (a shorten's, ``aimed``: or the clip's whole share off that edge); else (a
        shorten's) moved from that share when it is near it (``from_aim``: always), and where
        it is, as no move, when it is not; an exact cut is where it is asked."""
        assert e.cut is not None
        clip, side = by_i[key[0]], key[1]
        at = clip.asked(side, aims[key])
        c = clip.place(at, side)
        if abs(c.t - e.cut.t) <= 1e-3:
            return c
        whole = min(clip.most, sum(aims.get((clip.i, s), 0.0) for s in SIDES))
        if aimed and not clip.exact and whole > 1e-3:
            c = clip.place(clip.asked(side, whole), side)
            if abs(c.t - e.cut.t) <= 1e-3:
                return c
        near = aims[key] > 1e-3 and abs(e.cut.t - at) <= amounts.RANGE_SNAP_S
        if not clip.exact and (from_aim or (aimed and near)):
            return clip.why(replace(e.cut, asked=at))
        return replace(e.cut, asked=e.cut.t)

    def build(chosen: dict[Key, Entry]) -> Made[T] | None:
        cuts = {k: e for k, e in chosen.items() if e.cut is not None}
        key = tuple(sorted((k, round(e.cut.t, 3)) for k, e in cuts.items() if e.cut is not None))
        if key in seen:
            return None
        seen.add(key)
        got = cut({k: shown(k, e) for k, e in cuts.items()}, edges)
        if got is None:
            return None
        out, info = got
        after = planner.plan(out) if planner is not None else None
        now = amounts.edit_map(out, after)
        made = Made(out, now[-1][1] if now else 0.0, info)
        made.missed = abs(made.total - (total - sum(e.give for e in cuts.values()))) > MISS_S
        if made.missed:  # a plan moved: what each clip gave, measured, on its larger cut
            _measure(rows, out, after, spans, cuts)
        tried.append(made)
        return made

    def inside(m: Made[T]) -> bool:
        return low - 1e-6 <= m.total <= high + 1e-6

    pad_s = min(len(cut_clips) * Q / 2, max(0.0, (high - low) / 4))  # the rounding of the sum
    lo_b = math.ceil(max(0.0, total - high + pad_s) / Q)
    hi_b = math.floor((total - low - pad_s) / Q)
    aim_b = round((total - aim) / Q)

    def items(width: float) -> list[_Item]:
        """The clips as items, each edge's entries up to ``width`` past its share (with what a
        plan measured)."""
        edges_now = {
            m.key: m
            if width == math.inf
            else replace(m, entries=[e for e in m.entries if e.give <= aims[m.key] + width])
            for m in full
        }
        made = (_pairs(c, edges_now, aims) for c in cut_clips)
        return [x for x in made if x is not None]

    for width in WIDTHS:
        # first each edge near its share, then further from it, then all it can give
        for _round in range(1 + REPAIRS):
            now = items(width)
            if not now:
                break
            reach = _reach(now, hi_b)
            s = _nearest(reach[0], lo_b, hi_b, aim_b)
            if s is not None and s > 0:
                made = build(_choose(now, reach, s, aims))
                if made is None or inside(made) or not made.missed:
                    break
                continue  # a plan disagreed with the arithmetic: choose again with what it gave
            if width != math.inf:
                break
            # nothing lands: the closest that cuts less (stays over) and the closest that cuts more
            top = round(sum(m.most for m in now) / Q)
            reach = _reach(now, top)
            ends = (_nearest(reach[0], 1, lo_b - 1, lo_b), _nearest(reach[0], hi_b + 1, top, hi_b))
            picks = [_choose(now, reach, s2, aims) for s2 in ends if s2 is not None and s2 > 0]
            made_all = [build(chosen) for chosen in picks]  # chosen before either corrects a give
            if not any(m is not None and m.missed for m in made_all):
                break
        if any(inside(m) for m in tried):
            break
    return tried


def _measure(
    rows: Sequence[dict[str, Any]],
    out: Sequence[dict[str, Any]],
    after: Mapping[str, tuple[float, float]] | None,
    spans: Sequence[tuple[float, float]],
    cuts: Mapping[Key, Entry],
) -> None:
    """Put what each clip of ``rows`` gave as ``out`` is planned (``after``) on a cut, as
    measured, where it differs from the entries' seconds: a cut clip's on its larger cut; an
    uncut clip's (its planned edge follows a neighbour's cut) on the neighbour's cut next to it,
    else on the larger cut of either neighbour, else on the largest cut."""
    kept = {r["id"]: r for r in out}
    offs: dict[int, float] = {}
    for i, row in enumerate(rows):
        new = kept.get(row["id"])
        if new is None:
            continue
        s, e = (after or {}).get(row["id"], (new["start"], new["end"]))
        got = spans[i][1] - spans[i][0] - max(0.0, e - s)
        off = got - sum(x.give for (j, _side), x in cuts.items() if j == i)
        if abs(off) > 0.01:
            offs[i] = off
    for i, off in offs.items():
        mine = [x for (j, _side), x in cuts.items() if j == i]
        nearby = [cuts[k] for k in ((i + 1, "start"), (i - 1, "end")) if k in cuts]
        around = [x for (j, _side), x in cuts.items() if j in (i - 1, i + 1)]
        to = max(mine or nearby or around or list(cuts.values()), key=lambda x: x.give)
        to.give, to.measured = max(0.0, to.give + off), True


def each[T](
    rows: list[dict[str, Any]],
    planner: Planner | None,
    words: Sequence[tuple[str, float]],
    asks: Mapping[int, float],
    cut: Callable[
        [Mapping[Key, amounts.Cut], Mapping[str, tuple[float, float]] | None],
        tuple[list[dict[str, Any]], T] | None,
    ],
    pinned: Pinned,
    exact: bool = False,
) -> Made[T] | None:
    """Each clip of ``asks`` (by row index) cut by its own planned seconds, never another
    clip's (a shorten from each clip, or to a length): of its pairs of an end and a start cut
    (:func:`_pairs`, which hold the cut each edge's share asks for, :meth:`_Clip.split`), the one
    that gives nearest its seconds and no more than them and their tolerance
    (:func:`amounts.tolerance`); a clip with none keeps its edges. ``cut`` makes the rows, as
    for :func:`shorten`. One plan checks: a clip whose planned seconds differ from its pair's is
    measured onto its larger cut and chooses again, at most :data:`REPAIRS` times; the try
    whose clips came nearest their seconds is kept. None when no clip can be cut."""
    edges = planner.plan(rows) if planner is not None else None
    spans = amounts.edit_map(rows, edges)
    found = _clips(rows, edges, _Sources(planner, words), pinned, exact)
    clips = [c for c in found if c.i in asks]
    menus = {m.key: m for c in clips for m in _menus(c)}
    aims: dict[Key, float] = {}
    for c in clips:
        part = c.split(min(asks[c.i], c.most))
        aims |= {(c.i, side): x for side, x in part.items() if side in c.free}
        _aimed(c, menus, aims)
    by_i = {c.i: c for c in clips}

    def shown(key: Key, e: Entry) -> amounts.Cut:
        """The cut ``e`` as the line tells it: asked at the edge's share, or at the clip's whole
        seconds off that edge, when the cut rule places it there; else moved from its share when
        near it (not an exact one), and as no move when not (as :func:`shorten` tells it)."""
        assert e.cut is not None
        clip, side = by_i[key[0]], key[1]
        share = aims.get(key, 0.0)
        for x in (share, min(asks[clip.i], clip.most)):
            c = clip.place(clip.asked(side, x), side)
            if x > 1e-3 and abs(c.t - e.cut.t) <= 1e-3:
                return c
        at = clip.asked(side, share)
        if not clip.exact and share > 1e-3 and abs(e.cut.t - at) <= amounts.RANGE_SNAP_S:
            return clip.why(replace(e.cut, asked=at))
        return replace(e.cut, asked=e.cut.t)

    best: tuple[tuple[int, float], Made[T]] | None = None
    seen: set[tuple[tuple[Key, float], ...]] = set()
    for _round in range(1 + REPAIRS):
        chosen: dict[Key, Entry] = {}
        picked: dict[int, _Pair] = {}
        for c in clips:
            item = _pairs(c, menus, aims)
            if item is None:
                continue
            x = asks[c.i]
            able = [p for p in item.entries if p.give <= x + amounts.tolerance(x) + 1e-6]
            pick = min(able, key=lambda p: (abs(p.give - x), p.give))
            picked[c.i] = pick
            chosen[(c.i, "end")], chosen[(c.i, "start")] = pick.end, pick.start
        cuts = {k: e for k, e in chosen.items() if e.cut is not None}
        key = tuple(sorted((k, round(e.cut.t, 3)) for k, e in cuts.items() if e.cut is not None))
        if not cuts or key in seen:
            break
        seen.add(key)
        got = cut({k: shown(k, e) for k, e in cuts.items()}, edges)
        if got is None:
            break
        out, info = got
        after = planner.plan(out) if planner is not None else None
        now = amounts.edit_map(out, after)
        made = Made(out, now[-1][1] if now else 0.0, info)
        kept = {r["id"]: r for r in out}
        off_by = 0.0
        short = 0
        for c in clips:
            new = kept.get(rows[c.i]["id"])
            if new is None:
                continue
            a, b = (after or {}).get(new["id"], (new["start"], new["end"]))
            lost = spans[c.i][1] - spans[c.i][0] - max(0.0, b - a)
            x = asks[c.i]
            short += abs(lost - x) > amounts.tolerance(x)
            off_by += abs(lost - x)
            mine = [e for (j, _side), e in cuts.items() if j == c.i]
            pair = picked.get(c.i)
            off = lost - (pair.give if pair is not None else 0.0)
            if mine and abs(off) > MISS_S:  # a plan moved: on its larger cut, measured
                to = max(mine, key=lambda e: e.give)
                to.give, to.measured = max(0.0, to.give + off), True
                made.missed = True
        if best is None or (short, off_by) < best[0]:
            best = ((short, off_by), made)
        if not made.missed:
            break
    return best[1] if best is not None else None


def room(
    rows: list[dict[str, Any]],
    planner: Planner | None,
    words: Sequence[tuple[str, float]],
    pinned: Pinned,
    exact: bool = False,
) -> float:
    """The planned seconds the clips of ``rows`` with an edge that may move (not ``pinned``) can
    give at most, each down to :data:`MIN_EXPORT_S`."""
    edges = planner.plan(rows) if planner is not None else None
    return sum(c.most for c in _clips(rows, edges, _Sources(planner, words), pinned, exact))


@dataclass
class Blocked:
    """What keeps clips from giving more: the kinds of spans in the way (``dialogue``,
    ``event``), speech (no pause near enough) and clips with less than
    :data:`amounts.TOLERANCE_S` left to give (``shortest``)."""

    kinds: set[str] = field(default_factory=set)
    talk: bool = False
    shortest: bool = False


def blocked(
    rows: list[dict[str, Any]],
    planner: Planner | None,
    words: Sequence[tuple[str, float]],
    missing: float,
    pinned: Pinned,
) -> Blocked:
    """What keeps the clips of ``rows`` from giving ``missing`` planned seconds more: each edge
    that may move (not ``pinned``) is asked for its share of them (:func:`shares`), and each clip
    for :data:`amounts.RANGE_SNAP_S` and :data:`amounts.TOLERANCE_S` (as far as a cut moves to a
    pause, and the least that counts), shared out the same way. A cut the cut rule moves back by
    more than :data:`amounts.TOLERANCE_S` was held by the span it was moved out of, else by speech;
    one that would leave out a dialogue stretch the clip plays whole, by that stretch (#1768,
    #1805). A clip with less than :data:`amounts.TOLERANCE_S` left to give is at its shortest."""
    edges = planner.plan(rows) if planner is not None else None
    clips = _clips(rows, edges, _Sources(planner, words), pinned)
    found = Blocked(shortest=any(c.most < amounts.TOLERANCE_S for c in clips))
    asks = [shares(clips, missing)]
    for most in (amounts.RANGE_SNAP_S, amounts.TOLERANCE_S):
        asks.append(
            {(c.i, side): x for c in clips for side, x in c.split(min(c.most, most)).items()}
        )
    by_i = {c.i: c for c in clips}
    for ask in asks:
        for (i, side), x in ask.items():
            clip = by_i[i]
            x = min(x, clip.most)
            if x <= 1e-3 or side not in clip.free:
                continue
            c = clip.place(clip.asked(side, x), side)
            give = clip.gives(c.t, side)
            if give > 1e-3 and clip.drops(c.t, side):
                found.kinds.add("dialogue")
            elif give < x - amounts.TOLERANCE_S:  # held back
                if c.kinds:
                    found.kinds.update(c.kinds)
                elif c.why:
                    found.talk = True
    return found
