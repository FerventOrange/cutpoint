"""The snap op (:func:`_snap`): the cuts of the clips moved to sentence ends
(:func:`sentence_gaps`), and the sizes it takes (:data:`SNAP_MAX_MOVE_S`, :data:`SNAP_MOVE_BOUNDS`).
Not the trim's phrase-end hook (``snap`` of :func:`cutpoint.assistant.ops.apply_ops`): that one
moves a lengthened end to the end of the phrase it lands in.

A sentence ends after a word whose text ends in :data:`SENTENCE_STOPS` (closing quotes and
brackets after the mark count too), and in the silence before the first word and after the last.
A source whose words have no such mark at all ends a sentence at each pause of at least
:data:`SENTENCE_PAUSE_S` instead. :data:`cutpoint.assistant.amounts.SENTENCE_ENDS` (the range
ops' sentence ends) is not changed.

Every name here that callers use is importable from :mod:`cutpoint.assistant.ops` too.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from cutpoint.assistant import amounts
from cutpoint.assistant.ops.length import MAX_GROW_S, end_room
from cutpoint.assistant.ops.ranges import OpsError, _amount, _number, _Places
from cutpoint.boundaries import EPS, SpeechSettings
from cutpoint.clips import too_short

if TYPE_CHECKING:
    from cutpoint.assistant.ops import Planner, StickyEdge

# a word ending so ends a sentence: the range ops' marks and the full-width CJK ones
SENTENCE_STOPS = (*amounts.SENTENCE_ENDS, "。", "！", "？")  # noqa: RUF001
_CLOSERS = "\"')]»”’」』"  # noqa: RUF001 - after a sentence's mark: "Go." or 「行。」
SENTENCE_PAUSE_S = 0.7  # in a source without any mark, a pause this long ends a sentence
SNAP_TO = ("sentence_end",)  # where a snap op moves the cuts, the default first
SNAP_EDGES = ("both", "end", "start")  # which edges of each clip it moves, the default first
SNAP_DIRECTIONS = ("nearest", "later", "earlier")  # which way, the default first
SNAP_MAX_MOVE_S = 8.0  # a snap moves a cut at most this far ...
SNAP_MOVE_BOUNDS = (0.5, MAX_GROW_S)  # ... which it takes as max_move within these bounds
_SPEECH = SpeechSettings()  # the breath kept after a sentence and the lead breath before one

Gap = tuple[float, float]  # (last word end, next word start), source seconds


def _stops(word: Mapping[str, Any]) -> bool:
    text = str(word.get("word") or "").strip().rstrip(_CLOSERS)
    return text.endswith(SENTENCE_STOPS)


def sentence_gaps(words: Iterable[Mapping[str, Any]]) -> list[Gap]:
    """The gaps between ``words`` (``word``, ``start``, ``end``) where a sentence ends, in time
    order: after a word ending in :data:`SENTENCE_STOPS`, or, when no word does, at a pause of at
    least :data:`SENTENCE_PAUSE_S`; the silence before the first word (from ``-inf``) and after
    the last (to ``inf``) too. A gap after a word a longer earlier one covers is no pause. []
    without words."""
    said = sorted(words, key=lambda w: float(w["start"]))
    if not said:
        return []
    marked = any(_stops(w) for w in said)
    gaps: list[Gap] = [(-math.inf, float(said[0]["start"]))]
    last: Mapping[str, Any] | None = None  # the word that ends last so far
    for nxt in said:
        if last is not None:
            a, b = float(last["end"]), float(nxt["start"])
            if b >= a and (_stops(last) if marked else b - a >= SENTENCE_PAUSE_S):
                gaps.append((a, b))
        if last is None or float(nxt["end"]) >= float(last["end"]):
            last = nxt
    gaps.append((max(float(w["end"]) for w in said), math.inf))
    return gaps


def _choice(op: dict[str, Any], key: str, values: tuple[str, ...], where: str) -> str:
    v = op.get(key)
    if v is None:
        return values[0]
    if v not in values:
        raise OpsError(f"{where}: {key} must be one of {', '.join(values)}")
    return v


def _many(n: int, one: str, more: str) -> str:
    return one if n == 1 else more


def _snap_notes(counts: Mapping[str, int], reach: float, way: str) -> list[str]:
    """What a snap op left as it was, for the user (counts of edges and clips by why)."""
    n = counts
    out = []
    if n["already"]:
        out.append(f"{n['already']} already landed on one")
    if n["none"]:
        k = n["none"]
        out.append(
            f"{k} had none {way}within {reach:g} s and {_many(k, 'stays as it was', 'stay as they were')}"
        )
    if n["sticky"]:
        k = n["sticky"]
        out.append(f"{k} sticky edge{'s' * (k != 1)} left where {_many(k, 'it is', 'they are')}")
    if n["replanned"]:
        k = n["replanned"]
        out.append(
            f"{k} cut{'s' * (k != 1)} the export would move again left as "
            f"{_many(k, 'it was', 'they were')}"
        )
    for key, what in (
        ("exact", "exact clip"),
        ("bare", "clip without a transcript"),
        ("hidden", "clip the export drops"),
    ):
        if n[key]:
            k = n[key]
            word = what.replace("clip", "clips", 1) if k != 1 else what
            out.append(f"{k} {word} left as {_many(k, 'it is', 'they are')}")
    return out


def _snap(
    rows: list[dict[str, Any]],
    op: dict[str, Any],
    where: str,
    durations: Mapping[str, float | None],
    planner: Planner | None,
    name: Callable[[str], str],
    origin: Mapping[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], str, set[StickyEdge]]:
    """``(rows, line, moved)`` after a ``snap`` op (see :mod:`cutpoint.assistant.ops`): each
    planned edge of the plain clips ``ids`` (default: every clip) not at a sentence end moved to
    the nearest one within ``max_move`` seconds that way, sticky (``moved``, kept by
    :func:`_unstick`), and the user's line on it. ``origin``: the rows before the proposal (an
    end moves later within :func:`end_room`, a start earlier within :data:`MAX_GROW_S`). Nothing
    moved is an error that says why."""
    _choice(op, "to", SNAP_TO, where)
    side = _choice(op, "edges", SNAP_EDGES, where)
    direction = _choice(op, "direction", SNAP_DIRECTIONS, where)
    reach = _number(op, "max_move", where)
    reach = SNAP_MAX_MOVE_S if reach is None else reach
    lo, hi = SNAP_MOVE_BOUNDS
    if not lo <= reach <= hi:
        raise OpsError(f"{where}: max_move must be {lo:g} to {hi:g} seconds (got {reach:g})")
    ids = op.get("ids")
    if ids is None and isinstance(op.get("id"), str):  # one clip as "id", as tighten takes it
        ids = [op["id"]]
    if ids is not None:
        if not isinstance(ids, list) or not ids or not all(isinstance(x, str) for x in ids):
            raise OpsError(f"{where}: ids must be a list of moment ids in the sequence")
        unknown = [x for x in ids if all(r["id"] != x for r in rows)]
        if unknown:
            raise OpsError(f"{where}: not in the sequence: {', '.join(map(name, unknown))}")
    chosen = set(ids) if ids is not None else None
    planned = planner.plan(rows) if planner is not None else {}
    # measured from the planned edges, as the export cuts; moved ones are updated as they move
    spans = {r["id"]: planned.get(r["id"], (r["start"], r["end"])) for r in rows}
    hidden = [r for r in rows if spans[r["id"]][1] - spans[r["id"]][0] <= 0]
    places = _Places(planner, (), False)
    gaps_of: dict[str, list[Gap]] = {}
    kinds = ("already", "none", "sticky", "replanned", "exact", "bare", "hidden")
    counts: dict[str, int] = dict.fromkeys(kinds, 0)  # edges or clips left as they were, by why
    out = [dict(r) for r in rows]
    moves: list[tuple[int, str, float, float]] = []  # (row index, edge, planned, new)
    for i, row in enumerate(rows):
        if chosen is not None and row["id"] not in chosen:
            continue
        ps, pe = spans[row["id"]]
        if pe - ps <= 0:  # inside another clip: the export drops it
            counts["hidden"] += 1
            continue
        if row.get("exact"):  # cut where asked, a tightened piece too
            counts["exact"] += 1
            continue
        src = row["source"]
        if src not in gaps_of:
            gaps_of[src] = sentence_gaps(planner.words(src) if planner is not None else [])
        gaps = gaps_of[src]
        if not gaps:
            counts["bare"] += 1
            continue
        held = places.held(src)  # dialogue stretches and events, with their breaths
        duration = durations.get(src)
        limit = math.inf if duration is None else duration
        first = origin.get(row["id"]) or row
        ps, pe = max(0.0, ps), min(pe, limit)

        def drops(a: float, b: float, src: str = src, held: Sequence[amounts.Guard] = held) -> bool:
            """Whether cutting ``a``-``b`` off the clip drops (part of) a guarded span or a
            clip the export hides in it."""
            return any(g0 < b and g1 > a for g0, g1, _k in held) or any(
                h["source"] == src and h["start"] < b and h["end"] > a for h in hidden
            )

        def runs_into(a: float, b: float, rid: str = row["id"], src: str = src) -> bool:
            """Whether growing the clip over ``a``-``b`` reaches another clip of its source."""
            return any(
                r["id"] != rid
                and r["source"] == src
                and spans[r["id"]][1] > spans[r["id"]][0]
                and spans[r["id"]][0] < b
                and spans[r["id"]][1] > a
                for r in rows
            )

        for edge in ("end", "start") if side == "both" else (side,):
            at = pe if edge == "end" else ps
            if any(a - EPS <= at <= b + EPS for a, b in gaps):
                counts["already"] += 1
                continue
            if row.get(f"sticky_{edge}") is True:  # the user's (or an earlier op's) edge
                counts["sticky"] += 1
                continue
            found = []
            for a, b in gaps:
                if edge == "end":
                    if a == -math.inf:
                        continue
                    x = round(a + min(_SPEECH.breath, (b - a) / 2), 3)  # as the row keeps it
                    if too_short(ps, x) or too_short(out[i]["start"], x) or x > limit:
                        continue
                    if x < at and drops(x, at):
                        continue
                    later = x - float(row["end"]) > end_room(row, first, duration) + 1e-6
                    if x > at and (later or runs_into(at, x)):
                        continue
                else:
                    if b == math.inf:
                        continue
                    x = round(b - min(_SPEECH.lead_breath, (b - a) / 2), 3)
                    if x < 0 or too_short(x, pe) or too_short(x, out[i]["end"]):
                        continue
                    if x > at and drops(at, x):
                        continue
                    earlier = x < float(first["start"]) - MAX_GROW_S - 1e-6
                    if x < at and (earlier or runs_into(x, at)):
                        continue
                if abs(x - at) > reach + 1e-6 or amounts.inside(x, held) is not None:
                    continue
                if (direction == "later" and x < at) or (direction == "earlier" and x > at):
                    continue
                found.append(x)
            if not found:
                counts["none"] += 1
                continue
            x = min(found, key=lambda t: (abs(t - at), -t))  # a tie: the later one
            out[i][edge] = x
            out[i][f"sticky_{edge}"] = True  # as a drag: the export keeps it there
            moves.append((i, edge, at, x))
            ps, pe = (ps, x) if edge == "end" else (x, pe)
            spans[row["id"]] = (ps, pe)
    # an edge the export would still move (planning the rows together) goes back as it was
    while moves and planner is not None:
        plan = planner.plan(out)
        off = [m for m in moves if abs(plan[out[m[0]]["id"]][m[1] == "end"] - m[3]) > EPS]
        if not off:
            break
        for i, edge, _at, _x in off:
            out[i][edge] = rows[i][edge]
            out[i].pop(f"sticky_{edge}", None)
        moves = [m for m in moves if m not in off]
        counts["replanned"] += len(off)
    way = "" if direction == "nearest" else f"{direction} "
    notes = _snap_notes(counts, reach, way)
    if not moves:
        scope = "the clips" if chosen is None else "the clips named"
        if counts["none"]:
            larger = ", or give a larger max_move" if reach < hi else ""
            said = _snap_notes({**counts, "none": 0}, reach, way)
            raise OpsError(
                f"{where}: no sentence end {way}within {reach:g} s of a cut of {scope} that "
                "it can move to" + "".join(f"; {x}" for x in said) + f"; tell the user{larger}"
            )
        if counts["already"]:
            said = _snap_notes({**counts, "already": 0}, reach, way)
            raise OpsError(
                f"{where}: every cut of {scope} already lands at a sentence end"
                + "".join(f"; {x}" for x in said)
                + "; tell the user"
            )
        if counts["bare"] and not any(counts[k] for k in counts if k != "bare"):
            raise OpsError(
                f"{where}: {scope} have no transcript, so there is no sentence end to snap to; "
                "tell the user"
            )
        raise OpsError(
            f"{where}: no cut of {scope} to snap" + "".join(f"; {x}" for x in notes)
            + "; tell the user"
        )  # fmt: skip
    head = []
    for edge in ("end", "start"):
        mine = [m for m in moves if m[1] == edge]
        if mine:
            later = sum(m[3] > m[2] for m in mine)
            ways = [f"{k} {w}" for k, w in ((later, "later"), (len(mine) - later, "earlier")) if k]
            head.append(f"{len(mine)} clip {edge}{'s' * (len(mine) != 1)} ({', '.join(ways)})")
    n = len(moves)
    most = max(abs(m[3] - m[2]) for m in moves)
    line = (
        f"Snapped {n} cut{'s' * (n != 1)} to {_many(n, 'a sentence end', 'sentence ends')}: "
        f"{', '.join(head)}, moved {'up to ' * (n != 1)}{_amount(most)} s"
        + "".join(f"; {x}" for x in notes)
        + "."
    )
    moved = {(out[i]["source"], edge, round(float(x), 6)) for i, edge, _at, x in moves}
    return out, line, moved
