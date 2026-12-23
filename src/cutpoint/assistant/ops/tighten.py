"""The tighten op (:func:`_tighten`) and the sizes it takes (:data:`TIGHTEN_MODES`,
``DEAD_AIR_*``, ``MAX_PAUSE_*``, :data:`MIN_PIECE_S`), with the cuts that shrink the pauses of
one clip (:func:`_pause_cuts`) and the note on what the op left as it was (:func:`_tighten_notes`).

Moved out of ``ops`` unchanged; every name here that callers use is importable from
:mod:`cutpoint.assistant.ops` too. :func:`_tighten` reads its sizes here, so a test that changes
one patches it on ``ops.tighten``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from cutpoint.assistant import amounts
from cutpoint.assistant.ops.ranges import OpsError, _amount, _longer, _number, _Places, _range_row
from cutpoint.assistant.ops.walls import _pin_neighbours, _Pins
from cutpoint.boundaries import EPS, SpeechSettings

if TYPE_CHECKING:
    from cutpoint.assistant.ops import Planner

MIN_TIGHTEN_CUT_S = 0.2  # a tighten cut shorter than this is not made


def _pause_cuts(
    talk: amounts.Talk,
    held: Sequence[amounts.Guard],
    start: float,
    end: float,
    sizes: tuple[float, float, float],
    lead: float,
) -> tuple[list[tuple[float, float]], int, int]:
    """``(cuts, kept, pauses)``: ``(from, to)`` in source seconds of the cuts that shrink each pause between words inside
    ``start``-``end`` longer than ``most`` to ``keep`` (``sizes`` is ``(most, keep, piece)``):
    the breath after the word before and the lead breath before the next are kept; never in a
    ``held`` span (an event and its reaction, with its breaths). Cuts under
    :data:`MIN_TIGHTEN_CUT_S` are not made, and a piece left under ``piece`` keeps the cut next
    to it; ``kept`` is how many pauses over ``most`` that left without a cut and ``pauses`` how
    many pauses the cuts are in (one per silence, however many cuts it became, #1716)."""
    most, keep, piece = sizes
    cuts: list[tuple[float, float]] = []
    owner: list[int] = []  # the pause of each cut
    for n, (a, b, _ends) in enumerate(talk.gaps):
        if a <= start or b >= end or b - a <= most + EPS:
            continue  # the silence before or after the words of the clip is left as it is
        parts = [(a + keep - lead, b - lead)]
        for g0, g1, _kinds in held:
            parts = [
                q
                for p0, p1 in parts
                for q in ([(p0, p1)] if g1 <= p0 or g0 >= p1 else [(p0, g0), (g1, p1)])
            ]
        made = [(p0, p1) for p0, p1 in parts if p1 - p0 >= MIN_TIGHTEN_CUT_S]
        cuts += made
        owner += [n] * len(made)
    first = len(set(owner))
    while cuts:  # a piece too short keeps the cut next to it (the smaller one, inside a clip)
        bounds = [start, *(x for c in cuts for x in c), end]
        pieces = zip(bounds[::2], bounds[1::2], strict=True)
        short = [i for i, (p0, p1) in enumerate(pieces) if p1 - p0 < piece]
        if not short:
            break
        i = short[0]
        if i == 0:
            j = 0
        elif i == len(cuts):
            j = i - 1
        else:
            before, after = cuts[i - 1], cuts[i]
            j = i - 1 if before[1] - before[0] <= after[1] - after[0] else i
        cuts.pop(j)
        owner.pop(j)
    return cuts, first - len(set(owner)), len(set(owner))


def _tighten_notes(bare: int, whole: int, overlap: int = 0) -> str:
    """What a tighten op left as it was: clips without a transcript, exact clips and clips
    another clip overlaps."""
    notes = []
    if bare:
        notes.append(
            f"{bare} clip{'s' * (bare != 1)} {'has' if bare == 1 else 'have'} no transcript, "
            f"left as {'it was' if bare == 1 else 'they were'}"
        )
    if whole:
        notes.append(f"{whole} exact clip{'s' * (whole != 1)} left whole")
    if overlap:
        notes.append(
            f"{overlap} clip{'s' * (overlap != 1)} {'overlaps' if overlap == 1 else 'overlap'} "
            f"another clip, left as {'it was' if overlap == 1 else 'they were'}"
        )
    return "".join(f"; {n}" for n in notes)


TIGHTEN_MODES = ("dead_air", "every_pause")  # a tighten op's mode, the default first
DEAD_AIR_S = 2.0  # a dead_air tighten cuts each pause inside a clip longer than this ...
DEAD_AIR_BOUNDS = (2.0, 10.0)  # ... which it takes as max_pause within these bounds ...
DEAD_AIR_BEAT_S = 1.0  # ... down to this beat ...
DEAD_AIR_PIECE_S = 4.0  # ... and leaves no piece shorter than this (#1711)
MAX_PAUSE_S = 1.0  # an every_pause tighten shrinks a pause longer than this to this ...
MAX_PAUSE_BOUNDS = (0.6, 10.0)  # ... which it takes within these bounds ...
MIN_PIECE_S = 1.5  # ... and leaves no piece shorter than this


def _tighten(
    rows: list[dict[str, Any]],
    op: dict[str, Any],
    where: str,
    durations: Mapping[str, float | None],
    planner: Planner | None,
    name: Callable[[str], str],
    removed: list[str],
) -> tuple[list[dict[str, Any]], str]:
    """``(rows, line)`` after a ``tighten`` op (see the module's docstring; the ids it removes
    join ``removed``) and the user's line on it (counts and seconds, no ids or names, and how many longer pauses were
    kept for the piece size)."""
    mode = op.get("mode") if op.get("mode") is not None else TIGHTEN_MODES[0]
    if mode not in TIGHTEN_MODES:
        raise OpsError(f"{where}: mode must be one of {', '.join(TIGHTEN_MODES)}")
    dead = mode == "dead_air"
    most = _number(op, "max_pause", where)
    most = (DEAD_AIR_S if dead else MAX_PAUSE_S) if most is None else most
    lo, hi = DEAD_AIR_BOUNDS if dead else MAX_PAUSE_BOUNDS
    if not lo <= most <= hi:
        raise OpsError(
            f"{where}: max_pause must be {lo:g} to {hi:g} seconds in {mode} mode (got {most:g})"
            + (
                f'; for pauses under {lo:g} s use "mode": "every_pause"'
                if dead and most < lo
                else ""
            )
        )
    keep, piece = (DEAD_AIR_BEAT_S, DEAD_AIR_PIECE_S) if dead else (most, MIN_PIECE_S)
    ids = op.get("ids")
    if ids is None and isinstance(op.get("id"), str):  # a small model's one clip as "id" (#1462)
        ids = [op["id"]]
    if ids is not None:
        if not isinstance(ids, list) or not ids or not all(isinstance(x, str) for x in ids):
            raise OpsError(f"{where}: ids must be a list of moment ids in the sequence")
        unknown = [x for x in ids if all(r["id"] != x for r in rows)]
        if unknown:
            raise OpsError(f"{where}: not in the sequence: {', '.join(map(name, unknown))}")
    chosen = set(ids) if ids is not None else None
    edges = planner.plan(rows) if planner is not None else None
    sizes = [e - s for s, e in amounts.edit_map(rows, edges)]
    places = _Places(planner, (), False)
    lead = SpeechSettings().lead_breath  # kept before the word after a pause
    events: dict[str, list[amounts.Guard]] = {}  # per source
    hidden: set[str] = set()  # ids of the rows the export drops
    found: dict[str, tuple[float, float, list[tuple[float, float]], int]] = {}  # ps, pe, cuts, n
    bare = whole = looked = short = 0
    spared: dict[str, int] = {}  # id: pauses over max_pause kept so no piece is under piece
    for row, size in zip(rows, sizes, strict=True):
        if size <= 0:  # inside another clip: the export drops it (named or not)
            hidden.add(row["id"])
            continue
        if chosen is not None and row["id"] not in chosen:
            continue
        if row.get("exact"):
            whole += 1
            continue
        src = row["source"]
        talk = places.talk(src)
        if not talk.words:
            bare += 1
            continue
        looked += 1
        ps, pe = (edges or {}).get(row["id"], (row["start"], row["end"]))
        ps, pe = max(0.0, ps), min(pe, durations.get(src) or math.inf)
        # only an event and its reaction keep their pauses: in a dialogue stretch the words
        # and breaths stay, its silences shrink as any other
        if src not in events:  # guards of the events alone: a dialogue guard merges them in
            kept = planner.protected(src) if planner is not None else []
            sounds = planner.sounds(src) if planner is not None else []  # not silence (#1721)
            events[src] = amounts.guards([*(x for x in kept if x[2] == "event"), *sounds])
        cuts, left, n = _pause_cuts(talk, events[src], ps, pe, (most, keep, piece), lead)
        spared[row["id"]] = left
        if cuts:
            found[row["id"]] = (ps, pe, cuts, n)
        elif _pause_cuts(talk, events[src], ps, pe, (most, keep, 0.0), lead)[0]:
            short += 1  # its pauses over most would leave a piece under piece

    parents: dict[str, str] = {}  # a piece's id -> its clip's id

    def split(active: set[str]) -> tuple[list[dict[str, Any]], Any, list[str]]:
        """The rows with those of ``active`` split into exact pieces, their plan, and the ids
        of the hidden rows that go with them."""
        out: list[dict[str, Any]] = []
        spans: list[tuple[str, float, float]] = []  # (source, start, end) planned, tightened
        for row in rows:
            if row["id"] not in active:
                out.append(row)
                continue
            ps, pe, cuts, _n = found[row["id"]]
            spans.append((row["source"], ps, pe))
            label = row.get("label") if isinstance(row.get("label"), str) else ""
            bounds = [ps, *(x for c in cuts for x in c), pe]
            pieces = list(zip(bounds[::2], bounds[1::2], strict=True))
            # every piece names the clip it was cut from: fit_to removes them as one (#1780)
            parent = row.get("piece_of")  # a piece tightened again stays one of its clip's
            whole = {"piece_of": parent if isinstance(parent, str) else row["id"]}
            out.append({**row, "start": pieces[0][0], "end": pieces[0][1], "exact": True, **whole})
            for start, end in pieces[1:]:
                new = {"source": row["source"], "start": start, "end": end}
                taken = [*rows, *out]
                out.append({**_range_row(new, taken, durations, where)[1], "label": label, **whole})
                parents[out[-1]["id"]] = row["id"]
        plan = planner.plan(out) if planner is not None else None
        # The export hides a row by planned edges (tails and speech included); a hidden row
        # that plays now and lies in the planned footage of a tightened row would play it
        # again (in a kept piece) or play a cut pause: it goes, and so does one only it hid
        # (until none moves)
        waiting, went = set(hidden), []
        while waiting and planner is not None and plan is not None:
            at = {r["id"]: plan.get(r["id"], (r["start"], r["end"])) for r in out}
            gone = [
                r
                for r in out
                if r["id"] in waiting
                and at[r["id"]][1] > at[r["id"]][0]
                and any(
                    s == r["source"] and a - EPS <= r["start"] and r["end"] <= b + EPS
                    for s, a, b in spans
                )
            ]
            if not gone:
                break
            for r in gone:
                went.append(r["id"])
                waiting.discard(r["id"])
                spans.append((r["source"], *at[r["id"]]))
            out = [r for r in out if all(r is not g for g in gone)]
            plan = planner.plan(out)
        return out, plan, went

    # An exact piece is not separated from a clip that overlaps it: such a clip gets its raw
    # range back and plays the footage again. A tightened clip that another clip grows into
    # is left as it was (until none grows); then a clip next to one whose edges move is
    # pinned at them, and a tightened clip that would still play another's footage is left
    # as it was too (_pin_neighbours, #1409)
    active = set(found)
    pins = _Pins()
    while True:
        final, plan, went = split(active)
        if plan is None or edges is None or planner is None:
            break
        grown = set()
        for r in final:
            if r["id"] not in edges or r["id"] in active:
                continue
            s0, e0 = edges[r["id"]]
            s1, e1 = plan.get(r["id"], (r["start"], r["end"]))
            if e1 - s1 <= max(0.0, e0 - s0) + EPS:
                continue
            grown |= {
                x
                for x in active
                if next(k for k in rows if k["id"] == x)["source"] == r["source"]
                and s1 < found[x][1]
                and found[x][0] < e1
            }
        if not grown:
            pinned, pins = _pin_neighbours(rows, final, planner, edges, parents)
            grown = {parents.get(x, x) for x in pins.clash} & active
            if not grown:
                if pinned is not final:
                    final, plan = pinned, planner.plan(pinned)
                break
            pins = _Pins()
        active -= grown
    overlap = len(found) - len(active)
    if not active:
        scope = "the clips" if chosen is None else "the clips named"
        if whole and not bare and not looked:  # tightened before: a smaller max_pause cuts none
            raise OpsError(
                f"{where}: {scope} are exact pieces already (tightened or cut exactly); "
                "tell the user"
            )
        if short and not found:
            raise OpsError(
                f"{where}: the pauses over {most:g} s inside {scope} would leave a piece under "
                f"{piece:g} s" + _tighten_notes(bare, whole) + "; tell the user"
            )
        smaller = ", or give a smaller max_pause" if looked > overlap and most > lo else ""
        raise OpsError(
            f"{where}: no pause over {most:g} s inside {scope} to cut"
            + _tighten_notes(bare, whole, overlap)
            + f"; tell the user{smaller}"
        )
    tightened = len(active)
    # one pause per silence, however many cuts an event or reaction span made of it (#1716)
    pauses = sum(found[x][3] for x in active)
    lengths: list[float] = []  # of the pieces of the tightened clips
    for x in active:
        ps, pe, cuts, _n = found[x]
        bounds = [ps, *(t for c in cuts for t in c), pe]
        lengths += [b - a for a, b in zip(bounds[::2], bounds[1::2], strict=True)]
    after = amounts.edit_map(final, plan)
    before = sum(sizes)
    cut = before - (after[-1][1] if after else 0.0)
    if cut <= 0:  # a cut never makes the edit longer
        asked = sum(b - a for x in active for a, b in found[x][2])
        raise _longer(where, asked, exact=True)  # every tightened piece is exact
    removed += went + pins.dropped
    what = (
        f"{pauses} dead-air pause{'s' * (pauses != 1)} over {most:g} s"
        if dead
        else f"{'all ' * (pauses != 1)}{pauses} pause{'s' * (pauses != 1)} over {most:g} s"
    )
    left = sum(n for x, n in spared.items() if x in active or x not in found)
    spare = (
        f"; {left} longer pause{'s' * (left != 1)} kept to avoid pieces under {piece:g} s"
        if left
        else ""
    )
    line = (
        f"Tightened {tightened} clip{'s' * (tightened != 1)}: cut {what}, {_amount(cut)} s in "
        f"all, leaving {len(lengths)} pieces (shortest {_amount(min(lengths))} s), each joined "
        f"by a hard cut{spare}{_tighten_notes(bare, whole, overlap)}"
        + "".join(f"; {x}" for x in pins.said())
        + "."
    )
    return final, line
