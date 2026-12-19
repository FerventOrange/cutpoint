"""What a tighten op needs besides its own steps: the cuts that shrink the pauses of one clip
(:func:`_pause_cuts`) and the note on what the op left as it was (:func:`_tighten_notes`).

Moved out of ``ops`` unchanged; every name here that callers use is importable from
:mod:`cutpoint.assistant.ops` too. :func:`_tighten` and the sizes it takes (``MIN_PIECE_S``,
``DEAD_AIR_*``, ``MAX_PAUSE_*``) stay in ``ops``: tests patch ``ops.MIN_PIECE_S``, which
``_tighten`` reads, so it must keep looking it up in ``ops``.
"""

from __future__ import annotations

from collections.abc import Sequence

from cutpoint.assistant import amounts
from cutpoint.boundaries import EPS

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
