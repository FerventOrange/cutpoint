"""Edit time for the AI Chat's range ops: where a second of the edited video lies in the
sequence, where a cut there may go and how close a cut came to the amount asked.

Edit time is the running sum of the rows' planned lengths (the ``len`` the model sees,
:func:`cutpoint.assistant.edges.length`): a row the export drops counts 0 s. A cut inside a
protected span (:meth:`cutpoint.assistant.edges.EdgePlanner.protected`: an utterance, a dialogue
stretch, an event and its reaction) moves out of it to the nearer side, a lead breath before its
start or a breath after its end (:class:`cutpoint.boundaries.SpeechSettings`); a cut within
:data:`WORD_EDGE_S` of a find_words hit goes exactly onto it. :func:`settle` moves a cut until
the planned amount is within :func:`tolerance` of the one asked.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from cutpoint.boundaries import SpeechSettings

WORD_EDGE_S = 0.1  # an edge this close to a find_words hit edge is moved onto it, exact
TOLERANCE_S = 0.5  # a planned amount this close to the one asked is right ...
TOLERANCE = 0.03  # ... or this share of it, whichever is more
MAX_ROUNDS = 4  # plans :func:`settle` makes at most
_SPEECH = SpeechSettings()  # the speech-aware pass's breath and lead breath

Span = tuple[float, float, str]  # (start, end, kind), source seconds
Guard = tuple[float, float, tuple[str, ...]]  # a span with its breaths, merged with its neighbours


def edit_map(
    rows: Sequence[dict[str, Any]], edges: Mapping[str, tuple[float, float]] | None = None
) -> list[tuple[float, float]]:
    """``(start, end)`` of each row in edit seconds: its planned ``edges`` where given, else its
    raw range; a row the export drops (planned end at its start) lasts 0 s."""
    out: list[tuple[float, float]] = []
    t = 0.0
    for r in rows:
        start, end = (edges or {}).get(r["id"], (r["start"], r["end"]))
        out.append((t, t + max(0.0, end - start)))
        t = out[-1][1]
    return out


def tolerance(asked: float) -> float:
    """How far a planned amount may be from ``asked`` seconds."""
    return max(TOLERANCE_S, TOLERANCE * abs(asked))


def guards(spans: Iterable[Span]) -> list[Guard]:
    """``spans`` widened by a lead breath before and a breath after, those that meet merged (with
    the kinds of all of them), in time order: where a cut does not go."""
    out: list[Guard] = []
    for start, end, kind in sorted(spans):
        lo, hi = start - _SPEECH.lead_breath, end + _SPEECH.breath
        if out and lo <= out[-1][1]:
            was = out[-1]
            out[-1] = (was[0], max(was[1], hi), was[2] + ((kind,) if kind not in was[2] else ()))
        else:
            out.append((lo, hi, (kind,)))
    return out


@dataclass(frozen=True)
class Cut:
    """Where a cut asked at ``asked`` (source seconds) goes: ``t``. ``exact``: onto a found word;
    ``kinds``: the spans it was moved out of; ``other``: their far side."""

    asked: float
    t: float
    exact: bool = False
    kinds: tuple[str, ...] = ()
    other: float | None = None


def snap(t: float, guarded: Sequence[Guard], hits: Iterable[float] = ()) -> Cut:
    """The cut at ``t``: onto the nearest of the find_words ``hits`` within :data:`WORD_EDGE_S`
    (exact), else out of the :func:`guards` span it falls in to the nearer side, else ``t``."""
    near = min(hits, key=lambda w: abs(w - t), default=None)
    if near is not None and abs(near - t) <= WORD_EDGE_S + 1e-6:
        return Cut(t, near, exact=True)
    for lo, hi, kinds in guarded:
        if lo >= t:
            break
        if t < hi:
            first, second = (lo, hi) if t - lo <= hi - t else (hi, lo)
            return Cut(t, first, kinds=kinds, other=second)
    return Cut(t, t)


def settle[T](
    cut: Callable[[float], tuple[T, float]],
    asked: float,
    tol: float | None = None,
    valid: Callable[[T], bool] | None = None,
) -> tuple[T, float, float] | None:
    """``(result, amount, shift)`` of the try closest to ``asked`` of at most :data:`MAX_ROUNDS`
    of ``cut(shift)``, which gives a result and the planned seconds it cuts with the movable
    edge ``shift`` edit seconds further into the cut. Each round moves the edge by what is still
    missing, or halfway between a try short of the amount and one past it once there are both;
    it stops once within ``tol`` (default :func:`tolerance`) or when a round cuts what one
    before did. Only results ``valid`` accepts can be the closest; ``None`` when none is."""
    tol = tolerance(asked) if tol is None else tol
    shift = 0.0
    best: tuple[T, float, float] | None = None
    seen: set[float] = set()
    short: float | None = None  # the last shift that cut too little ...
    past: float | None = None  # ... and too much
    for _ in range(MAX_ROUNDS):
        result, got = cut(shift)
        ok = valid is None or valid(result)
        if ok and (best is None or abs(got - asked) < abs(best[1] - asked)):
            best = (result, got, shift)
        miss = asked - got
        if abs(miss) <= tol or round(got, 3) in seen:
            break
        seen.add(round(got, 3))
        short, past = (shift, past) if miss > 0 else (short, shift)
        both = short is not None and past is not None
        shift = (short + past) / 2 if both else shift + miss  # type: ignore[operator]
    return best
