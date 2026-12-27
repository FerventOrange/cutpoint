"""Edit time for the AI Chat's range ops: where a second of the edited video lies in the
sequence, where a cut there may go and how close a cut came to the amount asked.

Edit time is the running sum of the rows' planned lengths (the ``len`` the model sees,
:func:`cutpoint.assistant.edges.length`): a row the export drops counts 0 s. A cut moves to the
nearest pause, at most :data:`RANGE_SNAP_S` away (:func:`snap`): out of a dialogue stretch or an
event and its reaction (:meth:`cutpoint.assistant.edges.EdgePlanner.protected`) to its nearer
side, a lead breath before its start or a breath after its end
(:class:`cutpoint.boundaries.SpeechSettings`), else to the nearest sentence end, else to the
nearest gap between words; never into a word. A cut within :data:`WORD_EDGE_S` of a find_words
hit goes exactly onto it. :func:`settle` moves a cut until the planned amount is within
:func:`tolerance` of the one asked; each try snaps again from where it put the cut.
:func:`free_room` is what a clip can lose before its words: the ``shorten`` op takes it first.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from cutpoint.boundaries import EPS, SpeechSettings
from cutpoint.tail import TailSettings

WORD_EDGE_S = 0.1  # an edge this close to a find_words hit edge is moved onto it, exact
TOLERANCE_S = 0.5  # a planned amount this close to the one asked is right ...
TOLERANCE = 0.03  # ... or this share of it, whichever is more
MAX_ROUNDS = 6  # plans :func:`settle` makes at most
MIN_STEP_S = 0.05  # :func:`settle` stops when its next step is smaller
RANGE_SNAP_S = 3.0  # a range op's edge moves at most this far to a pause or out of a span
SENTENCE_ENDS = (".", "!", "?", "\u2026")  # a word ending so ends a sentence
_SPEECH = SpeechSettings()  # the speech-aware pass's breath and lead breath
TAIL_MIN_S = TailSettings().tail_min  # the export keeps at least this after a clip's last word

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


def edit_time(
    rows: Sequence[dict[str, Any]],
    edges: Mapping[str, tuple[float, float]] | None,
    source: str,
    t: float,
) -> float | None:
    """Edit seconds of second ``t`` of ``source``: in the first row of that source whose
    planned range (:func:`edit_map`'s) holds it; None when no row plays it."""
    for r, (e0, e1) in zip(rows, edit_map(rows, edges), strict=True):
        start, _end = (edges or {}).get(r["id"], (r["start"], r["end"]))
        if r.get("source") == source and start <= t < start + (e1 - e0):
            return e0 + t - start
    return None


def row_at(
    rows: Sequence[dict[str, Any]],
    edges: Mapping[str, tuple[float, float]] | None,
    t: float,
    margin: float = 0.05,
) -> int | None:
    """Index of the row playing at edit second ``t`` (:func:`edit_map`'s ranges), more than
    ``margin`` s from both its edges; None on a boundary, past the end and with no rows."""
    for i, (a, z) in enumerate(edit_map(rows, edges)):
        if a + margin < t < z - margin:
            return i
    return None


def tolerance(asked: float) -> float:
    """How far a planned amount may be from ``asked`` seconds."""
    return max(TOLERANCE_S, TOLERANCE * abs(asked))


# How a fit_to length bounds the edit: "exact" (the op's default), or the bound the chat copies onto
# the op for the turn's length (Proposing._bounded: exactly as about, a window's ends as at_least /
# at_most) (#1781)
FIT_BOUNDS = ("exact", "about", "at_most", "at_least")
FIT_SLACK_S = 0.05  # a planned length this close past a soft edge of the window is in it


def fit_window(seconds: float, bound: str = "exact") -> tuple[float, float]:
    """``(low, high)``: the planned lengths ``fit_to`` lands in for ``seconds`` bounded by
    ``bound`` (:data:`FIT_BOUNDS`). Exact and about: at or up to :func:`tolerance` under, with
    :data:`FIT_SLACK_S` either side; at most: the same, never over ``seconds``; at least: at or
    up to the tolerance over, never under it. This is fit_to's own landing window, made of the
    op's :func:`tolerance` and :data:`FIT_SLACK_S`; the AI Chat's proposal check and Auto-fill
    accept a length in :func:`cutpoint.assistant.window.length_window` instead."""
    tol, eps = tolerance(seconds), FIT_SLACK_S
    if bound == "at_least":
        return seconds, seconds + tol + eps
    return seconds - tol - eps, seconds if bound == "at_most" else seconds + eps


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
class Talk:
    """The words of one source as a cut needs them: ``words`` ``(start, end)`` and ``gaps``
    ``(last word end, next word start, whether a sentence ends there)``, in time order, the
    silence before the first word and after the last too. A sentence ends after a word ending
    in :data:`SENTENCE_ENDS` or at a pause of at least the speech pass's ``phrase_gap``."""

    words: tuple[tuple[float, float], ...] = ()
    gaps: tuple[tuple[float, float, bool], ...] = ()

    @classmethod
    def of(cls, words: Iterable[Mapping[str, Any]]) -> Talk:
        said = sorted(words, key=lambda w: float(w["start"]))
        gaps = []
        last: Mapping[str, Any] | None = None  # the word that ends last so far
        for nxt in said:
            if last is not None:  # a gap after a word a longer earlier one covers is no pause
                a, b = float(last["end"]), float(nxt["start"])
                if b >= a:  # words that touch leave a cut point between them
                    ends = str(last.get("word") or "").strip().endswith(SENTENCE_ENDS)
                    gaps.append((a, b, ends or b - a >= _SPEECH.phrase_gap))
            if last is None or float(nxt["end"]) >= float(last["end"]):
                last = nxt
        if said:  # the silence before the first word and after the last
            gaps = [(-math.inf, float(said[0]["start"]), True), *gaps]
            gaps.append((max(float(w["end"]) for w in said), math.inf, True))
        return cls(tuple((float(w["start"]), float(w["end"])) for w in said), tuple(gaps))

    def in_word(self, t: float) -> bool:
        """Whether ``t`` falls inside a word (within :data:`cutpoint.boundaries.EPS` of its
        edges counts as outside)."""
        i = bisect.bisect_right(self.words, (t, float("inf")))
        return any(s + EPS < t < e - EPS for s, e in self.words[max(0, i - 3) : i])

    def quiet(self, t: float) -> tuple[float, float] | None:
        """The gap ``t`` is in (or within :data:`cutpoint.boundaries.EPS` of) where a sentence
        ends or no one speaks; None when ``t`` is in a sentence."""
        i = bisect.bisect_right(self.gaps, (t, math.inf, True))
        near = [(a, b) for a, b, ends in self.gaps[max(0, i - 2) : i] if ends]
        return next(((a, b) for a, b in near if a - EPS <= t <= b + EPS), None)

    def pauses(self, sentence: bool) -> Iterator[tuple[float, float]]:
        """``(start, end)`` of the gaps a cut may go in: where a sentence ends, or any."""
        for a, b, ends in self.gaps:
            if ends or not sentence:
                yield a, b


def free_room(
    talk: Talk, start: float, end: float, held: Sequence[Guard] = ()
) -> tuple[float, float]:
    """``(head, tail)``: the seconds of the clip ``start``-``end`` (source seconds) before its
    first word less a lead breath and its first ``held`` span (a dialogue stretch or an event
    with its reaction, :func:`guards`), and after its last word plus :data:`TAIL_MIN_S` and its
    last held span; a clip with neither is free from either edge, all of it."""
    said = [
        (s - _SPEECH.lead_breath, e + TAIL_MIN_S) for s, e in talk.words if s < end and e > start
    ]
    said += [(s, e) for s, e, _kinds in held if s < end and e > start]
    if not said:
        return max(0.0, end - start), max(0.0, end - start)
    head = min(s for s, _e in said) - start
    tail = end - max(e for _s, e in said)
    return max(0.0, head), max(0.0, tail)


def _into(t: float, gap: tuple[float, float]) -> float:
    """Where in ``gap`` a cut near ``t`` goes, off the words on either side: in a pause inside
    an utterance (shorter than the speech pass's ``chain_gap``) just after the word before, where
    the export's speech pass keeps a clip's start or end; in a longer silence nearest ``t``."""
    a, b = gap
    inset = min(2 * EPS, (b - a) / 2)
    if b - a < _SPEECH.chain_gap:
        return a + inset
    return min(max(t, a + inset), b - inset)


def _pause_why(gap: tuple[float, float]) -> str:
    return "to end a sentence" if gap[0] > -math.inf else "before the speech starts"


def off_word(t: float, talk: Talk, before: bool) -> float:
    """``t``, or when it falls in a word of ``talk``, the nearest cut point in a gap between
    words at or ``before`` it (else at or after it); ``t`` when there is none."""
    if not talk.in_word(t):
        return t
    out = [_into(t, g) for g in talk.pauses(False)]
    out = [x for x in out if (x <= t if before else x >= t)]
    return min(out, key=lambda x: abs(x - t), default=t)


def inside(t: float, guarded: Sequence[Guard]) -> Guard | None:
    """The guard ``t`` falls in, else None."""
    for g in guarded:
        if g[0] >= t:
            break
        if t < g[1]:
            return g
    return None


def leave(
    t: float, guarded: Sequence[Guard], talk: Talk | None = None, reach: float = math.inf
) -> Cut | None:
    """The cut at ``t`` out of the :func:`guards` span it falls in, to the span's nearer side
    when that is within ``reach`` (then off a word of ``talk``: the speech beyond the span runs
    on, so its next gap out); None when ``t`` is in no span or no side is that close."""
    held = inside(t, guarded)
    if held is None:
        return None
    lo, hi, kinds = held
    first, second = (lo, hi) if t - lo <= hi - t else (hi, lo)
    if abs(first - t) > reach + 1e-6:
        return None
    first = off_word(first, talk or Talk(), before=first == lo)
    other = second if abs(second - t) <= RANGE_SNAP_S + 1e-6 else None
    return Cut(t, first, kinds=kinds, other=other)


@dataclass(frozen=True)
class Cut:
    """Where a cut asked at ``asked`` (source seconds) goes: ``t``. ``exact``: onto a found word;
    ``kinds``: the spans it was moved out of; ``other``: their far side, when that is within
    :data:`RANGE_SNAP_S` too; ``why``: the pause it went to, for the user."""

    asked: float
    t: float
    exact: bool = False
    kinds: tuple[str, ...] = ()
    other: float | None = None
    why: str = ""


def snap(
    t: float, guarded: Sequence[Guard], hits: Iterable[float] = (), talk: Talk | None = None
) -> Cut:
    """The cut at ``t``: onto the nearest of the find_words ``hits`` within :data:`WORD_EDGE_S`
    (exact); else out of the :func:`guards` span it falls in to the nearer side when that is
    within :data:`RANGE_SNAP_S` (then off a word of ``talk``); else to the nearest sentence end
    within it, outside the spans unless ``t`` is in one with no side that close; else, inside a
    word, to the nearest gap between words; else ``t``. A ``t`` where a sentence ends or no one
    speaks stays there (:func:`_into`)."""
    near = min(hits, key=lambda w: abs(w - t), default=None)
    if near is not None and abs(near - t) <= WORD_EDGE_S + 1e-6:
        return Cut(t, near, exact=True)
    talk = talk or Talk()
    held = inside(t, guarded)
    out = leave(t, guarded, talk, RANGE_SNAP_S)
    if out is not None:
        return out

    def allowed(x: float) -> bool:  # out of the spans, unless no side of t's span is close
        return held is not None or inside(x, guarded) is None

    gap = talk.quiet(t)
    if gap is not None:  # a sentence ends here: only off its words
        x = _into(t, gap)
        return Cut(t, x, why=_pause_why(gap) if abs(x - t) > 1e-9 else "")
    ends = [(x, g) for g in talk.pauses(True) if allowed(x := _into(t, g))]
    near = min(ends, key=lambda e: abs(e[0] - t), default=None)
    if near is not None and abs(near[0] - t) <= RANGE_SNAP_S + 1e-6:
        return Cut(t, near[0], why=_pause_why(near[1]))
    if not talk.in_word(t):
        return Cut(t, t)
    gaps = [_into(t, g) for g in talk.pauses(False)]
    best = min([x for x in gaps if allowed(x)] or gaps, key=lambda x: abs(x - t), default=None)
    return Cut(t, t) if best is None else Cut(t, best, why="at a pause between words")


def settle[T](
    cut: Callable[[float], tuple[T, float]],
    asked: float,
    tol: float | None = None,
    valid: Callable[[T], bool] | None = None,
) -> tuple[T, float, float] | None:
    """``(result, amount, shift)`` of the try closest to ``asked`` of at most :data:`MAX_ROUNDS`
    of ``cut(shift)``, which gives a result and the planned seconds it cuts with the movable
    edge ``shift`` edit seconds further into the cut. Each round moves the edge by what is still
    missing (twice that when a snap took it back to where a try before cut), or halfway between
    a try short of the amount and one past it once there are both; it stops once within ``tol``
    (default :func:`tolerance`). Only results ``valid`` accepts can be the closest; ``None``
    when none is."""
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
        if abs(miss) <= tol:
            break
        again = round(got, 3) in seen
        seen.add(round(got, 3))
        short, past = (shift, past) if miss > 0 else (short, shift)
        if short is not None and past is not None:
            nxt = (short + past) / 2
        else:
            nxt = shift + miss * (2 if again else 1)
        if abs(nxt - shift) < MIN_STEP_S:
            break
        shift = nxt
    return best
