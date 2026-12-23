"""Snapping of a candidate's edges: to nearby scene cuts, then sentence edges (long-form), then
word edges (:func:`snap`), over one index of a part's words and sentence edges
(:class:`_SnapIndex`). Moved out of :mod:`cutpoint.analyze` as is (#1626).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from functools import cached_property
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from cutpoint import scenes as scene_mod
from cutpoint.styles import Style
from cutpoint.transcribe import Segment, flat_words

if TYPE_CHECKING:
    from cutpoint.analyze import Candidate


def sentence_bounds(segments: list[Segment], gap: float = 0.7) -> tuple[list[float], list[float]]:
    """Sentence start/end times: segment edges at terminal punctuation or pauses."""
    starts: list[float] = []
    ends: list[float] = []
    segments = [s for s in segments if s.get("text")]  # not a marker holder
    for i, seg in enumerate(segments):
        prev = segments[i - 1] if i else None
        nxt = segments[i + 1] if i + 1 < len(segments) else None
        words = seg.get("words") or [{"start": seg["start"], "end": seg["end"]}]
        if prev is None or prev["text"].rstrip()[-1:] in ".?!" or seg["start"] - prev["end"] >= gap:
            starts.append(words[0]["start"])
        if nxt is None or seg["text"].rstrip()[-1:] in ".?!" or nxt["start"] - seg["end"] >= gap:
            ends.append(words[-1]["end"])
    return starts, ends


def _longest_pause(words: list[dict[str, Any]], lo: float, hi: float) -> tuple[float, float] | None:
    """(end of word before, start of word after) for the longest gap inside [lo, hi]."""
    gaps = [
        (b["start"] - a["end"], a["end"], b["start"])
        for a, b in pairwise(words)
        if lo <= a["end"] <= hi and b["start"] - a["end"] >= 0.25
    ]
    if not gaps:
        return None
    _, end_of_prev, start_of_next = max(gaps)
    return end_of_prev, start_of_next


class _SnapIndex:
    """The words, sentence edges and speech stretches of one part's ``segments``, built once
    for every candidate :func:`snap` snaps there (A685). Every lookup returns what the scan
    over the segments gave, to the float."""

    def __init__(self, segments: list[Segment]) -> None:
        self.segments = segments
        self.words = flat_words(segments)
        raw_starts = [w["start"] for w in self.words]
        raw_ends = [w["end"] for w in self.words]
        self.starts = sorted(raw_starts)
        self.ends = sorted(raw_ends)
        self.starts_sorted = raw_starts == self.starts
        self.ends_sorted = raw_ends == self.ends

    @cached_property
    def sentences(self) -> tuple[list[float], list[float]]:
        starts, ends = sentence_bounds(self.segments)
        return sorted(starts), sorted(ends)

    @cached_property
    def _speech(self) -> tuple[list[float], list[float]]:
        spans = sorted(
            (s["start"] - 0.3, s["end"] + 0.3)
            for s in self.segments
            if s.get("text") and s["start"] - 0.3 <= s["end"] + 0.3
        )
        los: list[float] = []
        his: list[float] = []
        for lo, hi in spans:
            if his and lo <= his[-1]:
                his[-1] = max(his[-1], hi)
            else:
                los.append(lo)
                his.append(hi)
        return los, his

    def in_speech(self, t: float) -> bool:
        los, his = self._speech
        i = bisect_right(los, t) - 1
        return i >= 0 and t <= his[i]

    def gap_before(self, t: float) -> float:
        i = bisect_right(self.ends, t)
        return t - self.ends[i - 1] if i else 1.0

    def gap_after(self, t: float) -> float:
        i = bisect_left(self.starts, t)
        return self.starts[i] - t if i < len(self.starts) else 1.0

    def longest_pause(self, lo: float, hi: float) -> tuple[float, float] | None:
        if not self.ends_sorted:
            return _longest_pause(self.words, lo, hi)
        first = bisect_left(self.ends, lo)
        last = min(bisect_right(self.ends, hi), len(self.words) - 1)
        return _longest_pause(self.words[first : last + 1], lo, hi)


def _snap_sentences(
    c: Candidate, segments: list[Segment], duration: float, index: _SnapIndex | None = None
) -> None:
    """Move boundaries that fall inside speech to sentence ends, else the longest pause.

    Padding never exceeds half the silence next to the boundary, so it cannot
    reach into a neighbouring word. ``index`` is the :class:`_SnapIndex` of ``segments``
    when the caller snaps many candidates.
    """
    ix = index or _SnapIndex(segments)
    starts, ends = ix.sentences
    if ix.in_speech(c.start):
        i = bisect_right(starts, c.start)  # starts[:i] are <= c.start, starts[i:] are after
        t = None
        if i and starts[i - 1] >= c.start - 12:
            t = starts[i - 1]
        elif i < len(starts) and starts[i] <= c.start + 6:
            t = starts[i]
        if t is None:
            pause = ix.longest_pause(c.start - 12, c.start + 6)
            t = pause[1] if pause else c.start
        c.start = max(0.0, t - min(0.2, ix.gap_before(t) / 2))
    if ix.in_speech(c.end):
        i = bisect_left(ends, c.end)  # ends[:i] are before c.end, ends[i:] are >= c.end
        t = None
        if i < len(ends) and ends[i] <= c.end + 15:
            t = ends[i]
        elif i and ends[i - 1] >= c.end - 6 and ends[i - 1] > c.start:
            t = ends[i - 1]
        if t is None:
            pause = ix.longest_pause(c.end - 6, c.end + 15)
            t = pause[0] if pause else c.end
        c.end = min(duration, t + min(0.4, ix.gap_after(t) / 2))


def snap(
    c: Candidate,
    cuts: list[float],
    segments: list[Segment],
    duration: float,
    style: Style,
    index: _SnapIndex | None = None,
) -> None:
    """Snap to nearby scene cuts, then sentence edges (long-form), then word edges.

    ``index`` is the :class:`_SnapIndex` of ``segments``: pass one when snapping many
    candidates of the same part. A dialogue stretch (``c.whole``) only snaps outward: its start
    never moves past its first word (``peak_t``); its end only grows, and only into the silence after it."""
    ix = index or _SnapIndex(segments)
    for attr in ("start", "end"):
        t = getattr(c, attr)
        near = [x for x in cuts if abs(x - t) <= scene_mod.SNAP_REACH_S]
        if c.whole:  # a dialogue stretch only grows: its start stays within the lead-in
            near = [
                x
                for x in near
                if (x <= c.peak_t if attr == "start" else t <= x <= t + ix.gap_after(t))
            ]
        if near:
            setattr(c, attr, min(near, key=lambda x: abs(x - t)))
    if style.snap_sentences and not c.whole:  # a dialogue stretch ends where the reader said
        _snap_sentences(c, segments, duration, ix)
    words = ix.words
    if ix.starts_sorted and ix.ends_sorted:
        # Words are chronological: the first word the edge is inside of is the one to move
        # past (the loops below end after one word unless words overlap).
        nxt = 0
        while True:
            i = max(nxt, bisect_right(ix.ends, c.start))
            if i >= bisect_left(ix.starts, c.start):
                break
            w = words[i]
            c.start = max(0.0, w["start"] - min(0.05, ix.gap_before(w["start"]) / 2))
            nxt = i + 1
        bound = len(words)
        while True:
            j = min(bisect_left(ix.starts, c.end), bound) - 1
            if j < bisect_right(ix.ends, c.end):
                break
            c.end = min(duration, words[j]["end"] + min(0.15, ix.gap_after(words[j]["end"]) / 2))
            bound = j
    else:
        for w in words:  # words are chronological, so each fix can only move outward
            if w["start"] < c.start < w["end"]:
                c.start = max(0.0, w["start"] - min(0.05, ix.gap_before(w["start"]) / 2))
        for w in reversed(words):
            if w["start"] < c.end < w["end"]:
                c.end = min(duration, w["end"] + min(0.15, ix.gap_after(w["end"]) / 2))
    c.start, c.end = round(max(0.0, c.start), 3), round(min(duration, c.end), 3)
