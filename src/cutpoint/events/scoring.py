"""Feed events.json back into highlights.json candidate scores.

Each candidate keeps its analysis score as ``score_pre_events``; the new
``score`` adds event boosts for ``[start, end + lookahead]`` (so a payoff
right after the banter counts for the banter clip) and blends in the best
overlapping VLM window (boost-only: it can raise but never lower a score).
Event types with ``reaction`` points (by default the player's own deaths, in
the funny style only) add them once per candidate when a reaction follows one
of their events: laughter or a scream, or speech after a pause in the cached
transcript (see :func:`has_reaction`). Re-running is idempotent because the boost is always
computed from ``score_pre_events``. Candidate ids are kept; the list is
re-sorted by the new score and ``suggested_top`` is recomputed.

In styles with an open list (``gaming``), events that can score and that no candidate covers
(except those of a boost-only type, ``nominate=False``) nominate candidates of their own first (:func:`nominate`, marked ``signals.events.nominated``), so a game with little talk still gets
moments from what happens on screen; they are rescored like the others. A stretch of talk the
dialogue reader marked (:mod:`cutpoint.events.dialogue`, a ``text`` event of type ``dialogue``)
nominates a candidate of its own, as marked, and adds a few points to any candidate it overlaps
(:data:`DIALOGUE_POINTS`).

A whole dialogue stretch longer than :data:`DIALOGUE_WIDEN_MAX_S` (:func:`is_long_dialogue`)
has more room for events than a short moment, so its laughter and on-screen events count per
minute (see :func:`event_boost`). It also does not take the score of the best moment inside it: its analysis score is the :data:`DIALOGUE_FLOOR` share of the source's best (for the best few per
hour of the part, else :data:`NOMINEE_FLOOR`; see
:func:`nominate`); on a source with no other scored candidate, its grid score.

This module collects the evidence; the points are combined by the scorer's bonus stage
(:func:`cutpoint.scorer.rescore_events`, the ``bonus`` features of :mod:`cutpoint.features`).
"""

from __future__ import annotations

import bisect
import copy
import logging
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cutpoint import cache, projectfiles, repeats, scorer, selfcheck, sources, state
from cutpoint.ad_mark import is_ad_dropped
from cutpoint.dialogue_mark import has_dialogue_nomination, is_nominated_dialogue
from cutpoint.events.ad_time import mark_ad_time, restore_ad_trim
from cutpoint.events.audio_events import CHEERING, DEFAULT_GROUPS, LAUGHTER, SCREAM
from cutpoint.events.eventtypes import (
    DEFAULT_EVENT_TYPES,
    OVERLAY_MAX_POINTS,
    OVERLAY_TYPE_NAMES,
    EventType,
    first_match,
    resolve,
)
from cutpoint.events.menu_spans import drop_menu_time, source_menu_spans
from cutpoint.events.tails import OCR_HOLD_S
from cutpoint.pool_record import is_pool
from cutpoint.projectfiles import HIGHLIGHTS, PRE_EVENTS
from cutpoint.sources import settings_language
from cutpoint.styles import analysis_style, get_style, style_and_base
from cutpoint.transcribe import flat_markers, flat_words, laughter_hits
from cutpoint.utils import ascii_slug, slugify, title_slug

if TYPE_CHECKING:
    from cutpoint.analyze import GridPart

logger = logging.getLogger(__name__)

LOOKAHEAD_S = 10.0  # events this long after a candidate still count for it
MAX_BOOST = 30.0
# Evidence keys of the default event types, always present and summed in this order.
EVIDENCE_KEYS = (
    "player_kills",
    "teamkills",
    "banners",
    "self_kills",
    "announcements",
    "score_changes",
    "explosions",
)
# Event kinds the event types match: OCR events, and audio events of a type with an audio
# matcher (``explosions``); laughter and screams score on their own (below).
TYPED_KINDS = ("ocr", "audio")
REACTION_WINDOW_S = 6.0  # a reaction starts at most this long after the event
REACTION_PAUSE_S = 1.5  # speech is a reaction only after this much silence up to the event
# audio events that are a reaction after an event (:func:`has_reaction`); cheering is not one
AFTER_EVENT_SOUNDS = (LAUGHTER, SCREAM)
# A nominee's analysis score is at least this share of its source's best (a dialogue stretch's:
# DIALOGUE_FLOOR). A whole dialogue stretch over DIALOGUE_WIDEN_MAX_S has exactly its share (its
# grid score when the source has no other scored candidate).
NOMINEE_FLOOR = 0.6
# The DIALOGUE_FLOOR_PER_H best dialogue nominees per hour of a part (at least DIALOGUE_FLOOR_MIN),
# by their grid score, have this share instead (#1071): once flat hype words stopped lifting the
# grids under strong talk, the reader's pick is the evidence that it is a moment. Only the best
# few: with every dialogue nominee at one floor, a talkative source got a block of tied bits,
# and the long ones filled the edit. The grid score, not the reader's rating, ranks them: the
# ratings of a hosted and a local model are not on one scale. Below 1, so the best plays of the
# source still rank above a bit of talk with no event in it.
DIALOGUE_FLOOR = 0.75
DIALOGUE_FLOOR_PER_H, DIALOGUE_FLOOR_MIN = 2.5, 2
LAUGH_SOUNDS = (LAUGHTER,)  # audio events that score laughter points
# A heard laugh the detector found only by its relative rule (``details.relative``: its peak is
# below the laughter group's absolute threshold, at 0.04-0.1 it includes speech and game sounds)
# makes no moment of its own and gives it no label unless something nearby backs it
# (:func:`laugh_backed`); a stronger one does as before. LAUGH_STRONG is that threshold of
# ``audio_events.DEFAULT_GROUPS``, for laughter evidence without the flag (a candidate's
# ``signals.events.laughter``, an event without ``details``).
LAUGH_STRONG = next(g.abs_thr for g in DEFAULT_GROUPS if g.name == LAUGHTER)
BACKUP_S = 5.0  # the backup of a weak laugh is this close to it
LOUD_SPEECH = 0.6  # loudness (0-1 grid) that, with speech, backs a weak laugh
SCREAM_SOUNDS = (SCREAM, CHEERING)  # audio events that score scream points
# the audio events that score laughter or scream points (:func:`seeds`, :func:`event_boost`)
REACTION_SOUNDS = (*LAUGH_SOUNDS, *SCREAM_SOUNDS)
DIALOGUE_TYPE = "dialogue"  # ``type`` of the text events of the dialogue reader
# Points of a dialogue event at confidence 1. Goals and funny situations score more: a kill 6
# (a teamkill 12, a banner 6), laughter up to 12, a scream up to 6. A stretch of talk is
# the weakest evidence of the three, so at most half a kill, scaled by the reader's confidence;
# laughter inside it counts on its own through the usual laughter points.
DIALOGUE_POINTS = 3.0
# A candidate a dialogue stretch overlaps widens to cover it only when the whole result (the
# stretch and every candidate it hits) stays this long at most. A longer stretch is its own moment.
# It is also the length above which a whole dialogue stretch is scored at the floor and its
# laughter and on-screen events count per minute.
DIALOGUE_WIDEN_MAX_S = 90.0
# The events VLM window names a candidate (#1071) only when it covers at least this share of it.
VLM_LABEL_COVER = 0.5
# On-screen event types whose own words name the moment they nominate (``WON ROUND`` is
# ``won-round``), instead of the event type's name (#1071).
TEXT_LABEL_TYPES = ("banner", "multikill")
# A widened candidate does not keep a silence this long (no transcript speech) next to its
# original moment: it starts after the one before it and ends before the one after it.
WIDEN_SILENCE_S = 8.0


def has_reaction(
    t: float,
    events: list[dict[str, Any]],
    segments: list[dict[str, Any]] | None = None,
    index: SpanIndex | None = None,
) -> bool:
    """Whether a reaction follows an event at ``t`` (seconds, source time).

    A reaction is a Laughter or Scream audio event starting in
    ``(t, t + REACTION_WINDOW_S]`` (speech or not), a laughing marker of the transcript
    (``[laughter]``) there, or a transcript segment with text starting in that window while
    none (a marker holder is no speech) overlaps ``[t - REACTION_PAUSE_S, t]``:
    a pause, then speech, so ongoing banter does not count. Without
    ``segments`` only the sounds count. ``index`` (a :class:`SpanIndex` of ``events``) lets it
    visit only the events starting in the window; the result is the same.
    """
    end = t + REACTION_WINDOW_S
    for e in events if index is None else index.starting(t, end):
        if (
            e.get("kind") == "audio"
            and e.get("label") in AFTER_EVENT_SOUNDS
            and t < e["start"] <= end
        ):
            return True
    if not segments:
        return False
    markers, spoken = _reaction_cues(segments)
    if any(t < m <= end for m in markers):
        return True
    if any(s["end"] >= t - REACTION_PAUSE_S and s["start"] <= t for s in spoken):
        return False
    return any(t < s["start"] <= end for s in spoken)


# The transcripts asked of :func:`_reaction_cues` (id of the list -> the list itself, kept so
# the id cannot be reused, its length and its cues): event_boost asks once per reacting event of
# every candidate, in rank order, so the sources of a project alternate.
_CUES: dict[int, tuple[list[dict[str, Any]], int, tuple[list[float], list[dict[str, Any]]]]] = (
    state.register_container(__name__, "_CUES", {})
)
_CUES_MAX = 16


def _reaction_cues(
    segments: list[dict[str, Any]],
) -> tuple[list[float], list[dict[str, Any]]]:
    """(the start times of the laughing markers of ``segments``, its segments with text: not a
    marker holder), worked out once per transcript list (the same list object at the same
    length as an earlier call reuses them)."""
    hit = _CUES.get(id(segments))
    if hit is not None and hit[0] is segments and hit[1] == len(segments):
        return hit[2]
    cues = (
        [m["start"] for m in _laugh_markers(segments)],
        [s for s in segments if s.get("text")],
    )
    if len(_CUES) >= _CUES_MAX:
        _CUES.clear()
    _CUES[id(segments)] = (segments, len(segments), cues)
    return cues


def _laugh_markers(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The laughing markers (``[laughter]``) of ``segments``, as
    :func:`cutpoint.transcribe.laughter_hits` takes them."""
    return [
        {"start": t, "end": t, "text": phrase}
        for t, _, phrase in laughter_hits([], flat_markers(segments))
    ]


def repeat_key(e: dict[str, Any]) -> str:
    """The repeat key of an OCR event (:func:`cutpoint.repeats.text_key`): its learned
    announcement words when it has them (the OCR layer's own key of the line, so ``YOUR TEAM``
    read with a name beside it is the same line), else its text."""
    d = e["details"] if isinstance(e.get("details"), dict) else e
    words = d.get("announce_words")
    if words:
        return "|".join(sorted({repeats.text_key(str(w)) for w in words}))
    return repeats.text_key(str(e.get("label") or e.get("text") or ""))


def repeat_weights(
    events: list[dict[str, Any]],
    types: tuple[EventType, ...] = DEFAULT_EVENT_TYPES,
    span_s: float | None = None,
) -> dict[int, float]:
    """The weight (0-1] of each event of ``events`` (one source's, by its index in ``events``)
    that counts for a
    type with ``damp_repeats``: the repeat factor of its text (:func:`repeat_key`) among that
    type's events of the source (:func:`cutpoint.repeats.repeat_factor`), over the source's
    length ``span_s`` (None: up to the end of its last event). Events of other types are left out
    (weight 1)."""
    damped = {t.name for t in types if t.damp_repeats}
    if not damped:
        return {}
    keyed: list[tuple[int, str]] = []
    for i, e in enumerate(events):
        if e.get("kind") in TYPED_KINDS and (t := first_match(types, e)) and t.name in damped:
            keyed.append((i, f"{t.name}:{repeat_key(e)}"))
    if span_s is None:
        span_s = max((float(e.get("end") or 0.0) for e in events), default=0.0)
    factors = repeats.repeat_factors((k for _, k in keyed), span_s)
    return {i: factors[k] for i, k in keyed}


def source_spans(hl: dict[str, Any]) -> dict[str, float]:
    """The length (seconds analysed, else the duration) of each source of the analysis ``hl``
    that records one, by path."""
    out = {}
    for e in hl.get("sources") or []:
        span = e.get("analyzed_s") or e.get("duration") if isinstance(e, dict) else None
        if span:
            out[str(e.get("path"))] = float(span)
    return out


def event_boost(
    cand: dict[str, Any],
    events: list[dict[str, Any]],
    types: tuple[EventType, ...] = DEFAULT_EVENT_TYPES,
    *,
    style: str | tuple[str, ...] | None = None,
    segments: list[dict[str, Any]] | None = None,
    repeat: Mapping[int, float] | None = None,
    index: SpanIndex | None = None,
) -> tuple[float, dict[str, Any]]:
    """Additive boost (points on the 0-100 scale) and the evidence behind it.

    Each OCR event counts for the first of ``types`` it matches (see
    :mod:`cutpoint.events.eventtypes`), whatever the style; types without a
    ``score`` add nothing. A type's ``score`` and ``reaction`` count only when
    it applies to ``style`` (a name, or the style's name and base; a type
    limited to some styles never applies to ``style=None``). A type's ``reaction`` is added once if any of its events
    in the window is followed by a reaction (:func:`has_reaction`, with the
    source's transcript ``segments`` in source time); its evidence key is
    ``<name>_reaction`` (0 or 1), present only when the reaction applies.

    A whole dialogue stretch longer than :data:`DIALOGUE_WIDEN_MAX_S` (:func:`is_long_dialogue`,
    read from ``cand["signals"]["events"]["nominated"]``) collects events by length, so for it
    the laughter points are scaled by the rate of laughter events per minute over
    ``[start, end + LOOKAHEAD_S]``, from nothing up to 1 at
    :data:`~cutpoint.events.dialogue.DENSITY_FULL` a minute, and a type's ``score`` is
    ``score * min(max, n / minutes)`` (n events over the same minutes) instead of
    ``score * min(max, n)``. Reaction, scream and dialogue points and the evidence counts are
    the same for every length.

    An event of a type with ``damp_repeats`` (announcements) adds its weight in ``repeat``
    (:func:`repeat_weights` of ``events``, by index; None: worked out from ``events``)
    to ``n`` instead of 1: a caption shown all through the source counts less each time. The
    evidence still counts it as one.

    ``index`` (a :class:`SpanIndex` of ``events``) lets it visit only the events near the
    candidate, in the same order, so the result is the same.

    The overlay types (:data:`~cutpoint.events.eventtypes.OVERLAY_TYPES`, #1069) add at most
    :data:`~cutpoint.events.eventtypes.OVERLAY_MAX_POINTS` together; their evidence keys are
    present only with a count.
    """
    a, b = cand["start"], cand["end"] + LOOKAHEAD_S
    laugh = scream = dialogue = 0.0
    laughs = 0  # laughter events with a confidence in the window (long candidates)
    names = (style,) if isinstance(style, str) else style or ()
    talk: bool | None = None  # whether the style has an open list (asked at the first stretch)
    scored = {t.name: t for t in types if t.score is not None and t.applies(*names)}
    reacting = {t.name: t for t in types if t.reaction is not None and t.applies(*names)}
    counts = dict.fromkeys([*EVIDENCE_KEYS, *scored], 0)
    worth = dict.fromkeys(scored, 0.0)  # the counts, a damped type's events at their weight
    if repeat is None and any(scored[n].damp_repeats for n in scored):
        repeat = repeat_weights(events, types)
    reactions = dict.fromkeys(reacting, 0)
    near = enumerate(events) if index is None else ((i, events[i]) for i in index.near(a, b))
    for i, e in near:
        if e["end"] < a or e["start"] > b:
            continue
        if e["kind"] == "audio":
            if e["label"] in LAUGH_SOUNDS:
                laugh = max(laugh, e["confidence"] or 0)
                laughs += bool(e["confidence"])
            elif e["label"] in SCREAM_SOUNDS:
                scream = max(scream, e["confidence"] or 0)
        if e["kind"] == "text":
            if e.get("type") == DIALOGUE_TYPE:
                if talk is None:  # stretches left in events.json by an earlier style do not count
                    talk = _open_list(names)
                if talk:
                    dialogue = max(dialogue, e["confidence"] or 0)
        elif e["kind"] in TYPED_KINDS:  # OCR events, and sounds a type matches (explosions)
            t = first_match(types, e)
            if t and t.name in scored:
                counts[t.name] += 1
                worth[t.name] += (repeat or {}).get(i, 1.0)
            if (
                t
                and t.name in reacting
                and not reactions[t.name]
                and has_reaction(e["start"], events, segments, index)
            ):
                reactions[t.name] = 1
    laugh_points = min(12.0, 60 * laugh)
    minutes = (b - a) / 60
    long = is_long_dialogue(cand)
    if long:
        from cutpoint.events.dialogue import DENSITY_FULL  # noqa: PLC0415 - imports this module

        laugh_points *= min(1.0, laughs / minutes / DENSITY_FULL)
    boost = laugh_points + min(6.0, 40 * scream) + DIALOGUE_POINTS * dialogue
    overlay = 0.0  # the overlay types' points: together at most OVERLAY_MAX_POINTS (#1069)
    for name in counts:  # defaults first, in the original order
        if name in scored:
            n = worth[name]
            score = scored[name].score
            assert score is not None  # scored
            points = score * min(scored[name].max, n / minutes if long else n)
            if name in OVERLAY_TYPE_NAMES:
                overlay += points
            else:
                boost += points
    boost += min(OVERLAY_MAX_POINTS, overlay)
    for name, n in reactions.items():
        reaction = reacting[name].reaction
        assert reaction is not None  # reacting
        boost += reaction * n
    # an overlay type's count only where it counted (the overlay layer read the footage)
    counts = {k: v for k, v in counts.items() if v or k not in OVERLAY_TYPE_NAMES}
    evidence = {"laughter": round(laugh, 3), "scream": round(scream, 3), **counts}
    if dialogue:  # only where the dialogue reader ran
        evidence["dialogue"] = round(dialogue, 3)
    evidence.update({f"{name}_reaction": n for name, n in reactions.items()})
    return min(MAX_BOOST, boost), evidence


def is_long(c: dict[str, Any]) -> bool:
    """Whether the candidate ``c`` is longer than :data:`DIALOGUE_WIDEN_MAX_S`."""
    return c["end"] - c["start"] > DIALOGUE_WIDEN_MAX_S


def is_long_dialogue(c: dict[str, Any]) -> bool:
    """Whether ``c`` is a whole dialogue stretch (nominated by one) longer than
    :data:`DIALOGUE_WIDEN_MAX_S`."""
    return is_long(c) and is_nominated_dialogue(c)


def _open_list(names: tuple[str, ...]) -> bool:
    """Whether a project whose style has one of ``names`` (its name and base) has an open list."""
    for name in names:
        try:
            if get_style(name).open_list:
                return True
        except ValueError:
            continue
    return False


class SpanIndex:
    """Items with ``start`` and ``end`` (one source's events or VLM windows) sorted by start, so
    :meth:`near` visits only the ones that can touch a time range, in the items' own order."""

    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items
        self._order = sorted(range(len(items)), key=lambda i: items[i]["start"])
        self._starts = [items[i]["start"] for i in self._order]
        self._longest = max((e["end"] - e["start"] for e in items), default=0.0)

    def starting(self, after: float, upto: float) -> list[dict[str, Any]]:
        """The items with ``after < start <= upto``."""
        lo = bisect.bisect_right(self._starts, after)
        hi = bisect.bisect_right(self._starts, upto)
        return [self.items[i] for i in self._order[lo:hi]]

    def near(self, a: float, b: float) -> list[int]:
        """The indices, ascending, of the items with ``start <= b`` and ``end >= a``."""
        lo = bisect.bisect_left(self._starts, a - max(self._longest, 0.0) - 1e-6)
        hi = bisect.bisect_right(self._starts, b)
        return sorted(i for i in self._order[lo:hi] if self.items[i]["end"] >= a)


def span_index_by_source(items: list[dict[str, Any]]) -> dict[str, SpanIndex]:
    """A :class:`SpanIndex` of each source's ``items`` (events or windows, with a ``source``)."""
    by_src: dict[str, list[dict[str, Any]]] = {}
    for e in items:
        by_src.setdefault(e["source"], []).append(e)
    return {src: SpanIndex(evs) for src, evs in by_src.items()}


def best_window(
    cand: dict[str, Any],
    windows: list[dict[str, Any]],
    index: Mapping[str, SpanIndex] | None = None,
) -> dict[str, Any] | None:
    """The VLM window overlapping the candidate the most (None if none). ``index``
    (:func:`span_index_by_source` of ``windows``) lets it visit only the windows near the
    candidate; the result is the same."""
    best, best_ov = None, 0.0
    if index is not None:
        found = index.get(cand["source"])
        near = (
            [found.items[i] for i in found.near(cand["start"], cand["end"] + LOOKAHEAD_S / 2)]
            if found
            else []
        )
    else:
        near = windows
    for w in near:
        if w["source"] != cand["source"]:
            continue
        ov = min(w["end"], cand["end"] + LOOKAHEAD_S / 2) - max(w["start"], cand["start"])
        if ov > best_ov:
            best, best_ov = w, ov
    return best if best_ov >= 2.0 else None


def put_vlm_labels(cands: list[dict[str, Any]]) -> None:
    """Give each of ``cands`` that :func:`set_vlm_label` renamed its label back (``label_vlm``,
    ``label_before_vlm``), unless something else has renamed it since; a rescore names them
    again from the windows it finds."""
    for c in cands:
        if "label_vlm" in c:
            was = c.pop("label_before_vlm", None)
            if was is not None and c.get("label") == c["label_vlm"]:
                c["label"] = was
            del c["label_vlm"]
        else:
            c.pop("label_before_vlm", None)


def set_vlm_label(c: dict[str, Any], win: dict[str, Any] | None) -> None:
    """Name the candidate ``c`` after its events VLM window ``win`` (:func:`best_window`): the
    slug of the window's ``label`` becomes its label (and clip file name), the label it had kept
    in ``label_before_vlm`` and the slug in ``label_vlm`` (:func:`put_vlm_labels` takes it back).
    Only when the window covers at least :data:`VLM_LABEL_COVER` of the candidate (a window
    that only touches it is about something else) and ``c`` has no ``dialogue_title``: the
    dialogue reader's title names the bit of talk the moment was made or widened for, which the
    window, a fixed stretch of picture around it, may only partly cover. The banner words of a
    banner nominee (:func:`seeds`) and the analysis label are the fallbacks, as before."""
    if win is None or c.get("dialogue_title") or not win.get("label"):
        return
    length = c["end"] - c["start"]
    cover = min(win["end"], c["end"]) - max(win["start"], c["start"])
    if length <= 0 or cover < VLM_LABEL_COVER * length:
        return
    slug = title_slug(str(win["label"]), default="")
    if slug and slug != c.get("label"):
        c["label_before_vlm"] = c.get("label")
        c["label_vlm"] = c["label"] = slug


def segments(source: str, language: str | None = None) -> list[dict[str, Any]]:
    """:func:`cutpoint.sources.source_segments` (of the transcript ``language``), or []
    when the source has none or cannot be read."""
    try:
        return sources.source_segments(Path(source), language) or []
    except OSError as err:  # the source is gone (moved, drive disconnected)
        logger.debug("No transcript for %s (%s)", source, err)
        return []


@dataclass(frozen=True)
class Seed:
    """An event that can score, as the start of a candidate (see :func:`seeds`).

    Attributes:
        name: The event type's name, or the sound's (``laughter``, ``cheering``).
        start: Event start (source seconds); ``end``: its end.
        hold: How long it counts as lasting for the clip: a sound its length, an on-screen
            event at most :data:`~cutpoint.events.tails.OCR_HOLD_S`.
        tail_s: The event type's reaction kept after it (None: the style's ``post_roll``).
        whole: A dialogue stretch: its candidate keeps the span as marked (``hold`` long, no
            ``max_len`` cap; see :func:`cutpoint.analyze.nominate_candidates`).
        over: A ``whole`` stretch too long to widen the candidates it overlaps
            (:data:`DIALOGUE_WIDEN_MAX_S`): it stays whole over them (set by :func:`nominate`).
        text: The words on screen of an event of :data:`TEXT_LABEL_TYPES` (``WON ROUND``),
            which name its candidate; "" for the others (named after ``name``).
    """

    name: str
    start: float
    end: float
    hold: float
    tail_s: float | None = None
    whole: bool = False
    over: bool = False
    text: str = ""


def seeds(
    events: list[dict[str, Any]],
    types: tuple[EventType, ...],
    style: tuple[str, ...],
    menu: list[list[float]] | None = None,
    backup: Callable[[dict[str, Any]], bool] | None = None,
    covered: Callable[[Seed], bool] | None = None,
) -> list[Seed]:
    """The events of one source that can score in a project of ``style`` (its name and base):
    those of an event type with a ``score`` that applies and that may ``nominate`` (an
    announcement is boost-only and seeds nothing), and the laughter, scream and
    cheering sounds :func:`event_boost` counts, and the dialogue stretches (``whole`` seeds).
    Events starting in a ``menu`` span are left out, and so is a weak heard laugh nothing backs
    (:func:`laugh_backed`, with ``backup``). The seeds of a type with a ``seed_gap_s`` that no
    candidate covers (``covered``; None: none is) are kept at least that far apart, the best
    first (:func:`_seed_worth`); covered ones are all kept and take no room."""
    out = []
    spaced: list[tuple[int, EventType, tuple[float, ...]]] = []  # index in out, type, worth
    for e in events:
        if any(a <= e["start"] < b for a, b in menu or ()):
            continue
        length = max(0.0, e["end"] - e["start"])
        if e["kind"] == "audio" and e["label"] in REACTION_SOUNDS and e["confidence"]:
            if e["label"] in LAUGH_SOUNDS and not laugh_backed(e, events, backup):
                continue
            out.append(Seed(e["label"].lower(), e["start"], e["end"], length))
            continue
        if e["kind"] in TYPED_KINDS:
            t = first_match(types, e)
            if t and t.nominate and t.score and t.applies(*style):
                text = str(e.get("label") or "") if e.get("type") in TEXT_LABEL_TYPES else ""
                seed = Seed(
                    t.name, e["start"], e["end"], min(length, OCR_HOLD_S), t.tail_s, text=text
                )
                if t.seed_gap_s and not (covered and covered(seed)):
                    spaced.append((len(out), t, _seed_worth(e)))
                out.append(seed)
        elif e["kind"] == "text" and e.get("type") == DIALOGUE_TYPE:
            # the whole stretch as the reader marked it, with no reaction kept after it
            out.append(Seed(f"dialogue-{e['label']}", e["start"], e["end"], length, 0.0, True))
    dropped: set[int] = set()
    kept: dict[str, list[float]] = {}
    for i, t, _ in sorted(spaced, key=lambda x: x[2], reverse=True):
        near = kept.setdefault(t.name, [])
        if any(abs(out[i].start - s) < (t.seed_gap_s or 0.0) for s in near):
            dropped.add(i)
        else:
            near.append(out[i].start)
    return [s for i, s in enumerate(out) if i not in dropped]


def _seed_worth(e: dict[str, Any]) -> tuple[float, ...]:
    """How good an OCR event is as a moment seed among those of its type (higher first): the
    learned announcement words in its line, its confidence, then the earlier one."""
    d = e["details"] if isinstance(e.get("details"), dict) else e
    return (len(d.get("announce_words") or ()), e.get("confidence") or 0.0, -e["start"])


def sound_backed(e: dict[str, Any], events: list[dict[str, Any]]) -> bool:
    """Whether another laughter, scream or cheering sound (with a confidence) of ``events`` is
    within :data:`BACKUP_S` of the audio event ``e``."""
    a, b = e["start"] - BACKUP_S, e["end"] + BACKUP_S
    return any(
        o is not e
        and o["kind"] == "audio"
        and o["label"] in REACTION_SOUNDS
        and o["confidence"]
        and o["end"] >= a
        and o["start"] <= b
        for o in events
    )


def _strong_laugh(e: dict[str, Any]) -> bool:
    """Whether the laugh ``e`` passed the detector's absolute threshold (see :data:`LAUGH_STRONG`)."""
    details = e.get("details")
    if isinstance(details, dict) and isinstance(details.get("relative"), bool):
        return not details["relative"]
    return (e["confidence"] or 0) >= LAUGH_STRONG


def laugh_backed(
    e: dict[str, Any],
    events: list[dict[str, Any]],
    backup: Callable[[dict[str, Any]], bool] | None = None,
) -> bool:
    """Whether the heard laugh ``e`` may make a moment of its own: the detector found it by its
    absolute threshold (not ``details.relative``; without the flag: its confidence is at least
    :data:`LAUGH_STRONG`), or another laughter, scream or cheering sound is near it
    (:func:`sound_backed`), or ``backup(e)`` (the transcript has a laughter word or marker
    near it, or loud speech covers it; asked last, as it reads the caches)."""
    if _strong_laugh(e) or sound_backed(e, events):
        return True
    return bool(backup and backup(e))


def heard_laughter(c: dict[str, Any]) -> bool:
    """Whether laughter was heard in the candidate ``c``: its audio laughter evidence
    (``signals.events.laughter``) is at least :data:`LAUGH_STRONG`. Audio evidence only; the
    transcript's laughter is :func:`cutpoint.transcribe.laughter_hits`."""
    laughter = ((c.get("signals") or {}).get("events") or {}).get("laughter") or 0
    return laughter >= LAUGH_STRONG


def is_nominated(c: dict[str, Any]) -> bool:
    """Whether the candidate ``c`` was nominated by events (see :func:`nominate`)."""
    return bool(((c.get("signals") or {}).get("events") or {}).get("nominated"))


def _set_span(c: dict[str, Any], start: float, end: float) -> None:
    """Give the candidate ``c`` the span ``[start, end]`` (and its ``duration``)."""
    c["start"], c["end"] = start, end
    c["duration"] = round(end - start, 3)


def _set_title(c: dict[str, Any], kept: dict[str, Any], title: str) -> None:
    """Give the widened candidate ``c`` the dialogue stretch's ``title`` (a readable
    ``dialogue_title`` and, as its label, the slug of it); its earlier label is kept in
    ``kept`` (its ``widened_from``) for :func:`restore_widened`. An empty title takes it back."""
    if not title:
        _put_title(c, kept)
        return
    c["dialogue_title"] = title
    if slug := title_slug(title, default=""):  # a title with no letters keeps the label
        kept.setdefault("label", c.get("label"))
        c["label"] = kept["title_label"] = slug


def _put_title(c: dict[str, Any], was: dict[str, Any]) -> None:
    """Take back the title :func:`_set_title` gave ``c``: its label returns unless something
    else has renamed it since."""
    c.pop("dialogue_title", None)
    if (
        "title_label" in was
        and was.get("label") is not None
        and c.get("label") == was["title_label"]
    ):
        c["label"] = was["label"]
    was.pop("title_label", None)


def stretch_title(events: list[dict[str, Any]], source: str, start: float, end: float) -> str:
    """The title of the dialogue stretch of ``events`` inside ``[start, end]`` of ``source``
    that has one, the most confident (the earlier on a tie); "" for none."""
    best, conf = "", -1.0
    for e in sorted(events, key=lambda e: e["start"]):
        if (
            e.get("kind") == "text"
            and e.get("type") == DIALOGUE_TYPE
            and e.get("source") == source
            and e.get("title")
            and e["start"] >= start - 0.01
            and e["end"] <= end + 0.01
            and (e.get("confidence") or 0) > conf
        ):
            best, conf = str(e["title"]), e.get("confidence") or 0
    return best


def _put_text(c: dict[str, Any], was: dict[str, Any]) -> None:
    """Give ``c`` back the transcript snippet it had before it was widened (``was``)."""
    c.pop("dialogue_description", None)
    if "transcript" in was:
        c["transcript"] = was["transcript"]
        if was.get("transcript_unsure"):
            c["transcript_unsure"] = was["transcript_unsure"]
        else:
            c.pop("transcript_unsure", None)


def restore_widened(cands: list[dict[str, Any]]) -> int:
    """Undo :func:`widen_for_dialogue` on ``cands`` (in place): each widened candidate gets its
    own span back (``widened_from``) and the candidates merged into it return. Returns how many
    were widened."""
    back: list[dict[str, Any]] = []
    n = 0
    for c in cands:
        was = c.pop("widened_from", None)
        if isinstance(was, dict):
            _set_span(c, was["start"], was["end"])
            _put_text(c, was)
            _put_title(c, was)
            back += was.get("absorbed") or []
            n += 1
    cands.extend(back)
    return n


def trim_silence(
    spoken: list[tuple[float, float]],
    start: float,
    end: float,
    core: tuple[float, float],
    min_gap: float = WIDEN_SILENCE_S,
) -> tuple[float, float]:
    """``[start, end]`` without the long silences next to ``core`` (a ``(start, end)`` inside it).

    A silence is a stretch of at least ``min_gap`` seconds with none of the ``spoken`` word
    spans (``(start, end)``, in time order). The span starts after the last silence that
    begins before ``core`` and ends before the first silence that ends after it; never inside
    ``core``, so a silence under the moment itself changes nothing."""
    gaps, edge = [], start
    for a, b in spoken:
        if b <= start or a >= end:
            continue
        gaps.append((edge, max(edge, a)))
        edge = max(edge, b)
    gaps.append((edge, end))
    new_start, new_end = start, end
    for a, b in gaps:
        if b - a < min_gap:
            continue
        if a < core[0]:
            new_start = max(new_start, min(b, core[0]))
        if b > core[1]:
            new_end = min(new_end, max(a, core[1]))
    return new_start, new_end


def widen_for_dialogue(
    cands: list[dict[str, Any]],
    by_src: dict[str, list[dict[str, Any]]],
    menu: dict[str, list[list[float]]] | None = None,
    snippet: Callable[[str, float, float], tuple[str, Any] | None] | None = None,
    spoken: Callable[[str], list[tuple[float, float]]] | None = None,
    handled: set[tuple[str, float, float]] | None = None,
) -> int:
    """Widen the candidates of ``cands`` (in place) that a dialogue stretch overlaps to cover
    the whole stretch, in place of a near-duplicate nominee: the union of the candidate's span
    and the stretch's, not cut to ``max_len``. Candidates a stretch overlaps together become one,
    the best scoring (its id and signals kept); the others are kept inside it. This happens only
    when the union of the stretch and all the candidates it overlaps is at most
    :data:`DIALOGUE_WIDEN_MAX_S` long; otherwise the candidates stay as they are (no partial
    widening) and :func:`nominate` makes the stretch a moment of its own. The earlier span
    is kept in ``widened_from`` (with the merged ones, ``absorbed``), so :func:`restore_widened`
    undoes it and a re-run widens from the same bounds. Visual pool candidates and
    ``must_include`` ones (forced crash moments) are left alone.
    The widened span keeps only the part of the stretch that leads into the original moments:
    with ``spoken(source)`` (the ``(start, end)`` of the transcript's words; none: no
    trimming) it starts after a silence of :data:`WIDEN_SILENCE_S` or more before the moment
    and ends before one after it (:func:`trim_silence`). The 90 s limit is checked before
    trimming. The ``(source, start, end)`` of each stretch used is added to ``handled``.
    A stretch that starts in menu time, or no candidate overlaps, is left to :func:`nominate`.
    The widened candidate's transcript is rebuilt over its new span with ``snippet(source,
    start, end)`` (``(text, unsure)``, or None without a transcript); without one it gets the
    stretch's description in ``dialogue_description``. The widened candidate takes the title of
    the most confident stretch that widened it (``dialogue_title``, and its slug as the label;
    :func:`restore_widened` gives the label back). Returns how many candidates were widened."""
    widened: list[dict[str, Any]] = []  # each widened candidate once
    for src, evs in by_src.items():
        stretches = sorted(
            (e for e in evs if e.get("kind") == "text" and e.get("type") == DIALOGUE_TYPE),
            key=lambda e: e["start"],
        )
        for e in stretches:
            if any(a <= e["start"] < b for a, b in (menu or {}).get(src, ())):
                continue
            hits: list[dict[str, Any]] = [
                c
                for c in cands
                if c["source"] == src
                and not is_pool(c)
                and not c.get("must_include")  # a forced crash moment stays as it is
                and not is_nominated(c)
                and c["end"] >= e["start"]
                and c["start"] <= e["end"]
            ]
            if not hits:
                continue
            best = max(hits, key=lambda c: c.get("score_pre_events", c["score"]))
            start = min(e["start"], *(c["start"] for c in hits))
            end = max(e["end"], *(c["end"] for c in hits))
            if end - start > DIALOGUE_WIDEN_MAX_S:
                continue
            if spoken and (words := spoken(src)):
                core = (  # where the moments were before any widening
                    min((c.get("widened_from") or c)["start"] for c in hits),
                    max((c.get("widened_from") or c)["end"] for c in hits),
                )
                start, end = trim_silence(words, start, end, core)
            if any(  # widening across a forced crash would export its footage twice
                c["source"] == src
                and c.get("must_include")
                and c["end"] > start
                and c["start"] < end
                for c in cands
            ):
                continue
            if handled is not None:
                handled.add((src, e["start"], e["end"]))
            if len(hits) == 1 and (start, end) == (best["start"], best["end"]):
                continue
            kept = best.setdefault("widened_from", {"start": best["start"], "end": best["end"]})
            if "transcript" not in kept:  # the first widening keeps the snippet it had
                kept["transcript"] = best.get("transcript", "")
                kept["transcript_unsure"] = best.get("transcript_unsure")
            for c in hits:
                if c is best:
                    continue
                was = c.pop("widened_from", None)  # merged earlier in this pass: as it was
                carry = None
                if isinstance(was, dict):
                    if c.get("dialogue_title") and was.get("title_conf", -1) > kept.get(
                        "title_conf", -1
                    ):  # its stretch's title may be the most confident one
                        carry = (c["dialogue_title"], was["title_conf"])
                    _set_span(c, was["start"], was["end"])
                    _put_text(c, was)
                    _put_title(c, was)
                    kept.setdefault("absorbed", []).extend(was.get("absorbed") or [])
                    if carry:
                        kept["title_conf"] = carry[1]
                        _set_title(best, kept, carry[0])
                kept.setdefault("absorbed", []).append(c)
                cands.remove(c)
            _set_span(best, start, end)
            if e.get("title") and (e.get("confidence") or 0) > kept.get("title_conf", -1):
                kept["title_conf"] = e.get("confidence") or 0  # the most confident title wins
                _set_title(best, kept, str(e["title"]))
            said = snippet(src, start, end) if snippet else None
            if said is not None:
                best["transcript"] = said[0]
                if said[1]:
                    best["transcript_unsure"] = said[1]
                else:
                    best.pop("transcript_unsure", None)
                best.pop("dialogue_description", None)
            else:
                best["dialogue_description"] = e.get("description") or ""
            if all(w is not best for w in widened):
                widened.append(best)
    return len(widened)


def nominate(
    hl: dict[str, Any], ev: dict[str, Any], project: Path, parts: list[GridPart] | None = None
) -> int:
    """:func:`_nominate`, then the candidates in the ad rows of ``ev`` trimmed or dropped
    (:func:`~cutpoint.events.ad_time.mark_ad_time`; every style): after the widening, so a
    widened moment is trimmed too, and before the scores, so they and a vision rating count the
    span that is kept. The marks of an earlier pass (the vision step rescores) are undone first
    (:func:`~cutpoint.events.ad_time.restore_ad_trim`, before :func:`_nominate` undoes the
    widening). Returns :func:`_nominate`'s count."""
    restore_ad_trim(hl.get("candidates", []))
    n = _nominate(hl, ev, project, parts)
    mark_ad_time(hl, ev)
    return n


def _nominate(
    hl: dict[str, Any], ev: dict[str, Any], project: Path, parts: list[GridPart] | None = None
) -> int:
    """Nominate candidates for the events of ``ev`` that can score (:func:`seeds`) and that no
    candidate of ``hl`` covers: none with the event inside ``[start, end]``. An event just
    after a clip counts for that clip too (:func:`event_boost`, ``LOOKAHEAD_S``), but gets a
    window of its own after it. Returns how many nominated candidates ``hl`` has now.

    The style is the analysis's (:func:`analysis_style`: a file without ``style`` uses the
    built-in style :func:`cutpoint.styles.style_name` falls back to, never ``gaming`` by
    default). Open-list styles only (``Style.open_list``): any other style gets none. A nominee is
    scored from the grids of its part (``parts``; None:
    from the caches of the analysis, see :func:`cutpoint.analyze.cached_grid_parts`, so a
    source whose caches are gone gets none), as a picked window there would be, and is then
    rescored with the events like the rest. Its analysis score is at least
    :data:`NOMINEE_FLOOR` (the best few a dialogue stretch made per hour of the part: :data:`DIALOGUE_FLOOR`, see
    :func:`_raised_talk`) of the best other
    candidate's of its source (an event is evidence enough that a quiet window is a moment); the grid score it had stays as ``grid_score``,
    for ties. A whole dialogue stretch over :data:`DIALOGUE_WIDEN_MAX_S` (:func:`is_long_dialogue`)
    has exactly that floor as its analysis score, not the peak of the grids inside it: the best
    short moment in minutes of talk would otherwise rank the whole stretch first. A source with no
    other candidate (or only ones scored 0) has no floor: such a stretch keeps its grid score. The geometry is :func:`cutpoint.analyze.nominate_candidates`'s. Menu time is
    dropped: the events in it, and the windows mostly in it
    (:func:`~cutpoint.events.menu_spans.drop_menu_time`). A part gets at most as many
    candidates in all as its cap (``max_candidates``, else the style's, see
    :func:`cutpoint.analyze.candidate_cap`), the nominees with the best score and boost.

    A dialogue stretch (:func:`seeds`) that a candidate overlaps widens that candidate to cover it
    instead (:func:`widen_for_dialogue`), the candidate's other signals counting as before, when
    the result stays within :data:`DIALOGUE_WIDEN_MAX_S`. A longer stretch that no candidate
    contains is nominated whole with its full length, over the candidates it overlaps (a pool
    candidate it overlaps still covers it).

    Re-running gives the same nominees from the same events and candidates: those of an
    earlier run are replaced, and kept (id, vision rating) when their window is the same.
    A new one has no id (:func:`number_candidates`).
    """
    from cutpoint import analyze  # noqa: PLC0415 - imports this module

    try:  # a deleted user style nominates with its recorded base (logged by the caller)
        style = analysis_style(hl, logging.DEBUG)
    except ValueError:  # an older file without style_base: no style to nominate with
        return 0
    if not style.open_list:
        return 0
    names = style_and_base(hl.get("style") or style.name, hl.get("style_base"))
    cands = hl.get("candidates", [])
    types, menu = resolve(project, ev), source_menu_spans(ev)
    by_src: dict[str, list[dict[str, Any]]] = {}
    for e in ev.get("events", []):
        by_src.setdefault(e["source"], []).append(e)
    restore_widened(cands)  # from the same bounds as the first time, whatever the events now
    language = settings_language(hl)
    heard: dict[str, list[dict[str, Any]]] = {}

    def segs(src: str) -> list[dict[str, Any]]:
        if src not in heard:
            heard[src] = segments(src, language)
        return heard[src]

    def snippet(src: str, a: float, b: float) -> tuple[str, Any] | None:
        """The transcript snippet of ``[a, b]`` as a candidate record has it (None: no transcript)."""
        if not segs(src):
            return None
        said = [w for w in flat_words(segs(src)) if a <= w["start"] <= b]
        return analyze.transcript_snippet(said)

    grids = parts

    def grid_parts() -> list[GridPart]:
        nonlocal grids
        if grids is None:
            grids = analyze.cached_grid_parts(hl, style)
        return grids

    def backed_by_talk(src: str) -> Callable[[dict[str, Any]], bool]:
        """Whether the transcript of ``src`` has a laughter word or marker near a weak laugh, or
        speech under a loud stretch there (:func:`laugh_backed`)."""
        words: list[float] | None = None

        def backed(e: dict[str, Any]) -> bool:
            nonlocal words
            if words is None:
                words = [
                    t for t, _, _ in laughter_hits(flat_words(segs(src)), flat_markers(segs(src)))
                ]
            if any(e["start"] - BACKUP_S <= t <= e["end"] + BACKUP_S for t in words):
                return True
            a, b = e["start"] - 1.0, e["end"] + 1.0
            if not any(s["end"] >= a and s["start"] <= b for s in segs(src) if s.get("text") != ""):
                return False
            for p in grid_parts():
                if str(p.source) == src and p.offset <= e["start"] < p.offset + p.duration:
                    lo = max(0, int((a - p.offset) / analyze.DT))
                    loud = p.signals.sig["loudness"][lo : int((b - p.offset) / analyze.DT) + 1]
                    return bool(loud.size and loud.max() >= LOUD_SPEECH)
            return False

        return backed

    said: dict[str, list[tuple[float, float]]] = {}

    def spoken(src: str) -> list[tuple[float, float]]:
        """The ``(start, end)`` of the words of ``src``'s transcript."""
        if src not in said:
            said[src] = [
                (float(w["start"]), float(w.get("end", w["start"]))) for w in flat_words(segs(src))
            ]
        return said[src]

    handled: set[tuple[str, float, float]] = set()
    widen_for_dialogue(cands, by_src, menu, snippet, spoken, handled)
    old = [c for c in cands if is_nominated(c)]
    kept = [c for c in cands if not is_nominated(c)]
    own = kept
    todo: dict[str, list[Seed]] = {}
    for src, evs in by_src.items():
        mine = [c for c in own if c["source"] == src]
        left = []

        def covers(s: Seed, mine: list[dict[str, Any]] = mine) -> bool:
            return any(s.end >= c["start"] and s.start <= c["end"] for c in mine)

        for s in seeds(
            evs,
            types.get(src, DEFAULT_EVENT_TYPES),
            names,
            menu.get(src),
            backed_by_talk(src),
            covers,
        ):
            hit = [c for c in mine if s.end >= c["start"] and s.start <= c["end"]]
            if not hit:
                left.append(s)
            elif (
                s.whole
                and (src, s.start, s.end) not in handled
                and not any(
                    is_pool(c) or (c["start"] <= s.start + 0.01 and c["end"] >= s.end - 0.01)
                    for c in hit
                )
            ):  # too long to widen what it overlaps (and not inside one): a moment of its own
                left.append(replace(s, over=True))
        if left:
            todo[src] = left
    new: list[dict[str, Any]] = []
    done: set[str] = set()
    if todo:
        explicit = (hl.get("settings") or {}).get("max_candidates")
        for part in grid_parts():
            src = str(part.source)
            lo, hi = part.offset, part.offset + part.duration
            here = [s for s in todo.get(src, []) if lo <= s.start < hi]
            if not here:
                continue
            done.add(src)
            taken = [(c["start"], c["end"]) for c in kept if c["source"] == src]  # pool too
            recs = []
            for c in analyze.nominate_candidates(part, style, here, taken):
                rec = analyze.candidate_record(c, part.index, style)
                rec["signals"]["events"] = {"nominated": c.nominated}
                if has_dialogue_nomination(c.nominated) and (
                    title := stretch_title(by_src[src], src, rec["start"], rec["end"])
                ):
                    rec["dialogue_title"] = title
                    rec["label"] = title_slug(title, default=rec["label"])
                recs.append(rec)
            menu_hl = {
                "style": hl.get("style") or style.name,
                "style_base": hl.get("style_base"),
                "settings": hl.get("settings"),
                "candidates": recs,
            }
            drop_menu_time(menu_hl, ev)
            recs = menu_hl["candidates"]
            # An event is evidence of a moment where nothing is said: its window scores at least
            # a share of the best picked one's, whatever the length of the list, so the boost
            # decides, not the grids.
            base = [c.get("score_pre_events", c["score"]) for c in own if c["source"] == src]
            best = max(base) if base else 0.0
            raised = _raised_talk(recs, part.duration)
            for i, r in enumerate(recs):
                r["grid_score"] = r["score"]
                floor = (DIALOGUE_FLOOR if i in raised else NOMINEE_FLOOR) * best
                # a long stretch has the floor itself, not the best moment inside it; with no
                # scored moment of its own on the source there is no floor: its grid score
                r["score"] = floor if is_long_dialogue(r) and best > 0 else max(r["score"], floor)
            room = analyze.candidate_cap(style, explicit) - sum(
                c["source"] == src and lo <= c["start"] < hi for c in own
            )
            cap = max(0, room)
            if len(recs) > cap:
                src_types = types.get(src, DEFAULT_EVENT_TYPES)
                weights = repeat_weights(by_src[src], src_types, source_spans(hl).get(src))
                span_index = SpanIndex(by_src[src])
                worth = [
                    r["score"]
                    + event_boost(
                        r, by_src[src], src_types, style=names, repeat=weights, index=span_index
                    )[0]
                    for r in recs
                ]
                order = sorted(range(len(recs)), key=lambda i: (-worth[i], -recs[i]["grid_score"]))
                recs = [recs[i] for i in order[:cap]]
            new += recs
        logger.info(
            "Nominated %d candidate(s) for %d event(s) no candidate covers",
            len(new),
            sum(len(v) for v in todo.values()),
        )
    new += [c for c in old if c["source"] in todo and c["source"] not in done]  # no grids now
    same = {(c["source"], round(c["start"], 2), round(c["end"], 2)): c for c in old}
    for r in new:  # an earlier nominee named after its event type takes the banner's words
        was = same.get((r["source"], round(r["start"], 2), round(r["end"], 2)))
        if was is not None and was is not r and was.get("label") in _type_labels(was):
            was["label"] = r["label"]
            if "label_source" in r:
                was["label_source"] = r["label_source"]
    new = [same.get((r["source"], round(r["start"], 2), round(r["end"], 2)), r) for r in new]
    cands[:] = [*kept, *new]  # in place: callers hold the list
    return len(new)


def _raised_talk(recs: list[dict[str, Any]], span_s: float) -> set[int]:
    """The indexes in ``recs`` of the nominees (one part ``span_s`` seconds long, scored from its
    grids) that a dialogue stretch made and that get :data:`DIALOGUE_FLOOR`: the
    max(:data:`DIALOGUE_FLOOR_MIN`, floor(:data:`DIALOGUE_FLOOR_PER_H` x hours + 0.5)) with the best
    grid score (the earlier on a tie)."""
    talk = [
        i
        for i, r in enumerate(recs)
        if has_dialogue_nomination(r["signals"]["events"]["nominated"])
    ]
    k = max(DIALOGUE_FLOOR_MIN, math.floor(DIALOGUE_FLOOR_PER_H * span_s / 3600.0 + 0.5))
    ranked = sorted(talk, key=lambda i: (-recs[i]["score"], recs[i]["start"]))
    return set(ranked[:k])


def _type_labels(c: dict[str, Any]) -> set[str]:
    """The labels a nominee ``c`` gets from the names of the events that nominated it (as
    :func:`cutpoint.analyze.nominate_candidates` names one without a text of its own), and those
    an analysis before #1745 gave it (ASCII)."""
    nominated = ((c.get("signals") or {}).get("events") or {}).get("nominated") or []
    return {slug(str(n), 30) for n in nominated for slug in (slugify, ascii_slug)}


def number_candidates(hl: dict[str, Any]) -> None:
    """Give the candidates of the analysis ``hl`` that have no ``id`` (nominees) the next ``h``
    ids, after the highest id there is or ever was (``settings.last_candidate_id``, so an id of
    a nominee that went away is not given to another window). The ids that exist stay."""
    cands = hl.get("candidates", [])
    if all("id" in c for c in cands):
        return
    settings = hl.setdefault("settings", {})
    ids = [int(str(c["id"])[1:]) for c in cands if re.fullmatch(r"h\d+", str(c.get("id", "")))]
    last = max([settings.get("last_candidate_id") or 0, *ids])
    for i, c in enumerate(cands):
        if "id" not in c:
            last += 1
            cands[i] = {"id": f"h{last:03d}", **c}
    settings["last_candidate_id"] = last


def rescore_highlights(project: Path) -> int:
    """Rescore ``<project>/highlights.json`` from ``events.json``, after the candidates in
    menu time are dropped or trimmed (:func:`~cutpoint.events.menu_spans.drop_menu_time`).
    Those in ad time are dropped or trimmed from their own spans again (:func:`nominate`), and
    the dropped ones go after the other scored ones.

    The project's ``style`` (its name or, for a learned style, its base) gates
    event types limited to some styles. For a source with an event type whose
    ``reaction`` applies, its cached transcript segments are loaded once
    (:func:`cutpoint.sources.source_segments`).

    Returns:
        Number of candidates whose score changed (0 if either file is missing).
    """
    hl = projectfiles.load_highlights(project)
    ev = cache.load_json(project / projectfiles.EVENTS_JSON)
    if not hl or not ev:
        return 0
    # ad trims undone, then widened spans back to their own: the menu check below sees the real
    # candidates, and nominate widens and trims them again
    restore_ad_trim(hl.get("candidates", []))
    restore_widened(hl.get("candidates", []))
    from cutpoint.backends import saved_settings  # noqa: PLC0415 (requests: off the CLI import)

    backup = project / PRE_EVENTS
    if not backup.exists() and not hl.get("settings", {}).get("events_rescored"):
        # one-time copy of the untouched analysis, without an Ollama login (A639)
        cache.save_json(backup, saved_settings(copy.deepcopy(hl)), durable=True)
    drop_menu_time(hl, ev)
    changed = rescore(hl, ev, project)
    cands = hl.get("candidates", [])
    if any(is_ad_dropped(c) for c in cands):  # after the scored ones, before the visual pool
        cands[:] = sorted((c for c in cands if not is_pool(c)), key=is_ad_dropped) + [
            c for c in cands if is_pool(c)
        ]
    number_candidates(hl)
    selfcheck.apply(hl, ev)  # warns; changes no score (#1073)
    cache.save_json(project / HIGHLIGHTS, saved_settings(hl), durable=True)
    logger.info(
        "Rescored %d of %d candidates from events.json", changed, len(hl.get("candidates", []))
    )
    return changed


def rescore(
    hl: dict[str, Any], ev: dict[str, Any], project: Path, parts: list[GridPart] | None = None
) -> int:
    """:func:`rescore_highlights` in memory: rescore the analysis ``hl`` of ``project``
    from the events ``ev`` (an events.json object); returns the candidates changed.

    The scorer's bonus stage (:func:`cutpoint.scorer.rescore_events`), with the evidence of
    this module. ``parts``: the grids of the analysed sources for :func:`nominate` (None:
    from their caches)."""
    return scorer.rescore_events(hl, ev, project, parts)
