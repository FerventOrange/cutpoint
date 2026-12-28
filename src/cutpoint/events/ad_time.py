"""Ad time in highlight candidates (#1862).

The ads step marks the ad and sponsor reads of the speech as events.json rows
(:func:`cutpoint.events.report.is_ad`). One rule (:func:`mark_ad_time`): the part of the
moment outside the ads is kept (``ad_status: "trimmed"``), the longer side when an ad is in
the middle (the longest stretch outside them with several); a moment left shorter than its
style's minimum, or covered by ads for half its length or more, is dropped from the automatic
picks (still listed, ``ad_status: "dropped"``). :func:`restore_ad_trim` undoes
it, so each re-rank marks the candidates from their own spans again. events.json is only read.

Known limit: for action-cam the mark runs after the grid scores and nothing scores again, so a
trimmed action-cam moment keeps the score of its span before the trim.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from cutpoint import sources
from cutpoint.ad_mark import DROPPED, TRIMMED
from cutpoint.events.menu_spans import _overlap, _retranscribe, _style
from cutpoint.intervals import overlap
from cutpoint.pool_record import is_pool
from cutpoint.styles import STYLES
from cutpoint.vision_record import sync_vision

logger = logging.getLogger(__name__)

AD_DROP_SHARE = 0.5  # a moment with at least this share of ad time is dropped (as menu time)
MAX_AD_SPANS = 3  # the ``ad_spans`` a candidate lists: enough to name its ads in a row of the UI
# the minimum length of a trimmed moment when the analysis has no usable style (a deleted user
# style without a recorded base): a trim is never refused for lack of a style, and the shortest
# floor of the built-in styles is the least destructive
FALLBACK_MIN_LEN = min(s.min_len for s in STYLES.values())
AD_FIELDS = ("ad_status", "ad_share", "ad_spans", "ad_trimmed_from")
# the source-time limits of a moment's lead-in and tails (``cutpoint.clips.BOUND_KEYS``, not
# imported: clips imports the scoring that imports this module) a trim holds at its ads
BOUND_KEYS = ("min_start", "max_end")


def source_ad_spans(ev: dict[str, Any]) -> dict[str, list[tuple[float, float, str]]]:
    """The ad rows of the events.json object ``ev`` per source: ``(start, end, reason)`` in time
    order, the rows shorter than the ads step's ``MIN_AD_S`` left out."""
    # lazy: both import the scoring module, which imports this one
    from cutpoint.events.ads import MIN_AD_S  # noqa: PLC0415
    from cutpoint.events.report import is_ad  # noqa: PLC0415

    out: dict[str, list[tuple[float, float, str]]] = {}
    for e in ev.get("events") or []:
        if not isinstance(e, dict) or not is_ad(e):
            continue
        try:
            start, end = float(e["start"]), float(e["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end - start >= MIN_AD_S:
            row = (start, end, str(e.get("description") or ""))
            out.setdefault(str(e.get("source")), []).append(row)
    for rows in out.values():
        rows.sort()  # the same marks in any order of the rows
    return out


def span_ad_share(
    by_src: dict[str, list[tuple[float, float, str]]], source: str, start: float, end: float
) -> float:
    """The share (0-1) of ``[start, end]`` of ``source`` in its ad rows ``by_src`` (of
    :func:`source_ad_spans`); 0 for an empty span."""
    rows = by_src.get(str(source))
    if not rows or end <= start:
        return 0.0
    return min(1.0, _overlap(start, end, _joined(rows)) / (end - start))


def _joined(rows: list[tuple[float, float, str]]) -> list[list[float]]:
    """The time-ordered ``rows`` as spans, overlapping ones joined (no second counted twice)."""
    spans: list[list[float]] = []
    for a, b, _ in rows:
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    return spans


def _kept_span(
    start: float, end: float, spans: list[list[float]], min_len: float
) -> tuple[float, float] | None:
    """The longest stretch of ``[start, end]`` outside the ad ``spans`` (time-ordered, joined):
    before, between or after them, the earliest of equal ones. An ad over an edge leaves the rest,
    one in the middle the longer side. None when it is shorter than ``min_len``: one moment
    stays one, never split. (A stretch before ``start`` or past ``end`` has a negative length
    and is never the longest one kept.)"""
    sides, edge = [], start
    for x, y in spans:
        if x >= end:
            break
        if y > edge:
            sides.append((edge, x))
            edge = y
    sides.append((edge, end))
    best = max(sides, key=lambda s: s[1] - s[0])
    return best if best[1] - best[0] >= min_len else None


def restore_ad_trim(cands: list[dict[str, Any]]) -> int:
    """Undo :func:`mark_ad_time` on ``cands`` (in place): the ``ad_*`` fields go and a trimmed
    candidate gets its span and transcript back (``ad_trimmed_from``), its ``min_start`` /
    ``max_end`` as they were before the trim (none: none), and the vision rating of that span
    (:func:`cutpoint.vision_record.sync_vision`). Returns how many were trimmed."""
    n = 0
    for c in cands:
        was = c.pop("ad_trimmed_from", None)
        for key in AD_FIELDS:
            c.pop(key, None)
        if not isinstance(was, dict):
            continue
        for key in BOUND_KEYS:  # the trim's bounds go even when the span below cannot be read
            if key in was:
                c[key] = was[key]
            else:
                c.pop(key, None)
        try:
            start, end = float(was["start"]), float(was["end"])
        except (KeyError, TypeError, ValueError):  # edited by hand: the span stays
            continue
        c["start"], c["end"], c["duration"] = start, end, round(end - start, 3)
        for key in ("transcript", "transcript_unsure"):
            if was.get(key) is not None:
                c[key] = was[key]
            else:
                c.pop(key, None)
        sync_vision(c)
        n += 1
    return n


def mark_ad_time(hl: dict[str, Any], ev: dict[str, Any] | None) -> int:
    """Drop and trim the candidates of the analysis ``hl`` in the ad rows of ``ev``.

    A candidate with ad time gets ``ad_share`` (of its span) and ``ad_spans`` (its first
    :data:`MAX_AD_SPANS` ad rows). A ``must_include``, ``crash_forced`` or visual pool one is
    left at that. Any other with at least :data:`AD_DROP_SHARE` of ad time is dropped
    (``ad_status: "dropped"``, its span as it is); else it is cut to :func:`_kept_span`, or
    dropped when that is shorter than the style's ``min_len`` (no usable style:
    :data:`FALLBACK_MIN_LEN`). A
    trimmed one (``ad_status: "trimmed"``) keeps its span before in ``ad_trimmed_from``, an
    edge it got at an ad becomes its ``min_start`` / ``max_end`` (the export never extends it
    back into the ad), and its transcript snippet, keywords and vision rating follow the new
    span (as with menu time). Run :func:`restore_ad_trim` first on candidates marked before.
    Returns the candidates dropped or trimmed; without ad rows nothing changes.
    """
    by_src = source_ad_spans(ev or {})
    if not by_src:
        return 0
    style = _style(hl)  # a deleted style: its recorded base (``style_base``)
    min_len = style.min_len if style is not None else FALLBACK_MIN_LEN
    settings = hl.get("settings") or {}
    language, model = settings.get("language"), settings.get("whisper_model")
    segments: dict[str, list[dict[str, Any]] | None] = {}  # loaded once per source
    counts = {DROPPED: 0, TRIMMED: 0}
    for c in hl.get("candidates") or []:
        rows = by_src.get(str(c["source"]))
        if not rows:
            continue
        spans = _joined(rows)
        start, end = float(c["start"]), float(c["end"])
        length = end - start
        ad = _overlap(start, end, spans)
        if ad <= 0 or length <= 0:
            continue
        c["ad_share"] = round(min(1.0, ad / length), 3)
        inside = [r for r in rows if overlap(start, end, r[0], r[1]) > 0][:MAX_AD_SPANS]
        c["ad_spans"] = [{"start": a, "end": b, "reason": why} for a, b, why in inside]
        if c.get("must_include") or c.get("crash_forced") or is_pool(c):
            continue
        kept = None if ad >= AD_DROP_SHARE * length else _kept_span(start, end, spans, min_len)
        if kept is None:
            c["ad_status"] = DROPPED
            counts[DROPPED] += 1
            continue
        c["ad_status"] = TRIMMED
        counts[TRIMMED] += 1
        c["ad_trimmed_from"] = {
            "start": c["start"],
            "end": c["end"],
            "transcript": c.get("transcript"),
            "transcript_unsure": c.get("transcript_unsure"),
            **{k: c[k] for k in BOUND_KEYS if k in c},  # a bound it had: restored as it was
        }
        c["start"], c["end"] = kept
        c["duration"] = round(kept[1] - kept[0], 3)
        # an edge the trim put at an ad holds there: no lead-in, tail, padding or speech move
        # of the export or of ``extend`` goes back into the ad (#1862); equal to the stored
        # edge, never inside the moment, and never looser than a bound it had
        if kept[0] > start:
            c["min_start"] = max(c.get("min_start", kept[0]), kept[0])
        if kept[1] < end:
            c["max_end"] = min(c.get("max_end", kept[1]), kept[1])
        sync_vision(c)  # frames rated over the old span: the rating goes stale
        src = str(c["source"])
        if src not in segments:
            try:
                segments[src] = sources.source_segments(Path(src), language, model)
            except OSError as err:  # the source is gone (moved, drive disconnected)
                logger.debug("No transcript for %s (%s)", src, err)
                segments[src] = None
        if style is not None:  # no style to match keywords with: the old snippet stays
            _retranscribe(c, segments[src], style)
    if counts[DROPPED] or counts[TRIMMED]:
        logger.info("Ads in candidates: %d dropped, %d trimmed", counts[DROPPED], counts[TRIMMED])
    return counts[DROPPED] + counts[TRIMMED]
