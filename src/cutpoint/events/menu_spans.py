"""Menu time in highlight candidates.

The OCR layer flags menu and scoreboard frames (:func:`cutpoint.events.menu_rules.menu_rules`)
and records them per source as ``menu_spans`` in its stats (``events.json``:
``stats.ocr.<source key>.menu_spans``, ``[start, end]`` in source seconds; the key is the
file name, see :func:`ocr_stats_key`). A candidate
that lies mostly in menu time is dropped; one that starts or ends in a menu span is
trimmed to the gameplay part, when what is left is long enough for the style
(:func:`drop_menu_time`).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from cutpoint import sources
from cutpoint.intervals import overlap
from cutpoint.styles import Style, analysis_style
from cutpoint.utils import ascii_slug, slugify
from cutpoint.vision_record import sync_vision

logger = logging.getLogger(__name__)

MENU_DROP_SHARE = 0.5  # a candidate with at least this share of menu time is dropped


def merge_menu_frames(times: Iterable[float], fps: float) -> list[list[float]]:
    """The menu frames at ``times`` (seconds) of a read at ``fps`` as ``[start, end]`` spans:
    frames one read interval apart join, and each frame lasts one interval."""
    step = 1.0 / fps
    spans: list[list[float]] = []
    last = None
    for t in sorted(times):
        if last is not None and t - last <= 1.5 * step:
            spans[-1][1] = t + step
        else:
            spans.append([t, t + step])
        last = t
    return [[round(a, 2), round(b, 2)] for a, b in spans]


def ocr_stats_key(path: str | Path, paths: Iterable[str | Path]) -> str:
    """The key of the source ``path`` in the OCR stats of events.json (``stats.ocr``) among
    the sources ``paths``: its file name, or for a file name two of them share the name and
    a digest of its path alone (``str(Path(path))``, the form events.json ``sources`` holds),
    so the key stays the same when the file is offline, remapped or touched later."""
    name = Path(path).name
    if sum(Path(p).name == name for p in paths) < 2:
        return name
    digest = hashlib.sha1(str(Path(path)).encode("utf-8")).hexdigest()[:8]
    return f"{name}~{digest}"


def source_menu_spans(ev: dict[str, Any]) -> dict[str, list[list[float]]]:
    """The menu spans of each source path of the events.json object ``ev`` that has some
    (its OCR stats under :func:`ocr_stats_key`). A source whose stats are not found while
    one of its file name has menu spans (an events.json written before same-named sources
    got keys of their own) gets none: one INFO line names them."""
    paths = [str(p) for p in ev.get("sources") or []]
    stats = ((ev.get("stats") or {}).get("ocr")) or {}
    out: dict[str, list[list[float]]] = {}
    skipped: set[str] = set()
    for p in paths:
        st = stats.get(ocr_stats_key(p, paths))
        if isinstance(st, dict) and st.get("menu_spans"):
            out[p] = st["menu_spans"]
            continue
        old = stats.get(Path(p).name)
        if isinstance(old, dict) and old.get("menu_spans"):
            skipped.add(Path(p).name)
    if skipped:
        logger.info(
            "Menu time not trimmed in %s: sources of one file name share their HUD stats "
            "(run events again to read them apart)",
            ", ".join(sorted(skipped)),
        )
    return out


def _overlap(a: float, b: float, spans: list[list[float]]) -> float:
    """Seconds of ``[a, b]`` inside ``spans``."""
    return sum(overlap(a, b, x, y) for x, y in spans)


def _style(hl: dict[str, Any]) -> Style | None:
    """The style of the analysis ``hl`` (a deleted user style: its recorded base; a file without
    ``style``: the built-in style :func:`cutpoint.styles.style_name` falls back to, see
    :func:`cutpoint.styles.analysis_style`); None when there is none to use."""
    try:
        return analysis_style(hl, logging.DEBUG)
    except ValueError:
        return None


def _retranscribe(c: dict[str, Any], segments: list[dict[str, Any]] | None, st: Style) -> None:
    """The transcript snippet of trimmed ``c`` from the cached ``segments`` (kept without).

    Its ``signals.keywords`` keep only the phrases still said in it (matched as analyze
    matches them), and a label named after a dropped one becomes what analyze gives the
    trimmed span: its strongest remaining keyword, else the label without one.
    """
    if segments is None:
        return
    from cutpoint.analyze import (  # noqa: PLC0415
        PROFANE,
        label_for,
        transcript_snippet,
    )
    from cutpoint.transcribe import flat_markers, keyword_hits, laughter_hits  # noqa: PLC0415

    said = [w for s in segments for w in s.get("words", []) if c["start"] <= w["start"] <= c["end"]]
    c["transcript"], unsure = transcript_snippet(said)
    c.pop("transcript_unsure", None)
    if unsure:
        c["transcript_unsure"] = unsure
    signals = c.get("signals") or {}
    if not signals.get("keywords"):
        return
    marks = [m for m in flat_markers(segments) if c["start"] <= m["start"] <= c["end"]]
    hits = sorted(keyword_hits(said, st.keywords) + laughter_hits(said, marks), key=lambda h: -h[1])
    still = {p for *_, p in hits}
    dropped = [k for k in signals["keywords"] if k not in still]
    if not dropped:
        return
    signals["keywords"] = [k for k in signals["keywords"] if k in still]
    # ASCII: the label of an analysis before #1745
    if c.get("label") not in {slug(k, 30) for k in dropped for slug in (slugify, ascii_slug)}:
        return
    strong = [p for _, w, p in hits if w >= 0.5 and p not in PROFANE and p in signals["keywords"]]
    c["label"] = label_for(signals, st, strong[0] if strong else None)
    said = bool(strong) and c["label"] == slugify(strong[0], 30, "")
    c["label_source"] = "keyword" if said else "analysis"  # see analyze.candidate_record


def drop_menu_time(hl: dict[str, Any], ev: dict[str, Any]) -> None:
    """Drop and trim the candidates of the analysis ``hl`` in the menu spans of ``ev``.

    A candidate with at least :data:`MENU_DROP_SHARE` of its time in menu spans is
    dropped. Otherwise a start in a menu span moves to the span's end, then an end in
    one to its start, each only when at least the style's ``min_len`` is left; its
    ``duration``, transcript snippet (from the analysis's ``whisper_model``), keywords
    and a label named after a cut-off keyword follow (:func:`_retranscribe`), and a vision
    rating of the old span goes stale (:func:`cutpoint.vision_record.sync_vision`). Menu time
    only in the middle stays. A ``must_include`` candidate (a forced crash) is left as it is.
    One INFO line per source with menu time in its candidates (counts and seconds).
    """

    by_src = source_menu_spans(ev)
    if not by_src:
        return
    style = _style(hl)
    min_len = style.min_len if style is not None else float("inf")  # unknown: never trimmed
    settings = hl.get("settings") or {}
    language, model = settings.get("language"), settings.get("whisper_model")
    segments: dict[str, list[dict[str, Any]] | None] = {}  # loaded once per source
    counts: dict[str, list[float]] = {}  # dropped, s, trimmed, s cut, kept, menu s kept
    kept = []
    for c in hl.get("candidates", []):
        spans = by_src.get(c["source"])
        menu = _overlap(c["start"], c["end"], spans) if spans else 0.0
        if not spans or menu <= 0 or c.get("must_include"):  # a forced crash moment stays
            kept.append(c)
            continue
        n = counts.setdefault(c["source"], [0, 0.0, 0, 0.0, 0, 0.0])
        length = c["end"] - c["start"]
        if menu >= MENU_DROP_SHARE * length:
            n[0], n[1] = n[0] + 1, n[1] + length
            continue
        start, end = c["start"], c["end"]
        for x, y in spans:
            if x <= start < y and end - y >= min_len:
                start = y
        for x, y in spans:
            if x < end <= y and x - start >= min_len:
                end = x
        if (start, end) != (c["start"], c["end"]):
            n[2], n[3] = n[2] + 1, n[3] + length - (end - start)
            c["start"], c["end"] = start, end
            c["duration"] = round(end - start, 3)
            sync_vision(c)  # frames rated over the old span: the rating goes stale
            if c["source"] not in segments:
                try:
                    segments[c["source"]] = sources.source_segments(
                        Path(c["source"]), language, model
                    )
                except OSError as err:  # the source is gone (moved, drive disconnected)
                    logger.debug("No transcript for %s (%s)", c["source"], err)
                    segments[c["source"]] = None
            if style is not None:  # never None here: only a known style trims
                _retranscribe(c, segments[c["source"]], style)
        left = _overlap(start, end, spans)
        if left > 0:
            n[4], n[5] = n[4] + 1, n[5] + left
        kept.append(c)
    hl["candidates"] = kept
    for src, (dropped, drop_s, trimmed, cut_s, inside, inside_s) in counts.items():
        logger.info(
            "%s: menu time in candidates: %d dropped (%.1fs), %d trimmed (%.1fs cut), "
            "%d kept with %.1fs of menu time inside",
            Path(src).name,
            dropped,
            drop_s,
            trimmed,
            cut_s,
            inside,
            inside_s,
        )
