"""The one rule set for a review's segment list (``{id, source, start, end, label, exact?,
piece_of?}``, and the per-row edge settings of :data:`ROW_FLAGS`).

The review UI (``cutpoint.ui.validate_segments``) and the AI Chat's ops
(``cutpoint.assistant.ops``) both check a sequence with :func:`check_segments`, so they cannot
disagree about what a valid sequence is. Each caller words the errors itself: ``fail`` turns the
broken rule into its own exception (an HTTP 400 for the UI, an ``OpsError`` for the chat).
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Callable
from typing import Any

from cutpoint.clips import too_short

MAX_SEGMENTS = 500  # segments in one review
LABEL_MAX = 200  # characters in a segment's label

# fail(rule, i, row, **info) -> the exception to raise. ``i`` counts from 1; ``row`` is the
# segment (None for the list rules). The rules, in the order they are checked, and their info:
#   list, count, object, id, source, number (key), range (start, end), unreadable,
#   past (end, duration), label, exact, flag (key)
Fail = Callable[..., Exception]

# A row's own edge settings (#1467), kept only at the value that differs from the default:
# ``smart_tail`` / ``speech_aware`` false turn the smart tail (event tails too) or the
# speech-aware pass off for that whole clip; ``sticky_start`` / ``sticky_end`` true keep that
# edge where the user dragged it (neither moves it; the other edge still adjusts).
ROW_FLAGS = {"smart_tail": False, "speech_aware": False, "sticky_start": True, "sticky_end": True}


def _is_id(v: Any) -> bool:
    """Whether ``v`` can be a segment id."""
    return isinstance(v, str) and 0 < len(v) <= 64


def own_padding(row: dict[str, Any]) -> dict[str, float]:
    """The padding overrides of a sequence row whose own smart edges are off (its
    ``smart_tail`` and ``speech_aware`` false, the toggle of ``cutpoint ui``): none at either
    edge, as padding adds only to edges Cutpoint chose (#1467). Read before the export's own
    offs are merged into the rows, which look the same; a sticky edge's is dropped in
    :func:`cutpoint.clips.plan_edges`."""
    off = row.get("smart_tail") is False and row.get("speech_aware") is False
    return {"extend_start": 0.0, "extend_end": 0.0} if off else {}


def moment_id(source: str, start: float, end: float) -> str:
    """The page's id of the moment ``source`` ``start``-``end``: a hash of the source's real
    path and the span, so saved trims, sequences and drafts stay attached to the interval
    whatever the CLI ranks (``h001``) become after an analysis or a re-rank. The AI Chat's
    found moments (:mod:`cutpoint.assistant.lookfor`) take the same id."""
    return span_id(os.path.realpath(source), start, end)


def span_id(real: str, start: float, end: float) -> str:
    """:func:`moment_id` of the source whose real path is ``real``."""
    key = f"{real}|{float(start)}|{float(end)}"
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def check_segments(
    raw: Any,
    *,
    has_source: Callable[[str], bool],
    duration: Callable[[str], float | None],
    fail: Fail,
) -> list[dict[str, Any]]:
    """``raw`` cleaned (``exact`` kept only when true, a :data:`ROW_FLAGS` key only at its
    non-default value, ``piece_of``, the clip a tighten piece was cut from, only as an id);
    else ``fail(rule, ...)`` is raised.

    Args:
        raw: The segment list.
        has_source: Whether a source path is part of the project.
        duration: Seconds of a project source, asked only once a segment's times pass (None:
            cannot be read).
        fail: Builds the exception for a broken rule.
    """
    if not isinstance(raw, list):
        raise fail("list", 0, None)
    if len(raw) > MAX_SEGMENTS:
        raise fail("count", 0, None)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            raise fail("object", i, item)
        sid, label = item.get("id"), item.get("label", "segment")
        if not isinstance(sid, str) or not 0 < len(sid) <= 64 or sid in seen:
            raise fail("id", i, item)
        seen.add(sid)
        source = item.get("source")
        if not isinstance(source, str) or not has_source(source):
            raise fail("source", i, item)
        times: list[float] = []
        for key in ("start", "end"):
            v = item.get(key)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise fail("number", i, item, key=key)
            times.append(float(v))
        start, end = times
        if start < 0 or too_short(start, end):
            raise fail("range", i, item, start=start, end=end)
        length = duration(source)
        if length is None:
            raise fail("unreadable", i, item)
        if end > length + 0.01:
            raise fail("past", i, item, end=end, duration=length)
        if not isinstance(label, str) or len(label) > LABEL_MAX:
            raise fail("label", i, item)
        exact = item.get("exact", False)
        if not isinstance(exact, bool):
            raise fail("exact", i, item)
        for key in ROW_FLAGS:
            if key in item and not isinstance(item[key], bool):
                raise fail("flag", i, item, key=key)
        out.append(
            {
                "id": sid,
                "source": source,
                "start": round(start, 3),
                "end": round(end, 3),
                "label": "".join(c for c in label if c.isprintable()).strip() or "segment",
                # a word splice: exported at exactly its edges and joined with hard cuts
                **({"exact": True} if exact else {}),
                **{k: v for k, v in ROW_FLAGS.items() if item.get(k) is v},
                # the clip a tighten piece was cut from: fit_to removes its pieces as one
                **({"piece_of": item["piece_of"]} if _is_id(item.get("piece_of")) else {}),
            }
        )
    return out
