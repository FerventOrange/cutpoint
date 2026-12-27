"""The default moment selection: the best moments that fit a style's ``target_total``.

One rule shared by ``analyze`` and the ``events`` re-rank (which count ``suggested_top``) and
by :func:`cutpoint.planning.select_moments` (which picks the moments of ``clips`` without
``--top``, ``--ids`` or ``--max-total``), so the count and the selection cannot drift apart.

Nothing here reads files.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from cutpoint.ad_mark import is_ad_dropped
from cutpoint.config import path_key
from cutpoint.dialogue_mark import is_nominated_dialogue, is_widened
from cutpoint.intervals import overlaps

CLASH_SHARE = (
    0.5  # an automatic pick skips a candidate overlapping a pick by this share of the shorter
)
# An automatic pick skips a candidate longer than this share of the target (#1071), so one long
# moment does not fill most of the edit. Every built-in style's max_len is within it (gaming 12 s
# of 90, funny 20 of 60, commentary 120 of 750). A dialogue stretch (:func:`is_dialogue`) is
# exempt: analyze keeps it whole on purpose, so it is taken while it fits the target (#1479).
FIT_SHARE = 1 / 3


def span_overlaps(a: dict[str, Any], b: dict[str, Any]) -> bool:
    same = path_key(str(a["source"])) == path_key(str(b["source"]))
    return same and overlaps(a["start"], a["end"], b["start"], b["end"])


def clashes(c: dict[str, Any], picked: Iterable[dict[str, Any]]) -> bool:
    """Whether ``c`` mostly overlaps a moment of ``picked`` from the same source: by at least
    :data:`CLASH_SHARE` of the shorter one (a candidate without a span, as in a hand-written
    highlights.json, overlaps nothing)."""
    keys = ("source", "start", "end")
    if not all(k in c for k in keys):
        return False
    return any(
        all(k in p for k in keys)
        and span_overlaps(c, p)
        and min(c["end"], p["end"]) - max(c["start"], p["start"])
        >= CLASH_SHARE * min(c["end"] - c["start"], p["end"] - p["start"])
        for p in picked
    )


def length(c: dict[str, Any]) -> float:
    """A candidate's length in seconds (``duration`` when it has no span)."""
    if "start" in c and "end" in c:
        return float(c["end"] - c["start"])
    return float(c["duration"])


def is_dialogue(c: dict[str, Any]) -> bool:
    """Whether ``c`` is a dialogue stretch: a candidate a talk stretch widened
    (``widened_from``) or nominated (a ``dialogue-`` entry in ``signals.events.nominated``)."""
    return is_widened(c) or is_nominated_dialogue(c)


def pick_best(
    ordered: Iterable[dict[str, Any]],
    *,
    count: int | None = None,
    total: float | None = None,
    max_len: float | None = None,
    clash: bool = True,
) -> list[dict[str, Any]]:
    """The candidates of ``ordered`` (best first) that are taken, in that order: a candidate is
    skipped when it is longer than ``max_len`` (not a dialogue stretch, :func:`is_dialogue`),
    does not fit in the room left of ``total``
    seconds, or (``clash``) mostly overlaps a pick (:func:`clashes`); picking stops at
    ``count`` picks. A ``must_include`` candidate is always taken, past ``total`` too (but not
    past ``count``). A limit that is None does not apply."""
    picked: list[dict[str, Any]] = []
    used = 0.0
    for c in ordered:
        if count is not None and len(picked) >= count:
            break
        if not c.get("must_include") and (
            (max_len is not None and length(c) > max_len and not is_dialogue(c))
            or (total is not None and used + length(c) > total)
            or (clash and clashes(c, picked))
        ):
            continue
        picked.append(c)
        if total is not None:
            used += length(c)
    return picked


def fit_target(candidates: Iterable[dict[str, Any]], target: float) -> list[dict[str, Any]]:
    """The default pick: the best candidates whose lengths fit in ``target`` seconds.

    ``candidates`` are the scored (not visual pool) moments; one in an ad
    (:func:`~cutpoint.ad_mark.is_ad_dropped`) is never taken. They are taken must-include first,
    then best score first (a tie keeps the given order). A candidate longer than
    :data:`FIT_SHARE` of ``target`` (unless it is a dialogue stretch, :func:`is_dialogue`), that
    does not fit in the room left, or that mostly overlaps
    a pick from the same source, is skipped and the next one is tried. A ``must_include`` candidate is always kept, even past ``target``. When nothing is
    picked, the best candidate is, so the edit is never empty. Returns the picks in that order.
    """
    ordered = sorted(
        (c for c in candidates if not is_ad_dropped(c)),
        key=lambda c: (not c.get("must_include"), -c["score"]),
    )
    picked = pick_best(ordered, total=target, max_len=FIT_SHARE * target)
    return picked or ordered[:1]
