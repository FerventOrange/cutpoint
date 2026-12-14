"""The lengths a whole edit may have for the length the user asked: one window that the AI Chat's
proposal check, its send-back and its fill (:mod:`cutpoint.assistant.topup`) share (#1782)."""

from __future__ import annotations

from cutpoint.assistant.intent import AT_LEAST, AT_MOST

TOLERANCE = 0.15  # a length this share over or under an "about" length is outside it


def length_window(target: float | None, bound: str) -> tuple[float | None, float | None]:
    """``(low, high)``: the lengths an edit may have for ``target`` seconds asked with ``bound``
    (None: no bound on that side). About a length: within :data:`TOLERANCE` of it; at most: up
    to it, no lower bound; at least: from it to :data:`TOLERANCE` over it (#1782). ``(None,
    None)`` without a target."""
    if not target:
        return None, None
    if bound == AT_MOST:
        return None, target
    if bound == AT_LEAST:
        return target, target * (1 + TOLERANCE)
    return target * (1 - TOLERANCE), target * (1 + TOLERANCE)
