"""The lengths a whole edit may have for the length the user asked: one window that the AI Chat's
proposal check, its send-back and its fill (:mod:`cutpoint.assistant.topup`) share (#1782)."""

from __future__ import annotations

from cutpoint.assistant.amounts import tolerance
from cutpoint.assistant.intent import AT_LEAST, AT_MOST, BETWEEN

TOLERANCE = 0.15  # a length this share over or under an "about" length is outside it


def length_window(
    target: float | None, bound: str, high: float | None = None
) -> tuple[float | None, float | None]:
    """``(low, high)``: the lengths an edit may have for ``target`` seconds asked with ``bound``
    (None: no bound on that side). About (and exactly) a length: within :data:`TOLERANCE` of it;
    at most: up to it, no lower bound; at least: from it to :data:`TOLERANCE` over it (#1782);
    between ``target`` and ``high``: from fit_to's :func:`amounts.tolerance` under the shorter
    end, where fit_to stops, to the longer end (#1787), as about ``target`` without ``high``.
    ``(None, None)`` without a target."""
    if not target:
        return None, None
    if bound == AT_MOST:
        return None, target
    if bound == AT_LEAST:
        return target, target * (1 + TOLERANCE)
    if bound == BETWEEN and high is not None:
        return target - tolerance(target), high
    return target * (1 - TOLERANCE), target * (1 + TOLERANCE)
