"""The ads rule's mark on a candidate (:mod:`cutpoint.events.ad_time`): its ``ad_status``.

Stdlib only, so the default fit, the planning, the vision step and the AI Chat's offers import it
without a cycle through :mod:`cutpoint.events`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

TRIMMED = "trimmed"  # the ``ad_status`` of a moment cut down to the part outside the ads
DROPPED = "dropped"  # the ``ad_status`` of a moment left out of the automatic picks


def is_ad_dropped(c: Mapping[str, Any]) -> bool:
    """Whether the candidate ``c`` lies in an ad and no automatic pick takes it."""
    return c.get("ad_status") == DROPPED
