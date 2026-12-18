"""What marks a candidate as a dialogue stretch, in one place.

A talk stretch nominates a candidate (a ``dialogue-<kind>`` entry in ``signals.events.nominated``)
or widens one (``widened_from``). Callers combine the two as they need: a whole nominee
(:func:`is_nominated_dialogue`), a widened candidate (:func:`is_widened`), or either.
``web/util.js`` does not check these marks: it reads the server's ``long_bit`` and
``moment_kind``. Stdlib only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

PREFIX = "dialogue-"  # of a ``signals.events.nominated`` entry a talk stretch made


def has_dialogue_nomination(nominated: Iterable[Any]) -> bool:
    """Whether a ``nominated`` list has an entry a talk stretch made."""
    return any(str(n).startswith(PREFIX) for n in nominated)


def is_nominated_dialogue(c: Mapping[str, Any]) -> bool:
    """Whether the candidate ``c`` was nominated by a talk stretch."""
    nominated = ((c.get("signals") or {}).get("events") or {}).get("nominated") or []
    return has_dialogue_nomination(nominated)


def is_widened(c: Mapping[str, Any]) -> bool:
    """Whether a talk stretch widened the candidate ``c`` (its own span is in ``widened_from``)."""
    return bool(c.get("widened_from"))
