"""The analysis moments as the page and the AI Chat see them (:func:`moments_view`): each
candidate of ``highlights.json`` keyed by its span id, with its CLI id and what the moments list
shows. No FastAPI: ``cutpoint ui`` and ``cutpoint sequence`` both read it.
"""

from __future__ import annotations

import os
from typing import Any

from cutpoint.assistant import context as ai_context
from cutpoint.events import scoring
from cutpoint.segments import span_id


def dialogue_events(events: Any) -> dict[str, list[dict[str, Any]]]:
    """The dialogue events of ``events`` (the events.json object) that :func:`bit_description`
    can use, by source, in file order: indexed once per reply, not scanned per moment (A743)."""
    by_source: dict[str, list[dict[str, Any]]] = {}
    rows = events.get("events") if isinstance(events, dict) else None
    for e in rows if isinstance(rows, list) else []:
        if (
            isinstance(e, dict)
            and e.get("kind") == "text"
            and e.get("type") == scoring.DIALOGUE_TYPE
            and isinstance(e.get("source"), str)
            and isinstance(e.get("start"), int | float)
            and isinstance(e.get("end"), int | float)
            and e.get("description")
        ):
            by_source.setdefault(e["source"], []).append(e)
    return by_source


def bit_description(c: dict[str, Any], dialogue: dict[str, list[dict[str, Any]]]) -> str:
    """What the dialogue reader said happens in the moment ``c`` if it is a dialogue moment (one a
    talk stretch nominated or widened, or that has a ``dialogue_title``): the ``description`` of
    the most confident dialogue event inside it (``dialogue``: :func:`dialogue_events`), else the
    ``dialogue_description`` highlights.json keeps; "" for any other moment."""
    nominated = ((c.get("signals") or {}).get("events") or {}).get("nominated") or []
    if not (
        any(str(n).startswith("dialogue-") for n in nominated)
        or c.get("widened_from")
        or c.get("dialogue_title")
        or c.get("dialogue_description")
    ):
        return ""
    best, conf = "", -1.0
    for e in dialogue.get(c["source"], []) if "source" in c else []:
        if (
            e["start"] >= c["start"] - 0.01
            and e["end"] <= c["end"] + 0.01
            and (e.get("confidence") or 0) > conf
        ):
            best, conf = str(e["description"]), e.get("confidence") or 0
    return best or str(c.get("dialogue_description") or "")


def moments_view(hl: dict[str, Any] | None, events: Any = None) -> dict[str, Any] | None:
    """Keep saved trims attached to source intervals, not mutable CLI ranks; ``cli_id`` keeps the
    CLI id (h001) that the cards show and ``clips --ids`` takes. ``display_label`` is the label
    the moments list shows: a generic one (``action-moment``) gives way to what the vision model
    saw (:func:`cutpoint.assistant.context.shown_label`, as in AI Chat); ``label`` stays the
    analysis label, which a moment added to the sequence takes. ``long_bit`` marks a long
    dialogue bit (the "Bit" badge and "Long bits" filter), with ``bit_description`` what
    happens in a dialogue moment (:func:`bit_description`; ``events``: the project's events.json
    object). A
    dialogue moment's ``display_label`` is its readable ``dialogue_title``, not the slug label."""
    if hl is None:
        return None
    reals: dict[str, str] = {}  # a source's real path, looked up once (A742: thousands of moments)

    def real(source: str) -> str:
        if source not in reals:
            reals[source] = os.path.realpath(source)
        return reals[source]

    dialogue = dialogue_events(events)

    return {
        **hl,
        "candidates": [
            {
                **c,
                "cli_id": c.get("id"),
                "display_label": c.get("dialogue_title")
                or ai_context.shown_label(c.get("label"), c),
                "long_bit": scoring.is_long_dialogue(c),
                "bit_description": bit_description(c, dialogue),
                "id": span_id(real(c["source"]), c["start"], c["end"]),
            }
            for c in hl.get("candidates") or []
        ],
    }
