"""The analysis moments as the page and the AI Chat see them (:func:`moments_view`): each
candidate of ``highlights.json`` keyed by its span id, with its CLI id and what the moments list
shows. No FastAPI: ``cutpoint ui`` and ``cutpoint sequence`` both read it.
"""

from __future__ import annotations

import contextlib
import os
from bisect import bisect_left, bisect_right
from functools import partial
from pathlib import Path
from typing import Any

from cutpoint.assistant import context as ai_context
from cutpoint.assistant import pacing
from cutpoint.events import scoring
from cutpoint.projectfiles import TRANSCRIPT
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


def project_transcript(p: Path) -> str:
    """The text of project ``p``'s transcript.txt; "" when it has none, it cannot be read or
    it lies outside ``p`` (a link)."""
    with contextlib.suppress(OSError, UnicodeDecodeError):
        if (p / TRANSCRIPT).resolve().is_relative_to(p.resolve()):
            return (p / TRANSCRIPT).read_text(encoding="utf-8-sig")
    return ""


def moments_view(
    hl: dict[str, Any] | None, events: Any = None, transcript: str | None = None
) -> dict[str, Any] | None:
    """Keep saved trims attached to source intervals, not mutable CLI ranks; ``cli_id`` keeps the
    CLI id (h001) that the cards show and ``clips --ids`` takes. ``display_label`` is the label
    the moments list shows: a generic one (``action-moment``) gives way to what the vision model
    saw (:func:`cutpoint.assistant.context.shown_label`, as in AI Chat); ``label`` stays the
    analysis label, which a moment added to the sequence takes. ``long_bit`` marks a long
    dialogue bit (the "Bit" badge and "Long bits" filter), with ``bit_description`` what
    happens in a dialogue moment (:func:`bit_description`; ``events``: the project's events.json
    object). A
    dialogue moment's ``display_label`` is its readable ``dialogue_title``, not the slug label.
    With ``transcript`` (the project's transcript.txt, :func:`project_transcript`),
    ``moment_kind`` is the kind the moments list shows, as AI Chat names it
    (:func:`cutpoint.assistant.pacing.moment_kind` over the moment's cues and the ``events``
    VLM windows)."""
    if hl is None:
        return None
    reals: dict[str, str] = {}  # a source's real path, looked up once (A742: thousands of moments)

    def real(source: str) -> str:
        if source not in reals:
            reals[source] = os.path.realpath(source)
        return reals[source]

    dialogue = dialogue_events(events)
    # each source's VLM windows by start, with the longest: a moment finds the windows over it
    # by bisection, not a scan of them all (thousands of moments and windows)
    windows: dict[str, list[dict[str, Any]]] = {}
    for w in ai_context.vlm_windows(events) if transcript is not None else []:
        windows.setdefault(w["source"], []).append(w)
    starts, longest = {}, {}
    for src, ws in windows.items():
        ws.sort(key=lambda w: w["start"])
        starts[src] = [w["start"] for w in ws]
        longest[src] = max(w["end"] - w["start"] for w in ws)

    def near(c: dict[str, Any]) -> list[dict[str, Any]]:
        src = c.get("source")
        if src not in windows:
            return []
        lo = bisect_left(starts[src], c["start"] - longest[src])
        return windows[src][lo : bisect_right(starts[src], c["end"])]

    def kind(c: dict[str, Any]) -> dict[str, str]:
        if transcript is None:
            return {}
        cues = ai_context.moment_look(c, near(c)).cues
        spoken = partial(pacing.spoken_over, c, transcript)
        return {"moment_kind": pacing.moment_kind(str(c.get("label") or ""), c, cues, spoken)}

    return {
        **hl,
        "candidates": [
            {
                **c,
                **kind(c),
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
