"""A request to keep only the dialogue of the sequence, built by code from the dialogue marks.

A message read as about dialogue (:attr:`intent.Intent.dialogue`) that keeps some of the clips
(``keeps``) or starts over (``clear``), and asks nothing else, gets code's proposal before the
model is asked: the rows whose moment a talk stretch nominated or widened
(:mod:`cutpoint.dialogue_mark`) stay in their order, every other row is removed (#2278). Only the
model can tell a dialogue bit by its label and snippet; the marks say it exactly. A sequence with
no marked row, or nothing else to remove, is left to the model as before.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from cutpoint import dialogue_mark
from cutpoint.assistant import intent

if TYPE_CHECKING:
    from cutpoint.assistant.host import TurnHost

MAX_SUMMARY = 500  # as offers.MAX_SUMMARY: the page's summary of a proposal

# the fields a dialogue-only reading may set: any other one asks for more than the marks give
# (a length, an export setting, a question), which only the model's turn does
_READING = frozenset({"edit", "remove", "clear", "dialogue", "keeps", "by_talk", "unread"})


def asked(read: intent.Intent) -> bool:
    """Whether ``read`` asks to keep only the dialogue: about dialogue, keeping some clips or
    starting over, and nothing else beyond :data:`_READING`."""
    if not (read.dialogue and (read.keeps or read.clear)):
        return False
    return all(
        getattr(read, f.name) == f.default
        for f in dataclasses.fields(read)
        if f.name not in _READING
    )


def marked(cand: Any) -> bool:
    """Whether the candidate ``cand`` is a dialogue stretch: a talk stretch nominated it or
    widened it. Only the shapes the analysis writes count (a list of names, a span): a value of
    another type marks nothing, so an odd project is left to the model."""
    if not isinstance(cand, Mapping):
        return False
    signals = cand.get("signals")
    events = signals.get("events") if isinstance(signals, Mapping) else None
    nominated = events.get("nominated") if isinstance(events, Mapping) else None
    if isinstance(nominated, list) and dialogue_mark.has_dialogue_nomination(nominated):
        return True
    widened = cand.get("widened_from")
    return isinstance(widened, Mapping) and dialogue_mark.is_widened(cand)


def kept_line(kept: int, removed: int) -> str:
    """The summary of code's proposal: how many dialogue clips stay and how many others go."""
    return (
        f"Kept {kept} dialogue clip{'s' * (kept != 1)} and removed "
        f"{removed} other clip{'s' * (removed != 1)}."
    )


def offer(turn: TurnHost) -> bool:
    """Propose the sequence's dialogue rows alone, when the message asks for it (:func:`asked`):
    a row is dialogue when its moment (the candidate of its id, as the page's badge finds it) is
    :func:`marked`; a row of no moment is not. False, and nothing shown, when it is not asked,
    no row is dialogue, every row is, or the removals do not apply: the model's turn goes on."""
    rows = turn.project.segments
    if not rows or not asked(turn.intent):
        return False
    cands = turn.table.candidates
    dialogue = [marked(cands.get(s["id"])) for s in rows]
    if all(dialogue) or not any(dialogue):
        return False
    gone = list(dict.fromkeys(s["id"] for s, d in zip(rows, dialogue, strict=True) if not d))
    main = turn._checked_real([{"op": "remove", "id": i} for i in gone])[0]
    if main is None:
        return False
    kept = len(main.get("after") or [])
    line = kept_line(kept, len(rows) - kept)
    note = turn._edge_note(main, MAX_SUMMARY - len(line) - 1)
    turn._noted(main)
    event = {"kind": "proposal", **turn._numbered("p", f"{line} {note}".strip(), main)}
    return turn._emit({**event, "suggestions": []})
