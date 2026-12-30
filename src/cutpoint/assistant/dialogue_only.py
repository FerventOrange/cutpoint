"""A request to keep only the dialogue of the sequence, built by code from the dialogue marks.

A message read as about dialogue (:attr:`intent.Intent.dialogue`) that keeps some of the clips
(``keeps``) or starts over (``clear``), and asks nothing else, gets code's proposal before the
model is asked: the rows whose moment a talk stretch nominated or widened
(:mod:`cutpoint.dialogue_mark`) stay in their order, the other moments are removed and a clip
that is no analysed moment stays as it is (#2278). The model can tell a dialogue bit only by its
label and snippet; the marks say it exactly. A sequence with no marked row, or nothing to remove,
is left to the model as before. A message the reader's follow-up question finds asks for more
than the dialogue gets the same proposal, which says that the rest is not done yet.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from cutpoint import dialogue_mark
from cutpoint.assistant import intent

if TYPE_CHECKING:
    from cutpoint.assistant.host import TurnHost
    from cutpoint.assistant.intent_reader import IntentReader

MAX_SUMMARY = 500  # as offers.MAX_SUMMARY: the page's summary of a proposal
# Said of every proposal of code's, whatever else the message asked: only the removals are made,
# so a new order, a trim or a clip to add is never dropped without a word (#2278)
ONLY_REMOVALS = "Only removals were made; ask next to reorder, trim or add clips."
# Said instead when the message asks for more than the dialogue: the edit is the same, the rest
# of the request is not made, and the user is told so (#2278)
REST_NOT_DONE = (
    "This keeps only the dialogue; the other thing you asked for is not done yet: ask for it next."
)

# the fields a dialogue-only reading may set: any other one asks for more than the marks give
# (a length, an export setting, a question), which only the model's turn does
_READING = frozenset({"edit", "remove", "clear", "dialogue", "keeps", "by_talk", "unread"})
# the reader's subject_is of a dialogue-only request: the talk itself, or no subject
_KINDS = frozenset({"talk", "none"})


def asked(read: intent.Intent) -> bool:
    """Whether ``read`` asks to keep only the dialogue: about dialogue, keeping some clips or
    starting over, and nothing else beyond :data:`_READING`. A removal is the start over's own
    only: beside a keep it names clips of its own ("but remove clip 3")."""
    if not (read.dialogue and (read.keeps or read.clear)) or (read.remove and not read.clear):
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


def kept_line(kept: int, removed: int, left: int = 0) -> str:
    """The summary of code's proposal: how many dialogue clips stay, how many other moments go
    and, when there are any, how many clips that are not analysed moments stay as they are."""
    head = f"Kept {kept} dialogue clip{'s' * (kept != 1)}"
    gone = f"removed {removed} other clip{'s' * (removed != 1)}"
    if not left:
        return f"{head} and {gone}."
    one = left == 1
    rest = (
        f"left {left} clip{'s' * (not one)} that {'is' if one else 'are'} not "
        f"{'an analysed moment' if one else 'analysed moments'} as {'it is' if one else 'they are'}"
    )
    return f"{head}, {gone} and {rest}."


def about_talk(text: str, reader: IntentReader | None) -> bool:
    """Whether the model's reading of ``text`` (:attr:`IntentReader.last`) calls the clips'
    subject the talk itself or none: a topic ("about the kitchen"), an event or a quality
    ("the funny ones") picks among the dialogue, which the marks do not tell. False without a
    reading of this text (no reader, a failed one), the conservative side."""
    last = reader.last if reader is not None else None
    return last is not None and last[0] == text and last[1].kind in _KINDS


def closing(turn: TurnHost, reader: IntentReader | None) -> str:
    """The last sentence of code's proposal: :data:`REST_NOT_DONE` when the reader's follow-up
    question (:meth:`IntentReader.asks_more`) finds that the turn's message asks for more beyond
    the dialogue (another clip, a part, an order), else :data:`ONLY_REMOVALS`, for a false, no
    answer or no reader. It never changes the edit (#2278). Asked last, on a turn code builds,
    so no other turn makes the extra request."""
    if reader is None:
        return ONLY_REMOVALS
    more = reader.asks_more(turn.text, lambda: turn.status != "running")
    return REST_NOT_DONE if more is True else ONLY_REMOVALS


def offer(turn: TurnHost, reader: IntentReader | None) -> bool:
    """Propose the sequence without its moments that are not dialogue, when the message asks for
    it (:func:`asked`): a row is matched to its moment by its id, as the page's badge finds it;
    a moment that is not :func:`marked` goes, a marked one stays, and a row of no moment (added
    by hand, a range, a piece with an id of its own) stays as it is: nothing says what it is.
    False, and nothing shown, when it is not asked, no row is dialogue, nothing is to be removed
    or the removals do not apply: the model's turn goes on. The last sentence is
    :func:`closing`'s."""
    rows = turn.project.segments
    if not rows or not asked(turn.intent) or not about_talk(turn.text, reader):
        return False
    if intent.names_one_clip(turn.text):  # a clip named beside the dialogue ("and m7")
        return False
    cands = turn.table.candidates
    known = [s for s in rows if s["id"] in cands]
    dialogue = sum(marked(cands[s["id"]]) for s in known)
    gone = list(dict.fromkeys(s["id"] for s in known if not marked(cands[s["id"]])))
    if not dialogue or not gone:
        return False
    main = turn._checked_real([{"op": "remove", "id": i} for i in gone])[0]
    if main is None:
        return False
    kept = len(main.get("after") or [])
    left = len(rows) - len(known)
    line = f"{kept_line(kept - left, len(rows) - kept, left)} {closing(turn, reader)}"
    note = turn._edge_note(main, MAX_SUMMARY - len(line) - 1)
    turn._noted(main)
    event = {"kind": "proposal", **turn._numbered("p", f"{line} {note}".strip(), main)}
    return turn._emit({**event, "suggestions": []})
