"""``best_talk``: an edit made of what is said (#1870).

The model names what the user wants the talk to be about (or nothing, for the best of it); code
reads the whole transcript with :func:`cutpoint.assistant.talk.read_talk`, makes a proposal of the
whole exchanges it picks and ends the turn (``ToolCalls._tool_best_talk``). The user applies it or
not, as any proposal.

Code writes what the user reads about it (:func:`summary`, :func:`nothing`), so the length it says
is the real one. The titles, reasons and themes are the model's own words: they go to the page in
the proposal's ``talk`` (:func:`card`), never into the summary, which later turns send to the
model outside a data block.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from cutpoint.assistant import intent
from cutpoint.assistant.talk import LONGEST, Exchange, Progress, Skipped, TalkPick
from cutpoint.clips import MIN_EXPORT_S
from cutpoint.events.dialogue import Line
from cutpoint.segments import moment_id

NAME = "best_talk"
JSON_TOOL = f"{NAME} {{theme?, seconds?, add?, adverts?}}"
MAX_SKIPPED = 3  # stretches not read that a reply names; the rest is counted
CLOSE = 0.02  # a length this close to the one asked (a share of it) is the one asked

TOOL = {
    "type": "function",
    "function": {
        "name": NAME,
        "description": (
            "Propose an edit chosen by what people say: reads the whole transcript (the moments "
            "have only parts of it), weighs whole conversations against each other and proposes "
            "the ones that fit a theme best, or the best ones. It makes the proposal itself."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "theme": {
                    "type": "string",
                    "description": "what the user wants the talk to be about or to be like, in "
                    "their words or from this chat; leave out when they only want the best or most "
                    "interesting talk",
                },
                "seconds": {
                    "type": "number",
                    "description": "the length the user asks for; leave out when they give none",
                },
                "add": {
                    "type": "boolean",
                    "description": "leave out for a new video, highlight or cut; true only when "
                    "the user says to add these to the clips the sequence has",
                },
                "adverts": {
                    "type": "boolean",
                    "description": "true only when the user asks for adverts",
                },
            },
            "required": [],
        },
    },
}
RULES = f"""

{NAME}: for an edit, a highlight or clips chosen by what people talk about or how they talk \
about it, or of the best conversations, in any language: call it first, without searching. Not \
for changes to clips already in the sequence or to its length, for a question, or to find one thing that was said."""
# The late rule of a turn whose message asks for an edit chosen by what is said
# (:attr:`intent.Intent.by_talk`); its first rounds offer only this tool (``Prompting._leads``)
TURN_RULE = (
    f"\nThis message asks for an edit chosen by what people say: call {NAME} now, with what the "
    "user wants the talk to be about or to be like as theme (theirs, or from this chat), or no "
    "theme when they only want the best or most interesting talk. It takes the length too."
)
LEAD_ROUNDS = 2  # a small model may call a tool that was not offered first
# after a reply in text to such a message (Turn._nudge)
NUDGE = (
    "Nothing was read yet: the moments have only parts of the talk. If the user asked for clips "
    f"chosen by what is said, call {NAME} now, without asking them for more: every argument is "
    "optional. Otherwise give your answer again."
)


@dataclass(frozen=True)
class Length:
    """The length asked for, in seconds (None: none). The picks reach ``seconds`` where the talk
    has enough that fits, and go over it up to ``most`` at most (None: by
    :data:`talk.OVER_SHARE`), but for a single exchange kept whole (:func:`talk.longest`). ``low`` to ``high``: the
    lengths of the whole edit that are what was asked."""

    seconds: float | None = None
    most: float | None = None
    low: float = 0.0
    high: float = math.inf


def length_asked(read: intent.Intent, seconds: Any, kept: float) -> Length:
    """The length the message asks for (``read``), else the ``seconds`` of the call (a length
    given earlier in the chat), less the ``kept`` seconds that stay in the edit. A length of 0 or
    less: the clips kept already have it."""
    if target := read.target_seconds:
        bound = read.length_bound
        if bound == intent.AT_MOST:
            return Length(target - kept, target - kept, high=target)
        if bound == intent.AT_LEAST:
            return Length(target - kept, low=target)
        if bound == intent.BETWEEN and read.max_seconds is not None:
            return Length(target - kept, read.max_seconds - kept, target, read.max_seconds)
    elif (
        isinstance(seconds, (int, float))
        and not isinstance(seconds, bool)
        and math.isfinite(seconds)
        and seconds > 0
    ):
        target = float(seconds)
    return Length(target - kept, None, target, target) if target else Length()


def within(
    said: Mapping[str, Sequence[Line]], durations: Mapping[str, float | None]
) -> dict[str, list[Line]]:
    """The lines of ``said`` (source -> lines) inside the footage: Whisper's last line can end
    after it does. One with under :data:`~cutpoint.clips.MIN_EXPORT_S` left is dropped."""
    out: dict[str, list[Line]] = {}
    for source, lines in said.items():
        stop = durations.get(source) or math.inf
        out[source] = [
            (start, min(end, stop), text)
            for start, end, text in lines
            if end <= stop or stop - start >= MIN_EXPORT_S
        ]
    return out


def moment(x: Exchange) -> dict[str, Any]:
    """The candidate (``moments_view`` shape) of an exchange; its title is the clip's label."""
    start, end = round(x.start, 2), round(x.end, 2)
    return {
        "id": moment_id(x.source, start, end),
        "source": x.source,
        "start": start,
        "end": end,
        "label": x.title,
        "pool": NAME,
    }


def card(theme: str | None, got: TalkPick, picks: Sequence[tuple[str, Exchange]]) -> dict[str, Any]:
    """What the page shows under the proposal: the theme (or the ones found in the talk) and, per
    pick (``(clip id, exchange)``), why it was chosen."""
    return {
        "theme": theme,
        "themes": list(got.themes),
        "picks": [
            {"id": i, "title": x.title, "reason": x.reason, "seconds": round(x.seconds, 1)}
            for i, x in picks
        ],
    }


def progress(p: Progress) -> dict[str, Any]:
    """The turn's ``progress`` for the page while the talk is read."""
    return {"tool": NAME, "step": p.step, "done": p.done, "total": p.total, "found": p.nominated}


def _time(seconds: float) -> str:
    """``m:ss``, or ``h:mm:ss`` from an hour on."""
    minutes, s = divmod(round(seconds), 60)
    h, m = divmod(minutes, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _count(n: int) -> str:
    return "1 conversation" if n == 1 else f"{n} conversations"


def summary(
    got: TalkPick,
    count: int,
    seconds: float,
    asked: Length,
    target: float | None,
    clips: str,
    file: Callable[[str], str],
) -> str:
    """The proposal's summary: ``count`` picks, an edit of ``seconds`` as exported, and how that
    differs from the length ``asked`` for or, without one, is over the project's ``target``.
    ``clips``: what becomes of the clips in the sequence: ``replace``, ``add`` (to them) or ""
    (there are none)."""
    one = count == 1
    what = "the conversation that fits best" if one else f"the {count} conversations that fit best"
    order = "" if one else ", in the order of the footage"
    has = f"{_time(seconds)} in all"
    if asked.seconds is None:
        if target is not None and clips != "add" and seconds > target * (1 + CLOSE):
            whole = "it is" if one else "each one is"
            has += f", over this project's usual {_time(target)}: {whole} kept whole"
    elif seconds < asked.low * (1 - CLOSE):
        has += (
            f", under the {_time(asked.low)} you asked for: nothing else fits both what you "
            "asked for and the length"
        )
    elif seconds > asked.high * (1 + CLOSE):
        has += f", over the {_time(asked.high)} you asked for, to keep {'it' if one else 'each one'} whole"
    text = f"Picked {what}{order}"
    if clips == "add":
        text += f", to add to the sequence. With {'it' if one else 'them'} the edit is {has}."
    else:
        text += f": {has}." + (" The clips in the sequence go." if clips else "")
    parts = [text]
    if got.inside is not None:
        parts.append(
            f"It is a shorter part of a conversation of {_time(got.inside)}: nothing that fits is "
            "short enough as a whole."
        )
    if got.too_long:
        parts.append(
            f"Left out, as too long for this: {_count(got.too_long)} that also "
            f"{'fits' if got.too_long == 1 else 'fit'}."
        )
    if not got.edges_checked:
        parts.append("I could not check where each one starts and ends, so look at the cuts.")
    parts.append(unread(got.skipped, file))
    return " ".join(p for p in parts if p)


def unread(skipped: Sequence[Skipped], file: Callable[[str], str]) -> str:
    """The line on the stretches that could not be read; "" for none. Parts overlap, so
    stretches that touch are one."""
    spans: list[Skipped] = []
    for s in skipped:
        if spans and spans[-1].source == s.source and s.start <= spans[-1].end:
            spans[-1] = Skipped(s.source, spans[-1].start, max(spans[-1].end, s.end))
        else:
            spans.append(s)
    if not spans:
        return ""
    named = [f"{_time(s.start)}-{_time(s.end)} of {file(s.source)}" for s in spans[:MAX_SKIPPED]]
    if (more := len(spans) - MAX_SKIPPED) > 0:
        named.append(f"{more} more")
    return f"Not read, as the model gave no usable answer: {', '.join(named)}."


def nothing(got: TalkPick, file: Callable[[str], str], left: bool = False) -> str:
    """The reply when there is nothing to propose; ``left``: the picks were to fill the time left
    beside the clips kept."""
    if got.status == "failed":
        return (
            "I could not read the talk: the model gave no usable answer for any part of it. "
            "Nothing was changed. Ask again, or choose another model in the Models tab."
        )
    if got.status == "not_compared":
        text = (
            f"I found {_count(len(got.nominated))} that may fit, but could not weigh them against each other, so I "
            "propose nothing. Ask again: the parts already read are kept."
        )
    elif got.status == "too_long":
        each = "it is" if got.too_long == 1 else "each is"
        than = (
            f"{LONGEST:.0f} times the time that is left"
            if left
            else f"{LONGEST:.0f} times as long as the edit should be"
        )
        text = (
            f"I found {_count(got.too_long)} that would fit, but {each} more than {than}, "
            "and I found no shorter whole one inside. Nothing was changed. Ask for a longer edit to "
            "use a whole one."
        )
    elif got.covered:
        text = "The conversations that fit best are in the sequence already."
    else:
        text = "I read the talk and found no conversation that fits what you asked for."
    return f"{text} {unread(got.skipped, file)}".strip()
