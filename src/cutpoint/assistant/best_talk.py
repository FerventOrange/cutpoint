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
from dataclasses import dataclass, field, replace
from typing import Any

from cutpoint.assistant import intent
from cutpoint.assistant.ops import change_counts
from cutpoint.assistant.ops.claims import OUTPUT_NAMES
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
class Also:
    """Something else a message can ask for beside the clips: the :class:`intent.Intent` fields
    that say so, the ops that do it (none: the picks stay whole, so nothing does) and its name.
    ``clips``: it changes clips the sequence has, so only where those stay."""

    flags: tuple[str, ...]
    ops: tuple[str, ...]
    name: str
    clips: bool = False


ALSO = (
    Also(("output",), ("set_output",), "the export settings"),
    Also(("color",), ("color",), "the colors"),
    Also(("renames",), ("rename",), "the clip names"),
    Also(("remove",), ("remove",), "the clips to take out", clips=True),
    Also(("tightens", "every_pause"), ("tighten",), "the pauses"),
    Also(
        ("cut_seconds", "cut_range", "keep_range"),
        ("shorten", "cut_range", "keep_range"),
        "the time to take off",
        clips=True,
    ),
    Also(("clip_seconds",), (), "the length of each clip"),
)
ON_CLIPS = ("remove", "tighten", "shorten", "cut_range", "keep_range")
MAX_TRIES = 2  # proposals of the rest the model gets; then the picks go out without it


def also(read: intent.Intent, kept: bool) -> tuple[Also, ...]:
    """What the message ``read`` asks for beside the clips chosen by what is said; ``kept``:
    whether the clips there stay (a new edit drops them, so nothing is left to do to them)."""
    return tuple(
        a for a in ALSO if (kept or not a.clips) and any(getattr(read, f) for f in a.flags)
    )


def names(asked: Sequence[Also]) -> str:
    """``"the colors, the clip names and the pauses"``"""
    said = [a.name for a in asked]
    return " and ".join([", ".join(said[:-1]), said[-1]] if len(said) > 1 else said)


@dataclass
class Picked:
    """The picks of a turn while the model is asked for the rest of the message
    (``ToolCalls._rest``)."""

    ids: list[str]  # the clips picked, in order
    gone: list[str]  # the clips of the sequence they replace
    got: TalkPick
    theme: str | None
    asked: Length
    clips: str  # as :func:`summary` takes it
    also: tuple[Also, ...]
    left: int = 0  # picks left out, as they would play a clip the sequence has again
    ops: list[dict[str, Any]] = field(default_factory=list)  # for the rest, checked
    tries: int = 0
    # the export settings the reading names (set_output's fields): the settings count as done
    # only when the proposal gives every one (#2278); empty: any setting does
    named: frozenset[str] = frozenset()

    def doable(self) -> list[str]:
        """The ops that do what else was asked; on the clips there only when they stay."""
        return [op for a in self.also for op in a.ops if op not in ON_CLIPS or self.clips == "add"]

    def edits(self, rest: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """The ops of the proposal: ``rest`` on the clips there first, so that it cannot reach
        the picks, then the picks, then the names and settings."""
        before = [dict(op) for op in rest if op["op"] in ON_CLIPS]
        return [
            *before,
            *({"op": "remove", "id": i} for i in self.gone),
            *({"op": "add", "id": i} for i in self.ids),
            *(dict(op) for op in rest if op["op"] not in ON_CLIPS),
        ]

    def more(self, rest: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """The ops held with ``rest`` added. A proposal holds one set_output op: when the message
        names several settings, a later one only adds the fields the held one lacks, so asking
        again can fill what was left out. With one setting or none, ``rest`` is added as it is."""
        held = [dict(op) for op in self.ops]
        for op in rest:
            first = next((h for h in held if h["op"] == "set_output"), None)
            if op["op"] == "set_output" and len(self.named) > 1 and first is not None:
                first.update({k: v for k, v in op.items() if k not in first})
            else:
                held.append(dict(op))
        return held

    def left_out(self, main: Mapping[str, Any]) -> list[str]:
        """The settings the reading names that the checked proposal ``main`` does not give, in
        the order of :data:`OUTPUT_NAMES`."""
        output = main.get("output")
        given = output if isinstance(output, Mapping) else {}
        return [k for k in OUTPUT_NAMES if k in self.named and k not in given]

    def missing(self, main: Mapping[str, Any]) -> tuple[Also, ...]:
        """What else was asked and the checked proposal ``main`` does not do. The settings, when
        some of those named are given and others not, are named by the ones left out."""
        there = [r for r in main["diff"] if r["id"] not in (*self.ids, *self.gone)]
        changed = {c for r in there for c in r["changes"]}
        kinds = {op["op"] for op in self.ops}
        left = self.left_out(main) if len(self.named) > 1 else []
        done = {
            "set_output": bool(main.get("output")) and not left,
            "color": bool(main.get("color")),
            "rename": "rename" in kinds,
            "remove": "removed" in changed,
        }
        cut = bool(changed - {"relabelled", "moved"})  # a tighten without a pause changes nothing
        out = tuple(
            a for a in self.also if not any(op in kinds and done.get(op, cut) for op in a.ops)
        )
        if not (left and main.get("output")):  # none given: the settings as a whole
            return out
        say = ", ".join(OUTPUT_NAMES[k] for k in left)
        name = f"the export settings ({say})"
        return tuple(replace(a, name=name) if "set_output" in a.ops else a for a in out)

    def rest_said(self, main: Mapping[str, Any]) -> str:
        """What ``main`` does beside the picks, and what was asked and is not done."""
        there = [r for r in main["diff"] if r["id"] not in (*self.ids, *self.gone)]
        # a pick's new name is no change of the diff: the clip is an added one
        named = {op["id"] for op in self.ops if op["op"] == "rename"} & set(self.ids)
        there += [{"changes": ["relabelled"]} for _ in named]
        parts = []
        if self.ops:
            made = change_counts(there, main.get("color"), main.get("output"))
            if made != "no change":
                parts.append(f"Also: {made}.")
        kinds = {op["op"] for op in self.ops}
        if self.clips == "add" and "tighten" in kinds:  # it ran before the adds (edits)
            parts.append("The added conversations keep their pauses.")
        if self.clips == "add" and kinds & {"shorten", "cut_range", "keep_range"}:
            parts.append(
                "The time came off the clips that were there, not the added conversations."
            )
        if missing := self.missing(main):
            parts.append(f"Not done yet: {names(missing)}. Ask for that next.")
        return " ".join(parts)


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
        and math.isfinite(_float(seconds))
        and seconds > 0
    ):
        target = float(seconds)
    return Length(target - kept, None, target, target) if target else Length()


def _float(number: float) -> float:
    """``number`` as a float; NaN for an int too large for one (a model's call can send 400
    digits), so that it is no length, as any other length that is not finite."""
    try:
        return float(number)
    except OverflowError:
        return math.nan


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


def counted(n: int) -> str:
    return "1 conversation" if n == 1 else f"{n} conversations"


def summary(
    got: TalkPick,
    count: int,
    seconds: float,
    asked: Length,
    target: float | None,
    clips: str,
    file: Callable[[str], str],
    rest: str = "",
) -> str:
    """The proposal's summary: ``count`` picks, an edit of ``seconds`` as exported, and how that
    differs from the length ``asked`` for or, without one, is over the project's ``target``.
    ``clips``: what becomes of the clips in the sequence: ``replace``, ``add`` (to them) or ""
    (there are none). ``rest``: the lines on the rest of the message."""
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
    parts = [text, rest]
    if got.inside is not None:
        parts.append(
            f"It is a shorter part of a conversation of {_time(got.inside)}: nothing that fits is "
            "short enough as a whole."
        )
    if got.too_long:
        parts.append(
            f"Left out, as too long for this: {counted(got.too_long)} that also "
            f"{'fits' if got.too_long == 1 else 'fit'}."
        )
    if not got.edges_checked:
        parts.append("I could not check where each one starts and ends, so look at the cuts.")
    parts.append(unread(got.skipped, file))
    return " ".join(p for p in parts if p)


def ask_rest(picked: Picked, missing: Sequence[Also], rows: str) -> str:
    """The result that asks the model for the ``missing`` part of the message; ``rows``: the
    picks, in a data block."""
    ops = dict.fromkeys(op for a in missing for op in a.ops if op in picked.doable())
    return (
        "The conversations are chosen and go into the proposal as they are, with their length: "
        f"no add, trim or fit_to.\n{rows}\nThe user also asked for {names(missing)}: call "
        f"propose_edit now with only the ops for that ({', '.join(ops)}) and only what they said."
    )


def ask_others(look: bool, asked: Sequence[Also]) -> str:
    """The result when there is nothing to propose and the turn goes on with the other tools:
    ``look`` for something seen, or the rest of the message (``asked``)."""
    parts = ["No clips were proposed, and the user has been told why: do not say it again."]
    if look:
        parts.append(
            "If what they want can be seen in the footage, look for it with the other tools and "
            "propose that."
        )
    if asked:
        parts.append(f"They also asked for {names(asked)}: propose that with propose_edit.")
    parts.append("Otherwise propose nothing and say in one sentence what they could ask instead.")
    return " ".join(parts)


def repeated(seconds: float) -> str:
    """The line on footage of the picks that a clip of the sequence plays too; "" for none."""
    if round(seconds) < 1:
        return ""
    return f"{_time(seconds)} of this is in the sequence already, so it plays twice."


UNCHANGED = {False: "Nothing was changed.", True: "No conversation was added."}


def not_done(asked: Sequence[Also]) -> str:
    """The line on what else was asked and not proposed; "" for nothing."""
    return f"Not done yet: {names(asked)}. Ask for that next." if asked else ""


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


def nothing(
    got: TalkPick, file: Callable[[str], str], left: bool = False, others: bool = False
) -> str:
    """The reply when there is nothing to propose; ``left``: the picks were to fill the time left
    beside the clips kept; ``others``: the message asks for something else, which may still be
    proposed."""
    unchanged = UNCHANGED[others]
    if got.status == "failed":
        return (
            "I could not read the talk: the model gave no usable answer for any part of it. "
            f"{unchanged} Ask again, or choose another model in the Models tab."
        )
    if got.status == "not_compared":
        text = (
            f"I found {counted(len(got.nominated))} that may fit, but could not weigh them against "
            f"each other, so I {'add none' if others else 'propose nothing'}. Ask again: the parts "
            "already read are kept."
        )
    elif got.status == "too_long":
        each = "it is" if got.too_long == 1 else "each is"
        than = (
            f"{LONGEST:.0f} times the time that is left"
            if left
            else f"{LONGEST:.0f} times as long as the edit should be"
        )
        text = (
            f"I found {counted(got.too_long)} that would fit, but {each} more than {than}, "
            f"and I found no shorter whole one inside. {unchanged} Ask for a longer edit to "
            "use a whole one."
        )
    elif got.covered:
        text = "The conversations that fit best are in the sequence already."
    else:
        text = "I read the talk and found no conversation that fits what you asked for."
    return f"{text} {unread(got.skipped, file)}".strip()
