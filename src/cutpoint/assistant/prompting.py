"""What a chat turn sends the model: the messages (:meth:`Prompting._messages`), the tools
offered and their JSON schema, the conversation fitted to the context, and the earlier turns'
replies without this computer's folders or other names, by :class:`Prompting`, the prompt part
of :class:`cutpoint.assistant.session.Turn`.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cutpoint.assistant import amounts, best_talk, context, errtext, lookfor, ranking, watch, words
from cutpoint.assistant.host import TurnHost
from cutpoint.assistant.intent import BETWEEN, Intent, fits, time_tokens
from cutpoint.assistant.providers import is_consent_exempt
from cutpoint.assistant.toolcalls import (
    _JSON_TOOLS,
    FINAL_TOOL,
    FIND_CREDITED,
    JSON_FIND_CREDITED,
    JSON_SCHEMA,
    TOOL_NAMES,
    TOOLS,
)

# The late rule of a turn that asks to take time off (:attr:`intent.Intent.trims_time`): with
# the seconds read (:func:`intent.cut_seconds`), else without them
CUT_RULE = (
    "\nThe user asks to cut {seconds:g} s: use shorten or cut_range, not trim or remove; code "
    "picks the edges."
)
CUT_RULE_ANY = (
    "\nThe user asks to cut time: use shorten or cut_range, not trim or remove, unless they name "
    "one clip; code picks the edges."
)
# ... with the seconds and where they come off the edit (:attr:`intent.Intent.cut_from`)
CUT_FROM_RULE = (
    '\nThe user asks to cut {seconds:g} s off the {where}: use {{"op": "shorten", "seconds": '
    '{seconds:g}, "from": "{where}"}}, not trim or remove; code picks the edges.'
)
# ... a part of the edit named by two times (:attr:`intent.Intent.cut_range`, edit seconds)
CUT_RANGE_RULE = (
    '\nThe user asks to cut {start:g} s to {end:g} s of the video: use {{"op": "cut_range", '
    '"edit_from": {start:g}, "edit_to": {end:g}}}, not trim or remove.'
)

# The late rule of a turn that gives the whole video a length (:attr:`intent.Intent.target_seconds`,
# #1370): code fits it, the model does no sums of clip lengths
FIT_RULE = (
    '\nThe user asks for {bound} {seconds:g} s: use {{"op": "fit_to", "seconds": {seconds:g}}}; '
    "code picks what to cut or add, not trim or remove."
)
FIT_BOUNDS = {"about": "about", "at_most": "at most", "at_least": "at least", "exactly": "exactly"}
# ... for a window the user gave both ends of (:attr:`intent.Intent.max_seconds`), fit to the
# nearer end when the sequence is outside it
FIT_BETWEEN_RULE = (
    '\nThe user asks for {low:g} to {high:g} s: use {{"op": "fit_to", "seconds": {seconds:g}}}; '
    "code picks what to cut or add, not trim or remove."
)
# The late rule of a turn that gives one clip or each clip a length
# (:attr:`intent.Intent.clip_seconds`, #1369)
CLIP_RULE = (
    '\nThe user asks for clips of {seconds:g} s: use {{"op": "shorten", "to": {seconds:g}, '
    '"ids": [...]}} (ids: only the clips they name), not trim.'
)

# The late rule of a turn that asks to take the pauses out (:attr:`intent.Intent.tightens`)
TIGHTEN_RULE = (
    "\nThe user asks to remove pauses: use tighten (ids: only the clips they name), not shorten "
    "or cut_range."
)
# The late rule of a turn that asks to cut every pause (:attr:`intent.Intent.every_pause`, #1711)
EVERY_PAUSE_RULE = (
    '\nThe user asks to cut every pause: use tighten with "mode": "every_pause" (ids: only the '
    "clips they name), not shorten or cut_range."
)


# The late rule of a turn that names an export setting (:attr:`intent.Intent.output`, #1385)
OUTPUT_RULE = (
    '\nThe user asks to change the export: add {"op": "set_output", "vertical": true} with only '
    "the settings asked: vertical, captions, loudnorm, smart_tail, speech_aware (true/false), "
    'transition ("cut"/"fade").'
)


def output_rule(read: Intent) -> str:
    """:data:`OUTPUT_RULE` for the intent ``read`` of a turn that names an export setting and
    asks no advice; empty for any other turn."""
    return OUTPUT_RULE if read.output and not read.advice else ""


# The late rule of a turn that asks for a color change (:attr:`intent.Intent.color`, #1410): the
# color op's line and its note, as they were in the rules of every turn (a "The user asks ..."
# lead would cost a color turn a JSON row at 8192 tokens); on other turns the model knows the
# color op only by name, from the propose_edit tool's ops (native tool calls) or its line in the
# JSON-mode tool list, as it knows set_output
COLOR_RULE = (
    '\n- {"op": "color", "mode": "off" | "auto" | "underwater", "strength": 0.8}  (the project\'s '
    "Color for the export, not a moment; strength 0-1 optional; one per proposal, alone or with "
    "other ops)\nColor: auto fixes dull, washed-out or tinted footage; underwater is for underwater "
    "footage (use it only when the user or the data say the footage is underwater, "
    "else auto); off turns it off."
)


def color_rule(read: Intent) -> str:
    """:data:`COLOR_RULE` for the intent ``read`` of a turn that asks for a color change and no
    advice; empty for any other turn."""
    return COLOR_RULE if read.color and not read.advice else ""


def fit_rule(read: Intent, length: float) -> str:
    """:data:`FIT_RULE` for the intent ``read`` of a turn that gives the whole video a length and
    asks no advice, unless the sequence's ``length`` (seconds) already keeps within an at-most
    limit, meets an at-least one or is inside a window (:data:`FIT_BETWEEN_RULE` names the
    nearer end outside it), or a change to it (:attr:`intent.Intent.length_change`)
    is too small for ``fit_to`` to make; else :data:`CLIP_RULE` for one that gives a clip a length;
    empty for any other turn. Either replaces :func:`cut_rule`'s (``Prompting._messages``)."""
    if read.advice:
        return ""
    if read.target_seconds:
        if not fits(read):
            return ""
        if read.length_bound == BETWEEN and read.max_seconds:
            seconds = read.fit_seconds(length)
            if seconds is None:
                return ""
            low, high = read.target_seconds, read.max_seconds
            return FIT_BETWEEN_RULE.format(low=low, high=high, seconds=seconds)
        if (read.length_bound == "at_most" and length <= read.target_seconds) or (
            read.length_bound == "at_least" and length >= read.target_seconds
        ):
            return ""
        bound = FIT_BOUNDS.get(read.length_bound, "about")
        return FIT_RULE.format(bound=bound, seconds=read.target_seconds)
    if read.clip_seconds:
        return CLIP_RULE.format(seconds=read.clip_seconds)
    return ""


# The late rule of a turn that asks to rename or name clips (:attr:`intent.Intent.renames`,
# #1712); other turns know the rename op from the propose_edit tool's ops or its JSON-mode line
RENAME_RULE = (
    '\nThe user asks to name clips: one {"op": "rename", "id", "label"} per clip; write the names '
    "yourself from each clip's transcript, label and events, in the user's language."
)


def rename_rule(read: Intent) -> str:
    """:data:`RENAME_RULE` for the intent ``read`` of a turn that asks to rename clips and no
    advice; empty for any other turn."""
    return RENAME_RULE if read.renames and not read.advice else ""


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d} ({seconds:g} s)"


def clock_rule(table: context.MomentTable, text: str) -> str:
    """The late rule of a turn whose message has one clock and no other number (looser than the
    gate of :meth:`Offers._removal_at`, which also gives up when the message names a clip by number
    or label): which row of the sequence plays at that time of the edit, as the
    table's ``at`` and ``len`` show it (:func:`amounts.row_at`, one clip past the 0.05 s of an
    edge); the time is read as the edit's. A time on an edge, past the end or in an empty
    sequence says so. Empty for any other message."""
    clocks, numbers = time_tokens(text)
    if len(clocks) != 1 or numbers:
        return ""
    when, t = _clock(clocks[0]), clocks[0]
    rows = table.segments
    spans = amounts.edit_map(rows, table.planned)
    if not rows:
        return f"\nThe edit has no clips, so none plays at {when}."
    total = spans[-1][1]
    if t >= total - 0.05:
        return f"\n{when} is past the end of the edit ({total:.1f} s long)."
    i = amounts.row_at(rows, table.planned, t)
    if i is None:
        near = [k for k, (a, z) in enumerate(spans) if a - 0.05 <= t <= z + 0.05]
        named = " and ".join(f"{table.name(rows[k]['id'])} (position {k + 1})" for k in near)
        return f"\n{when} of the edit falls on the edge of {named}."
    a, z = spans[i]
    return (
        f"\nAt {when} of the edit plays {table.name(rows[i]['id'])} "
        f"(position {i + 1}, {a:.1f}-{z:.1f} s of the edit)."
    )


def cut_rule(read: Intent) -> str:
    """The late rule for the intent ``read`` of a turn that asks to cut a part of the video, every
    pause, take the pauses out or time off and no advice (a part named, then a length to cut,
    win over the pauses); empty for any other turn."""
    if read.advice:
        return ""
    if read.cut_range is not None:
        return CUT_RANGE_RULE.format(start=read.cut_range[0], end=read.cut_range[1])
    if read.every_pause and read.cut_seconds is None:
        return EVERY_PAUSE_RULE
    if read.tightens and read.cut_seconds is None:
        return TIGHTEN_RULE
    if not read.trims_time:
        return ""
    if read.cut_seconds is None:
        return CUT_RULE_ANY
    if read.cut_from is not None:
        return CUT_FROM_RULE.format(seconds=read.cut_seconds, where=read.cut_from)
    return CUT_RULE.format(seconds=read.cut_seconds)


def _earlier_reply(turn: Mapping[str, Any]) -> str:
    """The reply of a saved turn for the model; a failed turn's error saved before #1017 can
    name folders of this computer, so an error reply loses its paths (a model's answer is
    sent as it is)."""
    reply = str(turn.get("reply", ""))
    error = turn.get("error")
    return errtext.no_paths(reply) if isinstance(error, str) and error and reply == error else reply


def _without_folder(text: str, folder: str) -> str:
    """``text`` of an earlier turn for a model not given the project ``folder`` (#1010): a
    model on this machine may have answered with a full path, and that reply would go to a
    hosted model the user switched to. Every spelling of the folder goes (so the name inside
    it stays), then any other absolute path becomes its bare name (:func:`errtext.no_paths`)."""
    path = Path(folder)
    spellings = {folder, path.as_posix(), folder.replace("/", "\\")}
    with contextlib.suppress(OSError):
        spellings.add(str(path.resolve()))
    bases = sorted((s.rstrip("/\\") for s in spellings if s.rstrip("/\\")), key=len, reverse=True)
    for base in bases:  # with a separator after it first: "<folder>/x.txt" leaves "x.txt"
        text = text.replace(base + "/", "").replace(base + "\\", "")
    for base in bases:
        text = text.replace(base, "")
    return errtext.no_paths(text)


def _without_names(text: str, renamed: Mapping[str, str]) -> str:
    """``text`` with each name of ``renamed`` (:meth:`context.MomentTable.other_names`) that
    does not go on another name (``xday1/a.mp4``) replaced by the name shown instead, in one
    pass, the longest first."""
    if not renamed:
        return text
    keys = sorted(renamed, key=len, reverse=True)
    names = "|".join(f"(?P<n{i}>{re.escape(n)})" for i, n in enumerate(keys))

    def shown(m: re.Match[str]) -> str:  # the spelling as written first, else the name matched
        return renamed.get(m.group()) or renamed[keys[int(str(m.lastgroup)[1:])]]

    # Windows paths differ in case, so the match ignores it
    return re.sub(rf"(?<![\w.-])(?:{names})", shown, text, flags=re.IGNORECASE)


class Prompting(TurnHost):
    """The prompt of :class:`cutpoint.assistant.session.Turn` (it works on the turn's state)."""

    def _messages(self, json_mode: bool, *, tight: bool = False) -> list[dict[str, Any]]:
        # the tool definitions of a tool-call request count; JSON mode lists them in the rules
        sent = None if json_mode else self._tools()
        sheets = watch.view_cap(self.provider) if self._watch else 0
        plan = context.budget(
            self.provider.context_tokens,
            sent,
            tight=tight,
            images=sheets,
            image_tokens=watch.sheet_tokens(self.provider),
        )
        tools = None
        if json_mode:
            credit = bool(context.credited(self.table))
            listed = [
                JSON_FIND_CREDITED if credit and n == FIND_CREDITED["function"]["name"] else t
                for t, n in zip(_JSON_TOOLS, TOOL_NAMES, strict=True)
                if self._offered(n)
            ]
            tools = [
                *listed,
                *([best_talk.JSON_TOOL] if self._talks else []),
                *([ranking.JSON_TOOL] if self._styles else []),
                *([watch.JSON_TOOL] if self._watch else []),
            ]
        # find_words', look_for's, best_talk's and preview_ranking's rules, then how and when to
        # watch and how to cut the time asked, after the others and measured with them
        late = words.RULES
        if self.project.frame_index:
            late += lookfor.rules(bool(self._watch))
        else:
            late += lookfor.unindexed_rules(self.project.index_state or {})
        if self._talks:
            late += best_talk.RULES
        after = watch.RULES.replace("{cap}", watch.views(sheets)) if self._watch else ""
        # last: the rules of this turn
        fit = fit_rule(self.intent, context.sequence_length(self.table))
        after += (fit or cut_rule(self.intent)) + output_rule(self.intent)
        after += color_rule(self.intent) + rename_rule(self.intent)
        after += clock_rule(self.table, self.text)
        if self._leads():
            after += best_talk.TURN_RULE

        counts: list[int] = []  # earlier turns not shown, per build

        def build(rank_rules: str) -> list[dict[str, Any]]:
            return context.build_messages(
                self.table,
                self.earlier,
                self.text,
                plan,
                json_tools=tools,
                images=bool(self._watch),
                target=self.intent.target_seconds,
                bound=self.intent.length_bound,
                high=self.intent.max_seconds,
                fit=fits(self.intent),
                late_rules=late + rank_rules + after,
                files=self.project.files,
                folder=self.folder(),
                left_out=counts,
            )

        if not self._styles:
            out = build("")
        else:
            out = build(ranking.rules(self._styles, self._current))
            floor = int(plan.tokens // 4 * context.CHARS_PER_TOKEN) // (2 if plan.tight else 1)
            # At the budget's floor (a small context) the brief rules, without the built-in
            # styles' notes, when the full ones would cost the moment table rows: it only grows
            # with more
            if plan.chars <= floor:
                brief = build(ranking.brief(self._styles, self._current, names=json_mode))
                if len(brief[1]["content"]) > len(out[1]["content"]):
                    out = brief
                    counts.reverse()  # the brief build's count first
        # how many earlier messages this build left out: Turn.view's earlier_left_out, which the
        # page shows as a muted line under the turn
        self.earlier_left_out = counts[0]
        return out

    def _on_this_machine(self) -> bool:
        """Whether nothing sent to the model leaves this machine
        (:func:`~cutpoint.assistant.providers.is_consent_exempt` of its URL: not a hosted API,
        not the subscription proxy, not Ollama on another machine)."""
        if self.provider.local is not True:
            return False
        url = getattr(self.provider, "url", None)
        return url is None or is_consent_exempt(url)

    def folder(self) -> str | None:
        """The project folder's path for the model, only when it runs on this machine
        (:meth:`_on_this_machine`); else None."""
        return self.project.folder if self.project.folder and self._on_this_machine() else None

    def _offered(self, name: str) -> bool:
        """Whether the tool ``name`` is offered: ``look_for`` only with cached frame embeddings."""
        return self.project.frame_index or name != lookfor.NAME

    def _names(self) -> list[str]:
        """The names of the tools of :data:`TOOLS` offered (:meth:`_offered`)."""
        return [n for n in TOOL_NAMES if self._offered(n)]

    def _extra(self) -> list[str]:
        """The per-turn tools offered besides :data:`TOOLS`: ``best_talk`` with enough talk,
        ``preview_ranking`` with a style to choose, ``view_moment`` for a model that takes
        images."""
        return [
            *([best_talk.NAME] if self._talks else []),
            *([ranking.NAME] if self._styles else []),
            *([watch.NAME] if self._watch else []),
        ]

    def _leads(self) -> bool:
        """Whether the message asks for an edit chosen by what is said: the first
        :data:`best_talk.LEAD_ROUNDS` rounds offer ``best_talk`` alone, as a small local model
        else searches the moments, which have only parts of the talk. It can still answer in
        text."""
        return self._talks and self.intent.by_talk is not None and not self.intent.advice

    def _tools(self, closing: bool = False) -> list[dict[str, Any]]:
        """The tools of a request; the closing round offers only ``propose_edit`` (a list that
        is not empty: a provider wants tools defined next to the earlier calls)."""
        if closing:
            return [t for t in TOOLS if t["function"]["name"] == FINAL_TOOL]
        base = [t for t in TOOLS if self._offered(t["function"]["name"])]
        if context.credited(self.table):  # find_moments with its credited filter
            name = FIND_CREDITED["function"]["name"]
            base = [FIND_CREDITED if t["function"]["name"] == name else t for t in base]
        if self._talks:
            base.append(best_talk.TOOL)
        if self._styles:  # this turn's styles are the enum of its style
            base.append(ranking.tool([n for n, _ in self._styles]))
        return [*base, watch.TOOL] if self._watch else base

    def _schema(self, closing: bool = False, lead: bool = False) -> dict[str, Any]:
        if not closing and not self._extra() and self._names() == TOOL_NAMES:
            return JSON_SCHEMA
        names = [*self._names(), *self._extra(), "reply"]
        if closing:
            names = [FINAL_TOOL, "reply"]
        elif lead:
            names = [best_talk.NAME, "reply"]
        props = {**JSON_SCHEMA["properties"], "tool": {"type": "string", "enum": names}}
        return {**JSON_SCHEMA, "properties": props}

    def _fit(self, messages: list[dict[str, Any]], json_mode: bool, *, tight: bool = False) -> bool:
        """Leave out the oldest tool results until the conversation, the tool definitions and
        room for a reply fit the context (``tight``: all but the latest). The system messages,
        the user's messages and the latest result stay. True if a result was left out."""
        limit = (self.provider.context_tokens - context.REPLY_TOKENS) * context.FIT_CHARS_PER_TOKEN
        total = context.size(messages) + (0 if json_mode else len(json.dumps(self._tools())))
        left = False
        for msg in self._results[:-1]:
            if total <= limit and not tight:
                break
            before = context.size(msg)
            _leave_out(msg)
            total -= before - context.size(msg)
            left = left or before != context.size(msg)
        return left


def _leave_out(msg: dict[str, Any]) -> None:
    """Replace the result in a tool result message (any provider's shape) with a note."""
    if "output" in msg:  # OpenAI Responses
        msg["output"] = context.LEFT_OUT
    elif isinstance(msg.get("content"), list):  # Anthropic: tool_result blocks
        for block in msg["content"]:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                block["content"] = context.LEFT_OUT
    else:
        msg["content"] = context.LEFT_OUT
