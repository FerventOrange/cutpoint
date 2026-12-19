"""Proposals of a chat turn: the ops checked with :func:`cutpoint.assistant.ops.apply_ops`,
sent back for their length or summary, built by code from the reading where the model's miss it
(:meth:`Proposing._built_from_reading`), topped up (:mod:`cutpoint.assistant.topup`) and paced
(:mod:`cutpoint.assistant.pacing`) by code, by :class:`Proposing`, the proposal part of
:class:`cutpoint.assistant.session.Turn`.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

from cutpoint import default_fit, pool_record
from cutpoint.assistant import context, intent, pacing
from cutpoint.assistant.amounts import FIT_SLACK_S, WORD_EDGE_S, edit_map, tolerance
from cutpoint.assistant.edges import Timing, length
from cutpoint.assistant.host import TurnHost
from cutpoint.assistant.ops import (
    EDGE_S,
    TIMING_FIELDS,
    _whole,
    apply_ops,
    change_counts,
    diff,
    rows_after,
    summary_gap,
)
from cutpoint.assistant.topup import STOP_SHARE, kind_groups, top_up
from cutpoint.assistant.window import TOLERANCE, length_window

logger = logging.getLogger(__name__)

MAX_SUMMARY = 500
MAX_EDGE_LINES = 2  # range-op lines a summary shows; the rest is "and N more changes"
MIN_MODEL_TEXT = 60  # characters of the model's own text the edge note leaves room for
MAX_SUGGESTIONS = 4
_PLACEHOLDER = re.compile(r"(?:none|null|n/a|-)\.?", re.I)
ANSWER_ASKED = (
    "The user asked a question: put your answer to it in the `answer` field of propose_edit "
    "(shown above the proposal), and propose again."
)
OUTPUT_NOT_ASKED = (
    "The user did not ask to change the export settings: leave set_output out, or keep it only "
    "if the message asks for it."
)  # with no reading of the settings, a set_output op is sent back once (#1385), as before #2007
MAX_LENGTH_BACKS = 3  # ... up to this many times a turn, then the closest one is offered
KEEPS_TIMES = ("set_output", "color", "rename")  # ops that leave every clip and its times alone
CUT_BY = ("shorten", "cut_range", "keep_range", "fit_to")  # ops where code picks a cut's edges
FIT_LINE = "Fit the edit to "  # how a fit_to op's line starts (ops._fit_to), dropped after a fill
FIT_OFF = 0.15  # a fit_to this far off the length asked is the model's miss: code fits it
CUT_OFF_S = 2.0  # each edge of a cut_range may be this far off the range asked ...
CUT_OFF = 0.1  # ... or this share of its length: the model may pick a sentence's end
CUT_OVER = 1.5  # a cut_range taking over this many times (and CUT_OFF_S) the time asked misses it
SAME_S = 0.5  # a length read this close to a kept range's edge or length is made of its numbers
# What code builds from the reading in the place of a proposal that misses it
# (Proposing._built_from_reading): its key for the eval hook below, and the proposal's line
BUILT = ("built_keep", "built_cut", "built_shorten", "built_fit", "built_minutes")
KEPT_LINE = "Kept only the part you named."
CUT_LINE = "Cut the part you named."
SHORTEN_LINE = "Took the time off the part you named."
AS_PROPOSED = "As the assistant proposed"  # the model's own proposal, the second choice
LEFT_OUT = "left_out"  # a proposal's set_output fields the message did not name (#1821)
PROPOSED = "proposed"  # ... and the model's proposal with them, offered as AS_PROPOSED
# set_output's fields a local model adds unasked (#1821), the only ones code leaves out of a
# message that names other export settings; never vertical or captions, which a message names in
# more ways than its words read. On a message that asks no export setting, every field its reading
# does not name goes (Proposing._asked_output).
DROPPABLE = frozenset({"loudnorm", "smart_tail", "speech_aware", "transition"})
# The user's names of set_output's fields, as the Export panel names them (web/chat.js OUTPUT_NAMES)
LEFT_OUT_NAMES = {
    "vertical": "vertical 9:16",
    "captions": "burned-in captions",
    "loudnorm": "loudness normalization",
    "smart_tail": "Smart tails",
    "speech_aware": "Speech-aware cuts",
    "transition": "the transition",
}

# a shorter edit asked with no length whose proposal plans this much longer than the edit is now
# is sent back once (#1815): past the 0.1 s the lengths are rounded to and the planner's small
# shifts, well under what a viewer notices
LONGER_SLACK_S = 0.5
LONGER_PAGE = "The proposal made the edit longer; asked again."

# Slips in an op that apply_ops refuses, repaired by code in place of a send-back (_repaired): an
# add or add_range whose at is a fraction goes in at that time of the edit, as the sequence block
# gives each row's at in edit seconds (_at_time); one below 0 is added last; a remove of a
# clip not in the sequence is left out; an add of a clip already there, with no times, is a move
# to its at (left out without one, or at the place it has). A shorten "from each" of more than the
# whole edit is sent back: no field of the reading tells time off each clip from time off the
# whole edit. The key of each, for the eval hook below
REPAIRS = ("repair_add_at", "repair_remove", "repair_add_present")
# The error of one op from apply_ops: "op 2 (add m4): already in the sequence; use move or trim"
_OP_ERROR = re.compile(r"op (\d+) \((add_range|add|remove)\b[^)]*\): (.+)", re.S)
REPAIRED = "repaired"  # a proposal's lines on the slips code repaired
LEAVE = "leave"  # ... and (label, ops) of the "leave it" choice: no move made of an add

# Eval hook (scripts/chat_eval.py sets these while it plays cases; the app never does): the keys of
# the send-back checks, which of them are off, and who is told when one fires with the ops sent
# back. A repair's key (REPAIRS) is told when code repaired the model's ops (it is told the model's
# ops); switched off, the slip is sent back to the model as before the repairs. A key of BUILT is
# told when code's proposal from the reading takes the place of the model's (told the model's
# ops); switched off, the model's proposal goes on as if it missed nothing.
SEND_BACKS = ("fit_to", "longer", "summary", "export", "export_only", "answer", *REPAIRS, *BUILT)
SEND_BACK_OFF: frozenset[str] = frozenset()
SEND_BACK_SEEN: Callable[[str, list[Any]], None] | None = None


class Proposing(TurnHost):
    """The proposals of :class:`cutpoint.assistant.session.Turn` (it works on the turn's
    state): ``propose_edit`` and the proposals code offers."""

    _start_seconds: float | None = None  # the sequence's length as the turn began (_now_seconds)
    # the export settings the reader's reading names, with those the regexes add; None with no
    # reading of them (no reader, no reading or a reply without settings): Turn._read_intent
    _read_settings: tuple[str, ...] | None = None

    def _checked(self, ops: Any, asked: bool = True) -> tuple[dict[str, Any] | None, str]:
        """``ops`` with real ids, applied to the turn's sequence: ``({ops, after, diff}, "")``
        or ``(None, why)``. ``asked``: the main proposal's, whose set_output fields the message
        did not name are left out (:meth:`_asked_output`); a suggestion's are left alone. A
        proposal with fields left out keeps the model's own, those fields with it, in
        :data:`PROPOSED` (the user may pick it); one that only set them is sent back once where
        the message asks an edit or other export settings (the ``export_only`` send-back; kept,
        offered if the turn ends without a proposal: :meth:`_offer_left_out`), else no change
        (:meth:`_no_change`)."""
        mapped, problem = _real_ops(ops, self.table)
        if mapped is None:
            return None, problem
        sets = [op for op in mapped if _sets_output(op)] if isinstance(mapped, list) else []
        mapped, left = self._asked_output(mapped) if asked else (mapped, [])
        if left and mapped == []:  # nothing but the settings left out
            # where the message asks an edit or other export settings, sent back once first (the
            # model may have missed what was asked), as before #2007
            again = (
                (self.intent.output or self.intent.edit)
                and "export_only" not in self._sent_back
                and self._fires("export_only", {"ops": sets})
            )
            full = self._checked_real(sets)[0]
            if again or full is None:
                self._sent_back.add("export_only")
                if full is not None:  # offered if the turn ends without a proposal
                    self._left_out_pending = {**self._no_change(), LEFT_OUT: left, PROPOSED: full}
                return None, (
                    "the proposal only changed export settings the user did not ask for "
                    f"({_listed(left)}); propose only what was asked"
                )
            self._noted(full)
            return {**self._no_change(), LEFT_OUT: left, PROPOSED: full}, ""
        checked, problem = self._repaired(mapped) if asked else self._checked_real(mapped)
        if left and checked is None:  # the model learns why its set_output went
            problem = f"{problem} ({_left_out_note(left)})"
        elif left and checked is not None:
            checked[LEFT_OUT] = left
            rest = [op for op in checked["ops"] if not _sets_output(op)]
            full = self._checked_real([*rest, *sets])[0]
            if full is not None:
                self._noted(full)
                checked[PROPOSED] = full
        return checked, problem

    def _no_change(self) -> dict[str, Any]:
        """A proposal that changes nothing: the sequence as it is, for a proposal whose
        set_output fields were all left out (:meth:`_asked_output`), shown with the model's own
        as its suggestion instead of being sent back (#2007)."""
        p = self.project
        planned = p.edges.plan(p.segments) if p.edges is not None else None
        rows = [dict(s) for s in p.segments]
        return {
            "ops": [],
            "after": rows,
            "diff": diff(p.segments, rows),
            "length": round(length(p.segments, planned), 1),
        }

    def _repaired(self, mapped: Any) -> tuple[dict[str, Any] | None, str]:
        """:meth:`_checked_real` of ``mapped``, with the slips of :data:`REPAIRS` repaired by
        code (:meth:`_repair`, one op at a time, in the order apply_ops refuses them) when
        that makes the ops apply: the proposal then has a user's line on each in
        :data:`REPAIRED`, and the choice without the move made of an add in :data:`LEAVE`. When an
        op is refused for anything else, a slip is not one of those or a repair is switched off,
        the model's ops are refused for their first problem, as before the repairs."""
        checked, problem = self._checked_real(mapped)
        if checked is not None or not isinstance(mapped, list):
            return checked, problem
        ops = _orders_as_adds(mapped, bool(self.project.segments))
        keys: list[str] = []
        lines: list[str] = []
        move: dict[str, Any] | None = None
        now = problem
        for _ in range(len(ops)):
            fix = self._repair(ops, now)
            if fix is None or fix[0] in SEND_BACK_OFF:
                return None, problem
            key, ops, line, made = fix
            keys.append(key)
            lines.append(line)
            move = made or move
            checked, now = self._checked_real(ops)
            if checked is not None:
                break
        if checked is None:
            return None, problem
        for key in keys:
            if SEND_BACK_SEEN is not None:
                SEND_BACK_SEEN(key, list(mapped))
        logger.info("assistant: code repaired the proposal's ops: %s", keys)
        checked[REPAIRED] = lines
        if move is not None:
            label = f"Leave {self.table.name(move['id'])} where it is"
            checked[LEAVE] = (label, [op for op in ops if op is not move])
        return checked, ""

    def _repair(
        self, ops: list[Any], problem: str
    ) -> tuple[str, list[Any], str, dict[str, Any] | None] | None:
        """``(key, ops, line, move)``: ``ops`` with the slip apply_ops refused for ``problem``
        repaired (:data:`REPAIRS`), the user's line on it and the move op made of an add (None
        for any other repair); None when ``problem`` is no such slip or what the op meant is
        unclear (a position in words, an add with times of its own)."""
        found = _OP_ERROR.fullmatch(problem)
        n = int(found[1]) if found else 0
        op = ops[n - 1] if 0 < n <= len(ops) else None
        if found is None or not isinstance(op, dict) or op.get("op") != found[2]:
            return None
        kind, why = found[2], found[3]
        sid = op.get("id")
        name = self.table.name(sid) if isinstance(sid, str) else ""
        if kind == "add_range" and isinstance(op.get("source"), str):  # a range has no id
            name = f"the clip from {self.table.file(op['source'])}"
        head, tail = ops[: n - 1], ops[n:]
        if kind in ("add", "add_range") and why.startswith("at must be a position"):
            at = _num(op.get("at"))
            if at is None:  # "end", "first": unclear
                return None
            if at < 0:
                place, line = (
                    None,
                    (
                        f"The assistant put {name} at position {at:g}, which is not one; "
                        "Cutpoint adds it last."
                    ),
                )
            else:  # a fraction: the edit seconds of the sequence block's at
                rows = self._rows_after(head, ops)
                if rows is None:
                    return None
                place, line = self._at_time(at, rows, name)
            fixed = {k: v for k, v in op.items() if k != "at"}
            if place is not None:
                fixed["at"] = place
            return "repair_add_at", [*head, fixed, *tail], line, None
        if kind == "remove" and why.endswith("there is nothing to remove"):
            line = (
                f"The assistant removed {name}, which is not in the sequence; "
                "Cutpoint left that out."
            )
            return "repair_remove", [*head, *tail], line, None
        if kind == "add" and why.startswith("already in the sequence"):
            if any(k in op for k in ("start", "end", "exact")):  # a trim, maybe: unclear
                return None
            at = _whole(op.get("at"))  # 3, 3.0 or "3", as apply_ops reads it
            if at is not None and (isinstance(at, bool) or not isinstance(at, int) or at < 0):
                return None  # a position in words or none: unclear
            rows = self._rows_after(head, ops)
            place = next((i for i, r in enumerate(rows or []) if r["id"] == sid), None)
            if rows is None or place is None:
                return None
            to = 1 if at == 0 else None if at is None else min(at, len(rows))
            if to is None or to == place + 1:  # no position, or the one it has
                line = (
                    f"The assistant added {name}, which is already in the sequence; "
                    "Cutpoint left that out."
                )
                return "repair_add_present", [*head, *tail], line, None
            move = {"op": "move", "id": sid, "to": to}
            line = (
                f"The assistant added {name} at position {at}, but it is already in the "
                f"sequence; Cutpoint moves it to position {to}."
            )
            return "repair_add_present", [*head, move, *tail], line, move
        return None

    def _rows_after(self, head: list[Any], ops: list[Any]) -> list[dict[str, Any]] | None:
        """The sequence rows after the ops ``head`` (a start of ``ops``), planned as ``ops``
        plan them; None when one of them is wrong."""
        p = self.project
        snap = p.edges.phrase_end if p.edges is not None else None
        moments = [*p.candidates, *self.found]
        return rows_after(p.segments, head, moments, p.durations, snap, self._planner_for(ops))

    def _at_time(self, t: float, rows: list[dict[str, Any]], name: str) -> tuple[int | None, str]:
        """``(at, line)``: where an add whose ``at`` is ``t`` edit seconds goes in ``rows`` (the
        sequence after the ops before it), and the user's line. It goes before the first clip
        that starts at or after ``t`` in the sequence the model was shown, its starts as the
        sequence block rounds them (:func:`context.sequence_block`): a time inside a clip puts it
        after that clip, the one playing then. Adds placed in different gaps keep the order of
        their times; adds in the same gap keep the proposal's order. A clip of those the ops
        before it removed gives way to the next one; past every one, or past the end, it is last
        (``at`` None). The line says "there" only where a clip starts at ``t`` or ``t`` is the
        edit's end."""
        p = self.project
        planned = p.edges.plan(p.segments) if p.edges is not None else None
        spans = edit_map(p.segments, planned) if p.segments else []
        said = f"The assistant put {name} at {t:g} s of the edit"
        if spans and t > spans[-1][1] + 0.05:
            return None, f"{said}, past its end; Cutpoint adds it last."
        starts = [(s["id"], round(a, 1)) for s, (a, _z) in zip(p.segments, spans, strict=True)]
        later = [sid for sid, a in starts if a >= t]
        ids = [r["id"] for r in rows]
        i = next((ids.index(x) for x in later if x in ids), None)
        there = (i is not None and dict(starts)[ids[i]] == t) or (
            i is None and bool(spans) and abs(t - spans[-1][1]) <= 0.05
        )
        playing = next(
            (s["id"] for s, (a, z) in zip(p.segments, spans, strict=True) if a < t < z), None
        )
        if i == 0:
            return 1, f"{said}; Cutpoint adds it {'there, ' if there else ''}first."
        if not ids:
            return None, f"{said}; Cutpoint adds it last."
        before = ids[-1 if i is None else i - 1]
        after = self.table.name(before)
        if there:
            how = f"there, after {after}"
        elif before == playing:
            how = f"after {after}, the clip playing then"
        else:
            how = f"after {after}"
        return (None if i is None else i + 1), f"{said}; Cutpoint adds it {how}."

    def _asked_output(self, ops: Any) -> tuple[Any, list[str]]:
        """``(ops, left out)``: ``ops`` with the :data:`DROPPABLE` set_output fields the message
        does not name (:attr:`intent.Intent.settings`) taken out of its set_output op, and the op
        dropped when none is left (#1821); the fields taken out, in the op's order. On a turn
        that asks no export setting (:attr:`intent.Intent.output`) with a reading of the
        settings (:attr:`_read_settings`), every field it does not name goes, vertical and
        captions too ("make it look good on phones" read as vertical keeps it). With no such
        reading, code cannot tell what was asked in every language: the ops are as they are and
        the set_output op is sent back once (:meth:`_send_back`, #1385). As they are when the
        message's words name no setting or leave them to the model."""
        if not isinstance(ops, list):
            return ops, []
        if self.intent.output:
            named, droppable = self.intent.settings, DROPPABLE
        else:
            named, droppable = self._read_settings, LEFT_OUT_NAMES
        if named is None:
            return ops, []
        out: list[Any] = []
        left: list[str] = []
        for op in ops:
            if isinstance(op, dict) and op.get("op") == "set_output":
                gone = [k for k in op if k in droppable and k not in named]
                left += gone
                op = {k: v for k, v in op.items() if k not in gone}
                if gone and len(op) == 1:  # no field left: no op
                    continue
            out.append(op)
        if left:
            logger.info("assistant: set_output fields not asked for left out: %s", left)
        return out, left

    def _checked_real(self, mapped: Any, clears: bool = False) -> tuple[dict[str, Any] | None, str]:
        """:meth:`_checked` for ops that already have real ids; ``clears``: code's own offer to
        remove every clip or most of them, for the user to apply (:meth:`_offer_clear`,
        :meth:`_rebuilt`), which a clear only the model read (:attr:`intent.Intent.clear_model`)
        allows and the model's own ops never."""
        mapped = _orders_as_adds(mapped, bool(self.project.segments))
        # a guess of look_for goes into the sequence only once view_moment showed it; the user
        # can add it themself from the chat
        blocked = self._unsure - self._viewed
        for n, op in enumerate(mapped if isinstance(mapped, list) else [], 1):
            if isinstance(op, dict) and op.get("op") == "add" and op.get("id") in blocked:
                return None, (
                    f"op {n}: {self.table.name(op['id'])} is an unconfirmed look_for window; "
                    "confirm it with view_moment first, or tell the user it is uncertain "
                    "(they can add it from the chat)"
                )
        p = self.project
        known = [c for c in self.found if c["id"] not in blocked]
        mapped = self._bounded(mapped)
        mapped = self._at_words(mapped, [*p.candidates, *known])
        planner = self._planner_for(mapped)  # with the Smart tails / Speech-aware it sets
        out = apply_ops(
            p.segments,
            mapped,
            [*p.candidates, *known],
            p.durations,
            name=self.table.name,
            planner=planner,
            words=self._word_edges,
        )
        if out.error:
            return None, out.error
        if out.color is None and out.output is None and not any(row["changes"] for row in out.diff):
            return None, "these ops leave the sequence as it is"
        if p.segments and not out.after and not (self.intent.clear or clears):
            if self.intent.clear_model:  # code offers it at the end of the turn (_offer_clear)
                return None, (
                    "these ops remove every clip; the app offers that clear for the user to "
                    "confirm, so propose no other change"
                )
            return None, (
                "these ops remove every clip, but the user did not ask to clear or start over; "
                "keep the clips that stay and change only what was asked"
            )
        # a range op removes the clips of the stretch it was asked to cut: only the others count
        removed = sum(
            "removed" in row["changes"] and row["id"] not in out.range_removed for row in out.diff
        )
        planned = planner.plan(out.after or []) if planner is not None else None
        have = length(p.segments, p.edges.plan(p.segments) if p.edges is not None else None)
        wants_less = self._asks_less(have)  # asks for removal
        if (
            p.segments
            and 2 * removed >= len(p.segments)
            and not (self.intent.remove or self.intent.keeps or wants_less or clears)
        ):
            return None, (
                f"you removed {removed} of {len(p.segments)} clips; the user didn't ask to "
                "remove any. Keep the clips that are there and add or change only what was asked"
            )
        checked: dict[str, Any] = {
            "ops": mapped,
            "after": out.after,
            "diff": out.diff,
            "length": round(length(out.after or [], planned), 1),  # seconds as exported
        }
        if out.color is not None:
            checked["color"] = out.color
        if out.output is not None:
            checked["output"] = out.output
        if planner is not p.edges and planner is not None:
            # the timing it plans with once applied, and the length before as exported (#1385)
            checked["timing_after"] = planner.timing.to_json()
            checked["length_before"] = round(have, 1)
        if out.notes:
            checked["notes"] = out.notes
            checked["ignored"] = len(out.ignored)
        if out.adjustments:
            checked["adjustments"] = out.adjustments
        used = {row["id"] for row in out.after or []}
        if moments := [c for c in known if c["id"] in used]:
            checked["moments"] = moments  # look_for finds: the page's analysis does not have them
        return checked, ""

    def _planner_for(self, ops: Any) -> Any:
        """The turn's planner (``project.edges``) or, when ``ops`` have a set_output op that
        turns Smart tails or Speech-aware cuts on or off, one that plans with them as they will
        be (:meth:`edges.Timing.with_output`): the ops cut, and the proposal is measured, as
        exported after Apply (#1385)."""
        edges = self.project.edges
        timed = getattr(edges, "timed", None)
        if edges is None or timed is None or not isinstance(ops, list):
            return edges
        sets = next((op for op in ops if isinstance(op, dict) and op.get("op") == "set_output"), {})
        given = {k: sets[k] for k in TIMING_FIELDS if isinstance(sets.get(k), bool)}
        after = edges.timing.with_output(given)
        return edges if not given or after == edges.timing else timed(after)

    def _fit_note(self, have: float) -> str:
        """The model's note on a proposal of ``have`` seconds outside the length asked that does
        not fit it with ``fit_to`` (#1370); for a change too small for ``fit_to``
        (:func:`intent.fits`), to add or lengthen clips instead (#1787)."""
        target = self.intent.target_seconds or 0.0
        change = self.intent.length_change
        if change is not None and not intent.fits(self.intent):  # too small for fit_to (#1787)
            return (
                f"This proposal makes {have:.0f} s; the user asked for about {target:g} s "
                f"({change:+g} s): add or lengthen clips by the rest and propose again."
            )
        seconds = self.intent.fit_seconds(have) or target  # a window: its nearer end
        return (
            f"This proposal makes {have:.0f} s of the {self._asked()} asked; use "
            f'{{"op": "fit_to", "seconds": {seconds:g}}} instead of trims and removes, '
            "keep your other ops (such as set_output, adds and moves), and propose again."
        )

    def _asked(self, spec: str = ".0f") -> str:
        """The length asked, for a line, its seconds formatted with ``spec``: "120 s", or a
        window's "120 to 180 s"."""
        target = self.intent.target_seconds or 0.0
        high = self.intent.max_seconds
        if self.intent.length_bound == intent.BETWEEN and high is not None:
            return f"{target:{spec}} to {high:{spec}} s"
        return f"{target:{spec}} s"

    def _fit_suggestion(self, main: dict[str, Any]) -> dict[str, Any] | None:
        """A "Fit to T s" suggestion for a proposal ``main`` still outside the length asked after
        the send-back that named ``fit_to`` (#1370): ``main``'s ops but its trims and removes,
        then ``fit_to`` the length asked (when those do not apply, ``fit_to`` with ``main``'s
        set_output op alone); None for any other proposal, or when the fit does not apply or
        comes no closer to the length asked than ``main``."""
        target = self.intent.target_seconds
        if not target or "fit_to" not in self._sent_back or _fits(main["ops"]):
            return None
        if not intent.fits(self.intent):  # a change too small for fit_to to make (#1787)
            return None
        if not (self._short(main["length"]) or self._over(main["length"])):
            return None
        # a window: its nearer end (short or over, so outside it)
        fit = {"op": "fit_to", "seconds": self.intent.fit_seconds(main["length"]) or target}
        ops = [op for op in main["ops"] if isinstance(op, dict)]
        # main's adds, moves and settings, its hand trims and removes left to fit_to
        kept = [op for op in ops if op.get("op") not in ("trim", "remove")]
        checked = self._checked_real([*kept, fit])[0]
        if checked is None:  # the bare fit, with main's settings
            checked = self._checked_real(
                [fit, *(op for op in ops if op.get("op") == "set_output")]
            )[0]
        if checked is None or self._rank(checked) >= self._rank(main):  # only a closer one
            return None
        line = " ".join(checked.pop("adjustments", []))
        for key in ("notes", "ignored"):
            checked.pop(key, None)
        return self._numbered("s", f"Fit to {target:g} s. {line}".strip(), checked)

    def _cut_suggestion(self, main: dict[str, Any]) -> dict[str, Any] | None:
        """A suggestion to cut exactly the seconds the user asked to take off
        (:attr:`intent.Intent.cut_seconds`) with a ``shorten`` op, for a proposal ``main`` that
        trims or removes more than one clip for it instead of letting code pick the edges; None
        for any other proposal, or when the shorten does not apply or its planned amount is not
        within :func:`amounts.tolerance` of the seconds asked. Its line follows the label. It keeps
        ``main``'s rename ops and set_output op; one that sets Smart tails or Speech-aware cuts gets none (the
        seconds asked are then of either timing)."""
        cut = self.intent.cut_seconds
        ops = [op for op in main["ops"] if isinstance(op, dict)]
        kinds = {op.get("op") for op in ops}
        if cut is None or not kinds & {"trim", "remove"} or kinds & set(CUT_BY):
            return None
        output = [op for op in ops if op.get("op") == "set_output"]
        if any(k in op for op in output for k in TIMING_FIELDS):
            return None
        # first, as shorten may drop a clip; only of clips in the sequence: the adds are not kept
        present = {s["id"] for s in self.project.segments}
        names = [op for op in ops if op.get("op") == "rename" and op.get("id") in present]
        rows = {op.get("id") for op in ops if op.get("op") in ("trim", "remove")}
        if len(rows) <= 1:  # one clip trimmed or removed: the user's cut may be that clip's
            return None
        shorten: dict[str, Any] = {"op": "shorten", "seconds": cut}
        if self.intent.cut_from is not None:  # "the first 30 s": off the start (#1787)
            shorten["from"] = self.intent.cut_from
        checked = self._checked_real([*names, shorten, *output])[0]
        if checked is None:
            return None
        p = self.project
        have = length(p.segments, p.edges.plan(p.segments) if p.edges is not None else None)
        if abs(have - checked["length"] - cut) > tolerance(cut) + 0.05:  # length is in tenths
            return None
        line = " ".join(checked.pop("adjustments", []))
        for key in ("notes", "ignored"):
            checked.pop(key, None)
        return self._numbered("s", f"Cut exactly {cut:g} s. {line}".strip(), checked)

    def _keep_built(self, ops: list[dict[str, Any]]) -> dict[str, Any] | None:
        """The proposal code builds for the range the message keeps
        (:attr:`intent.Intent.keep_range`, #1788) from a proposal's ``ops`` (none when the model
        proposed nothing): a ``keep_range`` op at those edit times, after the rename ops of clips
        in the sequence, then the color ops and the remove and move ops of clips the keep leaves
        (dropped together when they do not apply after it), then the set_output op when the
        message asks for an export setting. None when nothing is kept or it does not apply."""
        kept = self.intent.keep_range
        if kept is None:
            return None
        present = {s["id"] for s in self.project.segments}
        names = [op for op in ops if op.get("op") == "rename" and op.get("id") in present]
        output = [op for op in ops if op.get("op") == "set_output"] if self.intent.output else []
        keep = {"op": "keep_range", "edit_from": kept[0], "edit_to": kept[1]}
        bare = self._checked_real([*names, keep, *output])[0]
        if bare is None:
            return None
        alive = {r["id"] for r in bare["after"] or []}
        carried = [
            op
            for op in ops
            if op.get("op") == "color"
            or (op.get("op") in ("remove", "move") and op.get("id") in alive)
        ]
        full = self._checked_real([*names, keep, *carried, *output])[0] if carried else None
        return full or bare

    def _keep_wins(self) -> None:
        """A range kept and a length read of the same numbers are one ask (#1842): "keep only 2
        to 3 minutes" may be read as the range 120-180 and also as a window of 120 to 180 s. The
        range wins and the turn drops the length (its target, window, change and factor), so no
        fit, length send-back or fill fights the keep. A length that is not the range's own edges
        or its length (within :data:`SAME_S`) stays. Called before the prompt is built
        (``Turn._loop``), so the model is given no length target or fit rule the proposal drops,
        and where proposing starts."""
        read = self.intent
        kept, target, high = read.keep_range, read.target_seconds, read.max_seconds
        if kept is None or not target:
            return
        own = (kept[0], kept[1], kept[1] - kept[0])

        def same(x: float) -> bool:
            return any(abs(x - n) <= SAME_S for n in own)

        if same(target) and (high is None or same(high)):
            logger.info("assistant: the length read is the range kept; the range wins (#1842)")
            self.intent = replace(
                read,
                target_seconds=None,
                max_seconds=None,
                length_bound=intent.ABOUT,
                length_change=None,
                change_factor=None,
            )

    def _built_from_reading(self, main: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        """``(line, proposal)``: the proposal code builds from the reading in the place of the
        model's ``main`` when ``main`` misses what the reading asks in full, and the line that
        starts its summary; None when ``main`` does it, the reading is not complete, or code's
        ops do not apply (``main`` goes on). One rule, by what the reading names, first match:

        - a range kept (:attr:`intent.Intent.keep_range`, #1788): code's ``keep_range``
          (:meth:`_keep_built`) when ``main`` has no keep_range at those times (its edges within
          :data:`WORD_EDGE_S`, as :meth:`_at_words` may move one onto a word) or its length is
          not within :func:`amounts.tolerance` of code's. A length of the same numbers is gone
          by then (:meth:`_keep_wins`);
        - a part cut, with no length of the whole edit (:meth:`_part_asked`): a ``cut_range`` of
          the range, a ``shorten`` off the edge, or both, in the place of ``main``'s fit_to,
          shorten and cut_range ops (:func:`_cuts_part`) when ``main`` fits the whole edit's
          length, shortens clips outside the part (:meth:`_outside_edge`,
          :meth:`_outside_range`), its cuts miss it (:meth:`_missed_cut`) or its shorten gives
          the minutes said (:meth:`_minutes`); its other ops after them (when those do not
          apply, its set_output op alone);
        - a length (:attr:`intent.Intent.target_seconds`, one fit_to can make): each fit_to of
          ``main`` more than :data:`FIT_OFF` off it (a window: outside it) fits to it (a window:
          its nearer end) instead;
        - time taken off (:attr:`intent.Intent.cut_seconds`): a shorten whose seconds are the
          minutes said ("cut 2 minutes", ``"seconds": 2``) takes the seconds read.

        The eval hook is told the key of :data:`BUILT` (:meth:`_fires`)."""
        read = self.intent
        ops = [op for op in main["ops"] if isinstance(op, dict)]
        built: dict[str, Any] | None = None
        key = line = ""
        if read.keep_range is not None:
            key, line = "built_keep", KEPT_LINE
            if not self._keeps(main, ops):
                built = self._keep_built(ops)
        elif (part := self._part_asked()) is not None:
            key, line = (
                ("built_cut", CUT_LINE) if read.cut_range else ("built_shorten", SHORTEN_LINE)
            )
            if (
                _fits(ops)
                or self._outside_edge(main)
                or self._outside_range(main)
                or self._missed_cut(main)
                or self._minutes(ops) is not None
            ):
                others = [op for op in ops if not _cuts_part(op)]
                output = [op for op in ops if op.get("op") == "set_output"]
                built = self._checked_real([*part, *others])[0]
                built = built or self._checked_real([*part, *output])[0]
        if built is None and (fitted := self._fitted(main, ops)) is not None:
            (key, line), built = fitted[0], self._checked_real(fitted[1])[0]
        if built is None and (fixed := self._minutes(ops)) is not None:
            (key, line), built = fixed[0], self._checked_real(fixed[1])[0]
        if built is None or built["ops"] == main["ops"] or not self._built_fires(key, main):
            return None
        logger.info("assistant: the proposal missed the reading; code's proposal first (%s)", key)
        return line, built

    def _built_fires(self, key: str, main: dict[str, Any]) -> bool:
        """:meth:`_fires` for the :data:`BUILT` ``key``: each key named once, as the eval reads
        the keys a check fires from this module's source."""
        fires = {
            "built_keep": lambda: self._fires("built_keep", main),
            "built_cut": lambda: self._fires("built_cut", main),
            "built_shorten": lambda: self._fires("built_shorten", main),
            "built_fit": lambda: self._fires("built_fit", main),
            "built_minutes": lambda: self._fires("built_minutes", main),
        }
        return fires[key]()

    def _keeps(self, main: dict[str, Any], ops: list[dict[str, Any]]) -> bool:
        """Whether the proposal ``main`` (its dict ``ops``) keeps the range the message keeps,
        as :meth:`_built_from_reading` judges it; true when there is none or code's keep_range
        does not apply."""
        kept = self.intent.keep_range
        checked = self._keep_built(ops)
        if kept is None or checked is None:
            return True
        at = any(
            op.get("op") == "keep_range"
            and (edges := _range_edges(op)) is not None
            and all(
                abs(x - want) <= WORD_EDGE_S + 1e-6 for x, want in zip(edges, kept, strict=True)
            )
            for op in ops
        )
        span = kept[1] - kept[0]
        return at and abs(main["length"] - checked["length"]) <= tolerance(span) + 0.05

    def _part_asked(self) -> list[dict[str, Any]] | None:
        """The ops the reading asks for a part of the edit, in full, with no length of the whole
        edit and no range kept: ``cut_range`` of the range it cuts
        (:attr:`intent.Intent.cut_range`, its end at most the edit's) when the time taken off is
        none or that range's own; that and a ``shorten`` of ``cut_seconds`` off the edge
        ``cut_from`` when it names one (only the cut when the range is that much at that edge:
        "the first 30 s, 0:00 to 0:30"); the shorten alone for time off an edge with no range.
        None for anything else: time taken off besides or inside a range, with no edge, is not
        one op ("cut 10 s out of 2:00-3:00")."""
        read = self.intent
        seconds, side = read.cut_seconds, read.cut_from
        if read.target_seconds or read.keep_range is not None:
            return None
        shorten = {"op": "shorten", "seconds": seconds, "from": side}
        if read.cut_range is None:
            return [shorten] if side is not None and seconds else None
        total = self._now_seconds()
        low, high = read.cut_range[0], min(read.cut_range[1], total)
        if low >= high:
            return None
        cut = {"op": "cut_range", "edit_from": low, "edit_to": high}
        own = seconds is None or abs(seconds - (high - low)) <= tolerance(high - low)
        near = tolerance(high - low)
        at_edge = low <= near if side == intent.START else high >= total - near
        if own and (side is None or at_edge):
            return [cut]
        return [cut, shorten] if side is not None else None

    def _fitted(
        self, main: dict[str, Any], ops: list[dict[str, Any]]
    ) -> tuple[tuple[str, str], list[dict[str, Any]]] | None:
        """``((key, line), ops)`` of :meth:`_built_from_reading` for a length: ``ops`` with each
        fit_to more than :data:`FIT_OFF` off the length asked (a window: outside it) fitting to
        it (a window: the end on its side); None when there is none, no length, or one fit_to
        cannot make (:func:`intent.fits`)."""
        target = None if self._as_is(main) else self.intent.target_seconds
        if not target or not intent.fits(self.intent):
            return None
        low, high = self._window() if self.intent.length_bound == intent.BETWEEN else (None, None)

        def right(x: float | None) -> float | None:
            """The seconds a fit_to of ``x`` should have, None when it has them."""
            if x is None:
                return None
            if low is not None and high is not None:  # a window: its ends, as asked
                return None if low <= x <= high else (target if x < low else high)
            return target if abs(x - target) > FIT_OFF * target else None  # type: ignore[operator]

        given = [_num(op.get("seconds")) for op in _fits(ops)]
        off = [(x, r) for x in given if (r := right(x)) is not None]
        if not off:
            return None
        out = []
        for op in ops:
            fix = right(_num(op.get("seconds"))) if op.get("op") == "fit_to" else None
            out.append(op if fix is None else {"op": "fit_to", "seconds": fix})
        was, now = off[0]
        line = (
            f"Fit the edit to {now:g} s for the {self._asked('g')} you asked for "
            f"(the assistant's fit was {was:g} s)."
        )
        return ("built_fit", line), out

    def _minutes(
        self, ops: list[dict[str, Any]]
    ) -> tuple[tuple[str, str], list[dict[str, Any]]] | None:
        """``((key, line), ops)`` of :meth:`_built_from_reading` for time taken off: ``ops`` with
        each shorten whose ``seconds`` x 60 is the :attr:`intent.Intent.cut_seconds` read ("cut 2
        minutes", ``"seconds": 2``) given those seconds; None when there is none."""
        cut = self.intent.cut_seconds
        if not cut:
            return None
        out = []
        given = None
        for op in ops:
            seconds = _num(op.get("seconds")) if op.get("op") == "shorten" else None
            if seconds is not None and abs(seconds * 60 - cut) <= 1e-6:
                given = seconds
                op = {**op, "seconds": cut}
            out.append(op)
        if given is None:
            return None
        line = f"Shortened by {cut:g} s as you asked (the assistant gave the minutes, {given:g})."
        return ("built_minutes", line), out

    def _show_built(
        self, line: str, built: dict[str, Any], main: dict[str, Any], answer: str
    ) -> tuple[str, bool]:
        """Show code's proposal ``built`` (:meth:`_built_from_reading`) with ``line``, the slips
        repaired in the model's ``main`` and the settings left out of it, and its own edge note;
        with no fill or pacing of code's ops. ``main``, the model's proposal, stays under it as
        the first suggestion, :data:`AS_PROPOSED` (with the set_output fields left out of it,
        :data:`PROPOSED`). ``answer``: the answer to a question asked
        with the edit, a reply line above it."""
        lines = [line, *main.pop(REPAIRED, []), _left_out_line(main.pop(LEFT_OUT, []))]
        summary = " ".join(x for x in lines if x)
        note = self._edge_note(built, MAX_SUMMARY - len(summary) - 1)
        self._noted(built)
        summary = f"{summary} {note}".strip()
        main.pop(LEAVE, None)
        self._noted(main)
        full = main.pop(PROPOSED, None)  # the model's, with the settings left out of it
        second = self._numbered("s", AS_PROPOSED, full or main)
        self._unanswered = self._left_out_pending = None
        if answer and self.intent.asks:  # the answer to a question asked with the edit
            self._emit({"kind": "reply", "text": answer})
        event = {"kind": "proposal", **self._numbered("p", summary, built)}
        self._emit({**event, "suggestions": [second]})
        return "", True

    def _at_words(self, ops: Any, moments: list[dict[str, Any]]) -> Any:
        """``ops`` with each add or trim edge (in seconds or as a delta) within
        :data:`WORD_EDGE_S` of a find_words hit edge (this message's or an earlier one's) moved
        onto the nearest one, and ``"exact": true``: the cut the user asked for at a word stays
        there at export, as an add_range row's. A cut_range or keep_range whose every edge (in
        edit seconds; the edit's own start and end are none) is that close to a hit edge is
        moved onto them and made exact the same way (:meth:`_range_at_words`). An op with
        ``"exact": false`` is left as it is. The proposal keeps the flag, so a rebase on save
        marks the row again.

        A delta, or a range edge, counts from the rows as :func:`rows_after` leaves them after
        the ops before it; when those ops are wrong, the op is left as given."""
        if not self._word_edges or not isinstance(ops, list):
            return ops
        p = self.project
        snap = p.edges.phrase_end if p.edges is not None else None
        planner = self._planner_for(ops)
        own = {m["id"]: m for m in moments}
        out: list[Any] = []
        for op in ops:
            kind = op.get("op") if isinstance(op, dict) else None
            sid = op.get("id") if isinstance(op, dict) else None
            if kind in ("cut_range", "keep_range") and op.get("exact") is not False:
                rows = rows_after(p.segments, out, moments, p.durations, snap, planner)
                out.append(self._range_at_words(op, rows, planner))
                continue
            if not isinstance(sid, str) or kind not in ("add", "trim"):
                out.append(op)
                continue
            row: dict[str, Any] = dict(own.get(sid) or {})  # an add: the moment's own range
            if kind == "trim":
                rows = rows_after(p.segments, out, moments, p.durations, snap, planner)
                row = next((r for r in rows or [] if r.get("id") == sid), {})
            source = row.get("source") or (own.get(sid) or {}).get("source")
            hits = [w for src, w in self._word_edges if src == source]
            for edge in ("start", "end"):
                t = _num(op.get(edge))
                delta = _num(op.get(f"{edge}_delta")) if kind == "trim" else None
                if t is None and delta is not None and _num(row.get(edge)) is not None:
                    t = row[edge] + delta
                if t is None:
                    continue
                at = t
                near = min(hits, key=lambda w: abs(w - at), default=None)
                close = near is not None and abs(near - t) <= WORD_EDGE_S + 1e-6
                if close and op.get("exact") is not False:
                    # on the word (a small model rounds 3627.04 to 3627): the hit's own time
                    op = {k: v for k, v in op.items() if k != f"{edge}_delta"}
                    op |= {edge: near, "exact": True}
            out.append(op)
        return out

    def _range_at_words(
        self, op: dict[str, Any], rows: list[dict[str, Any]] | None, planner: Any
    ) -> dict[str, Any]:
        """The range ``op`` on ``rows`` (planned by ``planner``, as the op plans them) with each
        edge it sets (``edit_from``, ``edit_to`` or their aliases) moved onto the find_words hit
        edge within :data:`WORD_EDGE_S` of it, and ``"exact": true``; as it is when an edge is no
        such one or it sets none (the edit's own start and end are no edge). An edge at a
        played clip's edge (within :data:`ops.EDGE_S`) is kept where it is and counts as set, so
        a cut started where a clip begins, as the #1469 advice says, is exact with the other
        edge on a word. An edge is matched only to words a row plays, in rows within
        :data:`WORD_EDGE_S` of it, so it is never moved into the row next to that one."""
        if not rows:
            return op
        edges = planner.plan(rows) if planner is not None else None
        spans = edit_map(rows, edges)
        total = spans[-1][1]
        moved: dict[str, float] = {}
        given: list[str] = []
        for key, aliases in (("edit_from", ("from", "start")), ("edit_to", ("to", "end"))):
            name = next((k for k in (key, *aliases) if op.get(k) is not None), key)
            x = _num(op.get(name))
            if x is None:
                return op
            if x <= 1e-6 or x >= total - 1e-6:  # the edit's own start or end
                continue
            # a clip's edge (where the #1469 advice starts a cut): set, not moved
            if any(abs(x - b) <= EDGE_S for a, z in spans if z > a for b in (a, z)):
                continue
            best: tuple[float, float] | None = None  # (distance, edit seconds on the word)
            for row, (e0, e1) in zip(rows, spans, strict=True):
                if e1 - e0 <= 0 or not e0 - WORD_EDGE_S <= x <= e1 + WORD_EDGE_S:
                    continue
                ps = (edges or {}).get(row["id"], (row["start"], row["end"]))[0]
                t = ps + x - e0  # in the source, as the op cuts it
                for src, w in self._word_edges:
                    # only a word the row plays: the edge stays in that row
                    inside = ps - 1e-6 <= w <= ps + (e1 - e0) + 1e-6
                    if src == row["source"] and inside and (best is None or abs(w - t) < best[0]):
                        best = (abs(w - t), e0 + w - ps)
            if best is None or best[0] > WORD_EDGE_S + 1e-6:
                return op
            moved[key] = round(best[1], 3)
            given.append(name)
        if not moved:
            return op
        return {k: v for k, v in op.items() if k not in given} | moved | {"exact": True}

    @staticmethod
    def _fires(key: str, main: dict[str, Any]) -> bool:
        """Whether the send-back ``key`` (:data:`SEND_BACKS`), whose other conditions hold, is on;
        the eval hook is told when it is."""
        if key in SEND_BACK_OFF:
            return False
        if SEND_BACK_SEEN is not None:
            SEND_BACK_SEEN(key, list(main["ops"]))
        return True

    def _tool_propose_edit(self, args: dict[str, Any]) -> tuple[str, bool]:
        if self._picked is not None:  # best_talk chose the clips: only the rest of the message
            return self._rest(args)
        self._keep_wins()
        # shown only above this call's own proposal; a placeholder ("None") is a real answer to a
        # question once the answer was asked for
        asked = self.intent.asks and "answer" in self._sent_back
        answer = _answer_line(args.get("answer"), asked)
        unanswered = not answer  # a question's answer is asked for once (below)
        summary = args.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            return "error: summary must be one sentence for the user", False
        proposed, problem = self._checked(args.get("ops"))
        if proposed is None:
            return self._rejected(
                problem, f"error: proposal rejected: {problem}. Fix the ops and propose again."
            )
        main = proposed
        leave = main.get(LEAVE)  # the "leave it where it is" choice of a repaired add
        if (built := self._built_from_reading(main)) is not None:  # code's, the model's second
            return self._show_built(*built, main, answer)
        if PROPOSED in main and not main["ops"]:  # only set_output fields left out: no change
            return self._show_left_out(main, answer)
        gap = summary_gap(summary, main["diff"], main.get("color"), main.get("output"))
        if wrong := self._length_gap(summary, main, lambda: self._other_lengths(main)):
            gap = f"{gap} {wrong}" if gap else wrong
        if back := self._send_back(summary, main, gap):
            note, page = back
            if main.get("notes"):  # the model learns that its edges were not used
                plain = self._ignored_line(main.get("ignored") or 0)
                return self._rejected(
                    f"{page} {plain}".strip(), f"{note} {' '.join(main['notes'])}"
                )
            return self._rejected(page, note)
        swapped = False  # the closest sent-back proposal is shown instead of this one
        changed = bool(gap)  # a summary that claims what the ops do not do: see _finished
        raw = args.get("suggestions")
        target = self.intent.target_seconds
        if target and self._candidates:  # a sent-back one may be closer than this retry
            was = self._closest()
            if was is not None and self._rank(was[1]) < self._rank(main):
                summary, main, changed = was
                swapped = True
                raw = []  # its suggestions were not kept
                answer = ""  # it describes this call's proposal, not the one shown
                leave = main.get(LEAVE)
        over = target and not self._as_is(main) and self._rank(main)[0] and not _fits(main["ops"])
        if (
            over and self._length_backs < MAX_LENGTH_BACKS and self._fires("fit_to", main)
        ):  # over the length asked: fit_to
            self._length_backs += 1
            return self._rejected(self._over_line(main["length"]), self._fit_note(main["length"]))
        full = main.pop(PROPOSED, None)  # the model's, with the settings left out of it
        summary, main = self._finished(summary, main, changed)
        if (
            unanswered
            and not swapped
            and not (main.get("auto") or main.get("pace"))
            and self.intent.asks
            and not self._closing
            and "answer" not in self._sent_back
            and self._fires("answer", main)
        ):
            self._sent_back.add("answer")  # once a turn, after the length checks above
            self._unanswered = (summary, main, full)  # offered if the turn ends without one
            logger.info("assistant: proposal sent back for the answer to a question")
            return ANSWER_ASKED, False  # no page line: the model is asked, nobody is told
        if main.get("auto") or main.get("pace"):  # filled, topped up or spread by code: the
            answer = ""  # answer describes the model's proposal, not the one shown
        own = self._cut_suggestion(main) or self._fit_suggestion(main)
        suggestions = [own] if own is not None else []
        if (left_as := self._leave_suggestion(leave)) is not None:  # first: the model's reading
            suggestions.insert(0, left_as)
        if full is not None:  # before it, the model's own proposal with the settings left out
            suggestions.insert(0, self._numbered("s", AS_PROPOSED, full))
        for sug in (raw if isinstance(raw, list) else [])[: MAX_SUGGESTIONS - len(suggestions)]:
            label = sug.get("label") if isinstance(sug, dict) else None
            checked = (
                self._checked(sug.get("ops"), asked=False)[0] if isinstance(label, str) else None
            )
            if checked is None or not isinstance(label, str) or not label.strip():
                logger.debug("assistant: dropped a suggestion that does not apply: %r", sug)
                continue
            for key in ("notes", "ignored", "adjustments"):
                checked.pop(key, None)
            suggestions.append(self._numbered("s", label.strip()[:80], checked))
        self._unanswered = self._left_out_pending = None
        event = {"kind": "proposal", **self._numbered("p", summary.strip(), main)}
        if answer:  # the answer to a question asked with the edit: a reply line above it, not
            self._emit({"kind": "reply", "text": answer})  # checked for claims (#1713)
        self._emit({**event, "suggestions": suggestions})
        return "", True

    def _show_left_out(self, main: dict[str, Any], answer: str) -> tuple[str, bool]:
        """Show the proposal ``main`` whose ops were only set_output fields left out
        (:meth:`_checked`): no change, the user's line on them, and the model's own proposal as
        the suggestion :data:`AS_PROPOSED`. Not sent back, so the model cannot loop on it
        (#2007). ``answer``: the answer to a question asked with the edit, a reply line above
        it."""
        summary = _left_out_line(main.pop(LEFT_OUT, []))
        second = self._numbered("s", AS_PROPOSED, main.pop(PROPOSED))
        self._unanswered = self._left_out_pending = None
        if answer and self.intent.asks:
            self._emit({"kind": "reply", "text": answer})
        event = {"kind": "proposal", **self._numbered("p", summary, main)}
        self._emit({**event, "suggestions": [second]})
        return "", True

    def _leave_suggestion(self, leave: tuple[str, list[Any]] | None) -> dict[str, Any] | None:
        """The "Leave m4 where it is" suggestion for a proposal whose add of a clip already in
        the sequence code made a move (:meth:`_repair`; ``leave``, its :data:`LEAVE`): its ops
        without that move. None for any other proposal, or when they change nothing or do not
        apply."""
        if leave is None:
            return None
        label, ops = leave
        checked = self._checked_real(ops)[0]
        if checked is None:
            return None
        for key in ("notes", "ignored", "adjustments"):
            checked.pop(key, None)
        return self._numbered("s", label, checked)

    @staticmethod
    def _ignored_line(count: int) -> str:
        """The user's line on ``count`` adds whose edges were ignored; empty for none."""
        if not count:
            return ""
        who = "1 clip was" if count == 1 else f"{count} clips were"
        return f"{who} added at {'its' if count == 1 else 'their'} own length: the times asked did not fit."

    @staticmethod
    def _edge_note(main: dict[str, Any], room: int) -> str:
        """The user's line on the adds whose edges were ignored and one on each range op
        (``main["adjustments"]``; the model's own notes stay in ``main["notes"]`` for its
        send-back), as one note of at most ``room`` characters: the first
        :data:`MAX_EDGE_LINES` lines, then "and N more changes". Lines that do not fit the room
        are left out of the shown ones and counted in the N."""
        lines = [Proposing._ignored_line(main.get("ignored") or 0), *main.get("adjustments", [])]
        lines = [line for line in lines if line]
        shown = lines[:MAX_EDGE_LINES]
        while True:
            more = len(lines) - len(shown)
            tail = [f"and {more} more change{'s' * (more != 1)}."] if more else []
            note = " ".join([*shown, *tail])
            if len(note) <= room or not shown:
                return note if len(note) <= room else ""
            shown.pop()

    @staticmethod
    def _drop_fit_line(main: dict[str, Any]) -> None:
        """The proposal ``main`` loses its fit_to lines once Auto-fill reached the length
        asked: they say the length before the fill, no longer true (#1782)."""
        if (main.get("auto") or {}).get("reached") and "adjustments" in main:
            main["adjustments"] = [a for a in main["adjustments"] if not a.startswith(FIT_LINE)]

    @staticmethod
    def _noted(main: dict[str, Any]) -> None:
        """The proposal ``main`` loses its notes (they are in the summary or the send-back)."""
        for key in ("notes", "ignored", "adjustments"):
            main.pop(key, None)

    def _rejected(self, reason: str, result: str) -> tuple[str, bool]:
        """Tell the model ``result`` (the turn goes on) and the page ``reason`` (a muted line of
        the chat); logged, so a run that went wrong can be read back."""
        logger.info("assistant: proposal not accepted: %s", reason)
        self._emit({"kind": "rejected", "text": reason[:MAX_SUMMARY]})
        return result, False

    @staticmethod
    def _length_gap(
        summary: str,
        main: dict[str, Any],
        others: Callable[[], Iterable[float]] | None = None,
    ) -> str | None:
        """A sentence for the model when ``summary`` gives the sequence a length ("now about 3
        minutes", read by :func:`intent.claimed_seconds`) more than the tolerance off the
        proposal's exported length; None when it gives none or the right one. ``others`` gives
        the other lengths a summary may name (the change in length, each clip's): a claim that
        fits one of them is taken for it, not flagged. A summary that names the exported length
        anywhere ("now 34 s; reaching 60 s total needs more footage") is not flagged either."""
        claim = intent.claimed_seconds(summary)
        have = main["length"]

        def fits(seconds: float, said: float | None = claim) -> bool:
            return abs(said - seconds) <= max(said * TOLERANCE, 0.5)  # type: ignore[operator]

        if claim is None or fits(have) or (others is not None and any(map(fits, others()))):
            return None
        if any(fits(have, said) for said in intent.named_seconds(summary)):
            return None
        return (
            f"The summary says the sequence is {claim:.0f} s, but this proposal makes {have:.0f} s "
            "as exported. Fix the summary or the ops and propose again."
        )

    def _other_lengths(self, main: dict[str, Any]) -> list[float]:
        """The change in length that ``main`` makes and each of its clips' exported length."""
        p = self.project
        after = main["after"] or []
        was = length(p.segments, p.edges.plan(p.segments) if p.edges is not None else None)
        planner = self._planner_for(main["ops"])
        planned = planner.plan(after) if planner is not None else None
        return [abs(main["length"] - was), *(length([r], planned) for r in after)]

    @staticmethod
    def _true_summary(main: dict[str, Any]) -> str:
        """What a proposal changes, made from the diff."""
        counts = change_counts(main["diff"], main.get("color"), main.get("output"))
        return f"Changes: {counts}; {main['length']:.0f} s in all."

    def _finished(
        self, summary: str, main: dict[str, Any], changed: bool
    ) -> tuple[str, dict[str, Any]]:
        """``(summary, proposal)`` as shown, within :data:`MAX_SUMMARY`: the model's text, then
        the fill's (:meth:`_filled`) and pace's (:meth:`_paced`) notes, the edge note
        (:meth:`_edge_note`) and, when ``changed`` (the model's summary says a change the ops do
        not make), what the proposal shown does (#1478). The lines on the slips code repaired
        (:meth:`_repaired`), then the one on the export settings code left out (#1821), come
        first of code's notes. Only the model's text and the edge note are cut."""
        lines = [*main.pop(REPAIRED, []), _left_out_line(main.pop(LEFT_OUT, []))]
        left = " ".join(line for line in lines if line)
        main.pop(LEAVE, None)
        main.pop(PROPOSED, None)
        code = ""
        if not self._as_is(main):  # the fill's and the pace's notes
            code, main = self._paced(*self._filled("", main))
        code = f"{left} {code.strip()}".strip()
        self._drop_fit_line(main)
        changes = f" ({self._true_summary(main)})" if changed else ""
        # the code's notes are kept in full; the edge note is capped and fits what they leave,
        # the model's own text takes what is left of the summary and is cut first
        edges = self._edge_note(main, MAX_SUMMARY - len(changes) - len(code) - MIN_MODEL_TEXT - 2)
        self._noted(main)
        notes = " ".join(part for part in (code, edges) if part)
        text = summary.strip()[: max(MAX_SUMMARY - len(notes) - len(changes) - 1, 0)].strip()
        return f"{text} {notes}".strip() + changes, main

    def _window(self) -> tuple[float | None, float | None]:
        """``(low, high)``: the lengths a proposal may have for the length asked (None: no
        bound; :func:`window.length_window`, a window's ends with ``max_seconds``). At least a
        length caps only an edit that starts short of it: one that already reaches it has no
        upper bound. About (or exactly) a length changed (:attr:`intent.Intent.length_change`):
        the edit moves at least ``1 - TOLERANCE`` of the change (#1787). ``(None, None)``
        without a length."""
        target, bound = self.intent.target_seconds, self.intent.length_bound
        low, high = length_window(target, bound, self.intent.max_seconds)
        if bound == intent.AT_LEAST and low is not None and self._now_seconds() >= low:
            return low, None
        window = bound == intent.BETWEEN and self.intent.max_seconds is not None
        about = bound not in (intent.AT_MOST, intent.AT_LEAST) and not window
        change = self.intent.length_change
        if change and target and about and low is not None and high is not None:
            # a change ("30 s longer"): the side toward the length before is held to the
            # change, the far side as about (#1787)
            near = target - TOLERANCE * change
            low, high = (max(low, near), high) if change > 0 else (low, min(high, near))
        return low, high

    def _now_seconds(self) -> float:
        """The sequence's planned length as the turn began, planned once a turn."""
        if self._start_seconds is None:
            p = self.project
            planned = p.edges.plan(p.segments) if p.edges is not None else None
            self._start_seconds = length(p.segments, planned)
        return self._start_seconds

    def _short(self, seconds: float) -> bool:
        """Whether ``seconds`` is under the length asked (:meth:`_window`)."""
        low = self._window()[0]
        return low is not None and seconds < low

    def _over(self, seconds: float) -> bool:
        """Whether ``seconds`` is over the length asked (:meth:`_window`)."""
        high = self._window()[1]
        return high is not None and seconds > high

    def _asks_less(self, have: float) -> bool:
        """Whether the length asked means taking time off a sequence of ``have`` seconds."""
        target = self.intent.target_seconds
        if not target or self.intent.length_bound == intent.AT_LEAST:
            return False
        if self.intent.length_bound == intent.AT_MOST:
            return target < have
        if self.intent.length_bound == intent.BETWEEN and self.intent.max_seconds is not None:
            return self.intent.max_seconds < have
        return target < have * (1 - TOLERANCE)

    def _over_line(self, seconds: float) -> str:
        """The page's line for a proposal sent back for being over the length asked."""
        return f"The proposal was {seconds:.0f} s, over the {self._asked()} asked; asked again."

    def _short_line(self, seconds: float) -> str:
        """The page's line for a proposal sent back for being short of the length asked."""
        return f"The proposal was {seconds:.0f} s, short of the {self._asked()} asked; asked again."

    def _kind(self, item: Mapping[str, Any]) -> str:
        """What a moment is, for a fill that has no search to go by: its ``kind``, else its
        strongest cue, else its label."""
        real = item["id"]
        cand = self.table.candidates.get(real) or item
        if isinstance(cand.get("kind"), str) and cand["kind"]:
            return cand["kind"]
        look = self.table.looks.get(real)
        if look is not None and look.cues:
            return next(iter(look.cues))
        return str(cand.get("label") or "")

    def _offer_own(self) -> bool:
        """The turn ends with no proposal of the model's while the sequence is short of the
        length asked for: offer one that code builds from the current sequence (the fill), for
        the user to review. False when the message asks no edit, nothing is short or there is
        nothing to fill it with. An advice question (:func:`intent.asks_advice`) gets none."""
        p = self.project
        if not self.intent.target_seconds or self.intent.advice:
            return False
        planned = p.edges.plan(p.segments) if p.edges is not None else None
        have = length(p.segments, planned)
        if not self._short(have):
            return False
        base = {"ops": [], "after": [dict(s) for s in p.segments], "diff": [], "length": have}
        why = " (the assistant didn't propose an edit)"
        summary, main = self._filled("", base, why)
        if "auto" not in main:
            return False
        summary, main = self._paced(summary, main)
        event = {"kind": "proposal", **self._numbered("p", summary.strip(), main)}
        return self._emit({**event, "suggestions": []})

    def _offer_clear(self) -> bool:
        """The turn ends with no proposal of the model's to a message that asks to start over
        or clear the sequence (:attr:`intent.Intent.clear`, or ``clear_model``: the user's Apply
        confirms a clear only the model read, #1787): offer one that code builds, every
        clip removed, with a suggestion to rebuild from the best moments (:meth:`_rebuilt`).
        False for an advice question, an empty sequence or ops that do not apply (#1368)."""
        p = self.project
        if (
            not (self.intent.clear or self.intent.clear_model)
            or self.intent.advice
            or not p.segments
        ):
            return False
        ids = list(dict.fromkeys(s["id"] for s in p.segments))
        main = self._checked_real([{"op": "remove", "id": i} for i in ids], clears=True)[0]
        if main is None:
            logger.info("assistant: the code's clear does not apply")
            return False
        self._noted(main)
        what = "the clip" if len(ids) == 1 else f"all {len(ids)} clips"
        summary = f"Remove {what} to start over (the assistant didn't propose an edit)."
        rebuilt = self._rebuilt(ids)
        event = {"kind": "proposal", **self._numbered("p", summary, main)}
        return self._emit({**event, "suggestions": [rebuilt] if rebuilt is not None else []})

    def _rebuilt(self, ids: list[str]) -> dict[str, Any] | None:
        """The suggestion of :meth:`_offer_clear`: the rows ``ids`` removed and the best moments
        that fit the length asked, else ``project.target_total``
        (:func:`default_fit.fit_target`, as ``clips`` picks them), added in the order of the
        footage. None without a length, for a message that asks for dialogue (the best
        moments are not what it asks for) or when the ops do not apply."""
        if self.intent.dialogue:
            return None
        target = self.intent.target_seconds or self.project.target_total
        moments = [c for c in self.project.candidates if not pool_record.is_pool(c)]
        if not target or not moments:
            return None
        picks = default_fit.fit_target(moments, target)
        picks.sort(key=lambda c: (str(c["source"]), c["start"]))
        adds = [{"op": "add", "id": c["id"]} for c in picks]
        removes = [{"op": "remove", "id": i} for i in ids]
        checked = self._checked_real([*removes, *adds], clears=True)[0]
        if checked is None:
            return None
        self._noted(checked)
        goal = f"~{int(target) // 60}:{int(target) % 60:02d}"
        return self._numbered("s", f"Rebuild from the best moments ({goal})", checked)

    def _bounded(self, mapped: Any) -> Any:
        """``mapped`` with the turn's bound (:attr:`intent.Intent.length_bound`) on each
        ``fit_to`` op for the length asked (within :data:`FIT_OFF` of it) that has none, so the
        op lands where the proposal check takes it (#1781). Exactly a length is fitted as about
        it; a window ("2 to 3 minutes") to its nearer end: at least the shorter, at most the
        longer, so the fit lands inside it (#1787)."""
        target = self.intent.target_seconds
        if not target or not isinstance(mapped, list):
            return mapped
        bound = self.intent.length_bound
        ends = [(target, intent.ABOUT if bound in (intent.EXACTLY, intent.BETWEEN) else bound)]
        if bound == intent.BETWEEN and (high := self.intent.max_seconds) is not None:
            # at least only when fit_to's landing (tolerance and slack past the end) stays
            # inside the window; a narrow one takes at most
            lands = target + tolerance(target) + FIT_SLACK_S
            ends = [(target, intent.AT_LEAST if lands <= high else intent.AT_MOST)]
            ends.append((high, intent.AT_MOST))
        out = []
        for op in mapped:
            sec = _num(op.get("seconds")) if isinstance(op, dict) else None
            if isinstance(op, dict) and op.get("op") == "fit_to" and "bound" not in op and sec:
                gaps = [abs(sec - end) for end, _fit in ends]
                end, fit = ends[gaps.index(min(gaps))]  # the nearer end
                if abs(sec - end) <= FIT_OFF * end:
                    op = {**op, "bound": fit}
            out.append(op)
        return out

    def _filled(
        self, summary: str, main: dict[str, Any], why: str = ""
    ) -> tuple[str, dict[str, Any]]:
        """``(summary, proposal)`` topped up by code when it is still short of the asked length
        (:func:`topup.top_up`): real ops marked ``auto``, their rows and the summary say so."""
        p = self.project
        target = self.intent.target_seconds
        if not target or not self._short(main["length"]):
            return summary, main
        goal = f"~{int(target) // 60}:{int(target) % 60:02d}"
        low, high = self._window()
        # at least a length: filled until it reaches it, never past the window (#1782); a
        # window ("2 to 3 minutes"): filled to its shorter end, the target (#1787)
        bound = self.intent.length_bound
        to_target = bound == intent.AT_LEAST or (
            bound == intent.BETWEEN and self.intent.max_seconds is not None
        )
        stop = target if to_target else None
        if stop is None and low is not None and low > target * STOP_SHARE:
            stop = low  # a change ("30 s longer") raises the window's low end past the usual stop
        gone = _removed(main)  # a clip the proposal removed never comes back as a fill
        pool = {c["id"]: c for c in [*p.candidates, *self.found] if c["id"] not in gone}
        found = top_up(
            main,
            target=target,
            low=low or 0.0,
            high=high,
            stop=stop,
            evaluate=lambda ops: self._checked_real(ops)[0],
            before=p.segments,
            candidates=pool,
            searched=self._searches or kind_groups(main["after"] or [], pool, self._kind),
            durations=p.durations,
            phrase_end=p.edges.phrase_end if p.edges is not None else None,
        )
        base = summary.strip()[:300]
        if found is None:
            short = target - main["length"]
            return f"{base} (Still {short:.0f} s short of {goal}: nothing to fill it with.)", main
        done = found.checked
        auto = set(found.lengthened) | set(found.added)
        for row in done["diff"]:
            if row["id"] in auto:
                row["auto"] = True
        parts = []
        if found.lengthened:
            parts.append(f"lengthened {len(set(found.lengthened))} clips")
        if found.added:  # where they came from: the searches, else the sequence's own kinds
            where = "from your searches" if self._searches else "more of the kinds in the sequence"
            parts.append(f"added {len(found.added)} {where}")
        head = (f"to reach {goal}" if found.reached else f"towards {goal}") + why
        done["auto"] = {
            "target": target,
            "lengthened": found.lengthened,
            "added": found.added,
            "reached": found.reached,
        }
        note = f" Auto-filled {head}: {', '.join(parts)}; now {done['length']:.0f} s."
        return base + note, done

    def _pace_kind(self, item: Mapping[str, Any]) -> str:
        """The pacing kind (:func:`pacing.moment_kind`) of a moment or sequence row."""
        real = item["id"]
        if real not in self._kinds:
            cand = self.table.candidates.get(real)
            look = self.table.looks.get(real)

            label = str(item.get("label") or "")
            self._kinds[real] = pacing.moment_kind(
                label,
                cand,
                look.cues if look is not None else {},
                lambda: pacing.spoken_over(cand or item, self.project.transcript),
            )
        return self._kinds[real]

    def _paced(self, summary: str, main: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """``(summary, proposal)`` with the kinds spread between the action clips
        (:func:`pacing.pace`) when the message asks to break up or mix kinds: real ops marked
        ``auto``, their rows and the summary say so. Unchanged for any other message."""
        if not self.intent.mix:
            return summary, main
        p = self.project
        gone = _removed(main)  # a clip the proposal removed never comes back in the spread
        pool = {c["id"]: c for c in [*p.candidates, *self.found] if c["id"] not in gone}
        found = pacing.pace(
            main,
            kind_of=self._pace_kind,
            evaluate=lambda ops: self._checked_real(ops)[0],
            candidates=pool,
            searched=self._searches,
            dialogue=self.intent.dialogue,
            upper=self._window()[1],
            removable=(main.get("auto") or {}).get("added", []),
        )
        if found is None:
            return summary, main
        done = found.checked
        if "auto" in main:  # the fill's record stays with the proposal
            done["auto"] = main["auto"]
        marked = {r["id"]: r["auto"] for r in main["diff"] if r.get("auto")}
        for row in done["diff"]:
            if row["id"] in marked:
                row["auto"] = marked[row["id"]]
            elif row["id"] in (*found.added, *found.replaced) or (
                row["id"] in found.moved and "moved" in row["changes"]
            ):
                row["auto"] = "spread"  # a row the model left in place and code moved or swapped
        done["pace"] = {
            "moved": found.moved,
            "added": found.added,
            "replaced": found.replaced,
            "spread": found.spread,
        }
        parts = []
        if found.spread:
            names = [f"{n} {k}" for k, n in found.spread.items()]
            listed = ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1]
            parts.append(f"Spread {listed} clips between the action clips.")
        if found.added:
            n, r = len(found.added), len(found.replaced)
            more = f", replacing {r} action clip{'s' * (r != 1)}" if r else ""
            parts.append(f"Added {n} dialogue moment{'s' * (n != 1)} you asked for{more}.")
        text = summary.strip()
        if "auto" not in main:  # the fill capped it already; else leave room for the note
            text = text[:300]
        if found.added:  # the length changed: say the new one
            now = f"now {done['length']:.0f} s."
            text, n = re.subn(r"now \d+ s\.$", now, text)
            if not n:
                parts.append(now.capitalize())
        note = " ".join(parts)
        return f"{text[: MAX_SUMMARY - len(note) - 1]} {note}".strip(), done

    def _as_is(self, main: dict[str, Any]) -> bool:
        """Whether the proposal ``main`` is the rest of a message whose talk ``best_talk`` found
        nothing for, and adds no clip: the length asked was the talk's, so it is neither sent
        back for it nor filled or spread (``ToolCalls._none_picked``)."""
        adds = any(
            isinstance(op, dict) and op.get("op") in ("add", "add_range") for op in main["ops"]
        )
        return self._unpicked and not adds

    def _send_back(
        self, summary: str, main: dict[str, Any], gap: str | None = None
    ) -> tuple[str, str] | None:
        """``(for the model, for the page)``: why a valid proposal goes back to the model, or
        None to accept it: the notes of the :data:`CHECKS` that send it back, in their order.
        Each check is asked at most once a turn (one that sent a proposal back is not asked
        again), one that counts toward :data:`MAX_LENGTH_BACKS` only under it, and one that
        ``needs`` another only when that one sent this proposal back too. A proposal sent back
        for its length is kept to offer later (:meth:`_closest`), unless another check's note
        rules that out (:attr:`Check.offered`). A proposal that misses a part, a length or an
        amount the reading names in full is not sent back: code builds its own in its place
        (:meth:`_built_from_reading`)."""
        proposal = Proposal(main, gap)
        fired: list[tuple[Check, SendBack]] = []
        for check in CHECKS:
            if check.key in self._sent_back:  # once a turn
                continue
            if check.length and self._length_backs >= MAX_LENGTH_BACKS:
                continue
            if check.needs is not None and all(c.key != check.needs for c, _ in fired):
                continue
            back = check.test(self, proposal)
            if back is None:
                continue
            if check.length:
                self._length_backs += 1
            self._sent_back.add(check.key)
            fired.append((check, back))
        if any(c.keeps for c, _ in fired) and all(c.offered for c, _ in fired):
            self._candidates.append((summary, main, bool(gap)))
        if not fired:
            return None
        return " ".join(b.note for _, b in fired), " ".join(b.page for _, b in fired)

    def _outside_edge(self, main: dict[str, Any]) -> bool:
        """Whether the proposal ``main`` has a ``shorten`` op and removes or shortens a clip
        outside the edge the message names (:attr:`intent.Intent.cut_from` and ``cut_seconds``:
        "trim the first 5 minutes", off the start, 300 s; #1814): a clip that does not reach into
        the first (or last) ``cut_seconds``, within :func:`amounts.tolerance` of them, of the
        sequence as planned now. Clips another op of ``main`` names by id are not counted.

        False when the message names no edge, for a shorten of each clip (``from: each`` or
        ``to``), and when the proposal's one shorten is the one the send-back asks for (that
        edge, no ids, ``cut_seconds`` within the tolerance): it may reach further past exact
        rows, and a tighten or the neighbours code pins change other clips."""
        side, seconds = self.intent.cut_from, self.intent.cut_seconds
        ops = [op for op in main["ops"] if isinstance(op, dict)]
        if side is None or not seconds or not _part_shortens(ops):
            return False

        def asked(op: dict[str, Any]) -> bool:
            given = _num(op.get("seconds"))
            return (
                op.get("from") == side
                and "ids" not in op
                and given is not None
                and abs(given - seconds) <= tolerance(seconds)
            )

        every = [op for op in ops if op.get("op") == "shorten"]  # a second one cuts on
        if len(every) == 1 and asked(every[0]):
            return False
        cuts, total = self._cut_spans(main)
        reach = seconds + tolerance(seconds)
        for start, end in cuts:
            inside = start < reach if side == intent.START else end > total - reach
            if not inside:
                return True
        return False

    def _outside_range(self, main: dict[str, Any]) -> bool:
        """Whether the proposal ``main`` has a ``shorten`` op and removes or shortens a clip
        outside the range the message cuts (:attr:`intent.Intent.cut_range`, edit seconds: "cut
        2:00 to 3:00"; #1831): a clip that does not overlap it, within :func:`amounts.tolerance`
        of its length, in the sequence as planned now, as :meth:`_outside_edge` places them.
        False with no range, with time taken off besides it (``cut_seconds`` not the range's
        length), for a shorten of each clip (``from: each`` or ``to``), and where the
        message also names an edge (:attr:`intent.Intent.cut_from`): :meth:`_outside_edge` has
        it, and the shorten it asks for cuts outside the range."""
        cut_range = self.intent.cut_range
        ops = [op for op in main["ops"] if isinstance(op, dict)]
        if cut_range is None or self.intent.cut_from is not None or not _part_shortens(ops):
            return False
        low, high = cut_range
        slack = tolerance(high - low)
        taken = self.intent.cut_seconds
        if taken is not None and abs(taken - (high - low)) > slack:
            return False  # the message also takes time off besides the range: that shorten is asked
        cuts, _total = self._cut_spans(main)
        return any(not (start < high + slack and end > low - slack) for start, end in cuts)

    def _missed_cut(self, main: dict[str, Any]) -> bool:
        """Whether the ``cut_range`` ops of the proposal ``main`` miss what the message cuts
        (#1851). For a range it names (:attr:`intent.Intent.cut_range`): no cut, nor cuts
        that touch taken together, has both edges within :data:`CUT_OFF_S` or :data:`CUT_OFF` of
        its length. For time off an edge (``cut_from`` and ``cut_seconds``, no range): no cut
        reaches into that half of the edit and takes at most :data:`CUT_OVER` times it. That is
        loose on purpose: "10 s out of the closing minute" and "trim the last 10 s" read the same,
        and a cut that takes less goes through, as a shorten does. One cut that fits is enough: the
        others may be asked too, and the reading holds one.

        Only for a proposal whose other ops leave the clips and their times alone
        (:data:`KEEPS_TIMES`): one that also shortens, removes or adds is not judged here; nor is
        time off besides or inside the range ("cut 10 s out of 2:00-3:00": ``cut_seconds`` not the
        range's length). Each op's times count after the cuts before it, so a range may be given
        either as the user named it or moved by those cuts."""
        ops = [op for op in main["ops"] if isinstance(op, dict)]
        cuts = [op for op in ops if op.get("op") == "cut_range"]
        if not cuts or any(op.get("op") not in ("cut_range", *KEEPS_TIMES) for op in ops):
            return False
        total = self._now_seconds()
        given = [edges for op in cuts if (edges := _range_edges(op)) is not None]
        if len(given) < len(cuts):
            return False
        spans, joined = _cut_times(given, total)
        named, seconds = self.intent.cut_range, self.intent.cut_seconds
        if named is not None:
            low, high = named[0], min(named[1], total)
            slack = max(CUT_OFF_S, CUT_OFF * (high - low))
            if low >= high or (seconds is not None and abs(seconds - named[1] + named[0]) > slack):
                return False
            return not any(
                abs(start - low) <= slack and abs(min(end, total) - high) <= slack
                for start, end in (*given, *spans, *joined)
            )
        side = self.intent.cut_from
        if side is None or not seconds:
            return False
        half, most = total / 2, CUT_OVER * seconds + CUT_OFF_S
        return not any(
            (start < half if side == intent.START else end > half) and end - start <= most
            for start, end in spans
        )

    def _cut_spans(self, main: dict[str, Any]) -> tuple[list[tuple[float, float]], float]:
        """``(spans, total)``: the edit-time spans, in the sequence as planned now, of the clips
        the proposal ``main``'s ``shorten`` ops remove or shorten themselves, but for clips an op
        other than ``shorten`` names by id; and the sequence's planned length (#1832). Each
        shorten is judged as it is applied, in order: the rows after the ops before it, against
        those after it too (:meth:`_own_cuts`), so a tighten or remove elsewhere is not its."""
        p = self.project
        rows = p.segments
        spans = dict(
            zip(
                (r["id"] for r in rows),
                edit_map(rows, p.edges.plan(rows) if p.edges is not None else None),
                strict=True,
            )
        )
        total = max((b for _, b in spans.values()), default=0.0)
        ops = [op for op in main["ops"] if isinstance(op, dict)]
        named = {op.get("id") for op in ops if op.get("op") != "shorten"}
        cuts: list[tuple[float, float]] = []
        for row in self._own_cuts(main):
            span = spans.get(row["id"])
            if span is not None and row["id"] not in named:
                cuts.append(span)
        return cuts, total

    def _own_cuts(self, main: dict[str, Any]) -> list[dict[str, Any]]:
        """The rows the ``shorten`` ops of the proposal ``main`` remove or shorten, each as it is
        applied: the ops before it and the ops up to it, applied to the sequence as the proposal
        is (:func:`apply_ops`), then diffed (:func:`ops.diff` rows); the proposal's whole diff
        when one of those does not apply. A row an earlier op made (a piece a range op split off)
        goes by the clip of the sequence now it came from (:func:`_now_id`); an added one (a moment
        not in it) is left
        out."""
        p = self.project
        now_rows = {r["id"]: r for r in p.segments}
        ops = main["ops"] if isinstance(main["ops"], list) else []
        blocked = self._unsure - self._viewed
        moments = [*p.candidates, *(c for c in self.found if c["id"] not in blocked)]
        ids = {c["id"] for c in moments}
        planner = self._planner_for(ops)

        def after(head: list[Any]) -> list[dict[str, Any]] | None:
            if not head:
                return [dict(row) for row in p.segments]
            out = apply_ops(
                p.segments,
                head,
                moments,
                p.durations,
                name=self.table.name,
                planner=planner,
                words=self._word_edges,
            )
            return out.after if out.error is None else None

        whole = [row for row in main["diff"] if _cuts(row)]
        own: list[dict[str, Any]] = []
        for n, op in enumerate(ops):
            if not (isinstance(op, dict) and op.get("op") == "shorten"):
                continue
            was, now = after(ops[:n]), after(ops[: n + 1])
            if was is None or now is None:
                logger.debug("assistant: part check falls back to the whole diff (op %d)", n + 1)
                return whole
            by_id = {r["id"]: r for r in was}
            for row in diff(was, now):
                rid = _now_id(by_id.get(row["id"]), now_rows, ids) if _cuts(row) else None
                if rid is not None:
                    own.append({**row, "id": rid})
        return own

    def _rank(self, main: dict[str, Any]) -> tuple[bool, bool, float]:
        """Sort key of a proposal against the asked length: one over it (:meth:`_over`) loses
        to any other, one short of it (:meth:`_short`) to any inside it, then the closest
        (at least 120 s from a shorter edit: 130 s is inside, 160 s over, 100 s short; from one
        that already reaches it, 160 s is inside too)."""
        have = main["length"]
        target = self.intent.target_seconds or 0.0
        if self.intent.length_bound == intent.BETWEEN:  # a window: how far outside it
            target = self.intent.fit_seconds(have) or have
        return self._over(have), self._short(have), abs(have - target)

    def _closest(self) -> tuple[str, dict[str, Any], bool] | None:
        """The sent-back proposal closest to the asked length, never one over it: its summary,
        the proposal and whether the summary says a change the ops do not make."""
        best = min(self._candidates, key=lambda c: self._rank(c[1]), default=None)
        return best if best is not None and not self._rank(best[1])[0] else None

    def _offer_end(self) -> bool:
        """At the end of a turn with no proposal, offer the first of: what ``best_talk`` picked
        (``ToolCalls._offer_picked``), the proposal sent back for
        its answer (:meth:`_offer_unanswered`), the export-only one sent back
        (:meth:`_offer_left_out`), the closest one sent back for its length
        (:meth:`_offer_fallback`), the range the message keeps (:meth:`_offer_keep`), the clear
        asked for (:meth:`_offer_clear`; before the fill, which would keep the clips) and the
        fill (:meth:`_offer_own`). False for none."""
        self._keep_wins()
        return (
            self._offer_picked()
            or self._offer_unanswered()
            or self._offer_left_out()
            or self._offer_fallback()
            or self._offer_keep()
            # best_talk found nothing to put there: no clear, no fill of other moments
            or (not self._read_talk and (self._offer_clear() or self._offer_own()))
        )

    def _offer_keep(self) -> bool:
        """The turn ends with no proposal of the model's to a message that keeps a range of the
        edit (:attr:`intent.Intent.keep_range`): offer the keep_range code builds
        (:meth:`_keep_built`; #1788). As the clear and the fill, without the model's text, which
        may contradict it. False for an advice question or when it does not apply."""
        if self.intent.advice:
            return False
        main = self._keep_built([])
        if main is None:
            return False
        note = self._edge_note(main, MAX_SUMMARY)
        self._noted(main)
        summary = f"Kept only the part you named (the assistant didn't propose an edit). {note}"
        event = {"kind": "proposal", **self._numbered("p", summary.strip(), main)}
        return self._emit({**event, "suggestions": []})

    def _offer_unanswered(self) -> bool:
        """Show the proposal that was sent back only for its answer, when the turn would end
        without one: finished by code, with no reply line, and the model's own proposal with the
        settings left out of it as the suggestion :data:`AS_PROPOSED`. False when there is
        none."""
        if self._unanswered is None:
            return False
        summary, main, full = self._unanswered
        self._unanswered = None
        return self._offer_as_end(summary, main, full)

    def _offer_left_out(self) -> bool:
        """Show the proposal of only set_output fields left out that was sent back (the
        ``export_only`` send-back of :meth:`_checked`), when the turn would end without one:
        no change, with the model's own proposal as :data:`AS_PROPOSED`, as
        :meth:`_show_left_out` but with no reply line. False when there is none."""
        if self._left_out_pending is None:
            return False
        main, self._left_out_pending = self._left_out_pending, None
        summary = _left_out_line(main.pop(LEFT_OUT, []))
        second = self._numbered("s", AS_PROPOSED, main.pop(PROPOSED))
        event = {"kind": "proposal", **self._numbered("p", summary, main)}
        return self._emit({**event, "suggestions": [second]})

    def _offer_as_end(
        self, summary: str, main: dict[str, Any], full: dict[str, Any] | None
    ) -> bool:
        """Show ``main``, finished, at the end of a turn, with ``full`` (the model's proposal
        with the settings left out of it, :data:`PROPOSED`) as :data:`AS_PROPOSED` when there
        is one."""
        event = {"kind": "proposal", **self._numbered("p", summary.strip(), main)}
        suggestions = [self._numbered("s", AS_PROPOSED, full)] if full is not None else []
        return self._emit({**event, "suggestions": suggestions})

    def _offer_fallback(self) -> bool:
        """Show the closest proposal that was sent back, when the turn would end without one, as
        :meth:`_offer_as_end` (the model's own proposal as :data:`AS_PROPOSED`). False when there
        is none."""
        found = self._closest()
        if found is None:
            return False
        full = found[1].pop(PROPOSED, None)  # the model's, with the settings left out of it
        summary, main = self._finished(*found)
        self._candidates = []
        return self._offer_as_end(summary, main, full)

    def _numbered(self, kind: str, summary: str, checked: dict[str, Any]) -> dict[str, Any]:
        self._proposals += 1
        edges = self.project.edges
        return {
            "id": f"{self.id}-{kind}{self._proposals}",
            "summary": summary[:MAX_SUMMARY],
            **checked,
            "base_key": self.project.base_key,
            # the settings it was planned with: Apply plans it again under others (#1385)
            "timing": (edges.timing if edges is not None else Timing()).to_json(),
        }


class SendBack(NamedTuple):
    """Why a check sends a proposal back to the model: its note for the model and its line for
    the page."""

    note: str
    page: str


class Proposal(NamedTuple):
    """What a send-back check judges: the proposal ``main`` (:meth:`Proposing._checked`) and
    what its summary says that its ops do not do (:func:`summary_gap` and the length's), or
    None."""

    main: dict[str, Any]
    gap: str | None


@dataclass(frozen=True)
class Check:
    """A send-back check of :meth:`Proposing._send_back`. ``test(turn, proposal)`` is the
    send-back when the check's own conditions hold and its ``key`` (:data:`SEND_BACKS`) is on,
    else None; it asks :meth:`Proposing._fires` last, so the eval hook is told only of a check
    that fires. The loop asks a check once a turn at most; what it needs of the others is
    data here, not code in them. ``length``: it counts toward :data:`MAX_LENGTH_BACKS` and is
    asked only under it. ``needs``: asked only when the check of that key sent this proposal
    back too. ``keeps``: a proposal it sends back is kept to offer later
    (:meth:`Proposing._closest`); ``offered`` False: never one sent back with this check's note
    too."""

    key: str
    test: Callable[[Proposing, Proposal], SendBack | None]
    length: bool = False
    needs: str | None = None
    keeps: bool = False
    offered: bool = True


def _target(turn: Proposing, main: dict[str, Any]) -> float | None:
    """The length asked that the proposal ``main`` is judged by: none for the rest of a message
    whose talk ``best_talk`` found nothing for (:meth:`Proposing._as_is`)."""
    return None if turn._as_is(main) else turn.intent.target_seconds


def _length_check(turn: Proposing, proposal: Proposal) -> SendBack | None:
    """A proposal outside the length asked (:meth:`Proposing._window`) without a ``fit_to``
    op: told to use one (#1370). The page's line is a plain one."""
    main = proposal.main
    have = main["length"]
    if not (_target(turn, main) and not _fits(main["ops"])):
        return None
    if not (turn._short(have) or turn._over(have)) or not turn._fires("fit_to", main):
        return None
    page = turn._over_line(have) if turn._over(have) else turn._short_line(have)
    return SendBack(turn._fit_note(have), page)


def _longer_check(turn: Proposing, proposal: Proposal) -> SendBack | None:
    """A shorter edit asked with no length, and a proposal that makes it longer (removing clips
    lets their neighbours run on, or it adds clips); an add this message asks for may lengthen
    it (:attr:`intent.Intent.adds`, #1852, #1855; read by the model, so the note leaves room for
    one it missed)."""
    main = proposal.main
    have = main["length"]
    adds = any(isinstance(op, dict) and op.get("op") in ("add", "add_range") for op in main["ops"])
    if not turn.intent.shorter or _target(turn, main) or (adds and turn.intent.adds):
        return None
    if not (have > (was := turn._now_seconds()) + LONGER_SLACK_S and turn._fires("longer", main)):
        return None
    why = (
        "Leave out the adds the user did not ask for, and shorten "
        '(e.g. {"op": "shorten", "seconds": 10}), keep '
        if adds
        else "Removing clips lets their neighbours run on: also shorten "
        '(e.g. {"op": "shorten", "seconds": 10}) or pick other clips, keep '
    )
    note = (
        f"This proposal makes the edit {have:.0f} s, longer than the {was:.0f} s it is "
        f"now; the user asked for shorter. {why}your other ops, and propose again."
    )
    return SendBack(note, LONGER_PAGE)


def _summary_check(turn: Proposing, proposal: Proposal) -> SendBack | None:
    """A summary that says a change the ops do not make, with the length's note only: a summary
    alone sends nothing back, it gets the ops' changes next to it instead."""
    gap = proposal.gap
    if gap and turn._fires("summary", proposal.main):
        return SendBack(gap, gap)
    return None


def _export_check(turn: Proposing, proposal: Proposal) -> SendBack | None:
    """A set_output op on a turn that did not ask to change the export, with no reading of the
    settings (:attr:`Proposing._read_settings`; :meth:`Proposing._asked_output` leaves them
    alone then; #1385)."""
    main = proposal.main
    if (
        main.get("output")
        and not turn.intent.output
        and turn._read_settings is None
        and turn._fires("export", main)
    ):
        return SendBack(OUTPUT_NOT_ASKED, OUTPUT_NOT_ASKED)
    return None


# The send-back checks of Proposing._send_back, in the order of their notes. Asked again, a
# proposal goes through: each sends back once a turn.
CHECKS = (
    Check("fit_to", _length_check, length=True, keeps=True),
    Check("longer", _longer_check),
    Check("summary", _summary_check, needs="fit_to"),
    Check("export", _export_check, offered=False),  # never offered: the change nobody asked for
)


def _sets_output(op: Any) -> bool:
    """Whether ``op`` is a set_output op."""
    return isinstance(op, dict) and op.get("op") == "set_output"


def _left_out_note(fields: list[str]) -> str:
    """The model's note on the set_output ``fields`` code left out (#1821)."""
    it = "them" if len(set(fields)) > 1 else "it"
    return f"set_output's {', '.join(fields)} left out: the user did not ask to change {it}"


def _listed(fields: list[str]) -> str:
    """The set_output ``fields`` by their user's names (:data:`LEFT_OUT_NAMES`): "loudness
    normalization and Smart tails"."""
    names = [LEFT_OUT_NAMES[k] for k in dict.fromkeys(fields)]
    return ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1]


def _left_out_line(fields: list[str]) -> str:
    """The user's line on the export settings ``fields`` code left out of a proposal (#1821):
    "Left out loudness normalization and Smart tails: you didn't ask to change them."; empty
    for none."""
    if not fields:
        return ""
    it = "them" if len(set(fields)) > 1 else "it"
    return f"Left out {_listed(fields)}: you didn't ask to change {it}."


def _orders_as_adds(ops: Any, has_rows: bool) -> Any:
    """On an empty sequence (not ``has_rows``), the first ``order`` with a non-empty ``ids``
    list that no earlier ``add`` or ``add_range`` comes before becomes one ``add`` per id, in
    that order, keeping the first of any duplicate (#1372). Any other ops are left as they are."""
    if has_rows or not isinstance(ops, list):
        return ops
    out: list[Any] = []
    added = False
    for op in ops:
        name = op.get("op") if isinstance(op, dict) else None
        ids = op.get("ids") if isinstance(op, dict) else None
        if name == "order" and not added and isinstance(ids, list) and ids:
            out.extend({"op": "add", "id": x} for x in dict.fromkeys(ids))
            added = True
            continue
        added = added or name in ("add", "add_range")
        out.append(op)
    return out


def _real_ops(ops: Any, table: context.MomentTable) -> tuple[Any, str]:
    """``ops`` with their short ids replaced by the real ones; ``(None, why)`` for an unknown
    id. Anything else (not a list) is left for :func:`apply_ops` to judge."""
    if isinstance(ops, str):  # some models send the list as a JSON string
        text = ops
        try:
            ops = json.loads(ops)
        except json.JSONDecodeError as err:
            if err.msg != "Extra data":
                return (
                    None,
                    f"ops is a string that is not valid JSON: {err.msg} at position {err.pos}",
                )
            # a valid list followed by punctuation or a fence is the list
            ops, end = json.JSONDecoder().raw_decode(text.lstrip())
            if text.lstrip()[end:].strip(" \t\r\n.,;`"):
                return None, f"ops has text after the JSON list, at position {end}"
        except ValueError:
            return ops, ""
    if not isinstance(ops, list):
        return ops, ""
    out: list[Any] = []
    for n, op in enumerate(ops, 1):
        if not isinstance(op, dict):
            out.append(op)
            continue
        op = dict(op)
        op.pop("auto", None)  # only code marks its own ops (topup, pacing): never the input's
        if op.get("op") == "add_range":  # a file name, not a moment: no id to map
            op.pop("id", None)
            source, problem = _source_of(op.pop("file", op.get("source")), table, n)
            if source is None:
                return None, problem
            op["source"] = source
        if "id" in op:
            real = table.real(op["id"])
            if real is None:
                return None, f"op {n}: unknown moment id {op['id']!r}"
            op["id"] = real
        if isinstance(op.get("ids"), list):
            reals = [table.real(x) for x in op["ids"]]
            unknown = [str(x) for x, r in zip(op["ids"], reals, strict=True) if r is None]
            if unknown:
                return None, f"op {n}: unknown moment ids {', '.join(unknown)}"
            op["ids"] = reals
        out.append(op)
    return out, ""


def _source_of(name: Any, table: context.MomentTable, n: int) -> tuple[str | None, str]:
    """``(source path, "")`` of the file ``name`` an ``add_range`` op gives (a name as
    :meth:`context.MomentTable.file` shows it, a bare file name when it is unique, or the path
    itself), else ``(None, why)``."""
    paths = list(table.durations)
    if isinstance(name, str) and name in paths:
        return name, ""
    shown = {p: table.file(p) for p in paths}
    slashed = name.replace("\\", "/") if isinstance(name, str) else None
    given = slashed.strip("/") if slashed is not None else None
    # as shown first: a source at a root without a drive is shown as "/clip.mp4"
    hits = [p for p in paths if slashed is not None and slashed == shown[p]]
    hits = hits or [p for p in paths if given is not None and given == shown[p]]
    hits = hits or [p for p in paths if given is not None and given == context.file_name(p)]
    if len(hits) == 1:
        return hits[0], ""
    listed = ", ".join(shown.values())
    if hits:
        return None, f"op {n}: several sources are named {name!r}: use one of {listed}"
    return None, f"op {n}: add_range needs file, one of the project's files ({listed})"


def _removed(main: dict[str, Any]) -> set[str]:
    """The ids the proposal ``main`` removed (by hand or by ``fit_to``), not code's own."""
    return {
        row["id"] for row in main["diff"] if "removed" in row["changes"] and not row.get("auto")
    }


def _range_edges(op: dict[str, Any]) -> tuple[float, float] | None:
    """``(edit_from, edit_to)`` of a range ``op``, read with the aliases
    ``Proposing._range_at_words`` takes (``from``/``start``, ``to``/``end``); None when one is
    missing."""
    found: list[float] = []
    for key, aliases in (("edit_from", ("from", "start")), ("edit_to", ("to", "end"))):
        x = next((_num(op.get(k)) for k in (key, *aliases) if op.get(k) is not None), None)
        if x is None:
            return None
        found.append(x)
    return found[0], found[1]


def _cut_times(
    cuts: list[tuple[float, float]], total: float
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """``(each, joined)``: the ``cuts`` of an edit of ``total`` seconds, each given in the times
    left by the cuts before it, in the times of the edit before them all; and the stretches they
    take out together, in order."""
    each: list[tuple[float, float]] = []
    joined: list[tuple[float, float]] = []
    for first, last in cuts:
        start, end = first, last
        for a, b in joined:  # in order and apart, so each one before the edge moves it on
            start += b - a if a <= start else 0.0
            end += b - a if a < end else 0.0
        end = min(end, total)
        each.append((start, end))
        merged: list[tuple[float, float]] = []
        for a, b in sorted([*joined, (start, end)]):
            if merged and a <= merged[-1][1] + 1e-6:  # they touch, but for float rounding
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        joined = merged
    return each, joined


def _now_id(
    row: dict[str, Any] | None, now: Mapping[str, dict[str, Any]], moments: Collection[str]
) -> str | None:
    """The id in the sequence ``now`` (by id) of ``row``, a row after some of a proposal's ops:
    its own, the clip it was cut from (``piece_of``), else, for a row that is not one of the
    ``moments`` (a part a range op split off), a clip of its source it overlaps; None for a row
    not from the sequence now (an added clip)."""
    if row is None:
        return None
    if row["id"] in now:
        return row["id"]
    parent = row.get("piece_of")
    if isinstance(parent, str) and parent in now:
        return parent
    if row["id"] in moments:  # an add, though it may overlap a clip of the sequence
        return None
    return next(
        (
            r["id"]
            for r in now.values()
            if r["source"] == row["source"] and r["start"] < row["end"] and row["start"] < r["end"]
        ),
        None,
    )


def _cuts(row: dict[str, Any]) -> bool:
    """Whether a :func:`ops.diff` row removes or shortens its clip."""
    return bool({"removed", "shortened"} & set(row["changes"]))


def _part_shortens(ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The ``shorten`` ops of ``ops`` that may cut a part of the edit: not a shorten of each clip
    (``from: each`` or ``to``)."""
    return [
        op
        for op in ops
        if op.get("op") == "shorten" and op.get("from") != "each" and "to" not in op
    ]


def _cuts_part(op: dict[str, Any]) -> bool:
    """Whether ``op`` is one a part of the edit the reading names takes the place of
    (``Proposing._built_from_reading``): a fit_to, a cut_range or a shorten (the reading's time
    off is the part's; a second shorten would cut on past it)."""
    return op.get("op") in ("fit_to", "cut_range", "shorten")


def _fits(ops: Any) -> list[dict[str, Any]]:
    """The ``fit_to`` ops of ``ops``."""
    return (
        [op for op in ops if isinstance(op, dict) and op.get("op") == "fit_to"]
        if isinstance(ops, list)
        else []
    )


def _num(v: Any) -> float | None:
    """``v`` as a finite number of seconds, else None."""
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    return float(v) if ok else None


def _answer_line(answer: Any, placeholder_ok: bool = False) -> str:
    """propose_edit's ``answer`` as its reply line, whole (never cut, #1713): stripped; empty
    when it is not text or only a placeholder a model fills a field with ("None", "N/A", "-")."""
    text = answer.strip() if isinstance(answer, str) else ""
    return "" if _PLACEHOLDER.fullmatch(text) and not placeholder_ok else text
