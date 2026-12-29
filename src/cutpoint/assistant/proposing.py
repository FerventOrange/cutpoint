"""Proposals of a chat turn: the ops checked with :func:`cutpoint.assistant.ops.apply_ops`,
sent back for their length or summary, built by code from the reading where the model's miss it
(:meth:`Proposing._built_from_reading`, in :mod:`cutpoint.assistant.offers` with the other
proposals and suggestions code builds itself), topped up (:mod:`cutpoint.assistant.topup`) and
paced (:mod:`cutpoint.assistant.pacing`) by code, by :class:`Proposing`, the proposal part of
:class:`cutpoint.assistant.session.Turn`.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

from cutpoint.ad_mark import TRIMMED
from cutpoint.assistant import context, intent, pacing
from cutpoint.assistant.amounts import FIT_SLACK_S, WORD_EDGE_S, edit_map, tolerance
from cutpoint.assistant.edges import Timing, length
from cutpoint.assistant.offers import (
    AS_PROPOSED,
    FIT_OFF,
    LEAVE,
    LEFT_OUT,
    LEFT_OUT_NAMES,
    MAX_SUMMARY,
    PROPOSED,
    REPAIRED,
    Offers,
    _fits,
    _left_out_line,
    _listed,
    _num,
    _range_edges,
    snap_said,
)

# offers' names the tests read from here (proposing.KEPT_LINE)
from cutpoint.assistant.offers import CUT_BY as CUT_BY
from cutpoint.assistant.offers import CUT_LINE as CUT_LINE
from cutpoint.assistant.offers import KEPT_LINE as KEPT_LINE
from cutpoint.assistant.offers import SHORTEN_LINE as SHORTEN_LINE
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
from cutpoint.events.ad_time import AD_DROP_SHARE

logger = logging.getLogger(__name__)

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
FIT_LINE = "Fit the edit to "  # how a fit_to op's line starts (ops._fit_to), dropped after a fill
CUT_OFF_S = 2.0  # each edge of a cut_range may be this far off the range asked ...
CUT_OFF = 0.1  # ... or this share of its length: the model may pick a sentence's end
CUT_OVER = 1.5  # a cut_range taking over this many times (and CUT_OFF_S) the time asked misses it
# What code builds from the reading in the place of a proposal that misses it
# (Proposing._built_from_reading): its key for the eval hook below (the proposal's line is in
# offers.py)
BUILT = (
    "built_keep",
    "built_cut",
    "built_shorten",
    "built_fit",
    "built_minutes",
    "built_clip_to",
    "built_tighten",
    "built_remove_at",
)
# set_output's fields a local model adds unasked (#1821), the only ones code leaves out of a
# message that names other export settings; never vertical or captions, which a message names in
# more ways than its words read. On a message that asks no export setting, every field its reading
# does not name goes (Proposing._asked_output).
DROPPABLE = frozenset({"loudnorm", "smart_tail", "speech_aware", "transition"})

# a shorter edit asked with no length whose proposal plans this much longer than the edit is now
# is sent back once (#1815): past the 0.1 s the lengths are rounded to and the planner's small
# shifts, well under what a viewer notices
LONGER_SLACK_S = 0.5
LONGER_PAGE = "The proposal made the edit longer; asked again."

# Slips in an op that apply_ops refuses, repaired by code in place of a send-back (_repaired): an
# add or add_range whose at is a fraction goes in at that time of the edit, as the sequence block
# gives each row's at in edit seconds (_at_time); one below 0 is added last; a remove of a
# clip not in the sequence is left out; an add of a clip already there, with no times, is a move
# to its at (left out without one, or at the place it has). A cut_range or keep_range whose edges
# are the source seconds of find_words hits of this turn that the edit plays at other times is
# moved to the times the edit plays them (_cut_source). A shorten "from each" of more than the
# whole edit is sent back: no field of the reading tells time off each clip from time off the
# whole edit. The key of each, for the eval hook below
REPAIRS = ("repair_add_at", "repair_remove", "repair_add_present", "repair_cut_source")
# The error of one op from apply_ops: "op 2 (add m4): already in the sequence; use move or trim"
_OP_ERROR = re.compile(r"op (\d+) \((add_range|add|remove)\b[^)]*\): (.+)", re.S)
# A snap op's error when it has nothing to move (ops.sentences._snap: "...; tell the user")
_SNAP_IDLE = re.compile(r"op \d+ \(snap\b[^)]*\): .+; tell the user", re.S)
# The snap fields a model's snap loses (_model_snaps): it read "the end of a sentence" as edges
# "end" and added a reach unasked; the chat's snap keeps only its clips (sequence apply keeps all)
_SNAP_DEFAULTS = ("to", "edges", "direction", "max_move")
# The start of _checked's "why" when the add of an unseen ad left out was all the proposal held
# (_unseen_ads): never sent to the model, the rest is the page's reply that ends the turn
UNSEEN_ONLY = "\x00unseen only\x00"
# A clock time in the user's message ("35:05", "1:02:03"): always a position (_says_time)
_CLOCK = re.compile(r"(?<![\w:.])\d{1,2}(?::\d\d){1,2}(?![\w:])")
# An op's words to the model at the end of its error (snap's, tighten's): not for the page
_TO_MODEL = re.compile(r"; tell the user\b.*\Z", re.S)

# Eval hook (scripts/chat_eval.py sets these while it plays cases; the app never does): the keys of
# the send-back checks, which of them are off, and who is told when one fires with the ops sent
# back. A repair's key (REPAIRS) is told when code repaired the model's ops (it is told the model's
# ops); switched off, the slip is sent back to the model as before the repairs. A key of BUILT is
# told when code's proposal from the reading takes the place of the model's (told the model's
# ops); switched off, the model's proposal goes on as if it missed nothing.
SEND_BACKS = (
    *("fit_to", "longer", "summary", "export", "export_only", "answer", "unseen_ad"),
    *REPAIRS,
    *BUILT,
)
SEND_BACK_OFF: frozenset[str] = frozenset()
SEND_BACK_SEEN: Callable[[str, list[Any]], None] | None = None


# the refusal of a model's own ops that remove every clip when only the model read a clear
CLEAR_OFFERED = (
    "these ops remove every clip; the app offers that clear for the user to confirm, "
    "so propose no other change"
)


class Proposing(Offers):
    """The proposals of :class:`cutpoint.assistant.session.Turn` (it works on the turn's
    state): ``propose_edit`` and the proposals code offers."""

    _start_seconds: float | None = None  # the sequence's length as the turn began (_now_seconds)
    # a question's proposal that came without an answer after the answer was asked for: the
    # turn's answer round follows its showing (Turn._answer_round)
    _answer_due: bool = False
    # the export settings the reader's reading names, with those the regexes add; None with no
    # reading of them (no reader, no reading or a reply without settings): Turn._read_intent
    _read_settings: tuple[str, ...] | None = None
    # while _moved judges the moved version of a proposal already decided on: the eval hook is
    # not told of the checks it asks again (_fires, _repaired)
    _quiet = False
    # the moments left out of the up-front list as mostly an ad (MomentTable.hidden) that the
    # earlier turns of this conversation gave the model or named (their records' "shown_ads")
    _earlier_ads: frozenset[str] = frozenset()
    events: list[dict[str, Any]]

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
        # the model's ops (a proposal's or a suggestion's)
        return self._checked_mapped(_model_snaps(mapped), asked)

    def _checked_mapped(self, mapped: Any, asked: bool) -> tuple[dict[str, Any] | None, str]:
        """:meth:`_checked` of ``mapped``, the model's ops with real ids."""
        unseen = ""  # the page's line on an add of an unseen ad left out (_unseen_ads)
        mapped = self._ad_trims(self._ad_exact(mapped))
        if asked:
            mapped, unseen = self._unseen_ads(mapped)
            if mapped is None:
                return None, unseen
            if unseen and not mapped:  # only the ad left out: the turn ends with its line
                return None, UNSEEN_ONLY + unseen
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
        if unseen and checked is not None:
            checked[REPAIRED] = [unseen, *checked.get(REPAIRED, [])]
        return checked, problem

    def _unseen_ads(self, mapped: Any) -> tuple[Any, str]:
        """``(ops, line)``: the model's ``mapped`` ops (real ids) as they go on, or ``(None,
        why)`` to send them back. An add of a moment left out of the up-front list as mostly an
        ad (:meth:`context.MomentTable.hidden`, #1862) that the model was not given
        (:meth:`_shown_ads`), or an add_range mostly inside one (:func:`_range_in`), is sent
        back once a turn; asked again, the add is left out and ``line`` tells the page (with how
        to add it on purpose when nothing else is left). An order on an empty sequence counts as
        its adds (:func:`_orders_as_adds`, as :meth:`_repaired` reads it). An add_range mostly
        inside the cut-off ad of a trimmed moment (:meth:`_cut_ads`) is sent back and left out
        the same way, named by that moment. Without such a moment, or with the check off,
        ``mapped`` goes on as it is."""
        hidden = self.table.hidden() if isinstance(mapped, list) else set()
        cut = self._cut_ads() if isinstance(mapped, list) else {}
        if not (hidden or cut) or "unseen_ad" in SEND_BACK_OFF:
            return mapped, ""
        ops = _orders_as_adds(mapped, bool(self.project.segments))
        unseen = hidden - self._shown_ads(hidden)
        cands = self.table.candidates
        # each op's unseen ad: an add's id, or the moment an add_range lies mostly inside (a
        # hidden one's span or a trimmed one's cut-off ad); None for any other op
        hits = [_added_id(op) or _range_in(op, cands, unseen) for op in ops]
        hits = [
            r if r in unseen else _range_in(op, cands, cut, cut)
            for op, r in zip(ops, hits, strict=True)
        ]
        bad = list(dict.fromkeys(r for r in hits if r))
        if not bad:
            return mapped, ""
        self._fires("unseen_ad", {"ops": mapped})
        # a hidden moment the model was not shown, and a trimmed one it was, whose cut-off ad
        # a range lies in: each has its own words
        hid = [r for r in bad if r in unseen]
        ads = ", ".join(self.table.name(r) for r in bad if r not in unseen)
        names = ", ".join(self.table.name(r) for r in hid)
        one = len(hid) == 1
        if "unseen_ad" not in self._sent_back:
            self._sent_back.add("unseen_ad")
            why = [
                f"{names} {'is' if one else 'are'} not one of the moments you were shown; "
                f"choose from the listed moments, or search for {'it' if one else 'them'} first"
            ] if hid else []  # fmt: skip
            if ads:
                why.append(f"the add_range lies in the ad cut out of {ads}; choose one outside it")
            return None, "; ".join(why)
        logger.info("assistant: an add of an ad moment the model was not shown is left out")
        rest = [op for op, r in zip(ops, hits, strict=True) if r not in bad]
        lines = []
        if hid:
            what = "a moment that is mostly an ad" if one else "moments that are mostly ads"
            lines.append(f"The assistant added {names}, {what}, unasked; Cutpoint left that out.")
            if not rest:  # the turn ends with this line alone: how to add it on purpose too
                it = "it" if one else "them"
                lines.append(f"To add {it} anyway, name {names} in your message.")
        if ads:
            lines.append(
                f"The assistant added a range inside the ad cut out of {ads}; Cutpoint left it "
                f"out. To add it anyway, name {ads} or give a time in your message."
            )
        return rest, " ".join(lines)

    def _shown_ads(self, hidden: Collection[str]) -> set[str]:
        """Of the ``hidden`` moments, those the model was given in this conversation: found by
        a search (find_moments, look_for) or get_moment of this turn or an earlier one
        (:attr:`_earlier_ads`), or named by the user's message (:meth:`_named`)."""
        got = set(self._earlier_ads).union(*self._searches)
        got.update(
            e["id"]
            for e in self.events
            if e.get("kind") == "tool" and e.get("name") == "get_moment" and "id" in e
        )
        return {r for r in hidden if r in got or self._named(r)}

    def _named(self, real: str) -> bool:
        """Whether the user's message names the moment ``real``: its id (the chat's short one
        or its own) or its title, each as a whole phrase in any case (a search finds it too:
        :meth:`context.MomentTable.left_out`)."""
        return self.table.named(real, self.text)

    def _cut_ads(self) -> dict[str, list[tuple[float, float]]]:
        """By real id, the cut-off ad of each trimmed moment the user's message does not name
        (:meth:`context.MomentTable.cut_off`); none when it gives a time (:func:`_says_time`):
        a range there is the user's own."""
        cut = self.table.cut_off(self.text)
        return {} if not cut or _says_time(self.text, self.intent) else cut

    def _ad_exact(self, mapped: Any) -> Any:
        """The model's ``mapped`` ops (real ids) with ``"exact"`` dropped from each add, trim or
        add_range that would hold an edge inside the ad of a trimmed moment (#1862), unless the
        user's message gives a time (:func:`_says_time`): a model sets ``exact`` unasked. The
        row is then a plain one, which the export holds out of the ad (``ad_mark.ad_bounds``,
        with its ``ad_cut_in_sequence`` warning). Without a trimmed moment, as they are."""
        cands = self.table.candidates
        trimmed = [c for c in cands.values() if c.get("ad_status") == TRIMMED]
        if not trimmed or not isinstance(mapped, list) or _says_time(self.text, self.intent):
            return mapped
        return [_plain_in_ad(op, cands, trimmed) for op in mapped]

    def _ad_trims(self, mapped: Any) -> Any:
        """The model's ``mapped`` ops (real ids) with each trim of a trimmed moment's row that
        moves an edge outward into or past its cut-off ad (#1862) holding that edge at the
        bound (:func:`_held_trim`), unless the user's message gives a time
        (:func:`_says_time`): a trim's moved edge is sticky, which ``ad_mark.ad_bounds`` leaves
        as the user's own, so a lead-in the model chose would start in the ad. A held edge is
        planned as the rest of the trim (sticky at the bound). Without a trimmed moment, as
        they are."""
        cands = self.table.candidates
        if not isinstance(mapped, list) or not any(_is_trim(op) for op in mapped):
            return mapped
        trimmed = [c for c in cands.values() if c.get("ad_status") == TRIMMED]
        if not trimmed or _says_time(self.text, self.intent):
            return mapped
        out, has_rows = list(mapped), bool(self.project.segments)
        for i, op in enumerate(out):
            # a trim of no id the hold can read is left to the ops check, which refuses it
            sid = op.get("id") if _is_trim(op) else None
            c = _trimmed_of(op, cands)
            if not isinstance(sid, str) or (c is None and sid in cands):
                continue  # another op, or the row of a moment with no ad cut out
            rows = self._rows_after(_orders_as_adds(out[:i], has_rows), out)
            row = next((r for r in rows or [] if r.get("id") == sid), None)
            if row is not None and c is None:  # a piece a cut_range left of a moment's row
                c = _piece_of(row, trimmed)
            if row is None or c is None:
                continue
            held = self._snap_held(out[:i], _held_trim(op, row, c), row, c, out)
            if held is op:
                continue
            logger.info("assistant: a trim into a trimmed moment's ad is held at its bound")
            out[i] = held
        return out

    def _snap_held(
        self,
        head: list[Any],
        op: dict[str, Any],
        row: Mapping[str, Any],
        c: Mapping[str, Any],
        ops: list[Any],
    ) -> dict[str, Any]:
        """The trim ``op`` (as :func:`_held_trim` left it) of ``row``, the row of the trimmed
        moment ``c`` after the ops ``head`` (of ``ops``), with an end it moves later that the
        phrase snap carries past ``c``'s ``max_end`` (into the ad) given instead at the last
        phrase end after the row's end and at or before ``max_end``, else at ``max_end`` itself
        where the snap leaves it, else at the row's end (the trim changes nothing there, which
        the model hears as for any such trim). ``op`` as it is otherwise."""
        bound, p = c.get("max_end"), self.project
        if not isinstance(bound, int | float) or p.edges is None:
            return op
        if row.get("exact") or op.get("exact"):  # an exact end is not snapped
            return op
        has_rows = bool(p.segments)

        def end_of(trim: dict[str, Any]) -> float | None:
            after = self._rows_after(_orders_as_adds([*head, trim], has_rows), ops)
            now = next((r for r in after or [] if r.get("id") == row["id"]), None)
            return None if now is None else float(now["end"])

        was = float(row["end"])
        got = end_of(op)
        if got is None or got <= max(was, bound) + 1e-6:
            return op
        src, snap = str(row["source"]), p.edges.phrase_end
        try:  # each phrase's end, from the middle of each of its words
            ends = {
                snap(src, (float(w["start"]) + float(w["end"])) / 2) for w in p.edges.words(src)
            }
        except (OSError, KeyError, TypeError, ValueError):  # no words: max_end alone is tried
            ends = set()
        plain = {k: v for k, v in op.items() if k != "end_delta"}
        for e in [*sorted((e for e in ends if was < e <= bound), reverse=True), float(bound)]:
            trim = {**plain, "end": e}
            if (now := end_of(trim)) is not None and was < now <= bound + 1e-6:
                return trim
        return {**plain, "end": was}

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
            # the hold read the rows before the repair, where an op it fixed was refused (B2 of
            # #2277): read again on the repaired ops; a held trim is held as it is
            ops = self._ad_trims(ops)
            keys.append(key)
            lines.append(line)
            move = made or move
            checked, now = self._checked_real(ops)
            if checked is not None:
                break
        if checked is None:
            return None, problem
        for key in keys:
            if SEND_BACK_SEEN is not None and not self._quiet:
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
                return None, CLEAR_OFFERED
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

    def _built_fires(self, key: str, main: dict[str, Any]) -> bool:
        """:meth:`_fires` for the :data:`BUILT` ``key``: each key named once, as the eval reads
        the keys a check fires from this module's source."""
        fires = {
            "built_keep": lambda: self._fires("built_keep", main),
            "built_cut": lambda: self._fires("built_cut", main),
            "built_shorten": lambda: self._fires("built_shorten", main),
            "built_fit": lambda: self._fires("built_fit", main),
            "built_minutes": lambda: self._fires("built_minutes", main),
            "built_clip_to": lambda: self._fires("built_clip_to", main),
            "built_tighten": lambda: self._fires("built_tighten", main),
            "built_remove_at": lambda: self._fires("built_remove_at", main),
        }
        return fires[key]()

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

    def _cut_source(self, ops: Any) -> tuple[str, list[Any], list[str]] | None:
        """``(key, ops, lines)``: the model's ``ops`` with each cut_range and keep_range whose
        edges are the source seconds of find_words hits that the edit plays at other times moved
        to those times (:meth:`_cut_source_range`), and the user's line on each; None when none
        is or the repair is switched off. Only the ops of the model's main proposal come here
        (:meth:`_moved`; a suggestion has no line to say so): the ops code builds, and
        ``cutpoint sequence apply``, are in edit seconds and never read a hit's source time."""
        if (
            len(self._word_edges) <= self._earlier_words
            or not isinstance(ops, list)
            or "repair_cut_source" in SEND_BACK_OFF
        ):
            return None
        p = self.project
        blocked = self._unsure - self._viewed
        moments = [*p.candidates, *(c for c in self.found if c["id"] not in blocked)]
        snap = p.edges.phrase_end if p.edges is not None else None
        planner = self._planner_for(ops)
        out: list[Any] = []
        lines: list[str] = []
        for op in ops:
            if (
                isinstance(op, dict)
                and op.get("op") in ("cut_range", "keep_range")
                and op.get("exact") is not False
            ):
                rows = rows_after(p.segments, out, moments, p.durations, snap, planner)
                if (got := self._cut_source_range(op, rows, planner)) is not None:
                    op, line = got
                    lines.append(line)
            out.append(op)
        return ("repair_cut_source", out, lines) if lines else None

    def _cut_source_range(
        self, op: dict[str, Any], rows: list[dict[str, Any]] | None, planner: Any
    ) -> tuple[dict[str, Any], str] | None:
        """``(op, line)``: the range ``op`` on ``rows`` with each edge that is the source start
        (``edit_from``) or end (``edit_to``) of a find_words hit moved to where the edit plays
        that edge (the hit's start and end in edit seconds), and ``"exact": true``; None when it
        is not such a range. A small model passes the hit's ``start`` and ``end`` where the
        edit's seconds are asked, which in a reordered edit cuts other words. An edge is moved
        only to a hit of this turn (``_word_edges`` past ``_earlier_words``); the hits of every
        message of the chat (``_word_edges``), at each place the edit plays them
        (:func:`_plays`), tell a range that is right as it is.

        It moves a range only when all of these hold, else it leaves it to the checks:
        - neither edge is the edit's own start or end;
        - an edge within :data:`WORD_EDGE_S` of a found hit's edge in edit seconds is right as it
          is (a hit's edit time is the nearest one); an edge not that close to such an edge, but
          that close to one of a hit the edit plays elsewhere, is left as it is, whatever the
          other edge is;
        - every other edge is within :data:`WORD_EDGE_S` of the source start (or end) of a hit of
          this turn the edit plays more than that earlier or later, and at least one is so;
        - each of the two hits plays once in the edit, in one go;
        - an edge right as it is and one moved are edges of one hit (across two hits, both move);
        - both ends are hits of one source, in increasing order, and the range is not longer than
          from the first hit's start to the last hit's end plus :data:`WORD_EDGE_S`;
        - the two numbers, read as edit seconds, hold no found words: no other play of a hit
          (not one of the two) lies, more than :data:`WORD_EDGE_S` of it, within them."""
        if not rows:
            return None
        edges = planner.plan(rows) if planner is not None else None
        total = edit_map(rows, edges)[-1][1]
        near = WORD_EDGE_S + 1e-6

        def hits_of(found: list[tuple[str, float]]) -> list[tuple[tuple[str, float], ...]]:
            return list(dict.fromkeys(zip(found[0::2], found[1::2], strict=False)))

        mine = set(hits_of(self._word_edges[self._earlier_words :]))
        plays: list[_Play] = []  # each play of each hit of the chat
        for hit in hits_of(self._word_edges):
            (src, s), (_, e) = hit
            found = _plays(rows, edges, src, s, e)
            once = len(found) == 1 and found[0][2]
            plays += [_Play(src, s, e, a, b, hit in mine, once) for a, b, _ in found]
        names: list[str] = []
        given: list[float] = []
        chosen: list[tuple[_Play, float]] = []
        moved: list[int] = []  # the edges moved: 0 the start, 1 the end
        for n, (key, aliases) in enumerate(
            (("edit_from", ("from", "start")), ("edit_to", ("to", "end")))
        ):
            name = next((k for k in (key, *aliases) if op.get(k) is not None), key)
            x = _num(op.get(name))
            if x is None or x <= 1e-6 or x >= total - 1e-6:
                return None
            names.append(name)
            given.append(x)
            right = min(plays, key=lambda h: abs(h.edit(n) - given[n]), default=None)  # edit s
            if right is not None and abs(right.edit(n) - x) <= near:
                chosen.append((right, x))
            elif any(abs(t - x) <= near for h in plays for t in (h.at, h.to)):
                return None
            else:  # in source seconds, where the edit plays it at another time
                at = [
                    h
                    for h in plays
                    if h.mine and abs(h.source_edge(n) - x) <= near and abs(h.moved(n)) > near
                ]
                if not at:
                    return None
                best = min(at, key=lambda h: abs(h.source_edge(n) - given[n]))
                chosen.append((best, round(best.edit(n), 3)))
                moved.append(n)
        (first, start), (last, end) = chosen
        if not moved or not first.once or not last.once:  # a hit played twice: which one?
            return None
        if len(moved) == 1 and first != last:  # one edge right as it is: of the one hit only
            return None
        if end <= start + 1e-6 or first.source != last.source:
            return None
        if end - start > last.end - first.start + near:  # longer than the words: never this
            return None
        low, high = sorted(given)
        for h in plays:  # the numbers as edit seconds would cut other found words
            if h not in (first, last) and h.at < high - near and h.to > low + near:
                return None
        fixed = {k: v for k, v in op.items() if k not in names}
        fixed |= {"edit_from": start, "edit_to": end, "exact": True}
        verb = "kept" if op["op"] == "keep_range" else "cut"
        if len(moved) == 2:
            said = (
                f"The assistant {verb} {given[0]:g} to {given[1]:g} s of the edit, but those are "
                "the words' times in the source"
            )
        else:  # the other edge was the edit's time already
            edge = ("start", "end")[moved[0]]
            said = f"The assistant's {edge} {given[moved[0]]:g} s is the words' time in the source"
        return fixed, f"{said}; Cutpoint {verb} {start:g} to {end:g} s, where the edit plays them."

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

    def _fires(self, key: str, main: dict[str, Any]) -> bool:
        """Whether the send-back ``key`` (:data:`SEND_BACKS`), whose other conditions hold, is on;
        the eval hook is told when it is (not while :meth:`_moved` asks again)."""
        if key in SEND_BACK_OFF:
            return False
        if SEND_BACK_SEEN is not None and not self._quiet:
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
        self._answer_due = unanswered and asked  # asked and still none: one answer round
        summary = args.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            return "error: summary must be one sentence for the user", False
        proposed, problem = self._checked(args.get("ops"))
        alone = _snap_alone(_model_snaps(_real_ops(args.get("ops"), self.table)[0]))
        if proposed is None and alone and _SNAP_IDLE.match(problem):
            # one snap with nothing to move: the turn ends with the op's reason in plain
            # words, no proposal. Not sent back, so the model cannot guess trims instead (#2007)
            self._unanswered = self._left_out_pending = None
            logger.info("assistant: the snap has nothing to move: %s", problem)
            self._emit({"kind": "reply", "text": snap_said(problem)})
            return "", True
        if proposed is None and problem.startswith(UNSEEN_ONLY):
            # asked again, the add of an unseen ad was all: left out, the turn ends with the
            # page's line, so an insisting model does not loop to the round limit (#1862)
            self._unanswered = self._left_out_pending = None
            self._emit({"kind": "reply", "text": problem.removeprefix(UNSEEN_ONLY)})
            return "", True
        if proposed is None and problem == CLEAR_OFFERED and self._clear_alone(args.get("ops")):
            # the model's clear is what code offers: show code's now, not a send-back that
            # invites an unrelated change
            self._unanswered = self._left_out_pending = None
            logger.info("assistant: the model's clear is replaced by code's clear offer")
            return "", True
        if proposed is None:
            # the page's line leaves out an op's words to the model ("; tell the user, or give
            # a larger max_move"); the model gets the whole error
            page = _TO_MODEL.sub("", problem)
            return self._rejected(
                page, f"error: proposal rejected: {problem}. Fix the ops and propose again."
            )
        main = proposed  # the model's ops as written decide the turn; _moved only below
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
        said = summary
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
        moved = None if swapped else self._moved(args.get("ops"), said, main, gap, (leave, full))
        if moved is not None:  # the model's own proposal is shown: with the words' times
            summary, main, full, leave = moved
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

    def _moved(
        self,
        ops: Any,
        said: str,
        shown: dict[str, Any],
        gap: str | None,
        written: tuple[tuple[str, list[Any]] | None, dict[str, Any] | None],
    ) -> tuple[str, dict[str, Any], dict[str, Any] | None, tuple[str, list[Any]] | None] | None:
        """``(summary, proposal, full, leave)`` to show in the place of ``shown``: the model's
        proposal of ``ops`` (summary ``said``; ``gap``: what it claims that the ops do not do;
        ``written``: ``shown``'s leave and full), decided on as written and to be shown as it
        is, with its ranges moved to where the edit plays the words (:meth:`_cut_source`). The
        repair changes only where a cut lands: None (``shown`` stands) when nothing moves, the
        moved ops do not apply, or a check would take the moved proposal another way: code's
        own (:meth:`_built_from_reading`), a send-back, fit_to, a closer one sent back before,
        the summary's gap, code's fill or pace; or when the finished moved proposal would be
        shown or offered otherwise than ``shown``: other fields, over or short of the length
        asked where ``shown`` is not, or other suggestions (:meth:`_suggested`). One thing may
        differ besides the times and the line: when code fills or paces both versions, the fill
        is built on the moved range and may add other clips. The eval hook is told only of the
        repair, once the moved proposal is the one shown."""
        mapped = _real_ops(ops, self.table)[0]
        if mapped is None or (cut := self._cut_source(_model_snaps(mapped))) is None:
            return None
        self._quiet = True  # the checks are asked again: not counted twice
        try:
            got = self._checked_mapped(cut[1], True)[0]
            if got is None or not got["ops"]:  # the moved ops must apply
                return None
            moved_gap = summary_gap(said, got["diff"], got.get("color"), got.get("output"))
            if wrong := self._length_gap(said, got, lambda: self._other_lengths(got)):
                moved_gap = f"{moved_gap} {wrong}" if moved_gap else wrong
            if (
                bool(moved_gap) != bool(gap)
                or self._built_from_reading(got) is not None
                or self._backs(got, moved_gap)
            ):
                return None
            target = self.intent.target_seconds
            was = self._closest() if target and self._candidates else None
            if was is not None and self._rank(was[1]) < self._rank(got):
                return None
            over = target and not self._as_is(got) and self._rank(got)[0]
            if (
                over
                and not _fits(got["ops"])
                and self._length_backs < MAX_LENGTH_BACKS
                and self._fires("fit_to", got)
            ):
                return None
        finally:
            self._quiet = False
        got[REPAIRED] = [*cut[2], *got.get(REPAIRED, [])]
        leave = got.get(LEAVE)
        full = got.pop(PROPOSED, None)
        summary, main = self._finished(said, got, bool(gap))
        if (
            _code_made(main) != _code_made(shown)  # the answer check sees the same
            or main.keys() != shown.keys()
            or self._rank(main)[:2] != self._rank(shown)[:2]  # over or short of the length asked
            or self._suggested(main, leave, full) != self._suggested(shown, *written)
        ):
            return None
        if SEND_BACK_SEEN is not None:
            SEND_BACK_SEEN("repair_cut_source", list(mapped))
        return summary, main, full, leave

    def _suggested(
        self,
        main: dict[str, Any],
        leave: tuple[str, list[Any]] | None,
        full: dict[str, Any] | None,
    ) -> tuple[bool, str | None, str | None]:
        """The suggestions the finished proposal ``main`` (with its ``leave`` and ``full``) is
        shown with, by kind and in the order shown: :data:`AS_PROPOSED`, the leave one's label,
        code's own ("cut" for Cut exactly, "fit" for Fit to). The model's own suggestions are
        checked apart from ``main``, so they are left out. For :meth:`_moved`: nothing is
        numbered or told to the eval hook."""
        count = self._proposals
        self._quiet = True
        try:
            own = (
                "cut"
                if self._cut_suggestion(main) is not None
                else "fit"
                if self._fit_suggestion(main) is not None
                else None
            )
            left = self._leave_suggestion(leave)
        finally:
            self._proposals, self._quiet = count, False
        return full is not None, left["summary"] if left is not None else None, own

    def _clear_alone(self, ops: Any) -> bool:
        """The model's ``ops`` are removals only (they were refused with :data:`CLEAR_OFFERED`)
        and code's clear offer (:meth:`_offer_clear`) is shown in their place: True once it is
        emitted; False for any other op beside them, after ``best_talk`` or when the offer does not
        apply."""
        mapped = _real_ops(ops, self.table)[0]
        only = isinstance(mapped, list) and all(
            isinstance(op, dict) and op.get("op") == "remove" for op in mapped
        )
        return bool(only and not self._read_talk and self._offer_clear())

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
        fired = self._backs(main, gap)
        for check, _ in fired:
            if check.length:
                self._length_backs += 1
            self._sent_back.add(check.key)
        if any(c.keeps for c, _ in fired) and all(c.offered for c, _ in fired):
            self._candidates.append((summary, main, bool(gap)))
        if not fired:
            return None
        return " ".join(b.note for _, b in fired), " ".join(b.page for _, b in fired)

    def _backs(self, main: dict[str, Any], gap: str | None) -> list[tuple[Check, SendBack]]:
        """The :data:`CHECKS` that send the proposal ``main`` back (``gap``: what its summary
        claims that the ops do not do), with their notes, in their order, as
        :meth:`_send_back` asks them; the turn's counts are left as they are."""
        proposal = Proposal(main, gap)
        fired: list[tuple[Check, SendBack]] = []
        backs = self._length_backs
        for check in CHECKS:
            if check.key in self._sent_back:  # once a turn
                continue
            if check.length and backs >= MAX_LENGTH_BACKS:
                continue
            if check.needs is not None and all(c.key != check.needs for c, _ in fired):
                continue
            back = check.test(self, proposal)
            if back is None:
                continue
            if check.length:
                backs += 1
            fired.append((check, back))
        return fired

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

    def _numbered(self, kind: str, summary: str, checked: dict[str, Any]) -> dict[str, Any]:
        self._proposals += 1
        edges = self.project.edges
        cands = self.table.candidates
        # a row's ad mark for the page's badge (#1862); the model is never sent the diff rows
        marked = [
            {**r, "ad": status} if (status := context.ad_status(cands.get(r["id"]))) else r
            for r in checked.get("diff") or []
        ]
        return {
            "id": f"{self.id}-{kind}{self._proposals}",
            "summary": summary[:MAX_SUMMARY],
            **checked,
            **({"diff": marked} if "diff" in checked else {}),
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


def _code_made(main: dict[str, Any]) -> bool:
    """Whether code filled, topped up or spread the finished proposal ``main``."""
    return bool(main.get("auto") or main.get("pace"))


def _snap_alone(ops: Any) -> bool:
    """Whether the model's ``ops``, as :func:`_model_snaps` made them (several snaps alone are
    one), are exactly one snap op: a snap beside other ops is sent back as any other refusal."""
    return (
        isinstance(ops, list)
        and len(ops) == 1
        and isinstance(ops[0], dict)
        and ops[0].get("op") == "snap"
    )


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


def _added_id(op: Any) -> str | None:
    """The moment id an ``add`` op brings into the sequence; None for any other op."""
    sid = op.get("id") if isinstance(op, dict) and op.get("op") == "add" else None
    return sid if isinstance(sid, str) else None


# where a number starts in a message (not inside a word such as "m3"): _says_time reads from each
_NUMBER_AT = re.compile(r"(?<![^\W_])\d")


def _says_time(text: str, read: intent.Intent) -> bool:
    """Whether the user's message ``text`` gives a time, a position and not a length: a clock
    ("35:05", "1:02:03") always, or a number with a unit of time ("2105 s", "12 minutes") as
    :func:`intent.named_seconds` reads one from where the number starts (so "from 12 minutes",
    which that reading of a summary skips as a length before a change, counts too), unless it is
    a length the turn's intent ``read`` reads ("make it 60 seconds long", "5 s longer"). It only
    switches a permission on."""
    if _CLOCK.search(text):
        return True
    lengths = {
        round(abs(v), 1)
        for v in (
            read.target_seconds,
            read.max_seconds,
            read.length_change,
            read.cut_seconds,
            read.clip_seconds,
        )
        if v is not None
    }
    starts = [m.start() for m in _NUMBER_AT.finditer(text)]
    joined = False  # the number before was one length with this one ("4 min 30 s")
    for i, at in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else len(text)
        if joined:
            joined = False
            continue
        whole, alone = intent.named_seconds(text[at:]), intent.named_seconds(text[at:nxt])
        if not alone:  # no unit of its own: a later number is read at its own start
            continue
        joined = alone[0] != whole[0]
        if round(whole[0], 1) not in lengths:
            return True
    return False


def _range_in(
    op: Any,
    cands: Mapping[str, Mapping[str, Any]],
    ids: Iterable[str],
    spans: Mapping[str, list[tuple[float, float]]] | None = None,
) -> str | None:
    """The moment of ``ids`` (real ids of ``cands``, hidden ones) an ``add_range`` ``op`` (real
    source) lies mostly inside: its span covers at least :data:`AD_DROP_SHARE` of the range, the
    share that drops a moment as mostly an ad; None for any other op or range. With ``spans``,
    by id, those stretches instead of each moment's span (a trimmed one's cut-off ad)."""
    if not isinstance(op, dict) or op.get("op") != "add_range":
        return None
    a, b = op.get("start"), op.get("end")
    if not isinstance(a, int | float) or not isinstance(b, int | float) or b <= a:
        return None
    if spans is not None and (_num(a) is None or _num(b) is None):  # a bool: the check's
        return None
    for r in ids:
        c = cands[r]
        if c.get("source") != op.get("source"):
            continue
        parts = spans[r] if spans is not None else [(float(c["start"]), float(c["end"]))]
        inside = sum(max(0.0, min(b, hi) - max(a, lo)) for lo, hi in parts)
        if inside >= AD_DROP_SHARE * (b - a):
            return r
    return None


def _is_trim(op: Any) -> bool:
    return isinstance(op, dict) and op.get("op") == "trim"


def _piece_of(
    row: Mapping[str, Any], trimmed: Iterable[Mapping[str, Any]]
) -> Mapping[str, Any] | None:
    """The trimmed moment of ``trimmed`` a plain ``row`` of no moment's id was cut from (a
    ``cut_range`` / ``keep_range`` piece): the one of its source (by real path) whose current
    span (after the trim) it overlaps, as ``ad_mark._cut_from`` matches such a row for the
    export (a row only in the cut-out ad is no piece: the export gives it no bounds); None for
    an exact row (an add_range's: its own edges), none or several. A moment edited by hand is
    skipped."""
    if row.get("exact") is True:
        return None
    try:
        real, a, b = os.path.realpath(str(row["source"])), float(row["start"]), float(row["end"])
    except (KeyError, TypeError, ValueError):  # edited by hand: as saved
        return None
    hits = []
    for c in trimmed:
        try:  # one moment edited by hand matches nothing; the others still do
            was = c.get("ad_trimmed_from")
            if isinstance(was, Mapping):  # read as ad_rows_by_id reads it: unreadable, skipped
                _ = float(was["start"]), float(was["end"])
            if os.path.realpath(str(c["source"])) != real:
                continue
            if min(b, float(c["end"])) > max(a, float(c["start"])):
                hits.append(c)
        except (KeyError, TypeError, ValueError):
            continue
    return hits[0] if len(hits) == 1 else None


def _trimmed_of(op: Any, cands: Mapping[str, Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The trimmed moment (#1862) a ``trim`` ``op`` (real ids) is of, by its row's id; None
    for any other op or row."""
    if not isinstance(op, dict) or op.get("op") != "trim":
        return None
    c = cands.get(str(op.get("id")))
    return c if c is not None and c.get("ad_status") == TRIMMED else None


def _held_trim(op: dict[str, Any], row: Mapping[str, Any], c: Mapping[str, Any]) -> dict[str, Any]:
    """The trim ``op`` of ``row`` (as it is before the op), the row of the trimmed moment ``c``,
    with each edge it puts past ``c``'s bound (``min_start`` / ``max_end``, into the ad) given
    at that bound instead; but a sticky or exact edge of ``row`` already past it is the user's
    own: the trim moves it no further out, and inward as asked. ``op`` itself when it puts no
    edge so. An edge left at or inside the bound is as asked. An op with an edge that is no
    number of seconds (a bool, a string) is left as it is, for the ops check to refuse."""
    keys = ("start", "end", "start_delta", "end_delta")
    if any(op.get(k) is not None and _num(op.get(k)) is None for k in keys):
        return op
    out = op
    for edge, key, way in (("start", "min_start", -1.0), ("end", "max_end", 1.0)):
        bound, was = _num(c.get(key)), _num(row.get(edge))
        given, delta = _num(op.get(edge)), _num(op.get(f"{edge}_delta"))
        if bound is None or was is None:
            continue
        if given is not None:
            to = given
        elif delta is not None:
            to = was + delta
        else:
            continue
        own = row.get(f"sticky_{edge}") is True or row.get("exact") is True
        if own and way * (was - bound) > 0:  # the user's edge in the ad: no further out
            stop = was if way * (to - was) > 0 else None
        else:
            stop = bound if way * (to - bound) > 0 else None
        if stop is not None:
            out = {k: v for k, v in out.items() if k != f"{edge}_delta"} | {edge: float(stop)}
    return out


def _plain_in_ad(
    op: Any, cands: Mapping[str, Mapping[str, Any]], trimmed: Iterable[Mapping[str, Any]]
) -> Any:
    """``op`` without ``"exact"`` when it is an exact add, trim or add_range with an edge before
    the ``min_start`` or past the ``max_end`` of a trimmed moment: an add's or trim's own
    (``cands`` by id), an add_range's the one trimmed moment of ``trimmed`` its range overlaps
    (as ``ad_mark.ad_bounds`` matches its row); else ``op`` as it is."""
    if not isinstance(op, dict) or not op.get("exact"):
        return op
    a, b = (v if isinstance(v := op.get(k), int | float) else None for k in ("start", "end"))
    if op.get("op") in ("add", "trim"):
        c = cands.get(str(op.get("id")))
    elif op.get("op") == "add_range" and a is not None and b is not None:
        hits = [
            c
            for c in trimmed
            if c.get("source") == op.get("source")
            and min(b, float(c["end"])) > max(a, float(c["start"]))
        ]
        c = hits[0] if len(hits) == 1 else None
    else:
        return op
    if c is None or c.get("ad_status") != TRIMMED:
        return op
    lo, hi = c.get("min_start"), c.get("max_end")
    early = isinstance(lo, int | float) and a is not None and a < lo
    late = isinstance(hi, int | float) and b is not None and b > hi
    return {k: v for k, v in op.items() if k != "exact"} if early or late else op


def _left_out_note(fields: list[str]) -> str:
    """The model's note on the set_output ``fields`` code left out (#1821)."""
    it = "them" if len(set(fields)) > 1 else "it"
    return f"set_output's {', '.join(fields)} left out: the user did not ask to change {it}"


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


def _model_snaps(ops: Any) -> Any:
    """The model's ``ops`` (as :func:`_real_ops` made them) with its snaps as the chat's: each
    without :data:`_SNAP_DEFAULTS`, and a proposal of several snaps and nothing else one snap.
    Never ``sequence apply``'s ops, which keep every field and each snap."""
    if not isinstance(ops, list):
        return ops
    # the chat's snap is the default one: both edges, 8 s (#2173)
    out = [
        {k: v for k, v in op.items() if k not in _SNAP_DEFAULTS}
        if isinstance(op, dict) and op.get("op") == "snap"
        else op
        for op in ops
    ]
    # a snap is one pass over the clips; several in one proposal are the model splitting one
    # request, and a later one finds nothing left to move and gets the whole proposal refused.
    # Only snaps alone: an op between two snaps would run after the second; an empty ids is
    # the op's own error
    if len(out) < 2 or not all(isinstance(op, dict) and op.get("op") == "snap" for op in out):
        return out
    named = [op.get("ids", [op["id"]] if "id" in op else None) for op in out]
    if not all(x is None or (isinstance(x, list) and x) for x in named):
        return out
    merged: dict[str, Any] = {"op": "snap"}
    if all(named):  # every one names clips: their union, in the order first seen
        merged["ids"] = list(dict.fromkeys(x for ids in named for x in ids))
    return [merged]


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


class _Play(NamedTuple):
    """One place the edit plays a find_words hit (:meth:`Proposing._cut_source_range`)."""

    source: str
    start: float  # the hit's source seconds
    end: float
    at: float  # the edit's seconds where this play starts and ends
    to: float
    mine: bool  # a hit of this turn
    once: bool  # the edit plays the hit only here, in one go

    def edit(self, n: int) -> float:
        """The play's start (``n`` 0) or end (1) in edit seconds."""
        return (self.at, self.to)[n]

    def source_edge(self, n: int) -> float:
        """The hit's start (``n`` 0) or end (1) in source seconds."""
        return (self.start, self.end)[n]

    def moved(self, n: int) -> float:
        """How much later the edit plays the edge ``n`` than the source."""
        return self.edit(n) - self.source_edge(n)


def _plays(
    rows: list[dict[str, Any]],
    edges: Mapping[str, tuple[float, float]] | None,
    source: str,
    start: float,
    end: float,
) -> list[tuple[float, float, bool]]:
    """``(edit start, edit end, whole)`` of each place ``rows`` play the hit of ``source`` from
    ``start`` to ``end``, one for each row that plays any of it. A play is whole when it starts
    in the row (as :func:`amounts.edit_time` finds the first) and ends in it (a row's own end
    counts: its ``edit_to``) or in the row right after it when that one goes on from it (same
    source, planned from within :data:`ops.EDGE_S` of where it ends; that row is no play of its
    own); else it is the part the row plays."""
    spans = edit_map(rows, edges)
    out: list[tuple[float, float, bool]] = []
    after = -1  # the row a whole play ends in
    for n, (r, (e0, e1)) in enumerate(zip(rows, spans, strict=True)):
        s = (edges or {}).get(r["id"], (r["start"], r["end"]))[0]
        top = s + (e1 - e0)
        if n == after or r.get("source") != source or not (s < end and start < top):
            continue
        if not s <= start < top:  # it plays from within the words
            out.append((e0 + max(start, s) - s, e0 + min(end, top) - s, False))
            continue
        if end <= top + 1e-6:
            out.append((e0 + start - s, e0 + end - s, True))
            continue
        if n + 1 < len(rows) and rows[n + 1].get("source") == source:
            (f0, f1), nxt = spans[n + 1], rows[n + 1]
            ns = (edges or {}).get(nxt["id"], (nxt["start"], nxt["end"]))[0]
            if abs(ns - top) <= EDGE_S and ns <= end <= ns + (f1 - f0) + 1e-6:
                out.append((e0 + start - s, f0 + end - ns, True))
                after = n + 1
                continue
        out.append((e0 + start - s, e1, False))
    return out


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


def _answer_line(answer: Any, placeholder_ok: bool = False) -> str:
    """propose_edit's ``answer`` as its reply line, whole (never cut, #1713): stripped; empty
    when it is not text or only a placeholder a model fills a field with ("None", "N/A", "-")."""
    text = answer.strip() if isinstance(answer, str) else ""
    return "" if _PLACEHOLDER.fullmatch(text) and not placeholder_ok else text
