"""What code builds itself for a chat turn, by :class:`Offers`, a part of
:class:`cutpoint.assistant.proposing.Proposing`: its own proposal from the reading in the place
of a model's that misses it (:meth:`Offers._built_from_reading`), the suggestions it adds to a
proposal ("Fit to", "Cut exactly") and the proposals it offers when a turn ends without one
(:meth:`Offers._offer_end`).
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import Any

from cutpoint import ad_mark, default_fit, pool_record
from cutpoint.assistant import best_talk, intent
from cutpoint.assistant.amounts import WORD_EDGE_S, row_at, tolerance
from cutpoint.assistant.edges import length
from cutpoint.assistant.host import TurnHost
from cutpoint.assistant.ops import TIMING_FIELDS

logger = logging.getLogger(__name__)

MAX_SUMMARY = 500
CUT_BY = ("shorten", "cut_range", "keep_range", "fit_to")  # ops where code picks a cut's edges
FIT_OFF = 0.15  # a fit_to this far off the length asked is the model's miss: code fits it
SAME_S = 0.5  # a length read this close to a kept range's edge or length is made of its numbers
# The line that starts the summary of code's proposal from the reading (Offers._built_from_reading)
KEPT_LINE = "Kept only the part you named."
CUT_LINE = "Cut the part you named."
SHORTEN_LINE = "Took the time off the part you named."
TIGHTEN_LINE = "Took the pauses out of every clip."
REMOVED_AT_LINE = "Removed the clip that plays at the time you named."
# A proposal's ops that take time off and stand in for the one clip removed by its time
# (Offers._removed_at): code's remove takes their place
STAND_INS = ("trim", "shorten", "cut_range", "keep_range", "fit_to")
AS_PROPOSED = "As the assistant proposed"  # the model's own proposal, the second choice
LEFT_OUT = "left_out"  # a proposal's set_output fields the message did not name (#1821)
PROPOSED = "proposed"  # ... and the model's proposal with them, offered as AS_PROPOSED
# The user's names of set_output's fields, as the Export panel names them (web/chat.js OUTPUT_NAMES)
LEFT_OUT_NAMES = {
    "vertical": "vertical 9:16",
    "captions": "burned-in captions",
    "loudnorm": "loudness normalization",
    "smart_tail": "Smart tails",
    "speech_aware": "Speech-aware cuts",
    "transition": "the transition",
}
REPAIRED = "repaired"  # a proposal's lines on the slips code repaired
LEAVE = "leave"  # ... and (label, ops) of the "leave it" choice: no move made of an add


class Offers(TurnHost):
    """What code builds itself for :class:`cutpoint.assistant.session.Turn` (it works on the
    turn's state; :class:`cutpoint.assistant.proposing.Proposing` derives from it)."""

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
          minutes said ("cut 2 minutes", ``"seconds": 2``) takes the seconds read;
        - a clip's length (:attr:`intent.Intent.clip_seconds`): a shorten that takes that many
          seconds off is made one to that length (:meth:`_clip_to`);
        - not the pauses (#1462, deliberate): a proposal of the model's stands beside a reading
          of pauses, with a tighten or any other edit; the model chose an edit, and a reading
          alone does not overrule it ("cut the bit where they say ..." read as pauses had its
          exact cut_range replaced). Code's tighten is only offered on a turn with no proposal
          (:meth:`_offer_tighten`), also one whose proposals were all sent back;
        - one clip removed by the time it plays at (:meth:`_removal_at`, #1462): when ``main``
          removes one other clip, code's remove of it after ``main``'s ops but that remove and
          those that stood in for it (:meth:`_removed_at`). The model chose to remove a clip,
          code only corrects which: no remove is built where ``main`` has none or removes
          several clips ("the clip at 1:30 and the one after it"). With no proposal at all,
          :meth:`_offer_remove_at` fills it in only where the English regexes read the removal.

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
        elif (sid := self._removal_at()) is not None:
            key, line = "built_remove_at", REMOVED_AT_LINE
            removes = {op.get("id") for op in ops if op.get("op") == "remove"}
            if len(removes) == 1 and sid not in removes:  # the model's one remove, another clip
                built = self._removed_at(sid, ops)
        if built is None and (fitted := self._fitted(main, ops)) is not None:
            (key, line), built = fitted[0], self._checked_real(fitted[1])[0]
        if built is None and (fixed := self._minutes(ops)) is not None:
            (key, line), built = fixed[0], self._checked_real(fixed[1])[0]
        if built is None and (fixed := self._clip_to(ops)) is not None:
            (key, line), built = fixed[0], self._checked_real(fixed[1])[0]
        if built is None or built["ops"] == main["ops"] or not self._built_fires(key, main):
            return None
        logger.info("assistant: the proposal missed the reading; code's proposal first (%s)", key)
        return line, built

    def _removal_at(self) -> str | None:
        """The id of the one clip the reading removes by the time it plays at (#1462; the model
        removed another clip in most turns): a removal with nothing else timed (no range, length,
        change, share, clip length or time off), no advice or clear, and a message with one
        time, a clock, and no other number (:func:`intent.time_tokens`: "lösche den Clip bei
        1:30"), that names no clip another way (:func:`intent.names_one_clip`, a label of the
        sequence; a label inside another word errs toward none). The clip playing then in the
        edit as the turn began (its planned edges); None on a boundary (within 0.05 s), past
        the end and for anything else.

        Both readers read a clip removed: the model's own reading (:attr:`_model_read`; none
        with no reader or a failed reading) has remove true, and the merged one has no pauses,
        export setting or color ("remove the pauses at 1:30" is a tighten, "delete the caption
        at 1:30" a setting). The fill-in also needs the English regexes (:meth:`_offer_remove_at`).

        Known limits: the time is read as the edit's, also when the message means the source's
        ("the part at 3:25 in the source": a new English pattern would tell them apart); a
        model that reads a removal in a negated message and proposes removing another clip
        gets code's clip ("lösche nicht den Clip bei 1:30": the model decided twice); a silent
        model's "the clip at 1:30 and the one after it" gets the first clip alone."""
        read, own = self.intent, self._model_read
        if own is None or not own.remove:
            return None
        if not read.remove or read.advice or read.clear or read.clear_model:
            return None
        if read.tightens or read.every_pause or read.pauses_clips is not None:
            return None
        if read.output or read.color or read.settings:
            return None
        lengths = (read.target_seconds, read.length_change, read.change_factor)
        cuts = (read.cut_seconds, read.clip_seconds, read.cut_range, read.keep_range)
        if any(x is not None for x in (*lengths, *cuts)):
            return None
        clocks, numbers = intent.time_tokens(self.text)
        if len(clocks) != 1 or numbers or intent.names_one_clip(self.text):
            return None
        p = self.project
        said = self.text.lower()
        if any(str(s.get("label") or "").lower() in said for s in p.segments if s.get("label")):
            return None
        planned = p.edges.plan(p.segments) if p.edges is not None else None
        i = row_at(p.segments, planned, clocks[0])
        return None if i is None else p.segments[i]["id"]

    def _removed_at(self, sid: str, ops: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Code's proposal of :meth:`_built_from_reading` for the clip ``sid`` removed by its
        time: ``ops`` without their removes and those that stood in for it (:data:`STAND_INS`),
        then the remove of ``sid``; one clip goes, no more. When that does not apply, the remove
        with the set_output op alone; None when neither does."""
        remove = {"op": "remove", "id": sid}
        others = [op for op in ops if op.get("op") not in (*STAND_INS, "remove")]
        output = [op for op in ops if op.get("op") == "set_output"]
        return self._checked_real([*others, remove])[0] or self._checked_real([remove, *output])[0]

    def _pauses_asked(self) -> dict[str, Any] | None:
        """The ``tighten`` op the reading asks in full (#1462): the pauses
        (:attr:`intent.Intent.tightens`, or ``every_pause`` with that mode) out of every clip
        (:attr:`intent.Intent.pauses_clips` all), with no max_pause (the reading has none: the
        op's defaults) and nothing else asked: no length, change, share, clip length, time taken
        off, range or removal (the turn is about that as well; time taken off already drops the
        pauses in :func:`intent.merge`). None for anything else, an advice question or clips
        named (the model names them) or not read; None too when the English regexes read no
        pauses and the message has a negating word or says keep (:func:`intent.negates`,
        :func:`intent.says_keep`: "don't cut the dead air", "keep the pauses", which the local
        reader reads as pauses). Known limits: a message in another language keeps the model's
        reading, and one that keeps them with no such word ("leave the silences in") still gets
        the tighten when it is read as pauses; and a request for pauses out that the English
        patterns do not read, with a negating word or "keep" ("no more dead air please", "I don't
        like the pauses", "keep it tight"), gets no fill-in: the model's reply stands, as before
        this feature."""
        read = self.intent
        if read.advice or read.pauses_clips != "all" or not (read.tightens or read.every_pause):
            return None
        if read.remove:
            return None
        asked = intent.tightens(self.text) or intent.every_pause(self.text)
        if not asked and (intent.negates(self.text) or intent.says_keep(self.text)):
            return None
        lengths = (read.target_seconds, read.length_change, read.change_factor)
        cuts = (read.cut_seconds, read.clip_seconds, read.cut_range, read.keep_range)
        if any(x is not None for x in (*lengths, *cuts)):
            return None
        return {"op": "tighten", "mode": "every_pause"} if read.every_pause else {"op": "tighten"}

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

    def _clip_to(
        self, ops: list[dict[str, Any]]
    ) -> tuple[tuple[str, str], list[dict[str, Any]]] | None:
        """``((key, line), ops)`` of :meth:`_built_from_reading` for a clip's length: ``ops``
        with each shorten that takes the :attr:`intent.Intent.clip_seconds` read off
        (``"seconds": 30`` for "shorten the first clip to 30 s") made one ``to`` that length.
        Both readers read that length: the model's own reading (:attr:`_model_read`; none with
        no reader or a failed or cancelled reading, as in :meth:`_removal_at`) and the English
        regexes (each alone misreads: the model's may put "30 s shorter" there, as no field reads
        one clip's change; the regexes read "by about 30 s" or "don't make it 30 s long"). Also
        only when nothing of the whole edit is read (a length, change, share, time off or range),
        the message says that number once and has no clock, and the proposal has no fit_to; a
        shorten with ``to`` or ``from`` is left as it is, and so is one with no ``ids`` when the
        message names one clip (``to`` would shorten every clip). None when there is none.

        Known limit: both readers can misread together; nothing tells which words the regexes
        read the length from, and no list of words guards it."""
        read, own, n = self.intent, self._model_read, self.intent.clip_seconds
        if own is None or "clip_seconds" in own.unread or own.clip_seconds != n:
            return None
        if not n or intent.clip_seconds(self.text) != n or _fits(ops):
            return None
        lengths = (read.target_seconds, read.length_change, read.change_factor)
        cuts = (read.cut_seconds, read.cut_range, read.keep_range)
        if any(x is not None for x in (*lengths, *cuts)):
            return None
        clocks, numbers = intent.time_tokens(self.text)
        if clocks or sum(x in (n, n / 60) for x in numbers) != 1:
            return None
        one = intent.names_one_clip(self.text)
        out = []
        ids: list[Any] | None = None
        for op in ops:
            seconds = _num(op.get("seconds")) if op.get("op") == "shorten" else None
            bare = op.get("to") is None and op.get("from") is None and (op.get("ids") or not one)
            if seconds is not None and abs(seconds - n) <= 1e-6 and bare:
                ids = op.get("ids") or []
                op = {k: v for k, v in op.items() if k != "seconds"} | {"to": n}
            out.append(op)
        if ids is None:
            return None
        who = "the clip" if len(ids) == 1 else "each clip"
        line = f"Made {who} {n:g} s long as you asked (the assistant took {n:g} s off instead)."
        return ("built_clip_to", line), out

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
        if self.intent.output and self.intent.settings:
            # the settings read are named, not whether each goes on or off: they are not set by
            # guess, and the user is told they are not in it (#2278)
            asked = [a for a in best_talk.ALSO if "set_output" in a.ops]
            summary = f"{summary.strip()} {best_talk.not_done(asked)}"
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
        summary = clear_line(len(ids))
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
        moments = [
            c
            for c in self.project.candidates
            if not pool_record.is_pool(c) and not ad_mark.is_ad_dropped(c)
        ]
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

    def _offer_end(self) -> bool:
        """At the end of a turn with no proposal, offer the first of: what ``best_talk`` picked
        (``ToolCalls._offer_picked``), the proposal sent back for
        its answer (:meth:`_offer_unanswered`), the export-only one sent back
        (:meth:`_offer_left_out`), the closest one sent back for its length
        (:meth:`_offer_fallback`), the range the message keeps (:meth:`_offer_keep`), the pauses
        of every clip (:meth:`_offer_tighten`), the clear
        asked for (:meth:`_offer_clear`; before the fill, which would keep the clips) and the
        fill (:meth:`_offer_own`). False for none."""
        self._keep_wins()
        return (
            self._offer_picked()
            or self._offer_unanswered()
            or self._offer_left_out()
            or self._offer_fallback()
            or self._offer_keep()
            or self._offer_tighten()
            or self._offer_remove_at()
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

    def _offer_tighten(self) -> bool:
        """The turn ends with no proposal of the model's to a message that asks for the pauses
        of every clip in full (:meth:`_pauses_asked`, #1462): offer code's tighten, as
        :meth:`_offer_keep` its keep_range. False when it is not asked, does not apply or its
        key ``built_tighten`` is off (the eval hook, :meth:`_built_fires`)."""
        tighten = self._pauses_asked()
        main = self._checked_real([tighten])[0] if tighten is not None else None
        if main is None or not self._built_fires("built_tighten", {"ops": []}):
            return False
        note = self._edge_note(main, MAX_SUMMARY)
        self._noted(main)
        summary = f"{TIGHTEN_LINE[:-1]} (the assistant didn't propose an edit). {note}"
        event = {"kind": "proposal", **self._numbered("p", summary.strip(), main)}
        return self._emit({**event, "suggestions": []})

    def _offer_remove_at(self) -> bool:
        """The turn ends with no proposal of the model's to a message that removes one clip by
        its time (:meth:`_removal_at`, #1462): code's remove of it is offered only when the
        English regexes read the removal too (:func:`intent.wants_removal`: "delete the clip at
        1:30", not "don't delete ..."). A removal the model alone read (another language) may be
        wrong ("lösche nicht den Clip bei 1:30"): nothing. False also when the key
        ``built_remove_at`` is off (the eval hook, :meth:`_built_fires`)."""
        sid = self._removal_at() if intent.wants_removal(self.text) else None
        main = self._checked_real([{"op": "remove", "id": sid}])[0] if sid is not None else None
        if main is None or not self._built_fires("built_remove_at", {"ops": []}):
            return False
        note = self._edge_note(main, MAX_SUMMARY)
        self._noted(main)
        summary = f"{REMOVED_AT_LINE[:-1]} (the assistant didn't propose an edit). {note}"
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


def snap_said(problem: str) -> str:
    """The user's line on a snap op with nothing to move: its error (``problem``, from
    :func:`cutpoint.assistant.ops.sentences._snap`: every cut already at a sentence end, none
    in reach, no transcript) without the op it names and its words to the model ("tell the
    user"): "No cut was moved: every cut of the clips already lands at a sentence end."."""
    said = problem.split("; tell the user", 1)[0]
    said = said.split(": ", 1)[1] if said.startswith("op ") and ": " in said else said
    return f"No cut was moved: {said.rstrip('.')}."


def clear_line(count: int, why: str = "the assistant didn't propose an edit") -> str:
    """The summary of the clear of ``count`` clips (:meth:`Offers._offer_clear`); ``why`` is its
    parenthesis, what makes it code's."""
    what = "the clip" if count == 1 else f"all {count} clips"
    return f"Remove {what} to start over ({why})."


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
