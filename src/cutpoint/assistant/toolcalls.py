"""The tools of a chat turn: their definitions (:data:`TOOLS`, :data:`JSON_SCHEMA`) and the
read tools a model calls, run by :class:`ToolCalls`, the tool part of
:class:`cutpoint.assistant.session.Turn` (``propose_edit`` is in
:mod:`cutpoint.assistant.proposing`).
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from cutpoint.assistant import (
    amounts,
    best_talk,
    context,
    errtext,
    lookfor,
    ops,
    ranking,
    talk,
    watch,
    words,
)
from cutpoint.assistant.host import TurnHost
from cutpoint.assistant.ops import EDGE_S
from cutpoint.assistant.proposing import MAX_SUMMARY, _model_snaps, _num, _real_ops
from cutpoint.assistant.providers import ToolCall
from cutpoint.intervals import merge, overlap
from cutpoint.utils import footage_context

logger = logging.getLogger(__name__)

MAX_PAD_S = 60.0  # get_transcript's pad
EARLIER_HITS = 3  # hits of each earlier find_words search the model is reminded of


def _tool(name: str, description: str, props: dict[str, Any], required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


_ID = {"type": "string", "description": "short moment id such as m3"}
_STR, _NUM = {"type": "string"}, {"type": "number"}
# each op (cutpoint.assistant.ops) with its required fields only and no descriptions (snap's
# one sentence aside, _DESCRIBED): the optional ones are in the rules (#1478, kept small for an
# 8k context)
_REQUIRED: dict[str, dict[str, Any]] = {
    "add": {"id": _STR},
    "add_range": {"source": _STR, "start": _NUM, "end": _NUM},
    "remove": {"id": _STR},
    "move": {"id": _STR, "to": {"type": "integer"}},
    "trim": {"id": _STR},
    "rename": {"id": _STR, "label": _STR},
    "cut_range": {"edit_from": _NUM, "edit_to": _NUM},
    "keep_range": {"edit_from": _NUM, "edit_to": _NUM},
    "shorten": {},
    "fit_to": {"seconds": _NUM},
    "tighten": {},
    "snap": {},
    "order": {"ids": {"type": "array", "items": _STR}},
    "sort": {"by": _STR},
    "color": {"mode": _STR},
    "set_output": {},
}
# set_output's fields (ops.OUTPUT_FIELDS), none required: without them the branch tells a small
# model that set_output takes no settings (#1478)
_OUTPUT_PROPS = {
    k: {"type": "boolean"} if v == (True, False) else {"type": "string", "enum": list(v)}
    for k, v in ops.OUTPUT_FIELDS.items()
}
# tighten's mode (ops.TIGHTEN_MODES, the default first), optional: a small model sets
# every_pause only from the schema and the turn's rule (#1711); ids its clips, as shorten's
# (without them a small model wrote one clip as "id", #1462)
_TIGHTEN_PROPS = {
    "mode": {"type": "string", "enum": list(ops.TIGHTEN_MODES)},
    "ids": {"type": "array", "items": _STR},
}
# shorten takes seconds (to take off) or to (each clip's length, #1369), for ids or every clip
_SHORTEN_PROPS = {"seconds": _NUM, "to": _NUM, "ids": {"type": "array", "items": _STR}}
# snap's clips, optional: code finds the sentence ends, both edges within the default reach; the
# model names only the clips (it read "the end of a sentence" as edges "end", #2173). The other
# fields are sequence apply's only: a model's are dropped (proposing._model_snaps)
_SNAP_PROPS = {"ids": {"type": "array", "items": _STR}}
_OPTIONAL: dict[str, dict[str, Any]] = {
    "set_output": _OUTPUT_PROPS,
    "tighten": _TIGHTEN_PROPS,
    "shorten": _SHORTEN_PROPS,
    "snap": _SNAP_PROPS,
}
# the one op with a description of its own (its branch of propose_edit's ops, sent once): when
# and how to use it; a guessed trim cuts inside words
_DESCRIBED = {
    "snap": 'Cuts at sentence ends: one {"op": "snap"}; ids only for clips the user names; never '
    "trims at guessed times."
}
_OPS_TEXT = (
    "edits in order: add, add_range, remove, move, trim, rename, cut_range, keep_range, shorten, "
    "fit_to (the whole video's length), tighten, snap (cuts to sentence ends), order, sort, color (mode auto fixes dull, washed-out or tinted colors) or "
    "set_output ops"
)
_OPS = {
    "type": "array",
    "items": {
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": [name]},
                    **fields,
                    **_OPTIONAL.get(name, {}),
                },
                "required": ["op", *fields],
                **({"description": _DESCRIBED[name]} if name in _DESCRIBED else {}),
            }
            for name, fields in _REQUIRED.items()
        ]
    },
    "description": _OPS_TEXT,
}
# a suggestion's ops: the same ops, not spelled out again (#1478: anyOf on ops only)
_SUGGESTED_OPS = {"type": "array", "items": {"type": "object"}, "description": _OPS_TEXT}
TOOLS = [
    _tool(
        "find_moments",
        "Moments whose label, transcript, seen text, heard sounds or cue names (5+ of 10, "
        "such as beauty or crash) have the query's words, best match first.",
        {"query": {"type": "string"}, "limit": {"type": "integer"}},
        ["query"],
    ),
    lookfor.TOOL,
    words.TOOL,
    _tool("get_moment", "One moment with its whole transcript snippet.", {"id": _ID}, ["id"]),
    _tool(
        "get_transcript",
        "Transcript lines around a moment, pad seconds before and after (default 5).",
        {"id": _ID, "pad": {"type": "number"}},
        ["id"],
    ),
    _tool(
        "show_moments",
        "Highlight moments in the user's list, for example the answer to a search.",
        {"ids": {"type": "array", "items": _ID}, "note": {"type": "string"}},
        ["ids"],
    ),
    _tool(
        "propose_edit",
        "Propose a change to the sequence; the user previews it and applies it or not. "
        "suggestions: up to 4 follow-up proposals offered as buttons, each {label, ops}.",
        {
            "summary": {"type": "string", "description": "one sentence for the user"},
            "answer": {
                "type": "string",
                "description": "answer to the user's question, shown above the proposal; required for a question",
            },
            "ops": _OPS,
            "suggestions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"label": {"type": "string"}, "ops": _SUGGESTED_OPS},
                    "required": ["label", "ops"],
                },
            },
        },
        ["summary", "ops"],
    ),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOLS]
FINAL_TOOL = "propose_edit"  # the one tool the closing round offers
JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "tool": {"type": "string", "enum": [*TOOL_NAMES, "reply"]},
        "arguments": {"type": "object"},
        "text": {"type": "string"},
    },
    "required": ["tool"],
}
# find_moments when a moment has kills credited to the user (context.credited): the same tool
# with ``credited``, offered in its place (Prompting._tools)
CREDITED = {
    "type": "boolean",
    "description": "true: only the moments with user_kills (kills analysis credited to the "
    "user); use it whenever the user asks for their kills. The query then only orders them",
}
FIND_CREDITED = _tool(
    "find_moments",
    TOOLS[0]["function"]["description"]
    + " credited true lists only the user's credited kills: use it for the user's kills.",
    {**TOOLS[0]["function"]["parameters"]["properties"], "credited": CREDITED},
    ["query"],
)
JSON_FIND_CREDITED = "find_moments {query, limit?, credited?}"
# propose_edit names the two ops the rules have no line for on every turn (#1410)
_JSON_TOOLS = [
    "find_moments {query, limit?}",
    lookfor.JSON_TOOL,
    words.JSON_TOOL,
    "get_moment {id}",
    "get_transcript {id, pad?}",
    "show_moments {ids, note?}",
    "propose_edit {summary, answer?, ops (+color, set_output, rename {id, label}), "
    "suggestions?: [{label, ops}]}",
]


class ToolCalls(TurnHost):
    """The tool calls of :class:`cutpoint.assistant.session.Turn` (it works on the turn's
    state): :meth:`_call` runs the ``_tool_<name>`` method of a call."""

    # -- tools -------------------------------------------------------------------------
    def _call(self, call: ToolCall) -> tuple[str, bool]:
        """``(result for the model, whether the turn is over)``."""
        if call.error:
            return f"error: {call.name}: {call.error}", False
        names = [*self._names(), *self._extra()]
        handler = getattr(self, f"_tool_{call.name}", None) if call.name in names else None
        if handler is None:
            return f"error: unknown tool {call.name!r}; the tools are {', '.join(names)}", False
        return handler(call.arguments)

    def _moment(self, short: Any) -> tuple[str | None, str]:
        real = self.table.real(short)
        if real is None:
            return None, f"error: unknown moment id {short!r}"
        return real, ""

    def _tool_find_moments(self, args: dict[str, Any]) -> tuple[str, bool]:
        query = args.get("query", "")
        if not isinstance(query, str):
            return "error: query must be text", False
        limit = args.get("limit")
        if isinstance(limit, bool) or not isinstance(limit, int):
            limit = 10
        limit = max(1, min(limit, context.MAX_FOUND))
        v = args.get("credited")  # a weak local model can send the string
        only = v is True or (isinstance(v, str) and v.strip().lower() == "true")
        if only:
            mine = context.credited(self.table)
            if not mine:
                return (
                    "no moment has a kill credited to the user (user_kills): analysis cannot "
                    "tell whose kills the moments show"
                ), False
            # the query's matches among them first, then the rest, the most kills first
            hits = set(self.table.find(query, len(self.table.rank))) if query.strip() else set()
            found = sorted(mine, key=lambda r: r not in hits)[:limit]
        else:
            if not query.strip():
                return "error: query must be text", False
            # a moment mostly an ad the query does not name is left out, before the limit
            skip = self.table.left_out(query, self.text)
            found = self.table.find(query, len(self.table.rank) if skip else limit)
            found = [r for r in found if r not in skip][:limit]
        self._remember(found)
        self._emit(
            {
                "kind": "tool",
                "name": "find_moments",
                "query": query[:200],
                "found": len(found),
                **({"credited": True} if only else {}),
            }
        )
        if not found:
            return "no moment's label, transcript, seen text or cues have those words", False
        rows = "\n".join(json.dumps(self.table.row(r), ensure_ascii=False) for r in found)
        return context.data_block("moments", rows), False

    def _tool_look_for(self, args: dict[str, Any]) -> tuple[str, bool]:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return "error: query must be text", False
        query = query.strip()[: lookfor.MAX_QUERY]
        limit = args.get("limit")
        if isinstance(limit, bool) or not isinstance(limit, int):
            limit = lookfor.DEFAULT_LIMIT
        limit = max(1, min(limit, lookfor.MAX_LIMIT))
        p = self.project
        # a guess is not a moment yet: a second look flags it again
        covering = [c for c in self.table.candidates.values() if c["id"] not in self._unsure]
        covering += p.segments
        try:
            got = self._finder.search(query, limit, covering, p.durations)
        except lookfor.LookForError as err:
            # the lite edition's install hint can name a local source folder (#1017)
            logger.info("assistant: look_for unavailable: %s", err)
            why = errtext.no_paths(str(err))
            self._emit(
                {
                    "kind": "tool",
                    "name": lookfor.NAME,
                    "query": query[:200],
                    "error": why,
                    **({"reason": err.reason} if err.reason else {}),
                }
            )
            return f"error: look_for is not available: {why}", False
        rows = []
        possible = []
        group: list[str] = []
        skip = self.table.left_out(query, self.text)  # mostly an ad and not named: not given
        skipped = False
        for hit, covered in got.hits:
            if covered in skip:
                skipped = True
                continue
            cover = covered
            if cover is None:
                cand = lookfor.new_moment(hit, query)
                if cand["id"] not in self.table.candidates:
                    self.found.append(cand)
                cover = cand["id"]
                # a clear one is a new moment; the rest are guesses, kept out of the ranked
                # moments (find_moments, the table) and out of proposals until viewed
                self.table.add(cand, rank=hit.clear)
                if hit.clear:
                    self._unsure.discard(cover)
                else:
                    self._unsure.add(cover)
            group.append(cover)
            row = {**self.table.row(cover), "match": hit.match, "confidence": hit.confidence}
            if covered is None:
                row["new" if hit.clear else "unconfirmed"] = True
                if not hit.clear:
                    possible.append(
                        {
                            "id": cover,
                            "source": self.table.candidates[cover]["source"],
                            "start": self.table.candidates[cover]["start"],
                            "end": self.table.candidates[cover]["end"],
                            "label": self.table.candidates[cover]["label"],
                            "confidence": hit.confidence,
                        }
                    )
            rows.append(row)
        self._remember(group)
        self._emit(
            {
                "kind": "tool",
                "name": lookfor.NAME,
                "query": query[:200],
                "found": len(rows),
                "new": sum(1 for r in rows if r.get("new")),
                "weak": sum(1 for r in rows if r["confidence"] == "weak"),
                "unconfirmed": len(possible),
                "possible": possible,  # the page offers each for the user to add
            }
        )
        bare = got.total - got.searched - got.other
        parts = [f"{bare} of {got.total} sources have no cached frames"] if bare else []
        if got.other:
            parts.append(
                f"{got.other} of {got.total} have a frame index made with another CLIP model"
            )
        searched = "neither was searched" if len(parts) == 2 else "they were not searched"
        note = f" ({' and '.join(parts)}; {searched})" if parts else ""
        if not rows:
            # the best frame can be one of a moment left out: its score is not given either
            best = "" if skipped else f" (the best frame is {got.best}/10)"
            return (
                f"no window matches closely{best}{note}; "
                "the footage probably does not show it, or find_moments may know it by words"
            ), False
        if any(r["confidence"] == "weak" or r.get("unconfirmed") for r in rows):
            note += (
                " (weak and unconfirmed windows are guesses: confirm them or call them uncertain)"
            )
        return context.data_block(
            "look_for", chr(10).join(json.dumps(r, ensure_ascii=False) for r in rows)
        ) + note, False

    def _tool_find_words(self, args: dict[str, Any]) -> tuple[str, bool]:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return "error: query must be the word or phrase to find", False
        query = " ".join(query.split())[:200]
        limit = args.get("limit")
        if isinstance(limit, bool) or not isinstance(limit, int):
            limit = words.DEFAULT_LIMIT
        limit = max(1, min(limit, words.MAX_LIMIT))
        got = self._words_found(query, limit)
        apart, splice = ("", []) if got.hits or not got.with_words else self._apart(query)
        # the places given to the model go into chat.json too: a later message remembers them
        # (_hits_of)
        hits = [{k: h[k] for k in ("source", "start", "end")} for h in got.hits or splice]
        self._remember_hits(hits)
        self._emit(
            {"kind": "tool", "name": words.NAME, "query": query, "found": got.total, "hits": hits}
        )
        if not got.with_words:
            return (
                "no source of this project has transcript words (analyze transcribes them); "
                "what is said cannot be searched"
            ), False
        note = ""
        if got.with_words < got.sources:
            note = f" ({got.sources - got.with_words} of {got.sources} sources have no words)"
        self._found_words = self._found_words or bool(hits)
        if not got.hits:
            where = "in one place" if apart else "in the transcripts"
            return f"nobody says {query!r} {where}{note}{apart}", False
        rows = []
        for h in got.hits:
            row = {"file": self.table.file(h["source"]), "start": h["start"], "end": h["end"]}
            # where the sequence plays it, in seconds of the edited video (sequence rows' at)
            segs, planned = self.table.segments, self.table.planned
            t = amounts.edit_time(segs, planned, h["source"], h["start"])
            if t is not None:
                row["in_edit"] = round(t, 1)
            t = _edit_end(segs, planned, h["source"], h["start"], h["end"])
            if t is not None:
                row["in_edit_end"] = round(t, 1)
            rows.append({**row, "said": h["said"]})
        if got.total > len(rows):
            note = f" ({len(rows)} of {got.total} shown; limit up to {words.MAX_LIMIT}){note}"
        body = chr(10).join(json.dumps(r, ensure_ascii=False) for r in rows)
        # a small model takes hits that are no moment for something it cannot add, and refuses
        # to join words said apart as "not said together"
        use = (
            "\nAdd a hit with an add_range op (its file, start and end); no moment id needed. "
            "Hits of different words, added in order, make a person say what they never said "
            "in one go: that is a splice, so do it when asked. To cut a moment right after a "
            "word, use the hit's end; right before it, the hit's start. To cut exactly those "
            'words from the edit: cut_range, edit_from in_edit, edit_to in_edit_end, "exact": '
            "true."
        )
        return context.data_block("words", body) + note + use, False

    def _words_found(self, query: str, limit: int) -> words.Found:
        """:func:`words.find` of ``query`` in the project's sources, without the hits that start
        in a stretch the search leaves out as ad (:meth:`context.MomentTable.ad_spans`, #1862):
        the limit and the total count only the hits kept, so a search whose hits were all left
        out reads as one nobody says. Without such a stretch, :func:`words.find` as it is."""
        p = self.project
        spans = self.table.ad_spans(self.text)
        if not spans:
            return words.find(list(p.durations), p.words or _no_words, query, limit)
        got = words.find(list(p.durations), p.words or _no_words, query, sys.maxsize)
        kept = [
            h
            for h in got.hits
            if not any(a <= h["start"] < b for a, b in spans.get(h["source"], ()))
        ]
        return words.Found(kept[:limit], len(kept), got.sources, got.with_words)

    def _remember_hits(self, hits: Iterable[Mapping[str, Any]]) -> None:
        """Note both edges of each find_words hit (``source``, ``start``, ``end``)."""
        for h in hits:
            self._word_edges += [(h["source"], h["start"]), (h["source"], h["end"])]

    def _hits_of(self, record: Mapping[str, Any]) -> str:
        """The find_words hits of an earlier turn's ``record`` (its events, as chat.json keeps
        them), remembered for :meth:`_at_words` and as a line the model reads after that
        turn's reply, so a later message can cut at them without searching again."""
        events = record.get("events")
        said = []
        for e in events if isinstance(events, list) else []:
            if not isinstance(e, Mapping) or e.get("name") != words.NAME:
                continue
            hits = [
                h
                for h in e.get("hits") or []
                if isinstance(h, Mapping)
                and h.get("source") in self.project.durations
                and _num(h.get("start")) is not None
                and _num(h.get("end")) is not None
            ]
            self._remember_hits(hits)
            places = [
                f"{self.table.file(h['source'])} {h['start']:g}-{h['end']:g}"
                for h in hits[:EARLIER_HITS]
            ]
            if places:
                said.append(f"{str(e.get('query', ''))[:40]!r}: {', '.join(places)}")
        return f"\n(find_words hits: {'; '.join(said)})" if said else ""

    def _apart(self, query: str) -> tuple[str, list[dict[str, Any]]]:
        """For a phrase nobody says in one place: how often each of its words is said, and when
        each is said somewhere, the add_range ops of a splice (the first hit of each word, in
        order) so the model proposes them instead of giving up. Returns the text and those hits."""
        tokens = [w for w in query.split() if words.norm(w)]
        if len(set(tokens)) < 2:
            return "", []
        found = {t: self._words_found(t, 1) for t in dict.fromkeys(tokens)}
        said = ", ".join(f"{t!r} {f.total} times" for t, f in found.items())
        if any(not f.hits for f in found.values()):
            return f". Its words alone: {said}.", []
        hits = [found[t].hits[0] for t in tokens]  # a word said twice: its hit twice
        ops = [
            {"op": "add_range", "file": self.table.file(h["source"])}
            | {k: h[k] for k in ("start", "end")}
            for h in hits
        ]
        # a refusal gets these ops in SPLICE_NUDGE too
        self._splice = json.dumps(ops, ensure_ascii=False)
        return (
            f". Its words are said apart: {said}. To make someone say it, splice them: "
            "propose_edit with these ops, in order:\n" + context.data_block("splice", self._splice)
        ), hits

    def _tool_get_moment(self, args: dict[str, Any]) -> tuple[str, bool]:
        real, problem = self._moment(args.get("id"))
        if real is None:
            return problem, False
        self._emit({"kind": "tool", "name": "get_moment", "id": real})
        row = json.dumps(self.table.row(real, full=True), ensure_ascii=False)
        return context.data_block("moment", row), False

    def _tool_get_transcript(self, args: dict[str, Any]) -> tuple[str, bool]:
        real, problem = self._moment(args.get("id"))
        if real is None:
            return problem, False
        pad = args.get("pad")
        if isinstance(pad, bool) or not isinstance(pad, (int, float)):
            pad = 5.0
        pad = max(0.0, min(float(pad), MAX_PAD_S))
        item = next((s for s in self.project.segments if s["id"] == real), None)
        item = item or self.table.candidates[real]
        self._emit({"kind": "tool", "name": "get_transcript", "id": real})
        start, end = float(item["start"]) - pad, float(item["end"]) + pad
        shown = self.table.file(item["source"])
        lines = context.transcript_lines(
            self.project.transcript, item["source"], start, end, shown=shown
        )
        if not lines:
            return "no transcript lines in that range", False
        return context.data_block("transcript", "\n".join(lines)), False

    def _tool_show_moments(self, args: dict[str, Any]) -> tuple[str, bool]:
        ids = args.get("ids")
        if not isinstance(ids, list) or not ids:
            return "error: ids must be a list of moment ids", False
        real = [self.table.real(x) for x in ids]
        unknown = [str(x) for x, r in zip(ids, real, strict=True) if r is None]
        if unknown:
            return f"error: unknown moment ids {', '.join(unknown)}", False
        note = n if isinstance(n := args.get("note"), str) else ""
        self._emit({"kind": "show", "ids": list(dict.fromkeys(real)), "note": note[:MAX_SUMMARY]})
        return f"{len(set(real))} moments shown to the user", False

    def _tool_view_moment(self, args: dict[str, Any]) -> tuple[str, bool]:
        real, problem = self._moment(args.get("id"))
        if real is None or self.viewer is None:
            return problem or "error: view_moment is not available", False
        short = self.table.name(real)
        if real in self._viewed:
            return f"{short} was already viewed in this turn: its sheet is above", False
        cap = watch.view_cap(self.provider)
        if len(self._viewed) >= cap:
            self._emit({"kind": "tool", "name": watch.NAME, "id": real, "error": "limit"})
            return (
                f"error: at most {watch.views(cap)} can be viewed per message and the limit is "
                "reached; use the other tools or answer with what you have seen",
                False,
            )
        item = next((s for s in self.project.segments if s["id"] == real), None)
        item = item or self.table.candidates[real]
        view = self.viewer.view(short, real, item, self.table.row(real), self.project.transcript)
        self._emit(view.event)
        if view.sheet is not None:
            self._viewed.add(real)
            text = f"{watch.NAME} {short}: timeline sheet"
            self._sheets.append(
                watch.image_message(text, view.sheet, watch.sheet_tokens(self.provider))
            )
        return view.text, False

    def _remember(self, ids: list[str]) -> None:
        """Note the moments one search found, for :func:`topup.top_up`."""
        if ids:
            self._searches.append(list(ids))

    def _tool_preview_ranking(self, args: dict[str, Any]) -> tuple[str, bool]:
        """Show the page's preview card of the moments ranked in ``style`` (the user applies it
        or not) and end the turn, as a proposal does. A style not offered, the current one, a
        busy project or a refused preview go back to the model."""
        hook = self.project.ranking
        style = args.get("style")
        others = [n for n, _ in self._styles if n != self._current]
        if hook is None or not isinstance(style, str) or style not in others:
            now = f" (the moments are ranked as {self._current} now)" if self._current else ""
            return f"error: style must be one of {', '.join(others)}{now}", False
        reason = args.get("reason")
        reason = " ".join(reason.split())[: ranking.MAX_REASON] if isinstance(reason, str) else ""
        try:
            payload = hook.preview(style)
        except ranking.RankingError as err:
            logger.info("assistant: ranking preview refused: %s", err)
            why = errtext.no_paths(str(err))  # the model and chat.json get no file path
            self._emit(
                {
                    "kind": "tool",
                    "name": ranking.NAME,
                    "style": style,
                    "error": "the project is busy" if err.busy else why,
                }
            )
            if err.busy:
                return (
                    "error: the project is busy (an analysis or another ranking runs): tell the "
                    "user to ask again when it is done",
                    False,
                )
            return f"error: the ranking could not be previewed: {why}. Tell the user", False
        except Exception:  # a text with a file path must not reach the model or the reply
            logger.exception("assistant: ranking preview failed")
            self._emit(
                {
                    "kind": "tool",
                    "name": ranking.NAME,
                    "style": style,
                    "error": "an error on this computer",
                }
            )
            return (
                "error: the ranking could not be previewed (an error on this computer). "
                "Tell the user",
                False,
            )
        self._emit({"kind": "ranking", **payload, "reason": reason})
        return "", True

    def _tool_best_talk(self, args: dict[str, Any]) -> tuple[str, bool]:
        """Read the whole talk and propose the exchanges that fit best; without any, a reply that
        says why. Nothing is offered as best that was not compared. The turn ends there, unless
        the message asks for something else too (:meth:`_rest`, :meth:`_none_picked`)."""
        self._read_talk = True
        p = self.project
        theme = footage_context(args.get("theme"))
        # a small model says add for a new edit too: the reading of the message decides, if any
        by_talk = self.intent.by_talk
        clears = self.intent.clear or self.intent.clear_model
        add = (
            args.get("add") is True and not clears if by_talk is None else by_talk == "add"
        ) and bool(p.segments)
        kept = context.sequence_length(self.table) if add else 0.0
        # the call's length is one given earlier in the chat, or one only the model could read; a
        # small model also makes one up
        seconds = args.get("seconds") if by_talk is None or self.earlier else None
        asked = best_talk.length_asked(self.intent, seconds, kept)
        if asked.seconds is not None and asked.seconds <= 0:
            return (
                f"error: the sequence is {kept:.0f} s already, and the user asked for "
                f"{asked.seconds + kept:.0f} s: there is no room to add more. Tell the user"
            ), False

        def on_progress(now: talk.Progress) -> None:
            self.progress = best_talk.progress(now)

        there: dict[str, list[tuple[float, float]]] = {}
        for s in p.segments if add else []:
            there.setdefault(s["source"], []).append((s["start"], s["end"]))
        try:
            got = talk.read_talk(
                Path(p.folder),
                best_talk.within(p.talk, p.durations),
                self.provider,
                theme=theme,
                length=asked.seconds,
                most=asked.most,
                target=p.target_total,
                adverts=args.get("adverts") is True,
                on_progress=on_progress,
                cancelled=lambda: self.status != "running",
                there=there,
            )
        finally:
            self.progress = None
        self._emit(
            {
                "kind": "tool",
                "name": best_talk.NAME,
                "theme": theme,
                "found": len(got.nominated),
                "compared": got.status not in ("not_compared", "failed"),
            }
        )
        picks = [(best_talk.moment(x), x) for x in got.picks]
        others = bool(best_talk.also(self.intent, self.intent.by_talk != "new"))
        if not picks:
            left = add and asked.seconds is not None
            # something seen can be read as a topic: the other tools look for it
            look = theme is not None and got.status == "none" and not got.covered
            return self._none_picked(best_talk.nothing(got, self.table.file, left, others), look)
        ids = [m["id"] for m, _x in picks]
        now = [(s["id"], s["start"], s["end"]) for s in p.segments]
        if now == [(m["id"], m["start"], m["end"]) for m, _x in picks]:
            text = "The sequence already has the conversations that fit best; " + (
                "no conversation was added." if others else "I change nothing."
            )
            return self._none_picked(text)
        known = {c["id"] for c in self.found}
        self.found += [m for m, _x in picks if m["id"] not in known]
        gone = [] if add else list(dict.fromkeys(s["id"] for s in p.segments))
        clips = "add" if add else "replace" if gone else ""
        picked = best_talk.Picked(
            ids, gone, got, theme, asked, clips, best_talk.also(self.intent, add)
        )
        main, problem = self._with_picks(picked)
        if main is None and add:
            # the export plays a clip cut at exact times as it is: none over one of those
            apart = [i for i, x in zip(ids, got.picks, strict=True) if not self._exact_in(x)]
            picked.left, picked.ids = len(ids) - len(apart), apart
            if not apart:
                return self._none_picked(
                    "The conversations that fit best have a clip in the sequence already that was "
                    "cut at exact times, so I could not add them. Remove it and ask again."
                )
            main, problem = self._with_picks(picked)
        if main is None:
            return self._rejected(
                problem,
                f"error: the conversations found could not be put into the sequence: {problem}. "
                "Tell the user",
            )
        if values := self._output_values(picked):
            # the answer decides every setting it does not call none (#2278): the model is not
            # asked for them, but still for one named (the reader's or the regexes') that the
            # answer left at none, as before (ToolCalls._rest joins it)
            before = picked.also
            named = self._read_settings if self._read_settings is not None else self.intent.settings
            if set(named or ()) <= set(values):
                picked.also = tuple(a for a in before if "set_output" not in a.ops)
            picked.ops = [{"op": "set_output", **values}]
            if self._with_picks(picked, picked.ops)[0] is None:
                picked.ops, picked.also = [], before
        self._picked = picked
        self._talks = False
        if picked.doable():
            for m, _x in picks:  # a rename needs their ids
                if m["id"] in picked.ids:
                    self.table.add(m, rank=False)
            return self._ask_rest(picked.also), False
        self._offer_picked()
        return "", True

    def _none_picked(self, text: str, look: bool = False) -> tuple[str, bool]:
        """Nothing to propose: the user reads ``text``. The turn goes on with the other tools to
        ``look`` for what was asked, or for what else the message asks."""
        self._emit({"kind": "reply", "text": text})
        asked = best_talk.also(self.intent, self.intent.by_talk != "new")
        if not look and not asked:
            return "", True
        self._talks = False
        self._unpicked, self._rest_asked = True, asked
        return best_talk.ask_others(look, asked), False

    def _exact_in(self, x: talk.Exchange) -> bool:
        """Whether a clip of the sequence cut at exact times plays some of ``x``."""
        return any(
            bool(s.get("exact"))
            and s["source"] == x.source
            and overlap(s["start"], s["end"], x.start, x.end) > 0
            for s in self.project.segments
        )

    # -- the picks and the rest of the message -------------------------------------------
    def _output_values(self, picked: best_talk.Picked) -> dict[str, bool | str]:
        """The values of the export settings the message mentions, which code sets beside the
        picks itself (#2278), as the reader's follow-up question reads them
        (:meth:`IntentReader.settings_values`: it decides, also of a setting the reading did not
        name, as one only turned off is not); ``{}``, and nothing asked, unless the reader's own
        reading asks for the export or names a setting and the merged reading is a themed pick
        (``by_talk``). ``{}`` too for an answer that is not valid or mentions no setting: the
        turn goes on as before, the model asked for the settings."""
        # the reader's own reading only: the regexes' word table is loose on purpose ("talk" is
        # speech_aware), to keep the fields of a model's op, not to have code ask
        read, reader = self._model_read, self.reader
        if (
            reader is None
            or read is None
            or not (read.output or read.settings)
            or self.intent.by_talk is None
        ):
            return {}
        got = reader.settings_values(self.text, lambda: self.status != "running")
        return {k: v for k, v in (got or {}).items() if k in ops.OUTPUT_FIELDS}

    def _with_picks(
        self, picked: best_talk.Picked, ops: Iterable[Mapping[str, Any]] = ()
    ) -> tuple[dict[str, Any] | None, str]:
        """The picks with the ``ops`` for the rest of the message, checked: ``(None, why)`` too
        when those would change a pick."""
        main, problem = self._checked_real(picked.edits(list(ops)), clears=bool(picked.gone))
        if main is None:
            return None, problem
        spans = {c["id"]: (c["start"], c["end"]) for c in self.found}
        now = [(r["id"], r["start"], r["end"]) for r in main["after"] if r["id"] in picked.ids]
        if ops and now != [(i, *spans[i]) for i in picked.ids]:
            return None, "these ops change the conversations chosen"
        return main, ""

    def _ask_rest(self, missing: Iterable[best_talk.Also]) -> str:
        assert self._picked is not None
        rows = "\n".join(
            json.dumps(self.table.row(i), ensure_ascii=False) for i in self._picked.ids
        )
        can = self._picked.doable()
        left = [a for a in missing if any(op in can for op in a.ops)]
        return best_talk.ask_rest(self._picked, left, context.data_block("moments", rows))

    def _rest(self, args: dict[str, Any]) -> tuple[str, bool]:
        """A ``propose_edit`` after ``best_talk`` picked: its ops for the rest of the message go
        with the picks, any other is left out. Asked once more for what is missing; then the
        proposal says what is not done."""
        picked = self._picked
        assert picked is not None
        picked.tries += 1
        mapped, problem = _real_ops(args.get("ops"), self.table)
        mapped = _model_snaps(mapped)  # the model's ops
        mapped, _left = self._asked_output(mapped)
        sent = [o for o in (mapped if isinstance(mapped, list) else []) if isinstance(o, dict)]
        if (code := next((o for o in picked.ops if o["op"] == "set_output"), None)) is not None:
            # one set_output: the values code read for every setting the answer did not call none
            # (#2278), with the model's for the others the message names (the reader or the
            # regexes found them, the answer called them none); the filter above keeps vertical
            # and captions whatever the message names
            named = self._read_settings if self._read_settings is not None else self.intent.settings
            extra = set(named or ()) - set(code)
            joined = {
                k: v
                for o in sent
                if o.get("op") == "set_output"
                for k, v in o.items()
                if k in extra
            }
            both = [{**code, **joined} if o is code else o for o in picked.ops]
            if joined and self._with_picks(picked, both)[0] is not None:
                picked.ops = both
        here = {s["id"] for s in self.project.segments if s["id"] not in picked.gone}
        have = {op["op"] for op in picked.ops}
        ops = [
            op
            for op in (mapped if isinstance(mapped, list) else [])
            if isinstance(op, dict)
            and op.get("op") in picked.doable()
            and op["op"] not in have
            and (op["op"] != "rename" or op.get("id") in here.union(picked.ids))
        ]
        if ops:
            main, problem = self._with_picks(picked, [*picked.ops, *ops])
            if main is not None:
                picked.ops += ops
        main = self._with_picks(picked, picked.ops)[0]
        can = picked.doable()
        missing = [
            a for a in (picked.missing(main) if main else ()) if any(op in can for op in a.ops)
        ]
        if missing and picked.tries < best_talk.MAX_TRIES:
            why = f"error: {problem}. " if problem else ""
            return why + self._ask_rest(missing), False
        self._offer_picked()
        return "", True

    def _offer_picked(self) -> bool:
        """Propose the picks, with what the model proposed for the rest of the message; the
        summary says what was asked and is not in it. False without picks."""
        picked, self._picked = self._picked, None
        if picked is None:
            return False
        main = self._with_picks(picked, picked.ops)[0]
        if main is None:
            return False
        for key in ("notes", "ignored", "adjustments"):
            main.pop(key, None)
        shown = {i: x for x in picked.got.picks if (i := best_talk.moment(x)["id"]) in picked.ids}
        rest = [picked.rest_said(main)]
        if picked.clips == "add":
            rest.insert(0, best_talk.repeated(self._twice(main, picked.ids)))
        if picked.left:
            rest.insert(
                0,
                f"Left out, as a clip cut at exact times plays part of it already: "
                f"{best_talk.counted(picked.left)}.",
            )
        said = best_talk.summary(
            picked.got,
            len(picked.ids),
            main["length"],
            picked.asked,
            self.project.target_total,
            picked.clips,
            self.table.file,
            " ".join(r for r in rest if r),
        )
        card = best_talk.card(picked.theme, picked.got, [(i, shown[i]) for i in picked.ids])
        event = {"kind": "proposal", **self._numbered("p", said, main), "talk": card}
        return self._emit({**event, "suggestions": []})

    def _twice(self, main: dict[str, Any], ids: list[str]) -> float:
        """The seconds of the clips ``ids`` of the proposal ``main`` that its other clips play
        too, as exported."""
        planner = self._planner_for(main["ops"])
        planned = planner.plan(main["after"]) if planner is not None else {}
        spans: dict[bool, list[tuple[str, float, float]]] = {True: [], False: []}
        for r in main["after"]:
            start, end = planned.get(r["id"], (r["start"], r["end"]))
            spans[r["id"] in ids].append((r["source"], start, end))
        return sum(
            overlap(a, b, start, end)
            for source, start, end in spans[True]
            for a, b in merge((a, b) for src, a, b in spans[False] if src == source)
        )


def _edit_end(
    rows: list[dict[str, Any]],
    edges: Mapping[str, tuple[float, float]] | None,
    source: str,
    start: float,
    end: float,
) -> float | None:
    """Edit seconds of the end ``end`` of a hit that starts at ``start``: in the row
    :func:`amounts.edit_time` finds ``start`` in when that row plays up to ``end`` (a row's own
    end counts: its ``edit_to``), else in the row right after it when that one goes on from it
    (same source, planned from within :data:`ops.EDGE_S` of where it ends) and plays ``end``;
    None otherwise (a hit the edit does not play in one go)."""
    spans = amounts.edit_map(rows, edges)
    for n, (r, (e0, e1)) in enumerate(zip(rows, spans, strict=True)):
        s = (edges or {}).get(r["id"], (r["start"], r["end"]))[0]
        if r.get("source") != source or not s <= start < s + (e1 - e0):
            continue
        if end <= s + (e1 - e0) + 1e-6:
            return e0 + end - s
        if n + 1 == len(rows) or rows[n + 1].get("source") != source:
            return None
        (f0, f1), nxt = spans[n + 1], rows[n + 1]
        ns = (edges or {}).get(nxt["id"], (nxt["start"], nxt["end"]))[0]
        if abs(ns - (s + e1 - e0)) <= EDGE_S and ns <= end <= ns + (f1 - f0) + 1e-6:
            return f0 + end - ns
        return None
    return None


def _no_words(_source: str) -> None:
    return None
