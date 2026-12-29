"""AI Chat range ops (#1354): edit time on planned lengths, cuts kept out of utterances,
dialogue stretches and events (:mod:`cutpoint.assistant.amounts`), ``cut_range``,
``keep_range`` and ``shorten`` through ``apply_ops`` and a turn, the cut-time rule and
suggestion of a turn, and a seeded property test over every op kind.

The words and events are invented; :class:`PurePlanner` plans them with the export's own pure
functions.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from assistant_helpers import CANDS, SEQ, A, B, FakeProvider, call, durations, project, run
from conftest import needs_ffmpeg, write
from cutpoint import sequence, sources
from cutpoint.assistant import amounts, context, edges, intent, ops, prompting, proposing, session
from cutpoint.assistant.amounts import WORD_EDGE_S
from cutpoint.assistant.intent_reader import EMPTY, INTENT_VERSION, IntentReader
from cutpoint.assistant.proposing import MAX_EDGE_LINES, MAX_SUMMARY, MIN_MODEL_TEXT, Proposing
from cutpoint.assistant.providers import Reply
from cutpoint.boundaries import EPS, FORWARD_INTO_PICK_S, Span, SpeechMap, SpeechSettings
from cutpoint.boundaries import fit_end as fit_end
from cutpoint.boundaries import fit_start as fit_start
from cutpoint.events.report import is_dialogue
from cutpoint.events.tails import EventTailSettings, event_tail, is_payoff, payoff_span
from cutpoint.tail import TailSettings, smart_tail

SPEECH = SpeechSettings()


def said(start: float, *lengths: float, gap: float = 0.1) -> list[dict[str, Any]]:
    """Invented words from ``start``, one per length, ``gap`` apart; the last ends a sentence."""
    out, t = [], start
    for i, n in enumerate(lengths):
        out.append({"word": f" w{i}" + "." * (i == len(lengths) - 1), "start": t, "end": t + n})
        t += n + gap
    return out


class PurePlanner:
    """Stands in for :class:`edges.EdgePlanner`: smart tail on silence, event tail, then the
    speech-aware start and end, over invented ``words`` and ``events`` per source."""

    timing = edges.Timing()

    def __init__(self, words: dict[str, list], events: dict[str, list], length: float = 100.0):
        self.said, self.events, self.length = words, events, length
        # by the words and events they come from, as EdgePlanner's memo keeps them (F12)
        self._maps: dict[tuple, SpeechMap | None] = {}
        self._tails: dict[tuple, float] = {}

    def words(self, source: str) -> list[dict[str, Any]]:
        return list(self.said.get(source) or [])

    def _said(self, source: str) -> tuple:
        return tuple((x["start"], x["end"], x["word"]) for x in self.said.get(source) or [])

    def _map(self, source: str) -> SpeechMap | None:
        key = self._said(source)
        if key not in self._maps:
            spans = [Span(s, e, frozenset({"word"}), w) for s, e, w in key]
            self._maps[key] = SpeechMap(spans, SPEECH) if spans else None
        return self._maps[key]

    def _tail(self, source: str, start: float, end: float) -> float:
        key = (self._said(source), repr(self.events.get(source)), start, end, self.length)
        if key not in self._tails:
            w, evs = self.said.get(source), self.events.get(source)
            end = smart_tail(start, end, w, silence, TailSettings(), self.length).end
            self._tails[key] = event_tail(start, end, w, evs, EventTailSettings(), 1e9)[0]
        return self._tails[key]

    def unreadable(self, _source: str) -> bool:
        return False

    def plan(self, rows, **_kw):
        out = {}
        for r in rows:
            start, end, src = r["start"], r["end"], r["source"]
            if not r.get("exact"):
                smap = self._map(src)
                # a sticky edge stays where it is: no tail, no speech move (#1467, #1488)
                if not r.get("sticky_end"):
                    end = self._tail(src, start, end)
                hi = max(start, start + FORWARD_INTO_PICK_S)
                if not r.get("sticky_start"):
                    start = fit_start(start, smap, SPEECH, lo=0.0, hi=hi).new
                if not r.get("sticky_end"):
                    end = fit_end(end, smap, SPEECH, lo=start + 1.0, hi=self.length).new
            out[r["id"]] = (round(start, 3), round(end, 3))
        return out

    def sounds(self, _source=None):
        return []

    def protected(self, source: str) -> list[tuple[float, float, str]]:
        smap, settings = self._map(source), EventTailSettings()
        spans = [(c.start, c.end, "utterance") for c in (smap.chains if smap else [])]
        for e in self.events.get(source) or []:
            if is_dialogue(e):
                spans.append((e["start"], e["end"], "dialogue"))
            elif is_payoff(e, settings):
                spans.append((e["start"], payoff_span(e, settings)[1], "event"))
        return sorted(spans)

    def phrase_end(self, source: str, t: float) -> float:
        chain = (smap := self._map(source)) and smap.chain_at(t)
        return chain.end + SPEECH.breath if chain else t


def silence(t0: float, t1: float) -> tuple[np.ndarray, float]:
    return np.zeros(int((t1 - t0) * 16000) + 1600, np.float32), t0


# -- amounts --------------------------------------------------------------------------------------


def test_edit_time_runs_on_planned_lengths_and_a_dropped_row_counts_0_s() -> None:
    rows = [{"id": "a", "start": 0, "end": 10}, {"id": "b", "start": 5, "end": 9}, *SEQ[2:]]
    planned = {"a": (0.0, 12.0), "b": (5.0, 5.0)}  # b: inside another clip, the export drops it
    assert amounts.edit_map(rows, planned) == [(0.0, 12.0), (12.0, 12.0), (12.0, 22.0)]
    assert amounts.tolerance(10) == 0.5 and amounts.tolerance(300) == pytest.approx(9.0)


def test_a_cut_leaves_a_span_by_its_nearer_side_within_the_bound_or_onto_a_found_word() -> None:
    guards = amounts.guards([(10.0, 14.0, "dialogue"), (14.2, 20.0, "event"), (40, 41, "x")])
    assert guards[0] == (10.0 - SPEECH.lead_breath, 20.0 + SPEECH.breath, ("dialogue", "event"))
    near_start = amounts.snap(11.0, guards)
    assert near_start.t == pytest.approx(9.85) and near_start.other is None  # 9.4 s: too far
    assert amounts.snap(19.0, guards).t == pytest.approx(20.4)
    assert amounts.snap(30.0, guards) == amounts.Cut(30.0, 30.0)
    assert amounts.snap(11.0, guards, [11.08]) == amounts.Cut(11.0, 11.08, exact=True)
    short = amounts.guards([(50.0, 54.0, "event")])
    assert amounts.snap(52.0, short).other == pytest.approx(54.4)  # both sides within 3 s
    # deep inside a long span no side is within the bound: the nearest sentence end in it
    talk = amounts.Talk.of(said(12.0, 0.4, 0.4) + said(13.0, 0.3, 0.3, 0.3))
    deep = amounts.snap(13.5, guards, talk=talk)
    assert (deep.t, deep.kinds, deep.why) == (pytest.approx(12.95), (), "to end a sentence")
    assert amounts.snap(14.5, guards).t == pytest.approx(14.5)  # no words known: it stays


def test_a_cut_in_speech_goes_to_the_nearest_sentence_end_within_3_s_else_between_words() -> None:
    # continuous speech: words touch or are 0.05 s apart, sentences end every 2 s
    words = [
        {"word": f" w{i}" + "." * (i % 5 == 4), "start": 10 + 0.4 * i, "end": 10.35 + 0.4 * i}
        for i in range(50)
    ]
    talk = amounts.Talk.of(words)
    assert sum(ends for _a, _b, ends in talk.gaps) == 9 + 2  # + the silence on either side
    cut = amounts.snap(15.1, [], talk=talk)  # in w12; "w14." ends at 15.95, w15 starts at 16
    assert (cut.t, cut.why) == (pytest.approx(15.975), "to end a sentence")
    assert amounts.snap(15.975, [], talk=talk) == amounts.Cut(15.975, 15.975)  # already there
    gappy = amounts.Talk.of(said(40.0, *[0.3] * 30, gap=0.0))  # one 9 s sentence, words touch
    mid = amounts.snap(44.1, [], talk=gappy)
    assert (mid.t, mid.why) == (pytest.approx(44.2), "at a pause between words")
    assert not gappy.in_word(mid.t) and gappy.in_word(44.1)
    assert amounts.snap(44.2, [], talk=gappy) == amounts.Cut(44.2, 44.2)  # between two words
    # a dialogue stretch beside the speech: its side, moved off a word of the speech beyond
    side = amounts.snap(15.1, amounts.guards([(14.0, 15.3, "dialogue")]), talk=talk)
    assert side.kinds == ("dialogue",) and side.t == pytest.approx(15.975)  # 15.7 is in w14
    assert not talk.in_word(side.t)


def test_a_gap_a_longer_overlapping_word_covers_is_no_pause() -> None:
    """Overlapping words (two speakers): the gap after a short word that a longer one still
    covers is no cut point, and a cut asked there leaves the longer word whole."""
    words = [
        {"word": " long", "start": 10.0, "end": 12.0},  # the other speaker, over both
        {"word": " a", "start": 10.2, "end": 10.5},
        {"word": " b", "start": 11.0, "end": 11.4},
        {"word": " c.", "start": 12.5, "end": 13.0},
    ]
    talk = amounts.Talk.of(words)
    inner = [(a, b) for a, b, _ends in talk.gaps if math.isfinite(a) and math.isfinite(b)]
    assert inner == [(12.0, 12.5)]  # not 10.5-11.0 nor 11.4-12.5, both inside "long"
    cut = amounts.snap(10.8, [], talk=talk)
    assert not 10.0 < cut.t < 12.0 and not talk.in_word(cut.t)


def test_settle_moves_the_edge_by_what_is_missing_and_keeps_the_closest_try() -> None:
    tries: list[float] = []

    def cut(shift: float) -> tuple[str, float]:
        tries.append(shift)
        return f"s{shift:g}", 30 + shift - 2.0  # the export adds 2 s back

    assert amounts.settle(cut, 30.0) == ("s2", 30.0, 2.0) and tries == [0.0, 2.0]
    stuck = amounts.settle(lambda s: ("x", 20.0), 30.0)  # a span blocks it: one more try only
    assert stuck == ("x", 20.0, 0.0)


def test_the_planner_protects_utterances_dialogue_and_events_with_their_reaction(
    tmp_path: Path,
) -> None:
    events = [
        {"kind": "text", "type": "dialogue", "source": A, "start": 30.0, "end": 45.0},
        {"kind": "ocr", "type": "kill", "source": A, "start": 60.0, "end": 64.0,
         "details": {"player": "P1"}, "label": "P1 > P2"},
        {"kind": "audio", "label": "Speech", "source": A, "start": 70.0, "end": 71.0},
    ]  # fmt: skip
    (tmp_path / "events.json").write_text(json.dumps({"events": events}), encoding="utf-8")
    planner = edges.EdgePlanner(tmp_path, resolve=Path)
    planner._key = lambda s: (s, None, ())  # type: ignore[method-assign]
    planner.words = lambda s: said(10.0, 0.4, 0.4) + said(11.5, 0.5)  # type: ignore[method-assign]
    assert [e["start"] for e in planner.events(A)] == [30.0, 60.0, 70.0]
    assert planner.protected(A) == [
        (10.0, 12.0, "utterance"),  # 10.9 to 11.5: closer than chain_gap
        (30.0, 45.0, "dialogue"),
        (60.0, 60.0 + 1.0 + 1.5, "event"),  # an OCR kill holds 1 s, then the reaction
    ]


# -- cut_range and keep_range through apply_ops ---------------------------------------------------

TALK = {A: said(44.0, 0.5, 0.5, 0.5)}  # c2 (40-50) has a sentence at 44.0-45.7


def cut(op: dict[str, Any], planner: Any = None, seq=SEQ, **kw: Any) -> ops.Outcome:
    out = ops.apply_ops(list(seq), [op], CANDS, durations(), planner=planner, **kw)
    assert out.error is None, out.error
    return out


def spans(out: ops.Outcome) -> list[tuple]:
    return [(r["id"][:1], r["start"], r["end"], bool(r.get("exact"))) for r in out.after or []]


def test_cut_the_first_seconds_removes_whole_clips_and_shortens_the_next() -> None:
    out = cut({"op": "cut_range", "edit_from": 0, "edit_to": 12})
    assert spans(out) == [("c", 7.0, 9.0, False), ("x", 60.0, 70.0, False)]
    assert out.adjustments == [
        "Cut 0:00\u20130:12 of the edit: removed 1 clip, shortened 1; 12 s cut."
    ]


def test_a_cut_inside_one_clip_splits_it_and_the_second_piece_keeps_the_label() -> None:
    out = cut({"op": "cut_range", "edit_from": 2, "edit_to": 5})
    assert spans(out)[:2] == [("c", 40.0, 42.0, False), ("r", 45.0, 50.0, False)]
    assert out.after[1]["label"] == "jump" and out.diff[1]["changes"] == ["added"]
    assert out.adjustments == [
        "Cut 0:02.0\u20130:05.0 of the edit: shortened 1, split 1; 3 s cut."
    ]  # tenths under 10 s


def test_keep_range_keeps_only_the_stretch_and_a_middle_cut_ends_a_sentence() -> None:
    kept = cut({"op": "keep_range", "edit_from": 5, "edit_to": 16})
    assert spans(kept) == [
        ("c", 45.0, 50.0, False),
        ("c", 5.0, 9.0, False),
        ("x", 60.0, 62.0, False),
    ]
    assert kept.adjustments[0].startswith("Kept 0:05\u20130:16 of the edit: shortened 2")
    planner = PurePlanner(TALK, {})
    out = cut({"op": "cut_range", "edit_from": 4.75, "edit_to": 8}, planner)  # 44.75: in w1
    assert spans(out)[0] == ("c", 40.0, pytest.approx(43.9), False)  # before the sentence
    assert out.adjustments == [
        "Cut 0:03.9\u20130:08.0 of the edit (start moved -0.9 s before the speech starts): "
        "shortened 1, split 1; 3.2 s cut (0.9 s less, as the settling edge moved)."
    ]


def test_exact_cuts_where_asked_and_an_exact_row_is_left_whole() -> None:
    out = cut(
        {"op": "cut_range", "edit_from": 4.5, "edit_to": 12, "exact": True}, PurePlanner(TALK, {})
    )
    assert spans(out)[0] == ("c", 40.0, 44.5, True)
    word = [{**SEQ[0], "exact": True}, *SEQ[1:]]
    whole = cut({"op": "cut_range", "edit_from": 2, "edit_to": 12}, seq=word)
    assert spans(whole)[:2] == [("c", 40.0, 50.0, True), ("c", 7.0, 9.0, False)]
    assert whole.adjustments == [
        "Cut 0:10.0\u20130:12.0 of the edit (start moved +8.0 s as an exact clip is kept whole): "
        "shortened 1, left 1 exact clip whole; 2 s cut of the 10 s asked."
    ]
    hit = cut({"op": "cut_range", "edit_from": 0, "edit_to": 2.92}, words=[(A, 43.0)])
    assert spans(hit)[0] == ("c", 43.0, 50.0, False)  # onto the find_words hit; tails stay
    assert "(end moved +0.1 s onto a found word)" in hit.adjustments[0]


def test_a_cut_takes_the_rest_of_a_clip_or_stops_short_of_a_long_span() -> None:
    talk = PurePlanner({A: said(44.2, *[0.5] * 10)}, {})  # 44.2-50.1: c2 exports as 40-51.6
    out = cut({"op": "cut_range", "edit_from": 0, "edit_to": 11.3}, talk)  # 0.3 s left, in it
    assert [r["id"] for r in out.after] == ["c3", "x9"]
    assert out.adjustments == [
        "Cut 0:00\u20130:12 of the edit (end moved +0.3 s to take the rest of a clip): "
        "removed 1 clip; 11.6 s cut."
    ]
    # an event and its reaction (43.0-45.5): the cut's end moves out to its start, not past it
    events = {A: [{"kind": "audio", "label": "Cheering", "confidence": 0.5, "source": A,
                   "start": 43.0, "end": 44.0}]}  # fmt: skip
    short = cut({"op": "cut_range", "edit_from": 0, "edit_to": 4}, PurePlanner({}, events))
    assert short.after[0]["start"] == pytest.approx(43.0 - SPEECH.lead_breath)
    assert short.adjustments == [
        "Cut 0:00.0\u20130:02.9 of the edit (end moved -1.1 s to keep an event and its reaction "
        "whole): shortened 1; 2.9 s cut of the 4 s asked."
    ]  # the far side, 1.9 s on, cuts further from the amount
    # a dialogue stretch of four sentences (41.0-50.65): 5.6 s in, 3 s from its sides, the cut
    # ends at the nearest sentence end inside it
    words = [w for k in range(4) for w in said(41.0 + 2.5 * k, 0.5, 0.5, 0.5, 0.5, gap=0.05)]
    talk = {A: [{"kind": "text", "type": "dialogue", "source": A, "start": 41.0, "end": 50.65}]}
    deep = cut({"op": "cut_range", "edit_from": 0, "edit_to": 5.6}, PurePlanner({A: words}, talk))
    assert deep.after[0]["start"] == pytest.approx(45.75)  # after "w3." at 45.65
    assert deep.adjustments == [
        "Cut 0:00.0\u20130:05.7 of the edit (end moved +0.1 s to end a sentence): shortened 1; "
        "5.9 s cut."
    ]


def news(start: float = 100.0, until: float = 160.0) -> list[dict[str, Any]]:
    """Invented speech that runs on (one utterance): five touching words a sentence, 0.3 s
    between sentences, a sentence every 2.3 s."""
    out: list[dict[str, Any]] = []
    t = start
    while t < until:
        for k in range(5):
            out.append({"word": f" w{len(out)}" + "." * (k == 4), "start": t, "end": t + 0.35})
            t += 0.4
        t += 0.3
    return out


def test_continuous_speech_is_cut_at_sentence_ends_and_the_amount_settles() -> None:
    planner = PurePlanner({A: news()}, {}, LENGTH)
    assert max(e - s for s, e, k in planner.protected(A) if k == "utterance") > 60
    seq = [{"id": "t1", "source": A, "start": 99.0, "end": 161.5, "label": "talk"}]
    d = ops.Durations({A: LENGTH}, lambda _p: None)

    def length(rows: list[dict]) -> float:
        return amounts.edit_map(rows, planner.plan(rows))[-1][1]

    out = ops.apply_ops(seq, [{"op": "cut_range", "edit_from": 10, "edit_to": 40}], [], d,
                        planner=planner)  # fmt: skip
    assert length(seq) - length(out.after) == pytest.approx(30.0, abs=amounts.tolerance(30))
    assert [(r["start"], r["end"]) for r in out.after] == [(99.0, 108.95), (141.15, 161.5)]
    assert out.adjustments == [
        "Cut 0:10\u20130:40 of the edit (end moved -0.3 s to end a sentence): shortened 1, "
        "split 1; 29.9 s cut."
    ]  # 108.95 and 141.15: just after "w39." and "w179."; not 50 s away at the utterance's ends
    kept = ops.apply_ops(seq, [{"op": "keep_range", "edit_from": 20, "edit_to": 35}], [], d,
                         planner=planner)  # fmt: skip
    assert abs(length(kept.after) - 15.0) < 2.3  # within one sentence: they end 2.3 s apart
    assert kept.adjustments == [
        "Kept 0:19\u20130:35 of the edit (start moved -0.8 s to end a sentence; end moved "
        "-0.3 s to end a sentence): shortened 1; 16.1 s kept of the 15 s asked."
    ]  # 0:19-0:35 is the 16 s kept: no clause


def test_a_range_op_takes_from_to_and_start_end_for_its_edit_times() -> None:
    want = cut({"op": "keep_range", "edit_from": 5, "edit_to": 16})
    for keys in (("from", "to"), ("start", "end")):
        got = cut({"op": "keep_range", keys[0]: 5, keys[1]: 16})
        assert (got.after, got.adjustments) == (want.after, want.adjustments)
    named = cut({"op": "cut_range", "edit_from": 0, "from": 99, "edit_to": 12})
    assert named.adjustments == [  # edit_from wins over an alias
        "Cut 0:00\u20130:12 of the edit: removed 1 clip, shortened 1; 12 s cut."
    ]
    assert (
        "needs edit_from and edit_to"
        in ops.apply_ops(SEQ, [{"op": "cut_range", "from": 2}], CANDS, durations()).error
    )


class Hiding(PurePlanner):
    """:class:`PurePlanner` that drops a row inside another clip of its source, as the export."""

    def plan(self, rows, **_kw):
        out = super().plan(rows)
        for r in rows:
            if any(ops._holds(o, r) for o in rows):
                out[r["id"]] = (r["start"], r["start"])
        return out


@pytest.mark.parametrize("first", [False, True])
def test_a_row_inside_a_clip_that_is_cut_goes_with_it(first: bool) -> None:
    inner = {"id": "b1", "source": A, "start": 43.0, "end": 47.0, "label": "w", "exact": True}
    seq = [inner, *SEQ] if first else [SEQ[0], inner, *SEQ[1:]]
    out = cut({"op": "cut_range", "edit_from": 0, "edit_to": 10}, Hiding({}, {}), seq=seq)
    assert [r["id"] for r in out.after] == ["c3", "x9"]  # c3 is not cut to make up for b1
    assert out.adjustments == ["Cut 0:00\u20130:10 of the edit: removed 2 clips; 10 s cut."]
    assert out.range_removed == (["b1", "c2"] if first else ["c2", "b1"])


INNER = {"id": "b1", "source": A, "start": 43.0, "end": 47.0, "label": "w", "exact": True}
WORD = {"id": "w1", "source": B, "start": 20.0, "end": 20.6, "label": "word", "exact": True}
LATE_TALK = {A: said(49.0, 0.6, 0.6, 0.6)}  # c2 (40-50): its sentence runs to 51.0


@pytest.mark.parametrize("planner", [None, PurePlanner(LATE_TALK, {}), Hiding(LATE_TALK, {})])
def test_each_row_s_at_is_where_cut_range_and_sequence_show_put_it(planner: Any) -> None:
    """#1387: a row's at is its edit_from in ``cutpoint sequence show``, and cutting [at, at+len]
    removes that row and nothing else (an exact row inside another clip, the export's drop with
    Hiding, goes with that clip and shows len 0)."""
    seq = [SEQ[0], INNER, SEQ[1], WORD, SEQ[2]]
    table = context.MomentTable(list(CANDS), [dict(s) for s in seq])
    table.durations = durations()
    table.planned = planner.plan(seq) if planner is not None else {}
    rows = [json.loads(x) for x in context.sequence_block(table).splitlines()[1:-2]]
    shown = None
    if planner is not None:  # what `cutpoint sequence show` gives
        ids = sequence._Ids(CANDS, seq, durations())
        state = sequence.State(Path("p"), {}, None, seq, CANDS, durations(), planner, ids, "")
        shown = sequence.rows(state)
    for i, (r, s) in enumerate(zip(rows, seq, strict=True)):
        if shown is not None:
            row = shown[i]
            assert (r["at"], r["len"]) == (round(row["edit_from"], 1), round(row["len"], 1))
        if r["len"] == 0:  # dropped by the export: inside the clip before it
            assert s is INNER and isinstance(planner, Hiding)
            continue
        op = {"op": "cut_range", "edit_from": r["at"], "edit_to": round(r["at"] + r["len"], 1)}
        out = cut(op, planner, seq=seq)
        gone = {s["id"]} | ({INNER["id"]} if s is SEQ[0] and isinstance(planner, Hiding) else set())
        assert out.after == [x for x in seq if x["id"] not in gone]  # the others untouched
    if isinstance(planner, PurePlanner):
        assert rows[0]["len"] > 10  # the planned end, not the raw one, places the next rows
        assert rows[1]["at"] == round(rows[0]["len"], 1)


def test_an_empty_sequence_has_no_rows_and_a_word_maps_into_the_edit_once() -> None:
    table = context.MomentTable(list(CANDS), [])
    assert context.sequence_block(table).splitlines()[1] == "(empty)"
    rows = [{"id": "r", "source": A, "start": 4.0, "end": 7.0}, {**SEQ[2], "id": "s"}]
    rows += [{"id": "t", "source": A, "start": 0.0, "end": 9.4}]
    edges = {"r": (4.0, 7.5), "s": (60.0, 70.0)}  # t: its raw range
    assert amounts.edit_time(rows, edges, A, 5.0) == pytest.approx(1.0)  # in r, not t's 18.5
    assert amounts.edit_time(rows, edges, A, 7.2) == pytest.approx(3.2)  # in r's planned tail
    assert amounts.edit_time(rows, edges, A, 9.0) == pytest.approx(22.5)  # only t plays it
    assert amounts.edit_time(rows, edges, A, 9.45) is None  # no row plays it
    assert amounts.edit_time(rows, edges, B, 5.0) is None  # another source
    assert amounts.edit_time([], None, A, 5.0) is None


def test_a_short_keep_never_moves_its_settling_edge_past_the_other() -> None:
    planner, seq, moments = world(13)  # 10.21 is 168.41 s into k4, whose event tail runs on
    d = ops.Durations({A: LENGTH, B: 30.0}, lambda _p: None)
    keep = {"op": "keep_range", "edit_from": 10.21, "edit_to": 15.62}
    out = ops.apply_ops(seq, [keep], moments, d, planner=planner)
    assert [(r["id"], r["start"]) for r in out.after] == [("k4", 168.413)]  # the stretch asked
    assert out.adjustments == [
        "Kept 0:10.2\u20130:15.6 of the edit: removed 4 clips, shortened 1; 10.2 s kept of the "
        "5.4 s asked (4.8 s more, as the export keeps tails)."
    ]


def test_range_op_errors_name_the_op_in_plain_words() -> None:
    def error(op: dict) -> str | None:
        return ops.apply_ops(SEQ, [op], CANDS, durations()).error

    assert error({"op": "cut_range", "edit_from": 30, "edit_to": 40}) == (
        "op 1 (cut_range): edit_from 30 is past the end of the edit (24.0 s)"
    )
    assert "needs edit_from and edit_to" in error({"op": "keep_range", "edit_to": 4})
    tail = (
        " The first 12 s is edit_from 0, edit_to 12; the last 12 s is edit_from 12.0, edit_to 24.0"
    )
    for first, last in ((5, 2), (0, 0), (-3, 8)):
        assert error({"op": "cut_range", "edit_from": first, "edit_to": last}) == (
            "op 1 (cut_range): edit_from must be 0 or more and before edit_to, both seconds of the "
            f"edited video (0-24.0); got {first:g}-{last:g}.{tail}"
        )
    long = [{**SEQ[0], "start": 0.0, "end": 200.0}]  # a 200 s edit: the examples use 60 s
    assert ops.apply_ops(
        long, [{"op": "keep_range", "edit_from": 347.1, "edit_to": 60}], CANDS, durations()
    ).error == (
        "op 1 (keep_range): edit_from must be 0 or more and before edit_to, both seconds of the "
        "edited video (0-200.0); got 347.1-60. The first 60 s is edit_from 0, edit_to 60; the last "
        "60 s is edit_from 140.0, edit_to 200.0"
    )


# -- shorten through apply_ops ------------------------------------------------------------------


def shorten(seconds: float, planner: Any = None, seq=SEQ, **kw: Any) -> ops.Outcome:
    return cut({"op": "shorten", "seconds": seconds, **kw}, planner, seq)


def test_shorten_evenly_takes_the_amount_from_every_clip_by_its_free_room() -> None:
    out = shorten(6)  # no words: every clip is free room, 9.9 + 3.9 + 9.9 s of it
    assert [(r["id"], r["start"], round(r["end"], 2)) for r in out.after] == [
        ("c2", 40.0, 47.49),  # 6 s x 9.9 / 23.7 off the end
        ("c3", 5.0, 8.01),
        ("x9", 60.0, 67.49),
    ]
    assert out.adjustments == ["Shortened 3 clips by 6 s in all (6 s asked)."]
    assert out.range_removed == []


def test_shorten_from_the_start_or_end_removes_whole_clips_then_shortens_the_next() -> None:
    first = shorten(12, **{"from": "start"})
    assert spans(first) == [("c", 7.0, 9.0, False), ("x", 60.0, 70.0, False)]
    assert first.range_removed == ["c2"]
    assert first.adjustments == [
        "Shortened the opening of the edit by 12 s (12 s asked): removed 1 clip, shortened 1."
    ]
    last = shorten(12, **{"from": "end"})
    assert spans(last) == [("c", 40.0, 50.0, False), ("c", 5.0, 7.0, False)]
    assert last.adjustments[0].startswith("Shortened the close of the edit by 12 s (12 s asked)")


def test_shorten_each_takes_the_seconds_off_every_clip() -> None:
    out = shorten(1.5, **{"from": "each"})
    assert [(r["start"], r["end"]) for r in out.after] == [(40.0, 48.5), (5.0, 7.5), (60.0, 68.5)]
    assert out.adjustments == ["Shortened 3 clips by 4.5 s in all (4.5 s asked, 1.5 s each)."]


def test_shorten_each_leaves_a_clip_too_short_for_its_seconds_as_it_is_and_names_it() -> None:
    out = shorten(4.5, **{"from": "each"})  # c3 is 4 s: losing 4.5 s would leave nothing
    assert spans(out) == [
        ("c", 40.0, 45.5, False),
        ("c", 5.0, 9.0, False),
        ("x", 60.0, 65.5, False),
    ]
    assert out.after[1] == SEQ[1] and out.range_removed == []
    assert out.adjustments == [
        "Shortened 2 clips by 9 s in all, of the 13.5 s asked (4.5 s each; clip 2 was left as it "
        "is, too short to lose 4.5 s)."
    ]


def test_shorten_each_says_speech_kept_a_clip_short_and_marks_the_cut_edges_sticky() -> None:
    talk = {A: said(39.0, *[0.5] * 24) + said(59.0, *[0.5] * 24), B: said(4.0, *[0.5] * 12)}
    out = shorten(2, PurePlanner(talk, {}), **{"from": "each"})  # all talk, no span
    line = out.adjustments[0]
    # each cut lands at a sentence end or a pause, which may be short of its 2 s (#1488)
    assert "came 1.7 s short in all; the rest would cut into speech)" in line
    assert "event" not in line and "dialogue" not in line and "finishes" not in line
    assert all(r.get("sticky_start") or r.get("sticky_end") for r in out.after)


def test_shorten_from_the_start_cuts_the_opening_of_the_edit_and_from_the_end_its_close() -> None:
    first = shorten(3, **{"from": "start"})  # edit 0-3: the head of the first clip
    assert spans(first) == [
        ("c", 43.0, 50.0, False),
        ("c", 5.0, 9.0, False),
        ("x", 60.0, 70.0, False),
    ]
    first = shorten(12, **{"from": "start"})  # edit 0-12: c2, then the head of c3
    assert spans(first) == [("c", 7.0, 9.0, False), ("x", 60.0, 70.0, False)]
    last = shorten(3, **{"from": "end"})  # the tail of the last clip
    assert spans(last) == [
        ("c", 40.0, 50.0, False),
        ("c", 5.0, 9.0, False),
        ("x", 60.0, 67.0, False),
    ]


def test_shorten_exact_keeps_the_tails_at_the_edges_it_did_not_set() -> None:
    """c2 and x9 end 1.3 s later with their tails. Before #1464 the exact clips dropped those
    tails (2.6 s), more than the 1 s asked, and the op was refused; now each keeps its planned
    edge where it was not cut and loses only what it was asked."""
    planner = PurePlanner({A: said(49.0, 0.8) + said(69.0, 0.8)}, {})  # c2, x9 end 1.3 s later
    out = ops.apply_ops(SEQ, [{"op": "shorten", "seconds": 1, "exact": True}], CANDS, durations(),
                        planner=planner)  # fmt: skip
    assert out.error is None
    assert out.adjustments == ["Shortened 3 clips by 1 s in all (1 s asked)."]
    assert [(r["id"], r["end"]) for r in out.after if r["id"] != "c3"] == [
        ("c2", 51.3),  # the planned ends, past the raw 50 and 70
        ("x9", 71.3),
    ]
    out = shorten(6, planner, exact=True)
    assert out.adjustments == ["Shortened 3 clips by 6 s in all (6 s asked)."]
    assert all(r["exact"] for r in out.after)


def test_shorten_from_the_start_cuts_continuous_talk_at_a_word_gap_and_keeps_it_there() -> None:
    planner = PurePlanner({A: said(39.0, *[0.5] * 24)}, {})  # c2 is all talk
    out = shorten(2, planner, **{"from": "start"})  # a sticky start: the export adds nothing
    assert spans(out) == [  # the planned start 38.85 + 2 s, at a pause between words
        ("c", 40.75, 50.0, False),
        ("c", 5.0, 9.0, False),
        ("x", 60.0, 70.0, False),
    ]
    assert out.after[0]["sticky_start"] is True and "sticky_end" not in out.after[0]
    assert out.adjustments == [
        "Shortened the opening of the edit by 1.9 s (2 s asked): shortened 1; "
        "1 start moved at a pause between words (-0.1 s)."
    ]


def test_shorten_from_the_start_or_end_moves_only_the_first_edge_and_marks_it_sticky() -> None:
    planner = PurePlanner({A: said(39.0, *[0.5] * 24)}, {})
    out = shorten(4, planner, **{"from": "start"})
    assert spans(out) == [
        ("c", 42.55, 50.0, False),  # its end stays where it was
        ("c", 5.0, 9.0, False),
        ("x", 60.0, 70.0, False),
    ]
    assert out.after[0]["sticky_start"] is True and "sticky_end" not in out.after[0]
    assert out.adjustments == [
        "Shortened the opening of the edit by 3.7 s (4 s asked): shortened 1; "
        "1 start moved at a pause between words (-0.3 s)."
    ]


def test_shorten_from_the_start_takes_what_a_blocked_clip_cannot_give_from_the_next() -> None:
    events = {A: [{"kind": "audio", "label": "Cheering", "confidence": 0.5, "source": A,
                   "start": 40.0, "end": 49.0}]}  # fmt: skip
    out = shorten(2, PurePlanner({}, events), **{"from": "start"})  # c2 is all event and reaction
    assert spans(out) == [
        ("c", 40.0, 50.0, False),
        ("c", 7.0, 9.0, False),  # the 2 s c2 could not give, from the head of c3
        ("x", 60.0, 70.0, False),
    ]


def test_shorten_never_cuts_an_end_through_an_event_and_its_reaction() -> None:
    events = {A: [{"kind": "audio", "label": "Cheering", "confidence": 0.5, "source": A,
                   "start": 40.0, "end": 49.0}]}  # fmt: skip
    planner = PurePlanner({}, events)
    for mode in ("each", "evenly"):
        out = shorten(2, planner, **{"from": mode})
        c2 = out.after[0]
        assert c2["end"] == 50.0 and not c2.get("sticky_end"), (mode, c2)


def test_shorten_takes_the_free_tail_then_the_free_head_then_a_whole_utterance() -> None:
    # c2 40-50 exports as it is; two utterances: 43.0-43.9, 45.0-46.7
    planner = PurePlanner({A: said(43.0, 0.4, 0.4) + said(45.0, 0.5, 0.5, 0.5)}, {})

    def after(seconds: float) -> tuple[float, float]:
        out = shorten(seconds, planner, [SEQ[0]])
        assert out.adjustments[0].endswith(f"({seconds:g} s asked).")
        return out.after[0]["start"], round(out.after[0]["end"], 2)

    assert after(2) == (40.2, 48.2)  # the 1.8 s after the last word + 1.5 s, then the head
    assert after(5) == (42.85, 47.85)  # all of the head, to a lead breath before the words
    start, end = after(8)  # the last utterance goes whole, not part of it
    assert start == 42.85 and 44.0 < end < 45.0


def test_shorten_never_touches_an_exact_clip() -> None:
    word = [{**SEQ[0], "exact": True}, *SEQ[1:]]
    out = shorten(4, seq=word)
    assert out.after[0] == word[0] and spans(out)[1:] == [
        ("c", 5.0, pytest.approx(7.87, abs=0.01), False),
        ("x", 60.0, pytest.approx(67.13, abs=0.01), False),
    ]
    start = shorten(4, seq=word, **{"from": "start"})
    assert spans(start) == [("c", 40.0, 50.0, True), ("x", 60.0, 70.0, False)]  # c3 fits in 4 s


def test_shorten_exact_cuts_where_the_amount_says_and_makes_the_rows_exact() -> None:
    planner = PurePlanner({A: said(43.0, 0.4, 0.4)}, {})
    out = shorten(3, planner, [SEQ[0]], exact=True)
    assert spans(out) == [("c", 40.0, pytest.approx(47.0), True)]  # no snap, no tail after it
    assert out.adjustments == ["Shortened 1 clip by 3 s in all (3 s asked)."]


def test_shorten_of_continuous_talk_takes_the_amount_asked_and_marks_the_end_sticky() -> None:
    out = shorten(4, PurePlanner({A: said(39.0, *[0.5] * 24)}, {}), [SEQ[0]])  # all talk
    assert out.adjustments == [  # asked at 4 s off the planned end, it moved earlier to a pause
        "Shortened 1 clip by 4.4 s in all (4 s asked); 1 end moved at a pause between words "
        "(-0.4 s)."
    ]
    assert out.after[0]["sticky_end"] is True and "sticky_start" not in out.after[0]


def test_shorten_errors_name_the_op_in_plain_words() -> None:
    def error(op: dict, seq=SEQ) -> str | None:
        return ops.apply_ops(seq, [{"op": "shorten", **op}], CANDS, durations()).error

    assert error({}) == (
        "op 1 (shorten): needs seconds, how many seconds to take off (more than 0), or to, each "
        "clip's length"
    )
    assert error({"seconds": -2}).startswith("op 1 (shorten): needs seconds")
    assert error({"seconds": 2, "from": "middle"}) == (
        "op 1 (shorten): from must be one of start, end, each, evenly"
    )
    assert error({"seconds": 24}) == (
        "op 1 (shorten): 24 s is the whole edit (24.0 s) or more; remove clips or shorten by less"
    )
    assert error({"seconds": 8, "from": "each"}).startswith("op 1 (shorten): 24 s is the whole")
    assert error({"seconds": 2}, [{**r, "exact": True} for r in SEQ]) == (
        "op 1 (shorten): no clip to shorten (exact clips are cut where they are)"
    )
    events = {A: [{"kind": "audio", "label": "Cheering", "confidence": 0.5, "source": A,
                   "start": 40.0, "end": 49.0}]}  # fmt: skip
    planner = PurePlanner({}, events)  # c2 is all event and reaction
    op = {"op": "shorten", "seconds": 2}  # an end in the event moves out of it: none is made
    assert ops.apply_ops(SEQ[:1], [op], CANDS, durations(), planner=planner).error == (
        "op 1 (shorten): shortening by 2 s cuts nothing as exported (every cut falls in an "
        "event or dialogue kept whole, or leaves a clip too short); remove a clip, or give "
        '"exact": true'
    )


# -- add's edges out of a dialogue stretch or an event (#1375) -------------------------------------

DIALOGUE = {"kind": "text", "type": "dialogue", "source": A, "start": 20.0, "end": 40.0}
CHEER = {"kind": "audio", "label": "Cheering", "confidence": 0.5, "source": A, "start": 60.0,
         "end": 62.0}  # fmt: skip
MOMENTS = [
    {"id": "k1", "source": A, "start": 12.0, "end": 30.0, "label": "x", "score": 50},
    {"id": "k2", "source": A, "start": 56.0, "end": 70.0, "label": "y", "score": 50},
]


def add_world() -> tuple[PurePlanner, list[amounts.Guard]]:
    """A dialogue stretch at 20-40 s with its words and a cheer at 60 s with its reaction."""
    words = said(20.0, *[0.5] * 8) + said(26.0, *[0.5] * 8) + said(34.0, *[0.5] * 8)
    words[-1]["end"] = 40.0
    planner = PurePlanner({A: words}, {A: [DIALOGUE, CHEER]})
    guards = amounts.guards(s for s in planner.protected(A) if s[2] != "utterance")
    return planner, guards


def add(planner: PurePlanner | None, moments: list[dict] = MOMENTS, **op: Any) -> ops.Outcome:
    d = ops.Durations({A: 100.0}, lambda _p: None)
    out = ops.apply_ops([], [{"op": "add", **op}], moments, d, planner=planner)
    assert out.error is None, out.error
    return out


def test_an_add_edge_in_a_dialogue_stretch_moves_to_its_nearer_side_and_the_line_says_so() -> None:
    planner, guards = add_world()
    _lo, hi, kinds = next(g for g in guards if "dialogue" in g[2])
    out = add(planner, id="k1", start=14.0, end=38.0)  # end 2 s before the stretch ends
    (row,) = out.after or []
    assert (row["start"], row["end"]) == (14.0, pytest.approx(hi)) and kinds == ("dialogue",)
    assert out.adjustments == [
        f"Added: end moved +{hi - 38.0:.1f} s to keep a dialogue stretch whole."
    ]
    assert out.notes == [] and inside(planner, out.after or []) == []


def test_an_add_edge_far_inside_a_stretch_moves_anyway_to_the_nearer_side() -> None:
    planner, guards = add_world()
    lo, hi, _kinds = next(g for g in guards if "dialogue" in g[2])
    assert 28.0 - lo > amounts.RANGE_SNAP_S and hi - 28.0 > 28.0 - lo  # no side within 3 s
    (row,) = add(planner, id="k1", start=12.0, end=28.0).after or []
    assert (row["start"], row["end"]) == (12.0, pytest.approx(lo))


def _ad_trimmed(start: float, end: float, was: tuple[float, float], **bound: float) -> dict:
    """A moment trimmed to ``start``-``end`` from ``was`` for an ad, with its ``bound``."""
    from cutpoint.segments import moment_id  # noqa: PLC0415

    return {"id": moment_id(A, start, end), "source": A, "start": start, "end": end,
            "label": "z", "score": 50, "ad_status": "trimmed",
            "ad_trimmed_from": {"start": was[0], "end": was[1]}, **bound}  # fmt: skip


def _as_exported(row: dict, cands: list[dict]) -> tuple[dict, list[str]]:
    """``row`` as the export plans it out of its ad (:func:`ad_bounds`) and the warnings."""
    from cutpoint.ad_mark import ad_bounds, ad_row_warnings, ad_rows_by_id  # noqa: PLC0415
    from cutpoint.segments import moment_id  # noqa: PLC0415

    by_id = ad_rows_by_id(cands, moment_id)
    planned = {**row, **ad_bounds(row, by_id)}
    return planned, [code for code, _ in ad_row_warnings([row], [planned], by_id)]


@pytest.mark.parametrize("exact", [False, True])
def test_an_add_with_its_trimmed_span_never_starts_in_the_ad(exact: bool) -> None:
    """#1862: ``add`` given the times of a moment trimmed for an ad (its start the trim's, at
    24 s, in the dialogue stretch 20-40) moved that start out of the stretch to 20 s, into the
    ad, and the export kept it there; the trim wins, with the warning. Exact: cut where asked."""
    planner, guards = add_world()
    lo, _hi, _kinds = next(g for g in guards if "dialogue" in g[2])
    c = _ad_trimmed(24.0, 50.0, (12.0, 50.0), min_start=24.0)
    (row,) = add(planner, [c], id=c["id"], start=24.0, end=50.0, exact=exact).after or []
    assert row["start"] == (24.0 if exact else pytest.approx(lo))  # the op is unchanged
    planned, warned = _as_exported(row, [c])
    assert (planned["start"], planned["end"], planned["min_start"]) == (24.0, 50.0, 24.0)
    assert warned == ([] if exact else ["ad_cut_in_sequence"])


def _range_op(row: dict, c: dict, **op: Any) -> list[dict]:
    """The rows of one range ``op`` over the sequence of ``row`` (no planner: raw edges)."""
    d = ops.Durations({A: 100.0}, lambda _p: None)
    out = ops.apply_ops([row], [op], [c], d)
    assert out.error is None, out.error
    return out.after or []


@pytest.mark.parametrize("exact", [False, True])
def test_a_range_piece_with_a_new_id_is_held_out_of_its_moment_s_ad(exact: bool) -> None:
    """#1862: a cut inside a row of a moment trimmed to 40-65 for an ad, whose plain end a
    ``fit_to`` left at 70 in the ad: the second piece gets a new id and no moment's, so the
    export planned its end into the ad; it is the moment's piece and follows the trim. An
    exact cut makes the pieces exact: cut where they are."""
    c = _ad_trimmed(40.0, 65.0, (40.0, 80.0), max_end=65.0)
    row = {"id": c["id"], "source": A, "start": 40.0, "end": 70.0, "label": "z"}
    op = {"op": "cut_range", "edit_from": 10.0, "edit_to": 15.0, "exact": exact}
    first, second = _range_op(row, c, **op)
    assert (first["id"], second["id"][0], second["end"]) == (c["id"], "r", 70.0)
    assert second.get("exact", False) is exact and second["start"] < 65.0
    planned, warned = _as_exported(second, [c])
    assert planned["end"] == (70.0 if exact else 65.0)
    assert warned == ([] if exact else ["ad_cut_in_sequence"])


def test_a_range_piece_starting_in_the_ad_starts_at_the_trim() -> None:
    """#1862, the start's side: a row 45-80 of a moment trimmed to 50-80 (an add moved its start
    out of a dialogue stretch into the ad), cut at 47-49: the piece 49-80 takes a new id and
    still starts in the ad; it follows the trim. The piece 45-47, wholly in the ad, is as
    saved (nothing would be left of it)."""
    c = _ad_trimmed(50.0, 80.0, (40.0, 80.0), min_start=50.0)
    row = {"id": c["id"], "source": A, "start": 45.0, "end": 80.0, "label": "z"}
    first, second = _range_op(row, c, op="cut_range", edit_from=2.0, edit_to=4.0)
    assert second["id"][0] == "r" and 45.0 < second["start"] < 50.0 and second["end"] == 80.0
    planned, warned = _as_exported(second, [c])
    assert (planned["start"], planned["min_start"], warned) == (50.0, 50.0, ["ad_cut_in_sequence"])
    assert first["end"] <= 50.0 and _as_exported(first, [c]) == (first, [])


def test_a_keep_range_keeps_the_row_s_id_and_its_end_follows_the_trim() -> None:
    """#1862: ``keep_range`` inside one row shortens it (same id): an end still in the ad is
    Cutpoint's and follows the trim; no moment's row of another span takes the bounds."""
    c = _ad_trimmed(40.0, 65.0, (40.0, 80.0), max_end=65.0)
    row = {"id": c["id"], "source": A, "start": 40.0, "end": 70.0, "label": "z"}
    (kept,) = _range_op(row, c, op="keep_range", edit_from=5.0, edit_to=28.0)
    assert (kept["id"], kept["end"]) == (c["id"], 68.0)
    planned, warned = _as_exported(kept, [c])
    assert (planned["end"], warned) == (65.0, ["ad_cut_in_sequence"])
    from cutpoint.segments import moment_id  # noqa: PLC0415

    # a moment of its own (not trimmed) at 45-68: its row is its own, held by nothing
    own = {"id": moment_id(A, 45.0, 68.0), "source": A, "start": 45.0, "end": 68.0, "score": 9}
    other = {**kept, "id": own["id"]}
    assert _as_exported(other, [c, own])[0] == other


def test_a_fit_to_lengthening_never_ends_in_the_ad() -> None:
    """#1862: ``fit_to`` lengthens a plain clip's end past its moment's (up to its room); for a
    moment whose end a trim put at an ad that end is Cutpoint's, so the export holds it there."""
    c = _ad_trimmed(70.0, 80.0, (70.0, 95.0), max_end=80.0)
    rows = [{"id": c["id"], "source": A, "start": 70.0, "end": 80.0, "label": "z"}]
    d = ops.Durations({A: 100.0}, lambda _p: None)
    out = ops.apply_ops(rows, [{"op": "fit_to", "seconds": 14}], [c], d)
    assert out.error is None, out.error
    (row,) = out.after or []
    assert row["end"] > 80.0 and not row.get("sticky_end")  # lengthened into the ad, plain
    planned, warned = _as_exported(row, [c])
    assert (planned["start"], planned["end"]) == (70.0, 80.0) and warned == ["ad_cut_in_sequence"]


def test_an_add_edge_in_an_event_and_its_reaction_moves_out() -> None:
    planner, guards = add_world()
    lo, hi, kinds = next(g for g in guards if "event" in g[2])
    asked = lo + 0.4 * (hi - lo)  # nearer its start
    out = add(planner, id="k2", start=asked, end=70.0)
    (row,) = out.after or []
    assert row["start"] == pytest.approx(lo) and row["end"] == 70.0 and kinds == ("event",)
    assert out.adjustments == [
        f"Added: start moved {lo - asked:+.1f} s to keep an event and its reaction whole."
    ]
    assert inside(planner, out.after or []) == []


def test_an_exact_add_edge_and_one_without_a_planner_stay_where_asked() -> None:
    planner, _guards = add_world()
    for out in (add(planner, id="k1", start=14.0, end=38.0, exact=True), add(None, id="k1",
                start=14.0, end=38.0)):  # fmt: skip
        (row,) = out.after or []
        assert (row["start"], row["end"]) == (14.0, 38.0)
        assert out.adjustments == [] and out.notes == []


def test_an_add_whose_move_would_leave_it_too_short_keeps_the_edges_asked_with_a_note() -> None:
    planner, _guards = add_world()
    out = add(planner, id="k1", start=22.0, end=24.0)  # both edges go to the stretch's start
    (row,) = out.after or []
    assert (row["start"], row["end"]) == (22.0, 24.0)
    assert out.notes == [
        "add k1: start 22 and end 24 kept as asked inside a dialogue stretch (moving out of it "
        "would leave the clip under 0.1 s)"
    ]
    assert out.adjustments == [  # the user's line: the notes go to the model only
        "Added: start and end kept as asked inside a dialogue stretch; moving out would leave "
        "the clip under 0.1 s."
    ]
    assert out.ignored == []


def test_an_add_edge_whose_move_would_run_into_an_exact_clip_stays_where_asked() -> None:
    planner, guards = add_world()
    lo, hi, _kinds = next(g for g in guards if "event" in g[2])
    assert (lo, hi) == pytest.approx((59.85, 63.9))
    exact = {"id": "r1", "source": A, "start": 63.6, "end": 67.9, "label": "w", "exact": True}
    d = ops.Durations({A: 100.0}, lambda _p: None)
    op = {"op": "add", "id": "k2", "start": 56.0, "end": 62.9}
    out = ops.apply_ops([exact], [op], MOMENTS, d, planner=planner)
    assert out.error is None, out.error
    assert [(r["id"], r["start"], r["end"]) for r in out.after or []] == [
        ("r1", 63.6, 67.9),
        ("k2", 56.0, 62.9),
    ]
    assert out.notes == [
        "add k2: end 62.9 kept as asked inside an event and its reaction (moving out of it "
        "would run into an exact clip next to it)"
    ]
    assert out.adjustments == [
        "Added: end kept as asked inside an event and its reaction; moving out would run into "
        "an exact clip next to it."
    ]


def test_an_add_edge_moved_out_of_a_span_stops_at_the_source_s_start_or_end() -> None:
    """A stretch from 0.05 s has its lead breath before 0, a reaction near the end runs past it."""
    words = said(0.05, *[0.5] * 8) + said(90.0, *[0.5] * 8)
    opening = {**DIALOGUE, "start": 0.05, "end": 10.0}
    closing = {**DIALOGUE, "start": 90.0, "end": 99.95}
    planner = PurePlanner({A: words}, {A: [opening, closing]})
    guards = amounts.guards(s for s in planner.protected(A) if s[2] != "utterance")
    assert guards[0][0] < 0 and guards[-1][1] > 100.0
    moments = [
        {"id": "k0", "source": A, "start": 0.5, "end": 20.0, "label": "x", "score": 50},
        {"id": "k9", "source": A, "start": 80.0, "end": 98.0, "label": "y", "score": 50},
    ]
    out = add(planner, moments, id="k0", start=2.0, end=20.0)
    assert [(r["start"], r["end"]) for r in out.after or []] == [(0.0, 20.0)]
    assert out.notes == [] and out.adjustments == [
        "Added: start moved -2.0 s to keep a dialogue stretch whole."
    ]
    out = add(planner, moments, id="k9", start=80.0, end=99.0)
    assert [(r["start"], r["end"]) for r in out.after or []] == [(80.0, 100.0)]
    assert out.notes == [] and out.adjustments == [
        "Added: end moved +1.0 s to keep a dialogue stretch whole."
    ]


def test_an_add_without_edges_keeps_the_moment_s_own() -> None:
    planner, _guards = add_world()
    out = add(planner, id="k1")
    (row,) = out.after or []
    assert (row["start"], row["end"]) == (12.0, 30.0) and out.adjustments == []


# -- through a turn -------------------------------------------------------------------------------


def test_a_turn_cuts_the_first_seconds_and_says_what_code_cut() -> None:
    p = project()
    p.edges = PurePlanner({}, {})  # type: ignore[assignment]
    op = {"op": "cut_range", "edit_from": 0, "edit_to": 18}
    turn = run(FakeProvider([call("propose_edit", summary="Cut the start", ops=[op])]), proj=p)
    event = turn.view()["events"][-1]
    assert event["kind"] == "proposal", turn.view()["events"]  # 2 of 3 removed: asked for
    assert event["summary"] == (
        "Cut the start Cut 0:00\u20130:18 of the edit: removed 2 clips, shortened 1; 18 s cut."
    )
    assert "adjustments" not in event and [s["id"] for s in event["after"]] == ["x9"]
    bad = {"op": "keep_range", "edit_from": 99, "edit_to": 120}
    turn = run(FakeProvider([call("propose_edit", summary="Keep", ops=[bad])] * 2), proj=p)
    assert turn.view()["events"][0]["text"] == (
        "op 1 (keep_range): edit_from 99 is past the end of the edit (24.0 s)"
    )


# -- range ops at find_words edges (#1470) ---------------------------------------------------------


def _word(text: str, start: float, end: float) -> dict[str, Any]:
    return {"word": f" {text}", "start": start, "end": end}


# c2 (40-50) plans 38.85-53.1: "so we go" runs into its start (a lead from 38.85) and "went up
# the big hill." past its end (a tail to 53.1)
SPOKEN = {
    A: [
        _word("so", 39.0, 39.4),
        _word("we", 39.5, 39.8),
        _word("go", 39.9, 40.6),
        _word("went", 49.0, 49.5),
        _word("up", 49.6, 50.1),
        _word("the", 50.2, 50.5),
        _word("big", 50.6, 51.0),
        _word("hill.", 51.1, 51.6),
    ]
}


def spoken_project(planner: Any = None, segments=SEQ, said=SPOKEN, length=100.0) -> Any:
    p = project(segments)
    p.edges = planner if planner is not None else PurePlanner(said, {}, length)
    p.words = said.get
    return p


def hit_row(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """The first find_words hit of the last tool result."""
    body = messages[-1]["content"].split("<<<DATA words>>>\n", 1)[1]
    return json.loads(body.split("\n", 1)[0])


def range_at_hit(op: str, query: str, shift=(0.0, 0.0), **extra: Any) -> FakeProvider:
    """A model that finds ``query``, then sends ``op`` from the hit's in_edit to its
    in_edit_end (each moved by ``shift``), with ``extra`` fields."""

    def propose(messages: list[dict[str, Any]]) -> Any:
        h = hit_row(messages)
        edges_ = {"edit_from": h["in_edit"] + shift[0], "edit_to": h["in_edit_end"] + shift[1]}
        return call("propose_edit", summary="Cut", ops=[{"op": op, **edges_, **extra}])

    return FakeProvider([call("find_words", query=query), propose, Reply("Done.")])


def planned_length(p: Any, rows: list[dict[str, Any]]) -> float:
    return edges.length(rows, p.edges.plan(rows))


@pytest.mark.parametrize(
    ("op", "query", "want", "kept"),
    [
        # in c2's planned tail: c2 ends at "the" and an exact piece plays from after "big"
        ("cut_range", "the big", [(38.85, 50.2), (51.0, 53.1)], None),
        # in c2's planned lead: before "we" and from after it
        ("cut_range", "we", [(38.85, 39.5), (39.8, 53.1)], None),
        # keep only the words: the other clips go
        ("keep_range", "went up the big hill", [(49.0, 51.6)], 2.6),
    ],
    ids=["tail", "lead", "keep"],
)
def test_a_range_op_at_find_words_edges_cuts_exactly_at_the_words(
    op: str, query: str, want: list[tuple[float, float]], kept: float | None
) -> None:
    """#1470: find_words, then a cut_range (keep_range) from in_edit to in_edit_end without
    exact: code puts both edges on the words and makes the op exact, so the cut is at the words
    also in the clip's planned tail or lead, and the edit loses exactly the words' span."""
    p = spoken_project()
    turn = run(range_at_hit(op, query), "cut those words", proj=p)
    prop = turn.view()["events"][-1]
    assert prop["kind"] == "proposal", turn.view()["events"]
    assert prop["ops"][0]["exact"] is True  # kept for the rebase on save
    got = [(r["start"], r["end"]) for r in prop["after"] if r["source"] == A and r.get("exact")]
    assert got == pytest.approx(want)
    before = planned_length(p, SEQ)
    if kept is None:
        span = next(h for h in turn.view()["events"] if h.get("name") == "find_words")["hits"][0]
        expected = before - (span["end"] - span["start"])
    else:
        expected = kept
    assert planned_length(p, prop["after"]) == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize(
    ("shift", "extra"),
    [
        ((0.0, 0.0), {"exact": False}),  # the model said no
        ((-0.3, -0.3), {}),  # both edges 0.3 s off the words
        ((0.0, 1.0), {}),  # one edge on a word, the other 1 s past it
    ],
    ids=["exact-false", "off-by-0.3", "one-edge-off"],
)
def test_a_range_op_not_wholly_at_find_words_edges_stays_plain(
    shift: tuple[float, float], extra: dict[str, Any]
) -> None:
    p = spoken_project()
    turn = run(range_at_hit("cut_range", "the big", shift, **extra), "cut those words", proj=p)
    prop = turn.view()["events"][-1]
    assert prop["kind"] == "proposal", turn.view()["events"]
    assert prop["ops"][0].get("exact", False) is False
    assert not any(r.get("exact") for r in prop["after"])


def test_a_range_op_with_both_edges_at_clip_edges_stays_plain() -> None:
    """#1470 F4: edges at a clip's edges are set but on no word; with no edge on a word the op
    is not made exact, even after a find_words search."""
    p = spoken_project()
    spans_ = amounts.edit_map(SEQ, p.edges.plan(SEQ))
    e0, e1 = spans_[[r["id"] for r in SEQ].index("c3")]
    op = {"op": "cut_range", "edit_from": e0, "edit_to": e1}
    fake = FakeProvider(
        [call("find_words", query="the big"), call("propose_edit", summary="Cut", ops=[op])]
    )
    turn = run(fake, "cut the crash", proj=p)
    prop = turn.view()["events"][-1]
    assert prop["kind"] == "proposal", turn.view()["events"]
    assert prop["ops"][0].get("exact", False) is False
    assert not any(r.get("exact") for r in prop["after"])


def test_the_edit_s_own_start_is_no_edge_and_the_other_edge_decides() -> None:
    """A cut from the edit's start to the end of "we" (in c2's lead): only that edge counts."""
    p = spoken_project()
    fake = range_at_hit("cut_range", "so we")
    fake.script[1] = lambda messages: call(
        "propose_edit",
        summary="Cut",
        ops=[{"op": "cut_range", "edit_from": 0, "edit_to": hit_row(messages)["in_edit_end"]}],
    )
    turn = run(fake, "cut the start", proj=p)
    prop = turn.view()["events"][-1]
    assert prop["kind"] == "proposal", turn.view()["events"]
    assert prop["ops"][0]["exact"] is True
    assert (prop["after"][0]["start"], prop["after"][0]["exact"]) == (39.8, True)


# A reordered edit as news_commentary's: B first (edit 0-30), then A 40-90 (edit 30-80), so
# the source second 46.8 of A plays at 36.8 s of the edit
LATER = [
    {"id": "r1", "source": B, "start": 0.0, "end": 30.0, "label": "b"},
    {"id": "r2", "source": A, "start": 40.0, "end": 90.0, "label": "a"},
]
# A 0-30 (edit 0-30), B 0-30, then A 40-70 (edit 60-90)
APART = [
    {"id": "r1", "source": A, "start": 0.0, "end": 30.0, "label": "a"},
    {"id": "r2", "source": B, "start": 0.0, "end": 30.0, "label": "b"},
    {"id": "r3", "source": A, "start": 40.0, "end": 70.0, "label": "a"},
]
GO = [(A, 46.8), (A, 48.2)]  # a hit the reordered edit plays at 36.8-38.2 s
LATE = [(A, 60.0), (A, 60.6)]  # and one at 50.0-50.6 s
SAME = [(B, 10.0), (B, 10.5)]  # B plays where it is in the source
EARLY = [(A, 5.0), (A, 5.6)]  # APART plays this one at 5.0 s, and GO at 66.8-68.2 s
# in LATER, a hit at 46.8-48.2 s of the edit: A at 56.8-58.2 s, where the source seconds of GO
# also lie in the edit
ALSO = [(A, 56.8), (A, 58.2)]
INSIDE = [(A, 55.0), (A, 60.0)]  # and one at 45-50 s, which holds 46.8-48.2 s but no edge of it
BEFORE = [(A, 55.0), (A, 56.8)]  # and one at 45-46.8 s, which ends where 46.8-48.2 s starts
# B 0-30, then A 40-50 and A 44-60: GO plays at 36.8-38.2 s and again at 52.8-54.2 s
TWICE = [
    {"id": "r1", "source": B, "start": 0.0, "end": 30.0, "label": "b"},
    {"id": "r2", "source": A, "start": 40.0, "end": 50.0, "label": "a"},
    {"id": "r3", "source": A, "start": 44.0, "end": 60.0, "label": "a"},
]
# A 20-25 (edit 0-5), then A 5-40 (edit 5-40), which plays A 22-23 at 22-23 s of the edit
ECHO = [
    {"id": "r1", "source": A, "start": 20.0, "end": 25.0, "label": "a"},
    {"id": "r2", "source": A, "start": 5.0, "end": 40.0, "label": "a"},
]
# B 0-30, then A 10-70 (edit 30-90): FIRST plays at 35-36 s, SECOND at 70-71 s
OFFSET = [
    {"id": "r1", "source": B, "start": 0.0, "end": 30.0, "label": "b"},
    {"id": "r2", "source": A, "start": 10.0, "end": 70.0, "label": "a"},
]
FIRST = [(A, 15.0), (A, 16.0)]
SECOND = [(A, 50.0), (A, 51.0)]


def source_cut(
    rows: list[dict[str, Any]],
    hits: list[tuple[str, float]],
    earlier: int = 0,
    **edges_: Any,
) -> tuple[dict[str, Any], str] | None:
    op = {"op": edges_.pop("op", "cut_range"), **edges_}
    turn = SimpleNamespace(_word_edges=hits, _earlier_words=earlier)
    return proposing.Proposing._cut_source_range(turn, op, rows, None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("rows", "hits", "given", "want"),
    [
        (LATER, GO, (46.8, 48.2), (36.8, 38.2)),  # both edges in source seconds
        (LATER, GO, (36.8, 48.2), (36.8, 38.2)),  # the start is right, the end is the source's
        (LATER, GO, (46.8, 38.2), (36.8, 38.2)),  # the other way round
        (LATER, GO + LATE, (46.8, 60.6), (36.8, 50.6)),  # the start of one hit, the end of next
        (LATER, GO, (36.8, 38.2), None),  # already the edit's seconds
        (LATER, SAME, (10.0, 10.5), None),  # in order, the two are the same
        (LATER, GO, (70.0, 71.0), None),  # no hit's edge
        (LATER, GO, (0.0, 48.2), None),  # the edit's start is no hit's edge
        (APART, EARLY + GO, (5.0, 48.2), None),  # 63 s for words that are 43 s apart
        (LATER, GO + ALSO, (46.8, 48.2), None),  # as edit seconds, it is other found words
        (LATER, GO + INSIDE, (46.8, 48.2), None),  # as edit seconds, it is in other found words
        (LATER, GO + BEFORE, (46.8, 48.2), None),  # as edit seconds, it starts where words end
        (TWICE, GO, (46.8, 48.2), None),  # the words play twice: which one is not certain
        (ECHO, [(A, 22.0), (A, 23.0)], (22.0, 23.0), None),  # the second play's edit seconds
        (OFFSET, FIRST, (15.0, 36.0), (35.0, 36.0)),  # one edge moved, the other one's own
        (OFFSET, FIRST + SECOND, (35.0, 51.0), None),  # one edge kept, one moved: two hits
    ],
    ids=[
        "both",
        "start-right",
        "end-right",
        "two-hits",
        "right",
        "in-order",
        "no-hit",
        "from-0",
        "long",
        "ambiguous-edges",
        "ambiguous-inside",
        "ambiguous-before",
        "plays-twice",
        "second-play",
        "one-edge",
        "one-edge-two-hits",
    ],
)
def test_a_range_given_in_the_source_seconds_of_hits_is_moved_to_the_edit_seconds(
    rows: list[dict[str, Any]],
    hits: list[tuple[str, float]],
    given: tuple[float, float],
    want: tuple[float, float] | None,
) -> None:
    """The model passes a find_words hit's start and end where the edit's seconds are asked:
    in a reordered edit that cuts other words. Each edge that is a hit's source time and plays
    at another time moves to it, exact; a range that is not wholly at hits, would be longer
    than the words, or is also a range of other found words in edit seconds, is left as given."""
    got = source_cut(rows, hits, edit_from=given[0], edit_to=given[1])
    if want is None:
        assert got is None
        return
    assert got is not None
    assert (got[0]["edit_from"], got[0]["edit_to"], got[0]["exact"]) == (*want, True)
    assert source_cut(rows, hits, **got[0]) is None  # a second pass changes nothing


def test_the_hits_of_an_earlier_message_do_not_move_a_range() -> None:
    """Only a find_words call of this turn lets code read a range as the words' source seconds."""
    assert source_cut(LATER, GO, edit_from=46.8, edit_to=48.2) is not None
    assert source_cut(LATER, GO, earlier=2, edit_from=46.8, edit_to=48.2) is None
    # #2211 review F2: words an earlier message found at 46.8-48.2 s of the edit make the
    # range right as it is, though this turn found words at those source seconds
    assert source_cut(LATER, ALSO + GO, earlier=2, edit_from=46.8, edit_to=48.2) is None


def test_a_keep_range_in_source_seconds_is_moved_and_the_line_says_what_changed() -> None:
    got = source_cut(LATER, GO, op="keep_range", start=46.8, end=48.2)
    assert got is not None
    assert got[0] == {"op": "keep_range", "edit_from": 36.8, "edit_to": 38.2, "exact": True}
    assert got[1] == (
        "The assistant kept 46.8 to 48.2 s of the edit, but those are the words' times in the "
        "source; Cutpoint kept 36.8 to 38.2 s, where the edit plays them."
    )
    # #2211 review F5: with one edge moved, the line names only that one
    got = source_cut(OFFSET, FIRST, edit_from=15.0, edit_to=36.0)
    assert got is not None
    assert got[1] == (
        "The assistant's start 15 s is the words' time in the source; Cutpoint cut 35 to 36 s, "
        "where the edit plays them."
    )


def _said_in_later() -> Any:
    said = {
        A: [
            _word("keep", 46.8, 47.4),
            _word("going", 47.5, 48.2),
            _word("never", 56.8, 57.4),
            _word("mind", 57.5, 58.2),
            _word("later", 60.0, 60.6),
        ]
    }
    p = project(LATER)
    p.words = said.get
    return p


GO_CUT = {"op": "cut_range", "edit_from": 46.8, "edit_to": 48.2}  # GO's source seconds
GO_FIND = call("find_words", query="keep going")
GO_EDIT = {"op": "cut_range", "edit_from": 36.8, "edit_to": 38.2}  # ... and its edit seconds
SECOND_CUT = {"op": "cut_range", "edit_from": 29.0, "edit_to": 31.0}


def _offer(event: dict[str, Any]) -> tuple[str, list[tuple[str, float, float]], list[Any]]:
    """A proposal as the page shows it: its line, its rows and its suggestions'."""

    def rows(p: dict[str, Any]) -> list[tuple[str, float, float]]:
        return [(r["source"], r["start"], r["end"]) for r in p.get("after") or []]

    offers = [(s["summary"], rows(s)) for s in event.get("suggestions") or []]
    return event["summary"], rows(event), offers


# message, the model's calls, whether the model's own proposal is shown at the end
DECIDED = {
    "refused": (  # F1: the move of the second cut is refused; the ops as written are too
        "cut keep going and later",
        [
            GO_FIND,
            call("find_words", query="later"),
            call(
                "propose_edit",
                summary="Cut both.",
                ops=[
                    {"op": "cut_range", "edit_from": 36.8, "edit_to": 38.2},
                    {"op": "cut_range", "edit_from": 60.0, "edit_to": 60.6},
                ],
            ),
        ],
        False,
    ),
    "built": (  # G1: the cut as written misses the opening's 10 s: code's own is shown
        "cut the first 10 seconds and where she says keep going",
        [GO_FIND, call("propose_edit", summary="Cut it.", ops=[GO_CUT])],
        False,
    ),
    "built-if-moved": (  # moved, the cut would miss the closing 10 s: shown as written
        "cut the last 10 seconds and where she says keep going",
        [GO_FIND, call("propose_edit", summary="Cut it.", ops=[GO_CUT])],
        False,
    ),
    "sent-back-kept": (  # sent back short of the length and kept; shown over a farther retry
        "cut the part where she says keep going and make it 120 seconds",
        [
            GO_FIND,
            call("propose_edit", summary="Cut it.", ops=[GO_CUT]),
            call(
                "propose_edit",
                summary="Cut it.",
                ops=[{"op": "cut_range", "edit_from": 10.0, "edit_to": 20.0}],
            ),
        ],
        False,
    ),
    "answer-offered": (  # sent back for the answer; offered as it was when none comes
        "why does she say keep going? cut that part",
        [GO_FIND, call("propose_edit", summary="Cut it.", ops=[GO_CUT])],
        False,
    ),
    "over-if-moved": (  # H1: fit_to's send-backs spent, moved it would be over the 77 s asked
        "take some off where she says keep going too, at most 77 seconds",
        [
            GO_FIND,
            *[call("propose_edit", summary="Cut it.", ops=[GO_CUT])] * 3,
            call("propose_edit", summary="Cut it.", ops=[GO_CUT, SECOND_CUT]),
        ],
        False,
    ),
    "moved-refused": (  # H2: once moved, the edit's own seconds would cut the same words again
        "cut the part where she says keep going",
        [GO_FIND, call("propose_edit", summary="Cut it.", ops=[GO_CUT, GO_EDIT])],
        False,
    ),
    "shown": (
        "cut the part where she says keep going",
        [GO_FIND, call("propose_edit", summary="Cut it.", ops=[GO_CUT])],
        True,
    ),
}


@pytest.mark.parametrize("case", list(DECIDED))
def test_the_turn_is_decided_on_the_ops_as_the_model_wrote_them(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2211 review F1, G1-G3: the repair changes where a cut lands, never whether or which
    proposal is shown. G1: "cut the first 10 seconds and ..." showed only the moved cut, which
    the move put in the opening, where code builds its own for the cut as written. Every request
    of the turn, the eval hook's keys and the proposal shown or offered are what they are with the
    repair switched off; only a proposal of the model's shown at once has the words' times. H1:
    with fit_to's send-backs spent, the moved cut was shown over the 77 s asked, with a "Fit to
    77 s" the cut as written does not get. H2: a move whose ops no longer apply is not shown."""
    msg, script, moved = DECIDED[case]
    sent, heard, shown = [], [], []
    for off in (proposing.SEND_BACK_OFF, {*proposing.SEND_BACK_OFF, "repair_cut_source"}):
        keys: list[str] = []
        monkeypatch.setattr(proposing, "SEND_BACK_OFF", frozenset(off))
        monkeypatch.setattr(proposing, "SEND_BACK_SEEN", lambda key, _ops, k=keys: k.append(key))
        fake = FakeProvider([*script, Reply("Done.")])
        events = run(fake, msg, proj=_said_in_later()).view()["events"]
        sent.append(json.dumps(fake.requests, sort_keys=True, default=str))
        heard.append([key for key in keys if key != "repair_cut_source"])
        shown.append([_offer(e) for e in events if e["kind"] == "proposal"])
    assert sent[0] == sent[1] and heard[0] == heard[1]
    if not moved:
        assert shown[0] == shown[1]
        return
    (on, on_rows, on_offers), (was, was_rows, was_offers) = shown[0][-1], shown[1][-1]
    assert len(shown[0]) == len(shown[1]) == 1 and "Cutpoint cut" not in was
    assert on_offers == was_offers == []
    assert was_rows == [(B, 0.0, 30.0), (A, 40.0, 56.8), (A, 58.2, 90.0)]
    assert on_rows == [(B, 0.0, 30.0), (A, 40.0, 46.8), (A, 48.2, 90.0)]
    assert on.startswith(
        "Cut it. The assistant cut 46.8 to 48.2 s of the edit, but those are the words' times "
        "in the source; Cutpoint cut 36.8 to 38.2 s, where the edit plays them."
    )


def _cuts(*ops: dict[str, Any], **kw: Any) -> Any:
    return call("propose_edit", summary=kw.pop("summary", "Cut it."), ops=list(ops), **kw)


_LATER = call("find_words", query="later")
_REMOVES = ({"op": "remove", "id": "r1"}, {"op": "remove", "id": "r2"})
_MIX = intent.Intent(edit=True, mix=True)
_CLEAR = intent.Intent(edit=True, remove=True, clear_model=True)
_TWO = (GO_CUT, SECOND_CUT)
# the cycle-3 review's turn shapes (#2211): message, the model's calls, the reading (None: read)
SHAPES = {
    "fit60": ("cut where she says keep going and make it 60 seconds", [_cuts(GO_CUT)] * 3, None),
    "fit78": ("cut where she says keep going and make it 78 seconds", [_cuts(GO_CUT)] * 2, None),
    "fit79": ("cut where she says keep going and make it 79 seconds", [_cuts(GO_CUT)], None),
    "fit60-closer": (
        "cut where she says keep going and make it 60 seconds",
        [_cuts(GO_CUT), _cuts(GO_CUT, {"op": "cut_range", "edit_from": 2.0, "edit_to": 20.0})],
        None,
    ),
    "q-answered": (
        "is later in here? and cut where she says keep going",
        [_LATER, _cuts(GO_CUT, answer="Yes, at 50 s.")],
        None,
    ),
    "q-then-answer": (
        "is later in here? and cut where she says keep going",
        [_LATER, _cuts(GO_CUT), _cuts(GO_CUT, answer="Yes.")],
        None,
    ),
    "q-never": (
        "is later in here? and cut where she says keep going",
        [_LATER, _cuts(GO_CUT), _cuts(GO_CUT)],
        None,
    ),
    "q-answered-edit-times": (
        "is later in here? and cut where she says keep going",
        [_LATER, _cuts(GO_CUT), _cuts(GO_EDIT, answer="Yes.")],
        None,
    ),
    "mix": ("make a mix and cut where she says keep going", [_cuts(GO_CUT)], _MIX),
    "mix60": (
        "make a 60 s mix and cut where she says keep going",
        [_cuts(GO_CUT)] * 2,
        intent.Intent(edit=True, mix=True, target_seconds=60.0),
    ),
    "mix-ranking": (
        "make a mix and cut where she says keep going",
        [call("preview_ranking", style="funny"), _cuts(GO_CUT)],
        _MIX,
    ),
    "clear-with-cut": (
        "start over and cut where she says keep going",
        [_cuts(GO_CUT, *_REMOVES), _cuts(GO_CUT)],
        _CLEAR,
    ),
    "clear-alone-then-cut": (
        "start over and cut where she says keep going",
        [_cuts(*_REMOVES), _cuts(GO_CUT)],
        _CLEAR,
    ),
    "cut-then-clear": (
        "start over and cut where she says keep going",
        [_cuts(GO_CUT), _cuts(*_REMOVES)],
        _CLEAR,
    ),
    "two-cuts": (
        "cut where she says keep going and the dull bit",
        [_cuts(GO_CUT, {"op": "cut_range", "edit_from": 10.0, "edit_to": 20.0})],
        None,
    ),
    "keep": (
        "keep only where she says keep going",
        [_cuts({"op": "keep_range", "edit_from": 46.8, "edit_to": 48.2})],
        None,
    ),
    "cut-seconds-trims": (
        "cut 10 seconds including where she says keep going",
        [_cuts(GO_CUT, {"op": "trim", "id": "r1", "start": 5.0})],
        None,
    ),
    "cut-seconds-two": ("take 10 seconds off, where she says keep going too", [_cuts(*_TWO)], None),
    "cut-seconds-edit-times": (
        "take 10 seconds off, where she says keep going too",
        [_cuts(GO_EDIT, SECOND_CUT)],
        None,
    ),
    "overlap": (
        "cut where she says keep going",
        [_cuts(GO_CUT, {"op": "cut_range", "edit_from": 36.0, "edit_to": 39.0})],
        None,
    ),
    "both-versions": ("cut where she says keep going", [_cuts(GO_CUT, GO_EDIT)], None),
    "cut-then-remove": ("cut where she says keep going", [_cuts(GO_CUT, _REMOVES[0])], None),
    "trim-into": (
        "cut where she says keep going",
        [_cuts({"op": "trim", "id": "r2", "start": 47.0}, GO_CUT)],
        None,
    ),
    "longer": ("cut where she says keep going, make it longer", [_cuts(GO_CUT)] * 2, None),
    "ending": ("cut the ending where she says keep going", [_cuts(GO_CUT)] * 2, None),
    "opening": ("cut the opening where she says keep going", [_cuts(GO_CUT)] * 2, None),
    "dialogue": (
        "cut where she says keep going but keep the dialogue whole",
        [_cuts(GO_CUT)] * 2,
        None,
    ),
    "at-most-77": (
        "take some off where she says keep going too, at most 77 seconds",
        [_cuts(*_TWO)] * 3,
        None,
    ),
    "at-least-77": (
        "take some off where she says keep going too, at least 77 seconds",
        [_cuts(*_TWO)] * 3,
        None,
    ),
    "make-77": (
        "take some off where she says keep going too, make it 77 seconds",
        [_cuts(*_TWO)] * 3,
        None,
    ),
    "make-76": (
        "take some off where she says keep going too, make it 76 seconds",
        [_cuts(*_TWO)] * 3,
        None,
    ),
    "at-most-77-backs-spent": (
        "take some off where she says keep going too, at most 77 seconds",
        [*[_cuts(GO_CUT)] * 3, _cuts(*_TWO)],
        None,
    ),
    "make-75-backs-spent": (
        "take some off where she says keep going too, make it 75 seconds",
        [*[_cuts(GO_CUT)] * 3, _cuts(*_TWO)],
        None,
    ),
}


class _Reads:
    """A reader that reads every message as ``reading``."""

    def __init__(self, reading: intent.Intent) -> None:
        self.reading = reading

    def read(self, text: str, cancelled: Any = None) -> intent.Intent:
        return self.reading


@pytest.mark.parametrize("case", list(SHAPES))
def test_the_repair_on_or_off_sends_shows_and_offers_the_same(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2211 review H1: the repair may change only where a cut lands, so a turn's every request,
    the eval hook's keys, the replies and refusals and each proposal with its suggestions are
    what they are with the repair off; a moved proposal differs only in its times and line, its
    suggestions only in their times."""
    msg, script, reading = SHAPES[case]
    sent, heard, seen = [], [], []
    for off in (proposing.SEND_BACK_OFF, {*proposing.SEND_BACK_OFF, "repair_cut_source"}):
        keys: list[str] = []
        monkeypatch.setattr(proposing, "SEND_BACK_OFF", frozenset(off))
        monkeypatch.setattr(proposing, "SEND_BACK_SEEN", lambda key, _ops, k=keys: k.append(key))
        fake = FakeProvider([GO_FIND, *script, Reply("Done."), Reply("Done.")])
        kw = {"reader": _Reads(reading)} if reading is not None else {}
        turn = session.Turn(fake, _said_in_later(), msg, **kw)
        turn.start()
        assert turn.done.wait(10)
        sent.append(json.dumps(fake.requests, sort_keys=True, default=str))
        heard.append([key for key in keys if key != "repair_cut_source"])
        seen.append(
            [
                (e["kind"], _offer(e) if e["kind"] == "proposal" else e.get("text") or "")
                for e in turn.view()["events"]
                if e["kind"] in ("proposal", "rejected", "reply")
            ]
        )
    assert sent[0] == sent[1] and heard[0] == heard[1]
    assert [kind for kind, _ in seen[0]] == [kind for kind, _ in seen[1]]
    for (kind, on), (_, was) in zip(seen[0], seen[1], strict=True):
        if kind != "proposal" or "where the edit plays them" not in on[0]:
            assert on == was
        else:  # moved: the same suggestions, by label
            assert [s.split(".")[0] for s, _ in on[2]] == [s.split(".")[0] for s, _ in was[2]]


def test_a_suggestion_in_source_seconds_is_left_as_the_model_gave_it() -> None:
    """#2211 review F6: a suggestion has no line to say what code moved, so its cut at the
    words' source seconds cuts those seconds of the edit, as the model gave them."""
    right = {"op": "cut_range", "edit_from": 36.8, "edit_to": 38.2, "exact": True}
    cut = {"op": "cut_range", "edit_from": 46.8, "edit_to": 48.2}
    given = [{"label": "Cut the words", "ops": [cut]}]
    fake = FakeProvider(
        [
            call("find_words", query="keep going"),
            call("propose_edit", summary="Cut it.", ops=[right], suggestions=given),
            Reply("Done."),
        ]
    )
    turn = run(fake, "cut the part where she says keep going", proj=_said_in_later())
    prop = turn.view()["events"][-1]
    sug = next(s for s in prop["suggestions"] if s["summary"] == "Cut the words")
    assert [(r["source"], r["start"], r["end"]) for r in sug["after"]] == [
        (B, 0.0, 30.0),
        (A, 40.0, 56.8),
        (A, 58.2, 90.0),
    ]


def test_a_cut_at_the_source_seconds_of_words_cuts_those_words_and_the_summary_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model sends the hit's start and end as the edit's seconds, in an edit where the words
    play 10 s earlier: 46.8-48.2 s of the edit is other words of the same clip. The cut removes the
    words found, and the proposal says what code changed."""
    keys: list[str] = []
    monkeypatch.setattr(proposing, "SEND_BACK_SEEN", lambda key, _ops: keys.append(key))
    cut = {"op": "cut_range", "edit_from": 46.8, "edit_to": 48.2}
    fake = FakeProvider(
        [
            call("find_words", query="keep going"),
            call("propose_edit", summary="Cut it.", ops=[cut]),
            Reply("Done."),
        ]
    )
    turn = run(fake, "cut the part where she says keep going", proj=_said_in_later())
    prop = turn.view()["events"][-1]
    assert prop["kind"] == "proposal", turn.view()["events"]
    assert [(r["source"], r["start"], r["end"]) for r in prop["after"]] == [
        (B, 0.0, 30.0),
        (A, 40.0, 46.8),
        (A, 48.2, 90.0),
    ]
    assert keys == ["repair_cut_source"] and len(fake.requests) == 2  # no send-back
    assert prop["summary"].startswith(
        "Cut it. The assistant cut 46.8 to 48.2 s of the edit, but those are the words' times in "
        "the source; Cutpoint cut 36.8 to 38.2 s, where the edit plays them."
    )


def test_a_cut_is_left_alone_when_the_turn_searched_no_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a find_words call in the turn the same op is the model's own seconds."""
    keys: list[str] = []
    monkeypatch.setattr(proposing, "SEND_BACK_SEEN", lambda key, _ops: keys.append(key))
    cut = {"op": "cut_range", "edit_from": 46.8, "edit_to": 48.2}
    fake = FakeProvider([call("propose_edit", summary="Cut it.", ops=[cut]), Reply("Done.")])
    turn = run(fake, "cut from 46.8 to 48.2", proj=_said_in_later())
    prop = turn.view()["events"][-1]
    assert "repair_cut_source" not in keys
    assert "Cutpoint cut" not in prop.get("summary", "")


# What the model is sent, as origin/main's code (ceb6e570) builds it: the sha256 of the first
# request and of the second, which holds the find_words result, as sorted-key JSON
MODEL_SENT = "9f64d1049b690b2a6922b4658f970a62436ede574c329e4f9af786d1f3de9edf"


def test_what_the_model_is_sent_is_what_it_was_before_the_cut_repair() -> None:
    """The cut repair is code only: the system text, the rules, the tool definitions and a
    find_words result are byte for byte what origin/main sent."""
    fake = FakeProvider([call("find_words", query="the big"), Reply("ok")])
    run(fake, "cut the part where she says the big", proj=spoken_project())
    sent = json.dumps(fake.requests[:2], sort_keys=True, default=str).encode()
    assert hashlib.sha256(sent).hexdigest() == MODEL_SENT


@needs_ffmpeg
def test_a_range_op_made_exact_at_words_pins_the_clip_that_would_run_on(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1464 through #1470: with 1.5 s pads r0 3.0-4.0 plays 2.1-5.5 and r1 7.0-8.0 plays
    6.45-9.5 (its lead starts a breath before "hey"); that lead held r0's tail at 5.5. A cut of
    "hey" in r1's lead that code made exact leaves r1 an exact stub of that lead, and r0's tail
    would run on over footage the edit did not play. That was refused; r0 keeps its planned
    edges now (pinned) and the cut goes through, exactly at the words (#1705)."""
    said = [_word("w", s, e) for s, e in [(1.0, 1.5), (1.6, 2.0), (5.0, 5.5), (5.6, 6.0)]]
    said += [_word("hey", 6.6, 6.9), _word("w", 7.1, 7.6)]
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: said)
    folder = home / "projects" / "p"
    write(folder / "highlights.json", json.dumps({"style": "action", "candidates": []}))
    planner = edges.EdgePlanner(folder, resolve=Path).timed(
        edges.Timing(
            smart_tail=False, options=edges.ExportOptions(extend_start=1.5, extend_end=1.5)
        )
    )
    src = str(video)
    rows = [
        {"id": "r0", "source": src, "start": 3.0, "end": 4.0, "label": "r0"},
        {"id": "r1", "source": src, "start": 7.0, "end": 8.0, "label": "r1"},
    ]
    assert planner.plan(rows) == {"r0": pytest.approx((2.1, 5.5)), "r1": pytest.approx((6.45, 9.5))}
    p = session.Project([], rows, ops.Durations({src: 10.0}, lambda _p: None), "", "k")
    p.edges, p.words = planner, {src: said}.get
    turn = run(range_at_hit("cut_range", "hey"), "cut where he says hey", proj=p)
    events = turn.view()["events"]
    assert not any(e["kind"] == "rejected" for e in events), events
    prop = next(e for e in events if e["kind"] == "proposal")
    assert prop["ops"][0]["exact"] is True
    after = {r["id"]: r for r in prop["after"]}
    assert (after["r0"]["start"], after["r0"]["end"], after["r0"]["exact"]) == pytest.approx(
        (2.1, 5.5, True)
    )
    hey = [(r["start"], r["end"]) for r in prop["after"] if r["id"] != "r0"]
    assert hey == pytest.approx([(6.45, 6.6), (6.9, 9.5)])  # cut at the words, both pieces exact
    assert "1 clip next to it keeps its edges" in json.dumps(prop)


def pin_new_refusing(before, planned, after, planner, pins):
    """:func:`ops._pin_new` failing wherever it would pin a clip (#1705's guard)."""
    rows, got = _PIN_NEW(before, planned, after, planner, pins)
    if got.pinned:
        got.refused = True
        return after, got
    return rows, got


_PIN_NEW = ops._pin_new


def at_words(
    op: dict[str, Any], rows: list[dict[str, Any]], hits: list[tuple[str, float]], planner=None
) -> dict[str, Any]:
    """``op`` as :meth:`Proposing._range_at_words` leaves it, with ``hits`` the find_words
    edges of the turn."""
    turn = SimpleNamespace(_word_edges=hits)
    return proposing.Proposing._range_at_words(turn, op, rows, planner)  # type: ignore[arg-type]


@needs_ffmpeg
def test_the_advised_start_at_a_clip_edge_stays_exact_and_cuts_only_what_was_asked(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1470 F1: with 1.5 s pads r0 3.0-4.0 plays 2.1-5.5 and r1 7.0-8.0 plays 6.1-9.5 (edit
    3.4-6.8). A hit 6.3-7.2 cut without exact is made exact; r0, whose tail would run on to
    r1's stub of its lead (6.1-6.3), keeps its planned edges (#1705). Where pinning r0 fails it
    is refused (#1469), with the advice to start the cut at edit_from 3.4, where r1 begins.
    Sent as advised, again without
    exact, that clip edge counts as set and the end is on the word: the op is exact and cuts
    r1's lead up to the word (1.1 s), keeping both clips (r0 pinned at its plan), instead of a
    plain cut that removes r1."""
    said = [_word("w", s, e) for s, e in [(1.0, 1.5), (1.6, 2.0), (5.0, 5.5), (5.6, 6.0)]]
    said += [_word("w", 7.1, 7.6)]
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: said)
    folder = home / "projects" / "p"
    write(folder / "highlights.json", json.dumps({"style": "action", "candidates": []}))
    planner = edges.EdgePlanner(folder, resolve=Path).timed(
        edges.Timing(
            smart_tail=False, options=edges.ExportOptions(extend_start=1.5, extend_end=1.5)
        )
    )
    src = str(video)
    rows = [
        {"id": "r0", "source": src, "start": 3.0, "end": 4.0, "label": "r0"},
        {"id": "r1", "source": src, "start": 7.0, "end": 8.0, "label": "r1"},
    ]
    hits = [(src, 6.3), (src, 7.2)]
    d = ops.Durations({src: 10.0}, lambda _p: None)
    first = at_words({"op": "cut_range", "edit_from": 3.6, "edit_to": 4.5}, rows, hits, planner)
    assert first["exact"] is True
    out = ops.apply_ops(rows, [first], [], d, planner=planner)
    assert out.error is None, out.error
    got = [(r["start"], r["end"], r.get("exact")) for r in out.after]
    assert got == pytest.approx([(2.1, 5.5, True), (6.1, 6.3, True), (7.2, 9.5, True)])
    with monkeypatch.context() as m:
        m.setattr(ops.walls, "_pin_new", pin_new_refusing)
        refused = ops.apply_ops(rows, [first], [], d, planner=planner).error
    assert refused is not None and ops.CUT_FIX_START.format(at=3.4) in refused
    advised = {"op": "cut_range", "edit_from": 3.4, "edit_to": 4.5}
    again = at_words(advised, rows, hits, planner)
    assert again == {**advised, "exact": True}
    out = ops.apply_ops(rows, [again], [], d, planner=planner)
    assert out.error is None, out.error
    assert [(r["id"], r["start"], r["end"]) for r in out.after] == [
        ("r0", 2.1, 5.5),  # pinned at its planned edges
        ("r1", 7.2, 9.5),
    ]
    cut = edges.length(rows, planner.plan(rows)) - edges.length(out.after, planner.plan(out.after))
    assert cut == pytest.approx(1.1, abs=0.01)


def test_an_edge_shown_rounded_past_its_row_s_end_still_finds_the_word() -> None:
    """#1470 F2 (a): a hit 11.5-12.06 ends where r0 ends (edit 2.06), shown as in_edit_end
    2.1, which is in r1. r0 is within 0.1 s of it, so the edge goes onto the word."""
    rows = [
        {"id": "r0", "source": A, "start": 10.0, "end": 12.06, "label": "a"},
        {"id": "r1", "source": B, "start": 0.0, "end": 5.0, "label": "b"},
    ]
    op = {"op": "cut_range", "edit_from": 1.5, "edit_to": 2.1}
    got = at_words(op, rows, [(A, 11.5), (A, 12.06)])
    assert got == {**op, "edit_to": pytest.approx(2.06), "exact": True}


def test_an_edge_is_never_moved_onto_a_word_the_row_next_to_it_does_not_play() -> None:
    """#1470 F2 (b): a hit edge at 29.95, 0.05 s before r1 plays from 30. An edge at edit 1.97,
    near r0's end, would land at 1.95 in r0 (its source 11.95): no row plays that word, so the
    op stays plain."""
    rows = [
        {"id": "r0", "source": A, "start": 10.0, "end": 12.0, "label": "a"},
        {"id": "r1", "source": A, "start": 30.0, "end": 35.0, "label": "b"},
    ]
    op = {"op": "cut_range", "edit_from": 1.97, "edit_to": 3.0}
    assert at_words(op, rows, [(A, 29.95), (A, 31.0)]) == op


def rules_of(fake: FakeProvider) -> str:
    return fake.requests[0]["messages"][0]["content"]


def test_a_cut_time_turn_ends_its_rules_with_how_to_cut_the_time() -> None:
    noop = call("propose_edit", summary="Sorted", ops=[{"op": "sort", "by": "score"}])
    for text, rule in (
        ("trim 6 seconds", "\nThe user asks to cut 6 s: use shorten or cut_range, not trim or "
         "remove; code picks the edges."),
        ("shorten every clip by 2 seconds", prompting.CUT_RULE_ANY),
        ("shorten clip 3 by 4 seconds", prompting.CUT_RULE_ANY),  # one clip named
        ("trim 5 s off the end of m2", prompting.CUT_RULE_ANY),
        ("take 30 seconds off the end", prompting.CUT_RULE_ANY),
        # the edge the regexes read, with no reading of the model (#1830)
        ("trim the first 5 minutes", prompting.CUT_FROM_RULE.format(seconds=300, where="start")),
        ("trim the last minute", prompting.CUT_FROM_RULE.format(seconds=60, where="end")),
        ("make it 30 s longer", ""),
        ("what would you trim?", ""),  # advice: no edit
    ):  # fmt: skip
        fake = FakeProvider([noop])
        run(fake, text)
        assert rules_of(fake).endswith(rule or "picks the edges.") is bool(rule), text


def trims(*positions: int) -> Callable[[list[dict[str, Any]]], Any]:
    """A proposal that trims 3 s off the end of the clips at ``positions``, by their short ids."""

    def reply(messages: list[dict[str, Any]]) -> Any:
        text = "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))
        sids = [re.search(rf'"pos":\s*{n},\s*"id":\s*"(m\d+)"', text)[1] for n in positions]
        ops = [{"op": "trim", "id": sid, "end_delta": -3} for sid in sids]
        return call("propose_edit", summary="Trimmed", ops=ops)

    return reply


def test_a_trim_on_a_cut_time_turn_comes_with_a_suggestion_to_cut_exactly() -> None:
    turn = run(FakeProvider([trims(1, 3)]), "trim 6 s")
    event = turn.view()["events"][-1]
    assert event["kind"] == "proposal", turn.view()["events"]
    (own,) = event["suggestions"]
    assert own["summary"] == "Cut exactly 6 s. Shortened 3 clips by 6 s in all (6 s asked)."
    assert own["ops"] == [{"op": "shorten", "seconds": 6.0}] and "adjustments" not in own
    assert own["length"] == pytest.approx(18.0)
    used = {"op": "shorten", "seconds": 6}
    turn = run(FakeProvider([call("propose_edit", summary="Cut", ops=[used])]), "trim 6 s")
    assert turn.view()["events"][-1]["suggestions"] == []  # code picked the edges already
    turn = run(FakeProvider([trims(1, 3)]), "trim the first clip")
    assert turn.view()["events"][-1]["suggestions"] == []  # no amount asked
    turn = run(FakeProvider([trims(1)]), "trim 6 s")
    assert turn.view()["events"][-1]["suggestions"] == []  # one clip trimmed: maybe its cut
    turn = run(FakeProvider([trims(2)]), "trim 2 seconds off the second clip")
    assert turn.view()["events"][-1]["suggestions"] == []  # one clip named: no amount read
    p = project()  # every clip is all talk: its cut edges are sticky, so a shorten takes all 6 s
    talk = {A: said(39.0, *[0.5] * 24) + said(59.0, *[0.5] * 24), B: said(4.0, *[0.5] * 12)}
    p.edges = PurePlanner(talk, {})  # type: ignore[assignment]
    turn = run(FakeProvider([trims(1, 3)]), "trim 6 s", proj=p)
    [suggestion] = turn.view()["events"][-1]["suggestions"]
    assert suggestion["summary"].startswith("Cut exactly 6 s. Shortened 3 clips by 6 s in all")


@pytest.mark.parametrize(
    ("text", "built", "line"),
    [
        (
            "trim 0.25 minutes",
            {"op": "shorten", "seconds": 15.0},
            "Shortened by 15 s as you asked",
        ),
        # #2008: the edge is read (cut_from), so code's shorten of the part takes it
        (
            "trim 0.25 minutes from the start",
            {"op": "shorten", "seconds": 15.0, "from": "start"},
            proposing.SHORTEN_LINE,
        ),
    ],
)
def test_a_shorten_by_the_minutes_said_gets_code_s_shorten_of_the_seconds(
    text: str, built: dict, line: str
) -> None:
    """ "trim 0.25 minutes" read as 15 s, ``"seconds": 0.25`` given: code's 15 s first, the
    model's proposal its second choice (it was sent back before)."""
    slip = {"op": "shorten", "seconds": 0.25}
    fake = FakeProvider([call("propose_edit", summary="Cut", ops=[slip])] * 2)
    turn = run(fake, text)
    assert len(fake.requests) == 1  # code builds the shorten read: nothing sent back
    event = turn.view()["events"][-1]
    assert event["kind"] == "proposal"
    assert event["ops"] == [built]
    assert event["summary"].startswith(line), event["summary"]
    assert event["suggestions"][0]["ops"] == [slip]


def proposes(*given: dict[str, Any]) -> Callable[[list[dict[str, Any]]], Any]:
    """A proposal of the ops ``given``; ``"ids": [1]`` names clips by their edit position."""

    def reply(messages: list[dict[str, Any]]) -> Any:
        text = "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))
        out = []
        for op in given:
            op = dict(op)
            if "ids" in op:
                op["ids"] = [
                    re.search(rf'"pos":\s*{n},\s*"id":\s*"(m\d+)"', text)[1] for n in op["ids"]
                ]
            out.append(op)
        return call("propose_edit", summary="Shortened", ops=out)

    return reply


def reads(**fields: Any) -> IntentReader:
    """An intent reader whose model reads ``fields`` in the message (the rest empty or null)."""
    reply = {"v": INTENT_VERSION, **EMPTY, "edit": True, **fields}
    return IntentReader(FakeProvider([Reply(json.dumps(reply), [], {})] * 2))


TO6 = "shorten the first clip to 6 seconds"
OFF6 = {"op": "shorten", "seconds": 6, "ids": [1]}


@pytest.mark.parametrize(
    ("text", "clip_seconds", "given", "rebuilt", "line"),
    [
        (TO6, 6, [OFF6], 0, "Made the clip 6 s long as you asked (the assistant took 6 s off"),
        ("make the clips 6 s long", 6, [{"op": "shorten", "seconds": 6}], 0, "Made each clip 6 s"),
        # #2214: with no reader, or a reading of no clip length, the regexes alone decide nothing
        (TO6, None, [OFF6], None, None),
        (TO6, "null", [OFF6], None, None),
        ("shorten the first clip by about 6 s", None, [OFF6], None, None),
        # the model's reading alone does not do: "by 6 seconds" is no clip's length
        ("shorten the first clip by 6 seconds", 6, [OFF6], None, None),
        (TO6, 6, [{**OFF6, "seconds": 4}], None, None),  # another amount
        (TO6, 6, [{"op": "shorten", "seconds": 6}], None, None),  # to would cut every clip
        ("shorten the first clip to 6 s and the last by 6 s", 6, [OFF6], None, None),
        # a shorten off an edge is left as it is, beside the one rebuilt
        (TO6, 6, [{**OFF6, "from": "end", "ids": [2]}, OFF6], 1, "Made the clip 6 s long"),
        (TO6, 6, [OFF6, {"op": "fit_to", "seconds": 60}], None, None),
        ("shorten the first clip at 0:10 to 6 seconds", 6, [OFF6], None, None),
        # the 4 s clip: code's shorten to 6 s does not apply
        ("shorten the second clip to 6 seconds", 6, [{**OFF6, "ids": [2]}], None, None),
    ],
)
def test_a_shorten_by_the_clip_length_asked_gets_code_s_shorten_to_it(
    text: str, clip_seconds: Any, given: list[dict], rebuilt: int | None, line: str | None
) -> None:
    """ "shorten the first clip to 30 seconds" proposed as ``"seconds": 30``: code's shorten
    ``to`` that length first when the English regexes and the model's own reading both read it
    (#2214: "by about 30 s" read by the regexes alone put a wrong ``to`` first), the model's
    proposal its second choice, nothing sent back. With no reader, a reading of no clip length,
    a change ("by 6 s"), another amount, no ids for one clip named, the amount said twice, a
    fit_to, a clock or a clip already shorter, the model's proposal stands; a shorten off an
    edge is left as it is."""
    fake = FakeProvider([proposes(*given)] * 2)
    if clip_seconds is None:
        reader = None
    else:
        reader = reads(clip_seconds=None if clip_seconds == "null" else clip_seconds)
    turn = session.Turn(fake, project(), text, reader=reader)
    turn.start()
    assert turn.done.wait(10)
    assert len(fake.requests) == 1
    event = turn.view()["events"][-1]
    assert event["kind"] == "proposal", turn.view()["events"]
    shown = event["ops"]
    for n, (op, want) in enumerate(zip(shown, given, strict=True)):
        if n == rebuilt:
            assert op["to"] == 6 and "seconds" not in op, shown
        else:
            assert {k: v for k, v in op.items() if k != "ids"} == {
                k: v for k, v in want.items() if k != "ids"
            }, shown
    if line is None:
        assert not event["summary"].startswith("Made"), event["summary"]
        return
    assert event["summary"].startswith(line), event["summary"]
    assert event["suggestions"][0]["ops"][rebuilt]["seconds"] == 6


# -- the property: no op puts a planned edge that is not exact inside speech, talk or an event ----

LENGTH = 300.0
KINDS = ("add", "add_edges", "add_range", "remove", "move", "trim", "order", "sort", "color")
KINDS += ("cut_range", "keep_range", "cut_words")
# an add's edges in source seconds leave a dialogue stretch or an event span for its nearer
# side (#1375; the speech-aware pass moves them out of an utterance only). A plain trim's edge is
# sticky where asked, as a drag (#1691): :func:`inside` leaves it out


def speech(rng: random.Random, t: float) -> list[dict]:
    """Invented speech that runs on from ``t`` for 20-60 s: words that touch or nearly do and
    sentences that end every few seconds with a pause under ``chain_gap``, one utterance."""
    words: list[dict] = []
    end = t + rng.uniform(20.0, 60.0)
    while t < end:
        for i in range(n := rng.randint(4, 12)):
            length = rng.uniform(0.1, 0.5)
            words.append({"word": f" w{i}" + "." * (i == n - 1), "start": t, "end": t + length})
            t += length + rng.choice([0.0, 0.0, rng.uniform(0.01, 0.1)])
        t = words[-1]["end"] + rng.uniform(0.1, 0.55)
    return words


def world(seed: int, talky: bool = False) -> tuple[PurePlanner, list[dict], list[dict]]:
    """Invented talk, dialogue and events on source A with quiet gaps, and a sequence and
    moments whose ranges start and end in the gaps. ``talky``: the talk runs on for 20-60 s
    (:func:`speech`) and the source is twice as long."""
    rng = random.Random(seed)
    length = 2 * LENGTH if talky else LENGTH
    words: list[dict] = []
    events: list[dict] = []
    gaps, t = [], 2.0
    while t < length - 20:
        gap = rng.uniform(3.0, 8.0)
        gaps.append((t, t + gap))
        t += gap
        kind = rng.choice(["talk", "talk", "dialogue", "event"])
        if kind == "event":
            e = rng.choice(
                [
                    {"kind": "ocr", "type": "kill", "details": {"player": "P1"}, "end": t + 3},
                    {"kind": "audio", "label": "Cheering", "confidence": 0.5, "end": t + 2},
                    {"kind": "audio", "label": "Laughter", "confidence": 0.5, "end": t + 1,
                     "_tail_s": 3.0},
                ]
            )  # fmt: skip
            events.append({**e, "source": A, "start": t})
            t = payoff_span(events[-1], EventTailSettings())[1]
            continue
        start = t
        if talky and kind == "talk":
            words += speech(rng, t)
            t = words[-1]["end"]
            continue
        for _ in range(rng.randint(2, 3) if kind == "dialogue" else 1):
            words += said(t, *(rng.uniform(0.2, 0.5) for _ in range(rng.randint(2, 8))))
            t = words[-1]["end"] + rng.uniform(0.8, 1.5)
        t = words[-1]["end"]
        if kind == "dialogue":
            events.append(
                {"kind": "text", "type": "dialogue", "source": A, "start": start, "end": t}
            )
    points = sorted(rng.uniform(a + 0.6, b - 0.6) for a, b in rng.sample(gaps, 14))
    moments = [
        {"id": f"k{i}", "source": A, "start": points[2 * i], "end": points[2 * i + 1], "label": "x"}
        for i in range(7)
    ]
    for m in moments:
        m["score"] = rng.randint(0, 100)
    seq = [dict(m) for m in rng.sample(moments, 5)]
    return PurePlanner({A: words}, {A: events}, length), seq, moments


def random_op(kind: str, rng: random.Random, seq: list, moments: list, total: float) -> dict:
    ids = [r["id"] for r in seq]
    spare = next(m for m in moments if m["id"] not in ids)
    row = rng.choice(seq)
    a, b = sorted(rng.uniform(0, total) for _ in range(2))
    return {
        "add": {"op": "add", "id": spare["id"], "at": rng.randint(1, 6)},
        "add_edges": {"op": "add", "id": spare["id"], "start": spare["start"] + rng.uniform(-5, 5),
                      "end": spare["end"] + rng.uniform(-5, 5)},
        "add_range": {"op": "add_range", "source": A, "start": a, "end": a + rng.uniform(1, 9)},
        "remove": {"op": "remove", "id": row["id"]},
        "move": {"op": "move", "id": row["id"], "to": rng.randint(1, 5)},
        "trim": {"op": "trim", "id": row["id"], "start_delta": rng.uniform(-4, 4),
                 "end_delta": rng.uniform(-4, 4)},
        "order": {"op": "order", "ids": rng.sample(ids, len(ids))},
        "sort": {"op": "sort", "by": rng.choice(ops.SORT_KEYS)},
        "color": {"op": "color", "mode": "auto"},
        "cut_range": {"op": "cut_range", "edit_from": a, "edit_to": b + 0.5},
        "keep_range": {"op": "keep_range", "edit_from": a, "edit_to": b + 0.5},
        "cut_words": {"op": "cut_range", "edit_from": a, "edit_to": b + 0.5},
        **{f"shorten_{m}": {"op": "shorten", "from": m,
                            "seconds": rng.uniform(0.3, 4) if m == "each"
                            else rng.uniform(0.05, 0.6) * total}
           for m in ops.SHORTEN_FROM},
    }[kind]  # fmt: skip


def found_words(planner: PurePlanner, seq: list, op: dict) -> list[tuple[str, float]]:
    """find_words hits for a ``cut_words`` case: the start of a talk word in a row of ``seq``
    (not in a dialogue stretch or an event), just past the op's start; the op starts there."""
    edges = planner.plan(seq)
    spans = amounts.edit_map(seq, edges)
    held = [(s, e) for s, e, k in planner.protected(A) if k != "utterance"]
    for r, (e0, e1) in zip(seq, spans, strict=True):
        for w in planner.said[A]:
            t = w["start"]
            if r["start"] < t < r["end"] - 1 and not any(s <= t <= e for s, e in held):
                at = e0 + t - edges[r["id"]][0]
                if at < e1 - 1:
                    op["edit_from"] = max(at - WORD_EDGE_S / 2, 0.0)
                    op["edit_to"] = max(op["edit_to"], op["edit_from"] + 1)
                    return [(A, t)]
    return []


def inside(planner: PurePlanner, rows: list[dict]) -> list[str]:
    """Each planned edge of a row that is not exact that falls inside a word or a span; a
    sticky edge (one a plain trim moved, #1691) stays where it was asked, as a drag."""
    held = [(w["start"], w["end"], "word") for w in planner.said[A]] + planner.protected(A)
    bad = []
    for r in rows:
        planned = zip(("start", "end"), planner.plan([r])[r["id"]], strict=True)
        for edge, t in planned if not r.get("exact") else ():
            if r.get(f"sticky_{edge}") is True:
                continue
            bad += [f"{r['id']} edge {t:.2f} in {k} {s:.2f}-{e:.2f}" for s, e, k in held
                    if s + EPS < t < e - EPS]  # fmt: skip
    return bad


SHORTEN_KINDS = ("shorten_start", "shorten_end", "shorten_each", "shorten_evenly")
RANGE_KINDS = ("cut_range", "keep_range", "cut_words", *SHORTEN_KINDS)
CASES = [
    pytest.param(kind, seed, id=f"{kind}-{seed}")
    for seed in range(18)
    for kind in KINDS
    if kind not in RANGE_KINDS
]


@pytest.mark.parametrize(("kind", "seed"), CASES)
def test_no_op_puts_a_planned_edge_inside_speech_talk_or_an_event(kind: str, seed: int) -> None:
    planner, seq, moments = world(seed)
    assert inside(planner, seq + moments) == []  # the world is right to begin with
    total = amounts.edit_map(seq, planner.plan(seq))[-1][1]
    op = random_op(kind, random.Random(seed * 31 + len(kind)), seq, moments, total)
    hits = found_words(planner, seq, op) if kind == "cut_words" else []
    d = ops.Durations({A: LENGTH, B: 30.0}, lambda _p: None)
    out = ops.apply_ops(seq, [op], moments, d, planner=planner, words=hits)
    if out.error:  # a random trim may make a clip too short: no edge to check
        assert kind == "trim", out.error
        return
    assert inside(planner, out.after or []) == [], (op, out.adjustments)


def in_words(planner: PurePlanner, rows: list[dict]) -> list[str]:
    """Each planned edge of a row that is not exact that falls inside a word."""
    planned = planner.plan(rows)
    return [
        f"{r['id']} edge {t:.2f} in {w['start']:.2f}-{w['end']:.2f}"
        for r in rows
        if not r.get("exact")
        for t in planned[r["id"]]
        for w in planner.said[A]
        if w["start"] + EPS < t < w["end"] - EPS
    ]


@pytest.mark.parametrize("talky", [False, True], ids=["gaps", "talky"])
@pytest.mark.parametrize("kind", ["cut_range", "keep_range", "cut_words"])
@pytest.mark.parametrize("seed", range(18))
def test_a_range_op_cuts_at_a_pause_within_the_bound(
    seed: int, kind: str, talky: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No planned edge that is not exact inside a word; each cut moves at most RANGE_SNAP_S from
    where settling put it; it lands in a dialogue stretch or an event only when no point outside
    one is that close. Over the range ops (shorten's four modes: test_assistant_shorten.py)."""
    planner, seq, moments = world(seed, talky)
    total = amounts.edit_map(seq, planner.plan(seq))[-1][1]
    op = random_op(kind, random.Random(seed * 31 + len(kind)), seq, moments, total)
    hits = found_words(planner, seq, op) if kind == "cut_words" else []
    snaps: list[amounts.Cut] = []
    real = amounts.snap
    monkeypatch.setattr(amounts, "snap", lambda *a, **kw: snaps.append(real(*a, **kw)) or snaps[-1])
    d = ops.Durations({A: planner.length, B: 30.0}, lambda _p: None)
    out = ops.apply_ops(seq, [op], moments, d, planner=planner, words=hits)
    if out.error:
        assert "makes the exported video longer" in out.error, out.error
        assert kind != "keep_range", out.error
        return
    assert in_words(planner, out.after or []) == [], (op, out.adjustments)
    assert snaps
    snapped_within_the_bound(planner, snaps)


def snapped_within_the_bound(planner: PurePlanner, snaps: list[amounts.Cut]) -> None:
    """Each cut not exact moved at most RANGE_SNAP_S from where it was asked, into a dialogue
    stretch or an event only when no side of it was that close."""
    spans = amounts.guards(s for s in planner.protected(A) if s[2] != "utterance")
    for c in snaps:
        if c.exact:
            continue
        assert abs(c.t - c.asked) <= amounts.RANGE_SNAP_S + 1e-6, c
        for lo, hi, _kinds in spans:
            if lo + 1e-6 < c.t < hi - 1e-6:  # in a span: no side was close enough
                assert min(abs(lo - c.asked), abs(hi - c.asked)) > amounts.RANGE_SNAP_S, c


LINE = re.compile(r"(?:Cut|Kept) (\d+):([\d.]+)\u2013(\d+):([\d.]+) .*; ([\d.]+) s (?:cut|kept)")
SHIFT = re.compile(r"\(([\d.]+) s (?:more|less), ")
CLAUSE = re.compile(r"\(([\d.]+) s (more|less), ")


def line_of(seed: int, kind: str, op: dict | None = None, talky: bool = False) -> str:
    """The line of the seeded ``kind`` case (or of ``op``) on ``world(seed, talky)``; an
    error's text."""
    planner, seq, moments = world(seed, talky)
    total = amounts.edit_map(seq, planner.plan(seq))[-1][1]
    op = op or random_op(kind, random.Random(seed * 31 + len(kind)), seq, moments, total)
    hits = found_words(planner, seq, op) if kind == "cut_words" else []
    d = ops.Durations({A: planner.length, B: 30.0}, lambda _p: None)
    out = ops.apply_ops(seq, [op], moments, d, planner=planner, words=hits)
    return out.error or out.adjustments[0]


def adds_up(line: str) -> bool:
    """Whether the range a range op's line states and its "(N s more|less, ...)" add up to the
    amount it states, to the tenth; without the clause, whether they are within
    :data:`ops.GAP_SHOWN_S` (#1367 bench: "1:00-1:29 ... 32 s cut ... (3.4 s more").)"""
    m = LINE.match(line)
    assert m, line
    stated = int(m[3]) * 60 + float(m[4]) - int(m[1]) * 60 - float(m[2])
    clause = CLAUSE.search(line)
    if clause is None:
        return abs(float(m[5]) - stated) < ops.GAP_SHOWN_S
    sign = 1 if clause[2] == "more" else -1
    return abs(stated + sign * float(clause[1]) - float(m[5])) <= 0.051


def agrees(line: str) -> bool:
    """Whether the stated range and amount agree within max(2 s, 10 %), or the range moved by
    the settling edge's "(N s more|less, ...)" does, or the line says the amount asked."""
    m = LINE.match(line)
    assert m, line
    stated = int(m[3]) * 60 + float(m[4]) - int(m[1]) * 60 - float(m[2])
    amount = float(m[5])
    assert stated > 0 and amount > 0, line
    shifted = SHIFT.search(line)
    near = [stated] + ([stated + float(shifted[1]), stated - float(shifted[1])] if shifted else [])
    return any(abs(x - amount) <= max(2.0, 0.1 * amount) for x in near) or " s asked" in line


@pytest.mark.parametrize("talky", [False, True], ids=["gaps", "talky"])
@pytest.mark.parametrize("kind", ["cut_range", "keep_range", "cut_words"])
def test_the_line_states_a_range_and_an_amount_that_agree_or_says_what_was_asked(
    kind: str, talky: bool
) -> None:
    """Over 400 seeded cases the stated range (moved by the settling edge's clause) and the amount
    agree within max(2 s, 10 %), or the line says the amount fell short of the range ("of the N
    s asked"): where the export's tail or lead of a piece runs into a kept span or past the
    stretch, no edge gives the amount. A cut the export would make longer is refused. The
    talky worlds (speech that runs on) take 60 seeds."""
    for seed in range(60 if talky else 400):
        line = line_of(seed, kind, talky=talky)
        if "makes the exported video longer" in line:
            assert kind != "keep_range", line
            continue
        assert agrees(line) and adds_up(line), (seed, line)
        assert "(nothing)" not in line, (seed, line)


@pytest.mark.parametrize(
    ("seed", "op", "says"),
    [
        (225, {"op": "cut_range", "edit_from": 41.871, "edit_to": 42.66}, " s cut of the 0.8 s"),
        (288, {"op": "keep_range", "edit_from": 60.69, "edit_to": 62.45}, " s kept of the 1.8 s"),
        (79, {"op": "keep_range", "edit_from": 40.1, "edit_to": 53.3}, "as the settling edge"),
        (
            112,
            {"op": "cut_range", "edit_from": 4.163, "edit_to": 27.964},
            "(3.3 s more, as the settling edge moved)",
        ),
    ],
)
def test_reviewed_seeds_cut_something_keep_half_and_give_the_true_reason(
    seed: int, op: dict, says: str
) -> None:
    line = line_of(seed, op["op"], op)
    assert says in line and agrees(line), line
    if op["op"] == "keep_range":  # never settled down to a sliver of the stretch
        assert float(LINE.match(line)[5]) >= (op["edit_to"] - op["edit_from"]) / 2 - 0.05, line


def test_edges_that_snap_to_one_point_say_so() -> None:
    line = line_of(6, "keep_range", talky=True)  # a keep under 1 s inside one sentence
    assert line.startswith(
        "Kept 2:34.2\u20132:35.2 of the edit (both edges moved to end a sentence, onto one point): "
    )
    assert agrees(line)


def test_a_cut_the_export_would_make_longer_is_refused() -> None:
    line = line_of(266, "cut_range")  # a short cut inside a clip: each piece gets a tail
    assert line.startswith("op 1 (cut_range): cutting 7.3 s there makes the exported video ")
    assert line.endswith(
        '; cut a longer stretch, remove the clip, or give "exact": true to cut at exactly these '
        "times"
    )


# -- the summary stays within its limit (#1478) ----------------------------------------------------

THREE_CUTS = [
    {"op": "cut_range", "edit_from": 0, "edit_to": 1},
    {"op": "cut_range", "edit_from": 3, "edit_to": 4},
    {"op": "cut_range", "edit_from": 6, "edit_to": 7},
]


def three_cuts_summary(text: str, message: str = "cut a few seconds") -> str:
    p = project()
    p.edges = PurePlanner({}, {})  # type: ignore[assignment]
    fake = FakeProvider([call("propose_edit", summary=text, ops=THREE_CUTS)])
    event = run(fake, message, proj=p).view()["events"][-1]
    assert event["kind"] == "proposal", event
    return event["summary"]


def test_three_range_ops_show_the_first_two_lines_and_count_the_rest() -> None:
    summary = three_cuts_summary("Cut three bits.")
    lines = re.findall(r"Cut 0:\d\d(?:\.\d)?\u20130:\d\d(?:\.\d)? of the edit", summary)
    assert len(lines) == 2 and summary.endswith(" and 1 more change.")
    assert summary.startswith("Cut three bits. ") and len(summary) <= 500


def test_a_long_model_text_is_cut_before_any_note() -> None:
    summary = three_cuts_summary("Trimmed it. " * 80)
    assert len(summary) <= 500 and summary.endswith(" and 1 more change.")
    assert summary.count("of the edit") == 2  # both shown edge lines whole
    assert summary.startswith("Trimmed it. Trimmed it.")


def test_the_code_notes_are_kept_whole_under_a_long_summary() -> None:
    p = project()
    p.edges = PurePlanner({}, {})  # type: ignore[assignment]

    def shown(text: str, message: str) -> str:
        sent = call("propose_edit", summary=text, ops=THREE_CUTS)
        fake = FakeProvider([sent, *[call("find_moments", query="x")] * 8])
        return run(fake, message, proj=p).view()["events"][-1]["summary"]

    # the summary says a change the ops do not make: the Changes note comes last
    lie = shown("Extended the jump and added the laugh. " * 20, "cut a few seconds")
    assert len(lie) <= 500 and lie.count("of the edit") == 2
    # the model's own text keeps at least MIN_MODEL_TEXT characters
    assert lie.startswith(("Extended the jump and added the laugh. " * 20)[:MIN_MODEL_TEXT])
    assert lie.endswith(" and 1 more change. (Changes: 2 added, 1 shortened; 21 s in all.)")
    # the fill's note, whole, then the capped edge note
    fill = shown("Cut three bits. " * 30, "make it 240 s")
    note = (
        "Auto-filled towards ~4:00: lengthened 5 clips, "
        "added 1 more of the kinds in the sequence; now 87 s."
    )
    assert len(fill) <= 500 and note in fill and fill.count("of the edit") == 2
    assert fill.startswith(("Cut three bits. " * 30)[:MIN_MODEL_TEXT])
    assert fill.endswith(" and 1 more change.")


def test_finished_drops_an_edge_line_that_does_not_fit_and_counts_it(monkeypatch) -> None:
    code = "Auto-filled towards ~4:00: lengthened 5 clips. " * 2
    main: dict[str, Any] = {"adjustments": ["a" * 200, "b" * 200], "ignored": 0}
    plain = object.__new__(Proposing)
    monkeypatch.setattr(Proposing, "_as_is", lambda self, m: False)  # a proposal of the model's
    monkeypatch.setattr(Proposing, "_filled", lambda self, text, m: (text, m))
    monkeypatch.setattr(Proposing, "_paced", lambda self, text, m: (code, m))
    monkeypatch.setattr(Proposing, "_noted", lambda self, m: None)
    monkeypatch.setattr(Proposing, "_true_summary", staticmethod(lambda m: "Changes: none"))
    text, _ = plain._finished("Model text. " * 40, main, True)
    # the room (about 280 characters) holds one 200-character line: the second is counted
    assert "a" * 200 in text and "b" * 200 not in text and "and 1 more change." in text
    assert len(text) <= MAX_SUMMARY and text.startswith("Model text. " * 4)


def test_the_edge_note_caps_its_lines_and_counts_the_rest() -> None:
    adjustments = [f"Cut line {i}." for i in range(5)]
    note = Proposing._edge_note({"adjustments": adjustments, "ignored": 1}, 500)
    first = Proposing._ignored_line(1)
    assert MAX_EDGE_LINES == 2 and note == f"{first} Cut line 0. and 4 more changes."
    assert Proposing._edge_note({"adjustments": adjustments[:2]}, 500) == "Cut line 0. Cut line 1."
    assert Proposing._edge_note({"adjustments": adjustments[:3]}, 500) == (
        "Cut line 0. Cut line 1. and 1 more change."
    )
    # a note that does not fit its room drops shown lines, never goes over
    tight = Proposing._edge_note({"adjustments": adjustments}, 40)
    assert len(tight) <= 40 and tight.endswith("more changes.")
    assert Proposing._edge_note({}, 500) == ""
