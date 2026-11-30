"""AI Chat range ops (#1354): edit time on planned lengths, cuts kept out of utterances,
dialogue stretches and events (:mod:`cutpoint.assistant.amounts`), ``cut_range`` and
``keep_range`` through ``apply_ops`` and a turn, and a seeded property test over every op kind.

The words and events are invented; :class:`PurePlanner` plans them with the export's own pure
functions.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from assistant_helpers import CANDS, SEQ, A, B, FakeProvider, call, durations, project, run
from cutpoint.assistant import amounts, edges, ops
from cutpoint.assistant.amounts import WORD_EDGE_S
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

    def __init__(self, words: dict[str, list], events: dict[str, list], length: float = 100.0):
        self.said, self.events, self.length = words, events, length

    def words(self, source: str) -> list[dict[str, Any]]:
        return list(self.said.get(source) or [])

    def _map(self, source: str) -> SpeechMap | None:
        w = self.said.get(source) or []
        spans = [Span(x["start"], x["end"], frozenset({"word"}), x["word"]) for x in w]
        return SpeechMap(spans, SPEECH) if spans else None

    def plan(self, rows, **_kw):
        out = {}
        for r in rows:
            start, end, src = r["start"], r["end"], r["source"]
            if not r.get("exact"):
                w, smap = self.said.get(src), self._map(src)
                end = smart_tail(start, end, w, silence, TailSettings(), self.length).end
                end = event_tail(start, end, w, self.events.get(src), EventTailSettings(), 1e9)[0]
                hi = max(start, start + FORWARD_INTO_PICK_S)
                start = fit_start(start, smap, SPEECH, lo=0.0, hi=hi).new
                end = fit_end(end, smap, SPEECH, lo=start + 1.0, hi=self.length).new
            out[r["id"]] = (round(start, 3), round(end, 3))
        return out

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
        "Cut 0:02.0\u20130:05.0 of the edit: shortened 1, split 1; 3.0 s cut."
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
        "shortened 1, left 1 exact clip whole; 2.0 s cut of the 10 s asked."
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
        "removed 1 clip; 12 s cut."
    ]
    # an event and its reaction (43.0-45.5): the cut's end moves out to its start, not past it
    events = {A: [{"kind": "audio", "label": "Cheering", "confidence": 0.5, "source": A,
                   "start": 43.0, "end": 44.0}]}  # fmt: skip
    short = cut({"op": "cut_range", "edit_from": 0, "edit_to": 4}, PurePlanner({}, events))
    assert short.after[0]["start"] == pytest.approx(43.0 - SPEECH.lead_breath)
    assert short.adjustments == [
        "Cut 0:00.0\u20130:02.9 of the edit (end moved -1.1 s to keep an event and its reaction "
        "whole): shortened 1; 2.9 s cut of the 4.0 s asked."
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
        "split 1; 30 s cut."
    ]  # 108.95 and 141.15: just after "w39." and "w179."; not 50 s away at the utterance's ends
    kept = ops.apply_ops(seq, [{"op": "keep_range", "edit_from": 20, "edit_to": 35}], [], d,
                         planner=planner)  # fmt: skip
    assert abs(length(kept.after) - 15.0) < 2.3  # within one sentence: they end 2.3 s apart
    assert kept.adjustments == [
        "Kept 0:19\u20130:35 of the edit (start moved -0.8 s to end a sentence; end moved "
        "-0.3 s to end a sentence): shortened 1; 16 s kept of the 15 s asked (0.6 s more, as "
        "the export keeps tails)."
    ]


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


def test_a_short_keep_never_moves_its_settling_edge_past_the_other() -> None:
    planner, seq, moments = world(13)  # 10.21 is 168.41 s into k4, whose event tail runs on
    d = ops.Durations({A: LENGTH, B: 30.0}, lambda _p: None)
    keep = {"op": "keep_range", "edit_from": 10.21, "edit_to": 15.62}
    out = ops.apply_ops(seq, [keep], moments, d, planner=planner)
    assert [(r["id"], r["start"]) for r in out.after] == [("k4", 168.413)]  # the stretch asked
    assert out.adjustments == [
        "Kept 0:10.2\u20130:15.6 of the edit: removed 4 clips, shortened 1; 10 s kept of the "
        "5.4 s asked (4.8 s more, as the export keeps tails)."
    ]


def test_range_op_errors_name_the_op_in_plain_words() -> None:
    def error(op: dict) -> str | None:
        return ops.apply_ops(SEQ, [op], CANDS, durations()).error

    assert error({"op": "cut_range", "edit_from": 30, "edit_to": 40}) == (
        "op 1 (cut_range): edit_from 30 is past the end of the edit (24.0 s)"
    )
    assert "needs edit_from and edit_to" in error({"op": "keep_range", "edit_to": 4})
    assert "needs 0 <= edit_from < edit_to" in error(
        {"op": "cut_range", "edit_from": 5, "edit_to": 2}
    )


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


# -- the property: no op puts a planned edge that is not exact inside speech, talk or an event ----

LENGTH = 300.0
KINDS = ("add", "add_edges", "add_range", "remove", "move", "trim", "order", "sort", "color")
KINDS += ("cut_range", "keep_range", "cut_words")
# old op kinds that break the property today (#1354 PR A reports them; not changed here): an
# edge the model gives in source seconds stays inside a dialogue stretch or an event span (the
# speech-aware pass moves it out of an utterance only)
OLD_BREAKS = {("trim", 0), ("trim", 3), ("trim", 8), ("trim", 15)}
OLD_BREAKS |= {("add_edges", 0), ("add_edges", 2), ("add_edges", 4), ("add_edges", 16)}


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
    """Each planned edge of a row that is not exact that falls inside a word or a span."""
    held = [(w["start"], w["end"], "word") for w in planner.said[A]] + planner.protected(A)
    bad = []
    for r in rows:
        for t in planner.plan([r])[r["id"]] if not r.get("exact") else ():
            bad += [f"{r['id']} edge {t:.2f} in {k} {s:.2f}-{e:.2f}" for s, e, k in held
                    if s + EPS < t < e - EPS]  # fmt: skip
    return bad


RANGE_KINDS = ("cut_range", "keep_range", "cut_words")
CASES = [
    pytest.param(
        kind, seed,
        marks=pytest.mark.xfail(
            reason=f"{kind} keeps a source time inside a dialogue stretch or event", strict=True
        ) if (kind, seed) in OLD_BREAKS else (),
        id=f"{kind}-{seed}",
    )
    for seed in range(18)
    for kind in KINDS
    if kind not in RANGE_KINDS
]  # fmt: skip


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
@pytest.mark.parametrize("kind", RANGE_KINDS)
@pytest.mark.parametrize("seed", range(18))
def test_a_range_op_cuts_at_a_pause_within_the_bound(
    seed: int, kind: str, talky: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No planned edge that is not exact inside a word; each cut moves at most RANGE_SNAP_S from
    where settling put it; it lands in a dialogue stretch or an event only when no point outside
    one is that close."""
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
        assert "makes the exported video longer" in out.error and kind != "keep_range"
        return
    assert in_words(planner, out.after or []) == [], (op, out.adjustments)
    spans = amounts.guards(s for s in planner.protected(A) if s[2] != "utterance")
    assert snaps
    for c in snaps:
        if c.exact:
            continue
        assert abs(c.t - c.asked) <= amounts.RANGE_SNAP_S + 1e-6, c
        for lo, hi, _kinds in spans:
            if lo + 1e-6 < c.t < hi - 1e-6:  # in a span: no side was close enough
                assert min(abs(lo - c.asked), abs(hi - c.asked)) > amounts.RANGE_SNAP_S, c


LINE = re.compile(r"(?:Cut|Kept) (\d+):([\d.]+)\u2013(\d+):([\d.]+) .*; ([\d.]+) s (?:cut|kept)")
SHIFT = re.compile(r"\(([\d.]+) s (?:more|less), ")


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
        assert agrees(line), (seed, line)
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
            "(2.9 s more, as the settling edge moved)",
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
