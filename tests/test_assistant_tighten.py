"""The ``tighten`` op (#1386): long pauses between words inside a clip shrink to ``max_pause``,
breaths kept, never inside a word or an event (a dialogue stretch's pauses shrink too); the clip becomes exact pieces
at its planned edges. Also the chat's intent words, late rule and summary claims for it.

The words, spans and edges are invented; the clips hidden in a tightened clip are planned by the
real EdgePlanner over a generated video.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import A, B, durations
from conftest import needs_ffmpeg, write
from cutpoint import sources
from cutpoint.assistant import edges, intent, ops, prompting
from cutpoint.assistant.intent import Intent
from cutpoint.boundaries import SpeechSettings

LEAD = SpeechSettings().lead_breath


def word(start: float, end: float, text: str = "w") -> dict[str, Any]:
    return {"word": text, "start": start, "end": end}


# a 3 s pause after 11.0 and a 1.1 s pause after 15.0, inside a clip 9.5-17.5 of A
WORDS = [
    word(10.0, 10.5),
    word(10.6, 11.0),
    word(14.0, 14.5),
    word(14.6, 15.0),
    word(16.1, 16.6),
    word(16.7, 17.0),
]


class Planner:
    """The raw ranges as planned (or ``edges``; an empty one, a row the export hides, only while
    the planned edges of a row that is not exact hold it, as there), invented ``words`` and
    ``spans`` per source. Hiding by real tails is tested on the EdgePlanner."""

    def __init__(
        self,
        words: dict[str, list[dict[str, Any]]],
        spans: dict[str, list[tuple[float, float, str]]] | None = None,
        edges: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self.said, self.spans, self.edges = words, spans or {}, edges or {}

    def plan(self, rows):
        def holds(k, r):  # by the planned edges of ``k``, as the export hides a row
            s, e = self.edges.get(k["id"], (k["start"], k["end"]))
            return (
                k is not r
                and not k.get("exact")
                and k["source"] == r["source"]
                and s <= r["start"]
                and r["end"] <= e
            )

        def edge(r):
            s, e = self.edges.get(r["id"], (r["start"], r["end"]))
            if r.get("exact") or (s >= e and not any(holds(k, r) for k in rows)):
                return (r["start"], r["end"])
            return (s, e)

        return {r["id"]: edge(r) for r in rows}

    def protected(self, source):
        return list(self.spans.get(source, []))

    def words(self, source):
        return list(self.said.get(source, []))

    def phrase_end(self, _source, t):
        return t


def row(sid: str = "c1", start: float = 9.5, end: float = 17.5, **kw: Any) -> dict[str, Any]:
    return {"id": sid, "source": A, "start": start, "end": end, "label": "talk", **kw}


def tighten(seq, op=None, planner=None):
    planner = planner or Planner({A: WORDS})
    return ops.apply_ops(seq, [{"op": "tighten", **(op or {})}], [], durations(), planner=planner)


def total(rows, planner) -> float:
    planned = planner.plan(rows)
    return sum(planned[r["id"]][1] - planned[r["id"]][0] for r in rows)


def test_a_pause_over_max_pause_shrinks_to_it_keeping_both_breaths() -> None:
    out = tighten([row()])
    assert out.error is None
    first, second = out.after
    # 11.0-14.0 keeps 1 s: the cut runs from 11.0 + 1 - lead breath to 14.0 - lead breath
    assert (first["start"], first["end"]) == (9.5, pytest.approx(11.0 + 1.0 - LEAD))
    assert (second["start"], second["end"]) == (pytest.approx(14.0 - LEAD), 17.5)
    kept = (first["end"] - 11.0) + (14.0 - second["start"])
    assert kept == pytest.approx(1.0)
    assert first["end"] - 11.0 >= SpeechSettings().breath  # the breath after the word
    # the 1.1 s pause would lose 0.1 s: under the smallest cut, left as it is
    assert len(out.after) == 2


def test_pieces_are_exact_keep_the_label_and_take_ids_as_a_range_split() -> None:
    out = tighten([row()])
    first, second = out.after
    assert first["id"] == "c1" and second["id"].startswith("r") and second["id"] != "c1"
    assert first["exact"] is True and second["exact"] is True
    assert first["label"] == second["label"] == "talk"
    assert [r["changes"] for r in out.diff] == [["shortened"], ["added"]]
    # the same op again gives the same ids
    assert [r["id"] for r in tighten([row()]).after] == [r["id"] for r in out.after]


def test_the_line_counts_pauses_clips_and_the_seconds_removed_as_planned() -> None:
    planner = Planner({A: WORDS})
    seq = [row(), row("c2", 30.0, 40.0)]  # c2 has no words: nothing to cut
    out = tighten(seq, planner=planner)
    removed = total(seq, planner) - total(out.after, planner)
    assert removed == pytest.approx(2.0)
    assert out.adjustments == [
        "Tightened 1 clip: cut 1 pause over 1 s, 2 s in all; each cut splits its clip into "
        "exact pieces."
    ]


def test_max_pause_sets_what_is_kept_and_a_smaller_one_cuts_more() -> None:
    out = tighten([row()], {"max_pause": 0.6})
    assert len(out.after) == 3  # the 1.1 s pause loses 0.5 s now
    cut = 17.5 - 9.5 - sum(r["end"] - r["start"] for r in out.after)
    assert cut == pytest.approx((3.0 - 0.6) + (1.1 - 0.6))
    assert "cut 2 pauses over 0.6 s" in out.adjustments[0]


@pytest.mark.parametrize("value", [0.5, 10.5, -1, "1"])
def test_max_pause_out_of_bounds_is_an_error_naming_them(value: Any) -> None:
    err = tighten([row()], {"max_pause": value}).error
    assert err is not None and "max_pause" in err
    if not isinstance(value, str):
        assert "0.6 to 10 seconds" in err


def test_a_cut_never_falls_inside_a_word() -> None:
    out = tighten([row()], {"max_pause": 0.6})
    edges = [x for r in out.after for x in (r["start"], r["end"])][1:-1]
    for t in edges:
        assert not any(w["start"] < t < w["end"] for w in WORDS)


def test_a_pause_in_an_event_is_kept() -> None:
    planner = Planner({A: WORDS}, {A: [(10.0, 15.0, "event")]})
    out = tighten([row()], planner=planner)
    assert out.error is not None and "no pause over 1 s" in out.error
    # an event over part of the pause: the cut stays outside it and its breath
    planner = Planner({A: WORDS}, {A: [(10.0, 12.5, "event")]})
    out = tighten([row()], planner=planner)
    assert out.error is None
    assert out.after[0]["end"] == pytest.approx(12.5 + SpeechSettings().breath)
    assert out.after[1]["start"] == pytest.approx(14.0 - LEAD)


def test_a_dialogue_pause_is_cut_keeping_its_words_and_breaths() -> None:
    planner = Planner({A: WORDS}, {A: [(9.5, 17.5, "dialogue")]})
    out = tighten([row()], planner=planner)
    assert out.error is None
    assert [(r["start"], r["end"]) for r in out.after] == [
        (9.5, pytest.approx(11.0 + 1.0 - LEAD)),
        (pytest.approx(14.0 - LEAD), 17.5),
    ]
    # an event inside the stretch keeps only its own pauses, not the stretch's
    planner = Planner({A: WORDS}, {A: [(9.5, 17.5, "dialogue"), (15.0, 16.5, "event")]})
    assert len(tighten([row()], planner=planner).after) == 2


def test_an_utterance_span_does_not_keep_a_pause() -> None:
    planner = Planner({A: WORDS}, {A: [(10.0, 17.0, "utterance")]})
    assert len(tighten([row()], planner=planner).after) == 2


def test_silence_before_the_first_and_after_the_last_word_is_left_alone() -> None:
    out = tighten([row(start=5.0, end=25.0)])
    assert out.after[0]["start"] == 5.0 and out.after[-1]["end"] == 25.0
    assert len(out.after) == 2


def test_pieces_are_frozen_at_the_planned_edges() -> None:
    planner = Planner({A: WORDS}, edges={"c1": (9.35, 17.4)})
    out = tighten([row()], planner=planner)
    assert out.after[0]["start"] == 9.35 and out.after[-1]["end"] == 17.4


def test_exact_rows_dropped_rows_and_rows_without_transcript_stay() -> None:
    planner = Planner({A: WORDS}, edges={"in": (12.0, 12.0)})  # the export drops "in"
    seq = [
        row("ex", 20.0, 25.0, exact=True),
        {"id": "b1", "source": B, "start": 1.0, "end": 9.0, "label": "no words"},
        row(),
        row("in", 12.0, 13.0),
    ]
    out = tighten(seq, planner=planner)
    assert out.error is None
    ids = [r["id"] for r in out.after]
    assert ids[:3] == ["ex", "b1", "c1"] and len(ids) == 4  # "in" lay in the cut pause: gone
    assert out.range_removed == ["in"]
    assert out.after[0] == seq[0] and out.after[1] == seq[1]
    line = out.adjustments[0]
    assert "1 clip has no transcript, left as it was" in line
    assert "1 exact clip left whole" in line


# a 3 s pause after 2.0 and a 1.1 s pause after 6.0, inside a clip 0.5-8.5 of a 10 s video
SAID = [word(1.0, 1.5), word(1.6, 2.0), word(5.0, 5.5), word(5.6, 6.0), word(7.1, 7.6)]


@needs_ffmpeg
@pytest.mark.parametrize(
    ("outer", "inside"),
    [
        ((0.5, 8.5), (3.2, 3.8)),
        ((0.5, 8.5), (6.2, 6.8)),
        ((0.5, 6.0), (5.8, 6.4)),  # past the raw end, inside the planned tail (to 6.98)
        ((0.5, 7.3), (7.0, 7.5)),  # past the raw end, inside the planned tail (to 9.1)
    ],
    ids=["in_the_cut", "in_a_piece", "in_the_tail", "in_a_long_tail"],
)
@pytest.mark.parametrize("ids", [None, ["c1"]], ids=["all", "named"])
def test_a_clip_hidden_in_a_tightened_clip_never_plays(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, outer, inside, ids
) -> None:
    """The export hides a clip inside the planned edges of one that is not exact; once that one
    is exact pieces, the hidden clip's footage is in a cut pause (it goes) or lies inside an
    exact piece (it stays, left out by the export as before: #1427). It never plays (again),
    and the line counts what was cut (EdgePlanner, R1/R6/R9)."""
    planner, src = _real_planner(video, home, monkeypatch)
    seq = [
        {"id": "c1", "source": src, "start": outer[0], "end": outer[1], "label": "talk"},
        {"id": "in", "source": src, "start": inside[0], "end": inside[1], "label": "x"},
    ]
    before = planner.plan(seq)
    assert before["in"][0] == before["in"][1]  # hidden: the export drops it
    op = {"op": "tighten"} | ({"ids": ids} if ids else {})
    out = ops.apply_ops(seq, [op], [], _durations(src), planner=planner)
    assert out.error is None
    cut = inside == (3.2, 3.8)  # in the cut pause: it would play, so it goes
    assert out.range_removed == (["in"] if cut else [])
    pieces = [r for r in out.after if r["id"] != "in"]
    assert [r.get("exact") for r in pieces] == [True, True]
    planned = planner.plan(out.after)
    if not cut:
        assert planned["in"][0] == planned["in"][1]  # inside an exact piece: plays nothing
    kept = sum(e - s for s, e in planned.values())
    assert before["c1"][1] - before["c1"][0] - kept == pytest.approx(2.0)
    assert "cut 1 pause over 1 s, 2 s in all" in out.adjustments[0]


def _real_planner(video: Path, home: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: SAID)
    p = home / "projects" / "p"
    write(p / "highlights.json", json.dumps({"style": "action", "candidates": []}))
    return edges.EdgePlanner(p, resolve=Path), str(video)


def _durations(src: str) -> ops.Durations:
    return ops.Durations({src: 10.0}, lambda _p: None)


@needs_ffmpeg
def test_a_clip_another_clip_overlaps_is_left_as_it_was(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The export does not separate an exact piece from a clip that overlaps it: "d" would get
    its raw range back and play the pieces' footage again. So "c1" is left as it was, with "d"
    and "in" (still hidden by both); the other clip is tightened and the line counts only its
    cut. Named alone, "c1" is an error saying why (EdgePlanner, R9)."""
    planner, src = _real_planner(video, home, monkeypatch)
    other = str(shutil.copy(video, video.with_name("other.mp4")))
    seq = [
        {"id": "c1", "source": src, "start": 0.5, "end": 8.5, "label": "talk"},
        {"id": "d", "source": src, "start": 3.0, "end": 9.6, "label": "d"},
        {"id": "in", "source": src, "start": 3.2, "end": 3.8, "label": "x"},
        {"id": "c2", "source": other, "start": 0.5, "end": 8.5, "label": "talk"},
    ]
    before = planner.plan(seq)
    assert before["d"][1] > before["d"][0] and before["in"][0] == before["in"][1]
    assert before["d"][0] == before["c1"][1]  # "d" overlaps "c1" raw; the plan separates them
    times = ops.Durations({src: 10.0, other: 10.0}, lambda _p: None)
    out = ops.apply_ops(seq, [{"op": "tighten"}], [], times, planner=planner)
    assert out.error is None
    assert out.after[:3] == seq[:3] and out.range_removed == []
    assert [r.get("exact") for r in out.after[3:]] == [True, True]
    planned = planner.plan(out.after)
    assert {k: planned[k] for k in ("c1", "d", "in")} == {k: before[k] for k in ("c1", "d", "in")}
    kept = sum(e - s for s, e in planned.values())
    assert sum(e - s for s, e in before.values()) - kept == pytest.approx(2.0)
    assert out.adjustments[0] == (
        "Tightened 1 clip: cut 1 pause over 1 s, 2 s in all; each cut splits its clip into "
        "exact pieces; 1 clip overlaps another clip, left as it was."
    )
    out = ops.apply_ops(seq, [{"op": "tighten", "ids": ["c1"]}], [], times, planner=planner)
    assert out.error == (
        "op 1 (tighten): no pause over 1 s inside the clips named to cut; 1 clip overlaps "
        "another clip, left as it was; tell the user"
    )


@needs_ffmpeg
@pytest.mark.parametrize("ids", [None, ["c1"]], ids=["all", "named"])
def test_a_clip_only_a_gone_hidden_clip_held_goes_too(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, ids
) -> None:
    """A chain: "in" hidden by "d", hidden by the tightened "c1"; "d" goes, then "in" plays
    nothing new either and goes (EdgePlanner, R9)."""
    planner, src = _real_planner(video, home, monkeypatch)
    seq = [
        {"id": "c1", "source": src, "start": 0.5, "end": 8.5, "label": "talk"},
        {"id": "d", "source": src, "start": 2.5, "end": 4.5, "label": "d"},
        {"id": "in", "source": src, "start": 3.2, "end": 3.8, "label": "x"},
    ]
    before = planner.plan(seq)
    assert before["d"][0] == before["d"][1] and before["in"][0] == before["in"][1]
    op = {"op": "tighten"} | ({"ids": ids} if ids else {})
    out = ops.apply_ops(seq, [op], [], _durations(src), planner=planner)
    assert out.error is None
    assert sorted(out.range_removed) == ["d", "in"]
    assert [r.get("exact") for r in out.after] == [True, True]
    assert "cut 1 pause over 1 s, 2 s in all" in out.adjustments[0]


def test_nothing_to_cut_is_an_error_with_what_was_left() -> None:
    out = tighten([row("ex", exact=True), {"id": "b1", "source": B, "start": 1, "end": 9}])
    assert out.error == (
        "op 1 (tighten): no pause over 1 s inside the clips to cut; 1 clip has no transcript, "
        "left as it was; 1 exact clip left whole; tell the user"
    )
    out = tighten([row(start=14.0, end=17.5)])  # its one pause is 1.1 s
    assert out.error == (
        "op 1 (tighten): no pause over 1 s inside the clips to cut; tell the user, or give a "
        "smaller max_pause"
    )
    out = tighten([row(start=14.0, end=15.0)], {"max_pause": 0.6})  # at the lower bound
    assert out.error == "op 1 (tighten): no pause over 0.6 s inside the clips to cut; tell the user"


def test_tightening_twice_says_the_clips_are_exact_pieces_already() -> None:
    once = tighten([row()])
    assert once.error is None
    twice = tighten(once.after, {"max_pause": 0.6})
    assert twice.error == (
        "op 1 (tighten): the clips are exact pieces already (tightened or cut exactly); "
        "tell the user"
    )


def test_ids_tighten_only_those_clips_and_an_unknown_id_is_an_error() -> None:
    seq = [row(), row("c2", 9.5, 17.5)]
    out = tighten(seq, {"ids": ["c2"]})
    assert [r["id"] for r in out.after][:2] == ["c1", "c2"] and len(out.after) == 3
    assert out.after[0] == seq[0]
    assert "not in the sequence: zz" in (tighten(seq, {"ids": ["zz"]}).error or "")
    assert "ids must be" in (tighten(seq, {"ids": "c2"}).error or "")


def test_a_piece_under_half_a_second_keeps_the_cut_next_to_it() -> None:
    # the clip starts just before a word's end: its first piece would be 0.46 s
    words = [word(10.0, 10.4), word(14.0, 14.5)]
    planner = Planner({A: words})
    out = tighten([row(start=10.39, end=15.0)], {"max_pause": 0.6}, planner)
    assert out.error is not None and "no pause" in out.error
    out = tighten([row(start=10.3, end=15.0)], {"max_pause": 0.6}, planner)
    assert out.error is None and len(out.after) == 2
    assert out.after[0]["end"] - out.after[0]["start"] == pytest.approx(0.55)


def test_the_sequence_cap_is_checked() -> None:
    words = [word(10.0 + 3 * i, 10.5 + 3 * i) for i in range(30)]
    seq = [row(f"k{i}", 9.5, 100.0) for i in range(ops.MAX_SEGMENTS // 20)]
    out = tighten(seq, planner=Planner({A: words}))
    assert out.error == f"the sequence can hold at most {ops.MAX_SEGMENTS} moments"


# -- the chat --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "wanted"),
    [
        ("tighten it", True),
        ("cut the dead air", True),
        ("remove long pauses in clip 3", True),
        ("get rid of the silences please", True),
        ("Tighten up m4", True),
        ("remove clip 3", False),
        ("keep the pauses, just drop the weakest clip", False),
        ("don't remove the pauses", False),
        ("tighten it by 20 s", False),  # a length to cut: shorten
        ("trim the silence at the start of clip 2", False),  # a clip's edge: trim
        ("make it tighter", False),
        ("remove the clip with the long silence", False),  # a clip goes
        ("drop the clips that are mostly dead air", False),
        ("remove clip 3 because of the long pause", False),
        ("remove the pauses and cut 20 s off the end", False),  # a length to cut: shorten
        ("remove the dead air and shorten it by 30 s", False),
        ("remove pauses longer than 2 seconds", True),  # the pauses' length: max_pause
        ("cut silences over 1.5 s", True),
        ("tighten pauses above 2s", True),
        ("shorten the pauses to 1 second", True),
        ("remove the 2-second pauses", True),
        ("remove pauses longer than 2 s and cut 20 s off the end", False),
        ("tighten the intro to 10 s", False),
        ("remove pauses more than 2 seconds", True),
        ("remove pauses that are longer than 2 seconds", True),
        ("remove pauses of 2 seconds or more", True),
        ("remove pauses of 2 s", True),
        ("cut pauses greater than 2 s", True),
        ("cut silences beyond 2 s", True),
        ("trim all pauses down to 1 second", True),
        ("cut the dead air from the clips", True),  # "from" the clips: which clips
        ("remove the silence from clip 3", True),
        ("remove the pauses from all clips", True),
        ("cut the dead air from m2", True),
        ("remove the silence from 0:10 to 0:20", False),  # "from" a time: a cut
        ("remove the silence from the start", False),
        ("remove the silence from the clip's start", False),  # a clip's edge: a trim
        ("remove the silence from the clip\u2019s end", False),
    ],
)
def test_the_intent_words_of_tighten(text: str, wanted: bool) -> None:
    assert intent.tightens(text) is wanted
    assert Intent.from_regex(text).tightens is wanted


def test_a_tighten_turn_gets_its_late_rule_and_a_cut_of_seconds_wins() -> None:
    rule = prompting.cut_rule(Intent.from_regex("tighten it"))
    assert rule == prompting.TIGHTEN_RULE
    assert prompting.cut_rule(Intent.from_regex("tighten it by 20 s")) == (
        prompting.CUT_RULE.format(seconds=20)
    )
    assert prompting.cut_rule(Intent.from_regex("should I tighten it?")) == ""
    rule = prompting.cut_rule(Intent.from_regex("trim all pauses down to 1 second"))
    assert rule == prompting.TIGHTEN_RULE  # the pauses' length, not time to cut
    assert intent.merge(Intent.from_regex("cut the dead air"), Intent()).tightens
    for text in (
        "remove the pauses and cut 20 s off the end",
        "remove the dead air and shorten it by 30 s",
    ):
        assert prompting.cut_rule(Intent.from_regex(text)) != prompting.TIGHTEN_RULE, text


def test_the_summary_of_a_tighten_proposal_passes_the_claim_check() -> None:
    out = tighten([row()])
    for summary in (
        "Tightened clip 1: removed 1 long pause.",
        "Cut out the dead air in m1.",
        "Removed the pauses over 1 s.",
        "Removed 7 long pauses, and the clips now run 12 s shorter.",
        "Removed 3 pauses and moments of dead air.",
        "Removed the pauses, and the clip now runs shorter.",
    ):
        assert ops.summary_gap(summary, out.diff) is None, summary
    assert ops.summary_gap("Removed clip 1.", out.diff) is not None
    for summary in (
        "Removed the long pauses and clip 2.",
        "Removed the pauses and the clip with the dog.",
        "Removed the pauses and the moment after it.",
    ):
        assert ops.summary_gap(summary, out.diff) is not None, summary


class Padded(Planner):
    """Plans every piece the op adds 3 s longer than its range (invented): split, the clip
    would play longer than before."""

    def plan(self, rows):
        planned = super().plan(rows)
        return {k: (s, e + 3.0 * (k != "c1")) for k, (s, e) in planned.items()}


def test_a_tighten_that_makes_the_edit_longer_does_not_suggest_exact() -> None:
    """Its pieces are always exact: the refusal names no "exact": true (#1430)."""
    out = tighten([row()], planner=Padded({A: WORDS}))
    assert out.error == (
        "op 1 (tighten): cutting 2.0 s there makes the exported video longer (the export keeps "
        "a tail on each piece); cut a longer stretch or remove the clip"
    )
