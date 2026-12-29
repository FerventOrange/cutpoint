"""The ``tighten`` op (#1386): long pauses between words inside a clip shrink, breaths kept,
never inside a word or an event (a dialogue stretch's pauses shrink too); the clip becomes exact
pieces at its planned edges. By default only dead air goes (#1711): pauses over 2 s keep a 1 s
beat and no piece is left under 4 s; ``"mode": "every_pause"`` shrinks every pause over
``max_pause`` to it. Also the chat's intent words, late rules and summary claims for it.

The words, spans and edges are invented; the clips hidden in a tightened clip are planned by the
real EdgePlanner over a generated video.
"""

from __future__ import annotations

import json
import shutil
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import A, B, durations
from conftest import needs_ffmpeg, write
from cutpoint import sources
from cutpoint.assistant import context, edges, intent, ops, prompting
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

    def sounds(self, _source):
        return []

    def words(self, source):
        return list(self.said.get(source, []))

    def phrase_end(self, _source, t):
        return t


def row(sid: str = "c1", start: float = 9.5, end: float = 17.5, **kw: Any) -> dict[str, Any]:
    return {"id": sid, "source": A, "start": start, "end": end, "label": "talk", **kw}


EVERY = {"mode": "every_pause"}


def tighten(seq, op=None, planner=None, mode="every_pause"):
    """The op over ``seq``; every pause unless ``mode`` (None: the op's default, dead air)."""
    planner = planner or Planner({A: WORDS})
    item = {"op": "tighten", **({"mode": mode} if mode else {}), **(op or {})}
    return ops.apply_ops(seq, [item], [], durations(), planner=planner)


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


def test_tighten_pieces_of_a_trimmed_moment_are_exact_at_the_planned_edges() -> None:
    """#1862: a row of a moment trimmed to 9.5-16 for an ad, its plain end left at 17.5 in the
    ad, plans that end at the trim (:func:`ad_bounds`, as the EdgePlanner lays it over); tighten
    cuts its pieces at the planned edges and makes them exact, so the export moves none of
    their edges and none goes back into the ad."""
    from cutpoint.ad_mark import ad_bounds, ad_rows_by_id  # noqa: PLC0415
    from cutpoint.segments import moment_id  # noqa: PLC0415

    cand = {"id": moment_id(A, 9.5, 16.0), "source": A, "start": 9.5, "end": 16.0, "score": 50,
            "ad_status": "trimmed", "max_end": 16.0,
            "ad_trimmed_from": {"start": 9.5, "end": 17.5}}  # fmt: skip
    by_id = ad_rows_by_id([cand], moment_id)
    saved = row(cand["id"])
    planned = {**saved, **ad_bounds(saved, by_id)}
    assert planned["end"] == 16.0
    out = tighten([saved], planner=Planner({A: WORDS}, edges={saved["id"]: (9.5, 16.0)}))
    assert out.error is None and len(out.after) >= 2
    assert all(p["exact"] is True for p in out.after)
    assert out.after[-1]["end"] <= 16.0 + 1e-6
    for piece in out.after:  # exact: no edge laid over, whatever its id
        assert not {"start", "end"} & set(ad_bounds(piece, by_id))


def test_the_line_counts_pauses_clips_and_the_seconds_removed_as_planned() -> None:
    planner = Planner({A: WORDS})
    seq = [row(), row("c2", 30.0, 40.0)]  # c2 has no words: nothing to cut
    out = tighten(seq, planner=planner)
    removed = total(seq, planner) - total(out.after, planner)
    assert removed == pytest.approx(2.0)
    assert out.adjustments == [
        "Tightened 1 clip: cut 1 pause over 1 s, 2 s in all, leaving 2 pieces (shortest "
        "2.3 s), each joined by a hard cut."
    ]


def test_max_pause_sets_what_is_kept_and_a_smaller_one_cuts_more() -> None:
    out = tighten([row()], {"max_pause": 0.6})
    assert len(out.after) == 3  # the 1.1 s pause loses 0.5 s now
    cut = 17.5 - 9.5 - sum(r["end"] - r["start"] for r in out.after)
    assert cut == pytest.approx((3.0 - 0.6) + (1.1 - 0.6))
    assert "cut all 2 pauses over 0.6 s" in out.adjustments[0]


@pytest.mark.parametrize(
    ("mode", "value", "bounds"),
    [
        ("every_pause", 0.5, "0.6 to 10 seconds in every_pause mode"),
        ("every_pause", 10.5, "0.6 to 10 seconds in every_pause mode"),
        ("every_pause", -1, "0.6 to 10 seconds in every_pause mode"),
        ("every_pause", "1", None),
        (
            None,
            1.5,
            '2 to 10 seconds in dead_air mode (got 1.5); for pauses under 2 s use "mode": "every_pause"',
        ),  # dead air: only upward (#1711)
        (None, 1.0, 'for pauses under 2 s use "mode": "every_pause"'),
        ("dead_air", 10.5, "2 to 10 seconds in dead_air mode (got 10.5)"),
    ],
)
def test_max_pause_out_of_bounds_is_an_error_naming_them(mode, value: Any, bounds) -> None:
    err = tighten([row()], {"max_pause": value}, mode=mode).error
    assert err is not None and "max_pause" in err
    if bounds:
        assert bounds in err


@pytest.mark.parametrize("mode", ["word", "", 1, True])
def test_an_unknown_mode_is_an_error_naming_the_modes(mode: Any) -> None:
    err = tighten([row()], {"mode": mode}).error
    assert err == "op 1 (tighten): mode must be one of dead_air, every_pause"


def test_a_cut_never_falls_inside_a_word() -> None:
    out = tighten([row()], {"max_pause": 0.6})
    edges = [x for r in out.after for x in (r["start"], r["end"])][1:-1]
    for t in edges:
        assert not any(w["start"] < t < w["end"] for w in WORDS)


def test_a_gap_a_longer_overlapping_word_covers_is_not_cut() -> None:
    """Overlapping speakers (#1999 review, F5): another speaker's long word (10.55-13.9 s) covers
    the 3 s gap after 11.0, so that gap is no pause and is not cut through the word; the gaps
    left (13.9-14.0, 15.0-16.1) are under max_pause, so there is nothing to cut."""
    talk = [*WORDS, word(10.55, 13.9, "long")]
    out = tighten([row()], planner=Planner({A: talk}))
    assert out.error is not None and "no pause over 1 s" in out.error, out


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


class Hearing(Planner):
    """A planner that knows the sounds (laughter, cheering, screams) found in each source."""

    def __init__(self, words, heard, spans=None):
        super().__init__(words, spans)
        self.heard = heard

    def sounds(self, source):
        return list(self.heard.get(source, []))


def test_a_pause_split_by_an_event_counts_as_one_pause() -> None:
    words = [word(10.0, 10.5), word(10.6, 11.0), word(16.0, 16.5), word(16.6, 17.0)]
    planner = Planner({A: words}, {A: [(13.0, 14.0, "event")]})
    out = tighten([row()], planner=planner)
    assert len(out.after) == 3  # the 5 s pause became two cuts around the event
    assert out.adjustments[0].startswith("Tightened 1 clip: cut 1 pause over 1 s, ")


def test_a_laughter_in_a_pause_is_sound_not_silence() -> None:
    laugh = [(11.0, 14.0, "sound")]
    out = tighten([row()], planner=Hearing({A: WORDS}, {A: laugh}))
    assert out.error is not None and "no pause over 1 s" in out.error
    # laughter over part of the pause: the cut stays outside it and its breath
    out = tighten([row()], planner=Hearing({A: WORDS}, {A: [(11.0, 12.5, "sound")]}))
    assert out.error is None
    assert out.after[0]["end"] == pytest.approx(12.5 + SpeechSettings().breath)
    assert out.adjustments[0].startswith("Tightened 1 clip: cut 1 pause over 1 s, ")


def test_without_cached_sounds_a_pause_is_cut_as_before() -> None:
    plain = tighten([row()])
    assert tighten([row()], planner=Hearing({A: WORDS}, {})).after == plain.after
    assert tighten([row()], planner=Hearing({A: WORDS}, {B: [(11.0, 14.0, "sound")]})).after == (
        plain.after
    )


def test_the_edge_planner_reads_laughter_cheering_and_screams_at_any_confidence(
    tmp_path: Path,
) -> None:
    def ev(label, start, end, kind="audio", conf=0.01):
        return {
            "source": A,
            "kind": kind,
            "label": label,
            "start": start,
            "end": end,
            "confidence": conf,
        }

    write(
        tmp_path / "events.json",
        json.dumps(
            {
                "events": [
                    ev("Laughter", 11.0, 12.0),
                    ev("Cheering", 20.0, 21.0),
                    ev("Speech", 30.0, 31.0),
                    ev("Laughter", 40.0, 41.0, kind="ocr"),
                ]
            }
        ),
    )
    planner = edges.EdgePlanner(tmp_path, resolve=Path)
    assert planner.sounds(A) == [(11.0, 12.0, "sound"), (20.0, 21.0, "sound")]
    assert planner.sounds(B) == []


def marker_planner(tmp_path: Path, monkeypatch, *parts: tuple[float, list[dict[str, Any]]]):
    """A real EdgePlanner over invented words (WORDS) and one cached transcript per
    ``(offset, segments)`` part."""
    made = []
    for n, (offset, segments) in enumerate(parts):
        cdir = tmp_path / f"part{n}"
        write(cdir / "transcript-small.json", json.dumps(segments))
        made.append(sources.Part(offset, cdir, None))
    monkeypatch.setattr(sources, "parts", lambda _p: list(made))
    planner = edges.EdgePlanner(tmp_path, resolve=Path)
    monkeypatch.setattr(planner, "words", lambda _s: WORDS)
    return planner


def tag(start: float, end: float, text: str = "(laughing)") -> dict[str, Any]:
    """A transcript segment holding only a non-speech tag, as Whisper writes one."""
    return {"start": start, "end": end, "text": text, "words": [word(start, end, text)]}


def covers(planner, t: float) -> bool:
    return any(a <= t <= b for a, b, _k in planner.sounds(A))


def test_a_gap_holding_a_transcript_marker_is_not_cut_through(tmp_path: Path, monkeypatch) -> None:
    planner = marker_planner(tmp_path, monkeypatch, (0.0, [tag(12.0, 13.0)]))
    assert planner.sounds(A) == [(12.0, 13.0, "sound")]
    out = tighten([row()], planner=planner)
    assert out.error is None
    # only the pause after the marker and its breath is cut
    assert [(r["start"], r["end"]) for r in out.after] == [
        (9.5, pytest.approx(13.0 + SpeechSettings().breath)),
        (pytest.approx(14.0 - LEAD), 17.5),
    ]
    assert out.after != tighten([row()]).after


def test_three_laughter_tags_in_a_row_are_all_sound(tmp_path: Path, monkeypatch) -> None:
    run = [tag(12.0, 12.4), tag(12.4, 12.8), tag(12.8, 13.2)]  # the filter drops the third
    planner = marker_planner(tmp_path, monkeypatch, (0.0, run))
    assert planner.sounds(A) == [
        (12.0, 12.4, "sound"),
        (12.4, 12.8, "sound"),
        (12.8, 13.2, "sound"),
    ]


def test_a_music_tag_dropped_as_a_hallucination_is_not_sound(tmp_path: Path, monkeypatch) -> None:
    music = {**tag(12.0, 13.0, "[Music]"), "avg_logprob": -3.0}  # the score drops it, no repeat
    planner = marker_planner(tmp_path, monkeypatch, (0.0, [music]))
    assert planner.sounds(A) == []
    assert tighten([row()], planner=planner).after == tighten([row()]).after


def test_a_repeated_music_tag_run_is_sound(tmp_path: Path, monkeypatch) -> None:
    run = [tag(12.0, 12.4, "[Music]"), tag(12.4, 12.8, "[Music]"), tag(12.8, 13.2, "[Music]")]
    planner = marker_planner(tmp_path, monkeypatch, (0.0, run))
    assert len(planner.sounds(A)) == 3
    assert tighten([row()], planner=planner).after != tighten([row()]).after


@pytest.mark.parametrize("text", ["[silence]", "(pause)", "[BLANK_AUDIO]", "[ Silence ]"])
def test_a_silence_tag_never_blocks_a_cut(tmp_path: Path, monkeypatch, text: str) -> None:
    planner = marker_planner(tmp_path, monkeypatch, (0.0, [tag(12.0, 13.0, text)]))
    assert planner.sounds(A) == []
    assert tighten([row()], planner=planner).after == tighten([row()]).after


def test_every_kind_of_marker_counts_as_sound(tmp_path: Path, monkeypatch) -> None:
    segments = [tag(12.0, 12.5, "[Music]"), tag(13.0, 13.4, "(applause)")]
    planner = marker_planner(tmp_path, monkeypatch, (0.0, segments))
    assert planner.sounds(A) == [(12.0, 12.5, "sound"), (13.0, 13.4, "sound")]


def test_a_gap_without_markers_or_events_is_cut_as_before(tmp_path: Path, monkeypatch) -> None:
    speech = {"start": 10.0, "end": 11.0, "text": "hello", "words": [word(10.0, 11.0, "hello")]}
    planner = marker_planner(tmp_path, monkeypatch, (0.0, [speech]))
    assert planner.sounds(A) == []
    assert tighten([row()], planner=planner).after == tighten([row()]).after


def test_markers_of_a_later_part_are_shifted_by_its_offset(tmp_path: Path, monkeypatch) -> None:
    planner = marker_planner(tmp_path, monkeypatch, (0.0, [tag(1.0, 2.0)]), (10.0, [tag(2.0, 3.0)]))
    assert planner.sounds(A) == [(1.0, 2.0, "sound"), (12.0, 13.0, "sound")]
    out = tighten([row()], planner=planner)
    assert out.after != tighten([row()]).after


def test_without_a_transcript_the_edge_planner_has_no_markers(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sources, "parts", lambda _p: [sources.Part(0.0, tmp_path / "none", None)])
    planner = edges.EdgePlanner(tmp_path, resolve=Path)
    monkeypatch.setattr(planner, "words", lambda _s: WORDS)
    assert planner.sounds(A) == []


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
    op = {"op": "tighten", **EVERY} | ({"ids": ids} if ids else {})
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
    cut. Named alone, "c1" is an error saying why (EdgePlanner, R9). Its piece before "d" is
    1.15 s: the smallest piece is lowered so that it would be cut."""
    planner, src = _real_planner(video, home, monkeypatch)
    monkeypatch.setattr(ops.tighten, "MIN_PIECE_S", 0.5)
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
    out = ops.apply_ops(seq, [{"op": "tighten", **EVERY}], [], times, planner=planner)
    assert out.error is None
    assert out.after[:3] == seq[:3] and out.range_removed == []
    assert [r.get("exact") for r in out.after[3:]] == [True, True]
    planned = planner.plan(out.after)
    assert {k: planned[k] for k in ("c1", "d", "in")} == {k: before[k] for k in ("c1", "d", "in")}
    kept = sum(e - s for s, e in planned.values())
    assert sum(e - s for s, e in before.values()) - kept == pytest.approx(2.0)
    assert out.adjustments[0].startswith("Tightened 1 clip: cut 1 pause over 1 s, 2 s in all")
    assert out.adjustments[0].endswith(
        "each joined by a hard cut; 1 clip overlaps another clip, left as it was."
    )
    item = {"op": "tighten", **EVERY, "ids": ["c1"]}
    out = ops.apply_ops(seq, [item], [], times, planner=planner)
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
    op = {"op": "tighten", **EVERY} | ({"ids": ids} if ids else {})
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


@pytest.mark.parametrize(
    "named",
    [
        {"ids": ["c2"]},
        # a local model's one clip as "id" tightened every clip (#1462, sc-tighten-clip-3)
        {"id": "c2"},
        {"id": "c2", "ids": ["c2"]},
    ],
)
def test_ids_tighten_only_those_clips_and_an_unknown_id_is_an_error(named: dict[str, Any]) -> None:
    seq = [row(), row("c2", 9.5, 17.5)]
    out = tighten(seq, named)
    assert [r["id"] for r in out.after][:2] == ["c1", "c2"] and len(out.after) == 3
    assert out.after[0] == seq[0]
    assert "not in the sequence: zz" in (tighten(seq, {"ids": ["zz"]}).error or "")
    assert "not in the sequence: zz" in (tighten(seq, {"id": "zz"}).error or "")
    assert "ids must be" in (tighten(seq, {"ids": "c2"}).error or "")


def test_a_piece_under_a_second_and_a_half_keeps_the_cut_next_to_it() -> None:
    # the cut runs 10.85-13.85: a clip from 9.4 would leave a first piece of 1.45 s
    words = [word(10.0, 10.4), word(14.0, 14.5)]
    planner = Planner({A: words})
    out = tighten([row(start=9.4, end=16.0)], {"max_pause": 0.6}, planner)
    assert out.error == (
        "op 1 (tighten): the pauses over 0.6 s inside the clips would leave a piece under 1.5 s; "
        "tell the user"
    )
    out = tighten([row(start=9.3, end=16.0)], {"max_pause": 0.6}, planner)
    assert out.error is None and len(out.after) == 2
    assert out.after[0]["end"] - out.after[0]["start"] == pytest.approx(1.55)
    assert "(shortest 1.5 s)" in out.adjustments[0]  # 1.55 s


def test_the_sequence_cap_is_checked() -> None:
    words = [word(10.0 + 3 * i, 10.5 + 3 * i) for i in range(30)]
    seq = [row(f"k{i}", 9.5, 100.0) for i in range(ops.MAX_SEGMENTS // 20)]
    out = tighten(seq, planner=Planner({A: words}))
    assert out.error == f"the sequence can hold at most {ops.MAX_SEGMENTS} moments"


# -- dead air, the default (#1711) -----------------------------------------------------------------


def talk(starts_gaps: list[tuple[int, float]], t: float = 20.0) -> list[dict[str, Any]]:
    """Invented words: per sentence ``(words, pause after it)``, each word 0.3 s with 0.2 s
    between the words of a sentence; the last word of a sentence ends in a full stop."""
    out = []
    for n, after in starts_gaps:
        for k in range(n):
            out.append(word(t, t + 0.3, "w." if k == n - 1 else "w"))
            t += 0.3 + (0.2 if k < n - 1 else after)
    return out


# two exchanges of three sentences (1.5 s between them), 4 s apart, then a 12 s silence and a
# third exchange, from 20 s of A
EXCHANGES = talk([(6, 1.5), (5, 1.5), (7, 4.0), (6, 1.5), (4, 1.5), (6, 12.0), (8, 1.5), (5, 0)])


def dead_air(seq, op=None, words=EXCHANGES):
    return tighten(seq, op, Planner({A: words}), mode=None)


def gaps(words) -> list[tuple[float, float]]:
    return [(a["end"], b["start"]) for a, b in pairwise(words)]


def test_dead_air_keeps_each_exchange_whole_and_leaves_a_one_second_beat() -> None:
    clip = row(start=19.5, end=EXCHANGES[-1]["end"] + 0.5)
    out = dead_air([clip])
    assert out.error is None
    pieces = [(r["start"], r["end"]) for r in out.after]
    assert len(pieces) == 3  # the 4 s gap and the 12 s silence go, the sentences stay
    assert all(e - s >= ops.DEAD_AIR_PIECE_S for s, e in pieces)
    for (_s0, e0), (s1, _e1) in pairwise(pieces):
        a, b = next((a, b) for a, b in gaps(EXCHANGES) if a < e0 and s1 < b)
        assert b - a > ops.DEAD_AIR_S  # only dead air is cut, never a pause between sentences
        assert (e0 - a) + (b - s1) == pytest.approx(ops.DEAD_AIR_BEAT_S)
    cut = (clip["end"] - clip["start"]) - sum(e - s for s, e in pieces)
    assert cut == pytest.approx((4.0 - 1.0) + (12.0 - 1.0))
    assert min(e - s for s, e in pieces) == pytest.approx(8.25)
    assert out.adjustments == [
        "Tightened 1 clip: cut 2 dead-air pauses over 2 s, 14 s in all, leaving 3 pieces "
        "(shortest 8.2 s), each joined by a hard cut."
    ]


def test_dead_air_leaves_no_piece_under_four_seconds() -> None:
    # a 3 s pause with a short line after it: the piece after the cut would be 1.15 s
    words = talk([(8, 3.0), (2, 0)])
    out = dead_air([row(start=19.5, end=words[-1]["end"] + 0.2)], words=words)
    assert out.error == (
        "op 1 (tighten): the pauses over 2 s inside the clips would leave a piece under 4 s; "
        "tell the user"
    )
    # every pause would cut it, its pieces may be 1.5 s
    out = tighten([row(start=19.5, end=words[-1]["end"] + 0.7)], planner=Planner({A: words}))
    assert out.error is None and len(out.after) == 2


def test_dead_air_says_how_many_longer_pauses_it_kept_for_the_piece_size() -> None:
    # the 3 s pause before the short last line is kept, the other cuts
    words = talk([(12, 3.0), (12, 3.0), (2, 0)])
    out = dead_air([row(start=19.5, end=words[-1]["end"] + 0.2)], words=words)
    assert out.error is None and len(out.after) == 2
    assert out.adjustments[0].endswith(
        "each joined by a hard cut; 1 longer pause kept to avoid pieces under 4 s."
    )
    # two kept: two short lines between two long ones
    words = talk([(12, 3.0), (2, 3.0), (2, 3.0), (12, 0)])
    out = dead_air([row(start=19.5, end=words[-1]["end"] + 0.2)], words=words)
    assert out.error is None
    assert "; 2 longer pauses kept to avoid pieces under 4 s." in out.adjustments[0]
    # nothing kept: no clause
    out = dead_air([row(start=19.5, end=EXCHANGES[-1]["end"] + 0.5)])
    assert "kept" not in out.adjustments[0]


def test_the_kept_pauses_of_a_clip_with_no_cut_are_counted_too() -> None:
    cut = talk([(12, 3.0), (12, 3.0), (2, 0)], t=20.0)  # one cut, one pause kept
    blocked = talk([(8, 3.0), (2, 0)], t=60.0)  # its only pause is kept
    seq = [
        row("c1", 19.5, cut[-1]["end"] + 0.2),
        row("c2", 59.5, blocked[-1]["end"] + 0.2),
    ]
    out = dead_air(seq, words=cut + blocked)
    assert out.error is None
    assert "Tightened 1 clip:" in out.adjustments[0]
    assert "; 2 longer pauses kept to avoid pieces under 4 s." in out.adjustments[0]


def test_every_pause_says_how_many_longer_pauses_it_kept_for_the_piece_size() -> None:
    # a 1.3 s pause after a 2-word line would leave a 1.4 s piece before it: kept
    words = talk([(8, 1.3), (1, 1.3), (8, 0)])
    out = tighten([row(start=19.5, end=words[-1]["end"] + 0.2)], planner=Planner({A: words}))
    assert out.error is None
    assert "; 1 longer pause kept to avoid pieces under 1.5 s." in out.adjustments[0]
    assert "kept" not in tighten([row()]).adjustments[0]


def test_a_summary_echoing_the_kept_pauses_clause_passes_the_claim_check() -> None:
    out = dead_air([row(start=19.5, end=EXCHANGES[-1]["end"] + 0.5)])
    for summary in (
        "Cut 2 dead-air pauses; 25 longer pauses kept to avoid pieces under 4 s.",
        "Tightened 3 clips; 1 longer pause kept to avoid pieces under 1.5 s.",
    ):
        assert ops.summary_gap(summary, out.diff) is None, summary


def test_dead_air_takes_a_longer_max_pause_and_still_keeps_a_one_second_beat() -> None:
    clip = row(start=19.5, end=EXCHANGES[-1]["end"] + 0.5)
    out = dead_air([clip], {"max_pause": 5})  # the 4 s gap stays now
    assert out.error is None and len(out.after) == 2
    cut = (clip["end"] - clip["start"]) - sum(r["end"] - r["start"] for r in out.after)
    assert cut == pytest.approx(12.0 - 1.0)
    assert "cut 1 dead-air pause over 5 s, 11 s in all, leaving 2 pieces" in out.adjustments[0]
    assert dead_air([clip], {"mode": "dead_air", "max_pause": 2}).after == dead_air([clip]).after


def test_every_pause_shrinks_the_sentence_gaps_too() -> None:
    clip = row(start=19.5, end=EXCHANGES[-1]["end"] + 0.5)
    out = tighten([clip], planner=Planner({A: EXCHANGES}))
    assert out.error is None
    assert len(out.after) > len(dead_air([clip]).after)
    assert all(r["end"] - r["start"] >= ops.MIN_PIECE_S for r in out.after)
    assert out.adjustments[0].startswith("Tightened 1 clip: cut all ")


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
        ("why not tighten it", True),  # a suggestion, not a refusal (#1750)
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
    rule = prompting.cut_rule(Intent.from_regex("remove pauses longer than 3 seconds"))
    assert rule == prompting.TIGHTEN_RULE  # the pauses' length, not time to cut
    unread = Intent(unread=("pauses",))  # a reply that left the pauses out (#1787)
    assert intent.merge(Intent.from_regex("cut the dead air"), unread).tightens
    for text in (
        "remove the pauses and cut 20 s off the end",
        "remove the dead air and shorten it by 30 s",
    ):
        assert prompting.cut_rule(Intent.from_regex(text)) != prompting.TIGHTEN_RULE, text


def test_a_dead_air_summary_passes_the_claim_check() -> None:
    out = dead_air([row(start=19.5, end=EXCHANGES[-1]["end"] + 0.5)])
    assert out.error is None
    for summary in (
        "I removed 2 dead-air pauses.",
        "Cut out 2 dead-air pauses, 14 s in all.",
        "Removed the dead air between the exchanges.",
        "Removed the dead-air pauses.",
    ):
        assert ops.summary_gap(summary, out.diff) is None, summary
    assert ops.summary_gap("Removed the dead air and clip 2.", out.diff) is not None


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


@pytest.mark.parametrize(
    ("text", "wanted"),
    [
        ("cut every pause", True),
        ("remove all the pauses", True),
        ("remove all pauses in clip 2", True),
        ("trim each silence", True),
        ("cut every single pause", True),
        ("make it snappy", True),
        ("make it snappier", True),
        ("jump cut the talk", True),
        ("add jump cuts between the lines", True),
        ("cut the dead air", False),  # dead air alone: the default
        ("remove long pauses in clip 3", False),
        ("tighten it", False),
        ("make it seamless, not too snappy or boring with dead air", False),
        ("it's too snappy", False),
        ("make it less snappy", False),
        ("don't cut every pause", False),
        ("remove the jump cuts", False),
        ("fewer jump cuts please", False),
        ("there are too many jump cuts", False),
        ("the jump cuts feel awkward", False),
        ("I hate the jump cuts", False),
        ("reduce the jump cuts", False),
        ("the jump-cuts are too much, put the pauses back", False),
        ("keep all the pauses and cut clip 2", False),
        ("leave every pause in, just remove clip 4", False),
        ("keep every silence but cut the dead air", False),
        ("jump cut every line", True),
        ("use more jump cuts", True),
        # a pause length under the dead-air threshold is word level (#1711), 2 s or more is not
        ("trim the pauses down to 1 second", True),
        ("remove pauses over 1.5 s", True),
        ("cut silences longer than 1 second", True),
        ("remove pauses longer than 3 seconds", False),
        ("cut silences over 2 s", False),
        ("the jump cut between clip 2 and 3 is jarring", False),
        ("that jump cut it did looks bad", False),
        ("a jump cut every few seconds is too much", False),
        ("with jump cuts it looks cheap", False),
        ("using jump cuts was a mistake", False),
        # a pause length of 2 s or more is dead air, whatever every or all says (#1711)
        ("remove all the pauses longer than 2 seconds", False),
        ("cut all pauses over 2 s", False),
        ("remove every pause over 3 seconds", False),
        ("tighten every pause over 2.5 s", False),
    ],
)
def test_the_intent_words_of_every_pause(text: str, wanted: bool) -> None:
    assert intent.every_pause(text) is wanted
    assert Intent.from_regex(text).every_pause is wanted
    unread = Intent(unread=("pauses",))  # a reply that left the pauses out (#1787)
    assert intent.merge(Intent.from_regex(text), unread).every_pause is wanted


def test_an_every_pause_turn_gets_the_word_level_rule_and_a_cut_of_seconds_wins() -> None:
    for text in (
        "cut every pause",
        "make it snappy",
        "trim all pauses down to 1 second",
        "trim the pauses down to 1 second",
        "remove pauses over 1.5 s",
    ):
        assert prompting.cut_rule(Intent.from_regex(text)) == prompting.EVERY_PAUSE_RULE, text
    assert '"mode": "every_pause"' in prompting.EVERY_PAUSE_RULE
    assert "mode" not in prompting.TIGHTEN_RULE
    assert prompting.cut_rule(Intent.from_regex("cut the dead air")) == prompting.TIGHTEN_RULE
    for text in (
        "cut pauses over 3 s",
        "remove all the pauses longer than 2 seconds",
        "cut all pauses over 2 s",
        "remove every pause over 3 seconds",
        "tighten every pause over 2.5 s",
    ):
        assert prompting.cut_rule(Intent.from_regex(text)) == prompting.TIGHTEN_RULE, text
    assert intent.WORD_LEVEL_PAUSE_S == ops.DEAD_AIR_S
    for text in ("cut every pause and 20 s off the end", "make it snappy, shorten it by 30 s"):
        assert prompting.cut_rule(Intent.from_regex(text)) != prompting.EVERY_PAUSE_RULE, text
    assert prompting.cut_rule(Intent.from_regex("should I cut every pause?")) == ""


def test_the_ops_list_shows_tighten_without_max_pause_or_mode() -> None:
    line = next(x for x in context.RULES.splitlines() if '"tighten"' in x)
    assert "max_pause" not in line and "mode" not in line
