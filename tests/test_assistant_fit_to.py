"""AI Chat's ``fit_to`` op (#1370, #1781): the whole edit fitted to a length by code. Over it,
the best clips that fit are kept when the cut is large, then a shorten takes the rest evenly;
under it, the plain ends move later within their room. The worlds are
invented: raw ranges (no planner) or :class:`PurePlanner` over invented words and events."""

from __future__ import annotations

import inspect
import re
from dataclasses import replace
from typing import Any

import pytest

from assistant_helpers import A, B, FakeProvider, call, run
from cutpoint.assistant import amounts, edges, intent, offers, ops, proposing, session
from cutpoint.assistant.providers import Reply
from test_assistant_cut_range import PurePlanner
from test_assistant_output import TimedPlanner
from test_assistant_tighten import Planner, word

STARTS = (10.0, 50.0, 90.0, 130.0, 170.0)  # five 20 s clips of A, scores 10 to 50


def world(score: dict[str, float] | None = None) -> tuple[list[dict], list[dict]]:
    rows = [
        {"id": f"k{n}", "source": A, "start": s, "end": s + 20.0, "label": f"k{n}"}
        for n, s in enumerate(STARTS, 1)
    ]
    cands = [{**r, "score": (score or {}).get(r["id"], 10.0 * n)} for n, r in enumerate(rows, 1)]
    return rows, cands


def durations() -> ops.Durations:
    return ops.Durations({A: 300.0, B: 30.0}, lambda _p: None)


def fit(rows: list[dict], seconds: float, cands: list[dict], planner: Any = None, *more: dict):
    op = {"op": "fit_to", "seconds": seconds}
    return ops.apply_ops(rows, [*more, op], cands, durations(), planner=planner)


def length(rows: list[dict], planner: Any = None) -> float:
    return amounts.edit_map(rows, planner.plan(rows) if planner is not None else None)[-1][1]


def within(got: float, seconds: float) -> bool:
    """At or just under the length asked."""
    return seconds - amounts.tolerance(seconds) - 0.05 <= got <= seconds + 0.05


def test_over_the_length_a_small_cut_shortens_every_clip_and_removes_none() -> None:
    rows, cands = world()
    out = fit(rows, 90.0, cands)  # 100 s: 10 s off, under a quarter of the edit
    assert out.error is None, out.error
    assert [r["id"] for r in out.after] == [r["id"] for r in rows]
    assert within(length(out.after), 90.0)
    line = out.adjustments[0]
    assert line.startswith("Fit the edit to 90 s: shortened 5 by ") and "now " in line, line
    assert out.range_removed == []


def test_over_the_length_a_big_cut_keeps_the_best_that_fit_then_shortens() -> None:
    rows, cands = world()
    out = fit(rows, 50.0, cands)  # 100 s to 50 s: k5, k4, k3 fit, k1 (10) and k2 (20) go
    assert out.error is None, out.error
    assert [r["id"] for r in out.after] == ["k3", "k4", "k5"]
    assert out.range_removed == ["k1", "k2"]  # not the "you removed N clips" guard's
    assert within(length(out.after), 50.0)
    line = out.adjustments[0]
    assert line.startswith(
        "Fit the edit to 50 s: removed 2 clips, keeping the best that fit, shortened 3 by "
    ), line


def test_a_tie_of_scores_removes_the_later_clip() -> None:
    rows, cands = world({"k2": 10.0, "k4": 10.0, "k1": 90.0, "k3": 90.0, "k5": 90.0})
    out = fit(rows, 75.0, cands)  # 100 s: one 20 s clip goes, the later of the two tied
    assert out.error is None, out.error
    assert out.range_removed[0] == "k4"


def test_exact_clips_sticky_edges_and_unscored_clips_are_never_removed() -> None:
    rows, cands = world()
    rows[0] = {**rows[0], "exact": True}
    rows[1] = {**rows[1], "sticky_start": True}
    cands = [c for c in cands if c["id"] != "k3"]  # no moment score
    out = fit(rows, 50.0, cands)
    assert out.error is None, out.error
    assert set(out.range_removed) <= {"k4", "k5"}
    after = {r["id"]: r for r in out.after}
    assert after["k1"] == rows[0]  # exact: as it is
    assert after["k2"]["start"] == rows[1]["start"] and after["k2"]["sticky_start"] is True


def test_a_sticky_edge_stays_and_its_clip_gives_at_the_other_edge() -> None:
    rows, cands = world()
    rows = [{**r, "sticky_end": True} for r in rows]
    out = fit(rows, 90.0, cands)
    assert out.error is None, out.error
    for old, new in zip(rows, out.after, strict=True):
        assert new["end"] == old["end"] and new["sticky_end"] is True
    assert within(length(out.after), 90.0)


def test_under_the_length_the_ends_move_later_within_their_room_and_stay_plain() -> None:
    rows, cands = world()
    out = fit(rows, 130.0, cands)  # 100 s: 30 s more, 10 s of room per end
    assert out.error is None, out.error
    assert within(length(out.after), 130.0)
    for old, new in zip(rows, out.after, strict=True):
        assert new["start"] == old["start"]
        assert old["end"] <= new["end"] <= old["end"] + ops.MAX_GROW_S + 1e-6
        assert "sticky_end" not in new  # plain, as Auto-fill's
    assert out.adjustments[0].startswith("Fit the edit to 130 s: lengthened 5 clips by ")


def test_under_the_length_with_too_little_room_says_how_short_it_is() -> None:
    rows, cands = world()
    out = fit(rows, 200.0, cands)  # 50 s of room at most
    assert out.error is None, out.error
    assert length(out.after) == pytest.approx(150.0, abs=0.01)
    assert out.adjustments[0] == (
        "Fit the edit to 150 s, of the 200 s asked (50 s short: no clip has more room; add "
        "moments): lengthened 5 clips by 50 s in all."
    )
    exact = [{**r, "exact": True} for r in rows]
    assert fit(exact, 200.0, cands).error == (
        "op 1 (fit_to): the edit is 100 s, 100 s short of the 200 s asked, and no clip has room "
        "to lengthen; add moments"
    )


def test_an_edit_already_within_the_tolerance_is_an_error() -> None:
    rows, cands = world()
    assert fit(rows, 101.0, cands).error == (
        "op 1 (fit_to): the edit is already 100 s, within the 101 s asked"
    )
    assert fit(rows, 0.0, cands).error == (
        "op 1 (fit_to): needs seconds, the length of the whole edit (at least 0.1 s)"
    )


def test_a_fit_blocked_by_exact_clips_and_dialogue_says_what_it_reached() -> None:
    """k1-k3 exact, k4 and k5 mostly a dialogue stretch and without a moment score: nothing
    can go, only the free room outside the stretches is cut, and the line says so. The shorten
    of the whole 50 s cuts nothing here, so fit_to asks for less, halving until one cuts."""
    rows, cands = world()
    rows = [{**r, "exact": True} for r in rows[:3]] + rows[3:]
    events = {A: [{"kind": "text", "type": "dialogue", "source": A, "start": s + 4, "end": s + 17}
                  for s in STARTS[3:]]}  # fmt: skip
    planner = PurePlanner({}, events, 300.0)
    out = fit(rows, 50.0, cands[:3], planner)
    assert out.error is None, out.error
    assert out.range_removed == []
    line = out.adjustments[0]
    assert line.startswith("Fit the edit to "), line
    assert ", of the 50 s asked (the rest would cut into a dialogue stretch or exact clips)" in line
    for old, new in zip(rows[3:], out.after[3:], strict=True):  # each keeps its stretch whole
        assert new["start"] <= old["start"] + 4 - 0.1 and new["end"] >= old["start"] + 17


def test_fit_to_measures_with_the_planner_it_is_given() -> None:
    """With smart tails the ends are 2 s later: 110 s; without them 100 s. Each fit lands at
    the length asked as that planner plans it, as a proposal with a set_output timing does."""
    rows, cands = world()
    on, off = TimedPlanner(), TimedPlanner().timed(TimedPlanner().timing.with_output(
        {"smart_tail": False}))  # fmt: skip
    for planner in (on, off):
        out = fit(rows, 80.0, cands, planner)
        assert out.error is None, out.error
        assert within(length(out.after, planner), 80.0)


def test_fit_to_after_other_ops_of_the_proposal_counts_their_rows() -> None:
    rows, cands = world()
    out = fit(rows, 70.0, cands, None, {"op": "remove", "id": "k5"})  # 80 s after the remove
    assert out.error is None, out.error
    assert "k5" not in {r["id"] for r in out.after}
    assert within(length(out.after), 70.0)


def test_removing_stops_at_the_first_clip_that_would_take_the_edit_under_the_length() -> None:
    """80 s to 45 s: the lowest score (big, 60 s) would leave 20 s, so nothing is removed, not
    the next clips in score order, and the three are shortened evenly."""
    rows = [
        {"id": "big", "source": A, "start": 10.0, "end": 70.0, "label": "big"},
        {"id": "s1", "source": A, "start": 100.0, "end": 110.0, "label": "s1"},
        {"id": "s2", "source": A, "start": 130.0, "end": 140.0, "label": "s2"},
    ]
    scores = {"big": 1.0, "s1": 5.0, "s2": 9.0}
    cands = [{**r, "score": scores[r["id"]]} for r in rows]
    out = fit(rows, 45.0, cands)
    assert out.error is None, out.error
    assert out.range_removed == [] and [r["id"] for r in out.after] == ["big", "s1", "s2"]
    assert within(length(out.after), 45.0)
    assert all(r["end"] - r["start"] < 60.0 for r in out.after[:1])


def test_a_single_clip_is_shortened_to_the_length() -> None:
    rows, cands = world()
    out = fit(rows[:1], 5.0, cands[:1])
    assert out.error is None, out.error
    assert out.range_removed == [] and len(out.after) == 1
    assert within(length(out.after), 5.0)


def test_a_tiny_length_removes_all_but_the_best_clip_and_shortens_it() -> None:
    rows = [
        {"id": f"t{n:02d}", "source": A, "start": 10.0 + 14 * n, "end": 18.0 + 14 * n, "label": "t"}
        for n in range(20)
    ]
    cands = [{**r, "score": float(n)} for n, r in enumerate(rows)]
    out = fit(rows, 1.0, cands)
    assert out.error is None, out.error
    assert len(out.range_removed) == 19 and [r["id"] for r in out.after] == ["t19"]
    assert within(length(out.after), 1.0)


# -- a fit the snap took over the length is corrected (#1370) ------------------------------------


def speech(start: float, end: float, every: int) -> list[dict[str, Any]]:
    """Talk from ``start`` to ``end``: a 1 s word every 1.15 s, a 0.9 s pause after each
    ``every`` words, so a cut lands at a pause and a plain end at a sentence's end."""
    out, t, n = [], start, 0
    while t < end:
        out.append({"word": "w", "start": round(t, 3), "end": round(t + 1.0, 3)})
        n += 1
        t += 1.0 + (0.9 if n % every == 0 else 0.15)
    return out


def talk_world(lens: tuple[float, ...], every: int, dialogue: bool = False, whole: bool = False):
    """Clips of A ``lens`` long, 60 s apart, scores 10, 20, ... in order, over continuous talk
    from 4 s before each to 8 s after it; with ``dialogue`` every other clip is mostly a
    dialogue stretch, with ``whole`` every clip is one from 1 s in to 1 s before its end."""
    rows, said, events = [], [], []
    for k, n in enumerate(lens):
        s = 20.0 + 60.0 * k
        rows.append({"id": f"c{k}", "source": A, "start": s, "end": s + n, "label": f"c{k}"})
        said += speech(s - 4, s + n + 8, every)
        if (dialogue and k % 2 == 0) or whole:
            end = s + n - (1 if whole else 3)
            events.append(
                {"kind": "text", "type": "dialogue", "source": A, "start": s + 1, "end": end}
            )
    cands = [{**r, "score": 10.0 * (k + 1)} for k, r in enumerate(rows)]
    planner = PurePlanner({A: said}, {A: events}, 2000.0)
    return rows, cands, planner


def fit_far(rows: list[dict], seconds: float, cands: list[dict], planner: Any) -> ops.Outcome:
    """:func:`fit` over a source long enough for the talk world."""
    op = {"op": "fit_to", "seconds": seconds}
    far = ops.Durations({A: 2000.0}, lambda _p: None)
    return ops.apply_ops(rows, [op], cands, far, planner=planner)


def stated(line: str) -> float:
    """The length a fit_to line gives the edit: "now N s", or "Fit the edit to N s, of"."""
    m = re.search(r"; now ([\d.]+) s", line) or re.match(r"Fit the edit to ([\d.]+) s, of", line)
    assert m is not None, line
    return float(m.group(1))


@pytest.mark.parametrize(
    ("lens", "every", "dialogue", "seconds"),
    [
        # the shorten's cuts at pauses and the sentence-end snap left 62.1 s of 60 s
        ((15.0,) * 6, 4, False, 60.0),
        # a short length: 46.7 s of 45 s, the rest of each clip speech
        ((30.0, 30.0, 30.0), 8, False, 45.0),
        # dialogue stretches kept whole: 47 s of 45 s
        ((30.0, 30.0, 30.0), 4, True, 45.0),
    ],
    ids=["snap", "short-length", "dialogue"],
)
def test_a_fit_left_over_the_length_is_corrected_into_the_window(
    lens: tuple[float, ...], every: int, dialogue: bool, seconds: float
) -> None:
    """Each fit stopped over the length before: one more clip goes and the rest is shortened
    or lengthened back, measured as planned (snaps and all), until it is at or up to 3 % under
    the length asked, and the line says the length the edit has."""
    rows, cands, planner = talk_world(lens, every, dialogue)
    out = fit_far(rows, seconds, cands, planner)
    assert out.error is None, out.error
    got = length(out.after, planner)
    assert 0.97 * seconds <= got <= seconds + ops.LENGTH_EPS, (got, out.adjustments)
    line = out.adjustments[0]
    assert line.startswith(f"Fit the edit to {seconds:g} s: "), line
    assert stated(line) == pytest.approx(got, abs=0.05)


def test_a_fit_that_cannot_land_in_the_window_keeps_the_closest_under_within_a_tenth() -> None:
    """Dialogue stretches fill the clips, 79 s asked: no cut lands in the window, so the
    closest fit at or under the length is kept (75.3 s), as it keeps more than
    ops.FIT_UNDER_SHARE of it (Auto-fill can top it up), and the line says how long it is and how
    short. (The world before, four clips with speech to 90 s, now lands: #1887.)"""
    rows, cands, planner = talk_world((30.0, 30.0, 30.0), 4, whole=True)
    out = fit_far(rows, 79.0, cands, planner)
    assert out.error is None, out.error
    got = length(out.after, planner)
    assert ops.FIT_UNDER_SHARE * 79.0 <= got <= 79.0 - ops.LENGTH_EPS - amounts.tolerance(79.0)
    line = out.adjustments[0]
    assert line.startswith(f"Fit the edit to {got:.1f} s, of the 79 s asked ("), line
    assert "s short: no clip has more room; add moments)" in line
    assert stated(line) == pytest.approx(got, abs=0.05)


def test_a_fit_far_under_gives_way_to_a_nearer_one_over_the_length(monkeypatch) -> None:
    """Dialogue stretches fill every clip: the closest fit under 60 s is 49.2 s, under
    ops.FIT_UNDER_SHARE of it, and one over it is nearer, 67.1 s, so that one is kept, and the
    line says it is over and why."""
    rows, cands, planner = talk_world((35.0,) * 4, 4, whole=True)
    out = fit_far(rows, 60.0, cands, planner)
    assert out.error is None, out.error
    got = length(out.after, planner)
    assert got == pytest.approx(67.1, abs=0.05)
    line = out.adjustments[0]
    assert line.startswith("Fit the edit to 67.1 s, of the 60 s asked (the rest would cut into "), (
        line
    )
    assert "a dialogue stretch" in line
    monkeypatch.setattr(ops.length, "FIT_UNDER_SHARE", 0.0)  # under at any length: the far one
    under = fit_far(rows, 60.0, cands, planner)
    assert length(under.after, planner) == pytest.approx(49.15, abs=0.05)


def test_a_fit_under_within_a_tenth_is_kept_though_one_over_is_nearer(monkeypatch) -> None:
    """The closest fit under 63 s is 60.2 s, within ops.FIT_UNDER_SHARE of it: it is kept, never
    over, though 63.2 s is nearer (the nearer of the two once the share is out of reach). (The
    world before, 60 s of three clips, now lands: #1887.)"""
    rows, cands, planner = talk_world((20.0, 33.0, 27.0), 4, whole=True)
    out = fit_far(rows, 63.0, cands, planner)
    assert out.error is None, out.error
    got = length(out.after, planner)
    assert got == pytest.approx(60.21, abs=0.05) and got >= ops.FIT_UNDER_SHARE * 63.0
    line = out.adjustments[0]
    assert line.startswith("Fit the edit to 60.2 s, of the 63 s asked (2.8 s short: "), line
    monkeypatch.setattr(ops.length, "FIT_UNDER_SHARE", 2.0)  # never in reach: the nearer of the two
    nearest = fit_far(rows, 63.0, cands, planner)
    assert length(nearest.after, planner) == pytest.approx(63.2, abs=0.05)


def test_a_fit_kept_from_before_a_removal_budget_takes_none_of_its_pins(monkeypatch) -> None:
    """A removal budget's guard pins a clip and drops a hidden one, but the fit kept is the
    shorten-only one before it (87.1 s of 90 s, all four clips): it carries none of those pins,
    as fits tried side by side never share them (#1370 review)."""
    guard = ops._guard_walls

    def walls(before, after, planner, *args, **kwargs):
        rows, pins = guard(before, after, planner, *args, **kwargs)
        if inspect.stack()[1].function == "without":  # a removal budget's guard only
            pins.pinned.append("c3")
            pins.dropped.append("c2")
        return rows, pins

    monkeypatch.setattr(ops.length, "_guard_walls", walls)
    rows, cands, planner = talk_world((12.0, 26.0, 19.0, 23.0), 6)
    out = fit_far(rows, 90.0, cands, planner)
    assert out.error is None, out.error
    assert [r["id"] for r in out.after] == ["c0", "c1", "c2", "c3"]
    assert out.range_removed == []
    assert "keep their edges" not in out.adjustments[0]
    assert "hidden clip" not in out.adjustments[0]


# fit_to sets the length of the WHOLE edit: edge-trim and range wording is no such length, also
# where the model's reading gives one (a local model reads "trim the first 5 min" as 300 s)
@pytest.mark.parametrize(
    "text",
    [
        "trim the first 5 min",
        "trim the last minute",
        "cut the last minute",
        "remove the opening 2 minutes",
        "cut the ending 30 s",
        "trim the last 1:00",
        "keep only 2:00 to 3:00",
        "keep only 2:00-3:00",
        "keep only 2 to 3 minutes",
    ],
)
def test_edge_trim_and_range_wording_is_no_length_of_the_edit(text: str) -> None:
    regex = intent.Intent.from_regex(text)
    assert regex.target_seconds is None and intent.excludes_length(text)
    # the fallback reads no length; a reading's own stands (#1787), none here
    assert intent.merge(regex, None).target_seconds is None
    assert intent.merge(regex, intent.Intent(edit=True)).target_seconds is None


@pytest.mark.parametrize(
    "text",
    [
        "make it 60 seconds",
        "cut it down to 90 seconds",
        "make it 2-3 minutes long",
        "make it 2 to 3 minutes",
        "get it down from 4:00 to 2:30",
        "shorten it from 5 to 3 minutes",
        "cut the end, make it 1:30 to 2:00 long",
        "make it 2 minutes, keep the first goal",
        "make it 2 minutes and drop the last minute",
        "trim the last minute so it's 3 min",
    ],
)
def test_a_length_of_the_whole_edit_still_is_one(text: str) -> None:
    regex = intent.Intent.from_regex(text)
    assert not intent.excludes_length(text)
    assert intent.merge(regex, intent.Intent(target_seconds=300.0)).target_seconds == 300.0


# a fit_to op where the message names only a part of the video (the model of a local setup reads
# "trim the first 5 min" as a length): code builds the part's op and shows it first, the model's
# proposal its second choice (D4); with no part read in full, the fit_to goes through
FIT_300 = {"op": "fit_to", "seconds": 300}
CUT_5 = {"op": "cut_range", "edit_from": 0, "edit_to": 5}


def _kinds(turn: Any) -> list[str]:
    return [e["kind"] for e in turn.view()["events"]]


def _code_first(
    fake: FakeProvider,
    turn: Any,
    code: list[dict[str, Any]],
    model: list[dict[str, Any]],
    line: str,
) -> dict[str, Any]:
    """Assert the turn shows code's proposal of ``code`` ops first, its summary starting with
    ``line``, and the model's ``model`` ops as its one suggestion; nothing sent back."""
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1, fake.requests[-1]["messages"][-1]["content"]
    assert _kinds(turn) == ["proposal"]
    proposal = turn.view()["events"][0]
    assert proposal["ops"] == code
    assert proposal["summary"].startswith(line), proposal["summary"]
    [second] = proposal["suggestions"]
    assert second["summary"] == proposing.AS_PROPOSED and second["ops"] == _real(model)
    return proposal


def _real(ops_: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``ops_`` with the ids the model sees (m4) as the clips' own (k4), as a proposal holds them."""

    def real(x: Any) -> Any:
        return f"k{x[1:]}" if isinstance(x, str) and x.startswith("m") else x

    return [
        {
            k: ([real(v) for v in val] if k == "ids" else real(val) if k == "id" else val)
            for k, val in op.items()
        }
        for op in ops_
    ]


def test_a_fit_to_for_an_edge_trim_gets_code_s_shorten_first() -> None:
    assert intent.Intent.from_regex("trim the first 5 min").names_part
    fake, turn = _part_turn("trim the first 5 min", None, _proposed(FIT_300))
    shorten = {"op": "shorten", "seconds": 300.0, "from": "start"}
    _code_first(fake, turn, [shorten], [FIT_300], proposing.SHORTEN_LINE)


@pytest.mark.parametrize(
    "text",
    [
        "cut only 1:00 to 2:00",  # the regexes read no range: the model's reading alone
        "keep only 2:00 to 3:00",  # past the end of the 100 s edit: code's keep does not apply
    ],
)
def test_a_fit_to_for_a_part_not_read_in_full_goes_through(text: str) -> None:
    assert intent.Intent.from_regex(text).names_part
    fake = FakeProvider([call("propose_edit", summary="Fit", ops=[FIT_300])] * 2)
    turn = run(fake, text)
    assert len(fake.requests) == 1 and _kinds(turn) == ["proposal"]
    assert turn.view()["events"][0]["ops"] == [FIT_300]


# a shorten that changes clips outside the first or last N s the message names (#1814): code's
# shorten off that edge first, as for the fit_to above: twelve 50 s clips, 600 s
FIRST_5_MIN = intent.Intent(
    cut_seconds=300.0, cut_from="start", trims_time=True, names_part=True, edit=True
)
LAST_MINUTE = intent.Intent(
    cut_seconds=60.0, cut_from="end", trims_time=True, names_part=True, edit=True
)
SHORTER_60 = intent.Intent(cut_seconds=60.0, trims_time=True, edit=True)  # the whole edit


class _Reads:
    """An intent reader with a fixed reading."""

    def __init__(self, reading: intent.Intent) -> None:
        self.reading = reading

    def read(self, text: str, cancelled: Any = None) -> intent.Intent:
        return self.reading


def _part_turn(
    text: str,
    reading: intent.Intent | None,
    *replies: Reply,
    exact: tuple[str, ...] = (),
    planner: Any = None,
    extra: tuple[dict[str, Any], ...] = (),
    labels: dict[str, str] | None = None,
) -> tuple[FakeProvider, Any]:
    """A turn over twelve 50 s clips k1-k12 of A (k1 at 0-50 s of the edit, at 80-130 s of A),
    ``exact`` ones marked exact, read as ``reading`` (None: the regexes alone); ``extra``:
    moments not in the sequence; ``labels``: a clip's label other than its id."""
    rows = [
        {
            "id": f"k{n}",
            "source": A,
            "start": 80.0 * n,
            "end": 80.0 * n + 50.0,
            "label": (labels or {}).get(f"k{n}", f"k{n}"),
        }
        | ({"exact": True} if f"k{n}" in exact else {})
        for n in range(1, 13)
    ]
    cands = [{**r, "score": 10.0} for r in [*rows, *extra]]
    proj = session.Project(cands, rows, ops.Durations({A: 1100.0}, lambda _p: None), "", "key0")
    proj.edges = planner
    fake = FakeProvider(list(replies))
    turn = session.Turn(fake, proj, text, reader=_Reads(reading) if reading else None)
    turn.start()
    assert turn.done.wait(10)
    return fake, turn


def _shorten(**fields: Any) -> Reply:
    return call("propose_edit", summary="Shortened", ops=[{"op": "shorten", **fields}])


@pytest.mark.parametrize(
    ("text", "reading", "first"),
    [
        ("trim the first 5 minutes", FIRST_5_MIN, {"seconds": 300, "from": "evenly"}),
        ("trim the first 5 minutes", FIRST_5_MIN, {"seconds": 300}),
        ("trim the first 5 minutes", FIRST_5_MIN, {"seconds": 160, "from": "end"}),
        ("trim the last minute", LAST_MINUTE, {"seconds": 60, "from": "start"}),
    ],
)
def test_a_shorten_outside_the_edge_named_gets_code_s_shorten_first(
    text: str, reading: intent.Intent, first: dict[str, Any]
) -> None:
    right = {"op": "shorten", "seconds": reading.cut_seconds, "from": reading.cut_from}
    fake, turn = _part_turn(text, reading, _shorten(**first), _shorten(**first))
    _code_first(fake, turn, [right], [{"op": "shorten", **first}], proposing.SHORTEN_LINE)


@pytest.mark.parametrize(
    ("text", "reading", "fields"),
    [
        ("trim the first 5 minutes", FIRST_5_MIN, {"seconds": 300, "from": "start"}),
        ("trim the first 5 minutes", FIRST_5_MIN, {"seconds": 120, "from": "start"}),
        ("trim the last minute", LAST_MINUTE, {"seconds": 60, "from": "end"}),
        ("make it 60 s shorter", SHORTER_60, {"seconds": 60, "from": "evenly"}),
        ("make it 60 s shorter", SHORTER_60, {"seconds": 60}),
    ],
)
def test_a_shorten_within_the_edge_named_or_of_the_whole_edit_goes_through(
    text: str, reading: intent.Intent, fields: dict[str, Any]
) -> None:
    fake, turn = _part_turn(text, reading, _shorten(**fields))
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1
    assert _kinds(turn) == ["proposal"]
    assert turn.view()["events"][0]["ops"] == [{"op": "shorten", **fields}]


def test_a_whole_edit_shorten_without_a_reading_goes_through() -> None:
    fake, turn = _part_turn(
        "make it 60 s shorter", None, _shorten(seconds=60, **{"from": "evenly"})
    )
    assert len(fake.requests) == 1 and _kinds(turn) == ["proposal"]


class _Fails:
    """An intent reader with no reading (an error, the deadline, an invalid reply)."""

    def read(self, text: str, cancelled: Any = None) -> None:
        return None


@pytest.mark.parametrize("reader", [None, _Fails()], ids=["no reader", "reader fails"])
@pytest.mark.parametrize(
    ("text", "first", "right"),
    [
        (
            "trim the first 5 minutes",
            {"seconds": 300, "from": "evenly"},
            {"seconds": 300, "from": "start"},
        ),
        ("trim the last minute", {"seconds": 60, "from": "start"}, {"seconds": 60, "from": "end"}),
    ],
)
def test_a_shorten_outside_the_edge_named_gets_code_s_without_a_reading(
    reader: Any, text: str, first: dict[str, Any], right: dict[str, Any]
) -> None:
    """#1830: the regexes read the edge a cut comes off when the model gives no reading."""
    rows = [
        {"id": f"k{n}", "source": A, "start": 80.0 * n, "end": 80.0 * n + 50.0, "label": f"k{n}"}
        for n in range(1, 13)
    ]
    cands = [{**r, "score": 10.0} for r in rows]
    proj = session.Project(cands, rows, ops.Durations({A: 1100.0}, lambda _p: None), "", "key0")
    fake = FakeProvider([_shorten(**first), _shorten(**first)])
    turn = session.Turn(fake, proj, text, reader=reader)
    turn.start()
    assert turn.done.wait(10)
    code, model = [{"op": "shorten", **right}], [{"op": "shorten", **first}]
    _code_first(fake, turn, code, model, proposing.SHORTEN_LINE)


def test_a_reading_of_no_edge_wins_over_the_regexes_edge() -> None:
    """#1830: the model read the cut and no edge ("any"): an even shorten goes through."""
    whole = intent.Intent(cut_seconds=300.0, trims_time=True, edit=True)
    evenly = _shorten(seconds=300, **{"from": "evenly"})
    fake, turn = _part_turn("trim the first 5 minutes", whole, evenly)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1 and _kinds(turn) == ["proposal"]


def _proposed(*ops_: dict[str, Any]) -> Reply:
    return call("propose_edit", summary="Done", ops=list(ops_))


FIRST_120 = intent.Intent(
    cut_seconds=120.0, cut_from="start", trims_time=True, names_part=True, edit=True
)
FIRST_MINUTE = intent.Intent(
    cut_seconds=60.0, cut_from="start", trims_time=True, names_part=True, edit=True
)
FROM_START_300 = {"op": "shorten", "seconds": 300, "from": "start"}
R120 = {"op": "shorten", "seconds": 120, "from": "start"}


@pytest.mark.parametrize(
    ("reading", "ops_"),
    [
        (FIRST_5_MIN, [FROM_START_300, {"op": "shorten", "seconds": 2, "from": "each"}]),
        (FIRST_5_MIN, [FROM_START_300, {"op": "shorten", "to": 45}]),
        (FIRST_120, [R120, R120]),  # the second cuts k4 and k5, past the first 120 s
    ],
)
def test_the_shorten_asked_with_another_shorten_gets_code_s_one_shorten_first(
    reading: intent.Intent, ops_: list[dict[str, Any]]
) -> None:
    fake, turn = _part_turn("trim the first 5 minutes", reading, _proposed(*ops_), _proposed(*ops_))
    right = {"op": "shorten", "seconds": reading.cut_seconds, "from": "start"}
    _code_first(fake, turn, [right], ops_, proposing.SHORTEN_LINE)


@pytest.mark.parametrize(
    ("reading", "ops_"),
    [
        (FIRST_120, [{"op": "shorten", "seconds": 120, "from": "start"}]),  # k3 across 120 s
        (FIRST_120, [{"op": "shorten", "seconds": 110, "from": "start"}]),  # k3 100-150 s
        # 310 s: k7 (300-350 s) starts within the tolerance of the first 300 s
        (FIRST_5_MIN, [{"op": "shorten", "seconds": 310, "from": "start"}]),
        # a clip the message names is its own op's (m10 is k10)
        (
            FIRST_5_MIN,
            [{"op": "shorten", "seconds": 120, "from": "start"}, {"op": "remove", "id": "m10"}],
        ),
        (FIRST_5_MIN, [FROM_START_300, {"op": "remove", "id": "m10"}]),
        # a shorten of each clip ("trim 2 s off the start of each clip")
        (FIRST_5_MIN, [{"op": "shorten", "seconds": 2, "from": "each"}]),
        (FIRST_5_MIN, [{"op": "shorten", "to": 45}]),
    ],
)
def test_a_proposal_whose_shorten_stays_in_the_edge_goes_through(
    reading: intent.Intent, ops_: list[dict[str, Any]]
) -> None:
    fake, turn = _part_turn("trim the first 2 minutes", reading, _proposed(*ops_))
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1, fake.requests[-1]["messages"][-1]["content"]
    assert _kinds(turn) == ["proposal"]


def test_the_shorten_asked_goes_through_past_exact_clips() -> None:
    # from the start skips the exact k2 and k3, so the cut reaches past the first 300 s
    fake, turn = _part_turn(
        "trim the first 5 minutes", FIRST_5_MIN, _proposed(FROM_START_300), exact=("k2", "k3")
    )
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1 and _kinds(turn) == ["proposal"]
    assert turn.view()["events"][0]["ops"] == [FROM_START_300]


class _Talk(Planner):
    """:class:`test_assistant_tighten.Planner` as a turn's planner."""

    timing = edges.Timing()

    def unreadable(self, _source: str) -> bool:
        return False


def test_the_shorten_asked_goes_through_with_a_tighten_of_every_clip() -> None:
    # a 4 s pause in each clip: the tighten shortens clips after the first minute too
    said = [
        w
        for n in range(1, 13)
        for w in (word(80.0 * n + 1, 80.0 * n + 2), word(80.0 * n + 6, 80.0 * n + 7))
    ]
    reading = replace(FIRST_MINUTE, tightens=True)
    shorten = {"op": "shorten", "seconds": 60, "from": "start"}
    tight = {"op": "tighten", "mode": "every_pause"}
    fake, turn = _part_turn(
        "trim the first minute and tighten the pauses",
        reading,
        _proposed(shorten, tight),
        planner=_Talk({A: said}),
    )
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1, fake.requests[-1]["messages"][-1]["content"]
    assert _kinds(turn) == ["proposal"]


# only a shorten's own changes count, as applied in order (#1832): a tighten, remove or range
# op elsewhere in the proposal is not the shorten's
PAUSED = [
    w
    for n in range(1, 13)
    for w in (word(80.0 * n + 1, 80.0 * n + 2), word(80.0 * n + 6, 80.0 * n + 7))
]  # a 4 s pause in each clip
TIGHTEN_ALL = {"op": "tighten", "mode": "every_pause"}


@pytest.mark.parametrize(
    "ops_",
    [
        [R120, TIGHTEN_ALL],
        # a part of k12 (550 s to 600 s) split off: not the shorten's
        [{"op": "cut_range", "edit_from": 570, "edit_to": 580}, R120],
        [{"op": "cut_range", "edit_from": 450, "edit_to": 500}, R120],
    ],
)
def test_a_shorten_in_the_edge_with_other_ops_elsewhere_goes_through(
    ops_: list[dict[str, Any]],
) -> None:
    fake, turn = _part_turn(
        "trim the first 5 minutes", FIRST_5_MIN, _proposed(*ops_), planner=_Talk({A: PAUSED})
    )
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1, fake.requests[-1]["messages"][-1]["content"]
    assert _kinds(turn) == ["proposal"]


@pytest.mark.parametrize(
    ("ops_", "others"),
    [
        ([{"op": "shorten", "seconds": 160, "from": "end"}, TIGHTEN_ALL], [TIGHTEN_ALL]),
        (
            [{"op": "remove", "id": "m12"}, {"op": "shorten", "seconds": 160, "from": "end"}],
            [{"op": "remove", "id": "k12"}],
        ),
        # cuts the part of k12 a range op split off: k12's, as planned now
        (
            [
                {"op": "cut_range", "edit_from": 570, "edit_to": 580},
                {"op": "shorten", "seconds": 10, "from": "end"},
            ],
            [],
        ),
        # after 0 s to 250 s is cut, 120 s from the start cuts k6 to k8: past the first 300 s
        ([{"op": "cut_range", "edit_from": 0, "edit_to": 250}, R120], []),
    ],
)
def test_a_shorten_outside_the_edge_with_other_ops_gets_code_s_with_the_others(
    ops_: list[dict[str, Any]], others: list[dict[str, Any]]
) -> None:
    """Code's shorten takes the place of the model's shortens and cuts; its other ops follow."""
    fake, turn = _part_turn(
        "trim the first 5 minutes", FIRST_5_MIN, _proposed(*ops_), planner=_Talk({A: PAUSED})
    )
    proposal = _code_first(fake, turn, [FROM_START_300, *others], ops_, proposing.SHORTEN_LINE)
    assert proposal["length"] < 600.0


def test_a_row_an_earlier_op_made_goes_by_the_clip_it_came_from() -> None:
    now = {
        "k1": {"id": "k1", "source": A, "start": 10.0, "end": 60.0},
        "k2": {"id": "k2", "source": B, "start": 10.0, "end": 60.0},
    }
    part = {"id": "x9", "source": B, "start": 40.0, "end": 60.0}  # split off k2
    assert proposing._now_id(part, now, ()) == "k2"  # by source, though k1 overlaps its times
    assert proposing._now_id({**part, "piece_of": "k1"}, now, ()) == "k1"
    assert proposing._now_id({**now["k1"]}, now, ()) == "k1"
    assert proposing._now_id({**part, "start": 70.0, "end": 80.0}, now, ()) is None  # an add
    assert proposing._now_id(None, now, ()) is None
    # a moment the proposal adds, though it overlaps k2 (#1832 F4)
    assert proposing._now_id({**part, "id": "m5"}, now, {"m5"}) is None


def test_a_shorten_of_an_added_clip_that_overlaps_one_far_in_goes_through() -> None:
    """#1832 F4: k13 (985-1040 s of A) overlaps k12 (960-1010 s), the last clip; added first, the
    shorten from the start cuts only it."""
    k13 = {"id": "k13", "source": A, "start": 985.0, "end": 1040.0, "label": "k13"}
    ops_ = [{"op": "add", "id": "m13", "at": 1}, {"op": "shorten", "seconds": 20, "from": "start"}]
    fake, turn = _part_turn("trim the first 5 minutes", FIRST_5_MIN, _proposed(*ops_), extra=(k13,))
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1, fake.requests[-1]["messages"][-1]["content"]
    assert _kinds(turn) == ["proposal"]


def test_a_length_of_the_whole_edit_with_an_edge_gets_no_shorten_note() -> None:
    reading = replace(FIRST_MINUTE, target_seconds=540.0)
    evenly = _shorten(seconds=60, **{"from": "evenly"})
    fake, turn = _part_turn("trim the first minute so it's 9 minutes", reading, evenly, evenly)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1 and _kinds(turn) == ["proposal"]  # a fit inside the length


def test_a_fit_to_and_a_shorten_for_an_edge_get_code_s_one_shorten_first() -> None:
    both = [{"op": "shorten", "seconds": 100}, {"op": "fit_to", "seconds": 300}]
    fake, turn = _part_turn("trim the first 5 minutes", FIRST_5_MIN, _proposed(*both))
    _code_first(fake, turn, [FROM_START_300], both, proposing.SHORTEN_LINE)


# ... and one outside the range the message cuts ("cut 2:00 to 3:00", the model's reading of it,
# edit seconds) (#1831): code's cut_range first; k3 is 100-150 s, k4 150-200 s
CUT_2_3 = intent.Intent(cut_range=(120.0, 180.0), trims_time=True, names_part=True, edit=True)
RANGE_OP = {"op": "cut_range", "edit_from": 120, "edit_to": 180}


@pytest.mark.parametrize(
    "fields",
    [
        {"seconds": 60},  # evenly: every clip
        {"seconds": 60, "from": "evenly"},
        {"seconds": 60, "from": "start"},
        {"seconds": 60, "from": "end"},
        {"seconds": 20, "ids": ["m3", "m10"]},  # m10 (450-500 s) is outside
        {"seconds": 5, "ids": ["m5"]},  # k5 (200-250 s) starts past 180 s and the slack
    ],
)
def test_a_shorten_outside_the_range_cut_gets_code_s_cut_range_first(
    fields: dict[str, Any],
) -> None:
    fake, turn = _part_turn("cut 2:00 to 3:00", CUT_2_3, _shorten(**fields), _shorten(**fields))
    proposal = _code_first(
        fake, turn, [RANGE_OP], [{"op": "shorten", **fields}], proposing.CUT_LINE
    )
    assert proposal["length"] == pytest.approx(540.0, abs=0.1)


@pytest.mark.parametrize(
    ("reading", "ops_"),
    [
        # inside: k3 and k4 lie wholly in 100 s to 200 s
        (
            replace(CUT_2_3, cut_range=(100.0, 200.0)),
            [{"op": "shorten", "seconds": 20, "ids": ["m3", "m4"]}],
        ),
        # partly: k3 (100-150 s) reaches into 120 s to 180 s
        (CUT_2_3, [{"op": "shorten", "seconds": 10, "ids": ["m3"]}]),
        (CUT_2_3, [{"op": "shorten", "seconds": 20, "ids": ["m3", "m4"]}]),
        # k5 (200-250 s) starts within the tolerance of the range's end (1.8 s)
        (
            replace(CUT_2_3, cut_range=(120.0, 198.5)),
            [{"op": "shorten", "seconds": 5, "ids": ["m5"]}],
        ),
        # the range's own op, and a cut_range with a shorten inside it
        (CUT_2_3, [RANGE_OP]),
        (CUT_2_3, [RANGE_OP, {"op": "shorten", "seconds": 5, "ids": ["m4"]}]),
        # a clip another op names is that op's (m10 is k10)
        (CUT_2_3, [{"op": "shorten", "seconds": 5, "ids": ["m4"]}, {"op": "remove", "id": "m10"}]),
        # a shorten of each clip, as for an edge
        (CUT_2_3, [{"op": "shorten", "seconds": 2, "from": "each"}]),
        (CUT_2_3, [{"op": "shorten", "to": 45}]),
        # a length of the whole edit: the length checks have it
        (replace(CUT_2_3, target_seconds=540.0), [{"op": "shorten", "seconds": 60}]),
        # no range cut: a whole-edit shorten
        (SHORTER_60, [{"op": "shorten", "seconds": 60}]),
    ],
)
def test_a_shorten_in_the_range_cut_or_without_one_goes_through(
    reading: intent.Intent, ops_: list[dict[str, Any]]
) -> None:
    fake, turn = _part_turn("cut 2:00 to 3:00", reading, _proposed(*ops_))
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1, fake.requests[-1]["messages"][-1]["content"]
    assert _kinds(turn) == ["proposal"]


@pytest.mark.parametrize(
    "ops_",
    [
        [{"op": "shorten", "seconds": 10, "ids": ["m3"]}, TIGHTEN_ALL],
        [
            {"op": "cut_range", "edit_from": 470, "edit_to": 480},  # splits k10 (450-500 s)
            {"op": "shorten", "seconds": 10, "ids": ["m3"]},
        ],
        [
            {"op": "cut_range", "edit_from": 450, "edit_to": 500},
            {"op": "shorten", "seconds": 10, "ids": ["m3"]},
        ],
    ],
)
def test_a_shorten_in_the_range_cut_with_other_ops_elsewhere_goes_through(
    ops_: list[dict[str, Any]],
) -> None:
    """#1832: only the shorten's own changes count, as for an edge."""
    fake, turn = _part_turn(
        "cut 2:00 to 3:00", CUT_2_3, _proposed(*ops_), planner=_Talk({A: PAUSED})
    )
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1, fake.requests[-1]["messages"][-1]["content"]
    assert _kinds(turn) == ["proposal"]


@pytest.mark.parametrize(
    ("ops_", "others"),
    [
        ([{"op": "shorten", "seconds": 10, "ids": ["m10"]}, TIGHTEN_ALL], [TIGHTEN_ALL]),
        (
            [{"op": "remove", "id": "m1"}, {"op": "shorten", "seconds": 60, "from": "end"}],
            [{"op": "remove", "id": "k1"}],
        ),
        (
            [
                {"op": "cut_range", "edit_from": 570, "edit_to": 580},
                {"op": "shorten", "seconds": 10, "from": "end"},
            ],
            [],
        ),
    ],
)
def test_a_shorten_outside_the_range_cut_with_other_ops_gets_code_s_with_the_others(
    ops_: list[dict[str, Any]], others: list[dict[str, Any]]
) -> None:
    fake, turn = _part_turn(
        "cut 2:00 to 3:00", CUT_2_3, _proposed(*ops_), planner=_Talk({A: PAUSED})
    )
    _code_first(fake, turn, [RANGE_OP, *others], ops_, proposing.CUT_LINE)


def test_time_taken_off_besides_the_range_cut_goes_through() -> None:
    # "cut 2:00 to 3:00 and 30 s more overall": the shorten is asked
    shorten = {"op": "shorten", "seconds": 30}
    fake, turn = _part_turn(
        "cut 2:00 to 3:00", replace(CUT_2_3, cut_seconds=30.0), _proposed(RANGE_OP, shorten)
    )
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1, fake.requests[-1]["messages"][-1]["content"]
    assert _kinds(turn) == ["proposal"]
    assert turn.view()["events"][0]["ops"] == [RANGE_OP, shorten]


def test_time_taken_off_the_size_of_the_range_cut_is_still_checked() -> None:
    reading = replace(CUT_2_3, cut_seconds=60.0)  # the range's own 60 s, read as a change too
    fake, turn = _part_turn("cut 2:00 to 3:00", reading, _shorten(seconds=60))
    _code_first(fake, turn, [RANGE_OP], [{"op": "shorten", "seconds": 60}], proposing.CUT_LINE)


def test_the_regexes_read_no_range_cut_so_a_shorten_without_a_reading_goes_through() -> None:
    assert intent.Intent.from_regex("cut 2:00 to 3:00").cut_range is None  # the model's alone
    fake, turn = _part_turn("cut 2:00 to 3:00", None, _shorten(seconds=60))
    assert len(fake.requests) == 1 and _kinds(turn) == ["proposal"]


def test_a_shorten_outside_both_an_edge_and_a_range_gets_code_s_cut_and_shorten() -> None:
    reading = replace(CUT_2_3, cut_seconds=60.0, cut_from="start")
    fake, turn = _part_turn("cut 2:00 to 3:00", reading, _shorten(seconds=60))
    code = [RANGE_OP, {"op": "shorten", "seconds": 60.0, "from": "start"}]
    _code_first(fake, turn, code, [{"op": "shorten", "seconds": 60}], proposing.CUT_LINE)


def test_a_range_at_the_edge_named_is_one_cut_range() -> None:
    """ "the first 30 s, 0:00 to 0:30": the range is the edge's time, cut once."""
    reading = replace(CUT_2_3, cut_range=(0.0, 30.0), cut_seconds=30.0, cut_from="start")
    fake, turn = _part_turn("cut 0:00 to 0:30", reading, _shorten(seconds=30))
    cut = {"op": "cut_range", "edit_from": 0.0, "edit_to": 30.0}
    _code_first(fake, turn, [cut], [{"op": "shorten", "seconds": 30}], proposing.CUT_LINE)


def test_the_shorten_asked_for_an_edge_named_with_a_range_goes_through() -> None:
    # "trim the first minute and cut 2:00 to 3:00": the edge's shorten cuts outside the range
    reading = replace(CUT_2_3, cut_seconds=60.0, cut_from="start")
    shorten = {"op": "shorten", "seconds": 60, "from": "start"}
    fake, turn = _part_turn("cut 2:00 to 3:00", reading, _proposed(shorten, RANGE_OP))
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1, fake.requests[-1]["messages"][-1]["content"]
    assert _kinds(turn) == ["proposal"]


def test_a_fit_to_and_a_shorten_for_a_range_get_code_s_cut_range_first() -> None:
    both = [{"op": "shorten", "seconds": 60}, {"op": "fit_to", "seconds": 300}]
    fake, turn = _part_turn("cut 2:00 to 3:00", CUT_2_3, _proposed(*both))
    _code_first(fake, turn, [RANGE_OP], both, proposing.CUT_LINE)


def test_a_fit_to_for_a_range_to_cut_gets_that_cut_not_a_keep_range() -> None:
    """#1840: the note told the model to keep the range the user wants cut out."""
    fake, turn = _part_turn("cut 2:00 to 3:00", CUT_2_3, _proposed(FIT_300))
    _code_first(fake, turn, [RANGE_OP], [FIT_300], proposing.CUT_LINE)


@pytest.mark.parametrize(
    ("text", "seconds", "side", "code"),
    [
        # time off inside or besides the range with no edge: no one op, nothing built
        ("cut 10 s out of 2:00 to 3:00", 10.0, None, None),
        ("cut 2:00 to 3:00 and 30 s more", 30.0, None, None),
        (
            "cut 2:00 to 3:00 and trim the last minute",
            60.0,
            "end",
            [RANGE_OP, {"op": "shorten", "seconds": 60.0, "from": "end"}],
        ),
    ],
)
def test_a_fit_to_for_a_range_and_other_time_off_gets_both_when_read_in_full(
    text: str, seconds: float, side: str | None, code: list[dict[str, Any]] | None
) -> None:
    reading = replace(CUT_2_3, cut_seconds=seconds, cut_from=side)
    fake, turn = _part_turn(text, reading, _proposed(FIT_300))
    if code is not None:
        _code_first(fake, turn, code, [FIT_300], proposing.CUT_LINE)
    else:
        assert len(fake.requests) == 1 and _kinds(turn) == ["proposal"]
        assert turn.view()["events"][0]["ops"] == [FIT_300]


def test_code_s_cut_for_a_range_asked_shorter_gets_no_longer_note() -> None:
    """#1815 after #1831: code's proposal is not sent back for the length either."""
    text = "cut 2:00 to 3:00 and make it shorter"
    assert intent.Intent.from_regex(text).shorter
    evenly = _shorten(seconds=60)
    fake, turn = _part_turn(text, CUT_2_3, evenly, evenly, evenly)
    _code_first(fake, turn, [RANGE_OP], [{"op": "shorten", "seconds": 60}], proposing.CUT_LINE)


# a cut_range that misses the range the message cuts, or the time it takes off an edge (#1851);
# the twelve 50 s clips are 600 s
CUT_40_60 = intent.Intent(cut_range=(40.0, 60.0), trims_time=True, names_part=True, edit=True)
LAST_10 = intent.Intent(
    cut_seconds=10.0, cut_from="end", trims_time=True, names_part=True, edit=True
)
FIRST_10 = replace(LAST_10, cut_from="start")


def _cut(start: float, end: float) -> dict[str, Any]:
    return {"op": "cut_range", "edit_from": start, "edit_to": end}


@pytest.mark.parametrize(
    ("reading", "ops_", "right"),
    [
        (CUT_40_60, [_cut(260.2, 365.2)], _cut(40.0, 60.0)),  # elsewhere
        (CUT_40_60, [_cut(40, 120)], _cut(40.0, 60.0)),  # from the right start, far too long
        (CUT_40_60, [_cut(100, 120), _cut(300, 320)], _cut(40.0, 60.0)),
        (CUT_40_60, [{"op": "cut_range", "from": 260, "to": 280}], _cut(40.0, 60.0)),  # aliases
        (
            CUT_40_60,
            [_cut(260, 280), {"op": "rename", "id": "m1", "label": "Intro"}],
            _cut(40.0, 60.0),
        ),
        (LAST_10, [_cut(520, 595)], {"op": "shorten", "seconds": 10.0, "from": "end"}),  # 75 s
        (LAST_10, [_cut(0, 10)], {"op": "shorten", "seconds": 10.0, "from": "end"}),  # other end
        (FIRST_10, [_cut(590, 600)], {"op": "shorten", "seconds": 10.0, "from": "start"}),
        (
            replace(CUT_2_3, cut_seconds=60.0),  # the range's own 60 s, read as a change too
            [_cut(260, 320)],
            _cut(120.0, 180.0),
        ),
        (FIRST_5_MIN, [_cut(400, 450)], {"op": "shorten", "seconds": 300.0, "from": "start"}),
    ],
)
def test_a_cut_range_that_misses_the_part_named_gets_code_s_op_first(
    reading: intent.Intent, ops_: list[dict[str, Any]], right: dict[str, Any]
) -> None:
    fake, turn = _part_turn("cut that part", reading, _proposed(*ops_), _proposed(*ops_))
    others = [{**op, "id": "k1"} for op in ops_ if op["op"] == "rename"]
    line = proposing.CUT_LINE if reading.cut_range else proposing.SHORTEN_LINE
    _code_first(fake, turn, [right, *others], ops_, line)


@pytest.mark.parametrize(
    ("reading", "ops_"),
    [
        (CUT_40_60, [_cut(40, 60)]),
        (CUT_40_60, [_cut(41.5, 58.5)]),  # a sentence's edges
        # a second cut the user also asked for (the reading holds one range), in either order and
        # with its times moved by the first cut or not
        (CUT_40_60, [_cut(40, 60), _cut(160, 180)]),
        (CUT_40_60, [_cut(180, 200), _cut(40, 60)]),
        (replace(CUT_40_60, cut_range=(180.0, 200.0)), [_cut(40, 60), _cut(160, 180)]),
        (replace(CUT_40_60, cut_range=(180.0, 200.0)), [_cut(40, 60), _cut(180, 200)]),
        (replace(CUT_40_60, cut_range=(580.0, 660.0)), [_cut(580, 600)]),  # past the edit's end
        (CUT_40_60, [{"op": "remove", "id": "m1"}, _cut(260, 280)]),  # not judged: other ops
        (replace(CUT_40_60, target_seconds=580.0), [_cut(260, 280)]),  # a length of the edit
        (FIRST_5_MIN, [_cut(0, 300)]),
        (LAST_MINUTE, [_cut(540, 600)]),
        (LAST_10, [_cut(550, 560)]),  # "10 s out of the closing minute"
        # an edge and a second cut the user also asked for, in either order
        (LAST_MINUTE, [_cut(540, 600), _cut(200, 240)]),
        (LAST_MINUTE, [_cut(200, 240), _cut(500, 560)]),
        (replace(FIRST_10, cut_seconds=30.0), [_cut(0, 30), _cut(240, 300)]),
        # "cut 10 s out of 2:00-3:00"
        (replace(CUT_2_3, cut_seconds=10.0), [_cut(130, 140)]),
        # the range in two cuts: 40-50 then 50-100 of the edit, and one around an earlier one
        (replace(CUT_40_60, cut_range=(40.0, 100.0)), [_cut(40, 50), _cut(40, 90)]),
        (replace(CUT_40_60, cut_range=(40.0, 100.0)), [_cut(50, 60), _cut(40, 90)]),
        # ... whose second one starts at 116.80000000000001 s of the edit
        (replace(CUT_40_60, cut_range=(43.9, 130.3)), [_cut(43.9, 116.8), _cut(43.9, 57.4)]),
        (SHORTER_60, [_cut(260, 320)]),  # no part named
    ],
)
def test_a_cut_range_of_the_part_named_goes_through(
    reading: intent.Intent, ops_: list[dict[str, Any]]
) -> None:
    fake, turn = _part_turn("cut that part", reading, _proposed(*ops_))
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1, fake.requests[-1]["messages"][-1]["content"]
    assert _kinds(turn) == ["proposal"]


# a reading of pauses (#1462): code's tighten only on a turn that ends with no proposal standing;
# clips named are the model's to name
SPOKEN = [
    word(80.0 * n + s, 80.0 * n + s + 1) for n in range(1, 13) for s in (1, 3, 5, 10, 12)
]  # a 4 s pause after 6 s of talk in each clip
DEAD_AIR_ALL = intent.Intent(tightens=True, pauses_clips="all", edit=True)
EVERY_ALL = intent.Intent(every_pause=True, pauses_clips="all", edit=True)
NAME_M2 = {"op": "rename", "id": "m2", "label": "Intro"}
TRIMS = [{"op": "trim", "id": "m3", "end": 280.0}, {"op": "trim", "id": "m4", "start": 330.0}]
REMOVE_M5 = {"op": "remove", "id": "m5"}


def _pauses_turn(
    reading: intent.Intent | None, *replies: Reply, text: str = "cut the dead air"
) -> tuple[FakeProvider, Any]:
    return _part_turn(text, reading, *replies, planner=_Talk({A: SPOKEN}))


@pytest.mark.parametrize(
    ("text", "reading", "model"),
    [
        # a reading of pauses does not overrule the model's edit (#1462: "cut the bit where they
        # say ..." read as pauses had the model's exact cut_range replaced by code's tighten)
        (
            "cut the bit where they say until just one small error",
            DEAD_AIR_ALL,
            [{"op": "cut_range", "edit_from": 60.0, "edit_to": 62.0}],
        ),
        ("make every cut land at the end of a sentence", DEAD_AIR_ALL, TRIMS),
        ("cut the dead air", DEAD_AIR_ALL, [REMOVE_M5]),
        ("cut the dead air", DEAD_AIR_ALL, [*TRIMS, REMOVE_M5, NAME_M2]),
        ("cut the dead air", DEAD_AIR_ALL, [{"op": "shorten", "seconds": 20}]),
        ("cut every pause", EVERY_ALL, TRIMS),
        ("drop clip 5 and take out the silences", replace(DEAD_AIR_ALL, remove=True), [REMOVE_M5]),
        # the model's tighten stands as it is, its clips named; one clip as "id" too (the op
        # takes it for ids, ops/tighten.py: code corrects nothing else of it)
        ("cut the dead air", DEAD_AIR_ALL, [{"op": "tighten", "ids": ["m3"]}]),
        ("cut the dead air", DEAD_AIR_ALL, [{"op": "tighten", "id": "m3"}]),
        ("cut the dead air", replace(DEAD_AIR_ALL, pauses_clips="named"), TRIMS),
        ("cut the dead air", replace(DEAD_AIR_ALL, pauses_clips=None), TRIMS),
    ],
)
def test_a_proposal_of_the_model_s_stands_beside_a_reading_of_pauses(
    text: str, reading: intent.Intent, model: list[dict[str, Any]]
) -> None:
    fake, turn = _pauses_turn(reading, _proposed(*model), text=text)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1 and _kinds(turn) == ["proposal"]
    proposal = turn.view()["events"][0]
    assert proposal["ops"] == _real(model) and proposal["summary"].startswith("Done")
    assert not proposal.get("suggestions")


@pytest.mark.parametrize(
    ("message", "reading", "off", "offered"),
    [
        ("cut the dead air", DEAD_AIR_ALL, (), True),
        ("tighten it", DEAD_AIR_ALL, (), True),
        ("cut the dead air", DEAD_AIR_ALL, ("built_tighten",), False),
        ("cut the dead air", replace(DEAD_AIR_ALL, pauses_clips="named"), (), False),
        # the turn asks something else as well: no fill-in (#1462)
        ("cut the dead air", replace(DEAD_AIR_ALL, cut_range=(60.0, 90.0)), (), False),
        ("drop clip 5 and take out the silences", replace(DEAD_AIR_ALL, remove=True), (), False),
        ("cut the dead air", replace(DEAD_AIR_ALL, target_seconds=60.0), (), False),
        # a negated request the local reader reads as pauses (#1462): no fill-in
        ("don't cut the dead air", DEAD_AIR_ALL, (), False),
        ("do not tighten it", DEAD_AIR_ALL, (), False),
        ("keep the pauses", DEAD_AIR_ALL, (), False),
        # the regexes read the pauses here: a keep of something else does not hold them back
        ("keep the best parts and cut the dead air", DEAD_AIR_ALL, (), True),
        ("tighten it but keep clip 2", DEAD_AIR_ALL, (), True),
        # a known defect, the right behaviour pinned: kept with no negating word or keep, read as
        # pauses, still gets the offer
        pytest.param(
            "leave the silences in",
            DEAD_AIR_ALL,
            (),
            False,
            marks=pytest.mark.xfail(
                strict=True, reason="#1462: kept with no negating word or keep, read as pauses"
            ),
        ),
        # a known limit, not a defect: a request for pauses out the English patterns do not read,
        # with a negating word or keep, is held back; the outcome equals main's (the model's reply)
        ("no more dead air please", DEAD_AIR_ALL, (), False),
        ("I don't like the pauses", DEAD_AIR_ALL, (), False),
        ("keep it tight", DEAD_AIR_ALL, (), False),
    ],
)
def test_a_turn_without_a_proposal_ends_with_code_s_tighten_when_every_clip_is_read(
    monkeypatch: pytest.MonkeyPatch,
    message: str,
    reading: intent.Intent,
    off: tuple[str, ...],
    offered: bool,
) -> None:
    monkeypatch.setattr(proposing, "SEND_BACK_OFF", frozenset(off))
    text = Reply("There is some dead air in the clips.", [], {"role": "assistant"})
    _fake, turn = _pauses_turn(reading, text, text, text=message)
    assert turn.status == "done", turn.error
    proposals = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert [p["ops"] for p in proposals] == ([[{"op": "tighten"}]] if offered else [])
    if offered:
        assert proposals[0]["summary"].startswith(
            "Took the pauses out of every clip (the assistant didn't propose an edit). "
        ), proposals[0]["summary"]
        assert proposals[0]["suggestions"] == []


@pytest.mark.parametrize(
    ("invalid", "then", "ops"),
    [
        # sent back, then text only: nothing stands, so code's tighten is offered
        ({"op": "tighten", "ids": ["m99"]}, None, [{"op": "tighten"}]),
        ({"op": "trim", "id": "m99", "head": 1.0}, None, [{"op": "tighten"}]),
        # sent back, then a valid edit of the model's: it stands, no code tighten
        ({"op": "tighten", "ids": ["m99"]}, TRIMS, _real(TRIMS)),
    ],
)
def test_a_proposal_sent_back_leaves_the_tighten_fill_in_to_what_stands_after(
    invalid: dict[str, Any], then: list[dict[str, Any]] | None, ops: list[dict[str, Any]]
) -> None:
    """#1462: code's tighten is offered only when no proposal of the model's stands at the
    end of the turn, also after validation sent one back (``_offer_end``)."""
    text = Reply("There is some dead air in the clips.", [], {"role": "assistant"})
    second = text if then is None else _proposed(*then)
    _fake, turn = _pauses_turn(DEAD_AIR_ALL, _proposed(invalid), second, text, text)
    assert turn.status == "done", turn.error
    assert _kinds(turn)[0] == "rejected"
    proposals = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert [p["ops"] for p in proposals] == [ops]


# "delete the clip at 1:30": the model removed another clip in most turns (#1462,
# in-en-delete-at-1-30); code corrects its one remove to the clip playing then (k2 plays at
# 50-100 s of the edit, k5 at 200-250 s). The model's own reading removes a clip there.
REMOVES = intent.Intent(remove=True, edit=True)
REMOVE_K2 = [{"op": "remove", "id": "k2"}]
REMOVE_M3 = {"op": "remove", "id": "m3"}
# something else removed at one time: no clip removal, whatever the regexes read (#1462, F5)
NOT_A_CLIP = [
    ("remove the pauses at 1:30", intent.Intent(tightens=True, pauses_clips="named", edit=True)),
    ("remove the pauses at 1:30", intent.Intent(tightens=True, pauses_clips="all", edit=True)),
    ("take out the silence at 1:30", intent.Intent(tightens=True, pauses_clips="named", edit=True)),
    ("remove the music at 1:30", intent.Intent(edit=True)),
    ("delete the caption at 1:30", intent.Intent(output=True, settings=("captions",), edit=True)),
    ("delete the caption at 1:30", intent.Intent(edit=True)),
    ("delete the clip at 1:30", "no reader"),
    ("delete the clip at 1:30", "failed"),
]


def _remove_turn(
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    reading: intent.Intent | str,
    *replies: Reply,
    labels: dict[str, str] | None = None,
) -> tuple[FakeProvider, Any]:
    """:func:`_part_turn` read as ``reading``: "no reader", or "failed" (the reader gives none)."""
    if reading == "failed":
        monkeypatch.setattr(_Reads, "read", lambda _self, _text, cancelled=None: None)
    read = None if reading == "no reader" else REMOVES if reading == "failed" else reading
    assert not isinstance(read, str)
    return _part_turn(text, read, *replies, labels=labels)


@pytest.mark.parametrize(
    ("text", "model", "code", "labels", "reading"),
    [
        # the model reads and removes one other clip, in any language: code's remove of k2 first
        ("delete the clip at 1:30", [REMOVE_M5], REMOVE_K2, None, REMOVES),
        ("delete it at 1:30", [REMOVE_M5], REMOVE_K2, None, REMOVES),
        ("lösche den Clip bei 1:30", [REMOVE_M5], REMOVE_K2, None, REMOVES),
        ("supprime le clip à 1:30", [REMOVE_M5], REMOVE_K2, None, REMOVES),
        # a known limit: the model read a removal and removed a clip, so it decided twice
        ("lösche nicht den Clip bei 1:30", [REMOVE_M5], REMOVE_K2, None, REMOVES),
        (
            "delete the clip at 1:30",
            [REMOVE_M5, NAME_M2],
            [_real([NAME_M2])[0], *REMOVE_K2],
            None,
            REMOVES,
        ),
        # a known limit: a source time is read as the edit's (source 3:25 is in k2)
        (
            "remove the part at 3:25 in the source",
            [{"op": "remove", "id": "m2"}],
            [{"op": "remove", "id": "k5"}],
            None,
            REMOVES,
        ),
        # the model right, removing none or several, or code cannot tell: the model's stands
        ("delete the clip at 1:30", [{"op": "remove", "id": "m2"}], None, None, REMOVES),
        (
            "lösche den Clip bei 1:30",
            [{"op": "cut_range", "edit_from": 90, "edit_to": 100}],
            None,
            None,
            REMOVES,
        ),
        (
            "delete the clip at 1:30 and the one after it",
            [{"op": "remove", "id": "m2"}, REMOVE_M3],
            None,
            None,
            REMOVES,
        ),
        (
            "delete the clip at 1:30 and the one after it",
            [REMOVE_M3, REMOVE_M5],
            None,
            None,
            REMOVES,
        ),
        ("delete the clip at 1:40", [REMOVE_M5], None, None, REMOVES),  # on a boundary
        ("delete the clip at 11:00", [REMOVE_M5], None, None, REMOVES),  # past the end
        ("delete the clips at 1:30 and 2:30", [REMOVE_M5], None, None, REMOVES),  # two times
        ("delete clip 5 at 1:30", [REMOVE_M5], None, None, REMOVES),  # a clip named as well
        ("delete the k5 clip at 1:30", [REMOVE_M5], None, None, REMOVES),  # by its label
        # a label inside an ordinary word ("art" in "start") errs toward building nothing
        ("delete the clip at 1:30 from the start", [REMOVE_M5], None, {"k7": "art"}, REMOVES),
        # no clip removal read by the model itself, or none read
        *((text, [REMOVE_M5], None, None, reading) for text, reading in NOT_A_CLIP),
    ],
)
def test_a_clip_removed_by_its_time_gets_code_s_remove_in_the_place_of_the_model_s_other(
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    model: list[dict[str, Any]],
    code: list[dict[str, Any]] | None,
    labels: dict[str, str] | None,
    reading: intent.Intent | str,
) -> None:
    fake, turn = _remove_turn(monkeypatch, text, reading, _proposed(*model), labels=labels)
    if code is not None:
        _code_first(fake, turn, code, model, offers.REMOVED_AT_LINE)
        return
    assert turn.status == "done", turn.error
    proposal = next(e for e in turn.view()["events"] if e["kind"] == "proposal")
    assert proposal["ops"] == _real(model) and not proposal.get("suggestions")


def test_the_eval_switch_turns_code_s_remove_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proposing, "SEND_BACK_OFF", frozenset({"built_remove_at"}))
    _fake, turn = _part_turn("delete the clip at 1:30", REMOVES, _proposed(REMOVE_M5))
    proposal = turn.view()["events"][0]
    assert proposal["ops"] == _real([REMOVE_M5]) and not proposal.get("suggestions")


@pytest.mark.parametrize(
    ("text", "reading", "offered"),
    [
        ("delete the clip at 1:30", REMOVES, True),  # the regexes read the removal too
        ("delete it at 1:30", REMOVES, True),
        ("lösche den Clip bei 1:30", REMOVES, False),  # the model's alone
        ("don't delete the clip at 1:30", REMOVES, False),  # the regexes read it negated
        ("delete the clip at 1:30 and the one at 2:00", REMOVES, False),  # two times
        # a known limit: one clock, so the first clip alone (less than asked)
        ("delete the clip at 1:30 and the one after it", REMOVES, True),
        (  # a range read: no clip named by its time
            "delete everything after 1:30",
            replace(REMOVES, cut_range=(90.0, 600.0)),
            False,
        ),
        *((text, reading, False) for text, reading in NOT_A_CLIP),
    ],
)
def test_a_turn_without_a_proposal_gets_code_s_remove_only_where_the_regexes_read_it(
    monkeypatch: pytest.MonkeyPatch, text: str, reading: intent.Intent | str, offered: bool
) -> None:
    """Code fills in a removal the model did not propose only where its own reading and the
    English regexes both read one: the model's alone may be wrong ("lösche nicht den Clip bei
    1:30"), the regexes' alone may be of something else ("remove the pauses at 1:30", #1462)."""
    reply_ = Reply("Which clip do you mean?", [], {"role": "assistant"})
    _fake, turn = _remove_turn(monkeypatch, text, reading, reply_, reply_)
    assert turn.status == "done", turn.error
    proposals = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    built = [p for p in proposals if p["summary"].startswith(offers.REMOVED_AT_LINE[:-1])]
    assert [p["ops"] for p in built] == ([REMOVE_K2] if offered else [])
    if offered:
        # ... with the eval's switch off, nothing
        monkeypatch.setattr(proposing, "SEND_BACK_OFF", frozenset({"built_remove_at"}))
        _fake, turn = _remove_turn(monkeypatch, text, reading, reply_, reply_)
        assert not [e for e in turn.view()["events"] if e["kind"] == "proposal"]


# "keep only X to Y": a proposal that misses the range gets the keep_range code builds first, the
# model's its second choice (#1788; a local model answers with a cut_range of the part kept)
KEEP_30_60 = {"op": "keep_range", "edit_from": 30.0, "edit_to": 60.0}
OUT_V = {"op": "set_output", "vertical": True}


def _keep_world() -> Any:
    rows, cands = world()  # five 20 s clips, 100 s
    return session.Project(cands, rows, durations(), "", "key0")


def _kept_turn(text: str, *ops_: dict[str, Any]) -> tuple[FakeProvider, Any]:
    fake = FakeProvider([call("propose_edit", summary="Done", ops=list(ops_))] * 2)
    return fake, run(fake, text, proj=_keep_world())


@pytest.mark.parametrize(
    "miss",
    [
        [{"op": "cut_range", "edit_from": 30, "edit_to": 60}],  # cuts the part kept
        [{"op": "trim", "id": "m4", "end": 140.0}],
        [{"op": "remove", "id": "m4"}, {"op": "remove", "id": "m5"}],
        [FIT_300],
        [{"op": "keep_range", "edit_from": 20, "edit_to": 60}],  # other times
    ],
)
def test_a_proposal_that_misses_the_range_kept_is_replaced_by_code_s_keep_range(miss) -> None:
    fake, turn = _kept_turn("keep only 0:30 to 1:00", *miss)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1  # nothing sent back: code proposes
    [proposal] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert proposal["ops"] == [KEEP_30_60]
    assert proposal["length"] == pytest.approx(30.0, abs=0.1)
    assert proposal["summary"].startswith(
        "Kept only the part you named. Kept 0:30\u20131:00 of the edit: "
    ), proposal["summary"]
    [second] = proposal["suggestions"]  # the model's, as it proposed it (D4)
    assert second["summary"] == proposing.AS_PROPOSED and second["ops"] == _real(miss)


def test_a_keep_range_at_the_times_read_goes_through_as_the_model_gave_it() -> None:
    keep = {"op": "keep_range", "edit_from": 30, "edit_to": 60}
    _fake, turn = _kept_turn("keep only 0:30 to 1:00 and make it vertical", keep, OUT_V)
    [proposal] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert proposal["ops"] == [keep, OUT_V] and proposal["summary"].startswith("Done")


def test_code_s_keep_range_keeps_the_renames_and_set_output() -> None:
    name = {"op": "rename", "id": "m4", "label": "the jump"}  # the id the model sees
    cut = {"op": "cut_range", "edit_from": 30, "edit_to": 60}
    _fake, turn = _kept_turn("keep only 0:30 to 1:00 and make it vertical", name, cut, OUT_V)
    [proposal] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert [op["op"] for op in proposal["ops"]] == ["rename", "keep_range", "set_output"]
    assert proposal["ops"][0]["label"] == "the jump" and proposal["ops"][1] == KEEP_30_60
    assert proposal["ops"][2] == OUT_V and proposal["output"] == {"vertical": True}


def test_code_s_keep_range_says_which_set_output_fields_it_left_out() -> None:
    cut = {"op": "cut_range", "edit_from": 30, "edit_to": 60}
    loud = {**OUT_V, "loudnorm": True}
    _fake, turn = _kept_turn("keep only 0:30 to 1:00 and make it vertical", cut, loud)
    [proposal] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert proposal["ops"] == [KEEP_30_60, OUT_V]  # #1821
    assert proposal["summary"].startswith(
        "Kept only the part you named. Left out loudness normalization: you didn't ask to change "
        "it."
    )


def test_a_keep_range_given_with_aliases_goes_through() -> None:
    keep = {"op": "keep_range", "from": 30, "to": 60}
    _fake, turn = _kept_turn("keep only 0:30 to 1:00", keep)
    [proposal] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert proposal["ops"] == [keep]


def test_a_keep_range_with_a_remove_asked_goes_through() -> None:
    ops_ = [{"op": "keep_range", "edit_from": 30, "edit_to": 60}, {"op": "remove", "id": "m3"}]
    _fake, turn = _kept_turn("keep only 0:30 to 1:00 and remove m3", *ops_)
    [proposal] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert proposal["ops"] == [ops_[0], {"op": "remove", "id": "k3"}]
    assert proposal["length"] == pytest.approx(10.0, abs=0.1)


def test_code_s_keep_range_carries_the_removes_of_clips_it_keeps_and_the_color() -> None:
    trim = {"op": "trim", "id": "m4", "end": 140.0}
    remove = {"op": "remove", "id": "m3"}
    _fake, turn = _kept_turn("keep only 0:30 to 1:00 and remove m3", trim, remove)
    [proposal] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert proposal["ops"] == [KEEP_30_60, {"op": "remove", "id": "k3"}]
    assert proposal["length"] == pytest.approx(10.0, abs=0.1)
    color = {"op": "color", "mode": "auto"}
    cut = {"op": "cut_range", "edit_from": 30, "edit_to": 60}
    _fake, turn = _kept_turn("keep only 0:30 to 1:00 and fix the colors", cut, color)
    [proposal] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert proposal["ops"] == [KEEP_30_60, color] and proposal["color"]["mode"] == "auto"


# #1842: "keep only 0:30 to 1:00" read as the range kept and also as a length of its own numbers
# (60 s, or 30 to 60 s): the range wins, so a keep_range of it is not sent back for the length
KEEP_READ = intent.Intent(keep_range=(30.0, 60.0), names_part=True, edit=True)


@pytest.mark.parametrize(
    "length",
    [
        {"target_seconds": 60.0},
        {"target_seconds": 30.0},
        {"target_seconds": 30.0, "max_seconds": 60.0, "length_bound": intent.BETWEEN},
    ],
)
def test_a_range_kept_wins_over_a_length_of_the_same_numbers(length: dict[str, Any]) -> None:
    fake = FakeProvider([call("propose_edit", summary="Done", ops=[KEEP_30_60])] * 2)
    reading = replace(KEEP_READ, **length)
    turn = session.Turn(fake, _keep_world(), "keep only 0:30 to 1:00", reader=_Reads(reading))
    turn.start()
    assert turn.done.wait(10)
    assert turn.status == "done", turn.error
    assert len(fake.requests) == 1, fake.requests[-1]["messages"][-1]["content"]
    assert _kinds(turn) == ["proposal"]
    assert turn.view()["events"][0]["ops"] == [KEEP_30_60]
    assert turn.intent.target_seconds is None and turn.intent.keep_range == (30.0, 60.0)


def test_a_length_not_of_the_range_kept_stays() -> None:
    reading = replace(KEEP_READ, target_seconds=20.0)
    fake = FakeProvider([call("propose_edit", summary="Done", ops=[KEEP_30_60])] * 3)
    turn = session.Turn(fake, _keep_world(), "keep only 0:30 to 1:00", reader=_Reads(reading))
    turn.start()
    assert turn.done.wait(10)
    assert turn.intent.target_seconds == 20.0
    assert _kinds(turn)[0] == "rejected"  # the length asked is the model's to fit: sent back


def _first_prompt(text: str, reading: intent.Intent) -> tuple[str, str, Any]:
    """The rules and the context of a turn's first request, and the turn."""
    reply = Reply("That part has the jump.", [], {"role": "assistant"})
    fake = FakeProvider([reply] * 3)
    turn = session.Turn(fake, _keep_world(), text, reader=_Reads(reading))
    turn.start()
    assert turn.done.wait(10)
    messages = fake.requests[0]["messages"]
    return messages[0]["content"], messages[1]["content"], turn


# the prompt side of #1842: the length the range wins over is not in the prompt either; the
# "keep only 2 to 3 minutes" case is from contributor PR #1845 by jay23606
@pytest.mark.parametrize(
    ("message", "reading"),
    [
        (
            "keep only 2 to 3 minutes",
            replace(
                KEEP_READ,
                keep_range=(120.0, 180.0),
                target_seconds=120.0,
                max_seconds=180.0,
                length_bound=intent.BETWEEN,
            ),
        ),
        ("keep only 0:30 to 1:00", replace(KEEP_READ, target_seconds=60.0)),
        (
            "keep only 0:30 to 1:00",
            replace(KEEP_READ, target_seconds=30.0, max_seconds=60.0, length_bound=intent.BETWEEN),
        ),
    ],
)
def test_a_keep_range_turn_s_prompt_has_no_length_of_the_range_s_own_numbers(
    message: str, reading: intent.Intent
) -> None:
    rules, context_message, turn = _first_prompt(message, reading)
    assert "The user asks for" not in rules  # no fit rule
    assert "The user asked for" not in context_message  # no length goal
    assert turn.intent.target_seconds is None and turn.intent.keep_range == reading.keep_range


def test_a_length_turn_s_prompt_still_has_the_length() -> None:
    reading = intent.Intent(target_seconds=60.0, edit=True)
    rules, context_message, _turn = _first_prompt("make it 1 minute", reading)
    assert '\nThe user asks for about 60 s: use {"op": "fit_to", "seconds": 60}' in rules
    assert "The user asked for about 60 s." in context_message


def test_a_keep_range_turn_s_prompt_keeps_a_length_not_of_the_range() -> None:
    reading = replace(KEEP_READ, target_seconds=20.0)
    rules, context_message, turn = _first_prompt("keep only 0:30 to 1:00, 20 s long", reading)
    assert '\nThe user asks for about 20 s: use {"op": "fit_to", "seconds": 20}' in rules
    assert "The user asked for about 20 s." in context_message
    assert turn.intent.keep_range == (30.0, 60.0)


def test_code_s_keep_range_drops_a_set_output_the_message_did_not_ask_for() -> None:
    cut = {"op": "cut_range", "edit_from": 30, "edit_to": 60}
    _fake, turn = _kept_turn("keep only 0:30 to 1:00", cut, OUT_V)
    [proposal] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert proposal["ops"] == [KEEP_30_60] and "output" not in proposal


def test_code_s_keep_range_shows_the_answer_to_a_question_first() -> None:
    cut = {"op": "cut_range", "edit_from": 30, "edit_to": 60}
    reply = call("propose_edit", summary="Cut", ops=[cut], answer="It has the jump.")
    turn = run(FakeProvider([reply]), "keep only 0:30 to 1:00? what is in it", proj=_keep_world())
    events = [e for e in turn.view()["events"] if e["kind"] in ("reply", "proposal")]
    assert [e["kind"] for e in events] == ["reply", "proposal"]
    assert events[0]["text"] == "It has the jump." and events[1]["ops"] == [KEEP_30_60]


@pytest.mark.parametrize(
    "message", ["keep only 0:30 to 1:00 and make it vertical", "can you keep only 0:30 to 1:00?"]
)
def test_a_turn_without_a_proposal_ends_with_code_s_keep_range_and_not_the_model_s_text(
    message: str,
) -> None:
    text = Reply("That part has the jump.", [], {"role": "assistant"})
    fake = FakeProvider([text, text])  # nudged once to propose, then the same answer
    turn = run(fake, message, proj=_keep_world())
    assert turn.status == "done", turn.error
    events = [e for e in turn.view()["events"] if e["kind"] in ("reply", "proposal")]
    assert [e["kind"] for e in events] == ["proposal"]  # as the clear and the fill (#1713)
    assert events[0]["ops"] == [KEEP_30_60]
    assert events[0]["summary"].startswith(
        "Kept only the part you named (the assistant didn't propose an edit). Kept 0:30"
    ), events[0]["summary"]


@pytest.mark.parametrize(
    "message",
    [
        "should I keep only 0:30 to 1:00?",  # advice: no offer
        "keep only 2:00 to 3:00",  # past the end of the 100 s edit: code's keep does not apply
    ],
)
def test_a_text_turn_gets_no_keep_offer_for_advice_or_a_range_that_does_not_apply(
    message: str,
) -> None:
    text = Reply("That part has the jump.", [], {"role": "assistant"})
    turn = run(FakeProvider([text, text]), message, proj=_keep_world())
    assert turn.status == "done", turn.error
    events = [e for e in turn.view()["events"] if e["kind"] in ("reply", "proposal")]
    assert [e["kind"] for e in events] == ["reply"]
    assert events[0]["text"] == "That part has the jump."


@pytest.mark.parametrize(
    ("text", "ops_"),
    [
        # a cut wording reads no range kept
        ("cut 0:30 to 1:00", [{"op": "cut_range", "edit_from": 30, "edit_to": 60}]),
        # a range past the edit's end: code's keep_range does not apply
        ("keep only 2:00 to 3:00", [{"op": "cut_range", "edit_from": 30, "edit_to": 60}]),
    ],
)
def test_no_range_kept_or_one_that_does_not_apply_leaves_the_proposal(text: str, ops_) -> None:
    _fake, turn = _kept_turn(text, *ops_)
    [proposal] = [e for e in turn.view()["events"] if e["kind"] == "proposal"]
    assert proposal["ops"] == ops_


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("keep only 2:00 to 3:00", (120.0, 180.0)),
        ("only keep 1:00-1:30", (60.0, 90.0)),
        ("keep from 2 to 3 minutes", (120.0, 180.0)),
        ("keep only 2:00 to 3:00, make it 50-60 seconds", (120.0, 180.0)),
        ("keep only 2:00 to 3:00 with 1 to 2 s fades", (120.0, 180.0)),
        ("Keep only from 1:00 \u2013 1:30", (60.0, 90.0)),
        ("remove the intro and keep only 0:30 to 1:00", (30.0, 60.0)),
    ],
)
def test_keep_wording_reads_the_range_kept(text: str, kept: tuple[float, float]) -> None:
    assert intent.kept_range(text) == kept
    regex = intent.Intent.from_regex(text)
    assert regex.keep_range == kept
    # the fallback's range; with a reading the model's (#1787), the regexes' where it left
    # the range out
    assert intent.merge(regex, None).keep_range == kept
    unread = ("range_action", "range_from", "range_to")
    assert intent.merge(regex, intent.Intent(edit=True, unread=unread)).keep_range == kept


@pytest.mark.parametrize(
    "text",
    [
        "cut 1:00-1:30",
        "cut out 1:00 to 1:30",
        "cut only 1:00 to 2:00",
        "remove 2 to 3 minutes",
        "keep it 2-3 minutes long",
        "make it 2 to 3 minutes",
        "keep only 3:00 to 2:00",
        "keep only 1 to 2:00",
        "keep only the first 5 minutes",
        "behalte nur 2:00 bis 3:00",
        # a range in units without "from" may be a length (owner decision on #1788)
        "keep just 2 to 3 minutes",
        "keep 90 s to 2 minutes",
        "keep only 30 to 60 seconds of the best stuff",
        # "only" without "keep" starts a length or a cut
        "make it only 2 to 3 minutes",
        "keep it only 2-3 minutes",
        "cut out only 1:00 to 2:00",
        "only 1:00 to 2:00 is boring, cut it",
        "keep the best clips and only 1:00 to 2:00",
        # a range of one clip, and two ranges one keep_range can't keep
        "in m3 keep only 0:10 to 0:20",
        "keep only 1:00 to 2:00 and 3:00 to 4:00",
        "keep only 1:00 to 2:00, cut 3:00 to 4:00",
        "keep only 0:30 to 1:00 of m3",
        # a negated keep
        "don't keep 0:30 to 1:00, cut it",
        "do not keep 0:30 to 1:00",
        "no need to keep 0:30 to 1:00",
        "I don't want to keep 0:30 to 1:00",
        "keep 2:00 to 3:00 out",
    ],
)
def test_other_wording_reads_no_range_kept(text: str) -> None:
    assert intent.kept_range(text) is None
    assert intent.Intent.from_regex(text).keep_range is None


def test_a_fit_to_for_a_length_or_a_cut_range_for_an_edge_trim_is_not_sent_back() -> None:
    fake = FakeProvider([call("propose_edit", summary="Fit", ops=[FIT_300])])
    turn = run(fake, "make it 5 minutes")
    assert len(fake.requests) == 1 and "rejected" not in _kinds(turn)
    fake = FakeProvider([call("propose_edit", summary="Cut the start", ops=[CUT_5])])
    turn = run(fake, "trim the first 5 min")
    assert len(fake.requests) == 1 and _kinds(turn) == ["proposal"]


NOT_A_PART = [
    "make it 30 seconds longer",
    "lengthen it by 20 s",
    "make it 10 seconds shorter",
    "make each clip 5 s",
    "make every clip 8 seconds",
    "cut 2 minutes from the intro",
]


@pytest.mark.parametrize("text", NOT_A_PART)
def test_change_and_per_clip_wording_names_no_part_so_a_fit_to_is_not_sent_back(text: str) -> None:
    assert not intent.Intent.from_regex(text).names_part
    fake = FakeProvider(
        [call("propose_edit", summary="Fit", ops=[{"op": "fit_to", "seconds": 40}])]
    )
    turn = run(fake, text)
    assert turn.status == "done", turn.error
    assert not any(
        "fit_to sets the length of the whole edit" in str(r["messages"]) for r in fake.requests
    )


@pytest.mark.parametrize(
    "text",
    [
        "trim the first 5 min",
        "cut the last minute",
        "keep only 2:00 to 3:00",
        "keep only 2 to 3 minutes",
    ],
)
def test_edge_and_range_wording_names_a_part(text: str) -> None:
    regex = intent.Intent.from_regex(text)
    assert regex.names_part
    assert intent.merge(regex, None).names_part
    # with a reading the model's (#1787): a range or a cut at an end it read
    part = intent.Intent(keep_range=(120.0, 180.0), names_part=True)
    assert intent.merge(regex, part).names_part


def test_a_fit_that_only_removed_clips_names_exact_clips_as_what_blocked_it() -> None:
    """#1768: the plain 3 s clip goes, no shorten runs, and the exact 35 s one stays: the line
    says exact clips, not speech."""
    rows = [
        {"id": "ex", "source": A, "start": 10.0, "end": 45.0, "label": "ex", "exact": True},
        {"id": "pl", "source": A, "start": 100.0, "end": 103.0, "label": "pl"},
    ]
    cands = [{**r, "score": s} for r, s in zip(rows, (50.0, 5.0), strict=True)]
    out = fit(rows, 20.0, cands)
    assert out.error is None, out.error
    assert out.range_removed == ["pl"]
    line = out.adjustments[0]
    assert "(the rest would cut into exact clips)" in line, line
    assert "speech" not in line


def test_a_fit_after_a_tighten_of_exact_pieces_names_exact_clips() -> None:
    """#1768, #1780: a tighten makes every piece exact; fit_to 60 over them can only remove
    the one plain clip, and says what stopped it."""
    rows = [
        {"id": f"p{n}", "source": A, "start": 10.0 * n, "end": 10.0 * n + 8.0, "label": "p",
         "exact": True}
        for n in range(1, 11)
    ]  # fmt: skip
    rows.append({"id": "pl", "source": A, "start": 200.0, "end": 205.0, "label": "pl"})
    cands = [{**r, "score": 5.0 if r["id"] == "pl" else 50.0} for r in rows]
    out = fit(rows, 60.0, cands)
    assert out.error is None, out.error
    line = out.adjustments[0]
    assert "(the rest would cut into exact clips)" in line, line


def test_a_fit_names_speech_besides_exact_clips_when_a_plain_clip_kept_its_seconds_for_it() -> None:
    """#1805: an exact 35 s clip, a plain 3 s clip inside one long word (no pause to cut at) and
    a plain 10 s clip: the line names speech as well as exact clips, not exact clips alone."""
    rows = [
        {"id": "ex", "source": A, "start": 10.0, "end": 45.0, "label": "ex", "exact": True},
        {"id": "p3", "source": A, "start": 100.0, "end": 103.0, "label": "p3"},
        {"id": "p10", "source": A, "start": 200.0, "end": 210.0, "label": "p10"},
    ]
    talk = [word(10.0, 45.0), word(95.0, 108.0)]
    talk += [word(195.0 + 2 * k, 196.5 + 2 * k) for k in range(10)]
    cands = [{**rows[0], "score": 50.0}]  # the plain clips have no score: none is removed
    out = fit(rows, 20.0, cands, Planner({A: talk}))
    assert out.error is None, out.error
    assert next(r for r in out.after if r["id"] == "p3") == rows[1]  # left uncut
    line = out.adjustments[0]
    assert "exact clips" in line and " or speech)" in line, line


def _running(start: float, end: float) -> list[dict[str, Any]]:
    """Invented running speech from ``start`` to ``end``: 0.4 s words, 0.05 s apart."""
    return [word(round(start + 0.45 * k, 2), round(start + 0.45 * k + 0.4, 2)) for k in range(
        int((end - start) / 0.45)
    )]  # fmt: skip


def _speech_world(kind: str) -> tuple[list[dict], Planner]:
    """An exact 35 s clip and plain clips p3 (3 s) and p10 (10 s); ``kind`` sets what is around
    them: ``running`` speech over both, ``long`` words over both, ``half`` two long words over
    p10 with one pause between them (p10 gives up part of its seconds), ``event`` no words and a
    cheering event in p3."""
    rows = [
        {"id": "ex", "source": A, "start": 10.0, "end": 45.0, "label": "ex", "exact": True},
        {"id": "p3", "source": A, "start": 100.0, "end": 103.0, "label": "p3"},
        {"id": "p10", "source": A, "start": 200.0, "end": 210.0, "label": "p10"},
    ]
    if kind == "half":
        return [rows[0], rows[2]], Planner({A: [word(195.0, 203.0), word(203.1, 230.0)]})
    if kind == "event":
        return rows, Planner({A: []}, {A: [(100.5, 102.0, "event")]})
    if kind == "long":
        return rows, Planner({A: [word(95.0, 108.0), word(195.0, 215.0)]})
    return rows, Planner({A: _running(95.0, 108.0) + _running(195.0, 215.0)})


@pytest.mark.parametrize(
    ("kind", "scored", "seconds", "speech"),
    [
        # the pauses of running speech let both clips be cut to their last word (#1887): only
        # the exact clip is left in the way
        ("running", (), 20.0, False),
        ("half", (), 37.0, True),  # p10 gives up only part of its seconds
        ("long", ("p10",), 20.0, True),  # p10 removed, p3 left whole: no shorten is possible
        ("event", (), 20.0, False),  # an event kept p3, not speech
    ],
)
def test_a_fit_names_speech_where_it_kept_a_plain_clip_and_not_where_an_event_did(
    kind: str, scored: tuple[str, ...], seconds: float, speech: bool
) -> None:
    """#1805: speech joins exact clips in the line when a plain clip came short of its seconds
    for it (a clip cut only in part, clips removed with no shorten left included), and is not
    named when no word is there to blame."""
    rows, planner = _speech_world(kind)
    cands = [
        {**r, "score": 50.0 if r.get("exact") else 5.0} for r in rows if r["id"] in ("ex", *scored)
    ]
    out = fit(rows, seconds, cands, planner)
    assert out.error is None, out.error
    line = out.adjustments[0]
    assert "exact clips" in line, line
    assert ("speech" in line) is speech, line


def test_a_fit_that_cuts_nothing_names_speech_besides_exact_clips() -> None:
    """#1805: both plain clips lie in one long word and have no score: the error names speech."""
    rows, planner = _speech_world("long")
    out = fit(rows, 20.0, [{**rows[0], "score": 50.0}], planner)
    assert out.error is not None
    assert "exact clips or speech)" in out.error, out.error


@pytest.mark.parametrize(
    ("clips", "talk", "events", "seconds", "speech"),
    [
        # the clip is cut into its silent head down to a stub (#1887): no word holds it, only the
        # exact clip is in the way
        (((100.0, 115.0),), [(108.0, 117.0)], [], 25.0, False),
        (((100.0, 115.0),), "running", [], 27.6, False),
        # the halved try that cuts nothing is no reason: the event kept the clip
        (((100.0, 103.0),), [(102.8, 103.2)], [(99.0, 102.5, "event")], 36.0, False),
        # the clip's only word lies in an event that holds the clip: the event alone holds it
        # (an event the clip plays whole may now be cut out, so this one starts before it)
        (
            ((100.0, 110.0), (150.0, 153.0)),
            [(100.56, 104.73)],
            [(99.0, 110.58, "event")],
            37.5,
            False,
        ),
    ],
    ids=["silent-head", "running-words", "halved-try-event", "word-in-an-event"],
)
def test_a_fit_names_speech_by_what_stops_the_clips_as_the_fit_leaves_them(
    clips: tuple[tuple[float, float], ...],
    talk: Any,
    events: list[tuple[float, float, str]],
    seconds: float,
    speech: bool,
) -> None:
    """#1805: an exact 35 s clip and plain clips; speech is named when it keeps a plain clip
    from giving more as the fit leaves it, not for a try that failed on the way, nor when only
    an event holds the clip."""
    rows = [{"id": "ex", "source": A, "start": 10.0, "end": 45.0, "label": "ex", "exact": True}]
    rows += [
        {"id": f"p{k}", "source": A, "start": a, "end": b, "label": f"p{k}"}
        for k, (a, b) in enumerate(clips)
    ]
    words = _running(104.34, 125.0) if talk == "running" else [word(a, b) for a, b in talk]
    out = fit(rows, seconds, [{**rows[0], "score": 50.0}], Planner({A: words}, {A: events}))
    line = out.error or out.adjustments[0]
    assert "exact clips" in line, line
    assert ("speech" in line) is speech, line


# -- the bound of the length, the removal order and tightened clips (#1781, #1780, #1804) --------


def bounded(rows: list[dict], seconds: float, cands: list[dict], bound: str, planner: Any = None):
    op = {"op": "fit_to", "seconds": seconds, "bound": bound}
    far = ops.Durations({A: 2000.0, B: 30.0}, lambda _p: None)
    return ops.apply_ops(rows, [op], cands, far, planner=planner)


def test_an_unknown_bound_is_an_error() -> None:
    rows, cands = world()
    assert bounded(rows, 50.0, cands, "sideways").error == (
        "op 1 (fit_to): bound must be one of exact, about, at_most, at_least"
    )


@pytest.mark.parametrize("seconds", [50.0, 75.0, 90.0, 130.0])
def test_at_least_lands_at_or_just_over_the_length_never_under(seconds: float) -> None:
    """#1782: at least a length aims over it, shortening or lengthening, and never lands under
    it; the prototype landed 0.06-0.08 s under (its low edge took 0.05 s off twice)."""
    rows, cands = world()
    out = bounded(rows, seconds, cands, "at_least")
    assert out.error is None, out.error
    got = length(out.after)
    assert seconds <= got <= seconds + amounts.tolerance(seconds) + 0.05, (got, out.adjustments)
    assert out.adjustments[0].startswith(f"Fit the edit to {seconds:g} s: "), out.adjustments


@pytest.mark.parametrize("seconds", [50.0, 75.0, 90.0])
def test_at_most_lands_at_or_just_under_the_length_never_over(seconds: float) -> None:
    rows, cands = world()
    out = bounded(rows, seconds, cands, "at_most")
    assert out.error is None, out.error
    got = length(out.after)
    assert seconds - amounts.tolerance(seconds) - 0.05 <= got <= seconds, (got, out.adjustments)


def test_at_most_keeps_a_fit_under_the_length_where_exact_keeps_a_nearer_one_over() -> None:
    """#1781: dialogue stretches fill every clip, nothing lands in the window; exact keeps the
    nearer fit, 67.1 s, over 60 s, and at most keeps the closest at or under it."""
    rows, cands, planner = talk_world((35.0,) * 4, 4, whole=True)
    exact = bounded(rows, 60.0, cands, "exact", planner)
    assert length(exact.after, planner) > 60.0
    out = bounded(rows, 60.0, cands, "at_most", planner)
    assert out.error is None, out.error
    got = length(out.after, planner)
    assert got <= 60.0, (got, out.adjustments)
    assert out.adjustments[0].startswith(f"Fit the edit to {got:.1f} s, of the 60 s asked ("), (
        out.adjustments
    )


@pytest.mark.parametrize(
    ("lens", "every", "dialogue", "seconds"),
    [
        ((15.0,) * 6, 4, False, 60.0),
        ((30.0, 30.0, 30.0), 8, False, 45.0),
        ((30.0, 30.0, 30.0), 4, True, 45.0),
        ((12.0, 26.0, 19.0, 23.0), 6, False, 90.0),
        ((40.0, 25.0, 35.0), 4, False, 60.0),
        ((15.0,) * 6, 4, True, 150.0),
    ],
)
@pytest.mark.parametrize("bound", ["at_most", "at_least"])
def test_a_bound_holds_over_talk_worlds(
    lens: tuple[float, ...], every: int, dialogue: bool, seconds: float, bound: str
) -> None:
    """Measured as planned, snaps and all: at most never over the length, at least never under
    it, where plain clips can reach it."""
    rows, cands, planner = talk_world(lens, every, dialogue)
    out = bounded(rows, seconds, cands, bound, planner)
    assert out.error is None, out.error
    got = length(out.after, planner)
    if bound == "at_most":
        assert got <= seconds + 1e-6, (got, out.adjustments)
    else:
        assert got >= seconds - 1e-6, (got, out.adjustments)


def test_a_fit_keeps_the_best_that_fit_where_lowest_first_stops_short() -> None:
    """#1804: lowest first removes the 30 s clip (score 10), then cannot remove the 32 s one
    (score 20: 60 s would be under 45 s) and shortens the long top clip; keeping the best that
    fit keeps the top clip (score 90, 40 s) and the 6 s one (score 30), which land without a
    cut deeper than the share."""
    rows = [
        {"id": "a", "source": A, "start": 10.0, "end": 40.0, "label": "a"},
        {"id": "b", "source": A, "start": 50.0, "end": 82.0, "label": "b"},
        {"id": "top", "source": A, "start": 100.0, "end": 140.0, "label": "top"},
        {"id": "s", "source": A, "start": 150.0, "end": 156.0, "label": "s"},
    ]
    scores = {"a": 10.0, "b": 20.0, "top": 90.0, "s": 30.0}
    cands = [{**r, "score": scores[r["id"]]} for r in rows]
    out = fit(rows, 45.0, cands)
    assert out.error is None, out.error
    assert [r["id"] for r in out.after] == ["top", "s"]
    assert sorted(out.range_removed) == ["a", "b"]
    assert within(length(out.after), 45.0)
    assert out.adjustments[0].startswith(
        "Fit the edit to 45 s: removed 2 clips, keeping the best that fit, shortened 2 by "
    ), out.adjustments


@pytest.mark.parametrize("bound", ["exact", "at_most"])
def test_the_top_clip_is_kept_and_shortened_rather_than_three_low_ones(bound: str) -> None:
    """Review F1: 70 s to 30 s. Keeping a, b and c (10 + 20 + 30) also lands, but the top clip
    alone keeps more score (90): it stays, shortened, and the three go."""
    rows = [
        {"id": "a", "source": A, "start": 10.0, "end": 20.0, "label": "a"},
        {"id": "top", "source": A, "start": 30.0, "end": 70.0, "label": "top"},
        {"id": "b", "source": A, "start": 80.0, "end": 90.0, "label": "b"},
        {"id": "c", "source": A, "start": 100.0, "end": 110.0, "label": "c"},
    ]
    scores = {"a": 10.0, "top": 90.0, "b": 20.0, "c": 30.0}
    cands = [{**r, "score": scores[r["id"]]} for r in rows]
    out = bounded(rows, 30.0, cands, bound)
    assert out.error is None, out.error
    assert [r["id"] for r in out.after] == ["top"]
    assert sorted(out.range_removed) == ["a", "b", "c"]
    assert 30.0 - amounts.tolerance(30.0) - 0.05 <= length(out.after) <= 30.0


def test_when_no_budget_lands_the_lowest_score_goes_before_any_deep_cut() -> None:
    """Seed 2 of the random fits: 97.4 s to 49.9 s over two clips. No keep budget lands (the
    30.2 s clip alone is short and cannot lengthen enough), so the lowest score goes and the
    top clip is shortened; both clips cut by 56 s with nothing removed (the fallback order of
    the prototype) is never tried."""
    rows = [
        {"id": "c00", "source": A, "start": 20.0, "end": 50.22, "label": "c00"},
        {"id": "c01", "source": A, "start": 70.95, "end": 138.32, "label": "c01"},
    ]
    cands = [{**r, "score": s} for r, s in zip(rows, (63.6, 85.1), strict=True)]
    out = fit(rows, 49.9, cands)
    assert out.error is None, out.error
    assert [r["id"] for r in out.after] == ["c01"] and out.range_removed == ["c00"]
    assert within(length(out.after), 49.9)


# a tightened clip is removed whole, by its clip's score, never cut (#1780)
TIGHT = (10.0, 40.0, 70.0, 100.0)  # four 20 s clips of A, each with two 3 s pauses


def tight_world(pause: bool = False, later: bool = False):
    """Four 20 s talk clips; with ``pause``, t3's first piece keeps a 1.5 s pause inside it,
    with ``later`` its second piece."""
    said, rows = [], []
    for n, s in enumerate(TIGHT, 1):
        runs = ((0.5, 5.0), (8.0, 12.0), (15.0, 19.5))
        if pause and n == 3:
            runs = ((0.5, 5.0), (6.5, 12.0), (15.0, 19.5))
        if later and n == 3:
            runs = ((0.5, 5.0), (8.0, 10.0), (11.5, 13.0), (16.0, 19.5))
        for a, b in runs:
            said += [
                word(s + a + k * 0.5, s + a + k * 0.5 + 0.4) for k in range(int((b - a) / 0.5))
            ]
        rows.append({"id": f"t{n}", "source": A, "start": s, "end": s + 20.0, "label": f"t{n}"})
    scores = {"t1": 40.0, "t2": 90.0, "t3": 10.0, "t4": 70.0}
    cands = [{**r, "score": scores[r["id"]]} for r in rows]
    return rows, cands, Planner({A: said})


def groups(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r.get("piece_of", r["id"]), []).append(r)
    return out


def test_a_tighten_names_the_clip_each_piece_was_cut_from() -> None:
    rows, cands, planner = tight_world()
    out = ops.apply_ops(rows, [{"op": "tighten"}], cands, durations(), planner=planner)
    assert out.error is None, out.error
    assert len(out.after) > len(rows)
    by = groups(out.after)
    assert sorted(by) == ["t1", "t2", "t3", "t4"]
    for parent, pieces in by.items():
        assert pieces[0]["id"] == parent and len(pieces) > 1
        assert all(p["exact"] and p["piece_of"] == parent for p in pieces)


def test_a_fit_after_a_tighten_removes_whole_tightened_clips_by_score() -> None:
    """#1780(b): tighten then fit_to in one proposal: t3 (10) and t1 (40) go with all their
    pieces, t2 and t4 keep every piece as the tighten cut it, and the edit lands."""
    rows, cands, planner = tight_world()
    alone = ops.apply_ops(rows, [{"op": "tighten"}], cands, durations(), planner=planner)
    by = groups(alone.after)
    keep = sum(p["end"] - p["start"] for k in ("t2", "t4") for p in by[k])
    seconds = round(keep + 0.2, 1)
    out = fit(rows, seconds, cands, planner, {"op": "tighten"})
    assert out.error is None, out.error
    after = groups(out.after)
    assert sorted(after) == ["t2", "t4"]
    for k in ("t2", "t4"):
        assert after[k] == by[k]  # every piece, untouched
    assert sorted(out.range_removed) == sorted(p["id"] for k in ("t1", "t3") for p in by[k])
    assert within(length(out.after), seconds)
    assert out.adjustments[-1].startswith(
        f"Fit the edit to {seconds:g} s: removed 2 clips, keeping the best that fit;"
    ), out.adjustments


def test_a_part_a_range_op_cut_of_a_piece_goes_with_its_clip() -> None:
    """Review F2: a cut_range never cuts into an exact piece, but one no longer exact (a hand
    edit) splits at the pause inside it; the new part keeps piece_of, so a fit_to that removes
    t3 leaves no row of it."""
    rows, cands, planner = tight_world(pause=True)
    tightened = ops.apply_ops(rows, [{"op": "tighten"}], cands, durations(), planner=planner)
    seq = [{k: v for k, v in r.items() if k != "exact" or r["id"] != "t3"} for r in tightened.after]
    s = amounts.edit_map(seq, planner.plan(seq))[[r["id"] for r in seq].index("t3")][0]
    cut = {"op": "cut_range", "edit_from": s + 5.0, "edit_to": s + 6.4, "exact": True}
    split = ops.apply_ops(seq, [cut], cands, durations(), planner=planner)
    assert split.error is None, split.error
    by = groups(split.after)
    assert len(by["t3"]) == len(groups(seq)["t3"]) + 1  # the part is one of t3's pieces
    keep = sum(p["end"] - p["start"] for k in ("t2", "t4") for p in by[k])
    out = ops.apply_ops(
        seq, [cut, {"op": "fit_to", "seconds": round(keep + 0.2, 1)}], cands, durations(),
        planner=planner,
    )  # fmt: skip
    assert out.error is None, out.error
    assert sorted(groups(out.after)) == ["t2", "t4"]


def test_a_piece_no_longer_exact_is_never_removed_without_its_clip() -> None:
    """Review F6: t3's first piece lost ``exact``; t3 has the lowest score, so a fit that
    removes it removes every piece of it, never that piece alone."""
    rows, cands, planner = tight_world()
    tightened = ops.apply_ops(rows, [{"op": "tighten"}], cands, durations(), planner=planner)
    seq = [{k: v for k, v in r.items() if k != "exact" or r["id"] != "t3"} for r in tightened.after]
    assert ops._removable(seq, planner, {c["id"]: c for c in cands}) == []
    total = amounts.edit_map(seq, planner.plan(seq))[-1][1]
    out = ops.apply_ops(
        seq, [{"op": "fit_to", "seconds": round(total - 14.0, 1)}], cands, durations(),
        planner=planner,
    )  # fmt: skip
    assert out.error is None, out.error
    assert "t3" not in groups(out.after)


def test_a_piece_tightened_again_stays_one_of_its_clips() -> None:
    """Review F6: t3's second piece, no longer exact, keeps a pause; tightened again, its new
    pieces still name t3, not the piece."""
    rows, cands, planner = tight_world(later=True)
    once = ops.apply_ops(rows, [{"op": "tighten"}], cands, durations(), planner=planner).after
    second = groups(once)["t3"][1]["id"]
    seq = [{k: v for k, v in r.items() if k != "exact" or r["id"] != second} for r in once]
    twice = ops.apply_ops(
        seq, [{"op": "tighten", "mode": "every_pause", "ids": [second]}], cands, durations(),
        planner=planner,
    )  # fmt: skip
    assert twice.error is None, twice.error
    assert len(groups(twice.after)["t3"]) > len(groups(once)["t3"])
    assert sorted(groups(twice.after)) == ["t1", "t2", "t3", "t4"]


def test_pieces_without_piece_of_or_with_a_sticky_piece_stay() -> None:
    """Old files have no piece_of: their exact pieces stay, as before. A piece the user set an
    edge on keeps every piece of its clip."""
    rows, cands, planner = tight_world()
    tightened = ops.apply_ops(rows, [{"op": "tighten"}], cands, durations(), planner=planner)
    total = length(tightened.after)
    old = [{k: v for k, v in r.items() if k != "piece_of"} for r in tightened.after]
    out = fit(old, total / 2, cands, planner)
    assert out.error == (
        f"op 1 (fit_to): fitting the edit to {total / 2:.1f} s cuts nothing (every cut would cut "
        "into exact clips); remove clips"
    ).replace(".0 s", " s")
    sticky = [
        {**r, "sticky_end": True} if r.get("piece_of") == "t3" and r["id"] != "t3" else r
        for r in tightened.after
    ]
    out = fit(sticky, total / 2, cands, planner)
    assert out.error is None, out.error
    assert [r for r in out.after if r.get("piece_of") == "t3"] == [
        r for r in sticky if r.get("piece_of") == "t3"
    ]
