"""``fit_to`` shortens by menus (#1884, #1887): every place each clip edge can be cut is listed
once and the cut is chosen by arithmetic. A clip that stays keeps every dialogue stretch it
plays whole, or is removed whole by its score; an event may be cut out whole; nothing is cut
inside either. The line names what keeps the rest from being cut (#1768). The worlds are
invented: :class:`Planner` (raw ranges as planned) or :class:`PurePlanner` over talk."""

from __future__ import annotations

from typing import Any

import pytest

from assistant_helpers import A
from cutpoint.assistant import amounts, cutmenu, ops
from test_assistant_cut_range import PurePlanner
from test_assistant_fit_to import length, talk_world
from test_assistant_tighten import Planner, word


def fit(rows: list[dict], seconds: float, cands: list[dict], planner: Any) -> ops.Outcome:
    durations = ops.Durations({A: 2000.0}, lambda _p: None)
    return ops.apply_ops(rows, [{"op": "fit_to", "seconds": seconds}], cands, durations,
                         planner=planner)  # fmt: skip


def stretches_kept(before: list[dict], after: list[dict], planner: Any) -> bool:
    """Whether each clip of ``after`` still plays every dialogue stretch it played whole in
    ``before``, as planned."""
    was, now = planner.plan(before), planner.plan(after)
    held = [(s, e) for s, e, kind in planner.protected(A) if kind == "dialogue"]
    for r in after:
        (ps, pe), (ns, ne) = was[r["id"]], now[r["id"]]
        for s, e in held:
            if ps - 1e-3 <= s and e <= pe + 1e-3 and not (ns <= s + 1e-3 and e - 1e-3 <= ne):
                return False
    return True


def test_a_clip_that_stays_keeps_its_whole_dialogue_stretch_or_is_removed() -> None:
    """D2: two clips, each one dialogue stretch, 50 s asked of 91 s. Cutting the lower clip
    down to a 0.5 s stub in front of its stretch would land; the fit removes it whole instead
    (by its score), and the clip left plays its stretch whole."""
    rows, cands, planner = talk_world((45.0, 30.0), 6, whole=True)
    out = fit(rows, 50.0, cands, planner)
    assert out.error is None and out.after is not None, out.error
    assert out.range_removed == ["c0"]
    assert stretches_kept(rows, out.after, planner)
    assert out.adjustments[0].startswith("Fit the edit to 44.2 s, of the 50 s asked ("), out


def test_a_clip_that_cannot_be_removed_keeps_its_dialogue_stretch_and_the_line_says_so() -> None:
    """D2: the same clips without a moment score cannot be removed: each is cut only to its
    stretch, the fit stops over the length, and the line names the dialogue stretch (#1768)."""
    rows, cands, planner = talk_world((45.0, 30.0), 6, whole=True)
    unscored = [{k: v for k, v in c.items() if k != "score"} for c in cands]
    out = fit(rows, 50.0, unscored, planner)
    assert out.error is None and out.after is not None, out.error
    assert [r["id"] for r in out.after] == ["c0", "c1"]
    assert stretches_kept(rows, out.after, planner)
    assert length(out.after, planner) > 50.0
    line = out.adjustments[0]
    assert "(the rest would cut into a dialogue stretch):" in line, line


def test_an_event_may_be_cut_out_whole_but_never_cut_into() -> None:
    """A clip with five kills, 24.5 s, fit to 15 s: it ends before the fourth kill, which goes
    with the fifth; no edge falls inside a kill and its reaction."""
    kills = [(2.0 + 5 * k, 3.0 + 5 * k, "event") for k in range(5)]
    planner = Planner({A: []}, {A: kills})
    rows = [{"id": "kills", "source": A, "start": 0.5, "end": 25.0, "label": "kills"}]
    out = fit(rows, 15.0, [], planner)
    assert out.error is None and out.after is not None, out.error
    (row,) = out.after
    assert 15.0 - amounts.tolerance(15.0) - 0.05 <= row["end"] - row["start"] <= 15.05
    guards = amounts.guards(kills)
    assert amounts.inside(row["start"], guards) is None
    assert amounts.inside(row["end"], guards) is None
    assert sum(row["start"] <= s and e <= row["end"] for s, e, _k in kills) == 3


def test_a_cut_within_the_free_room_takes_none_of_the_speech() -> None:
    """The sharing rule: free room first. 5 s off two 20 s clips, one with 10 s of silence before
    its words: the silence gives all of it, the talk clip is left whole."""
    rows = [
        {"id": "quiet", "source": A, "start": 10.0, "end": 30.0, "label": "quiet"},
        {"id": "talk", "source": A, "start": 100.0, "end": 120.0, "label": "talk"},
    ]
    said = [word(20.0 + 0.5 * k, 20.4 + 0.5 * k) for k in range(20)]
    said += [word(95.0 + 0.5 * k, 95.4 + 0.5 * k) for k in range(60)]
    out = fit(rows, 35.0, [], Planner({A: said}))
    assert out.error is None and out.after is not None, out.error
    quiet, talk = out.after
    assert talk == rows[1]
    assert 15.0 <= quiet["start"] <= 20.0 and quiet["end"] == 30.0


def test_a_clip_that_cannot_give_its_share_passes_it_on() -> None:
    """The sharing rule: 6 s off a clip that is one dialogue stretch and a talk clip. The first
    cannot give its half without cutting into the stretch, so the talk clip gives it all."""
    rows = [
        {"id": "dlg", "source": A, "start": 10.0, "end": 30.0, "label": "dlg"},
        {"id": "talk", "source": A, "start": 100.0, "end": 120.0, "label": "talk"},
    ]
    said = [word(5.0 + 0.5 * k, 5.4 + 0.5 * k) for k in range(60)]
    said += [word(95.0 + 0.5 * k, 95.4 + 0.5 * k) for k in range(60)]
    planner = Planner({A: said}, {A: [(10.2, 29.8, "dialogue")]})
    out = fit(rows, 34.0, [], planner)
    assert out.error is None and out.after is not None, out.error
    assert out.after[0] == rows[0]
    assert 34.0 - amounts.tolerance(34.0) - 0.05 <= length(out.after, planner) <= 34.05


def _blocked_world(kind: str) -> tuple[list[dict], Planner]:
    """An exact 30 s clip and one plain unscored clip of 10 s that ``kind`` keeps from giving
    all it would: ``dialogue``, a stretch over most of it; ``event``, a kill that starts before
    it and ends after it; ``words``, two long words with one pause between them; ``running``, speech with a pause
    after every word; ``sticky``, a start the user set and an end inside one long word."""
    exact = {"id": "ex", "source": A, "start": 200.0, "end": 230.0, "label": "ex", "exact": True}
    plain = {"id": "p", "source": A, "start": 100.0, "end": 110.0, "label": "p"}
    if kind == "dialogue":
        return [exact, plain], Planner({A: []}, {A: [(100.5, 109.5, "dialogue")]})
    if kind == "event":
        return [exact, plain], Planner({A: []}, {A: [(99.0, 111.0, "event")]})
    if kind == "words":
        return [exact, plain], Planner({A: [word(99.0, 104.5), word(104.6, 111.0)]})
    if kind == "running":
        said = [word(95.0 + 0.45 * k, 95.4 + 0.45 * k) for k in range(40)]
        return [exact, plain], Planner({A: said})
    return [exact, {**plain, "sticky_start": True}], Planner({A: [word(99.0, 111.0)]})


@pytest.mark.parametrize(
    ("kind", "seconds", "why"),
    [
        ("dialogue", 33.0, "a dialogue stretch or exact clips"),
        ("event", 33.0, "an event and its reaction or exact clips"),
        ("words", 33.0, "exact clips or speech"),
        # a cut lands at any pause: under 30 s the clip would have to go below its shortest
        ("running", 30.0, "exact clips or clips at their shortest"),
        ("sticky", 33.0, "exact clips or speech or clips with edges you set"),
    ],
)
def test_the_line_names_what_keeps_the_rest_from_being_cut(
    kind: str, seconds: float, why: str
) -> None:
    """#1768: a fit over an exact 30 s clip stops over the length; the line names what keeps the
    plain clip from giving more, and nothing that does not."""
    rows, planner = _blocked_world(kind)
    out = fit(rows, seconds, [], planner)
    line = out.error or out.adjustments[0]
    assert (
        f"(the rest would cut into {why})" in line or f"(every cut would cut into {why})" in line
    ), line


def test_blocked_reads_speech_only_where_a_cut_is_moved_back_by_it() -> None:
    """:func:`cutmenu.blocked` on its own: a clip in one long word is held by speech; a clip in
    silence is held by nothing."""

    def never(_row: Any, _side: str) -> bool:
        return False

    rows = [{"id": "p", "source": A, "start": 100.0, "end": 110.0, "label": "p"}]
    talk: Any = Planner({A: [word(99.0, 111.0)]})
    held = cutmenu.blocked(rows, talk, [], 5.0, never)
    assert held.talk and not held.kinds
    silent: Any = Planner({A: []})
    free = cutmenu.blocked(rows, silent, [], 5.0, never)
    assert not free.talk and not free.kinds


def test_a_fit_cuts_a_clip_at_the_pauses_of_running_speech_1887() -> None:
    """#1887: an exact 20 s clip and two plain 6 s clips, the first in running speech (words of
    0.4 to 0.9 s, pauses of 0.1 to 0.25 s), fit to 20.7 s: one clip goes and the other is cut at
    a pause to land, where both clips were removed and the fit came 0.7 s short."""
    said, t, k = [], 102.33, 0
    while t < 115.71:
        w = (0.4, 0.9, 0.6, 0.75, 0.5)[k % 5]
        said.append({"word": "w", "start": round(t, 3), "end": round(min(t + w, 115.71), 3)})
        t += w + (0.1, 0.25, 0.15, 0.2)[k % 4]
        k += 1
    rows = [
        {"id": "x", "source": A, "start": 10.0, "end": 30.0, "label": "x", "exact": True},
        {"id": "a", "source": A, "start": 100.0, "end": 106.0, "label": "a"},
        {"id": "b", "source": A, "start": 146.0, "end": 152.0, "label": "b"},
    ]
    planner = PurePlanner({A: said}, {A: []}, 4000.0)
    out = fit(rows, 20.7, [{**r, "score": 50.0} for r in rows], planner)
    assert out.error is None and out.after is not None, out.error
    assert len(out.after) == 2
    assert 20.7 - amounts.tolerance(20.7) <= length(out.after, planner) <= 20.7 + ops.LENGTH_EPS
    assert out.adjustments[0].startswith("Fit the edit to 20.7 s: "), out.adjustments


def test_a_fit_over_many_clips_plans_a_few_times_1884(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1884: 25 clips, each one dialogue stretch, fit to 56% of the edit, plan the sequence a
    few dozen times at most (each edge's cuts are listed once and chosen by arithmetic), where
    shortening by tries planned it hundreds of times."""
    rows, cands, planner = talk_world((35.0,) * 25, 4, whole=True)
    planner.length = 8000.0
    target = round(0.56 * length(rows, planner), 1)
    calls = [0]
    real = planner.plan

    def counted(rs: list[dict], **kw: Any) -> Any:
        calls[0] += 1
        return real(rs, **kw)

    monkeypatch.setattr(planner, "plan", counted)
    out = fit(rows, target, cands, planner)
    monkeypatch.undo()
    assert out.error is None and out.after is not None, out.error
    assert target - amounts.tolerance(target) <= length(out.after, planner) <= target + 0.05
    assert stretches_kept(rows, out.after, planner)
    assert calls[0] <= 30, calls


def test_clips_cut_to_their_shortest_are_named_as_what_holds_the_rest() -> None:
    """Ten silent 1 s clips without a score, fit to 0.5 s: each is cut to its shortest and the
    line says so, not speech (review of #1995)."""
    rows = [
        {"id": f"s{k}", "source": A, "start": 10.0 + 5 * k, "end": 11.0 + 5 * k, "label": "s"}
        for k in range(10)
    ]
    out = fit(rows, 0.5, [], Planner({A: []}))
    line = out.error or out.adjustments[0]
    assert "(the rest would cut into clips at their shortest)" in line, line


def test_edges_the_user_set_alone_are_not_named_with_speech() -> None:
    """A silent clip whose two edges the user set, fit to half: nothing but those edges holds
    it, and the line names them alone."""
    rows = [
        {"id": "st", "source": A, "start": 10.0, "end": 20.0, "label": "st",
         "sticky_start": True, "sticky_end": True},
    ]  # fmt: skip
    out = fit(rows, 5.0, [], Planner({A: []}))
    line = out.error or out.adjustments[0]
    assert "would cut into clips with edges you set)" in line, line
    assert "speech" not in line


def test_a_silent_clip_can_be_cut_to_its_shortest() -> None:
    """Five silent 2 s clips, fit to 1 s: the cut points include the far end of each clip's
    free room, so the fit lands (review of #1995)."""
    rows = [
        {"id": f"s{k}", "source": A, "start": 10.0 + 5 * k, "end": 12.0 + 5 * k, "label": "s"}
        for k in range(5)
    ]
    planner = Planner({A: []})
    out = fit(rows, 1.0, [], planner)
    assert out.error is None and out.after is not None, out.error
    assert 1.0 - amounts.tolerance(1.0) - 0.05 <= length(out.after, planner) <= 1.05


def test_one_cut_of_a_clip_lands_where_its_two_cuts_would_cross() -> None:
    """Review of #1995: the running-speech clip of 10 s next to an exact 30 s clip, fit to 30.3 s.
    One start cut near the clip's end lands (30.175 s); an end cut and a start cut that cross are
    never chosen together, as they once were (the fit stopped at 30.4 s)."""
    rows, planner = _blocked_world("running")
    out = fit(rows, 30.3, [], planner)
    assert out.error is None and out.after is not None, out.error
    assert 30.3 - amounts.tolerance(30.3) <= length(out.after, planner) <= 30.3 + ops.LENGTH_EPS
    assert out.adjustments[0].startswith("Fit the edit to 30.3 s: "), out.adjustments


def _touching(
    scores: tuple[float, float, float] | None = None,
) -> tuple[list[dict], list[dict], Planner]:
    """Clips A (20-38 s) and B (38-56 s) that touch, with a dialogue stretch from 36 to 40 s
    across their edge, and a third clip C (100-118 s), in running speech; ``scores`` their moment
    scores (none: no clip may be removed)."""
    rows = [
        {"id": "A", "source": A, "start": 20.0, "end": 38.0, "label": "A"},
        {"id": "B", "source": A, "start": 38.0, "end": 56.0, "label": "B"},
        {"id": "C", "source": A, "start": 100.0, "end": 118.0, "label": "C"},
    ]
    said = [word(15.0 + 0.5 * k, 15.4 + 0.5 * k) for k in range(90)]
    said += [word(95.0 + 0.5 * k, 95.4 + 0.5 * k) for k in range(60)]
    cands = [{**r, "score": x} for r, x in zip(rows, scores, strict=True)] if scores else []
    return rows, cands, Planner({A: said}, {A: [(36.0, 40.0, "dialogue")]})


def test_a_stretch_across_touching_clips_is_never_cut_from_either() -> None:
    """Owner's rule (review of #1995): a dialogue stretch across the edge of two touching clips
    is one piece. Fit to 45 s, A keeps 36-38 s and B keeps 38-40 s; the cut lands elsewhere."""
    rows, cands, planner = _touching()
    out = fit(rows, 45.0, cands, planner)
    assert out.error is None and out.after is not None, out.error
    got = {r["id"]: r for r in out.after}
    assert got["A"]["end"] >= 38.0 - 1e-6 and got["B"]["start"] <= 38.0 + 1e-6
    assert 45.0 - amounts.tolerance(45.0) - 0.05 <= length(out.after, planner) <= 45.05


def test_touching_clips_that_share_a_stretch_go_or_stay_together() -> None:
    """The two touching clips are removed or kept as one, by the better score of them: B is the
    lowest clip, but removing it alone would cut the stretch in two, so A and B stay (and C
    goes) or go together."""
    rows, cands, planner = _touching((60.0, 5.0, 30.0))
    out = fit(rows, 20.0, cands, planner)
    assert out.error is None and out.after is not None, out.error
    ids = {r["id"] for r in out.after}
    assert ("A" in ids) == ("B" in ids), ids
    if "A" in ids:
        got = {r["id"]: r for r in out.after}
        assert got["A"]["end"] >= 38.0 - 1e-6 and got["B"]["start"] <= 38.0 + 1e-6


def test_joined_groups_touching_clips_by_their_shared_stretch() -> None:
    """:func:`cutmenu.joined`: A and B share the stretch; C touches nothing."""
    rows, _cands, planner = _touching()
    any_planner: Any = planner
    assert cutmenu.joined(rows, planner.plan(rows), any_planner) == [("A", "B")]


def _chain(change: str) -> tuple[list[dict], list[dict], Planner]:
    """Clips A (20-38 s), B (38-56 s) and C (56-74 s) in a chain of touching clips, with dialogue
    stretches at 36-40 s and 54-58 s across their edges, and D (100-118 s) far away, in running
    speech; D has the lowest score. ``change``: what one member is (exact, a sticky end, or
    without a score)."""
    rows = [
        {"id": "A", "source": A, "start": 20.0, "end": 38.0, "label": "A"},
        {"id": "B", "source": A, "start": 38.0, "end": 56.0, "label": "B"},
        {"id": "C", "source": A, "start": 56.0, "end": 74.0, "label": "C"},
        {"id": "D", "source": A, "start": 100.0, "end": 118.0, "label": "D"},
    ]
    said = [word(15.0 + 0.5 * k, 15.4 + 0.5 * k) for k in range(130)]
    said += [word(95.0 + 0.5 * k, 95.4 + 0.5 * k) for k in range(60)]
    cands = [{**r, "score": x} for r, x in zip(rows, (60.0, 40.0, 50.0, 5.0), strict=True)]
    if change == "exact":
        rows[1]["exact"] = True
    elif change == "sticky_end":
        rows[2]["sticky_end"] = True
    else:
        cands = [c for c in cands if c["id"] != "B"]
    spans = [(36.0, 40.0, "dialogue"), (54.0, 58.0, "dialogue")]
    return rows, cands, Planner({A: said}, {A: spans})


@pytest.mark.parametrize("change", ["exact", "sticky_end", "unscored"])
def test_a_chain_of_three_touching_clips_goes_or_stays_as_one(change: str) -> None:
    """Carry-over of #1995 (F8): A, B and C share stretches pairwise, so they are one group; a
    fit to 30 s keeps the group (none of it removed, whatever one member is) and removes D."""
    rows, cands, planner = _chain(change)
    any_planner: Any = planner
    assert cutmenu.joined(rows, planner.plan(rows), any_planner) == [("A", "B", "C")]
    out = fit(rows, 30.0, cands, planner)
    assert out.error is None and out.after is not None, out.error
    assert not {"A", "B", "C"} & set(out.range_removed), out.range_removed
    assert {r["id"] for r in out.after} == {"A", "B", "C"}
    got = {r["id"]: r for r in out.after}
    assert got["A"]["end"] >= 38.0 - 1e-6 and got["B"]["start"] <= 38.0 + 1e-6
    assert got["B"]["end"] >= 56.0 - 1e-6 and got["C"]["start"] <= 56.0 + 1e-6
