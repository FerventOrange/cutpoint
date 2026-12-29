"""The AI Chat's trim of a trimmed moment's clip into the ad cut out of it, and its add_range
inside that ad (#1862): without a time in the user's message the trim's edge is held at the
moment's bound and the range is sent back once, then left out; with a time, or for the CLI's
``sequence apply`` and the workspace's own edges, they are as before.

The moments, sources and ops are invented.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import CANDS, SEQ, FakeProvider, run
from conftest import run_json, write
from cutpoint.ad_mark import TRIMMED
from cutpoint.assistant import edges, proposing, session
from test_assistant_cut_range import PurePlanner
from test_assistant_unseen_ad import _kinds, _planned, _project, _proposal, _propose

A = CANDS[0]["source"]
NO_TIME = "begin it a little earlier so the question gets a lead-in"
CLOCK = "begin it at 0:10 so the question gets a lead-in"
ADD = {"op": "add", "id": "m1"}
# what the model is sent back for a range in m1's cut-out ad, and the page's line on it left out
SENT = "the add_range lies in the ad cut out of m1; choose one outside it"
LEFT = (
    "The assistant added a range inside the ad cut out of m1; Cutpoint left it out. "
    "To add it anyway, name m1 or give a time in your message."
)


def _start_cut(row: dict[str, Any] | None = None) -> session.Project:
    """c1 (m1) trimmed to 12-20 s, its ad at 10-12 s cut out; ``row`` its clip, if any."""
    proj = _project(marks=False, segments=[*SEQ, row] if row else None)
    proj.candidates[0].update(
        start=12.0, ad_status=TRIMMED, min_start=12.0, ad_trimmed_from={"start": 10.0, "end": 20.0}
    )
    return proj


def _end_cut(row: dict[str, Any] | None = None) -> session.Project:
    """c1 (m1) trimmed to 10-18 s, its ad at 18-20 s cut out."""
    proj = _project(marks=False, segments=[*SEQ, row] if row else None)
    proj.candidates[0].update(
        end=18.0, ad_status=TRIMMED, max_end=18.0, ad_trimmed_from={"start": 10.0, "end": 20.0}
    )
    return proj


def _row(start: float = 12.0, end: float = 20.0, **more: Any) -> dict[str, Any]:
    return {"id": "c1", "source": A, "start": start, "end": end, "label": "big laugh", **more}


def _c1(proj: session.Project, text: str, *ops: dict[str, Any]) -> dict[str, Any]:
    """The c1 row of the proposal of a turn on ``proj`` whose model proposes ``ops``."""
    turn = run(FakeProvider([_propose(*ops)]), text, proj=proj)
    assert _kinds(turn) == ["proposal"], turn.view()["events"]
    return next(s for s in _proposal(turn)["after"] if s["id"] == "c1")


@pytest.mark.parametrize(
    "trim",
    [
        {"op": "trim", "id": "m1", "start_delta": -5},
        {"op": "trim", "id": "m1", "start": 10.5},
        {"op": "trim", "id": "m1", "start": 8.0},  # past the whole ad
    ],
)
def test_a_trim_into_the_ad_without_a_time_starts_at_the_bound(trim: dict[str, Any]) -> None:
    """The measured shape: a plain trim's moved edge is sticky, which the export leaves."""
    row = _c1(_start_cut(_row(14.0)), NO_TIME, trim)
    assert row["start"] == 12.0
    planned, codes = _planned(_start_cut(), row)
    assert planned["start"] == 12.0 == planned["min_start"]
    assert codes == []  # the saved row is out of the ad: no ad_cut_in_sequence warning


def test_an_add_then_a_trim_into_the_ad_is_held() -> None:
    row = _c1(_start_cut(), NO_TIME, ADD, {"op": "trim", "id": "m1", "start_delta": -7})
    assert row["start"] == 12.0 and row["end"] == 20.0
    assert _planned(_start_cut(), row)[0]["start"] == 12.0


def test_the_other_edge_of_a_held_trim_moves_as_asked() -> None:
    trim = {"op": "trim", "id": "m1", "start_delta": -5, "end": 18.0}
    row = _c1(_start_cut(_row(14.0)), NO_TIME, trim)
    assert (row["start"], row["end"]) == (12.0, 18.0)


def test_an_end_trim_into_an_ad_past_max_end_is_held() -> None:
    row = _c1(_end_cut(_row(10.0, 16.0)), "end it a little later", {
        "op": "trim", "id": "m1", "end_delta": 3,
    })  # fmt: skip
    assert row["end"] == 18.0
    assert _planned(_end_cut(), row)[0]["end"] == 18.0


@pytest.mark.parametrize(
    ("trim", "start"),
    [
        ({"op": "trim", "id": "m1", "start_delta": 2}, 16.0),  # later
        ({"op": "trim", "id": "m1", "start_delta": -1}, 13.0),  # earlier, short of the ad
    ],
)
def test_a_trim_that_stays_out_of_the_ad_is_as_asked(trim: dict[str, Any], start: float) -> None:
    assert _c1(_start_cut(_row(14.0)), NO_TIME, trim)["start"] == start


@pytest.mark.parametrize(
    "trim",
    [{"op": "trim", "id": "m1", "start_delta": -3.5}, {"op": "trim", "id": "m1", "start": 10.5}],
)
def test_with_a_time_in_the_message_the_trim_goes_where_asked(trim: dict[str, Any]) -> None:
    row = _c1(_start_cut(_row(14.0)), CLOCK, trim)
    assert row["start"] == 10.5 and row["sticky_start"] is True
    assert _planned(_start_cut(), row)[0]["start"] == 10.5


def test_a_trim_held_to_no_change_is_sent_back_as_any_trim_that_changes_nothing() -> None:
    """The clip already starts at the bound: the held trim leaves the sequence as it is, which
    the model is told as for any proposal that changes nothing."""
    trim = {"op": "trim", "id": "m1", "start_delta": -5}
    other = {"op": "trim", "id": "m1", "end_delta": -2}
    fake = FakeProvider([_propose(trim), _propose(other)])
    turn = run(fake, NO_TIME, proj=_start_cut(_row()))
    assert _kinds(turn) == ["rejected", "proposal"]
    assert "these ops leave the sequence as it is" in turn.view()["events"][0]["text"]


def test_a_dragged_start_in_the_ad_is_moved_no_further_but_stays() -> None:
    """The workspace's sticky edge in the ad is the user's: kept, and not moved deeper."""
    proj = _start_cut(_row(10.5, sticky_start=True))
    row = _c1(proj, NO_TIME, {"op": "trim", "id": "m1", "start_delta": -0.3, "end": 19.0})
    assert row["start"] == 10.5 and row["sticky_start"] is True
    assert _c1(_start_cut(_row(10.5, sticky_start=True)), NO_TIME, {
        "op": "trim", "id": "m1", "start_delta": 0.5,
    })["start"] == 11.0  # fmt: skip


def test_the_cli_trim_into_the_ad_stays_sticky_inside_it(
    home: Path, tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``sequence apply`` has no message: its trim is the user's own edge."""
    monkeypatch.setattr(edges, "probe", lambda path: (_ for _ in ()).throw(OSError(path)))
    p = home / "projects" / "p"
    src = str(write(home / "v" / "a.mp4"))
    one = {"id": "h001", "source": src, "start": 12.0, "end": 20.0, "score": 90, "label": "one"}
    one |= {
        "ad_status": TRIMMED,
        "min_start": 12.0,
        "ad_trimmed_from": {"start": 10.0, "end": 20.0},
    }
    hl = {"sources": [{"path": src, "duration": 100.0}], "candidates": [one]}
    write(p / "highlights.json", json.dumps(hl))
    write(p / "ui" / "review.json", json.dumps({"segments": [], "updated": "x"}))
    ops = [{"op": "add", "id": "h001"}, {"op": "trim", "id": "h001", "start": 10.5}]
    path = write(tmp_path / "ops.json", json.dumps(ops))
    code, doc = run_json(capsys, ["sequence", "apply", "p", str(path)])
    assert code == 0, json.dumps(doc)
    saved = json.loads((p / "ui" / "review.json").read_text(encoding="utf-8"))["segments"]
    assert saved[0]["start"] == 10.5 and saved[0]["sticky_start"] is True


# -- review cycle 1 of #2277 ---------------------------------------------------------------------
# m1 ends at 16 s, its ad at 18-20 s: a phrase ends at 17.3 s (16.9 s and the breath), the next
# runs on over 18 s; in ONE_PHRASE one phrase runs from 15 s over 18 s
PHRASES = (("so", 15.0, 16.0), ("funny", 16.5, 16.9), ("again", 17.6, 19.4))
ONE_PHRASE = (("so", 15.0, 16.0), ("funny", 16.2, 19.4))
LATER = "end it a little later"


def _snapping(words: tuple[tuple[str, float, float], ...]) -> session.Project:
    proj = _end_cut(_row(10.0, 16.0))
    proj.edges = PurePlanner({A: [{"word": w, "start": s, "end": e} for w, s, e in words]}, {})
    return proj


@pytest.mark.parametrize("trim", [{"end_delta": 1.9}, {"end": 17.9}, {"end_delta": 3}])
def test_an_end_the_snap_would_carry_into_the_ad_stops_at_the_last_phrase_end(
    trim: dict[str, Any],
) -> None:
    """F1: an end asked short of max_end, F2: one held at it; the snap would end both in the
    ad (19.8 s), sticky, which the export leaves."""
    row = _c1(_snapping(PHRASES), LATER, {"op": "trim", "id": "m1", **trim})
    assert row["end"] == pytest.approx(17.3)
    assert _planned(_end_cut(), row)[0]["end"] == pytest.approx(17.3)


def test_with_no_phrase_end_before_the_ad_the_trim_changes_nothing() -> None:
    """F2: no end after 16 s and at or before 18 s that the snap leaves there."""
    trim = {"op": "trim", "id": "m1", "end_delta": 3}
    other = {"op": "trim", "id": "m1", "start": 11}
    turn = run(FakeProvider([_propose(trim), _propose(other)]), LATER, proj=_snapping(ONE_PHRASE))
    assert _kinds(turn) == ["rejected", "proposal"]
    assert "these ops leave the sequence as it is" in turn.view()["events"][0]["text"]


@pytest.mark.parametrize(
    ("proj", "ops"),
    [
        (lambda: _start_cut(_row(10.0)), [{"op": "trim", "id": "m1", "start_delta": 1}]),
        (_start_cut, [{**ADD, "start": 10.5}, {"op": "trim", "id": "m1", "start_delta": 0.5}]),
    ],
)
def test_a_plain_start_in_the_ad_moved_but_still_in_it_goes_to_the_bound(
    proj: Any, ops: list[dict[str, Any]]
) -> None:
    """F3: only a sticky or exact edge in the ad is the user's; a plain one the export starts
    at the bound would otherwise become sticky inside the ad."""
    row = _c1(proj(), NO_TIME, *ops)
    assert row["start"] == 12.0
    assert _planned(_start_cut(), row)[0]["start"] == 12.0


@pytest.mark.parametrize(
    "before",
    [
        {"op": "shorten", "seconds": 1, "ids": ["m2"]},
        {"op": "fit_to", "seconds": 28},
        {"op": "cut_range", "edit_from": 0, "edit_to": 1},
        {"op": "keep_range", "edit_from": 1, "edit_to": 30},
    ],
)
def test_a_trim_after_another_op_of_the_proposal_is_held(before: dict[str, Any]) -> None:
    trim = {"op": "trim", "id": "m1", "start_delta": -5}
    row = _c1(_start_cut(_row(14.0)), NO_TIME, before, trim)
    assert row["start"] == 12.0


def _both(row: dict[str, Any] | None = None) -> session.Project:
    """c1 (m1) trimmed to 12-18 s, ads at 10-12 s and 18-20 s cut out."""
    proj = _project(marks=False, segments=[*SEQ, row] if row else None)
    proj.candidates[0].update(
        start=12.0, end=18.0, ad_status=TRIMMED, min_start=12.0, max_end=18.0,
        ad_trimmed_from={"start": 10.0, "end": 20.0},
    )  # fmt: skip
    return proj


@pytest.mark.parametrize(
    "trim", [{"start": 10.0, "end": 20.0}, {"start_delta": -5, "end_delta": 5}]
)
def test_a_moment_with_both_bounds_holds_both_edges(trim: dict[str, Any]) -> None:
    row = _c1(_both(_row(13.0, 17.0)), NO_TIME, {"op": "trim", "id": "m1", **trim})
    assert (row["start"], row["end"]) == (12.0, 18.0)
    assert _planned(_both(), row)[1] == []


def test_a_trim_of_a_piece_a_cut_left_of_the_moment_is_held() -> None:
    """A cut_range piece of m1's row has an id of its own (no moment's): matched by its
    source and the moment's current span, as the export matches it (ad_mark._cut_from)."""
    proj = _end_cut(_row(10.0, 12.0))
    proj.segments.append({"id": "p7", "source": A, "start": 13.0, "end": 16.0, "label": "a"})
    trim = {"op": "trim", "id": "m6", "end_delta": 3}  # the chat's short id of p7
    turn = run(FakeProvider([_propose(trim)]), LATER, proj=proj)
    assert _kinds(turn) == ["proposal"], turn.view()["events"]
    assert next(s for s in _proposal(turn)["after"] if s["id"] == "p7")["end"] == 18.0


@pytest.mark.parametrize(
    ("proj", "span", "trim", "want"),
    [
        (_end_cut, (19.0, 24.0), {"end_delta": 1}, (19.0, 25.0)),
        (_end_cut, (18.5, 19.5), {"end_delta": 0.3}, (18.5, 19.8)),
        (_start_cut, (10.5, 11.5), {"start_delta": -0.3}, (10.2, 11.5)),
    ],
)
def test_a_row_only_in_the_cut_out_ad_is_no_piece_and_trims_as_asked(
    proj: Any, span: tuple[float, float], trim: dict[str, Any], want: tuple[float, float]
) -> None:
    """G1: a plain row of no moment's id outside the moment's current span gets no bounds at
    export; the chat does not hold it at one on the wrong side of its other edge."""
    p = proj()
    p.segments.append({"id": "p7", "source": A, "start": span[0], "end": span[1], "label": "a"})
    turn = run(FakeProvider([_propose({"op": "trim", "id": "m6", **trim})]), NO_TIME, proj=p)
    assert _kinds(turn) == ["proposal"], turn.view()["events"]
    row = next(s for s in _proposal(turn)["after"] if s["id"] == "p7")
    assert (row["start"], row["end"]) == pytest.approx(want)


# -- the model bench of #2277 --------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad",
    [
        {"op": "trim", "start_delta": -5},  # no id (B1: KeyError before)
        {"op": "trim", "ids": ["m1"], "start_delta": -5},
        {"op": "trim", "id": "m1", "start": True},  # a bool is no number of seconds
        {"op": "trim", "id": "m1", "start_delta": "-5"},
        {"op": "trim", "id": "m1", "end_delta": False},
        "trim",
        {"op": "add_range", "file": A, "start": True, "end": 11.8},
    ],
)
def test_a_malformed_op_is_left_to_the_ops_check(bad: Any) -> None:
    """B1: the hold leaves an op it cannot read as it is: the turn goes on, and the model hears
    the ops check's own refusal, as on main."""
    good = {"op": "trim", "id": "m1", "end": 19.0}
    fake = FakeProvider([_propose(bad), _propose(good)])
    turn = run(fake, NO_TIME, proj=_start_cut(_row(14.0)))
    assert turn.status == "done", turn.error
    assert _kinds(turn) == ["rejected", "proposal"], turn.view()["events"]


REMOVE = {"op": "remove", "id": "m1"}  # c1 is not in the sequence: code repairs it away


@pytest.mark.parametrize(
    "ops",
    [
        [{**ADD, "at": 3}, {"op": "trim", "id": "m1", "start_delta": -10}],
        [{**ADD, "at": 4}, {"op": "trim", "id": "m1", "start_delta": -10}],
        [REMOVE, {**ADD, "at": 3}, {"op": "trim", "id": "m1", "start_delta": -10}],  # the bench's
        [REMOVE, {**ADD, "at": 4}, {"op": "trim", "id": "m1", "start_delta": -10}],
    ],
)
def test_a_trim_into_the_ad_is_held_after_code_repairs_the_proposal(
    ops: list[dict[str, Any]],
) -> None:
    """B2: the hold read the rows before a repair (an earlier op the ops check refuses): none
    found, the trim went on as asked once the repair let the ops apply."""
    turn = run(FakeProvider([_propose(*ops)]), NO_TIME, proj=_start_cut())
    assert _kinds(turn) == ["proposal"], turn.view()["events"]
    prop = _proposal(turn)
    assert [s["id"] for s in prop["after"]].index("c1") in (2, 3)  # at 3 or 4 of 3 rows
    row = next(s for s in prop["after"] if s["id"] == "c1")
    assert row["start"] == 12.0
    assert _planned(_start_cut(), row)[0]["start"] == 12.0


def _span(start: Any, end: Any, source: str = "v/a.mp4") -> dict[str, Any]:
    return {"id": "x", "source": source, "start": start, "end": end}


@pytest.mark.parametrize(
    ("trimmed", "found"),
    [
        ([_span("bad", 20.0), _span(10.0, 18.0)], 1),  # H1: the bad one is skipped
        ([_span(None, None), _span(10.0, 18.0)], 1),
        ([{**_span(10.0, 18.0), "ad_trimmed_from": {"start": 10.0, "end": None}}], None),
        ([_span(10.0, 18.0, "v/../v/./a.mp4")], 0),  # H2: the same file spelled another way
        ([_span(10.0, 18.0, "w/a.mp4")], None),
    ],
)
def test_a_piece_is_matched_as_the_export_matches_it(trimmed: list[Any], found: Any) -> None:
    got = proposing._piece_of(_span(13.0, 16.0), trimmed)
    assert got is (None if found is None else trimmed[found])


# -- an add_range inside a trimmed moment's cut-out ad -------------------------------------------
IN_CUT = {"op": "add_range", "file": A, "start": 10.2, "end": 11.8, "exact": True}


def test_an_add_range_inside_the_cut_out_ad_is_sent_back_then_left_out() -> None:
    fake = FakeProvider([_propose(IN_CUT), _propose(IN_CUT)])
    turn = run(fake, "add the lead-in before the laugh", proj=_start_cut())
    assert _kinds(turn) == ["rejected", "reply"]
    assert turn.view()["events"][0]["text"] == SENT
    assert turn.view()["events"][-1]["text"] == LEFT
    assert len(fake.requests) == 2


def test_an_add_range_sent_back_then_dropped_keeps_the_rest() -> None:
    move = {"op": "move", "id": "m3", "to": 1}
    fake = FakeProvider([_propose(IN_CUT, move), _propose(IN_CUT, move)])
    turn = run(fake, NO_TIME, proj=_start_cut())
    assert _kinds(turn) == ["rejected", "proposal"]
    assert all(s.get("start") != 10.2 for s in _proposal(turn)["after"])


@pytest.mark.parametrize(
    ("op", "text"),
    [
        (IN_CUT, "open on the big laugh"),  # the moment named
        (IN_CUT, "open from 0:10"),  # a time
        ({**IN_CUT, "start": 11.0, "end": 19.0}, NO_TIME),  # 1 of 8 s in the ad
    ],
)
def test_an_add_range_named_timed_or_mostly_outside_goes_through(
    op: dict[str, Any], text: str
) -> None:
    turn = run(FakeProvider([_propose(op)]), text, proj=_start_cut())
    assert _kinds(turn) == ["proposal"], turn.view()["events"]


def test_a_project_without_ad_marks_reaches_no_new_code(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*_a: Any) -> Any:
        raise AssertionError("new ad code reached")

    monkeypatch.setattr(proposing, "_held_trim", never)
    monkeypatch.setattr(proposing, "_says_time", never)
    ops = [{"op": "trim", "id": "m3", "start_delta": -1}, {**IN_CUT, "exact": True}]
    turn = run(FakeProvider([_propose(*ops)]), NO_TIME, proj=_project(marks=False))
    assert _kinds(turn) == ["proposal"], turn.view()["events"]
