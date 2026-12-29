"""The AI Chat's add of a moment left out of the model's list as mostly an ad (#1862) by an id
the model was never given: sent back once, then left out; a search, get_moment, or the user's
message naming it lets it in. The CLI's ``sequence apply`` and projects without marks are as
before.

The moments, sources and ops are invented.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from assistant_helpers import CANDS, SEQ, B, FakeProvider, call, durations, run
from conftest import run_json, write
from cutpoint.ad_mark import DROPPED, TRIMMED, ad_bounds, ad_row_warnings, ad_rows_by_id
from cutpoint.assistant import context, edges, intent, proposing, session

# the refusal of an add of c1 (m1), the moment mostly in an ad that is not in the sequence
SENT = (
    "m1 is not one of the moments you were shown; "
    "choose from the listed moments, or search for it first"
)
RESULT = f"error: proposal rejected: {SENT}. Fix the ops and propose again."
ADD_AD = {"op": "add", "id": "m1", "at": 1}
MOVE = {"op": "move", "id": "m3", "to": 1}
PLAIN = {"id": "c4", "source": B, "start": 12.0, "end": 20.0, "score": 60, "label": "wave"}


def _project(marks: bool = True, segments: list[dict[str, Any]] | None = None) -> session.Project:
    """c1 ("big laugh", m1) mostly an ad and not in the sequence; c4 (m4) plain, not in it."""
    cands = [dict(c) for c in [*CANDS, PLAIN]]
    if marks:
        cands[0]["ad_status"] = DROPPED
    segs = [dict(s) for s in (SEQ if segments is None else segments)]
    return session.Project(cands, segs, durations(), "", "key0")


def _propose(*ops: dict[str, Any]) -> Any:
    return call("propose_edit", summary="Change the edit", ops=list(ops))


def _kinds(turn: session.Turn) -> list[str]:
    return [e["kind"] for e in turn.view()["events"]]


def _proposal(turn: session.Turn) -> dict[str, Any]:
    return next(e for e in turn.view()["events"] if e["kind"] == "proposal")


def _ids(prop: dict[str, Any]) -> list[str]:
    return [s["id"] for s in prop["after"]]


def test_an_add_of_an_ad_moment_never_shown_is_sent_back_with_one_sentence() -> None:
    """The measured case: the model adds the hidden moment by an id it was never given. It is
    sent back with the one sentence (all the model is told new), and its next proposal without
    the ad is shown."""
    fake = FakeProvider([_propose(ADD_AD, MOVE), _propose(MOVE)])
    turn = run(fake, proj=_project())
    assert turn.status == "done", turn.error
    assert _kinds(turn) == ["rejected", "proposal"]
    assert turn.view()["events"][0]["text"] == SENT
    first, second = (r["messages"] for r in fake.requests)
    assert second[: len(first)] == first  # what the model was shown before stays as it was
    assert [m["content"] for m in second[len(first) :] if m["role"] == "tool"] == [RESULT]
    assert "c1" not in _ids(_proposal(turn))


def test_the_model_insisting_gets_the_proposal_without_the_ad() -> None:
    """Sent back once a turn; asked again, the add is left out (never applied) with a line."""
    fake = FakeProvider([_propose(ADD_AD, MOVE), _propose(ADD_AD, MOVE)])
    turn = run(fake, proj=_project())
    assert _kinds(turn) == ["rejected", "proposal"]
    prop = _proposal(turn)
    assert "c1" not in _ids(prop)
    assert all(op.get("id") != "c1" for op in prop["ops"])
    assert "Cutpoint left that out" in json.dumps(prop)
    assert len(fake.requests) == 2  # no third round: the budget is one send-back


def test_an_order_on_an_empty_sequence_counts_as_its_adds() -> None:
    order = {"op": "order", "ids": ["m1", "m2"]}
    fake = FakeProvider([_propose(order), _propose({"op": "add", "id": "m2"})])
    turn = run(fake, proj=_project(segments=[]))
    assert _kinds(turn) == ["rejected", "proposal"]
    assert _ids(_proposal(turn)) == ["c2"]


@pytest.mark.parametrize(
    "text", ["open on m1", "open on M1 please", "open on the big laugh", "open on c1"]
)
def test_a_message_naming_the_moment_lets_its_add_in(text: str) -> None:
    """Its short id, its own id or its title, as a whole phrase in any case."""
    fake = FakeProvider([_propose(ADD_AD)])
    turn = run(fake, text, proj=_project())
    assert _kinds(turn) == ["proposal"], text
    assert _ids(_proposal(turn))[0] == "c1"


@pytest.mark.parametrize("text", ["open on m10", "open on the big laughs"])
def test_a_longer_id_or_title_names_another_moment(text: str) -> None:
    fake = FakeProvider([_propose(ADD_AD), _propose(MOVE)])
    turn = run(fake, text, proj=_project())
    assert _kinds(turn) == ["rejected", "proposal"], text


@pytest.mark.parametrize(
    "look", [call("find_moments", query="big laugh"), call("get_moment", id="m1")]
)
def test_a_moment_a_search_or_get_moment_gave_is_let_in_this_turn_and_a_later_one(
    look: Any,
) -> None:
    proj = _project()
    fake = FakeProvider([look, _propose(MOVE)])
    first = run(fake, proj=proj)
    assert _kinds(first)[-1] == "proposal", first.error
    record = first.record()
    assert record["shown_ads"] == ["c1"]
    again = run(FakeProvider([look, _propose(ADD_AD)]), proj=proj)
    assert _kinds(again)[-1] == "proposal" and "rejected" not in _kinds(again)
    later = session.Turn(FakeProvider([_propose(ADD_AD)]), proj, "tidy up", earlier=[record])
    later.start()
    assert later.done.wait(10)
    assert _kinds(later) == ["proposal"]
    assert _ids(_proposal(later))[0] == "c1"


def test_an_ad_moment_in_the_sequence_and_a_plain_one_are_not_refused() -> None:
    """c2 is mostly an ad and in the sequence (not hidden): its add is the existing repair;
    c4 is plain and not in the sequence: added at once."""
    proj = _project()
    proj.candidates[1]["ad_status"] = DROPPED
    turn = run(FakeProvider([_propose({"op": "add", "id": "m2", "at": 3})]), proj=proj)
    assert _kinds(turn) == ["proposal"], turn.view()["events"]
    assert _ids(_proposal(turn))[2] == "c2"  # moved to its at (repair_add_present)
    turn = run(FakeProvider([_propose({"op": "add", "id": "m4"})]), proj=proj)
    assert _kinds(turn) == ["proposal"]
    assert "c4" in _ids(_proposal(turn))


def test_a_project_without_ad_marks_takes_no_new_path(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*_a: Any) -> set[str]:
        raise AssertionError("asked what the model was shown")

    monkeypatch.setattr(proposing.Proposing, "_shown_ads", never)
    fake = FakeProvider([_propose({"op": "add", "id": "m1", "at": 1})])
    turn = run(fake, proj=_project(marks=False))
    assert _kinds(turn) == ["proposal"]
    assert "shown_ads" not in turn.record()


def test_with_the_check_off_the_add_goes_through(monkeypatch: pytest.MonkeyPatch) -> None:
    """The eval hook's switch: off, the turn is as before the check."""
    monkeypatch.setattr(proposing, "SEND_BACK_OFF", frozenset({"unseen_ad"}))
    turn = run(FakeProvider([_propose(ADD_AD)]), proj=_project())
    assert _kinds(turn) == ["proposal"]


def test_the_cli_adds_an_ad_moment_by_id(
    home: Path, tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``sequence apply`` has no model and nothing shown: its add stays allowed (the export
    warns of it, ``ad_in_pick``, as before)."""

    def unreadable(path):
        raise OSError(f"no media in tests: {path}")

    monkeypatch.setattr(edges, "probe", unreadable)
    p = home / "projects" / "p"
    src = str(write(home / "v" / "a.mp4"))
    one = {"id": "h001", "source": src, "start": 10.0, "end": 20.0, "score": 90, "label": "one"}
    two = {"id": "h002", "source": src, "start": 40.0, "end": 50.0, "score": 70, "label": "two"}
    hl = {
        "sources": [{"path": src, "duration": 100.0}],
        "candidates": [one, {**two, "ad_status": DROPPED}],
    }
    write(p / "highlights.json", json.dumps(hl))
    write(p / "ui" / "review.json", json.dumps({"segments": [], "updated": "x"}))
    path = write(tmp_path / "ops.json", json.dumps([{"op": "add", "id": "h002"}]))
    code, doc = run_json(capsys, ["sequence", "apply", "p", str(path)])
    assert code == 0, doc
    assert "shown" not in json.dumps(doc) and "h002" in json.dumps(doc), doc


# -- a search leaves out an ad moment its query does not name (#1862) --------------------------
SAID = "funny banter laughing"  # what the ad's transcript says: no word of its title


def _search_project() -> session.Project:
    """c1 ("big laugh") mostly an ad, not in the sequence; c2 mostly an ad in it; both say SAID,
    and so does the plain c4."""
    proj = _project()
    proj.candidates[1]["ad_status"] = DROPPED
    for c in (proj.candidates[0], proj.candidates[1], proj.candidates[3]):
        c["transcript"] = SAID
    return proj


def _searched(query: str, text: str = "tidy up", proj: Any = None) -> tuple[str, int]:
    """The find_moments result for ``query`` and the ``found`` count of its event."""
    fake = FakeProvider([call("find_moments", query=query), _propose(MOVE)])
    turn = run(fake, text, proj=proj or _search_project())
    event = next(e for e in turn.events if e.get("name") == "find_moments")
    return fake.requests[1]["messages"][-1]["content"], event["found"]


def test_a_generic_query_leaves_the_ad_out_even_when_its_transcript_matches() -> None:
    """The measured leak: the model's own query finds the sponsor read by what it says."""
    result, found = _searched(SAID)
    assert '"m1"' not in result and "hidden" not in result
    assert '"m2"' in result and '"m4"' in result  # the ad in the sequence stays findable
    assert found == 2


@pytest.mark.parametrize("query", ["big laugh", "a LAUGH", "laugh banter"])
def test_a_query_naming_the_title_finds_the_ad_marked(query: str) -> None:
    """Two words of "big laugh", or its 5-letter "laugh" alone."""
    result, found = _searched(query)
    row = next(json.loads(x) for x in result.splitlines() if '"m1"' in x)
    assert row["ad"] == "mostly an ad"
    assert found >= 1


def test_one_short_title_word_finds_no_ad() -> None:
    result, _ = _searched("big jump")
    assert '"m1"' not in result


@pytest.mark.parametrize(
    ("query", "title", "named"),
    [
        ("soup crate", "Soup Crate Promo Spot", True),  # two words of 3+ letters
        ("promo", "Soup Crate Promo Spot", True),  # one of 5+
        ("SPOT the soup", "Soup Crate Promo Spot", True),
        ("the best funny bits", "The Promo Spot", False),  # "the" alone
        ("read the room", "The Promo Read", True),  # two short ones: the false positive kept
        ("spot", "Soup Crate Promo Spot", False),  # one of 4 letters
        ("spots", "Soup Crate Promo Spot", False),  # whole words only
        ("crate", "Crate", True),  # a one-word title: its word
        ("box", "Box", True),
        ("of it", "Of", False),  # under 3 letters: no title word
        ("soup crate", "", False),
    ],
)  # fmt: skip
def test_when_a_query_names_a_title(query: str, title: str, named: bool) -> None:
    assert context.names_title(query, title) is named


def test_a_part_of_a_title_word_is_no_title_word() -> None:
    """Whole words only: "laughing" is not "laugh" ("bi" is under 3 letters anyway)."""
    result, _ = _searched("laughing bi")
    assert '"m1"' not in result


def test_the_users_message_naming_the_ad_makes_it_findable() -> None:
    result, _ = _searched(SAID, text="open on the big laugh")
    assert '"m1"' in result


def test_without_ad_marks_a_search_is_as_before() -> None:
    """No mark: the result is the table's own top matches, as main lists them."""
    proj = _project(marks=False)
    proj.candidates[0]["transcript"] = SAID
    result, found = _searched(SAID, proj=proj)
    table = run(FakeProvider([_propose(MOVE)]), proj=proj).table
    hits = table.find(SAID, 10)
    rows = "\n".join(json.dumps(table.row(r), ensure_ascii=False) for r in hits)
    assert result == context.data_block("moments", rows) and found == len(hits) == 1


def test_look_for_leaves_out_a_window_of_the_ad_the_query_does_not_name() -> None:
    hit = SimpleNamespace(match="a wave", confidence="clear", clear=True)
    got = SimpleNamespace(hits=[(hit, "c1"), (hit, "c4")], total=1, searched=1, other=0, best=9)
    finder = SimpleNamespace(search=lambda *_a: got)
    for query, ids in (("waving hands", ['"m4"']), ("laugh", ['"m1"', '"m4"'])):
        fake = FakeProvider([call("look_for", query=query), _propose(MOVE)])
        turn = session.Turn(fake, _search_project(), "tidy up")
        turn._finder = finder
        turn.start()
        assert turn.done.wait(10)
        result = fake.requests[1]["messages"][-1]["content"]
        assert [x for x in ('"m1"', '"m4"') if x in result] == ids, query
        event = next(e for e in turn.events if e.get("name") == "look_for")
        assert event["found"] == len(ids)


def test_look_for_gives_no_score_of_a_left_out_window() -> None:
    """The ad's window was the only hit: the best frame (its own) is not reported."""
    hit = SimpleNamespace(match="a wave", confidence="clear", clear=True)
    got = SimpleNamespace(hits=[(hit, "c1")], total=1, searched=1, other=0, best=9)
    fake = FakeProvider([call("look_for", query="waving hands"), _propose(MOVE)])
    turn = session.Turn(fake, _search_project(), "tidy up")
    turn._finder = SimpleNamespace(search=lambda *_a: got)
    turn.start()
    assert turn.done.wait(10)
    result = fake.requests[1]["messages"][-1]["content"]
    assert result.startswith("no window matches closely;") and "9/10" not in result


# -- a model's "exact" edge inside a trimmed moment's ad (#1862) --------------------------------
def _trimmed_project() -> session.Project:
    """c1 trimmed to 12-20 s (an ad at 10-12 s), not in the sequence; c4 plain."""
    proj = _project(marks=False)
    proj.candidates[0].update(
        start=12.0, ad_status=TRIMMED, min_start=12.0, ad_trimmed_from={"start": 10.0, "end": 20.0}
    )
    return proj


def _planned(proj: session.Project, row: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``row`` as the export plans it and the codes of its warnings (ad_mark, as jobs.py)."""
    spans = {(c["source"], c["start"], c["end"]): c["id"] for c in proj.candidates}
    by_ad = ad_rows_by_id(proj.candidates, lambda s, a, b: spans.get((s, a, b), f"old {a}"))
    planned = {**row, **ad_bounds(row, by_ad)}
    return planned, [code for code, _ in ad_row_warnings([row], [planned], by_ad)]


def _exact_add(text: str, op: dict[str, Any]) -> dict[str, Any]:
    proj = _trimmed_project()
    turn = run(FakeProvider([_propose(op)]), text, proj=proj)
    prop = _proposal(turn)
    return next(s for s in prop["after"] if s["id"] == op["id"].replace("m", "c"))


INTO_AD = {"op": "add", "id": "m1", "start": 10.5, "end": 20.0, "exact": True}


def test_an_exact_add_into_the_ad_without_a_time_is_held_out_of_it() -> None:
    row = _exact_add("open on the laugh", INTO_AD)
    assert row["start"] == 10.5 and not row.get("exact")
    planned, codes = _planned(_trimmed_project(), row)
    assert planned["start"] == 12.0 == planned["min_start"]
    assert codes == ["ad_cut_in_sequence"]


@pytest.mark.parametrize("text", ["open from 0:10", "open from 10 seconds in"])
def test_an_exact_add_into_the_ad_stays_when_the_message_gives_a_time(text: str) -> None:
    row = _exact_add(text, INTO_AD)
    assert row["start"] == 10.5 and row["exact"] is True
    assert _planned(_trimmed_project(), row)[0]["start"] == 10.5


def test_an_exact_op_that_touches_no_ad_stays_exact() -> None:
    row = _exact_add("open on the wave", {**INTO_AD, "id": "m4", "start": 13.0})
    assert row["start"] == 13.0 and row["exact"] is True


@pytest.mark.parametrize(
    ("text", "said"),
    [("at 35:05", True), ("1:02:03", True), ("2105 s", True), ("from 12 minutes", True),
     ("add m3", False), ("the top 5 clips", False), ("at 35 05", False),
     # positions, not lengths: a length the intent reads gives no permission (Q2)
     ("make it 60 seconds long", False), ("a 30 s edit", False), ("5 seconds longer", False),
     ("make it 4 min 30 s long", False), ("from 35:05", True), ("start at 2105 s", True),
     ("a 60 s edit starting at 35:05", True), ("a 60 s edit from 2105 s", True)],
)  # fmt: skip
def test_what_counts_as_a_time_in_the_message(text: str, said: bool) -> None:
    assert proposing._says_time(text, intent.Intent.from_regex(text)) is said


def test_a_length_asked_holds_the_exact_edge_out_of_the_ad() -> None:
    row = _exact_add("make it 60 seconds long", INTO_AD)
    assert row["start"] == 10.5 and not row.get("exact")


def test_a_dragged_edge_in_the_ad_is_unchanged() -> None:
    """The workspace's sticky edge: ad_bounds leaves it where the user put it."""
    row = {"id": "c1", "source": CANDS[0]["source"], "start": 10.5, "end": 20.0}
    planned, _ = _planned(_trimmed_project(), {**row, "sticky_start": True})
    assert planned["start"] == 10.5


def test_the_cli_keeps_an_exact_add_into_an_ad(
    home: Path, tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``sequence apply`` has no message: its exact edge stays as saved."""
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
    op = {"op": "add", "id": "h001", "start": 10.5, "end": 20.0, "exact": True}
    path = write(tmp_path / "ops.json", json.dumps([op]))
    code, doc = run_json(capsys, ["sequence", "apply", "p", str(path)])
    assert code == 0, doc
    saved = json.loads((p / "ui" / "review.json").read_text(encoding="utf-8"))["segments"]
    assert saved[0]["start"] == 10.5 and saved[0]["exact"] is True


# -- review cycle 1 of #2276 ---------------------------------------------------------------------
LEFT = (
    "The assistant added m1, a moment that is mostly an ad, unasked; Cutpoint left that out. "
    "To add it anyway, name m1 in your message."
)


def test_an_insisting_model_with_only_the_ad_ends_the_turn_with_the_line() -> None:
    """F1: asked again with nothing but the ad, the turn ends with one reply, no third round."""
    fake = FakeProvider([_propose(ADD_AD), _propose(ADD_AD)])
    turn = run(fake, proj=_project())
    assert _kinds(turn) == ["rejected", "reply"]
    assert turn.view()["events"][-1]["text"] == LEFT
    assert len(fake.requests) == 2


def test_an_earlier_turn_of_another_ranking_lets_no_ad_in() -> None:
    """F3: after a re-analysis the stored id may be another moment."""
    proj = _project()
    proj.ranking_key = "rank0"
    first = run(FakeProvider([call("get_moment", id="m1"), _propose(MOVE)]), proj=proj)
    record = {**first.record(), "ranking_key": "rank9"}
    fake = FakeProvider([_propose(ADD_AD), _propose(MOVE)])
    later = session.Turn(fake, proj, "tidy up", earlier=[record])
    later.start()
    assert later.done.wait(10)
    assert _kinds(later) == ["rejected", "proposal"]


def test_the_shown_dialogue_title_names_the_moment() -> None:
    """F4: the user types the title the workspace shows."""
    proj = _project()
    proj.candidates[0]["dialogue_title"] = "Soup Crate Promo"
    turn = run(FakeProvider([_propose(ADD_AD)]), "open on the soup crate promo", proj=proj)
    assert _kinds(turn) == ["proposal"]


def _spoken(*words: tuple[str, float]) -> Any:
    """A words_of of source A saying each ``(word, start)`` for 0.4 s."""
    said = [{"word": w, "start": t, "end": t + 0.4} for w, t in words]
    return {CANDS[0]["source"]: said}.get


def _words_result(proj: session.Project, query: str, text: str = "tidy up") -> tuple[str, Any]:
    fake = FakeProvider([call("find_words", query=query), _propose(MOVE)])
    turn = run(fake, text, proj=proj)
    event = next(e for e in turn.events if e.get("name") == "find_words")
    return fake.requests[1]["messages"][-1]["content"], event


AD_WORDS = (("buy", 12.0), ("now", 12.5), ("hello", 13.0), ("there", 13.5))
OUT_WORDS = (("hello", 60.0), ("there", 60.5))


def test_find_words_leaves_out_a_hit_in_a_hidden_ad() -> None:
    """F2: c1 (10-20 s of A) is hidden; the same words said at 60 s are found."""
    proj = _project()
    proj.words = _spoken(*AD_WORDS, *OUT_WORDS)
    result, event = _words_result(proj, "hello there")
    assert '"start": 60.0' in result and '"start": 13.0' not in result
    assert event["found"] == 1 and [h["start"] for h in event["hits"]] == [60.0]


def test_find_words_all_in_the_ad_reads_as_nobody_says_it() -> None:
    """F2: the same text as a true no-hit, the words-alone counts too."""
    proj = _project()
    proj.words = _spoken(*AD_WORDS, *OUT_WORDS)
    plain = _project()
    plain.words = _spoken(*OUT_WORDS)
    got, event = _words_result(proj, "buy now")
    want, _ = _words_result(plain, "buy now")
    assert got == want and "nobody says 'buy now'" in got
    assert event["found"] == 0 and event["hits"] == []


def test_find_words_finds_the_ad_the_message_names() -> None:
    proj = _project()
    proj.words = _spoken(*AD_WORDS)
    result, _ = _words_result(proj, "buy now", text="open on the big laugh")
    assert '"start": 12.0' in result


def test_find_words_leaves_out_the_cut_off_ad_of_a_trimmed_moment() -> None:
    """c1 trimmed to 12-20 s: its ad at 10-12 s is left out, its kept part is found."""
    proj = _trimmed_project()
    proj.words = _spoken(("hello", 10.5), ("hello", 13.0))
    _, event = _words_result(proj, "hello")
    assert [h["start"] for h in event["hits"]] == [13.0]


RANGE_AD = {"op": "add_range", "file": CANDS[0]["source"], "start": 11.0, "end": 19.0}


def test_an_add_range_mostly_in_an_unseen_ad_is_sent_back_then_left_out() -> None:
    fake = FakeProvider([_propose(RANGE_AD), _propose(RANGE_AD)])
    turn = run(fake, proj=_project())
    assert _kinds(turn) == ["rejected", "reply"]
    assert turn.view()["events"][0]["text"] == SENT
    assert turn.view()["events"][-1]["text"] == LEFT
    assert len(fake.requests) == 2


@pytest.mark.parametrize(
    ("op", "text"),
    [
        ({**RANGE_AD, "start": 18.0, "end": 30.0}, "tidy up"),  # 2 of 12 s in the ad
        (RANGE_AD, "open on the big laugh"),  # named
    ],
)
def test_an_add_range_mostly_outside_or_named_goes_through(op: dict[str, Any], text: str) -> None:
    turn = run(FakeProvider([_propose(op)]), text, proj=_project())
    assert _kinds(turn) == ["proposal"], turn.error
