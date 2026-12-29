"""The AI Chat and the ads rule's marks (#1862): the model's moment rows and sequence rows say a
moment is in an ad, a proposal's diff rows carry the mark for the page; a project without marks
sends exactly what it sent before."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import CANDS, SEQ, B, FakeProvider, call, durations, run
from cutpoint.ad_mark import DROPPED, TRIMMED
from cutpoint.assistant import context, ops, session
from cutpoint.assistant.edges import EdgePlanner
from cutpoint.assistant.providers import Reply
from test_assistant_fit_to import fit
from test_assistant_fit_to import world as fit_world
from ui_helpers import ad_row_project


def _table(marks: dict[str, str]) -> context.MomentTable:
    cands = [
        {
            **c,
            "transcript": "they talk",
            **({"ad_status": marks[c["id"]]} if c["id"] in marks else {}),
        }
        for c in CANDS
    ]
    table = context.MomentTable(cands, [dict(s) for s in SEQ])
    table.durations = durations()
    return table


def _sequence(table: context.MomentTable) -> list[dict[str, Any]]:
    body = context.sequence_block(table).splitlines()[1:-1]
    return [json.loads(line) for line in body]


def _moments(content: str) -> str:
    """The moments block of the context message, and the note after it."""
    return content.split("<<<DATA moments>>>", 1)[1]


def _rows(content: str) -> list[dict[str, Any]]:
    """The rows of the moments block, in order."""
    block = _moments(content).split("<<<END DATA>>>", 1)[0]
    return [json.loads(line) for line in block.splitlines() if line.strip()]


def _listed(content: str) -> list[str]:
    """The short ids the moments block lists, in order."""
    return [r["id"] for r in _rows(content)]


def test_a_project_without_ad_marks_sends_the_rows_it_sent_before() -> None:
    """The rows as main sent them (recorded): no ``ad`` key anywhere, nothing else moved."""
    table = _table({})
    assert table.row("c1") == {
        "id": "m1",
        "file": "a.mp4",
        "start": 10.0,
        "end": 20.0,
        "len": 10.0,
        "score": 90,
        "seq": None,
        "label": "big laugh",
        "said": "they talk",
    }
    assert table.row("c2") == {
        "id": "m2",
        "file": "a.mp4",
        "start": 40.0,
        "end": 50.0,
        "len": 10.0,
        "analyzed": [40.0, 50.0],
        "score": 70,
        "seq": 1,
        "label": "jump",
        "said": "they talk",
    }
    assert context.sequence_block(table) == (
        "<<<DATA sequence>>>\n"
        '{"pos":1,"id":"m2","file":"a.mp4","start":40.0,"end":50.0,"len":10.0,"at":0.0,'
        '"room_before":10.0,"room_after":10.0,"label":"jump"}\n'
        '{"pos":2,"id":"m3","file":"b.mp4","start":5.0,"end":9.0,"len":4.0,"at":10.0,'
        '"room_before":5.0,"room_after":10.0,"label":"crash"}\n'
        '{"pos":3,"id":"m4","file":"a.mp4","start":60.0,"end":70.0,"len":10.0,"at":14.0,'
        '"room_before":10.0,"room_after":10.0,"label":"kept by hand"}\n'
        '{"total":{"clips":3,"len":24.0}}\n'
        "<<<END DATA>>>"
    )
    sent = json.dumps(context.build_messages(table, [], "hi", context.budget(8192)))
    assert '\\"ad\\"' not in sent
    assert table.hidden() == set()
    content = context.build_messages(table, [], "the big laugh", context.budget(8192))[1]
    assert _listed(content["content"]) == ["m2", "m3", "m1"]  # sequence, request's words, rank


def _hiding() -> context.MomentTable:
    """c1 mostly an ad and not in the sequence; c2 mostly an ad and in it; c4 trimmed, not in
    it; c5 plain."""
    more = [
        {"id": "c4", "source": B, "start": 12.0, "end": 20.0, "score": 60},
        {"id": "c5", "source": B, "start": 20.0, "end": 26.0, "score": 50},
    ]
    cands = [
        {**c, "label": c.get("label", c["id"]), "transcript": f"they talk about {c['id']}"}
        for c in [*CANDS, *more]
    ]
    marks = {"c1": DROPPED, "c2": DROPPED, "c4": TRIMMED}
    cands = [{**c, **({"ad_status": marks[c["id"]]} if c["id"] in marks else {})} for c in cands]
    table = context.MomentTable(cands, [dict(s) for s in SEQ])
    table.durations = durations()
    return table


def test_the_moments_block_leaves_out_a_moment_mostly_in_an_ad_unless_it_is_in_the_sequence() -> (
    None
):
    """Dropped and not in the sequence: not listed, also when the request's words find it, and
    not counted as a moment not listed; in the sequence: listed and marked; trimmed: listed and
    marked. Its short id stays its own."""
    table = _hiding()
    assert table.hidden() == {"c1"}
    for text in ("hi", "open on the big laugh"):
        content = context.build_messages(table, [], text, context.budget(8192))[1]["content"]
        assert _listed(content) == ["m2", "m3", "m4", "m5"], text  # m1 (c1) left out
        rows = {r["id"]: r for r in _rows(content)}
        assert rows["m2"]["ad"] == "mostly an ad" and rows["m4"]["ad"] == "an ad was cut out"
        assert "more moments are not listed" not in content  # 4 listed of the 4 it may list
        assert '"id":"m2"' in context.sequence_block(table)
    assert table.name("c1") == "m1" and table.real("m1") == "c1"


def test_a_count_of_moments_not_listed_leaves_the_hidden_ones_out() -> None:
    """With room for fewer rows than there are moments, the note counts the moments the block
    may list (here 4) less those it lists."""
    table = _hiding()
    plan = replace(context.budget(8192), moments=3)
    content = context.build_messages(table, [], "hi", plan)[1]["content"]
    assert _listed(content) == ["m2", "m3", "m4"]
    assert "\n1 more moments are not listed: use find_moments." in content


def test_a_hidden_moment_is_found_by_words_got_by_id_and_added_marked() -> None:
    """The model searches the hidden moment's words, gets it by id and adds it: each result
    carries its mark, the proposal is kept and its diff row has the page's ad badge."""
    cands = [{**c, "transcript": f"they talk about {c['label']}"} for c in CANDS]
    cands[0] = {**cands[0], "ad_status": DROPPED}
    proj = session.Project(cands, [dict(s) for s in SEQ], durations(), "", "key0")
    fake = FakeProvider(
        [
            call("find_moments", query="big laugh"),
            call("get_moment", id="m1"),
            call("propose_edit", summary="Open on it", ops=[{"op": "add", "id": "m1", "at": 1}]),
        ]
    )
    turn = run(fake, "open on it", proj=proj)
    assert turn.status == "done", turn.error
    first = fake.requests[0]["messages"]
    assert "m1" not in _listed(first[1]["content"])
    # the tool results the model got after its search, then after get_moment
    found, got = (
        "\n".join(str(m.get("content")) for m in fake.requests[n]["messages"][2:]) for n in (1, 2)
    )
    assert '"id": "m1"' in found and '"ad": "mostly an ad"' in found, found
    assert '"id": "m1"' in got and '"ad": "mostly an ad"' in got, got
    prop = next(e for e in turn.view()["events"] if e["kind"] == "proposal")
    assert prop["after"][0]["id"] == "c1"
    assert {r["id"]: r.get("ad") for r in prop["diff"]}["c1"] == DROPPED


def _kills(cand: dict[str, Any], n: int) -> dict[str, Any]:
    return {**cand, "signals": {"events": {"player_kills": n}}}


def _killing(kills: dict[str, int]) -> list[dict[str, Any]]:
    """:func:`_hiding`'s moments (c1 and c2 mostly an ad, c2 in the sequence) with ``kills``
    credited to the player."""
    cands = list(_hiding().candidates.values())
    return [_kills(c, kills[c["id"]]) if c["id"] in kills else c for c in cands]


def test_the_credited_list_leaves_out_a_hidden_moment_and_keeps_one_in_the_sequence() -> None:
    """Kills credited in c1 (an ad, not in the sequence), c2 (an ad in it) and c5: the credited
    block names m2 and m5 only, and find_moments with credited true returns them only; a word
    search still finds c1, marked, with its kills (#1862)."""
    cands = _killing({"c1": 5, "c2": 2, "c5": 1})
    table = context.MomentTable(cands, [dict(s) for s in SEQ])
    assert context.credited(table) == ["c2", "c5"]
    # c1's kills are credited too (a search shows them): no "only these" claim
    assert "not confirmed" not in context.credited_block(table)
    assert context.credited_block(table) == (
        "Kills credited to the user by analysis (user_kills): m2 2 kills, m5 1 kill. "
        "find_moments with credited true lists them.\n"
    )
    assert "user_kills (the credited list) are the user's kills" in context.rules(table)
    proj = session.Project(cands, [dict(s) for s in SEQ], durations(), "", "key0")
    fake = FakeProvider(
        [
            call("find_moments", query="", credited=True),
            call("find_moments", query="big laugh"),
            Reply("Done."),
        ]
    )
    turn = run(fake, "my kills", proj=proj)
    assert turn.status == "done", turn.error
    own, found = (str(fake.requests[n]["messages"][-1]["content"]) for n in (1, 2))
    assert [json.loads(x)["id"] for x in own.splitlines()[1:-1]] == ["m2", "m5"], own
    row = next(json.loads(x) for x in found.splitlines()[1:-1] if '"m1"' in x)
    assert row["ad"] == "mostly an ad" and row["user_kills"] == 5


def test_kills_credited_only_in_hidden_moments_offer_no_credited_list_and_no_false_note() -> None:
    """Every credited kill is in c1, an ad not in the sequence: no credited block and the plain
    find_moments; the rules still name the user_kills field and never say that no kill is
    credited (one is, in an ad)."""
    cands = _killing({"c1": 5})
    table = context.MomentTable(cands, [dict(s) for s in SEQ])
    assert context.credited(table) == [] and context.credited_block(table) == ""
    rules = context.rules(table)
    assert (
        "user_kills (kills analysis credited to the user; only moments with user_kills are the "
        "user's kills, a label or seen text saying kill is no credit)"
    ) in rules  # no "(the credited list)": none is shown
    assert "No moment has a kill credited" not in rules
    proj = session.Project(cands, [dict(s) for s in SEQ], durations(), "", "key0")
    fake = FakeProvider([Reply("Done.")])
    turn = run(fake, "my kills", proj=proj)
    assert turn.status == "done", turn.error
    find = next(t for t in fake.requests[0]["tools"] if t["function"]["name"] == "find_moments")
    assert "credited" not in find["function"]["parameters"]["properties"]
    assert "Kills credited to the user" not in json.dumps(fake.requests[0]["messages"])


MAIN_FIELD = (  # main's user_kills field line, word for word
    "user_kills (kills analysis credited to the user; only moments with user_kills (the "
    "credited list) are the user's kills, a label or seen text saying kill is no credit)"
)


def test_without_kills_in_a_hidden_moment_the_credited_texts_are_mains() -> None:
    """No hidden moment has kills (an ad in the sequence does; or no ad at all, also past
    MAX_CREDITED): the block keeps main's "only these" claim, the rules main's field line."""
    table = context.MomentTable(_killing({"c2": 2, "c5": 1}), [dict(s) for s in SEQ])
    assert context.credited_block(table) == (
        "Kills credited to the user by analysis (user_kills): m2 2 kills, m5 1 kill. Only these "
        "moments are the user's kills; a kill in any other moment is not confirmed as theirs. "
        "find_moments with credited true lists them.\n"
    )
    assert MAIN_FIELD in context.rules(table)
    many = [
        _kills({"id": f"k{n}", "source": B, "start": n, "end": n + 1.0, "score": 50 - n}, 1)
        for n in range(12)
    ]
    table = context.MomentTable(many, [])
    block = context.credited_block(table)
    assert block.endswith(
        ", and 2 more. Only these and the 2 more that find_moments with credited true lists are "
        "the user's kills; a kill in any other moment is not confirmed as theirs. find_moments "
        "with credited true lists them.\n"
    )
    assert MAIN_FIELD in context.rules(table)


def test_fit_to_removes_a_clip_mostly_in_an_ad_before_better_scored_clips() -> None:
    """The top-scored clip is mostly an ad: fit_to, which must remove one clip, removes it
    rather than the lowest-scored plain clip; with an edge the user set it stays (#1862)."""
    rows, cands = fit_world()
    cands[4] = {**cands[4], "ad_status": DROPPED}  # k5, score 50, the best
    out = fit(rows, 75.0, cands)  # 100 s: one 20 s clip goes
    assert out.error is None, out.error
    assert out.range_removed == ["k5"]
    rows[4] = {**rows[4], "sticky_start": True}
    out = fit(rows, 75.0, cands)
    assert out.error is None, out.error
    assert "k5" in [r["id"] for r in out.after] and out.range_removed == ["k1"]


def test_fit_to_keeping_the_best_that_fit_leaves_out_a_clip_mostly_in_an_ad() -> None:
    """A big cut (the kept sets of #1781): the ad goes with the lowest plain clip."""
    rows, cands = fit_world()
    cands[4] = {**cands[4], "ad_status": DROPPED}
    out = fit(rows, 50.0, cands)
    assert out.error is None, out.error
    assert [r["id"] for r in out.after] == ["k2", "k3", "k4"]


def test_a_row_planned_shorter_for_an_ad_sends_the_model_no_ad_cut_key(
    ui_client: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The planner keeps the page's ``ad_cut`` flag apart from the ranges and reasons the table
    is given: a sequence row planned shorter (a trimmed moment) reads as any shortened row.
    The plan is the real planner's, on a project whose ad trims the moment."""
    project, row = ad_row_project(tmp_path, monkeypatch, ad=True)
    plan, _reasons = EdgePlanner(project).explain([row])  # two parts: ranges and reasons only
    assert plan[row["id"]][1] < 12.0 + 1e-6  # planned shorter than the saved 20 s
    cand = {**row, "score": 50, "transcript": "they talk", "ad_status": TRIMMED}
    table = context.MomentTable([cand], [dict(row)])
    table.durations = ops.Durations({row["source"]: 100.0}, lambda _p: None)
    table.planned = plan
    assert _sequence(table)[0]["len"] == pytest.approx(plan[row["id"]][1] - plan[row["id"]][0])
    sent = json.dumps(context.build_messages(table, [], "hi", context.budget(8192)))
    assert "ad_cut" not in sent and context.sequence_block(table).count("ad_cut") == 0


def test_a_marked_moment_says_so_in_its_row_and_its_sequence_row() -> None:
    """Dropped: "mostly an ad", in the sequence too (added knowingly, still shown); trimmed:
    "an ad was cut out"; full rows (get_moment) and the moments block carry the same."""
    table = _table({"c1": DROPPED, "c2": DROPPED, "c3": TRIMMED})
    assert table.row("c1")["ad"] == "mostly an ad"
    assert table.row("c1", full=True)["ad"] == "mostly an ad"
    assert table.row("c2")["ad"] == "mostly an ad"  # in the sequence
    assert table.row("c3")["ad"] == "an ad was cut out"
    assert "ad" not in table.row("x9")  # a row that is no moment
    assert [r.get("ad") for r in _sequence(table)[:3]] == [
        "mostly an ad",
        "an ad was cut out",
        None,
    ]
    sent = context.build_messages(table, [], "hi", context.budget(8192))[1]["content"]
    # c1 is not in the sequence: left out of the moments block (#1862); c2 is, so listed
    assert '"label":"jump","ad":"mostly an ad"' in _moments(sent)


def test_a_proposal_marks_its_rows_of_moments_in_an_ad_for_the_page() -> None:
    """The model adds a moment that is mostly an ad: the proposal is kept as it is, and its diff
    rows of marked moments carry ``ad`` (the page's badge); the others have none."""
    cands = [
        {**CANDS[0], "ad_status": DROPPED},
        CANDS[1],
        {**CANDS[2], "ad_status": TRIMMED},
    ]
    proj = session.Project(cands, list(SEQ), durations(), "", "key0")
    fake = FakeProvider(
        [call("propose_edit", summary="Open on it", ops=[{"op": "add", "id": "m1", "at": 1}])]
    )
    # the message names the moment by its title: an add by an id never given is sent back (#1862)
    turn = run(fake, "open on the big laugh", proj=proj)
    assert turn.status == "done", turn.error
    prop = next(e for e in turn.view()["events"] if e["kind"] == "proposal")
    assert [s["id"] for s in prop["after"]] == ["c1", "c2", "c3", "x9"]
    assert {r["id"]: r.get("ad") for r in prop["diff"]} == {
        "c1": DROPPED,
        "c2": None,
        "c3": TRIMMED,
        "x9": None,
    }
