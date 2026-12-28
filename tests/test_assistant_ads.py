"""The AI Chat and the ads rule's marks (#1862): the model's moment rows and sequence rows say a
moment is in an ad, a proposal's diff rows carry the mark for the page; a project without marks
sends exactly what it sent before."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import CANDS, SEQ, FakeProvider, call, durations, run
from cutpoint.ad_mark import DROPPED, TRIMMED
from cutpoint.assistant import context, ops, session
from cutpoint.assistant.edges import EdgePlanner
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
    assert '"label":"big laugh","ad":"mostly an ad"' in sent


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
    turn = run(fake, "open on the laugh", proj=proj)
    assert turn.status == "done", turn.error
    prop = next(e for e in turn.view()["events"] if e["kind"] == "proposal")
    assert [s["id"] for s in prop["after"]] == ["c1", "c2", "c3", "x9"]
    assert {r["id"]: r.get("ad") for r in prop["diff"]} == {
        "c1": DROPPED,
        "c2": None,
        "c3": TRIMMED,
        "x9": None,
    }
