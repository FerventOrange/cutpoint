"""#1372: on an empty sequence the AI Chat applies the model's ``order`` as ``add`` ops, in the
given order. The CLI's ``sequence apply`` and a sequence with clips keep refusing it.

The moments, sources and ops are invented.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from assistant_helpers import FakeProvider, call, project, run
from conftest import run_json, write
from cutpoint.assistant import edges


def proposed(ops: list[Any], segments: list | None = None) -> tuple[Any, FakeProvider]:
    script = [call("propose_edit", summary="Put the laugh and the jump in", ops=ops)]
    fake = FakeProvider(script)
    turn = run(fake, "add the laugh and the jump", proj=project(segments=segments or []))
    assert turn.status == "done", turn.error
    return turn, fake


def kinds(turn: Any) -> list[str]:
    return [e["kind"] for e in turn.view()["events"]]


def test_order_on_an_empty_sequence_becomes_adds_in_order_without_duplicates() -> None:
    turn, _ = proposed([{"op": "order", "ids": ["m2", "m1", "m2", "m3"]}])
    assert kinds(turn) == ["proposal"]
    prop = turn.view()["events"][0]
    assert prop["ops"] == [{"op": "add", "id": i} for i in ("c2", "c1", "c3")]
    assert [s["id"] for s in prop["after"]] == ["c2", "c1", "c3"]  # the card shows the adds
    assert {c for r in prop["diff"] for c in r["changes"]} == {"added"}


def test_an_unknown_id_gets_the_usual_refusal() -> None:
    turn, _ = proposed([{"op": "order", "ids": ["m1", "m99"]}])
    assert kinds(turn)[0] == "rejected"
    assert "unknown moment id" in turn.view()["events"][0]["text"] and "m99" in str(
        turn.view()["events"][0]["text"]
    )


@pytest.mark.parametrize("ids", [[], "m1", None])
def test_an_empty_or_invalid_ids_stays_as_it_is(ids: Any) -> None:
    turn, _ = proposed([{"op": "order", "ids": ids}])
    assert kinds(turn)[0] == "rejected"
    assert "proposal" not in kinds(turn)[:1]


def test_order_on_a_sequence_with_clips_is_still_refused() -> None:
    seg = [{"id": "c2", "source": "/v/a.mp4", "start": 40.0, "end": 50.0, "label": "jump"}]
    turn, _ = proposed([{"op": "order", "ids": ["m1"]}], segments=seg)
    assert kinds(turn)[0] == "rejected"
    assert "every moment" in turn.view()["events"][0]["text"]


def test_order_after_an_add_in_the_same_list_is_not_rewritten() -> None:
    turn, _ = proposed([{"op": "add", "id": "m1"}, {"op": "order", "ids": ["m2", "m1"]}])
    assert kinds(turn)[0] == "rejected"
    assert "every moment" in turn.view()["events"][0]["text"]


@pytest.fixture
def cli_project(home: Path) -> Path:
    p = home / "projects" / "p"
    src = str(write(home / "v" / "a.mp4"))
    hl = {
        "sources": [{"path": src, "duration": 100.0}],
        "candidates": [
            {"id": "h001", "source": src, "start": 10.0, "end": 20.0, "score": 90, "label": "one"},
            {"id": "h002", "source": src, "start": 40.0, "end": 50.0, "score": 70, "label": "two"},
        ],
    }
    write(p / "highlights.json", json.dumps(hl))
    write(p / "ui" / "review.json", json.dumps({"segments": [], "updated": "x"}))
    return p


def test_the_cli_still_refuses_order_on_an_empty_sequence(
    cli_project: Path, tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(path):
        raise OSError(f"no media in tests: {path}")

    monkeypatch.setattr(edges, "probe", unreadable)
    review = cli_project / "ui" / "review.json"
    before = review.read_bytes()
    items = [{"op": "order", "ids": ["h001", "h002"]}]
    path = write(tmp_path / "ops.json", json.dumps(items))
    code, doc = run_json(capsys, ["sequence", "apply", "p", str(path)])
    assert code == 1 and doc["error"]["code"] == "bad_args"
    assert "every moment" in doc["error"]["message"]
    assert review.read_bytes() == before
