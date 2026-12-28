"""Local benchmark labels from the workspace's edits (#1077, ``ui_labels``): off by default,
nothing tracked or written then; on, an export of the sequence writes ``ui/labels.json``."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from conftest import load_script, set_config
from cutpoint import cache, config, ui
from cutpoint.assistant import store as ai_store
from cutpoint.segments import moment_id
from cutpoint.ui import labels
from ui_helpers import JobSpy, _after

pytestmark = pytest.mark.usefixtures("no_nvenc", "no_keyring")

LABELS_FILE = Path("ui") / "labels.json"
STATE_FILE = Path("ui") / "labels-state.json"


def project(tmp_path: Path, n: int = 4) -> tuple[Path, list[dict[str, Any]]]:
    """The command-line project ``cli``: one 100 s source with ``n`` moments (h001 best), and
    the sequence row of each."""
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"x")
    p = ui.projects_dir() / "cli"
    p.mkdir(parents=True)
    cands = [
        {"id": f"h00{i + 1}", "source": str(src), "start": 10.0 * i, "end": 10.0 * i + 5,
         "score": 90.0 - i}
        for i in range(n)
    ]  # fmt: skip
    hl = {
        "sources": [{"path": str(src), "duration": 100.0}],
        "settings": {"inputs": [str(src)]},
        "candidates": cands,
    }
    cache.save_json(p / "highlights.json", hl)
    rows = [
        {"id": moment_id(str(src), c["start"], c["end"]), "source": str(src),
         "start": c["start"], "end": c["end"], "label": "m"}
        for c in cands
    ]  # fmt: skip
    return p, rows


def save(client: TestClient, rows: list[dict[str, Any]]) -> dict[str, Any]:
    res = client.put("/api/projects/cli/review", json={"segments": rows})
    assert res.status_code == 200, res.text
    return res.json()


def export(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Start "Export clips" of the sequence and finish it as a clips run would."""
    spy = JobSpy(monkeypatch, check=False)
    res = client.post("/api/projects/cli/jobs", json={"action": "clips"})
    assert res.status_code == 200, res.text
    out = Path(_after(spy.args[-1], "--out"))
    out.mkdir()
    cache.save_json(out / "manifest.json", {"clips": []})
    hook = spy.on_success[-1]
    assert hook is not None
    hook()
    return res.json()


def turn_on(client: TestClient) -> None:
    res = client.put("/api/settings", json={"ui_labels": True})
    assert res.status_code == 200, res.text


def read(p: Path) -> dict[str, Any]:
    return json.loads((p / LABELS_FILE).read_text(encoding="utf-8"))


def spans(doc: dict[str, Any], label: str) -> list[list[float]]:
    return [[r["start"], r["end"]] for r in doc["rows"] if r["label"] == label]


# --------------------------------------------------------------------------- the setting


def test_the_setting_is_off_by_default_and_settings_saves_it(
    client: TestClient, home: Path
) -> None:
    assert client.get("/api/settings").json()["ui_labels"] is False
    assert config.ui_labels_on() is False
    for value in (True, False):
        res = client.put("/api/settings", json={"ui_labels": value})
        assert res.status_code == 200, res.text
        assert res.json()["ui_labels"] is value
        assert client.get("/api/settings").json()["ui_labels"] is value
        assert config.ui_labels_on() is value
    for bad_value in ("yes", 1, None):
        assert client.put("/api/settings", json={"ui_labels": bad_value}).status_code == 400


def test_config_refuses_a_ui_labels_that_is_not_a_bool(home: Path) -> None:
    set_config(home, ui_labels="yes")
    with pytest.raises(ValueError, match="ui_labels"):
        config.get_config()


def test_off_nothing_is_tracked_or_written_and_the_replies_are_the_same(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, rows = project(tmp_path)
    replies = []
    for on in (False, True):
        if on:
            turn_on(client)
        first = save(client, rows)
        second = save(client, rows[1:])  # a removal
        job = export(client, monkeypatch)
        replies.append([{k: v for k, v in r.items() if k != "updated"} for r in (first, second)])
        replies[-1].append(job)
        if not on:
            assert not (p / LABELS_FILE).exists()
            assert not (p / STATE_FILE).exists()
            assert not (p / "labels").exists()
    assert replies[0] == replies[1]  # the setting adds nothing to what the page is sent
    assert (p / LABELS_FILE).is_file()


# --------------------------------------------------------------------------- keep / skip


def test_an_export_writes_a_keep_for_each_moment_of_the_sequence(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, rows = project(tmp_path)
    turn_on(client)
    save(client, rows[:3])
    export(client, monkeypatch)
    doc = read(p)
    assert doc["video"] == "clip.mp4"
    assert doc["duration"] == 100.0
    assert doc["keep"] == [[0.0, 5.0], [10.0, 15.0], [20.0, 25.0]]
    assert doc["skip"] == []
    assert "holdout" not in doc  # the benchmark's manifest decides that
    keeps = [r for r in doc["rows"] if r["label"] == "keep"]
    assert [(r["candidate"], r["rank"], r["score"]) for r in keeps] == [
        ("h001", 1, 90.0),
        ("h002", 2, 89.0),
        ("h003", 3, 88.0),
    ]
    for r in doc["rows"]:
        assert r["labelled_by"] == "ui"
        assert r["cutpoint_version"] == doc["cutpoint_version"]
        assert r["exported_at"] == doc["exported_at"]
    text = (p / LABELS_FILE).read_text(encoding="utf-8")
    assert str(tmp_path.name) not in text  # the file name of a source, never its folder
    assert doc["pairs"] == []


def test_a_removed_moment_is_a_skip_and_no_keep(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, rows = project(tmp_path)
    turn_on(client)
    save(client, rows[:3])
    save(client, [rows[0], rows[2]])
    export(client, monkeypatch)
    doc = read(p)
    assert doc["keep"] == [[0.0, 5.0], [20.0, 25.0]]
    assert doc["skip"] == [[10.0, 15.0]]
    skip = next(r for r in doc["rows"] if r["label"] == "skip")
    assert (skip["candidate"], skip["rank"]) == ("h002", 2)
    # never in the sequence: no label
    assert [30.0, 35.0] not in doc["keep"] + doc["skip"]


def test_a_moment_added_back_before_the_export_is_a_keep_again(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, rows = project(tmp_path)
    turn_on(client)
    save(client, rows[:3])
    save(client, rows[:2])
    save(client, rows[:3])
    export(client, monkeypatch)
    doc = read(p)
    assert doc["keep"] == [[0.0, 5.0], [10.0, 15.0], [20.0, 25.0]]
    assert doc["skip"] == []
    assert json.loads((p / STATE_FILE).read_text(encoding="utf-8"))["removed"] == []


def test_a_range_of_the_users_own_is_a_keep_with_its_exact_span(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, rows = project(tmp_path)
    turn_on(client)
    own = {**rows[0], "id": "r1", "start": 50.25, "end": 58.5}
    save(client, [rows[0], own])
    export(client, monkeypatch)
    row = read(p)["rows"][1]
    assert row["label"] == "keep"
    assert (row["start"], row["end"]) == (50.25, 58.5)
    assert (row["candidate"], row["rank"], row["score"]) == (None, None, None)


def test_a_second_export_replaces_the_snapshot(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, rows = project(tmp_path)
    turn_on(client)
    save(client, rows[:3])
    export(client, monkeypatch)
    save(client, rows[1:3])
    export(client, monkeypatch)
    doc = read(p)
    assert doc["keep"] == [[10.0, 15.0], [20.0, 25.0]]
    assert doc["skip"] == [[0.0, 5.0]]
    assert len(doc["rows"]) == 3


def test_the_labels_are_written_with_the_atomic_helper(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, rows = project(tmp_path)
    turn_on(client)
    save(client, rows[:2])
    written: list[Path] = []
    real = cache.save_json

    def spy(f: Path, *a: Any, **k: Any) -> None:
        written.append(f)
        real(f, *a, **k)

    monkeypatch.setattr(labels.cache, "save_json", spy)
    export(client, monkeypatch)
    assert p / LABELS_FILE in written
    assert not list((p / "ui").glob("*.tmp"))


@pytest.mark.script
def test_the_benchmarks_reader_takes_the_file(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = load_script("bench")
    p, rows = project(tmp_path)
    turn_on(client)
    save(client, rows[:3])
    save(client, rows[1:3])
    export(client, monkeypatch)
    got, own_holdout = bench.load_label_file(p / LABELS_FILE)
    assert got["video"] == "clip.mp4"
    assert got["keep"] == [(10.0, 15.0), (20.0, 25.0)]
    assert got["skip"] == [(0.0, 5.0)]
    assert own_holdout is None  # the manifest's holdout is never contradicted


# --------------------------------------------------------------------------- order pairs


def test_a_moved_clip_gives_before_pairs_with_its_neighbours(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, rows = project(tmp_path)
    turn_on(client)
    a, b, c, d = rows
    save(client, [a, b, c, d])
    save(client, [a, d, b, c])  # d moved up
    export(client, monkeypatch)
    pairs = [(x["first"]["start"], x["then"]["start"]) for x in read(p)["pairs"]]
    assert pairs == [(0.0, 30.0), (30.0, 10.0)]
    assert all(x["labelled_by"] == "ui" for x in read(p)["pairs"])


def test_moved_ids_leaves_removals_and_adds_alone() -> None:
    assert labels.moved_ids(["a", "b", "c"], ["a", "c"]) == set()
    assert labels.moved_ids(["a", "b"], ["a", "x", "b"]) == set()
    assert labels.moved_ids(["a", "b", "c", "d"], ["a", "d", "b", "c"]) == {"d"}
    assert len(labels.moved_ids(["a", "b"], ["b", "a"])) == 1


# --------------------------------------------------------------------------- discarded proposals

DISCARD = "/api/projects/cli/assistant/proposals/{}/discarded"


def propose(p: Path, rows: list[dict[str, Any]], pid: str = "pr1") -> str:
    """A saved AI Chat proposal ``pid`` that would add the moment of ``rows[2]`` (with an
    add_range, a removal and a move, which add none)."""
    ops_ = [
        {"op": "add", "id": rows[2]["id"], "at": 1},
        {"op": "add_range", "source": rows[0]["source"], "start": 70.0, "end": 75.0},
        {"op": "remove", "id": rows[0]["id"]},
        {"op": "move", "id": rows[1]["id"], "to": 0},
    ]
    event = {"kind": "proposal", "id": pid, "summary": "s", "ops": ops_, "suggestions": []}
    (p / ai_store.FOLDER).mkdir(parents=True, exist_ok=True)  # as a chat turn makes it
    ai_store.add_turn(p, {"id": "t1", "events": [event]})
    return pid


def discard(client: TestClient, pid: str, **kw: Any) -> None:
    res = client.post(DISCARD.format(pid), **kw)
    assert res.status_code == 204, res.text
    assert res.content == b""


def test_a_discarded_proposals_moment_is_a_skip_at_the_export(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, rows = project(tmp_path)
    turn_on(client)
    save(client, rows[:2])
    discard(client, propose(p, rows))
    state = json.loads((p / STATE_FILE).read_text(encoding="utf-8"))
    assert state["rejected"] == [rows[2]["id"]]  # the add's moment only
    save(client, rows[:2])  # a later save keeps the record
    export(client, monkeypatch)
    doc = read(p)
    assert doc["keep"] == [[0.0, 5.0], [10.0, 15.0]]  # its remove and move were not applied
    assert doc["skip"] == [[20.0, 25.0]]
    skip = next(r for r in doc["rows"] if r["label"] == "skip")
    assert (skip["why"], skip["candidate"]) == ("rejected", "h003")


def test_a_rejected_moment_the_user_adds_before_the_export_is_a_keep(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, rows = project(tmp_path)
    turn_on(client)
    save(client, rows[:2])
    discard(client, propose(p, rows))
    save(client, rows[:3])
    export(client, monkeypatch)
    doc = read(p)
    assert doc["keep"] == [[0.0, 5.0], [10.0, 15.0], [20.0, 25.0]]
    assert doc["skip"] == []


def test_a_moment_removed_and_rejected_is_one_skip(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, rows = project(tmp_path)
    turn_on(client)
    save(client, rows[:3])
    save(client, rows[:2])
    discard(client, propose(p, rows))
    export(client, monkeypatch)
    skips = [r for r in read(p)["rows"] if r["label"] == "skip"]
    assert [(r["start"], r["why"]) for r in skips] == [(20.0, "removed")]


def test_a_discard_is_idempotent(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, rows = project(tmp_path)
    turn_on(client)
    save(client, rows[:2])
    pid = propose(p, rows)
    discard(client, pid)
    first = (p / STATE_FILE).read_bytes()
    discard(client, pid)
    assert (p / STATE_FILE).read_bytes() == first
    export(client, monkeypatch)
    assert read(p)["skip"] == [[20.0, 25.0]]


def test_off_a_discard_answers_the_same_and_writes_nothing(
    client: TestClient, tmp_path: Path
) -> None:
    p, rows = project(tmp_path)
    pid = propose(p, rows)
    before = sorted(f.relative_to(p) for f in p.rglob("*"))
    discard(client, pid)
    assert sorted(f.relative_to(p) for f in p.rglob("*")) == before
    assert not (p / STATE_FILE).exists()


def test_a_discard_of_an_applied_or_unknown_proposal_records_nothing(
    client: TestClient, tmp_path: Path
) -> None:
    p, rows = project(tmp_path)
    turn_on(client)
    pid = propose(p, rows)
    ai_store.add_applied(p, {"id": "a1", "proposal": pid, "summary": "s"})
    discard(client, pid)  # its card's Discard after Apply: the moments are in the sequence
    discard(client, "nosuch")
    discard(client, "revert-a1")  # a revert's preview is no proposal of the chat
    assert not (p / STATE_FILE).exists()


def test_the_discard_route_has_the_apply_routes_protections(
    client: TestClient, home: Path, tmp_path: Path
) -> None:
    p, rows = project(tmp_path)
    turn_on(client)
    url = DISCARD.format(propose(p, rows))
    res = client.post(url, headers={"Origin": "http://example.com"})
    assert res.status_code == 403  # another site's page
    token = client.headers.pop("X-Cutpoint-Token")
    assert client.post(url, params={"t": token}).status_code == 403  # the header only
    client.headers["X-Cutpoint-Token"] = token
    assert client.post(DISCARD.format("x").replace("/cli/", "/nosuch/")).status_code == 404
    assert not (p / STATE_FILE).exists()
    set_config(home, ui_labels=True, vision="yes")  # a config.json get_config rejects
    assert client.post(url).status_code == 409
    assert not (p / STATE_FILE).exists()


# --------------------------------------------------------------------------- the pure parts


def test_a_tightened_piece_keeps_its_moment_and_is_no_removal() -> None:
    src = "/footage/clip.mp4"
    hl = {"candidates": [{"id": "h001", "source": src, "start": 0.0, "end": 20.0, "score": 5}]}
    whole = {"id": moment_id(src, 0.0, 20.0), "source": src, "start": 0.0, "end": 20.0}
    piece = {"id": "p1", "source": src, "start": 2.0, "end": 8.0, "piece_of": whole["id"]}
    state = labels.track(None, [whole], [piece])
    assert state["removed"] == []
    doc = labels.document([piece], hl, state, exported_at="t", version="v")
    assert [(r["label"], r["candidate"], r["start"]) for r in doc["rows"]] == [
        ("keep", "h001", 2.0)
    ]


def test_several_videos_give_rows_only_and_a_visual_moment_has_no_rank() -> None:
    hl = {
        "candidates": [
            {"id": "h001", "source": "/f/a.mp4", "start": 0.0, "end": 5.0, "score": 9},
            {"id": "v001", "source": "/f/b.mp4", "start": 0.0, "end": 5.0, "score": 99,
             "pool": "visual"},
        ]
    }  # fmt: skip
    segs = [
        {"id": moment_id(c["source"], 0.0, 5.0), "source": c["source"], "start": 0.0, "end": 5.0}
        for c in hl["candidates"]
    ]
    doc = labels.document(segs, hl, None, exported_at="t", version="v")
    assert "video" not in doc and "keep" not in doc  # one label file per video: see the PR
    assert [(r["video"], r["rank"]) for r in doc["rows"]] == [("a.mp4", 1), ("b.mp4", None)]


# --------------------------------------------------------------------------- privacy


def test_the_labels_module_makes_no_network_call_and_the_assistant_never_reads_it() -> None:
    tree = ast.parse(Path(labels.__file__).read_text(encoding="utf-8"))
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    net = ("requests", "httpx", "urllib", "http", "socket", "aiohttp", "cutpoint.assistant")
    assert not [m for m in names if m.split(".")[0] in net or m.startswith(net[-1])]
    assistant = Path(ui.__file__).parents[1] / "assistant"
    for f in assistant.rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        for name in ("labels.json", "labels-state", "ui.labels", "ui_labels"):
            assert name not in text, f"{f.name} names {name}"
