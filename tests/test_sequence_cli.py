"""``cutpoint sequence show | apply`` (#1384): the AI Chat's ops on a project's sequence
(``ui/review.json``) from the command line.

The project, its moments and the sources (empty files) are invented. The real
:class:`edges.EdgePlanner` runs with its probe failing (no media: the rows keep their raw
ranges); :class:`TailPlanner` stands in where a test needs planned edges.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from conftest import run_json, write
from cutpoint import cli, sequence
from cutpoint.assistant import edges, ops
from cutpoint.clips import load_segments
from cutpoint.segments import check_segments, moment_id

KEYS = {
    "sequence", "dry_run", "base_key_before", "base_key", "rows", "diff", "length_before",
    "length", "adjustments", "line", "notes", "removed",
}  # fmt: skip


class TailPlanner:
    """Plans each row that is not exact 1 s longer at its end (a smart tail); nothing protected."""

    def __init__(self, project: Path, resolve: Any = None) -> None:
        self.project = project

    def plan(self, rows, **_kw):
        return {r["id"]: (r["start"], r["end"] + (0 if r.get("exact") else 1.0)) for r in rows}

    def sounds(self, _source=None):
        return []

    def protected(self, source: str) -> list:
        return []

    def words(self, source: str) -> list:
        return []

    def phrase_end(self, source: str, t: float) -> float:
        return t


@pytest.fixture(autouse=True)
def no_media(monkeypatch: pytest.MonkeyPatch) -> None:
    def unreadable(path):
        raise OSError(f"no media in tests: {path}")

    monkeypatch.setattr(edges, "probe", unreadable)


def test_a_duration_that_cannot_be_read_is_none_and_an_unexpected_error_is_warned(
    monkeypatch, caplog
):
    """#1480: an unreadable source (OSError) has no duration quietly; a bug is a WARNING."""
    for err, warned in [(OSError("gone"), []), (KeyError("format"), ["Unexpected error"])]:

        def probe(path, err=err):
            raise err

        monkeypatch.setattr(sequence, "probe", probe)
        caplog.clear()
        with caplog.at_level("WARNING", logger="cutpoint"):
            assert sequence._duration("v/a.mp4") is None
        assert [r.getMessage()[:16] for r in caplog.records] == [w[:16] for w in warned]


@pytest.fixture
def project(home: Path, tmp_path: Path) -> Path:
    """Project ``p``: three moments over two sources, h002 and h003 in the sequence, a target
    length, a join and a key of the page's own."""
    a, b = write(tmp_path / "v" / "a.mp4"), write(tmp_path / "v" / "b.mp4")
    a, b = str(a), str(b)
    p = home / "projects" / "p"
    hl = {
        "sources": [{"path": a, "duration": 100.0}, {"path": b, "duration": 30.0}],
        "candidates": [
            {"id": "h001", "source": a, "start": 10.0, "end": 20.0, "score": 90, "label": "one"},
            {"id": "h002", "source": a, "start": 40.0, "end": 50.0, "score": 70, "label": "two"},
            {"id": "h003", "source": b, "start": 5.0, "end": 9.0, "score": 60, "label": "three"},
        ],
    }
    write(p / "highlights.json", json.dumps(hl))
    segments = [
        {"id": moment_id(a, 40.0, 50.0), "source": a, "start": 40.0, "end": 50.0, "label": "two"},
        {"id": moment_id(b, 5.0, 9.0), "source": b, "start": 5.0, "end": 9.0, "label": "three"},
    ]
    joins = [{"a": segments[0]["id"], "b": segments[1]["id"], "transition": "fade"}]
    review = {"segments": segments, "updated": "x", "target": 60, "joins": joins, "own": 1}
    write(p / "ui" / "review.json", json.dumps(review))
    return p


def review(p: Path) -> dict:
    return json.loads((p / "ui" / "review.json").read_text(encoding="utf-8"))


def ops_file(tmp_path: Path, items: Any) -> str:
    return str(write(tmp_path / "ops.json", json.dumps(items)))


def test_show_gives_each_clip_its_planned_range_and_edit_time(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(edges, "EdgePlanner", TailPlanner)
    code, doc = run_json(capsys, ["sequence", "show", "p"])
    assert code == 0 and doc["command"] == "sequence show" and doc["project"] == str(project)
    out = doc["outputs"]
    rows = out["rows"]
    assert [(r["pos"], r["cli_id"]) for r in rows] == [(1, "h002"), (2, "h003")]
    assert [(r["planned_end"], r["len"]) for r in rows] == [(51.0, 11.0), (10.0, 5.0)]
    assert [(r["edit_from"], r["edit_to"]) for r in rows] == [(0.0, 11.0), (11.0, 16.0)]
    assert out["length"] == 16.0 and out["sequence"] == str(project / "ui" / "review.json")
    hl = json.loads((project / "highlights.json").read_text(encoding="utf-8"))
    assert out["base_key"] == ops.base_key(review(project)["segments"], hl)  # the page's key

    assert cli.main(["sequence", "show", "p"]) == 0  # text: a row per clip and the total
    text = capsys.readouterr().out
    assert "h002" in text and "h003" in text and "16.0 s planned" in text


def test_apply_takes_cli_and_span_ids_and_keeps_the_review_s_other_keys(
    project: Path, tmp_path: Path, capsys
) -> None:
    span = review(project)["segments"][1]["id"]  # h003's span id
    items = [
        {"op": "add", "id": "h001", "at": 1},
        {"op": "remove", "id": span},
        {"op": "trim", "id": "h002", "end": 48.0},
    ]
    code, doc = run_json(capsys, ["sequence", "apply", "p", ops_file(tmp_path, items)])
    assert code == 0 and doc["ok"] and doc["command"] == "sequence apply"
    out = doc["outputs"]
    assert set(out) == KEYS and out["dry_run"] is False
    assert [r["cli_id"] for r in out["rows"]] == ["h001", "h002"]
    assert out["removed"] == [span]
    assert (out["length_before"], out["length"]) == (14.0, 18.0)
    assert out["line"] == "1 added, 1 removed, 1 shortened; 14.0 s -> 18.0 s"
    saved = review(project)
    assert [(s["start"], s["end"]) for s in saved["segments"]] == [(10.0, 20.0), (40.0, 48.0)]
    assert saved["target"] == 60 and saved["own"] == 1 and len(saved["joins"]) == 1
    assert saved["updated"] != "x"
    code, shown = run_json(capsys, ["sequence", "show", "p"])
    assert shown["outputs"]["base_key"] == out["base_key"] != out["base_key_before"]


def test_cut_range_cuts_edit_time_through_the_planner(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(edges, "EdgePlanner", TailPlanner)
    items = [{"op": "cut_range", "edit_from": 2.0, "edit_to": 6.0}]
    code, doc = run_json(capsys, ["sequence", "apply", "p", ops_file(tmp_path, items)])
    assert code == 0, doc["error"]
    out = doc["outputs"]
    assert out["length_before"] == 16.0 and out["length"] == pytest.approx(12.0, abs=0.5)
    assert out["adjustments"]  # the cut's line for the user
    assert len(review(project)["segments"]) == 3  # the first clip split around the cut


def test_fit_to_fits_the_whole_edit_through_the_planner(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """#1370: ``fit_to`` works through ``sequence apply`` as in the AI Chat."""
    monkeypatch.setattr(edges, "EdgePlanner", TailPlanner)
    items = [{"op": "fit_to", "seconds": 12}]
    code, doc = run_json(capsys, ["sequence", "apply", "p", ops_file(tmp_path, items)])
    assert code == 0, doc["error"]
    out = doc["outputs"]
    assert out["length_before"] == 16.0 and 11.5 <= out["length"] <= 12.05
    assert out["adjustments"][0].startswith("Fit the edit to 12 s: ")


class WordsPlanner(TailPlanner):
    """:class:`TailPlanner` with invented words: a 1.5 s pause after 41.5 s and a 3 s pause
    after 43.5 s in h002."""

    def words(self, source: str) -> list:
        if not source.endswith("a.mp4"):
            return []
        return [{"word": "w", "start": s, "end": s + 0.5} for s in (41.0, 43.0, 46.5, 47.5)]


def test_tighten_cuts_the_dead_air_of_a_clip_into_exact_pieces_by_default(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(edges, "EdgePlanner", WordsPlanner)
    items = [{"op": "tighten", "ids": ["h002", "h003"]}]
    code, doc = run_json(capsys, ["sequence", "apply", "p", ops_file(tmp_path, items)])
    assert code == 0, doc["error"]
    out = doc["outputs"]
    # dead air (#1711): 43.5-46.5 keeps a 1 s beat, 2 s go; the 1.5 s pause stays; the pieces
    # are exact at h002's planned edges (40-51)
    assert (out["length_before"], out["length"]) == (16.0, 14.0)
    assert out["adjustments"] == [
        "Tightened 1 clip: cut 1 dead-air pause over 2 s, 2 s in all, leaving 2 pieces "
        "(shortest 4.4 s), each joined by a hard cut; 1 clip has no transcript, left as it was."
    ]
    saved = review(project)["segments"]
    assert [(s["start"], s["end"], s.get("exact")) for s in saved[:2]] == [
        (40.0, pytest.approx(44.35), True),
        (pytest.approx(46.35), 51.0, True),
    ]
    assert saved[0]["label"] == saved[1]["label"] == "two" and len(saved) == 3


class SentencePlanner(TailPlanner):
    """:class:`TailPlanner` that keeps a sticky end where it is, with invented words in h002: a
    sentence ends at 50.0 s and h002's planned end (51.0) is inside the next one's word."""

    def plan(self, rows, **_kw):
        tail = {r["id"]: not r.get("exact") and r.get("sticky_end") is not True for r in rows}
        return {r["id"]: (r["start"], r["end"] + (1.0 if tail[r["id"]] else 0)) for r in rows}

    def words(self, source: str) -> list:
        if not source.endswith("a.mp4"):
            return []
        said = [(49.0, 49.5, "It's"), (49.6, 50.0, "done."), (50.3, 51.2, "And"), (51.3, 52, "x")]
        return [{"word": w, "start": s, "end": e} for s, e, w in said]


def test_snap_moves_a_planned_end_to_a_sentence_end_as_a_sticky_edge(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(edges, "EdgePlanner", SentencePlanner)
    argv = ["sequence", "apply", "p", ops_file(tmp_path, [{"op": "snap"}])]
    before = (project / "ui" / "review.json").read_bytes()
    code, doc = run_json(capsys, [*argv, "--base", "0123456789abcdef"])
    assert code == 1 and doc["error"]["code"] == "stale"  # the base check comes first, as before
    code, doc = run_json(capsys, [*argv, "--dry-run"])
    assert code == 0, doc["error"]
    assert (project / "ui" / "review.json").read_bytes() == before
    code, doc = run_json(capsys, argv)
    assert code == 0, doc["error"]
    out = doc["outputs"]
    # 51.0 goes back to half the 0.3 s pause after "done." (50.15); the start (40.0) is in the
    # silence before the first word, so already at one
    assert out["adjustments"] == [
        "Snapped 1 cut to a sentence end: 1 clip end (1 earlier), moved 0.9 s; 1 already landed "
        "on one; 1 clip without a transcript left as it is."
    ]
    # shorter as exported (51.0 -> 50.15), though its raw end grew (50.0 -> 50.15)
    assert out["line"] == "1 shortened; 16.0 s -> 15.2 s"
    _, shown = run_json(capsys, ["sequence", "show", "p"])
    first = shown["outputs"]["rows"][0]
    assert (first["end"], first["planned_end"], first["sticky_end"]) == (50.15, 50.15, True)
    assert first["sticky_start"] is False
    code, doc = run_json(capsys, argv)  # again: nothing left to move
    assert code == 1 and doc["error"]["code"] == "bad_args"
    assert "every cut of the clips already lands at a sentence end" in doc["error"]["message"]


@pytest.mark.parametrize(
    ("ops_", "says"),
    [
        # the end's sentence end is 0.85 s away
        ([{"op": "snap", "max_move": 0.5}], "op 1 (snap): no sentence end within 0.5 s"),
        # the start already lands at one, and the end is left alone
        ([{"op": "snap", "edges": "start"}], "op 1 (snap): every cut of the clips already"),
        # two snaps stay two: the second finds nothing left to move
        ([{"op": "snap"}, {"op": "snap"}], "op 2 (snap): every cut of the clips already"),
    ],
)
def test_sequence_apply_keeps_each_snap_and_its_fields(
    ops_: list[dict[str, Any]],
    says: str,
    project: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    """#2173: the chat's snap drops its other fields and makes several one (the model's ops
    only, proposing._model_snaps); sequence apply keeps each snap as written."""
    monkeypatch.setattr(edges, "EdgePlanner", SentencePlanner)
    before = (project / "ui" / "review.json").read_bytes()
    code, doc = run_json(capsys, ["sequence", "apply", "p", ops_file(tmp_path, ops_)])
    assert code == 1 and doc["error"]["code"] == "bad_args", doc
    assert says in doc["error"]["message"], doc["error"]["message"]
    assert (project / "ui" / "review.json").read_bytes() == before


def test_sequence_apply_refuses_a_start_moved_far_earlier_and_says_the_way_to_shorten(
    project: Path, tmp_path: Path, capsys
) -> None:
    """The cap's text names the direction (a negative start_delta lengthens), also for a CLI
    user's ops file."""
    before = (project / "ui" / "review.json").read_bytes()
    items = [{"op": "trim", "id": "h002", "start_delta": -30}]
    code, doc = run_json(capsys, ["sequence", "apply", "p", ops_file(tmp_path, items)])
    assert code == 1 and doc["error"]["code"] == "bad_args", doc
    message = doc["error"]["message"]
    assert "op 1 (trim h002): the start would move 30 s earlier (a longer clip)" in message
    assert "give a later start or a positive start_delta, or use shorten" in message
    assert (project / "ui" / "review.json").read_bytes() == before


def test_dry_run_writes_nothing(project: Path, tmp_path: Path, capsys) -> None:
    before = (project / "ui" / "review.json").read_bytes()
    argv = ["sequence", "apply", "p", ops_file(tmp_path, [{"op": "move", "id": "h003", "to": 1}])]
    code, doc = run_json(capsys, [*argv, "--dry-run"])
    assert code == 0 and doc["outputs"]["dry_run"] is True
    assert [r["cli_id"] for r in doc["outputs"]["rows"]] == ["h003", "h002"]
    assert (project / "ui" / "review.json").read_bytes() == before


@pytest.mark.parametrize(
    ("items", "says"),
    [
        ([{"op": "color", "mode": "auto"}], "op 1 (color)"),
        (
            [
                {"op": "remove", "id": "h002"},
                {"op": "set_output", "loudnorm": False, "vertical": True},
            ],
            "op 2 (set_output): export settings are flags of clips and assemble, not the sequence; "
            "use assemble <project> --sequence --vertical without --loudnorm instead",
        ),
        (
            [{"op": "set_output", "smart_tail": False, "speech_aware": True}],
            "use clips or assemble <project> --sequence --no-smart-tail --speech-aware instead",
        ),
        ([{"op": "set_output", "transition": "wipe"}], "transition must be cut or fade"),
        ([{"op": "remove", "id": "h002"}, {"op": "move", "id": "h009", "to": 1}], "op 2"),
        ("[{not json", "not valid JSON"),
    ],
)
def test_a_wrong_op_is_bad_args_and_changes_nothing(
    project: Path, tmp_path: Path, capsys, items: Any, says: str
) -> None:
    before = (project / "ui" / "review.json").read_bytes()
    path = write(tmp_path / "ops.json", items if isinstance(items, str) else json.dumps(items))
    code, doc = run_json(capsys, ["sequence", "apply", "p", str(path)])
    assert code == 1 and doc["error"]["code"] == "bad_args" and says in doc["error"]["message"]
    assert (project / "ui" / "review.json").read_bytes() == before


def test_a_stale_base_writes_nothing(project: Path, tmp_path: Path, capsys) -> None:
    before = (project / "ui" / "review.json").read_bytes()
    argv = ["sequence", "apply", "p", ops_file(tmp_path, [{"op": "remove", "id": "h002"}])]
    code, doc = run_json(capsys, [*argv, "--base", "0123456789abcdef"])
    assert code == 1 and doc["error"]["code"] == "stale"
    assert (project / "ui" / "review.json").read_bytes() == before
    _, shown = run_json(capsys, ["sequence", "show", "p"])
    code, doc = run_json(capsys, [*argv, "--base", shown["outputs"]["base_key"]])
    assert code == 0 and len(review(project)["segments"]) == 1


def test_an_unreadable_review_is_never_written_over(project: Path, tmp_path: Path, capsys) -> None:
    (project / "ui" / "review.json").write_text("{broken", encoding="utf-8")
    argv = ["sequence", "apply", "p", ops_file(tmp_path, [{"op": "add", "id": "h001"}])]
    code, doc = run_json(capsys, argv)
    assert code == 1 and "ui/review.json" in doc["error"]["message"]
    assert (project / "ui" / "review.json").read_text(encoding="utf-8") == "{broken"


def test_out_writes_a_segments_file_clips_reads(project: Path, tmp_path: Path, capsys) -> None:
    before = (project / "ui" / "review.json").read_bytes()
    target = tmp_path / "picks.json"
    argv = ["sequence", "apply", "p", ops_file(tmp_path, [{"op": "add", "id": "h001"}])]
    code, doc = run_json(capsys, [*argv, "--out", str(target)])
    assert code == 0 and doc["outputs"]["sequence"] == str(target)
    rows = json.loads(target.read_text(encoding="utf-8"))
    sources = {r["source"] for r in rows}
    assert check_segments(rows, has_source=sources.__contains__, duration=lambda _s: 100.0,
                          fail=lambda *a, **k: AssertionError(a)) == rows  # fmt: skip
    assert [(m["start"], m["end"]) for m in load_segments(target)] == [
        (40.0, 50.0), (5.0, 9.0), (10.0, 20.0),
    ]  # fmt: skip
    assert (project / "ui" / "review.json").read_bytes() == before
    code, doc = run_json(capsys, [*argv, "--out", str(target)])  # never over a file
    assert code == 1 and doc["error"]["code"] == "output_not_empty"


def test_out_in_a_missing_folder_is_not_found_and_creates_nothing(
    project: Path, tmp_path: Path, capsys
) -> None:
    target = tmp_path / "nope" / "picks.json"
    argv = ["sequence", "apply", "p", ops_file(tmp_path, [{"op": "add", "id": "h001"}])]
    code, doc = run_json(capsys, [*argv, "--out", str(target)])
    assert code == 1 and doc["error"]["code"] == "not_found"
    assert f"folder {target.parent} not found" in doc["error"]["message"]
    assert ".tmp" not in doc["error"]["message"] and not target.parent.exists()


def test_add_range_takes_a_source_file_name_as_an_exact_row(
    project: Path, tmp_path: Path, capsys
) -> None:
    op = {"op": "add_range", "file": "a.mp4", "start": 1, "end": 5}
    code, _doc = run_json(capsys, ["sequence", "apply", "p", ops_file(tmp_path, [op])])
    assert code == 0
    row = review(project)["segments"][-1]
    assert row["id"].startswith("r") and row["exact"] is True
    assert Path(row["source"]).name == "a.mp4" and (row["start"], row["end"]) == (1, 5)


def test_add_range_of_an_unknown_file_is_bad_args(project: Path, tmp_path: Path, capsys) -> None:
    before = (project / "ui" / "review.json").read_bytes()
    op = {"op": "add_range", "file": "nothing.mp4", "start": 1, "end": 5}
    code, doc = run_json(capsys, ["sequence", "apply", "p", ops_file(tmp_path, [op])])
    assert code == 1 and doc["error"]["code"] == "bad_args"
    assert (project / "ui" / "review.json").read_bytes() == before


def test_without_a_project_or_its_analysis_is_not_found(home: Path, capsys) -> None:
    code, doc = run_json(capsys, ["sequence", "show", "nothing"])
    assert code == 1 and doc["error"]["code"] == "not_found"
    (home / "projects" / "bare").mkdir(parents=True)
    code, doc = run_json(capsys, ["sequence", "show", "bare"])
    assert code == 1 and doc["error"]["code"] == "not_found"


def test_a_project_without_a_review_has_an_empty_sequence(project: Path, capsys) -> None:
    (project / "ui" / "review.json").unlink()
    code, doc = run_json(capsys, ["sequence", "show", "p"])
    assert code == 0 and doc["outputs"]["rows"] == [] and doc["outputs"]["length"] == 0.0


@pytest.mark.slow
def test_the_sequence_command_does_not_load_fastapi() -> None:
    """Owner decision on #1384: the CLI reads the moments without the ``cutpoint ui`` stack."""
    code = "import sys, cutpoint.sequence; print('fastapi' in sys.modules)"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "False"


def test_text_output_to_a_cp1252_stdout_escapes_a_label_it_cannot_encode(
    project: Path, tmp_path: Path
) -> None:
    """#1745: a redirected Windows stdout (cp1252) failed on a Japanese label after the save."""
    hl_file = project / "highlights.json"
    hl = json.loads(hl_file.read_text(encoding="utf-8"))
    hl["candidates"][0]["label"] = "東京の夜"
    hl_file.write_text(json.dumps(hl, ensure_ascii=False), encoding="utf-8")
    ops_path = ops_file(tmp_path, [{"op": "add", "id": "h001", "at": 1}])
    env = {
        **os.environ,
        "PYTHONIOENCODING": "cp1252",
        "PYTHONPATH": str(Path(cli.__file__).parents[1]),
        "CUTPOINT_HOME": str(project.parents[1]),
    }
    argv = [sys.executable, "-m", "cutpoint", "sequence", "apply", "p", ops_path]
    proc = subprocess.run(argv, capture_output=True, env=env, check=False)
    assert proc.returncode == 0, proc.stderr.decode("ascii", "replace")
    assert b"\\u6771" in proc.stdout
    assert [s["start"] for s in review(project)["segments"]] == [10.0, 40.0, 5.0]
