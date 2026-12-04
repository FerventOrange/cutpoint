"""``clips --sequence`` and ``assemble <project> --sequence`` (#1384): the project's sequence
(``ui/review.json``) exported as ``cutpoint ui`` exports it, at the edges ``sequence show`` plans.

The project, its moments and sources are invented; the export is stubbed except in the one
test that cuts a generated video.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from conftest import needs_ffmpeg, run_json, write
from cutpoint import assemble, clips, jsonout, sequence, sources
from cutpoint.assistant import edges
from cutpoint.ffmpeg_utils import probe
from cutpoint.segments import moment_id


def _words(_src, _lang=None):
    return [{"word": f"w{n}", "start": n * 0.5, "end": n * 0.5 + 0.4} for n in range(20)]


def _project(home: Path, source: str, rows: list[tuple[float, float, bool]]) -> Path:
    """Project ``p`` of a 10 s ``source`` whose sequence is ``rows`` (start, end, exact), the
    first two joined with a fade."""
    p = home / "projects" / "p"
    cands = [{"id": "h001", "source": source, "start": 1.0, "end": 3.0, "score": 90, "label": "a"}]
    hl = {"style": "action", "sources": [{"path": source, "duration": 10.0}], "candidates": cands}
    write(p / "highlights.json", json.dumps(hl))
    segs = [
        {"id": moment_id(source, s, e), "source": source, "start": s, "end": e, "label": f"m{n}"}
        | ({"exact": True} if exact else {})
        for n, (s, e, exact) in enumerate(rows, 1)
    ]
    joins = [{"a": segs[0]["id"], "b": segs[1]["id"], "transition": "fade"}]
    write(p / "ui" / "review.json", json.dumps({"segments": segs, "joins": joins}))
    return p


@pytest.fixture
def project(home: Path, tmp_path: Path) -> Path:
    source = str(write(tmp_path / "v" / "a.mp4"))
    return _project(home, source, [(6.0, 7.3, True), (1.0, 2.2, False)])


def _segments(p: Path) -> list[dict[str, Any]]:
    return json.loads((p / "ui" / "review.json").read_text(encoding="utf-8"))["segments"]


@pytest.fixture
def exported(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The calls of ``clips``' export (selection and options), nothing exported."""
    calls: list[dict[str, Any]] = []

    def export(project, *, selection, options, out_dir=None, force=False):
        calls.append({"selection": selection, "options": options})
        return project / "clips"

    monkeypatch.setattr(clips, "export_clips", export)
    return calls


def test_clips_sequence_exports_the_rows_in_order_with_the_planner_s_settings(
    project: Path, exported: list, capsys
) -> None:
    code, doc = run_json(capsys, ["clips", "p", "--sequence"])
    assert code == 0 and doc["ok"] and doc["project"] == str(project)
    [call] = exported
    assert call["selection"].segments == _segments(project)  # in order, exact kept
    opts = call["options"]  # cutpoint ui's clips job: tails and speech on, the rest default
    assert (opts.smart_tail_on, opts.speech_aware, opts.event_tails) == (True, True, None)
    assert not opts.extend.active


def test_no_smart_tail_and_no_speech_aware_win_on_every_row(project: Path, exported: list) -> None:
    from cutpoint import cli  # noqa: PLC0415

    assert cli.main(["clips", "p", "--sequence", "--no-smart-tail", "--no-speech-aware"]) == 0
    [call] = exported
    rows = call["selection"].segments
    assert all(r["smart_tail"] is False and r["speech_aware"] is False for r in rows)
    assert (call["options"].smart_tail_on, call["options"].speech_aware) == (False, False)


@pytest.mark.parametrize("cmd", ["clips", "assemble"])
@pytest.mark.parametrize("other", [["--segments", "x.json"], ["--top", "2"], ["--ids", "h001"]])
def test_sequence_goes_with_no_other_selection(project: Path, capsys, cmd, other) -> None:
    from cutpoint import cli  # noqa: PLC0415

    with pytest.raises(SystemExit) as exc:
        cli.main([cmd, "p", "--sequence", *other])
    assert exc.value.code == 2 and "not allowed with argument" in capsys.readouterr().err


@pytest.mark.parametrize("cmd", ["clips", "assemble"])
@pytest.mark.parametrize(
    ("review", "code", "says"),
    [
        (None, "not_found", "review.json not found"),
        ({"segments": []}, "error", "has no clips"),
        ("{broken", "error", "fix or delete ui/review.json"),
    ],
)
def test_no_sequence_to_export_is_an_error_naming_where_to_make_one(
    project: Path, exported: list, capsys, cmd, review, code, says
) -> None:
    file = project / "ui" / "review.json"
    if review is None:
        file.unlink()
    else:
        file.write_text(review if isinstance(review, str) else json.dumps(review), "utf-8")
    before = file.read_bytes() if file.exists() else None
    got, doc = run_json(capsys, [cmd, "p", "--sequence"])
    assert got == 1 and doc["error"]["code"] == code and says in doc["error"]["message"]
    if review is not None and not isinstance(review, str):
        assert "cutpoint sequence" in doc["error"]["message"]
    assert (file.read_bytes() if file.exists() else None) == before and not exported


def _fake_export(project, *, selection, options, out_dir, temporary=False, force=False):
    """Writes empty clips and the manifest ``export_clips`` would, ids from the rows."""
    entries = []
    for n, row in enumerate(selection.segments, 1):
        name = f"{n:03d}_{row['label']}.mp4"
        write(out_dir / name, b"")
        entries.append({"file": name, "id": row["id"]})
    write(out_dir / "manifest.json", json.dumps({"clips": entries}))
    return out_dir


@pytest.mark.parametrize("given", [[], ["--transition", "fade"], ["--joins", "j.json"]])
def test_assemble_sequence_uses_the_saved_joins_unless_joins_is_given(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys, given: list[str]
) -> None:
    joined = []
    monkeypatch.setattr(assemble, "export_clips", _fake_export)
    monkeypatch.setattr(assemble, "assemble", lambda d, out, join: joined.append(join) or out)
    mine = [{"from": "001_m1.mp4", "to": "002_m2.mp4", "transition": "cut"}]
    write(project / "j.json", json.dumps({"joins": mine}))
    given = [str(project / "j.json") if a == "j.json" else a for a in given]
    code, doc = run_json(capsys, ["assemble", "p", "--sequence", *given])
    assert code == 0, doc["error"]
    [join] = joined
    saved = [{"from": "001_m1.mp4", "to": "002_m2.mp4", "transition": "fade"}]
    assert join.joins == (mine if "--joins" in given else saved)
    assert join.transition == ("fade" if "fade" in given else "cut")  # the other joins'


def test_saved_joins_of_clips_not_next_to_each_other_are_left_out(project: Path) -> None:
    state = sequence.load(project)
    a, b = (s["id"] for s in state.segments)
    files = [{"id": b, "label": "x"}, {"id": a, "label": "y"}]  # the pair reversed
    out = _fake_export(project, selection=clips.Selection(segments=files), options=None,
                       out_dir=project / "c")  # fmt: skip
    assert assemble.sequence_joins(out, sequence.joins(state)) == []


@needs_ffmpeg
def test_the_exported_edges_are_those_the_sequence_plans(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(sources, "source_words", _words)
    # an exact row cut hard, and a row ending mid-word that the export moves
    p = _project(home, str(video), [(6.0, 7.3, True), (1.0, 2.2, False)])
    code, doc = run_json(capsys, ["clips", "p", "--sequence"])
    assert code == 0, doc["error"]
    manifest = json.loads((p / "clips" / "manifest.json").read_text(encoding="utf-8"))
    got = {c["id"]: (c["start"], c["end"]) for c in manifest["clips"]}
    rows = _segments(p)
    planned = edges.EdgePlanner(p).plan(rows)
    assert set(got) == set(planned)
    for rid, edge in planned.items():
        assert got[rid] == pytest.approx(edge, abs=0.01)
    assert got[rows[0]["id"]] == pytest.approx((6.0, 7.3), abs=0.01)  # exact: its own edges
    assert got[rows[1]["id"]] != pytest.approx((1.0, 2.2), abs=0.01)  # moved by the plan


@needs_ffmpeg
@pytest.mark.parametrize("off", [[], ["--no-smart-tail", "--no-speech-aware"]])
def test_a_plain_row_inside_an_exact_row_is_left_out_of_the_export(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys, off: list[str]
) -> None:
    """#1427's repro: p 6.39-7.33 inside the exact w 5.03-8.44 played 0.94 s twice. The export
    leaves p out with a nested_clip_dropped warning naming both clips, and the final is w
    alone, the length ``sequence show`` plans."""
    said = [(1.0, 1.5), (1.6, 2.0), (5.0, 5.5), (5.6, 6.0), (7.1, 7.6)]
    monkeypatch.setattr(
        sources, "source_words", lambda _s, _l=None: [
            {"word": "w", "start": a, "end": b} for a, b in said
        ],
    )  # fmt: skip
    p = _project(home, str(video), [(5.03, 8.44, True), (6.39, 7.33, False)])
    w, q = (r["id"] for r in _segments(p))
    code, doc = run_json(capsys, ["clips", "p", "--sequence", *off])
    assert code == 0, doc["error"]
    [warn] = [x for x in doc["warnings"] if x["code"] == "nested_clip_dropped"]
    assert warn["message"].endswith("inside an exact clip of the same source and were left out: "
                                    "002_m2.mp4")  # fmt: skip
    manifest = json.loads((p / "clips" / "manifest.json").read_text(encoding="utf-8"))
    got = {c["id"]: (c["start"], c["end"]) for c in manifest["clips"]}
    assert set(got) == {w} and got[w] == pytest.approx((5.03, 8.44), abs=0.01)
    assert q not in got
    code, doc = run_json(capsys, ["assemble", "p", "--sequence", *off])
    assert code == 0, doc["error"]
    final = probe(p / "final.mp4").duration
    assert final == pytest.approx(3.41, abs=0.1)  # main: 3.41 + 0.94
    if not off:  # the planner sequence show uses: the same length, p at zero
        code, doc = run_json(capsys, ["sequence", "show", "p"])
        assert code == 0, doc["error"]
        assert doc["outputs"]["length"] == pytest.approx(final, abs=0.1)


@needs_ffmpeg
@pytest.mark.parametrize("off", [[], ["--no-smart-tail", "--no-speech-aware"]])
def test_a_plain_row_inside_a_plain_row_is_left_out_of_the_export(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys, off: list[str]
) -> None:
    """#1435's repro: plain rows o 2-8 and i 3-5; with Speech-aware cuts off i was exported
    and 2 s played twice. Both settings leave i out with a nested_clip_dropped warning."""
    monkeypatch.setattr(sources, "source_words", lambda _s, _l=None: [])
    p = _project(home, str(video), [(2.0, 8.0, False), (3.0, 5.0, False)])
    o, _ = (r["id"] for r in _segments(p))
    code, doc = run_json(capsys, ["clips", "p", "--sequence", *off])
    assert code == 0, doc["error"]
    [warn] = [x for x in doc["warnings"] if x["code"] == "nested_clip_dropped"]
    assert warn["message"].endswith("inside a longer clip of the same source and were left out: "
                                    "002_m2.mp4")  # fmt: skip
    manifest = json.loads((p / "clips" / "manifest.json").read_text(encoding="utf-8"))
    assert [c["id"] for c in manifest["clips"]] == [o]
    if off:
        code, doc = run_json(capsys, ["assemble", "p", "--sequence", *off])
        assert code == 0, doc["error"]
        assert probe(p / "final.mp4").duration == pytest.approx(6.0, abs=0.1)  # main: 6 + 2


@pytest.mark.parametrize("bad", ["duplicate", "too_many"])
def test_invalid_saved_joins_are_not_used(project: Path, bad: str) -> None:
    doc = json.loads((project / "ui" / "review.json").read_text())
    [j] = doc["joins"][:1]
    doc["joins"] = (
        [j, dict(j, transition="cut")]
        if bad == "duplicate"
        else [{"a": f"a{n}", "b": f"b{n}", "transition": "cut"} for n in range(501)]
    )
    write(project / "ui" / "review.json", json.dumps(doc))
    assert sequence.joins(sequence.load(project)) == []


def _set_joins(project: Path, joins: object) -> None:
    doc = json.loads((project / "ui" / "review.json").read_text())
    doc["joins"] = joins
    write(project / "ui" / "review.json", json.dumps(doc))


def test_valid_saved_joins_apply_without_a_warning(
    project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    saved = json.loads((project / "ui" / "review.json").read_text())["joins"]
    with caplog.at_level("WARNING"):
        assert sequence.joins(sequence.load(project)) == saved
    assert not caplog.records


@pytest.mark.parametrize(
    "bad",
    [
        [{"from": "001_a.mp4", "to": "002_b.mp4", "transition": "fade"}],  # the old format
        [{"a": "x1", "b": "x2", "transition": "wipe"}],
        "fade",
        {"a": "x1"},
        [7, None],
    ],
)
def test_dropped_saved_joins_warn_once_in_the_log_and_json(
    project: Path, caplog: pytest.LogCaptureFixture, bad: object
) -> None:
    _set_joins(project, bad)
    state = sequence.load(project)
    with jsonout.run("assemble") as env, caplog.at_level("WARNING"):
        assert sequence.joins(state) == []
    [rec] = [r for r in caplog.records if "saved joins" in r.getMessage()]
    assert rec.levelname == "WARNING"
    [w] = [w for w in env.warnings if w["code"] == "sequence_joins_dropped"]
    assert w["files"] == [str(state.file)]
    assert "dropped:" in w["message"]
    if isinstance(bad, list) and isinstance(bad[0], dict) and "from" in bad[0]:
        assert "001_a.mp4 \u2192 002_b.mp4" in w["message"]


def test_a_mixed_saved_joins_list_is_dropped_whole_and_every_join_named(
    project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    good = json.loads((project / "ui" / "review.json").read_text())["joins"][0]
    _set_joins(project, [good, {"from": "p.mp4", "to": "q.mp4", "transition": "cut"}])
    with caplog.at_level("WARNING"):
        assert sequence.joins(sequence.load(project)) == []
    [msg] = [r.getMessage() for r in caplog.records if "saved joins" in r.getMessage()]
    assert f"{good['a']} \u2192 {good['b']}" in msg
    assert "p.mp4 \u2192 q.mp4" in msg


def test_assemble_sequence_json_warns_of_dropped_joins(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    joined = []
    monkeypatch.setattr(assemble, "export_clips", _fake_export)
    monkeypatch.setattr(assemble, "assemble", lambda d, out, join: joined.append(join) or out)
    _set_joins(project, [{"from": "a.mp4", "to": "b.mp4", "transition": "cut"}])
    code, doc = run_json(capsys, ["assemble", "p", "--sequence"])
    assert code == 0, doc["error"]
    assert joined[0].joins is None
    assert doc["warnings"][0]["files"] == [str(project / "ui" / "review.json")]
    assert [w["code"] for w in doc["warnings"]].count("sequence_joins_dropped") == 1


def test_sequence_save_makes_the_ui_folder_again_when_it_went_before_the_write(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``cutpoint ui`` removes an empty ui folder a failed proxy build made; a ``sequence
    apply`` that made sure of the folder a moment before still writes."""
    (project / "ui" / "review.json").unlink()
    (project / "ui").rmdir()
    state = sequence.load(project)
    real_mkdir = Path.mkdir
    removed: list[Path] = []

    def made_then_removed(self: Path, *a: Any, **k: Any) -> None:
        real_mkdir(self, *a, **k)
        if self == project / "ui" and not removed:
            self.rmdir()  # the proxy build's cleanup, between the mkdir and the write
            removed.append(self)

    monkeypatch.setattr(Path, "mkdir", made_then_removed)
    row = {"id": "h001", "source": "x.mp4", "start": 1.0, "end": 3.0}
    assert sequence.save(state, [row], state.key) == project / "ui" / "review.json"
    assert removed and _segments(project) == [row]
