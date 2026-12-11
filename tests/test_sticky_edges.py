"""A sequence row's own edge settings (#1467): a sticky edge (one the user dragged in
``cutpoint ui``) and a per-clip ``"smart_tail": false`` / ``"speech_aware": false``, kept through
``sequence.load`` and followed by the planner, ``clips --sequence``, ``sequence show`` and the
AI Chat's ops.

The projects, their moments, words and sources are invented; the tests that plan or export
cut a generated video.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from conftest import needs_ffmpeg, run_json, write
from cutpoint import sequence, sources
from cutpoint.assistant import edges, ops
from cutpoint.clips import segment_moments
from cutpoint.segments import ROW_FLAGS, check_segments, moment_id

SAID = [(1.0, 1.4), (1.5, 1.9), (2.0, 2.4), (5.0, 5.4), (5.5, 5.9), (6.0, 6.4)]


def _words(_src, _lang=None):
    """Two short utterances, 1-2.4 s and 5-6.4 s, with silence around them."""
    return [{"word": f"w{n}", "start": a, "end": b} for n, (a, b) in enumerate(SAID)]


def _row(source: str, start: float, end: float, n: int = 1, **flags: Any) -> dict[str, Any]:
    return {
        "id": moment_id(source, start, end) + ("" if n == 1 else f"-{n}"),
        "source": source,
        "start": start,
        "end": end,
        "label": f"m{n}",
        **flags,
    }


def _project(home: Path, source: str, segs: list[dict[str, Any]]) -> Path:
    """Project ``p`` of a 10 s ``source`` whose sequence is ``segs``."""
    p = home / "projects" / "p"
    cands = [{"id": "h001", "source": source, "start": 1.0, "end": 3.0, "score": 90, "label": "a"}]
    hl = {"style": "action", "sources": [{"path": source, "duration": 10.0}], "candidates": cands}
    write(p / "highlights.json", json.dumps(hl))
    write(p / "ui" / "review.json", json.dumps({"segments": segs, "target": 30}))
    return p


def _check(rows: list[Any]) -> list[dict[str, Any]]:
    def fail(rule: str, i: int, row: Any, **info: Any) -> ValueError:
        return ValueError(f"{rule} {info.get('key', '')}".strip())

    return check_segments(rows, has_source=lambda s: True, duration=lambda s: 100.0, fail=fail)


# ------------------------------------------------------------------ the rule set and load/save
def test_a_row_keeps_its_own_settings_only_where_they_differ_from_the_default() -> None:
    raw = [
        _row("a.mp4", 1.0, 2.0, 1, smart_tail=False, speech_aware=False),
        _row("a.mp4", 3.0, 4.0, 2, sticky_start=True, sticky_end=False),
        _row("a.mp4", 5.0, 6.0, 3, smart_tail=True, speech_aware=True, sticky_end=True),
    ]
    got = _check(raw)
    assert [{k: r[k] for k in ROW_FLAGS if k in r} for r in got] == [
        {"smart_tail": False, "speech_aware": False},
        {"sticky_start": True},
        {"sticky_end": True},
    ]


@pytest.mark.parametrize("key", sorted(ROW_FLAGS))
def test_a_row_setting_that_is_not_true_or_false_is_refused(key: str) -> None:
    with pytest.raises(ValueError, match=f"flag {key}"):
        _check([_row("a.mp4", 1.0, 2.0, **{key: "yes"})])


def test_an_old_row_without_the_settings_is_cleaned_as_before() -> None:
    row = _row("a.mp4", 1.0, 2.0)
    assert _check([row]) == [row]


@pytest.fixture
def no_media(monkeypatch: pytest.MonkeyPatch) -> None:
    def unreadable(path):
        raise OSError(f"no media in tests: {path}")

    monkeypatch.setattr(edges, "probe", unreadable)


def test_the_settings_survive_sequence_load_and_save(
    home: Path, tmp_path: Path, no_media: None
) -> None:
    source = str(write(tmp_path / "v" / "a.mp4"))
    segs = [
        _row(source, 1.0, 2.0, 1, sticky_start=True),
        _row(source, 4.0, 6.0, 2, smart_tail=False, speech_aware=False, sticky_end=True),
    ]
    p = _project(home, source, segs)
    state = sequence.load(p)
    assert state.segments == segs
    applied = sequence.apply(state, [{"op": "move", "id": segs[1]["id"], "to": 1}])
    sequence.save(state, applied.after, state.key)
    doc = json.loads((p / "ui" / "review.json").read_text(encoding="utf-8"))
    assert doc["segments"] == [segs[1], segs[0]] and doc["target"] == 30
    assert sequence.load(p).segments == [segs[1], segs[0]]


def test_an_old_sequence_loads_and_shows_unchanged(
    home: Path, tmp_path: Path, no_media: None, capsys
) -> None:
    source = str(write(tmp_path / "v" / "a.mp4"))
    segs = [_row(source, 1.0, 2.0)]
    p = _project(home, source, segs)
    assert sequence.load(p).segments == segs
    code, doc = run_json(capsys, ["sequence", "show", "p"])
    assert code == 0, doc["error"]
    [row] = doc["outputs"]["rows"]
    assert (row["smart_tail"], row["speech_aware"]) == (True, True)
    assert (row["sticky_start"], row["sticky_end"], row["exact"]) == (False, False, False)


def test_sequence_show_reports_each_row_s_settings(
    home: Path, tmp_path: Path, no_media: None, capsys
) -> None:
    source = str(write(tmp_path / "v" / "a.mp4"))
    segs = [
        _row(source, 1.0, 2.0, 1, sticky_end=True),
        _row(source, 4.0, 6.0, 2, smart_tail=False, speech_aware=False),
        _row(source, 7.0, 8.0, 3, exact=True),
    ]
    _project(home, source, segs)
    code, doc = run_json(capsys, ["sequence", "show", "p"])
    assert code == 0, doc["error"]
    keys = ("smart_tail", "speech_aware", "sticky_start", "sticky_end", "exact")
    assert [tuple(r[k] for k in keys) for r in doc["outputs"]["rows"]] == [
        (True, True, False, True, False),
        (False, False, False, False, False),
        (True, True, False, False, True),
    ]
    from cutpoint import cli  # noqa: PLC0415

    assert cli.main(["sequence", "show", "p"]) == 0
    text = capsys.readouterr().out
    assert "edges" in text and "end sticky" in text
    assert "no tail, no speech-aware" in text and "exact" in text


def test_a_segments_file_takes_the_sticky_keys(tmp_path: Path) -> None:
    source = str(write(tmp_path / "a.mp4"))
    [m] = segment_moments([_row(source, 1.0, 2.0, sticky_start=True, sticky_end=True)], tmp_path)
    assert (m["sticky_start"], m["sticky_end"]) == (True, True)
    with pytest.raises(ValueError, match="sticky_end must be true or false"):
        segment_moments([_row(source, 1.0, 2.0, sticky_end=1)], tmp_path)


# ------------------------------------------------------------------ the AI Chat's ops
def test_an_op_that_moves_a_sticky_edge_leaves_it_to_the_export() -> None:
    row = _row("a.mp4", 10.0, 20.0, sticky_start=True, sticky_end=True)
    cut = {"op": "cut_range", "edit_from": 8.0, "edit_to": 10.0}
    out = ops.apply_ops([row], [cut], [], {"a.mp4": 60})
    assert out.error is None
    [after] = out.after
    assert after["end"] == 18.0 and "sticky_end" not in after
    assert after["start"] == 10.0 and after["sticky_start"] is True  # the edge it left alone


def test_a_plain_trim_leaves_the_edge_it_moves_sticky() -> None:
    row = _row("a.mp4", 10.0, 20.0, sticky_start=True, sticky_end=True)
    out = ops.apply_ops([row], [{"op": "trim", "id": row["id"], "end": 18.0}], [], {"a.mp4": 60})
    assert out.error is None
    [after] = out.after
    assert after["end"] == 18.0 and after["sticky_end"] is True  # where asked, as a drag (#1691)
    assert after["start"] == 10.0 and after["sticky_start"] is True


def test_a_cut_row_s_pieces_keep_its_settings_and_only_its_outer_sticky_edges() -> None:
    row = _row(
        "a.mp4", 10.0, 20.0, smart_tail=False, speech_aware=False, sticky_start=True,
        sticky_end=True,
    )  # fmt: skip
    out = ops.apply_ops(
        [row], [{"op": "cut_range", "edit_from": 4.0, "edit_to": 6.0}], [], {"a.mp4": 60}
    )
    assert out.error is None
    first, second = out.after
    assert (first["start"], second["end"]) == (10.0, 20.0)
    for piece in (first, second):
        assert (piece["smart_tail"], piece["speech_aware"]) == (False, False)
    assert first["sticky_start"] is True and "sticky_end" not in first  # its new inner edge
    assert second["sticky_end"] is True and "sticky_start" not in second


def test_moving_rows_keeps_their_sticky_edges() -> None:
    a = _row("a.mp4", 10.0, 20.0, 1, sticky_start=True)
    b = _row("a.mp4", 30.0, 40.0, 2, sticky_end=True)
    out = ops.apply_ops([a, b], [{"op": "sort", "by": "length"}], [], {"a.mp4": 60})
    assert out.error is None and sorted(out.after, key=lambda r: r["start"]) == [a, b]


# ------------------------------------------------------------------ planning and export
def _plans(p: Path, segs: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    return edges.EdgePlanner(p).plan(segs)


@needs_ffmpeg
def test_a_sticky_edge_is_planned_where_it_is_and_the_other_still_adjusts(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sources, "source_words", _words)
    source = str(video)
    plain = _row(source, 1.2, 2.2)  # both edges mid-word
    p = _project(home, source, [plain])
    planner = edges.EdgePlanner(p)  # one planner: its kept plans tell the settings apart
    free = planner.plan([plain])[plain["id"]]
    assert free[0] != pytest.approx(1.2, abs=0.01) and free[1] != pytest.approx(2.2, abs=0.01)
    end = planner.plan([{**plain, "sticky_end": True}])[plain["id"]]
    assert end == pytest.approx((free[0], 2.2), abs=0.001)
    start = planner.plan([{**plain, "sticky_start": True}])[plain["id"]]
    assert start == pytest.approx((1.2, free[1]), abs=0.001)
    both = planner.plan([{**plain, "sticky_start": True, "sticky_end": True}])[plain["id"]]
    assert both == pytest.approx((1.2, 2.2), abs=0.001)


@needs_ffmpeg
def test_a_clip_with_its_tail_and_speech_aware_off_plans_its_own_range(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sources, "source_words", _words)
    source = str(video)
    off = _row(source, 1.2, 2.2, smart_tail=False, speech_aware=False)
    p = _project(home, source, [off])
    assert _plans(p, [off])[off["id"]] == pytest.approx((1.2, 2.2), abs=0.001)


@needs_ffmpeg
def test_clips_sequence_exports_a_sticky_edge_as_planned(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(sources, "source_words", _words)
    source = str(video)
    segs = [
        _row(source, 1.2, 2.2, 1, sticky_end=True),
        _row(source, 5.2, 6.2, 2, smart_tail=False, speech_aware=False),
    ]
    p = _project(home, source, segs)
    code, doc = run_json(capsys, ["clips", "p", "--sequence"])
    assert code == 0, doc["error"]
    manifest = json.loads((p / "clips" / "manifest.json").read_text(encoding="utf-8"))
    got = {c["id"]: (c["start"], c["end"]) for c in manifest["clips"]}
    planned = _plans(p, segs)
    assert set(got) == set(planned)
    for rid, edge in planned.items():
        assert got[rid] == pytest.approx(edge, abs=0.01)
    first, second = manifest["clips"]
    assert first["end"] == pytest.approx(2.2, abs=0.01) and first["start"] < 1.2
    assert first["sticky_end"] is True and "sticky_start" not in first
    assert (second["start"], second["end"]) == pytest.approx((5.2, 6.2), abs=0.01)


@needs_ffmpeg
@pytest.mark.parametrize("which", [1, 2])
def test_identical_rows_one_with_its_smart_edges_off_drop_the_same_clip_planned_and_exported(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys, which: int
) -> None:
    """#1448's rule with a row's own settings: the speech pass does not see the row whose
    speech-aware cuts are off, so of the two identical rows the later one is left out, by the
    planner (``sequence show``) and the export alike."""
    monkeypatch.setattr(sources, "source_words", lambda _s, _l=None: [])
    source = str(video)
    off = {"smart_tail": False, "speech_aware": False}
    segs = [
        _row(source, 2.0, 5.0, 1, **(off if which == 1 else {})),
        _row(source, 2.0, 5.0, 2, **(off if which == 2 else {})),
    ]
    p = _project(home, source, segs)
    planned, reasons = edges.EdgePlanner(p).explain(segs)
    assert reasons[segs[1]["id"]] == "inside another clip"
    assert planned[segs[0]["id"]] == pytest.approx((2.0, 5.0), abs=0.01)
    code, doc = run_json(capsys, ["clips", "p", "--sequence"])
    assert code == 0, doc["error"]
    assert "nested_clip_dropped" in [w["code"] for w in doc["warnings"]]
    manifest = json.loads((p / "clips" / "manifest.json").read_text(encoding="utf-8"))
    assert [c["id"] for c in manifest["clips"]] == [segs[0]["id"]]


# ------------------------------------------------------------------ cutpoint ui's routes
@pytest.mark.usefixtures("no_nvenc", "no_keyring")
def test_the_page_saves_a_row_s_settings_and_its_clips_job_hands_them_on(
    client: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from ui_helpers import JobSpy, cli_project  # noqa: PLC0415

    p, seg = cli_project(tmp_path)
    row = {**seg, "sticky_start": True, "speech_aware": False, "sticky_end": False}
    assert client.put("/api/projects/cli/review", json={"segments": [row]}).status_code == 200
    saved = json.loads((p / "ui" / "review.json").read_text(encoding="utf-8"))["segments"]
    assert saved == [{**seg, "sticky_start": True, "speech_aware": False}]
    bad = client.put("/api/projects/cli/review", json={"segments": [{**seg, "sticky_end": 1}]})
    assert bad.status_code == 400 and "segment 1: sticky_end must be true or false" in bad.text
    spy = JobSpy(monkeypatch)  # the check under the jobs lock writes the segments file
    res = client.post(
        "/api/projects/cli/jobs", json={"action": "clips", "speech_aware": True, "smart_tail": True}
    )
    assert res.status_code == 200, res.text
    args = spy.args[0]
    [written] = json.loads(Path(args[args.index("--segments") + 1]).read_text(encoding="utf-8"))
    assert written["sticky_start"] is True and written["speech_aware"] is False
    assert "smart_tail" not in written and "sticky_end" not in written


# ------------------------------------------------------------------ padding and overlaps (owner)
def _no_words(_src, _lang=None):
    return []


@needs_ffmpeg
def test_padding_adds_only_to_edges_cutpoint_chose(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """Extend start and end pad a plain clip, not a dragged edge, nor either edge of a clip
    whose own smart edges are off: those export at the trim whatever the padding."""
    monkeypatch.setattr(sources, "source_words", _no_words)
    source = str(video)
    segs = [
        _row(source, 1.0, 2.0, 1),
        _row(source, 3.5, 4.5, 2, sticky_end=True),
        _row(source, 6.0, 7.0, 3, smart_tail=False, speech_aware=False),
    ]
    p = _project(home, source, segs)
    pad = edges.ExportOptions(extend_start=0.5, extend_end=0.5)
    planned = edges.EdgePlanner(p).plan(segs, options=pad)
    want = [(0.5, 2.5), (3.0, 4.5), (6.0, 7.0)]
    assert [planned[s["id"]] for s in segs] == pytest.approx(want, abs=0.01)
    code, doc = run_json(
        capsys, ["clips", "p", "--sequence", "--extend-start", "0.5", "--extend-end", "0.5"]
    )
    assert code == 0, doc["error"]
    manifest = json.loads((p / "clips" / "manifest.json").read_text(encoding="utf-8"))
    assert [(c["start"], c["end"]) for c in manifest["clips"]] == pytest.approx(want, abs=0.01)


@needs_ffmpeg
@pytest.mark.parametrize("sticky", ["a_end", "b_start"])
def test_a_dragged_edge_wins_an_overlap_and_the_neighbour_gives_way(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys, sticky: str
) -> None:
    monkeypatch.setattr(sources, "source_words", _no_words)
    source = str(video)
    a = _row(source, 2.0, 5.0, 1, **({"sticky_end": True} if sticky == "a_end" else {}))
    b = _row(source, 4.0, 7.0, 2, **({"sticky_start": True} if sticky == "b_start" else {}))
    p = _project(home, source, [a, b])
    cut = 5.0 if sticky == "a_end" else 4.0
    want = {a["id"]: (2.0, cut), b["id"]: (cut, 7.0)}  # nothing plays twice
    assert edges.EdgePlanner(p).plan([a, b]) == pytest.approx(want, abs=0.01)
    code, doc = run_json(capsys, ["clips", "p", "--sequence"])
    assert code == 0, doc["error"]
    assert "sticky_edges_overlap" not in [w["code"] for w in doc["warnings"]]
    manifest = json.loads((p / "clips" / "manifest.json").read_text(encoding="utf-8"))
    assert {c["id"]: (c["start"], c["end"]) for c in manifest["clips"]} == pytest.approx(
        want, abs=0.01
    )


@needs_ffmpeg
def test_two_dragged_edges_that_overlap_are_split_with_a_warning(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(sources, "source_words", _no_words)
    source = str(video)
    a = _row(source, 2.0, 5.0, 1, sticky_end=True)
    b = _row(source, 4.0, 7.0, 2, sticky_start=True)
    p = _project(home, source, [a, b])
    planned, reasons = edges.EdgePlanner(p).explain([a, b])
    assert planned[a["id"]][1] == pytest.approx(planned[b["id"]][0], abs=0.01)
    assert 4.0 < planned[a["id"]][1] < 5.0  # split in the overlap, as before
    assert (
        "dragged edges overlap" in reasons[a["id"]] and "dragged edges overlap" in reasons[b["id"]]
    )
    code, doc = run_json(capsys, ["clips", "p", "--sequence"])
    assert code == 0, doc["error"]
    [warn] = [w for w in doc["warnings"] if w["code"] == "sticky_edges_overlap"]
    assert "001_m1.mp4 and 002_m2.mp4" in warn["message"]


# ------------------------------------------- a clip's own edges off holds them (review F1, F2)
def _order(p: Path) -> list[tuple[float, float]]:
    manifest = json.loads((p / "clips" / "manifest.json").read_text(encoding="utf-8"))
    return [(c["start"], c["end"]) for c in manifest["clips"]]


OFF = {"smart_tail": False, "speech_aware": False}


@needs_ffmpeg
@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("side", ["after", "before"])
def test_a_clip_with_its_own_smart_edges_off_holds_its_edges_and_a_plain_neighbour_gives_way(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys, side: str, pad: bool
) -> None:
    """A plain clip ending (or starting) mid-speech, or padded, next to a clip toggled off:
    the plain one stops at it, the off one stays at its trim, nothing plays twice, and the
    export cuts what the planner shows."""
    monkeypatch.setattr(sources, "source_words", _words)  # speech 1.0-2.4 s
    source = str(video)
    if side == "after":  # plain 0.5-2.0 runs on into the speech; the off clip follows
        segs = [_row(source, 0.5, 2.0, 1), _row(source, 2.0, 4.0, 2, **OFF)]
    else:  # plain 1.2-3.0 leads back into the speech; the off clip comes before
        segs = [_row(source, 0.0, 1.2, 1, **OFF), _row(source, 1.2, 3.0, 2)]
    p = _project(home, source, segs)
    opts = edges.ExportOptions(extend_start=0.5, extend_end=0.5) if pad else None
    planned = edges.EdgePlanner(p).plan(segs, options=opts)
    got = [planned[s["id"]] for s in segs]
    off = 1 if side == "after" else 0
    assert got[off] == pytest.approx((segs[off]["start"], segs[off]["end"]), abs=0.01)
    assert got[0][1] <= got[1][0] + 0.001, "nothing plays twice"
    argv = ["clips", "p", "--sequence"]
    if pad:
        argv += ["--extend-start", "0.5", "--extend-end", "0.5"]
    code, doc = run_json(capsys, argv)
    assert code == 0, doc["error"]
    assert _order(p) == pytest.approx(got, abs=0.01)


@needs_ffmpeg
def test_rows_off_only_through_the_export_s_switch_are_cut_as_before(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """--no-speech-aware turns the pass off: two overlapping rows are not held against each
    other, so they keep their trims, planned and exported alike, as before #1467."""
    monkeypatch.setattr(sources, "source_words", _words)
    source = str(video)
    segs = [_row(source, 0.5, 2.5, 1), _row(source, 2.0, 4.0, 2)]
    p = _project(home, source, segs)
    planned = edges.EdgePlanner(p).plan(segs, smart_tail=False, speech_aware=False)
    want = [(0.5, 2.5), (2.0, 4.0)]
    assert [planned[s["id"]] for s in segs] == pytest.approx(want, abs=0.01)
    code, doc = run_json(
        capsys, ["clips", "p", "--sequence", "--no-speech-aware", "--no-smart-tail"]
    )
    assert code == 0, doc["error"]
    assert _order(p) == pytest.approx(want, abs=0.01)
    assert not {"sticky_edges_overlap", "sticky_edge_dropped_clip"} & {
        w["code"] for w in doc["warnings"]
    }


@needs_ffmpeg
def test_a_segments_file_row_with_speech_aware_off_holds_against_a_plain_neighbour(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(sources, "source_words", _words)
    source = str(video)
    p = _project(home, source, [])
    seg_file = home / "segs.json"
    rows = [
        {"source": source, "start": 0.5, "end": 2.0, "label": "a"},
        {"source": source, "start": 2.0, "end": 4.0, "label": "b", "speech_aware": False},
    ]
    seg_file.write_text(json.dumps(rows), encoding="utf-8")
    code, doc = run_json(capsys, ["clips", "p", "--segments", str(seg_file)])
    assert code == 0, doc["error"]
    (_, a_end), b = _order(p)
    assert a_end <= 2.001 and b == pytest.approx((2.0, 4.0), abs=0.01)


@needs_ffmpeg
@pytest.mark.parametrize("fixed", [{"sticky_end": True}, OFF], ids=["dragged", "own_off"])
@pytest.mark.parametrize("b_end", [5.1, 6.5], ids=["too_short", "keeps_1s"])
def test_a_neighbour_a_fixed_edge_would_leave_under_1_s_is_left_out(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys, fixed: dict, b_end: float
) -> None:
    """A 2-5 s with its end fixed and plain B from 3 s: A stays 2-5 whatever, and B gives way
    to 5 s; left with under 1 s (to 5.1) it is left out with a warning and a reason, planned
    and exported alike; left with 1.5 s (to 6.5) it is shortened and nothing is dropped."""
    monkeypatch.setattr(sources, "source_words", _no_words)
    source = str(video)
    a = _row(source, 2.0, 5.0, 1, **fixed)
    b = _row(source, 3.0, b_end, 2)
    p = _project(home, source, [a, b])
    planned, reasons = edges.EdgePlanner(p).explain([a, b])
    assert planned[a["id"]] == pytest.approx((2.0, 5.0), abs=0.01)
    code, doc = run_json(capsys, ["clips", "p", "--sequence"])
    assert code == 0, doc["error"]
    codes = [w["code"] for w in doc["warnings"]]
    if b_end < 6:
        assert planned[b["id"]][1] - planned[b["id"]][0] == pytest.approx(0.0)
        assert reasons[b["id"]] == "left out: under 1 s beside a fixed edge"
        assert _order(p) == pytest.approx([(2.0, 5.0)], abs=0.01)
        [warn] = [w for w in doc["warnings"] if w["code"] == "sticky_edge_dropped_clip"]
        assert "002_m2.mp4 (beside 001_m1.mp4)" in warn["message"]
    else:
        assert planned[b["id"]] == pytest.approx((5.0, 6.5), abs=0.01)
        assert _order(p) == pytest.approx([(2.0, 5.0), (5.0, 6.5)], abs=0.01)
        assert "sticky_edge_dropped_clip" not in codes


@needs_ffmpeg
@pytest.mark.usefixtures("no_nvenc", "no_keyring")
def test_the_page_s_export_with_smart_edges_off_cuts_what_it_plans(
    client: Any, video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """Smart edges off and Extend end 0.5 on two adjacent rows: the clips job runs no speech
    pass (as /edges plans none), so the export is the plan and no fixed edges are reported."""
    from ui_helpers import JobSpy  # noqa: PLC0415

    monkeypatch.setattr(sources, "source_words", _words)
    source = str(video)
    segs = [_row(source, 0.5, 2.0, 1), _row(source, 2.0, 4.0, 2)]
    p = _project(home, source, segs)
    hl = json.loads((p / "highlights.json").read_text(encoding="utf-8"))
    write(p / "highlights.json", json.dumps({**hl, "settings": {"inputs": [source]}}))
    pad = edges.ExportOptions(extend_end=0.5)
    planned = edges.EdgePlanner(p).plan(segs, smart_tail=False, speech_aware=False, options=pad)
    spy = JobSpy(monkeypatch)
    body = {"action": "clips", "speech_aware": False, "smart_tail": False, "extend_end": 0.5}
    res = client.post("/api/projects/p/jobs", json=body)
    assert res.status_code == 200, res.text
    args = spy.args[0]
    assert "--no-speech-aware" in args and "--no-smart-tail" in args
    out = Path(args[args.index("--out") + 1])
    code, doc = run_json(capsys, args[args.index("clips") :])
    assert code == 0, doc["error"]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    got = [(c["start"], c["end"]) for c in manifest["clips"]]
    assert got == pytest.approx([planned[s["id"]] for s in segs], abs=0.01)
    assert got[0] == pytest.approx(
        (0.5, 2.0), abs=0.01
    )  # touching rows share the padding: no footage twice
    codes = {w["code"] for w in doc["warnings"]}
    assert not {"sticky_edges_overlap", "sticky_edge_dropped_clip"} & codes


@needs_ffmpeg
def test_a_short_neighbour_with_a_fixed_edge_of_its_own_is_split_not_dropped(
    video: Path, home: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """A 2-5 s with its end dragged, B 3-5.5 s with its end dragged: B is no plain clip, so it
    is not left out; the two are split as two fixed edges, with the warning."""
    monkeypatch.setattr(sources, "source_words", _no_words)
    source = str(video)
    a = _row(source, 2.0, 5.0, 1, sticky_end=True)
    b = _row(source, 3.0, 5.5, 2, sticky_end=True)
    p = _project(home, source, [a, b])
    planned, reasons = edges.EdgePlanner(p).explain([a, b])
    assert planned[b["id"]][1] == pytest.approx(5.5, abs=0.01)
    assert planned[a["id"]][1] == pytest.approx(planned[b["id"]][0], abs=0.01)
    assert "dragged edges overlap" in reasons[a["id"]]
    code, doc = run_json(capsys, ["clips", "p", "--sequence"])
    assert code == 0, doc["error"]
    codes = [w["code"] for w in doc["warnings"]]
    assert "sticky_edges_overlap" in codes and "sticky_edge_dropped_clip" not in codes
    assert _order(p) == pytest.approx([planned[a["id"]], planned[b["id"]]], abs=0.01)
