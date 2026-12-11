"""AI Chat ``trim`` on continuous talk (#1691): each edge a plain trim moves, inward or outward,
is sticky, as an edge dragged in ``cutpoint ui`` (#1467) and one ``shorten`` cuts (#1488), so
the export adds no speech move, padding or tail past it and keeps the time asked, also inside
an event. An exact trim stays exact, without sticky edges. Auto-fill's lengthening (code's own
trims, marked ``auto``) stays plain, and no op from the model or ``sequence apply`` can carry
that mark.

Every test plans on the real :class:`edges.EdgePlanner` over a generated 70 s video; the words
and the event are invented: one run of 0.5 s words 0.1 s apart (no sentence ends, no pause)
from 0 to 70 s.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import needs_ffmpeg, run_json, write
from cutpoint import sources
from cutpoint.assistant import edges, ops, proposing, topup
from cutpoint.ffmpeg_utils import find_tool

LENGTH = 70.0
CLIPS = [(5.0, 15.0), (17.0, 27.0), (29.0, 39.0), (41.0, 51.0), (53.0, 63.0)]
TALK = [{"word": "w", "start": 0.6 * i, "end": 0.6 * i + 0.5} for i in range(int(LENGTH / 0.6))]


@pytest.fixture
def talk(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """``(planner, rows, src, project)``: five clips of one source of continuous talk."""
    src = tmp_path / "talk.mp4"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
         f"testsrc=size=160x120:rate=5:duration={LENGTH}", "-f", "lavfi", "-i",
         f"sine=frequency=440:sample_rate=16000:duration={LENGTH}", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src)],
        check=True,
    )  # fmt: skip
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: TALK)
    p = home / "projects" / "p"
    cands = [{"id": "h001", "source": str(src), "start": 5.0, "end": 15.0, "score": 90}]
    hl = {
        "style": "action",
        "sources": [{"path": str(src), "duration": LENGTH}],
        "candidates": cands,
    }
    write(p / "highlights.json", json.dumps(hl))
    rows = [
        {"id": f"c{n}", "source": str(src), "start": a, "end": b, "label": f"c{n}"}
        for n, (a, b) in enumerate(CLIPS, 1)
    ]
    return edges.EdgePlanner(p, resolve=Path), rows, src, p


def apply(planner: Any, rows: list[dict[str, Any]], src: Path, *op: dict[str, Any]):
    durations = ops.Durations({str(src): LENGTH}, lambda _p: None)
    out = ops.apply_ops(rows, list(op), [], durations, planner=planner)
    assert out.error is None, out.error
    return out


def trim(sid: str, **edge: Any) -> dict[str, Any]:
    return {"op": "trim", "id": sid, **edge}


def row(out: ops.Outcome, sid: str) -> dict[str, Any]:
    return next(r for r in out.after if r["id"] == sid)


def sticky(r: dict[str, Any]) -> tuple[bool, bool]:
    return r.get("sticky_start") is True, r.get("sticky_end") is True


def plan(planner: Any, rows: list[dict[str, Any]], sid: str) -> tuple[float, float]:
    return planner.plan(rows)[sid]


@needs_ffmpeg
def test_an_inward_end_stays_where_asked_on_continuous_talk(talk) -> None:
    planner, rows, src, _p = talk
    free = plan(planner, [{**rows[1], "end": 24.3}], "c2")
    assert free[1] > 24.3 + 0.1  # a plain end inside a word: the export finishes the talk
    out = apply(planner, rows, src, trim("c2", end=24.3))
    now = row(out, "c2")
    assert (now["start"], now["end"]) == (17.0, 24.3) and sticky(now) == (False, True)
    assert plan(planner, out.after, "c2")[1] == pytest.approx(24.3)


@needs_ffmpeg
def test_an_inward_start_stays_where_asked(talk) -> None:
    planner, rows, src, _p = talk
    out = apply(planner, rows, src, trim("c2", start=19.25))
    now = row(out, "c2")
    assert now["start"] == 19.25 and sticky(now) == (True, False)
    assert plan(planner, out.after, "c2")[0] == pytest.approx(19.25)


@needs_ffmpeg
def test_an_outward_start_is_sticky_too(talk) -> None:
    planner, rows, src, _p = talk
    out = apply(planner, rows, src, trim("c1", start=3.25))
    now = row(out, "c1")
    assert now["start"] == 3.25 and sticky(now) == (True, False)
    assert plan(planner, out.after, "c1")[0] == pytest.approx(3.25)


@needs_ffmpeg
def test_an_outward_end_is_sticky_where_its_snap_left_it(talk) -> None:
    planner, rows, src, _p = talk
    out = apply(planner, rows, src, trim("c5", end=64.25))
    now = row(out, "c5")
    assert now["end"] >= 64.25 and sticky(now) == (False, True)
    assert now["end"] <= CLIPS[4][1] + ops.MAX_GROW_S + 1e-6  # the grow cap holds
    assert plan(planner, out.after, "c5")[1] == pytest.approx(now["end"])


@needs_ffmpeg
def test_the_delta_forms_mark_the_edges_they_move(talk) -> None:
    planner, rows, src, _p = talk
    out = apply(planner, rows, src, trim("c3", start_delta=1.0, end_delta=-1.5))
    now = row(out, "c3")
    assert (now["start"], now["end"]) == (30.0, 37.5) and sticky(now) == (True, True)
    assert plan(planner, out.after, "c3") == pytest.approx((30.0, 37.5))


@needs_ffmpeg
def test_an_exact_trim_makes_the_row_exact_not_sticky(talk) -> None:
    planner, rows, src, _p = talk
    out = apply(planner, rows, src, trim("c2", end=24.3, exact=True))
    now = row(out, "c2")
    assert now["exact"] is True and sticky(now) == (False, False)


@needs_ffmpeg
def test_a_trim_that_leaves_an_edge_where_it_was_marks_nothing(talk) -> None:
    planner, rows, src, _p = talk
    out = apply(planner, rows, src, trim("c2", end=27.0), trim("c3", start_delta=0))
    assert sticky(row(out, "c2")) == (False, False)
    assert sticky(row(out, "c3")) == (False, False)
    out = apply(planner, rows, src, trim("c2", start=17.0, end=25.0))
    assert sticky(row(out, "c2")) == (False, True)  # only the edge it moved


@needs_ffmpeg
def test_an_end_trimmed_into_an_event_keeps_the_time_asked(talk) -> None:
    planner, rows, src, p = talk
    event = {"kind": "telemetry", "type": "airtime", "source": str(src), "start": 23.8, "end": 25.2}
    write(p / "events.json", json.dumps({"events": [event]}))
    planner = edges.EdgePlanner(p, resolve=Path)
    free = plan(planner, [{**rows[1], "end": 24.5}], "c2")
    assert free[1] > 25.2  # a plain end there: the export keeps the event and talk whole
    out = apply(planner, rows, src, trim("c2", end=24.5))
    now = row(out, "c2")
    assert now["end"] == 24.5 and sticky(now) == (False, True)  # not moved out of the event
    assert plan(planner, out.after, "c2")[1] == pytest.approx(24.5)


@needs_ffmpeg
def test_a_trim_after_a_shorten_leaves_the_edge_sticky_at_its_new_place(talk) -> None:
    planner, rows, src, _p = talk
    first = apply(planner, rows, src, {"op": "shorten", "seconds": 2, "from": "each"})
    side = "end" if row(first, "c1").get("sticky_end") else "start"
    assert row(first, "c1")[f"sticky_{side}"] is True
    nudge = trim("c1", **{f"{side}_delta": -0.3 if side == "end" else 0.3})
    out = apply(planner, rows, src, {"op": "shorten", "seconds": 2, "from": "each"}, nudge)
    now = row(out, "c1")
    assert now[side] == pytest.approx(row(first, "c1")[side] + (-0.3 if side == "end" else 0.3))
    assert now[f"sticky_{side}"] is True
    assert plan(planner, out.after, "c1")[0 if side == "start" else 1] == pytest.approx(now[side])


@needs_ffmpeg
def test_a_shorten_after_a_trim_keeps_the_trimmed_edge(talk) -> None:
    planner, rows, src, _p = talk
    out = apply(
        planner, rows, src, trim("c1", end=12.3), {"op": "shorten", "seconds": 2, "from": "end"}
    )
    now = row(out, "c1")  # the shorten takes its seconds off the closing clip
    assert now["end"] == 12.3 and sticky(now) == (False, True)
    assert sticky(row(out, "c5"))[1] is True


@needs_ffmpeg
def test_remove_and_move_after_a_trim_keep_its_sticky_edge(talk) -> None:
    planner, rows, src, _p = talk
    out = apply(
        planner,
        rows,
        src,
        trim("c2", end=24.3),
        {"op": "remove", "id": "c1"},
        {"op": "move", "id": "c2", "to": 3},
    )
    assert [r["id"] for r in out.after] == ["c3", "c4", "c2", "c5"]
    now = row(out, "c2")
    assert now["end"] == 24.3 and sticky(now) == (False, True)


@needs_ffmpeg
def test_clips_sequence_exports_the_trimmed_edge_on_continuous_talk(talk, capsys) -> None:
    planner, rows, src, p = talk
    out = apply(planner, rows[:2], src, trim("c2", end=24.3))
    write(p / "ui" / "review.json", json.dumps({"segments": out.after, "target": 30}))
    code, doc = run_json(capsys, ["clips", "p", "--sequence"])
    assert code == 0, doc["error"]
    manifest = json.loads((p / "clips" / "manifest.json").read_text(encoding="utf-8"))
    second = next(c for c in manifest["clips"] if c["id"] == "c2")
    assert second["end"] == pytest.approx(24.3, abs=0.01) and second["sticky_end"] is True


# -- Auto-fill's lengthening stays plain: its ends keep their tail ------------------------------


@needs_ffmpeg
def test_auto_fill_lengthens_clips_with_plain_ends_that_keep_their_tail(talk) -> None:
    planner, rows, src, _p = talk
    rows = rows[::2]  # 10 s apart: a lengthened end overlaps no clip
    durations = ops.Durations({str(src): LENGTH}, lambda _p: None)

    def evaluate(op_list: list[dict[str, Any]]) -> dict[str, Any] | None:
        out = ops.apply_ops(rows, op_list, [], durations, planner=planner)
        if out.error:
            return None
        return {"ops": op_list, "after": out.after, "diff": out.diff, "length": length(out.after)}

    def length(after: list[dict[str, Any]]) -> float:
        return edges.length(after, planner.plan(after))

    start = {"ops": [], "after": [dict(r) for r in rows], "diff": [], "length": length(rows)}
    target = start["length"] + 6.25  # the first lengthened end lands inside a word
    got = topup.top_up(
        start,
        target=target,
        low=target * 0.98,
        high=target * 1.2,
        evaluate=evaluate,
        before=rows,
        candidates={},
        searched=[],
        durations=durations,
    )
    assert got is not None and got.lengthened
    after = got.checked["after"]
    plans = planner.plan(after)
    for sid in got.lengthened:
        now = next(r for r in after if r["id"] == sid)
        assert now["end"] > CLIPS[int(sid[1:]) - 1][1] and sticky(now) == (False, False)
        if any(w["start"] < now["end"] < w["end"] for w in TALK):  # the export finishes it
            assert plans[sid][1] > now["end"]
    sid = got.lengthened[0]
    assert plans[sid][1] > next(r for r in after if r["id"] == sid)["end"]
    asked = next(r for r in after if r["id"] == sid)["end"]
    chat = apply(planner, rows, src, trim(sid, end=asked))  # the same lengthening, asked
    assert sticky(row(chat, sid)) == (False, True)


@needs_ffmpeg
def test_sequence_apply_cannot_mark_its_trim_as_auto_fill(talk, tmp_path: Path, capsys) -> None:
    _planner, rows, _src, p = talk
    write(p / "ui" / "review.json", json.dumps({"segments": rows, "target": 60}))
    items = [{"op": "trim", "id": "c2", "end": 24.3, "auto": True}]
    path = tmp_path / "ops.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    code, doc = run_json(capsys, ["sequence", "apply", "p", str(path)])
    assert code == 0, doc["error"]
    saved = json.loads((p / "ui" / "review.json").read_text(encoding="utf-8"))["segments"]
    now = next(r for r in saved if r["id"] == "c2")
    assert now["end"] == 24.3 and now.get("sticky_end") is True and "auto" not in now


def test_a_proposal_s_ops_lose_an_auto_mark_the_model_gives() -> None:
    table = SimpleNamespace(real=lambda sid: sid, durations={})
    given = [{"op": "trim", "id": "c2", "end": 24.3, "auto": True}, {"op": "remove", "id": "c1"}]
    mapped, problem = proposing._real_ops(given, table)  # type: ignore[arg-type]
    assert problem == "" and all("auto" not in op for op in mapped)
    assert given[0]["auto"] is True  # the input is not changed
