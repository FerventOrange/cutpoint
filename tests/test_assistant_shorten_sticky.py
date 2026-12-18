"""AI Chat ``shorten`` on continuous talk (#1488): the edges it moves on plain rows are sticky,
as an edge dragged in ``cutpoint ui`` (#1467), so the export adds no speech move, padding or
tail past them and the planned length drops by the amount asked.

Every test plans on the real :class:`edges.EdgePlanner` over a generated 70 s video; the words
are invented: one run of 0.5 s words 0.1 s apart (no sentence ends, no pause) from 0 to 70 s.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from conftest import needs_ffmpeg, write
from cutpoint import sources
from cutpoint.assistant import amounts, edges, ops
from cutpoint.ffmpeg_utils import find_tool

LENGTH = 70.0
CLIPS = [(5.0, 15.0), (17.0, 27.0), (29.0, 39.0), (41.0, 51.0), (53.0, 63.0)]
TALK = [{"word": "w", "start": 0.6 * i, "end": 0.6 * i + 0.5} for i in range(int(LENGTH / 0.6))]


@pytest.fixture
def talk(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """``(planner, rows)``: five clips of one source of continuous talk."""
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
    write(p / "highlights.json", json.dumps({"style": "action", "candidates": []}))
    rows = [
        {"id": f"c{n}", "source": str(src), "start": a, "end": b, "label": f"c{n}"}
        for n, (a, b) in enumerate(CLIPS, 1)
    ]
    return edges.EdgePlanner(p, resolve=Path), rows, src


def shorten(planner: Any, rows: list[dict[str, Any]], src: Path, *more: dict, **kw: Any):
    durations = ops.Durations({str(src): LENGTH}, lambda _p: None)
    op = {"op": "shorten", "seconds": 2, **kw}
    return ops.apply_ops(rows, [op, *more], [], durations, planner=planner)


def planned(planner: Any, rows: list[dict[str, Any]]) -> float:
    return edges.length(rows, planner.plan(rows))


def sticky(rows: list[dict[str, Any]], row: dict[str, Any]) -> tuple[bool, bool]:
    now = next(r for r in rows if r["id"] == row["id"])
    return bool(now.get("sticky_start")), bool(now.get("sticky_end"))


@needs_ffmpeg
def test_shorten_each_takes_the_amount_from_continuous_talk_and_the_moved_edges_stick(talk) -> None:
    planner, rows, src = talk
    out = shorten(planner, rows, src, **{"from": "each"})
    assert out.error is None, out.error
    dropped = planned(planner, rows) - planned(planner, out.after)
    # each clip within its tolerance of 2 s (not the ~4 s of 10 the export left before #1488)
    assert dropped == pytest.approx(10.0, abs=len(rows) * amounts.tolerance(2.0) / 2)
    before = planner.plan(rows)
    after = planner.plan(out.after)
    for old, new in zip(rows, out.after, strict=True):
        starts, ends = new["start"] != old["start"], new["end"] != old["end"]
        assert sticky(out.after, old) == (starts, ends), new  # exactly the moved edges
        assert (
            before[old["id"]][1] - before[old["id"]][0] > after[new["id"]][1] - after[new["id"]][0]
        )
        if ends:  # nothing is added past a sticky end
            assert after[new["id"]][1] == pytest.approx(new["end"])
        if starts:
            assert after[new["id"]][0] == pytest.approx(new["start"])


@needs_ffmpeg
@pytest.mark.parametrize("mode", ["start", "end", "evenly"])
def test_shorten_modes_mark_the_edges_they_move_sticky(talk, mode: str) -> None:
    planner, rows, src = talk
    out = shorten(planner, rows, src, seconds=6, **{"from": mode})
    assert out.error is None, out.error
    moved = 0
    for old, new in zip(rows, out.after, strict=True):
        starts, ends = new["start"] != old["start"], new["end"] != old["end"]
        assert sticky(out.after, old) == (starts, ends), (mode, new)
        moved += starts + ends
    assert moved
    if mode == "start":  # only the head of the opening clip
        assert sticky(out.after, rows[0]) == (True, False)
        assert [sticky(out.after, r) for r in rows[1:]] == [(False, False)] * 4
    if mode == "end":  # only the tail of the closing clip
        assert sticky(out.after, rows[-1]) == (False, True)
        assert [sticky(out.after, r) for r in rows[:-1]] == [(False, False)] * 4


@needs_ffmpeg
def test_exact_shorten_does_not_mark_edges_sticky(talk) -> None:
    planner, rows, src = talk
    out = shorten(planner, rows, src, exact=True, **{"from": "each"})
    assert out.error is None, out.error
    assert not any(r.get("sticky_start") or r.get("sticky_end") for r in out.after)


@needs_ffmpeg
def test_a_later_op_that_moves_a_sticky_edge_makes_it_plain_again(talk) -> None:
    planner, rows, src = talk
    first = shorten(planner, rows, src, **{"from": "each"})
    side = "end" if first.after[0].get("sticky_end") else "start"
    assert first.after[0][f"sticky_{side}"] is True
    a, b = amounts.edit_map(first.after, planner.plan(first.after))[0]
    # a plain cut_range moves it (a plain trim would leave it sticky where asked, #1691)
    at = (b - 1.0, b) if side == "end" else (a, a + 1.0)
    nudge = {"op": "cut_range", "edit_from": at[0], "edit_to": at[1]}
    out = shorten(planner, rows, src, nudge, **{"from": "each"})
    assert out.error is None, out.error
    now = out.after[0]
    assert now[side] != first.after[0][side] and not now.get(f"sticky_{side}")
    assert out.after[1] == first.after[1]  # the other clips' edges stay sticky


@needs_ffmpeg
def test_an_inward_trim_after_a_shorten_that_moved_a_raw_edge_out_is_not_an_outward_one(
    talk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shorten's cut can lie outside the raw edge (the planned one); trimming it back in the
    same proposal never errors as growing the clip."""
    planner, rows, src = talk
    # from the end: c5's end is cut inside its planned one, past its raw (from each, the menus
    # take c5's second from its start)
    first = shorten(planner, rows, src, seconds=1, **{"from": "end"})
    assert first.after[4]["end"] > rows[4]["end"] + 5
    monkeypatch.setattr(ops, "MAX_GROW_S", 5.0)  # the raw edge is further out than a trim may go
    nudge = {"op": "trim", "id": "c5", "end_delta": -0.5}
    out = shorten(planner, rows, src, nudge, seconds=1, **{"from": "end"})
    assert out.error is None, out.error
    assert out.after[4]["end"] == pytest.approx(first.after[4]["end"] - 0.5)
