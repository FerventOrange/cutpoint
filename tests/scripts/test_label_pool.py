"""``scripts/label_pool.py``, the pool of moments to label: merging the variants' top
candidates, the random windows (share, lengths, never on a candidate), determinism, and that an
existing pool file is never overwritten. Projects are synthetic."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from conftest import load_script

pytestmark = pytest.mark.script
lp = load_script("label_pool")

VIDEO = "clip-a.mp4"


def write_project(tmp_path: Path, name: str, spans: list[tuple[float, float]], dur=1000.0) -> Path:
    """A project whose candidates are ``spans``, best first."""
    project = tmp_path / name
    project.mkdir()
    cands = [
        {"id": f"h{i}", "source": f"D:\\Videos\\{VIDEO}", "start": a, "end": b, "score": 100 - i}
        for i, (a, b) in enumerate(spans)
    ]
    data = {"sources": [{"path": f"D:\\Videos\\{VIDEO}", "duration": dur}], "candidates": cands}
    (project / "highlights.json").write_text(json.dumps(data), encoding="utf-8")
    return project


def shares_time(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def test_candidates_merge_across_variants_and_keep_their_origins(tmp_path: Path) -> None:
    """Overlapping windows of two variants are one moment listing both; touching ones merge
    too; a window past --top is left out."""
    a = write_project(tmp_path, "a", [(100, 110), (300, 310), (500, 510)])
    b = write_project(tmp_path, "b", [(105, 115), (310, 320), (700, 710)])
    pool = lp.build_pool(VIDEO, [a, b], top=2, share=0.0, seed=1, max_moment=30.0)
    got = [(m["start"], m["end"], m["from"]) for m in pool["moments"]]
    assert got == [
        (100, 115, [{"project": str(a), "rank": 1}, {"project": str(b), "rank": 1}]),
        (300, 320, [{"project": str(a), "rank": 2}, {"project": str(b), "rank": 2}]),
    ]
    assert [m["id"] for m in pool["moments"]] == ["m001", "m002"]


def test_long_merged_moments_are_split_into_equal_pieces(tmp_path: Path) -> None:
    """A 320 s merged moment with a 30 s limit is 11 equal pieces covering it end to end, each
    with the origins of the merged moment; one exactly at the limit stays whole; random windows
    take the lengths after the split; the same input gives the same pool."""
    a = write_project(tmp_path, "a", [(100, 300), (600, 630)])
    b = write_project(tmp_path, "b", [(250, 420)])
    pool = lp.build_pool(VIDEO, [a, b], top=2, share=0.5, seed=2, max_moment=30.0)
    cands = [m for m in pool["moments"] if m["from"] != [{"random": True}]]
    long = [m for m in cands if m["start"] < 420]
    assert len(long) == 11
    assert long[0]["start"] == 100 and long[-1]["end"] == 420
    assert all(x["end"] == y["start"] for x, y in itertools.pairwise(long))
    assert all(m["end"] - m["start"] == pytest.approx(320 / 11) for m in long)
    both = [{"project": str(a), "rank": 1}, {"project": str(b), "rank": 1}]
    assert all(m["from"] == both for m in long)
    assert [(m["start"], m["end"]) for m in cands[11:]] == [(600, 630)]  # at the limit
    rand = [m for m in pool["moments"] if m["from"] == [{"random": True}]]
    assert rand and all(m["end"] - m["start"] <= 30.0 for m in rand)
    ids = [m["id"] for m in pool["moments"]]
    assert ids == sorted(ids) and [m["start"] for m in pool["moments"]] == sorted(
        m["start"] for m in pool["moments"]
    )
    assert lp.build_pool(VIDEO, [a, b], top=2, share=0.5, seed=2, max_moment=30.0) == pool


def test_random_windows_share_lengths_and_free_time(tmp_path: Path) -> None:
    """--random-share 0.5 gives as many random windows as candidate moments, with the
    moments' lengths, inside the source, never sharing time with a candidate or each other;
    the same seed gives the same pool, another seed another one."""
    spans = [(i * 100.0, i * 100.0 + (8 if i % 2 else 12)) for i in range(8)]
    project = write_project(tmp_path, "a", spans)
    pool = lp.build_pool(VIDEO, [project], top=8, share=0.5, seed=3, max_moment=30.0)
    cands = [(m["start"], m["end"]) for m in pool["moments"] if m["from"] != [{"random": True}]]
    rand = [(m["start"], m["end"]) for m in pool["moments"] if m["from"] == [{"random": True}]]
    assert len(cands) == len(rand) == 8
    assert all(0 <= a < b <= 1000 for a, b in rand)
    assert {round(b - a, 6) for a, b in rand} <= {8.0, 12.0}
    assert not any(shares_time(r, c) for r in rand for c in cands)
    assert not any(shares_time(r, s) for i, r in enumerate(rand) for s in rand[i + 1 :])
    assert lp.build_pool(VIDEO, [project], top=8, share=0.5, seed=3, max_moment=30.0) == pool
    assert lp.build_pool(VIDEO, [project], top=8, share=0.5, seed=4, max_moment=30.0) != pool


def test_fewer_random_windows_when_the_free_time_runs_out(tmp_path: Path, caplog) -> None:
    """A source almost covered by candidates gets only the random windows that fit, and a
    warning."""
    project = write_project(tmp_path, "a", [(0, 40), (50, 90)], dur=100.0)
    pool = lp.build_pool(VIDEO, [project], top=2, share=0.75, seed=1, max_moment=40.0)
    assert [m["from"] for m in pool["moments"]].count([{"random": True}]) == 0
    assert "Only 0 of 6 random windows fit" in caplog.text


def test_a_project_without_the_video_is_named_in_the_error(tmp_path: Path) -> None:
    """A project with no candidates of the video is named with the video (review of #2269)."""
    project = write_project(tmp_path, "a", [(100, 110)])
    with pytest.raises(ValueError, match=r"other\.mp4.*no candidates") as err:
        lp.build_pool("other.mp4", [project], top=2, share=0.0, seed=1, max_moment=30.0)
    assert str(project) in str(err.value)


def test_an_existing_pool_file_is_not_overwritten(tmp_path: Path) -> None:
    project = write_project(tmp_path, "a", [(100, 110)])
    out = tmp_path / "pool.json"
    out.write_text("earlier", encoding="utf-8")
    argv = ["--video", VIDEO, "--project", str(project), "--top", "5", "--max-moment", "30"]
    argv += ["--random-share", "0.2"]
    assert lp.main([*argv, "--seed", "1", "--out", str(out)]) == 1
    assert out.read_text(encoding="utf-8") == "earlier"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"moments": [{"id": "../../escaped", "start": 1.0, "end": 2.0}]}, "'id' must be"),
        ({"duration": None}, "'duration' must be"),
        ({"moments": [{"id": "m1", "start": 590.0, "end": 610.0}]}, "end <= duration"),
    ],
)
def test_a_broken_pool_file_is_refused(tmp_path: Path, change: dict, message: str) -> None:
    """Bug F3 (review round 1): an id that is a path could make the review write its clip
    outside its temporary folder, and a null duration gave a traceback."""
    pool = {"kind": "cutpoint-label-pool", "schema": 1, "video": VIDEO, "duration": 600.0,
            "moments": [{"id": "m1", "start": 1.0, "end": 2.0}]} | change  # fmt: skip
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(pool), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        lp.load_pool(path)


def test_max_moments_thins_the_pool_evenly_over_time(tmp_path: Path) -> None:
    """The pilot (#1392): a long talk gave 56 of 140 moments because its long moments split
    into many pieces. --max-moments keeps N: the random share as asked, the candidates every
    n/k-th in time order (not the top ranks), the pieces of one split moment in proportion, ids
    numbered over the kept ones; the same seed gives the same pool; no cap changes nothing."""
    spans = [(100.0, 430.0)] + [(1000.0 + i * 40, 1008.0 + i * 40) for i in range(19)]
    project = write_project(tmp_path, "a", spans, dur=2000.0)
    args = {"top": 20, "share": 0.25, "seed": 7, "max_moment": 30.0}
    full = lp.build_pool(VIDEO, [project], **args)
    capped = lp.build_pool(VIDEO, [project], **args, max_moments=20)
    assert "cap" not in full and len(full["moments"]) == 40  # 11 pieces + 19, 10 random
    assert capped["cap"] == {"max_moments": 20, "dropped": 20}
    assert lp.build_pool(VIDEO, [project], **args, max_moments=40)["moments"] == full["moments"]

    def is_random(m: dict) -> bool:
        return m["from"] == [{"random": True}]

    got = capped["moments"]
    assert len(got) == 20 and sum(map(is_random, got)) == 5  # round(20 * 0.25)
    cands = [(m["start"], m["end"]) for m in full["moments"] if not is_random(m)]
    kept = [cands.index((m["start"], m["end"])) for m in got if not is_random(m)]
    assert len(kept) == 15 and {b - a for a, b in itertools.pairwise(kept)} == {2}
    assert sum(1 for i in kept if i < 11) in (5, 6)  # 11 pieces of 30, 15 kept: 5.5
    assert [m["id"] for m in got] == [f"m{i:03d}" for i in range(1, 21)]
    assert [m["start"] for m in got] == sorted(m["start"] for m in got)
    assert lp.build_pool(VIDEO, [project], **args, max_moments=20) == capped

    path = tmp_path / "pool.json"
    path.write_text(json.dumps(capped), encoding="utf-8")
    assert lp.load_pool(path)["cap"]["dropped"] == 20
