"""``scripts/label_agree.py``, agreement of two label sets over a pool: the label each moment
gets, agreement, Cohen's kappa, keep precision and recall on hand-computed cases, the bootstrap
interval, and the verdict with its exit code. Pools and labels are invented."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import load_script

pytestmark = pytest.mark.script
la = load_script("label_agree")


def pairs(kk: int, ks: int, sk: int, ss: int) -> list[tuple[str, str]]:
    """(owner, draft) pairs: ``ks`` is owner keep, draft skip."""
    return (
        [("keep", "keep")] * kk
        + [("keep", "skip")] * ks
        + [("skip", "keep")] * sk
        + [("skip", "skip")] * ss
    )


@pytest.mark.parametrize(
    ("counts", "agreement", "kappa", "precision", "recall"),
    [
        # po 0.8; both keep 40%: pe 0.4*0.4 + 0.6*0.6 = 0.52; kappa 0.28 / 0.48
        ((3, 1, 1, 5), 0.8, 0.28 / 0.48, 0.75, 0.75),
        # always opposite: po 0, pe 0.5, kappa -1; the draft keeps only owner skips
        ((0, 2, 2, 0), 0.0, -1.0, 0.0, 0.0),
        # owner keeps 4 of 4, draft 2: po 0.5, pe 1*0.5 + 0*0.5 = 0.5, kappa 0
        ((2, 2, 0, 0), 0.5, 0.0, 1.0, 0.5),
        # one label everywhere on both sides: kappa undefined, no draft keep
        ((0, 0, 0, 4), 1.0, None, None, None),
    ],
)
def test_metrics_on_hand_computed_cases(counts, agreement, kappa, precision, recall) -> None:
    got = la.metrics(pairs(*counts))
    assert got["moments"] == sum(counts)
    assert got["agreement"] == pytest.approx(agreement)
    for name, want in (("kappa", kappa), ("keep_precision", precision), ("keep_recall", recall)):
        assert got[name] == (None if want is None else pytest.approx(want))


def test_each_moment_gets_one_label_by_the_overlap_rule() -> None:
    """A range hits a moment when it overlaps half the shorter of the two; ranges of two lists
    on one moment are a conflict; a grazing range is outside the pool."""
    moments = [
        {"id": "m1", "start": 0.0, "end": 10.0},
        {"id": "m2", "start": 20.0, "end": 30.0},
        {"id": "m3", "start": 40.0, "end": 50.0},
        {"id": "m4", "start": 60.0, "end": 70.0},
    ]
    ranges = {
        "keep": [(2.0, 9.0), (21.0, 29.0)],
        "skip": [(20.0, 25.0), (69.0, 75.0)],  # the second only grazes m4
        "unsure": [(40.0, 50.0)],
    }
    labels, outside = la.per_moment(moments, ranges, 0.5)
    assert labels == {"m1": "keep", "m2": "conflict", "m3": "unsure", "m4": "missing"}
    assert outside == 1


def test_bootstrap_is_seeded_and_brackets_the_value() -> None:
    data = pairs(6, 2, 1, 11)
    a, b = la.bootstrap(data, 300, 7), la.bootstrap(data, 300, 7)
    assert a == b
    value = la.metrics(data)
    for name in la.METRICS:
        assert a[name]["low"] <= value[name] <= a[name]["high"]
    same = la.bootstrap(pairs(0, 0, 0, 5), 50, 7)
    assert same["agreement"] == {"low": 1.0, "high": 1.0, "undefined": 0}
    assert same["kappa"] == {"low": None, "high": None, "undefined": 50}


def write(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def write_pool(tmp_path: Path, n: int) -> tuple[Path, list[list[float]]]:
    """A pool of ``n`` moments of 10 s, 20 s apart, and their spans."""
    moments = [
        {"id": f"m{i}", "start": i * 20.0, "end": i * 20.0 + 10, "from": [{"random": True}]}
        for i in range(n)
    ]
    pool = write(
        tmp_path / "pool.json",
        {"kind": "cutpoint-label-pool", "schema": 1, "video": "clip-a.mp4", "duration": 300.0,
         "moments": moments},
    )  # fmt: skip
    return pool, [[m["start"], m["end"]] for m in moments]


def test_verdict_and_exit_code(tmp_path: Path, capsys) -> None:
    """Thresholds held to the value accept what the lower end of the interval rejects; the
    --json file has the counts, the coverage and the verdict."""
    pool, spans = write_pool(tmp_path, 10)
    owner = write(
        tmp_path / "owner.json",
        {"video": "clip-a.mp4", "keep": spans[:5], "skip": spans[5:]},
    )
    draft = write(
        tmp_path / "draft.json",
        {"video": "Clip-A.mp4", "keep": spans[:4] + spans[5:6], "skip": spans[4:5] + spans[6:]},
    )
    base = ["--pool", str(pool), "--owner", str(owner), "--draft", str(draft), "--runs", "200"]
    out = tmp_path / "res.json"
    gate = ["--min-agreement", "0.75", "--min-coverage", "1"]
    code = la.main([*base, *gate, "--judge", "estimate", "--json", str(out)])
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["result"]["agreement"] == pytest.approx(0.8)
    assert data["result"]["counts"] == {"keep_keep": 4, "keep_skip": 1, "skip_keep": 1,
                                        "skip_skip": 4}  # fmt: skip
    assert data["result"]["coverage"] == 1.0
    assert data["verdict"]["verdict"] == "accept"
    assert la.main([*base, *gate, "--judge", "lower"]) == 3
    assert "REJECT" in capsys.readouterr().out


def test_a_draft_of_a_few_moments_is_rejected(tmp_path: Path) -> None:
    """Bug F1 (review round 1): a draft that labelled 2 of the owner's 9 moments, both right,
    passed every threshold under --judge lower, as the moments it left out dropped out."""
    pool, spans = write_pool(tmp_path, 9)
    owner = write(tmp_path / "owner.json", {"video": "clip-a.mp4", "keep": spans[:4],
                                            "skip": spans[4:]})  # fmt: skip
    draft = write(tmp_path / "draft.json", {"video": "clip-a.mp4", "keep": spans[:1],
                                            "skip": spans[4:5]})  # fmt: skip
    argv = ["--pool", str(pool), "--owner", str(owner), "--draft", str(draft), "--runs", "200"]
    argv += ["--min-agreement", "0.8", "--min-kappa", "0.5", "--min-keep-precision", "0.8"]
    argv += ["--min-keep-recall", "0.8", "--min-coverage", "0.9", "--judge", "lower"]
    out = tmp_path / "res.json"
    assert la.main([*argv, "--json", str(out)]) == 3
    verdict = json.loads(out.read_text(encoding="utf-8"))["verdict"]
    assert verdict["verdict"] == "reject"
    # agreement is 1 in every resample; the others are undefined in far more than 2.5% of
    # them (a resample of two moments often holds one label only), so they have no lower end
    failed = {f.split(":")[0] for f in verdict["failures"]}
    assert failed == {"coverage", "kappa", "keep_precision", "keep_recall"}


@pytest.mark.parametrize(
    "extra",
    [
        ["--judge", "lower"],  # --judge without a threshold
        ["--min-kappa", "0.6", "--judge", "lower"],  # a threshold without --min-coverage
        ["--min-kappa", "0.6", "--min-coverage", "0.9"],  # a threshold without --judge
    ],
)
def test_incomplete_gates_are_argument_errors(tmp_path: Path, extra) -> None:
    base = ["--pool", "p.json", "--owner", "o.json", "--draft", "d.json"]
    with pytest.raises(SystemExit) as err:
        la.main([*base, *extra])
    assert err.value.code == 2
