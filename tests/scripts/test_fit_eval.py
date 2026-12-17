"""``scripts/fit_eval.py``: the seeded generator is repeatable, and a run on a handful of fits
prints its tables and writes its JSON in the documented shape. The edits are invented; no model
and no footage."""

from __future__ import annotations

import json

import pytest

from conftest import load_script

pytestmark = pytest.mark.script
fit_eval = load_script("fit_eval")

SECTIONS = ("### All fits: 6 fits", "### Shortening fits", "Landed per bound:")
ROWS = (
    "landed in its bound's window",
    "protected broken: exact clip moved",
    "protected broken: sticky edge moved",
    "protected broken: dialogue stretch or event split",
    "a whole dialogue stretch cut out of a clip that stays",
    "a whole event cut out of a clip that stays",
    "plan calls median",
    "rows planned, total",
)


def test_worlds_repeat_per_seed():
    assert fit_eval.rand_world(7) == fit_eval.rand_world(7)
    assert fit_eval.near_world(7) == fit_eval.near_world(7)
    assert fit_eval.rand_world(7) != fit_eval.rand_world(8)


@pytest.mark.parametrize("family", fit_eval.FAMILIES)
def test_run_prints_tables_and_writes_json(family, tmp_path, capsys):
    out = tmp_path / "fits.json"
    code = fit_eval.main(["--n", "6", "--seed", "3", "--family", family, "--json", str(out)])
    assert code == 0
    text = capsys.readouterr().out
    for part in (*SECTIONS, *ROWS, *fit_eval.BOUNDS):
        assert part in text
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert (doc["family"], doc["seed"], doc["n"]) == (family, 3, 6)
    assert [f["seed"] for f in doc["fits"]] == list(range(3, 9))
    assert doc["summary"]["all"]["fits"] == 6
    assert set(doc["summary"]["all"]["by_bound"]) == set(fit_eval.BOUNDS)
    for fit in doc["fits"]:
        assert {"bound", "target", "plans", "planned_rows", "t"} <= set(fit)
        assert "error" in fit or {"len", "bad"} <= set(fit)
    # the generator and the op are deterministic: only the timings differ between runs
    again = fit_eval.one_fit(family, 3)
    first = doc["fits"][0]
    assert {k: v for k, v in again.items() if k != "t"} == {
        k: v for k, v in first.items() if k != "t"
    }


def test_checker_counts_whole_dialogue_and_whole_event_apart():
    class Planner:
        @staticmethod
        def protected(_source):
            return [(10.0, 20.0, "dialogue"), (30.0, 40.0, "event")]

        @staticmethod
        def words(_source):
            return []

    def row(**kw):
        return {"id": "c", "source": "s", "start": 5.0, "end": 45.0, **kw}

    planned = {"c": (5.0, 45.0)}
    kept_whole = fit_eval.violations([row()], planned, [row()], Planner)
    assert kept_whole["dropped"] == 0
    no_dialogue = fit_eval.violations(
        [row()], planned, [row(start=25.0, sticky_start=True)], Planner
    )
    assert (no_dialogue["dropped_dialogue"], no_dialogue["dropped_event"]) == (1, 0)
    no_event = fit_eval.violations([row()], planned, [row(end=25.0, sticky_end=True)], Planner)
    assert (no_event["dropped_dialogue"], no_event["dropped_event"]) == (0, 1)
    neither = fit_eval.violations(
        [row()], planned, [row(start=21.0, end=29.0, sticky_start=True, sticky_end=True)], Planner
    )
    assert (neither["dropped_dialogue"], neither["dropped_event"], neither["dropped"]) == (1, 1, 1)
