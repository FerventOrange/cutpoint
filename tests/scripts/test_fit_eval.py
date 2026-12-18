"""``scripts/fit_eval.py``: the seeded generator is repeatable, and a run on a handful of fits
prints its tables and writes its JSON in the documented shape. The edits are invented; no model
and no footage."""

from __future__ import annotations

import json

import pytest

from conftest import load_script
from cutpoint.assistant import amounts

pytestmark = pytest.mark.script
fit_eval = load_script("fit_eval")

SECTIONS = ("### All fits: 6 fits", "### Shortening fits", "Landed per bound:")
ROWS = (
    "landed in its bound's window",
    "protected broken: exact clip moved",
    "protected broken: sticky edge moved",
    "a cut into a dialogue stretch",
    "a cut into an event",
    "protected broken: exact clip removed",
    "protected broken: clip with a sticky edge removed",
    "a whole dialogue stretch cut out of a clip that stays",
    "a whole event cut out of a clip that stays",
    "plan calls median",
    "rows planned, total",
)


def test_worlds_repeat_per_seed():
    assert fit_eval.rand_world(7) == fit_eval.rand_world(7)
    assert fit_eval.near_world(7) == fit_eval.near_world(7)
    assert fit_eval.rand_world(7) != fit_eval.rand_world(8)


@pytest.mark.parametrize("family", ["rand", "near"])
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


SHORTEN_ROWS = (
    "### Shortens by mode",
    "landed without cutting dialogue out",
    "clips that gave their amount (each, to)",
    "broken: dropped_dialogue",
    "broken: shared_split",
    "broken: past_first",
    "shown: skipped",
    "plan calls median / max",
)


def test_shorten_ops_repeat_per_seed():
    rows, *_rest = fit_eval.rand_world(7)
    edges = {r["id"]: (r["start"], r["end"]) for r in rows}
    assert fit_eval.shorten_op(7, rows, edges) == fit_eval.shorten_op(7, rows, edges)
    ops = [fit_eval.shorten_op(s, *_world_edges(s)) for s in range(40)]
    assert {"to" if "to" in op else op.get("from", "evenly") for op in ops} == set(fit_eval.MODES)


def _world_edges(seed):
    rows, *_rest = fit_eval.rand_world(seed)
    return rows, {r["id"]: (r["start"], r["end"]) for r in rows}


@pytest.mark.parametrize("family", ["shorten", "shorten_near"])
def test_shorten_run_prints_its_table_and_writes_json(family, tmp_path, capsys):
    out = tmp_path / "shortens.json"
    code = fit_eval.main(["--n", "6", "--seed", "3", "--family", family, "--json", str(out)])
    assert code == 0
    text = capsys.readouterr().out
    for part in (*SHORTEN_ROWS, *fit_eval.MODES):
        assert part in text
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert (doc["family"], doc["n"]) == (family, 6)
    assert set(doc["summary"]) == {*fit_eval.MODES, "all"}
    assert doc["summary"]["all"]["fits"] == 6
    for fit in doc["fits"]:
        assert {"mode", "op", "asked", "plans", "planned_rows", "t"} <= set(fit)
        assert "error" in fit or {"got", "landed", "bad"} <= set(fit)
    again = fit_eval.one_fit(family, 3)
    assert {k: v for k, v in again.items() if k != "t"} == {
        k: v for k, v in doc["fits"][0].items() if k != "t"
    }


class Planner:
    """One source: a word 10 to 12, a dialogue stretch 20 to 30 and an event 40 to 41."""

    @staticmethod
    def protected(_source):
        return [(20.0, 30.0, "dialogue"), (40.0, 41.0, "event")]

    @staticmethod
    def words(_source):
        return [{"word": "w", "start": 10.0, "end": 12.0}]


def row(rid="c", **kw):
    return {"id": rid, "source": "s", "start": 5.0, "end": 55.0, **kw}


def check(before, after):
    planned = {r["id"]: (r["start"], r["end"]) for r in before}
    return fit_eval.violations(before, planned, after, Planner)


def counts(bad, *keys):
    return {k: bad[k] for k in keys if bad[k]}


def test_checker_is_quiet_when_nothing_changes():
    assert not any(check([row()], [row()]).values())


def test_checker_exact_clip_moved_or_removed():
    moved = check([row(exact=True)], [row(exact=True, end=50.0)])
    assert counts(moved, "exact", "exact_removed") == {"exact": 1}
    gone = check([row(exact=True), row("d")], [row("d")])
    assert counts(gone, "exact", "exact_removed") == {"exact_removed": 1}
    piece = check([row(exact=True, piece_of="p"), row("d")], [row("d")])
    assert piece["exact_removed"] == 0


def test_checker_sticky_edge_moved_or_row_removed():
    moved = check([row(sticky_end=True)], [row(sticky_end=True, end=50.0)])
    assert counts(moved, "sticky", "sticky_removed") == {"sticky": 1}
    gone = check([row(sticky_start=True), row("d")], [row("d")])
    assert counts(gone, "sticky", "sticky_removed") == {"sticky_removed": 1}


def test_checker_cut_inside_a_word():
    inside = check([row()], [row(start=11.0, sticky_start=True)])
    assert inside["word"] == 1
    at_edge = check([row()], [row(start=12.02, sticky_start=True)])
    assert at_edge["word"] == 0


def test_checker_cut_inside_a_dialogue_stretch_or_an_event():
    dialogue = check([row()], [row(start=25.0, sticky_start=True)])
    assert counts(dialogue, "span", "span_dialogue", "span_event") == {
        "span": 1,
        "span_dialogue": 1,
    }
    event = check([row()], [row(end=40.5, sticky_end=True)])
    assert counts(event, "span", "span_dialogue", "span_event") == {"span": 1, "span_event": 1}
    # a cut at the edge of a stretch's breath splits nothing
    edge = check([row()], [row(start=30.4, sticky_start=True)])
    assert edge["span"] == 0


def test_checker_counts_whole_dialogue_and_whole_event_apart():
    kept_whole = check([row()], [row()])
    assert kept_whole["dropped"] == 0
    no_dialogue = check([row()], [row(start=31.0, sticky_start=True)])
    assert (no_dialogue["dropped_dialogue"], no_dialogue["dropped_event"]) == (1, 0)
    no_event = check([row()], [row(end=35.0, sticky_end=True)])
    assert (no_event["dropped_dialogue"], no_event["dropped_event"]) == (0, 1)
    neither = check([row()], [row(start=31.0, end=39.0, sticky_start=True, sticky_end=True)])
    assert (neither["dropped_dialogue"], neither["dropped_event"], neither["dropped"]) == (1, 1, 1)


def test_checker_a_stretch_only_trimmed_is_a_split_not_cut_out():
    trimmed = check([row()], [row(start=25.0, sticky_start=True)])
    assert trimmed["dropped"] == 0
    assert trimmed["span_dialogue"] == 1


def test_checker_shared_stretch_split():
    """Carry-over of #1995 (F9): the stretch 20-30 runs across the edge of two touching clips;
    removing one and keeping the other splits it, keeping both whole does not."""
    a, b = row("a", end=25.0), row("b", start=25.0, end=50.0)
    assert check([a, b], [a])["shared_split"] == 1
    assert check([a, b], [a, b])["shared_split"] == 0


def test_shorten_checks_count_a_clip_passed_over_and_one_changed_past_the_first():
    """Review of #1999 (F2, F4): from the start, a clip left as it was while a later one is cut
    is shown as ``skipped`` (also after a clip removed); a second clip cut after the first is
    ``past_first`` only when the shorten took more than asked."""
    a, b, c = row("a", end=15.0), row("b", start=20.0, end=30.0), row("c", start=40.0)
    edges = {r["id"]: (r["start"], r["end"]) for r in (a, b, c)}
    op = {"op": "shorten", "seconds": 5, "from": "start"}

    def checks(after):
        out = {r["id"]: (r["start"], r["end"]) for r in after}
        return fit_eval.shorten_checks([a, b, c], edges, after, out, op, "start")

    first = checks([{**a, "start": 10.0}, b, c])
    assert (first["skipped"], first["past_first"]) == (0, 0)
    passed = checks([a, {**b, "start": 25.0}, c])
    assert (passed["skipped"], passed["past_first"]) == (1, 0)
    both = checks([{**a, "start": 10.0}, {**b, "start": 25.0}, c])
    assert (both["skipped"], both["past_first"]) == (0, 0)  # a gave all it could, b the rest
    out = {r["id"]: (r["start"], r["end"]) for r in (a, b, c)}
    taken = [{**a, "start": 10.0}, {**b, "start": 25.0}, c]
    more = fit_eval.shorten_checks([a, b, c], edges, taken, out, op, "start", over=True)
    assert more["past_first"] == 1  # b cut though a took enough
    assert fit_eval.shorten_checks([a, b, c], edges, [b, c], edges, op, "start")["skipped"] == 0
    # removed first, then the next passed over and the third cut: still passed over
    gone = fit_eval.shorten_checks([a, b, c], edges, [b, {**c, "start": 45.0}], edges, op, "start")
    assert gone["skipped"] == 1


def test_landed_hard_edges():
    assert fit_eval.landed("at_most", 60, 60.0)
    assert not fit_eval.landed("at_most", 60, 60.03)
    assert fit_eval.landed("at_least", 60, 60.0)
    assert not fit_eval.landed("at_least", 60, 59.97)
    assert fit_eval.over_under("at_most", 60, 60.03) == (True, False)
    assert fit_eval.over_under("at_least", 60, 59.97) == (False, True)


def test_landed_window_edges():
    # tolerance of 60 s is 1.8 s, and the soft edges have 0.05 s of slack
    assert fit_eval.landed("at_most", 60, 58.151)
    assert not fit_eval.landed("at_most", 60, 58.149)
    assert fit_eval.landed("at_least", 60, 61.849)
    assert not fit_eval.landed("at_least", 60, 61.851)
    for bound in ("exact", "about"):
        assert fit_eval.landed(bound, 60, 58.151)
        assert not fit_eval.landed(bound, 60, 58.149)
        assert fit_eval.landed(bound, 60, 60.049)
        assert not fit_eval.landed(bound, 60, 60.051)


@pytest.mark.parametrize("bound", fit_eval.BOUNDS)
@pytest.mark.parametrize("target", [3.0, 20.0, 60.0, 400.0])
def test_landed_agrees_with_the_ops_window(bound, target):
    lo, hi = amounts.fit_window(target, bound)
    for got in (lo - 0.01, lo, lo + 0.01, target, hi - 0.01, hi, hi + 0.01):
        assert fit_eval.landed(bound, target, got) == (lo - 1e-6 <= got <= hi + 1e-6), got
