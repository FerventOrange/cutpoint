"""Random ``fit_to`` evaluation (AI Chat): runs the real ``cutpoint.assistant.ops`` on seeded
random edits and prints how it lands, what it breaks and what it costs. No model and no footage:
the words and events are invented and planned by the test suite's ``PurePlanner``. Not part of
the package, and not run in CI (its test runs it on a handful of fits).

Usage::

    uv run python scripts/fit_eval.py                      # 3,301 fits, seeds 0 to 3300
    uv run python scripts/fit_eval.py --n 200 --seed 1000
    uv run python scripts/fit_eval.py --family near --n 600
    uv run python scripts/fit_eval.py --json out.json      # the per-fit records and the summary

Families of edits:

- ``rand``: 2 to 14 clips over running speech, some of them a dialogue stretch, 7% exact clips,
  4% with a sticky edge, a random bound, targets from 10% to 160% of the edit. Fit number ``k``
  is seed ``k``, so a run is comparable with another run of the same seeds.
- ``near``: 3 to 12 clips of one source 0 to 3 s apart or overlapping, 12% exact, under a planner
  where a clip's planned end stops at its neighbour.

The tables count a fit as *landed* when the planned length is inside the bound's window (the one
``fit_to`` itself aims for), and check the protected rules with a checker that does not share
code with the op: an exact clip or a sticky edge that moved, a cut inside a word, a cut that
splits a dialogue stretch or an event, and a dialogue stretch or event the clip played whole that
a cut took out of a clip that stays.
"""

from __future__ import annotations

import argparse
import importlib
import itertools
import json
import random
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests")]

BOUNDS = ("exact", "at_most", "about", "at_least")
FAMILIES = ("rand", "near")
DEFAULT_N = 3301
EPS = 0.05  # seconds of slack in the landing windows

Row = dict[str, Any]
World = tuple[list[Row], list[Row], list[Row], list[Row], float, str]


def helpers() -> Any:
    """The test suite's shared helpers (the source ids)."""
    return importlib.import_module("assistant_helpers")


# -- the worlds -----------------------------------------------------------------------------


def speech(start: float, end: float, every: int, rng: random.Random) -> list[Row]:
    """Invented words from ``start`` to ``end``: 0.3 to 1 s long, a pause after every
    ``every``-th word."""
    out: list[Row] = []
    t, n = start, 0
    while t < end:
        w = rng.uniform(0.3, 1.0)
        out.append({"word": "w", "start": round(t, 3), "end": round(t + w, 3)})
        n += 1
        t += w + (rng.uniform(0.6, 2.5) if n % every == 0 else rng.uniform(0.08, 0.3))
    return out


def rand_world(seed: int) -> World:
    """(rows, candidates, words, events, share of the length asked, bound) of fit ``seed``."""
    a = helpers().A
    rng = random.Random(seed)
    n = rng.randint(2, 14)
    unused = rng.randint(0, 6)
    every = rng.randint(3, 8)
    talk = rng.random()  # share of clips that are a dialogue stretch
    rows: list[Row] = []
    cands: list[Row] = []
    said: list[Row] = []
    events: list[Row] = []
    t = 20.0
    for k in range(n + unused):
        ln = rng.choice([rng.uniform(4, 15), rng.uniform(10, 35), rng.uniform(30, 70)])
        s = round(t, 2)
        e = round(s + ln, 2)
        cid = f"c{k:02d}"
        row = {"id": cid, "source": a, "start": s, "end": e, "label": cid}
        said += speech(s - rng.uniform(2, 6), e + rng.uniform(4, 10), every, rng)
        if rng.random() < talk:
            x = s + rng.uniform(0.5, 2)
            y = e - rng.uniform(0.5, 3)
            if y - x > 2:
                events.append(
                    {"kind": "text", "type": "dialogue", "source": a, "start": x, "end": y}
                )
        score = round(rng.uniform(5, 95), 1) if rng.random() > 0.05 else None
        cand = {**row}
        if score is not None:
            cand["score"] = score
        cands.append(cand)
        if k < n:
            r = dict(row)
            x = rng.random()
            if x < 0.07:
                r["exact"] = True
            elif x < 0.11:
                r["sticky_end" if rng.random() < 0.5 else "sticky_start"] = True
            rows.append(r)
        t = e + rng.uniform(12, 40)
    if rng.random() < 0.3:
        rng.shuffle(rows)
    frac = rng.choice([rng.uniform(0.1, 0.5), rng.uniform(0.5, 0.95), rng.uniform(1.05, 1.6)])
    return rows, cands, said, events, frac, rng.choice(BOUNDS)


def near_world(seed: int) -> World:
    """Clips of one source 0 to 3 s apart or overlapping, some exact: plans meet their
    neighbours."""
    a = helpers().A
    rng = random.Random(seed)
    n = rng.randint(3, 12)
    rows: list[Row] = []
    cands: list[Row] = []
    events: list[Row] = []
    t = 20.0
    for k in range(n):
        ln = rng.uniform(6, 30)
        s, e = round(t, 2), round(t + ln, 2)
        cid = f"c{k:02d}"
        row = {"id": cid, "source": a, "start": s, "end": e, "label": cid}
        if rng.random() < 0.3:
            x, y = s + rng.uniform(0.5, 2), e - rng.uniform(0.5, 3)
            if y - x > 2:
                events.append(
                    {"kind": "text", "type": "dialogue", "source": a, "start": x, "end": y}
                )
        cands.append({**row, "score": round(rng.uniform(5, 95), 1)})
        x = rng.random()
        if x < 0.12:
            row = {**row, "exact": True}
        elif x < 0.18:
            row = {**row, "sticky_end" if rng.random() < 0.5 else "sticky_start": True}
        rows.append(row)
        t = e + rng.choice([rng.uniform(-3, 0.5), rng.uniform(0, 3), rng.uniform(3, 12)])
    said = speech(15.0, t + 12, rng.randint(3, 8), rng)
    if rng.random() < 0.3:
        rng.shuffle(rows)
    frac = rng.choice([rng.uniform(0.3, 0.6), rng.uniform(0.6, 0.95)])
    return rows, cands, said, events, frac, rng.choice(BOUNDS)


def make_planner(family: str, said: list[Row], events: list[Row]) -> Any:
    """The test suite's ``PurePlanner``; for ``near``, plus what the export does between clips
    of one source: a plain clip's planned end stops at the next clip's planned start and its
    planned start at the end of the clip before (not a sticky edge: it stays), and a plain clip
    inside an exact one is dropped. A stand-in for the separation and tail limits of
    ``clips.plan_edges``."""
    a = helpers().A
    pure = importlib.import_module("test_assistant_cut_range").PurePlanner
    if family != "near":
        return pure({a: said}, {a: events}, 8000.0)

    class Neighbour(pure):  # type: ignore[valid-type, misc]
        def plan(self, rows: Sequence[Row], **kw: Any) -> dict[str, tuple[float, float]]:
            out = pure.plan(self, rows, **kw)
            by = sorted(rows, key=lambda r: (r["source"], r["start"], r["end"]))
            for x, y in itertools.pairwise(by):
                if x["source"] != y["source"]:
                    continue
                (xs, xe), (ys, ye) = out[x["id"]], out[y["id"]]
                if y.get("exact") and not x.get("exact") and ys <= xs and xe <= ye:
                    out[x["id"]] = (xs, xs)
                    continue
                if x.get("exact") and not y.get("exact") and xs <= ys and ye <= xe:
                    out[y["id"]] = (ys, ys)
                    continue
                if xe > ys:  # they meet: the later one's start wins unless it may not move
                    if not x.get("exact") and not x.get("sticky_end"):
                        xe = max(xs, ys)
                    elif not y.get("exact") and not y.get("sticky_start"):
                        ys = min(ye, xe)
                    out[x["id"]], out[y["id"]] = (xs, xe), (ys, ye)
            return out

    return Neighbour({a: said}, {a: events}, 8000.0)


# -- the checks -----------------------------------------------------------------------------


def violations(
    rows_in: Sequence[Row],
    edges_in: dict[str, tuple[float, float]],
    rows_out: Sequence[Row],
    planner: Any,
) -> dict[str, int]:
    """Count the protected things the fit broke, on the rows alone (each count is per clip
    edge or stretch): ``exact`` clips and ``sticky`` edges that moved; ``word`` and ``span``,
    cuts inside a word and cuts that split a dialogue stretch or event; ``dropped_dialogue`` and
    ``dropped_event``, a whole dialogue stretch or a whole event the clip played that a cut took
    out of a clip that stays (``dropped`` is either)."""
    amounts = importlib.import_module("cutpoint.assistant.amounts")
    bad = {
        "exact": 0,
        "sticky": 0,
        "word": 0,
        "span": 0,
        "dropped": 0,
        "dropped_dialogue": 0,
        "dropped_event": 0,
    }
    was = {r["id"]: r for r in rows_in}
    talks: dict[str, Any] = {}
    raws: dict[str, list[tuple[float, float, str]]] = {}
    for r in rows_out:
        b = was.get(r["id"])
        if b is None:
            continue
        if b.get("exact") and (
            abs(b["start"] - r["start"]) > 1e-6 or abs(b["end"] - r["end"]) > 1e-6
        ):
            bad["exact"] += 1
        for side in ("start", "end"):
            if b.get(f"sticky_{side}") and abs(b[side] - r[side]) > 1e-6:
                bad["sticky"] += 1
        if b.get("exact"):
            continue
        src = r["source"]
        if src not in talks:
            raws[src] = [x for x in planner.protected(src) if x[2] != "utterance"]
            talks[src] = (amounts.Talk.of(planner.words(src)), amounts.guards(raws[src]))
        talk, held = talks[src]
        ps, pe = edges_in[r["id"]]
        cuts = []
        if r["start"] > ps + 1e-3 and abs(r["start"] - b["start"]) > 1e-6:
            cuts.append(r["start"])
        if r["end"] < pe - 1e-3 and abs(r["end"] - b["end"]) > 1e-6:
            cuts.append(r["end"])
        # only an edge the op cut counts (it is sticky now and was not): an end the fit
        # lengthened is plain, and the export plans it again
        cut_s = r.get("sticky_start") and not b.get("sticky_start")
        cut_e = r.get("sticky_end") and not b.get("sticky_end")
        ns = r["start"] if cut_s and r["start"] > ps + 1e-3 else ps
        ne = r["end"] if cut_e and r["end"] < pe - 1e-3 else pe
        kinds = set()
        for g0, g1, kind in raws[src]:  # a stretch the clip played whole, cut out of the clip
            if g0 >= ps - 1e-3 and g1 <= pe + 1e-3 and (ns > g0 + 0.05 or ne < g1 - 0.05):
                kinds.add(kind)
        if kinds:
            bad["dropped"] += 1
        for kind in kinds:
            bad[f"dropped_{kind}"] += 1
        for t in cuts:
            if talk.in_word(t):
                bad["word"] += 1
            g = amounts.inside(t, held)
            if g is not None and g[0] + 0.01 < t < g[1] - 0.01:  # split, not ended at its edge
                bad["span"] += 1
    return bad


def evenness(
    rows_in: Sequence[Row],
    edges_in: dict[str, tuple[float, float]],
    rows_out: Sequence[Row],
    edges_out: dict[str, tuple[float, float]],
) -> dict[str, float | None]:
    """Of the clips a fit shortened: the shortest one left (planned seconds) and the largest
    share of one clip it took."""
    was = {r["id"] for r in rows_in}
    left: list[float] = []
    share: list[float] = []
    for r in rows_out:
        if r["id"] not in was or r["id"] not in edges_in:
            continue
        b = edges_in[r["id"]][1] - edges_in[r["id"]][0]
        a = edges_out[r["id"]][1] - edges_out[r["id"]][0]
        if b > 0 and a < b - 0.05:
            left.append(a)
            share.append((b - a) / b)
    return {
        "min_left": round(min(left), 2) if left else None,
        "max_share": round(max(share), 3) if share else None,
    }


def tolerance(target: float) -> float:
    return max(0.5, 0.03 * target)


def landed(bound: str, target: float, got: float) -> bool:
    """The window ``fit_to`` aims for: at least ``target``, up to the tolerance above it, for
    ``at_least``; up to ``target``, down to the tolerance below it, for the others."""
    if bound == "at_least":
        return target - EPS <= got <= target + tolerance(target) + EPS
    return target - tolerance(target) - EPS <= got <= target + EPS


def over_under(bound: str, target: float, got: float) -> tuple[bool, bool]:
    """(over the bound, under the bound)."""
    if bound == "at_most":
        return got > target + EPS, False
    if bound == "at_least":
        return False, got < target - EPS
    if bound == "about":
        return got > 1.15 * target, got < 0.85 * target
    return got > target + EPS, got < target - tolerance(target) - EPS


# -- one fit --------------------------------------------------------------------------------


def one_fit(family: str, seed: int) -> Row:
    """Run ``fit_to`` of the current ``cutpoint.assistant.ops`` on fit number ``seed``."""
    amounts = importlib.import_module("cutpoint.assistant.amounts")
    ops = importlib.import_module("cutpoint.assistant.ops")
    a = helpers().A
    rows, cands, said, events, frac, bound = (near_world if family == "near" else rand_world)(seed)
    planner = make_planner(family, said, events)
    durs = ops.Durations({a: 8000.0}, lambda _p: None)
    calls = [0, 0]
    real: Callable[..., dict[str, tuple[float, float]]] = planner.plan

    def counted(rs: Sequence[Row], **kw: Any) -> dict[str, tuple[float, float]]:
        calls[0] += 1
        calls[1] += len(rs)
        return real(rs, **kw)

    planner.plan = counted
    edges_in = real(rows)

    def length(rs: Sequence[Row]) -> float:
        sp = amounts.edit_map(rs, real(rs))
        return sp[-1][1] if sp else 0.0

    before = length(rows)
    target = round(max(2.0, before * frac), 1)
    score = {c["id"]: c.get("score") for c in cands}
    rec: Row = {
        "seed": seed,
        "family": family,
        "n": len(rows),
        "before": round(before, 2),
        "target": target,
        "bound": bound,
        "shortens": target < before,
    }
    t0 = time.perf_counter()
    res = ops.apply_ops(
        rows, [{"op": "fit_to", "seconds": target, "bound": bound}], cands, durs, planner=planner
    )
    rec |= {"t": round(time.perf_counter() - t0, 4), "plans": calls[0], "planned_rows": calls[1]}
    if res.error:
        rec["error"] = res.error[:200]
        return rec
    ids = [r["id"] for r in res.after]
    was = {r["id"]: r for r in rows}
    kept: list[float] = [s for s in (score.get(i) for i in ids) if s is not None]
    changed = sum(
        1
        for r in res.after
        if r["id"] in was
        and (
            abs(r["start"] - was[r["id"]]["start"]) > 1e-6
            or abs(r["end"] - was[r["id"]]["end"]) > 1e-6
        )
    )
    rec |= {
        "len": round(length(res.after), 3),
        "n_after": len(ids),
        "removed": len([i for i in was if i not in ids]),
        "changed": changed,
        "kept_sum": round(sum(kept), 1),
        "kept_mean": round(sum(kept) / len(kept), 2) if kept else None,
        "bad": violations(rows, edges_in, res.after, planner),
        **evenness(rows, edges_in, res.after, real(res.after)),
        "line": res.adjustments[0][:240] if res.adjustments else "",
    }
    return rec


# -- the tables -----------------------------------------------------------------------------


def pct(n: int, d: int) -> str:
    return f"{n} ({100 * n / d:.1f}%)" if d else "0"


def quantile(xs: Sequence[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(p * len(s)))] if s else float("nan")


def summarize(recs: Sequence[Row]) -> dict[str, Any]:
    """The figures of one set of fits, as plain numbers."""
    ok = [r for r in recs if "len" in r]
    fit = [r for r in ok if landed(r["bound"], r["target"], r["len"])]
    kept_means = [r["kept_mean"] for r in ok if r["kept_mean"] is not None]
    plans = [r["plans"] for r in recs]
    secs = [r["t"] for r in recs]
    out: dict[str, Any] = {
        "fits": len(recs),
        "errors": len(recs) - len(ok),
        "landed": len(fit),
        "over": sum(over_under(r["bound"], r["target"], r["len"])[0] for r in ok),
        "under": sum(over_under(r["bound"], r["target"], r["len"])[1] for r in ok),
        "mean_abs_miss_s": round(statistics.mean(abs(r["len"] - r["target"]) for r in ok), 3)
        if ok
        else None,
        "kept_sum_mean": round(statistics.mean(r["kept_sum"] for r in ok), 2) if ok else None,
        "kept_mean_mean": round(statistics.mean(kept_means), 2) if kept_means else None,
        "removed_mean": round(statistics.mean(r["removed"] for r in ok), 3) if ok else None,
        "changed_mean": round(statistics.mean(r["changed"] for r in ok), 3) if ok else None,
        "under_2s": sum(r["min_left"] is not None and r["min_left"] < 2.0 for r in ok),
        "over_80_pct_off_one": sum((r["max_share"] or 0) > 0.8 for r in ok),
        "landed_without_dropping": sum(r["bad"]["dropped"] == 0 for r in fit),
        "bad_fits": {
            k: sum(r["bad"][k] > 0 for r in ok)
            for k in (
                "exact",
                "sticky",
                "word",
                "span",
                "dropped",
                "dropped_dialogue",
                "dropped_event",
            )
        },
        "by_bound": {
            b: {
                "fits": sum(r["bound"] == b for r in recs),
                "landed": sum(r["bound"] == b for r in fit),
            }
            for b in BOUNDS
        },
        "time_median_s": round(statistics.median(secs), 4) if secs else None,
        "time_p95_s": round(quantile(secs, 0.95), 3) if secs else None,
        "time_max_s": round(max(secs), 2) if secs else None,
        "time_total_s": round(sum(secs), 1),
        "plans_median": statistics.median(plans) if plans else None,
        "plans_p95": quantile(plans, 0.95) if plans else None,
        "plans_max": max(plans) if plans else None,
        "planned_rows_total": sum(r["planned_rows"] for r in recs),
    }
    return out


def table(title: str, s: dict[str, Any]) -> str:
    """One set of fits as a markdown table."""
    n = s["fits"]
    if not n:
        return f"### {title}: no fits\n"
    done = n - s["errors"]
    rows = [
        ("errors (no fit made)", s["errors"]),
        ("landed in its bound's window", pct(s["landed"], n)),
        ("over the bound", pct(s["over"], n)),
        ("under the bound", pct(s["under"], n)),
        (
            "landed without cutting a kept stretch out of a clip",
            pct(s["landed_without_dropping"], n),
        ),
        ("mean abs(len - T) s", s["mean_abs_miss_s"]),
        ("mean kept score sum", s["kept_sum_mean"]),
        ("mean kept score (per-fit mean)", s["kept_mean_mean"]),
        ("mean clips removed", s["removed_mean"]),
        ("mean clips changed (edges moved)", s["changed_mean"]),
        ("fits that leave a shortened clip under 2 s", pct(s["under_2s"], done)),
        ("fits that take over 80% off one clip", pct(s["over_80_pct_off_one"], done)),
        ("protected broken: exact clip moved", f"{s['bad_fits']['exact']} fits"),
        ("protected broken: sticky edge moved", f"{s['bad_fits']['sticky']} fits"),
        ("protected broken: cut inside a word", f"{s['bad_fits']['word']} fits"),
        ("protected broken: dialogue stretch or event split", f"{s['bad_fits']['span']} fits"),
        (
            "a whole dialogue stretch cut out of a clip that stays",
            f"{s['bad_fits']['dropped_dialogue']} fits",
        ),
        ("a whole event cut out of a clip that stays", f"{s['bad_fits']['dropped_event']} fits"),
        ("either of those", f"{s['bad_fits']['dropped']} fits"),
        ("time median s", f"{s['time_median_s']:.3f}"),
        ("time p95 s", f"{s['time_p95_s']:.3f}"),
        ("time max s", f"{s['time_max_s']:.2f}"),
        ("time total s", f"{s['time_total_s']:.0f}"),
        ("plan calls median", f"{s['plans_median']:.0f}"),
        ("plan calls p95", f"{s['plans_p95']:.0f}"),
        ("plan calls max", f"{s['plans_max']}"),
        ("rows planned, total", f"{s['planned_rows_total']}"),
    ]
    lines = [f"### {title}: {n} fits", "", "| | main |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in rows]
    lines += ["", "Landed per bound:", "", "| bound | fits | landed |", "|---|---|---|"]
    lines += [
        f"| {b} | {v['fits']} | {pct(v['landed'], v['fits'])} |" for b, v in s["by_bound"].items()
    ]
    return "\n".join(lines) + "\n"


def report(recs: Sequence[Row]) -> tuple[str, dict[str, Any]]:
    """The tables (all fits, then the fits that shorten) and the summaries behind them."""
    short = [r for r in recs if r["shortens"]]
    summary = {"all": summarize(recs), "shortening": summarize(short)}
    text = "\n".join(
        [
            table("All fits", summary["all"]),
            table("Shortening fits (target under the length)", summary["shortening"]),
        ]
    )
    return text, summary


# -- command line ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Random fit_to evaluation of cutpoint.assistant.ops.")
    ap.add_argument("--seed", type=int, default=0, help="first seed (fit k is seed SEED + k)")
    ap.add_argument("--n", type=int, default=DEFAULT_N, help="number of fits")
    ap.add_argument("--family", choices=FAMILIES, default="rand", help="kind of edit")
    ap.add_argument("--json", metavar="OUT", help="write the per-fit records and the summary")
    args = ap.parse_args(argv)
    recs = [one_fit(args.family, s) for s in range(args.seed, args.seed + args.n)]
    text, summary = report(recs)
    print(f"fit_eval: family {args.family}, seeds {args.seed} to {args.seed + args.n - 1}\n")
    print(text)
    if args.json:
        doc = {
            "family": args.family,
            "seed": args.seed,
            "n": args.n,
            "summary": summary,
            "fits": recs,
        }
        Path(args.json).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
