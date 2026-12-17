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

- ``rand``: 2 to 14 clips over running speech, some of them a dialogue stretch, some with a
  payoff event (a one-second multikill, from a random stream of its own), 7% exact clips,
  4% with a sticky edge, a random bound, targets from 10% to 160% of the edit. Fit number ``k``
  is seed ``k``, so a run is comparable with another run of the same seeds.
- ``near``: 3 to 12 clips of one source 0 to 3 s apart or overlapping, 12% exact, some with a
  dialogue stretch or a payoff event, under a planner
  where a clip's planned end stops at its neighbour.

The tables count a fit as *landed* when the planned length is inside the bound's window (the
one ``fit_to`` itself aims for, ``amounts.fit_window``: never over for at_most, never under for
at_least), and check the protected rules: an exact clip or a sticky edge that moved, or a clip
with one removed; a cut inside a word; a cut inside a dialogue stretch or an event; and a whole
dialogue stretch or event that a cut took out of a clip that stays. The word and stretch tests
are computed in this script from the planner's words and protected spans with fixed margins, not
with the op's helpers; which spans are protected still comes from the planner (the test suite's
``PurePlanner``, which asks the product's event rules).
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
PROGRESS_EVERY = 200
EPS = 0.05  # seconds of slack past a soft edge of the landing window
HARD_EPS = 1e-6  # past a hard edge (never over at_most, never under at_least): rounding only
WORD_EDGE_S = 0.05  # a cut this close to a word's edge is outside the word
LEAD_BREATH_S = 0.15  # kept before a protected span
BREATH_S = 0.4  # kept after it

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


def payoffs(seed: int, source: str, clips: Sequence[tuple[float, float]]) -> list[Row]:
    """A payoff event (an on-screen multikill, one second long) inside some of the clips
    ``(start, end)``. It has a random stream of its own, so adding it leaves the rest of a world
    as it was for the same seed."""
    rng = random.Random(f"{seed}-events")
    out: list[Row] = []
    for s, e in clips:
        if rng.random() < 0.3 and e - s >= 6:
            x = s + rng.uniform(1.0, e - s - 3.0)
            out.append(
                {"kind": "ocr", "type": "multikill", "source": source, "start": x, "end": x + 1.0}
            )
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
    spans: list[tuple[float, float]] = []
    t = 20.0
    for k in range(n + unused):
        ln = rng.choice([rng.uniform(4, 15), rng.uniform(10, 35), rng.uniform(30, 70)])
        s = round(t, 2)
        e = round(s + ln, 2)
        cid = f"c{k:02d}"
        row = {"id": cid, "source": a, "start": s, "end": e, "label": cid}
        spans.append((s, e))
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
    events += payoffs(seed, a, spans)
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
    spans: list[tuple[float, float]] = []
    t = 20.0
    for k in range(n):
        ln = rng.uniform(6, 30)
        s, e = round(t, 2), round(t + ln, 2)
        cid = f"c{k:02d}"
        row = {"id": cid, "source": a, "start": s, "end": e, "label": cid}
        spans.append((s, e))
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
    events += payoffs(seed, a, spans)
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


Guard = tuple[float, float, set[str]]


def guards(spans: Sequence[tuple[float, float, str]]) -> list[Guard]:
    """The protected spans with a lead breath before and a breath after, those that meet merged
    (with all their kinds): where a cut may not fall inside. The margins are fixed here."""
    out: list[Guard] = []
    for start, end, kind in sorted(spans):
        lo, hi = start - LEAD_BREATH_S, end + BREATH_S
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi), out[-1][2] | {kind})
        else:
            out.append((lo, hi, {kind}))
    return out


def in_word(t: float, words: Sequence[Row]) -> bool:
    """Whether ``t`` is inside a word, more than ``WORD_EDGE_S`` from both its edges."""
    return any(w["start"] + WORD_EDGE_S < t < w["end"] - WORD_EDGE_S for w in words)


def violations(
    rows_in: Sequence[Row],
    edges_in: dict[str, tuple[float, float]],
    rows_out: Sequence[Row],
    planner: Any,
) -> dict[str, int]:
    """Count the protected things the fit broke (each count is per clip, edge or stretch):

    - ``exact`` and ``sticky``: an exact clip or a sticky edge that moved; ``exact_removed`` and
      ``sticky_removed``: a clip with either removed (an exact piece of a tightened clip may go,
      with its clip);
    - ``word``: a cut inside a word; ``span``, ``span_dialogue``, ``span_event``: a cut inside a
      dialogue stretch or an event (with its breaths), which splits it;
    - ``dropped``, ``dropped_dialogue``, ``dropped_event``: a whole dialogue stretch or event the
      clip played that now lies outside the clip's new range, in a clip that stays;
    - ``shared_split``: a dialogue stretch across the edge of two touching clips (neither plays
      it whole) that lost part of itself: one of the two removed, or a part cut off.

    The word and stretch tests are made here, from the planner's words and protected spans and
    fixed margins, so a change to the op's own helpers cannot change them."""
    bad: dict[str, int] = dict.fromkeys(
        (
            "exact",
            "sticky",
            "exact_removed",
            "sticky_removed",
            "word",
            "span",
            "span_dialogue",
            "span_event",
            "dropped",
            "dropped_dialogue",
            "dropped_event",
            "shared_split",
        ),
        0,
    )
    was = {r["id"]: r for r in rows_in}
    kept = {r["id"] for r in rows_out}
    for rid, b in was.items():
        if rid in kept:
            continue
        if b.get("exact") and not b.get("piece_of"):
            bad["exact_removed"] += 1
        if b.get("sticky_start") or b.get("sticky_end"):
            bad["sticky_removed"] += 1
    words: dict[str, list[Row]] = {}
    raws: dict[str, list[tuple[float, float, str]]] = {}
    now: dict[str, tuple[float, float]] = {}  # each kept clip's range after the fit
    held: dict[str, list[Guard]] = {}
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
        if src not in raws:
            words[src] = planner.words(src)
            raws[src] = [x for x in planner.protected(src) if x[2] != "utterance"]
            held[src] = guards(raws[src])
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
        now[r["id"]] = (ns, ne)
        out_of = set()
        for g0, g1, kind in raws[src]:
            # a stretch the clip played whole that now lies outside its range (a stretch only
            # trimmed is a split, counted below from the cut)
            if (
                g0 >= ps - 1e-3
                and g1 <= pe + 1e-3
                and (ns >= g1 - WORD_EDGE_S or ne <= g0 + WORD_EDGE_S)
            ):
                out_of.add(kind)
        if out_of:
            bad["dropped"] += 1
        for kind in out_of:
            bad[f"dropped_{kind}"] += 1
        for t in cuts:
            if in_word(t, words[src]):
                bad["word"] += 1
            for g0, g1, kinds in held[src]:
                if g0 + 0.01 < t < g1 - 0.01:  # split, not ended at its edge
                    bad["span"] += 1
                    for kind in kinds:
                        bad[f"span_{kind}"] += 1
                    break
    placed = sorted(
        ((edges_in[r["id"]], r) for r in rows_in if r["id"] in edges_in), key=lambda x: x[0]
    )
    for k, ((a1, b1), r1) in enumerate(placed):
        for (a2, b2), r2 in placed[k + 1 :]:
            if a2 > b1 + 1e-3 or r2["source"] != r1["source"]:
                continue
            for g0, g1, kind in planner.protected(r1["source"]):
                whole = (g0 >= a1 - 1e-3 and g1 <= b1 + 1e-3) or (
                    g0 >= a2 - 1e-3 and g1 <= b2 + 1e-3
                )
                if kind != "dialogue" or whole or not (g0 < min(b1, b2) and g1 > max(a2, a1)):
                    continue
                parts = [(r1["id"], max(g0, a1), min(g1, b1)), (r2["id"], max(g0, a2), min(g1, b2))]
                if any(
                    rid not in kept
                    or (
                        rid in now
                        and (now[rid][0] > p0 + WORD_EDGE_S or now[rid][1] < p1 - WORD_EDGE_S)
                    )
                    for rid, p0, p1 in parts
                ) and any(rid in kept for rid, _p0, _p1 in parts):
                    bad["shared_split"] += 1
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
    """Whether ``got`` is in the window ``fit_to`` aims for (``amounts.fit_window``): exact and
    about, from the tolerance under ``target`` to ``EPS`` over it; at_most, the same but never
    over (``HARD_EPS`` for rounding); at_least, never under it, up to the tolerance over."""
    tol = tolerance(target)
    if bound == "at_least":
        return target - HARD_EPS <= got <= target + tol + EPS
    high = target + HARD_EPS if bound == "at_most" else target + EPS
    return target - tol - EPS <= got <= high


def over_under(bound: str, target: float, got: float) -> tuple[bool, bool]:
    """(over the bound, under the bound)."""
    if bound == "at_most":
        return got > target + HARD_EPS, False
    if bound == "at_least":
        return False, got < target - HARD_EPS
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
        "len": round(length(res.after), 6),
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
                "exact_removed",
                "sticky_removed",
                "word",
                "span",
                "span_dialogue",
                "span_event",
                "dropped",
                "dropped_dialogue",
                "dropped_event",
                "shared_split",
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
        ("protected broken: exact clip removed", f"{s['bad_fits']['exact_removed']} fits"),
        ("protected broken: sticky edge moved", f"{s['bad_fits']['sticky']} fits"),
        (
            "protected broken: clip with a sticky edge removed",
            f"{s['bad_fits']['sticky_removed']} fits",
        ),
        ("protected broken: cut inside a word", f"{s['bad_fits']['word']} fits"),
        ("a cut into a dialogue stretch", f"{s['bad_fits']['span_dialogue']} fits"),
        ("a cut into an event", f"{s['bad_fits']['span_event']} fits"),
        (
            "a whole dialogue stretch cut out of a clip that stays",
            f"{s['bad_fits']['dropped_dialogue']} fits",
        ),
        ("a whole event cut out of a clip that stays", f"{s['bad_fits']['dropped_event']} fits"),
        ("a whole stretch or event cut out (either)", f"{s['bad_fits']['dropped']} fits"),
        (
            "a dialogue stretch across touching clips split",
            f"{s['bad_fits']['shared_split']} fits",
        ),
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
    recs: list[Row] = []
    for s in range(args.seed, args.seed + args.n):
        recs.append(one_fit(args.family, s))
        if len(recs) % PROGRESS_EVERY == 0:
            print(f"fit_eval: {len(recs)} of {args.n} fits", file=sys.stderr, flush=True)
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
