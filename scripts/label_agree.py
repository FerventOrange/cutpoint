"""Development labelling (#1392): how well two keep/skip label sets of the same pool agree, for
example a drafter's labels against the owner's. Not part of the package; it reads the pool and
the two label files and writes nothing except ``--json``.

Usage::

    uv run --offline python scripts/label_agree.py --pool pool.json --owner labels/owner.json \\
        --draft labels/draft.json --min-kappa 0.6 --min-agreement 0.85 --min-coverage 0.9 \\
        --judge lower

Label files are the ``scripts/moment_eval.py`` format (times may be ``"mm:ss"`` strings, as
``scripts/bench.py`` reads them), with an optional ``unsure`` list of ranges in seconds, as
``scripts/label_review.py`` writes it. ``reference`` ranges are not used.

- Each pool moment gets each file's label: ``keep``, ``skip`` or ``unsure`` when ranges of one
  of these lists hit it by the moment-eval overlap rule (:func:`moment_eval.hit`, overlap at
  least ``--min-overlap`` of the shorter one, default 0.5); ``conflict`` when ranges of more
  than one list do; ``missing`` when none does. Ranges that hit no moment are counted as
  outside the pool.
- The metrics are over the moments both files call keep or skip: the counts of each pair
  (owner keep and draft keep, ...), the agreement share, Cohen's kappa (none when both files
  give one label to every moment), and the draft's keep precision (of the moments the draft
  keeps, the share the owner keeps) and keep recall (of the moments the owner keeps, the share
  the draft keeps).
- ``coverage``: those moments as a share of the moments the owner calls keep or skip, so a
  draft that labels only a few moments cannot pass on them.
- 95% interval of each metric: ``--runs`` resamples of those moments with replacement (default
  1000, ``--seed`` default 7), the 2.5th and 97.5th percentiles (nearest rank) of the
  resamples where the metric is defined; the report gives how many resamples it was not.
- Verdict, only with thresholds (``--min-agreement``, ``--min-kappa``, ``--min-keep-precision``,
  ``--min-keep-recall``, ``--min-coverage``): ACCEPT when every given one is met, else REJECT.
  Any threshold needs ``--min-coverage`` and ``--judge``, which says what the metrics are held
  to: ``estimate`` (the value) or ``lower`` (the interval's lower end). ``coverage`` is held to
  its value either way. A metric with no value fails its threshold, and so, with ``lower``, does
  one that was not defined in more than 2.5% of the resamples (it has no lower end).

Exit codes: 0 done (or ACCEPT), 1 error, 2 bad arguments, 3 REJECT.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

KINDS = ("keep", "skip", "unsure")
METRICS = ("agreement", "kappa", "keep_precision", "keep_recall")
THRESHOLDS = (*METRICS, "coverage")
UNDEFINED_SHARE = 0.025  # under --judge lower, more undefined resamples: no lower end
JUDGES = ("estimate", "lower")

Range = tuple[float, float]


def _load_label_pool() -> Any:
    """``scripts/label_pool.py`` (a sibling script, not a package module)."""
    name = "label_pool"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).resolve().with_name("label_pool.py")
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


lp = _load_label_pool()
me = lp.me
bench = lp.load_sibling("bench")


# -- labels per moment -------------------------------------------------------------------------


def load_set(path: Path, pool: dict[str, Any]) -> dict[str, list[Range]]:
    """The ``keep``, ``skip`` and ``unsure`` ranges of a label file of the pool's source.

    Raises:
        ValueError: Not a label file (:func:`bench.load_label_file`), or one of another source.
    """
    labels, _ = bench.load_label_file(path)
    if labels["video"].lower() != pool["video"].lower():
        raise ValueError(f"{path}: labels of {labels['video']!r}, the pool is of {pool['video']!r}")
    stated = labels["duration"]
    if stated and abs(stated - float(pool["duration"])) > me.DURATION_TOLERANCE_S:
        raise ValueError(
            f"{path}: says {stated:.1f} s, the pool's source is {pool['duration']:.1f} s"
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    unsure = me._ranges(raw.get("unsure"), "unsure", str(path))
    return {"keep": labels["keep"], "skip": labels["skip"], "unsure": unsure}


def per_moment(
    moments: Sequence[dict[str, Any]], ranges: dict[str, list[Range]], min_overlap: float
) -> tuple[dict[str, str], int]:
    """Each moment's label (``keep``, ``skip``, ``unsure``, ``conflict`` or ``missing``) and the
    number of ranges that hit no moment."""
    spans = {m["id"]: (float(m["start"]), float(m["end"])) for m in moments}
    out = {}
    for mid, span in spans.items():
        kinds = [k for k in KINDS if any(me.hit(span, r, min_overlap) for r in ranges[k])]
        out[mid] = kinds[0] if len(kinds) == 1 else "conflict" if kinds else "missing"
    outside = sum(
        not any(me.hit(span, r, min_overlap) for span in spans.values())
        for k in KINDS
        for r in ranges[k]
    )
    return out, outside


# -- metrics -----------------------------------------------------------------------------------


def _share(num: int, den: int) -> float | None:
    return num / den if den else None


def metrics(pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Counts and :data:`METRICS` of (owner, draft) keep/skip pairs."""
    kk = sum(1 for p in pairs if p == ("keep", "keep"))
    ks = sum(1 for p in pairs if p == ("keep", "skip"))
    sk = sum(1 for p in pairs if p == ("skip", "keep"))
    ss = sum(1 for p in pairs if p == ("skip", "skip"))
    n = kk + ks + sk + ss
    agree = _share(kk + ss, n)
    kappa = None
    if n:
        owner_keep, draft_keep = (kk + ks) / n, (kk + sk) / n
        chance = owner_keep * draft_keep + (1 - owner_keep) * (1 - draft_keep)
        if chance < 1:
            kappa = (agree - chance) / (1 - chance)
    return {
        "moments": n,
        "counts": {"keep_keep": kk, "keep_skip": ks, "skip_keep": sk, "skip_skip": ss},
        "agreement": agree,
        "kappa": kappa,
        "keep_precision": _share(kk, kk + sk),
        "keep_recall": _share(kk, kk + ks),
    }


def bootstrap(pairs: Sequence[tuple[str, str]], runs: int, seed: int) -> dict[str, dict[str, Any]]:
    """Per metric, the 2.5th and 97.5th percentile over ``runs`` resamples of ``pairs`` with
    replacement (the resamples where it is defined), and how many it was not defined in."""
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {name: [] for name in METRICS}
    for _ in range(runs if pairs else 0):
        got = metrics(rng.choices(pairs, k=len(pairs)))
        for name in METRICS:
            if got[name] is not None:
                samples[name].append(got[name])
    return {
        name: {
            "low": me.percentile(v, 0.025) if v else None,
            "high": me.percentile(v, 0.975) if v else None,
            "undefined": (runs if pairs else 0) - len(v),
        }
        for name, v in samples.items()
    }


def judge(
    result: dict[str, Any], thresholds: dict[str, float], on: str | None, runs: int
) -> dict[str, Any] | None:
    """The verdict against ``thresholds`` (:data:`THRESHOLDS` name -> minimum): the metrics
    held to the value (``on`` ``estimate``) or the interval's lower end (``lower``), which a
    metric undefined in more than :data:`UNDEFINED_SHARE` of the ``runs`` resamples does not
    have; ``coverage`` held to its value. None without thresholds."""
    if not thresholds:
        return None
    fails = []
    for name, least in thresholds.items():
        if name == "coverage" or on == "estimate":
            value = result[name]
        else:
            iv = result["interval"][name]
            value = None if iv["undefined"] > UNDEFINED_SHARE * runs else iv["low"]
        if value is None:
            fails.append(f"{name}: no value (limit {least:g})")
        elif value < least:
            fails.append(f"{name}: {value:.3f} below {least:g}")
    return {
        "verdict": "reject" if fails else "accept",
        "judge": on,
        "thresholds": thresholds,
        "failures": fails,
    }


def compare(
    pool: dict[str, Any],
    owner: dict[str, list[Range]],
    draft: dict[str, list[Range]],
    *,
    min_overlap: float,
    runs: int,
    seed: int,
) -> dict[str, Any]:
    """The draft's labels against the owner's over the pool's moments."""
    moments = pool["moments"]
    own, own_out = per_moment(moments, owner, min_overlap)
    dra, dra_out = per_moment(moments, draft, min_overlap)
    pairs = [
        (own[m["id"]], dra[m["id"]])
        for m in moments
        if own[m["id"]] in ("keep", "skip") and dra[m["id"]] in ("keep", "skip")
    ]

    def tally(labels: dict[str, str], outside: int) -> dict[str, int]:
        names = (*KINDS, "conflict", "missing")
        return {k: sum(1 for v in labels.values() if v == k) for k in names} | {
            "outside_pool": outside
        }

    owner_scored = sum(1 for v in own.values() if v in ("keep", "skip"))
    return {
        "pool_moments": len(moments),
        "owner": tally(own, own_out),
        "draft": tally(dra, dra_out),
        "coverage": _share(len(pairs), owner_scored),
        **metrics(pairs),
        "interval": bootstrap(pairs, runs, seed),
    }


# -- output ------------------------------------------------------------------------------------


def _v(x: float | None) -> str:
    return "-" if x is None else f"{x:.3f}"


def report_lines(data: dict[str, Any]) -> list[str]:
    r = data["result"]
    c = r["counts"]
    lines = [
        f"label agreement: pool {data['pool']} ({r['pool_moments']} moments)",
        f"  owner {data['owner_file']}, draft {data['draft_file']}",
        f"  overlap >= {data['min_overlap']:.0%} of the shorter; seed {data['seed']}, "
        f"{data['runs']} resamples",
    ]
    for who in ("owner", "draft"):
        t = r[who]
        lines.append(
            f"  {who}: {t['keep']} keep, {t['skip']} skip, {t['unsure']} unsure, "
            f"{t['conflict']} conflict, {t['missing']} missing; "
            f"{t['outside_pool']} range(s) outside the pool"
        )
    lines += [
        f"  moments both call keep or skip: {r['moments']} (coverage {_v(r['coverage'])} of "
        f"the owner's {r['owner']['keep'] + r['owner']['skip']})",
        f"    owner keep: draft keep {c['keep_keep']}, draft skip {c['keep_skip']}",
        f"    owner skip: draft keep {c['skip_keep']}, draft skip {c['skip_skip']}",
    ]
    for name in METRICS:
        iv = r["interval"][name]
        lines.append(
            f"  {name:<15} {_v(r[name]):>6}  (95% {_v(iv['low'])} to {_v(iv['high'])}; "
            f"undefined in {iv['undefined']} resamples)"
        )
    v = data["verdict"]
    if v is None:
        lines.append("  verdict: none (no thresholds given)")
    else:
        on = "value" if v["judge"] == "estimate" else "lower end of the 95% interval"
        lines.append(f"  verdict: {v['verdict'].upper()} (thresholds held to the {on})")
        lines += [f"    - {f}" for f in v["failures"]]
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pool", type=Path, required=True, help="the pool file (label_pool.py)")
    ap.add_argument("--owner", type=Path, required=True, help="the owner's label file")
    ap.add_argument("--draft", type=Path, required=True, help="the label file to check")
    ap.add_argument(
        "--min-overlap", type=float, default=me.DEFAULT_MIN_OVERLAP, help="hit rule (0.5)"
    )
    ap.add_argument("--runs", type=int, default=me.DEFAULT_RUNS, help="resamples (1000)")
    ap.add_argument("--seed", type=int, default=me.DEFAULT_SEED, help="resample seed (7)")
    for name in THRESHOLDS:
        ap.add_argument(f"--min-{name.replace('_', '-')}", type=float, metavar="X")
    ap.add_argument("--judge", choices=JUDGES, help="hold the thresholds to: " + ", ".join(JUDGES))
    ap.add_argument("--json", type=Path, metavar="FILE", help="write the results as JSON here")
    ap.add_argument("-v", "--verbose", action="store_true", help="debug output")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    thresholds = {
        name: getattr(args, f"min_{name}")
        for name in THRESHOLDS
        if getattr(args, f"min_{name}") is not None
    }
    if thresholds and args.judge is None:
        ap.error("thresholds need --judge estimate or --judge lower")
    if thresholds and "coverage" not in thresholds:
        ap.error("thresholds need --min-coverage (the share of the owner's moments compared)")
    if args.judge is not None and not thresholds:
        ap.error("--judge needs at least one threshold")
    if args.runs < 1:
        ap.error("--runs must be at least 1")
    if not 0 < args.min_overlap <= 1:
        ap.error("--min-overlap must be above 0 and at most 1")
    try:
        pool = lp.load_pool(args.pool)
        owner = load_set(args.owner, pool)
        draft = load_set(args.draft, pool)
    except (OSError, ValueError, KeyError) as err:  # JSONDecodeError is a ValueError
        logger.error("%s", err)
        return 1
    result = compare(
        pool, owner, draft, min_overlap=args.min_overlap, runs=args.runs, seed=args.seed
    )
    data = {
        "pool": str(args.pool),
        "owner_file": str(args.owner),
        "draft_file": str(args.draft),
        "min_overlap": args.min_overlap,
        "runs": args.runs,
        "seed": args.seed,
        "result": result,
        "verdict": judge(result, thresholds, args.judge, args.runs),
    }
    print("\n".join(report_lines(data)))
    if args.json:
        try:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        except OSError as err:
            logger.error("%s", err)
            return 1
        logger.info("Wrote %s", args.json)
    return 3 if data["verdict"] and data["verdict"]["verdict"] == "reject" else 0


if __name__ == "__main__":
    sys.exit(main())
