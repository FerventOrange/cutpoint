"""Development labelling (#1392): the pool of moments to grade keep or skip for one analysed
source. Not part of the package; it reads the projects' ``highlights.json`` and writes only the
pool file.

Usage::

    uv run --offline python scripts/label_pool.py --video race-1.mp4 --project runs/base/race-1 \\
        --project runs/novis/race-1 --top 30 --max-moment 30 --random-share 0.25 --seed 7 \\
        --max-moments 20 --out pool.json

The pool is the union of the ``--top`` best candidates of each ``--project`` (one analysis of the
source per variant, ranked as :func:`moment_eval.load_project` ranks them: best score first,
visual pool candidates left out) and random windows from the rest of the source, so labels do
not depend on one variant's candidates and include real skips:

- Candidate windows that overlap or touch are merged into one moment (their union,
  :func:`cutpoint.intervals.merge`), which lists every window it came from.
- A merged moment longer than ``--max-moment`` seconds is split into the fewest equal pieces
  that are each at most that long; each piece is graded on its own and lists every window of
  the merged moment. A moment exactly that long is not split.
- Random windows take their lengths from the candidate moments after the split (drawn with
  replacement), so they look like them and are never longer than ``--max-moment``. They never
  share time with a pooled candidate moment or with each other; lower-ranked candidates (past
  ``--top``) are not avoided. Their number is ``--random-share`` of the whole pool (0.25: one
  in four moments), rounded. When a length no longer fits the free time another drawn length
  is tried; when none fits, fewer random windows are made and the script says so.
- ``--max-moments N`` (optional; no cap without it) caps the pool. When it has more than N
  moments, ``r = round(N * share)`` random windows (at most as many as were made) and ``c = N -
  r`` candidate moments (at most as many as there are; the random windows then fill up to N)
  are kept. Each kind is thinned by the same rule (:func:`spread`): of its ``n`` moments in
  time order, the ones at indices ``(j * n + o) // k`` for ``j = 0 .. k-1`` are kept, with
  the offset ``o`` drawn from ``0 .. n-1`` by ``--seed``. So the kept candidates are spread
  evenly over all candidate moments in time order, whatever their variant or rank, and the
  pieces of one split moment keep their share (``k * pieces / n``, rounded down or up). The
  ids are numbered over the moments kept.
- The same projects, options and ``--seed`` give the same pool.

The pool file (keep it out of the repository: it describes private footage)::

    {"kind": "cutpoint-label-pool", "schema": 1, "video": "race-1.mp4", "duration": 3600.0,
     "seed": 7, "top": 30, "max_moment": 30.0, "random_share": 0.25,
     "projects": ["runs/base/race-1"],
     "moments": [{"id": "m001", "start": 100.0, "end": 110.0,
                  "from": [{"project": "runs/base/race-1", "rank": 3}]},
                 {"id": "m002", "start": 400.0, "end": 409.5, "from": [{"random": true}]}]}

Moments are in time order; ``from`` is where each came from (``rank`` 1 is the best
candidate). With ``--max-moments`` the file also has ``"cap": {"max_moments": 20,
"dropped": 36}`` (the number of moments left out; 0 when the pool was not larger).
``scripts/label_review.py`` never shows it. The script refuses to overwrite an existing pool
file.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import logging
import math
import random
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cutpoint import cache
from cutpoint.intervals import merge

logger = logging.getLogger(__name__)

KIND = "cutpoint-label-pool"
SCHEMA = 1
ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

Range = tuple[float, float]


def load_sibling(name: str) -> Any:
    """``scripts/<name>.py`` (a sibling script, not a package module), loaded once."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).resolve().with_name(f"{name}.py")
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


me = load_sibling("moment_eval")


# -- pooling -----------------------------------------------------------------------------------


def merge_windows(windows: Sequence[Range]) -> list[Range]:
    """The moments that candidate ``windows`` make before the split: overlapping or touching
    ones become their union (:func:`cutpoint.intervals.merge`)."""
    return merge(windows)


def split_moment(span: Range, limit: float) -> list[Range]:
    """``span`` cut into the fewest equal pieces that are each at most ``limit`` long (one
    piece when it is no longer); the pieces cover it exactly, end to end."""
    a, b = span
    n = max(1, math.ceil((b - a) / limit))
    while (b - a) / n > limit:  # float rounding of the division
        n += 1
    edges = [a + (b - a) * i / n for i in range(n)] + [b]
    return list(itertools.pairwise(edges))


def candidate_moments(
    ranked: Sequence[tuple[str, Sequence[Range]]], top: int, duration: float, limit: float
) -> list[dict[str, Any]]:
    """The ``top`` best windows of each project's ranked candidates (``(project, windows)``,
    best first), cut to ``[0, duration]``, merged (:func:`merge_windows`) and split to at most
    ``limit`` seconds (:func:`split_moment`). Each moment lists the windows of the merged
    moment it is part of (``project``, ``rank`` from 1)."""
    windows = []
    for project, cands in ranked:
        for rank, (a, b) in enumerate(cands[:top], 1):
            a, b = max(0.0, a), min(duration, b)
            if b > a:
                windows.append((a, b, {"project": project, "rank": rank}))
    windows.sort(key=lambda w: (w[0], w[1]))
    moments = []
    for lo, hi in merge_windows([(a, b) for a, b, _ in windows]):
        origins = [o for a, b, o in windows if a < hi and lo < b]
        moments += [
            {"start": a, "end": b, "from": [dict(o) for o in origins]}
            for a, b in split_moment((lo, hi), limit)
        ]
    return moments


def free_gaps(taken: Sequence[Range], duration: float) -> list[Range]:
    """The parts of ``[0, duration]`` outside ``taken`` (sorted, merged)."""
    out, t = [], 0.0
    for a, b in merge(taken):
        if a > t:
            out.append((t, a))
        t = max(t, b)
    if t < duration:
        out.append((t, duration))
    return out


def place(rng: random.Random, length: float, gaps: Sequence[Range]) -> Range | None:
    """A window of ``length`` at a uniform position among the places it fits in ``gaps``;
    None when it fits nowhere."""
    room = [(a, b - length) for a, b in gaps if b - a >= length]
    if not room:
        return None
    total = sum(hi - lo for lo, hi in room)
    if total <= 0:  # only exact fits
        lo, _ = room[rng.randrange(len(room))]
        return lo, lo + length
    u = rng.uniform(0.0, total)
    for lo, hi in room:
        if u <= hi - lo:
            start = lo + u
            return start, start + length
        u -= hi - lo
    lo, hi = room[-1]
    return hi, hi + length


def random_windows(
    moments: Sequence[Range], share: float, duration: float, seed: int
) -> list[Range]:
    """Random windows for a pool whose candidate moments are ``moments``: ``share`` of the
    whole pool, lengths drawn from the moments', never sharing time with a moment or with
    each other. Fewer when the free time runs out."""
    if not moments or share <= 0:
        return []
    want = round(len(moments) * share / (1 - share))
    lengths = [b - a for a, b in moments]
    rng = random.Random(seed)
    taken = list(moments)
    out: list[Range] = []
    for _ in range(want):
        gaps = free_gaps(taken, duration)
        length = rng.choice(lengths)
        if not any(b - a >= length for a, b in gaps):
            fitting = [n for n in lengths if any(b - a >= n for a, b in gaps)]
            if not fitting:
                break
            length = rng.choice(fitting)
        window = place(rng, length, gaps)
        assert window is not None
        out.append(window)
        taken.append(window)
    if len(out) < want:
        logger.warning(
            "Only %d of %d random windows fit the time outside the candidates", len(out), want
        )
    return out


def spread(n: int, k: int, rng: random.Random) -> list[int]:
    """``k`` of the indices ``0 .. n-1`` spread evenly (systematic sampling): ``(j * n + o) //
    k`` for ``j = 0 .. k-1``, ``o`` drawn from ``0 .. n-1``. Any run of ``m`` consecutive
    indices gets ``m * k / n`` of them, rounded down or up. All of them when ``k >= n``."""
    if k >= n:
        return list(range(n))
    if k <= 0:
        return []
    o = rng.randrange(n)
    return [(j * n + o) // k for j in range(k)]


def cap_moments(
    cands: Sequence[dict[str, Any]],
    rand: Sequence[dict[str, Any]],
    limit: int,
    share: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """At most ``limit`` of the candidate moments ``cands`` and random windows ``rand`` (each
    in time order), as the module docstring says: the random share kept as close to ``share``
    as the counts allow, each kind thinned by :func:`spread`."""
    if len(cands) + len(rand) <= limit:
        return list(cands), list(rand)
    r = min(len(rand), round(limit * share))
    c = min(len(cands), limit - r)
    r = min(len(rand), limit - c)
    rng = random.Random(f"label-pool-cap-{seed}")
    return [cands[i] for i in spread(len(cands), c, rng)], [
        rand[i] for i in spread(len(rand), r, rng)
    ]


def build_pool(
    video: str,
    projects: Sequence[Path],
    top: int,
    share: float,
    seed: int,
    max_moment: float,
    max_moments: int | None = None,
) -> dict[str, Any]:
    """The pool of ``video`` from the analysed ``projects`` (see the module docstring).

    Raises:
        ValueError: A project has no candidates of ``video``, does not list its duration, or
            the projects disagree on it by more than :data:`moment_eval.DURATION_TOLERANCE_S`.
    """
    ranked, durations = [], []
    for project in projects:
        try:
            info = me.load_project(project, video)
        except me.OwnText as err:  # the fixed text names neither; this command line may
            raise ValueError(f"{project}: {video!r}: {err}") from err
        if not info["duration"]:
            raise ValueError(f"{project}: highlights.json does not list the source {video!r}")
        ranked.append((str(project), info["candidates"]))
        durations.append(info["duration"])
    if max(durations) - min(durations) > me.DURATION_TOLERANCE_S:
        raise ValueError(
            f"the projects give {video!r} different durations ({min(durations):.1f} s to "
            f"{max(durations):.1f} s): analyses of different files?"
        )
    duration = durations[0]
    moments = candidate_moments(ranked, top, duration, max_moment)
    spans = [(m["start"], m["end"]) for m in moments]
    rand = [
        {"start": a, "end": b, "from": [{"random": True}]}
        for a, b in sorted(random_windows(spans, share, duration, seed))
    ]
    made = len(moments) + len(rand)
    if max_moments is not None:
        moments, rand = cap_moments(moments, rand, max_moments, share, seed)
    moments += rand
    moments.sort(key=lambda m: (m["start"], m["end"]))
    width = max(3, len(str(len(moments))))
    for i, m in enumerate(moments, 1):
        m["id"] = f"m{i:0{width}d}"
    cap = (
        {} if max_moments is None else {"max_moments": max_moments, "dropped": made - len(moments)}
    )
    return {
        "kind": KIND,
        "schema": SCHEMA,
        "video": video,
        "duration": duration,
        "seed": seed,
        "top": top,
        "max_moment": max_moment,
        "random_share": share,
        "projects": [str(p) for p in projects],
        **({"cap": cap} if cap else {}),
        "moments": [{k: m[k] for k in ("id", "start", "end", "from")} for m in moments],
    }


def _number(x: Any) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool)


def load_pool(path: Path) -> dict[str, Any]:
    """A pool file of this script: ``duration`` a positive number, and every moment an ``id``
    of letters, digits, ``_`` or ``-`` (at most 64, unique) with ``0 <= start < end <=
    duration``.

    Raises:
        ValueError: Not one (or not JSON), naming the first problem.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("kind") != KIND or data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a pool file of scripts/label_pool.py")
    duration = data.get("duration")
    if not _number(duration) or duration <= 0:
        raise ValueError(f"{path}: 'duration' must be a positive number of seconds")
    if not isinstance(data.get("video"), str) or not data["video"]:
        raise ValueError(f"{path}: 'video' (the source file name) is required")
    moments = data.get("moments")
    if not isinstance(moments, list) or not moments:
        raise ValueError(f"{path}: 'moments' must list at least one moment")
    seen: set[str] = set()
    for i, m in enumerate(moments, 1):
        mid = m.get("id") if isinstance(m, dict) else None
        if not isinstance(mid, str) or not ID_RE.fullmatch(mid):
            raise ValueError(
                f"{path}: moment {i}: 'id' must be 1 to 64 letters, digits, '_' or '-'"
            )
        if mid in seen:
            raise ValueError(f"{path}: moment {mid}: duplicate id")
        seen.add(mid)
        a, b = m.get("start"), m.get("end")
        if not (_number(a) and _number(b) and 0 <= a < b <= duration):
            raise ValueError(f"{path}: moment {mid}: needs 0 <= start < end <= duration")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--video", required=True, help="the source's file name, as label files name it")
    ap.add_argument(
        "--project",
        type=Path,
        action="append",
        required=True,
        metavar="DIR",
        help="an analysed project folder of the source (repeat for each variant)",
    )
    ap.add_argument("--top", type=int, required=True, help="best candidates taken per project")
    ap.add_argument(
        "--max-moment",
        type=float,
        required=True,
        metavar="SECONDS",
        help="longest moment; a longer merged moment is split into equal pieces",
    )
    ap.add_argument(
        "--random-share",
        type=float,
        required=True,
        help="share of the pool that is random windows (0 to below 1)",
    )
    ap.add_argument(
        "--max-moments",
        type=int,
        metavar="N",
        help="most moments in the pool; a larger one is thinned evenly over time (default: no cap)",
    )
    ap.add_argument("--seed", type=int, required=True, help="seed of the random windows")
    ap.add_argument("--out", type=Path, required=True, help="the pool file to write")
    ap.add_argument("-v", "--verbose", action="store_true", help="debug output")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.top < 1:
        ap.error("--top must be at least 1")
    if args.max_moment <= 0:
        ap.error("--max-moment must be above 0")
    if not 0 <= args.random_share < 1:
        ap.error("--random-share must be at least 0 and below 1")
    if args.max_moments is not None and args.max_moments < 1:
        ap.error("--max-moments must be at least 1")
    if args.out.exists():
        logger.error("%s exists; the pool is not overwritten (delete it or pick another)", args.out)
        return 1
    try:
        pool = build_pool(
            args.video,
            args.project,
            args.top,
            args.random_share,
            args.seed,
            args.max_moment,
            args.max_moments,
        )
        cache.save_json(args.out, pool)
    except (OSError, ValueError, KeyError) as err:  # JSONDecodeError is a ValueError
        logger.error("%s: %s", type(err).__name__, err)
        return 1
    rand = sum(1 for m in pool["moments"] if m["from"] == [{"random": True}])
    logger.info(
        "Wrote %s: %d moments (%d candidate, %d random)",
        args.out,
        len(pool["moments"]),
        len(pool["moments"]) - rand,
        rand,
    )
    if pool.get("cap", {}).get("dropped"):
        logger.info(
            "--max-moments %d left out %d moments", args.max_moments, pool["cap"]["dropped"]
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
