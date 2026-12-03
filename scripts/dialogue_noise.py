"""Development benchmark: how much the dialogue reader's stretches change from run to run on the
same transcript, with today's Ollama sampling and with the fixed one (#1454). Not part of the
package. It reads an analysed project's ``highlights.json`` and the cached transcripts of its
sources, runs only the dialogue reader (:func:`cutpoint.events.dialogue.read_source`) ``--runs``
times, never from or into the dialogue cache, and writes nothing except ``--out``.

Usage::

    uv run --offline python scripts/dialogue_noise.py PROJECT --setting baseline --runs 5 --out base.json
    uv run --offline python scripts/dialogue_noise.py PROJECT --setting fixed --runs 5 --out fixed.json
    uv run --offline python scripts/dialogue_noise.py --compare base.json fixed.json
    uv run --offline python scripts/dialogue_noise.py PROJECT --dry-run

``PROJECT`` is an analysed project folder (``projects/<name>``, a bare name or a path); its
sources must be where the analysis read them, with their transcripts in the cache.
``--setting``: ``baseline`` is temperature 0.2 and no seed (the reader before #1454), ``fixed``
temperature 0.0 and seed 42 (:data:`~cutpoint.events.dialogue.DIALOGUE_TEMPERATURE`,
:data:`~cutpoint.events.dialogue.DIALOGUE_SEED`). The script sets them on the dialogue module
for its own run only.

The model is the Ollama the dialogue step of ``analyze`` would ask: the AI Chat model when that
is an Ollama, else the configured Ollama with the default vision model; ``--ollama-url`` and
``--ollama-model`` as on ``analyze``. A hosted AI Chat model is never asked (nor looked up): the
sampling settings are Ollama's. The user's ``--context`` of the analysis
(``settings.context``) goes into the prompt as in ``analyze``.

``--out FILE`` gets every run's stretches (``source``, ``start``, ``end``, ``title``), its piece
counts and seconds, and the summary; it is written again after each run. The summary:

- Two stretches are the same when they come from the same source and overlap by at least
  :data:`MATCH_SHARE` of the shorter one (as ``moment_eval.py`` and the reader's own merge).
- ``jaccard_mean``, ``jaccard_min``: over every pair of runs, the stretches matched one to one
  (largest overlap first) divided by the stretches of either run (1.0 when both found none).
- ``counts``, ``count_mean``, ``count_var``: the stretches per run, their mean and (population)
  variance.
- ``every``, ``some``: the stretches grouped across runs (a stretch joins the group of an
  earlier run's stretch it matches, one per run): found in every run, or only in some (with
  the number of runs).
- ``failed``: pieces whose request failed, over all runs (a failed piece finds nothing, so a
  run with one is noisier than the sampling).

``--compare A.json B.json ...`` prints those numbers side by side. ``--dry-run`` lists the
sources, transcript lines and pieces and asks no model.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import logging
import statistics
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from cutpoint import projectfiles
from cutpoint.config import resolve_project_path
from cutpoint.events import dialogue
from cutpoint.sources import source_segments

logger = logging.getLogger("dialogue_noise")

SCHEMA = 1
MATCH_SHARE = 0.5  # of the shorter stretch two stretches overlap by to be the same
# setting -> (temperature, seed); None: no seed sent
SETTINGS: dict[str, tuple[float, int | None]] = {
    "baseline": (0.2, None),
    "fixed": (dialogue.DIALOGUE_TEMPERATURE, dialogue.DIALOGUE_SEED),
}

Stretch = dict[str, Any]  # source, start, end, title


# --------------------------------------------------------------------------- comparison
def _overlap(a: Stretch, b: Stretch) -> float:
    """Seconds ``a`` and ``b`` share; 0 for other sources or when they only touch."""
    if a["source"] != b["source"]:
        return 0.0
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def same(a: Stretch, b: Stretch, share: float = MATCH_SHARE) -> bool:
    """Whether ``a`` and ``b`` are the same stretch (see the module doc)."""
    shorter = min(a["end"] - a["start"], b["end"] - b["start"])
    got = _overlap(a, b)
    return got > 0 and got >= share * shorter


def matched(a: Sequence[Stretch], b: Sequence[Stretch]) -> int:
    """How many stretches of ``a`` and ``b`` pair up one to one, largest overlap first."""
    pairs = sorted(
        ((_overlap(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if same(x, y)),
        reverse=True,
    )
    used_a: set[int] = set()
    used_b: set[int] = set()
    for _, i, j in pairs:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
    return len(used_a)


def jaccard(a: Sequence[Stretch], b: Sequence[Stretch]) -> float:
    """Matched stretches over the stretches of either run; 1.0 when both are empty."""
    m = matched(a, b)
    union = len(a) + len(b) - m
    return 1.0 if union == 0 else m / union


def groups(runs: Sequence[Sequence[Stretch]]) -> list[dict[int, Stretch]]:
    """The stretches of ``runs`` grouped across runs: ``{run index: stretch}`` per group, at
    most one per run. A stretch joins the group it overlaps most among those it matches (any
    member) that have none of its run yet; else it starts one."""
    out: list[dict[int, Stretch]] = []
    for r, stretches in enumerate(runs):
        for s in stretches:
            best, best_ov = None, 0.0
            for g in out:
                if r in g:
                    continue
                ov = max((_overlap(s, m) for m in g.values() if same(s, m)), default=0.0)
                if ov > best_ov:
                    best, best_ov = g, ov
            if best is None:
                out.append({r: s})
            else:
                best[r] = s
    return out


def summarize(runs: Sequence[Sequence[Stretch]], failed: int = 0) -> dict[str, Any]:
    """The comparison of ``runs`` (each a list of stretches); see the module doc."""
    n = len(runs)
    counts = [len(r) for r in runs]
    scores = [jaccard(a, b) for a, b in itertools.combinations(runs, 2)]
    every: list[dict[str, Any]] = []
    some: list[dict[str, Any]] = []
    for g in groups(runs):
        first = g[min(g)]
        row = {**first, "runs": len(g)}
        (every if len(g) == n else some).append(row)
    return {
        "runs": n,
        "counts": counts,
        "count_mean": round(statistics.fmean(counts), 3) if counts else 0.0,
        "count_var": round(statistics.pvariance(counts), 3) if counts else 0.0,
        "jaccard_mean": round(statistics.fmean(scores), 3) if scores else None,
        "jaccard_min": round(min(scores), 3) if scores else None,
        "every": sorted(every, key=lambda s: (s["source"], s["start"])),
        "some": sorted(some, key=lambda s: (-s["runs"], s["source"], s["start"])),
        "failed": failed,
    }


def _hms(t: float) -> str:
    s = round(t)
    return f"{s // 3600:d}:{s // 60 % 60:02d}:{s % 60:02d}"


def report(doc: dict[str, Any]) -> str:
    """The summary of one ``--out`` document as text."""
    s = doc["summary"]
    seed = "no seed" if doc["seed"] is None else f"seed {doc['seed']}"
    jac = (
        "-"
        if s["jaccard_mean"] is None
        else f"mean {s['jaccard_mean']:.3f}, min {s['jaccard_min']:.3f}"
    )
    lines = [
        f"{doc['setting']} (temperature {doc['temperature']}, {seed}), {doc['model']}, "
        f"{s['runs']} run(s)",
        f"  stretches per run: {' '.join(map(str, s['counts']))} "
        f"(mean {s['count_mean']}, variance {s['count_var']})",
        f"  pairwise overlap (Jaccard): {jac}",
        f"  in every run: {len(s['every'])}   in some runs: {len(s['some'])}"
        + (f"   failed pieces: {s['failed']}" if s["failed"] else ""),
    ]
    for row in [*s["every"], *s["some"]]:
        runs = "every" if row["runs"] == s["runs"] else f"{row['runs']}/{s['runs']}"
        lines.append(
            f"    {runs:>5}  {Path(row['source']).name}  "
            f"{_hms(row['start'])}-{_hms(row['end'])}  {row['title']}"
        )
    return "\n".join(lines)


def compare(docs: Sequence[dict[str, Any]]) -> str:
    """The numbers of several ``--out`` documents side by side."""
    rows = [
        ("setting", lambda d: d["setting"]),
        ("temperature", lambda d: d["temperature"]),
        ("seed", lambda d: d["seed"]),
        ("model", lambda d: d["model"]),
        ("runs", lambda d: d["summary"]["runs"]),
        ("jaccard mean", lambda d: d["summary"]["jaccard_mean"]),
        ("jaccard min", lambda d: d["summary"]["jaccard_min"]),
        ("count mean", lambda d: d["summary"]["count_mean"]),
        ("count variance", lambda d: d["summary"]["count_var"]),
        ("in every run", lambda d: len(d["summary"]["every"])),
        ("in some runs", lambda d: len(d["summary"]["some"])),
        ("failed pieces", lambda d: d["summary"]["failed"]),
    ]
    out = []
    for name, get in rows:
        cells = ["-" if (v := get(d)) is None else str(v) for d in docs]
        out.append(f"{name:<15}" + "".join(f"{c:>22}" for c in cells))
    projects = {d.get("project") for d in docs}
    if len(projects) > 1:
        out.append("WARNING: the files are of different projects")
    return "\n".join(out)


# --------------------------------------------------------------------------- running
def load_transcripts(project: Path) -> tuple[dict[str, list[dialogue.Line]], str | None]:
    """The transcript lines of every source of the analysed ``project`` (its cached
    transcripts, as the analysis's language and Whisper model give them) and the analysis's
    ``--context`` words. A source without a cached transcript is left out (logged)."""
    hl = projectfiles.load_highlights(project, strict=True)
    settings = hl.get("settings") or {}
    out: dict[str, list[dialogue.Line]] = {}
    for path in dict.fromkeys(str(e.get("path")) for e in hl["sources"]):
        segments = source_segments(
            Path(path), settings.get("language"), settings.get("whisper_model")
        )
        if segments is None:
            logger.warning("%s: no cached transcript; left out", path)
            continue
        segments.sort(key=lambda s: s["start"])
        out[path] = dialogue.lines_from_segments(segments)
    return out, settings.get("context")


@contextlib.contextmanager
def sampling(setting: str) -> Iterator[tuple[float, int | None]]:
    """Within the block, the dialogue reader asks Ollama with ``setting``'s temperature and
    seed and reads and writes no dialogue cache. Restored after."""
    temperature, seed = SETTINGS[setting]
    saved = (dialogue.DIALOGUE_TEMPERATURE, dialogue.DIALOGUE_SEED, dialogue._cache_path)
    dialogue.DIALOGUE_TEMPERATURE, dialogue.DIALOGUE_SEED = temperature, seed
    dialogue._cache_path = lambda *_a, **_k: None  # no cache hit, no cache file written
    try:
        yield temperature, seed
    finally:
        dialogue.DIALOGUE_TEMPERATURE, dialogue.DIALOGUE_SEED, dialogue._cache_path = saved


def choose_ollama(url: str | None, model: str | None) -> dialogue.Backend:
    """The Ollama backend the dialogue step would use; never a hosted AI Chat model (it is not
    even made: an Ollama URL is passed when the AI Chat model is not an Ollama)."""
    from cutpoint.backends import ollama_url  # noqa: PLC0415
    from cutpoint.config import get_config  # noqa: PLC0415

    if get_config().assistant.provider != "ollama" and not (url or model):
        url = ollama_url()
    choice = dialogue.choose_backend(url, model)
    if choice.backend is None:
        raise SystemExit(f"error: no Ollama for the dialogue reader: {choice.reason}")
    if choice.backend.name == "hosted":  # not reached: kept so a change cannot ask one
        raise SystemExit("error: a hosted model was chosen; give --ollama-url")
    return choice.backend


def run(
    transcripts: dict[str, list[dialogue.Line]],
    backend: dialogue.Backend,
    context: str | None,
) -> tuple[list[Stretch], int, int]:
    """One reading of every source: its stretches, pieces and failed pieces."""
    stretches: list[Stretch] = []
    pieces = failed = 0
    for src, lines in transcripts.items():
        read = dialogue.read_source(Path(src), lines, backend, context=context)
        pieces += read.pieces
        failed += read.failed
        stretches += [
            {
                "source": src,
                "start": round(s["start"], 3),
                "end": round(s["end"], 3),
                "title": s.get("title") or "",
            }
            for s in read.stretches
        ]
    return stretches, pieces, failed


def bench(args: argparse.Namespace) -> int:
    project = resolve_project_path(args.project)
    transcripts, context = load_transcripts(project)
    if not transcripts:
        print("error: no source of the project has a cached transcript", file=sys.stderr)
        return 1
    if args.dry_run:
        temperature, seed = SETTINGS[args.setting]
        print(f"{project}: setting {args.setting} (temperature {temperature}, seed {seed})")
        for src, lines in transcripts.items():
            n = len(dialogue.split_pieces(lines))
            print(f"  {src}: {len(lines)} transcript lines, {n} piece(s) per run")
        return 0
    with sampling(args.setting) as (temperature, seed):
        backend = choose_ollama(args.ollama_url, args.ollama_model)
        doc: dict[str, Any] = {
            "schema": SCHEMA,
            "project": str(project),
            "setting": args.setting,
            "temperature": temperature,
            "seed": seed,
            "model": backend.model,
            "backend": backend.key,
            "runs": [],
        }
        try:
            for i in range(args.runs):
                t0 = time.perf_counter()
                stretches, pieces, failed = run(transcripts, backend, context)
                seconds = round(time.perf_counter() - t0, 1)
                doc["runs"].append(
                    {"stretches": stretches, "pieces": pieces, "failed": failed, "seconds": seconds}
                )
                logger.info(
                    "run %d/%d: %d stretch(es) in %.0f s", i + 1, args.runs, len(stretches), seconds
                )
                doc["summary"] = summarize(
                    [r["stretches"] for r in doc["runs"]], sum(r["failed"] for r in doc["runs"])
                )
                args.out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        finally:
            backend.close()
    print(report(doc))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("project", nargs="?", help="an analysed project folder")
    ap.add_argument("--setting", choices=sorted(SETTINGS), default="baseline")
    ap.add_argument("--runs", type=int, default=5, help="readings of the whole project")
    ap.add_argument("--out", type=Path, metavar="FILE", help="write the runs and summary here")
    ap.add_argument("--force", action="store_true", help="overwrite an existing --out file")
    ap.add_argument("--ollama-url", help="Ollama base URL (as analyze --ollama-url)")
    ap.add_argument("--ollama-model", help="Ollama model (as analyze --ollama-model)")
    ap.add_argument("--dry-run", action="store_true", help="list the pieces; ask no model")
    ap.add_argument("--compare", nargs="+", type=Path, metavar="FILE", help="--out files")
    ap.add_argument("-v", "--verbose", action="store_true", help="debug output")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    reconfigure = getattr(sys.stdout, "reconfigure", None)  # a cp1252 console: no mojibake
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")
    if args.compare:
        docs = [json.loads(p.read_text("utf-8")) for p in args.compare]
        for d in docs:
            print(report(d))
        print(compare(docs))
        return 0
    if args.project is None:
        ap.error("give a project (or --compare)")
    if args.runs < 1:
        ap.error("--runs must be at least 1")
    if args.out is None and not args.dry_run:
        ap.error("give --out FILE")
    if args.out is not None and not args.dry_run:
        if not args.out.resolve().parent.is_dir():
            ap.error(f"the folder of --out does not exist: {args.out.resolve().parent}")
        if args.out.exists() and not args.force:
            ap.error(f"{args.out} exists: give --force to overwrite it")
    return bench(args)


if __name__ == "__main__":
    sys.exit(main())
