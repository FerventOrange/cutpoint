"""Names of the files Cutpoint writes into a project folder, and the ``highlights.json`` loader.

Stdlib only at import time, so the CLI and the light commands may import it; the loader
imports :mod:`cutpoint.cache` when it is called.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

HIGHLIGHTS = "highlights.json"  # the ranked candidates of the analysis
PRE_EVENTS = "highlights.pre-events.json"  # the ranking before the events (deleted once ranked)
RERANK_BACKUP = "highlights.before-rerank.json"  # the highlights.json a rerank replaced (Undo)
TRANSCRIPT = "transcript.txt"  # the time-stamped transcript
EVENTS_JSON = "events.json"  # detected sounds, HUD events, model descriptions
EVENTS_TXT = "events.txt"  # the same, as text
PROGRESS = "progress.json"  # the last run, read by resume
ACTIVITY = "activity.json"  # the activity profile in use
CRASHES = "crashes.json"  # detected crashes
TELEMETRY = "telemetry.json"  # action-cam telemetry
MIX_SEGMENTS = "mix_segments.json"  # the arc ``cutpoint mix`` chose
MIX_REPORT = "mix_report.json"  # the arc and its quality check
MIX_SHEET = "mix_sheet.jpg"  # contact sheet of the arc
MIX_EXCLUDE = "mix_exclude.json"  # source ranges ``360 repair`` cuts out
PANO = "pano.json"  # the 360 project's scan
PANO_TIMINGS = "pano_timings.json"  # step timings of ``360 analyze``
MANIFEST = "manifest.json"  # in a clips folder: its clips, sources and times
FINAL_VIDEO = "final.mp4"  # the assembled video
FINAL_VERTICAL = "final_vertical.mp4"  # the assembled vertical video
UI_DIR = "ui"  # per-project state folder of cutpoint ui
WRITTEN = ".cutpoint-written.json"  # in a folder: the finals and QA files Cutpoint wrote there
REWRITE_HINT = "; re-run `cutpoint analyze` to rewrite it"


def load_highlights(
    project: Path,
    *,
    strict: bool = False,
    need: str = "sources",
    missing: str = "{path} not found",
    invalid: str = "{path} has no {need} list" + REWRITE_HINT,
) -> Any:
    """The ``highlights.json`` of ``project``.

    Args:
        project: Project folder.
        strict: Raise when the file is missing or unusable; otherwise return None.
        need: Key of the list a strict read requires.
        missing: Message of the missing file (``{path}``, ``{project}``).
        invalid: Message of a file without the ``need`` list (``{path}``, ``{project}``,
            ``{need}``).

    Returns:
        The file's object; lenient: None when it is missing, unreadable or not an object.

    Raises:
        FileNotFoundError: If ``strict`` and the file is missing (``missing``).
        ValueError: If ``strict`` and it is unreadable, not valid JSON (the message of
            :func:`cutpoint.cache.read_json` with :data:`REWRITE_HINT`) or has no ``need``
            list (``invalid``) or a candidate that is not an object (:func:`check_candidates`).
    """
    from cutpoint import cache  # noqa: PLC0415  (numpy: keep this module light)

    path = project / HIGHLIGHTS
    if not strict:
        data = cache.load_json(path)
        return data if isinstance(data, dict) else None
    try:
        data = cache.read_json(path, hint=REWRITE_HINT)
    except FileNotFoundError:
        raise FileNotFoundError(missing.format(path=path, project=project)) from None
    if not isinstance(data, dict) or not isinstance(data.get(need), list):  # e.g. null
        raise ValueError(invalid.format(path=path, project=project, need=need))
    check_candidates(data, path)
    return data


_CANDIDATE_KEYS = (
    ("id", str), ("source", str), ("start", (int, float)), ("end", (int, float)),
    ("score", (int, float)),
)  # fmt: skip


def check_candidates(data: Any, path: Path) -> None:
    """Refuse a ``highlights.json`` object ``data`` (read from ``path``) whose ``candidates``
    list has an entry that is not an object or lacks a valid ``id`` and ``source`` (text) or
    ``start``, ``end`` and ``score`` (numbers); a file without the list passes.

    Raises:
        ValueError: ``<path>: candidate N is not an object`` with :data:`REWRITE_HINT`.
    """
    cands = data.get("candidates") if isinstance(data, dict) else None
    for n, cand in enumerate(cands if isinstance(cands, list) else [], 1):
        if not isinstance(cand, dict):
            raise ValueError(f"{path}: candidate {n} is not an object" + REWRITE_HINT)
        for key, kinds in _CANDIDATE_KEYS:
            v = cand.get(key)
            if not isinstance(v, kinds) or isinstance(v, bool):
                raise ValueError(f"{path}: candidate {n} has no valid {key}" + REWRITE_HINT)
