"""Local ranking-benchmark labels from the user's own edits (#1077, ``ui_labels`` in
``config.json``, off by default).

Only while the setting is on: each save of the sequence records which moments left it and which
were moved (:func:`track`, kept in ``ui/labels-state.json``), each Discard of an AI Chat
proposal which moments it would have added (:func:`reject`), and each "Export clips" of the
sequence rewrites ``ui/labels.json`` from the exported sequence and that record
(:func:`document`): a snapshot of a finished decision, not a log of every click. A moment in the
exported sequence is a keep; a moment of the analysis removed from the sequence, or one a
discarded proposal would have added, and not in the exported sequence is a skip; a moment never
looked at gives no label; next to a moved clip, the exported order gives "this before that"
pairs.

The file is a :mod:`moment_eval` label file (``scripts/``) when the project has one video: its
``video`` (the file name only, as those files hold it), ``duration``, ``keep`` and ``skip``;
``rows`` and ``pairs`` add what each label came from. It never holds ``holdout``: the benchmark's
manifest decides that. Both files are in ``ui/``, so deleting the project removes them. Nothing
here sends anything anywhere, and the AI Chat never reads either file.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path, PurePath, PureWindowsPath
from typing import Any

from cutpoint import __version__, cache
from cutpoint.segments import moment_id
from cutpoint.ui.common import UI_DIR
from cutpoint.ui.files import _load, _own

LABELS = f"{UI_DIR}/labels.json"
STATE = f"{UI_DIR}/labels-state.json"
SCHEMA = 1
BY = "ui"  # ``labelled_by`` of every row: the user's edits in cutpoint ui


def video_name(source: str) -> str:
    """The file name of a source path, whatever separator it was written with (as
    ``moment_eval.source_name`` matches label files to candidates)."""
    return PureWindowsPath(source).name if "\\" in source else PurePath(source).name


def _ids(segments: Sequence[Any]) -> list[str]:
    """The ids of ``segments`` (an earlier save's, as read: a row that is not one is left out)."""
    return [s["id"] for s in segments if isinstance(s, dict) and isinstance(s.get("id"), str)]


def moved_ids(before: Sequence[str], after: Sequence[str]) -> set[str]:
    """The ids in both lists whose place among the others changed: all but the longest run of
    them still in their old order (a removal or an add moves no other clip)."""
    pos = {sid: i for i, sid in enumerate(after)}
    seq = [sid for sid in before if sid in pos]
    # longest increasing run of their new positions; O(n^2) is fine for MAX_SEGMENTS (500)
    best, prev = [1] * len(seq), [-1] * len(seq)
    for i, sid in enumerate(seq):
        for j in range(i):
            if pos[seq[j]] < pos[sid] and best[j] + 1 > best[i]:
                best[i], prev[i] = best[j] + 1, j
    stayed: set[str] = set()
    i = max(range(len(seq)), key=best.__getitem__, default=-1)
    while i >= 0:
        stayed.add(seq[i])
        i = prev[i]
    return set(seq) - stayed


def _strs(state: Any, key: str) -> set[str]:
    old = state.get(key) if isinstance(state, dict) else None
    return {x for x in old if isinstance(x, str)} if isinstance(old, list) else set()


def track(
    state: Any, before: Sequence[Any], after: Sequence[dict[str, Any]]
) -> dict[str, list[str]]:
    """``state`` (``{"removed": [ids], "moved": [ids], "rejected": [ids]}``, anything else as
    empty) after a save that turned the sequence ``before`` into ``after``: a moment back in
    the sequence is no longer removed, nor rejected (the user added it anyway)."""
    removed, moved, rejected = (_strs(state, k) for k in ("removed", "moved", "rejected"))
    was, now = _ids(before), _ids(after)
    # a tightened moment leaves as its pieces come in: it is not removed
    pieces = {str(s["piece_of"]) for s in after if s.get("piece_of")}
    removed = (removed | set(was)) - set(now) - pieces
    moved |= moved_ids(was, now)
    rejected -= set(now) | pieces
    return {"removed": sorted(removed), "moved": sorted(moved), "rejected": sorted(rejected)}


def reject(state: Any, ids: Sequence[str]) -> dict[str, list[str]]:
    """``state`` (:func:`track`) after the user discarded an AI Chat proposal that would have
    added the moments ``ids``."""
    out = {k: sorted(_strs(state, k)) for k in ("removed", "moved")}
    return out | {"rejected": sorted(_strs(state, "rejected") | set(ids))}


def _ranked(hl: Any) -> dict[str, tuple[int | None, dict[str, Any]]]:
    """The analysis' moments by the page's id, with their rank (best score first, ties in file
    order; None for a visual-pool moment, which is not ranked, as in ``select_moments``)."""
    cands = [c for c in (hl or {}).get("candidates") or [] if isinstance(c, dict)]
    order = sorted(
        (c for c in cands if c.get("pool") != "visual"), key=lambda c: -float(c["score"])
    )
    rank = {id(c): i for i, c in enumerate(order, 1)}
    return {moment_id(c["source"], c["start"], c["end"]): (rank.get(id(c)), c) for c in cands}


def _span(source: str, start: float, end: float) -> dict[str, Any]:
    return {"video": video_name(source), "start": float(start), "end": float(end)}


def document(
    segments: Sequence[dict[str, Any]],
    hl: Any,
    state: Any,
    *,
    exported_at: str,
    version: str = __version__,
) -> dict[str, Any]:
    """The labels of an export of ``segments`` (the saved sequence, in its order) of a project
    whose analysis is ``hl``, with the save record ``state`` (:func:`track`)."""
    stamp = {"labelled_by": BY, "exported_at": exported_at, "cutpoint_version": version}
    by_id = _ranked(hl)
    rows: list[dict[str, Any]] = []
    for s in segments:
        # a tightened piece is a keep of the moment it was cut from, with its own span
        hit = by_id.get(str(s["id"])) or by_id.get(str(s.get("piece_of")))
        span = _span(s["source"], s["start"], s["end"])
        rows.append({"label": "keep", **span, **_of(hit), **stamp})
    kept = set(_ids(segments)) | {str(s["piece_of"]) for s in segments if s.get("piece_of")}
    removed, rejected = _strs(state, "removed"), _strs(state, "rejected")
    # one skip for a moment both removed and rejected: its removal is the user's own edit
    for sid in sorted((removed | rejected) - kept):
        if (hit := by_id.get(sid)) is not None:
            c = hit[1]
            span = _span(c["source"], c["start"], c["end"])
            why = "removed" if sid in removed else "rejected"
            rows.append({"label": "skip", "why": why, **span, **_of(hit), **stamp})
    moved = set(state.get("moved") or []) if isinstance(state, dict) else set()
    pairs = [
        {
            "label": "before",
            "first": _span(a["source"], a["start"], a["end"]),
            "then": _span(b["source"], b["start"], b["end"]),
            **stamp,
        }
        for a, b in pairwise(segments)
        if a["id"] in moved or b["id"] in moved
    ]
    doc: dict[str, Any] = {"schema": SCHEMA, **stamp}
    videos = sorted({r["video"] for r in rows})
    if len(videos) == 1:  # one video: the benchmark's label file as it reads them today
        doc |= {"video": videos[0], **_duration(hl, videos[0])}
        for label in ("keep", "skip"):
            doc[label] = [[r["start"], r["end"]] for r in rows if r["label"] == label]
    return doc | {"rows": rows, "pairs": pairs}


def _of(hit: tuple[int | None, dict[str, Any]] | None) -> dict[str, Any]:
    """The moment of the analysis a row came from: its CLI id, rank and score (None for a
    range of the user's own)."""
    if hit is None:
        return {"candidate": None, "rank": None, "score": None}
    rank, c = hit
    return {"candidate": c.get("id"), "rank": rank, "score": c.get("score")}


def _duration(hl: Any, video: str) -> dict[str, float]:
    """``duration``: the seconds of the project's sources named ``video``, as the benchmark
    takes a project's length; none when unknown."""
    total = sum(
        float(s.get("duration") or 0)
        for s in (hl or {}).get("sources") or []
        if isinstance(s, dict) and video_name(str(s.get("path"))).lower() == video.lower()
    )
    return {"duration": total} if total > 0 else {}


def record_save(p: Path, before: Sequence[Any], after: Sequence[dict[str, Any]]) -> None:
    """Update project ``p``'s save record for a save of ``after`` over ``before``."""
    file = _own(p, STATE)
    cache.save_json(file, track(_load(p, STATE), before, after), remake=True)


def record_rejected(p: Path, ids: Sequence[str]) -> None:
    """Add the moments ``ids`` of a discarded proposal to project ``p``'s save record."""
    file = _own(p, STATE)
    cache.save_json(file, reject(_load(p, STATE), ids), remake=True)


def write_labels(p: Path, segments: Sequence[dict[str, Any]], hl: Any, exported_at: str) -> None:
    """Rewrite project ``p``'s ``ui/labels.json`` for an export of ``segments``."""
    file = _own(p, LABELS)
    doc = document(segments, hl, _load(p, STATE), exported_at=exported_at)
    cache.save_json(file, doc, remake=True)
