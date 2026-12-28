"""Local ranking-benchmark labels from the user's own edits (#1077, ``ui_labels`` in
``config.json``, off by default).

Only while the setting is on: each save of the sequence records which moments left it (by any
edit) and which neighbours the clips the user moved by hand have (:func:`track`, kept in
``ui/labels-state.json``), each Discard of an AI Chat proposal which moments the model would
have added (:func:`reject`), and each "Export clips" of the sequence rewrites ``ui/labels.json``
from the exported sequence and that record (:func:`document`): a snapshot of a finished
decision, not a log of every click. A moment in the exported sequence is a keep; a moment of the
analysis removed from the sequence, or one a discarded proposal would have added, and not in the
exported sequence is a skip; a moment never looked at gives no label. "This before that" pairs
come only from the user's own drag or keyboard moves, which the page names with the save: a
moved clip and a neighbour it had then, still side by side at the export. Another reorder
(Sort, an applied proposal, auto-fill, Undo) forgets them, and so does each export.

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
from typing import Any, NamedTuple

from cutpoint import __version__, cache
from cutpoint.segments import moment_id
from cutpoint.ui.common import UI_DIR
from cutpoint.ui.files import _load, _own

LABELS = f"{UI_DIR}/labels.json"
STATE = f"{UI_DIR}/labels-state.json"
SCHEMA = 1
BY = "ui"  # ``labelled_by`` of every row: the user's edits in cutpoint ui
# The record holds 12-character ids, at most a few per moment of the analysis: even 100,000
# moments stay under 5 MB. A bigger file is no record of ours: it reads as empty, unparsed.
MAX_STATE_BYTES = 8 * 1024 * 1024


class State(NamedTuple):
    """The save record (``ui/labels-state.json``) as :func:`state_of` reads it."""

    removed: set[str]
    rejected: set[str]
    # (a, b): clip a right before clip b after a move of one of them by the user
    pairs: set[tuple[str, str]]


def video_name(source: str) -> str:
    """The file name of a source path, whatever separator it was written with (as
    ``moment_eval.source_name`` matches label files to candidates)."""
    return PureWindowsPath(source).name if "\\" in source else PurePath(source).name


def _ids(segments: Sequence[Any]) -> list[str]:
    """The ids of ``segments`` (an earlier save's, as read: a row that is not one is left out)."""
    return [s["id"] for s in segments if isinstance(s, dict) and isinstance(s.get("id"), str)]


def _strs(raw: Any) -> set[str]:
    return {x for x in raw if isinstance(x, str)} if isinstance(raw, list) else set()


def state_of(raw: Any) -> State:
    """The save record ``raw`` as read: a field of another type, a row of another type and
    anything but an object read as empty (old ``moved`` ids included), so a damaged or
    hand-edited file never fails a save or an export."""
    raw = raw if isinstance(raw, dict) else {}
    pairs = raw.get("moved_pairs")
    return State(
        _strs(raw.get("removed")),
        _strs(raw.get("rejected")),
        {
            (x[0], x[1])
            for x in (pairs if isinstance(pairs, list) else [])
            if isinstance(x, list) and len(x) == 2 and all(isinstance(v, str) for v in x)
        },
    )


def _dump(st: State) -> dict[str, list[Any]]:
    return {
        "removed": sorted(st.removed),
        "rejected": sorted(st.rejected),
        "moved_pairs": sorted([a, b] for a, b in st.pairs),
    }


def _reordered(was: Sequence[str], now: Sequence[str], skip: set[str]) -> bool:
    """Whether the clips in both lists, but ``skip``, are in another order in ``now``."""
    both = (set(was) & set(now)) - skip
    return [i for i in was if i in both] != [i for i in now if i in both]


def track(
    state: Any, before: Sequence[Any], after: Sequence[dict[str, Any]], moved: Any = None
) -> dict[str, list[Any]]:
    """``state`` (any shape, :func:`state_of`) after a save that turned the sequence ``before``
    into ``after``: a moment back in the sequence is no longer removed, nor rejected (the user
    added it anyway). ``moved`` is the page's word for the clips the user moved by drag or key
    since its last save; only its ids in ``after`` count, and only for their neighbours."""
    st = state_of(state)
    was, now = _ids(before), _ids(after)
    # a tightened moment leaves as its pieces come in: it is not removed
    pieces = {str(s["piece_of"]) for s in after if s.get("piece_of")}
    removed = (st.removed | set(was)) - set(now) - pieces
    rejected = st.rejected - set(now) - pieces
    mine = _strs(moved) & set(now)
    # the other clips reordered too (Sort, an applied proposal, auto-fill, Undo): the order the
    # earlier moves made is no longer the user's
    pairs = set() if _reordered(was, now, mine) else st.pairs
    pairs |= {(a, b) for a, b in pairwise(now) if a in mine or b in mine}
    return _dump(State(removed, rejected, pairs))


def reject(state: Any, ids: Sequence[str]) -> dict[str, list[Any]]:
    """``state`` (:func:`track`) after the user discarded an AI Chat proposal whose model would
    have added the moments ``ids``."""
    st = state_of(state)
    return _dump(st._replace(rejected=st.rejected | set(ids)))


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
    st = state_of(state)
    removed, rejected = st.removed, st.rejected
    # one skip for a moment both removed and rejected: its removal is the user's own edit
    for sid in sorted((removed | rejected) - kept):
        if (hit := by_id.get(sid)) is not None:
            c = hit[1]
            span = _span(c["source"], c["start"], c["end"])
            why = "removed" if sid in removed else "rejected"
            rows.append({"label": "skip", "why": why, **span, **_of(hit), **stamp})
    pairs = [
        {
            "label": "before",
            "first": _span(a["source"], a["start"], a["end"]),
            "then": _span(b["source"], b["start"], b["end"]),
            **stamp,
        }
        for a, b in pairwise(segments)
        if (str(a["id"]), str(b["id"])) in st.pairs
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


def read_state(p: Path) -> Any:
    """Project ``p``'s save record as stored (None when missing, unreadable, not JSON, outside
    the project or over :data:`MAX_STATE_BYTES`); :func:`state_of` reads its fields."""
    try:
        big = (p / STATE).stat().st_size > MAX_STATE_BYTES
    except OSError:
        big = False  # missing: _load says so
    return None if big else _load(p, STATE)


def record_save(
    p: Path, before: Sequence[Any], after: Sequence[dict[str, Any]], moved: Any = None
) -> None:
    """Update project ``p``'s save record for a save of ``after`` over ``before`` (``moved``:
    :func:`track`)."""
    file = _own(p, STATE)
    cache.save_json(file, track(read_state(p), before, after, moved), remake=True)


def record_rejected(p: Path, ids: Sequence[str]) -> None:
    """Add the moments ``ids`` of a discarded proposal to project ``p``'s save record."""
    file = _own(p, STATE)
    cache.save_json(file, reject(read_state(p), ids), remake=True)


def write_labels(p: Path, segments: Sequence[dict[str, Any]], hl: Any, exported_at: str) -> None:
    """Rewrite project ``p``'s ``ui/labels.json`` for an export of ``segments``, then forget the
    record's moves: the next export pairs only the moves made after this one (the caller holds
    the review lock, as a save rewrites the same record)."""
    st = state_of(read_state(p))
    doc = document(segments, hl, _dump(st), exported_at=exported_at)
    cache.save_json(_own(p, LABELS), doc, remake=True)
    if st.pairs:
        cache.save_json(_own(p, STATE), _dump(st._replace(pairs=set())), remake=True)
