"""Sequence edits the assistant proposes, checked and applied without side effects.

A sequence is the review's segment list (``{id, source, start, end, label}``, as
``cutpoint.ui.validate_segments`` returns it). :func:`apply_ops` applies the model's ops to a
copy and checks the result with the same rules, so a proposal that applies here also saves.
Its errors are plain sentences the model reads and retries on.

Ops (positions count from 1):

* ``{"op": "add", "id", "at"?, "start"?, "end"?, "exact"?}``: a moment into the sequence
  (default: last, the moment's own range). ``"exact": true`` (the chat sets it on an add at a
  find_words edge) makes the row exact, as an ``add_range`` row, unless its edges were ignored.
* ``{"op": "add_range", "source", "start", "end", "at"?, "label"?}``: an exact source range
  (a word splice), not tied to a moment: any range of a project source, as often as asked. Its
  row has ``"exact": true``: the export cuts it at exactly ``start`` and ``end`` (no tails,
  padding or speech-aware move) and ``assemble`` joins it with hard cuts. Its id is ``r`` and a
  hash of the range (a suffix for a repeat), so the same ops give the same ids again.
* ``{"op": "remove", "id"}``.
* ``{"op": "move", "id", "to"}``.
* ``{"op": "trim", "id", "start"?, "end"?, "exact"?}`` in source seconds, or
  ``start_delta``/``end_delta`` in seconds added to the current edge (negative: earlier). An end
  moved later is snapped to the end of the utterance it lands in (:data:`Snap`), never past the
  source's end; not that of an exact row. ``"exact": true`` (the chat sets it on a trim to a
  find_words edge) makes the row exact, as an ``add_range`` row.
* ``{"op": "cut_range" | "keep_range", "edit_from", "edit_to", "exact"?}``: cut (or keep only)
  that stretch of the edited video, in seconds of its planned length (the ``len`` the model
  sees, :mod:`cutpoint.assistant.amounts`). Rows wholly inside it go (keep_range: wholly
  outside), rows across an edge are shortened, and a cut inside one row splits it: the second
  piece is a new row as an ``add_range`` row's, with the label and not exact. An edge moves to
  the nearest pause at most :data:`amounts.RANGE_SNAP_S` away (out of a dialogue stretch or an
  event, ``planner``, else to a sentence end, else off a word: :func:`amounts.snap`), and the
  movable edge settles the planned amount within :func:`amounts.tolerance`. ``from``/``to`` and
  ``start``/``end`` are taken for ``edit_from``/``edit_to``; ``"exact": true``
  cuts at exactly these times and makes the rows cut exact. Exact rows are not shortened or
  split. :attr:`Outcome.adjustments` has a line for the user on each.
* ``{"op": "order", "ids"}``: every sequence id once, in the new order.
* ``{"op": "sort", "by": "time" | "score" | "length", "desc"?}``.
* ``{"op": "color", "mode": "off" | "auto" | "underwater", "strength"?}``: the project's Color
  setting (``strength`` 0-1; left as it is when omitted), not a row of the sequence. At most one
  per proposal; :attr:`Outcome.color` has it.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from cutpoint.assistant import amounts
from cutpoint.clips import MIN_EXPORT_S, too_short
from cutpoint.config import COLOR_MODES, source_path
from cutpoint.segments import LABEL_MAX, MAX_SEGMENTS, check_segments

MAX_OPS = 100  # ops in one proposal
OPS = (
    *("add", "add_range", "remove", "move", "trim", "cut_range", "keep_range", "order", "sort"),
    "color",
)
SORT_KEYS = ("time", "score", "length")
LENGTH_EPS = 0.05  # a clip's length must change by more than this to be lengthened/shortened
# Where an end moved later to ``t`` (source path, seconds) ends instead: the end of the phrase it
# lands in (cutpoint.assistant.edges.EdgePlanner.phrase_end); ``t`` itself when it lands in silence.
Snap = Callable[[str, float], float]
# Words of a summary that claim a change, and the changes of the diff that make the claim true.
# The words are edit verbs, not adjectives or nouns ("longer", "colorful", "top-grade", "a steep
# drop-in" and "smooth moves" claim nothing); a hyphen before or after a word is no verb either.
CLAIMS = (
    ("extended", r"extend(?:s|ed|ing)?|lengthen(?:s|ed|ing)?", ("lengthened",)),
    ("shortened", r"shorten(?:s|ed|ing)?", ("shortened",)),
    (
        "trimmed",
        r"trim(?:s|med|ming)?|tighten(?:s|ed|ing)?",
        ("trimmed", "lengthened", "shortened"),
    ),
    ("added", r"add(?:s|ed|ing)?|insert(?:s|ed|ing)?", ("added",)),
    (
        "removed",
        r"remov(?:e|es|ed|ing)|delet(?:e|es|ed|ing)|drop(?:s|ped|ping)?|cut(?:s|ting)? (?:out|down)",
        ("removed",),
    ),
    (
        "moved",
        r"move|moved|moving|reorder(?:s|ed|ing)?|rearrang(?:e|es|ed|ing)|shuffl(?:e|es|ed|ing)",
        ("moved",),
    ),
    # "sorted by time" over clips just added is true: they are in that order
    ("sorted", r"sort(?:s|ed|ing)?|order(?:ed|ing)", ("moved", "added")),
)
_CLAIM_WORDS = [(n, re.compile(rf"(?<![\w-])(?:{w})(?![\w-])", re.I), c) for n, w, c in CLAIMS]
_COLOR_WORDS = re.compile(
    r"(?<![\w-])(?:colou?r(?:s|ed|ing)?|regrad(?:e|es|ed|ing)|colou?r[ -]grad\w+)(?![\w-])", re.I
)
MAX_GROW_S = 10.0  # a trim moves an edge outward by at most this much per proposal
ADD_SLACK_S = 10.0  # an add's start and end stay this close to the moment's own window
# What a range op's edge was moved out of, in its line for the user
KEPT_WHOLE = {
    "dialogue": "a dialogue stretch",
    "event": "an event and its reaction",
}


class OpsError(ValueError):
    """An op or the sequence it gives breaks a rule; the message is for the model."""


@dataclass
class Outcome:
    """What :func:`apply_ops` gives: ``after`` and its ``diff``, or the ``error``; ``color`` is
    the ``color`` op's ``{mode, strength}`` (strength None: leave it), None without one."""

    after: list[dict[str, Any]] | None = None
    diff: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    color: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)  # edges of an add that were ignored
    ignored: list[str] = field(default_factory=list)  # ids of the adds that had edges ignored
    adjustments: list[str] = field(default_factory=list)  # a range op's line for the user each
    range_removed: list[str] = field(default_factory=list)  # ids the range ops removed


class Planner(Protocol):
    """What the range ops need of :class:`cutpoint.assistant.edges.EdgePlanner`: the rows'
    exported edges, the stretches a cut stays out of, the words a cut goes between, and phrase
    ends (``snap``)."""

    def plan(self, rows: Sequence[dict[str, Any]]) -> dict[str, tuple[float, float]]: ...

    def protected(self, source: str) -> list[tuple[float, float, str]]: ...

    def words(self, source: str) -> list[dict[str, Any]]: ...

    def phrase_end(self, source: str, t: float) -> float: ...


class Durations(Mapping[str, float | None]):
    """Source path -> duration in seconds (None: cannot be read). The keys are the project's
    sources; a duration not known yet is asked of ``probe`` once, when an op needs it."""

    def __init__(self, known: Mapping[str, float | None], probe: Callable[[str], float | None]):
        self.known = dict(known)
        self.probe = probe
        self.probed: set[str] = set()

    def __getitem__(self, path: str) -> float | None:
        value = self.known[path]
        if value is None and path not in self.probed:
            self.probed.add(path)
            value = self.known[path] = self.probe(path)
        return value

    def __iter__(self) -> Iterator[str]:
        return iter(self.known)

    def __len__(self) -> int:
        return len(self.known)


def base_key(segments: list[dict[str, Any]], highlights: dict[str, Any] | None) -> str:
    """Hash of a sequence and the analysis it was made from: a proposal made on one key applies
    as is only while both are unchanged."""
    text = json.dumps([segments, highlights], sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def apply_ops(
    before: list[dict[str, Any]],
    ops: Any,
    candidates: list[dict[str, Any]],
    durations: Mapping[str, float | None],
    *,
    name: Callable[[str], str] = str,
    snap: Snap | None = None,
    planner: Planner | None = None,
    words: Sequence[tuple[str, float]] = (),
) -> Outcome:
    """Apply ``ops`` to a copy of the sequence ``before``.

    Args:
        before: The current sequence (never changed).
        ops: The model's ops (any JSON; checked here).
        candidates: The analysis moments (``moments_view`` ids), the only ones ``add`` takes.
        durations: The project's sources and their durations (:class:`Durations`).
        name: How an id is written in error messages (the short id the model knows).
        snap: Where a trim that moves an end later puts it (None: the ``planner``'s phrase end,
            else exactly where asked).
        planner: The exported edges and protected stretches the range ops cut by (None: the
            raw ranges, nothing protected).
        words: ``(source, seconds)`` of the find_words hit edges a range op's edge goes onto.

    Returns:
        ``after`` (checked and cleaned as ``validate_segments`` cleans it) and a per-row
        :func:`diff`, or ``error`` naming the op or row and what is wrong.
    """
    color: dict[str, Any] = {}
    notes: list[str] = []
    ignored: list[str] = []
    lines: list[str] = []
    gone: list[str] = []
    snap = snap if snap is not None or planner is None else planner.phrase_end
    try:
        rows = _apply(
            before,
            ops,
            candidates,
            durations,
            name,
            color,
            snap,
            notes,
            ignored,
            planner=planner,
            words=words,
            adjustments=lines,
            range_removed=gone,
        )
        after = _check(rows, durations, name)
    except OpsError as err:
        return Outcome(error=str(err))
    return Outcome(
        after,
        diff(before, after),
        color=color or None,
        notes=notes,
        ignored=ignored,
        adjustments=lines,
        range_removed=gone,
    )


def rows_after(
    before: list[dict[str, Any]],
    ops: list[Any],
    candidates: list[dict[str, Any]],
    durations: Mapping[str, float | None],
    snap: Snap | None = None,
    planner: Planner | None = None,
) -> list[dict[str, Any]] | None:
    """The sequence rows after ``ops``, as :func:`apply_ops` makes them before its checks: a
    copy of ``before`` when there are no ops, None when an op is wrong."""
    if not ops:
        return [dict(row) for row in before]
    try:
        return _apply(before, ops, candidates, durations, str, {}, snap, planner=planner)
    except OpsError:
        return None


def _number(op: dict[str, Any], key: str, where: str) -> float | None:
    v = op.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise OpsError(f"{where}: {key} must be a number of seconds")
    return float(v)


def _whole(v: Any) -> Any:
    """``v`` as an int when it is a whole number given as an int, a float (``3.0``) or a string
    of digits (``"3"``); anything else (bool, fraction, other text) as it is."""
    if isinstance(v, float) and math.isfinite(v) and v == int(v):
        return int(v)
    if isinstance(v, str) and v.isascii() and v.isdigit():
        return int(v)
    return v


def _position(op: dict[str, Any], key: str, top: int, where: str) -> int | None:
    v = _whole(op.get(key))
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= top:
        raise OpsError(f"{where}: {key} must be a position from 1 to {top}")
    return v


def _apply(
    before: list[dict[str, Any]],
    ops: Any,
    candidates: list[dict[str, Any]],
    durations: Mapping[str, float | None],
    name: Callable[[str], str],
    color: dict[str, Any],
    snap: Snap | None = None,
    notes: list[str] | None = None,
    ignored: list[str] | None = None,
    *,
    planner: Planner | None = None,
    words: Sequence[tuple[str, float]] = (),
    adjustments: list[str] | None = None,
    range_removed: list[str] | None = None,
) -> list[dict[str, Any]]:
    notes = [] if notes is None else notes
    ignored = [] if ignored is None else ignored
    adjustments = [] if adjustments is None else adjustments
    range_removed = [] if range_removed is None else range_removed
    if not isinstance(ops, list) or not ops:
        raise OpsError("ops must be a non-empty list of edits")
    if len(ops) > MAX_OPS:
        raise OpsError(f"at most {MAX_OPS} ops in one proposal")
    rows = [dict(s) for s in before]
    origin = {s["id"]: s for s in before}
    cands = {c["id"]: c for c in candidates}
    order = {path: i for i, path in enumerate(durations)}

    def index(sid: Any, where: str, kind: str) -> int:
        if not isinstance(sid, str):
            raise OpsError(f"{where}: id must be a moment id")
        for i, row in enumerate(rows):
            if row["id"] == sid:
                return i
        raise OpsError(f"{where}: {name(sid)} is not in the sequence; {_ABSENT[kind]}")

    for n, op in enumerate(ops, 1):
        if not isinstance(op, dict) or op.get("op") not in OPS:
            raise OpsError(f"op {n}: expected an object with op one of {', '.join(OPS)}")
        kind = op["op"]
        sid = op.get("id")
        where = f"op {n} ({kind} {name(sid)})" if isinstance(sid, str) else f"op {n} ({kind})"
        if kind == "color":
            if color:
                raise OpsError(f"{where}: only one color op in a proposal")
            color.update(_color_op(op, where))
        elif kind == "add":
            cand = cands.get(sid) if isinstance(sid, str) else None
            if cand is None:
                raise OpsError(f"{where}: not a moment of this project")
            if any(row["id"] == sid for row in rows):
                raise OpsError(f"{where}: already in the sequence; use move or trim")
            at = _whole(op.get("at"))
            if at is not None and (isinstance(at, bool) or not isinstance(at, int) or at < 0):
                raise OpsError(f"{where}: {_at_error(len(rows))}")
            at = at if at and at <= len(rows) + 1 else len(rows) + 1  # 0 or too far: append
            start, end = _number(op, "start", where), _number(op, "end", where)
            own = f"{cand['start']:g}-{cand['end']:g}"
            mark = len(notes)
            said = f"add {name(sid)}"
            for edge, value in (("start", start), ("end", end)):
                if value is not None and abs(value - float(cand[edge])) > ADD_SLACK_S:
                    notes.append(
                        f"{said}: {edge} {value:g} ignored (not near the moment's {own}); "
                        "added as it is"
                    )
                    start, end = (None, end) if edge == "start" else (start, None)
            first = float(cand["start"]) if start is None else start
            last = float(cand["end"]) if end is None else end
            if (start, end) != (None, None) and (first < 0 or too_short(first, last)):
                given = " and ".join(
                    f"{e} {v:g}" for e, v in (("start", start), ("end", end)) if v is not None
                )
                notes.append(
                    f"{said}: {given} ignored (the clip would start before 0 or be under "
                    f"{MIN_EXPORT_S:g} s); added as it is"
                )
                start = end = None
            if len(notes) > mark and sid not in ignored:
                ignored.append(sid)  # the user hears of it once per clip, not per edge
            exact = op.get("exact")
            if exact is not None and not isinstance(exact, bool):
                raise OpsError(f"{where}: exact must be true or false")
            label = cand.get("label") if isinstance(cand.get("label"), str) else ""
            rows.insert(
                at - 1,
                {
                    "id": sid,
                    "source": cand["source"],
                    "start": float(cand["start"]) if start is None else start,
                    "end": float(cand["end"]) if end is None else end,
                    "label": label[:LABEL_MAX],
                    # cut where asked, as an add_range row; not at the moment's own edges
                    **({"exact": True} if exact and (start, end) != (None, None) else {}),
                },
            )
        elif kind == "add_range":
            rows.insert(*_range_row(op, rows, durations, where))
        elif kind == "remove":
            rows.pop(index(sid, where, kind))
        elif kind == "move":
            i = index(sid, where, kind)
            to = _position(op, "to", len(rows) + 1, where)  # one past the end: last
            to = None if to is None else min(to, len(rows))
            if to is None:
                raise OpsError(f"{where}: needs to, a position from 1 to {len(rows)}")
            rows.insert(to - 1, rows.pop(i))
        elif kind == "trim":
            row = rows[index(sid, where, kind)]
            exact = op.get("exact")
            if exact is not None and not isinstance(exact, bool):
                raise OpsError(f"{where}: exact must be true or false")
            if exact:
                row["exact"] = True  # cut where asked, as an add_range row
            edges = 0
            for edge in ("start", "end"):
                absolute = _number(op, edge, where)
                delta = _number(op, f"{edge}_delta", where)
                if absolute is not None and delta is not None:
                    raise OpsError(f"{where}: give {edge} or {edge}_delta, not both")
                if absolute is not None or delta is not None:
                    edges += 1
                    was = row[edge]
                    row[edge] = absolute if absolute is not None else was + delta
                    first = origin.get(row["id"]) or cands.get(row["id"])  # or the moment's own
                    limit = durations.get(row["source"]) or math.inf
                    if first is not None and row[edge] <= limit + 0.01:  # past the end: _check
                        grew = row[edge] - first[edge] if edge == "end" else first[edge] - row[edge]
                        if grew > MAX_GROW_S + 1e-6:
                            raise OpsError(
                                f"{where}: {edge} may move outward by at most +{MAX_GROW_S:g} s "
                                f"per edge in a proposal (asked {grew:+g} s)"
                            )
                    # an exact row ends where it was asked: a word splice is never snapped
                    if (
                        edge == "end"
                        and snap is not None
                        and row[edge] > was
                        and not row.get("exact")
                    ):
                        asked = row[edge]
                        row[edge] = _snapped(row, snap, durations)
                        if first is not None:  # the snap stays within the cap too
                            row[edge] = max(asked, min(row[edge], float(first["end"]) + MAX_GROW_S))
            if not edges:
                raise OpsError(f"{where}: needs start, end, start_delta or end_delta")
        elif kind in ("cut_range", "keep_range"):
            rows, line = _range(rows, op, where, durations, planner, words, range_removed)
            adjustments.append(line)
        elif kind == "order":
            ids = op.get("ids")
            if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
                raise OpsError(f"{where}: ids must be a list of moment ids")
            have = [row["id"] for row in rows]
            missing = [x for x in have if x not in ids]
            unknown = [x for x in ids if x not in have]
            if missing or unknown or len(ids) != len(set(ids)):
                parts = [f"missing {', '.join(map(name, missing))}" if missing else ""]
                parts += [f"not in the sequence {', '.join(map(name, unknown))}" if unknown else ""]
                said = "; ".join(p for p in parts if p) or "an id is listed twice"
                raise OpsError(f"{where}: ids must list every moment in the sequence once ({said})")
            by_id = {row["id"]: row for row in rows}
            rows = [by_id[x] for x in ids]
        else:  # sort
            by, desc = op.get("by"), op.get("desc")
            if by not in SORT_KEYS:
                raise OpsError(f"{where}: by must be one of {', '.join(SORT_KEYS)}")
            if desc is not None and not isinstance(desc, bool):
                raise OpsError(f"{where}: desc must be true or false")
            keys: dict[str, Callable[[dict[str, Any]], Any]] = {
                "time": lambda r: (order.get(r["source"], len(order)), r["start"]),
                "score": lambda r: _score(cands.get(r["id"])),
                "length": lambda r: r["end"] - r["start"],
            }
            # sort(reverse=...) keeps tied rows in their order: no false "moved" rows
            rows.sort(key=keys[by], reverse=desc if desc is not None else by == "score")
    return rows


# What an op on a row that is not in the sequence should have been
_ABSENT = {
    "trim": "add it first (add, then trim, in one proposal), or add_range a find_words hit",
    "move": "add it with add (at puts it in place)",
    "remove": "there is nothing to remove",
}


def _at_error(count: int) -> str:
    """The error of a bad ``at`` in a sequence of ``count`` rows."""
    return f"at must be a position from 1 to {count + 1}, or left out to add it last"


def _range_row(
    op: dict[str, Any],
    rows: list[dict[str, Any]],
    durations: Mapping[str, float | None],
    where: str,
) -> tuple[int, dict[str, Any]]:
    """``(index, row)`` of an ``add_range`` op: an exact row of ``source`` from ``start`` to
    ``end`` with a new id, to insert at ``at`` (last by default). A range shorter than
    :data:`MIN_EXPORT_S` (Whisper times a short word such as "a" at 0.05 s) is widened to it
    around its middle, within the source."""
    source = op.get("source")
    if not isinstance(source, str) or source not in durations:
        raise OpsError(f"{where}: source is not a file of this project")
    where = f"{where[:-1]} {source_path(source).name})"
    start, end = _number(op, "start", where), _number(op, "end", where)
    if start is None or end is None:
        raise OpsError(f"{where}: needs start and end, in seconds of the source")
    if start < 0 or end < start:
        raise OpsError(f"{where}: needs 0 <= start <= end (got {start:g}-{end:g})")
    if too_short(start, end):
        start, end = _widened(start, end, durations[source])
    at = _whole(op.get("at"))
    if at is not None and (isinstance(at, bool) or not isinstance(at, int) or at < 0):
        raise OpsError(f"{where}: {_at_error(len(rows))}")
    at = at if at and at <= len(rows) + 1 else len(rows) + 1  # 0 or too far: append
    label = op.get("label")
    if label is not None and not isinstance(label, str):
        raise OpsError(f"{where}: label must be text")
    stamp = f"{source}|{round(start, 3)}|{round(end, 3)}"
    base = "r" + hashlib.sha256(stamp.encode("utf-8")).hexdigest()[:10]
    taken = {row["id"] for row in rows}
    sid, n = base, 1
    while sid in taken:  # the same range again: a repeat
        n += 1
        sid = f"{base}-{n}"
    row = {
        "id": sid,
        "source": source,
        "start": start,
        "end": end,
        "label": (label or "").strip()[:LABEL_MAX] or "words",
        "exact": True,
    }
    return at - 1, row


def _range(
    rows: list[dict[str, Any]],
    op: dict[str, Any],
    where: str,
    durations: Mapping[str, float | None],
    planner: Planner | None,
    words: Sequence[tuple[str, float]],
    removed: list[str],
) -> tuple[list[dict[str, Any]], str]:
    """``(rows, line)`` after a ``cut_range`` or ``keep_range`` op: the rows cut as the op asks
    (see the module's docstring; the ids it removes join ``removed``) and the user's line on it
    (edit positions, no ids or names)."""
    cut = op["op"] == "cut_range"
    for key, aliases in (("edit_from", ("from", "start")), ("edit_to", ("to", "end"))):
        given = next((k for k in (key, *aliases) if op.get(k) is not None), key)
        op = {**op, key: op.get(given)}  # a small model's from/to or start/end
    first, last = _number(op, "edit_from", where), _number(op, "edit_to", where)
    if first is None or last is None:
        raise OpsError(f"{where}: needs edit_from and edit_to, in seconds of the edited video")
    exact = op.get("exact")
    if exact is not None and not isinstance(exact, bool):
        raise OpsError(f"{where}: exact must be true or false")
    edges = planner.plan(rows) if planner is not None else None
    spans = amounts.edit_map(rows, edges)
    total = spans[-1][1] if spans else 0.0
    if not 0 <= first < last:
        raise OpsError(f"{where}: needs 0 <= edit_from < edit_to (got {first:g}-{last:g})")
    if first >= total:
        raise OpsError(f"{where}: edit_from {first:g} is past the end of the edit ({total:.1f} s)")
    last = min(last, total)
    asked = last - first if cut else total - (last - first)
    tol = amounts.tolerance(asked if cut else last - first)  # of what the user asked for
    # the edge that settles the amount: the end, unless it is the video's; shift > 0 cuts more
    movable = 1 if last < total else 0 if first > 0 else None
    sign = (1.0 if movable == 1 else -1.0) * (1.0 if cut else -1.0)
    # how close the settling edge may come to the other one: a keep keeps half of its stretch
    least = MIN_EXPORT_S if cut else max(MIN_EXPORT_S, (last - first) / 2)
    guarded: dict[str, tuple[list[amounts.Guard], amounts.Talk]] = {}

    def place(source: str, t: float) -> amounts.Cut:
        if exact:
            return amounts.Cut(t, t, exact=True)
        if source not in guarded:
            kept = planner.protected(source) if planner is not None else []
            said = planner.words(source) if planner is not None else []
            # speech that runs on is cut at its pauses: only dialogue and events are kept whole
            spans = amounts.guards(s for s in kept if s[2] != "utterance")
            guarded[source] = (spans, amounts.Talk.of(said))
        spans, talk = guarded[source]
        return amounts.snap(t, spans, (w for s, w in words if s == source), talk)

    def attempt(
        shift: float,
    ) -> tuple[tuple[list[dict[str, Any]], _Cuts, float, float, float], float]:
        """The rows cut with the movable edge ``shift`` further in (never past the other edge),
        the ends used and what was cut; settled on what was cut less what the edges keep on
        purpose (snaps, exact rows): only the export's own tails move the edge further."""
        a, b = first, last
        if movable == 1:
            b = min(max(last + sign * shift, first + least), total)
        elif movable == 0:
            a = max(min(first + sign * shift, last - least), 0.0)
        parts = [(a, b)] if cut else [(0.0, a), (b, total)]
        out, info = _cut_rows(rows, edges, spans, parts, place, tol, durations, where, exact)
        after = amounts.edit_map(out, planner.plan(out) if planner is not None else None)
        got = total - (after[-1][1] if after else 0.0)
        return (out, info, a, b, got), got + info.held

    def valid(tried: tuple[Any, ...]) -> bool:  # a cut never makes the edit longer
        return not cut or tried[4] > 0

    if exact or movable is None:
        settled = attempt(0.0)
        settled = settled if valid(settled[0]) else None
    else:
        settled = amounts.settle(attempt, asked, tol, valid=valid)
    if settled is None:
        raise OpsError(
            f"{where}: cutting {asked:.1f} s there makes the exported video longer (the export "
            "keeps a tail on each piece); cut a longer stretch, remove the clip, or give "
            '"exact": true to cut at exactly these times'
        )
    (out, info, a, b, got), *_ = settled
    kept_ids = {r["id"] for r in out}
    removed += [r["id"] for r in rows if r["id"] not in kept_ids]
    said, shown, whys = [], [], []
    for side, wanted, at in (("start", first, a), ("end", last, b)):
        moved, why = info.moves.get(at, (0.0, ""))
        shown.append(wanted + moved)  # snaps and clip edges only: the settle shift is below
        if abs(moved) >= 0.05:
            said.append(f"{side} moved {moved:+.1f} s {why}")
            whys += [why] * (why not in whys and why.startswith("to keep"))
    if shown[1] - shown[0] < 0.05:  # both edges snapped to one point: the asked range stays
        ends = (info.moves.get(a, (0.0, "")), info.moves.get(b, (0.0, "")))
        whys = whys or [w for _m, w in ends if w][:1]
        shown, said = (
            [first, last],
            [" ".join(["both edges moved", *whys[:1]]) + ", onto one point"],
        )
    n = info.counts
    parts = [f"removed {n['removed']} clip{'s' * (n['removed'] != 1)}"] if n["removed"] else []
    parts += [f"{w} {n[w]}" for w in ("shortened", "split") if n[w]]
    if n["whole"]:
        parts.append(f"left {n['whole']} exact clip{'s' * (n['whole'] != 1)} whole")
    done = got if cut else total - got
    amount = f"{_secs(done)} s {'cut' if cut else 'kept'}"
    if abs(done - (last - first)) > tol:
        amount += f" of the {_secs(last - first)} s asked"
    # the amount against the range stated: what the settling edge and the export's own tails
    # and clip ends added (positive: more cut, or more kept)
    gap = done - (shown[1] - shown[0])
    if abs(gap) >= GAP_SHOWN_S:
        settled = (b - last if movable == 1 else first - a) * (1.0 if cut else -1.0)
        settled = settled if cut else -settled
        export = gap - settled
        why = (
            "as the settling edge moved"
            if abs(settled) >= abs(export)
            else "as the export keeps tails"
            if (export > 0) != cut
            else "as the export moves clip ends"
        )
        amount += f" ({_secs(abs(gap))} s {'more' if gap > 0 else 'less'}, {why})"
    fine = shown[1] - shown[0] < 10
    line = (
        f"{'Cut' if cut else 'Kept'} {_clock(shown[0], fine)}\u2013{_clock(shown[1], fine)} "
        "of the edit"
        + (f" ({'; '.join(said)})" if said else "")
        + f": {', '.join(parts) or 'no clip changed'}; {amount}."
    )
    return out, line


GAP_SHOWN_S = 0.5  # an amount this far from the range stated says why
TAKE_REST = "to take the rest of a clip"
EXACT_WHOLE = "as an exact clip is kept whole"


@dataclass
class _Cuts:
    """What :func:`_cut_rows` did: ``counts`` of rows removed, shortened, split and left whole
    (exact), ``moves``: per cut edge (edit seconds) how far the user is told it moved and why
    (a snap, the rest of a clip taken, an exact clip kept), and ``held``: the planned seconds of
    the cut kept on purpose (less those cut beyond it)."""

    counts: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(("removed", "shortened", "split", "whole"), 0)
    )
    moves: dict[float, tuple[float, str]] = field(default_factory=dict)
    held: float = 0.0


def _cut_rows(
    rows: list[dict[str, Any]],
    edges: Mapping[str, tuple[float, float]] | None,
    spans: list[tuple[float, float]],
    parts: list[tuple[float, float]],
    place: Callable[[str, float], amounts.Cut],
    tol: float,
    durations: Mapping[str, float | None],
    where: str,
    exact: bool | None,
) -> tuple[list[dict[str, Any]], _Cuts]:
    """``rows`` (at ``spans`` in edit time, planned at ``edges``) without the edit-time
    ``parts``. A row's pieces that are left keep its own edges; a new edge is the planned
    position ``place`` moves it to, never outside the row's raw range, and exact only with the
    op's ``exact``. A piece under :data:`MIN_EXPORT_S` goes, unless it held more than ``tol`` or
    is what a keep keeps:
    then a snap's edge goes to the span's other side, or the piece keeps the least of the row
    (the planned stretch is the export's tail or lead). The first piece keeps the
    row's id. A row the export drops (inside another clip) stays only inside a row left."""
    out: list[dict[str, Any] | None] = []  # None: a hidden row, decided once the others are cut
    hidden: list[dict[str, Any]] = []
    info = _Cuts()
    for row, (e0, e1) in zip(rows, spans, strict=True):
        size = e1 - e0
        if size <= 0:
            out.append(None)
            hidden.append(row)
            continue
        # (start, end, the cut edge at its start, at its end): None for the row's own edge
        whole: tuple[float, float, float | None, float | None] = (0.0, size, None, None)
        pieces = [whole]
        for x0, x1 in parts:
            c0, c1 = x0 - e0, x1 - e0
            pieces = [
                q
                for p0, p1, h, t in pieces
                for q in (
                    [(p0, p1, h, t)]
                    if c1 <= p0 or c0 >= p1
                    else [(p0, c0, h, x0)] * (c0 > p0 + 1e-6) + [(c1, p1, x1, t)] * (c1 < p1 - 1e-6)
                )
            ]
        if pieces == [whole]:
            out.append(row)
            continue
        if not pieces:
            info.counts["removed"] += 1
            continue
        if row.get("exact"):  # a word splice is never cut into: the cut ends at its edges
            info.counts["whole"] += 1
            info.held += size - sum(p[1] - p[0] for p in pieces)
            for p0, p1, h, t in pieces:
                if h is not None:
                    info.moves[h] = (-p0, EXACT_WHOLE)
                if t is not None:
                    info.moves[t] = (size - p1, EXACT_WHOLE)
            out.append(row)
            continue
        ps = (edges or {}).get(row["id"], (row["start"], row["end"]))[0]
        made: list[tuple[float, float]] = []
        for p0, p1, h, t in pieces:
            head = place(row["source"], ps + p0) if h is not None else None
            tail = place(row["source"], ps + p1) if t is not None else None
            start = max(head.t, row["start"]) if head is not None else row["start"]
            end = min(tail.t, row["end"]) if tail is not None else row["end"]
            kept = p1 - p0 > tol or (h is not None and t is not None)  # a keep is kept
            if too_short(start, end) and kept:  # a snap took the rest: stop short
                if head is not None and head.other is not None and head.other < head.t:
                    head = amounts.Cut(head.asked, head.other, kinds=head.kinds)
                    start = max(head.t, row["start"])
                if tail is not None and tail.other is not None and tail.other > tail.t:
                    tail = amounts.Cut(tail.asked, tail.other, kinds=tail.kinds)
                    end = min(tail.t, row["end"])
            if too_short(start, end) and kept:  # it is in the export's tail or lead:
                start = max(row["start"], min(start, row["end"] - MIN_EXPORT_S))  # the least of
                end = min(row["end"], max(end, start + MIN_EXPORT_S))  # the row that brings it
            if too_short(start, end):  # the rest goes with the cut
                info.held -= p1 - p0
                if h is not None:
                    info.moves[h] = (p1 - p0, TAKE_REST)
                if t is not None:
                    info.moves[t] = (p0 - p1, TAKE_REST)
                continue
            for c, x in ((head, h), (tail, t)):
                if c is not None and x is not None:  # a snap is bounded: settled like a tail
                    info.moves[x] = (c.t - c.asked, _snap_why(c))
            made.append((start, end))
        joined: list[tuple[float, float]] = []
        for piece in made:  # pieces a snap brought together are one again
            if joined and piece[0] <= joined[-1][1] + 1e-6:
                joined[-1] = (joined[-1][0], max(joined[-1][1], piece[1]))
            else:
                joined.append(piece)
        if not joined:
            info.counts["removed"] += 1
            continue
        if joined == [(row["start"], row["end"])]:
            out.append(row)
            continue
        mark = {"exact": True} if exact else {}  # a found word moves the edge, not the row's tails
        out.append({**row, "start": joined[0][0], "end": joined[0][1], **mark})
        info.counts["shortened"] += 1
        for start, end in joined[1:]:
            label = row.get("label") if isinstance(row.get("label"), str) else None
            op = {"source": row["source"], "start": start, "end": end, "label": label}
            taken = [*rows, *(r for r in out if r is not None)]
            piece = _range_row(op, taken, durations, where)[1]
            if not exact:
                piece.pop("exact")  # an internal piece: the export plans its edges as the row's
            out.append(piece)
            info.counts["split"] += 1
    left = [r for r in out if r is not None]
    behind = iter(hidden)
    final: list[dict[str, Any]] = []
    for r in out:
        if r is None:
            r = next(behind)
            if not any(_holds(k, r) for k in left):  # its clip went: the footage goes too
                info.counts["removed"] += 1
                continue
        final.append(r)
    return final, info


def _holds(outer: dict[str, Any], inner: dict[str, Any]) -> bool:
    """Whether the row ``outer`` contains the range of the row ``inner`` (same source)."""
    return (
        outer is not inner
        and outer["source"] == inner["source"]
        and outer["start"] <= inner["start"] + 1e-6
        and inner["end"] <= outer["end"] + 1e-6
    )


def _snap_why(c: amounts.Cut) -> str:
    """Why a cut edge moved: out of the spans it fell in, to a pause, or onto a found word."""
    if c.kinds:
        return f"to keep {' and '.join(KEPT_WHOLE[k] for k in c.kinds)} whole"
    return "onto a found word" if c.exact else c.why


def _secs(t: float) -> str:
    """Seconds for the user: tenths under 10 s, whole ones above."""
    return f"{t:.1f}" if abs(t) < 9.95 else f"{t:.0f}"


def _clock(t: float, fine: bool = False) -> str:
    """``m:ss`` of ``t`` seconds of the edited video, ``m:ss.s`` when ``fine``."""
    if fine:
        tenths = round(t * 10)
        return f"{tenths // 600}:{tenths % 600 // 10:02d}.{tenths % 10}"
    s = round(t)
    return f"{s // 60}:{s % 60:02d}"


def _widened(start: float, end: float, duration: float | None) -> tuple[float, float]:
    """``start``-``end`` widened to :data:`MIN_EXPORT_S` around its middle, kept within 0 and
    ``duration`` (when known; a source shorter than that keeps what it has)."""
    # the end from the rounded start, so the range is MIN_EXPORT_S to the millisecond
    start = round((start + end) / 2 - MIN_EXPORT_S / 2, 3)
    end = round(start + MIN_EXPORT_S, 3)
    if start < 0:
        start, end = 0.0, MIN_EXPORT_S
    if duration is not None and end > duration:
        start, end = max(0.0, round(duration - MIN_EXPORT_S, 3)), duration
    return start, end


def _snapped(row: dict[str, Any], snap: Snap, durations: Mapping[str, float | None]) -> float:
    """The end of ``row`` (just moved later) at the end of the phrase it lands in, never past
    the source's end."""
    end = row["end"]
    try:
        end = max(end, float(snap(row["source"], end)))
    except (TypeError, ValueError, KeyError):  # an end that cannot be snapped stays as it is
        return end
    duration = durations.get(row["source"])
    return min(end, duration) if duration is not None else end


def _color_op(op: dict[str, Any], where: str) -> dict[str, Any]:
    """``{mode, strength}`` of a color op; ``strength`` is None for off (it has none) and when
    the op gives none."""
    mode = op.get("mode")
    if mode not in COLOR_MODES:
        raise OpsError(f"{where}: mode must be one of {', '.join(COLOR_MODES)}")
    strength = op.get("strength")
    if strength is not None and (
        isinstance(strength, bool)
        or not isinstance(strength, (int, float))
        or not 0 <= strength <= 1
    ):
        raise OpsError(f"{where}: strength must be a number from 0 to 1")
    if strength is not None:
        strength = round(strength * 20) / 20  # the slider's 5% steps
    return {"mode": mode, "strength": None if mode == "off" else strength}


def extra_moments(raw: Any) -> list[dict[str, Any]]:
    """The ``moments`` a saved proposal carries (look_for finds that are not in
    highlights.json) that ``add`` can take again: dicts with an id, a source and times."""

    def usable(m: Any) -> bool:
        return (
            isinstance(m, dict)
            and isinstance(m.get("id"), str)
            and isinstance(m.get("source"), str)
            and all(
                isinstance(m.get(k), (int, float)) and math.isfinite(m[k]) for k in ("start", "end")
            )
        )

    return [m for m in raw if usable(m)] if isinstance(raw, list) else []


def _score(cand: dict[str, Any] | None) -> float:
    v = (cand or {}).get("score")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0


def _check(
    rows: list[dict[str, Any]],
    durations: Mapping[str, float | None],
    name: Callable[[str], str],
) -> list[dict[str, Any]]:
    """``rows`` cleaned, with the rules of ``validate_segments``; else :class:`OpsError`."""

    def fail(rule: str, i: int, row: Any, **info: Any) -> OpsError:
        who = name(str(row.get("id"))) if isinstance(row, dict) else ""
        match rule:
            case "count":
                return OpsError(f"the sequence can hold at most {MAX_SEGMENTS} moments")
            case "id":
                return OpsError(f"{who}: ids must be unique strings of 1-64 characters")
            case "source":
                return OpsError(f"{who}: its source is not part of this project")
            case "number":
                return OpsError(f"{who}: start and end must be numbers")
            case "range":
                return OpsError(
                    f"{who}: needs 0 <= start and end at least {MIN_EXPORT_S}s after start "
                    f"(got {info['start']:g}-{info['end']:g})"
                )
            case "unreadable":
                return OpsError(f"{who}: its source cannot be read")
            case "past":
                return OpsError(
                    f"{who}: end {info['end']:g}s is past the source's {info['duration']:g}s"
                )
            case "label":
                return OpsError(f"{who}: label must be text of at most {LABEL_MAX} characters")
            case "exact":
                return OpsError(f"{who}: exact must be true or false")
        return OpsError(
            "the sequence must be a list of moments"
        )  # list, object: not from apply_ops

    return check_segments(
        rows, has_source=lambda s: s in durations, duration=durations.__getitem__, fail=fail
    )


def _in_order(ids: list[str], old: dict[str, tuple[int, Any]]) -> set[str]:
    """The most ``ids`` (kept rows, in their new order) that are still in their old order: the
    longest increasing run of old positions. The others count as moved."""
    tails: list[int] = []  # tails[k]: index in ids ending the best run of length k + 1
    prev: list[int] = [-1] * len(ids)
    for i, sid in enumerate(ids):
        pos = old[sid][0]
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if old[ids[tails[mid]]][0] < pos:
                lo = mid + 1
            else:
                hi = mid
        prev[i] = tails[lo - 1] if lo else -1
        if lo == len(tails):
            tails.append(i)
        else:
            tails[lo] = i
    out: set[str] = set()
    i = tails[-1] if tails else -1
    while i >= 0:
        out.add(ids[i])
        i = prev[i]
    return out


CHANGE_ORDER = ("added", "removed", "moved", "lengthened", "shortened", "trimmed", "relabelled")


def change_counts(rows: list[dict[str, Any]], color: dict[str, Any] | None = None) -> str:
    """``"2 added, 1 lengthened, color auto"`` for a :func:`diff` and its ``color`` op: what a
    proposal really changes (``"no change"`` when nothing)."""
    n: dict[str, int] = {}
    for row in rows:
        for c in row.get("changes", []):
            n[c] = n.get(c, 0) + 1
    parts = [f"{n[c]} {c}" for c in CHANGE_ORDER if n.get(c)]
    if color:
        parts.append(f"color {color.get('mode')}")
    return ", ".join(parts) or "no change"


def summary_gap(
    summary: str, rows: list[dict[str, Any]], color: dict[str, Any] | None = None
) -> str | None:
    """A sentence for the model when ``summary`` claims a change (extended, shortened, trimmed,
    added, removed, moved, color) that the :func:`diff` ``rows`` and ``color`` op do not make;
    None when every claim holds."""
    made = {c for row in rows for c in row.get("changes", [])}
    false = [
        name
        for name, words, needs in _CLAIM_WORDS
        if words.search(summary) and not made & set(needs)
    ]
    if _COLOR_WORDS.search(summary) and not color:
        false.append("color")
    if not false:
        return None
    return (
        f"The summary says it {', '.join(false)}, but the ops really make: "
        f"{change_counts(rows, color)}. Make the ops do what the summary says, or fix the "
        "summary, and propose again."
    )


def diff(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per row, in ``after``'s order then the removed rows: ``{id, label, changes, before,
    after}``. ``changes`` is ``["added"]``, ``["removed"]`` or any of ``moved`` (out of its old
    order among the kept rows, counting as few rows as possible), ``lengthened`` and
    ``shortened`` (the clip got longer or shorter), ``trimmed`` (its edges moved, its length did
    not) and ``relabelled``; ``before``/``after`` are ``{pos, start, end, label}`` or None."""
    old = {s["id"]: (i, s) for i, s in enumerate(before, 1)}
    new_ids = {s["id"] for s in after}
    stayed = _in_order([s["id"] for s in after if s["id"] in old], old)

    def place(pos: int, s: dict[str, Any]) -> dict[str, Any]:
        return {"pos": pos, "start": s["start"], "end": s["end"], "label": s.get("label", "")}

    rows: list[dict[str, Any]] = []
    for i, s in enumerate(after, 1):
        was = old.get(s["id"])
        if was is None:
            changes = ["added"]
        else:
            changes = []
            if s["id"] not in stayed:
                changes.append("moved")
            if (was[1]["start"], was[1]["end"]) != (s["start"], s["end"]):
                grew = (s["end"] - s["start"]) - (was[1]["end"] - was[1]["start"])
                changes.append(
                    "lengthened"
                    if grew > LENGTH_EPS
                    else "shortened"
                    if grew < -LENGTH_EPS
                    else "trimmed"
                )
            if was[1].get("label", "") != s.get("label", ""):
                changes.append("relabelled")
        rows.append(
            {
                "id": s["id"],
                "label": s.get("label", ""),
                "changes": changes,
                "before": place(*was) if was else None,
                "after": place(i, s),
            }
        )
    for i, s in enumerate(before, 1):
        if s["id"] not in new_ids:
            rows.append(
                {
                    "id": s["id"],
                    "label": s.get("label", ""),
                    "changes": ["removed"],
                    "before": place(i, s),
                    "after": None,
                }
            )
    return rows
