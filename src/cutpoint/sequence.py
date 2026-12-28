"""``cutpoint sequence``: the project's edit sequence, the one ``cutpoint ui`` edits
(``ui/review.json``), shown and changed on the command line by the AI Chat's ops (#1384).

The ops are :func:`cutpoint.assistant.ops.apply_ops`'s, given what the chat gives it: the
sequence rows, the analysis moments (:func:`cutpoint.moments.moments_view`), the sources'
durations and an :class:`cutpoint.assistant.edges.EdgePlanner`, so lengths, edit times and the
edges a range op cuts at are those of the export. An op names a moment by its CLI id (``h001``)
or its span id; the ``color`` op is refused (it is a project setting, not the sequence). An
apply is not recorded in the AI Chat's history.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from cutpoint import cache, jsonout
from cutpoint.ad_mark import ad_bounds, ad_rows_by_id
from cutpoint.assemble import check_joins
from cutpoint.assistant import amounts, context, edges
from cutpoint.assistant.ops import (
    Durations,
    OpsError,
    _check,
    _output_op,
    apply_ops,
    base_key,
    change_counts,
    output_flags,
)
from cutpoint.assistant.proposing import _real_ops
from cutpoint.config import remap_source
from cutpoint.errors import FFmpegError, StaleSequenceError
from cutpoint.ffmpeg_utils import probe
from cutpoint.moments import moments_view
from cutpoint.projectfiles import UI_DIR, load_highlights
from cutpoint.segments import moment_id

logger = logging.getLogger(__name__)

REVIEW = f"{UI_DIR}/review.json"  # the sequence, shared with cutpoint ui
UNREADABLE = (
    "; fix or delete ui/review.json (it also keeps the sequence's target length and joins), "
    "then run again; nothing was changed"
)


def _duration(path: str) -> float | None:
    """Seconds of the source ``path`` (read where ``source_remap`` puts it), None if unreadable."""
    try:
        return probe(remap_source(path)).duration
    except (OSError, ValueError, FFmpegError):  # JSONDecodeError is a ValueError
        logger.debug("cannot read the duration of %s", path, exc_info=True)
        return None
    except Exception:
        logger.warning("Unexpected error reading the duration of %s", path)
        logger.debug("duration failed", exc_info=True)
        return None


class _Ids:
    """The id lookup :func:`cutpoint.assistant.proposing._real_ops` takes (the chat's
    ``MomentTable``): a moment's CLI id (``h001``) or span id, or a sequence row's id, to the
    real id; :meth:`name` is how errors write an id (its CLI id where it has one)."""

    def __init__(
        self,
        candidates: list[dict[str, Any]],
        segments: list[dict[str, Any]],
        durations: Durations,
    ) -> None:
        self.durations = durations
        self._real: dict[str, str] = {}
        self._name: dict[str, str] = {}
        for c in candidates:
            self._real[c["id"]] = c["id"]
            if isinstance(c.get("cli_id"), str):
                self._real.setdefault(c["cli_id"], c["id"])
                self._name.setdefault(c["id"], c["cli_id"])
        for s in segments:
            self._real.setdefault(s["id"], s["id"])
        self._files = context.file_names(list(durations), local=True)

    def real(self, given: Any) -> str | None:
        if not isinstance(given, str):
            return None
        return self._real.get(given.strip()) or self._real.get(given.strip().lower())

    def name(self, real: str) -> str:
        return self._name.get(real, real)

    def cli_id(self, real: str) -> str | None:
        return self._name.get(real)

    def file(self, source: Any) -> str:
        if not isinstance(source, str):
            return ""
        return self._files.get(source, context.file_name(source))


@dataclass
class State:
    """A project's sequence as read, with what :func:`apply_ops` needs."""

    project: Path
    highlights: dict[str, Any]
    doc: dict[str, Any] | None  # ui/review.json as read; None: there is none yet
    segments: list[dict[str, Any]]
    candidates: list[dict[str, Any]]
    durations: Durations
    planner: edges.EdgePlanner
    ids: _Ids
    key: str  # ops.base_key of the sequence and highlights.json

    @property
    def file(self) -> Path:
        return self.project / REVIEW

    def key_of(self, segments: list[dict[str, Any]]) -> str:
        """The base key ``segments`` have as this project's sequence."""
        return base_key(segments, self.highlights)


def _review(project: Path) -> dict[str, Any] | None:
    """``ui/review.json`` of ``project``; None when there is none. A file that cannot be read
    or is not an object is an error, so it is never written over."""
    file = project / REVIEW
    try:
        doc = cache.read_json(file)
    except FileNotFoundError:
        return None
    except ValueError as err:
        raise ValueError(f"{str(err).rstrip('.')}{UNREADABLE}") from err
    if not isinstance(doc, dict):
        raise ValueError(f"{file} is not a JSON object{UNREADABLE}")
    return doc


def load(project: Path, planner: edges.EdgePlanner | None = None) -> State:
    """Read the sequence of ``project`` (none yet: empty) and its analysis.

    Raises:
        FileNotFoundError: No project folder or no ``highlights.json``.
        ValueError: ``highlights.json`` or ``ui/review.json`` cannot be read or is invalid.
    """
    if not project.is_dir():
        raise FileNotFoundError(f"project not found: {project}")
    hl = load_highlights(project, strict=True, need="candidates")
    doc = _review(project)
    known = {
        s["path"]: s.get("duration") if isinstance(s.get("duration"), int | float) else None
        for s in hl.get("sources") or []
        if isinstance(s, dict) and isinstance(s.get("path"), str)
    }
    durations = Durations(known, _duration)
    try:
        segments = _check((doc or {}).get("segments", []), durations, str)
    except OpsError as err:
        raise ValueError(f"{project / REVIEW}: {err}{UNREADABLE}") from err
    candidates = (moments_view(hl) or {}).get("candidates") or []
    planner = planner or edges.EdgePlanner(project, remap_source)
    ids = _Ids(candidates, segments, durations)
    key = base_key(segments, hl)
    return State(project, hl, doc, segments, candidates, durations, planner, ids, key)


def rows(state: State, segments: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Per row of ``segments`` (default: the state's): its place, ids, source range, the range
    the export plans, its planned length, where it sits in the edited video (edit seconds,
    :func:`amounts.edit_map`) and its own edge settings (``smart_tail``, ``speech_aware``,
    ``sticky_start``, ``sticky_end``, #1467)."""
    segs = state.segments if segments is None else segments
    planned = state.planner.plan(segs) if segs else {}
    by_ad = ad_rows_by_id(state.highlights.get("candidates") or [], moment_id) if segs else {}
    out = []
    for pos, (s, (a, b)) in enumerate(zip(segs, amounts.edit_map(segs, planned), strict=True), 1):
        start, end = planned.get(s["id"], (s["start"], s["end"]))
        out.append(
            {
                "pos": pos,
                "id": s["id"],
                "cli_id": state.ids.cli_id(s["id"]),
                "source": s["source"],
                "start": s["start"],
                "end": s["end"],
                "planned_start": start,
                "planned_end": end,
                "len": round(b - a, 3),
                "edit_from": round(a, 3),
                "edit_to": round(b, 3),
                "exact": s.get("exact") is True,
                # the row's own edge settings (#1467): False turns that off for this clip
                "smart_tail": s.get("smart_tail") is not False,
                "speech_aware": s.get("speech_aware") is not False,
                "sticky_start": s.get("sticky_start") is True,  # kept where it was dragged
                "sticky_end": s.get("sticky_end") is True,
                "label": s.get("label", ""),
                # planned shorter than saved, to leave an ad out (#1862); only when it is
                **({"ad_cut": True} if ad_bounds(s, by_ad).get("ad_cut") else {}),
            }
        )
    return out


def total(table: list[dict[str, Any]]) -> float:
    """Planned seconds of the :func:`rows` ``table``."""
    return table[-1]["edit_to"] if table else 0.0


def read_ops(text: str, where: str) -> list[Any]:
    """The ops list of the JSON ``text`` (``where``: the file it came from, for the error).

    Raises:
        OpsError: Not valid JSON or not a list.
    """
    try:
        ops = json.loads(text)
    except ValueError as err:
        raise OpsError(f"{where}: not valid JSON ({err})") from None
    if not isinstance(ops, list):
        raise OpsError(f"{where}: ops must be a JSON list of edits")
    return ops


@dataclass
class Applied:
    """What :func:`apply` makes: the new sequence and what changed."""

    after: list[dict[str, Any]]
    diff: list[dict[str, Any]]
    length_before: float
    length: float
    line: str
    adjustments: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)


ASSEMBLE_ONLY = ("captions", "loudnorm", "transition")  # set_output fields clips has no flag of


def output_refusal(n: int, op: dict[str, Any]) -> str:
    """Why ``sequence apply`` takes no set_output op ``n`` (#1385): its settings are export
    flags, which the message names (:func:`output_flags`; a false ``vertical``, ``captions``
    or ``loudnorm`` is that flag left out). A wrong op gets its own error instead."""
    where = f"op {n} (set_output)"
    given = _output_op(op, where)
    flags = " ".join(output_flags(given))
    left = [f"--{k}" for k in ("vertical", "captions", "loudnorm") if given.get(k) is False]
    command = (
        "assemble <project> --sequence"
        if any(k in given for k in ASSEMBLE_ONLY)
        else "clips or assemble <project> --sequence"
    )
    how = " ".join(x for x in (command, flags, f"without {' or '.join(left)}" if left else "") if x)
    return (
        f"{where}: export settings are flags of clips and assemble, not the sequence; "
        f"use {how} instead"
    )


def apply(state: State, ops: list[Any]) -> Applied:
    """Apply ``ops`` to the state's sequence as the AI Chat does; nothing is written.

    Raises:
        OpsError: An op is wrong (the message names it), or it is a ``color`` or
            ``set_output`` op (:func:`output_refusal`).
    """
    for n, op in enumerate(ops, 1):
        if isinstance(op, dict) and op.get("op") == "color":
            raise OpsError(
                f"op {n} (color): the color is a project setting, not the sequence; "
                "use clips --color instead"
            )
        if isinstance(op, dict) and op.get("op") == "set_output":
            raise OpsError(output_refusal(n, op))
    mapped, problem = _real_ops(ops, state.ids)  # type: ignore[arg-type]  # duck-typed table
    if mapped is None:
        raise OpsError(problem)
    out = apply_ops(
        state.segments,
        mapped,
        state.candidates,
        state.durations,
        name=state.ids.name,
        planner=state.planner,
    )
    if out.error:
        raise OpsError(out.error)
    after = out.after or []
    before_s = total(rows(state))
    after_s = total(rows(state, after))
    return Applied(
        after,
        out.diff,
        before_s,
        after_s,
        f"{change_counts(out.diff)}; {before_s:.1f} s -> {after_s:.1f} s",
        out.adjustments,
        out.notes,
        [r["id"] for r in out.diff if "removed" in r["changes"]],
    )


def save(state: State, after: list[dict[str, Any]], expect: str) -> Path:
    """Write ``after`` as the sequence of ``ui/review.json``, keeping its other keys (the
    target length, the joins), once it is read again and its :func:`base_key` is still
    ``expect``.

    Raises:
        StaleSequenceError: The sequence or ``highlights.json`` changed meanwhile.
        ValueError: ``ui/review.json`` became unreadable.
    """
    now = load(state.project, state.planner)
    check_base(now, expect)
    doc = {
        **(now.doc or {}),
        "segments": after,
        "updated": datetime.now().isoformat(timespec="seconds"),
    }
    now.file.parent.mkdir(exist_ok=True)
    cache.save_json(now.file, doc, remake=True)  # ui/ removed meanwhile (an empty one a failed
    return now.file  # cutpoint ui proxy build made) is made again


def check_base(state: State, base: str | None) -> None:
    """Raise :class:`StaleSequenceError` when ``base`` is given and is not the state's key."""
    if base is not None and base != state.key:
        raise StaleSequenceError(
            f"the sequence or highlights.json changed since base key {base} (now {state.key}); "
            "run cutpoint sequence show again and apply on that; nothing was written"
        )


def _join_name(item: object, n: int) -> str:
    """How a saved join is named in a warning: ``a \u2192 b`` (``from \u2192 to`` for the old
    format of ``assemble --joins``), else its place in the list."""
    if isinstance(item, dict):
        for x, y in (("a", "b"), ("from", "to")):
            if isinstance(item.get(x), str) and isinstance(item.get(y), str):
                return f"{item[x]} \u2192 {item[y]}"
    return f"join {n}"


def joins(state: State) -> list[dict[str, str]]:
    """The joins saved with the sequence (``ui/review.json`` ``joins``: clip ids ``a`` then
    ``b`` and a ``transition``), as ``cutpoint ui``'s assemble reads them: none when one is
    invalid, with a WARNING and the ``--json`` warning ``sequence_joins_dropped`` naming the
    joins dropped and why."""
    raw = (state.doc or {}).get("joins", [])
    try:
        return check_joins(raw)
    except ValueError as err:
        names = (
            ", ".join(_join_name(item, n) for n, item in enumerate(raw, 1))
            if isinstance(raw, list)
            else "the joins value"
        )
        message = (
            f"Ignored the saved joins in {state.file} ({err}); the sequence is exported "
            f"without them, dropped: {names}. Set them again in cutpoint ui, or fix the file"
        )
        jsonout.log_warn("sequence_joins_dropped", message, [state.file], logger=logger)
        return []
