"""Sequence edits the assistant proposes, checked and applied without side effects.

A sequence is the review's segment list (``{id, source, start, end, label}``, as
``cutpoint.ui.validate_segments`` returns it). :func:`apply_ops` applies the model's ops to a
copy and checks the result with the same rules, so a proposal that applies here also saves.
Its errors are plain sentences the model reads and retries on.

Ops (positions count from 1; an ``at`` or ``to`` of 0 is the first):

* ``{"op": "add", "id", "at"?, "start"?, "end"?, "exact"?}``: a moment into the sequence
  (default: last, the moment's own range). ``"exact": true`` (the chat sets it on an add at a
  find_words edge) makes the row exact, as an ``add_range`` row, unless its edges were ignored.
  Without it, an edge given in a dialogue stretch or an event and its reaction (``planner``)
  moves to the span's nearer side, however far, within the source (:func:`amounts.leave`,
  #1375), unless that leaves the clip under :data:`MIN_EXPORT_S` (or flips it), or runs it into
  an exact clip of the source it did not overlap: then those edges stay as asked, with a note
  and a line for the user.
* ``{"op": "add_range", "source", "start", "end", "at"?, "label"?}``: an exact source range
  (a word splice), not tied to a moment: any range of a project source, as often as asked. Its
  row has ``"exact": true``: the export cuts it at exactly ``start`` and ``end`` (no tails,
  padding or speech-aware move) and ``assemble`` joins it with hard cuts. Its id is ``r`` and a
  hash of the range (a suffix for a repeat), so the same ops give the same ids again.
* ``{"op": "remove", "id"}``.
* ``{"op": "move", "id", "to"}``.
* ``{"op": "rename", "id", "label"}`` (#1712): the clip's new label, as the editor's rename
  sets it: trimmed, not empty, at most :data:`LABEL_MAX` characters of printable text and plain
  spaces. Its edges and length stay; the diff calls it ``relabelled`` (none for the same label).
* ``{"op": "trim", "id", "start"?, "end"?, "exact"?}`` in source seconds, or
  ``start_delta``/``end_delta`` in seconds added to the current edge (negative: earlier). An end
  moved later is snapped to the end of the utterance it lands in (:data:`Snap`), never past the
  source's end; not that of an exact row. ``"exact": true`` (the chat sets it on a trim to a
  find_words edge) makes the row exact, as an ``add_range`` row. Each edge it moves on a plain
  row, inward or outward, is sticky (``sticky_start`` / ``sticky_end``, as a drag in the UI,
  #1691): the export adds no speech move, padding or tail there, and an end inside an event
  stays where it was asked. Auto-fill's lengthening (:mod:`cutpoint.assistant.topup`) stays
  plain: its ends keep their tail.
* ``{"op": "cut_range" | "keep_range", "edit_from", "edit_to", "exact"?}``: cut (or keep only)
  that stretch of the edited video, in seconds of its planned length (the ``len`` the model
  sees, :mod:`cutpoint.assistant.amounts`). Rows wholly inside it go (keep_range: wholly
  outside), rows across an edge are shortened, and a cut inside one row splits it: the second
  piece is a new row as an ``add_range`` row's, with the label and not exact. An edge moves to
  the nearest pause at most :data:`amounts.RANGE_SNAP_S` away (out of a dialogue stretch or an
  event, ``planner``, else to a sentence end, else off a word: :func:`amounts.snap`), and the
  movable edge settles the planned amount within :func:`amounts.tolerance`. ``from``/``to`` and
  ``start``/``end`` are taken for ``edit_from``/``edit_to``; ``"exact": true`` (the chat sets
  it on a range op whose every edge is at a find_words edge) cuts at exactly these times and
  makes the rows cut exact, each keeping its planned lead and tail at an edge the op did not
  set (#1464). Exact rows are not shortened or split. :attr:`Outcome.adjustments` has a line for the user on each.
* ``{"op": "shorten", "seconds" | "to", "from"?, "ids"?, "exact"?}``: take ``seconds`` of
  planned length off the edited video, or (``to``, #1369) make each clip ``to`` seconds long,
  as ``"each"`` with each clip's own amount (one already that short stays as it is: a shorten
  never lengthens; no ``from``); ``ids`` shortens only those clips. ``from``: ``"start"`` or ``"end"`` takes them off its opening or close,
  clip by clip (a clip that fits wholly in what is left goes, with the touching clips it
  shares a dialogue stretch with; the next is cut short at its first edge, giving all it can
  short of what is left, and the next gives the rest; a clip that can give nothing passes it
  on); ``"each"``
  takes ``seconds`` off every clip, each on its own (a clip that cannot give them gives what
  it can, never another clip's share); ``"evenly"`` (the default) takes ``seconds`` in all,
  free room first, then shared by clip length, a clip that cannot give its share passing it
  on (:func:`cutmenu.shares`). The cuts are chosen by menus as ``fit_to``'s
  (:mod:`cutmenu`): every place the cut rule can put each edge, at a pause as a range op's
  edge (:func:`amounts.snap`), moved out of a dialogue stretch or event to the span's edge so
  the clip keeps it whole and gives less (#1692); a clip that stays keeps every dialogue
  stretch it plays whole, an event may be cut out whole, and a stretch across the edge of two
  touching clips is one piece (#1995).
  The amount lands within :func:`amounts.tolerance`; exact rows are not touched, and
  ``"exact": true`` cuts at exactly the times worked out and makes the rows cut exact, at
  their planned edges where they were not cut (#1464). Cuts are measured from the clip's
  planned edges, and each edge it moves on a plain row is sticky (``sticky_start`` /
  ``sticky_end``, as a drag in the UI, #1488): the export adds no speech move, padding or tail
  there, so continuous talk loses the seconds asked, not what the export would finish again.
  Shortening by the whole edit or more is an error. :attr:`Outcome.adjustments` has a line for
  the user; the ids it removes join :attr:`Outcome.range_removed`.
* ``{"op": "fit_to", "seconds", "bound"?}`` (#1370, #1781): make the whole edit ``seconds``
  long, as planned, landing in :func:`amounts.fit_window`: ``bound`` (:data:`amounts.FIT_BOUNDS`)
  is ``"exact"`` (the default) or ``"about"``, at or just under the length (within
  :func:`amounts.tolerance`); ``"at_most"``, the same and never over it; ``"at_least"``, at or
  just over it. The chat copies the turn's bound onto the op. Over the window, it keeps the
  best that fit: on a ladder of keep budgets (none when the cut is at most
  :data:`FIT_REMOVE_SHARE` of the edit, then less and less down to the length itself) the
  units with the best moment score are kept while they fit, one that does not fit is skipped
  and the next tried, and never every clip; the others are removed, and
  :func:`cutmenu.shorten` takes the rest (shared as a shorten from ``"evenly"`` shares it: free
  room first, then in proportion to each clip's length, a clip that cannot give its share
  passing it on), keeping sticky edges where they are, or the plain ends lengthen back up. A
  unit is a plain clip, every piece of one tightened clip (``piece_of``), removed whole by the
  clip's score and never cut, or touching clips that share a dialogue stretch
  (:func:`cutmenu.joined`). With the lowest scores removed first as before
  (each while the edit stays at least ``seconds`` long), these kept sets are fitted the most
  kept moment score first, and the first that lands is kept (of two as good, the fewer
  removed); when none lands, the fit outside the window kept is, at most, the closest at or
  under; at least, the closest at or over; about, the nearest within
  :data:`cutpoint.assistant.window.TOLERANCE`; exact, the closest at or under when it keeps
  :data:`FIT_UNDER_SHARE` of the length, else the nearer of that one and the closest over.
  Under the window, the ends of the plain clips move later within :func:`end_room`, snapped to
  a phrase end (plain, as Auto-fill's); it adds no moment. Its length is measured as planned,
  snaps included; cuts land at pauses and never inside a word, a dialogue stretch or an event.
  A clip that stays keeps every dialogue stretch it plays whole, and a stretch across the edge
  of two touching clips is one piece: neither is cut into its part, and the two are removed or
  kept as one unit, by the better score; an event may be cut out whole (#1884). When it
  stops over, the line names what holds the rest (:func:`cutmenu.blocked`, #1768). Exact clips
  (but whole tightened clips), sticky edges and clips without a moment score stay. An edit
  already within the window, and a fit that changes nothing, is an error; one that comes short
  or over says so in its line, with the length it has. The ids it removes join
  :attr:`Outcome.range_removed`.
* ``{"op": "tighten", "mode"?, "max_pause"?, "ids"?}`` (#1386, #1711): take the pauses between
  words out of the clips ``ids`` (default: every clip). ``mode`` (:data:`TIGHTEN_MODES`) is
  ``"dead_air"`` (default): each pause longer than ``max_pause`` seconds (default
  :data:`DEAD_AIR_S`, within :data:`DEAD_AIR_BOUNDS`) shrinks to a :data:`DEAD_AIR_BEAT_S` beat
  and no piece is left under :data:`DEAD_AIR_PIECE_S`, so the exchanges stay whole; or
  ``"every_pause"``, asked for in so many words: each pause longer than ``max_pause`` (default
  :data:`MAX_PAUSE_S`, within :data:`MAX_PAUSE_BOUNDS`) shrinks to ``max_pause`` and no piece is
  left under :data:`MIN_PIECE_S`. The
  breath after the word before and the lead breath before the next are kept; a pause in an
  event and its reaction (``planner``) is kept, one in a dialogue stretch shrinks too. A clip is split as a range op splits it
  (the first piece keeps its id, the others get ``add_range`` ids, all keep its label and name
  the clip in ``piece_of``, so ``fit_to`` removes them as one), and every piece is exact, cut at the clip's planned edges and at the pauses: the export's tails
  would fill the pauses again. Exact clips, clips the export drops and clips of a source
  without transcript stay as they are. No pause to cut is an error.
  :attr:`Outcome.adjustments` has a line for the user: the pauses cut, the seconds, the pieces
  left and the shortest one.
* ``{"op": "order", "ids"}``: every sequence id once, in the new order.
* ``{"op": "sort", "by": "time" | "score" | "length", "desc"?}``.
* ``{"op": "color", "mode": "off" | "auto" | "underwater", "strength"?}``: the project's Color
  setting (``strength`` 0-1; left as it is when omitted), not a row of the sequence. At most one
  per proposal; :attr:`Outcome.color` has it.
* ``{"op": "set_output", "vertical"?, "captions"?, "loudnorm"?, "transition"?, "smart_tail"?,
  "speech_aware"?}`` (#1385): the Export panel's settings, not a row of the sequence; each
  field is a flag of ``clips`` / ``assemble`` (:func:`output_flags`): booleans, and
  ``transition`` ``"cut"`` or ``"fade"``. At least one field; at most one per proposal;
  :attr:`Outcome.output` has the fields given.

An exact row is not separated from the clips it overlaps, as the export separates the others:
when a trim, cut_range, keep_range or shorten makes a row exact, a clip next to it that would
get footage back keeps the edges it had, as an exact row, and a row the export hid that would
play now goes; an edge the op did not set stops where it was planned, and one it set that runs
into such a clip is an error (:func:`_pin_neighbours`, #1409). A plain clip the export would hide inside such an exact row
is pinned at its planned edges too, unless the row grew over it (#1466), as is one the export
would hide otherwise while no other row plays its footage, and one the export separated from a
pinned clip whose edges would change (#1694). A clip whose range did not
overlap the row stays plain: the export stops its tail and lead at an exact row, as at a plain
one, unless it met footage a cut_range or keep_range took out: that stays cut (#1430). The op's
line says so. A trim, remove, range or shorten op next to an exact row it leaves as it is never
makes a plain row play more of that row's footage either: a row the export hid that would play
now goes, a clip next to it keeps its edges, and a plain trim's edge into it is an error
(:func:`_guard_walls`, #1421), as is a plain ``add`` whose clip would play any of it (#1425).

A row's own edge settings (:data:`cutpoint.segments.ROW_FLAGS`, #1467) go with it: its pieces
keep ``"smart_tail": false`` and ``"speech_aware": false``, and a sticky edge (one the user
dragged) stays sticky while it is where it was; an op that moves it, or a piece's new inner
edge, is not sticky: the export plans it (:func:`_unstick`). The exception is the edges a
shorten or a trim moves on plain rows: they are sticky, and stay so unless a later op other
than these moves them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from cutpoint.assistant import amounts
from cutpoint.assistant.ops.claims import (  # noqa: F401 - names callers import from here
    CHANGE_ORDER,
    CHANGE_WORDS,
    CLAIMS,
    LENGTH_EPS,
    OUTPUT_NAMES,
    _in_order,
    change_counts,
    diff,
    output_parts,
    summary_gap,
)
from cutpoint.assistant.ops.length import (  # noqa: F401 - names callers import from here
    FIT_REMOVE_SHARE,
    FIT_UNDER_SHARE,
    MAX_GROW_S,
    REPLAYS,
    REPLAYS_EXACT,
    SHORTEN_FROM,
    _amount,
    _cut_at,
    _Each,
    _first_edge,
    _Fit,
    _fit_longer,
    _fit_pick,
    _fit_remove,
    _fit_to,
    _fit_units,
    _Given,
    _keep_best,
    _lengthened,
    _longer_count,
    _merge,
    _moves_said,
    _piece_parent,
    _PlanCache,
    _positions,
    _removable,
    _Run,
    _score,
    _shorten,
    _shorten_line,
    _Shortened,
    _shortened,
    _snapped,
    _sticky,
    _Tried,
    _Unit,
    end_room,
)
from cutpoint.assistant.ops.ranges import (  # noqa: F401 - names callers import from here
    EDGE_S,
    EXACT_WHOLE,
    KEPT_WHOLE,
    TAKE_REST,
    OpsError,
    _at_error,
    _cut_rows,
    _Cuts,
    _first_or_last,
    _holds,
    _number,
    _Places,
    _range_row,
    _snap_why,
    _whole,
    _widened,
)
from cutpoint.assistant.ops.tighten import (  # noqa: F401 - names callers import from here
    MIN_TIGHTEN_CUT_S,
    _pause_cuts,
    _tighten_notes,
)
from cutpoint.assistant.ops.walls import (  # noqa: F401 - names callers import from here
    NEAR_S,
    NEW_FOOTAGE_S,
    _guard_walls,
    _pin_neighbours,
    _pin_new,
    _Pins,
    _plays_new,
    _removed_spans,
    _settle_pins,
)
from cutpoint.boundaries import EPS, SpeechSettings
from cutpoint.clips import MIN_EXPORT_S, inside_exact, too_short
from cutpoint.config import COLOR_MODES
from cutpoint.segments import LABEL_MAX, MAX_SEGMENTS, check_segments

logger = logging.getLogger(__name__)

MAX_OPS = 100  # ops in one proposal
OPS = (
    *("add", "add_range", "remove", "move", "trim", "rename", "cut_range", "keep_range"),
    *("shorten", "fit_to", "tighten", "order", "sort", "color", "set_output"),
)
# set_output's fields (#1385), as the clips and assemble flags name them, and their values
OUTPUT_FIELDS: dict[str, tuple[Any, ...]] = {
    "vertical": (True, False),
    "captions": (True, False),
    "loudnorm": (True, False),
    "transition": ("cut", "fade"),
    "smart_tail": (True, False),
    "speech_aware": (True, False),
}
TIMING_FIELDS = ("smart_tail", "speech_aware")  # set_output's fields that move a clip's edges
SORT_KEYS = ("time", "score", "length")
# Where an end moved later to ``t`` (source path, seconds) ends instead: the end of the phrase it
# lands in (cutpoint.assistant.edges.EdgePlanner.phrase_end); ``t`` itself when it lands in silence.
Snap = Callable[[str, float], float]
ADD_SLACK_S = 10.0  # an add's start and end stay this close to the moment's own window


@dataclass
class Outcome:
    """What :func:`apply_ops` gives: ``after`` and its ``diff``, or the ``error``; ``color`` is
    the ``color`` op's ``{mode, strength}`` (strength None: leave it), None without one;
    ``output`` the ``set_output`` op's fields, None without one."""

    after: list[dict[str, Any]] | None = None
    diff: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    color: dict[str, Any] | None = None
    output: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)  # edges of an add that were ignored
    ignored: list[str] = field(default_factory=list)  # ids of the adds that had edges ignored
    adjustments: list[str] = field(default_factory=list)  # a range op's line for the user each
    range_removed: list[str] = field(default_factory=list)  # ids the range and shorten ops removed


class Planner(Protocol):
    """What the range ops need of :class:`cutpoint.assistant.edges.EdgePlanner`: the rows'
    exported edges, the stretches a cut stays out of, the words a cut goes between, and phrase
    ends (``snap``)."""

    def plan(self, rows: Sequence[dict[str, Any]]) -> dict[str, tuple[float, float]]: ...

    def protected(self, source: str) -> list[tuple[float, float, str]]: ...

    def sounds(self, source: str) -> list[tuple[float, float, str]]: ...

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


@contextmanager
def _internal_errors(n: int, kind: str) -> Iterator[None]:
    """Turn an unexpected exception of op ``n`` into an :class:`OpsError` (the model can send
    another op); the log names the op, never its rows."""
    try:
        yield
    except OpsError:
        raise
    except Exception as err:
        logger.warning("op %d (%s) failed unexpectedly", n, kind, exc_info=True)
        raise OpsError(
            f"op {n} ({kind}): could not be applied (internal error); "
            "try another op or other values"
        ) from err


def _steady(planner: Planner | None) -> AbstractContextManager[None]:
    """The planner's hold for one op (:meth:`cutpoint.assistant.edges.EdgePlanner.steady`,
    #1769): a shorten or fit_to plans the sequence hundreds of times, and each plan would stamp
    every source file and read the analysis files again. Within the hold they are read once per
    op, so a file changed during an op is seen from the next op on. A planner without one (the
    tests' planners) plans as it does."""
    steady = getattr(planner, "steady", None)
    return steady() if steady is not None else nullcontext()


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
    output: dict[str, Any] = {}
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
            output=output,
        )
        after = _check(rows, durations, name)
    except OpsError as err:
        return Outcome(error=str(err))
    return Outcome(
        after,
        diff(before, after),
        color=color or None,
        output=output or None,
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
    output: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    notes = [] if notes is None else notes
    output = {} if output is None else output
    outputs = 0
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
        held = _sticky_edges(rows)
        with _internal_errors(n, kind), _steady(planner):
            sid = op.get("id")
            where = f"op {n} ({kind} {name(sid)})" if isinstance(sid, str) else f"op {n} ({kind})"
            if kind == "color":
                if color:
                    raise OpsError(f"{where}: only one color op in a proposal")
                color.update(_color_op(op, where))
            elif kind == "set_output":
                outputs += 1
                if outputs > 1:
                    raise OpsError(f"{where}: only one set_output op in a proposal")
                output.update(_output_op(op, where))
            elif kind == "add":
                if not isinstance(sid, str) or (cand := cands.get(sid)) is None:
                    raise OpsError(f"{where}: not a moment of this project")
                if any(row["id"] == sid for row in rows):
                    raise OpsError(f"{where}: already in the sequence; use move or trim")
                at = _whole(op.get("at"))
                if at is not None and (isinstance(at, bool) or not isinstance(at, int) or at < 0):
                    raise OpsError(f"{where}: {_at_error(len(rows))}")
                at = _first_or_last(at, len(rows))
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
                moves: list[str] = []
                if planner is not None and not exact and (start, end) != (None, None):
                    # a plain edge leaves a dialogue stretch or an event for its nearer side,
                    # however far: the export's speech pass moves it out of an utterance only
                    places, src = _Places(planner, (), exact=False), cand["source"]
                    out = {
                        e: c
                        for e, v in (("start", start), ("end", end))
                        if v is not None
                        and (c := amounts.leave(v, places.held(src), places.talk(src)))
                    }
                    if out:
                        shifted, told, said_notes = _add_out_of_spans(
                            out, rows, src, (first, last), durations.get(src), said
                        )
                        start, end = shifted.get("start", start), shifted.get("end", end)
                        moves += told
                        notes += said_notes
                label = lb if isinstance(lb := cand.get("label"), str) else ""
                given = list(rows)
                if sid in origin:  # removed earlier in the proposal: its overlap is not the add's
                    given.insert(min(at - 1, len(given)), dict(origin[sid]))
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
                if not rows[at - 1].get("exact"):  # a plain row next to an exact one (#1425)
                    if at - 1 in inside_exact(rows):  # the export leaves it out (#1427)
                        raise OpsError(f"{where}: {REPLAYS_PLAIN}")
                    rows, pins = _guard_walls(given, rows, planner, edited=frozenset((sid,)))
                    if pins.refused:
                        raise OpsError(f"{where}: {REPLAYS_PLAIN}")
                    range_removed += pins.dropped
                    moves += pins.said()
                if moves:
                    adjustments.append(f"Added: {'; '.join(moves)}.")
            elif kind == "add_range":
                rows.insert(*_range_row(op, rows, durations, where))
            elif kind == "remove":
                given = list(rows)
                rows.pop(index(sid, where, kind))
                # the clip it hid, or one cut at it, may play into an exact clip now (#1421)
                rows, pins = _guard_walls(given, rows, planner)
                range_removed += pins.dropped
                adjustments += _removed_line(pins)
            elif kind == "move":
                i = index(sid, where, kind)
                # 0: the first, as a model counting from 0 means it; one past the end: last
                zero = _whole(op.get("to")) == 0 and not isinstance(op.get("to"), bool)
                to = 1 if zero else _position(op, "to", len(rows) + 1, where)
                to = None if to is None else min(to, len(rows))
                if to is None:
                    raise OpsError(f"{where}: needs to, a position from 1 to {len(rows)}")
                rows.insert(to - 1, rows.pop(i))
            elif kind == "rename":
                i = index(sid, where, kind)
                rows[i] = {**rows[i], "label": _new_label(op.get("label"), where)}
            elif kind == "trim":
                row = rows[index(sid, where, kind)]
                exact = op.get("exact")
                if exact is not None and not isinstance(exact, bool):
                    raise OpsError(f"{where}: exact must be true or false")
                # an exact row is not separated from its neighbours: they are pinned (#1409)
                given = [dict(r) for r in rows]
                prior = given if exact or row.get("exact") else None
                replays = REPLAYS_EXACT if row.get("exact") else REPLAYS
                if exact:
                    row["exact"] = True  # cut where asked, as an add_range row
                edges = 0
                moved: set[StickyEdge] = set()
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
                            # an inward move never grows it: an earlier op of the proposal may
                            # have put the edge past its own, as a shorten's planned edge
                            if edge == "end":
                                grew = row[edge] - float(first[edge]) if row[edge] > was else 0.0
                            else:
                                grew = float(first[edge]) - row[edge] if row[edge] < was else 0.0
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
                                row[edge] = max(
                                    asked, min(row[edge], float(first["end"]) + MAX_GROW_S)
                                )
                        # a plain row's moved edge stays where it is asked, as a drag (#1691);
                        # not Auto-fill's lengthening (topup, marked auto: never the model's
                        # or a sequence apply's, proposing._real_ops), whose end keeps its tail
                        if (
                            not row.get("exact")
                            and op.get("auto") is not True
                            and round(row[edge], 6) != round(was, 6)
                        ):
                            row[f"sticky_{edge}"] = True
                            moved.add((row["source"], edge, round(float(row[edge]), 6)))
                if not edges:
                    raise OpsError(f"{where}: needs start, end, start_delta or end_delta")
                pins = _Pins()
                if prior is not None:
                    rows, pins = _pin_neighbours(prior, rows, planner)
                    if pins.refused:
                        raise OpsError(f"{where}: {replays}")
                # a plain row next to an exact one the op left as it is (#1421)
                plain = frozenset(() if row.get("exact") else (row["id"],))
                rows, more = _guard_walls(given, rows, planner, edited=plain)
                if more.refused:
                    raise OpsError(f"{where}: {REPLAYS_PLAIN}")
                pins = _merge(pins, more)
                range_removed += pins.dropped
                if pins.said():
                    adjustments.append(f"Trimmed: {'; '.join(pins.said())}.")
                held = held | moved
            elif kind in ("cut_range", "keep_range"):
                rows, line = _range(rows, op, where, durations, planner, words, range_removed)
                adjustments.append(line)
            elif kind == "shorten":
                rows, line, moved = _shorten(rows, op, where, planner, words, range_removed, name)
                held = held | moved  # the edges it moved stay sticky (#1488)
                adjustments.append(line)
            elif kind == "fit_to":
                rows, line, moved = _fit_to(
                    rows, op, where, planner, words, range_removed,
                    _Given(cands, origin, durations, snap),
                )  # fmt: skip
                held = held | moved  # the edges its shorten moved stay sticky, as shorten's
                adjustments.append(line)
            elif kind == "tighten":
                rows, line = _tighten(rows, op, where, durations, planner, name, range_removed)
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
                    parts += [
                        f"not in the sequence {', '.join(map(name, unknown))}" if unknown else ""
                    ]
                    said = "; ".join(p for p in parts if p) or "an id is listed twice"
                    raise OpsError(
                        f"{where}: ids must list every moment in the sequence once ({said})"
                    )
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
        rows = _unstick(rows, held)
    return rows


StickyEdge = tuple[str, str, float]  # (source, "start" | "end", source seconds)


def _add_out_of_spans(
    out: Mapping[str, amounts.Cut],
    rows: Sequence[dict[str, Any]],
    source: str,
    asked: tuple[float, float],
    duration: float | None,
    said: str,
) -> tuple[dict[str, float], list[str], list[str]]:
    """``(edges, lines, notes)`` of an ``add``'s edges ``out`` of the dialogue stretches and
    events they fell in (:func:`amounts.leave`; the clip ``asked`` from-to): the edges that move,
    kept within the source, and the user's line and the model's note on each. An edge whose move
    would run into an exact clip of ``source`` in ``rows`` the asked clip did not overlap stays as
    asked, and so do the edges that would leave the clip under :data:`MIN_EXPORT_S` or flip it
    (#1375)."""
    limit = math.inf if duration is None else duration
    out = {e: replace(c, t=min(max(c.t, 0.0), limit)) for e, c in out.items()}
    first, last = asked
    lines: list[str] = []
    notes: list[str] = []

    def walls(a: float, b: float) -> bool:
        return any(
            r.get("exact") and r["source"] == source and r["start"] < b and a < r["end"]
            for r in rows
        )

    def kept(edges: Sequence[str], why: str) -> None:
        kinds = dict.fromkeys(KEPT_WHOLE[k] for e in edges for k in out[e].kinds)
        given = " and ".join(f"{e} {out[e].asked:g}" for e in edges)
        notes.append(
            f"{said}: {given} kept as asked inside {' and '.join(kinds)} "
            f"(moving out of it would {why})"
        )
        lines.append(
            f"{' and '.join(edges)} kept as asked inside {' and '.join(kinds)}; "
            f"moving out would {why}"
        )

    walled = [
        e
        for e in out
        if not walls(first, last)
        and walls(*((out[e].t, last) if e == "start" else (first, out[e].t)))
    ]
    if walled:
        kept(walled, "run into an exact clip next to it")
    go = {e: c for e, c in out.items() if e not in walled}
    new = (go["start"].t if "start" in go else first, go["end"].t if "end" in go else last)
    if go and too_short(*new):  # under the shortest clip, or flipped
        kept(list(go), f"leave the clip under {MIN_EXPORT_S:g} s")
        go = {}
    lines += [
        f"{e} moved {c.t - c.asked:+.1f} s {_snap_why(c)}"
        for e, c in go.items()
        if abs(c.t - c.asked) >= 0.05
    ]
    return {e: c.t for e, c in go.items()}, lines, notes


def _sticky_edges(rows: list[dict[str, Any]]) -> set[StickyEdge]:
    """The sticky edges of ``rows`` (``"sticky_start"`` / ``"sticky_end"`` true, #1467)."""
    return {
        (r["source"], edge, round(float(r[edge]), 6))
        for r in rows
        for edge in ("start", "end")
        if r.get(f"sticky_{edge}") is True
    }


def _unstick(rows: list[dict[str, Any]], held: set[StickyEdge]) -> list[dict[str, Any]]:
    """``rows`` after an op, with each sticky flag kept only on an edge that is where a sticky
    edge of its source was before the op (``held``, :func:`_sticky_edges`): an edge the op
    moved, and a piece's new inner edge that took the flag with ``{**row}``, are the export's
    to plan again. Changed rows are copies."""
    out = []
    for r in rows:
        drop = [
            f"sticky_{edge}"
            for edge in ("start", "end")
            if r.get(f"sticky_{edge}") is True
            and (r["source"], edge, round(float(r[edge]), 6)) not in held
        ]
        out.append({k: v for k, v in r.items() if k not in drop} if drop else r)
    return out


# What an op on a row that is not in the sequence should have been
_ABSENT = {
    "trim": "add it first (add, then trim, in one proposal), or add_range a find_words hit",
    "move": "add it with add (at puts it in place)",
    "remove": "there is nothing to remove",
    "rename": "only a clip in the sequence can be renamed",
}


def _new_label(label: Any, where: str) -> str:
    """A rename op's ``label``, trimmed, with the rules of the editor's rename (app.js
    labelError): not empty, at most :data:`LABEL_MAX` characters, printable text and plain
    spaces only."""
    text = label.strip() if isinstance(label, str) else ""
    if not text:
        raise OpsError(f"{where}: label must be the clip's new name, not empty")
    if len(text) > LABEL_MAX:
        raise OpsError(f"{where}: label must be at most {LABEL_MAX} characters")
    if not text.isprintable():
        raise OpsError(f"{where}: label must be one line of text (no tabs or control characters)")
    return text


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
        said = (
            f"{where}: edit_from must be 0 or more and before edit_to, both seconds of the edited video "
            f"(0-{total:.1f}); got {first:g}-{last:g}."
        )
        if total > 0:
            n = 60 if total >= 120 else max(1, int(total // 2))
            said += (
                f" The first {n:g} s is edit_from 0, edit_to {n:g}; the last {n:g} s is "
                f"edit_from {total - n:.1f}, edit_to {total:.1f}"
            )
        raise OpsError(said)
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
    place = _Places(planner, words, bool(exact)).place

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
        if exact:  # rows made exact leave the export's separation: their neighbours are pinned
            gone = _removed_spans(rows, out, edges, info.pieces, spans, parts)
            out, info.pins = _pin_neighbours(rows, out, planner, edges, info.pieces, gone)
            if info.pins.refused:
                raise OpsError(f"{where}: {REPLAYS}")
            # a clip that runs on over new footage keeps its planned edges (#1705)
            settled = _settle_pins(rows, out, planner, edges, info.pieces, gone)
            if settled is not None:
                out, info.pins = settled[0], _merge(info.pins, settled[1])
        # the rows it cut or removed next to an exact row it left whole (#1421)
        out, more = _guard_walls(rows, out, planner, edges, info.pieces)
        info.pins = _merge(info.pins, more)
        plan = planner.plan(out) if planner is not None else None
        # a plain clip ran on that could not be pinned (#1464)
        if exact and _plays_new(rows, edges, out, plan):
            raise OpsError(
                f"{where}: {'cutting' if cut else 'keeping'} {last - first:.1f} s {NEW_FOOTAGE}"
                + (
                    _cut_fix(rows, op, spans, first, where, durations, planner, words)
                    if cut
                    else KEEP_FIX
                )
            )
        after = amounts.edit_map(out, plan)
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
        raise _longer(where, asked, bool(exact))
    (out, info, a, b, got), *_ = settled
    kept_ids = {r["id"] for r in out}
    removed += [r["id"] for r in rows if r["id"] not in kept_ids]
    parts_said = info.pins.said()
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
    amount = f"{_amount(done)} s {'cut' if cut else 'kept'}"
    if abs(done - (last - first)) > tol:
        amount += f" of the {_amount(last - first)} s asked"
    fine = shown[1] - shown[0] < 10
    # the amount against the range stated, as the line shows both (so the range and the clause
    # add up to the amount shown): what the settling edge and the export's own tails and clip
    # ends added (positive: more cut, or more kept)
    gap = float(_amount(done)) - (_shown(shown[1], fine) - _shown(shown[0], fine))
    if abs(gap) >= GAP_SHOWN_S:
        settled = (b - last if movable == 1 else first - a) * (1.0 if cut else -1.0)
        settled = settled if cut else -settled
        export = done - (shown[1] - shown[0]) - settled
        why = (
            "as the settling edge moved"
            if abs(settled) >= abs(export)
            else "as the export keeps tails"
            if (export > 0) != cut
            else "as the export moves clip ends"
        )
        amount += f" ({_amount(abs(gap))} s {'more' if gap > 0 else 'less'}, {why})"
    line = (
        f"{'Cut' if cut else 'Kept'} {_clock(shown[0], fine)}\u2013{_clock(shown[1], fine)} "
        "of the edit"
        + (f" ({'; '.join(said)})" if said else "")
        + f": {', '.join(parts) or 'no clip changed'}; {amount}"
        + "".join(f"; {x}" for x in parts_said)
        + "."
    )
    return out, line


GAP_SHOWN_S = 0.5  # an amount this far from the range stated says why
# an exact range op after which a plain clip's tail or lead, no longer held back by the clip
# the op made exact, runs on over footage the edit did not play (#1464)
NEW_FOOTAGE = (
    "there makes a clip next to it play footage the edit did not have (its tail or lead runs "
    "on to a clip the op left exact)"
)
# what to do instead. The clip left exact is a piece of the clip the op cuts that keeps a planned
# edge the op did not set (a padded lead, or a start moved for speech), or a clip next to the
# cut that the op pinned. A remove op always goes through; a cut that starts where the clip it
# starts in begins only when that piece freed the neighbour, so it is named only when it was
# tried. Leaving exact out is not offered: a plain cut of a planned lead is refused, advising
# exact (#1469 F3)
CUT_FIX = "; remove the clip it cuts with a remove op"
CUT_FIX_START = (
    "; start the cut at edit_from {at:g}, where the clip it cuts begins, or remove that clip "
    "with a remove op"
)
KEEP_FIX = "; keep none of the clip it cuts (end or start the keep where that clip begins or ends)"


def _cut_fix(
    rows: list[dict[str, Any]],
    op: dict[str, Any],
    spans: list[tuple[float, float]],
    first: float,
    where: str,
    durations: Mapping[str, float | None],
    planner: Planner | None,
    words: Sequence[tuple[str, float]],
) -> str:
    """The advice of an exact cut refused as :data:`NEW_FOOTAGE`: the cut started where the clip
    it starts in begins when that goes through, else a remove op."""
    e0 = next((a for a, b in spans if a + EDGE_S < first < b), None)
    if e0 is None:
        return CUT_FIX
    at = round(e0, 2)
    try:
        _range(rows, {**op, "edit_from": at}, where, durations, planner, words, [])
    except OpsError:
        return CUT_FIX
    return CUT_FIX_START.format(at=at)


# a plain row's edge an op set that runs further into an exact clip next to it (#1421)
REPLAYS_PLAIN = (
    "the clip would play footage an exact clip next to it already plays; move its edge out of "
    "that clip"
)


def _removed_line(pins: _Pins) -> list[str]:
    """The user's lines on a ``remove`` op that pinned clips or removed hidden ones (#1421)."""
    n, h = len(pins.pinned), len(pins.dropped)
    line = pins.said()[0].replace(" next to them keep", " next to it keep") if n else ""
    out = [f"{line[0].upper()}{line[1:]}."] if n else []
    return out + ([f"Also removed {h} hidden clip{'s' * (h != 1)}."] if h else [])


def _longer(where: str, asked: float, exact: bool = False) -> OpsError:
    """The error of a cut of ``asked`` seconds that would make the exported video longer; it
    suggests ``"exact": true`` only to an op whose cuts are not exact (a tighten's always
    are: #1430)."""
    return OpsError(
        f"{where}: cutting {asked:.1f} s there makes the exported video longer (the export "
        "keeps a tail on each piece); "
        + (
            "cut a longer stretch or remove the clip"
            if exact
            else 'cut a longer stretch, remove the clip, or give "exact": true to cut at '
            "exactly these times"
        )
    )


TIGHTEN_MODES = ("dead_air", "every_pause")  # a tighten op's mode, the default first
DEAD_AIR_S = 2.0  # a dead_air tighten cuts each pause inside a clip longer than this ...
DEAD_AIR_BOUNDS = (2.0, 10.0)  # ... which it takes as max_pause within these bounds ...
DEAD_AIR_BEAT_S = 1.0  # ... down to this beat ...
DEAD_AIR_PIECE_S = 4.0  # ... and leaves no piece shorter than this (#1711)
MAX_PAUSE_S = 1.0  # an every_pause tighten shrinks a pause longer than this to this ...
MAX_PAUSE_BOUNDS = (0.6, 10.0)  # ... which it takes within these bounds ...
MIN_PIECE_S = 1.5  # ... and leaves no piece shorter than this


def _tighten(
    rows: list[dict[str, Any]],
    op: dict[str, Any],
    where: str,
    durations: Mapping[str, float | None],
    planner: Planner | None,
    name: Callable[[str], str],
    removed: list[str],
) -> tuple[list[dict[str, Any]], str]:
    """``(rows, line)`` after a ``tighten`` op (see the module's docstring; the ids it removes
    join ``removed``) and the user's line on it (counts and seconds, no ids or names, and how many longer pauses were
    kept for the piece size)."""
    mode = op.get("mode") if op.get("mode") is not None else TIGHTEN_MODES[0]
    if mode not in TIGHTEN_MODES:
        raise OpsError(f"{where}: mode must be one of {', '.join(TIGHTEN_MODES)}")
    dead = mode == "dead_air"
    most = _number(op, "max_pause", where)
    most = (DEAD_AIR_S if dead else MAX_PAUSE_S) if most is None else most
    lo, hi = DEAD_AIR_BOUNDS if dead else MAX_PAUSE_BOUNDS
    if not lo <= most <= hi:
        raise OpsError(
            f"{where}: max_pause must be {lo:g} to {hi:g} seconds in {mode} mode (got {most:g})"
            + (
                f'; for pauses under {lo:g} s use "mode": "every_pause"'
                if dead and most < lo
                else ""
            )
        )
    keep, piece = (DEAD_AIR_BEAT_S, DEAD_AIR_PIECE_S) if dead else (most, MIN_PIECE_S)
    ids = op.get("ids")
    if ids is not None:
        if not isinstance(ids, list) or not ids or not all(isinstance(x, str) for x in ids):
            raise OpsError(f"{where}: ids must be a list of moment ids in the sequence")
        unknown = [x for x in ids if all(r["id"] != x for r in rows)]
        if unknown:
            raise OpsError(f"{where}: not in the sequence: {', '.join(map(name, unknown))}")
    chosen = set(ids) if ids is not None else None
    edges = planner.plan(rows) if planner is not None else None
    sizes = [e - s for s, e in amounts.edit_map(rows, edges)]
    places = _Places(planner, (), False)
    lead = SpeechSettings().lead_breath  # kept before the word after a pause
    events: dict[str, list[amounts.Guard]] = {}  # per source
    hidden: set[str] = set()  # ids of the rows the export drops
    found: dict[str, tuple[float, float, list[tuple[float, float]], int]] = {}  # ps, pe, cuts, n
    bare = whole = looked = short = 0
    spared: dict[str, int] = {}  # id: pauses over max_pause kept so no piece is under piece
    for row, size in zip(rows, sizes, strict=True):
        if size <= 0:  # inside another clip: the export drops it (named or not)
            hidden.add(row["id"])
            continue
        if chosen is not None and row["id"] not in chosen:
            continue
        if row.get("exact"):
            whole += 1
            continue
        src = row["source"]
        talk = places.talk(src)
        if not talk.words:
            bare += 1
            continue
        looked += 1
        ps, pe = (edges or {}).get(row["id"], (row["start"], row["end"]))
        ps, pe = max(0.0, ps), min(pe, durations.get(src) or math.inf)
        # only an event and its reaction keep their pauses: in a dialogue stretch the words
        # and breaths stay, its silences shrink as any other
        if src not in events:  # guards of the events alone: a dialogue guard merges them in
            kept = planner.protected(src) if planner is not None else []
            sounds = planner.sounds(src) if planner is not None else []  # not silence (#1721)
            events[src] = amounts.guards([*(x for x in kept if x[2] == "event"), *sounds])
        cuts, left, n = _pause_cuts(talk, events[src], ps, pe, (most, keep, piece), lead)
        spared[row["id"]] = left
        if cuts:
            found[row["id"]] = (ps, pe, cuts, n)
        elif _pause_cuts(talk, events[src], ps, pe, (most, keep, 0.0), lead)[0]:
            short += 1  # its pauses over most would leave a piece under piece

    parents: dict[str, str] = {}  # a piece's id -> its clip's id

    def split(active: set[str]) -> tuple[list[dict[str, Any]], Any, list[str]]:
        """The rows with those of ``active`` split into exact pieces, their plan, and the ids
        of the hidden rows that go with them."""
        out: list[dict[str, Any]] = []
        spans: list[tuple[str, float, float]] = []  # (source, start, end) planned, tightened
        for row in rows:
            if row["id"] not in active:
                out.append(row)
                continue
            ps, pe, cuts, _n = found[row["id"]]
            spans.append((row["source"], ps, pe))
            label = row.get("label") if isinstance(row.get("label"), str) else ""
            bounds = [ps, *(x for c in cuts for x in c), pe]
            pieces = list(zip(bounds[::2], bounds[1::2], strict=True))
            # every piece names the clip it was cut from: fit_to removes them as one (#1780)
            parent = row.get("piece_of")  # a piece tightened again stays one of its clip's
            whole = {"piece_of": parent if isinstance(parent, str) else row["id"]}
            out.append({**row, "start": pieces[0][0], "end": pieces[0][1], "exact": True, **whole})
            for start, end in pieces[1:]:
                new = {"source": row["source"], "start": start, "end": end}
                taken = [*rows, *out]
                out.append({**_range_row(new, taken, durations, where)[1], "label": label, **whole})
                parents[out[-1]["id"]] = row["id"]
        plan = planner.plan(out) if planner is not None else None
        # The export hides a row by planned edges (tails and speech included); a hidden row
        # that plays now and lies in the planned footage of a tightened row would play it
        # again (in a kept piece) or play a cut pause: it goes, and so does one only it hid
        # (until none moves)
        waiting, went = set(hidden), []
        while waiting and planner is not None and plan is not None:
            at = {r["id"]: plan.get(r["id"], (r["start"], r["end"])) for r in out}
            gone = [
                r
                for r in out
                if r["id"] in waiting
                and at[r["id"]][1] > at[r["id"]][0]
                and any(
                    s == r["source"] and a - EPS <= r["start"] and r["end"] <= b + EPS
                    for s, a, b in spans
                )
            ]
            if not gone:
                break
            for r in gone:
                went.append(r["id"])
                waiting.discard(r["id"])
                spans.append((r["source"], *at[r["id"]]))
            out = [r for r in out if all(r is not g for g in gone)]
            plan = planner.plan(out)
        return out, plan, went

    # An exact piece is not separated from a clip that overlaps it: such a clip gets its raw
    # range back and plays the footage again. A tightened clip that another clip grows into
    # is left as it was (until none grows); then a clip next to one whose edges move is
    # pinned at them, and a tightened clip that would still play another's footage is left
    # as it was too (_pin_neighbours, #1409)
    active = set(found)
    pins = _Pins()
    while True:
        final, plan, went = split(active)
        if plan is None or edges is None or planner is None:
            break
        grown = set()
        for r in final:
            if r["id"] not in edges or r["id"] in active:
                continue
            s0, e0 = edges[r["id"]]
            s1, e1 = plan.get(r["id"], (r["start"], r["end"]))
            if e1 - s1 <= max(0.0, e0 - s0) + EPS:
                continue
            grown |= {
                x
                for x in active
                if next(k for k in rows if k["id"] == x)["source"] == r["source"]
                and s1 < found[x][1]
                and found[x][0] < e1
            }
        if not grown:
            pinned, pins = _pin_neighbours(rows, final, planner, edges, parents)
            grown = {parents.get(x, x) for x in pins.clash} & active
            if not grown:
                if pinned is not final:
                    final, plan = pinned, planner.plan(pinned)
                break
            pins = _Pins()
        active -= grown
    overlap = len(found) - len(active)
    if not active:
        scope = "the clips" if chosen is None else "the clips named"
        if whole and not bare and not looked:  # tightened before: a smaller max_pause cuts none
            raise OpsError(
                f"{where}: {scope} are exact pieces already (tightened or cut exactly); "
                "tell the user"
            )
        if short and not found:
            raise OpsError(
                f"{where}: the pauses over {most:g} s inside {scope} would leave a piece under "
                f"{piece:g} s" + _tighten_notes(bare, whole) + "; tell the user"
            )
        smaller = ", or give a smaller max_pause" if looked > overlap and most > lo else ""
        raise OpsError(
            f"{where}: no pause over {most:g} s inside {scope} to cut"
            + _tighten_notes(bare, whole, overlap)
            + f"; tell the user{smaller}"
        )
    tightened = len(active)
    # one pause per silence, however many cuts an event or reaction span made of it (#1716)
    pauses = sum(found[x][3] for x in active)
    lengths: list[float] = []  # of the pieces of the tightened clips
    for x in active:
        ps, pe, cuts, _n = found[x]
        bounds = [ps, *(t for c in cuts for t in c), pe]
        lengths += [b - a for a, b in zip(bounds[::2], bounds[1::2], strict=True)]
    after = amounts.edit_map(final, plan)
    before = sum(sizes)
    cut = before - (after[-1][1] if after else 0.0)
    if cut <= 0:  # a cut never makes the edit longer
        asked = sum(b - a for x in active for a, b in found[x][2])
        raise _longer(where, asked, exact=True)  # every tightened piece is exact
    removed += went + pins.dropped
    what = (
        f"{pauses} dead-air pause{'s' * (pauses != 1)} over {most:g} s"
        if dead
        else f"{'all ' * (pauses != 1)}{pauses} pause{'s' * (pauses != 1)} over {most:g} s"
    )
    left = sum(n for x, n in spared.items() if x in active or x not in found)
    spare = (
        f"; {left} longer pause{'s' * (left != 1)} kept to avoid pieces under {piece:g} s"
        if left
        else ""
    )
    line = (
        f"Tightened {tightened} clip{'s' * (tightened != 1)}: cut {what}, {_amount(cut)} s in "
        f"all, leaving {len(lengths)} pieces (shortest {_amount(min(lengths))} s), each joined "
        f"by a hard cut{spare}{_tighten_notes(bare, whole, overlap)}"
        + "".join(f"; {x}" for x in pins.said())
        + "."
    )
    return final, line


def _shown(t: float, fine: bool = False) -> float:
    """``t`` edit seconds as :func:`_clock` shows them."""
    return round(t * 10) / 10 if fine else float(round(t))


def _clock(t: float, fine: bool = False) -> str:
    """``m:ss`` of ``t`` seconds of the edited video, ``m:ss.s`` when ``fine``."""
    if fine:
        tenths = round(t * 10)
        return f"{tenths // 600}:{tenths % 600 // 10:02d}.{tenths % 10}"
    s = round(t)
    return f"{s // 60}:{s % 60:02d}"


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


def _output_op(op: dict[str, Any], where: str) -> dict[str, Any]:
    """The fields a set_output op gives (:data:`OUTPUT_FIELDS`), checked."""
    allowed = ", ".join(OUTPUT_FIELDS)
    for k in op:
        if k != "op" and k not in OUTPUT_FIELDS:
            raise OpsError(f"{where}: {k} is not an output setting; one of {allowed}")
    given = {k: op[k] for k in OUTPUT_FIELDS if k in op}
    if not given:
        raise OpsError(f"{where}: give at least one of {allowed}")
    for k, v in given.items():
        if k == "transition":
            if v not in OUTPUT_FIELDS[k]:
                raise OpsError(f"{where}: transition must be cut or fade")
        elif not isinstance(v, bool):
            raise OpsError(f"{where}: {k} must be true or false")
    return given


def output_flags(output: Mapping[str, Any]) -> list[str]:
    """The ``clips`` / ``assemble`` flags of a set_output op's fields (``output``): ``--vertical``,
    ``--captions`` and ``--loudnorm`` for true (false is their default: no flag),
    ``--transition cut|fade``, ``--smart-tail``/``--no-smart-tail`` and
    ``--speech-aware``/``--no-speech-aware``. The flags apply to ``assemble <project>``; all but
    ``--captions``, ``--loudnorm`` and ``--transition`` to ``clips`` too."""
    flags: list[str] = []
    for k in ("vertical", "captions", "loudnorm"):
        if output.get(k) is True:
            flags.append(f"--{k}")
    if isinstance(output.get("transition"), str):
        flags += ["--transition", output["transition"]]
    for k in TIMING_FIELDS:
        if isinstance(output.get(k), bool):
            flags.append(f"--{'' if output[k] else 'no-'}{k.replace('_', '-')}")
    return flags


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
            case "flag":
                return OpsError(f"{who}: {info['key']} must be true or false")
        return OpsError(
            "the sequence must be a list of moments"
        )  # list, object: not from apply_ops

    return check_segments(
        rows, has_source=lambda s: s in durations, duration=durations.__getitem__, fail=fail
    )
