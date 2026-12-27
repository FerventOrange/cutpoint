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
  words out of the clips ``ids`` (default: every clip; an ``id`` is taken for ``ids`` of that
  one clip, #1462). ``mode`` (:data:`TIGHTEN_MODES`) is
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
* ``{"op": "snap", "to"?, "edges"?, "direction"?, "max_move"?, "ids"?}``: move the planned
  edges of the clips ``ids`` (default: every clip; an ``id`` as for tighten) to sentence ends
  (:mod:`cutpoint.assistant.ops.sentences`; ``to`` is ``"sentence_end"``, the only value):
  ``edges`` ``"both"`` (default; an end goes a breath after a sentence's last word, a start a
  lead breath before its first), ``"end"`` or ``"start"``; ``direction`` ``"nearest"``
  (default; a tie goes later), ``"later"`` or ``"earlier"``; at most ``max_move`` seconds
  (:data:`SNAP_MAX_MOVE_S`, within :data:`SNAP_MOVE_BOUNDS`). An edge never lands in a dialogue
  stretch or event, never drops part of one or a clip the export hides there, never reaches
  another clip of its source, an end moves later only within :func:`end_room` and a start
  earlier within :data:`MAX_GROW_S`, and the clip keeps :data:`MIN_EXPORT_S`. Each edge moved is
  sticky; one the export would still move once planned goes back. Exact clips (tightened pieces
  too), clips the export drops, clips without a transcript and sticky edges stay. Nothing to
  move is an error naming why (every cut already at a sentence end, none in reach, no
  transcript).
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
shorten, a trim or a snap moves on plain rows: they are sticky, and stay so unless a later op
other than these moves them.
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
    SHORTEN_FROM,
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
    CUT_FIX,
    CUT_FIX_START,
    EDGE_S,
    EXACT_WHOLE,
    GAP_SHOWN_S,
    KEEP_FIX,
    KEPT_WHOLE,
    NEW_FOOTAGE,
    REPLAYS,
    REPLAYS_EXACT,
    TAKE_REST,
    OpsError,
    _amount,
    _at_error,
    _clock,
    _cut_fix,
    _cut_rows,
    _Cuts,
    _first_or_last,
    _holds,
    _longer,
    _merge,
    _number,
    _Places,
    _range,
    _range_row,
    _shown,
    _snap_why,
    _whole,
    _widened,
)
from cutpoint.assistant.ops.sentences import (  # noqa: F401 - names callers import from here
    SENTENCE_PAUSE_S,
    SENTENCE_STOPS,
    SNAP_DIRECTIONS,
    SNAP_EDGES,
    SNAP_MAX_MOVE_S,
    SNAP_MOVE_BOUNDS,
    SNAP_TO,
    _snap,
    sentence_gaps,
)
from cutpoint.assistant.ops.tighten import (  # noqa: F401 - names callers import from here
    DEAD_AIR_BEAT_S,
    DEAD_AIR_BOUNDS,
    DEAD_AIR_PIECE_S,
    DEAD_AIR_S,
    MAX_PAUSE_BOUNDS,
    MAX_PAUSE_S,
    MIN_PIECE_S,
    MIN_TIGHTEN_CUT_S,
    TIGHTEN_MODES,
    _pause_cuts,
    _tighten,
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
from cutpoint.clips import MIN_EXPORT_S, inside_exact, too_short
from cutpoint.config import COLOR_MODES
from cutpoint.segments import LABEL_MAX, MAX_SEGMENTS, check_segments

logger = logging.getLogger(__name__)

MAX_OPS = 100  # ops in one proposal
# the ops the chat model is told of (its propose tool lists each, cutpoint.assistant.toolcalls)
OPS = (
    *("add", "add_range", "remove", "move", "trim", "rename", "cut_range", "keep_range"),
    *("shorten", "fit_to", "tighten", "snap", "order", "sort", "color", "set_output"),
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
    # after a snap op, longer or shorter as exported (a snapped end can shorten a clip whose raw
    # range grew: its tail is gone); the other ops plan only near exact rows, so keep raw ranges
    snapped = any(isinstance(op, dict) and op.get("op") == "snap" for op in ops)
    planned = (planner.plan(before), planner.plan(after)) if planner and snapped else None
    return Outcome(
        after,
        diff(before, after, planned),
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
                                way = (
                                    "earlier (a longer clip); to shorten from the start give a "
                                    "later start or a positive start_delta"
                                    if edge == "start"
                                    else "later (a longer clip); to shorten from the end give an "
                                    "earlier end or a negative end_delta"
                                )
                                raise OpsError(
                                    f"{where}: the {edge} would move {grew:g} s {way}, or use "
                                    f"shorten; outward is at most +{MAX_GROW_S:g} s per edge in a "
                                    f"proposal (asked {grew:+g} s)"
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
            elif kind == "snap":
                given = list(rows)
                rows, line, moved = _snap(rows, op, where, durations, planner, name, origin)
                edited = frozenset(
                    r["id"]
                    for r, g in zip(rows, given, strict=True)
                    if (r["start"], r["end"]) != (g["start"], g["end"])
                )
                # a snapped edge next to an exact clip it would play into (#1421)
                rows, pins = _guard_walls(given, rows, planner, edited=edited)
                if pins.refused:
                    raise OpsError(f"{where}: {REPLAYS_PLAIN}")
                range_removed += pins.dropped
                held = held | moved  # the edges it moved stay sticky, as trim's and shorten's
                adjustments.append(line[:-1] + "".join(f"; {x}" for x in pins.said()) + ".")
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
