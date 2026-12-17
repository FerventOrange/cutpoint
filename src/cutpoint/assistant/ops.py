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
  clip by clip (a clip that fits wholly in what is left goes; what a clip cannot give, the
  next one gives); ``"each"`` takes ``seconds`` off every clip, each settled on its own (a clip
  that cannot give them gives what it can, never another clip's share); ``"evenly"`` (the
  default) takes ``seconds`` in all, in proportion to each clip's free room
  (:func:`amounts.free_room`). Inside a clip the free tail goes first, then the free
  head, then speech at the end, cut at a pause as a range op's edge (:func:`amounts.snap`);
  on a plain row, a cut the snap leaves inside a dialogue stretch or event moves back to the
  span's edge, so the clip keeps it whole and gives less (#1692).
  The amount settles within :func:`amounts.tolerance`; exact rows are not touched, and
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
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from cutpoint.assistant import amounts, cutmenu
from cutpoint.assistant.intent import OUTPUT_TERMS, VERTICAL
from cutpoint.assistant.window import TOLERANCE as ABOUT_TOLERANCE
from cutpoint.boundaries import EPS, SpeechSettings
from cutpoint.clips import MIN_EXPORT_S, inside_exact, too_short
from cutpoint.config import COLOR_MODES, source_path
from cutpoint.segments import LABEL_MAX, MAX_SEGMENTS, ROW_FLAGS, check_segments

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
SHORTEN_FROM = ("start", "end", "each", "evenly")  # where a shorten op takes its seconds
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
        # "removed 7 long pauses" (tighten) removes no clip; "drop" is a noun ("the sick drop",
        # #1478): "drops" claims only after it, this, that or which, "dropped" and "dropping"
        # always
        r"(?:remov(?:e|es|ed|ing)|delet(?:e|es|ed|ing)|dropp(?:ed|ing)"
        r"|(?:(?<=\bit )|(?<=\bthis )|(?<=\bthat )|(?<=\bwhich ))drops"
        r"|cut(?:s|ting)? (?:out|down))(?!(?:\s+(?:the|all|any|some|long|longer|dead[- ]air|\d+))*"
        r"\s+(?:pauses?|silences?|dead[ -]air)\b"
        # ... unless the clause goes on to name a clip: "removed the pauses and clip 2", "and
        # the clip with the dog" ("the clips now run 12 s shorter", "the clip now runs
        # shorter", "moments of dead air" name none)
        r"(?![^.;!?\n]*?\band\s+(?:the\s+)?"
        r"(?:(?:clips?|moments?)\s+\d+|(?:clip|moment)\b(?!\s+now)|m\d+)\b))",
        ("removed",),
    ),
    (
        "moved",
        r"move|moved|moving|reorder(?:s|ed|ing)?|rearrang(?:e|es|ed|ing)|shuffl(?:e|es|ed|ing)",
        ("moved",),
    ),
    # "sorted by time" over clips just added is true: they are in that order
    ("sorted", r"sort(?:s|ed|ing)?|order(?:ed|ing)", ("moved", "added")),
    # "named" only before the clips it names and not after a noun: "the clip named arrival" and
    # "the clip named m2" claim nothing (#1712)
    (
        "renamed",
        r"re-?nam(?:e|es|ed|ing)|relabel(?:s|led|ed|ling|ing)?"
        r"|(?<!\bclip\s)(?<!\bclips\s)(?<!\bmoment\s)(?<!\bmoments\s)(?<!\bone\s)"
        r"nam(?:e|ed|ing)(?=\s+(?:it|them|each|every|all|the\s+(?:clips?|moments?)|clips?|m\d+)\b)",
        ("relabelled",),
    ),
)
_CLAIM_WORDS = [(n, re.compile(rf"(?<![\w-])(?:{w})(?![\w-])", re.I), c) for n, w, c in CLAIMS]
_COLOR_WORDS = re.compile(
    r"(?<![\w-])(?:colou?r(?:s|ed|ing)?|regrad(?:e|es|ed|ing)|colou?r[ -]grad\w+)(?![\w-])", re.I
)
# Words of a summary that claim an export setting changed (a set_output op): narrow, so "a
# smoother transition", "the vertical drop" or "the steep vertical section" claim none
# (vertical only as the format: "made it vertical", "vertical 9:16"), nor does a setting kept
# ("captions stay off")
_VERTICAL_SAID = (
    rf"(?:made (?:it )?|to |in |as ){VERTICAL}|vertical(?:[ -]9:16| format| video| version)"
)
_OUTPUT_TERMS = (
    rf"{_VERTICAL_SAID}|{OUTPUT_TERMS}|normali[sz]\w*|(?:fade|cut|crossfade)[ -]transitions?"
)
_OUTPUT_WORDS = re.compile(
    rf"(?<![\w-])(?:{_OUTPUT_TERMS})(?![\w-])"
    r"(?![^\S\n]+(?:stays?|remains?|unchanged|(?:is|are)[^\S\n]+(?:still|unchanged))\b)",
    re.I,
)
# ... and, with a set_output op, a claim verb up to three words before such a setting ("Added
# burned-in captions", "removed the loudness normalization", "added fade transitions"): no
# claim of a clip change. The words between stop at "and", "with", "for" and "from" ("Removed 2
# clips with captions"), and a clause going on to a clip within two words ("Added a fade
# transition and the dog clip", "... with m3") keeps its claim; one going on to another setting
# ("and a fade between the clips", "with the 9:16 crop") does not
_OUTPUT_CLAIM = re.compile(
    r"(?<![\w-])(?:" + "|".join(w for _, w, _ in CLAIMS) + r")(?![\w-])"
    r"(?:[^\S\n]+(?!(?:and|with|for|from)\b)[\w:'-]+){0,3}?[^\S\n]+"
    rf"(?:{_OUTPUT_TERMS}|transitions?|fades?)(?![\w-])"
    r"(?![^.;!?\n]*?\b(?:and|plus|with)(?:[^\S\n]+(?!(?:between|to|into|on|in|for)\b)[\w'-]+){0,2}?"
    r"[^\S\n]+(?:clips?|moments?|m\d+)\b)",
    re.I,
)
MAX_GROW_S = 10.0  # a trim moves an edge outward by at most this much per proposal
FIT_REMOVE_SHARE = 0.25  # fit_to removes clips first when it cuts more than this share of the edit
FIT_UNDER_SHARE = 0.9  # a fit outside the window ends under the length if this much of it is left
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


def _first_or_last(at: int | None, count: int) -> int:
    """An add's checked ``at`` (None or a whole number from 0) in a sequence of ``count`` rows,
    as a position from 1: 0 is the first, as a model counting from 0 means it; none, or past
    the end, is the last."""
    if at == 0:
        return 1
    return at if at is not None and at <= count + 1 else count + 1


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
    at = _first_or_last(at, len(rows))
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


class _Places:
    """Where a range or shorten op's cut in a source goes (:meth:`place`): onto a found word,
    out of a dialogue stretch or an event, else to a pause (:func:`amounts.snap`); exactly where
    asked with ``exact``. The words and spans of each source are read once."""

    def __init__(
        self, planner: Planner | None, words: Sequence[tuple[str, float]], exact: bool
    ) -> None:
        self.planner, self.words, self.exact = planner, words, exact
        self._seen: dict[str, tuple[list[amounts.Guard], amounts.Talk]] = {}

    def _read(self, source: str) -> tuple[list[amounts.Guard], amounts.Talk]:
        if source not in self._seen:
            kept = self.planner.protected(source) if self.planner is not None else []
            said = self.planner.words(source) if self.planner is not None else []
            # speech that runs on is cut at its pauses: only dialogue and events are kept whole
            spans = amounts.guards(s for s in kept if s[2] != "utterance")
            self._seen[source] = (spans, amounts.Talk.of(said))
        return self._seen[source]

    def talk(self, source: str) -> amounts.Talk:
        """The words of ``source``."""
        return self._read(source)[1]

    def held(self, source: str) -> list[amounts.Guard]:
        """The dialogue stretches and events of ``source`` a cut keeps whole, with breaths."""
        return self._read(source)[0]

    def place(self, source: str, t: float) -> amounts.Cut:
        """The cut asked at ``t`` (source seconds) of ``source``."""
        if self.exact:
            return amounts.Cut(t, t, exact=True)
        spans, talk = self._read(source)
        return amounts.snap(t, spans, (w for s, w in self.words if s == source), talk)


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
NEW_FOOTAGE_S = 0.01  # footage a plain clip may newly play: the planner's rounding
EDGE_S = 0.01  # a range edge this close to a clip's edge is at it: the planner's rounding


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


def _plays_new(
    before: list[dict[str, Any]],
    planned: Mapping[str, tuple[float, float]] | None,
    after: list[dict[str, Any]],
    plan: Mapping[str, tuple[float, float]] | None,
) -> bool:
    """Whether a plain row of ``after`` (planned at ``plan``) plays footage no row of
    ``before`` (planned at ``planned``) played."""
    if planned is None or plan is None:
        return False
    for r in after:
        if r.get("exact") or r["id"] not in plan:
            continue
        s, e = plan[r["id"]]
        if e - s <= EPS:  # hidden: plays nothing
            continue
        was = sorted(
            planned[x["id"]]
            for x in before
            if x["source"] == r["source"]
            and x["id"] in planned
            and planned[x["id"]][1] - planned[x["id"]][0] > EPS
        )
        new, at = 0.0, s
        for a, b in was:
            if a > at:
                new += max(0.0, min(a, e) - at)
            at = max(at, b)
            if at >= e:
                break
        new += max(0.0, e - at)
        if new > NEW_FOOTAGE_S:
            return True
    return False


def _pin_new(
    before: list[dict[str, Any]],
    planned: Mapping[str, tuple[float, float]] | None,
    after: list[dict[str, Any]],
    planner: Planner | None,
    pins: _Pins,
) -> tuple[list[dict[str, Any]], _Pins]:
    """``after`` with each plain row that plays footage no row of ``before`` played (at
    ``planned``; :func:`_plays_new`: its tail or lead runs on to a row an exact op made
    exact) pinned at its planned edges before the op, until none is left (#1702). ``pins``
    gets the rows pinned, or ``refused`` when such a row played nothing before."""
    if planner is None or planned is None:
        return after, pins
    rows = list(after)
    for _ in range(len(rows) + 1):  # each round pins a row, or stops
        plan = planner.plan(rows)
        new = [k for k, r in enumerate(rows) if _plays_new(before, planned, [r], plan)]
        if not new:
            return rows, pins
        for k in new:
            r = rows[k]
            s, e = planned.get(r["id"], (0.0, 0.0))
            if e - s <= EPS:  # it played nothing before: no edges to keep
                pins.refused = True
                return after, pins
            rows[k] = {**r, "start": s, "end": e, "exact": True}
            pins.pinned.append(r["id"])
    pins.refused = True
    return after, pins


def _settle_pins(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    planner: Planner | None,
    planned: Mapping[str, tuple[float, float]] | None,
    parents: Mapping[str, str] | None = None,
    cut: Sequence[tuple[str, float, float]] = (),
) -> tuple[list[dict[str, Any]], _Pins] | None:
    """``after`` (an exact op's rows once :func:`_pin_neighbours` ran; ``before`` the rows it
    was given, planned at ``planned``) with each plain row that runs on over footage the edit
    did not have pinned (:func:`_pin_new`), then each neighbour such a pin frees
    (:func:`_pin_neighbours` with ``parents`` and ``cut``: pinned exact, the row no longer
    holds a clip the export separated from it, #1694), until none is left (#1705). ``(rows,
    pins)`` with the rows pinned and dropped, or None when a row cannot be pinned so."""
    rows, pins = after, _Pins()
    for _ in range(len(after) + 1):  # each round pins a row, or stops
        new, more = _pin_new(before, planned, rows, planner, _Pins())
        if more.refused:
            return None
        if not more.pinned:
            return rows, pins
        rows, freed = _pin_neighbours(before, new, planner, planned, parents, cut)
        if freed.refused:
            return None
        pins.pinned += more.pinned + freed.pinned
        pins.dropped += freed.dropped
    return None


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
    pieces: dict[str, str] = field(default_factory=dict)  # a split piece's id -> its row's id
    pins: _Pins = field(default_factory=lambda: _Pins())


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
    op's ``exact`` (then it may be in the row's planned tail or lead, and a row such a cut took
    only a tail or lead of is exact too: #1461; an exact piece's edge no cut set is the row's
    planned one, so it keeps its lead or tail there: #1464). A piece under
    :data:`MIN_EXPORT_S` goes, unless it held more than ``tol`` or is what a keep keeps:
    then a snap's edge goes to the span's other side, or (not with ``exact``) the piece keeps
    the least of the row (the planned stretch is the export's tail or lead). The first piece
    keeps the row's id. A row the export drops (inside another clip) stays only inside a row
    left."""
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
                    if c1 <= p0 + EDGE_S or c0 >= p1 - EDGE_S  # at most at the edge: not cut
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
        ps, pe = (edges or {}).get(row["id"], (row["start"], row["end"]))
        # an exact piece plays what the edit showed of the row: not the raw range the export
        # cut at a neighbour or moved out of speech (#1409), and its planned lead and tail at an
        # edge no cut set (#1464). Its cut edge stays where the cut is, also in the planned tail
        # or lead (#1461)
        lo, hi = (ps, pe) if exact else (row["start"], row["end"])
        floor, ceil = (-math.inf, math.inf) if exact else (row["start"], row["end"])
        made: list[tuple[float, float]] = []
        for p0, p1, h, t in pieces:
            head = place(row["source"], ps + p0) if h is not None else None
            tail = place(row["source"], ps + p1) if t is not None else None
            start = max(head.t, floor) if head is not None else lo
            end = min(tail.t, ceil) if tail is not None else hi
            kept = p1 - p0 > tol or (h is not None and t is not None)  # a keep is kept
            if too_short(start, end) and kept:  # a snap took the rest: stop short
                if head is not None and head.other is not None and head.other < head.t:
                    head = amounts.Cut(head.asked, head.other, kinds=head.kinds)
                    start = max(head.t, row["start"])
                if tail is not None and tail.other is not None and tail.other > tail.t:
                    tail = amounts.Cut(tail.asked, tail.other, kinds=tail.kinds)
                    end = min(tail.t, row["end"])
            # it is in the export's tail or lead: the least of the row that brings it (an exact
            # piece has no tail: that least would play what the cut took, #1461)
            if too_short(start, end) and kept and not exact:
                start = max(row["start"], min(start, row["end"] - MIN_EXPORT_S))
                end = min(row["end"], max(end, start + MIN_EXPORT_S))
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
        # an exact cut that took only the planned tail or lead (#1461) makes the row exact too:
        # left plain, the export would plan that tail or lead back
        if joined == [(row["start"], row["end"])] and not exact:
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
            info.pieces[piece["id"]] = row["id"]
            if not exact:
                piece.pop("exact")  # an internal piece: the export plans its edges as the row's
            # the row's own edge settings (#1467); _unstick keeps a sticky edge only where it was;
            # a tightened clip's part stays one of its pieces (#1780)
            piece.update({k: row[k] for k in (*ROW_FLAGS, "piece_of") if k in row})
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


# an exact edge that runs into a clip next to it; a row exact before the op cannot leave it out
REPLAYS_EXACT = (
    "the exact clip would play footage a clip next to it already plays; move its edge out of "
    "that clip"
)
REPLAYS = f"{REPLAYS_EXACT}, or leave exact out"
# a plain row's edge an op set that runs further into an exact clip next to it (#1421)
REPLAYS_PLAIN = (
    "the clip would play footage an exact clip next to it already plays; move its edge out of "
    "that clip"
)


@dataclass
class _Pins:
    """What :func:`_pin_neighbours` did: the ids it ``pinned`` at their planned edges, the
    hidden rows it ``dropped``, and whether an edge the op set reaches into a pinned clip
    (``refused``: the op must not go through)."""

    pinned: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    refused: bool = False
    clash: list[str] = field(default_factory=list)  # the made rows that would replay footage

    def said(self) -> list[str]:
        """The parts of the op's line for the user on it (none when nothing was pinned)."""
        n, h = len(self.pinned), len(self.dropped)
        out = []
        if n:
            out.append(
                "1 clip next to it keeps its edges"
                if n == 1
                else f"{n} clips next to them keep their edges"
            )
        if h:
            out.append(f"removed {h} hidden clip{'s' * (h != 1)}")
        return out


def _removed_spans(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    planned: Mapping[str, tuple[float, float]] | None,
    parents: Mapping[str, str],
    spans: list[tuple[float, float]],
    parts: list[tuple[float, float]],
) -> list[tuple[str, float, float]]:
    """The source ranges ``(source, start, end)`` an exact range op took out of the edit: of
    each plain row of ``before`` it removed or made exact (its pieces in ``after``: ``parents``)
    and each exact row it removed whole (#1433),
    the footage it played before (at ``planned``) that its rows in ``after`` no longer cover,
    only where that footage meets the source range of the edit-time ``parts`` the op asked
    (``before`` at ``spans`` in edit time), or of a row removed whole."""
    asked: list[tuple[str, float, float]] = []  # the asked parts, in source seconds
    for r, (e0, e1) in zip(before, spans, strict=True):
        ps = (planned or {}).get(r["id"], (r["start"], r["end"]))[0]
        for x0, x1 in parts:
            a, b = max(x0, e0), min(x1, e1)
            if b - a > 1e-6:
                asked.append((r["source"], ps + a - e0, ps + b - e0))
    left: dict[str, list[tuple[float, float]]] = {}
    for r in after:
        left.setdefault(parents.get(r["id"], r["id"]), []).append((r["start"], r["end"]))
    kept = {r["id"]: r for r in after}
    out = []
    for r in before:
        rid = r["id"]
        ps, pe = (planned or {}).get(rid, (r["start"], r["end"]))
        # an exact row the op left pieces of kept its footage; one removed whole did not
        if (
            (r.get("exact") and rid in left)
            or pe - ps <= EPS
            or (rid in kept and not kept[rid].get("exact"))
        ):
            continue
        gone = []
        at = ps
        for a, b in sorted(left.get(rid, [])):
            if a > at:
                gone.append((at, min(a, pe)))
            at = max(at, b)
        if at < pe:
            gone.append((at, pe))
        out += [
            (r["source"], a, b)
            for a, b in gone
            if rid not in left
            or any(s == r["source"] and _touch((a, b), (c, d)) for s, c, d in asked)
        ]
    return [(src, a, b) for src, a, b in out if b - a > 1e-3]


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return _depth(a, b) > 1e-3


def _depth(a: tuple[float, float], b: tuple[float, float]) -> float:
    """How far two ranges overlap (below 0: the gap between them)."""
    return min(a[1], b[1]) - max(a[0], b[0])


def _deeper(now: tuple[tuple[float, float], ...], was: tuple[tuple[float, float], ...]) -> bool:
    """Whether the pair of ranges ``now`` overlaps more than the pair ``was`` did: only the
    overlap the layout had before an op is not the op's (#1413)."""
    return _depth(*now) > max(_depth(*was), 0.0) + 1e-3


def _touch(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Whether two ranges overlap or meet (the export cut one at the other's edge)."""
    return min(a[1], b[1]) - max(a[0], b[0]) > -2e-3


# How close a row must come to a trimmed exact row before the trim plans the sequence: farther
# than the export moves an edge of the built-in styles (smart and event tails, speech-aware
# moves); a row farther away can neither have been cut at it nor grow into it
NEAR_S = 60.0


def _pin_neighbours(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    planner: Planner | None,
    planned: Mapping[str, tuple[float, float]] | None = None,
    parents: Mapping[str, str] | None = None,
    cut: Sequence[tuple[str, float, float]] = (),
) -> tuple[list[dict[str, Any]], _Pins]:
    """``after`` (an op's rows; ``before`` the rows it was given, planned at ``planned``) with
    no footage played twice once the op made or moved exact rows (#1409). An exact row takes no
    part in the export's separation of clips (``boundaries.separate``), so a clip that was cut
    at it, or at the row it came from (``parents``: a split piece's row), would get its footage
    back: every visible clip of its source whose planned edges change and whose raw range
    overlapped that row, or whose planned range now overlaps a made or pinned row deeper than
    before, is pinned at its planned edges before the op (exact there), until none is left
    (pinning one frees its other neighbours: one whose raw range overlapped a pinned row and
    whose planned edges change is pinned too, #1694). A clip only its tail or lead met stays plain: the
    export stops those at an exact row (``clips._held_at_exact``, #1430), unless its planned
    range met ``cut`` (the source ranges a range op took out, :func:`_removed_spans`: only what
    the cut asked took, or a row it removed whole): grown to the row's new edge it would play
    the cut footage again. So is any clip whose planned range now overlaps ``cut`` deeper than
    before, made row or not: a tail or lead that filled the gap a removed row left (#1433). A row the export hid before that
    would play now goes. An edge of a made row the op did not set (still its row's raw edge)
    that runs into a pinned or another made row stops at its row's planned edge; then any
    overlap left sets ``refused``. A plain clip that played before and lies wholly inside a
    made or pinned exact row (the export would hide it: ``clips.inside_exact``, #1427) is pinned
    at its planned edges too, so it keeps playing (#1466), unless a made row grew over it
    (its range is not within the planned range of the row it came from). So is a plain clip
    that played before which the export now hides otherwise (inside a plain neighbour whose
    lead or tail an exact row holds back) while no other row plays its footage (#1694). The rows are planned when ``cut``
    has a range, else only when another row of a made row's source meets it or its row (raw
    or planned, with ``planned``; else within :data:`NEAR_S`)."""
    pins = _Pins()
    if planner is None:
        return after, pins
    was = {r["id"]: r for r in before}
    made: dict[str, dict[str, Any]] = {}  # made exact or moved by the op -> the row it came from
    for r in after:
        origin = was.get(r["id"]) or was.get((parents or {}).get(r["id"], ""))
        if (
            r.get("exact")
            and origin is not None
            and (
                not origin.get("exact")
                or (origin["start"], origin["end"]) != (r["start"], r["end"])
            )
        ):
            made[r["id"]] = origin
    # the sources of the made rows and of the footage a range op took out: a removed row's
    # neighbour can grow back over it with no row made exact (#1433)
    sources = {r["source"] for r in after if r["id"] in made} | {s for s, _a, _b in cut}

    def raw(r: dict[str, Any]) -> tuple[float, float]:
        return (r["start"], r["end"])

    def met(plan: Mapping[str, tuple[float, float]] | None, gap: float) -> bool:
        """Whether another row of a made row's source comes within ``gap`` of it or its row,
        by raw ranges (and planned ones, with ``plan``)."""
        for r in after:
            origin = made.get(r["id"])
            if origin is None:
                continue
            mine = [
                raw(r),
                raw(origin),
                *([plan[origin["id"]]] if plan and origin["id"] in plan else []),
            ]
            for x in (*after, *before):
                if x["source"] != r["source"] or x["id"] in (r["id"], origin["id"]):
                    continue
                theirs = [raw(x), *([plan[x["id"]]] if plan and x["id"] in plan else [])]
                if any(min(a[1], b[1]) - max(a[0], b[0]) > -gap for a in mine for b in theirs):
                    return True
        return False

    if not cut and (not made or not met(planned, 2e-3 if planned is not None else NEAR_S)):
        return after, pins  # nothing near them: no plan
    plan0 = planned if planned is not None else planner.plan(before)
    if not cut and planned is None and not met(plan0, 2e-3):
        return after, pins
    # rows whose raw range overlapped a made row's row before: the export separated them, and
    # cut at it they would get footage back. A row only its tail or lead met is held at the
    # made row by the planner (clips._held_at_exact, #1426), as after a plain trim (#1430)
    held = {
        x["id"]
        for x in before
        for o in made.values()
        if x["id"] != o["id"] and x["source"] == o["source"] and _overlap(raw(o), raw(x))
    }
    # a row whose tail or lead met it and that met footage the range op took out stays where it
    # was: grown to the made row's new edge, the cut would play again (#1430)
    held |= {
        x["id"]
        for x in before
        for o in made.values()
        if x["id"] != o["id"]
        and x["source"] == o["source"]
        and any(
            _touch(a, b)
            for a in (raw(o), plan0.get(o["id"], raw(o)))
            for b in (raw(x), plan0.get(x["id"], raw(x)))
        )
        and any(s == x["source"] and _touch(plan0.get(x["id"], raw(x)), (a, b)) for s, a, b in cut)
    }

    def before_at(x: dict[str, Any]) -> tuple[float, float]:
        """Where the row ``x`` (or the row it came from) played before the op."""
        o = made.get(x["id"], x)
        return plan0.get(o["id"], raw(o))

    def unplayed(r: dict[str, Any], span: tuple[float, float], plan: dict) -> bool:
        """Whether no other row of ``r``'s source plays some of ``span`` at ``plan``."""
        at, left = span[0], 0.0
        for a, b in sorted(
            plan[x["id"]] for x in rows if x is not r and x["source"] == r["source"]
        ):
            left += max(0.0, min(a, span[1]) - at)
            at = max(at, b)
        return left + max(0.0, span[1] - at) > NEW_FOOTAGE_S

    rows = [dict(r) for r in after]
    for _ in range(len(rows) + 1):  # each round pins or drops a row, or stops
        plan = planner.plan(rows)
        guards = [r for r in rows if r["id"] in made or r["id"] in pins.pinned]
        inner = inside_exact(rows)
        # a plain clip the export now hides inside a made or pinned exact row keeps playing: it
        # is pinned at its planned edges (#1466)
        # unless a made row grew over it on purpose: the clip then plays inside that row
        covered = set()
        for i, j in inner.items():
            cover, clip = rows[j], rows[i]
            if cover["id"] in pins.pinned:
                covered.add(clip["id"])
            elif cover["id"] in made:
                own = plan0.get(made[cover["id"]]["id"], raw(made[cover["id"]]))
                if own[0] - 1e-6 <= clip["start"] and clip["end"] <= own[1] + 1e-6:
                    covered.add(clip["id"])
        changed = False
        out = []
        for k, r in enumerate(rows):
            sid, src = r["id"], r["source"]
            if r.get("exact") or src not in sources or sid not in plan0:
                out.append(r)
                continue
            now, old = plan[sid], plan0[sid]
            # a clip the export now hides that played footage no other row plays now (dropped
            # inside a plain neighbour whose lead an exact row holds back, #1694) is pinned too;
            # one hidden inside an exact row is ``covered``'s (a made row may grow over it)
            lost = now[1] - now[0] <= EPS and k not in inner and unplayed(r, old, plan)
            if (sid in covered or lost) and old[1] - old[0] > EPS:
                out.append({**r, "start": old[0], "end": old[1], "exact": True})
                pins.pinned.append(sid)
                changed = True
                continue
            if now[1] - now[0] <= EPS:  # hidden: plays nothing
                out.append(r)
                continue
            if old[1] - old[0] <= EPS:  # hidden before, it would play now
                pins.dropped.append(sid)
                changed = True
                continue
            moved = abs(now[0] - old[0]) > 1e-3 or abs(now[1] - old[1]) > 1e-3
            # also a row the export separated from a row pinned since: pinned, that row no
            # longer holds it where it played (a speech-aware move can take footage, #1694)
            separated = moved and (
                sid in held
                or any(
                    g["id"] in pins.pinned
                    and g["source"] == src
                    and _overlap(raw(was[g["id"]]), raw(r))
                    for g in guards
                )
            )
            # a tail or lead that grows over footage the cut took plays it again (#1433)
            regrown = any(s == src and _deeper((now, (a, b)), (old, (a, b))) for s, a, b in cut)
            if (
                separated
                or regrown
                or any(  # the overlap the layout had before is not the op's, more is
                    g["source"] == src and _deeper((raw(g), now), (before_at(g), old))
                    for g in guards
                )
            ):
                out.append({**r, "start": old[0], "end": old[1], "exact": True})
                pins.pinned.append(sid)
                changed = True
                continue
            out.append(r)
        rows = out
        if not changed:
            break
    # the made and pinned rows and the exact rows the op left as they are
    walls = [r for r in rows if r.get("exact") and r["source"] in sources]

    def meets(r: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """The walls ``r`` plays more footage of than its row did before the op (the layout's
        own overlap is not the op's, but more of it is: #1413)."""
        for w in walls:
            same = w is not r and w["source"] == r["source"]
            now = ((w["start"], w["end"]), (r["start"], r["end"]))
            if same and _deeper(now, (before_at(w), before_at(r))):
                yield w

    clamped = set()  # rows the clamp below made shorter (a range wrong as asked: _check's)
    for r in walls:
        origin = made.get(r["id"])
        if origin is None or not any(meets(r)):
            continue
        own = plan0.get(origin["id"], (origin["start"], origin["end"]))
        span = (r["start"], r["end"])
        if abs(r["end"] - origin["end"]) <= 1e-6:  # an edge the op did not set stops where
            r["end"] = min(r["end"], own[1])  # it was planned
        if abs(r["start"] - origin["start"]) <= 1e-6:
            r["start"] = max(r["start"], own[0])
        if (r["start"], r["end"]) != span:
            clamped.add(r["id"])
    pins.clash = [
        r["id"]
        for r in walls
        if r["id"] in made
        and (any(meets(r)) or (r["id"] in clamped and too_short(r["start"], r["end"])))
    ]
    pins.refused = bool(pins.clash)
    return rows, pins


def _guard_walls(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    planner: Planner | None,
    planned: Mapping[str, tuple[float, float]] | None = None,
    parents: Mapping[str, str] | None = None,
    edited: frozenset[str] = frozenset(),
) -> tuple[list[dict[str, Any]], _Pins]:
    """``after`` (an op's rows; ``before`` the rows it was given, planned at ``planned``) with
    no plain row playing more of an exact row's footage than it did before the op (#1421). The
    export does not separate a plain row from an exact one, so an op on plain rows next to an
    exact row the op left as it is (a wall) can make one play into it: a row the export hid
    before goes, a row the op changed (or its piece, ``parents``) is pinned within its planned
    edges before the op, any other row at them (exact there), until none is left; a row in
    ``edited`` (its edges set by the op, or a plain row it added: #1425) sets ``refused``. The
    overlap the layout had before is not the op's, more is (#1413). Rows are planned only when
    a wall of a changed row's source comes within :data:`NEAR_S` of it."""
    pins = _Pins()
    if planner is None:
        return after, pins
    was = {r["id"]: r for r in before}
    parents = parents or {}

    def raw(r: dict[str, Any]) -> tuple[float, float]:
        return (r["start"], r["end"])

    def origin(r: dict[str, Any]) -> dict[str, Any] | None:
        return was.get(r["id"]) or was.get(parents.get(r["id"], ""))

    def untouched(r: dict[str, Any]) -> bool:
        o = was.get(r["id"])
        return o is not None and bool(o.get("exact")) and raw(o) == raw(r)

    walls = [r for r in after if r.get("exact") and untouched(r)]
    if not walls:
        return after, pins
    now_ids = {r["id"] for r in after}
    changed = [(r["source"], raw(r)) for r in before if r["id"] not in now_ids]
    for r in after:
        o = origin(r)
        if o is None or raw(o) != raw(r) or bool(o.get("exact")) != bool(r.get("exact")):
            changed += [(r["source"], raw(r)), *([(o["source"], raw(o))] if o else [])]
    if not any(
        w["source"] == src and _depth(raw(w), span) > -NEAR_S
        for src, span in changed
        for w in walls
    ):
        return after, pins  # nothing changed near a wall: no plan
    plan0 = planned if planned is not None else planner.plan(before)
    rows = [dict(r) for r in after]
    for _ in range(len(rows) + 1):  # each round pins or drops a row, or stops
        plan = planner.plan(rows)
        moved = False
        out = []
        for r in rows:
            o = origin(r)
            now = plan.get(r["id"], raw(r))
            added = o is None and r["id"] in edited  # a plain row the op added (#1425)
            if r.get("exact") or (o is None and not added) or now[1] - now[0] <= EPS:
                out.append(r)  # an exact row, a range row the op made, or one the export hides
                continue
            # a row the op added played nothing before: any overlap is the op's
            old = plan0.get(o["id"], raw(o)) if o is not None else (now[0], now[0])
            if not any(
                w["source"] == r["source"] and _deeper((raw(w), now), (raw(w), old)) for w in walls
            ):
                out.append(r)
                continue
            if o is None or r["id"] in edited:  # the op added or moved it into the wall
                pins.clash.append(r["id"])
                pins.refused = True
                return after, pins
            moved = True
            same = o["id"] == r["id"] and raw(o) == raw(r)  # a neighbour: its edges before
            span = old if same else (max(now[0], old[0]), min(now[1], old[1]))
            if old[1] - old[0] <= EPS or too_short(*span):  # hidden before, it would play now
                pins.dropped.append(r["id"])
                continue
            pinned = {**r, "start": span[0], "end": span[1], "exact": True}
            out.append(pinned)
            walls.append(pinned)
            pins.pinned.append(r["id"])
        rows = out
        if not moved:
            break
    return rows, pins


def _merge(pins: _Pins, more: _Pins) -> _Pins:
    """A new :class:`_Pins`: ``pins`` with what :func:`_guard_walls` did after them (``more``);
    neither is changed, as fits tried side by side share their pins."""
    return _Pins(
        [*pins.pinned, *more.pinned],
        [*pins.dropped, *more.dropped],
        pins.refused or more.refused,
        [*pins.clash, *more.clash],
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
MIN_TIGHTEN_CUT_S = 0.2  # a tighten cut shorter than this is not made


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


def _pause_cuts(
    talk: amounts.Talk,
    held: Sequence[amounts.Guard],
    start: float,
    end: float,
    sizes: tuple[float, float, float],
    lead: float,
) -> tuple[list[tuple[float, float]], int, int]:
    """``(cuts, kept, pauses)``: ``(from, to)`` in source seconds of the cuts that shrink each pause between words inside
    ``start``-``end`` longer than ``most`` to ``keep`` (``sizes`` is ``(most, keep, piece)``):
    the breath after the word before and the lead breath before the next are kept; never in a
    ``held`` span (an event and its reaction, with its breaths). Cuts under
    :data:`MIN_TIGHTEN_CUT_S` are not made, and a piece left under ``piece`` keeps the cut next
    to it; ``kept`` is how many pauses over ``most`` that left without a cut and ``pauses`` how
    many pauses the cuts are in (one per silence, however many cuts it became, #1716)."""
    most, keep, piece = sizes
    cuts: list[tuple[float, float]] = []
    owner: list[int] = []  # the pause of each cut
    for n, (a, b, _ends) in enumerate(talk.gaps):
        if a <= start or b >= end or b - a <= most + EPS:
            continue  # the silence before or after the words of the clip is left as it is
        parts = [(a + keep - lead, b - lead)]
        for g0, g1, _kinds in held:
            parts = [
                q
                for p0, p1 in parts
                for q in ([(p0, p1)] if g1 <= p0 or g0 >= p1 else [(p0, g0), (g1, p1)])
            ]
        made = [(p0, p1) for p0, p1 in parts if p1 - p0 >= MIN_TIGHTEN_CUT_S]
        cuts += made
        owner += [n] * len(made)
    first = len(set(owner))
    while cuts:  # a piece too short keeps the cut next to it (the smaller one, inside a clip)
        bounds = [start, *(x for c in cuts for x in c), end]
        pieces = zip(bounds[::2], bounds[1::2], strict=True)
        short = [i for i, (p0, p1) in enumerate(pieces) if p1 - p0 < piece]
        if not short:
            break
        i = short[0]
        if i == 0:
            j = 0
        elif i == len(cuts):
            j = i - 1
        else:
            before, after = cuts[i - 1], cuts[i]
            j = i - 1 if before[1] - before[0] <= after[1] - after[0] else i
        cuts.pop(j)
        owner.pop(j)
    return cuts, first - len(set(owner)), len(set(owner))


def _tighten_notes(bare: int, whole: int, overlap: int = 0) -> str:
    """What a tighten op left as it was: clips without a transcript, exact clips and clips
    another clip overlaps."""
    notes = []
    if bare:
        notes.append(
            f"{bare} clip{'s' * (bare != 1)} {'has' if bare == 1 else 'have'} no transcript, "
            f"left as {'it was' if bare == 1 else 'they were'}"
        )
    if whole:
        notes.append(f"{whole} exact clip{'s' * (whole != 1)} left whole")
    if overlap:
        notes.append(
            f"{overlap} clip{'s' * (overlap != 1)} {'overlaps' if overlap == 1 else 'overlap'} "
            f"another clip, left as {'it was' if overlap == 1 else 'they were'}"
        )
    return "".join(f"; {n}" for n in notes)


def _shorten(
    rows: list[dict[str, Any]],
    op: dict[str, Any],
    where: str,
    planner: Planner | None,
    words: Sequence[tuple[str, float]],
    removed: list[str],
    name: Callable[[str], str] = str,
) -> tuple[list[dict[str, Any]], str, set[StickyEdge]]:
    """``(rows, line, sticky)`` after a ``shorten`` op (see the module's docstring; the ids it
    removes join ``removed``): the user's line on it (amounts and counts, no ids or names) and
    the edges it moved on plain rows, which are sticky (#1488; :func:`_unstick` keeps them)."""
    run = _shortened(rows, op, where, planner, words, name)
    removed += run.info.removed + run.info.pins.dropped
    line = _shorten_line(
        run.mode, run.seconds, run.asked, run.got, run.tol, run.info, run.capped, rows, run.each,
        run.to,
    )  # fmt: skip
    return run.out, line, run.info.sticky


@dataclass
class _Run:
    """What :func:`_shortened` made: the rows ``out`` and what its line tells (``seconds`` and
    ``to`` as given, ``asked`` in all, ``got``)."""

    out: list[dict[str, Any]]
    info: _Shortened
    mode: str
    seconds: float
    to: float | None
    asked: float
    got: float
    tol: float
    capped: bool
    each: _Each


def _shortened(
    rows: list[dict[str, Any]],
    op: dict[str, Any],
    where: str,
    planner: Planner | None,
    words: Sequence[tuple[str, float]],
    name: Callable[[str], str] = str,
) -> _Run:
    """A ``shorten`` op on ``rows`` (see the module's docstring), nothing reported yet."""
    seconds = _number(op, "seconds", where)
    to = _number(op, "to", where)
    if seconds is not None and to is not None:
        raise OpsError(f"{where}: give seconds (to take off) or to (each clip's length), not both")
    if to is None and (seconds is None or seconds <= 0):
        raise OpsError(
            f"{where}: needs seconds, how many seconds to take off (more than 0), or to, each "
            "clip's length"
        )
    if to is not None and op.get("from") is not None:
        raise OpsError(f"{where}: to is each clip's length; leave from out")
    if to is not None and to < MIN_EXPORT_S:
        raise OpsError(f"{where}: to must be at least {MIN_EXPORT_S:g} s")
    mode = "each" if to is not None else op.get("from") if op.get("from") is not None else "evenly"
    if mode not in SHORTEN_FROM:
        raise OpsError(f"{where}: from must be one of {', '.join(SHORTEN_FROM)}")
    exact = op.get("exact")
    if exact is not None and not isinstance(exact, bool):
        raise OpsError(f"{where}: exact must be true or false")
    ids = op.get("ids")
    if ids is not None:
        if not isinstance(ids, list) or not ids or not all(isinstance(x, str) for x in ids):
            raise OpsError(f"{where}: ids must be a list of moment ids in the sequence")
        unknown = [x for x in ids if all(r["id"] != x for r in rows)]
        if unknown:
            raise OpsError(f"{where}: not in the sequence: {', '.join(map(name, unknown))}")
    chosen = set(ids) if ids is not None else None
    edges = planner.plan(rows) if planner is not None else None
    spans = amounts.edit_map(rows, edges)
    total = spans[-1][1] if spans else 0.0
    sizes = [e - s for s, e in spans]

    # the clips it may shorten, in edit order: not exact, not dropped by the export, named
    open_ = [
        i
        for i, r in enumerate(rows)
        if not r.get("exact") and sizes[i] > 0 and (chosen is None or r["id"] in chosen)
    ]
    if not open_:
        raise OpsError(f"{where}: no clip to shorten (exact clips are cut where they are)")
    # each clip's seconds to lose (from each clip): the same, or what it has past to
    per = seconds or 0.0
    amount: dict[int, float] = {i: per if to is None else sizes[i] - to for i in open_}
    if to is not None and all(amount[i] <= LENGTH_EPS for i in open_):
        raise OpsError(
            f"{where}: no clip is longer than {_amount(to)} s; a shorten never lengthens"
        )
    asked = sum(max(0.0, amount[i]) for i in open_) if mode == "each" else seconds or 0.0
    if to is None and asked >= total - 1e-6:
        raise OpsError(
            f"{where}: {_amount(asked)} s is the whole edit ({total:.1f} s) or more; remove clips "
            "or shorten by less"
        )
    tol = amounts.tolerance(asked)
    places = _Places(planner, words, bool(exact))
    # where a clip's cuts are measured from: its planned edges. A plain row's cut edge is sticky
    # (#1488): the export adds nothing past it, so what it plays is what the cut leaves. A clip
    # made exact keeps its planned edges at an edge the op did not set (#1464)
    base: list[tuple[float, float]] = [
        (edges or {}).get(r["id"], (r["start"], r["end"])) for r in rows
    ]
    hidden = {r["id"] for r, size in zip(rows, sizes, strict=True) if size <= 0}
    room: dict[int, tuple[float, float, float]] = {}  # free head, free tail, the most it can lose
    for i in open_:
        most = max(0.0, min(sizes[i], base[i][1] - base[i][0]) - MIN_EXPORT_S)
        src = rows[i]["source"]
        head, tail = amounts.free_room(places.talk(src), *base[i], places.held(src))
        room[i] = (min(head, most), min(tail, most), most)

    def takes(amount: float) -> tuple[dict[int, float], bool]:
        """Evenly: the planned seconds to take off each clip for ``amount`` in all, the free
        room first, then the rest of each clip, in proportion; and whether that is more than
        the clips can lose."""
        free = {i: min(room[i][0] + room[i][1], room[i][2]) for i in open_}
        rest = {i: room[i][2] - free[i] for i in open_}
        f_all, r_all = sum(free.values()), sum(rest.values())
        out: dict[int, float] = {}
        for i in open_:
            if amount <= f_all:
                out[i] = max(0.0, amount) * free[i] / f_all if f_all > 0 else 0.0
            else:
                more = min(amount - f_all, r_all)
                out[i] = free[i] + (more * rest[i] / r_all if r_all > 0 and more > 0 else 0.0)
        return out, amount > f_all + r_all + 1e-6

    first_head = mode == "start"  # from the start or end, a clip moves its head or its tail

    def split(i: int, x: float) -> tuple[float, float, float]:
        """``x`` planned seconds off clip ``i`` as (free head, free tail, speech): its free
        tail first, then its free head, then speech."""
        head, tail, _most = room[i]
        off_end = min(x, tail)
        off_start = min(x - off_end, head)
        return off_start, off_end, x - off_end - off_start

    def out_of_span(src: str, c: amounts.Cut, side: str) -> amounts.Cut:
        """A plain row's ``side`` cut ``c`` in ``src``, out of the dialogue stretch or event it
        falls in, to the span's ``side`` so the clip keeps it whole and gives up less: the snap
        leaves a cut deep in a span with no side near it, and a sticky edge there would cut
        through it (#1488, #1692). An edge in a word goes to the gap before (or after) it."""
        held = amounts.inside(c.t, places.held(src)) if not exact else None
        if held is None:
            return c
        first = side == "start"
        t = amounts.off_word(held[0] if first else held[1], places.talk(src), before=first)
        return replace(c, t=t, kinds=held[2])

    def cut(
        take: dict[int, float],
        caps: Mapping[int, float] | None = None,
        points: Mapping[int, amounts.Cut] | None = None,
    ) -> tuple[list[dict[str, Any]], _Shortened]:
        """``rows`` with ``take`` planned seconds off each clip it names; of a clip's speech,
        at most its ``caps`` seconds (all without one) go from its end, the rest from its
        start, each cut at a pause. A clip in ``points`` (from the start or end) moves its
        first edge to that cut and nothing else."""
        info = _Shortened()
        out: list[dict[str, Any]] = []
        for i, row in enumerate(rows):
            x = take.get(i, 0.0)
            if points and i in points and x <= 1e-3:
                c = points[i]
                side = "start" if first_head else "end"
                at = dict(zip(("start", "end"), base[i], strict=True)) if exact else {}
                new = {**row, **at, side: c.t, **({"exact": True} if exact else {})}
                info.shortened += 1
                info.cuts.append(shown.get(i, c))
                info.sides.append(side)
                if not exact:  # a plain row's cut edge stays where it is cut (#1488)
                    new[f"sticky_{side}"] = True
                    info.sticky.add((row["source"], side, round(c.t, 6)))
                out.append(new)
                continue
            if x <= 1e-3:
                out.append(row)
                continue
            if x >= sizes[i] - 1e-6 and mode != "each":
                info.removed.append(row["id"])
                continue
            off_start, off_end, speech = split(i, min(x, room[i][2]))
            first = min(speech, (caps or {}).get(i, math.inf))
            off_start += speech - first
            off_end += first
            (ps, pe), src = base[i], row["source"]
            by_talk = lost = False  # speech moved a cut (and the seconds it gave up)
            # its edges as they are: an exact one's planned ones (#1464)
            own = (ps, pe) if exact else (row["start"], row["end"])
            (start, end), made = own, []
            if off_start > 1e-3:
                c = out_of_span(src, places.place(src, ps + off_start), "start")
                said = bool(c.why) and not c.kinds
                by_talk |= said
                lost |= said and ps + off_start - max(c.t, ps) > amounts.TOLERANCE_S
                if c.t > ps:  # a span that starts before the planned start: as it is
                    start = c.t
                    made.append(("start", c))
                else:
                    info.kept += c.kinds
            if off_end > 1e-3:
                c = out_of_span(src, places.place(src, pe - off_end), "end")
                said = bool(c.why) and not c.kinds
                by_talk |= said
                lost |= said and min(c.t, pe) - (pe - off_end) > amounts.TOLERANCE_S
                if c.t < pe:
                    end = c.t
                    made.append(("end", c))
                else:
                    info.kept += c.kinds
            if too_short(start, end):  # the pauses met: the opening or close clip goes whole
                if mode in ("start", "end"):
                    info.removed.append(row["id"])
                    continue
                made, (start, end) = [], own
            if (start, end) == own:
                # no span kept it whole: the speech around it left no pause to cut at (#1805)
                info.talk = info.talk or (not exact and by_talk)
                out.append(row)
                continue
            info.talk = info.talk or (not exact and lost)
            info.shortened += 1
            info.cuts += [c for _side, c in made]
            info.sides += [side for side, _c in made]
            new = {**row, "start": start, "end": end, **({"exact": True} if exact else {})}
            for side, _c in () if exact else made:  # a plain row's cut edges stay where they
                new[f"sticky_{side}"] = True  # are cut: the export adds nothing there (#1488)
                info.sticky.add((src, side, round(new[side], 6)))
            out.append(new)
        left = [r for r in out if r["id"] not in hidden]
        kept = []
        for r in out:  # a row the export drops stays only inside a row left
            if r["id"] in hidden and not any(_holds(k, r) for k in left):
                info.removed.append(r["id"])
                continue
            kept.append(r)
        if exact:  # rows made exact leave the export's separation: their neighbours are pinned
            # the footage of the rows it removed whole stays out (#1433), and so does what it cut
            # off a row it shortened: a neighbour's tail or lead must not grow back over it, as
            # after an exact range op (_removed_spans, #1702)
            gone = [
                (r["source"], *edges[r["id"]]) for r in rows if r["id"] in info.removed and edges
            ]
            now = {r["id"]: r for r in kept}
            for r in rows:
                new = now.get(r["id"])
                if edges is None or new is None or new is r or r["id"] not in edges:
                    continue
                ps, pe = edges[r["id"]]
                gone += [(r["source"], ps, new["start"])] * (new["start"] > ps + 1e-3)
                gone += [(r["source"], new["end"], pe)] * (new["end"] < pe - 1e-3)
            kept, info.pins = _pin_neighbours(rows, kept, planner, edges, cut=gone)
            if not info.pins.refused:  # a clip that runs on over new footage is pinned (#1702)
                settled = _settle_pins(rows, kept, planner, edges, cut=gone)
                if settled is None:
                    info.pins.refused = True
                else:
                    kept, info.pins = settled[0], _merge(info.pins, settled[1])
            if info.pins.refused:  # a try that replays footage gives nothing
                return [dict(r) for r in rows], info
        # the rows it cut or removed next to an exact row it left whole (#1421)
        kept, more = _guard_walls(rows, kept, planner, edges)
        info.pins = _merge(info.pins, more)
        return kept, info

    def planned_total(out: list[dict[str, Any]]) -> float:
        after = amounts.edit_map(out, planner.plan(out) if planner is not None else None)
        return after[-1][1] if after else 0.0

    def attempt(shift: float) -> tuple[tuple[list[dict[str, Any]], _Shortened, bool, float], float]:
        take, capped = takes(asked + shift)
        out, info = cut(take)
        got = total - planned_total(out)
        return (out, info, capped, got), got

    def valid(tried: tuple[Any, ...]) -> bool:  # it makes the exported video shorter
        return tried[3] > 0

    fixed: dict[int, float] = {}  # each and start/end: the take each clip settled on
    gave: dict[int, float] = {}  # ... the planned seconds it took off the edit
    caps: dict[int, float] = {}  # ... and its speech from the first edge, when not all of it

    def settle_clip(i: int, x: float, now: float) -> None:
        """Settle clip ``i``'s take on ``x`` planned seconds off the edit, now ``now`` long
        with the takes fixed so far, into ``fixed``, ``gave`` and ``caps`` (each and evenly).
        Its speech goes from its end; when that comes short, what is missing from its start
        too, or all from its start, whichever comes closest: a cut edge is sticky, so the export
        adds nothing past it, but it snaps to a sentence end or a pause, and a start or end that
        falls in a dialogue stretch or event moves out of it to the span's own edge (a cut past
        the planned edge is none). No try may cut more than ``x`` and its tolerance."""
        tol_x = amounts.tolerance(x)

        def settled(cap: float, fits: Callable[[float], bool]) -> tuple[float, float] | None:
            def tried(shift: float) -> tuple[tuple[float, float], float]:
                take = min(max(0.0, x + shift), room[i][2])
                got = now - planned_total(cut({**fixed, i: take}, {**caps, i: cap})[0])
                return (take, got), got

            found = amounts.settle(tried, x, tol_x, valid=lambda t: t[1] > 1e-6 and fits(t[1]))
            return found[0] if found is not None else None

        def close(f: tuple[float, float, float]) -> bool:
            return abs(f[1] - x) <= tol_x

        tries: list[tuple[float, float, float]] = []  # (take, got, cap)
        first = settled(math.inf, lambda g: g <= x + tol_x)
        tries += [(*first, math.inf)] if first is not None else []
        if first is not None and not close(tries[0]) and first[1] < x:  # the rest: other edge
            cap = split(i, first[0])[2]
            both = settled(cap, lambda g: g <= x + tol_x)
            tries += [(*both, cap)] if both is not None else []
        if not any(close(t) for t in tries):
            other = settled(0.0, lambda g: g <= x + tol_x)
            tries += [(*other, 0.0)] if other is not None else []
        if tries:
            take, got, cap = min(tries, key=lambda t: abs(t[1] - x))
            fixed[i], gave[i] = take, got
            if cap != math.inf:
                caps[i] = cap

    def evenly_by_clip() -> tuple[list[dict[str, Any]], _Shortened, bool, float] | None:
        """Evenly, each clip settled on its share in turn, what one missed added to the next
        one's share, then what is still missing from the clips with room left; None when it
        cuts nothing."""
        shares, over = takes(asked)
        now, owed = total, 0.0
        for i in open_:
            x = shares[i] + owed
            if x > amounts.MIN_STEP_S:
                settle_clip(i, x, now)
            now -= gave.get(i, 0.0)
            owed = x - gave.get(i, 0.0)
        for i in open_:
            need = asked - (total - now)
            if need <= tol:
                break
            had, take, cap = gave.pop(i, 0.0), fixed.pop(i, None), caps.pop(i, None)
            settle_clip(i, had + need, now + had)
            if i not in gave and take is not None:  # no better: as it was
                fixed[i], gave[i] = take, had
                if cap is not None:
                    caps[i] = cap
            now += had - gave.get(i, 0.0)
        out, info = cut(fixed, caps)
        info.talk = info.talk or any(  # a clip that came short of its share: speech, if its cut was
            cut({i: shares[i]})[1].talk
            for i in open_
            if gave.get(i, 0.0) < shares[i] - amounts.tolerance(shares[i])
        )
        got = total - planned_total(out)
        ok = got > 1e-6 and (info.shortened or info.removed) and not info.pins.refused
        return (out, info, over, got) if ok else None

    points: dict[int, amounts.Cut] = {}  # start/end: the first edge of the clip cut short
    shown: dict[int, amounts.Cut] = {}  # ... as the line tells it: its planned edge's move

    def edge_clip(i: int, x: float, now: float) -> None:
        """From the start or end: clip ``i`` loses ``x`` planned seconds off the edit, now
        ``now`` long, at its first edge only (its head for the opening, its tail for the close),
        into ``points`` and ``gave``. The cut is the closest of the edge's candidate points:
        where the amount points and the tries of a settle on it lead (as :func:`amounts.snap`
        places them), and the sentence ends and word gaps within :data:`amounts.RANGE_SNAP_S`
        of those; one in an event or dialogue span only where the planned edge keeps the span
        whole. One may cut more than ``x`` by at most ``max(tolerance, RANGE_SNAP_S)``; else
        the closest short of it; none when no candidate shortens the edit. Into ``shown`` the
        cut as the export moves it: from the planned edge ``x`` asks for to the planned one."""
        row, src = rows[i], rows[i]["source"]
        bs, be = base[i]
        lo, hi = bs + MIN_EXPORT_S, be - MIN_EXPORT_S  # a clip stays a clip
        if not exact:  # (its other edge is the row's own, and may lie inside the planned one)
            if first_head:
                hi = min(hi, row["end"] - MIN_EXPORT_S)
            else:
                lo = max(lo, row["start"] + MIN_EXPORT_S)
        side = 0 if first_head else 1
        held = places.held(src)
        seen: dict[float, tuple[amounts.Cut, float, float]] = {}  # cut, got, planned edge

        def planned_edge(out: list[dict[str, Any]], plan: Mapping[str, Any]) -> float:
            mine = next(r for r in out if r["id"] == row["id"])
            return float(plan.get(row["id"], (mine["start"], mine["end"]))[side])

        now_rows = cut(fixed, caps, points)[0]
        was = planned_edge(now_rows, planner.plan(now_rows) if planner is not None else {})
        asks = was + x if first_head else was - x  # the planned edge x asks for

        def score(c: amounts.Cut) -> float:
            key = round(c.t, 3)
            if key in seen:
                return seen[key][1]
            seen[key] = (c, 0.0, 0.0)
            if not lo <= c.t <= hi:
                return 0.0
            out = cut(fixed, caps, {**points, i: c})[0]
            plan = planner.plan(out) if planner is not None else {}
            edge = planned_edge(out, plan)
            if any(s < c.t < e and s < edge < e for s, e, _k in held):  # it splits a span
                return 0.0
            got = now - amounts.edit_map(out, plan or None)[-1][1]
            seen[key] = (c, got, edge)
            return got

        def at(off: float) -> amounts.Cut:
            return places.place(src, bs + off if first_head else be - off)

        def tried(shift: float) -> tuple[amounts.Cut, float]:
            c = at(max(0.0, x + shift))
            return c, score(c)

        found = amounts.settle(tried, x, amounts.tolerance(x))
        target = at(x)
        reach = amounts.RANGE_SNAP_S  # the cut stays where it is (sticky)
        near = {target.asked, target.t} | ({found[0].t} if found is not None else set())
        for a, b, ends in () if exact else places.talk(src).gaps:
            inset = min(2 * EPS, (b - a) / 2)
            for t in (a + inset, b - inset):
                if math.isfinite(t) and any(abs(t - n) <= reach for n in near):
                    why = "at a pause between words"
                    if ends:
                        why = (
                            "to end a sentence" if math.isfinite(a) else "before the speech starts"
                        )
                    score(amounts.Cut(target.asked, t, why=why))
        allow = max(amounts.tolerance(x), amounts.RANGE_SNAP_S)
        fits = [f for f in seen.values() if 1e-6 < f[1] <= x + allow]
        if fits:
            edge = row["start"] if first_head else row["end"]  # of two as close, the shorter move
            c, got, moved = min(fits, key=lambda f: (round(abs(f[1] - x), 3), abs(f[0].t - edge)))
            points[i], gave[i] = c, got
            shown[i] = replace(c, asked=asks, t=moved)

    def blocked(i: int, x: float) -> list[str]:
        """Why clip ``i`` cannot lose ``x`` seconds: the spans its edges would cut into, else
        the speech its cuts snap to a pause of."""
        info = cut({i: x})[1]
        kinds = [KEPT_WHOLE[k] for k in [*(k for c in info.cuts for k in c.kinds), *info.kept]]
        return list(dict.fromkeys(kinds)) or ["speech"]

    nothing = f"{where}: shortening by {_amount(asked)} s cuts nothing as exported" + (
        "; remove a clip"
        if exact
        else " (every cut falls in an event or dialogue kept whole, or leaves a clip too short); "
        'remove a clip, or give "exact": true'
    )
    capped = False
    whole: list[int] = []  # each: the clips too short to lose their seconds, left as they are
    why: dict[int, list[str]] = {}  # each: why a clip came short of its seconds
    if mode == "evenly":  # never more than the amount past a pause or span (no other clip's)
        most = asked + max(tol, amounts.RANGE_SNAP_S)
        settled = amounts.settle(attempt, asked, tol, valid=lambda t: valid(t) and t[3] <= most)
        if settled is None or abs(settled[1] - asked) > tol:  # clip by clip, if that is closer
            by_clip = evenly_by_clip()
            if (
                by_clip is not None
                and by_clip[3] <= most
                and (settled is None or abs(by_clip[3] - asked) < abs(settled[1] - asked))
            ):
                settled = (by_clip, by_clip[3], 0.0)
        if settled is None:
            raise OpsError(nothing)
        (out, info, capped, got), *_ = settled
    else:
        now = total
        if mode == "each":
            for i in open_:
                x = amount[i]
                # it would be gone, or (to) is that short already: as it is
                if (sizes[i] < x + MIN_EXPORT_S) if to is None else x <= LENGTH_EPS:
                    whole.append(i)
                    continue
                settle_clip(i, x, now)
                now -= gave.get(i, 0.0)
                if gave.get(i, 0.0) < x - amounts.tolerance(x):
                    why[i] = blocked(i, x)
        else:  # from the start or end, clip by clip: a clip that fits in what is left goes,
            left = asked  # the next is cut short at its first edge and ends it (one that gives
            for i in open_ if mode == "start" else open_[::-1]:  # nothing leaves it to the next)
                if left <= amounts.tolerance(asked):
                    break
                if sizes[i] <= left + tol:  # it fits in what is left: it goes
                    fixed[i] = sizes[i]
                    gave[i] = now - planned_total(cut(fixed, caps, points)[0])
                else:
                    edge_clip(i, left, now)
                    if i in points:
                        break
                left -= gave.get(i, 0.0)
                now -= gave.get(i, 0.0)
        out, info = cut(fixed, caps, points)
        got = total - planned_total(out)
        if info.pins.refused:
            raise OpsError(f"{where}: {REPLAYS}")
        if got <= 1e-6 or not (info.shortened or info.removed):
            raise OpsError(nothing)
    order = [r["id"] for r in out]
    each = _Each(  # by edit position
        whole=[order.index(rows[i]["id"]) + 1 for i in whole],
        short=[(order.index(rows[i]["id"]) + 1, amount[i] - gave.get(i, 0.0)) for i in why],
        why=list(dict.fromkeys(w for i in why for w in why[i])),
    )
    return _Run(out, info, mode, seconds or 0.0, to, asked, got, tol, capped, each)


@dataclass
class _Shortened:
    """What a ``shorten`` try did: the ids it ``removed``, how many rows it ``shortened``, and
    each cut edge it moved (``cuts``, with its ``sides``: start or end)."""

    removed: list[str] = field(default_factory=list)
    shortened: int = 0
    cuts: list[amounts.Cut] = field(default_factory=list)
    sides: list[str] = field(default_factory=list)
    pins: _Pins = field(default_factory=lambda: _Pins())  # neighbours pinned, hidden rows gone
    sticky: set[StickyEdge] = field(default_factory=set)  # the edges of plain rows it cut
    kept: list[str] = field(default_factory=list)  # the kinds of spans a cut it left kept
    talk: bool = False  # a plain row asked to lose seconds kept them: its cuts snap past its edges


@dataclass
class _Each:
    """What a ``shorten`` from each clip left short, by edit position: the clips too short to
    lose their seconds (``whole``), those that lost less (``short``: position, seconds
    missing) and why they did."""

    whole: list[int] = field(default_factory=list)
    short: list[tuple[int, float]] = field(default_factory=list)
    why: list[str] = field(default_factory=list)


def _shorten_line(
    mode: str,
    seconds: float,
    asked: float,
    got: float,
    tol: float,
    info: _Shortened,
    capped: bool,
    rows: list[dict[str, Any]],
    each: _Each | None = None,
    to: float | None = None,
) -> str:
    """The user's line on a ``shorten`` op: what it shortened and removed, the planned amount
    against the one asked (from each clip, or to each clip's length ``to``: the clips left as
    they are and those that came short of their seconds, by edit position), and where its edges
    moved to a pause or out of a span."""
    n, gone = info.shortened, len(info.removed)
    each = each or _Each()
    notes = [f"{_amount(seconds)} s each"] if mode == "each" and to is None else []
    notes += [f"to {_amount(to)} s each"] if to is not None else []
    if each.whole:
        were = "was" if len(each.whole) == 1 else "were"
        reason = (
            f"already {_amount(to)} s or shorter"
            if to is not None
            else f"too short to lose {_amount(seconds)} s"
        )
        notes.append(
            f"{_positions(each.whole)} {were} left as {'it is' if were == 'was' else 'they are'}"
            f", {reason}"
        )
    if each.short:
        notes.append(
            f"{_positions([p for p, _m in each.short])} came "
            f"{_amount(sum(m for _p, m in each.short))} s short in all"
        )
    if mode != "each":
        near = abs(got - asked) <= tol
    else:  # a clip already short enough is as asked
        near = not (each.short or (each.whole and to is None))
    if near:
        asked_s = f" ({', '.join([f'{_amount(asked)} s asked', *notes])})"
    else:
        why: list[str] = list(each.why)
        if mode in ("start", "end") or (got < asked and mode == "evenly"):
            why = _why_short(info, capped, rows)
        notes += [f"the rest would cut into {' or '.join(why)}"] if why else []
        asked_s = f", of the {_amount(asked)} s asked" + (f" ({'; '.join(notes)})" if notes else "")
    if mode in ("start", "end"):
        part = "opening" if mode == "start" else "close"
        done = [f"removed {gone} clip{'s' * (gone != 1)}"] if gone else []
        done += [f"shortened {n}"] if n else []
        line = f"Shortened the {part} of the edit by {_amount(got)} s{asked_s}: {', '.join(done)}"
    else:
        also = f" and removed {gone}" if gone else ""
        line = f"Shortened {n} clip{'s' * (n != 1)}{also} by {_amount(got)} s in all{asked_s}"
    return line + "".join(f"; {x}" for x in _moves_said(mode, info)) + "."


def _why_short(info: _Shortened, capped: bool, rows: list[dict[str, Any]]) -> list[str]:
    """What a shorten that cut less than asked would have cut into: the spans its cuts kept
    whole, exact clips, clips at their shortest, speech when a plain row kept its seconds for it
    (else when nothing else is known)."""
    kinds = [*(k for c in info.cuts for k in c.kinds), *info.kept]
    why = list(dict.fromkeys(KEPT_WHOLE[k] for k in kinds))
    why += ["exact clips"] * any(r.get("exact") for r in rows)
    why += ["clips at their shortest"] * capped
    why += ["speech"] * (info.talk or not why)
    return why


def _moves_said(mode: str, info: _Shortened) -> list[str]:
    """The parts of a shorten's line on where its edges moved (to a pause, out of a span) and
    on the clips it pinned or removed hidden."""
    moves: dict[tuple[str, str], list[float]] = {}
    for side, c in zip(info.sides, info.cuts, strict=True):
        if mode in ("start", "end") and abs(c.t - c.asked) > amounts.RANGE_SNAP_S:
            continue  # the amount says how far the planned edit is from the one asked
        if abs(c.t - c.asked) >= 0.05:
            moves.setdefault((side, _snap_why(c)), []).append(c.t - c.asked)
    said = []
    for (side, reason), by in sorted(moves.items(), key=lambda m: -len(m[1]))[:3]:
        shown = ", ".join(f"{d:+.1f} s" for d in by[:3]) + (", ..." if len(by) > 3 else "")
        said.append(f"{len(by)} {side}{'s' * (len(by) != 1)} moved {reason} ({shown})")
    return [*said, *info.pins.said()]


def end_room(row: Mapping[str, Any], first: Mapping[str, Any], duration: float | None) -> float:
    """Seconds the end of ``row`` may still move later in a proposal: up to :data:`MAX_GROW_S`
    past the end of ``first`` (the row before the proposal, else the moment's own), never past
    its source's ``duration`` (when known). Auto-fill's lengthening
    (:mod:`cutpoint.assistant.topup`) and ``fit_to`` both stay within it."""
    room = float(first["end"]) + MAX_GROW_S - float(row["end"])
    if duration is not None:
        room = min(room, float(duration) - float(row["end"]))
    return room


@dataclass(frozen=True)
class _Given:
    """What ``fit_to`` needs of :func:`_apply` besides the rows: the moments (scores, own
    ranges), the rows before the proposal, the source durations and where a later end snaps."""

    cands: Mapping[str, dict[str, Any]]
    origin: Mapping[str, dict[str, Any]]
    durations: Mapping[str, float | None]
    snap: Snap | None


@dataclass
class _Fit:
    """One way ``fit_to`` tried over the length: its rows ``out`` and their planned length
    ``now``, the clips it removed (``gone``), the shorten it ran, how many clips it lengthened
    and by how much in all (``longer``), what the walls pinned or removed hidden, and the
    attempt it came from (``rank``: earlier, fewer clips removed, preferred)."""

    out: list[dict[str, Any]]
    now: float
    gone: list[str] = field(default_factory=list)
    run: _Run | None = None
    longer: tuple[int, float] = (0, 0.0)
    pins: _Pins = field(default_factory=lambda: _Pins())
    rank: int = 0
    kept: float = 0.0  # the moment scores of the units it keeps, in all

    def changed(self) -> bool:
        return bool(self.gone or self.run is not None or self.longer[0])


@dataclass(frozen=True)
class _Unit:
    """What ``fit_to`` may remove as one: a plain scored clip, or every piece of one tightened
    clip (``piece_of``, #1780), by the clip's moment score; ``size`` is its planned length and
    ``at`` the position of its first row."""

    ids: tuple[str, ...]
    score: float
    size: float
    at: int


class _PlanCache:
    """A :class:`Planner` that plans each list of rows once, for one ``fit_to`` op: the same
    rows (every field, in the same order) get a copy of the plan they got before. Everything
    else is the planner's own."""

    def __init__(self, planner: Planner):
        self._planner = planner
        self._plans: dict[tuple[tuple[tuple[str, str], ...], ...], dict[str, tuple[float, float]]]
        self._plans = {}

    def plan(self, rows: Sequence[dict[str, Any]]) -> dict[str, tuple[float, float]]:
        key = tuple(tuple(sorted((k, repr(v)) for k, v in r.items())) for r in rows)
        if key not in self._plans:
            self._plans[key] = dict(self._planner.plan(rows))
        return dict(self._plans[key])

    def protected(self, source: str) -> list[tuple[float, float, str]]:
        return self._planner.protected(source)

    def sounds(self, source: str) -> list[tuple[float, float, str]]:
        return self._planner.sounds(source)

    def words(self, source: str) -> list[dict[str, Any]]:
        return self._planner.words(source)

    def phrase_end(self, source: str, t: float) -> float:
        return self._planner.phrase_end(source, t)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._planner, name)


def _fit_to(
    rows: list[dict[str, Any]],
    op: dict[str, Any],
    where: str,
    planner: Planner | None,
    words: Sequence[tuple[str, float]],
    removed: list[str],
    given: _Given,
) -> tuple[list[dict[str, Any]], str, set[StickyEdge]]:
    """``(rows, line, sticky)`` after a ``fit_to`` op (see the module's docstring; the ids it
    removes join ``removed``): the user's line on it and the edges its shorten moved, sticky as
    a shorten's are."""
    seconds = _number(op, "seconds", where)
    if seconds is None or seconds < MIN_EXPORT_S:
        raise OpsError(
            f"{where}: needs seconds, the length of the whole edit (at least {MIN_EXPORT_S:g} s)"
        )
    bound = op.get("bound", "exact")
    if bound not in amounts.FIT_BOUNDS:
        raise OpsError(f"{where}: bound must be one of {', '.join(amounts.FIT_BOUNDS)}")
    if not rows:
        raise OpsError(f"{where}: the sequence is empty; add moments first")
    if planner is not None:  # the ladder and the cuts plan the same rows many times (#1884)
        planner = _PlanCache(planner)

    def total_of(rs: list[dict[str, Any]]) -> float:
        spans = amounts.edit_map(rs, planner.plan(rs) if planner is not None else None)
        return spans[-1][1] if spans else 0.0

    total = total_of(rows)
    low, high = amounts.fit_window(seconds, bound)
    if low <= total <= high:
        raise OpsError(
            f"{where}: the edit is already {_amount(total)} s, within the {_amount(seconds)} s "
            "asked"
        )
    tol = amounts.tolerance(seconds)
    aim = seconds + tol / 2 if bound == "at_least" else seconds - tol / 2
    asked = f"{_amount(seconds)} s"
    if total < low:
        return _fit_longer(rows, where, planner, given, removed, total_of, (total, aim, seconds),
                           (low, high))  # fmt: skip

    def inside(f: _Fit) -> bool:
        return low - 1e-6 <= f.now <= high + 1e-6

    def why_short(rs: list[dict[str, Any]], now: float, cut: set[StickyEdge]) -> list[str]:
        """What the rest of the fit would cut into, for its line (#1768, #1805): the dialogue
        stretches, events and speech that keep a plain clip of ``rs``, as the fit leaves them,
        from giving more (:func:`cutmenu.blocked`; the edges the fit cut, ``cut``, may move on),
        exact clips, clips at their shortest, and the edges the user set; speech when nothing
        else is known."""

        def pinned(r: Mapping[str, Any], side: str) -> bool:
            return _sticky(r, side) and (r["source"], side, round(r[side], 6)) not in cut

        stops = cutmenu.blocked(rs, planner, words, now - seconds, pinned)
        why = [KEPT_WHOLE[k] for k in KEPT_WHOLE if k in stops.kinds]
        why += ["exact clips"] * any(r.get("exact") for r in rs)
        why += ["clips at their shortest"] * stops.shortest
        set_by_user = any(r.get("sticky_start") or r.get("sticky_end") for r in rows)
        why += ["speech"] * (stops.talk or not (why or set_by_user))
        why += ["clips with edges you set"] * set_by_user
        return why

    def shorter(f: _Fit) -> list[_Fit]:
        """``f`` cut by the menus (:func:`cutmenu.shorten`, sticky edges kept): the cut in the
        window nearest the aim, else the closest that stays over it (``f`` itself without one)
        and, as a cut lands at a pause and the window can fall between two, the closest under
        it."""
        made = cutmenu.shorten(
            f.out, planner, words, (low, high), aim,
            lambda cuts, edges: _cut_at(f.out, cuts, edges, planner), _sticky,
        )  # fmt: skip
        found = [
            replace(f, out=m.out, now=m.total, run=_Run(
                m.out, m.info, "evenly", f.now - m.total, None, f.now - m.total,
                f.now - m.total, tol, False, _Each(),
            ))
            for m in made
        ]  # fmt: skip
        if landed := [x for x in found if inside(x)]:
            return [min(landed, key=lambda x: abs(x.now - aim))]
        over = min((x for x in found if x.now > high), key=lambda x: x.now, default=f)
        under = max((x for x in found if x.now < low), key=lambda x: x.now, default=None)
        return [over, *([under] if under is not None else [])]

    def grown(f: _Fit) -> _Fit:
        """``f`` under the window with its plain ends lengthened back up (:func:`_lengthened`),
        else as it is."""
        if f.now >= low - 1e-6:
            return f
        got = _lengthened(f.out, planner, given, total_of, (f.now, aim, low, high))
        if got is None or got[1] <= f.now + LENGTH_EPS:
            return f
        by = (_longer_count(f.out, got[0]), got[1] - f.now)
        return replace(f, out=got[0], now=got[1], longer=by, pins=_merge(f.pins, got[2]))

    def fits(f: _Fit) -> list[_Fit]:
        """The ways to fit ``f``: shortened when over the window, then lengthened back when
        under it."""
        return [grown(x) for x in (shorter(f) if f.now > high else [f])]

    def without(units: Sequence[_Unit], rank: int) -> _Fit:
        """``rows`` without ``units`` (in that order), each removed as a clip is, guarded."""
        out, gone, pins, kept = rows, [], _Pins(), every
        for u in units:
            trial, more = _guard_walls(out, [r for r in out if r["id"] not in u.ids], planner)
            if more.refused:
                continue
            out, gone, pins, kept = trial, [*gone, *u.ids], _merge(pins, more), kept - u.score
        return _Fit(out, total_of(out), gone, pins=pins, rank=rank, kept=kept)

    # Keep the best that fit (#1781): on a ladder of keep budgets, from shorten-only (a cut of
    # at most FIT_REMOVE_SHARE) down to the length itself, the best units are kept while they
    # fit and the rest removed; with the lowest-first removal of #1741 that makes the kept sets
    # tried, the best kept score first, each shortened or lengthened into the window: the first
    # that lands keeps the most score of any that can
    edges = planner.plan(rows) if planner is not None else None
    spans = amounts.edit_map(rows, edges)
    sizes = {r["id"]: e - s for r, (s, e) in zip(rows, spans, strict=True)}
    units = _fit_units(rows, sizes, given.cands, cutmenu.joined(rows, edges, planner))
    every = sum(u.score for u in units)
    fixed = total - sum(u.size for u in units)
    widest = high / (1 - FIT_REMOVE_SHARE)  # what a shorten of at most the share takes in
    budgets = [math.inf] if total - aim <= FIT_REMOVE_SHARE * total else []
    budgets += [widest, (widest + high) / 2, high]
    sets: dict[frozenset[str], list[_Unit]] = {}
    for budget in budgets:
        dropped = [] if budget == math.inf else _keep_best(units, fixed, budget)
        if budget != math.inf and not dropped and math.inf not in budgets:
            continue  # a cut over the share removes some: never shorten-only
        sets.setdefault(frozenset(i for u in dropped for i in u.ids), dropped)
    out, now, gone, pins = _fit_remove(rows, planner, given.cands, total_of, total, aim, seconds)
    lowest = [u for u in units if set(u.ids) <= set(gone)]
    sets.setdefault(frozenset(gone), lowest)
    # the most score kept first (the least removed), then the fewest units removed
    order = sorted(
        enumerate(sets.values(), 1), key=lambda x: (sum(u.score for u in x[1]), len(x[1]), x[0])
    )
    tried: list[_Fit] = []
    for rank, dropped in order:
        if dropped is lowest:  # #1741's removal, with the pins its guards set
            made = _Fit(out, now, gone, pins=pins, rank=rank,
                        kept=every - sum(u.score for u in lowest))  # fmt: skip
        else:
            made = without(dropped, rank)
        tried += fits(made)
        if any(inside(f) for f in tried):
            break
    best = _fit_pick(tried, inside, (seconds, low, high, bound))
    if not best.changed():
        why = why_short(rows, total, set())
        raise OpsError(
            f"{where}: fitting the edit to {asked} cuts nothing (every cut would cut into "
            f"{' or '.join(dict.fromkeys(why))}); remove clips"
        )
    run, now = best.run, best.now
    if run is not None:
        removed += run.info.removed + run.info.pins.dropped
    removed += best.gone + best.pins.dropped
    n = len({_piece_parent(rows, i) for i in best.gone})
    done = [f"removed {n} clip{'s' * (n != 1)}, keeping the best that fit"] if n else []
    if run is not None and run.info.shortened:
        k = run.info.shortened
        done.append(f"shortened {k} by {_amount(run.got)} s in all")
    if best.longer[0]:
        k = best.longer[0]
        done.append(f"lengthened {k} clip{'s' * (k != 1)} by {_amount(best.longer[1])} s in all")
    said = [*best.pins.said(), *(_moves_said("evenly", run.info) if run is not None else [])]
    tail = "".join(f"; {x}" for x in said) + "."
    sticky = run.info.sticky if run is not None else set()
    if inside(best):
        return (
            best.out,
            f"Fit the edit to {asked}: {', '.join(done)}; now {_amount(now)} s{tail}",
            sticky,
        )
    if now < low:
        line = (
            f"Fit the edit to {_amount(now)} s, of the {asked} asked ({_amount(seconds - now)} s "
            f"short: no clip has more room; add moments): {', '.join(done)}{tail}"
        )
        return best.out, line, sticky
    why = why_short(best.out, now, sticky)
    line = (
        f"Fit the edit to {_amount(now)} s, of the {asked} asked (the rest would cut into "
        f"{' or '.join(dict.fromkeys(why))}): {', '.join(done)}{tail}"
    )
    return best.out, line, sticky


def _fit_pick(
    tried: list[_Fit],
    inside: Callable[[_Fit], bool],
    window: tuple[float, float, float, str],
) -> _Fit:
    """The fit ``fit_to`` keeps of ``tried`` (``window``: the length asked, the window's low and
    high, the bound). In the window: the best kept score, then the fewest removed, then the
    earliest attempt. Else by the bound: at most, the closest at or under; at least, the closest at
    or over; about, the nearest within :data:`cutpoint.assistant.window.TOLERANCE`; exact, the closest at or
    under when it keeps :data:`FIT_UNDER_SHARE` of the length, else the nearer of that one and
    the closest over (under on a tie)."""
    seconds, low, high, bound = window
    if found := [f for f in tried if inside(f)]:
        return min(found, key=lambda f: (-f.kept, len(f.gone), f.rank))
    under = max((f for f in tried if f.now <= high), key=lambda f: f.now, default=None)
    over = min((f for f in tried if f.now > high), key=lambda f: f.now, default=None)
    if bound == "at_most":
        return under or over or tried[0]
    if bound == "at_least":
        least = min((f for f in tried if f.now >= low), key=lambda f: f.now, default=None)
        return least or under or tried[0]
    if bound == "about":
        share = ABOUT_TOLERANCE * seconds
        near = [f for f in tried if abs(f.now - seconds) <= share] or tried
        return min(near, key=lambda f: (abs(f.now - seconds), f.now > seconds))
    if under is None or over is None or under.now >= FIT_UNDER_SHARE * seconds:
        return under or over or tried[0]
    return under if seconds - under.now <= over.now - seconds else over


def _piece_parent(rows: list[dict[str, Any]], rid: str) -> str:
    """The clip a row ``rid`` of ``rows`` was tightened from (``piece_of``), else ``rid``."""
    row = next((r for r in rows if r["id"] == rid), None)
    parent = row.get("piece_of") if row is not None else None
    return parent if isinstance(parent, str) else rid


def _fit_units(
    rows: list[dict[str, Any]],
    sizes: Mapping[str, float],
    cands: Mapping[str, dict[str, Any]],
    joined: Sequence[tuple[str, ...]] = (),
) -> list[_Unit]:
    """The units of ``rows`` that ``fit_to`` may remove: each plain clip with a moment score,
    and the pieces of each tightened clip (``piece_of``) as one, by that clip's score, while
    none has a sticky edge and all are there; the clips of each group of ``joined`` (touching
    clips that share a dialogue stretch, :func:`cutmenu.joined`) as one, by the best score of
    them, while each could go on its own. Other exact clips, clips with a sticky edge, clips
    the export drops and clips without a score stay."""

    def score(cid: str) -> float | None:
        v = (cands.get(cid) or {}).get("score")
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    units: list[_Unit] = []
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        if r.get("sticky_start") or r.get("sticky_end"):
            continue
        if isinstance(r.get("piece_of"), str):  # a piece, or a part a range op cut of one
            groups.setdefault(r["piece_of"], []).append(i)
            continue
        if r.get("exact"):
            continue
        s = score(r["id"])
        if sizes[r["id"]] > 0 and s is not None:
            units.append(_Unit((r["id"],), s, sizes[r["id"]], i))
    for parent, idx in groups.items():
        s = score(parent)
        # a piece the user set an edge on (sticky) keeps the whole clip
        if s is None or len(idx) != sum(r.get("piece_of") == parent for r in rows):
            continue
        size = sum(max(0.0, sizes[rows[i]["id"]]) for i in idx)
        if size > 0:
            units.append(_Unit(tuple(rows[i]["id"] for i in idx), s, size, idx[0]))
    for group in joined:  # a shared stretch goes or stays whole: its clips as one unit
        alone = [u for u in units if len(u.ids) == 1 and u.ids[0] in group]
        units = [u for u in units if not set(u.ids) & set(group)]
        if len(alone) == len(group):
            ids = tuple(u.ids[0] for u in sorted(alone, key=lambda u: u.at))
            units.append(_Unit(ids, max(u.score for u in alone), sum(u.size for u in alone),
                               min(u.at for u in alone)))  # fmt: skip
    return units


def _keep_best(units: list[_Unit], fixed: float, budget: float) -> list[_Unit]:
    """The units to remove so the rest fit ``budget`` seconds next to ``fixed`` seconds that
    always stay: the best score first is kept, one that does not fit in the room left is
    skipped and the next tried, and never every clip (the best one stays); the removed ones,
    the lowest score first (of two as low, the later)."""
    used, dropped, kept = fixed, [], 0
    ordered = sorted(units, key=lambda u: (-u.score, u.at))
    for u in ordered:
        if used + u.size <= budget + 1e-6:
            used += u.size
            kept += 1
        else:
            dropped.append(u)
    if not kept and fixed <= 0 and ordered:
        dropped.remove(ordered[0])
    return sorted(dropped, key=lambda u: (u.score, -u.at))


def _sticky(row: Mapping[str, Any], side: str) -> bool:
    """Whether ``row``'s ``side`` is sticky: ``fit_to`` keeps it where it is."""
    return row.get(f"sticky_{side}") is True


def _cut_at(
    rows: list[dict[str, Any]],
    cuts: Mapping[tuple[int, str], amounts.Cut],
    edges: Mapping[str, tuple[float, float]] | None,
    planner: Planner | None,
) -> tuple[list[dict[str, Any]], _Shortened] | None:
    """``rows`` with the plain clip edges ``cuts`` names (by row index and side) moved to their
    cuts, as ``fit_to``'s shorten makes them (``edges``: the rows' planned edges): each sticky
    (#1488); of two cuts of a clip that meet, the one that gives more, and none if that one
    alone leaves no clip; a row the export drops stays only inside a row left, and the rows next
    to an exact one are guarded (:func:`_guard_walls`). None when a guard refuses the cut."""
    info = _Shortened()
    by_row: dict[int, dict[str, amounts.Cut]] = {}
    for (i, side), c in cuts.items():
        by_row.setdefault(i, {})[side] = c
    sizes = [e - s for s, e in amounts.edit_map(rows, edges)]
    out: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        mine = by_row.get(i, {})
        new = {**row, **{side: c.t for side, c in mine.items()}}
        if mine and too_short(new["start"], new["end"]):  # they met: the larger cut stays
            ps, pe = (edges or {}).get(row["id"], (row["start"], row["end"]))
            side = max(mine, key=lambda x: mine[x].t - ps if x == "start" else pe - mine[x].t)
            mine = {side: mine[side]}
            new = {**row, side: mine[side].t}
            if too_short(new["start"], new["end"]):
                mine, new = {}, row
        if not mine:
            out.append(row)
            continue
        for side, c in mine.items():
            new[f"sticky_{side}"] = True
            info.sticky.add((row["source"], side, round(c.t, 6)))
            info.cuts.append(c)
            info.sides.append(side)
        info.shortened += 1
        out.append(new)
    hidden = {r["id"] for r, size in zip(rows, sizes, strict=True) if size <= 0}
    left = [r for r in out if r["id"] not in hidden]
    kept = []
    for r in out:
        if r["id"] in hidden and not any(_holds(k, r) for k in left):
            info.removed.append(r["id"])
            continue
        kept.append(r)
    kept, info.pins = _guard_walls(rows, kept, planner, edges)
    return None if info.pins.refused else (kept, info)


def _removable(
    rows: list[dict[str, Any]], planner: Planner | None, cands: Mapping[str, dict[str, Any]]
) -> list[tuple[str, ...]]:
    """The ids of the clips ``fit_to`` may remove, in the order it removes them, each with the
    clips that go with it: the lowest moment score first (of two as low, the later); touching
    clips that share a dialogue stretch (:func:`cutmenu.joined`) go together, by the best score
    of them, and only when each could go on its own. Exact clips, pieces of a tightened clip,
    clips with a sticky edge, clips the export drops and clips with no moment score stay."""
    edges = planner.plan(rows) if planner is not None else None
    sizes = {r["id"]: e - s for r, (s, e) in zip(rows, amounts.edit_map(rows, edges), strict=True)}

    def scored(r: dict[str, Any]) -> bool:
        v = (cands.get(r["id"]) or {}).get("score")
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    able = [
        (i, r)
        for i, r in enumerate(rows)
        if not r.get("exact")
        and not isinstance(r.get("piece_of"), str)  # a piece goes only with its clip (#1780)
        and not r.get("sticky_start")
        and not r.get("sticky_end")
        and sizes[r["id"]] > 0
        and scored(r)
    ]
    ok = {r["id"]: (i, _score(cands.get(r["id"]))) for i, r in able}
    groups: list[tuple[str, ...]] = []
    taken: set[str] = set()
    for group in cutmenu.joined(rows, edges, planner):
        taken.update(group)
        if all(x in ok for x in group):
            groups.append(group)
    groups += [(x,) for x in ok if x not in taken]

    def order(group: tuple[str, ...]) -> tuple[float, int]:
        return max(ok[x][1] for x in group), -max(ok[x][0] for x in group)

    return sorted(groups, key=order)


def _fit_remove(
    rows: list[dict[str, Any]],
    planner: Planner | None,
    cands: Mapping[str, dict[str, Any]],
    total_of: Callable[[list[dict[str, Any]]], float],
    total: float,
    aim: float,
    seconds: float,
) -> tuple[list[dict[str, Any]], float, list[str], _Pins]:
    """``(rows, length, removed ids, pins)`` of ``fit_to`` over the length: while what is left
    to cut is more than :data:`FIT_REMOVE_SHARE` of the edit, the plain clip with the lowest
    moment score goes (:func:`_removable`), one at a time, each only while the edit stays at
    least ``seconds`` long."""
    out, now = rows, total
    gone: list[str] = []
    pins = _Pins()
    if now - aim <= FIT_REMOVE_SHARE * now:
        return out, now, gone, pins
    for ids in _removable(rows, planner, cands):
        if now - aim <= FIT_REMOVE_SHARE * now:
            break
        trial, more = _guard_walls(out, [x for x in out if x["id"] not in ids], planner)
        if more.refused:
            continue
        length = total_of(trial)
        if length < seconds - 1e-6:  # it would go under the length asked: stop removing there
            break
        out, now = trial, length
        gone.extend(ids)
        pins = _merge(pins, more)
    return out, now, gone, pins


# a lengthening tried: its rows, their length and the clips the walls pinned
_Tried = tuple[list[dict[str, Any]], float, _Pins]


def _longer_count(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> int:
    """How many clips of ``before`` end later in ``after``."""
    was = {r["id"]: r for r in before}
    return sum(r["id"] in was and r["end"] > was[r["id"]]["end"] + 1e-6 for r in after)


def _lengthened(
    rows: list[dict[str, Any]],
    planner: Planner | None,
    given: _Given,
    total_of: Callable[[list[dict[str, Any]]], float],
    lengths: tuple[float, float, float, float],
) -> _Tried | None:
    """``(rows, length, pins)`` with the ends of the plain clips of ``rows`` (not exact, no
    sticky end) moved later within their room (:func:`end_room`, never into an exact clip of
    their source after them), each snapped to the end of its phrase: one at a time, the least
    room first, each its share of what is left, until the edit (``lengths``: its length now,
    the one it aims at, and the low and high of the window, :func:`amounts.fit_window`) is in
    the window, never over its high. None when no end has room."""
    total, aim, low, high = lengths
    grow: dict[int, float] = {}
    spans = amounts.edit_map(rows, planner.plan(rows) if planner is not None else None)
    for i, r in enumerate(rows):
        if r.get("exact") or r.get("sticky_end") or spans[i][1] <= spans[i][0]:
            continue
        first = given.origin.get(r["id"]) or given.cands.get(r["id"]) or r
        room = end_room(r, first, given.durations.get(r["source"]))
        walls = [
            x["start"]
            for x in rows
            if x.get("exact") and x["source"] == r["source"] and x["start"] >= r["end"] - 1e-6
        ]
        room = min([room, *(w - r["end"] for w in walls)])
        if room > LENGTH_EPS:
            grow[i] = room
    if not grow:
        return None
    cur, now, pins = rows, total, _Pins()

    def tried(
        shift: float, r: dict[str, Any], room: float, share: float, cur: list[dict[str, Any]]
    ) -> tuple[_Tried | None, float]:
        x = min(room, max(0.0, share + shift))
        new = {**r, "end": round(r["end"] + x, 3)}
        if given.snap is not None:  # to its phrase end, within its room
            new["end"] = max(
                new["end"], min(_snapped(new, given.snap, given.durations), r["end"] + room)
            )
        out = [new if c["id"] == r["id"] else c for c in cur]
        out, more = _guard_walls(cur, out, planner, edited=frozenset((r["id"],)))
        if more.refused:
            return None, 0.0
        t = total_of(out)
        return (out, t, more), t - total_of(cur)

    # each clip in turn, the least room first, takes its share of what is left (what one clip
    # cannot take, the clips after it share); then, as a planned end can jump (to an event's
    # tail), each in turn what is still missing
    order = sorted(grow, key=lambda i: grow[i])
    for k, i in [*enumerate(order), *((len(order) - 1, i) for i in order)]:
        share = (aim - now) / (len(order) - k)
        if now >= low + amounts.FIT_SLACK_S or share <= LENGTH_EPS:
            break
        r = next((c for c in cur if c["id"] == rows[i]["id"]), None)
        if r is None:  # a hidden clip a guard removed
            continue
        room = grow[i] - (r["end"] - rows[i]["end"])  # less what this op lengthened it by
        if room <= LENGTH_EPS:
            continue
        found = amounts.settle(
            lambda shift, r=r, room=room, share=share, cur=cur: tried(shift, r, room, share, cur),
            share,
            amounts.tolerance(share),
            valid=lambda t: t is not None and t[1] <= high,
        )
        if found is not None and found[0] is not None and found[0][1] > now + LENGTH_EPS:
            cur, now, more = found[0]
            pins = _merge(pins, more)
    return cur, now, pins


def _fit_longer(
    rows: list[dict[str, Any]],
    where: str,
    planner: Planner | None,
    given: _Given,
    removed: list[str],
    total_of: Callable[[list[dict[str, Any]]], float],
    lengths: tuple[float, float, float],
    window: tuple[float, float],
) -> tuple[list[dict[str, Any]], str, set[StickyEdge]]:
    """``fit_to`` under the length (``lengths``: the edit's now, the one it aims at and the one
    asked; ``window``: :func:`amounts.fit_window`): the ends of the plain clips move later
    (:func:`_lengthened`). Their ends stay plain, as Auto-fill's. It adds no moment (Auto-fill
    does, in the chat). An error when no end can move."""
    total, aim, seconds = lengths
    low, high = window
    short = f"{_amount(seconds - total)} s short of the {_amount(seconds)} s asked"
    got = _lengthened(rows, planner, given, total_of, (total, aim, low, high))
    if got is None:
        raise OpsError(
            f"{where}: the edit is {_amount(total)} s, {short}, and no clip has room to "
            "lengthen; add moments"
        )
    out, now, pins = got
    if now <= total + LENGTH_EPS:
        raise OpsError(
            f"{where}: the edit is {_amount(total)} s, {short}, and no clip end can move later "
            "without going over it; add moments"
        )
    removed += pins.dropped
    n = _longer_count(rows, out)
    done = f"lengthened {n} clip{'s' * (n != 1)} by {_amount(now - total)} s in all"
    tail = "".join(f"; {x}" for x in pins.said()) + "."
    if now >= low - 1e-6:
        return (
            out,
            f"Fit the edit to {_amount(seconds)} s: {done}; now {_amount(now)} s{tail}",
            set(),
        )
    line = (
        f"Fit the edit to {_amount(now)} s, of the {_amount(seconds)} s asked "
        f"({_amount(seconds - now)} s short: no clip has more room; add moments): {done}{tail}"
    )
    return out, line, set()


def _positions(positions: Sequence[int]) -> str:
    """``clip 2`` or ``clips 2, 4 and 5``: edit positions for the user."""
    if len(positions) == 1:
        return f"clip {positions[0]}"
    shown = [str(p) for p in positions]
    return f"clips {', '.join(shown[:-1])} and {shown[-1]}"


def _snap_why(c: amounts.Cut) -> str:
    """Why a cut edge moved: out of the spans it fell in, to a pause, or onto a found word."""
    if c.kinds:
        return f"to keep {' and '.join(KEPT_WHOLE[k] for k in c.kinds)} whole"
    return "onto a found word" if c.exact else c.why


def _amount(t: float) -> str:
    """Seconds an op cut or kept, for the user: in tenths, without a ``.0``."""
    shown = f"{t:.1f}"
    return shown[:-2] if shown.endswith(".0") else shown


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
            case "flag":
                return OpsError(f"{who}: {info['key']} must be true or false")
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
# How change_counts names a diff change for the user (chat.js CHANGE_NAMES), where not as is
CHANGE_WORDS = {"relabelled": "renamed"}


# How change_counts names set_output's fields
OUTPUT_NAMES = {
    "vertical": "vertical",
    "captions": "captions",
    "loudnorm": "loudnorm",
    "transition": "transition",
    "smart_tail": "smart tails",
    "speech_aware": "speech-aware",
}


def output_parts(output: Mapping[str, Any] | None) -> list[str]:
    """``["vertical on", "transition fade"]`` for a set_output op's fields."""
    parts = []
    for k, v in (output or {}).items():
        if k in OUTPUT_NAMES:
            parts.append(
                f"{OUTPUT_NAMES[k]} {('on' if v else 'off') if isinstance(v, bool) else v}"
            )
    return parts


def change_counts(
    rows: list[dict[str, Any]],
    color: dict[str, Any] | None = None,
    output: Mapping[str, Any] | None = None,
) -> str:
    """``"2 added, 1 lengthened, color auto, captions on"`` for a :func:`diff`, its ``color``
    op and its ``set_output`` fields: what a proposal really changes (``"no change"`` when
    nothing)."""
    n: dict[str, int] = {}
    for row in rows:
        for c in row.get("changes", []):
            n[c] = n.get(c, 0) + 1
    parts = [f"{n[c]} {CHANGE_WORDS.get(c, c)}" for c in CHANGE_ORDER if n.get(c)]
    if color:
        parts.append(f"color {color.get('mode')}")
    parts += output_parts(output)
    return ", ".join(parts) or "no change"


def summary_gap(
    summary: str,
    rows: list[dict[str, Any]],
    color: dict[str, Any] | None = None,
    output: Mapping[str, Any] | None = None,
) -> str | None:
    """A sentence for the model when ``summary`` claims a change (extended, shortened, trimmed,
    added, removed, moved, color, an export setting) that the :func:`diff` ``rows``, ``color``
    op and ``output`` (set_output's fields) do not make; None when every claim holds. With a
    set_output op, a claim verb that goes with an export setting ("Added captions") claims no
    clip change."""
    made = {c for row in rows for c in row.get("changes", [])}
    said = _OUTPUT_CLAIM.sub(" ", summary) if output else summary
    false = [
        name for name, words, needs in _CLAIM_WORDS if words.search(said) and not made & set(needs)
    ]
    if _COLOR_WORDS.search(summary) and not color:
        false.append("color")
    if _OUTPUT_WORDS.search(summary) and not output:
        false.append("changed an export setting")
    if not false:
        return None
    return (
        f"The summary says it {', '.join(false)}, but the ops really make: "
        f"{change_counts(rows, color, output)}. Make the ops do what the summary says, or fix "
        "the summary, and propose again."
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
