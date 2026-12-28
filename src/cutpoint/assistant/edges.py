"""Where the sequence's clips start and end once exported, and where a phrase ends.

A sequence row is the user's raw range. The export moves its ends (not those of an exact row,
``"exact": true``, a word splice; not a sticky edge, ``"sticky_start"`` / ``"sticky_end"``
true, one the user dragged; none of a row with ``"smart_tail"`` and ``"speech_aware"`` false,
#1467): the smart tail lets a
clip finish a sentence or a reaction and the speech-aware pass moves cuts that fall mid-word
(:func:`cutpoint.clips.plan_edges`, the planning step of ``cutpoint clips``), never further
into an exact row of the same source than the row's own edges already are. :class:`EdgePlanner`
runs that step for a sequence so that the page's preview and totals, and the lengths the model
sees, are those of the export. It reads cached analysis data and writes nothing but the source
cache folders' used marks (:func:`cutpoint.cache.source_dir`). Planning is
cached per project, so asking again for the same rows costs nothing (a kept plan is
keyed by every file it reads, #1390); ``highlights.json`` and
the events of ``events.json`` are kept parsed while the files are unchanged (#1085 A759).

:meth:`EdgePlanner.phrase_end` is the hook ``ops.apply_ops`` takes (``snap``): a trim that
lengthens a clip ends it where the phrase it lands in ends. :meth:`EdgePlanner.protected` gives the
stretches a range op's cut stays out of (``ops.apply_ops``'s ``planner``).
"""

from __future__ import annotations

import bisect
import logging
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from cutpoint import cache, paths, sources
from cutpoint.ad_mark import ad_bounds, ad_rows_by_id
from cutpoint.boundaries import SpeechSettings, speech_map_stamps
from cutpoint.clips import EXACT_KEYS, plan_edges
from cutpoint.config import remap_source
from cutpoint.events import eventtypes
from cutpoint.events.audio_events import REACTION_GROUPS
from cutpoint.events.dialogue import Line, lines_from_segments
from cutpoint.events.report import is_dialogue
from cutpoint.events.tails import EventTailSettings, group_events, is_payoff, payoff_span
from cutpoint.ffmpeg_utils import probe
from cutpoint.planning import Padding, PlanMemo, source_inputs
from cutpoint.projectfiles import EVENTS_JSON, HIGHLIGHTS
from cutpoint.segments import moment_id, own_padding
from cutpoint.styles import STYLES, analysis_style, style_name
from cutpoint.tail import TailSettings
from cutpoint.transcribe import is_laugh_marker, is_silence_marker
from cutpoint.utils import file_stamp

logger = logging.getLogger(__name__)

MAX_CACHED = 64  # planned sequences kept per project
# one-row plans kept per project, apart from the sequences: the AI Chat plans each moment it
# shows alone (#1391): up to context.budget's 200 listed, and session.MAX_ROUNDS + 1 rounds of
# find_moments' context.MAX_FOUND (20) and look_for's few, about 380 a turn; with room to spare,
# so they push neither the sequences' plans out of MAX_CACHED nor each other out turn after turn
MAX_ALONE = 512
_SPEECH = SpeechSettings()  # the pass's built-in gaps and breath

Edges = dict[str, tuple[float, float]]  # row id -> exported (start, end), source seconds
Span = tuple[float, float, str]  # (start, end, kind) in source seconds, see EdgePlanner.protected
Reasons = dict[str, str]  # row id -> why its exported range differs from the raw one


@dataclass(frozen=True)
class ExportOptions:
    """The export settings besides Smart tails and Speech-aware cuts that move a clip's ends
    (``None``: the style's or the CLI's default). ``event_tails``: True on, False off, None auto."""

    event_tails: bool | None = None
    event_window: float | None = None
    tail_min: float | None = None
    tail_max: float | None = None
    speech_max_extend: float | None = None
    speech_max_lead: float | None = None
    extend_start: float | None = None
    extend_end: float | None = None


_EVENT_TAILS = {"auto": None, "on": True, "off": False}  # the page's choice -> event_tails


@dataclass(frozen=True)
class Timing:
    """The export settings a plan of the sequence follows: the page's Smart tails, Speech-aware
    cuts and Cut Timing fields (``options``). The defaults are the export's: both on."""

    smart_tail: bool = True
    speech_aware: bool = True
    options: ExportOptions = ExportOptions()

    def to_json(self) -> dict[str, Any]:
        """The settings as the page sends them: ``smart_tail``, ``speech_aware``, ``event_tails``
        (``auto``, ``on`` or ``off``) and the seconds that are set."""
        opts = self.options
        tails = {v: k for k, v in _EVENT_TAILS.items()}[opts.event_tails]
        seconds = {
            k: getattr(opts, k)
            for k in ExportOptions.__dataclass_fields__
            if k != "event_tails" and getattr(opts, k) is not None
        }
        return {
            "smart_tail": self.smart_tail,
            "speech_aware": self.speech_aware,
            "event_tails": tails,
            **seconds,
        }

    def with_output(self, output: Mapping[str, Any]) -> Timing:
        """These settings after a set_output op's ``smart_tail`` / ``speech_aware`` (#1385), as
        the page then sends them: a toggle turned off takes the fields the Export panel turns
        off with it (Smart tails: Tail min and max, Event tails and Event window; Speech-aware
        cuts: their caps), so the page leaves them out (``planTiming``). A toggle already off
        keeps its fields as sent: the page sends Event tails with Smart tails off in auto picks."""
        smart = output.get("smart_tail")
        speech = output.get("speech_aware")
        given = [v for v in (smart, speech) if isinstance(v, bool)]
        if given:  # the page's one Smart edges box (#1467): either sets both, off when either is
            smart = speech = all(given)
        opts = self.options
        if smart is False and self.smart_tail:  # already off: the page sends what it has
            opts = replace(opts, tail_min=None, tail_max=None, event_tails=None, event_window=None)
        if speech is False and self.speech_aware:
            opts = replace(opts, speech_max_extend=None, speech_max_lead=None)
        return Timing(
            smart_tail=smart if isinstance(smart, bool) else self.smart_tail,
            speech_aware=speech if isinstance(speech, bool) else self.speech_aware,
            options=opts,
        )

    @classmethod
    def from_json(cls, data: Any) -> Timing:
        """:meth:`to_json`'s settings back; a missing or unreadable one is its default (a
        proposal saved before #1385 has none: it was planned with the defaults)."""
        d = data if isinstance(data, dict) else {}
        tails = d.get("event_tails")
        seconds = {
            k: float(v)
            for k in ExportOptions.__dataclass_fields__
            if k != "event_tails"
            and isinstance(v := d.get(k), int | float)
            and not isinstance(v, bool)
        }
        return cls(
            smart_tail=d.get("smart_tail") is not False,
            speech_aware=d.get("speech_aware") is not False,
            options=ExportOptions(
                event_tails=_EVENT_TAILS.get(tails) if isinstance(tails, str) else None,
                **seconds,
            ),
        )


def _language(hl: dict[str, Any]) -> str | None:
    """The transcript language a plan reads: highlights.json's ``settings.language``."""
    settings = st if isinstance(st := hl.get("settings"), dict) else {}
    return settings.get("language")


def _reason(plan: Any) -> str | None:
    """Why ``plan`` (a :class:`cutpoint.clips.ClipPlan`) leaves the raw range, or None."""
    tail = getattr(plan, "tail", None)
    why = []
    if tail is not None and str(tail.reason).startswith("event payoff"):
        why.append("event tail")
    elif tail is not None and tail.extension > 0.0005:
        why.append("smart tail")
    speech = getattr(plan, "speech", None) or {}
    if any((speech.get(side) or {}).get("moved") for side in ("start", "end")):
        why.append("speech-aware")
    if speech.get("sticky_overlap"):  # two dragged edges overlap: split in between (#1467)
        why.append("dragged edges overlap")
    applied = (getattr(plan, "pad_rec", None) or {}).get("applied") or {}
    if applied.get("start", 0) > 0.0005 or applied.get("end", 0) > 0.0005:
        why.append("extend")
    return ", ".join(why) or None


class EdgePlanner:
    """Exported in/out points of sequence rows, and phrase ends, for one project folder.

    ``resolve``: the file read for a recorded source path (``source_remap``).
    """

    timing = Timing()  # what plan() follows unless told otherwise; timed() gives another

    def __init__(self, project: Path, resolve: Callable[[str], Path] = remap_source) -> None:
        self.project = project
        self.resolve = resolve
        self._lock = threading.Lock()
        self._plans: OrderedDict[tuple[Any, ...], tuple[Edges, Reasons, set[str]]]
        self._plans = OrderedDict()
        self._alone: OrderedDict[tuple[Any, ...], tuple[Edges, Reasons, set[str]]]
        self._alone = OrderedDict()
        # source -> its _version when its last probe failed: a record only (every plan probes
        # again); its WARNING is logged once per version. Used under _lock only
        self._unreadable: dict[str, tuple[str, int, int]] = {}
        # one entry per source file each: (_key, its phrase chains or words), replaced when the
        # transcript changes (sources.source_words reads the files each time; nothing else
        # caches them)
        self._chains: dict[str, tuple[tuple[Any, ...], list[tuple[float, float]]]] = {}
        self._words: dict[str, tuple[tuple[Any, ...], list[dict[str, Any]]]] = {}
        self._lines: dict[str, tuple[tuple[Any, ...], list[Line]]] = {}
        self._marks: dict[str, tuple[tuple[Any, ...], list[Span]]] = {}
        # the analysis files as last parsed, by name: (file_stamp, parsed JSON), and the events
        # grouped for the export (tails.load_events) with the event types they were grouped by;
        # used under _lock only
        self._files: dict[str, tuple[tuple[int, int, int], Any]] = {}
        self._grouped: tuple[tuple[int, int, int], Any, dict[str, list[dict[str, Any]]]] | None
        self._grouped = None
        # the per-row tails and per-source speech maps of earlier plans, keyed by every input
        # they read (cutpoint.planning.PlanMemo); used under _lock only
        self._memo = PlanMemo()
        # per thread, while steady() holds: the analysis files as _analysis read them, the
        # stamps _inputs read, by (source, language), and those of user style files, by name
        self._steady = threading.local()

    # -- exported edges ----------------------------------------------------------------
    def _stamp(self) -> tuple[int, ...]:
        """What the plan depends on besides the rows: the analysis files' modification times."""
        out = []
        for name in (HIGHLIGHTS, EVENTS_JSON):
            try:
                out.append((self.project / name).stat().st_mtime_ns)
            except OSError:
                out.append(0)
        return tuple(out)

    def plan(
        self,
        rows: Sequence[dict[str, Any]],
        *,
        smart_tail: bool = True,
        speech_aware: bool = True,
        options: ExportOptions | None = None,
    ) -> Edges:
        """``{id: (start, end)}`` of ``rows`` as ``clips`` exports them with smart tails and
        speech-aware cuts on (``smart_tail`` / ``speech_aware`` False turn one off for every
        row; a row's own False does so for it, and its ``sticky_start`` / ``sticky_end`` keep
        that edge where it is, #1467; ``options``: the other export settings). A row
        that cannot be planned (a source that cannot be read) keeps its raw range; so do all of
        them if planning fails. Only a plan that worked is kept for the next ask."""
        return self.explain(
            rows, smart_tail=smart_tail, speech_aware=speech_aware, options=options
        )[0]

    def explain(
        self,
        rows: Sequence[dict[str, Any]],
        *,
        smart_tail: bool = True,
        speech_aware: bool = True,
        options: ExportOptions | None = None,
    ) -> tuple[Edges, Reasons]:
        """:meth:`plan` and, for each row whose range changed, why (``event tail``,
        ``smart tail``, ``speech-aware``, ``extend``; several joined by ``, ``)."""
        return self.explain_cut(
            rows, smart_tail=smart_tail, speech_aware=speech_aware, options=options
        )[:2]

    def explain_cut(
        self,
        rows: Sequence[dict[str, Any]],
        *,
        smart_tail: bool = True,
        speech_aware: bool = True,
        options: ExportOptions | None = None,
    ) -> tuple[Edges, Reasons, set[str]]:
        """:meth:`explain` and the ids of the rows planned shorter than saved to leave an ad
        out (#1862), kept with the plan; for the page's mark, never shown to the model."""
        raw = {r["id"]: (float(r["start"]), float(r["end"])) for r in rows}
        if not rows:
            return {}, {}, set()
        opts = options or ExportOptions()
        ranges = tuple(
            (
                r["id"],
                r["source"],
                raw[r["id"]],
                r.get("smart_tail"),
                r.get("speech_aware"),
                r.get("sticky_start"),
                r.get("sticky_end"),
                r.get("exact"),
            )
            for r in rows
        )
        kept, cap = (self._alone, MAX_ALONE) if len(rows) == 1 else (self._plans, MAX_CACHED)
        with self._lock:
            try:
                stamp, hl, grouped = self._analysis()
                key = (
                    smart_tail,
                    speech_aware,
                    opts,
                    stamp,
                    self._inputs(rows, hl, grouped),
                    ranges,
                )
                if key in kept:
                    kept.move_to_end(key)
                    edges, reasons, cut = kept[key]
                    return dict(edges), dict(reasons), set(cut)
                planned, reasons, whole, dropped, cut = self._plan(
                    rows, smart_tail, speech_aware, opts, hl, grouped
                )
            except Exception as err:  # noqa: BLE001  the chat and preview go on with raw ranges
                logger.warning("could not plan the exported edges (%s); using the raw ones", err)
                return dict(raw), {}, set()
            out = {**raw, **planned}
            for rid in dropped:  # the export leaves a clip inside a longer one out
                out[rid] = (raw[rid][0], raw[rid][0])
                reasons.setdefault(rid, "inside another clip")  # or beside a fixed edge
            if whole:  # a source that could not be read may be back at the next ask
                kept[key] = (out, reasons, cut)
                while len(kept) > cap:
                    kept.popitem(last=False)
            return dict(out), dict(reasons), set(cut)

    @contextmanager
    def steady(self) -> Iterator[None]:
        """Within it, this thread's plans read the files they are keyed by once (#1769).

        A plan's key holds the stamps of every file it reads per source (:meth:`_inputs`,
        #1390); reading them (a stat of each file, and the cache folder made or marked used)
        is most of a plan's cost when the plan is kept, and one shorten or fit_to plans the
        sequence hundreds of times. An op runs within one hold (``ops._apply``): its first
        plan stamps the sources and reads the analysis files (highlights.json, events.json and
        the HUD presets their event types come from, :meth:`_analysis`), the rest reuse them.
        So a file that changes during the op is seen by the next op, not the rest of this one
        (the rows are still read on every plan). A plan made in a hold is kept under the
        stamps the hold read: once it ends, a changed file gives a new key, so the plan is made
        again. Holds nest (the outer one counts) and are per thread: another thread's plans
        stamp as before."""
        local = self._steady
        if getattr(local, "inputs", None) is not None:
            yield
            return
        local.inputs, local.styles, local.analysis = {}, {}, None
        try:
            yield
        finally:
            local.inputs = local.styles = local.analysis = None

    def _analysis(
        self,
    ) -> tuple[tuple[int, ...], dict[str, Any], dict[str, list[dict[str, Any]]] | None]:
        """``(stamp, highlights, grouped events)`` a plan is keyed by and reads
        (:meth:`_stamp`, :meth:`_highlights`, :meth:`_events`); within :meth:`steady`, read
        once per hold (resolving the events' types reads every HUD preset). Under ``_lock``."""
        local = self._steady
        if (held := getattr(local, "analysis", None)) is not None:
            return held
        stamp = self._stamp()  # before the files are read: a rewrite in between misses
        out = (stamp, self._highlights(), self._events())
        if getattr(local, "inputs", None) is not None:  # in a hold
            local.analysis = out
        return out

    def timed(self, timing: Timing) -> TimedPlanner:
        """This planner planning with ``timing`` (the page's settings); it shares the caches,
        whose keys hold the settings."""
        return TimedPlanner(self, timing)

    def unreadable(self, source: str) -> bool:
        """Whether the last probe of ``source`` failed and the file is unchanged since
        (:meth:`_version`); a plan probes it again all the same."""
        with self._lock:
            failed = self._unreadable.get(source)
            return failed is not None and failed == self._version(source)

    def _inputs(
        self,
        rows: Sequence[dict[str, Any]],
        hl: dict[str, Any],
        grouped: dict[str, list[dict[str, Any]]] | None,
    ) -> tuple[Any, ...]:
        """What a plan of ``rows`` reads besides the rows, flags, options and the analysis
        files' stamps (#1390), per source: the file and its cached audio, read errors and
        transcript of the plan's language (:func:`cutpoint.planning.source_inputs`), the voice
        grid and telemetry (:func:`cutpoint.boundaries.speech_map_stamps`) and the digest of
        its events as grouped by their event types (HUD presets); and the file of a user style
        the analysis recorded (its smart-tail and speech settings). Under ``_lock``."""
        language = _language(hl)
        held = getattr(self._steady, "inputs", None)  # steady(): stamped once per op
        per_source = []
        for src in sorted({r["source"] for r in rows}):
            if held is not None and (src, language) in held:
                path, files = held[src, language]
            else:
                path = self.resolve(src)
                try:
                    files = (source_inputs(path, language), speech_map_stamps(path))
                except OSError:  # no cache folder for a missing file: a plan probes it again
                    files = None
                if held is not None and files is not None:  # a failed read is never held
                    held[src, language] = (path, files)
            per_source.append(
                (
                    src,
                    str(path),
                    files,
                    self._memo.events_digest(grouped, str(Path(src))) if grouped else None,
                )
            )
        name = hl.get("style")
        style = None
        if isinstance(name, str) and name and name not in STYLES:  # a user style's file
            styles = getattr(self._steady, "styles", None)
            if styles is not None and name in styles:
                style = styles[name]
            else:
                style = file_stamp(paths.styles_dir() / f"{name}.json")
                if styles is not None:
                    styles[name] = style
        return (tuple(per_source), style)

    def _version(self, source: str) -> tuple[str, int, int]:
        """``(resolved path, mtime_ns, size)`` of ``source``; zeros when it cannot be read."""
        path = self.resolve(source)
        try:
            stamp = path.stat()
            return (str(path), stamp.st_mtime_ns, stamp.st_size)
        except OSError:
            return (str(path), 0, 0)

    def _load(self, name: str) -> Any:
        """``<project>/<name>`` parsed (:func:`cutpoint.cache.load_json`), from memory while the
        file is the one parsed last (same stamp before and after that read); a file held by
        :func:`cutpoint.cache.hold_outputs` is always read. Under ``_lock``."""
        path = self.project / name
        if cache.is_held(path):
            self._files.pop(name, None)
            return cache.load_json(path)
        before = file_stamp(path)
        held = self._files.get(name)
        if held is not None and before is not None and held[0] == before:
            return held[1]
        data = cache.load_json(path)
        if before is not None and file_stamp(path) == before:  # not replaced while it was read
            self._files[name] = (before, data)
        else:
            self._files.pop(name, None)
        return data

    def _highlights(self) -> dict[str, Any]:
        """highlights.json parsed (``{}`` without one). Under ``_lock``."""
        hl = self._load(HIGHLIGHTS)
        return hl if isinstance(hl, dict) else {}

    def _events(self) -> dict[str, list[dict[str, Any]]] | None:
        """:func:`cutpoint.events.tails.load_events` of the project: grouped again only when
        events.json or the event types its sources resolve to (their HUD presets) changed.
        Under ``_lock``."""
        data = self._load(EVENTS_JSON)
        if not data:
            return None
        types = eventtypes.resolve(self.project, data)  # reads the presets each time: cheap
        stamp = self._files.get(EVENTS_JSON, (None,))[0]
        held = self._grouped
        if held is not None and stamp is not None and held[0] == stamp and held[1] == types:
            return held[2]
        grouped = group_events(data, types)
        self._grouped = (stamp, types, grouped) if stamp is not None else None
        return grouped

    def _plan(
        self,
        rows: Sequence[dict[str, Any]],
        smart_tail: bool,
        speech_aware: bool,
        opts: ExportOptions,
        hl: dict[str, Any],
        grouped: dict[str, list[dict[str, Any]]] | None,
    ) -> tuple[Edges, Reasons, bool, set[str], set[str]]:
        """``(edges, reasons, whole, dropped, cut)``: the planned rows (those of the sources
        that can be read), why each moved, whether every source could be read, the ids the
        export leaves out (inside a longer clip) and those planned shorter for an ad. ``hl``:
        highlights.json (:meth:`_highlights`) and ``grouped`` its events (:meth:`_events`), as
        the plan's key was made from."""
        try:  # a deleted user style degrades to its recorded base; none recorded: auto's
            style = analysis_style(hl)
        except ValueError as err:  # a deleted user style in an old file with no base
            style = STYLES[style_name({})]
            logger.warning("%s; planning the edges as %r", err, style.name)
        # the speech pass reads the events whatever the event tails are (they keep a clip's
        # ends off an event); grouped once, so a plan neither reads nor groups them again
        events = grouped if opts.event_tails is not False else None
        off = {"smart_tail": False} if not smart_tail else {}
        off |= {"speech_aware": False} if not speech_aware else {}
        # the rows of ad-trimmed moments, mapped once per parsed highlights.json: no file read
        held = getattr(self, "_ad_rows", None)
        if held is None or held[0] is not hl:
            held = self._ad_rows = (hl, ad_rows_by_id(hl.get("candidates") or [], moment_id))
        bounds = {r["id"]: ad_bounds(r, held[1]) for r in rows}
        moments = [
            {
                "id": r["id"],
                "source": r["source"],
                "start": float(r["start"]),
                "end": float(r["end"]),
                "label": str(r.get("label", "segment")),
                **{k: r[k] for k in ("smart_tail", "speech_aware") if r.get(k) is False},
                # an edge the user dragged stays where it is (#1467)
                **{k: True for k in ("sticky_start", "sticky_end") if r.get(k) is True},
                **own_padding(r),  # its own smart edges off: no padding either
                **off,
                # cut at its own edges; plain rows stop at it (clips.is_exact)
                **({"exact": True, **EXACT_KEYS} if r.get("exact") is True else {}),
                # held out of its ad, as clips --sequence and the workspace export (#1862)
                **{k: v for k, v in bounds[r["id"]].items() if k != "ad_cut"},
            }
            for r in rows
        ]
        io_paths = {s: self.resolve(s) for s in {m["source"] for m in moments}}
        infos = {}
        for src, path in io_paths.items():
            try:
                infos[src] = probe(path)
                self._unreadable.pop(src, None)
            except Exception as err:  # noqa: BLE001  its rows keep their raw ranges
                version = self._version(src)
                if self._unreadable.get(src) != version:  # logged once per version
                    logger.warning(
                        "could not read %s (%s); its clips keep their raw ranges", src, err
                    )
                self._unreadable[src] = version
        moments = [m for m in moments if m["source"] in infos]
        if not moments:
            return {}, {}, False, set(), set()
        padding = Padding.from_args(None, opts.extend_start, opts.extend_end)
        left_out: dict[str, str] = {}  # why a row is left out beside a fixed edge (#1467)
        plans = plan_edges(
            moments,
            self.project,
            io_paths={s: p for s, p in io_paths.items() if s in infos},
            infos=infos,
            tail=TailSettings.from_style(
                style, enabled=True, tail_min=opts.tail_min, tail_max=opts.tail_max
            ),
            events=events,
            event_settings=EventTailSettings(
                enabled=events is not None,
                window=(
                    opts.event_window
                    if opts.event_window is not None
                    else EventTailSettings.window  # the default
                ),
            ),
            speech=SpeechSettings.from_style(
                style,
                # off as the export's --no-speech-aware: no pass, so rows off only through it
                # are not held fixed against each other (planning.speech_pass)
                enabled=speech_aware,
                max_extend=opts.speech_max_extend,
                max_lead=opts.speech_max_lead,
            ),
            padding=padding if padding.active else None,
            language=_language(hl),
            memo=self._memo,
            speech_events=grouped or {},
            left_out=left_out,
        )
        planned = {p.entry["id"]: (round(p.start, 3), round(p.end, 3)) for p in plans}
        reasons = {
            p.entry["id"]: why
            for p in plans
            if (why := _reason(p))
            and (round(p.start, 3), round(p.end, 3))
            != (float(p.entry["start"]), float(p.entry["end"]))
        } | left_out
        dropped = {m["id"] for m in moments} - {p.entry["id"] for p in plans}
        # rows planned shorter than saved to leave an ad out (#1862), for the page's mark only
        cut = {
            r["id"]
            for r in rows
            if bounds[r["id"]].get("ad_cut")
            and planned.get(r["id"], (float(r["start"]), float(r["end"])))
            != (float(r["start"]), float(r["end"]))
        }
        return planned, reasons, len(infos) == len(io_paths), dropped, cut

    def events(self, source: str) -> list[dict[str, Any]]:
        """The events of ``source`` as the export groups them (``_payoff`` / ``_tail_s`` of a
        preset event type included), in time order; [] without events.json."""
        with self._lock:
            grouped = self._events() or {}
        return list(grouped.get(str(Path(source)), []))

    def sounds(self, source: str) -> list[Span]:
        """What was heard, so is not silence, in ``source`` when a cut looks for pauses
        (#1721): the laughter, cheering and screams the analysis found (events.json, any
        confidence) and the non-speech markers the transcript took out of the words
        (``[Music]``, ``(laughs)``); ``(start, end, "sound")``, sorted."""
        heard = [
            (float(e["start"]), max(float(e["start"]), float(e.get("end") or e["start"])), "sound")
            for e in self.events(source)
            if e.get("kind") == "audio" and e.get("label") in REACTION_GROUPS
        ]
        return sorted(heard + self._marker_spans(source))

    def _marker_spans(self, source: str) -> list[Span]:
        """The transcript markers of ``source`` in absolute time (every part shifted by its
        offset); [] without a transcript. Held while the cached transcripts stay as they are."""
        try:
            key = self._key(source)
            held = self._marks.get(key[0])
            if held is None or held[0] != key:
                # heard: kept by the filter, any laughter, or a run of the same tag (a repeat);
                # a silence tag never, a tag only a score dropped (hallucinated) not
                spans: list[Span] = [
                    (float(m["start"]), max(float(m["start"]), float(m["end"])), "sound")
                    for m in sources.source_markers(self.resolve(source), key[1])
                    if not is_silence_marker(m["text"])
                    and (m["dropped"] in (None, "repeat") or is_laugh_marker(m["text"]))
                ]
                held = self._marks[key[0]] = (key, spans)
            return list(held[1])
        except Exception as err:  # noqa: BLE001  no readable transcript: no markers
            logger.debug("no markers for %s: %s", source, err)
            return []

    def protected(self, source: str) -> list[Span]:
        """The stretches of ``source`` a cut must not fall in, sorted: ``utterance`` (speech
        that runs on, :meth:`_phrases`), ``dialogue`` (a talk stretch the dialogue reader
        marked) and ``event`` (a payoff event and the reaction the export's event tail keeps
        after it, :func:`cutpoint.events.tails.payoff_span`)."""
        try:
            spans: list[Span] = [(s, e, "utterance") for s, e in self._phrases(source)]
        except Exception as err:  # noqa: BLE001  no words: no utterances to keep whole
            logger.debug("no utterances for %s: %s", source, err)
            spans = []
        settings = EventTailSettings()
        for e in self.events(source):
            start = float(e["start"])
            if is_dialogue(e):
                spans.append((start, max(start, float(e.get("end") or start)), "dialogue"))
            elif is_payoff(e, settings):
                spans.append((start, float(payoff_span(e, settings)[1]), "event"))
        return sorted(spans)

    # -- words and phrase ends ---------------------------------------------------------
    def _key(self, source: str) -> tuple[Any, ...]:
        """What the words of ``source`` depend on: its file, the project's language and the
        cached transcripts."""
        path = self.resolve(source)
        language = sources.project_language(self.project)
        transcripts = [
            sources.transcript_stamp(part.cdir, language) for part in sources.parts(path)
        ]
        return (str(path), language, tuple(transcripts))

    def words(self, source: str) -> list[dict[str, Any]]:
        """The cached transcript words of ``source`` (``word``, ``start``, ``end`` in source
        seconds, in time order), as analysis wrote them; [] without a transcript. Nothing is
        transcribed."""
        key = self._key(source)
        held = self._words.get(key[0])
        if held is None or held[0] != key:
            held = (key, sources.source_words(self.resolve(source), key[1]) or [])
            self._words[key[0]] = held
        return held[1]

    def lines(self, source: str) -> list[Line]:
        """The cached transcript lines of ``source`` (``(start, end, text)`` in source seconds),
        as analysis wrote them; [] without a transcript. Nothing is transcribed."""
        key = self._key(source)
        held = self._lines.get(key[0])
        if held is None or held[0] != key:
            segments = sources.source_segments(self.resolve(source), key[1]) or []
            held = (key, lines_from_segments(segments))
            self._lines[key[0]] = held
        return held[1]

    def _phrases(self, source: str) -> list[tuple[float, float]]:
        """The stretches of ``source`` where speech runs on (words closer than
        ``chain_gap``), as ``(start, end)``; [] without a transcript."""
        key = self._key(source)
        held = self._chains.get(key[0])
        if held is None or held[0] != key:
            words = self.words(source)
            chains: list[tuple[float, float]] = []
            for w in words:
                start, end = float(w["start"]), float(w["end"])
                if chains and start - chains[-1][1] < _SPEECH.chain_gap:
                    chains[-1] = (chains[-1][0], max(chains[-1][1], end))
                else:
                    chains.append((start, end))
            held = self._chains[key[0]] = (key, chains)
        return held[1]

    def phrase_end(self, source: str, t: float) -> float:
        """Where the phrase spoken at ``t`` of ``source`` ends (its last word and a breath);
        ``t`` itself when no speech runs there."""
        try:
            chains = self._phrases(source)
        except Exception as err:  # noqa: BLE001  no words: the end stays where it was asked
            logger.debug("no phrase end for %s: %s", source, err)
            return t
        i = bisect.bisect_right(chains, (t, float("inf"))) - 1
        if i < 0 or not chains[i][0] <= t < chains[i][1]:
            return t
        end = chains[i][1] + _SPEECH.breath
        if i + 1 < len(chains):
            end = min(end, chains[i + 1][0] - 0.05)
        if end - t > _SPEECH.max_extend:  # speech runs on: a cut here is not a phrase end
            return t
        return max(end, t)


class TimedPlanner:
    """An :class:`EdgePlanner` whose :meth:`plan` and :meth:`explain` follow ``timing``; the
    rest (the words, phrase ends and the stretches a cut stays out of) does not depend on it."""

    def __init__(self, base: EdgePlanner, timing: Timing) -> None:
        self.base, self.timing = base, timing
        self.protected = base.protected
        self.sounds = base.sounds
        self.words = base.words
        self.phrase_end = base.phrase_end
        self.unreadable = base.unreadable
        self.events = base.events
        self.steady = base.steady

    def plan(self, rows: Sequence[dict[str, Any]]) -> Edges:
        return self.explain(rows)[0]

    def timed(self, timing: Timing) -> TimedPlanner:
        """The base planner planning with ``timing`` instead."""
        return TimedPlanner(self.base, timing)

    def explain(self, rows: Sequence[dict[str, Any]]) -> tuple[Edges, Reasons]:
        return self.explain_cut(rows)[:2]

    def explain_cut(self, rows: Sequence[dict[str, Any]]) -> tuple[Edges, Reasons, set[str]]:
        t = self.timing
        return self.base.explain_cut(
            rows, smart_tail=t.smart_tail, speech_aware=t.speech_aware, options=t.options
        )


def length(rows: Sequence[dict[str, Any]], edges: Edges | None = None) -> float:
    """Seconds the ``rows`` last: at their exported ``edges`` where given, else raw."""
    total = 0.0
    for r in rows:
        start, end = (edges or {}).get(r["id"], (r["start"], r["end"]))
        total += end - start
    return total
