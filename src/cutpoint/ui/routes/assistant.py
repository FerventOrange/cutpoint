"""The AI Chat routes of ``cutpoint ui``: turns, proposals and history."""

from __future__ import annotations

import contextlib
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, Request, Response

from cutpoint import selfcheck
from cutpoint.assistant import context as ai_context
from cutpoint.assistant import edges as ai_edges
from cutpoint.assistant import intent_reader as ai_intent_reader
from cutpoint.assistant import lookfor as ai_lookfor
from cutpoint.assistant import ops as ai_ops
from cutpoint.assistant import providers as ai_providers
from cutpoint.assistant import session as ai_session
from cutpoint.assistant import store as ai_store
from cutpoint.assistant import watch as ai_watch
from cutpoint.config import (
    COLOR_MODES,
    load_config_data,
    remap_source,
    ui_labels_on,
    update_section,
    vision_assistant_settings,
)
from cutpoint.events.dialogue import Line
from cutpoint.pano import project as pano_project
from cutpoint.projectfiles import EVENTS_JSON, TRANSCRIPT
from cutpoint.ui import labels
from cutpoint.ui.analysis import ProjectStyle, _color_after, _color_state, _flag, _seconds
from cutpoint.ui.common import EVENT_TAILS, MAX_EXTEND_S, MAX_TIMING_S, REVERT, UI_DIR, bad, logger
from cutpoint.ui.files import _highlights, _inside, _load, _own, _ui_folder, read_meta
from cutpoint.ui.projects import chat_files, project_dir, validate_segments
from cutpoint.ui.ranking import RankingHook, ranking_key
from cutpoint.ui.routes.shared import assistant_revert, assistant_state, proxy_error
from cutpoint.ui.settings import consent_view


# -- assistant (#346) --------------------------------------------------------------
# A chat turn only proposes sequence edits: the page applies one to its working sequence and
# reports it here for the history. Nothing below writes review.json or highlights.json; GET
# routes only read. A ranking it previews is saved only by the apply route above, which the
# page sends when the user clicks to use it.
def assistant_provider() -> ai_providers.Provider:
    try:
        return ai_providers.make()
    except (ValueError, TypeError) as err:  # a bad Ollama port, an invalid config.json
        raise bad(str(err), 409) from err


def vision_provider() -> ai_providers.Provider:
    try:
        return ai_providers.make_vision(vision_assistant_settings())
    except (ValueError, TypeError) as err:  # a bad Ollama port, an invalid config.json
        raise bad(str(err), 409) from err


def assistant_save(p: Path, name: str) -> None:
    """Check ``ui/assistant/<name>`` may be written and create its folder."""
    _own(p, f"{ai_store.FOLDER}/{name}")
    _ui_folder(p, "assistant")


def frames_state(p: Path, provider: ai_providers.Provider) -> dict[str, Any]:
    """Whether video frames of ``p`` may go to ``provider`` (:func:`ai_watch.frames_view`);
    an unreadable config.json allows none."""
    try:
        data = load_config_data()
    except ValueError:
        data = {}
    return ai_watch.frames_view(provider, p, data)


def frames_given(p: Path) -> tuple[str, ...]:
    try:
        return ai_watch.frames_consent(load_config_data(), p)
    except ValueError:  # config.json became unreadable: no frames go out
        return ()


# what a refused Apply calls the export settings a plan follows (_timing), as the page names them
TIMING_NAMES = "the timing settings (Smart tails, Speech-aware cuts or Cut Timing)"

owned = APIRouter()
owned_revert = APIRouter()


def _output_state(raw: Any) -> dict[str, Any] | None:
    """The page's export settings that set_output sets (:data:`ai_ops.OUTPUT_FIELDS`), as it
    sends them with an Apply or a revert (``output``): the fields with a value they can have;
    None when it sent none (an older page) or nothing usable."""
    if not isinstance(raw, dict):
        return None
    out = {
        k: raw[k]
        for k, values in ai_ops.OUTPUT_FIELDS.items()
        if k in raw and any(raw[k] is v or (isinstance(v, str) and raw[k] == v) for v in values)
    }
    return out or None


def _output_back(entry: dict[str, Any], now: dict[str, Any] | None) -> dict[str, Any] | None:
    """The export settings a revert of applied change ``entry`` puts back: those its set_output
    changed, as they were before (``output.before``); None when it changed none, or the page
    has them so already (``now``)."""
    rec = entry.get("output")
    if not isinstance(rec, dict):
        rec = {}
    before, after = _output_state(rec.get("before")), _output_state(rec.get("after"))
    if before is None or after is None:
        return None
    back = {k: v for k, v in before.items() if after.get(k) != v}
    if not back or all((now or {}).get(k) == v for k, v in back.items()):
        return None
    return back


def _target_total(hl: dict[str, Any] | None) -> float | None:
    """highlights.json ``settings.target_total`` (the style's length in seconds), or None
    when there is no positive number."""
    settings = (hl or {}).get("settings")
    total = settings.get("target_total") if isinstance(settings, dict) else None
    if isinstance(total, bool) or not isinstance(total, (int, float)) or total <= 0:
        return None
    return float(total)


def _has_snap(ops: Any) -> bool:
    """Whether a proposal's ``ops`` have a ``snap`` op."""
    return isinstance(ops, list) and any(
        isinstance(op, dict) and op.get("op") == "snap" for op in ops
    )


def _revert_diff(
    app: FastAPI,
    p: Path,
    entry: dict[str, Any],
    now: list[dict[str, Any]],
    back: list[dict[str, Any]],
    timing: ai_edges.Timing,
) -> list[dict[str, Any]]:
    """The diff of putting ``back`` the "before" of applied change ``entry`` on the sequence
    ``now``: of the edges planned with ``timing`` for a change with a snap op (``snap``), as
    its own diff was (:func:`cutpoint.assistant.ops.apply_ops`), else of the raw ranges."""
    if entry.get("snap") is not True:
        return ai_ops.diff(now, back)
    planner = edge_planner(app, p).timed(timing)
    return ai_ops.diff(now, back, (planner.plan(now), planner.plan(back)))


def edge_planner(app: FastAPI, p: Path) -> ai_edges.EdgePlanner:
    planners = app.state.planners
    planner = planners.get(p)
    if planner is None:
        planner = ai_edges.EdgePlanner(p, remap_source)
        if p.is_dir():  # a deleted project's running request must not re-add its planner
            planner = planners.setdefault(p, planner)
    return planner


def _said(app: FastAPI, p: Path, source: str) -> list[Line]:
    """The cached transcript lines of ``source``; [] (logged) when it is missing or its
    transcript is damaged, so that the chat still answers."""
    try:
        return edge_planner(app, p).lines(source)
    except Exception as err:  # noqa: BLE001  no lines: best_talk does without this source
        logger.warning("no transcript lines for %s: %s", source, err)
        return []


def _timing(body: dict[str, Any]) -> ai_edges.Timing:
    """The export settings that move a clip's ends, as the page sends them to ``/edges``, a
    turn and ``applied``: ``smart_tail`` and ``speech_aware`` (both on when not sent),
    ``event_tails``, ``event_window``, ``tail_min``, ``tail_max``, ``speech_max_extend``,
    ``speech_max_lead``, ``extend_start`` and ``extend_end`` (as Export clips sends them;
    the export's defaults when not sent); 400 for a value of the wrong kind."""
    flags = {"smart_tail": True, "speech_aware": True, **body}
    event_tails = body.get("event_tails", "auto")
    if not isinstance(event_tails, str) or event_tails not in EVENT_TAILS:
        raise bad("event_tails must be 'auto', 'on' or 'off'")
    options = ai_edges.ExportOptions(
        event_tails={"auto": None, "on": True, "off": False}[event_tails],
        event_window=_seconds(body, "event_window", MAX_TIMING_S, positive=True),
        tail_min=_seconds(body, "tail_min", MAX_TIMING_S),
        tail_max=_seconds(body, "tail_max", MAX_TIMING_S),
        speech_max_extend=_seconds(body, "speech_max_extend", MAX_TIMING_S),
        speech_max_lead=_seconds(body, "speech_max_lead", MAX_TIMING_S),
        extend_start=_seconds(body, "extend_start", MAX_EXTEND_S),
        extend_end=_seconds(body, "extend_end", MAX_EXTEND_S),
    )
    return ai_edges.Timing(
        smart_tail=_flag(flags, "smart_tail"),
        speech_aware=_flag(flags, "speech_aware"),
        options=options,
    )


@owned.post("/projects/{pid}/edges")
def planned_edges(request: Request, pid: str, body: dict[str, Any]):
    """Where the clips of the working sequence ``segments`` start and end once exported
    (:meth:`cutpoint.assistant.edges.EdgePlanner.plan`) with the export settings the page
    sends (:func:`_timing`), as ``{id: {start, end, reason}}`` (``reason`` only for a range
    that moved: ``event tail``, ``smart tail``, ``speech-aware`` or ``extend``); the page
    previews and totals the sequence with them. Writes nothing."""
    app, media, sources = request.app, request.app.state.media, request.app.state.sources
    p = project_dir(pid)
    segments = validate_segments(body.get("segments"), sources.entries(p), media)
    timing = _timing(body)
    # ``cut``: the rows planned shorter to leave an ad out (#1862), the planner's own: the
    # mark is only sent when true, so a project without ads answers as before
    planned, reasons, cut = edge_planner(app, p).timed(timing).explain_cut(segments)
    return {
        "edges": {
            k: {
                "start": a,
                "end": b,
                **({"reason": reasons[k]} if k in reasons else {}),
                **({"ad_cut": True} if k in cut else {}),
            }
            for k, (a, b) in planned.items()
        }
    }


def assistant_turn(app: FastAPI, pid: str, tid: str) -> ai_session.Turn:
    turns = app.state.assistant
    turn = turns.get(str(project_dir(pid)), tid)
    if turn is None:
        raise bad("unknown turn", 404)
    return turn


@owned.get("/projects/{pid}/assistant")
def get_assistant(request: Request, pid: str):
    """The provider in use, whether the user must agree before it gets project text
    (``consent``), whether its visual search can run (``frame_index``: ``ok``, else ``why``
    and ``fix``, :func:`cutpoint.assistant.lookfor.index_state`), the saved chat and the
    turn still running, if any."""
    sources, turns = request.app.state.sources, request.app.state.assistant
    p = project_dir(pid)
    running = [t.view() for t in turns.of(str(p)) if t.status == "running"]
    provider = assistant_provider()
    return {
        "provider": ai_providers.describe(provider),
        "consent": consent_view(provider),
        "frames": frames_state(p, provider),
        "frame_index": ai_lookfor.index_state([s["path"] for s in sources.entries(p)]),
        "turns": ai_store.turns(p),
        "running": running,
        # the files the chat may name: the page links a reply naming one (Open folder)
        "files": [{"name": f["name"], "target": f["target"]} for f in chat_files(p)],
    }


@owned.post("/projects/{pid}/assistant/frames-consent")
def give_frames_consent(pid: str, body: dict[str, Any]):
    """Allow video frames of this project to go to the assistant's provider, named by its
    ``key`` (``frames-v1:<name>@<host>``), kept in ``assistant.frames_consent`` of
    ``config.json`` under the project folder; 409 when the provider in use is another one
    by now or is on this machine, or the user has not agreed to the assistant itself."""
    p = project_dir(pid)
    provider = assistant_provider()
    want = ai_watch.frames_key(provider)
    if want is None or body.get("key") != want:
        raise bad("the assistant's provider changed: check it and allow again", 409)
    if consent_view(provider)["needed"]:
        raise bad(f"agree first to use {provider.host} in AI Chat", 409)
    where = ai_watch.project_key(p)

    def allow(section: dict[str, Any]) -> dict[str, Any] | None:
        given = section.get("frames_consent", {})
        if not isinstance(given, dict):
            raise bad("assistant.frames_consent in config.json must be an object", 409)
        keys_now = list(ai_watch.frames_consent({"assistant": section}, p))
        if want in keys_now:
            return None
        return {**section, "frames_consent": {**given, where: [*keys_now, want]}}

    try:
        update_section("assistant", allow)  # re-read under the config lock
    except ValueError as err:
        raise bad(str(err), 409) from err
    except OSError as err:
        raise bad(f"could not save the consent: {err.strerror or err}", 500) from err
    return {"frames": frames_state(p, provider)}


@owned.post("/projects/{pid}/assistant/turns")
def start_turn(request: Request, pid: str, body: dict[str, Any]):
    """Ask the assistant ``text`` about the working sequence ``segments`` (default: the
    saved review), planned with the export settings the page sends (:func:`_timing`). Poll
    the turn for its events. A hosted provider the user has not agreed to send project text
    to (``POST /api/assistant/consent``) gets nothing: 409."""
    app, media, sources, turns = (
        request.app,
        request.app.state.media,
        request.app.state.sources,
        request.app.state.assistant,
    )
    p = project_dir(pid)
    provider = assistant_provider()
    if consent_view(provider)["needed"]:
        raise bad(
            f"agree first to send this project's analysis results (moment labels, scores "
            f"and signals, vision descriptions, transcript snippets, file names and times) "
            f"and, when analyzing or when you ask the chat to choose by what is said, the whole "
            f"transcripts of its footage to {provider.host}",
            409,
        )
    text = body.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > ai_session.MAX_TEXT:
        raise bad(f"text must be 1-{ai_session.MAX_TEXT} characters")
    timing = _timing(body)
    raw = body.get("segments")
    if raw is None:
        review = _load(p, f"{UI_DIR}/review.json")
        raw = (review.get("segments") if isinstance(review, dict) else None) or []
    segments = validate_segments(raw, sources.entries(p), media)
    moments, durations, key = assistant_state(app, p, segments)
    transcript = ""
    if _inside(p, TRANSCRIPT):
        with contextlib.suppress(OSError, UnicodeDecodeError):
            transcript = (p / TRANSCRIPT).read_text(encoding="utf-8-sig")
    # the events VLM windows: what the vision model saw, which find_moments searches
    events = _load(p, EVENTS_JSON)
    windows = ai_context.vlm_windows(events)
    # preview_ranking: an analyzed project that is not 360, ranked in its recorded style
    meta, hl = read_meta(p), _highlights(p)
    ranking = None
    if hl and meta.get("kind") != "360" and not (p / pano_project.PANO_FILE).is_file():
        ps = ProjectStyle.of(meta, hl)
        current = ps.recorded or ps.chosen or ""
        ranking = RankingHook(p, str(current))
    # a later turn knows an earlier proposal was not applied (#1713); a full history may have
    # lost the oldest, so it tells nothing
    done = ai_store.history(p)
    applied = (
        frozenset(str(e.get("proposal")) for e in done)
        if len(done) < ai_store.MAX_APPLIED
        else None
    )
    project = ai_session.Project(
        moments,
        segments,
        durations,
        transcript,
        key,
        windows,
        edge_planner(app, p).timed(timing),  # the lengths as the page exports them (#1385)
        frame_index=ai_lookfor.indexed(list(durations)),  # no frames, no look_for
        index_state=ai_lookfor.index_state(list(durations)),  # why not, in the rules
        words=edge_planner(app, p).words,  # find_words: the cached transcript words
        ranking=ranking,
        ranking_key=ranking_key(p),  # kept in the turn: later turns know when ids changed
        files=chat_files(p),  # names only
        kill_feed=selfcheck.feed_state(events, hl),  # whether kills could be credited
        folder=str(p),  # only a model on this machine is given it (Turn.folder)
        talk={s: _said(app, p, s) for s in durations},  # best_talk reads it whole
        applied=applied,
        target_total=_target_total(hl),  # a start over rebuilds to it (#1368)
    )
    if ai_providers.is_subscription(provider) and (why := proxy_error(app, logged_in_only=True)):
        raise bad(why, 503)
    assistant_save(p, ai_store.CHAT)
    viewer = ai_watch.Viewer(p, provider, resolve=remap_source, consent=lambda: frames_given(p))
    reader = ai_intent_reader.reader_for(provider)  # None: assistant.read_intent is false
    turn = ai_session.Turn(
        provider,
        project,
        text.strip(),
        ai_store.turns(p),
        viewer=viewer,
        reader=reader,
        names=ai_store.names(p),
    )
    try:
        turns.start(str(p), turn, lambda t: ai_store.add_turn(p, t.record(), t.table.numbering()))
    except ai_session.BusyError as err:
        raise bad(str(err), 409) from err
    return turn.view()


@owned.get("/projects/{pid}/assistant/turns/{tid}")
def poll_turn(request: Request, pid: str, tid: str, after: int = 0):
    """The turn with its events from number ``after`` on."""
    app = request.app
    return assistant_turn(app, pid, tid).view(after)


@owned.post("/projects/{pid}/assistant/turns/{tid}/cancel")
def cancel_turn(request: Request, pid: str, tid: str):
    app = request.app
    turn = assistant_turn(app, pid, tid)
    turn.cancel()
    return turn.view()


@owned.post("/projects/{pid}/assistant/proposals/{prop}/applied")
def proposal_applied(request: Request, pid: str, prop: str, body: dict[str, Any]):
    """Record that the page applied proposal ``prop`` to its working sequence ``segments``
    (as it was before). When those or the analysis changed since the proposal was made, its
    ops are applied again to them; the result's ``after`` is the sequence to show.
    ``revert-<id>`` (from ``history/<id>/revert``) puts back the "before" of applied change
    ``<id>``; ``base_key`` (from that preview) must still match ``segments``, else 409.
    ``color`` is the page's Color now (``{mode, strength}``); a proposal with a color op
    (or a revert of one) records it as ``before`` with the Color it sets as ``after``;
    ``output`` (:func:`_output_state`) likewise for a set_output op (#1385). The export
    settings the page sends (:func:`_timing`) count as a change too when, after the Smart tails
    and Speech-aware cuts its set_output op sets, they differ from those the proposal was
    planned with (its ``timing``; none: the defaults): its ops are planned again with them."""
    app, media, sources, turns = (
        request.app,
        request.app.state.media,
        request.app.state.sources,
        request.app.state.assistant,
    )
    p = project_dir(pid)
    now = _color_state(body.get("color"))
    shown = _output_state(body.get("output"))
    timing = _timing(body)
    if prop.startswith(REVERT):
        undone, back = assistant_revert(app, p, prop.removeprefix(REVERT))
        found = (undone.get("turn"), {"summary": f"Revert: {undone.get('summary', '')}"})
        color = (undone.get("color") or {}).get("before")
        output = _output_back(undone, None)
    else:
        undone, back = {}, None
        found = next(
            ((t.id, hit) for t in turns.of(str(p)) if (hit := t.proposal(prop)) is not None),
            None,
        )
        if found is None and (saved := ai_store.find_proposal(p, prop)) is not None:
            found = (saved[0].get("id"), saved[1])
        color = (found[1] if found else {}).get("color")
        output = (found[1] if found else {}).get("output")
    if found is None:
        raise bad("unknown proposal", 404)
    tid, proposal = found
    before = validate_segments(body.get("segments"), sources.entries(p), media)
    moments, durations, key = assistant_state(app, p, before)
    after, changes, rebased = proposal.get("after"), proposal.get("diff"), False
    # the timing after its set_output op, page and proposal alike: a toggle the user already set
    # as the op does is no change
    op_sets = output if isinstance(output, dict) else {}
    # a snap's diff is of the planned edges (ops.apply_ops), and so is its revert's
    snapped = undone.get("snap") is True if back is not None else _has_snap(proposal.get("ops"))
    if back is not None:
        if body.get("base_key") != key:
            raise bad("the sequence changed since this revert was previewed: preview it again", 409)
        after, changes = back, _revert_diff(app, p, undone, before, back, timing)
    elif (moved := key != proposal.get("base_key")) or timing.with_output(
        op_sets
    ) != ai_edges.Timing.from_json(proposal.get("timing")).with_output(op_sets):
        if any(
            isinstance(op, dict)
            and op.get("op") in ("cut_range", "keep_range", "shorten", "fit_to", "tighten", "snap")
            for op in proposal.get("ops") or []
        ):  # its edit times and amounts were of the sequence and timing it was made with
            what = "the sequence" if moved else TIMING_NAMES
            raise bad(f"{what} changed since this cut was proposed: ask again", 409)
        # look_for moments are not in highlights.json: the proposal carries them
        known = [*moments, *ai_ops.extra_moments(proposal.get("moments"))]
        out = ai_ops.apply_ops(
            before,
            proposal.get("ops"),
            known,
            durations,
            planner=edge_planner(app, p).timed(timing.with_output(op_sets)),
        )
        if out.error:
            raise bad(f"the proposal no longer applies to this sequence: {out.error}", 409)
        marked = {
            r["id"]: r["auto"]
            for r in (changes if isinstance(changes, list) else [])
            if isinstance(r, dict) and r.get("auto")
        }
        for row in out.diff:  # the Auto-filled marks of the proposal's rows stay on the new diff
            if row["id"] in marked and row["changes"]:
                row["auto"] = marked[row["id"]]
        after, changes, rebased = out.after, out.diff, True
    entry = {
        "id": secrets.token_hex(6),
        "proposal": prop,
        "turn": tid,
        "summary": proposal.get("summary", ""),
        "applied": datetime.now().isoformat(timespec="seconds"),
        "base_key": key,
        "rebased": rebased,
        "timing": timing.to_json(),
        "before": before,
        "after": after,
        "diff": changes,
    }
    if snapped:
        entry["snap"] = True
    if isinstance(color, dict) and color.get("mode") in COLOR_MODES:
        entry["color"] = {"before": now, "after": _color_after(color, now)}
    if (sets := _output_state(output)) is not None:
        entry["output"] = {"before": shown, "after": {**(shown or {}), **sets}}
    assistant_save(p, ai_store.HISTORY)
    ai_store.add_applied(p, entry)
    return entry


@owned.post("/projects/{pid}/assistant/proposals/{prop}/discarded", status_code=204)
def proposal_discarded(request: Request, pid: str, prop: str) -> Response:
    """Record that the user discarded proposal ``prop`` (#1077): with ``ui_labels`` on, the
    moments its model's ``add`` ops would have brought in are rejected, skips at the export of the
    sequence (:mod:`cutpoint.ui.labels`). The page sends only the id: the ops are the stored
    proposal's. The setting off, an unknown proposal or one already applied records nothing;
    the reply is the same empty 204 (the page never waits on it). Nothing here reaches the
    chat: no turn, proposal or history is changed."""
    turns, review_lock = request.app.state.assistant, request.app.state.review_lock
    p = project_dir(pid)
    done = Response(status_code=204)
    if not ui_labels_on() or any(e.get("proposal") == prop for e in ai_store.history(p)):
        return done  # an applied proposal's moments are in the sequence: never skips
    found = next((hit for t in turns.of(str(p)) if (hit := t.proposal(prop)) is not None), None)
    if found is None and (saved := ai_store.find_proposal(p, prop)) is not None:
        found = saved[1]
    ops = (found or {}).get("ops")
    # only an add brings a moment of the analysis in (an add_range is a range of no moment);
    # an ``auto`` add is a filler code picked by score, not the model's pick: no label
    ids = [
        op["id"]
        for op in (ops if isinstance(ops, list) else [])
        if isinstance(op, dict)
        and op.get("op") == "add"
        and isinstance(op.get("id"), str)
        and op.get("auto") is not True
    ]
    if ids:
        _ui_folder(p)  # a command-line project has no ui folder yet
        with review_lock:  # put_review rewrites the same record
            labels.record_rejected(p, ids)
    return done


@owned.delete("/projects/{pid}/assistant/chat")
def clear_chat(request: Request, pid: str):
    """Forget the chat and stop a running turn; the history of applied proposals stays."""
    turns = request.app.state.assistant
    p = project_dir(pid)
    turns.clear(str(p))
    if (p / ai_store.FOLDER / ai_store.CHAT).exists():
        assistant_save(p, ai_store.CHAT)
        ai_store.clear_chat(p)
    return {"turns": []}


@owned.get("/projects/{pid}/assistant/history")
def get_history(pid: str):
    return {"applied": ai_store.history(project_dir(pid))}


@owned_revert.post("/projects/{pid}/assistant/history/{hid}/revert")
def revert_change(request: Request, pid: str, hid: str, body: dict[str, Any]):
    """A proposal that puts the working sequence ``segments`` back as it was before applied
    change ``hid``, to preview; applying it goes through ``proposals/<id>/applied`` with the
    ``base_key`` returned here. Writes nothing."""
    app, media, sources = request.app, request.app.state.media, request.app.state.sources
    p = project_dir(pid)
    entry, back = assistant_revert(app, p, hid)
    now = validate_segments(body.get("segments"), sources.entries(p), media)
    changes = _revert_diff(app, p, entry, now, back, _timing(body))
    color = (entry.get("color") or {}).get("before")
    if color is not None and color == _color_state(body.get("color")):
        color = None  # the Color is already as it was
    output = _output_back(entry, _output_state(body.get("output")))
    if color is None and output is None and not any(row["changes"] for row in changes):
        raise bad("the sequence is already as it was before this change", 409)
    return {
        "id": f"{REVERT}{hid}",
        "summary": f"Revert: {entry.get('summary', '')}",
        "after": back,
        "diff": changes,
        **({"color": color} if color is not None else {}),
        **({"output": output} if output is not None else {}),
        "base_key": assistant_state(app, p, now)[2],
    }
