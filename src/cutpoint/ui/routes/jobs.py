"""The routes that start, list and cancel the jobs of ``cutpoint ui``."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from cutpoint import cache, insta360, progress, runstate
from cutpoint.ad_mark import ad_bounds, ad_row_warnings, ad_rows_by_id
from cutpoint.assemble import default_audio_transition, exact_clips
from cutpoint.assistant import providers as ai_providers
from cutpoint.config import (
    AUDIO_TRANSITIONS,
    OUTPUT_FORMATS,
    projects_dir,
    ui_labels_on,
    vision_assistant_settings,
)
from cutpoint.kinds import KINDS
from cutpoint.pano import x3
from cutpoint.projectfiles import (
    ACTIVITY,
    CRASHES,
    EVENTS_JSON,
    FINAL_VERTICAL,
    FINAL_VIDEO,
    HIGHLIGHTS,
    MANIFEST,
    PANO,
)
from cutpoint.segments import moment_id, own_padding
from cutpoint.styles import AUTO
from cutpoint.ui import labels
from cutpoint.ui.analysis import (
    ANALYZE_KEYS,
    ProjectStyle,
    _analyze_args,
    _auto_picks,
    _color_args,
    _compress_peaks,
    _flag,
    _keep_style,
    _no_options,
    _note_warnings,
    _opt,
    _picture_args,
    _saved_skip,
    _seconds,
    _speech_args,
    _subscription_roles,
    _vision_args,
    _vision_detect_all,
    _vision_detect_all_arg,
    analyze_options,
    crash_step_runs,
    detect_all_left_out,
    events_unavailable,
    keep_context,
    kept_options,
    preset_problem,
    preset_taken,
    project_context,
    recorded_context,
    recorded_vision,
    sent_context,
    set_style,
    stitch_first,
    ui_styles,
)
from cutpoint.ui.common import (
    ANALYSIS_FILE,
    BUSY_TEXT,
    EVENT_TAILS,
    FINAL_EXTS,
    MAX_EXTEND_S,
    MAX_FADE_S,
    MAX_TIMING_S,
    META_FILE,
    UI_DIR,
    bad,
    cutpoint_cmd,
    logger,
    number_in,
)
from cutpoint.ui.files import (
    _highlights,
    _inside,
    _load,
    _own,
    _ui_folder,
    _values,
    picked_filters,
    picked_inputs,
    read_meta,
)
from cutpoint.ui.jobs import Job
from cutpoint.ui.projects import (
    DELETING,
    RERANKING,
    _joins_of,
    _pano_folder,
    _recorded_picks,
    analyzed,
    clip_joins,
    current_export,
    export_joins,
    fresh_name,
    project_busy,
    project_dir,
    prune_resume_folders,
    record_export,
    refuse_partly_deleted,
    resumed,
    run_state,
    unrecorded_options,
    validate_segments,
)
from cutpoint.ui.ranking import RERANK_BUSY_TEXT
from cutpoint.ui.routes.shared import proxy_error
from cutpoint.utils import clip_files

owned = APIRouter()
secure = APIRouter()


@dataclass
class _JobRequest:
    """What every action's builder reads: the request and the project as ``start_job`` found
    them, and the lists ``prepare`` fills for the shared tail."""

    action: str
    body: dict[str, Any]
    p: Path
    meta: dict[str, Any]
    hl: dict[str, Any] | None
    stamp: str
    media: Any
    sources: Any
    # files ``prepare`` wrote, removed if the job does not start
    written: list[Path] = field(default_factory=list)
    # what ``prepare`` changed, put back the same way
    undo: list[Callable[[], None]] = field(default_factory=list)
    # WARNING lines ``on_success`` leaves for the job's log (record_export's)
    warnings: list[str] = field(default_factory=list)
    # ``(code, message)`` warnings the job's warnings panel shows too, as the CLI's do (#1862)
    coded: list[tuple[str, str]] = field(default_factory=list)
    # the app's review lock: the labels written after an export update the record a save writes
    review_lock: Any = None


@dataclass
class JobSpec:
    """One action's job, as its builder made it, for the shared tail of ``start_job``."""

    args: list[str]  # without the --json the tail adds
    prepare: Callable[[], None] | None = None  # once the job may start
    on_success: Callable[[], None] | None = None
    before: Callable[[Job], list[str] | None] | None = None  # a step ahead of ``args``
    on_result: Callable[[Job], None] | None = None  # after on_success, with the envelope
    plan: list[dict[str, str]] | None = None
    # what decides the proxy: a command line and its style for its Vision and dialogue roles,
    # or ``vision``: the profile's and the VLM layer's Vision model
    roles: tuple[list[str], str] | None = None
    vision: bool = False
    prune: bool = False  # the resume folders are pruned when the job ends
    notes: list[str] = field(default_factory=list)  # INFO lines the job's log starts with


def _analyze_360_job(r: _JobRequest) -> JobSpec:
    # The CLI's 360 flow: scan, views, analysis of the .lrv, events (no vision rating)
    p, body, meta, hl, undo = r.p, r.body, r.meta, r.hl, r.undo
    style = meta.get("style")
    if not meta.get("source") or not style:
        raise bad("project has no recorded source to analyze")
    keys = (*ANALYZE_KEYS, "context", "vision")
    if any(body.get(k) not in (None, "", []) and body[k] is not False for k in keys):
        raise bad("Analyze options are not available for 360 projects")
    if body.get("style") is not None:
        raise bad("the style of a 360 project cannot be changed")
    _no_options([meta["source"]], "the source")
    only = [c for c in meta.get("clips") or [] if isinstance(c, str)]
    # X3 clip ids; a hand-edited meta.json may name a tagged id from `360 scan` (x3.recording_tags)
    if not all(
        re.fullmatch(r"\d{3}|\d{8}_\d{6}_\d{3}(_[a-z0-9][a-z0-9-]{0,15})?", c) for c in only
    ):
        raise bad("the clips in the project's ui/meta.json are not clip ids")
    f = insta360.parse_name(Path(meta["source"]))
    if f:  # a project made before A207 holds the bare number of its one picked file
        only = [x3.clip_key(f["date"], f["time"], f["num"]) if c == f["num"] else c for c in only]
    live = ProjectStyle.of(meta, hl).library(style)  # a deleted style: its recorded base
    _own(p, HIGHLIGHTS)  # the analysis rewrites it
    _own(p, PANO)  # and the scan this
    args = cutpoint_cmd("360", "analyze", str(p), "--scan", str(_pano_folder(meta["source"])))
    args += ["--style", str(live)]
    prepare: Callable[[], None] | None = None
    if live != style:
        _own(p, META_FILE)  # refuse now, not when the job starts

        def keep_style() -> None:
            _keep_style(p, str(live), undo)

        prepare = keep_style

    if only:
        args += ["--only", *only]
    plan = [{"step": s, "label": progress.LABELS[s]} for s in progress.PANO_STEPS]
    return JobSpec(args, prepare=prepare, plan=plan)


def _analyze_job(r: _JobRequest) -> JobSpec:
    if r.meta.get("kind") == "360":
        return _analyze_360_job(r)
    p, body, meta, hl, undo = r.p, r.body, r.meta, r.hl, r.undo
    ps = ProjectStyle.of(meta, hl)
    inputs, style = ps.inputs, ps.chosen
    if not inputs or not style:
        raise bad("project has no recorded source to analyze")
    _no_options(inputs, "an input")
    # The header's style button (#897): analyze again in another style (auto: detected)
    new = body.get("style")
    if new is not None and (not isinstance(new, str) or (new != AUTO and new not in ui_styles())):
        raise bad(f"unknown style {new!r}")
    if new is None and (live := ps.library(style)) != style:
        new = str(live)  # a deleted style: analyze again in its base, and keep that
    if new is None and style == ps.reranked != meta.get("style"):
        # a re-rank's style: kept in meta.json, as the analysis records no re-rank and
        # the next one would go back to the chosen style (#902)
        new = str(style)
    # the options as the earlier analysis used them (inferred against its own style)
    recorded = analyze_options(p, meta, hl)
    # a re-rank (on the command line) left Auto too: its detection is kept as well
    reranked = isinstance(((hl or {}).get("settings") or {}).get("reranked"), dict)
    leaving_auto = new is not None and (style == AUTO or reranked) and new != AUTO
    style = new if new is not None else style
    _own(p, HIGHLIGHTS)  # the analysis rewrites it
    args = cutpoint_cmd("analyze", *map(str, inputs), "--style", str(style), "--out", str(p))
    # What the project was made with, else (made, or re-analyzed with these options, on
    # the command line) what the earlier analysis recorded, or the source set would change.
    st = (hl or {}).get("settings") or {}
    exclude, recursive = picked_filters(meta)
    if not picked_inputs(meta) or not (exclude or recursive):
        ex = st.get("exclude")
        exclude = [g for g in ex if isinstance(g, str)] if isinstance(ex, list) else []
        recursive = st.get("recursive") is True
    args += [f"--exclude={g}" for g in exclude]
    if recursive:
        args.append("--recursive")
    # The Analyze options; a recorded --recover is kept unless the page turns it off, or
    # the parts past a read error drop out.
    opts, skip = _analyze_args(body, recorded, style == AUTO)
    vision = body.get("vision")  # this run's choice; not sent: as Settings says
    if vision is not None and not isinstance(vision, bool):
        raise bad("vision must be true or false")
    args += opts + _vision_args(st, vision)
    detect_all = detect_all_left_out(args)  # --no-vision-detect: the choice is saved instead
    # the description (#1068): as typed now, else the project's
    kept_context = project_context(p, meta, hl) or ""
    context = sent_context(body["context"]) if "context" in body else kept_context
    if context:  # one argument, also with a leading dash
        args.append(f"--context={context}")
    prepare: Callable[[], None] | None = None
    if skip:  # last: its steps follow it
        args += ["--skip", *skip]
    if any(unrecorded_options(args, detect_all)):
        _own(p, ANALYSIS_FILE)  # refuse now, not after the analysis

        def make_ui_folder() -> None:
            _ui_folder(p)  # a command-line project has no ui folder yet

        prepare = make_ui_folder  # restyle below makes it as well

    def on_success() -> None:
        analyzed(p, unrecorded_options(args, detect_all))

    if new is not None:
        _own(p, META_FILE)  # refuse now, not when the job starts
        # left Auto: the detection is kept as the "Detected earlier" copy
        kept = (hl or {}).get("detection") if leaving_auto else None

        def restyle() -> None:
            # once the job may start, so a refused one leaves the style as it was; not
            # while a run elsewhere holds the project (its analyze would stop at once)
            if project_busy(p, run_state(p, hl is not None)):
                raise bad(BUSY_TEXT, 409)
            made: list[Path] = []
            _ui_folder(p, made=made)  # a command-line project has no ui folder (nor meta.json) yet
            back = set_style(p, new, kept if isinstance(kept, dict) else None)

            def put_back() -> None:
                try:
                    back()
                finally:
                    for folder in made:  # the ui folder this created, if still empty
                        with contextlib.suppress(OSError):
                            folder.rmdir()

            undo.append(put_back)

        prepare = restyle

    if context != kept_context:
        _own(p, META_FILE)  # refuse now, not when the job starts
        first = prepare

        def prepare_context() -> None:
            if first:
                first()
            keep_context(p, context, hl, undo)

        prepare = prepare_context

    roles = (args, str(style))
    return JobSpec(args, prepare=prepare, on_success=on_success, roles=roles)


def _edit_job(r: _JobRequest) -> JobSpec:
    # A one-click preset: analyze (cached), clips and assemble as `edit --kind` says, in
    # the project's own style so its analysis and moments stay as they are.
    p, body, meta, hl, undo, stamp = r.p, r.body, r.meta, r.hl, r.undo, r.stamp
    kind = body.get("kind")
    if not isinstance(kind, str) or kind not in KINDS:
        raise bad(f"kind must be one of {', '.join(KINDS)}")
    if why := preset_problem(meta, hl):
        raise bad(why)
    ps = ProjectStyle.of(meta, hl)
    inputs, style = ps.inputs, ps.chosen
    _no_options(inputs or [], "an input")
    live = ps.library(style)  # a deleted style: the edit runs in its base
    vertical = _flag(body, "vertical")
    force = _flag(body, "force")
    clips_name = "clips_vertical" if vertical else "clips"
    final_name = FINAL_VERTICAL if vertical else FINAL_VIDEO
    _own(p, HIGHLIGHTS)  # the analysis rewrites it
    _own(p, clips_name)
    _own(p, f"{UI_DIR}/exports.json")  # refuse now, not after the edit
    if clips_name in preset_taken(p) and not force:
        raise bad(f"{clips_name} holds the clips of an earlier run; confirm to replace", 409)
    args = cutpoint_cmd(
        "edit", *map(str, inputs), "--kind", kind, "--style", str(live), "--out", str(p)
    )
    if vertical:
        args.append("--vertical")
    if force:  # the user confirmed replacing the earlier run's clips
        args.append("--force")
    # what the last analysis recorded wins over the Models tab (#1903); a new project: the tab
    recorded = recorded_vision(hl)
    args += (
        _compress_peaks(body)
        + _color_args(body)
        + _vision_args((hl or {}).get("settings") or {}, recorded=recorded)
    )
    if live == AUTO:  # the analysis's --vision-detect-all, so the detection repeats
        args += _vision_detect_all_arg(_vision_detect_all(p, hl))
    detect_all = detect_all_left_out(args)  # --no-vision-detect: the choice is saved instead
    # the analysis's own description, so it repeats; one typed since waits for Analyze again
    if context := recorded_context(hl) if hl else project_context(p, meta, hl):
        args.append(f"--context={context}")
    # edit analyzes again: with the Analyze options' --skip, or it would run those steps
    if skip := _saved_skip(p, hl):
        args += ["--skip", *skip]
    if any(unrecorded_options(args, detect_all)):
        _own(p, ANALYSIS_FILE)

    # a re-rank's style is kept in meta.json too: the edit's analysis records no
    # re-rank, and the next job would go back to the chosen style (#902)
    from_rerank = style == ps.reranked != meta.get("style")
    keep = live != style or from_rerank
    if keep:
        _own(p, META_FILE)  # refuse now, not when the job starts

    def prepare() -> None:
        _ui_folder(p)  # a command-line project has no ui folder for exports.json yet
        if keep:  # the style (a deleted one: the base the edit records) is kept
            det = (hl or {}).get("detection") if from_rerank else None
            _keep_style(p, str(live), undo, det if isinstance(det, dict) else None)

    def on_success() -> None:
        if not (p / clips_name / MANIFEST).is_file() or not (p / final_name).is_file():
            raise RuntimeError("edit finished without its clips and final video")
        analyzed(p, unrecorded_options(args, detect_all))  # edit rewrote the analysis
        if why := record_export(p, clips_name, created=stamp, vertical=vertical, final=final_name):
            r.warnings.append(why)

    roles = (args, str(live))
    notes = [recorded.line()] if recorded is not None else []
    return JobSpec(args, prepare=prepare, on_success=on_success, roles=roles, notes=notes)


def _clips_job(r: _JobRequest) -> JobSpec:
    p, body, meta, hl, stamp, written = r.p, r.body, r.meta, r.hl, r.stamp, r.written
    picks = body.get("picks", "sequence")
    if picks not in ("sequence", "auto"):
        raise bad("picks must be 'sequence' or 'auto'")
    if picks == "auto":  # the CLI picks from highlights.json (clips --top/--ids)
        selection = _auto_picks(body, hl)
        segments = picked = []
    else:
        if any(body.get(k) is not None for k in ("top", "ids", "max_total", "order")):
            raise bad("top, ids, max_total and order need automatic picks")
        raw = _load(p, f"{UI_DIR}/review.json")
        segments = validate_segments(
            (raw.get("segments") or []) if isinstance(raw, dict) else [],
            r.sources.entries(p),
            r.media,
        )
        if not segments:
            raise bad("choose at least one moment before exporting clips")
        # held out of their ads from the project's own candidates, as sequence show plans them
        # (#1862); the saved review.json is not changed
        by_ad = ad_rows_by_id((hl or {}).get("candidates") or [], moment_id)
        saved = picked = segments  # the user's own spans, also for the labels (#1077)
        segments = [{**s, **ad_bounds(s, by_ad)} for s in segments]
        for s in segments:
            s.pop("ad_cut", None)
        # the rows dropped as ads: the export's own ad_in_pick (``clips --segments``) names them
        cuts = ad_row_warnings(saved, segments, by_ad)
        r.coded += [(code, message) for code, message in cuts if code == "ad_cut_in_sequence"]
    # #1077: the record's move pairs as the export starts, the ones it writes and forgets: a save
    # while it runs keeps its own for the next export; unreadable, it gives none
    used = labels.state_of(None)
    if picks == "sequence" and ui_labels_on():
        try:
            used = labels.state_of(labels.read_state(p))
        except Exception as err:  # noqa: BLE001 - only the labels' pairs are lost
            logger.warning("the labels' save record of %s was not read: %s", p.name, err)
    extend = body.get("extend", 0)
    if number_in(extend, 0, MAX_EXTEND_S) is None:
        raise bad(f"extend must be 0-{MAX_EXTEND_S:g} seconds")
    extend_start = _seconds(body, "extend_start", MAX_EXTEND_S)
    extend_end = _seconds(body, "extend_end", MAX_EXTEND_S)
    vertical = _flag(body, "vertical")
    speech = _flag(body, "speech_aware")
    tails = _flag(body, "smart_tail")
    event_tails = body.get("event_tails", "auto")
    if not isinstance(event_tails, str) or event_tails not in EVENT_TAILS:
        raise bad("event_tails must be 'auto', 'on' or 'off'")
    if segments and not tails and event_tails == "on":
        # each segment's "smart_tail": false turns event tails off too
        raise bad("event tails need smart tails for the sequence's moments")
    timing = (
        _speech_args(body)
        + _opt("--tail-min", _seconds(body, "tail_min", MAX_TIMING_S))
        + _opt("--tail-max", _seconds(body, "tail_max", MAX_TIMING_S))
        + _opt("--event-window", _seconds(body, "event_window", MAX_TIMING_S, positive=True))
    )
    peaks = _compress_peaks(body) + _color_args(body)
    picture = _picture_args(body) + _opt("--audio-fade", _seconds(body, "audio_fade", MAX_FADE_S))
    out_name = fresh_name(p, f"clips_ui_{stamp}")
    seg_file = _own(p, f"{UI_DIR}/segments-{out_name[len('clips_ui_') :]}.json")
    _own(p, f"{UI_DIR}/exports.json")  # refuse now, not after the export

    def prepare() -> None:
        _ui_folder(p)  # a command-line project has no ui folder yet
        if not segments:  # automatic picks: no segments file
            return
        # The user's trims, in their order. Exactly them unless Speech-aware cuts or Smart
        # tails is on: then the segments leave that to the flags below.
        off = {} if speech else {"speech_aware": False}
        if not tails:
            off = {"smart_tail": False, **off}
        # a row's own smart edges off: no padding either (own_padding, #1467)
        cache.save_json(seg_file, [{**s, **own_padding(s), **off} for s in segments], remake=True)
        written.append(seg_file)

    if segments:
        args = cutpoint_cmd(
            "clips", str(p), "--segments", str(seg_file), "--out", str(p / out_name)
        )
    else:
        args = cutpoint_cmd("clips", str(p), *selection, "--out", str(p / out_name))
    if vertical:
        args.append("--vertical")
    # explicit, so the style's defaults do not override what the page showed: with Smart edges
    # off no speech pass runs, as /edges plans it (the segments' own false marks are only the
    # switch's, never a row's own setting: own_padding reads the row before they are added)
    args.append("--smart-tail" if tails else "--no-smart-tail")
    args.append("--speech-aware" if speech else "--no-speech-aware")
    args += EVENT_TAILS[event_tails] + timing
    if extend:
        args += ["--extend", f"{float(extend):g}"]
    args += _opt("--extend-start", extend_start) + _opt("--extend-end", extend_end)
    args += picture + peaks
    before: Callable[[Job], list[str] | None] | None = None
    if meta.get("kind") == "360":  # stitch the recordings first (pano.auto_stitch)
        chosen = {k: body.get(k) for k in ("top", "ids", "max_total")}
        args.append("--no-stitch")  # the job's own step does; a resume replays it too

        def stitch_before(job: Job) -> list[str] | None:
            return stitch_first(job, p, seg_file if segments else None, chosen)

        before = stitch_before

    def on_success() -> None:
        if not (p / out_name / MANIFEST).is_file():
            raise RuntimeError("clips finished without a manifest")
        if why := record_export(
            p, out_name, "append", created=stamp, vertical=vertical, final=None
        ):
            r.warnings.append(why)
        if picks == "sequence" and ui_labels_on():  # #1077: the exported sequence's labels
            at = datetime.now().isoformat(timespec="seconds")
            try:
                with r.review_lock or contextlib.nullcontext():  # a save rewrites the record
                    labels.write_labels(p, picked, hl, at, used)
            # the export's result is its clips: any error of the labels fails only them
            except Exception as err:  # noqa: BLE001
                logger.warning("the labels of %s were not saved: %s", p.name, err)
                r.warnings.append(f"the labels were not saved: {getattr(err, 'detail', err)}")

    return JobSpec(args, prepare=prepare, on_success=on_success, before=before, prune=True)


def _extend_job(r: _JobRequest) -> JobSpec:
    p, body, stamp = r.p, r.body, r.stamp
    exp = current_export(p)
    if exp is None or not clip_files(p / exp["dir"]):
        raise bad("export clips before extending them")
    src_dir = exp["dir"]
    vertical = exp.get("vertical") is True
    pad = _opt("--start", _seconds(body, "extend_start", MAX_EXTEND_S)) + _opt(
        "--end", _seconds(body, "extend_end", MAX_EXTEND_S)
    )
    out_name = fresh_name(p, f"clips_ui_{stamp}")
    _own(p, f"{UI_DIR}/exports.json")  # refuse now, not after the export
    args = cutpoint_cmd("extend", str(p / src_dir), "--out", str(p / out_name), *pad)
    # explicit: extend snaps to speech by default, the page may have it off
    args.append("--speech-aware" if _flag(body, "speech_aware") else "--no-speech-aware")
    args += _speech_args(body)

    def on_success() -> None:
        if not (p / out_name / MANIFEST).is_file():
            raise RuntimeError("extend finished without a manifest")
        if why := record_export(
            p, out_name, "append", created=stamp, vertical=vertical, final=None
        ):
            r.warnings.append(why)

    return JobSpec(args, on_success=on_success, prune=True)


def _assemble_job(r: _JobRequest) -> JobSpec:
    p, body, written = r.p, r.body, r.written
    exp = current_export(p)
    if exp is None or not clip_files(p / exp["dir"]):
        raise bad("export clips before assembling")
    transition = body.get("transition", "cut")
    if transition not in ("cut", "fade"):
        raise bad("transition must be 'cut' or 'fade'")
    # the page always sends it; the default makes the audio follow the video
    audio_transition = body.get("audio_transition", default_audio_transition(transition))
    if audio_transition not in AUDIO_TRANSITIONS:
        raise bad("audio_transition must be 'cut' or 'crossfade'")
    if transition == "cut" and audio_transition == "crossfade":
        raise bad("an audio crossfade needs the fade video transition")
    exp_dir = exp["dir"]
    saved = _joins_of(_load(p, f"{UI_DIR}/review.json"))
    joins = export_joins(p / exp_dir, saved)
    files = clip_files(p / exp_dir)
    hard = [a or b for a, b in pairwise(exact_clips(p / exp_dir, files))]
    final_joins = [
        {
            "a": j["a"],
            "b": j["b"],
            # a join next to a word splice is always a cut (assemble.hard_cuts)
            "transition": "cut" if cut else j["transition"] or transition,
        }
        for j, cut in zip(clip_joins(p / exp_dir, saved), hard, strict=True)
        if j["a"] and j["b"]
    ]
    fade_dur = _seconds(body, "fade_dur", MAX_FADE_S, positive=True)
    # the saved choices, not ``joins``: the page offers Fade length from the sequence's
    # order, and a Fade pair there may not be neighbours in this export's clips
    fading = transition == "fade" or any(j["transition"] == "fade" for j in saved)
    if fade_dur is not None and not fading:
        raise bad("fade_dur needs the fade video transition")
    captions = _flag(body, "captions")
    fmt = body.get("format", "mp4")
    if not isinstance(fmt, str) or fmt not in OUTPUT_FORMATS:
        raise bad(f"format must be one of {', '.join(OUTPUT_FORMATS)}")
    loudnorm = _flag(body, "loudnorm")
    if fmt != "mp4" and (loudnorm or captions):  # as the CLI refuses them (exit 2)
        raise bad(
            f"an {fmt} timeline has no audio processing or burned-in captions; "
            "turn off Normalize loudness and Burn in captions, or choose mp4"
        )
    stem = fresh_name(
        p,
        "final" + exp_dir[5:] if exp_dir.startswith("clips") else f"final_{exp_dir}",
        FINAL_EXTS,
    )
    args = cutpoint_cmd(
        "assemble",
        str(p / exp_dir),
        "--out",
        str(p / f"{stem}.{fmt}"),
        "--format",
        fmt,
        "--transition",
        transition,
        "--audio-transition",
        audio_transition,
        *_compress_peaks(body),
        *_opt("--fade-dur", fade_dur),
        *_opt("--audio-fade", _seconds(body, "audio_fade", MAX_FADE_S)),
    )
    if loudnorm:
        args.append("--loudnorm")
    if captions:
        args.append("--captions")
    prepare: Callable[[], None] | None = None
    if joins:
        joins_file = _own(p, f"{UI_DIR}/joins-{stem}.json")
        args += ["--joins", str(joins_file)]

        def write_joins() -> None:
            _ui_folder(p)  # a command-line project has no ui folder yet
            cache.save_json(joins_file, {"joins": joins}, remake=True)
            written.append(joins_file)

        prepare = write_joins

    def on_success() -> None:
        # a timeline export joins and encodes nothing: its timeline is the result
        if not (p / f"{stem}.{fmt}").is_file():
            what = "a final video" if fmt == "mp4" else f"its {fmt} timeline"
            raise RuntimeError(f"assemble finished without {what}")
        if why := record_export(
            p, exp_dir, "update", final=f"{stem}.{fmt}", final_joins=final_joins
        ):
            r.warnings.append(why)

    return JobSpec(args, prepare=prepare, on_success=on_success)


def _refine_job(r: _JobRequest) -> JobSpec:
    # The analysis refined after the fact, one CLI command each: "Describe the footage"
    # is `crashes --context` (profiles, redoes the crash detection, re-ranks), "Look
    # closer with vision" is `events` (the VLM layer, re-ranks).
    p, body, meta, hl, action = r.p, r.body, r.meta, r.hl, r.action
    if hl is None:
        raise bad("analyze the footage first")
    if meta.get("kind") == "360":
        raise bad(f"{action} does not apply to 360 projects")
    if why := events_unavailable():
        raise bad(why, 409)
    _own(p, HIGHLIGHTS)  # the re-rank rewrites it
    prepare: Callable[[], None] | None = None
    options = kept_options(p, hl)  # read now: the run changes ``created``

    def on_success() -> None:
        analyzed(p, options)

    if action == "crashes":
        context = body.get("context")
        if not isinstance(context, str) or not context.strip():
            raise bad("describe the footage first")
        context = sent_context(context)
        if not crash_step_runs(p, meta, hl):
            raise bad("crash detection does not run for this footage")
        _own(p, ACTIVITY)
        _own(p, CRASHES)
        args = cutpoint_cmd("crashes", str(p), f"--context={context}")
        if context != project_context(p, meta, hl):  # the next Analyze again uses it too
            _own(p, META_FILE)

            def keep() -> None:
                keep_context(p, context, hl, r.undo)

            prepare = keep
    else:
        _own(p, EVENTS_JSON)
        args = cutpoint_cmd("events", str(p))

    def on_result(job: Job) -> None:
        _note_warnings(job)

    return JobSpec(args, prepare=prepare, on_success=on_success, on_result=on_result, vision=True)


def _resume_job(r: _JobRequest) -> JobSpec:
    # cutpoint resume replays the stopped run of progress.json (#109) from its own cwd
    p, meta, hl, stamp = r.p, r.meta, r.hl, r.stamp
    rec = runstate.read(p) if _inside(p, runstate.FILE) else None
    run = run_state(p, hl is not None)
    if rec is None or run is None or not run["resumable"]:
        raise bad("this project has no stopped run to resume", 409)
    from cutpoint.cli import replayed_argv  # noqa: PLC0415 (only for a resume)

    argv = replayed_argv(rec)  # the command line cutpoint resume runs (an older one: #2041)
    options = None
    if run["command"] in ("analyze", "edit"):
        # a --vision-detect-all the UI left out for --no-vision-detect: the project's choice
        options = unrecorded_options(
            argv, "--no-vision-detect" in argv and _vision_detect_all(p, hl)
        )
    elif run["command"] in ("crashes", "events"):
        options = kept_options(p, hl)
    saves = options is not None and any(options)
    if saves:
        _own(p, ANALYSIS_FILE)  # resumed() saves these options: refuse now, not after
    if run["command"] in ("clips", "edit"):
        _own(p, f"{UI_DIR}/exports.json")  # refuse now, not after the run
    prepare: Callable[[], None] | None = None
    if saves or run["command"] in ("clips", "edit"):

        def make_ui_folder() -> None:
            _ui_folder(p)  # as the edit's: a ui file refuses the job before it starts

        prepare = make_ui_folder

    before: Callable[[Job], list[str] | None] | None = None
    if run["command"] == "clips" and meta.get("kind") == "360":
        # stitch the recordings first, as the export it continues did
        seg_file, chosen = _recorded_picks(rec)

        def stitch_before(job: Job) -> list[str] | None:
            return stitch_first(job, p, seg_file, chosen)

        before = stitch_before

    if run["command"] != "clips":
        _own(p, HIGHLIGHTS)  # the analysis rewrites it
    plan = None
    if run["command"] == "360 analyze":
        plan = [{"step": s, "label": progress.LABELS[s]} for s in progress.PANO_STEPS]
    args = cutpoint_cmd("resume", str(p))

    def on_result(job: Job) -> None:
        outputs = (job.result or {}).get("outputs") or {}
        if outputs.get("resumed") is True and (  # not when the record had finished meanwhile
            why := resumed(p, rec, options, outputs, stamp)
        ):
            job.note("WARNING", why)

    roles = None
    if run["command"] in ("analyze", "edit"):  # the roles of the command it replays
        # no --style: auto (edit: its kind's default; funny-moments always picks funny)
        kind_arg = next(iter(_values(argv, "--kind")), "highlights")
        default = KINDS[kind_arg].style if run["command"] == "edit" and kind_arg in KINDS else AUTO
        roles = (argv, next(iter(_values(argv, "--style")), default))
    return JobSpec(
        args,
        prepare=prepare,
        before=before,
        on_result=on_result,
        plan=plan,
        roles=roles,
        vision=run["command"] in ("crashes", "events"),
        prune=True,
    )


_BUILDERS: dict[str, Callable[[_JobRequest], JobSpec]] = {
    "analyze": _analyze_job,
    "edit": _edit_job,
    "clips": _clips_job,
    "extend": _extend_job,
    "assemble": _assemble_job,
    "crashes": _refine_job,
    "events": _refine_job,
    "resume": _resume_job,
}


@owned.post("/projects/{pid}/jobs")
def start_job(request: Request, pid: str, body: dict[str, Any]):
    app, jobs, media, sources = (
        request.app,
        request.app.state.jobs,
        request.app.state.media,
        request.app.state.sources,
    )
    p = project_dir(pid)
    action = body.get("action")
    meta = read_meta(p)
    hl = _highlights(p)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    build = _BUILDERS.get(action) if isinstance(action, str) else None
    if build is None or not isinstance(action, str):
        raise bad(
            "action must be 'analyze', 'edit', 'clips', 'extend', 'assemble', 'crashes', "
            "'events' or 'resume'"
        )
    r = _JobRequest(
        action, body, p, meta, hl, stamp, media, sources, review_lock=app.state.review_lock
    )
    spec = build(r)

    def same_folder() -> None:
        # Under the jobs lock, like the settings change: a folder changed since ``p`` was
        # resolved would run the job against the old one.
        if projects_dir().resolve() != p.resolve().parent:
            raise bad("the projects folder changed; reload the page", 409)
        if p in RERANKING:  # its highlights.json is being replaced now
            raise bad(RERANK_BUSY_TEXT, 409)
        if p in DELETING:  # resolved before the delete began; its files are being moved
            raise bad("this project is being deleted", 409)
        if not p.is_dir():  # deleted after ``p`` was resolved
            raise bad("unknown project", 404)
        refuse_partly_deleted(p)  # a delete since ``p`` was resolved kept part of it
        if spec.prepare:
            try:
                spec.prepare()  # only once the job may start: a refused one leaves no file behind
            except Exception:  # its later write failed: the earlier one goes back too
                put_back_all()
                raise

    # --json: the envelope's error.code tells a busy project apart (Jobs._busy) and a resume
    # names what it wrote. The jobs run in the projects folder, not where the server started.
    if spec.roles is not None:  # a Vision or dialogue role of the command line
        needs_proxy = _subscription_roles(*spec.roles)
    elif spec.vision:  # the profile's and the VLM layer's Vision model
        try:
            needs_proxy = ai_providers.is_subscription(vision_assistant_settings().provider)
        except (ValueError, TypeError, AttributeError):  # an invalid config.json: the job says
            needs_proxy = False
    else:
        needs_proxy = False
    before = spec.before
    if spec.notes and before is None and not needs_proxy:

        def notes_before(job: Job) -> list[str] | None:
            for line in spec.notes:
                job.note("INFO", line)
            return None

        before = notes_before
    if needs_proxy and before is None:

        def proxy_before(job: Job) -> list[str] | None:
            # a Vision or dialogue role on a subscription needs the proxy (#832); the step
            # is skipped with its usual warning when it does not start
            for line in spec.notes:
                job.note("INFO", line)
            if why := proxy_error(app, logged_in_only=True):
                job.note("WARNING", why)
            return None

        before = proxy_before

    args = [*spec.args, "--json"]

    def on_result(job: Job) -> None:
        for line in r.warnings:  # what on_success could not record as always
            job.note("WARNING", line)
        for _, line in r.coded:  # the log, and the envelope's warnings the page lists
            job.note("WARNING", line)
        if r.coded:
            got = (job.result or {}).get("warnings")
            job.result = {
                **(job.result or {}),
                "warnings": [
                    *(got if isinstance(got, list) else []),
                    *({"code": code, "message": line, "files": []} for code, line in r.coded),
                ],
            }
        if spec.on_result:
            spec.on_result(job)

    def put_back_all() -> None:  # under the jobs lock, so no newer write is overwritten
        for back in reversed(r.undo):  # the last change first: two may have written meta.json
            with contextlib.suppress(OSError):
                back()

    try:
        return jobs.start(
            p.name,  # the listed spelling, as the delete and ranking checks compare
            action,
            args,
            spec.on_success,
            same_folder,
            spec.plan,
            before,
            cwd=p.parent,
            on_result=on_result,
            on_end=(lambda: prune_resume_folders(p)) if spec.prune else None,
            on_refused=put_back_all,
        ).view()
    except HTTPException:  # for example the command could not be started
        for f in r.written:
            with contextlib.suppress(OSError):
                f.unlink(missing_ok=True)
        raise


@secure.get("/jobs")
def list_jobs(request: Request):
    """The kept jobs, oldest first. Only the running job and the newest carry their log: the
    page shows the log of the running job, else of the newest, and polls this every second
    while a job runs (A744: 50 kept logs of 300 lines each were sent every time)."""
    jobs = request.app.state.jobs
    kept = list(jobs.jobs.values())
    return {
        "jobs": [
            j.view(logs=j.status == "running" or i == len(kept) - 1) for i, j in enumerate(kept)
        ]
    }


@secure.post("/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: str):
    jobs = request.app.state.jobs
    return jobs.cancel(job_id).view()
