"""Project list, create, view, review, target, reveal and delete routes."""

from __future__ import annotations

import os
import re
import stat
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from cutpoint import cache, folders, insta360, projectdelete, runstate
from cutpoint.config import projects_dir, remap_source, ui_labels_on
from cutpoint.errors import FolderBusyError
from cutpoint.moments import moments_view, project_transcript
from cutpoint.pano import x3
from cutpoint.pano.project import default_style as pano_style
from cutpoint.projectfiles import EVENTS_JSON, HIGHLIGHTS, MANIFEST, PANO
from cutpoint.styles import AUTO
from cutpoint.ui import labels
from cutpoint.ui.analysis import (
    ProjectStyle,
    _action_cam_style,
    _flag,
    _gaming_style,
    _style_crash,
    analyze_options,
    detected_view,
    new_project,
    preset_problem,
    preset_taken,
    refine_state,
    ui_styles,
)
from cutpoint.ui.common import BUSY_TEXT, MAX_KEPT_NAMES, UI_DIR, bad, logger
from cutpoint.ui.files import (
    _load,
    _own,
    _read_locked,
    _ui_folder,
    highlights_bytes,
    highlights_of,
    highlights_version,
    partly_deleted,
    read_meta,
)
from cutpoint.ui.picker import folder_opener
from cutpoint.ui.projects import (
    DELETING,
    RERANKING,
    TARGET_MAX_S,
    _body_inputs,
    _events_sig,
    _exclude_globs,
    _joins_of,
    _LockWait,
    _target_of,
    _usable,
    _valid_target,
    analysis_stats,
    analysis_took,
    current_export,
    damaged_view,
    forget_network,
    inputs_problem,
    inspect_source,
    kept_exports,
    on_network,
    output_names,
    plain_text,
    project_busy,
    project_dir,
    protected_sources,
    refused_view,
    resume_check,
    run_state,
    source_folder,
    source_problem,
    valid_text,
    validate_joins,
    validate_segments,
)
from cutpoint.ui.ranking import PlainJSON, forget_undo_view, ranking_key_of, ranking_undo_view
from cutpoint.ui.routes.shared import pano_views, url, window_url

owned = APIRouter()
owned_delete = APIRouter()


@owned.get("/projects")
def list_projects():
    root = projects_dir()
    found = []
    locks = _LockWait()  # one short wait for locked files across the list
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        try:
            # a command-line 360 project (pano.json, no UI meta) is not listed
            if not d.is_dir() or ((d / PANO).exists() and not (d / UI_DIR / "meta.json").is_file()):
                continue
            # listed only if it opens: the same name, folder and link rules
            project_dir(d.name, partly=True)
        except HTTPException:
            continue
        except OSError as err:  # one unreadable entry must not fail the whole list
            logger.debug("skipping %s: %s", d.name, err)
            continue
        if (mark := partly_deleted(d)) is not None:
            # what a delete kept (#2067): its name and kind and the marker, nothing of the
            # analysis or the runs, whose files are gone
            meta = read_meta(d)
            found.append(
                {
                    "id": d.name,
                    "name": plain_text(str(meta.get("name") or d.name)),
                    "kind": "360" if meta.get("kind") == "360" else "video",
                    "partly_deleted": mark | {"kept": [valid_text(x) for x in mark["kept"]]},
                }
            )
            continue
        run = run_state(d, (d / HIGHLIGHTS).is_file())
        entry = {
            "id": d.name,
            "name": read_meta(d).get("name") or d.name,
            # a run that stopped and Resume continues (#109): the list marks it
            "interrupted": bool(run and run["resumable"]),
            # the page words a partial run "incomplete: N failed" (N: its failed steps)
            "status": run["status"] if run else None,
            "failed_steps": run["failed_steps"] if run else 0,
        }
        # a file there that cannot be read (#1951): the menu marks the project "(damaged)"
        if (damaged := damaged_view(d, run, locks)) is not None:
            entry["damaged"] = damaged
        found.append(entry)
    return {"projects": found}


@owned.post("/projects")
def create_project(body: dict[str, Any]):
    name, style = body.get("name"), body.get("style", AUTO)
    if not isinstance(name, str) or not name.strip() or len(name) > 100:
        raise bad("name must be 1-100 characters")
    inputs = _body_inputs(body)
    recursive, exclude = _flag(body, "recursive"), _exclude_globs(body)
    is_cam = isinstance(style, str) and _action_cam_style(style)
    if style != AUTO and style not in ui_styles() and not is_cam:
        raise bad(f"unknown style {style!r}")
    if len(inputs) > 1 or recursive or exclude:  # analyze's inputs, --recursive, --exclude
        try:
            problem = inputs_problem([Path(x) for x in inputs], exclude, recursive)
        except OSError as err:
            raise bad(f"source is not readable: {err}") from err
        if problem:
            raise bad(problem)
        full = [os.path.abspath(x) for x in inputs]  # noqa: PTH100
        extra: dict[str, Any] = {"inputs": full} if len(full) > 1 else {}
        extra |= ({"recursive": True} if recursive else {}) | (
            {"exclude": exclude} if exclude else {}
        )
        return new_project(name.strip(), full[0], style, **extra)
    source = inputs[0]
    src = Path(source)
    try:
        problem = source_problem(src)
        usable = None if problem else _usable(inspect_source(src)[1])
    except OSError as err:
        raise bad(f"source is not readable: {err}") from err
    if problem:
        raise bad(problem)
    if not usable:
        return new_project(name.strip(), os.path.abspath(source), style)  # noqa: PTH100
    # 360: the action-cam styles as given, any other the 360 default (pano.default_style)
    try:
        style = style if is_cam else pano_style()
    except ValueError as err:  # config.json's pano section is not an object
        raise bad(str(err), 409) from err
    f = insta360.parse_name(src) if src.is_file() else None  # one file: just that clip
    clips = {"clips": [x3.clip_key(f["date"], f["time"], f["num"])]} if f else {}
    full = os.path.abspath(source)  # noqa: PTH100
    return new_project(name.strip(), full, style, kind="360", **clips)


def source_views(
    request: Request, pid: str, p: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    """The project's sources as the page reads them (status, proxy, windows): the listing, its
    view and the listing's error. The project view and the light sources poll share it."""
    app, media, sources = request.app, request.app.state.media, request.app.state.sources
    found = []
    listing, source_error = sources.listing(p)
    for s in listing:
        # Never probes: 200 sources took 11 s of ffprobe. The page prepares the one it plays.
        key = media.key(remap_source(s["path"]))  # one stat of the source for all three
        if key is None:  # missing: what the three say, without checking it again
            status, proxied, done = "failed", False, None
            ready, pending, failed = [], [], []
        else:
            status, proxied, done = media.cached_view(p, s["path"], key)
            ready, pending = media.windows_of(p, s["path"], key)
            failed = media.failed_windows(p, s["path"], key)
        duration = s["duration"]
        if duration is None and (ready or pending):  # the page needs it to play windows
            duration = media.probed_duration(s["path"], key)
        found.append(
            {
                "id": s["id"],
                "name": s["name"],
                "path": s["path"],
                "url": url(app, pid, "sources", s["id"]),
                "duration": duration,
                # "ready": the whole source plays (as is or from its proxy)
                "status": status,
                "proxy": proxied,  # the browser plays it from a proxy, not as is
                # a fragmented MP4 played as is opens slowly (#1014); null until probed
                "fragmented": media.fragmented.get(str(remap_source(s["path"]))),
                # share of the whole proxy encoded (0-1) while it encodes, else null
                "progress": None if done is None else round(done, 3),
                # window proxies (#323) that play while the whole proxy builds
                "windows": [
                    {"lo": lo / 100, "hi": hi / 100, "url": window_url(app, pid, s["id"], lo, hi)}
                    for lo, hi in ready
                ],
                "pending": [
                    {"lo": lo / 100, "hi": hi / 100, "state": state} for lo, hi, state in pending
                ],
                # window encodes that failed (until asked for again): the page stops waiting
                "failed": [
                    {"lo": lo / 100, "hi": hi / 100, "reason": reason} for lo, hi, reason in failed
                ],
                # a recording the export refuses clips of (#2197): only then, so a view
                # without one is as before
                **({"refused": refused} if (refused := _refused(s["path"], key)) else {}),
            }
        )
    return listing, found, source_error


def _refused(path: str, key: str | None) -> dict[str, Any] | None:
    """:func:`refused_view` of a source that exists (its ``key``); None for a missing one."""
    return None if key is None else refused_view(path, key)


@owned.get("/projects/{pid}")
def get_project(request: Request, pid: str):
    app = request.app
    p = project_dir(pid)
    pid = p.name  # the listed spelling, as the jobs carry it: the id and every URL below
    runstate.heal(p)  # a save a kill stopped midway is undone before the page reads the files
    meta = read_meta(p)
    version = highlights_version(p)  # stamped before the read: a change meanwhile shows next poll
    raw = highlights_bytes(p)  # read once: the moments, the ranking key and its Undo
    hl = highlights_of(p, raw)
    review = _load(p, f"{UI_DIR}/review.json")
    exp = current_export(p)
    manifest = cache.load_json(p / exp["dir"] / MANIFEST) if exp else None
    outputs = output_names(p)
    listing, found, source_error = source_views(request, pid, p)
    highlights = moments_view(hl, _load(p, EVENTS_JSON), project_transcript(p))
    last_run = run_state(p, hl is not None)
    if highlights is not None and meta.get("kind") == "360":
        # #517: flags of each moment's cached camera path and its director preview (null:
        # not a moment of a 360 clip of the project, the page plays the raw preview)
        views = pano_views(app, pid, p, listing, hl=hl)
        for c in highlights["candidates"]:
            c["pano"] = views.get(str(c.get("cli_id")))
    ps = ProjectStyle.of(meta, hl)
    view = {
        "id": pid,
        "name": meta.get("name") or pid,
        "style": ps.chosen or "",
        # the page's Color starts at Off for gaming footage, as config.json's color does
        "gaming": _gaming_style(ps.resolved, ps),
        # the header's style button (#897): the detected category and the chosen style
        "detected": detected_view(meta, hl),
        "kind": "360" if meta.get("kind") == "360" else "video",
        "source": meta.get("source"),
        "highlights": highlights,
        # what the status poll compares (get_status): the page reads the view again on a change
        "highlights_version": version,
        # the project menu's "Analyzed X of video in Y"
        "analysis": analysis_stats(hl, analysis_took(p, meta, hl)),
        "events_sig": _events_sig(p),
        "review": review if isinstance(review, dict) else None,
        "clips": {**manifest, "dir": exp["dir"]} if isinstance(manifest, dict) and exp else None,
        "outputs": [{"name": n, "url": url(app, pid, "outputs", n)} for n in outputs],
        # The first listed final is the current export's own (or, with no export, the
        # newest); false while that export is not assembled yet and an earlier final leads.
        # One-click presets (edit --kind): why they are off, else null; the folders whose
        # earlier clips a run would replace (the page asks first).
        "preset_problem": preset_problem(meta, hl),
        # Analyze options (#483): what the analysis used, which the page shows; the style's
        # --must-include-crash default, null for 360 projects or no known style (no option)
        "analyze_options": analyze_options(p, meta, hl),
        "must_include_crash_default": None
        if meta.get("kind") == "360"
        else _style_crash(ps.reranked or meta.get("style") or ps.recorded, ps),
        # "Describe the footage" (crashes --context) and "Look closer with vision" (events)
        "refine": refine_state(p, meta, hl),
        "preset_taken": preset_taken(p),
        "final_current": exp is None or (bool(outputs) and outputs[0] == exp.get("final")),
        # The transition each join of that final came out with, for the page's "Assemble
        # again" note; null when not known, as for a One-Click Edit's final.
        "final_joins": (exp or {}).get("final_joins"),
        # damaged records of exports an export kept aside in ui/ (#2156), newest first: the
        # Export state names them while they are there
        "exports_kept": kept_exports(p),
        "sources": found,
        # The picked folder could not be listed (gone, unreadable): a field, so Settings
        # (source remap), Reveal and Delete still work.
        "source_error": source_error,
        # the project folder is likely on a network drive: the page names it when the
        # player buffers long (#1014)
        "network": on_network(p),
        # The last recorded run (progress.json, #109): Resume when it stopped, null without one
        "run": last_run,
        # a run holds the project now (this server's own job too): the page says to wait
        "busy": project_busy(p, last_run),
        # the key of highlights.json a ranking preview is applied against (#902)
        "ranking_key": ranking_key_of(raw),
        # Undo (or Redo) of the last ranking change: {action, style}, null when the backup
        # does not match the current analysis (ranking_undo_view)
        "ranking_undo": ranking_undo_view(p, meta, raw),
    }
    return PlainJSON(view)


@owned.get("/projects/{pid}/sources")
def get_sources(request: Request, pid: str):
    """The ``sources`` of the project view alone, for the page's proxy poll (A754): the whole
    view carries every moment and its transcript."""
    _, found, _ = source_views(request, pid, project_dir(pid))
    return PlainJSON({"sources": found})


@owned.get("/projects/{pid}/status")
def get_status(request: Request, pid: str, pano: str | None = None):
    """What the page polls while another run holds the project or a 360 director preview
    renders, instead of the whole view (#1481)::

        {"busy": bool, "highlights_version": str | null, "pano": {...} | null}

    ``busy`` and ``highlights_version`` are the view's own (a run holds the project; what
    changes when highlights.json is rewritten, null without one): the page reads the whole
    view again when either differs from the view it shows. ``pano``: with ``?pano=<CLI id>``
    on a 360 project, that moment's ``pano`` as in the view (camera path flags and director
    preview, with its state and progress); else null."""
    p = project_dir(pid)
    version = highlights_version(p)
    view = None
    if pano is not None and read_meta(p).get("kind") == "360":
        listing = request.app.state.sources.entries(p)
        view = pano_views(request.app, pid, p, listing, pano).get(pano)
    return {
        "busy": project_busy(p, run_state(p, version is not None)),
        "highlights_version": version,
        "pano": view,
    }


@owned.get("/projects/{pid}/resume")
def resume_preview(pid: str):
    """What Resume would continue (``cutpoint resume --dry-run``), for the page to confirm:
    the command, how its last run ended, its steps' counts and the CLI's warnings."""
    p = project_dir(pid)
    result = resume_check(p)
    rec = result["outputs"].get("resume")
    rec = rec if isinstance(rec, dict) else {}
    steps, argv = rec.get("done_before"), rec.get("argv")
    return {
        "command": result.get("command"),
        # the command line Resume replays (a recorded --force or --out too), shown to confirm
        "argv": argv if isinstance(argv, list) and all(isinstance(a, str) for a in argv) else [],
        "status": rec.get("status_before"),
        "steps": steps if isinstance(steps, dict) else {},
        "warnings": [
            w["message"]
            for w in result.get("warnings") or []
            if isinstance(w, dict) and isinstance(w.get("message"), str)
        ],
    }


@owned.put("/projects/{pid}/review")
def put_review(request: Request, pid: str, body: dict[str, Any]):
    media, review_lock, sources = (
        request.app.state.media,
        request.app.state.review_lock,
        request.app.state.sources,
    )
    p = project_dir(pid)
    segments = validate_segments(body.get("segments"), sources.entries(p), media)
    joins = validate_joins(body["joins"]) if "joins" in body else None
    review = {"segments": segments, "updated": datetime.now().isoformat(timespec="seconds")}
    file = _own(p, f"{UI_DIR}/review.json")
    _ui_folder(p)  # a command-line project has no ui folder yet
    with review_lock:
        # the sequence's target length is saved by its own route: Save keeps it; a short
        # lock must not drop it, and a file that cannot be read is never written over
        try:
            saved = cache.retry_locked(lambda: _read_locked(file), file, "read")
        except FileNotFoundError:
            saved = None
        except (ValueError, OSError) as err:
            # the reason, naming the file as the page does (never its absolute path)
            if isinstance(err, OSError) and err.strerror:
                why = f"ui/review.json cannot be read: {err.strerror}"
            elif isinstance(err, OSError):
                # retry_locked's worded PermissionError (Windows) ends with its own instruction:
                # that one alone, in the page's words, then what it means for the sequence
                told = str(err).replace(str(file), "ui/review.json").replace("re-run", "save again")
                raise bad(f"{told.rstrip('.')}; the sequence was not saved", 409) from err
            else:  # read_json's ValueError
                why = str(err).replace(str(file), "ui/review.json")
            raise bad(
                f"{why.rstrip('.')}. Fix or delete ui/review.json (it keeps the "
                "sequence's target length and joins), then save again; the sequence was "
                "not saved",
                409,
            ) from err
        kept = _target_of(saved)
        if kept is not None:
            review["target"] = kept
        # a page that sends no joins (the AI Chat's Apply included) keeps them too
        joins = _joins_of(saved) if joins is None else joins
        if joins:
            review["joins"] = joins
        cache.save_json(file, review, remake=True)
        if ui_labels_on():  # #1077: which moments left the sequence or moved, for the labels
            before = saved.get("segments") if isinstance(saved, dict) else None
            was = before if isinstance(before, list) else []
            try:
                # ``moved``: the clips the user dragged or moved by key since the page's last
                # save; track takes from it only ids of this sequence, and only as moves
                labels.record_save(p, was, segments, body.get("moved"))
            except Exception as err:  # noqa: BLE001 - the sequence is saved: only a label is lost
                logger.warning("the labels' save record was not updated: %s", err)
    return review


@owned.put("/projects/{pid}/target")
def put_target(request: Request, pid: str, body: dict[str, Any]):
    """The sequence's target length in ``seconds`` (null clears it), kept in ``review.json``
    beside the segments; only a guide for the page's progress bar."""
    review_lock = request.app.state.review_lock
    p = project_dir(pid)
    if "seconds" not in body:
        raise bad("seconds is required (a number, or null to clear)")
    secs = body["seconds"]
    if secs is not None and not _valid_target(secs):
        raise bad(f"seconds must be a number above 0 and at most {TARGET_MAX_S}, or null")
    file = _own(p, f"{UI_DIR}/review.json")
    with review_lock:
        try:
            review = cache.read_json(file)
        except FileNotFoundError:
            review = {}
        except (ValueError, OSError):
            review = None
        if not isinstance(review, dict):  # never write over a sequence we could not read
            raise bad("ui/review.json could not be read; the target was not saved", 409)
        review = dict(review)
        if secs is None:
            if "target" not in review:
                return {"target": None}
            review.pop("target")
        else:
            review["target"] = float(secs)
        review.setdefault("segments", [])
        _ui_folder(p)  # a command-line project has no ui folder yet
        cache.save_json(file, review, remake=True)
    return {"target": review.get("target")}


@owned.post("/projects/{pid}/reveal")
def reveal_folder(pid: str, target: str = "sources"):
    """Show a project folder in the file manager: its videos, latest clips, final or the
    project folder itself (path from the project; ``target`` only picks which). It opens a
    partly deleted project's folder too: it changes nothing."""
    p = project_dir(pid, partly=True)
    if target == "sources":
        folder = source_folder(p)
        if folder is None:
            raise bad("the folder with this project's videos no longer exists", 404)
    elif target == "clips":
        exp = current_export(p)
        if exp is None:
            raise bad("nothing has been exported yet", 404)
        folder = p / exp["dir"]
    elif target == "outputs":
        if not output_names(p):
            raise bad("nothing has been assembled yet", 404)
        folder = p
    elif target == "project":  # AI Chat's link next to a reply naming a project file
        folder = p
    else:
        raise bad("unknown folder")
    opener = folder_opener()
    if opener is None:
        logger.info("cannot open %s: no file manager is available here", folder)
        raise bad("Opening folders isn't available on this machine", 501)
    try:
        opener(folder)
    except OSError as err:
        logger.warning("opening %s failed: %s", folder, err)
        raise bad(f"could not open the folder: {err.strerror or err}", 500) from err
    return {"path": str(folder)}


# -- delete a project (Settings) ---------------------------------------------------
def delete_blocker(app: FastAPI, p: Path) -> str | None:
    """Why ``p`` cannot be deleted now (a job, a run, an encode or a chat turn on it)."""
    jobs, media, previews, turns = (
        app.state.jobs,
        app.state.media,
        app.state.previews,
        app.state.assistant,
    )
    if any(j.status == "running" and j.project_id == p.name for j in list(jobs.jobs.values())):
        return "A job is running on this project; wait for it to finish or cancel it"
    if project_busy(p, run_state(p, True)) or projectdelete.locked(p):
        return "A Cutpoint run holds this project; wait for it to finish"
    if p in RERANKING:
        return "A ranking is being applied to this project; wait a moment"
    with previews.lock:
        lane = previews.lane
        if any(v is not None and v.project == p for v in (lane.running, *lane.queue)):
            return "A 360 preview is rendering for this project; wait for it to finish"
    if media.encoding_for(p) or any(t.status == "running" for t in turns.of(str(p))):
        return "The project is still preparing videos or answering in AI Chat; wait a moment"
    return None


def forget_project(app: FastAPI, p: Path) -> None:
    """Drop everything this run keeps per project for the folder ``p`` (it was deleted), so a
    project made later under the same name starts clean: the media lookups and source lists,
    proxies and 360 previews, the AI Chat's turns and edge planner, the remembered Undo view
    and the network-drive check. Its running chat turn, if any, is cancelled."""
    st = app.state
    st.lookups.forget(p)
    st.sources.forget(p)
    st.media.forget(p)
    st.previews.forget(p)
    st.planners.pop(p, None)
    st.assistant.clear(str(p))
    forget_undo_view(p)
    forget_network(p)


@owned_delete.get("/projects/{pid}/delete-plan")
def delete_plan(pid: str):
    """What deleting the project removes (``size`` bytes in ``files`` files; ``deleted``, the
    finals and timelines among them), the names of what stays (``kept``) and the damaged
    projects that keep videos here, each with the reason (``damaged``); each list holds at most
    :data:`MAX_KEPT_NAMES` entries of its ``*_count``. ``deleted_clips`` is non-zero when exported
    clips go (a count of clip files and whole clips folders, not of clips) and
    ``kept_unrecorded`` is the reason text of a file named like a final or QA file that stays
    because no record lists it (empty when none does), for the dialog's wording.
    ``partly_deleted``: the delete would keep something of Cutpoint's, so the project would stay
    listed as partly deleted. A partly deleted project has its plan as any other: a fresh one."""
    p = project_dir(pid, partly=True)
    plan = projectdelete.make_plan(p, protected_sources(p))
    return {
        "partly_deleted": plan.will_be_partly_deleted,
        "deleted_clips": deleted_clips(plan),
        "kept_unrecorded": projectdelete.NOT_RECORDED
        if any(projectdelete.NOT_RECORDED in x for x in plan.kept)
        else "",
        "name": plain_text(str(read_meta(p).get("name") or pid)),
        "size": plan.size,
        "files": plan.files,
        "deleted": [valid_text(x) for x in plan.deleted[:MAX_KEPT_NAMES]],
        "deleted_count": len(plan.deleted),
        "kept": [valid_text(x) for x in plan.kept[:MAX_KEPT_NAMES]],
        "kept_count": len(plan.kept),
        "damaged": plan.damaged[:MAX_KEPT_NAMES],
        "damaged_count": len(plan.damaged),
    }


@owned_delete.delete("/projects/{pid}")
def delete_project(request: Request, pid: str, body: dict[str, Any] | None = None):
    """Delete the project's own files (:mod:`cutpoint.projectdelete`) to the Recycle Bin /
    Trash, or for good with ``permanent``. 409 with ``code`` ``no_trash`` when the trash
    cannot be trusted with them, for the page to ask before it sends ``permanent``.

    ``partly_deleted``: something of Cutpoint's stayed, so the project stays listed with only
    Delete (:func:`~cutpoint.ui.files.partly_deleted`); ``marker`` ``"failed"`` with
    ``marker_reason`` when that mark could not be written (``highlights.json``, and ``ui/`` but
    where the trash took it, then stay as they were, so the project stays listed and a later
    delete finishes it). A partly deleted project is deleted as any other, from a fresh plan."""
    app, jobs, lookups = request.app, request.app.state.jobs, request.app.state.lookups
    permanent = _flag(body or {}, "permanent")
    p = project_dir(pid, partly=True)
    protected = protected_sources(p)  # before the lock: a slow path must not hold it
    # The mark and the check run under the jobs lock, the move (it can take long) after it:
    # once marked, project_dir answers 409 and start_job refuses a request that resolved the
    # folder before, so nothing starts on the project while its files go.
    with jobs.lock:
        p = project_dir(pid, partly=True)  # again: a delete that ran first may have removed it
        DELETING.add(p)  # every other route on the project answers 409 meanwhile
    removing = False  # files may have gone: what this run keeps for the project is stale
    try:
        with jobs.lock:
            if why := delete_blocker(app, p):
                raise bad(why, 409)
        plan = projectdelete.make_plan(p, protected)
        try:
            with folders.swap_lock(p / runstate.LOCK_NAME, p):
                removing = True
                projectdelete.remove_items(plan, permanent=permanent)
        except FolderBusyError as err:
            raise bad(BUSY_TEXT, 409) from err
        except projectdelete.NoTrash as err:
            removing = getattr(err, "moved", False)  # True: the trash refused after a move
            logger.warning("could not move %s to the trash: %s", p, err)
            return JSONResponse(
                {
                    "detail": f"The Recycle Bin / Trash cannot be used: {valid_text(str(err))}.",
                    "code": "no_trash",
                },
                status_code=409,
            )
        except PermissionError as err:
            logger.warning("deleting %s failed: %s", p, err)
            name = in_use_name(err)
            # remove_items set plan.kept to what is left: the page can say how much stayed
            return JSONResponse(
                {"detail": refused_text(err, name)} | left(plan, removing),
                status_code=409,
            )
        except OSError as err:
            logger.warning("deleting %s failed: %s", p, err)
            return JSONResponse(
                {"detail": f"could not delete the project: {valid_text(str(err.strerror or err))}"}
                | left(plan, removing),
                status_code=500,
            )
        projectdelete.remove_folder(p)
    finally:
        lookups.forget(p)  # before the 409 ends: the media routes check it again
        with jobs.lock:
            DELETING.discard(p)
        if removing:
            forget_project(app, p)
    return {
        "deleted": pid,
        "kept": len(plan.kept),
        # what stayed, as the dialog listed it (relative to the project folder)
        "kept_names": kept_names(plan),
        **marked(plan),
    }


def kept_names(plan: projectdelete.Plan) -> list[str]:
    """What stayed, as the dialog listed it, cut at :data:`MAX_KEPT_NAMES` (the same lines, in
    the same order, as the project list entry and the marker carry)."""
    return [valid_text(x) for x in plan.kept[:MAX_KEPT_NAMES]]


def deleted_clips(plan: projectdelete.Plan) -> int:
    """How many items of ``plan`` are exported clips that go (a whole folder counts one): a
    clips folder that goes whole (:attr:`Plan.stamped`, not a ``<clips>_qa`` folder of QA files)
    or a file of a clips folder whose ``manifest.json`` goes with it (the folder's other files
    stayed)."""
    items = set(plan.items)
    return sum(
        1
        for i in plan.items
        if (i in plan.stamped and not i.name.endswith("_qa"))
        or (i.name != MANIFEST and i.parent != plan.project and i.parent / MANIFEST in items)
    )


def left(plan: projectdelete.Plan, removing: bool) -> dict[str, Any]:
    """``{"kept": N, "partly_deleted": ...}`` (:func:`marked`) for a failed delete's reply once
    removal started (:func:`remove_items` then set ``plan.kept`` to what is left and the
    marker); empty when the lock failed first: everything is still there, more than
    ``plan.kept`` counts."""
    if not removing:
        return {}
    return {"kept": len(plan.kept), "kept_names": kept_names(plan), **marked(plan)}


def marked(plan: projectdelete.Plan) -> dict[str, Any]:
    """What a delete reply says of the marker (:func:`cutpoint.projectdelete.remove_items`):
    ``partly_deleted``, and ``marker`` ``"failed"`` with its ``marker_reason`` when it could not
    be written. ``partly_deleted`` is what the list then shows (the marker as
    :func:`~cutpoint.ui.files.partly_deleted` reads it), so the two never disagree."""
    shown = plan.project is not None and partly_deleted(plan.project) is not None
    out: dict[str, Any] = {"partly_deleted": plan.partly_deleted and shown}
    if plan.marker_error:
        out |= {"marker": "failed", "marker_reason": valid_text(plan.marker_error)}
        if plan.marker_reason_short:  # the page prefers it: the long text is for the log
            out["marker_reason_short"] = valid_text(plan.marker_reason_short)
    return out


ACCESS_DENIED = 5  # Windows error: the file is read-only or not ours to remove (32/33: in use)


def refused_text(err: OSError, name: str | None) -> str:
    """The 409 ``detail`` for a file the delete could not remove. Windows says "access denied"
    (``winerror`` 5) for a read-only file and a sharing violation (32) for one in use: only the
    first is worded as read-only. Any other error, also one without a ``winerror``, keeps the
    "in use" wording (a pure function of the exception, so it runs on every OS)."""
    what = f" ({valid_text(name)})" if name else ""
    if getattr(err, "winerror", None) == ACCESS_DENIED:
        return (
            f"A file could not be removed{what}: it is read-only or not permitted; "
            "change that and try again."
        )
    return f"A file is in use{what}; close it and try again."


def in_use_name(err: OSError) -> str | None:
    """The name of the file ``err`` says is in use, else None. A trash call of several paths
    (send2trash on Windows) gives them all as ``filename``, the first often gone already, and
    on Windows in their short 8.3 form: one is named only when it is the only one still there
    (or, of several, the only one :func:`is_held` finds held), is a file and its long name can
    be found. A folder or a link among several left paths gives no name: a file inside it may
    be held too, so "exactly one" cannot be known. Any doubt gives no name."""
    f = err.filename
    if isinstance(f, (list, tuple)):
        there = [Path(x) for x in f if isinstance(x, (str, Path)) and os.path.lexists(x)]
        if len(there) > 1:  # the call stopped at the first file in use and left the rest
            try:
                if any(x.is_symlink() or not x.is_file() for x in there):
                    return None
                there = [x for x in there if is_held(x)]
            except Exception:  # noqa: BLE001 - the error handler must never raise
                return None
        if len(there) != 1 or there[0].is_dir():  # a folder: some file inside is in use
            return None
        name = Path(long_name(str(there[0])) or "").name
        return name if name and not re.search(r"~\d", name) else None  # still an 8.3 alias
    return Path(f).name if isinstance(f, (str, os.PathLike)) and f else None


def is_held(path: Path) -> bool:
    """``path``, a plain file (not a folder, not a link), is held by another process so that
    it cannot be deleted. Windows only (elsewhere no process locks a file): ``CreateFileW`` asks
    for DELETE access, sharing read, write and delete, and opens the existing file only; a file
    a player holds without share-delete refuses it (sharing violation). The handle reads,
    writes and renames nothing and is closed at once, so the file is not changed."""
    if os.name != "nt":
        return False
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode):  # a folder, link or device
        return False
    import ctypes  # noqa: PLC0415 - Windows only
    from ctypes import wintypes  # noqa: PLC0415

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    create = kernel.CreateFileW
    create.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    delete_access, share_all, open_existing, open_reparse = 0x10000, 0x7, 3, 0x00200000
    handle = create(str(path), delete_access, share_all, None, open_existing, open_reparse, None)
    if handle in (None, ctypes.c_void_p(-1).value):  # INVALID_HANDLE_VALUE
        return ctypes.get_last_error() == 32  # ERROR_SHARING_VIOLATION
    kernel.CloseHandle(handle)
    return False


def long_name(path: str) -> str | None:
    """``path`` with its 8.3 short names spelled long (Windows ``GetLongPathNameW``: it reads the
    folders, opens no handle on the file), else None; ``path`` as is elsewhere."""
    if os.name != "nt":
        return path
    import ctypes  # noqa: PLC0415 - Windows only

    get = ctypes.WinDLL("kernel32").GetLongPathNameW  # type: ignore[attr-defined]
    get.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
    get.restype = ctypes.c_uint32
    size = get(path, None, 0)
    buf = ctypes.create_unicode_buffer(size)
    if not size or not (got := get(path, buf, size)) or got >= size:
        return None
    return buf.value
