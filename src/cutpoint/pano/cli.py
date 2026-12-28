"""``cutpoint 360 scan | analyze | status | director | stitch | qa | repair``.

Optional 360-camera (Insta360 X3) module. Typical flow (rendering itself
happens in ``cutpoint clips`` / ``cutpoint extend``)::

    cutpoint 360 scan /media/x3/360 --out trip-360               # pano.json, IMU, calibration
    cutpoint 360 analyze trip-360 --style action-cam              # views + analyze + events
    cutpoint clips trip-360 --max-total 150                       # 360 clips rendered flat
    cutpoint extend projects/trip-360/clips --seconds 4
    cutpoint assemble projects/trip-360/clips_ext4s --loudnorm

On Windows, paths such as ``D:\\Videos\\360`` and ``projects\\trip-360\\clips`` work too.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from cutpoint import cache, jsonout, progress, runstate
from cutpoint.projectfiles import EVENTS_JSON, HIGHLIGHTS, MANIFEST, MIX_SEGMENTS, PANO_TIMINGS
from cutpoint.utils import file_stamp, parse_size, positive_float, positive_int

logger = logging.getLogger("cutpoint")
# Event layers ``cutpoint 360 analyze`` runs after the analysis.
EVENT_LAYERS = ("audio", "voice", "visual", "crash")


def _project(arg: str) -> Path:
    from cutpoint.config import resolve_project_path  # noqa: PLC0415

    return resolve_project_path(arg)


def _folder(arg: str, project: Path | None = None) -> Path:
    """A clips folder argument: resolved like other clip-folder arguments
    (absolute, relative to the current folder, ``projects/...``), else
    ``<project>/<arg>`` when ``project`` is given (``--from-clips``).

    Raises:
        FileNotFoundError: If none of these is an existing folder.
    """
    from cutpoint.config import resolve_project_path  # noqa: PLC0415

    path = resolve_project_path(arg, bare_names=False)
    if path.is_dir():
        return path
    if project is not None and (project / arg).is_dir():
        return project / arg
    raise FileNotFoundError(f"clips folder not found: {path}")


def _require_detector() -> None:
    """Fail before any work when the Faster R-CNN detector cannot load: torch or torchvision
    (the events extra) or its checkpoint is missing."""
    from cutpoint.events.visual import require_detector  # noqa: PLC0415

    require_detector()


def _segments_file(project: Path, arg: str) -> Path:
    """A ``--segments`` file: resolved like ``--from-clips``, else ``<project>/<arg>``."""
    from cutpoint.config import resolve_project_path  # noqa: PLC0415

    path = resolve_project_path(arg, bare_names=False)
    return path if path.is_file() or not (project / arg).is_file() else project / arg


def _no_pano(project: Path) -> FileNotFoundError:
    return FileNotFoundError(
        f"{project / 'pano.json'} not found or empty; run "
        "`cutpoint 360 scan <camera folder> --out <project>` first"
    )


def _clips(project: Path) -> list[Any]:
    from cutpoint.pano.project import load  # noqa: PLC0415

    clips = list(load(project).values())
    if not clips:
        raise _no_pano(project)
    return sorted(clips, key=lambda c: (c.start_local, c.clip_id))


def _set_folder_project(folder: Path) -> None:
    """For --json: the project of a clips folder or of a director folder
    (``<project>/pano_paths/<name>``)."""
    if not jsonout.active():
        return
    full = Path(os.path.abspath(folder))  # noqa: PTH100 - resolve() turns a mapped drive into UNC
    if full.parent.name == "pano_paths":
        jsonout.set_project(full.parent.parent)
        return
    from cutpoint.cli import _set_clips_project  # noqa: PLC0415 - cli imports this module

    _set_clips_project(folder)


TIMINGS_FILE = PANO_TIMINGS
STALE_TIMINGS_KEPT = "stale_timings_kept"  # --json warning: an earlier run's timings not removed
DUPLICATE_CLIP_NUMBERS = "duplicate_clip_numbers"  # --json warning: recordings share a number
SAME_STAMP_RECORDINGS = "same_stamp_recordings"  # --json warning: cameras share date+time+number


def _timing(project: Path, key: str, value: Any) -> None:
    """Merge one key into ``pano_timings.json`` (standalone ``360 scan``)."""
    path = project / TIMINGS_FILE
    data = cache.load_json(path) or {}
    data[key] = value
    cache.save_json(path, data)


def _save_timings(project: Path, timings: dict[str, Any], t_start: float) -> None:
    """Write this ``360 analyze`` run's ``pano_timings.json`` (no keys of an earlier run):
    ``views``, ``analyze_s``, ``events_s``, ``paths_s``, ``scan_s`` (with ``--scan``) as
    far as the run got, and ``total_s``, the seconds since the run started."""
    timings["total_s"] = round(time.perf_counter() - t_start, 1)
    cache.save_json(project / TIMINGS_FILE, timings)


def _save_views_only_timings(project: Path, timings: dict[str, Any], t_start: float) -> None:
    """``360 analyze --views-only`` leaves highlights.json as it was, so an earlier run's
    ``pano_timings.json`` that times an analysis (``analyze_s``) still describes it: keep its
    keys (its ``total_s`` and ``scan_s`` too), with this run's ``views`` and ``views_only_s``,
    the seconds of this run (its scan included). Without one (none, a standalone ``360
    scan``'s, a views-only run's, an older file without ``analyze_s``), write this run's as
    :func:`_save_timings` does."""
    path = project / TIMINGS_FILE
    earlier = cache.load_json(path)
    if not (isinstance(earlier, dict) and "analyze_s" in earlier):
        _save_timings(project, timings, t_start)
        return
    earlier["views"] = timings["views"]
    earlier["views_only_s"] = round(time.perf_counter() - t_start, 1)
    cache.save_json(path, earlier)


def _stamp(path: Path) -> tuple[int, int, int] | None:
    """``(inode, mtime_ns, size)`` of ``path``, or None if it cannot be stat-ed: an atomic
    rewrite (a rename over it) changes it."""
    stamp = file_stamp(path)
    return None if stamp is None else (stamp[2], stamp[0], stamp[1])


def _drop_timings(project: Path) -> None:
    """Remove a ``pano_timings.json`` that describes another analysis than the project's.
    If it cannot be removed (held open on Windows), only warn (``stale_timings_kept`` with
    ``--json``), so the run's own error is never hidden. Either way ``outputs.timings`` is
    null: no file of this run is there."""
    path = project / TIMINGS_FILE
    jsonout.output("timings", None)
    try:
        cache.retry_locked(partial(path.unlink, missing_ok=True), path, "delete")
    except OSError as err:
        message = f"{path} of an earlier analysis not removed: {err}"
        logger.warning("%s", message)
        jsonout.warn(STALE_TIMINGS_KEPT, message, [path])


# --------------------------------------------------------------------------- commands
def cmd_scan(a: argparse.Namespace) -> None:
    """Discover clips, read trailers and IMU orientation, write pano.json."""
    project = _project(a.out)
    jsonout.set_project(project)
    _scan(project, a.folders, force=a.force)


def _scan(
    project: Path,
    folders: list[str],
    force: bool = False,
    only: list[str] | None = None,
    allow_empty: bool = True,
    timings: dict[str, Any] | None = None,
) -> int:
    """:func:`cmd_scan` into ``project``; with ``only``, just those clips (ids or numbers,
    see :func:`cutpoint.pano.x3.select`; their orientation alone is read). Returns the number
    of clips. ``scan_s`` goes to ``timings`` when given (``360 analyze --scan`` saves it),
    else into ``pano_timings.json``.

    Raises:
        FileNotFoundError: If no clip matches and not ``allow_empty`` (nothing is written).
    """
    from cutpoint.insta360 import imu_source  # noqa: PLC0415
    from cutpoint.pano import geometry as G  # noqa: PLC0415
    from cutpoint.pano import project as P  # noqa: PLC0415
    from cutpoint.pano.x3 import duplicate_numbers, same_stamp, scan, select  # noqa: PLC0415

    t0 = time.perf_counter()
    clips = []
    for d in folders:
        clips += scan(Path(os.path.abspath(d)))  # noqa: PTH100 - as _set_folder_project
    if only:  # over the whole project: a number its pano.json has too is not unique
        scanned = {P.norm(c.source) for c in clips}
        known = [c for k, c in P.load(project).items() if k not in scanned]
        picked = {id(c) for c in select(clips + known, only, "--only")}
        clips = [c for c in clips if id(c) in picked]
    if not clips and not allow_empty:
        what = f"clip {', '.join(only)}" if only else "clips"
        raise FileNotFoundError(f"no Insta360 X3 {what} found in {', '.join(folders)}")
    for i, c in enumerate(clips):
        progress.update(progress.fraction(i, len(clips)), f"clip {c.clip_id}")
        i00 = imu_source(Path(c.source))
        if i00 is None:
            continue
        o = G.orientation(Path(c.source), i00, c.fps, max(c.frames, 1), force=force)
        tilt = [o.tilt_deg(t) for t in o.t[:: max(1, len(o.t) // 50)]]
        c.meta["orientation"] = {
            "imu_hz": o.meta.get("imu_hz"),
            "median_tilt_deg": round(float(sorted(tilt)[len(tilt) // 2]), 1),
        }
    path = P.save(project, clips)
    saved = list(P.load(project).values())  # the ids over the whole project
    ids = {P.norm(c.source): c.clip_id for c in saved}
    for c in clips:
        c.clip_id = ids.get(P.norm(c.source), c.clip_id)
    dups = duplicate_numbers(saved)
    if dups:
        message = (
            "more than one recording has clip number "
            + "; ".join(f"{n} ({', '.join(ids)})" for n, ids in dups.items())
            + ": name these clips by their id in --clips and --only"
        )
        logger.warning("%s", message)
        jsonout.warn(
            DUPLICATE_CLIP_NUMBERS,
            message,
            [Path(c.source) for c in saved if c.number in dups],
        )
    same = same_stamp(saved)
    if same:
        message = (
            "recordings in more than one folder have the same date, time and clip number "
            "(two cameras started together?): "
            + "; ".join(f"{r} ({', '.join(ids)})" for r, ids in same.items())
            + ". Each is a clip of its own with its folder in the id: name these clips so in "
            "--clips and --only. Stitch both again (`360 stitch <project> --clips <ids>`); an "
            "earlier VID_<stamp>_NNN.equirect.mp4 is not used and can be deleted"
        )
        logger.warning("%s", message)
        jsonout.warn(
            SAME_STAMP_RECORDINGS,
            message,
            [Path(c.source) for c in saved if c.recording_id in same],
        )
    el = round(time.perf_counter() - t0, 1)
    if timings is None:
        _timing(project, "scan_s", el)
    else:
        timings["scan_s"] = el
    width = max([4, *(len(c.clip_id) for c in clips)])
    logger.info(
        "%-*s %-5s %8s %7s %9s %6s  %s",
        width,
        "clip",
        "mode",
        "duration",
        "frames",
        "insv GB",
        "tilt",
        "proxy",
    )
    for c in clips:
        logger.info(
            "%-*s %-5s %7.1fs %7d %9.2f %5.0f°  %s",
            width,
            c.clip_id,
            c.mode,
            c.duration,
            c.frames,
            c.bytes_insv / 1e9,
            c.meta.get("orientation", {}).get("median_tilt_deg") or 0,
            Path(c.lrv).name if c.lrv else "(none)",
        )
    total = sum(c.duration for c in clips)
    jsonout.output("pano", path)
    jsonout.output("timings", project / TIMINGS_FILE)
    jsonout.output(
        "clips",
        [
            {
                "id": c.clip_id,
                "mode": c.mode,
                "duration": round(c.duration, 3),
                "frames": c.frames,
                "insv": [Path(f) for f in c.insv],
                "insv_bytes": c.bytes_insv,
                "lrv": Path(c.lrv) if c.lrv else None,
            }
            for c in clips
        ],
    )
    jsonout.output("count", len(clips))
    jsonout.output("total_seconds", round(total, 3))
    logger.info(
        "%d clips, %.1f min, %.1f GB of .insv; wrote %s in %.1fs",
        len(clips),
        total / 60,
        sum(c.bytes_insv for c in clips) / 1e9,
        path,
        el,
    )
    return len(clips)


def cmd_analyze(a: argparse.Namespace) -> None:
    """Proxy views, then the normal action-cam analysis + events on the .lrv files (``--scan``: the
    scan of :func:`cmd_scan` first). Steps: :data:`cutpoint.progress.PANO_STEPS`."""
    project = _project(a.project)
    jsonout.set_project(project)
    kept: list[Any] = []  # the views' CLIP, reused by the crash dense confirm (#376)
    try:
        with progress.run(progress.PANO_STEPS) as steps:
            _analyze(a, project, steps, kept)
    finally:
        for enc in kept:  # a step failed before the crash layer closed it (else a no-op)
            enc.close()


def _analyze(a: argparse.Namespace, project: Path, steps: progress.Run, kept: list[Any]) -> None:
    """:func:`cmd_analyze`, reporting to ``steps``. The views' CLIP model goes to ``kept``
    when the crash layer will use it; the caller closes it."""
    from cutpoint.analyze import (  # noqa: PLC0415
        analyze,
        report_highlights,
    )
    from cutpoint.reanalyze import reanalyze_if_reachable  # noqa: PLC0415
    from cutpoint.styles import get_style  # noqa: PLC0415

    t_start = time.perf_counter()  # total_s: the whole run, scan included
    timings: dict[str, Any] = {}  # this run's pano_timings.json, saved on each return
    if not a.scan:
        steps.skip("scan", "pano.json from an earlier scan")
    clips = [] if a.scan else _clips(project)
    if not (a.no_events or a.views_only):  # fail on a missing extra / model before the long steps
        from cutpoint.events.pipeline import preflight  # noqa: PLC0415

        preflight(EVENT_LAYERS)
    if a.scan:
        _require_detector()  # the views of the new clips need it: fail before the scan
        with steps.step("scan"):
            _scan(project, a.scan, only=a.only, allow_empty=False, timings=timings)
        clips = _clips(project)
        runstate.project_made(project)  # a new project: lock and record it, now it exists
    clips = [c for c in clips if c.lrv]
    if a.only:
        from cutpoint.pano.x3 import select  # noqa: PLC0415

        clips = select(clips, a.only, "--only")
    keep = False  # CLIP waits on the CPU only when the crash dense confirm will embed frames
    if not (a.no_events or a.views_only):
        from cutpoint.crash import ClipEncoder, dense_needs_run  # noqa: PLC0415

        keep = dense_needs_run([Path(c.lrv or c.source) for c in clips])

    def handoff(models: Any) -> None:
        kept.append(ClipEncoder.from_visual(models))

    t0 = time.perf_counter()
    with steps.step("views"):
        st = _views(clips, a, handoff if keep else None)
    timings["views"] = {**st, "total_s": round(time.perf_counter() - t0, 1)}
    jsonout.output("timings", project / TIMINGS_FILE)
    jsonout.output("views", {k: st.get(k) for k in ("cached", "computed")})
    if a.views_only:
        for step in ("analyze", "events"):
            steps.skip(step, "--views-only")
        _save_views_only_timings(project, timings, t_start)
        return
    from cutpoint.pano.project import default_style  # noqa: PLC0415

    highlights = project / HIGHLIGHTS
    before = _stamp(highlights)
    try:  # once highlights.json changed, a failure must not leave an earlier run's timings
        t1 = time.perf_counter()
        with steps.step("analyze"):
            analyze(
                [Path(c.lrv or c.source) for c in clips],
                get_style(a.style or default_style()),
                project,
                vision=False,
                vision_detect=False,  # 360 runs send no frames for detection either
                model=a.model,
                language=a.language,
                use_scenes=False,
                batch_size=a.batch_size,
                crash_moments=False,  # 360 projects: crashes are no moments (#486)
                telemetry_fallback=False,  # 360 footage stays action-cam (#939)
            )
        timings["analyze_s"] = round(time.perf_counter() - t1, 1)
        if a.no_events:
            steps.skip("events", "--no-events")
            _plan_paths(project, timings)
            _save_timings(project, timings, t_start)
            return
        from cutpoint.events.pipeline import run_events  # noqa: PLC0415

        t2 = time.perf_counter()
        with steps.step("events"):
            run_events(
                project,
                layers=EVENT_LAYERS,
                encoder=kept[0] if kept else None,
                batch_size=a.batch_size,
            )
            rescored = reanalyze_if_reachable(project)
        timings["events_s"] = round(time.perf_counter() - t2, 1)
        jsonout.output("events", project / EVENTS_JSON)
        _plan_paths(project, timings)
        _save_timings(project, timings, t_start)
    except BaseException:  # Ctrl+C too (one held until analyze's commit included); re-raised
        if _stamp(highlights) != before:
            _drop_timings(project)
        raise
    if rescored is None:  # footage went offline: highlights.json lacks the events
        jsonout.warn(
            "events_not_in_highlights",
            "a source is not reachable: highlights.json lacks the events; rerun "
            f"cutpoint 360 analyze {a.project} once the footage is back",
            [project / HIGHLIGHTS],
        )
        logger.info(
            "360 analysis done in %.0fs without the events in highlights.json; "
            "rerun cutpoint 360 analyze %s once the footage is back",
            time.perf_counter() - t0,
            a.project,
        )
        return
    report_highlights(project, rescored)  # re-ranked with the events
    logger.info(
        "360 analysis done in %.0fs; next: cutpoint clips %s", time.perf_counter() - t0, a.project
    )


def _views(clips: list[Any], a: argparse.Namespace, handoff: Any) -> dict[str, Any]:
    """The view layer of ``clips``, in batches of ``--batch-size`` clips (its models closed
    between two; ``handoff`` only in the last); the stats of one run."""
    from cutpoint.events.common import free_torch  # noqa: PLC0415
    from cutpoint.events.pipeline import merge_stats  # noqa: PLC0415
    from cutpoint.pano import views  # noqa: PLC0415

    parts = progress.batches(clips, a.batch_size)
    st: dict[str, Any] = {}
    for k, part in enumerate(parts):
        if k:  # a batch boundary: run_layer closed the models of the batch before
            free_torch()
            progress.continuing("views", k * a.batch_size, len(clips))
        last = handoff if k == len(parts) - 1 else None
        start = k * a.batch_size
        # each batch's progress in its share of the step (one batch: as run_layer reports it)
        bar = (
            progress.share(100 * start / len(clips), 100 * (start + len(part)) / len(clips))
            if len(parts) > 1
            else contextlib.nullcontext()
        )
        with bar:
            got = views.run_layer(list(part), force=a.force_views, handoff=last)
        st = merge_stats(st, got) if k else got
    return st


def _plan_paths(project: Path, timings: dict[str, Any]) -> None:
    """Director paths of the candidates, for previews and diagnostics
    (:func:`cutpoint.pano.candidates.cache_candidate_paths`); never fails the analysis.
    Their seconds go to ``timings["paths_s"]``.
    ``--json``: ``candidate_paths`` (``dir``, counts and ``flags``: code -> candidates)."""
    from cutpoint.pano.candidates import cache_candidate_paths  # noqa: PLC0415

    try:
        st = cache_candidate_paths(project)
    except Exception as err:  # noqa: BLE001 - a path never fails the analysis
        logger.warning("Director paths not planned: %s: %s", type(err).__name__, err)
        return
    timings["paths_s"] = st["seconds"]
    jsonout.output("candidate_paths", st)


def _log_sdk_status() -> dict[str, Any]:
    """Log the SDK status; returns it (:func:`~cutpoint.pano.stitch.sdk_status`)."""
    from cutpoint.pano.stitch import sdk_status  # noqa: PLC0415

    s = sdk_status()
    origin = {
        "env": "CUTPOINT_INSTA360_SDK",
        "config": "pano.sdk_exe",
        "auto": "auto-detected",
    }.get(s["origin"], s["origin"])
    if s["exe"] is None:
        logger.info(
            "SDK: not found (set pano.sdk_exe / CUTPOINT_INSTA360_SDK, or extract it "
            "under <CUTPOINT_HOME>/sdk/insta360/)"
        )
    elif not s["found"]:
        logger.info("SDK: %s (%s): MISSING", s["exe"], origin)
    else:
        logger.info(
            "SDK: %s (%s), version %s, %s",
            s["exe"],
            origin,
            s["version"] or "unknown",
            f"runs (-help in {s['help_seconds']:.1f}s)"
            if s["runs"]
            else f"probe TIMED OUT (the GPU may be busy): {s['error']}"
            if s.get("timed_out")
            else f"does NOT run: {s['error']}",
        )
    return s


def cmd_status(a: argparse.Namespace) -> None:
    """The SDK, then per clip: files, cached layers and the render source that would be used."""
    from cutpoint.pano.project import find_studio_export, sdk_output  # noqa: PLC0415
    from cutpoint.pano.views import track_pending, views_current  # noqa: PLC0415

    s = _log_sdk_status()
    jsonout.output(
        "sdk", {k: s.get(k) for k in ("exe", "origin", "found", "runs", "version", "timed_out")}
    )
    if not a.project:
        return
    project = _project(a.project)
    jsonout.set_project(project)
    runstate.heal(project)  # a save a kill stopped midway is undone before the files are read
    report = []
    for c in _clips(project):
        sdk = sdk_output(c)
        studio, why = find_studio_export(c)
        # The same precedence as resolve_source("auto"): sdk > studio > dfisheye.
        if sdk.is_file():
            mode, render_file = "sdk", sdk
        elif studio:
            mode, render_file = "studio", Path(studio)
        else:
            mode, render_file = "dfisheye (preview)", None
        pv = bool(c.lrv) and views_current(Path(c.source))
        # A layer with no orientation track yet (the track version was raised by an update) is
        # taken as it is until the track exists; it may then be rejected. Fusing the track
        # reads the IMU, which this command does not do: the layer is not reported as present.
        unchecked = pv and track_pending(Path(c.source))
        pv = pv and not unchecked
        report.append(
            {
                "id": c.clip_id,
                "mode": c.mode,
                "duration": round(c.duration, 3),
                "views": pv,
                "render": mode.split(" ")[0],
                "render_file": render_file,
            }
        )
        logger.info(
            "%s %-5s %7.1fs views:%-4s render: %-18s %s",
            c.clip_id,
            c.mode,
            c.duration,
            "yes" if pv else "old?" if unchecked else "no",
            mode,
            render_file or why,
        )
    jsonout.output("clips", report)


def _selected_segments(project: Path, a: argparse.Namespace) -> list[dict[str, Any]]:
    from cutpoint.clips import load_segments  # noqa: PLC0415
    from cutpoint.planning import select_moments, warn_ad_in_pick  # noqa: PLC0415

    if a.segments:
        chosen = load_segments(_segments_file(project, a.segments))
    else:
        chosen, _ = select_moments(project, top=a.top, ids=a.ids)
    warn_ad_in_pick(project, chosen, ids=bool(a.ids) and not a.segments, segments=bool(a.segments))
    return chosen


def director_params(items: list[str] | None) -> dict[str, Any] | None:
    """User director settings: ``pano.director`` in config.json, then ``--param k=v``
    (360 director only), validated; None when neither sets anything (the defaults).

    They are applied per segment after the ``kind`` tweaks (``compute_path(overrides=)``).

    Raises:
        ValueError: On an unknown field, a bad value or a non-object ``pano.director``.
    """
    from cutpoint.pano import director as D  # noqa: PLC0415

    merged = {**D.config_overrides(), **D.parse_param_args(items or [])}
    if not merged:
        return None
    p = D.with_params(D.DirectorParams(), merged)  # validate once, up front
    logger.info("director params: %s", ", ".join(f"{k}={getattr(p, k)}" for k in merged))
    return merged


def _plan_key(
    clip_id: str | None,
    start: float,
    end: float,
    kind: Any,
    vertical: bool | None,
    p: Any,
    fwd: Any = None,
    prompts: str | None = None,
    inputs: Any = None,
) -> str:
    """What a director path depends on; ``fwd``: the clip's forward axis when not the
    default (an upright clip); ``prompts``: the activity captions' key
    (:func:`cutpoint.pano.candidates.prompts_key`); ``inputs``: the identity of the cached
    layers it was planned on (:func:`_layer_inputs`), so a recomputed view, voice or
    orientation cache plans it anew (A212)."""
    seg = [clip_id, round(start, 3), round(end, 3), kind, vertical]
    extra = ([fwd] if fwd is not None else []) + ([{"prompts": prompts}] if prompts else [])
    extra += [{"inputs": inputs}] if inputs is not None else []
    return json.dumps([seg, p, *extra], sort_keys=True)


def _layer_inputs(source: str) -> Any:
    """:func:`cutpoint.pano.candidates._inputs` of a clip's source (JSON-normalised, as read
    back from a path file), or None when the source is not reachable."""
    from cutpoint.pano.candidates import _inputs  # noqa: PLC0415

    try:
        return json.loads(json.dumps(_inputs(Path(source))))
    except OSError:
        return None


def _axis_key(fwd: Any, wearer: Any) -> Any:
    """``fwd`` of :func:`_plan_key`: ``None`` for the default axis, else the axis and the
    upright wearer model (``geometry.UPRIGHT_WEARER``; upright paths planned with another
    wearer model are re-planned)."""
    return None if fwd is None else [fwd, wearer]


def _reusable(out_dir: Path) -> dict[str, tuple[str, dict[str, Any]]]:
    """Plan key -> ``(stem, path)`` of the current-version path JSONs in ``out_dir``."""
    from cutpoint.pano.director import PATH_VERSION, validate_path  # noqa: PLC0415

    found = {}
    for f in sorted(out_dir.glob("[0-9][0-9][0-9]_*.json")):
        path = cache.load_json(f)
        if not isinstance(path, dict) or path.get("version") != PATH_VERSION or "vl" in path:
            continue
        try:
            validate_path(path)
        except ValueError as err:  # planned anew; the file is kept as a backup
            logger.warning("%s: not a usable camera path (%s); planned anew", f, err)
            continue
        seg = path.get("segment") or {}
        key = _plan_key(
            path.get("clip"),
            seg.get("start", -1),
            seg.get("end", -1),
            path.get("kind"),
            path.get("vertical"),
            path.get("params"),
            _axis_key(path.get("forward_axis"), path.get("wearer_model")),
            path.get("prompts"),
            path.get("inputs"),
        )
        found[key] = (f.stem, path)
    return found


def _upright_views(clip: Any, seen: dict[str, bool]) -> bool:
    """Whether an upright clip's view layer is current (``seen`` caches it per clip). A path
    planned without it records no wearer model, so it is planned again once ``360 analyze``
    has recomputed the views; a WARNING says so once per clip. A clip without an ``.lrv``
    never gets a view layer (``360 analyze`` samples the proxy), so its paths are final."""
    from cutpoint.pano.views import views_current  # noqa: PLC0415

    if not clip.lrv:
        return True
    src = str(clip.source)
    if src not in seen:
        seen[src] = views_current(Path(src))
        if not seen[src]:
            logger.warning(
                "%s: no current view layer (upright clip); its paths are planned without it "
                "and planned again after `cutpoint 360 analyze`",
                Path(src).name,
            )
    return seen[src]


def _without_vl(path: Any) -> Any:
    """``path`` without its ``vl`` answers (they and their timing differ on every run)."""
    return {k: v for k, v in path.items() if k != "vl"} if isinstance(path, dict) else path


def _save_path(
    out_dir: Path, stem: str, path: dict[str, Any], rendering: bool, carried: set[str]
) -> Path | None:
    """Write ``<stem>.json``; a preview of another path under that name goes unless re-rendered.
    Another path already in that file (it may be hand-edited) is first copied to the first free
    backup name (``<file>.bak``, then ``<file>.1.bak``, ...) and that name returned (None when
    there is none); the same path (``vl`` answers aside) is not backed up. Only a stem not in
    ``carried`` (its path is reused under a new stem this run) logs the backup: the caller
    drops a carried one once the run has saved every path."""
    from cutpoint.pano.render import backup_path_file  # noqa: PLC0415

    f = out_dir / f"{stem}.json"
    old, new = cache.load_json(f), json.loads(json.dumps(path))
    changed = old != new
    bak = None
    if changed and f.is_file() and _without_vl(old) != _without_vl(new):
        bak = backup_path_file(f)
        if stem not in carried:
            logger.warning("%s  re-planned; the previous path is kept as %s", stem, bak)
    if not rendering and changed:
        (out_dir / f"{stem}.mp4").unlink(missing_ok=True)
    cache.save_json(f, path, indent=1)
    return bak


def _drop_stale(out_dir: Path, stems: set[str], carried: set[str]) -> None:
    """Remove the files of stems the last director run wrote to ``out_dir`` that are not in
    ``stems``, then record ``stems`` (``director_stems.json``; no record, nothing removed).
    A path JSON (it may be hand-edited) is first copied to the first free backup name
    (``<file>.bak``, ...) unless its stem is in ``carried`` (reused under a new stem); the
    preview and its ``.cmd`` are rebuilt from it, so they just go. A stem whose backup or
    removal fails stays recorded, so the next run retries it."""
    from cutpoint.pano.render import backup_path_file  # noqa: PLC0415

    record = out_dir / "director_stems.json"
    left: set[str] = set()  # stems with a file still there
    for stem in sorted(set(cache.load_json(record) or []) - stems):
        for f in (out_dir / f"{stem}{ext}" for ext in (".json", ".cmd", ".mp4")):
            if not f.is_file():
                continue
            if f.suffix == ".json" and stem not in carried:
                try:
                    bak = backup_path_file(f)
                except OSError as err:
                    logger.warning("could not back up %s; keeping it: %s", f.name, err)
                    left.add(stem)
                    continue
                logger.warning("%s  no longer selected; the path is kept as %s", stem, bak)
            try:
                f.unlink()
                logger.info("removed stale %s", f.name)
            except OSError as err:
                logger.warning(
                    "could not remove %s (in use?); will retry next run: %s", f.name, err
                )
                left.add(stem)
    cache.save_json(record, sorted(stems | left))


def cmd_director(a: argparse.Namespace) -> None:
    """Plan (and optionally preview) director paths without the full render, scoring
    views with the project's activity prompts (:func:`cutpoint.activity.project_prompts`)."""
    from cutpoint import folders  # noqa: PLC0415
    from cutpoint.activity import project_prompts, use_prompts  # noqa: PLC0415
    from cutpoint.pano.project import load  # noqa: PLC0415

    project = _project(a.project)
    jsonout.set_project(project)
    runstate.heal(project)  # a save a kill stopped midway is undone before the files are read
    clips = load(project)
    if not clips:  # before any folder is created
        raise _no_pano(project)
    overrides = director_params(a.param)
    name = a.out_name or ("director_vertical" if a.vertical else "director")
    if not name or Path(name).name != name or name in (".", ".."):
        raise jsonout.ArgumentError(f"--out-name must be a plain folder name, got {name!r}")
    out_dir = project / "pano_paths" / name
    prompts = project_prompts(project)
    with use_prompts(prompts):  # the vision check's wording too
        checker = _vl_checker(a)
    try:
        # a failed run leaves no empty folder behind
        with folders.output_dir(out_dir), use_prompts(prompts):
            stems, vl_saved = _direct(a, project, clips, overrides, out_dir, checker)
    finally:  # free the vision model's VRAM on any exit (errors, Ctrl+C, a dead model too)
        if checker is not None:
            checker.unload()
    if jsonout.active():
        jsonout.output("paths_dir", out_dir)
        jsonout.output(
            "paths",
            [
                {
                    "path": out_dir / f"{stem}.json",
                    "preview": preview if (preview := out_dir / f"{stem}.mp4").is_file() else None,
                }
                for stem in stems
            ],
        )
        jsonout.output("count", len(stems))
        jsonout.output("vl_check", out_dir / "vl_check.json" if vl_saved else None)


def _vl_checker(a: argparse.Namespace) -> Any:
    """The ``--vl-check`` vision checker, or None when not asked for or unavailable."""
    if not a.vl_check:
        return None
    from cutpoint.pano.vlcheck import VLChecker  # noqa: PLC0415

    checker = VLChecker()
    if not checker.available():
        if checker.rater.consent_needed:
            why = "the Vision provider (hosted, or an Ollama on another machine) needs consent"
        else:
            why = "local vision model unavailable"
        logger.warning("--vl-check: %s; skipping the check", why)
        jsonout.warn("vl_check_unavailable", f"--vl-check: {why}; not checked")
        return None
    return checker


def _direct(
    a: argparse.Namespace,
    project: Path,
    clips: dict[str, Any],
    overrides: dict[str, Any] | None,
    out_dir: Path,
    checker: Any = None,
) -> tuple[list[str], bool]:
    """The body of :func:`cmd_director`, writing into the existing ``out_dir``; returns the
    stems of the paths written, in order, and whether this run saved ``vl_check.json``.
    ``checker`` (:func:`_vl_checker`) is unloaded by the caller."""
    from cutpoint.pano.candidates import prompts_key  # noqa: PLC0415

    reuse = {} if checker is not None or a.force else _reusable(out_dir)
    prompts = prompts_key()
    segs = _director_segments(a, project, clips, overrides, prompts)
    stems = {stem for stem, *_ in segs}
    # old stems whose path is reused under a new stem (known up front: an earlier segment may
    # take over such a name; its backup is redundant once the run saved the path anew)
    carried = {reuse[k][0] for stem, _, _, k in segs if k in reuse and reuse[k][0] != stem}
    run = _DirectorRun(a, out_dir, overrides, checker, prompts, reuse, carried)
    for stem, m, clip, key in segs:
        run.segment(stem, m, clip, key)
    run.finish(stems)
    return [stem for stem, *_ in segs], bool(run.vl_report)


def _director_segments(
    a: argparse.Namespace,
    project: Path,
    clips: dict[str, Any],
    overrides: dict[str, Any] | None,
    prompts: Any,
) -> list[tuple[str, dict[str, Any], Any, Any]]:
    """``(stem, moment, clip, plan key)`` of each selected moment on a 360 clip, in order;
    the others are skipped with a ``not_a_360_clip`` warning."""
    from cutpoint.pano import director as D  # noqa: PLC0415
    from cutpoint.pano import geometry as G  # noqa: PLC0415
    from cutpoint.pano.project import clip_for  # noqa: PLC0415
    from cutpoint.utils import slugify  # noqa: PLC0415

    segs = []
    for i, m in enumerate(_selected_segments(project, a), 1):
        clip = clip_for(clips, m["source"])
        if clip is None:
            logger.info("%s: not a 360 clip; skipped", m.get("id"))
            jsonout.warn("not_a_360_clip", f"{m.get('id')}: not a 360 clip; skipped")
            continue
        p = D.params_for(m.get("kind"))
        p = asdict(D.with_params(p, overrides) if overrides else p)
        fwd = G.cached_forward_axis(Path(clip.source))
        fwd = _axis_key(fwd, G.UPRIGHT_WEARER) if fwd != G.axis_name(G.FORWARD_V) else None
        inputs = _layer_inputs(clip.source)
        key = _plan_key(
            clip.clip_id, m["start"], m["end"], m.get("kind"), a.vertical, p, fwd, prompts, inputs
        )
        segs.append((f"{i:03d}_{slugify(m.get('label', ''), 40)}", m, clip, key))
    return segs


@dataclass
class _DirectorRun:
    """What the segments of one :func:`_direct` run share: the reusable paths (``reuse``,
    :func:`_reusable`), the old stems ``carried`` to a new stem, the backups of carried paths
    to drop at the end (``redundant``), the upright clips' view check (``views_ok``,
    :func:`_upright_views`) and the vision check's answers (``vl_report``). ``checker`` turns
    None once the vision model stops answering."""

    a: argparse.Namespace
    out_dir: Path
    overrides: dict[str, Any] | None
    checker: Any
    prompts: Any
    reuse: dict[Any, tuple[str, dict[str, Any]]]
    carried: set[str]
    redundant: list[Path] = field(default_factory=list)
    views_ok: dict[str, bool] = field(default_factory=dict)
    vl_report: list[dict[str, Any]] = field(default_factory=list)

    def segment(self, stem: str, m: dict[str, Any], clip: Any, key: Any) -> None:
        """Reuse, or plan (and check, save, preview) the path of one segment."""
        a = self.a
        preview = self.out_dir / f"{stem}.mp4"
        old_stem, path = self.reuse.get(key, (None, None))
        fresh = (
            old_stem == stem
            and preview.is_file()
            and preview.stat().st_mtime >= (self.out_dir / f"{stem}.json").stat().st_mtime
        )
        if path is not None and (not a.preview or fresh):
            if old_stem != stem:
                self.save(stem, path, rendering=False)
            logger.info("%s  unchanged; reused %s", stem, old_stem)
            return
        if path is None:  # a reused path under another name only needs its preview
            path = self.plan(m, clip)
        checked = self.checker is not None  # its render is the preview
        if self.checker is not None:  # a failed render / check loses the check only
            self.vl_check(stem, m, clip, path, preview)
        self.save(stem, path, rendering=a.preview)
        _log_director_path(stem, m, clip, path)
        if a.preview and not checked:  # after the path JSON: a failed render keeps it
            _render_preview(clip, path, m, preview, a.vertical, self.out_dir)

    def plan(self, m: dict[str, Any], clip: Any) -> dict[str, Any]:
        """A new director path of ``m``, with what :func:`_reusable` reads back."""
        from cutpoint.pano import director as D  # noqa: PLC0415
        from cutpoint.pano import geometry as G  # noqa: PLC0415

        path = D.compute_path(
            clip,
            m["start"],
            m["end"],
            vertical=self.a.vertical,
            kind=m.get("kind"),
            overrides=self.overrides,
            suspects=self.checker is not None,
        )
        if self.prompts:  # read back by _reusable
            path["prompts"] = self.prompts
        # read back by _reusable: the layers as planning left them (it may cache the
        # orientation track first)
        if (inputs := _layer_inputs(clip.source)) is not None:
            path["inputs"] = inputs
        if "forward_axis" in path and _upright_views(clip, self.views_ok):
            path["wearer_model"] = G.UPRIGHT_WEARER  # planned with that model's views
        return path

    def vl_check(
        self, stem: str, m: dict[str, Any], clip: Any, path: dict[str, Any], preview: Path
    ) -> None:
        """Render the preview and ask the vision checker about it (``path["vl"]``); the
        preview is kept only with ``--preview``."""
        from cutpoint.errors import FFmpegError  # noqa: PLC0415
        from cutpoint.pano.vlcheck import check_preview  # noqa: PLC0415

        a, checker = self.a, self.checker
        try:
            _render_preview(clip, path, m, preview, a.vertical, self.out_dir)
            _, vl = check_preview(checker, preview, path, every=a.vl_every)
            path["vl"] = {"model": checker.model, **vl}
            self.vl_report.append({"stem": stem, "clip": clip.clip_id, **path["vl"]})
        except (FFmpegError, OSError) as err:
            logger.warning("   vl check of %s failed: %s", stem, err)
        finally:
            if not a.preview:
                preview.unlink(missing_ok=True)
        if checker.dead:
            logger.warning("--vl-check: the vision model stopped answering; skipping the rest")
            jsonout.warn(
                "vl_check_unavailable",
                f"--vl-check: the vision model stopped answering after {stem}; the rest "
                "is not checked",
            )
            self.checker = None

    def save(self, stem: str, path: dict[str, Any], rendering: bool) -> None:
        """:func:`_save_path`; the backup of a carried path is dropped by :meth:`finish`."""
        bak = _save_path(self.out_dir, stem, path, rendering=rendering, carried=self.carried)
        if bak is not None and stem in self.carried:
            self.redundant.append(bak)

    def finish(self, stems: set[str]) -> None:
        """Drop the redundant backups and (``--out-name``) the stale stems; save and log the
        vision check."""
        for bak in self.redundant:  # every carried path is saved under its new stem by now
            bak.unlink(missing_ok=True)
        if self.a.out_name:  # previews of earlier selections would mislead `360 qa`
            _drop_stale(self.out_dir, stems, self.carried)
        if self.vl_report:
            cache.save_json(self.out_dir / "vl_check.json", {"segments": self.vl_report}, indent=1)
            secs = [r["seconds"] for r in self.vl_report]
            logger.info(
                "vl check: %d segment(s), %d with bad frames, %.1fs per segment (max %.1fs)",
                len(secs),
                sum(1 for r in self.vl_report if r["bad"]),
                sum(secs) / len(secs),
                max(secs),
            )


def _render_preview(
    clip: Any,
    path: dict[str, Any],
    m: dict[str, Any],
    preview: Path,
    vertical: bool,
    out_dir: Path,
) -> None:
    """Fast low-res render of ``path`` into ``preview`` from the .lrv proxy (the .insv files
    when there is none); a partial preview is removed."""
    from cutpoint.pano.project import RenderSource, resolve_source  # noqa: PLC0415
    from cutpoint.pano.render import Format360, render_segment  # noqa: PLC0415

    src = (
        RenderSource("proxy", (clip.lrv,), "dfisheye", False, True, "lrv proxy")
        if clip.lrv
        else resolve_source(clip, "dfisheye")
    )
    fmt = Format360(360, 640) if vertical else Format360(640, 360)
    try:
        rec = render_segment(
            clip,
            path,
            m["start"],
            m["end"],
            preview,
            fmt=fmt,
            src=src,
            cmd_every=1,
            work_dir=out_dir,
        )
    except BaseException:  # a partial preview must never be reused
        preview.unlink(missing_ok=True)
        raise
    logger.info("   preview %s (%.1fs)", preview, rec["seconds"])


def _log_director_path(stem: str, m: dict[str, Any], clip: Any, path: dict[str, Any]) -> None:
    """The INFO lines of a saved path: its shots, its quality and its vision check."""
    from cutpoint.pano import director as D  # noqa: PLC0415

    logger.info(
        "%s  clip %s %.1f-%.1f: %s", stem, clip.clip_id, m["start"], m["end"], D.describe(path)
    )
    if path.get("quality"):
        logger.info("   %s", D.describe_quality(path))
    if path.get("vl"):
        vl = path["vl"]
        logger.info(
            "   vl check: %d/%d frame(s) bad%s (%.1fs)",
            vl["bad"],
            vl["frames"],
            "".join(
                f"; {f['t'] - m['start']:.1f}s "
                f"{f['where'] if f['blocked'] else 'low info'} {f['what']}"
                for f in vl["flags"]
            ),
            vl["seconds"],
        )


def cmd_stitch(a: argparse.Namespace) -> None:
    """Stitch the clips that hold chosen moments with the Insta360 Media SDK."""
    from cutpoint.pano.project import clip_for, load  # noqa: PLC0415
    from cutpoint.pano.stitch import stitch_clips  # noqa: PLC0415

    picked = "--clips" if a.clips else "--from-clips" if a.from_clips else "--segments"
    if (a.clips or a.from_clips or a.segments) and (a.top or a.max_total):
        # --top / --max-total pick moments of highlights.json, which these replace (A219)
        raise jsonout.ArgumentError(
            f"{'--top' if a.top else '--max-total'} picks from highlights.json; "
            f"drop it with {picked}"
        )
    project = _project(a.project)
    jsonout.set_project(project)
    runstate.heal(project)  # a save a kill stopped midway is undone before the files are read
    clips = load(project)
    chosen: dict[str, Any] = {}
    if a.clips:
        from cutpoint.pano.x3 import select  # noqa: PLC0415

        every = list(clips.values())
        unknown = [w for w in a.clips if not select(every, [w], "--clips")]
        if unknown:  # as clips --ids: an unknown name is an error, not skipped (A219)
            raise jsonout.ArgumentError(
                f"Unknown --clips: {', '.join(unknown)} (see cutpoint 360 status {a.project})"
            )
        for c in select(every, a.clips, "--clips"):
            chosen[c.source] = c
    else:
        sources: list[str] = []
        if a.from_clips:
            man = cache.load_json(_folder(a.from_clips, project) / MANIFEST) or {}
            sources = [e["source"] for e in man.get("clips", [])]
        elif a.segments:
            from cutpoint.clips import load_segments  # noqa: PLC0415

            sources = [m["source"] for m in load_segments(_segments_file(project, a.segments))]
        else:
            from cutpoint.planning import select_moments  # noqa: PLC0415

            sel, _ = select_moments(project, top=a.top, max_total=a.max_total)
            sources = [m["source"] for m in sel]
        others = []
        for s in sources:
            c = clip_for(clips, s)
            if c is not None:
                chosen[c.source] = c
            elif s not in others:
                others.append(s)
        if others:  # as 360 director: named, not skipped silently (A219)
            names = ", ".join(Path(s).name for s in others)
            logger.warning("not 360 clips of the project, not stitched: %s", names)
            jsonout.warn(
                "not_a_360_clip",
                f"not 360 clips of the project, not stitched: {names}",
                [Path(s) for s in others],
            )
    if not chosen:
        raise ValueError(
            "No 360 clips selected (use --clips ID ..., --from-clips DIR, --segments FILE or "
            "a project with highlights.json)"
        )
    from cutpoint.capabilities import SDK_NEEDS_NVIDIA, nvidia_present  # noqa: PLC0415

    if not nvidia_present():
        logger.warning(SDK_NEEDS_NVIDIA)
        jsonout.warn("sdk_needs_nvidia", SDK_NEEDS_NVIDIA)
    recs = stitch_clips(
        sorted(chosen.values(), key=lambda c: (c.clip_id, c.source)),
        force=a.force,
        dry_run=a.dry_run,
    )
    for r in recs:
        logger.info("clip %s: %s %s", r["clip"], r["status"], r["output"])
        if r["status"] == "failed":
            jsonout.warn(
                "stitch_failed",
                f"clip {r['clip']}: the stitch failed; see its log file",
                [Path(r["log_file"])] if r.get("log_file") else [],
            )
        elif r.get("verify"):
            jsonout.warn(
                "stitch_unverified",
                f"clip {r['clip']}: the stitched file failed its check: {r['verify']}",
                [Path(r["output"])],
            )
    # Never the SDK's own output (``sdk``, ``log``, ``error``) or command line.
    keys = ("clip", "output", "status", "verify", "seconds", "log_file", "estimated_gb")
    path_keys = ("output", "log_file")  # Path, so the envelope has them absolute
    jsonout.output(
        "clips",
        [{k: Path(r[k]) if k in path_keys else r[k] for k in keys if k in r} for r in recs],
    )
    jsonout.output("dry_run", a.dry_run)


QA_FPS = 2.0  # 360 qa --fps default
QA_SIZE = "640x360"  # 360 qa --size default


def cmd_qa(a: argparse.Namespace) -> None:
    """Rendered-frame direction QA (occlusion, close-ups, edge cuts, pans, horizon)."""
    from cutpoint.pano.qa import log_report, run_qa  # noqa: PLC0415

    # options the mode does nothing with are refused, as --compare refuses --paths (A219)
    unused = {"--fps": a.fps is not None, "--size": a.size is not None}
    unused["--json-only"] = a.json_only
    if a.compare:
        unused["--paths"] = a.paths
        given = [k for k, v in unused.items() if v]
        if given:
            raise jsonout.ArgumentError(
                f"--compare takes the two qa.json files; drop {', '.join(given)}"
            )
    elif a.paths:
        given = [k for k in ("--size", "--json-only") if unused[k]]
        if given:
            raise jsonout.ArgumentError(
                f"--paths decodes no frames and writes no sheets; drop {', '.join(given)}"
            )
    qa_dir = _folder(a.dir)
    _set_folder_project(qa_dir)
    if a.compare:
        _compare_qa(qa_dir, a.compare)
        return
    fps = QA_FPS if a.fps is None else a.fps
    if a.paths:
        from cutpoint.pano.qa_paths import run_paths_qa  # noqa: PLC0415

        report = run_paths_qa(qa_dir, fps=fps)
    else:
        from cutpoint.pano.qa import _project_of  # noqa: PLC0415

        runstate.heal(_project_of(qa_dir))  # activity.json is read: undo a half-done save first
        _require_detector()  # before the CLIP load and the qa folder
        size = parse_size(QA_SIZE) if a.size is None else a.size
        report = run_qa(qa_dir, fps=fps, size=size, json_only=a.json_only)
    log_report(report)
    if jsonout.active():
        _report_qa(qa_dir, report)


def _compare_qa(qa_dir: Path, files: list[str]) -> None:
    """``360 qa <dir> --compare A B``: edge_gap.json of a rendered and a --paths qa.json."""
    from cutpoint.config import resolve_project_path  # noqa: PLC0415
    from cutpoint.pano.qa_compare import log_compare, run_compare  # noqa: PLC0415

    a, b = (resolve_project_path(f, bare_names=False) for f in files)
    rep = run_compare(Path(os.path.abspath(qa_dir)), a, b)  # noqa: PTH100
    log_compare(rep)
    jsonout.output("edge_gap", Path(rep["out_file"]))
    jsonout.output("mode", "compare")
    jsonout.output("rendered", Path(rep["rendered"]))
    jsonout.output("paths", Path(rep["paths"]))
    jsonout.output(
        "clips",
        [
            {
                "file": qa_dir / c["file"],
                "rendered_only": c["rendered_only"],
                "causes": c["causes"],
                "other_detail": c["other_detail"],
            }
            for c in rep["clips"]
        ],
    )
    jsonout.output("count", len(rep["clips"]))
    jsonout.output("rendered_only", rep["edit"]["rendered_only"])
    jsonout.output("causes", rep["edit"]["causes"])
    jsonout.output("other_detail", rep["edit"]["other_detail"])
    jsonout.output("by_mode", rep["edit"]["by_mode"])
    jsonout.output("by_self_method", rep["edit"]["by_self_method"])
    unmatched = [f for files_ in rep["unmatched"].values() for f in files_]
    if unmatched:
        jsonout.warn(
            "qa_clips_unmatched",
            f"{len(unmatched)} clip(s) in only one of the two reports: " + ", ".join(unmatched),
            [qa_dir / f for f in unmatched],
        )
    if rep["source_mismatch"]:
        msg = f"report(s) of another folder than {qa_dir}: " + ", ".join(rep["source_mismatch"])
        logger.warning("%s", msg)
        jsonout.warn("qa_source_mismatch", msg, [Path(rep["rendered"]), Path(rep["paths"])])
    if rep["fps_mismatch"]:
        jsonout.warn(
            "qa_fps_mismatch",
            f"the reports were checked at {rep['fps']:g} and {rep['fps_paths']:g} fps; "
            "run both at the same --fps",
            [Path(rep["rendered"]), Path(rep["paths"])],
        )


def _report_qa(qa_dir: Path, report: dict[str, Any]) -> None:
    """``--json`` outputs of ``360 qa``: qa.json, the sheets and each clip's verdict."""
    out_dir = Path(report["out_dir"])
    clips = report["clips"]
    jsonout.output("qa_dir", out_dir)
    jsonout.output("report", out_dir / "qa.json")
    jsonout.output("mode", report["mode"])
    jsonout.output("sheets", [Path(p) for p in report.get("sheets", [])])
    jsonout.output(
        "clips",
        [
            {
                "file": qa_dir / c["file"],
                "score": c["score"],
                "pass": c["pass"],
                "fails": c["fails"],
            }
            for c in clips
        ],
    )
    jsonout.output("count", len(clips))
    jsonout.output("passed", sum(1 for c in clips if c["pass"]))
    jsonout.output("score", report["edit"].get("score"))
    # edge_cut by render mode and self method (none without a checked clip)
    jsonout.output("by_mode", report["edit"].get("by_mode", {}))
    jsonout.output("by_self_method", report["edit"].get("by_self_method", {}))
    if report["skipped"]:
        jsonout.warn(
            "qa_clips_skipped",
            f"{len(report['skipped'])} clip(s) not checked: "
            + "; ".join(f"{s['file']}: {s['error']}" for s in report["skipped"]),
            [qa_dir / s["file"] for s in report["skipped"]],
        )


def cmd_repair(a: argparse.Namespace) -> None:
    """Trim, drop or replace clips with blocking direction-QA problems."""
    from cutpoint.mix import EXCLUDE_FILE  # noqa: PLC0415
    from cutpoint.pano.repair import log_repair, repair  # noqa: PLC0415

    project = _project(a.project)
    jsonout.set_project(project)
    runstate.heal(project)  # a save a kill stopped midway is undone before the files are read
    out = Path(a.out) if a.out else None
    rep = repair(
        project,
        _segments_file(project, a.segments),
        _segments_file(project, a.qa),
        out=None if out is None else out if out.is_absolute() else project / out,
    )
    log_repair(rep)
    for key, value in rep.items():  # the report's own keys
        jsonout.output(key, value)
    excl = Path(rep["segments"]).with_name(EXCLUDE_FILE)
    jsonout.output("exclude_file", excl if rep["exclusions"] else None)
    if rep["skipped"]:
        jsonout.warn(
            "qa_clips_stale",
            f"{rep['skipped']} QA clip(s) skipped: no matching segment, missing or newer "
            "than the QA; re-run 360 qa",
        )


# --------------------------------------------------------------------------- parser
def add_parser(sub: Any) -> None:
    """Register ``cutpoint 360 ...`` on the main CLI's subparsers."""
    from cutpoint.cli import (  # noqa: PLC0415 - cli imports this module
        _add_json_argument,
        add_batch_size_argument,
    )
    from cutpoint.styles import style_names  # noqa: PLC0415

    p = sub.add_parser(
        "360", help="optional 360-camera module (Insta360 X3): scan, analyze, director, stitch"
    )
    s3 = p.add_subparsers(dest="pano_command", required=True)

    sc = s3.add_parser(
        "scan",
        help="discover X3 clips (pairs _00_/_10_/.lrv, mode, IMU, "
        "lens calibration) and write <project>/pano.json",
    )
    sc.add_argument("folders", nargs="+", metavar="folder", help="camera folder(s), read-only")
    sc.add_argument("--out", required=True, help="project (bare name = projects folder)")
    sc.add_argument("--force", action="store_true", help="recompute the IMU orientation")
    _add_json_argument(sc)
    sc.set_defaults(func=cmd_scan)

    an = s3.add_parser(
        "analyze",
        help="360 proxy views (CLIP, people, beauty per "
        "direction) + cutpoint analyze + cutpoint events (audio, voice, crash) "
        "on the .lrv",
    )
    an.add_argument("project")
    an.add_argument(
        "--scan",
        nargs="+",
        metavar="FOLDER",
        help="first scan these camera folders into the project, as 360 scan FOLDER --out "
        "PROJECT (with --only: just those clips)",
    )
    an.add_argument(
        "--style",
        choices=style_names(),
        default=None,
        help="style preset (default: pano.default_style in config.json, else action-cam)",
    )
    an.add_argument("--model", help="whisper model (default: medium on CUDA, small on CPU)")
    an.add_argument("--language", help="force transcription language, e.g. en")
    an.add_argument(
        "--only",
        nargs="+",
        metavar="ID",
        help="only these clips: the clip number (029), or the id (20240831_194807_029) when "
        "recordings share the number",
    )
    an.add_argument("--views-only", action="store_true", help="only the 360 view layer")
    an.add_argument("--no-events", action="store_true", help="skip cutpoint events")
    an.add_argument("--force-views", action="store_true", help="recompute the view layer")
    add_batch_size_argument(an)
    _add_json_argument(an)
    an.set_defaults(func=cmd_analyze)

    stt = s3.add_parser(
        "status",
        help="Media SDK path, version and health; with a project also per clip: "
        "cached layers and render source",
    )
    stt.add_argument("project", nargs="?", help="optional: also report its clips")
    _add_json_argument(stt)
    stt.set_defaults(func=cmd_status)

    di = s3.add_parser(
        "director",
        help="plan camera paths (JSON) for selected moments; "
        "--preview renders 640x360 checks from the .lrv",
    )
    di.add_argument("project")
    g = di.add_mutually_exclusive_group()
    g.add_argument("--top", type=positive_int, help="the top N moments by score")
    g.add_argument("--ids", nargs="+", help="explicit candidate ids")
    g.add_argument("--segments", help="segments JSON file")
    di.add_argument("--vertical", action="store_true", help="plan 9:16 views")
    di.add_argument(
        "--preview", action="store_true", help="also render 640x360 check clips from the .lrv"
    )
    di.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a DirectorParams field (360 director only; repeatable; applied after "
        "pano.director in config.json and the moment-kind tweaks)",
    )
    di.add_argument(
        "--out-name",
        metavar="NAME",
        help="write the paths / previews to <project>/pano_paths/NAME "
        "(default director, director_vertical)",
    )
    di.add_argument(
        "--vl-check",
        action="store_true",
        help="a local vision model (Ollama) checks a few frames of each path's preview for "
        "blocked or low-information views and reports them (about 30 s a segment); 360 qa "
        "fails a clip with more than 1 bad frame",
    )
    di.add_argument(
        "--vl-every",
        type=positive_float,
        default=3.0,
        metavar="S",
        help="seconds between baseline checked frames; suspect frames are added (--vl-check)",
    )
    di.add_argument(
        "--force",
        action="store_true",
        help="recompute every path (default: reuse a path JSON in the folder planned for the "
        "same segment, kind and settings; with --preview only if its preview is in place)",
    )
    _add_json_argument(di)
    di.set_defaults(func=cmd_director)

    sti = s3.add_parser(
        "stitch",
        help="stitch whole clips with the Insta360 Media SDK "
        "(MediaSDKTest; only clips holding chosen moments)",
    )
    sti.add_argument("project")
    g2 = sti.add_mutually_exclusive_group()
    g2.add_argument(
        "--clips",
        nargs="+",
        metavar="ID",
        help="these clips: the clip number (029), or the id (20240831_194807_029) when "
        "recordings share the number",
    )
    g2.add_argument("--from-clips", metavar="DIR", help="clips folder (its manifest)")
    g2.add_argument(
        "--segments", metavar="FILE", help="segments JSON, e.g. mix_segments.json (its sources)"
    )
    sti.add_argument("--top", type=positive_int, help="only clips holding the top N moments")
    sti.add_argument(
        "--max-total",
        type=positive_float,
        help="only clips holding the best moments that fit in S seconds",
    )
    sti.add_argument("--force", action="store_true", help="stitch again over existing outputs")
    sti.add_argument("--dry-run", action="store_true", help="print the SDK commands only")
    _add_json_argument(sti)
    sti.set_defaults(func=cmd_stitch)

    qa = s3.add_parser(
        "qa",
        help="direction QA of rendered 360 clips (clips folder or director preview "
        "folder): occlusion, close-ups, edge cuts, pans, horizon; writes <dir>_qa/ "
        "(--paths: geometric, from the paths only)",
    )
    qa.add_argument("dir")
    qa.add_argument(
        "--fps", type=float, help=f"frames checked per second (default {QA_FPS:g}; not --compare)"
    )
    qa.add_argument(
        "--paths",
        action="store_true",
        help="geometric QA from the director paths and the 360 view layer, no rendering "
        "(also on pano_paths/<name>); writes <dir>_paths_qa/",
    )
    qa.add_argument(
        "--size",
        type=parse_size,
        help=f"decode size WIDTHxHEIGHT (default {QA_SIZE}; rendered QA only)",
    )
    qa.add_argument(
        "--json-only", action="store_true", help="skip the contact sheets (rendered QA only)"
    )
    qa.add_argument(
        "--compare",
        nargs=2,
        metavar=("QA_JSON", "QA_JSON"),
        help="instead of a QA run: join the rendered and the --paths qa.json of <dir> (either "
        "order) per clip and frame, attribute each edge cut only the rendered QA flags to a "
        "cause and write edge_gap.json next to the rendered qa.json",
    )
    _add_json_argument(qa)
    qa.set_defaults(func=cmd_qa)

    rp = s3.add_parser(
        "repair",
        help="turn direction QA into a better mix: trim clips to their longest clean part "
        "or drop them and let cutpoint mix pick replacements (exclusions kept in "
        "mix_exclude.json)",
    )
    rp.add_argument("project")
    rp.add_argument(
        "--segments",
        default=MIX_SEGMENTS,
        help="the mix segments file, or one not written by cutpoint mix "
        "([{source, start, end, label}]: clips are only trimmed or dropped, nothing is refilled)",
    )
    rp.add_argument(
        "--qa",
        required=True,
        metavar="FILE",
        help="qa.json of the director previews or rendered clips of --segments, e.g. "
        "pano_paths/mix_qa/qa.json or clips_mix_qa/qa.json",
    )
    rp.add_argument(
        "--out",
        metavar="FILE",
        help="write the repaired list here (relative = inside the project; default: over "
        "--segments, the old one kept as the first free <name>.bak.json, <name>.1.bak.json, ...)",
    )
    _add_json_argument(rp)
    rp.set_defaults(func=cmd_repair)
