"""Command-line interface: ``cutpoint edit | analyze | events | crashes | profile | clips |
extend | assemble | rerank | stage | 360 | setup | paths | capabilities | style | guide | skill |
ui``.

Installed as the ``cutpoint`` console script.
"""

from __future__ import annotations

import argparse
import codecs
import contextlib
import importlib.util
import io
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import urllib.error
from collections.abc import Iterator, Sequence
from dataclasses import replace
from importlib.resources import files
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any, NoReturn

from cutpoint import (
    __version__,
    cache,
    ffmpeg_build,
    jsonout,
    paths,
    projectfiles,
    runstate,
    stage,
)
from cutpoint.config import (
    AUDIO_TRANSITIONS,
    COLOR_MODES,
    COMPRESS_PEAKS,
    LUT_SUFFIXES,
    OUTPUT_FORMATS,
    analysis_skip,
    color_default,
    compress_peaks_default,
    get_config,
    hud_map_default,
    ocr_det_skip_default,
    path_key,
    projects_dir,
    resolve_project_path,
    vision_detect_all_default,
    visual_index_default,
)
from cutpoint.errors import (
    FFmpegError,
    FolderBusyError,
    LowMemoryError,
    NeedsAnalyzeError,
    StaleRankingError,
    StaleSequenceError,
    UserError,
)
from cutpoint.events import paths as event_paths
from cutpoint.kinds import KINDS
from cutpoint.progress import SKIPPABLE
from cutpoint.projectfiles import MANIFEST, MIX_EXCLUDE, MIX_REPORT, MIX_SEGMENTS
from cutpoint.styles import (
    AUTO,
    FUNNY,
    HYPE,
    AutoRequest,
    Style,
    auto_fallback,
    get_style,
    style_name,
    style_names,
)
from cutpoint.utils import (
    command_line,
    input_name,
    non_negative_float,
    parse_size,
    positive_float,
    positive_int,
    unit_float,
)

if TYPE_CHECKING:
    from cutpoint.clips import ExportOptions, Selection
    from cutpoint.encode import Lut
    from cutpoint.sequence import State

logger = logging.getLogger("cutpoint")

# Parser-time constants of modules imported only when their command runs, so that every
# ``cutpoint`` start does not load the action-cam and proxy code (tests check they match).
MIX_EXCLUDE_FILE = MIX_EXCLUDE  # cutpoint.mix.EXCLUDE_FILE
PROXY_PROVIDERS = ("claude-code", "codex", "antigravity")  # cutpoint.assistant.cliproxy.PROVIDERS


def _vision(a: argparse.Namespace) -> bool | None:
    """The per-moment rating: ``--vision`` / ``--no-vision`` as given, else ``vision`` in
    config.json; None when neither says (off)."""
    return get_config().vision if a.vision is None else a.vision


def _vision_detect(a: argparse.Namespace) -> bool | None:
    """The detection's vision (the footage check of ``--style auto``, the gameplay HUD map, the
    feed labels, the overlay reads): ``--vision-detect`` / ``--no-vision-detect`` as given, else
    ``vision_detect`` in config.json, unless that is false and ``--vision-detect-all`` is given,
    which turns it on; None when none says (on, a missing consent stays quiet)."""
    if a.vision_detect is not None:
        return a.vision_detect
    setting = get_config().vision_detect
    return None if setting is False and a.vision_detect_all is True else setting


def _check_vision_detect(parser: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Refuse ``--vision-detect-all`` with ``--no-vision-detect`` (exit 2)."""
    if a.vision_detect is False and a.vision_detect_all is True:
        parser.error(
            "--vision-detect-all needs the detection's vision; --no-vision-detect turns it off"
        )


def _visual_index(a: argparse.Namespace) -> bool:
    """``--visual-index`` / ``--no-visual-index`` as given, else ``visual_index`` in config.json
    (default off)."""
    return visual_index_default() if a.visual_index is None else a.visual_index


def _ocr_det_skip(a: argparse.Namespace) -> bool:
    """``--ocr-det-skip`` / ``--no-ocr-det-skip`` as given, else ``ocr_det_skip`` in config.json
    (default off)."""
    return ocr_det_skip_default() if a.ocr_det_skip is None else a.ocr_det_skip


def _hud_map(a: argparse.Namespace) -> bool:
    """``--hud-map`` / ``--no-hud-map`` as given, else ``hud_map`` in config.json (default
    on, #1485)."""
    return hud_map_default() if a.hud_map is None else a.hud_map


def _vision_detect_all(a: argparse.Namespace) -> bool:
    """``--vision-detect-all`` / ``--no-vision-detect-all`` as given, else
    ``vision_detect_all`` in config.json (default off). The detection's vision off
    (``--no-vision-detect`` or ``"vision_detect": false``) wins over config.json's: then off,
    with one INFO line."""
    on = vision_detect_all_default() if a.vision_detect_all is None else a.vision_detect_all
    if on and _vision_detect(a) is False:
        logger.info(
            "--vision-detect-all is off: the detection's vision is off "
            '(--no-vision-detect or "vision_detect": false in config.json)'
        )
        return False
    return on


def _skip(a: argparse.Namespace) -> tuple[str, ...]:
    """``--skip`` as given, else ``analysis.skip`` in config.json (default none)."""
    return analysis_skip() if a.skip is None else tuple(a.skip)


def _compress_peaks(a: argparse.Namespace) -> str:
    """``--compress-peaks`` as given, else ``compress_peaks`` in config.json (default off)."""
    return compress_peaks_default() if a.compress_peaks is None else a.compress_peaks


def _add_compress_peaks_argument(p: argparse.ArgumentParser, what: str) -> None:
    """``--compress-peaks off|light|strong`` (see cutpoint.encode.PEAK_PRESETS)."""
    p.add_argument(
        "--compress-peaks",
        choices=COMPRESS_PEAKS,
        default=None,
        help=f"pull loud peaks (shouts, gunshots, mic bumps) down toward speech level and "
        f"even out loudness between clips, {what}; light or strong (default: compress_peaks "
        "in config.json, else off)",
    )


RECORDED = "Recorded in clips/manifest.json"  # where --lut and --color say the grade is kept


def _add_lut_arguments(p: argparse.ArgumentParser, recorded: str = RECORDED) -> None:
    """``--lut FILE`` and ``--lut-strength 0-1`` (see cutpoint.encode.lut_filter); ``recorded``
    says where the grade is recorded."""
    p.add_argument(
        "--lut",
        metavar="FILE",
        help=f"grade every clip with this 3D LUT ({' or '.join(LUT_SUFFIXES)}), applied to "
        "BT.709 video: use the LUT made for the footage's log or flat profile (e.g. GoPro "
        f"Flat to Rec.709). {recorded}; default: no grade",
    )
    p.add_argument(
        "--lut-strength",
        type=unit_float,
        metavar="0-1",
        help="how much of the --lut grade to apply, blended with the ungraded video (default: 1)",
    )


def _add_color_arguments(p: argparse.ArgumentParser, recorded: str = RECORDED) -> None:
    """``--color off|auto|underwater`` and ``--color-strength 0-1`` (see cutpoint.color);
    ``recorded`` says where the grade is recorded."""
    p.add_argument(
        "--color",
        choices=COLOR_MODES,
        default=None,
        help="automatic color correction per clip: auto (levels, white balance, vibrance) or "
        "underwater (also restores red); clips that already look good, log/flat footage (use "
        f"--lut) and 360 clips are left as they are. {recorded}; not with "
        "--lut (default: color in config.json, never for gaming footage, else off)",
    )
    p.add_argument(
        "--color-strength",
        type=unit_float,
        metavar="0-1",
        help="how much of the --color correction to apply (default: 1)",
    )


def _color(a: argparse.Namespace, lut: Lut | None) -> tuple[str | None, float]:
    """``--color`` (None: config.json's) and ``--color-strength``, checked against ``--lut``."""
    if lut is not None and a.color not in (None, "off"):
        raise jsonout.ArgumentError(f"--color {a.color} cannot be combined with --lut; use one")
    if lut is not None and a.color_strength is not None:
        raise jsonout.ArgumentError("--color-strength does not apply to --lut (use --lut-strength)")
    if a.color_strength is not None and (a.color or color_default()) == "off":
        raise jsonout.ArgumentError("--color-strength needs --color auto or underwater")
    return a.color, 1.0 if a.color_strength is None else a.color_strength


def _lut(a: argparse.Namespace) -> Lut | None:
    """The checked ``--lut`` grade (:func:`~cutpoint.encode.check_lut`), None without --lut."""
    if a.lut is None:
        if a.lut_strength is not None:
            raise jsonout.ArgumentError("--lut-strength needs --lut")
        return None
    from cutpoint.encode import check_lut  # noqa: PLC0415 - numpy: only when a command runs

    strength = 1.0 if a.lut_strength is None else a.lut_strength
    return check_lut(resolve_project_path(a.lut, bare_names=False), strength)


def _add_skip_argument(p: argparse.ArgumentParser) -> None:
    """``--skip STEP [STEP ...]``: analysis steps left out (see cutpoint.progress)."""
    p.add_argument(
        "--skip",
        nargs="+",
        choices=SKIPPABLE,
        metavar="STEP",
        help="leave out analysis steps: reactions (sound events such as laughter), keyframes "
        "(game HUD text or, with a CUDA GPU, what the camera sees), crashes (action-cam "
        "footage), dialogue (a text model reads the transcript for funny or heated talk; "
        "gaming) and/or ads (the same model marks ad and sponsor reads; every style), given "
        "after the input paths (e.g. analyze clip.mp4 --skip crashes); default: "
        "analysis.skip in config.json, else none",
    )


def _batch_size(text: str) -> int:
    """argparse type of ``--batch-size``: a whole number, 0 or more."""
    try:
        n = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r}: expected a whole number") from exc
    if n < 0:
        raise argparse.ArgumentTypeError(f"{text!r}: must be 0 or more")
    return n


def add_batch_size_argument(p: argparse.ArgumentParser, *, vlm: bool = False) -> None:
    """``--batch-size N`` (#109): each model is closed after N sources and loaded again;
    ``vlm``: the command runs the VLM layer (``events``), so its help names the windows."""
    windows = (
        " (the vision model at the next source after N VLM windows, so not within one recording)"
        if vlm
        else ""
    )
    p.add_argument(
        "--batch-size",
        type=_batch_size,
        default=0,
        metavar="N",
        help=f"close each model after N sources{windows} and load it again for the next "
        "ones, to give back memory on long runs; the results are the same (default: 0, keep "
        "it loaded)",
    )


def _analyze_project(a: argparse.Namespace) -> Path:
    """``analyze``'s project folder: ``--out``, else one input's name or several inputs'
    common parent folder's name."""
    targets = [Path(t) for t in a.inputs]
    if a.out:
        return resolve_project_path(a.out)
    name = (
        input_name(targets[0], "project")
        if len(targets) == 1
        else (Path(os.path.commonpath([t.resolve() for t in targets])).name or "multi")
    )
    return projects_dir() / name


def _cmd_analyze(a: argparse.Namespace) -> None:
    from cutpoint.analyze import analyze  # noqa: PLC0415

    targets = [Path(t) for t in a.inputs]
    out = _analyze_project(a)
    jsonout.set_project(out)
    if a.style == AUTO:  # detected; ambiguous: the best guess's style if gameplay, else General
        style: Style | AutoRequest = AutoRequest(HYPE, must_include_crash=a.must_include_crash)
    else:
        style = get_style(a.style)
        if a.must_include_crash is not None:
            style = replace(style, must_include_crash=a.must_include_crash)
    # A failed or interrupted analyze removes the (still empty) folders it created.
    analyze(
        targets,
        style,
        out,
        vision=_vision(a),
        vision_detect=_vision_detect(a),
        model=a.model,
        language=a.language,
        use_scenes=not a.no_scenes,
        max_candidates=a.max_candidates,
        vision_top=a.vision_top,
        ollama_url=a.ollama_url,
        ollama_model=a.ollama_model,
        exclude=a.exclude or [],
        recursive=a.recursive,
        recover=a.recover,
        layers=True,
        skip=_skip(a),
        batch_size=a.batch_size,
        visual_index=_visual_index(a),
        ocr_det_skip=_ocr_det_skip(a),
        hud_map=_hud_map(a),
        context=a.context,
        vision_detect_all=a.style == AUTO and _vision_detect_all(a),
        player=a.player,
    )


def _cmd_detect(a: argparse.Namespace) -> None:
    """``cutpoint detect``: the footage category of the inputs and the style ``--style auto``
    would pick; talk only for sources already transcribed (by an earlier analysis). The
    vision model is asked about unsure sources and camera-tagged ones without telemetry, as for
    ``--style auto`` (``--no-vision-detect`` or ``"vision_detect": false`` skips it); with
    ``--vision-detect-all`` about every source."""
    from cutpoint import category, tsrepair  # noqa: PLC0415
    from cutpoint.analyze import find_sources  # noqa: PLC0415
    from cutpoint.sources import source_segments  # noqa: PLC0415

    found = find_sources([Path(t) for t in a.inputs], a.exclude or [], a.recursive)
    tsrepair.prepare_sources(found)  # joined MPEG-TS/PS: probed on the copy's timeline (#1052)
    every = _vision_detect_all(a)
    # detect rates nothing: config.json's "vision": true only makes a missing consent a WARNING
    asked = category.footage_choice(get_config().vision, _vision_detect(a))
    with category.footage_vision(asked, a.ollama_url, a.ollama_model, a.context, every) as vision:
        probes = category.probe_sources(found, vision)
        every = vision is not None and vision.every_source
    speech = {}
    for src, p in zip(found, probes, strict=True):
        segments = source_segments(src)
        if segments is not None:
            speech[p.path] = round(category.speech_coverage(segments, p.duration), 3)
    det = category.decide(probes, speech, every)
    hype, fallback = category.choose_style(det, HYPE)
    funny, _ = category.choose_style(det, FUNNY)
    category.warn(det, hype, fallback)
    if jsonout.active():
        rec = det.record(HYPE, hype, fallback)
        keys = ("category", "ambiguous", "reason", "decided_by", "scores", "suggest", "sources")
        for key in keys:
            jsonout.output(key, rec[key])
        jsonout.output("pending", det.pending)
        jsonout.output("styles", {"analyze": hype, "funny-moments": funny})
        return
    for s in det.sources:
        print(
            f"{Path(s.path).name}: {category.label(s.category)}"
            f"{' (ambiguous)' if s.ambiguous else ''} - {s.reason}"
        )
    note = f" (by {', '.join(det.decided_by)})" if det.decided_by else ""
    if fallback:
        note = f" (ambiguous: the {category.fallback_label(det)} style)"
    print(
        f"Footage: {category.label(det.category)}{note}; analyze --style auto uses {hype}, "
        f"edit --kind funny-moments {funny}"
    )
    if det.pending:
        print("Talk is not checked: a source has no transcript yet (analyze transcribes it)")


def _edit_project(a: argparse.Namespace) -> Path:
    """``edit``'s project folder: ``--out``, else named after the first input."""
    from cutpoint.edit import edit_name  # noqa: PLC0415 - the export stack

    return resolve_project_path(a.out) if a.out else projects_dir() / edit_name(Path(a.inputs[0]))


def _cmd_edit(a: argparse.Namespace) -> None:
    from cutpoint.clips import ExportOptions  # noqa: PLC0415 - the export stack
    from cutpoint.edit import resolve_kind, run_edit  # noqa: PLC0415

    targets = [Path(t) for t in a.inputs]
    project = _edit_project(a)
    jsonout.set_project(project)
    jsonout.output("kind", a.kind)
    lut = _lut(a)  # before hours of analysis
    color, color_strength = _color(a, lut)
    run_edit(
        targets,
        project,
        resolve_kind(a.kind, style=a.style, top=a.top, max_total=a.max_total),
        export=ExportOptions(
            vertical=a.vertical,
            compress_peaks=_compress_peaks(a),
            lut=lut,
            color=color,
            color_strength=color_strength,
        ),
        force=a.force,
        events=a.events,
        vision=_vision(a),
        vision_detect=_vision_detect(a),
        vision_top=a.vision_top,
        ollama_url=a.ollama_url,
        ollama_model=a.ollama_model,
        skip=_skip(a),
        visual_index=_visual_index(a),
        ocr_det_skip=_ocr_det_skip(a),
        hud_map=_hud_map(a),
        vision_detect_all=_vision_detect_all(a),
        keep_clips=a.keep_clips,
        output_format=a.output_format,
        context=a.context,
        player=a.player,
    )


def _segments_where(text: str, given: PurePath, segments: Path) -> str:
    """What a missing ``--segments`` path ``text`` (parsed as ``given``) was relative to (#127).

    A path with a drive or a root (``C:x.json``, Windows ``\\x.json``) gets no suffix: it is
    shown as typed and not resolved against the current folder or the projects folder.
    """
    if given.anchor:
        return ""
    if segments == given:
        return f" (relative to the current folder {Path.cwd()})"
    return f" ({text}, relative to the projects folder {projects_dir()})"  # projects/<name>/...


def _segments_file(a: argparse.Namespace, *, mix: bool = False) -> Path | None:
    """``--segments`` resolved (None without it), checked to be a file unless ``mix``."""
    segments = resolve_project_path(a.segments, bare_names=False) if a.segments else None
    if segments is not None and not mix and not segments.is_file():
        if segments.is_dir():
            raise IsADirectoryError(f"{segments} is a folder, not a segments file")
        where = _segments_where(a.segments, Path(a.segments), segments)
        raise FileNotFoundError(f"Segments file not found: {segments}{where}")
    return segments


def _export_options(a: argparse.Namespace) -> ExportOptions:
    """The export options of ``clips`` and ``assemble <project>`` (:func:`_add_export_arguments`
    but ``--force``), ``--lut`` and ``--color`` checked."""
    from cutpoint.clips import ExportOptions  # noqa: PLC0415 - the export stack
    from cutpoint.planning import Padding  # noqa: PLC0415

    lut = _lut(a)
    color, color_strength = _color(a, lut)
    return ExportOptions(
        vertical=a.vertical,
        size=a.size,
        crop=a.crop,
        smart_tail_on=a.smart_tail,
        tail_min=a.tail_min,
        tail_max=a.tail_max,
        event_tails=a.event_tails,
        event_window=a.event_window,
        extend=Padding.from_args(a.extend, a.extend_start, a.extend_end),
        speech_aware=a.speech_aware,
        speech_max_extend=a.speech_max_extend,
        speech_max_lead=a.speech_max_lead,
        audio_fade=a.audio_fade,
        compress_peaks=_compress_peaks(a),
        lut=lut,
        color=color,
        color_strength=color_strength,
        pano_source=a.pano_source,
        pano_cmd_every=a.pano_cmd_every,
        stitch=not a.no_stitch,
    )


def _selection(
    a: argparse.Namespace, segments: Path | list[dict[str, Any]] | None, order: str | None
) -> Selection:
    """The moments of ``clips`` and ``assemble <project>``: ``--top``, ``--ids`` and
    ``--max-total``, with ``segments`` (a file, or a sequence's rows) and ``order``."""
    from cutpoint.clips import Selection  # noqa: PLC0415 - the export stack

    return Selection(top=a.top, ids=a.ids, segments=segments, order=order, max_total=a.max_total)


def _sequence(a: argparse.Namespace, project: Path) -> State | None:
    """``--sequence``: the project's sequence (:func:`cutpoint.sequence.load`); None without it.

    Raises:
        FileNotFoundError: No project, highlights.json or saved sequence.
        ValueError: ui/review.json cannot be read, or its sequence has no clips.
    """
    if not a.sequence:
        return None
    from cutpoint import sequence  # noqa: PLC0415

    state = sequence.load(project)
    if state.doc is None:
        raise FileNotFoundError(
            f"--sequence: {state.file} not found; make the sequence with "
            "`cutpoint sequence apply` or in `cutpoint ui`"
        )
    if not state.segments:
        raise ValueError(
            f"--sequence: the sequence in {state.file} has no clips; add some with "
            "`cutpoint sequence apply` or in `cutpoint ui` (`cutpoint sequence show` lists it)"
        )
    return state


def _sequence_rows(
    a: argparse.Namespace, state: State, options: ExportOptions
) -> tuple[list[dict[str, Any]], ExportOptions]:
    """``(rows, options)`` to export the sequence ``state`` as ``cutpoint ui``'s clips job
    does, so its edges are those ``cutpoint sequence show`` plans (``EdgePlanner.plan``): smart
    tails and speech-aware cuts on unless ``--no-smart-tail`` / ``--no-speech-aware``, which
    turn them off on each row (a row's ``"smart_tail": false`` also turns its event tails off)."""
    off = {"smart_tail": False} if a.smart_tail is False else {}
    off |= {"speech_aware": False} if a.speech_aware is False else {}
    options = replace(
        options, smart_tail_on=a.smart_tail is not False, speech_aware=a.speech_aware is not False
    )
    from cutpoint import ad_mark, jsonout  # noqa: PLC0415
    from cutpoint.segments import moment_id, own_padding  # noqa: PLC0415

    by_ad = ad_mark.ad_rows_by_id(state.highlights.get("candidates") or [], moment_id)
    rows = []
    for s in state.segments:
        held = ad_mark.ad_bounds(s, by_ad)  # held out of its ad, as sequence show plans (#1862)
        held.pop("ad_cut", None)
        rows.append({**s, **own_padding(s), **off, **held})
    for code, message in ad_mark.ad_row_warnings(state.segments, rows, by_ad):
        jsonout.log_warn(code, message, [state.project])
    return rows, options


def _cmd_clips(a: argparse.Namespace) -> None:
    from cutpoint.clips import export_clips  # noqa: PLC0415 - the export stack

    project = resolve_project_path(a.project)
    jsonout.set_project(project)
    options = _export_options(a)
    segments: Path | list[dict[str, Any]] | None = _segments_file(a, mix=a.mix)
    order = a.order
    if (state := _sequence(a, project)) is not None:
        segments, options = _sequence_rows(a, state, options)
    if a.mix:  # cutpoint mix's selection, played in arc order
        from cutpoint.mix import run_mix  # noqa: PLC0415 - action-cam module

        segments, order = project / MIX_SEGMENTS, a.order or "arc"
        if not segments.is_file():
            run_mix(project, out=segments)
    export_clips(
        project,
        selection=_selection(a, segments, order),
        options=options,
        out_dir=resolve_project_path(a.out, bare_names=False)
        if a.out
        else (project / ("clips_mix_vertical" if a.vertical else "clips_mix") if a.mix else None),
        force=a.force,
    )


def _set_clips_project(clips_dir: Path) -> None:
    """For --json: the project of a clips folder (its manifest's ``project``, else the parent)."""
    if jsonout.active():
        from cutpoint.planning import manifest_project  # noqa: PLC0415

        manifest = cache.load_json(clips_dir / MANIFEST)
        jsonout.set_project(
            manifest_project(manifest if isinstance(manifest, dict) else {}, clips_dir)
        )


def _cmd_extend(a: argparse.Namespace) -> None:
    from cutpoint import clips  # noqa: PLC0415 - the export stack
    from cutpoint.boundaries import SpeechSettings  # noqa: PLC0415
    from cutpoint.extend import ParallelExport, extend_clips  # noqa: PLC0415
    from cutpoint.planning import Padding  # noqa: PLC0415

    clips_dir = resolve_project_path(a.clips_dir, bare_names=False)
    _set_clips_project(clips_dir)
    extend_clips(
        clips_dir,
        Padding.from_args(a.seconds, a.start, a.end),
        out_dir=resolve_project_path(a.out, bare_names=False) if a.out else None,
        force=a.force,
        speech=SpeechSettings.from_style(
            None, enabled=a.speech_aware, max_extend=a.speech_max_extend, max_lead=a.speech_max_lead
        ),
        audio_fade=a.audio_fade,
        pano_source=a.pano_source,
        pano_cmd_every=a.pano_cmd_every,
        clip_overrides=_clip_overrides(a.clip_override),
        reuse_dir=resolve_project_path(a.reuse, bare_names=False) if a.reuse else None,
        parallel=ParallelExport(
            clips.parallel_workers,
            clips.warm_source_checks,
            clips.export_pool,
            clips.peak_filters,
        ),
    )


def _clip_overrides(items: list[list[str]] | None) -> dict[str, dict[str, float]] | None:
    """``--clip-override GLOB KEY=S`` pairs as ``{glob: {key: seconds}}``."""
    if not items:
        return None
    out: dict[str, dict[str, float]] = {}
    for pattern, assign in items:
        key, sep, value = assign.partition("=")
        if not sep:
            raise jsonout.ArgumentError(f"--clip-override {pattern} {assign}: expected KEY=SECONDS")
        try:
            out.setdefault(pattern, {})[key.strip().replace("-", "_")] = float(value)
        except ValueError:
            raise jsonout.ArgumentError(
                f"--clip-override {pattern} {assign}: {value!r} is not a number of seconds"
            ) from None
    return out


def _cmd_events(a: argparse.Namespace) -> None:
    from cutpoint import progress  # noqa: PLC0415
    from cutpoint.events.cli import run_args  # noqa: PLC0415
    from cutpoint.events.pipeline import check_game_key  # noqa: PLC0415

    if a.game != "auto":  # a path part of the preset and discovery files (A652)
        check_game_key(a.game)
    with progress.run(progress.EVENTS_STEPS, quiet=True):  # steps in progress.json only
        run_args(a)


def _cmd_stage(a: argparse.Namespace) -> None:
    if not (a.inputs or a.list or a.clear):
        raise jsonout.ArgumentError(
            "cutpoint stage: give files/folders to stage (or --list / --clear)"
        )
    stage_dir = get_config().stage_dir
    jsonout.output("stage_dir", stage_dir)
    if a.list:
        entries = stage.list_stage()
        for e in entries:
            logger.info(
                "%s  %.2f GB  read %ss  <- %s",
                e["file"],
                e["size"] / 1e9,
                e.get("read_s"),
                e.get("source"),
            )
        jsonout.output(
            "files",
            [
                {
                    "source": e.get("source"),
                    "staged": stage_dir / e["file"],
                    "bytes": e["size"],
                    "read_s": e.get("read_s"),
                }
                for e in entries
            ],
        )
        return
    if a.clear:
        removed = stage.clear_stage(
            [Path(t) for t in a.inputs], exclude=a.exclude or [], recursive=a.recursive
        )
        jsonout.output("removed", removed)
        return
    summary = stage.stage_sources(
        [Path(t) for t in a.inputs], exclude=a.exclude or [], recursive=a.recursive
    )
    jsonout.output("files", summary["items"])
    jsonout.output("copied", summary["files"])
    for key in ("skipped", "bytes", "read_s", "mb_per_s"):
        jsonout.output(key, summary[key])


def _cmd_crashes(a: argparse.Namespace) -> None:
    from cutpoint import progress  # noqa: PLC0415
    from cutpoint.activity import (  # noqa: PLC0415 - action-cam
        ACTIVITY_FILE,
        default_context,
        record_context,
    )
    from cutpoint.crash import CrashParams, detect_project  # noqa: PLC0415

    params = CrashParams(
        lead_s=a.lead, max_after_s=a.max_after, max_clip_s=a.max_clip, dense_top=a.dense_top
    )
    project = resolve_project_path(a.project)
    jsonout.set_project(project)
    # without --context: analyze --context's words while the project has no profile yet (#1068)
    context = default_context(
        project, activity=a.activity, context=a.context, refresh=a.refresh_profile
    )
    # steps in progress.json only; they end before the re-rank below
    with progress.run(progress.CRASHES_STEPS, quiet=True):
        out = detect_project(
            project,
            params,
            dense=a.dense,
            sheets=a.sheets,
            force=a.force,
            activity_name=a.activity,
            context=context,
            refresh_profile=a.refresh_profile,
            batch_size=a.batch_size,
            ollama_url=a.ollama_url,
            ollama_model=a.ollama_model,
        )
    record_context(project, a.context)  # one description: before the reanalyze reads it (#1068)
    if jsonout.active():  # recorded before reanalyze, so a failure there still reports them
        data = cache.load_json(out) or {}
        cands = data.get("crashes") or []
        jsonout.output("crashes", out)
        jsonout.output("count", len(cands))
        jsonout.output(
            "candidates",
            [
                {k: c[k] for k in _CRASH_SUMMARY_KEYS if k in c}
                for c in cands  # strongest first, as in crashes.json
            ],
        )
        jsonout.output("activity_file", project / ACTIVITY_FILE)
        jsonout.output("profile_name", (data.get("activity") or {}).get("name"))
    if a.reanalyze:
        from cutpoint.reanalyze import reanalyze_if_reachable  # noqa: PLC0415

        if reanalyze_if_reachable(project) is None:
            jsonout.warn(
                "highlights_not_updated",
                "a source could not be found or reached; highlights.json left unchanged, "
                "rerun once it is back",
                [project / projectfiles.HIGHLIGHTS],
            )


# The per-crash keys of crashes.json that ``crashes --json`` reports.
_CRASH_SUMMARY_KEYS = (
    "id",
    "source",
    "t0",
    "t1",
    "confidence",
    "confirmed",
    "origin",
    "clip",
    "sheet",
)


# the last version whose --no-vision also stopped the detection's vision (#2041)
_VISION_SPLIT_AFTER = (0, 7, 0)


def _recorded_after_the_split(rec: dict[str, Any], argv: list[str]) -> bool:
    """``rec`` was written by a cutpoint whose ``--no-vision`` is the rating only (#2041): its
    ``generator`` is a later version than 0.7.0, or its ``options_key`` is that of ``argv`` as
    parsed now (the options before the split had no ``vision_detect``, so theirs never is)."""
    found = re.fullmatch(r"cutpoint (\d+)\.(\d+)\.(\d+)\b.*", str(rec.get("generator") or ""))
    if found and tuple(int(n) for n in found.groups()) > _VISION_SPLIT_AFTER:
        return True
    try:
        parsed = build_parser(quiet=True).parse_args(argv)
        if (check := getattr(parsed, "usage_check", None)) is not None:
            check(parsed)  # as _parse: it may complete the options (edit's --style)
    except (SystemExit, UsageError):  # not a command line of this version: the argv decides
        return False
    return runstate.options_key(vars(parsed)) == rec.get("options_key")


def replayed_argv(rec: dict[str, Any]) -> list[str]:
    """The command line ``resume`` replays from ``rec``, a ``progress.json`` record: its ``argv``,
    except that a record of the time ``--no-vision`` also meant ``--no-vision-detect`` (#2041) gets
    ``--no-vision-detect`` added and its ``--vision-detect-all`` dropped, so the run sends no more
    frames than the one it continues. Such a record: not :func:`_recorded_after_the_split`, with a
    ``--no-vision`` and neither ``--vision-detect`` nor ``--no-vision-detect``."""
    argv = [str(t) for t in rec.get("argv") or []]
    cut = argv.index("--") if "--" in argv else len(argv)
    options = argv[:cut]
    if "--no-vision" not in options or {"--vision-detect", "--no-vision-detect"} & set(options):
        return argv
    if _recorded_after_the_split(rec, argv):
        return argv
    kept = [t for t in options if t != "--vision-detect-all"]
    return [*kept, "--no-vision-detect", *argv[cut:]]


def _cmd_resume(a: argparse.Namespace) -> int:
    """Replay the run recorded in ``progress.json`` (#109); see :func:`_resume_command`."""
    project = resolve_project_path(a.project).absolute()  # before the chdir below
    jsonout.set_project(project)
    rec = runstate.resumable(project)
    argv, status = replayed_argv(rec), rec.get("status")
    counts = runstate.step_counts(rec)
    jsonout.output("resume", {"argv": argv, "status_before": status, "done_before": counts})
    jsonout.output("resumed", False)
    if status == "running":  # read() turns the record of a dead process into interrupted
        raise FolderBusyError(
            f"A cutpoint run (process {rec.get('pid')} on {rec.get('host')}) is still running "
            f"on {project}. Wait until it has finished, or stop it, and resume again."
        )
    if status == "done":
        logger.info("%s: its last run (%s) finished; nothing to resume", project, rec["command"])
        return 0
    if argv != [str(t) for t in rec.get("argv") or []]:  # an older --no-vision (#2041)
        message = (
            "recorded by cutpoint 0.7.0 or older, whose --no-vision also stopped the detection's "
            "vision; resuming with --no-vision-detect"
        )
        logger.info("%s: %s", project, message)
        jsonout.warn("resume_vision_detect_off", message, [project / runstate.FILE])
    if missing := runstate.missing_sources(rec):
        message = f"{len(missing)} source(s) of the recorded run are not there now"
        logger.warning("%s: %s", message, ", ".join(missing))
        jsonout.warn("resume_sources_changed", message, missing)
    join = command_line
    kept = runstate.partial_clips_notice(rec, project)
    if kept:
        logger.info("%s", kept)
        jsonout.warn("resume_clips_kept", kept, [project])
    if a.dry_run:
        print(f"cutpoint {join(argv)}")
        print(f"  in {rec['cwd']}, last run {status}")
        if kept:
            print(f"  {kept}")
        for name, c in counts.items():
            done = f"{c['done']}/{c['total']} done" if c["total"] is not None else ""
            print(f"  {name}: {c['state']}{', ' + done if done else ''}")
        return 0
    cut = argv.index("--") if "--" in argv else len(argv)  # resume's own --json decides
    tokens = [t for t in argv[:cut] if not _json_requested([t])] + argv[cut:]
    try:
        args = _parse(build_parser(), tokens)
    except UsageError as err:
        jsonout.fail(jsonout.BAD_ARGS, f"the recorded command line: {err.message}")
        return 2
    args.json_result = a.json_result
    here = Path.cwd()
    os.chdir(rec["cwd"])
    try:
        other = _run_project(args)
        if args.json_command != rec["command"] or other is None:
            # the command line is not a run of the recorded command (a hand-edited or
            # foreign progress.json): never replay it
            message = (
                f"{project / runstate.FILE} records the command line "
                f"'cutpoint {join(argv)}', which is no {rec['command']} run; not resumed"
            )
            logger.error("%s", message)
            jsonout.fail(jsonout.ERROR, message)
            return 1
        if path_key(str(other.absolute())) != path_key(
            str(project)
        ):  # a copied project: its record names the original
            message = f"{project / runstate.FILE} records a run on {other.absolute()}"
            logger.error("%s", message)
            jsonout.fail(jsonout.ERROR, message)
            return 1
        logger.info("Resuming in %s: cutpoint %s", rec["cwd"], join(argv))
        jsonout.output("resumed", True)
        with runstate.resuming(rec):
            return _run(args, argv)  # records progress.json as the recorded command
    finally:
        os.chdir(here)


def _resume_command(args: argparse.Namespace) -> str:
    """The ``--json`` envelope's ``command``: ``resume`` reports as the command it replays,
    once its ``progress.json`` is read (also for a finished run and ``--dry-run``); else
    (none, unreadable) as ``resume``."""
    if args.func is not _cmd_resume:
        return args.json_command
    try:
        return runstate.resumable(resolve_project_path(args.project))["command"]
    except (OSError, ValueError):
        return args.json_command


def _cmd_rerank(a: argparse.Namespace) -> None:
    """``cutpoint rerank``: re-rank an analysed project with another style from its caches
    (#902); ``needs_analyze`` when they lack what the style needs (see :mod:`cutpoint.rerank`)."""
    from cutpoint import rerank  # noqa: PLC0415
    from cutpoint.errors import NeedsAnalyzeError  # noqa: PLC0415
    from cutpoint.utils import clock  # noqa: PLC0415

    project = resolve_project_path(a.project)
    jsonout.set_project(project)
    style = get_style(a.style)
    try:
        res = rerank.rerank(project, style, dry_run=a.dry_run, analyze_missing=a.analyze)
    except NeedsAnalyzeError as err:
        jsonout.output("missing", err.missing)
        jsonout.output("analyze_command", err.command)
        raise
    before, after = res.before, res.after
    new, dropped = rerank.changes(before, after)
    top = rerank.rows(after, a.top, before)
    jsonout.output("highlights", project / rerank.HIGHLIGHTS)
    jsonout.output("backup", res.backup)
    jsonout.output("saved", res.saved)
    jsonout.output("analyzed", res.analyzed)
    jsonout.output("style", after.get("style"))
    jsonout.output("from", style_name(before))
    jsonout.output("candidates", len(after.get("candidates") or []))
    jsonout.output("suggested_top", after.get("suggested_top"))
    jsonout.output("top", top)
    jsonout.output("before", rerank.rows(before, a.top))
    jsonout.output("new_ids", new)
    jsonout.output("dropped_ids", dropped)
    jsonout.output("notes", res.notes)
    jsonout.output("seconds", res.seconds)
    if jsonout.active():
        return
    what = "saved" if res.saved else "preview, nothing saved"
    print(f"{style_name(before)} -> {after.get('style')} ({what}, {res.seconds:.1f} s)")
    print(
        f"{len(new)} new moment(s), {len(dropped)} gone; suggested_top {after.get('suggested_top')}"
    )
    for r in top:
        was = "new" if r["was"] is None else f"was {r['was']}"
        span = f"{clock(float(r['start']))}-{clock(float(r['end']))}"
        print(
            f"{r['rank']:>3}  {r['id']:<5} {was:<7} {float(r['score']):6.1f}  "
            f"{Path(str(r['source'])).name} {span}  {r['label']}"
        )
    if res.backup is not None:
        print(f"Earlier ranking: {res.backup}")


def _edges_cell(row: dict) -> str:
    """The ``edges`` column of ``sequence show``: ``exact``, else the row's own edge settings
    (#1467): ``no tail``, ``no speech-aware``, ``start sticky``, ``end sticky``."""
    if row["exact"]:
        return "exact"
    said = [
        ("no tail", not row["smart_tail"]),
        ("no speech-aware", not row["speech_aware"]),
        ("start sticky", row["sticky_start"]),
        ("end sticky", row["sticky_end"]),
    ]
    return ", ".join(text for text, on in said if on)


def _print_sequence(table: list[dict]) -> None:
    """The :func:`cutpoint.sequence.rows` ``table`` as text."""
    from cutpoint.utils import clock  # noqa: PLC0415

    rows = [("pos", "id", "file", "source", "planned", "len", "edit", "edges", "label")]
    for r in table:
        rows.append(
            (
                str(r["pos"]),
                r["cli_id"] or r["id"],
                Path(r["source"]).name,
                f"{clock(r['start'])}-{clock(r['end'])}",
                f"{clock(r['planned_start'])}-{clock(r['planned_end'])}",
                f"{r['len']:.1f}",
                f"{clock(r['edit_from'])}-{clock(r['edit_to'])}",
                _edges_cell(r),
                r["label"],
            )
        )
    if table:
        _table(rows)


def _cmd_sequence_show(a: argparse.Namespace) -> None:
    """``cutpoint sequence show``: the project's sequence as the export plans it (#1384)."""
    from cutpoint import sequence  # noqa: PLC0415

    project = resolve_project_path(a.project)
    jsonout.set_project(project)
    runstate.heal(project)  # a save a kill stopped midway is undone before the files are read
    state = sequence.load(project)
    table = sequence.rows(state)
    jsonout.output("sequence", state.file)
    jsonout.output("rows", table)
    jsonout.output("length", sequence.total(table))
    jsonout.output("base_key", state.key)
    if jsonout.active():
        return
    _print_sequence(table)
    print(f"{len(table)} clip(s), {sequence.total(table):.1f} s planned; base key {state.key}")


def _cmd_sequence_apply(a: argparse.Namespace) -> None:
    """``cutpoint sequence apply``: the AI Chat's ops on the project's sequence (#1384)."""
    from cutpoint import sequence  # noqa: PLC0415
    from cutpoint.assistant.ops import OpsError  # noqa: PLC0415

    project = resolve_project_path(a.project)
    jsonout.set_project(project)
    runstate.heal(project)  # a save a kill stopped midway is undone before the files are read
    if a.ops == "-":
        text, where = sys.stdin.read(), "standard input"
    else:
        path = resolve_project_path(a.ops, bare_names=False)
        if not path.is_file():
            raise FileNotFoundError(f"ops file not found: {path}")
        text, where = path.read_text(encoding="utf-8-sig"), str(path)
    state = sequence.load(project)
    sequence.check_base(state, a.base)
    try:
        res = sequence.apply(state, sequence.read_ops(text, where))
    except OpsError as err:
        raise jsonout.ArgumentError(str(err)) from None
    out = resolve_project_path(a.out, bare_names=False) if a.out else state.file
    if not a.dry_run:
        if a.out and out.exists():
            raise FileExistsError(f"--out {out} exists; give a new file name")
        if a.out and not out.parent.is_dir():
            raise FileNotFoundError(f"--out {a.out}: folder {out.parent} not found")
        if a.out:
            cache.save_json(out, res.after)
        else:
            sequence.save(state, res.after, a.base or state.key)
    table = sequence.rows(state, res.after)
    jsonout.output("sequence", out)
    jsonout.output("dry_run", a.dry_run)
    jsonout.output("base_key_before", state.key)
    jsonout.output("base_key", state.key_of(res.after))
    jsonout.output("rows", table)
    jsonout.output("diff", res.diff)
    jsonout.output("length_before", res.length_before)
    jsonout.output("length", res.length)
    jsonout.output("adjustments", res.adjustments)
    jsonout.output("line", res.line)
    jsonout.output("notes", res.notes)
    jsonout.output("removed", res.removed)
    if jsonout.active():
        return
    _print_sequence(table)
    for line in [*res.adjustments, *res.notes]:
        print(line)
    print(res.line)
    print("dry run, nothing written" if a.dry_run else f"saved {out}")


def _cmd_profile(a: argparse.Namespace) -> None:
    from cutpoint.activity import (  # noqa: PLC0415
        ACTIVITY_FILE,
        default_context,
        record_context,
        record_profile,
    )
    from cutpoint.activity import resolve as resolve_activity  # noqa: PLC0415

    project = resolve_project_path(a.project)
    jsonout.set_project(project)
    rec = resolve_activity(
        project,
        activity=a.activity,
        # without --context: analyze --context's words while there is no profile yet (#1068)
        context=default_context(
            project, activity=a.activity, context=a.context, refresh=a.refresh_profile
        ),
        refresh=a.refresh_profile,
        ollama_url=a.ollama_url,
        ollama_model=a.ollama_model,
    )
    record_context(project, a.context)  # the project's one description (#1068)
    shown = {**rec, "profile": record_profile(rec)}  # what `crashes` uses, not the stored file
    if jsonout.active():
        for key, value in shown.items():  # the record's own keys
            jsonout.output(key, value)
        jsonout.output("activity_file", project / ACTIVITY_FILE)
        return
    inc = shown["profile"]["incident"]
    print(f"activity  {rec['name']} ({rec['source']})")
    if rec.get("description"):
        print(f"footage   {rec['description']}")
    print(f"incident  {len(inc['pos'])} prompts, {len(inc['neg'])} negatives, ", end="")
    print(f"{len(inc['words'])} words")


def _cmd_profile_list(a: argparse.Namespace) -> None:
    from cutpoint import activity  # noqa: PLC0415 - numpy and the profile files

    entries = activity.list_profiles()
    for e in entries:
        if not e["valid"]:
            message = f"profile {e['name']!r} cannot be used: {'; '.join(e['problems'])}"
            jsonout.warn("invalid_profile", message, [e["path"]])
    if jsonout.active():
        jsonout.output("profiles_dir", paths.profiles_dir())
        jsonout.output("profiles", entries)
        return
    rows = [("name", "type", "source", "status", "description")]
    for e in entries:
        status = "floor (every profile inherits it)" if e["floor"] else "ok"
        if not e["valid"]:
            status = "invalid: " + "; ".join(e["problems"])
        rows.append((e["name"], e["type"], e["source"] or "-", status, e["description"] or "-"))
    _table(rows)


def _cmd_profile_show(a: argparse.Namespace) -> None:
    import json  # noqa: PLC0415

    from cutpoint import activity  # noqa: PLC0415

    info = activity.show_profile(a.name)
    if jsonout.active():
        for key, value in info.items():
            jsonout.output(key, value)
        return
    kind = "built-in profile" if info["type"] == "built-in" else "your profile"
    extra = ", the floor every profile inherits" if info["floor"] else ""
    print(f"name: {info['name']} ({kind}, source {info['source'] or '-'}{extra})")
    if info["path"]:
        print(f"file: {info['path']}")
    if info["description"]:
        print(f"description: {info['description']}")
    print(json.dumps(info["profile"], indent=2, ensure_ascii=False))


def _read_profile_document(source: str) -> object:
    """The JSON of ``--from FILE`` (``-``: standard input)."""
    import json  # noqa: PLC0415

    if source == "-":
        text, where = sys.stdin.read(), "standard input"
    else:
        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"--from {source}: file not found")
        text, where = path.read_text(encoding="utf-8-sig"), str(path)
    try:
        return json.loads(text)
    except ValueError as err:
        raise jsonout.ArgumentError(f"--from {where}: not valid JSON ({err})") from None


def _cmd_profile_create(a: argparse.Namespace) -> None:
    from cutpoint import activity  # noqa: PLC0415

    existed = a.name in activity.user_files()
    path, warnings = activity.create_profile(
        a.name, _read_profile_document(a.from_file), force=a.force
    )
    for message in warnings:
        logger.warning("%s: %s", path, message)
        jsonout.warn("profile_entry_ignored", message, [path])
    logger.info("%s profile %r: %s", "replaced" if existed else "saved", a.name, path)
    jsonout.output("name", a.name)
    jsonout.output("path", path)
    jsonout.output("replaced", existed)
    jsonout.output("profile", activity.show_profile(a.name))


def _cmd_profile_validate(a: argparse.Namespace) -> None:
    from cutpoint import activity  # noqa: PLC0415

    res = activity.validate_profile(a.target)
    where = res["path"] or res["name"]
    for w in res["warnings"]:
        logger.warning("%s: %s", where, w["message"])
        jsonout.warn(w["code"], w["message"], [res["path"]] if res["path"] else [])
    for key, value in res.items():
        if key != "warnings":
            jsonout.output(key, value)
    if not res["valid"]:
        raise jsonout.ArgumentError(f"{where} is not a valid profile: {'; '.join(res['problems'])}")
    for note in res["notes"]:
        logger.info("%s: %s", where, note)
    logger.info("%s is a valid profile", where)


def _cmd_profile_delete(a: argparse.Namespace) -> None:
    from cutpoint import activity  # noqa: PLC0415

    path = activity.delete_profile(a.name)
    logger.info("deleted profile %r: %s", a.name, path)
    jsonout.output("name", a.name)
    jsonout.output("path", path)


def _add_context_argument(p: argparse.ArgumentParser, use: str) -> None:
    """``--context TEXT`` of ``analyze``, ``edit`` (#1068) and ``detect``; ``use``: what it
    steers there."""
    p.add_argument(
        "--context",
        metavar="TEXT",
        help="what the footage is, in the user's words (e.g. 'downhill mtb, chest mount, muddy "
        f"lens'; one line, up to 500 characters); {use}. It changes no scoring weight",
    )


def _add_activity_arguments(p: argparse.ArgumentParser) -> None:
    """``--activity``, ``--context``, ``--refresh-profile``."""
    p.add_argument(
        "--activity",
        metavar="NAME",
        help="activity profile of your library (cutpoint profile list) or generic; "
        "default: found in your library or discovered from the footage",
    )
    p.add_argument(
        "--context",
        metavar="TEXT",
        help="what the video is, in the user's words (e.g. 'enduro race, mud on the lens'); "
        "the local LLM turns it into extra prompts and slang",
    )
    p.add_argument(
        "--refresh-profile",
        action="store_true",
        help="re-detect / re-synthesize the profile (ignore <project>/activity.json and the "
        "profile discovered earlier for this footage; a new one "
        "replaces it, also in your library; "
        "footage matching "
        "a library profile keeps it unless --context is given: cutpoint profile delete NAME)",
    )


def _cmd_mix(a: argparse.Namespace) -> None:
    from cutpoint.mix import parse_quotas, read_exclusions, run_mix  # noqa: PLC0415 - action-cam

    project = resolve_project_path(a.project)
    jsonout.set_project(project)
    runstate.heal(project)  # a save a kill stopped midway is undone before the files are read
    out, excl = Path(a.out), Path(a.exclude_file)
    out = out if out.is_absolute() else project / out
    excl = excl if excl.is_absolute() else project / excl
    parse_quotas(a.quotas)  # a bad --quotas fails before any work
    exclude, ignored = read_exclusions(excl)
    if ignored:
        jsonout.warn(
            "exclusions_ignored",
            f"{len(ignored)} exclusion(s) in {excl} ignored: their source is relative to the "
            "current folder of a drive",
            [excl],
        )
    report = run_mix(project, target_s=a.target, out=out, exclude=exclude, quota_spec=a.quotas)
    if jsonout.active():
        _report_mix(out, report)


def _report_mix(out: Path, report: dict) -> None:
    """``--json`` outputs of ``mix``: the files written, the moments and their durations."""
    segs = cache.load_json(out) or []
    jsonout.output("segments", out)
    jsonout.output("report", out.with_name(MIX_REPORT))
    jsonout.output("sheet", report.get("sheet"))  # only one this run wrote
    jsonout.output(
        "moments",
        [
            {
                "id": s.get("id"),
                "source": s["source"],
                "start": s["start"],
                "end": s["end"],
                "duration": round(s["end"] - s["start"], 3),
                "category": s.get("category"),
            }
            for s in segs
        ],
    )
    jsonout.output("count", len(segs))
    jsonout.output("total_seconds", report.get("total_s"))
    jsonout.output("target_seconds", report.get("target_s"))
    jsonout.output(
        "categories",
        {k: {"n": v["n"], "seconds": v["seconds"]} for k, v in report["categories"].items()},
    )
    qa = report.get("content_qa") or {}
    jsonout.output("content_qa_pass", qa.get("pass"))
    failed = [k for k, v in (qa.get("checks") or {}).items() if not v.get("ok")]
    if failed:
        jsonout.warn("content_qa_failed", f"mix content QA failed: {', '.join(failed)}", [out])


# The options of assemble's "from a project" group that also apply to a clips folder
CLIPS_FOLDER_OPTIONS = ("audio_fade", "compress_peaks")


def _assemble_project(a: argparse.Namespace, given: Path) -> Path | None:
    """The project ``assemble`` exports the moments of first, or None for a clips folder:
    with ``--segments``, the positional as ``clips`` reads its project; else ``given`` (or
    the bare name in the projects folder) when it holds highlights.json.

    Raises:
        jsonout.ArgumentError: For ``--segments`` with a clips folder (it has manifest.json),
            and for a project without highlights.json (a ``clips`` or ``clips_vertical``
            folder or project.json, and no manifest.json of its own).
    """
    candidates = (given, resolve_project_path(a.clips_dir))
    if a.segments or a.sequence:
        project = candidates[1]
        if (project / MANIFEST).is_file():
            flag = "--segments" if a.segments else "--sequence"
            raise jsonout.ArgumentError(
                f"{project} is a clips folder; {flag} needs the project folder"
            )
        return project
    for candidate in candidates:
        if (candidate / projectfiles.HIGHLIGHTS).is_file():
            return candidate
    folder = next((c for c in candidates if c.is_dir()), None)
    if folder is not None and not (folder / MANIFEST).exists():
        marks = [folder / "clips", folder / "clips_vertical"]
        if any(m.is_dir() for m in marks) or (folder / "project.json").is_file():
            raise jsonout.ArgumentError(
                f"{folder} is a project without highlights.json: run analyze, pass --segments, "
                "or give its clips folder"
            )
    return None


def _cmd_assemble(a: argparse.Namespace) -> None:
    from cutpoint.assemble import (  # noqa: PLC0415
        JoinOptions,
        assemble,
        assemble_project,
        read_joins,
    )

    given = resolve_project_path(a.clips_dir, bare_names=False)
    out = resolve_project_path(a.out, bare_names=False) if a.out else None
    join = JoinOptions(
        transition=a.transition,
        fade_dur=a.fade_dur,
        loudnorm=a.loudnorm,
        captions=a.captions,
        audio_fade=a.audio_fade,
        compress_peaks=_compress_peaks(a),
        audio_transition=a.audio_transition,
        output_format=a.output_format,
        joins=read_joins(resolve_project_path(a.joins, bare_names=False)) if a.joins else None,
    )
    project = _assemble_project(a, given)
    if project is None:
        if used := [d for d, default in a.project_defaults.items() if getattr(a, d) != default]:
            raise jsonout.ArgumentError(
                f"--{used[0].replace('_', '-')} needs a project (a folder with highlights.json) "
                f"or --segments; {given} is not one"
            )
        _set_clips_project(given)
        assemble(given, out, join=join)
        return
    jsonout.set_project(project)
    runstate.heal(project)  # a save a kill stopped midway is undone before the files are read
    export = _export_options(a)
    segments: Path | list[dict[str, Any]] | None = _segments_file(a)
    saved = None
    if (state := _sequence(a, project)) is not None:
        from cutpoint import sequence  # noqa: PLC0415

        segments, export = _sequence_rows(a, state, export)
        saved = None if a.joins else sequence.joins(state)  # as cutpoint ui's assemble
    selection = _selection(a, segments, a.order)
    assemble_project(
        project,
        out,
        selection=selection,
        export=export,
        join=join,
        force=a.force,
        sequence_joins=saved,
    )


def _check_assemble(parser: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Refuse an ``--audio-transition`` that does not go with ``--transition``, and options of
    the final video with a timeline ``--format`` (exit 2)."""
    from cutpoint.assemble import check_transitions  # noqa: PLC0415 - the export stack

    if (why := check_transitions(a.transition, a.audio_transition)) is not None:
        parser.error(f"--audio-transition {a.audio_transition}: {why}")
    if a.output_format != "mp4":
        given = [f"--{n}" for n in ("loudnorm", "captions") if getattr(a, n)]
        if given:
            parser.error(
                f"{given[0]} applies to the final video; --format {a.output_format} writes "
                "only the timeline (use --format mp4)"
            )


def _check_edit(parser: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Refuse ``--no-keep-clips`` where the clips are needed or nothing is replaced, and
    ``--vision-detect-all`` with ``--no-vision-detect`` (exit 2).
    Without ``--style``, set the kind's style (auto; funny-moments always picks funny), so
    progress.json records the style the run used."""
    if a.style is None:
        a.style = KINDS[a.kind].style
    _check_vision_detect(parser, a)
    if a.keep_clips:
        return
    if a.kind == "clips":
        parser.error("--no-keep-clips: with --kind clips the clips are the deliverable")
    if a.output_format != "mp4":
        parser.error(
            f"--no-keep-clips: the --format {a.output_format} timeline references the clips, "
            "so they must be kept"
        )
    if a.force:
        parser.error("--force replaces kept clips; with --no-keep-clips there are none")


def _cmd_setup(a: argparse.Namespace) -> int:
    from cutpoint.events.setup import run_args as run_setup  # noqa: PLC0415

    if not jsonout.active():
        return run_setup(a)
    before = {name: _setup_state(_setup_files(name)) for name in a.only}
    try:
        return run_setup(a)
    finally:  # also after a failed step: what is there by then
        _report_setup(a.only, before, getattr(a, "_whisper_result", None))


def _setup_files(component: str) -> list[Path]:
    """The files ``cutpoint setup --only <component>`` installs (none for ``pip``)."""
    files = {
        "ffmpeg": ffmpeg_build.programs,
        "panns": lambda: [event_paths.panns_labels(), event_paths.panns_ckpt()],
        "visual": lambda: [
            event_paths.aesthetic_head(),
            event_paths.clip_weights(),
            event_paths.detector_weights(),
        ],
        "voice": lambda: [event_paths.silero_vad()],
    }.get(component)
    return files() if files else []


def _setup_state(files: list[Path]) -> dict[Path, tuple[int, int] | None]:
    """``{file: (size, mtime_ns), or None when it is not a file}``."""
    state: dict[Path, tuple[int, int] | None] = {}
    for f in files:
        try:
            st = f.stat()
            state[f] = (st.st_size, st.st_mtime_ns) if f.is_file() else None
        except OSError:
            state[f] = None
    return state


def _report_setup(
    components: list[str], before: dict[str, dict], whisper: dict[str, str] | None = None
) -> None:
    """``--json`` outputs of ``setup``: per component the files downloaded or found; for
    ``whisper`` the result of its step (``whisper``; None: it did not finish)."""
    from cutpoint.events.setup import EVENTS_MODULES  # noqa: PLC0415
    from cutpoint.extras import LITE, install_hint  # noqa: PLC0415

    report: dict[str, dict] = {}
    for name in dict.fromkeys(components):
        if name == "pip":
            missing = [m for m in EVENTS_MODULES if importlib.util.find_spec(m) is None]
            report[name] = {"installed": not missing, "missing": missing}
            if missing:
                jsonout.warn(
                    "events_extra_missing",
                    f"Missing Python packages for cutpoint events: {', '.join(missing)}; "
                    f"cutpoint events is {LITE}. To add the events extra: "
                    f"{install_hint('events')}",
                )
            continue
        if name == "whisper":
            report[name] = whisper or {"model": None, "path": None, "status": "missing"}
            continue
        files = []
        for path, now in _setup_state(_setup_files(name)).items():
            old = before.get(name, {}).get(path)
            status = "missing" if now is None else "found" if now == old else "downloaded"
            files.append({"path": path, "bytes": now[0] if now else None, "status": status})
        report[name] = {"files": files}
    jsonout.output("components", report)


def _cmd_paths(a: argparse.Namespace) -> None:
    cfg = get_config()
    rows = [
        ("home", paths.home()),
        ("config", paths.config_file()),
        ("cache", paths.cache_dir()),
        ("models", paths.models_dir()),
        ("tools", paths.tools_dir()),
        ("stage", cfg.stage_dir),
        ("styles", paths.styles_dir()),
        ("presets", paths.presets_dir()),
        ("profiles", paths.profiles_dir()),
        ("projects", cfg.projects_dir),
    ]
    from cutpoint import cacheprune  # noqa: PLC0415

    size = cacheprune.cache_size()
    if jsonout.active():
        for key, path in rows:
            jsonout.output(key, path)
        jsonout.output("missing", [key for key, path in rows if not path.exists()])
        jsonout.output("cache_bytes", size)
        return
    width = max(len(k) for k, _ in rows)
    for key, path in rows:
        state = "" if path.exists() else "  (missing)"
        if key == "cache" and size is not None:
            state = f"  ({cacheprune.human_size(size)})"
        print(f"{key:<{width}}  {path}{state}")


def _cmd_cache(a: argparse.Namespace) -> None:
    from cutpoint import cacheprune  # noqa: PLC0415

    if a.max_size is not None:
        report = cacheprune.cap(a.max_size, include_projects=a.all, dry_run=a.dry_run)
    else:
        report = cacheprune.prune(a.prune, include_projects=a.all, dry_run=a.dry_run)
    verb = "Would remove" if a.dry_run else "Removed"
    for r in report.removed:
        size = cacheprune.human_size(r.bytes)
        logger.info("%s %s (%s, last used %s)", verb, r.path, size, r.used_at()[:10])
    kept = report.kept
    projects = (
        f", {kept[cacheprune.PROJECT]} of projects (--all removes them)"
        if kept[cacheprune.PROJECT]
        else ""
    )
    for r in report.stale:
        logger.info("%s %s (%s, older version)", verb, r.path, cacheprune.human_size(r.bytes))
    removed = f"{verb} {len(report.removed)} cache folder{'' if len(report.removed) == 1 else 's'}"
    if report.stale:
        removed += f" and {len(report.stale)} file{'' if len(report.stale) == 1 else 's'} of an older version"
    if a.max_size is not None:
        logger.info(
            "%s for the %s cap (%s); kept %d used more recently%s, %d in use",
            removed,
            cacheprune.human_size(a.max_size),
            cacheprune.human_size(report.freed),
            kept[cacheprune.RECENT],
            projects,
            kept[cacheprune.IN_USE],
        )
    else:
        logger.info(
            "%s not used for %d day%s (%s); kept %d used since%s, %d in use",
            removed,
            a.prune,
            "" if a.prune == 1 else "s",
            cacheprune.human_size(report.freed),
            kept[cacheprune.RECENT],
            projects,
            kept[cacheprune.IN_USE],
        )
    cacheprune.warn_over_cap(report)
    jsonout.output("cache", report.cache)
    if a.max_size is not None:
        jsonout.output("max_size_bytes", report.max_size)
    else:
        jsonout.output("days", report.days)
    jsonout.output("all", report.include_projects)
    jsonout.output("dry_run", report.dry_run)
    jsonout.output(
        "removed",
        [
            {
                "path": r.path,
                "bytes": r.bytes,
                "last_used": r.used_at(),
            }
            for r in report.removed
        ],
    )
    jsonout.output("stale", [{"path": r.path, "bytes": r.bytes} for r in report.stale])
    jsonout.output("count", len(report.removed))
    jsonout.output("freed_bytes", report.freed)
    jsonout.output("kept", report.kept)
    jsonout.output("failed", report.failed)
    jsonout.output("cache_bytes", report.size)
    if a.max_size is not None:
        jsonout.output("cache_bytes_after", report.after)


def _cmd_capabilities(a: argparse.Namespace) -> None:
    from cutpoint import capabilities  # noqa: PLC0415 - probes ffmpeg, only when asked
    from cutpoint.ffmpeg_utils import find_tool  # noqa: PLC0415

    for tool in ("ffmpeg", "ffprobe"):  # no ffmpeg: nothing below can say what it encodes with
        find_tool(tool)  # raises FFmpegNotFoundError: ffmpeg_missing, exit 1
    data = capabilities.report()
    if not jsonout.active():
        print(capabilities.format_report(data))
        return
    for key, value in data.items():  # the report's own keys
        jsonout.output(key, value)
    torch_info = data.get("torch") or {}
    if torch_info.get("warning"):
        jsonout.warn("torch_no_cuda", f"{torch_info['warning']} Fix: {torch_info['fix']}")
    sdk = data.get("insta360_sdk") or {}
    if sdk.get("warning"):
        jsonout.warn("sdk_needs_nvidia", sdk["warning"])


def _table(rows: list[tuple[str, ...]]) -> None:
    """Print ``rows`` (the first is the header) as left-aligned columns."""
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip())


def _applies_text(applies: dict[str, list[str]]) -> str:
    items = [f"category:{c}" for c in applies["categories"]]
    items += [f"profile:{p}" for p in applies["profiles"]]
    return " ".join(items) or "-"


def _cmd_style_list(a: argparse.Namespace) -> None:
    from cutpoint import stylefiles  # noqa: PLC0415

    entries = stylefiles.list_styles()
    for e in entries:
        if not e["valid"]:
            message = f"style {e['name']!r} cannot be used: {'; '.join(e['problems'])}"
            jsonout.warn("invalid_style", message, [e["path"]])
    if jsonout.active():
        jsonout.output("styles_dir", paths.styles_dir())
        jsonout.output("styles", entries)
        return
    rows = [("name", "type", "base", "source", "applies to", "status")]
    for e in entries:
        status = "ok" if e["valid"] else "invalid: " + "; ".join(e["problems"])
        rows.append(
            (
                e["name"],
                e["type"],
                e["base"] or "-",
                e["source"] or "-",
                _applies_text(e["applies_to"]),
                status,
            )
        )
    _table(rows)


def _cmd_style_show(a: argparse.Namespace) -> None:
    from cutpoint import stylefiles  # noqa: PLC0415

    info = stylefiles.show(a.name)
    if jsonout.active():
        for key, value in info.items():
            jsonout.output(key, value)
        return
    kind = "built-in style" if info["type"] == "built-in" else "your style"
    extra = f", source {info['source']}" if info["source"] else ""
    print(f"name: {info['name']} ({kind}{extra})")
    print(f"base: {info['base']}")
    for label, key in (("file", "path"), ("description", "description"), ("profile", "profile")):
        if info[key]:
            print(f"{label}: {info[key]}")
    print(f"applies to: {_applies_text(info['applies_to'])}")
    print(f"hash: {info['hash']}")
    if info["kind"] == "action-cam":
        print(f"mask_friends: {str(info['mask_friends']).lower()}")
        print(f"must_include_crash: {info['must_include_crash']:g}")
    print("weights:")
    rows = [("  feature", "weight", "from")]
    rows += [(f"  {w['feature']}", f"{w['weight']:g}", w["from"]) for w in info["weights"]]
    _table(rows)


def _cmd_style_create(a: argparse.Namespace) -> None:
    from cutpoint import stylefiles  # noqa: PLC0415

    existed = a.name in stylefiles.user_files()
    path, res = stylefiles.create(
        a.name,
        base=a.base,
        weights=stylefiles.parse_weights(a.weight or []),
        description=a.description,
        applies_to=stylefiles.parse_applies(a.applies_to) if a.applies_to else None,
        profile=a.profile,
        from_file=Path(a.from_file).expanduser() if a.from_file else None,
        force=a.force,
    )
    for code, message in res.warnings:
        logger.warning("%s: %s", path, message)
        jsonout.warn(code, message, [path])
    logger.info("%s style %r: %s", "replaced" if existed else "saved", a.name, path)
    jsonout.output("name", a.name)
    jsonout.output("path", path)
    jsonout.output("replaced", existed)
    jsonout.output("style", stylefiles.show(a.name))


def _cmd_style_validate(a: argparse.Namespace) -> None:
    from cutpoint import stylefiles  # noqa: PLC0415

    res = stylefiles.validate(a.target)
    where = res["path"] or res["name"]
    for w in res["warnings"]:
        logger.warning("%s: %s", where, w["message"])
        jsonout.warn(w["code"], w["message"], [res["path"]] if res["path"] else [])
    for key, value in res.items():
        if key != "warnings":
            jsonout.output(key, value)
    if not res["valid"]:
        raise jsonout.ArgumentError(f"{where} is not a valid style: {'; '.join(res['problems'])}")
    for note in res["notes"]:
        logger.info("%s: %s", where, note)
    logger.info("%s is a valid style", where)


def _cmd_style_delete(a: argparse.Namespace) -> None:
    from cutpoint import stylefiles  # noqa: PLC0415

    path = stylefiles.delete(a.name)
    logger.info("deleted style %r: %s", a.name, path)
    jsonout.output("name", a.name)
    jsonout.output("path", path)


def _cmd_style_features(a: argparse.Namespace) -> None:
    from cutpoint import stylefiles  # noqa: PLC0415

    rows = stylefiles.feature_list()
    if jsonout.active():
        jsonout.output("features", rows)
        return
    table = [("feature", "layer", "available", "needs", "what it measures")]
    for f in rows:
        avail = "yes" if f["available"] else "no"
        table.append((f["name"], f["layer"], avail, f["extra"] or "-", f["description"]))
    _table(table)


def _cmd_guide(a: argparse.Namespace) -> None:
    # guide.md sits inside the package, so wheels and editable installs read the same file.
    _write_stdout_bytes((files("cutpoint") / "guide.md").read_bytes())


def _write_stdout_bytes(data: bytes) -> None:
    """Bytes to stdout as-is, so a non-UTF-8 console encoding cannot fail on non-ASCII text."""
    sys.stdout.flush()
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


def _cmd_skill_install(a: argparse.Namespace) -> None:
    from cutpoint import skill  # noqa: PLC0415

    skills_dir = Path(a.dir).expanduser() if a.dir else skill.default_dir()
    target, written = skill.install(skills_dir, force=a.force)
    if written:
        logger.info("installed the Cutpoint skill: %s", target)
    else:
        logger.info("the Cutpoint skill is already installed: %s", target)


def _cmd_skill_print(a: argparse.Namespace) -> None:
    from cutpoint import skill  # noqa: PLC0415

    _write_stdout_bytes(skill.skill_bytes())


def _cmd_proxy(a: argparse.Namespace) -> None:
    logger.warning("Use at your own risk. Subscription proxy connects to third-party endpoints.")
    from cutpoint.assistant import cliproxy  # noqa: PLC0415

    try:
        cliproxy.run(port=a.port)
    except cliproxy.ProxyError as err:
        logger.error("proxy failed: %s", err)
        sys.exit(1)


def _cmd_login(a: argparse.Namespace) -> None:
    logger.warning("Use at your own risk. Subscription login connects to third-party endpoints.")
    from cutpoint.assistant import cliproxy  # noqa: PLC0415

    if a.provider == "antigravity":
        try:
            ans = (
                input(
                    "Antigravity sign-in may provision a free-tier project if your account has none. Continue? [y/N]: "
                )
                .strip()
                .lower()
            )
        except EOFError:
            ans = "n"
        if ans not in ("y", "yes"):
            logger.info("login aborted")
            sys.exit(1)

    try:
        st = cliproxy.login_interactive(a.provider, open_browser=not a.no_browser)
    except cliproxy.LoginError as err:
        logger.error("%s", err)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
    who = f" as {st.get('email')}" if st.get("email") else ""
    logger.info("logged in to %s%s", cliproxy.TITLES.get(a.provider, a.provider), who)


def _cmd_logout(a: argparse.Namespace) -> None:
    from cutpoint.assistant import cliproxy  # noqa: PLC0415

    try:
        cliproxy.logout(a.provider)
    except cliproxy.ProxyError as err:
        logger.error("logout failed: %s", err)
        sys.exit(1)
    logger.info("logged out of %s", cliproxy.TITLES.get(a.provider, a.provider))


def _port(text: str) -> int:
    """argparse type: a TCP port, 1-65535."""
    try:
        port = int(text)
    except ValueError:
        port = 0
    if not 0 < port < 65536:
        raise argparse.ArgumentTypeError(f"{text!r}: expected a port number, 1-65535")
    return port


def _cmd_ui(a: argparse.Namespace) -> None:
    from cutpoint.ui import run  # noqa: PLC0415

    run(a.port)


def _add_selection_arguments(p: argparse.ArgumentParser, *, mix: bool) -> None:
    """Which moments ``clips`` exports (``assemble <project>`` too): ``--top``, ``--ids``,
    ``--segments`` (and ``--mix`` with ``mix``), ``--max-total`` and ``--order``."""
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--top", type=positive_int, help="top N by score (default: fits style target)")
    sel.add_argument("--ids", nargs="+", help="explicit candidate ids, e.g. h001 h004")
    sel.add_argument(
        "--segments",
        help="JSON list of {source,start,end,label} exported "
        "exactly, in the given order (no highlights.json needed; --order arc reorders "
        "a cutpoint mix file)",
    )
    sel.add_argument(
        "--sequence",
        action="store_true",
        help="export the project's sequence (ui/review.json, as `cutpoint sequence` and "
        "`cutpoint ui` edit it) in its order, at the edges `cutpoint sequence show` plans: "
        "smart tails and speech-aware cuts on unless --no-smart-tail / --no-speech-aware "
        "(with the default timing options: --extend*, --tail-*, --event-* and --speech-max-* "
        "move the edges, as on any export)"
        + ("" if mix else "; with the joins saved with it unless --joins"),
    )
    if mix:
        sel.add_argument(
            "--mix",
            action="store_true",
            help="(action-cam module) export <project>/mix_segments.json (runs "
            "`cutpoint mix` first if missing) in arc order",
        )
    p.add_argument(
        "--max-total",
        type=positive_float,
        help="cap total duration (s): best-scoring moments that fit, e.g. 60",
    )
    p.add_argument(
        "--order",
        choices=["chronological", "score", "story", "arc"],
        help="playback order (default: story; chronological for commentary"
        + (
            "; arc with --mix: scenic opener, the day by stretch, crash finale, scenic outro)"
            if mix
            else ")"
        ),
    )


def _add_export_arguments(
    p: argparse.ArgumentParser,
    *,
    force: str,
    audio_fade: str | None,
    peaks: str,
    recorded: str = RECORDED,
) -> None:
    """How ``clips`` exports the moments (``assemble <project>`` too): ``--vertical``, ``--size``,
    ``--force`` (help ``force``), ``--crop``, the tails, the padding, the speech options and
    ``--audio-fade`` (help ``audio_fade``; None: the export's), the 360, peak compression
    (``peaks``: what it applies to), LUT and colour options (``recorded``: where the grade is
    recorded)."""
    p.add_argument("--vertical", action="store_true", help="9:16 1080x1920 center crop")
    p.add_argument(
        "--size",
        type=parse_size,
        metavar="WxH",
        help="output resolution, e.g. 1920x1080 (default: the orientation with most "
        "footage, short side capped at 1080); ignored with --vertical and when the export has "
        "360 clips (all its clips are then 1920x1080, or 1080x1920 with --vertical)",
    )
    p.add_argument("--force", action="store_true", help=force)
    p.add_argument(
        "--crop",
        metavar="auto|none|W:H:X:Y",
        help="crop before scaling: auto = cropdetect per source (cached); "
        "default: project.json per-source setting, else none; 360 clips are not cropped",
    )
    p.add_argument(
        "--smart-tail",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="extend speech-ended clips until the reaction settles (default: on, per style)",
    )
    p.add_argument(
        "--tail-min",
        type=non_negative_float,
        metavar="S",
        help="guaranteed tail after the last word (default: style, 1.5 s)",
    )
    p.add_argument(
        "--tail-max",
        type=non_negative_float,
        metavar="S",
        help="max extension after the last word (default: style, 5 s)",
    )
    p.add_argument(
        "--event-tails",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="extend clips to cover a payoff event (kill, banner, laughter, "
        "VLM moment) that starts soon after the speech (default: on when "
        "<project>/events.json exists)",
    )
    p.add_argument(
        "--event-window",
        type=positive_float,
        metavar="S",
        help="payoff must start within S s after the speech (default: 10)",
    )
    p.add_argument(
        "--extend",
        type=non_negative_float,
        metavar="S",
        help="pad both ends of every clip by S seconds, after smart/event tails "
        "(clamped to the source and its readable range; default 0)",
    )
    p.add_argument(
        "--extend-start",
        type=non_negative_float,
        metavar="S",
        help="padding before the start (overrides --extend)",
    )
    p.add_argument(
        "--extend-end",
        type=non_negative_float,
        metavar="S",
        help="padding after the end (overrides --extend)",
    )
    _add_speech_arguments(p, "on, per style", audio_fade)
    _add_pano_arguments(p, "auto")
    p.add_argument(
        "--no-stitch",
        action="store_true",
        help="360 projects: export without stitching the moments' recordings with the "
        "Insta360 SDK first (default: stitch the ones not stitched yet when the SDK runs, "
        "unless pano.auto_stitch is false or --pano-source is studio or dfisheye)",
    )
    _add_compress_peaks_argument(p, peaks)
    _add_lut_arguments(p, recorded)
    _add_color_arguments(p, recorded)


def _add_format_argument(p: argparse.ArgumentParser) -> None:
    """``--format mp4|fcpxml|otio`` (``output_format``, see cutpoint.config.OUTPUT_FORMATS)."""
    p.add_argument(
        "--format",
        dest="output_format",
        choices=OUTPUT_FORMATS,
        default="mp4",
        help="mp4: join the clips into the final video, without timelines; fcpxml (Final Cut "
        "Pro, DaVinci Resolve) or otio (DaVinci Resolve 18.5+, OpenTimelineIO tools): write "
        "only that timeline, referencing the kept clips, without joining or encoding; the "
        ".srt subtitles either way (default: mp4)",
    )


def _add_speech_arguments(
    p: argparse.ArgumentParser, default_on: str, audio_fade: str | None = None
) -> None:
    """``--speech-aware``, ``--speech-max-extend``, ``--speech-max-lead``, ``--audio-fade``
    (help ``audio_fade``; None: the fade baked into every clip)."""
    p.add_argument(
        "--speech-aware",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="move in/out points that fall mid-utterance (whisper words, voice "
        "activity, laughter) to the utterance start/end and keep clips of one "
        f"source from overlapping (default: {default_on})",
    )
    p.add_argument(
        "--speech-max-extend",
        type=non_negative_float,
        metavar="S",
        help="max seconds an end moves later to finish an utterance (default 8)",
    )
    p.add_argument(
        "--speech-max-lead",
        type=non_negative_float,
        metavar="S",
        help="max seconds a start moves earlier to catch an utterance's start (default 5)",
    )
    p.add_argument(
        "--audio-fade",
        type=non_negative_float,
        default=0.25,
        metavar="S",
        help=audio_fade or "audio fade in/out baked into every clip (default 0.25; 0 = off)",
    )


def _add_pano_arguments(p: argparse.ArgumentParser, default: str | None) -> None:
    """``--pano-source`` / ``--pano-cmd-every`` for 360 (Insta360) sources."""
    p.add_argument(
        "--pano-source",
        choices=["auto", "sdk", "studio", "dfisheye"],
        default=default,
        help="360 clips: render from the SDK stitch, a Studio equirect export or "
        "the raw dual fisheye (preview, seam); auto = best available "
        f"(default: {default or 'the mode recorded per clip, else auto'})",
    )
    p.add_argument(
        "--pano-cmd-every",
        type=positive_int,
        metavar="N",
        help="360 clips: update the virtual camera every N frames (default 1 = smoothest; "
        "higher = faster, less smooth)",
    )


def _add_vision_arguments(p: argparse.ArgumentParser, lead: str) -> None:
    """``--vision`` / ``--vision-top``; ``lead`` starts the ``--vision`` help."""
    p.add_argument(
        "--vision",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=f"{lead}--no-vision skips it when config.json turns it on; it changes only the "
        "rating, see --no-vision-detect for the other vision uses "
        "(default: vision in config.json, else off)",
    )
    p.add_argument(
        "--vision-top",
        type=positive_int,
        default=None,
        metavar="N",
        help="most moments sent to vision (default: the edit's moments (not must-include ones) "
        "plus max(2, 30%% of the edit's moments) below its cut, at most 24)",
    )


def _add_visual_index_argument(p: argparse.ArgumentParser) -> None:
    """``--visual-index`` / ``--no-visual-index``."""
    p.add_argument(
        "--visual-index",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="also write the frame embeddings the AI Chat's visual search reads (CLIP, about "
        "one frame per second; needs the events extra and a CUDA GPU) for gameplay and talk "
        "footage; action, sport and action-cam footage always has them. It changes no "
        "ranking. --no-visual-index skips it when config.json turns it on "
        "(default: visual_index in config.json, else off)",
    )


def _add_ocr_det_skip_argument(p: argparse.ArgumentParser) -> None:
    """``--ocr-det-skip`` / ``--no-ocr-det-skip``."""
    p.add_argument(
        "--ocr-det-skip",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="gameplay HUD text: skip the text detection of a HUD region that has not "
        "changed since it last ran, which makes the read faster. The read is cached apart "
        "from one without it. --no-ocr-det-skip turns it off when config.json turns it on "
        "(default: ocr_det_skip in config.json, else off)",
    )


def _add_hud_map_argument(p: argparse.ArgumentParser) -> None:
    """``--hud-map`` / ``--no-hud-map`` (#1485)."""
    p.add_argument(
        "--hud-map",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="gameplay HUD discovery: ask the vision model to point at the HUD regions, and "
        "top up a discovered preset that has no such map. --no-hud-map leaves both out (no "
        "webcam box for the menu check then); regions a map found earlier are kept and read "
        "(default: hud_map in config.json, else on)",
    )


def _add_vision_detect_all_argument(p: argparse.ArgumentParser) -> None:
    """``--vision-detect-all`` / ``--no-vision-detect-all`` (#1069)."""
    p.add_argument(
        "--vision-detect-all",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="--style auto: show every source to the vision model, not only the unsure ones "
        "(about one vision call per source); it settles unsure sources and changes a sure one "
        "only when it is gameplay in which the vision answer and the read HUD text both see no "
        "game (then action, general or talk); never on the vision answer alone. "
        "It turns --vision-detect on; not with --no-vision-detect. "
        "--no-vision-detect-all turns it off when config.json turns it on "
        "(default: vision_detect_all in config.json, else off)",
    )


def _add_vision_detect_argument(p: argparse.ArgumentParser) -> None:
    """``--vision-detect`` / ``--no-vision-detect``."""
    p.add_argument(
        "--vision-detect",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="the detection's vision: frames to the vision model to recognize unsure footage "
        "and camera footage without telemetry (--style auto), map a game's HUD and label its "
        "kill feed, and read overlays (events --layers overlay); on by default. "
        "--no-vision-detect sends no new frames for them (OCR and pixel rules instead; the "
        "VLM layer of events and the crash step's activity discovery still use the model); "
        "--vision-detect also warns when the Vision provider lacks consent "
        "(default: vision_detect in config.json, else on)",
    )


def _ollama_url_arg(text: str) -> str:
    """argparse type of ``--ollama-url``: the value, if it has a host and a valid port."""
    from cutpoint.backends import split_ollama_url, without_login  # noqa: PLC0415

    try:
        parts, _ = split_ollama_url(text.strip(), "--ollama-url")
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from None
    if not parts.hostname:
        raise argparse.ArgumentTypeError(f"--ollama-url {without_login(text)!r}: no host")
    return text


def _add_ollama_arguments(p: argparse.ArgumentParser) -> None:
    """``--ollama-url`` / ``--ollama-model`` for the vision step."""
    p.add_argument(
        "--ollama-url",
        type=_ollama_url_arg,
        help="default: vision_assistant.url in config.json (when the Vision role is an Ollama), "
        "$OLLAMA_HOST, ollama_url in config.json, or http://127.0.0.1:11434",
    )
    p.add_argument(
        "--ollama-model",
        help="default: $CUTPOINT_VISION_MODEL, vision_assistant.model in config.json (when "
        "the Vision role is an Ollama), or qwen3.5:9b",
    )


def _add_source_filter_arguments(p: argparse.ArgumentParser) -> None:
    """``--exclude`` / ``--recursive``: which files of folder inputs are used."""
    p.add_argument(
        "--exclude",
        action="append",
        metavar="GLOB",
        help="skip files whose name or full path matches (repeatable), e.g. --exclude '*DVR*'",
    )
    p.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="search sub-folders of folder inputs (default: no)",
    )


def _add_json_argument(p: argparse.ArgumentParser) -> None:
    """``--json``: the command's result as one JSON object on stdout (see cutpoint.jsonout)."""
    p.add_argument(
        "--json",
        dest="json_result",
        action="store_true",
        help="print the result as one JSON object on stdout (logs stay on stderr)",
    )
    p.set_defaults(json_command=p.prog.split(" ", 1)[1])


class UsageError(SystemExit):
    """argparse's exit 2, with the parser and message (for the --json envelope)."""

    def __init__(self, parser: argparse.ArgumentParser, message: str, code: object) -> None:
        super().__init__(code)
        self.parser = parser
        self.message = message


class _Parser(argparse.ArgumentParser):
    """ArgumentParser whose errors (usage and message on stderr, exit 2) raise UsageError."""

    def error(self, message: str) -> NoReturn:
        if sys.stderr is None:  # argparse would print the usage to stdout instead
            raise UsageError(self, message, 2)
        try:
            super().error(message)
        except SystemExit as exc:
            raise UsageError(self, message, exc.code) from None


class _QuietParser(_Parser):
    """:class:`_Parser` that prints nothing (its sub-commands' parsers get the same class)."""

    def _print_message(self, message: str, file: Any = None) -> None:
        pass


def _add_style_parsers(sub: argparse._SubParsersAction) -> None:
    """``cutpoint style list | show | create | validate | delete | features``."""
    sy = sub.add_parser(
        "style",
        help="list, show, create, check and delete scoring styles (your styles are saved in "
        "the styles folder, see cutpoint paths)",
    )
    verbs = sy.add_subparsers(dest="style_command", required=True)
    ls = verbs.add_parser(
        "list", help="built-in and your styles, with source, base, applies_to and status"
    )
    _add_json_argument(ls)
    ls.set_defaults(func=_cmd_style_list)

    sh = verbs.add_parser(
        "show", help="a style's effective weights (its base's, then its own), and their origin"
    )
    sh.add_argument("name", help="style name")
    _add_json_argument(sh)
    sh.set_defaults(func=_cmd_style_show)

    cr = verbs.add_parser(
        "create",
        help="save a style of your own: weights over a built-in style (source: hand)",
    )
    cr.add_argument(
        "name", help="new style name: letters, digits, - and _ (not a built-in name, not auto)"
    )
    cr.add_argument(
        "--base",
        metavar="STYLE",
        help="the built-in style it builds on (required unless the --from file has one)",
    )
    cr.add_argument(
        "--weight",
        nargs="+",
        action="extend",
        metavar="FEATURE=W",
        help="a feature weight over the base's (0 or more); see cutpoint style features",
    )
    cr.add_argument("--description", metavar="TEXT", help="what the style is for")
    cr.add_argument(
        "--applies-to",
        nargs="+",
        action="extend",
        metavar="KIND:NAME",
        help="category:NAME (action-cam, gameplay, action, talk, general) or profile:NAME; stored "
        "for later automatic use, a style is used by --style NAME",
    )
    cr.add_argument("--profile", metavar="NAME", help="activity profile name (stored)")
    cr.add_argument(
        "--from",
        dest="from_file",
        metavar="FILE",
        help="start from this style JSON (also an old one); the options above replace "
        "its values and --weight adds to its weights; its source is kept",
    )
    cr.add_argument("--force", action="store_true", help="replace your style of this name")
    _add_json_argument(cr)
    cr.set_defaults(func=_cmd_style_create)

    va = verbs.add_parser(
        "validate", help="check a style or style file and say what is wrong (exit 1 if invalid)"
    )
    va.add_argument("target", metavar="NAME|FILE", help="style name or path to a .json file")
    _add_json_argument(va)
    va.set_defaults(func=_cmd_style_validate)

    de = verbs.add_parser("delete", help="delete one of your styles (built-ins cannot be)")
    de.add_argument("name", help="style name")
    _add_json_argument(de)
    de.set_defaults(func=_cmd_style_delete)

    fe = verbs.add_parser(
        "features", help="the features style weights can name, and which this install has"
    )
    _add_json_argument(fe)
    fe.set_defaults(func=_cmd_style_features)


# ``cutpoint profile VERB ...``; any other word after ``profile`` is a project.
PROFILE_VERBS = ("list", "show", "create", "validate", "delete")


def _profile_verb(tokens: Sequence[str]) -> bool:
    """Whether ``tokens`` (the command line) run ``cutpoint profile <verb>``: the first word
    that is not an option is ``profile`` and the next one a :data:`PROFILE_VERBS` verb. A
    project named like a verb is given as ``projects/<name>``."""
    words = list(tokens)
    i = next((k for k, t in enumerate(words) if not t.startswith("-")), None)
    return (
        i is not None
        and words[i] == "profile"
        and words[i + 1 : i + 2] in ([v] for v in PROFILE_VERBS)
    )


def _add_profile_verb_parsers(sub: argparse._SubParsersAction) -> None:
    """``cutpoint profile list | show | create | validate | delete`` (the profile library)."""
    pf = sub.add_parser(
        "profile",
        help="list, show, create, check and delete activity profiles (your profiles are "
        "saved in the profiles folder, see cutpoint paths)",
    )
    verbs = pf.add_subparsers(dest="profile_command", required=True)
    ls = verbs.add_parser(
        "list", help="the built-in base (the floor) and generic, then your profiles, with source"
    )
    _add_json_argument(ls)
    ls.set_defaults(func=_cmd_profile_list)

    sh = verbs.add_parser("show", help="a profile's captions, words and wording")
    sh.add_argument("name", help="profile name")
    _add_json_argument(sh)
    sh.set_defaults(func=_cmd_profile_show)

    cr = verbs.add_parser(
        "create", help="save a profile of your own from a JSON file (source: hand)"
    )
    cr.add_argument(
        "name",
        help="profile name: letters, digits, - and _ (not base or generic); it replaces the "
        "file's own name",
    )
    cr.add_argument(
        "--from",
        dest="from_file",
        metavar="FILE",
        required=True,
        help="the profile JSON (- reads standard input); see the JSON block of cutpoint profile show generic",
    )
    cr.add_argument("--force", action="store_true", help="replace your profile of this name")
    _add_json_argument(cr)
    cr.set_defaults(func=_cmd_profile_create)

    va = verbs.add_parser(
        "validate",
        help="check a profile or profile file and say what is wrong (exit 1 if invalid)",
    )
    va.add_argument("target", metavar="NAME|FILE", help="profile name or path to a .json file")
    _add_json_argument(va)
    va.set_defaults(func=_cmd_profile_validate)

    de = verbs.add_parser("delete", help="delete one of your profiles (base and generic cannot be)")
    de.add_argument("name", help="profile name")
    _add_json_argument(de)
    de.set_defaults(func=_cmd_profile_delete)


# What --context steers in analyze and edit (#1068).
ANALYSIS_CONTEXT_USE = (
    "a hint in the footage question of --style auto, the crash step's activity profile (as "
    "crashes --context) and the words given to the vision rating and dialogue models; recorded "
    "in highlights.json for events, rerank and resume"
)


def _add_inputs_argument(p: argparse.ArgumentParser, metavar: str) -> None:
    """The ``inputs`` of edit, detect and analyze."""
    p.add_argument(
        "inputs", nargs="+", metavar=metavar, help="one or more video files and/or folders"
    )


def _add_analysis_arguments(p: argparse.ArgumentParser) -> None:
    """The analysis options analyze and edit share, after their own ones."""
    _add_context_argument(p, ANALYSIS_CONTEXT_USE)
    from cutpoint.events.cli import add_player_argument  # noqa: PLC0415

    add_player_argument(p)  # the one definition of `cutpoint events --player`
    _add_skip_argument(p)
    _add_visual_index_argument(p)
    _add_ocr_det_skip_argument(p)
    _add_hud_map_argument(p)
    _add_vision_detect_argument(p)
    _add_vision_detect_all_argument(p)


def _add_edit_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint edit``: analyze, clips and assemble in one command."""
    ed = sub.add_parser(
        "edit",
        help="one command: analyze, export clips and assemble the final video with "
        "subtitles (<video>-final.mp4 and .srt in the project folder)",
    )
    _add_inputs_argument(ed, "video")
    ed.add_argument(
        "--kind",
        choices=list(KINDS),
        default="highlights",
        help="what to make: highlights (up to 3 min, chronological, crossfades), montage "
        "(up to 60 s, best first, crossfades), clips (the 10 best as clips, hard cuts) or "
        "funny-moments (funny style, 8 moments, chronological, burned-in captions); "
        "all loudness-normalised (default: highlights)",
    )
    ed.add_argument(
        "--style",
        choices=[AUTO, *style_names()],
        help="analysis preset (default: auto; funny-moments always picks funny); auto picks one "
        "from the footage (gameplay, action cam, action, talk or general; ambiguous: gaming when "
        f"it leans to gameplay, else {auto_fallback(HYPE)})",
    )
    ed.add_argument(
        "--out",
        help="project dir; a bare name or projects/<name> goes under the configured projects "
        "folder. Default: <projects>/<first input's name> (a file's name without extension, "
        "or the folder's name)",
    )
    ed.add_argument("--top", type=positive_int, help="top N by score (default: per kind)")
    ed.add_argument(
        "--max-total",
        type=positive_float,
        help="cap total duration (s): best-scoring moments that fit (default: per kind)",
    )
    ed.add_argument("--vertical", action="store_true", help="9:16 1080x1920 center crop")
    ed.add_argument(
        "--force",
        action="store_true",
        help="replace the clips of an earlier run (as clips --force)",
    )
    ed.add_argument(
        "--keep-clips",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep the clips in the clips folder; --no-keep-clips exports them into a "
        "temporary folder, removed after the final video is made, and leaves the clips "
        "folder alone (not with --kind clips or a timeline --format; default: keep)",
    )
    _add_format_argument(ed)
    ed.add_argument(
        "--events",
        action="store_true",
        help="also run `cutpoint events` to re-rank the moments (needs the events extra and "
        "cutpoint setup)",
    )
    _add_vision_arguments(
        ed,
        "rate the default edit and the moments below its cut with the vision model, as analyze "
        "--vision; ",
    )
    _add_ollama_arguments(ed)
    _add_analysis_arguments(ed)
    _add_compress_peaks_argument(ed, "baked into the clips and so the final video")
    _add_lut_arguments(ed)
    _add_color_arguments(ed)
    _add_json_argument(ed)
    ed.set_defaults(func=_cmd_edit, usage_check=lambda a: _check_edit(ed, a))


def _add_detect_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint detect``."""
    dt = sub.add_parser(
        "detect",
        help="detect the footage category (gameplay, action cam, action, talk, general) and the "
        "style --style auto picks; reads only a few frames and the container tags",
    )
    _add_inputs_argument(dt, "input")
    _add_source_filter_arguments(dt)
    _add_vision_detect_argument(dt)
    _add_vision_detect_all_argument(dt)
    _add_ollama_arguments(dt)
    _add_context_argument(dt, "a hint in the vision model's footage question")
    _add_json_argument(dt)
    dt.set_defaults(func=_cmd_detect, usage_check=lambda a: _check_vision_detect(dt, a))


def _add_analyze_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint analyze``."""
    an = sub.add_parser("analyze", help="find and rank highlight candidates")
    _add_inputs_argument(an, "input")
    _add_source_filter_arguments(an)
    an.add_argument(
        "--style",
        choices=[AUTO, *style_names()],
        default=AUTO,
        help="preset (default: auto); learned presets in "
        "<CUTPOINT_HOME>/styles/*.json are listed too (action-cam: telemetry-driven "
        "action-cam footage); auto picks one from the footage (gameplay, "
        "action cam, action, talk or general, see cutpoint detect; ambiguous: gaming when it "
        f"leans to gameplay, else the General style, {auto_fallback(HYPE)})",
    )
    an.add_argument(
        "--out",
        help="project dir; a bare name or projects/<name> (projects\\<name> on Windows) goes under "
        "the configured projects folder (CUTPOINT_PROJECTS_DIR / config.json). "
        "Default: <projects>/<input name> (a file's name without extension, or the folder's "
        "name), or the common parent folder's name for several inputs",
    )
    _add_vision_arguments(
        an,
        "rate the default edit and the moments below its cut with the vision model (Ollama, or "
        "the vision_assistant provider in config.json); ",
    )
    an.add_argument("--model", help="whisper model (default: medium on CUDA, small on CPU)")
    an.add_argument("--language", help="force transcription language, e.g. en")
    an.add_argument("--no-scenes", action="store_true", help="skip scene detection")
    an.add_argument(
        "--max-candidates", type=positive_int, help="per source, pre-merge (default: auto)"
    )
    _add_ollama_arguments(an)
    an.add_argument(
        "--recover",
        action="store_true",
        help="if a source has a read error, resume analysis after the bad "
        "region (seeks past it; no copy of the file is made)",
    )
    an.add_argument(
        "--must-include-crash",
        type=unit_float,
        metavar="CONF",
        help="crashes from crashes.json (the crash step or cutpoint crashes) with at least this "
        "confidence, 0-1, become must-include moments with their reaction; weaker ones are "
        "ranked like any moment (default: the style's, 0.6; 0 = none forced)",
    )
    _add_analysis_arguments(an)
    add_batch_size_argument(an)
    _add_json_argument(an)
    an.set_defaults(func=_cmd_analyze, usage_check=lambda a: _check_vision_detect(an, a))


def _add_clips_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint clips``."""
    cl = sub.add_parser("clips", help="export selected moments as numbered clips")
    cl.add_argument(
        "project",
        help="project dir containing highlights.json (a bare name "
        "is looked up in the projects folder)",
    )
    _add_selection_arguments(cl, mix=True)
    cl.add_argument(
        "--out",
        help=(
            "clips dir (default: <project>/clips or clips_vertical; with --mix, clips_mix or "
            "clips_mix_vertical)"
        ),
    )
    _add_export_arguments(
        cl,
        force="replace clips in a non-empty dir",
        audio_fade=None,
        peaks="baked into every clip with a true-peak limiter",
    )
    _add_json_argument(cl)
    cl.set_defaults(func=_cmd_clips)


def _add_extend_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint extend``."""
    ex = sub.add_parser(
        "extend",
        help="re-export an existing clips folder with extra "
        "padding (keeps file names and order; uses manifest.json)",
    )
    ex.add_argument("clips_dir")
    ex.add_argument(
        "--seconds",
        type=non_negative_float,
        default=0.0,
        metavar="S",
        help="padding added to both ends (default 0)",
    )
    ex.add_argument(
        "--start", type=non_negative_float, metavar="S", help="padding before (overrides)"
    )
    ex.add_argument("--end", type=non_negative_float, metavar="S", help="padding after (overrides)")
    ex.add_argument(
        "--out",
        help="output folder (default: sibling <clips_dir>_ext<S>s, _ext<A>-<B>s with "
        "--start/--end, or _speech without padding)",
    )
    ex.add_argument(
        "--force",
        action="store_true",
        help="write into a non-empty folder, or overwrite the input folder",
    )
    _add_speech_arguments(ex, "on")
    ex.add_argument(
        "--clip-override",
        nargs=2,
        action="append",
        metavar=("GLOB", "KEY=S"),
        help="per-clip setting for the clips whose file name matches GLOB: "
        "speech cap speech_max_extend=S or speech_max_lead=S (also read "
        "from manifest entries / segments), or total padding extend=S, "
        "extend_start=S or extend_end=S (replaces --seconds/--start/--end "
        "for those clips); repeatable",
    )
    ex.add_argument(
        "--reuse",
        metavar="DIR",
        help="earlier output folder: copy clips whose source, new in/out points, crop, "
        "grade, format and fade are identical there instead of re-encoding (not for "
        "--compress-peaks or 360 clips)",
    )
    _add_pano_arguments(ex, None)
    _add_json_argument(ex)
    ex.set_defaults(func=_cmd_extend)


def _add_events_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint events`` (its options are in :mod:`cutpoint.events.cli`)."""
    ev = sub.add_parser(
        "events",
        help="detect what happens: audio events, "
        "video+audio model descriptions, optional game-HUD OCR (writes "
        "events.json/events.txt)",
    )
    from cutpoint.events.cli import add_arguments as add_event_arguments  # noqa: PLC0415

    add_event_arguments(ev)
    add_batch_size_argument(ev, vlm=True)
    _add_json_argument(ev)
    ev.set_defaults(func=_cmd_events)


def _add_stage_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint stage``."""
    st = sub.add_parser(
        "stage",
        help="copy sources on slow or network storage to a "
        "local folder once; later reads use the copy",
    )
    st.add_argument("inputs", nargs="*", metavar="input", help="video files and/or folders")
    _add_source_filter_arguments(st)
    st.add_argument("--list", action="store_true", help="list staged copies")
    st.add_argument(
        "--clear",
        action="store_true",
        help="delete staged copies: all, or those of the given inputs, selected as staging "
        "would (with --exclude and --recursive); a missing input falls back to the "
        "copies recorded under it",
    )
    _add_json_argument(st)
    st.set_defaults(func=_cmd_stage)


def _add_crashes_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint crashes``."""
    cr = sub.add_parser(
        "crashes",
        help="(action-cam module) find crashes / "
        "wipeouts (telemetry + visual + "
        "audio + transcript, dense confirm) and write crashes.json",
    )
    cr.add_argument("project", help="analysed project (bare name = projects folder)")
    cr.add_argument(
        "--dense",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="confirm the best candidates on densely decoded frames (GPU; default: on)",
    )
    cr.add_argument(
        "--dense-top",
        type=int,
        default=15,
        metavar="N",
        help="candidates that get the dense confirm (default 15)",
    )
    cr.add_argument(
        "--sheets",
        type=int,
        default=15,
        metavar="N",
        help="contact sheets of the top N candidates in <project>/crash_check "
        "(default 15; 0 = none)",
    )
    cr.add_argument(
        "--lead",
        type=non_negative_float,
        default=5.0,
        metavar="S",
        help="clip lead-in before the first impact (default 5)",
    )
    cr.add_argument(
        "--max-after",
        type=non_negative_float,
        default=30.0,
        metavar="S",
        help="aftermath cap after the last impact (default 30)",
    )
    cr.add_argument(
        "--max-clip",
        type=positive_float,
        default=40.0,
        metavar="S",
        help="crash clip length cap (default 40)",
    )
    cr.add_argument(
        "--force", action="store_true", help="recompute the IMU grids and the dense confirm"
    )
    cr.add_argument(
        "--reanalyze",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="re-run the (cached) analysis so must-include crashes and the "
        "wipeout feature reach highlights.json (default: on)",
    )
    cr.add_argument(
        "--batch-size",
        type=_batch_size,
        default=0,
        metavar="N",
        help="close the dense confirm's CLIP model after N dense windows and load it again "
        "for the next ones, to give back memory on long runs; the results are the same "
        "(default: 0, keep it loaded)",
    )
    _add_activity_arguments(cr)
    _add_ollama_arguments(cr)
    _add_json_argument(cr)
    cr.set_defaults(func=_cmd_crashes)


def _add_profile_project_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint profile <project>`` (the library verbs: :func:`_add_profile_verb_parsers`)."""
    pf = sub.add_parser(
        "profile",
        help="pick or discover the project's activity profile (crash prompts and words; "
        "found in your library or discovered from the footage, refined by --context) and "
        "write activity.json; cutpoint profile list|show|create|validate|delete manage "
        "the profile library",
        description="Pick or discover a project's activity profile and write its "
        "activity.json. The profile library has its own commands: cutpoint profile "
        "list | show NAME | create NAME --from FILE | validate NAME|FILE | delete NAME.",
    )
    pf.add_argument(
        "project",
        help="analysed project (bare name = projects folder; a project named list, show, "
        "create, validate or delete: projects/<name>)",
    )
    _add_activity_arguments(pf)
    _add_ollama_arguments(pf)
    _add_json_argument(pf)
    pf.set_defaults(func=_cmd_profile)


def _add_resume_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint resume``."""
    rs = sub.add_parser(
        "resume",
        help="continue the interrupted run of a project (analyze, edit, events, crashes, "
        "profile, 360 analyze): runs its recorded command again, cached work is skipped",
    )
    rs.add_argument("project", help="project with a progress.json (bare name = projects folder)")
    rs.add_argument(
        "--dry-run", action="store_true", help="print the command and its step counts only"
    )
    _add_json_argument(rs)
    rs.set_defaults(func=_cmd_resume)


def _add_rerank_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint rerank``."""
    rr = sub.add_parser(
        "rerank",
        help="re-rank an analysed project with another style from its caches, in seconds "
        "(needs_analyze when a feature the style needs is missing)",
    )
    rr.add_argument("project", help="analysed project (bare name = projects folder)")
    rr.add_argument(
        "--style",
        required=True,
        choices=style_names(),
        help="the style to rank with (a built-in style or one of yours; not auto)",
    )
    rr_mode = rr.add_mutually_exclusive_group()
    rr_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="show the new ranking only; highlights.json stays as it is",
    )
    rr_mode.add_argument(
        "--analyze",
        action="store_true",
        help="when the caches lack a feature the style needs, analyze again with the style "
        "(minutes to hours) instead of stopping with needs_analyze",
    )
    rr.add_argument(
        "--top",
        type=positive_int,
        default=10,
        help="moments shown before and after (default 10)",
    )
    _add_json_argument(rr)
    rr.set_defaults(func=_cmd_rerank)


def _add_sequence_parsers(sub: argparse._SubParsersAction) -> None:
    """``cutpoint sequence show | apply``."""
    sq = sub.add_parser(
        "sequence",
        help="show the project's sequence (the one cutpoint ui edits) or change it with the "
        "AI Chat's edit ops",
    )
    verbs = sq.add_subparsers(dest="sequence_command", required=True)
    sh = verbs.add_parser(
        "show",
        help="each clip with its source range, the range the export plans, its length and "
        "its place in the edited video; the total and the base key",
    )
    sh.add_argument("project", help="analysed project (bare name = projects folder)")
    _add_json_argument(sh)
    sh.set_defaults(func=_cmd_sequence_show)

    ap = verbs.add_parser(
        "apply",
        help="apply a JSON list of edit ops (add, remove, move, trim, rename, cut_range, "
        "keep_range, shorten, fit_to, tighten, ...; ids h001 or span ids) and save the sequence "
        "in ui/review.json",
    )
    ap.add_argument("project", help="analysed project (bare name = projects folder)")
    ap.add_argument("ops", metavar="OPS", help="the ops JSON file (- reads standard input)")
    ap.add_argument(
        "--dry-run", action="store_true", help="show the result only; nothing is written"
    )
    ap.add_argument(
        "--base",
        metavar="KEY",
        help="the base key the ops were made on (sequence show); stale, nothing written, "
        "when the sequence or highlights.json changed since",
    )
    ap.add_argument(
        "--out",
        metavar="FILE",
        help="write the result as a segments file for clips --segments (a new file) instead "
        "of ui/review.json",
    )
    _add_json_argument(ap)
    ap.set_defaults(func=_cmd_sequence_apply)


def _add_mix_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint mix``."""
    mx = sub.add_parser(
        "mix",
        help="(action-cam module) pick a varied set of moments (runs, jumps, "
        "crashes, lifts, views, social) and write mix_segments.json",
    )
    mx.add_argument(
        "project", help="project analysed with --style action-cam (bare name = projects folder)"
    )
    mx.add_argument(
        "--target",
        type=positive_float,
        default=240.0,
        metavar="S",
        help="edit length (default 240)",
    )
    mx.add_argument(
        "--quotas",
        metavar="CAT=SHARE,...",
        help="category shares over the defaults run=.35,social=.2,crash=.12,"
        "scenery=.1,lift=.1,jump=.06,flex=.07 and the activity profile's mix shares "
        "(normalised)",
    )
    mx.add_argument(
        "--out",
        default=MIX_SEGMENTS,
        help="segments file (relative = inside the project; default mix_segments.json)",
    )
    mx.add_argument(
        "--exclude-file",
        default=MIX_EXCLUDE_FILE,
        metavar="FILE",
        help="source spans to leave out, [{source, start, end, category?}, ...] (relative = "
        f"inside the project; default {MIX_EXCLUDE_FILE}, written by `cutpoint 360 repair`)",
    )
    _add_json_argument(mx)
    mx.set_defaults(func=_cmd_mix)


def _add_assemble_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint assemble``."""
    asm = sub.add_parser(
        "assemble",
        help="join clips (filename order) into one video, or write their timeline; from a "
        "project, export its moments into a temporary folder first",
    )
    asm.add_argument(
        "clips_dir",
        metavar="clips_dir|project",
        help="a clips folder; or a project folder (with highlights.json, a bare name is looked "
        "up in the projects folder) or, with --segments, the project to write to: its moments "
        "are exported first (see the project options below)",
    )
    asm.add_argument(
        "--out",
        help="output file (default: <project>/final.mp4, or final_vertical.mp4 for clips_vertical "
        "or --vertical; the extension follows --format)",
    )
    _add_format_argument(asm)
    asm.add_argument(
        "--transition",
        choices=["cut", "fade"],
        default="cut",
        help="how clips join: hard cut or crossfade (default: cut)",
    )
    asm.add_argument(
        "--audio-transition",
        choices=AUDIO_TRANSITIONS,
        help="how the audio joins: cut or crossfade (default: cut with --transition cut, "
        "crossfade with fade); crossfade needs --transition fade",
    )
    asm.add_argument(
        "--fade-dur",
        type=positive_float,
        default=0.25,
        help="crossfade length in seconds with --transition fade or fade joins (default 0.25)",
    )
    asm.add_argument(
        "--joins",
        metavar="FILE",
        help='JSON file setting single joins: {"joins": [{"from": "001_a.mp4", "to": "002_b.mp4", '
        '"transition": "cut"|"fade"}]}, adjacent clip names in filename order; every other join '
        "uses --transition, and so does a pair that does not match (a WARNING). The audio "
        "follows: a cut join is an audio cut, a fade join uses --audio-transition (a crossfade "
        "with --transition cut)",
    )
    asm.add_argument(
        "--loudnorm", action="store_true", help="normalise to -14 LUFS, true peak below -1.5 dBTP"
    )
    asm.add_argument("--captions", action="store_true", help="burn in captions")
    _add_json_argument(asm)
    proj = asm.add_argument_group(
        "from a project",
        "With a project instead of a clips folder, the moments are exported as `cutpoint clips` "
        "exports them, with these options, into a temporary folder in the project, assembled, "
        "and the folder is removed (after a failure or Ctrl+C too); a clips folder is never "
        "touched. With --format fcpxml or otio the timeline references the clips, so they are "
        "kept in the clips folder `cutpoint clips` writes (--force to replace its clips).",
    )
    _add_selection_arguments(proj, mix=False)
    _add_export_arguments(
        proj,
        force="--format fcpxml|otio from a project: replace the clips in a non-empty clips "
        "folder (as clips --force)",
        audio_fade="audio fade in/out: baked into the clips exported from a project; added to "
        "the clips of a clips folder that have none baked in (clips from cutpoint clips / "
        "cutpoint extend already do); default 0.25, 0 = off",
        peaks="baked into the clips exported from a project, else applied to the clips not "
        "exported with it; the true-peak limiter runs even without --loudnorm",
        recorded="Recorded in the clips' manifest.json, kept only with --format fcpxml|otio",
    )
    # the options that only apply when assemble exports the moments of a project first
    # (argparse has no public list of a group's options)
    project_options = [
        act.dest for act in proj._group_actions if act.dest not in CLIPS_FOLDER_OPTIONS
    ]
    asm.set_defaults(
        func=_cmd_assemble,
        usage_check=lambda a: _check_assemble(asm, a),
        project_defaults={d: asm.get_default(d) for d in project_options},
    )


def _add_setup_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint setup`` (its options are in :mod:`cutpoint.events.setup`)."""
    su = sub.add_parser(
        "setup",
        help="install the tested ffmpeg build and the models: Whisper (into the Hugging Face "
        "cache) and the events models (PANNs, CLIP, detector, Silero VAD) into CUTPOINT_HOME",
    )
    from cutpoint.events.setup import add_arguments as add_setup_arguments  # noqa: PLC0415
    from cutpoint.events.setup import check_args as check_setup_args  # noqa: PLC0415

    add_setup_arguments(su)
    _add_json_argument(su)
    su.set_defaults(func=_cmd_setup, usage_check=lambda a: check_setup_args(su, a))


def _add_paths_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint paths``."""
    pa = sub.add_parser(
        "paths",
        help="print the resolved data folders (CUTPOINT_HOME, "
        "config, cache, models, tools, stage, styles, presets, profiles, projects)",
    )
    _add_json_argument(pa)
    pa.set_defaults(func=_cmd_paths)


def _add_cache_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint cache``."""
    ca = sub.add_parser(
        "cache",
        help="remove the source cache folders not used for DAYS days, or until the cache is "
        "no larger than SIZE, least recently used first (folders of projects in the projects "
        "folder stay unless --all)",
    )
    what = ca.add_mutually_exclusive_group(required=True)
    what.add_argument(
        "--prune",
        metavar="DAYS",
        type=positive_int,
        help="remove the source cache folders not used for this many days (1 or more)",
    )
    what.add_argument(
        "--max-size",
        metavar="SIZE",
        type=_cache_size,
        help="remove the least recently used source cache folders until the cache folder "
        "holds this much or less: 50GB, 500MB (KB, MB, GB or TB; a bare number is GB)",
    )
    ca.add_argument(
        "--all",
        action="store_true",
        help="also remove the folders of projects in the projects folder (never one in use)",
    )
    ca.add_argument(
        "--dry-run", action="store_true", help="only list what would be removed; remove nothing"
    )
    _add_json_argument(ca)
    ca.set_defaults(func=_cmd_cache)


def _cache_size(text: str) -> int:
    """argparse type of ``cache --max-size``: bytes (:func:`cutpoint.cacheprune.parse_size`)."""
    from cutpoint.cacheprune import parse_size  # noqa: PLC0415

    try:
        return parse_size(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"{text!r}: {err}") from None


def _add_capabilities_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint capabilities``."""
    cp = sub.add_parser(
        "capabilities",
        help="report GPU vendors present, video encoders that really work, what "
        "transcription would use, whether torch reaches CUDA "
        "(with the reinstall fix if it is CPU-only on an NVIDIA machine) and the "
        "Insta360 Media SDK (needs NVIDIA)",
    )
    _add_json_argument(cp)
    cp.set_defaults(func=_cmd_capabilities)


def _add_guide_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint guide``."""
    gd = sub.add_parser("guide", help="print the guide for AI agents driving Cutpoint")
    gd.set_defaults(func=_cmd_guide)


def _add_skill_parsers(sub: argparse._SubParsersAction) -> None:
    """``cutpoint skill install | print``."""
    sk = sub.add_parser(
        "skill", help="install or print the Claude Code skill for AI agents driving Cutpoint"
    )
    sks = sk.add_subparsers(dest="skill_command", required=True)
    si = sks.add_parser(
        "install",
        help="copy the skill to <dir>/cutpoint/SKILL.md (an identical file is left as is)",
    )
    si.add_argument(
        "--dir",
        metavar="DIR",
        help="skills folder, e.g. a project's .claude/skills or another agent's folder "
        "(default: ~/.claude/skills, the Claude Code user skills folder, or "
        "$CLAUDE_CONFIG_DIR/skills when CLAUDE_CONFIG_DIR is set)",
    )
    si.add_argument("--force", action="store_true", help="replace an installed skill that differs")
    si.set_defaults(func=_cmd_skill_install)
    sp = sks.add_parser("print", help="print the skill (SKILL.md) to stdout")
    sp.set_defaults(func=_cmd_skill_print)


def _add_proxy_parsers(sub: argparse._SubParsersAction) -> None:
    """``cutpoint proxy``, ``login`` and ``logout`` (CLIProxyAPI)."""
    pr = sub.add_parser(
        "proxy",
        help="run the authenticated CLIProxyAPI daemon in the foreground for subscription logins",
    )
    pr.add_argument(
        "--port",
        type=_port,
        default=None,
        help="port on 127.0.0.1 (default: 18317 or CUTPOINT_CLIPROXY_PORT)",
    )
    pr.set_defaults(func=_cmd_proxy)

    lg = sub.add_parser(
        "login",
        help="log in to a subscription (Claude Code, Codex, Antigravity) in the browser via "
        "CLIProxyAPI",
    )
    lg.add_argument("provider", choices=PROXY_PROVIDERS)
    lg.add_argument(
        "--no-browser", action="store_true", help="only print the URL; do not open a browser"
    )
    lg.set_defaults(func=_cmd_login)
    lo = sub.add_parser("logout", help="remove a subscription login from CLIProxyAPI")
    lo.add_argument("provider", choices=PROXY_PROVIDERS)
    lo.set_defaults(func=_cmd_logout)


def _add_ui_parser(sub: argparse._SubParsersAction) -> None:
    """``cutpoint ui``."""
    ui = sub.add_parser(
        "ui",
        help="serve the local browser workspace (127.0.0.1 only)",
    )
    ui.add_argument("--port", type=_port, default=8765, help="port on 127.0.0.1 (default 8765)")
    ui.set_defaults(func=_cmd_ui)


def build_parser(profile_verbs: bool = False, *, quiet: bool = False) -> argparse.ArgumentParser:
    """Build the argument parser; ``profile_verbs``: ``profile`` takes the library verbs
    (:func:`_profile_verb`) instead of a project; ``quiet``: errors raise without printing."""
    p = (_QuietParser if quiet else _Parser)(
        prog="cutpoint",
        description="Cutpoint: local AI highlight finding, clipping and assembly",
    )
    p.add_argument(
        "-v",
        "--verbose",
        "--debug",
        action="store_true",
        help="debug logging (also prints tracebacks of errors)",
    )
    p.add_argument("--version", action="version", version=f"cutpoint {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    _add_edit_parser(sub)
    _add_detect_parser(sub)
    _add_analyze_parser(sub)
    _add_clips_parser(sub)
    _add_extend_parser(sub)
    _add_events_parser(sub)
    _add_stage_parser(sub)
    _add_crashes_parser(sub)
    if profile_verbs:
        _add_profile_verb_parsers(sub)
    else:
        _add_profile_project_parser(sub)
    _add_resume_parser(sub)
    _add_rerank_parser(sub)
    _add_sequence_parsers(sub)
    _add_mix_parser(sub)
    _add_assemble_parser(sub)
    from cutpoint.pano.cli import add_parser as add_pano_parser  # noqa: PLC0415

    add_pano_parser(sub)
    _add_setup_parser(sub)
    _add_paths_parser(sub)
    _add_cache_parser(sub)
    _add_capabilities_parser(sub)
    _add_style_parsers(sub)
    _add_guide_parser(sub)
    _add_skill_parsers(sub)
    _add_proxy_parsers(sub)
    _add_ui_parser(sub)
    return p


def _raise_interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


@contextlib.contextmanager
def _stop_signal_as_interrupt() -> Iterator[None]:
    """Treat SIGTERM (POSIX) or SIGBREAK (Windows) like Ctrl+C while a command runs.

    The UI cancels a job by sending SIGTERM to its process group; by default Python then dies
    without unwinding, leaving half-written ``.part.mp4`` files behind. Raising
    KeyboardInterrupt runs the cleanup and the exit-130 path. ffmpeg children get the same
    SIGTERM from the group kill. Windows: Ctrl+Break (or CTRL_BREAK_EVENT sent to the process
    group) would otherwise end the process with 0xC000013A and no cleanup; ``taskkill /F``
    and TerminateProcess cannot be caught. Outside the main thread ``signal.signal`` raises
    ValueError, so nothing is installed there.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    signum = signal.SIGBREAK if os.name == "nt" else signal.SIGTERM
    previous = signal.signal(signum, _raise_interrupt)
    try:
        yield
    finally:
        signal.signal(signum, previous)


def _json_requested(tokens: list[str]) -> bool:
    """``--json`` or an abbreviation argparse accepts for it (``--j``, ``--js``, ``--jso``)."""
    for token in tokens:
        if token == "--":
            return False
        option = token.partition("=")[0]
        if len(option) > 2 and "--json".startswith(option):
            return True
    return False


def _usage_error(err: UsageError, command: str | None) -> NoReturn:
    """Re-raise the usage error ``err``; for ``command`` (a ``--json`` run, else None) first
    write its ``ok: false`` envelope (code ``bad_args``)."""
    if command:
        jsonout.emit_error(command, jsonout.BAD_ARGS, err.message)
    raise err


def _parse(parser: argparse.ArgumentParser, argv: Sequence[str] | None) -> argparse.Namespace:
    """``parser.parse_args(argv)``; with ``--json`` on a command that takes it, a usage error
    also writes an ``ok: false`` envelope (code ``bad_args``) before exiting 2."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    try:
        args, extra = parser.parse_known_args(tokens)
    except UsageError as err:  # from the subcommand's parser, which knows its json_command
        _usage_error(
            err, err.parser.get_default("json_command") if _json_requested(tokens) else None
        )
    command = args.json_command if getattr(args, "json_result", False) else None
    if extra:
        try:
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
        except UsageError as err:
            _usage_error(err, command)
    # A command's check of option combinations argparse cannot express (exit 2, as argparse)
    if (check := getattr(args, "usage_check", None)) is not None:
        try:
            check(args)
        except UsageError as err:
            _usage_error(err, command)
    return args


def _escape_unencodable_output() -> None:
    """Print a character the stdout code page lacks as an escape (``\\u6771``), not an error:
    labels keep every script (#1745), and a redirected stdout on Windows is cp1252."""
    out = sys.stdout
    if not isinstance(out, io.TextIOWrapper):
        return
    if out.errors == "surrogateescape" and codecs.lookup(out.encoding).name == "utf-8":
        return  # the C.UTF-8 locale: writes every label, and a non-UTF-8 path as its own bytes
    with contextlib.suppress(ValueError):  # a closed stream
        out.reconfigure(errors="backslashreplace")


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    _escape_unencodable_output()
    tokens = list(sys.argv[1:] if argv is None else argv)
    args = _parse(build_parser(profile_verbs=_profile_verb(tokens)), argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in (
        "faster_whisper",
        "pyscenedetect",
        "urllib3",
        "httpx",
        "httpx2",
        "httpcore2",
        "huggingface_hub",
        "matplotlib",
        "numba",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if not getattr(args, "json_result", False):
        return _run(args, tokens)
    with jsonout.run(_resume_command(args)):
        code = _run(args, tokens)
        if code:
            jsonout.fail(jsonout.ERROR, f"exit code {code}")
    return code


def _recorded(args: argparse.Namespace, argv: Sequence[str]) -> contextlib.AbstractContextManager:
    """:func:`cutpoint.runstate.record` of a command that keeps ``progress.json`` and the
    project run lock (``analyze``, ``edit``, ``events``, ``crashes``, ``profile``,
    ``360 analyze``, ``clips``), else a no-op."""
    project = _run_project(args)
    if project is None:
        return contextlib.nullcontext()
    return runstate.record(args.json_command, argv, project, vars(args))


def _run_project(args: argparse.Namespace) -> Path | None:
    """The project folder of a command that keeps ``progress.json``, else None."""
    command = getattr(args, "json_command", None)
    if command not in runstate.COMMANDS:
        return None
    if command == "analyze":
        return _analyze_project(args)
    if command == "edit":
        return _edit_project(args)
    return resolve_project_path(args.project)


# Commands after which cache_max_size's automatic pass runs (#1058)
CACHE_CAP_COMMANDS = frozenset({"analyze", "edit", "events", "360 analyze"})


def _run(args: argparse.Namespace, argv: Sequence[str] = ()) -> int:
    """Run the command; errors are logged (and recorded for --json) as an exit code.
    ``argv``: the command line, for ``progress.json``."""
    from cutpoint.events import eventtypes  # noqa: PLC0415

    eventtypes.new_run()  # a preset warning is once per run, not per process (#1226)
    ffmpeg_build.arm()  # so is the note about an ffmpeg that is not the tested build
    try:
        with _stop_signal_as_interrupt():
            with _recorded(args, argv):
                try:
                    code = args.func(args)
                except Exception as err:
                    _raise_if_out_of_memory(err, args)
                    raise
            if not code and getattr(args, "json_command", None) in CACHE_CAP_COMMANDS:
                from cutpoint import cacheprune  # noqa: PLC0415

                cacheprune.run_configured()  # cache_max_size; never fails the run
    except ModuleNotFoundError as err:
        from cutpoint.extras import missing_module_message  # noqa: PLC0415

        message = missing_module_message(err.name or "") if err.name else None
        if message is None:
            return _report_bug(err)
        logger.debug("missing module", exc_info=True)
        logger.error("%s", message)
        jsonout.fail(jsonout.MISSING_EXTRA, message)
        return 1
    except _user_errors() as err:
        logger.debug("command failed", exc_info=True)
        message = str(err)
        logger.error("%s", message)
        jsonout.fail(jsonout.error_code(err), message)
        return 1
    except KeyboardInterrupt:
        logger.error("interrupted")
        jsonout.fail(jsonout.INTERRUPTED, "interrupted")
        return 130
    except Exception as err:  # noqa: BLE001
        return _report_bug(err)
    return code if isinstance(code, int) else 0


def _raise_if_out_of_memory(err: Exception, args: argparse.Namespace) -> None:
    """Make a failed allocation no per-source guard caught (a model loaded for the whole run,
    a :class:`MemoryError`) a :class:`LowMemoryError`, inside :func:`_recorded` so
    ``progress.json`` says ``low_memory`` and the ERROR line names the resume command.

    Raises:
        LowMemoryError: If ``err`` is an out-of-memory error (and not one already; an ffmpeg failure keeps its own text).
    """
    if isinstance(err, (LowMemoryError, FFmpegError)):
        return
    from cutpoint import memguard  # noqa: PLC0415

    command = getattr(args, "json_command", None) or getattr(args, "command", None)
    what = f"cutpoint {command}" if command else "cutpoint"
    memguard.raise_if_out_of_memory(err, what, "this run")


# The errors _run logs as one ERROR line (#1498): Cutpoint's own and the OS, value, subprocess
# and download errors. FileNotFoundError / FileExistsError are OSErrors; URLError too. A wrongly
# typed or shaped setting or file is a ValueError, raised where it is read. Any other error is
# a bug, logged with its traceback.
_USER_ERRORS: tuple[type[BaseException], ...] = (
    FFmpegError,
    FolderBusyError,
    LowMemoryError,
    NeedsAnalyzeError,
    StaleRankingError,
    StaleSequenceError,
    UserError,
    OSError,
    ValueError,
    subprocess.CalledProcessError,
    shutil.Error,
    urllib.error.URLError,
)
# Cutpoint's own errors of modules only some commands import, as (module, class): one of a
# module not imported cannot have been raised, so they are looked up, never imported.
_LAZY_USER_ERRORS = (
    ("cutpoint.assistant.providers", "ProviderError"),
    ("cutpoint.assistant.keys", "KeyringError"),
    ("cutpoint.assistant.store", "StoreError"),
    ("cutpoint.assistant.cliproxy", "ProxyError"),
    ("cutpoint.events.vlm_windows", "VlmRequestError"),
)


def _user_errors() -> tuple[type[BaseException], ...]:
    """:data:`_USER_ERRORS` and those of :data:`_LAZY_USER_ERRORS` already imported."""
    lazy = (getattr(sys.modules[m], n) for m, n in _LAZY_USER_ERRORS if m in sys.modules)
    return (*_USER_ERRORS, *lazy)


def _report_bug(err: Exception) -> int:
    """Log ``err`` with its traceback as a bug in Cutpoint and record it for ``--json``."""
    logger.error(
        "Unexpected error, this is a bug in Cutpoint; please report it with this output",
        exc_info=True,
    )
    jsonout.fail(
        jsonout.ERROR,
        f"{type(err).__name__}: {err}; this is a bug in Cutpoint, please report it",
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
