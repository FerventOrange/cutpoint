"""``cutpoint events`` options and runner (``add_arguments`` / ``run_args``).

Examples::

    cutpoint events stream-01
    cutpoint events stream-01 --layers audio ocr
    cutpoint events stream-01 --max-windows 30 --window 15
    cutpoint events stream-01 --audio-floor Laughter=0.03
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
from collections.abc import Sequence
from pathlib import Path

from cutpoint import cache, jsonout, projectfiles
from cutpoint.config import get_config
from cutpoint.events.layers import ACTION_CAM_LAYERS, DEFAULT_LAYERS, LAYERS
from cutpoint.styles import ACTION_CAM, project_kind
from cutpoint.utils import non_negative_float, positive_float, positive_int, unit_float


def _group_value(text: str) -> tuple[str, float]:
    """argparse type of ``--audio-thr`` and ``--audio-floor``: ``GROUP=P``, a sound group of
    :data:`~cutpoint.events.audio_events.DEFAULT_GROUPS` (any case) and a probability 0-1."""
    from cutpoint.events.audio_events import DEFAULT_GROUPS  # noqa: PLC0415 - only when given

    name, _, val = text.partition("=")
    group = next((g.name for g in DEFAULT_GROUPS if g.name.lower() == name.strip().lower()), None)
    if group is None:
        names = ", ".join(g.name for g in DEFAULT_GROUPS)
        raise argparse.ArgumentTypeError(f"{text!r}: expected GROUP=P, GROUP one of {names}")
    return group, unit_float(val.strip())


def _group_overrides(thr: list[tuple[str, float]], floor: list[tuple[str, float]]) -> tuple:
    from cutpoint.events.audio_events import DEFAULT_GROUPS  # noqa: PLC0415 - torch, requests

    groups = {g.name: g for g in DEFAULT_GROUPS}
    for (name, val), field in [(s, "abs_thr") for s in thr] + [(s, "rel_floor") for s in floor]:
        groups[name] = dataclasses.replace(groups[name], **{field: val})
    return tuple(groups.values())


def _forced(spec: str) -> tuple[str, float, float]:
    """argparse type of ``--window-at`` and ``--avoid``: ``GLOB@START-END`` in seconds, the
    end after the start (no glob: every source)."""
    glob, _, rng = spec.rpartition("@")
    try:
        a, b = (float(x) for x in rng.split("-"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{spec!r}: expected GLOB@START-END (seconds)") from None
    if not (math.isfinite(a) and math.isfinite(b)) or b <= a:
        raise argparse.ArgumentTypeError(f"{spec!r}: the end must come after the start")
    return glob or "*", a, b


def _frames(text: str) -> int:
    """argparse type of ``--frames``: a whole number from 12 to 16."""
    try:
        n = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r}: expected a whole number") from exc
    if not 12 <= n <= 16:
        raise argparse.ArgumentTypeError(f"{text!r}: must be from 12 to 16")
    return n


def add_player_argument(parser: argparse._ActionsContainer) -> None:
    """``--player TAG`` of ``events``, ``analyze`` and ``edit``: one definition for all three."""
    parser.add_argument(
        "--player",
        action="append",
        default=[],
        metavar="TAG",
        help="your in-game name(s), repeatable; credits the HUD kill feed's kills to you "
        "(optional; default: player_tags in config.json, else those of the last run with "
        "--player; footage without a game HUD ignores it); --player= (empty) forgets the "
        "name the project kept",
    )


def player_names(given: Sequence[str]) -> tuple[tuple[str, ...], bool]:
    """``--player`` values as ``(names, cleared)``: the non-blank names in order, and whether an
    explicit empty value was given without any name (it forgets the recorded names)."""
    names = tuple(dict.fromkeys(g.strip() for g in given if g.strip()))
    return names, bool(given) and not names


def recorded_tags(project: Path) -> tuple[str, ...]:
    """The player tags of the project's last events run (``settings.ocr.tags`` in events.json:
    its ``--player`` or ``player_tags`` of config.json), () without a usable record."""
    doc = cache.load_json(project / projectfiles.EVENTS_JSON)
    settings = doc.get("settings") if isinstance(doc, dict) else None
    prev = settings.get("ocr") if isinstance(settings, dict) else None
    old = prev.get("tags") if isinstance(prev, dict) else None
    if isinstance(old, list) and old and all(isinstance(t, str) for t in old):
        return tuple(old)
    return ()


def add_arguments(ap: argparse.ArgumentParser) -> None:
    """Add the ``cutpoint events`` options to ``ap`` (shared with cutpoint.cli)."""
    ap.add_argument("project", type=Path, help="project folder with highlights.json")
    ap.add_argument(
        "--layers",
        nargs="+",
        choices=LAYERS,
        default=None,
        help="layers to run (others still use cached results). Default: audio "
        "ocr vlm; action-cam projects: audio voice visual crash vlm (no HUD; "
        "crash = cutpoint crashes, writes crashes.json). overlay = on-screen overlays of "
        "non-gameplay footage, read when a vision model answers; off unless listed here, "
        "overlay events found earlier are kept",
    )
    ap.add_argument("--no-vlm", action="store_true", help="run the default layers without vlm")
    ap.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="GLOB",
        help="only sources whose file name matches (repeatable)",
    )
    ap.add_argument(
        "--force",
        nargs="+",
        choices=LAYERS,
        default=[],
        help="ignore cached results of these layers (only of layers the run runs: add the "
        "others with --layers)",
    )
    ap.add_argument(
        "--no-rescore",
        action="store_true",
        help="do not feed the events back into highlights.json scores",
    )
    ap.add_argument(
        "--sheets",
        action="store_true",
        help="debugging aid: write visual-layer contact sheets (top beauty shots, friends, "
        "people on lifts) to <project>/visual_check, to check the visual layer by eye",
    )
    ap.add_argument(
        "--avoid",
        action="append",
        type=_forced,
        default=[],
        metavar="GLOB@START-END",
        help='Never decode this range (bad sectors), e.g. "Round4*@340-350"; '
        "read errors recorded in highlights.json are always avoided",
    )
    g = ap.add_argument_group("audio (PANNs)")
    g.add_argument(
        "--audio-thr",
        action="append",
        type=_group_value,
        default=[],
        metavar="GROUP=P",
        help=argparse.SUPPRESS,  # developer tuning: absolute threshold per group, Laughter=0.1
    )
    g.add_argument(
        "--audio-floor",
        action="append",
        type=_group_value,
        default=[],
        metavar="GROUP=P",
        help="floor of the relative (local baseline) rule, e.g. Laughter=0.03",
    )
    g = ap.add_argument_group("OCR")
    g.add_argument(
        "--game",
        default="auto",
        help="HUD preset key: auto (from the path) or any preset key; "
        "lookup: project (<project>/hud_presets), user "
        "(<CUTPOINT_HOME>/presets)",
    )
    add_player_argument(g)
    g.add_argument(
        "--ocr-fps",
        type=positive_float,
        default=3.0,
        help="frames per second read by the OCR (above 0, default 3)",
    )
    g.add_argument("--no-hwaccel", action="store_true", help="decode on the CPU")
    g.add_argument(
        "--ocr-det-skip",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="skip the text detection of a HUD region that has not changed since it last "
        "ran, which makes the read faster; cached apart from a read without it "
        "(default: as the analysis read it; without an analysis ocr_det_skip in config.json, "
        "else off)",
    )
    g.add_argument(
        "--hud-map",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="ask the vision model to point at the HUD regions in a discovery, and top up a "
        "discovered preset that has none; regions a map found earlier are kept either way "
        "(default: off when the analysis ran with --no-hud-map, else hud_map in config.json, "
        "else on)",
    )
    # developer tuning: save region crops of OCR events here
    g.add_argument("--ocr-debug", type=Path, help=argparse.SUPPRESS)
    d = g.add_mutually_exclusive_group()
    d.add_argument(
        "--discover-regions",
        dest="discover",
        action="store_const",
        const=True,
        default=None,
        help="run HUD region discovery even if the game has a "
        "preset (writes <project>/discovery/<game>/proposal.json + overlay.jpg; "
        "an existing preset keeps its regions and only gets the HUD fit check, "
        "discovery.fit_ref). Default: only for gameplay without one",
    )
    d.add_argument(
        "--no-discover",
        dest="discover",
        action="store_const",
        const=False,
        help="never run region discovery (games without a preset get no OCR)",
    )
    g.add_argument(
        "--discover-bursts",
        type=positive_int,
        default=40,
        help="frame bursts sampled by discovery (4 frames each; 1 or more, default 40)",
    )
    g.add_argument(
        "--preset-scope",
        choices=["user", "project"],
        default="user",
        help="Where a newly discovered preset is saved: user = "
        "<CUTPOINT_HOME>/presets (default) or "
        "project = <project>/hud_presets",
    )
    g = ap.add_argument_group("VLM (vision model)")
    g.add_argument(
        "--max-windows",
        type=positive_int,
        default=None,
        help="windows to describe, 1 or more (default 60; action-cam: one per seed + riding "
        "coverage, 60-150)",
    )
    g.add_argument(
        "--window", type=positive_float, default=15.0, help="window length (s, default 15)"
    )
    g.add_argument(
        "--pre", type=non_negative_float, default=3.0, help="seconds before an event (default 3)"
    )
    g.add_argument(
        "--post",
        type=non_negative_float,
        default=12.0,
        help="seconds after an event (default 12)",
    )
    g.add_argument(
        "--window-at",
        action="append",
        type=_forced,
        default=[],
        metavar="GLOB@START-END",
        help='Always describe this window, e.g. "*22.13.09*@364-400"',
    )
    g.add_argument(
        "--frames", type=_frames, default=14, help="frames per window (12-16, default 14)"
    )
    g.add_argument(
        "--no-transcript", action="store_true", help="do not send the transcript excerpt"
    )


def _player_tags(given: Sequence[str], project: Path) -> tuple[str, ...]:
    """The tags of a run: ``--player``, else ``player_tags`` in config.json, else those of the
    project's last events run; an explicit empty ``--player`` skips the last run's (and the run
    writes none into events.json), config.json's still apply."""
    from cutpoint.config import player_tags  # noqa: PLC0415

    names, cleared = player_names(given)
    if names or (tags := player_tags()) or cleared:
        return names or tags
    if tags := recorded_tags(project):
        plural = "s" if len(tags) != 1 else ""
        logging.getLogger(__name__).info(
            "Reusing %d player tag%s from the last run", len(tags), plural
        )
    return tags


def _ocr_det_skip(args: argparse.Namespace) -> bool:
    """``--ocr-det-skip`` / ``--no-ocr-det-skip`` as given, else the analysis's
    (``settings.ocr_det_skip`` in highlights.json, so its OCR read is reused; no key: it read
    without), else, with no recorded analysis, ``ocr_det_skip`` in config.json."""
    from cutpoint.config import ocr_det_skip_default  # noqa: PLC0415

    if args.ocr_det_skip is not None:
        return args.ocr_det_skip
    hl = cache.load_json(args.project / projectfiles.HIGHLIGHTS)
    settings = hl.get("settings") if isinstance(hl, dict) else None
    if isinstance(settings, dict):
        return settings.get("ocr_det_skip") is True
    return ocr_det_skip_default()


def _hud_map(args: argparse.Namespace) -> bool:
    """``--hud-map`` / ``--no-hud-map`` as given, else off when the analysis ran without it
    (``settings.hud_map_off`` in highlights.json), else ``hud_map`` in config.json (default
    on; an analysis without the key, older ones too, ran with the map, #1485)."""
    from cutpoint.config import hud_map_default  # noqa: PLC0415

    if args.hud_map is not None:
        return args.hud_map
    hl = cache.load_json(args.project / projectfiles.HIGHLIGHTS)
    settings = hl.get("settings") if isinstance(hl, dict) else None
    if isinstance(settings, dict) and settings.get("hud_map_off") is True:
        return False
    return hud_map_default()


def run_args(
    args: argparse.Namespace, *, ollama_url: str | None = None, ollama_model: str | None = None
) -> tuple[Path, Path]:
    """Run ``cutpoint events`` from parsed arguments; returns events.json / events.txt.
    ``ollama_url``, ``ollama_model``: the VLM layer's Ollama (``edit --events``; None: from
    config.json and the environment)."""
    from cutpoint.config import resolve_project_path  # noqa: PLC0415
    from cutpoint.events import pipeline  # noqa: PLC0415 - the heavy part, only when it runs
    from cutpoint.events.audio_events import AudioParams  # noqa: PLC0415
    from cutpoint.events.killfeed import OcrParams  # noqa: PLC0415
    from cutpoint.events.vlm_windows import VlmParams  # noqa: PLC0415

    args.project = resolve_project_path(args.project)
    jsonout.set_project(args.project)
    audio = AudioParams(groups=_group_overrides(args.audio_thr, args.audio_floor))
    ocr = OcrParams(
        fps=args.ocr_fps,
        game=args.game,
        hwaccel=not args.no_hwaccel,
        player_tags=_player_tags(args.player, args.project),
        det_skip=_ocr_det_skip(args),
        hud_map=_hud_map(args),
    )
    vlm = VlmParams(
        window_s=args.window,
        pre_s=args.pre,
        post_s=args.post,
        max_windows=args.max_windows,
        frames=args.frames,
        transcript=not args.no_transcript,
        forced=tuple(args.window_at),
    )
    layers = None
    if args.layers is not None or args.no_vlm:
        from cutpoint.events.common import load_highlights  # noqa: PLC0415

        is_cam = project_kind(load_highlights(args.project)) == ACTION_CAM
        chosen = args.layers or list(ACTION_CAM_LAYERS if is_cam else DEFAULT_LAYERS)
        layers = tuple(x for x in chosen if not (args.no_vlm and x == "vlm"))
    # looked up at call time (#727): a name bound at import would keep a test's patch
    jpath, tpath = pipeline.run_events(
        args.project,
        layers=layers,
        only=tuple(args.only),
        audio=audio,
        ocr=ocr,
        vlm=vlm,
        force=tuple(args.force),
        # "vision_detect": false in config.json only takes frames away: it wins over the record
        vision_detect=False if get_config().vision_detect is False else None,
        ocr_debug=args.ocr_debug,
        avoid=tuple(args.avoid),
        discover=args.discover,
        discover_bursts=args.discover_bursts,
        preset_scope=args.preset_scope,
        sheets=args.sheets,
        ollama_url=ollama_url,
        ollama_model=ollama_model,
        batch_size=getattr(args, "batch_size", 0),  # edit --events: none
    )
    log = logging.getLogger(__name__)
    log.info("Wrote %s and %s", jpath, tpath)
    if jsonout.active():  # recorded before the rescore, so a failure there still reports them
        _report_events(args, jpath, tpath)
    if not args.no_rescore:
        from cutpoint.events.common import load_highlights  # noqa: PLC0415

        highlights = args.project / projectfiles.HIGHLIGHTS
        backup = args.project / projectfiles.PRE_EVENTS
        had_backup = backup.exists()
        if project_kind(load_highlights(args.project)) == ACTION_CAM:
            # Action-cam: events are features of the scorer, so re-run the (cached) analysis.
            from cutpoint.reanalyze import reanalyze_if_reachable  # noqa: PLC0415

            if reanalyze_if_reachable(args.project) is None:
                jsonout.warn(
                    "highlights_not_updated",
                    "a source could not be found or reached; highlights.json left unchanged, "
                    "rerun once it is back",
                    [highlights],
                )
            else:
                jsonout.output("highlights", highlights)
        else:
            from cutpoint.crash_moments import rebuild_crash_moments  # noqa: PLC0415
            from cutpoint.events.scoring import rescore_highlights  # noqa: PLC0415

            rebuild_crash_moments(args.project)  # crashes.json may have changed since analyze
            rescore_highlights(args.project)
            jsonout.output("highlights", highlights)
        if not had_backup and backup.exists():
            jsonout.output("highlights_backup", backup)
    return jpath, tpath


def _report_events(args: argparse.Namespace, jpath: Path, tpath: Path) -> None:
    """``--json`` outputs of ``events``: the files written and what events.json holds."""
    data = cache.load_json(jpath) or {}
    stats = data.get("stats") or {}
    layers = (data.get("settings") or {}).get("layers") or []
    jsonout.output("events", jpath)
    jsonout.output("events_txt", tpath)
    jsonout.output("layers", layers)
    jsonout.output("count", len(data.get("events") or []))
    jsonout.output("windows", len(data.get("windows") or []))
    jsonout.output("highlights", None)  # set below once the rescore wrote it
    if "crash" in layers and not args.only:  # the crash layer ranks all sources
        jsonout.output("crashes", args.project / projectfiles.CRASHES)
    if stats.get("sheets"):
        jsonout.output("sheets", [Path(p) for p in stats["sheets"]])
    if stats.get("discovery"):
        jsonout.output(
            "discovery",
            {
                game: {
                    "proposal": Path(rec["proposal"]),
                    "overlay": Path(rec["overlay"]),
                    "preset": None if rec.get("preset") is None else Path(rec["preset"]),
                    "installed": rec.get("installed"),
                    "suggested": len(rec.get("suggested_regions") or []),
                }
                for game, rec in stats["discovery"].items()
            },
        )
