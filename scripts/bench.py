"""Development benchmark across footage categories (#900): runs ``cutpoint analyze --style auto``
on labelled footage, scores the detection against the labelled category and the ranking against
the owner's moment labels (with :mod:`moment_eval`), compares variants (A vs B) and gives an
advisory gate verdict. Not part of the package. See ``docs/workflows/benchmark.md``.

Usage::

    uv run --offline python scripts/bench.py H:/bench/manifest.json
    uv run --offline python scripts/bench.py manifest.json --variant base: --variant "novis:--no-vision-detect --no-vision"
    uv run --offline python scripts/bench.py manifest.json --holdout
    uv run --offline python scripts/bench.py manifest.json --rehash
    uv run --offline python scripts/bench.py --compare results/A.json results/B.json

The manifest (keep it and the label files out of the repository; paths are relative to it)::

    {"schema": 1, "holdout_sha256": "<hex>",
     "variants": [{"name": "base", "args": []},
                  {"name": "old", "args": [], "cutpoint": ["uv", "run", "--project", "../old",
                                                           "cutpoint"]}],
     "sources": [{"id": "race-1", "input": "footage/race-1.mp4", "category": "gameplay",
                  "bucket": "gameplay-nokills", "labels": "labels/race-1.json",
                  "holdout": false, "note": "free text"}]}

- ``variants[].reuse`` (optional, not for the first variant, which is the baseline): a list of
  ``transcript`` and ``dialogue``. Before a variant runs a source, the baseline's cached
  ``transcript-*.json``, ``fallback-transcript-*.json`` (``transcript``) and ``dialogue-*.json``
  (``dialogue``) of that source are copied into the variant's own ``cache``, so Whisper and the
  dialogue reader do not run again with another result (#1084). The hashes of the copied files
  are part of the variant's reuse stamp. Needs a ``cache`` of its own for the variant. Each
  results file records per source the hashes of the transcript and dialogue the run used
  (:func:`transcript_record`); a comparison says where they differ and warns when a labelled
  source's transcript does (never a gate failure).
- ``category``: the true footage category (``cutpoint.category.CATEGORIES``); for ``mixed`` the
  category of most of the footage by duration, set by the labeller.
- ``also`` (optional): further categories a detection may give and still count right, for
  footage that honestly fits more than one (a list of ``CATEGORIES``).
- ``bucket``: one of :data:`BUCKETS`; the labeller sets it (kills or no kills, telemetry or not).
- ``labels`` (optional): a :mod:`moment_eval` label file. Times may also be ``"mm:ss"`` or
  ``"h:mm:ss"`` strings. Without labels the source is scored for detection only. A label file's
  own ``holdout``, when present, must agree with the manifest.
- ``menus`` (optional, with ``menus_sha256``, the file's sha256): a menu-time label file
  (:func:`load_menu_file`); the source is then also scored on the menu time the OCR layer found
  (:func:`score_menus`, from the project's ``events.json``).
- ``kills`` (optional, with ``kills_sha256``): a kill label file (:func:`load_kill_file`). Every
  source in a ``gameplay-*`` bucket or with one is reported on the kills of its ``events.json``
  (:func:`score_kills`); with one also on kill credit recall and precision. Reported only,
  never gated; no player name enters the results or the report.
- ``ui_labels`` (optional): the ``ui/labels.json`` of ``cutpoint ui`` (:func:`load_ui_labels`),
  labels from the user's own edits: the rows of the video named like the input (one file). The
  source is then also ranked on them (``ranking_ui``), reported apart, never gated (#1077).
- ``holdout``: never analyzed or reported unless ``--holdout``. ``holdout_sha256`` is the sha256
  of the sorted holdout ids joined by newlines; a manifest whose holdout ids do not give it is
  refused (``--rehash`` prints the hash to store; the script never rewrites the manifest).

Per source and variant, one at a time: ``<cutpoint> analyze <input> --style auto --out
<bench>/runs/<variant>/<id> --json <variant args>``, with ``CUTPOINT_HOME=<bench>/home``,
``CUTPOINT_CACHE_DIR=<bench>/cache`` (``--cache``, or the variant's own ``cache``) and the user's
models folder, without ``CUTPOINT_CONFIG``. ``<cutpoint>`` is the
variant's ``cutpoint`` (a list, or a string split like a shell command line), else
``python -m cutpoint`` of the interpreter running this script. A run whose stamp (cutpoint,
version, git state, edition, variant args, input sizes and times) matches is reused
(``--rerun`` forces it). A background thread samples Ollama's ``/api/ps`` and ``nvidia-smi``
while each run goes. Results go to ``<bench>/results/<timestamp>-<variant>.json`` and
``<timestamp>-report.md`` (also printed). One bench runs at a time on the machine (a lock in the
temporary folder). Exit codes: 0 done (or any gate with ``--advice``), 1 error, 2 bad arguments, a refused
manifest or a file ``--compare`` cannot read, 3 a failed gate (or no source scored in both
runs), 4 a refused comparison (runs not comparable, or the analysis audio changed with a shared
transcript; no gate given; a failed gate beside it
exits 3), 130
interrupted (Ctrl+C, Ctrl+Break or SIGTERM).
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import hashlib
import importlib.util
import json
import logging
import os
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from cutpoint import __version__, extras, folders, paths, reset_state
from cutpoint import cache as source_cache
from cutpoint.category import CATEGORIES
from cutpoint.events.menu_spans import source_menu_spans
from cutpoint.events.tracker import replay_spans
from cutpoint.ffmpeg_utils import FFmpegError, probe
from cutpoint.intervals import merge
from cutpoint.sources import MAX_PARTS, READ_ERRORS_FILE
from cutpoint.sources import _transcript_file as transcript_file
from cutpoint.utils import find_videos

logger = logging.getLogger(__name__)


def _load_moment_eval() -> Any:
    """``scripts/moment_eval.py`` (a sibling script, not a package module)."""
    name = "moment_eval"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).resolve().with_name("moment_eval.py")
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


me = _load_moment_eval()

# 2: menu_recall divides by the narrowed menu time, and the moment-eval control draws random
# spans; results of schema 1 are not comparable with them (compare_issues refuses the gate)
SCHEMA = 2
KIND = "cutpoint-bench"
REPO = Path(__file__).resolve().parents[1]
BUCKETS = (
    "gameplay-kills",
    "gameplay-nokills",
    "actioncam-telemetry",
    "actioncam-notelemetry",
    "talk",
    "vlog",
    "mixed",
)
ALL = "all"
DEFAULT_SAMPLE_S = 5.0
LOCK_NAME = "cutpoint-bench.lock"
STAMP_SUFFIX = ".stamp.json"
LOCK_FRESH_S = 5.0
STOP_S = 30.0  # a stopped analyze gets this long to clean up before it is killed
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
#: Summed per bucket (``refsec_*`` are shares and are not summed).
RANK_METRICS = (
    "keep_top10",
    "keep_top20",
    "skip_top10",
    "skip_top20",
    "keep_15",
    "keep_30",
    "ref_15",
    "ref_30",
)
REPORT_METRICS = (
    "keep_top10",
    "keep_top20",
    "skip_top10",
    "skip_top20",
    "keep_15",
    "keep_30",
    "ref_30",
)
#: Gated per bucket (and ``all``) on a drop (:func:`gate`), and per source (:func:`_source_floor`).
GATE_KEEPS = ("keep_top20", "keep_30", "ref_30")
SOURCE_KEEPS = ("keep_30", "ref_30")
#: Compared with the gate's limits, but only warned about (:func:`ranking_warnings`).
WARN_KEEPS = ("keep_top10", "keep_15", "ref_15")
WARN_SKIPS = ("skip_top10",)
#: The edits moment_eval stores per labelled video, with their report names: ``edit`` is what
#: plain ``clips`` exports (gated, :func:`_edit_gate`), ``edit_highlights`` the 180 s highlights
#: edit (only warned about).
EDITS = {"edit": "default", "edit_highlights": "highlights"}
EDIT_KINDS = ("keep", "skip", "reference")
#: Menu-time label categories (``menus`` files): menu time the menu test should find, and
#: neutral time it is neither expected to flag nor punished for flagging. Unlabelled time is
#: gameplay.
MENU_CATEGORIES = ("lobby", "select", "settings", "map", "scoreboard", "results", "loading")
NEUTRAL_CATEGORIES = ("cutscene", "replay", "banner", "offgame", "overlay")
MENU_TOLERANCE_S = 1.0  # label edges are about this accurate (see score_menus)
MENU_SPAN_MIN_S = 1.0  # missed and false menu spans this long are listed per source
MENU_METRICS = ("menu_tp_s", "menu_fp_s", "menu_fn_s")
#: Kill labels (``kills`` files): a label matches a kill of events.json this close in time, one to
#: one (:func:`match_times`); a label's time is when its row first shows in the kill feed.
KILL_TOLERANCE_S = 1.5
#: The kill counts of a source's events.json, summed per bucket (:func:`kill_summary`); reported
#: only, never gated.
KILL_METRICS = (
    "kills_read",
    "credited",
    "credited_tags",
    "credited_popup",
    "replay_kills",
    "replay_spans",
)
#: The counts of a source with kill labels (:func:`score_kills`), summed per bucket.
KILL_LABEL_COUNTS = (
    "live_labels",
    "credit_hits",
    "credited_covered",
    "credited_covered_hits",
    "replay_labels",
    "replay_hits",
    "replay_credited",
)
SMI_QUERY = [
    "nvidia-smi",
    "--query-gpu=index,memory.used,memory.total,utilization.gpu",
    "--format=csv,noheader,nounits",
]


class ManifestError(ValueError):
    """A manifest or holdout problem: exit 2."""


# -- manifest and labels -----------------------------------------------------------------------


def to_seconds(value: Any, where: str) -> Any:
    """``value`` in seconds when it is a time string (``"75.5"``, ``"1:15.5"``, ``"0:01:15"``);
    anything else is returned as is for :func:`moment_eval.parse_labels` to check."""
    if not isinstance(value, str):
        return value
    parts = value.strip().split(":")
    try:
        if len(parts) > 3 or not all(parts):
            raise ValueError
        nums = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"{where}: {value!r} is not seconds, mm:ss or h:mm:ss") from None
    if any(n < 0 for n in nums) or any(n >= 60 for n in nums[1:]):
        raise ValueError(f"{where}: {value!r} is not seconds, mm:ss or h:mm:ss")
    total = 0.0
    for n in nums:
        total = total * 60 + n
    return total


def convert_times(data: dict[str, Any], where: str) -> dict[str, Any]:
    """A copy of label ``data`` with time strings in ``duration`` and the ranges as seconds."""
    out = dict(data)
    if "duration" in out:
        out["duration"] = to_seconds(out["duration"], where)
    for key in ("keep", "skip", "reference"):
        items = out.get(key)
        if isinstance(items, list):
            out[key] = [
                [to_seconds(x, f"{where}: {key}") for x in item] if isinstance(item, list) else item
                for item in items
            ]
    return out


def load_label_file(path: Path) -> tuple[dict[str, Any], bool | None]:
    """A label file as :func:`moment_eval.parse_labels` checks it, and its own ``holdout``
    (None when it has none)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    own = data.get("holdout") if "holdout" in data else None
    return me.parse_labels(convert_times(data, str(path)), str(path)), own


def _time(value: Any, where: str) -> float:
    """``value`` (seconds or a time string) as seconds; a ValueError when it is neither."""
    t = to_seconds(value, where)
    if isinstance(t, bool) or not isinstance(t, int | float) or t < 0:
        raise ValueError(f"{where}: {value!r} is not seconds, mm:ss or h:mm:ss")
    return float(t)


def load_menu_file(path: Path, video: str) -> list[dict[str, Any]]:
    """The spans of a menu-time label file (``"schema": 1``, ``video`` the source's file name
    ``video``, ``menus`` sorted and not overlapping, each with a category of
    :data:`MENU_CATEGORIES` or :data:`NEUTRAL_CATEGORIES`) as ``{"start", "end", "category",
    "menu"}`` in seconds; ``menu`` is whether the category is menu time.

    Raises:
        ValueError: The file is not one (the first problem).
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise ValueError(f'{path}: expected a JSON object with "schema": 1')
    if data.get("video") != video:
        raise ValueError(f"{path}: video {data.get('video')!r} is not the source's file {video!r}")
    if not isinstance(data.get("reviewed", False), bool):
        raise ValueError(f"{path}: 'reviewed' must be true or false")
    duration = _time(data["duration"], f"{path}: duration") if "duration" in data else None
    raw = data.get("menus")
    if not isinstance(raw, list):
        raise ValueError(f"{path}: 'menus' must be a list of spans")
    out: list[dict[str, Any]] = []
    for i, s in enumerate(raw, 1):
        where = f"{path}: menus {i}"
        if not isinstance(s, dict):
            raise ValueError(f"{where}: not an object")
        start, end = _time(s.get("start"), f"{where}: start"), _time(s.get("end"), f"{where}: end")
        if start >= end:
            raise ValueError(f"{where}: start {start:g} is not before end {end:g}")
        if duration is not None and end > duration:
            raise ValueError(f"{where}: end {end:g} is after the duration {duration:g}")
        if out and start < out[-1]["end"]:
            raise ValueError(
                f"{where}: starts before the span before it ends (sort them, no overlaps)"
            )
        cat = s.get("category")
        if cat not in MENU_CATEGORIES + NEUTRAL_CATEGORIES:
            raise ValueError(
                f"{where}: category {cat!r} is not one of "
                f"{', '.join(MENU_CATEGORIES + NEUTRAL_CATEGORIES)}"
            )
        if not isinstance(s.get("unsure", False), bool):
            raise ValueError(f"{where}: 'unsure' must be true or false")
        out.append({"start": start, "end": end, "category": cat, "menu": cat in MENU_CATEGORIES})
    return out


#: The keys a kill file (:func:`load_kill_file`) and each of its kills may have.
KILL_FILE_KEYS = ("schema", "video", "duration", "labelled_by", "reviewed", "covered", "kills")
KILL_KEYS = ("t", "replay", "unsure", "note", "frame_sha256")


def _unknown_key(data: dict[str, Any], known: Sequence[str], where: str) -> None:
    """A ValueError naming (cut to 40 characters) the first key of ``data`` not in ``known``."""
    extra = next((k for k in data if k not in known), None)
    if extra is not None:
        raise ValueError(f"{where}: unknown key {extra[:40]!r} (known: {', '.join(known)})")


def load_kill_file(path: Path, video: str) -> dict[str, Any]:
    """A kill label file (``"schema": 1``, ``video`` the source's file name ``video``,
    ``covered`` the sorted ``[start, end]`` stretches whose kills are all listed, ``kills`` the
    player's kills, each ``{"t", "replay"}`` inside a ``covered`` stretch, with ``replay`` true
    for a kill shown again and an optional one-line ``note`` that is never read further) as
    ``{"covered": [(start, end)], "kills": [{"t", "replay"}]}`` in seconds, kills in time order.

    Raises:
        ValueError: The file is not one (the first problem).
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise ValueError(f'{path}: expected a JSON object with "schema": 1')
    if data.get("video") != video:
        raise ValueError(f"{path}: video {data.get('video')!r} is not the source's file {video!r}")
    _unknown_key(data, KILL_FILE_KEYS, str(path))
    if not isinstance(data.get("reviewed", False), bool):
        raise ValueError(f"{path}: 'reviewed' must be true or false")
    duration = _time(data["duration"], f"{path}: duration") if "duration" in data else None
    raw_covered, raw_kills = data.get("covered"), data.get("kills")
    if not isinstance(raw_covered, list):
        raise ValueError(f"{path}: 'covered' must be a list of [start, end] stretches")
    if not isinstance(raw_kills, list):
        raise ValueError(f"{path}: 'kills' must be a list of kills")
    covered: list[tuple[float, float]] = []
    for i, c in enumerate(raw_covered, 1):
        where = f"{path}: covered {i}"
        if not isinstance(c, list) or len(c) != 2:
            raise ValueError(f"{where}: not a [start, end] pair")
        start, end = _time(c[0], f"{where}: start"), _time(c[1], f"{where}: end")
        if start >= end:
            raise ValueError(f"{where}: start {start:g} is not before end {end:g}")
        if duration is not None and end > duration:
            raise ValueError(f"{where}: end {end:g} is after the duration {duration:g}")
        if covered and start < covered[-1][1]:
            raise ValueError(f"{where}: starts before the one before it ends (sort them)")
        covered.append((start, end))
    kills: list[dict[str, Any]] = []
    for i, k in enumerate(raw_kills, 1):
        where = f"{path}: kills {i}"
        if not isinstance(k, dict):
            raise ValueError(f"{where}: not an object")
        _unknown_key(k, KILL_KEYS, where)
        t = _time(k.get("t"), f"{where}: t")
        if duration is not None and t > duration:
            raise ValueError(f"{where}: t {t:g} is after the duration {duration:g}")
        if not any(a <= t <= b for a, b in covered):
            raise ValueError(f"{where}: t {t:g} is outside every 'covered' stretch")
        for flag in ("replay", "unsure"):
            if not isinstance(k.get(flag, False), bool):
                raise ValueError(f"{where}: '{flag}' must be true or false")
        note = k.get("note", "")
        if not isinstance(note, str) or "\n" in note or "\r" in note:
            raise ValueError(f"{where}: 'note' must be text of one line")
        kills.append({"t": t, "replay": k.get("replay", False)})
    return {"covered": covered, "kills": sorted(kills, key=lambda k: k["t"])}


def _ui_made(path: Path) -> bool:
    """Whether the JSON file ``path`` is one of ``cutpoint ui``'s labels (``labelled_by`` ui)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return isinstance(data, dict) and data.get("labelled_by") == "ui"


def load_ui_labels(
    path: Path, videos: Sequence[str], holdout: bool
) -> tuple[dict[str, Any], set[str]]:
    """The keeps and skips of the rows of the video named one of ``videos`` (the input's file
    name, then its link target's; matched case-insensitively) in a ``cutpoint ui`` label file
    (``ui/labels.json``: ``"schema": 1``, ``"labelled_by": "ui"``) as
    :func:`moment_eval.parse_labels` gives them, with ``video`` the name of ``videos`` the rows
    hold, and the file's video names (lowercased). Only ``rows`` are read, for one video or
    several alike; ``duration`` is the file's own when its ``video`` is this one; ``why``,
    ``rank``, ``score``, ``candidate`` and ``pairs`` are not read. Errors name a row by its
    number, never its content or the file's path.

    Exactly one video name of the file, as written, may match: rows of names that differ
    only in letter case, or of both a link's and its target's name, are of two videos.

    Raises:
        ValueError: The file is not one, a row is bad, or not exactly one video name matches.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != 1 or data.get("labelled_by") != "ui":
        raise ValueError('not a file of cutpoint ui labels ("schema": 1, "labelled_by": "ui")')
    rows = data.get("rows")
    if not isinstance(rows, list):
        raise ValueError("'rows' must be a list")
    wanted = {v.lower(): v for v in reversed(videos)}  # the first name wins a tie of case
    names: set[str] = set()
    cased: set[str] = set()  # the matching names as the file writes them
    ranges: dict[str, list[list[float]]] = {"keep": [], "skip": []}
    for i, r in enumerate(rows, 1):
        if not isinstance(r, dict) or not isinstance(r.get("video"), str):
            raise ValueError(f"row {i}: not an object with a 'video' file name")
        names.add(r["video"].lower())
        if r["video"].lower() not in wanted:
            continue
        cased.add(r["video"])
        label, start, end = r.get("label"), r.get("start"), r.get("end")
        if label not in ranges:
            raise ValueError(f"row {i}: 'label' must be keep or skip")
        times = (start, end)
        if any(isinstance(t, bool) or not isinstance(t, int | float) for t in times) or not (
            0 <= start < end
        ):
            raise ValueError(f"row {i}: needs 'start' and 'end' in seconds, 0 <= start < end")
        ranges[label].append([float(start), float(end)])
    if not cased:
        raise ValueError(f"no row of the input's file {videos[0]!r}")
    if len(cased) > 1:
        raise ValueError(
            "has rows of more than one video named like the input (in another letter case, or "
            "a link's and its target's name), so none is read"
        )
    want = next(iter(cased)).lower()
    video = wanted[want]
    top = data.get("video")
    own = isinstance(top, str) and top.lower() == want and data.get("duration") is not None
    labels = me.parse_labels(
        {
            "video": video,
            **({"duration": data["duration"]} if own else {}),
            **ranges,
            "reference": [],
            "holdout": holdout,
        },
        "ui_labels",
    )
    return labels, names


@dataclass
class Source:
    id: str
    input: Path
    category: str
    bucket: str
    holdout: bool
    labels_path: Path | None = None
    labels: dict[str, Any] | None = None
    note: str = ""
    also: tuple[str, ...] = ()  # further categories a detection may give and count right
    menus_path: Path | None = None
    menus: list[dict[str, Any]] | None = None  # :func:`load_menu_file` spans
    kills_path: Path | None = None
    kills: dict[str, Any] | None = None  # :func:`load_kill_file` labels
    ui_labels_path: Path | None = None
    ui_labels: dict[str, Any] | None = None  # :func:`load_ui_labels` labels of this source
    ui_labels_sha256: str | None = None  # of those keeps and skips, not of the whole file


@dataclass
class Variant:
    name: str
    args: list[str] = field(default_factory=list)
    cutpoint: list[str] | None = None  # None: ``python -m cutpoint`` of this interpreter
    cache: Path | None = None  # None: the bench's shared cache
    reuse: list[str] = field(default_factory=list)  # REUSE_KINDS seeded from the baseline's cache

    def command(self) -> list[str]:
        return list(self.cutpoint) if self.cutpoint else [sys.executable, "-m", "cutpoint"]

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "args": self.args,
            "cutpoint": self.command(),
            "cache": str(self.cache) if self.cache else None,
            "reuse": self.reuse,
        }


@dataclass
class Manifest:
    path: Path
    sources: list[Source]
    variants: list[Variant]
    holdout_sha256: str | None


def split_cmdline(text: str, windows: bool | None = None) -> list[str]:
    """``text`` split as a command line: POSIX rules, or on Windows (``windows`` None: this
    system) non-POSIX rules, which keep backslashes, with one pair of surrounding quotes taken
    off each token."""
    if windows is None:
        windows = os.name == "nt"
    if not windows:
        return shlex.split(text)
    out = []
    for token in shlex.split(text, posix=False):
        if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
            token = token[1:-1]
        out.append(token)
    return out


def _argv(value: Any, where: str) -> list[str]:
    """A list of strings, or a string split as a command line (:func:`split_cmdline`)."""
    if isinstance(value, str):
        return split_cmdline(value)
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return list(value)
    raise ValueError(f"{where} must be a string or a list of strings")


#: What a variant's ``reuse`` can name -> the per-source cache files copied from the
#: baseline's cache before the variant runs (#1084).
REUSE_KINDS = {
    "transcript": ("transcript-*.json", "fallback-transcript-*.json"),
    "dialogue": ("dialogue-*.json",),
}
#: ``analyze`` options that change the transcript; a seeded variant that differs from the
#: baseline in one gets a warning (the baseline's transcript is used anyway).
TRANSCRIPTION_OPTIONS = ("--model", "--language")


def parse_variant(raw: Any, where: str, base: Path | None = None) -> Variant:
    """A variant; its ``cache`` is relative to ``base`` (the manifest's folder)."""
    if not isinstance(raw, dict) or not isinstance(raw.get("name"), str):
        raise ValueError(f"{where}: a variant needs a 'name'")
    name = raw["name"]
    if not NAME_RE.match(name):
        raise ValueError(f"{where}: variant name {name!r} must be letters, digits, '.', '_', '-'")
    cutpoint, cache = raw.get("cutpoint"), raw.get("cache")
    if cache is not None and (not isinstance(cache, str) or not cache):
        raise ValueError(f"{where}: cache must be a folder path")
    reuse = raw.get("reuse") or []
    if not isinstance(reuse, list) or any(
        not isinstance(r, str) or r not in REUSE_KINDS for r in reuse
    ):
        raise ValueError(f"{where}: reuse must be a list of {', '.join(REUSE_KINDS)}")
    return Variant(
        name,
        _argv(raw.get("args") or [], f"{where}: args"),
        _argv(cutpoint, f"{where}: cutpoint") if cutpoint else None,
        paths.absolute((base or Path()) / cache) if cache else None,
        list(dict.fromkeys(reuse)),
    )


def variant_flag(text: str) -> Variant:
    """``--variant NAME:ARGS``."""
    name, sep, args = text.partition(":")
    if not sep:
        raise ValueError(f"--variant {text!r}: expected NAME:ARGS (ARGS may be empty)")
    return parse_variant({"name": name, "args": args}, "--variant")


def check_variants(variants: list[Variant]) -> list[Variant]:
    names = [v.name for v in variants]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"variant names must be unique: {', '.join(dup)}")
    if variants and variants[0].reuse:
        raise ValueError(f"{variants[0].name}: the baseline (first variant) cannot reuse a cache")
    return variants or [Variant("base")]


def load_manifest(path: Path) -> Manifest:
    """Read and check a manifest; every problem is listed in one :class:`ManifestError`."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise ManifestError(f'{path}: expected a JSON object with "schema": 1')
    raw = data.get("sources")
    if not isinstance(raw, list) or not raw:
        raise ManifestError(f"{path}: 'sources' must list at least one source")
    base = path.parent
    errors: list[str] = []
    sources: list[Source] = []
    seen: set[str] = set()
    ui_taken: set[tuple[Path, str]] = set()  # (ui_labels file, video name lowercased)
    ui_videos: dict[Path, set[str]] = {}  # every video name of each ui_labels file
    for i, s in enumerate(raw, 1):
        where = f"source {i}"
        if not isinstance(s, dict):
            errors.append(f"{where}: not an object")
            continue
        sid = s.get("id")
        if not isinstance(sid, str) or not NAME_RE.match(sid):
            errors.append(f"{where}: 'id' must be letters, digits, '.', '_', '-' (got {sid!r})")
            continue
        where = f"source {sid!r}"
        if sid in seen:
            errors.append(f"{where}: duplicate id")
        seen.add(sid)
        if s.get("category") not in CATEGORIES:
            errors.append(
                f"{where}: category {s.get('category')!r} is not one of {', '.join(CATEGORIES)}"
            )
        if s.get("bucket") not in BUCKETS:
            errors.append(f"{where}: bucket {s.get('bucket')!r} is not one of {', '.join(BUCKETS)}")
        holdout = s.get("holdout", False)
        if not isinstance(holdout, bool):
            errors.append(f"{where}: 'holdout' must be true or false")
            holdout = False
        if not isinstance(s.get("input"), str) or not s["input"]:
            errors.append(f"{where}: 'input' (a file or folder) is required")
            continue
        inp = paths.absolute(base / s["input"])
        src = Source(sid, inp, s.get("category"), s.get("bucket"), holdout)
        src.note = str(s.get("note") or "")
        also = s.get("also", [])
        if not isinstance(also, list) or any(c not in CATEGORIES for c in also):
            errors.append(f"{where}: 'also' must list categories of {', '.join(CATEGORIES)}")
        else:
            src.also = tuple(dict.fromkeys(c for c in also if c != src.category))
        if not src.input.exists():
            errors.append(f"{where}: input {src.input} does not exist")
        if s.get("labels"):
            src.labels_path = paths.absolute(base / s["labels"])
            try:
                if _ui_made(src.labels_path):  # never in the gate: read apart, as ui_labels
                    raise ValueError(
                        "'labels' is a file of cutpoint ui labels; give it as 'ui_labels'"
                    )
                src.labels, own = load_label_file(src.labels_path)
            except (OSError, ValueError) as err:
                errors.append(f"{where}: {err}")
            else:
                if own is not None and own != holdout:
                    errors.append(
                        f"{where}: the label file says holdout {str(own).lower()}, the manifest "
                        f"{str(holdout).lower()}"
                    )
                src.labels["holdout"] = holdout
        if s.get("menus") is not None:
            _load_menus(src, s, base, where, errors)
        elif "menus_sha256" in s:
            errors.append(f"{where}: 'menus_sha256' without 'menus'")
        if s.get("kills") is not None:
            _load_kills(src, s, base, where, errors)
        elif "kills_sha256" in s:
            errors.append(f"{where}: 'kills_sha256' without 'kills'")
        if s.get("ui_labels") is not None:
            _load_ui_labels(src, s, base, where, errors, ui_taken, ui_videos)
        sources.append(src)
    unread = sum(
        len(names - {v for p, v in ui_taken if p == path}) for path, names in ui_videos.items()
    )
    if unread:  # a count only: the names are the user's
        logger.info("ui_labels: %d video(s) of the files no source reads; left out", unread)
    variants: list[Variant] = []
    for i, v in enumerate(data.get("variants") or [], 1):
        try:
            variants.append(parse_variant(v, f"variant {i}", base))
        except ValueError as err:
            errors.append(str(err))
    try:
        variants = check_variants(variants)
    except ValueError as err:
        errors.append(str(err))
    hash_ = data.get("holdout_sha256")
    if hash_ is not None and not isinstance(hash_, str):
        errors.append("'holdout_sha256' must be a string")
    if errors:
        raise ManifestError(f"{path}:\n  " + "\n  ".join(errors))
    return Manifest(path, sources, variants, hash_)


def _load_menus(
    src: Source, raw: dict[str, Any], base: Path, where: str, errors: list[str]
) -> None:
    """``src.menus`` from the source's ``menus`` file, pinned by its ``menus_sha256``; problems
    go to ``errors``."""
    if not isinstance(raw["menus"], str) or not raw["menus"]:
        errors.append(f"{where}: 'menus' must be a file path")
        return
    src.menus_path = paths.absolute(base / raw["menus"])
    if src.input.is_dir():
        errors.append(f"{where}: 'menus' needs an input of one file, not a folder")
        return
    try:
        src.menus = load_menu_file(src.menus_path, src.input.name)
    except (OSError, ValueError) as err:
        errors.append(f"{where}: {err}")
        return
    digest = file_sha256(src.menus_path)
    if raw.get("menus_sha256") != digest:
        errors.append(
            f"{where}: 'menus_sha256' is {raw.get('menus_sha256')!r} but the menus file's sha256 "
            f"is {digest}; check the file and store that"
        )


def _load_kills(
    src: Source, raw: dict[str, Any], base: Path, where: str, errors: list[str]
) -> None:
    """``src.kills`` from the source's ``kills`` file, pinned by its ``kills_sha256`` (as
    :func:`_load_menus`); problems go to ``errors``."""
    if not isinstance(raw["kills"], str) or not raw["kills"]:
        errors.append(f"{where}: 'kills' must be a file path")
        return
    src.kills_path = paths.absolute(base / raw["kills"])
    if src.input.is_dir():
        errors.append(f"{where}: 'kills' needs an input of one file, not a folder")
        return
    try:
        src.kills = load_kill_file(src.kills_path, src.input.name)
    except (OSError, ValueError) as err:
        errors.append(f"{where}: {err}")
        return
    digest = file_sha256(src.kills_path)
    if raw.get("kills_sha256") != digest:
        errors.append(
            f"{where}: 'kills_sha256' is {raw.get('kills_sha256')!r} but the kills file's sha256 "
            f"is {digest}; check the file and store that"
        )


def _load_ui_labels(
    src: Source,
    raw: dict[str, Any],
    base: Path,
    where: str,
    errors: list[str],
    taken: set[tuple[Path, str]],
    videos: dict[Path, set[str]],
) -> None:
    """``src.ui_labels`` from the source's ``ui_labels`` file (:func:`load_ui_labels`) and
    ``src.ui_labels_sha256``, the hash of those keeps and skips: a re-export that changes only
    another video's rows keeps it. ``taken`` holds the (file, video) pairs sources read, so two
    sources never read the same rows, and ``videos`` each file's video names. Problems go to
    ``errors``, with no path or content of the file."""
    if not isinstance(raw["ui_labels"], str) or not raw["ui_labels"]:
        errors.append(f"{where}: 'ui_labels' must be a file path")
        return
    src.ui_labels_path = paths.absolute(base / raw["ui_labels"])
    if src.input.is_dir():
        errors.append(f"{where}: 'ui_labels' needs an input of one file, not a folder")
        return
    # the writer names a linked input's target (find_videos resolves links), maybe another name
    videos_of = list(dict.fromkeys([src.input.name, Path(os.path.realpath(src.input)).name]))
    keys = {(src.ui_labels_path, v.lower()) for v in videos_of}
    if keys & taken:
        errors.append(f"{where}: the 'ui_labels' rows of its input are another source's too")
        return
    try:
        labels, names = load_ui_labels(src.ui_labels_path, videos_of, src.holdout)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
        code = f", errno {err.errno}" if isinstance(err, OSError) and err.errno else ""
        errors.append(f"{where}: 'ui_labels' not readable ({type(err).__name__}{code})")
        return
    except ValueError as err:
        errors.append(f"{where}: 'ui_labels' {err}")
        return
    taken.update(keys)
    videos.setdefault(src.ui_labels_path, set()).update(names)
    src.ui_labels = labels
    src.ui_labels_sha256 = content_sha256({k: sorted(labels[k]) for k in ("keep", "skip")})


def holdout_hash(sources: Sequence[Source]) -> str:
    """sha256 of the sorted holdout ids joined by newlines."""
    ids = sorted(s.id for s in sources if s.holdout)
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def check_holdout_hash(m: Manifest) -> None:
    """Refuse a manifest whose holdout ids do not give its ``holdout_sha256``."""
    got = holdout_hash(m.sources)
    if m.holdout_sha256 is None:
        if any(s.holdout for s in m.sources):
            raise ManifestError(
                f"{m.path}: holdout sources but no 'holdout_sha256'; add "
                f'"holdout_sha256": "{got}"'
            )
        return
    if m.holdout_sha256.lower() != got:
        raise ManifestError(
            f"{m.path}: the holdout sources changed (holdout_sha256 {m.holdout_sha256}, the "
            f"holdout ids give {got}). If the change is intended, run with --rehash and store "
            "the hash it prints"
        )


def check_outputs(dirs: Sequence[Path], sources: Sequence[Source]) -> None:
    """Refuse a bench folder (or home) that is a file source's folder or inside a folder
    source: the sources' folders are read-only."""
    for d in dirs:
        out = d.resolve()
        for s in sources:
            inp = s.input.resolve()
            home = inp if inp.is_dir() else inp.parent
            if out == home or (inp.is_dir() and out.is_relative_to(inp)):
                raise ManifestError(f"{d} is in the folder of source {s.id!r}; use --bench")


# -- lock --------------------------------------------------------------------------------------


class BenchBusyError(RuntimeError):
    pass


def machine_lock() -> Path:
    """The machine's bench lock: one bench job at a time, whatever the bench folder."""
    return Path(tempfile.gettempdir()) / LOCK_NAME


@contextlib.contextmanager
def bench_lock(lock: Path) -> Iterator[Path]:
    """Hold ``lock`` (the pid, created exclusively) for the whole run. A lock whose process is
    gone is replaced; :func:`cutpoint.folders.owner_alive` checks it (OpenProcess on Windows,
    where ``os.kill`` would end the process). A lock without a pid that is younger than
    :data:`LOCK_FRESH_S` is being written: busy."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                pid = int(lock.read_text(encoding="utf-8").strip() or 0)
                mtime = lock.stat().st_mtime
            except (OSError, ValueError):
                pid, mtime = 0, None
            fresh = mtime is not None and time.time() - mtime < LOCK_FRESH_S
            alive = pid and folders.owner_alive(pid, socket.gethostname(), lock, held=True)
            if alive or (not pid and fresh):
                raise BenchBusyError(
                    f"another bench run (pid {pid or '?'}) holds {lock}; wait for it, or "
                    "delete the file if no bench is running"
                ) from None
            logger.warning("Replacing the stale lock %s (pid %s)", lock, pid or "?")
            with contextlib.suppress(FileNotFoundError):
                lock.unlink()
            continue
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(str(os.getpid()))
        except BaseException:  # a Ctrl+C or Ctrl+Break while writing: leave no lock
            with contextlib.suppress(OSError):
                lock.unlink()
            raise
        break
    else:
        raise BenchBusyError(f"could not take {lock}")
    try:
        yield lock
    finally:
        with contextlib.suppress(OSError):
            if lock.read_text(encoding="utf-8").strip() == str(os.getpid()):
                lock.unlink()


class StopRequested(KeyboardInterrupt):
    """SIGTERM to the bench (POSIX): handled like Ctrl+C, but only the bench got the signal,
    so the running analyze must be stopped actively (:func:`stop_analyze`)."""


def _raise_interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def _raise_stop(signum: int, frame: object) -> None:
    raise StopRequested


@contextlib.contextmanager
def stop_signals_as_interrupt() -> Iterator[None]:
    """While the bench runs, treat Ctrl+Break (Windows: ``CTRL_BREAK_EVENT`` to the process
    group, which by default ends Python with 0xC000013A) or SIGTERM (POSIX, which by default
    ends it at once) like Ctrl+C, so the same cleanup runs: analyze stopped, lock removed,
    exit 130, as ``cutpoint`` does (``cli._stop_signal_as_interrupt``, private). The previous
    handler is restored afterwards; nothing is installed outside the main thread."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    if sys.platform == "win32":
        signum, handler = signal.SIGBREAK, _raise_interrupt  # the child got the event too
    else:
        signum, handler = signal.SIGTERM, _raise_stop
    previous = signal.signal(signum, handler)
    try:
        yield
    finally:
        signal.signal(signum, previous)


# -- samples -----------------------------------------------------------------------------------


def sample_gpu() -> list[dict[str, Any]] | None:
    """One row per GPU from nvidia-smi; None when it is missing or fails."""
    try:
        out = subprocess.run(
            SMI_QUERY, capture_output=True, text=True, timeout=10, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in out.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) != 4:
            continue
        try:
            idx, used, total, util = (int(c) for c in cells)
        except ValueError:  # [N/A]
            continue
        rows.append(
            {"index": idx, "memory_used_mib": used, "memory_total_mib": total, "util_pct": util}
        )
    return rows or None


def sample_ollama(url: str | None) -> list[dict[str, Any]] | None:
    """The models Ollama at ``url`` has loaded (``/api/ps``); None when it does not answer."""
    if not url:
        return None
    try:
        resp = requests.get(f"{url}/api/ps", timeout=3, allow_redirects=False)
        if resp.status_code != 200:
            return None
        models = resp.json().get("models", [])
    except (requests.RequestException, ValueError, AttributeError):
        return None
    if not isinstance(models, list):
        return None
    return [
        {
            "name": m.get("name") or m.get("model"),
            "size_vram": m.get("size_vram"),
            "size": m.get("size"),
            "context_length": m.get("context_length"),
        }
        for m in models
        if isinstance(m, dict)
    ]


def take_sample(t: float, ollama_url: str | None) -> dict[str, Any]:
    return {"t": round(t, 1), "gpu": sample_gpu(), "ollama": sample_ollama(ollama_url)}


def _stats(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {"min": min(values), "max": max(values), "mean": round(statistics.fmean(values), 1)}


def summarize_samples(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Min, max and mean per GPU and of Ollama's loaded VRAM, and how often each answered."""
    gpus: dict[int, dict[str, list[float]]] = {}
    vram: list[float] = []
    models: set[str] = set()
    for s in samples:
        for g in s.get("gpu") or []:
            d = gpus.setdefault(g["index"], {"used": [], "util": [], "total": []})
            d["used"].append(g["memory_used_mib"])
            d["util"].append(g["util_pct"])
            d["total"].append(g["memory_total_mib"])
        if s.get("ollama") is not None:
            vram.append(sum((m.get("size_vram") or 0) for m in s["ollama"]) / 2**20)
            models |= {m["name"] for m in s["ollama"] if m.get("name")}
    return {
        "samples": len(samples),
        "gpu_available": sum(s.get("gpu") is not None for s in samples),
        "ollama_available": sum(s.get("ollama") is not None for s in samples),
        "gpu": {
            str(i): {
                "memory_used_mib": _stats(d["used"]),
                "util_pct": _stats(d["util"]),
                "memory_total_mib": max(d["total"]),
            }
            for i, d in sorted(gpus.items())
        },
        "ollama_vram_mib": _stats([round(v) for v in vram]),
        "ollama_models": sorted(models),
    }


class Sampler:
    """Samples every ``interval`` seconds on a background thread while a run goes (the first at
    once); ``interval`` <= 0 takes none."""

    def __init__(self, interval: float, ollama_url: str | None) -> None:
        self.interval = interval
        self.ollama_url = ollama_url
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        t0 = time.monotonic()
        while True:
            self.samples.append(take_sample(time.monotonic() - t0, self.ollama_url))
            if self._stop.wait(self.interval):
                return

    def __enter__(self) -> Sampler:
        if self.interval > 0:
            self._thread = threading.Thread(target=self._loop, name="bench-sampler", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15)

    def result(self) -> dict[str, Any]:
        return {"raw": list(self.samples), "summary": summarize_samples(self.samples)}


# -- runner ------------------------------------------------------------------------------------


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, timeout=30, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


GATE_EXIT = ("fail", "no_coverage")  # verdicts that exit 3 unless --advice
REFUSED_EXIT = 4  # a "refused" verdict (runs not comparable), unless --advice


def gate_exit(verdicts: Sequence[str], advice: bool) -> int:
    """The exit code of these gate verdicts: 3 a failure, else 4 a refusal, else 0."""
    if advice:
        return 0
    if any(v in GATE_EXIT for v in verdicts):
        return 3
    return REFUSED_EXIT if "refused" in verdicts else 0


GIT_STATE_PATHS = ("src", "scripts")  # the results identity
STAMP_GIT_PATHS = ("src",)  # a run's reuse stamp: scripts do not change what analyze writes


def git_state(paths: Sequence[str] = GIT_STATE_PATHS) -> str | None:
    """HEAD of this checkout, with ``+dirty.<hash>`` of the uncommitted changes under ``paths``
    (default ``src`` and ``scripts``; the status, the diff and the bytes of the untracked files)."""
    head = _git("rev-parse", "HEAD")
    if not head:
        return None
    status = _git("status", "--porcelain", "--", *paths) or ""
    if not status.strip():
        return head.strip()
    h = hashlib.sha256((status + (_git("diff", "HEAD", "--", *paths) or "")).encode("utf-8"))
    untracked = _git("ls-files", "--others", "--exclude-standard", "-z", "--", *paths) or ""
    for name in sorted(n for n in untracked.split("\0") if n):
        h.update(name.encode("utf-8") + b"\0")
        with contextlib.suppress(OSError):
            h.update((REPO / name).read_bytes())
    return f"{head.strip()}+dirty.{h.hexdigest()[:12]}"


def identify(variant: Variant, env: dict[str, str]) -> dict[str, Any]:
    """The cutpoint a variant runs: command, version, git state (this checkout only) and
    edition."""
    if variant.cutpoint is None:
        return {
            "cutpoint": variant.command(),
            "version": __version__,
            "git": git_state(),
            "git_src": git_state(STAMP_GIT_PATHS),
            "edition": extras.edition(),
        }
    cmd = variant.command()
    version = edition = "unknown"
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        out = subprocess.run(
            [*cmd, "--version"], env=env, capture_output=True, text=True, timeout=300, check=True
        ).stdout
        version = out.strip().removeprefix("cutpoint").strip() or "unknown"
    with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError, AttributeError):
        out = subprocess.run(
            [*cmd, "capabilities", "--json"],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        ).stdout
        edition = json.loads(out)["outputs"]["edition"]
    return {"cutpoint": cmd, "version": version, "git": None, "git_src": None, "edition": edition}


def input_fingerprint(path: Path) -> list[dict[str, Any]]:
    """Name, size and modification time of the input file, or of every file under a folder."""
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    out = []
    for f in files:
        st = f.stat()
        rel = f.name if f == path else f.relative_to(path).as_posix()
        out.append({"name": rel, "size": st.st_size, "mtime": round(st.st_mtime, 3)})
    return out


def file_sha256(path: Path) -> str | None:
    """sha256 of a file's bytes; None when it does not exist or cannot be read."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _option_value(args: Sequence[str], option: str) -> str | None:
    """The value of ``option`` (``--model X`` or ``--model=X``) in ``args``, the last one."""
    value = None
    for i, a in enumerate(args):
        if a == option and i + 1 < len(args):
            value = args[i + 1]
        elif a.startswith(option + "="):
            value = a.partition("=")[2]
    return value


def reuse_warnings(variant: Variant, baseline: Variant) -> list[str]:
    """The transcription options that differ between a variant that reuses the baseline's
    transcript and the baseline."""
    if "transcript" not in variant.reuse:
        return []
    out = []
    for opt in TRANSCRIPTION_OPTIONS:
        mine, theirs = _option_value(variant.args, opt), _option_value(baseline.args, opt)
        if mine != theirs:
            out.append(
                f"{variant.name}: {opt} {mine or '(default)'} differs from the baseline's "
                f"{theirs or '(default)'}, but the baseline's transcript is reused"
            )
    return out


def _cache_folders(source: Source, root: Path, recursive: bool = False) -> list[Path]:
    """The per-source cache folder of every video of ``source`` under the cache ``root``
    (cutpoint's own naming, :func:`cutpoint.cache.source_folder`); ``recursive``: the videos
    of sub-folders too, as ``analyze --recursive`` finds them."""
    videos = find_videos(source.input, recursive=recursive)
    previous = os.environ.get("CUTPOINT_CACHE_DIR")
    os.environ["CUTPOINT_CACHE_DIR"] = str(root)
    try:
        return [source_cache.source_folder(v) for v in videos]
    finally:
        if previous is None:
            os.environ.pop("CUTPOINT_CACHE_DIR", None)
        else:
            os.environ["CUTPOINT_CACHE_DIR"] = previous


def _silent_source(source: Source, baseline_cache: Path, recursive: bool) -> bool:
    """Whether every baseline cache folder of ``source`` exists and no video of it has audio
    (such a source never gets a transcript); a failed probe is not a silent source."""
    videos = find_videos(source.input, recursive=recursive)
    if not videos:
        return False
    if not all(f.is_dir() for f in _cache_folders(source, baseline_cache, recursive)):
        return False
    try:
        return all(probe(v).audio_streams == 0 for v in videos)
    except (FFmpegError, OSError, KeyError, TypeError, ValueError):
        return False


SEEDED_MARKER = "bench-seeded.json"  # in a variant's cache: what the bench copied into it


def _file_fingerprint(path: Path) -> dict[str, Any] | None:
    """``{"size", "sha256"}`` of a file's bytes; None when it cannot be read."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def load_seeded(cache: Path) -> dict[str, dict[str, Any]]:
    """The marker of ``cache``: ``{folder name/file name: {"size", "sha256"}}`` of the files
    the bench copied from the baseline's cache (empty without one, or an unreadable one)."""
    try:
        data = json.loads((cache / SEEDED_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict)} if isinstance(data, dict) else {}


def save_seeded(cache: Path, marker: dict[str, dict[str, Any]]) -> None:
    """Write the marker atomically (a temporary file, then a rename)."""
    cache.mkdir(parents=True, exist_ok=True)
    tmp = cache / f"{SEEDED_MARKER}.tmp"
    tmp.write_text(json.dumps(marker, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(cache / SEEDED_MARKER)


def is_seeded(marker: dict[str, dict[str, Any]], f: Path) -> bool:
    """Whether ``f`` (in a cache folder) is a copy the marker lists, its bytes unchanged."""
    entry = marker.get(f"{f.parent.name}/{f.name}")
    return entry is not None and entry == _file_fingerprint(f)


def drop_seeded(variant: Variant, source: Source, cache: Path, stamp_path: Path) -> int:
    """Remove from the variant's own ``cache`` the files the bench copied from the baseline's of
    the kinds the variant does not reuse, so its run makes its own (a cache is keyed on the
    source, not the code, and would read them again); returns how many. Only the bench's own
    records say a file was copied: the marker lists it with the bytes copied, or the variant's
    previous job stamp (``stamp_path``) lists it with the sha256 copied (a cache seeded before
    the marker). Any other file is the variant's own and stays, whatever it holds. The marker
    forgets every file of those kinds it lists for this source, also one that is gone."""
    kinds = [k for k in REUSE_KINDS if k not in variant.reuse]
    if not kinds:
        return 0
    patterns = [p for k in kinds for p in REUSE_KINDS[k]]
    marker = load_seeded(cache)
    try:
        stamped = json.loads(stamp_path.read_text(encoding="utf-8")).get("reuse")
    except (OSError, ValueError, AttributeError):
        stamped = None
    stamped = stamped if isinstance(stamped, dict) else {}
    folders = _cache_folders(source, cache, "--recursive" in variant.args)
    removed = 0
    for folder in folders:
        for pattern in patterns:
            for f in sorted(folder.glob(pattern)) if folder.is_dir() else []:
                key = f"{folder.name}/{f.name}"
                copied = (key in marker and is_seeded(marker, f)) or (
                    key not in marker and key in stamped and stamped[key] == file_sha256(f)
                )
                if copied:
                    f.unlink()
                    removed += 1
    names = {f.name for f in folders}
    forgotten = {
        k: v
        for k, v in marker.items()
        if not (
            k.partition("/")[0] in names
            and any(fnmatch.fnmatch(k.partition("/")[2], p) for p in patterns)
        )
    }
    if forgotten != marker:
        save_seeded(cache, forgotten)
    return removed


class BaselineCacheMissing(ValueError):
    """The baseline's cache has none of the files a variant reuses. Its text names the cache
    folder (the log); results and report get :func:`reuse_missing_text` instead."""


def reuse_missing_text(variant: Variant) -> str:
    """The fixed text of a source that lost its baseline's cache: no path."""
    return (
        f"the baseline's cache has no {' or '.join(variant.reuse)} files for this source: its run "
        "failed, or its cache was cleared after it ran (run the bench with --rerun)"
    )


def seed_cache(
    variant: Variant,
    source: Source,
    baseline_cache: Path,
    cache: Path,
    baseline_stamp: Path | None = None,
) -> dict:
    """Copy the baseline's transcript and dialogue files of ``source`` (the kinds in
    ``variant.reuse``) into the variant's cache; returns ``{folder name/file: sha256}`` of the
    files copied, for the reuse stamp, and lists them in the cache's marker (:data:`SEEDED_MARKER`).

    Raises:
        ValueError: The baseline's cache has none of them for this source (its run failed, or
            its cache was cleared after it ran). Not raised when every cache folder exists and
            no video of the source has audio: it never gets a transcript, so nothing is
            seeded, ``{}`` is returned and the variant runs without reuse.
    """
    seeded: dict[str, str] = {}
    marked: dict[str, dict[str, Any]] = {}
    recursive = "--recursive" in variant.args
    pairs = zip(
        _cache_folders(source, baseline_cache, recursive),
        _cache_folders(source, cache, recursive),
        strict=True,
    )
    for src_dir, dst_dir in pairs:
        for kind in variant.reuse:
            for pattern in REUSE_KINDS[kind]:
                for f in sorted(src_dir.glob(pattern)) if src_dir.is_dir() else []:
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst_dir / f.name)
                    seeded[f"{src_dir.name}/{f.name}"] = file_sha256(f) or ""
                    if (fp := _file_fingerprint(dst_dir / f.name)) is not None:
                        marked[f"{dst_dir.name}/{f.name}"] = fp
    if marked:  # remembered, so a later run without reuse knows these are the baseline's
        save_seeded(cache, {**load_seeded(cache), **marked})
    if not seeded:
        if _silent_source(source, baseline_cache, recursive):
            logger.info(
                "%s / %s: no audio, nothing to reuse from the baseline's cache; "
                "it runs without reuse",
                variant.name,
                source.id,
            )
            return seeded
        raise BaselineCacheMissing(
            f"{variant.name} / {source.id}: the baseline's cache {baseline_cache} has no "
            f"{' or '.join(variant.reuse)} files for this source: its run failed, or its cache "
            f"was cleared after it ran (run the bench with --rerun, or delete {baseline_stamp})"
        )
    return seeded


#: Per source, the transcript and dialogue a run used: canonical content hashes of its cached
#: files (None: unknown), a hash of the transcript's words alone, its word count and whether
#: the transcript was seeded from the baseline's cache (``reuse``).
TRANSCRIPT_KEYS = (
    "transcript_sha256",
    "transcript_text_sha256",
    "dialogue_sha256",
    "transcript_words",
    "transcript_reused",
)


def content_sha256(data: Any) -> str:
    """sha256 of the canonical JSON dump of ``data`` (sorted keys, no whitespace, UTF-8): the
    same content gives the same hash whatever the key order or layout of the file."""
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _part_folders(source: Source, root: Path, recursive: bool) -> list[list[tuple[float, Path]]]:
    """Per video of ``source``, the cache folders of its parts under ``root`` in time order,
    ``(offset, folder)``: the base part, then each part a recovered read resumed at
    (``read_errors.json`` ``resumed_at``), as :func:`cutpoint.sources.parts` follows them. No
    folder is made."""
    videos = find_videos(source.input, recursive=recursive)
    previous = os.environ.get("CUTPOINT_CACHE_DIR")
    os.environ["CUTPOINT_CACHE_DIR"] = str(root)
    try:
        out = []
        for v in videos:
            chain, offset = [], 0.0
            for _ in range(MAX_PARTS):
                folder = source_cache.source_folder(v, offset)
                chain.append((offset, folder))
                rec = source_cache.load_json(folder / READ_ERRORS_FILE) or {}
                nxt = rec.get("resumed_at") if isinstance(rec, dict) else None
                if not nxt or nxt <= offset:
                    break
                offset = float(nxt)
            out.append(chain)
        return out
    finally:
        if previous is None:
            os.environ.pop("CUTPOINT_CACHE_DIR", None)
        else:
            os.environ["CUTPOINT_CACHE_DIR"] = previous


def _skips_dialogue(args: Sequence[str]) -> bool:
    """Whether ``args`` leave out the dialogue step (``--skip ... dialogue ...``)."""
    skipped, taking = [], False
    for a in args:
        if a.startswith("--skip="):
            skipped.append(a.partition("=")[2])
        taking = a == "--skip" or (taking and not a.startswith("-"))
        if taking and a != "--skip":
            skipped.append(a)
    return "dialogue" in skipped


def _read_dialogue(project: Path) -> bool:
    """Whether the project's events.json holds stretches the dialogue reader marked."""
    ev = source_cache.load_json(project / "events.json")
    events = ev.get("events") if isinstance(ev, dict) else None
    return any(
        isinstance(e, dict) and e.get("kind") == "text" and e.get("type") == "dialogue"
        for e in events or []
    )


def _load(f: Path, notes: list[str]) -> Any:
    try:
        return json.loads(f.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as err:
        notes.append(f"{f}: {err}")
        return None


def transcript_record(
    variant: Variant,
    source: Source,
    project: Path,
    cache: Path,
    seeded: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The :data:`TRANSCRIPT_KEYS` of one run, from the files as cached (they hold no creation
    times). Each hash is None when it is not known, with one debug note.

    - Transcript: per video of ``source`` (in order), every part of it
      (:func:`_part_folders`), ``[offset, segments]`` of the transcript analyze reads in the
      part's folder (the model and language its highlights.json records,
      :func:`cutpoint.sources._transcript_file`). A video of one part without a transcript (no
      speech) is left out; a part of a recovered video (one of several) without one, or any
      unreadable one, makes it None.
      ``transcript_text_sha256`` covers the words' text alone, in order.
    - ``transcript_reused``: the transcript was copied from the baseline's cache in this run
      (``seeded``) or is a copy of an earlier one (the cache's marker lists it, bytes unchanged).
    - Dialogue: which reading the run used is not recorded, so it is hashed (``[name, data]``)
      only when the run read dialogue (no ``--skip dialogue``, dialogue stretches in its
      events.json) and the base folder of each video holds at most one finished
      ``dialogue-*.json`` (``*.pieces.json`` is unfinished), at least one in all; else None.
    """
    out: dict[str, Any] = dict.fromkeys(TRANSCRIPT_KEYS)
    out["transcript_reused"] = any(
        fnmatch.fnmatch(k.rpartition("/")[2], p)
        for k in seeded or {}
        for p in REUSE_KINDS["transcript"]
    )
    marker = load_seeded(cache)  # a copy from an earlier run still in the cache is shared too
    notes: list[str] = []
    try:
        hl = json.loads((project / "highlights.json").read_text(encoding="utf-8"))
        settings = (hl.get("settings") if isinstance(hl, dict) else None) or {}
        chains = _part_folders(source, cache, "--recursive" in variant.args)
    except (OSError, ValueError) as err:
        logger.debug("%s / %s: transcript not recorded: %s", variant.name, source.id, err)
        return out
    language, model = settings.get("language"), settings.get("whisper_model")
    videos: list[list[Any]] = []
    known = True
    for chain in chains:
        parts = []
        for offset, folder in chain:
            found = transcript_file(folder, language, model) if folder.is_dir() else None
            if found is None:
                if offset or len(chain) > 1:  # a part of a recovered read has none
                    notes.append(f"no transcript in the part at {offset:g} s ({folder})")
                    known = False
                break
            if is_seeded(marker, found):
                out["transcript_reused"] = True
            data = _load(found, notes)
            if not isinstance(data, list):
                known = False
                break
            parts.append([offset, data])
        if parts:
            videos.append(parts)
    if known and videos:
        segs = [seg for parts in videos for _, data in parts for seg in data]
        words = [w for seg in segs for w in seg.get("words") or []]
        out["transcript_sha256"] = content_sha256(videos)
        out["transcript_text_sha256"] = content_sha256([str(w.get("word", "")) for w in words])
        out["transcript_words"] = len(words)
    elif known:
        notes.append("no cached transcript")
    readings: list[Any] = []
    if _skips_dialogue(variant.args) or not _read_dialogue(project):
        notes.append("the run read no dialogue")
    else:
        for chain in chains:
            folder = chain[0][1]
            names = [
                f
                for f in (sorted(folder.glob("dialogue-*.json")) if folder.is_dir() else [])
                if not f.name.endswith(".pieces.json")
            ]
            if len(names) > 1:
                notes.append(f"{len(names)} dialogue readings in {folder}: which one is not known")
                readings = []
                break
            readings += [[f.name, _load(f, notes)] for f in names]
        if readings and all(d is not None for _, d in readings):
            out["dialogue_sha256"] = content_sha256(readings)
    if notes:
        logger.debug(
            "%s / %s: transcript or dialogue hash is null: %s",
            variant.name,
            source.id,
            "; ".join(notes),
        )
    return out


def recorded_transcript(
    variant: Variant,
    source: Source,
    project: Path,
    cache: Path,
    seeded: dict[str, str] | None = None,
) -> dict[str, Any]:
    """:func:`transcript_record`, never raising: the analysis has finished, so whatever a
    cache or project file holds, it gives a debug note and the fields as None."""
    try:
        return transcript_record(variant, source, project, cache, seeded)
    except Exception as err:  # noqa: BLE001 - malformed files must not stop the bench
        logger.debug("%s / %s: transcript not recorded: %r", variant.name, source.id, err)
        return dict.fromkeys(TRANSCRIPT_KEYS)


#: Per source, the analysis audio (``audio16k.wav``) the run's analysis read: a hash of its
#: samples, its frame count and which reader made it (``audio16k-clock.json``); None: unknown.
AUDIO_KEYS = ("audio16k_pcm_sha256", "audio16k_frames", "audio16k_reader")
AUDIO_FILE = "audio16k.wav"
AUDIO_RECORD = "audio16k-clock.json"  # cutpoint.sound.MIX_RECORD
AUDIO_CHUNK = 1 << 16  # frames read at a time


def _wav_frames(wav: Path, digest: Any) -> int:
    """Feed ``digest`` the format (channels, sample width, rate) and the PCM frames of ``wav``,
    in chunks; returns its frame count. The file's other chunks (ffmpeg writes a LIST chunk) do
    not count.

    Raises:
        OSError, EOFError, wave.Error: The file is missing, cut short or not a PCM WAV.
    """
    with wave.open(str(wav), "rb") as w:
        params = (w.getnchannels(), w.getsampwidth(), w.getframerate())
        digest.update(json.dumps(params).encode("ascii"))
        frames = 0
        while chunk := w.readframes(AUDIO_CHUNK):
            digest.update(chunk)
            frames += len(chunk) // (params[0] * params[1])
        return frames


def _audio_reader(folder: Path) -> str | None:
    """Which reader made the WAV in ``folder``, as its record says: ``sound files`` (a record
    with ``"sound"``, which only a WAV made from them gets, before #2100 without ``"mix"``) or
    ``ffmpeg`` (any other record); None without a readable one (a cache from before it)."""
    record = source_cache.load_json(folder / AUDIO_RECORD)
    if not isinstance(record, dict):
        return None
    return "sound files" if "sound" in record else "ffmpeg"


def audio_record(variant: Variant, source: Source, cache: Path) -> dict[str, Any]:
    """The :data:`AUDIO_KEYS` of one run, from its cache: per video of ``source`` (in order),
    every part of it (:func:`_part_folders`), the format and PCM frames of its ``audio16k.wav``
    in one sha256 (the video's index and the part's offset in between, so the parts' order and
    split count). A video of one part without a WAV (no audio) is left out; a part of a
    recovered video (one of several) without one, or any unreadable one, makes the hash and
    the frame count None. The reader is the readers of the parts in order of first use, joined
    by `` + ``; None when a part's record is missing."""
    out: dict[str, Any] = dict.fromkeys(AUDIO_KEYS)
    digest = hashlib.sha256()
    frames, readers, notes = 0, [], []
    known, found, read_known = True, False, True
    for index, chain in enumerate(_part_folders(source, cache, "--recursive" in variant.args)):
        for offset, folder in chain:
            wav = folder / AUDIO_FILE
            if not wav.is_file():
                if offset or len(chain) > 1:  # a part of a recovered read has none
                    notes.append(f"no analysis audio in the part at {offset:g} s ({folder})")
                    known = False
                break
            digest.update(json.dumps([index, offset]).encode("ascii"))
            try:
                frames += _wav_frames(wav, digest)
            except (OSError, EOFError, wave.Error) as err:
                notes.append(f"{wav}: {err}")
                known = False
                break
            found = True
            reader = _audio_reader(folder)
            if reader is None:
                read_known = False
            elif reader not in readers:
                readers.append(reader)
        if not known:
            break
    if known and found:
        out["audio16k_pcm_sha256"] = digest.hexdigest()
        out["audio16k_frames"] = frames
        out["audio16k_reader"] = " + ".join(readers) if read_known else None
    elif known:
        notes.append("no cached analysis audio")
    if notes:
        logger.debug(
            "%s / %s: analysis audio hash is null: %s", variant.name, source.id, "; ".join(notes)
        )
    return out


def recorded_audio(variant: Variant, source: Source, cache: Path) -> dict[str, Any]:
    """:func:`audio_record`, never raising (as :func:`recorded_transcript`)."""
    try:
        return audio_record(variant, source, cache)
    except Exception as err:  # noqa: BLE001 - malformed files must not stop the bench
        logger.debug("%s / %s: analysis audio not recorded: %r", variant.name, source.id, err)
        return dict.fromkeys(AUDIO_KEYS)


def job_stamp(
    identity: dict[str, Any],
    variant: Variant,
    source: Source,
    cache: Path,
    seeded: dict[str, str] | None = None,
) -> dict[str, Any]:
    """What makes a run reusable: the cutpoint, its settings (the config file the run reads,
    the cache), the input and the hashes of the files seeded from the baseline's cache."""
    return {
        **({"reuse": seeded} if seeded else {}),
        "cutpoint": identity["cutpoint"],
        "version": identity["version"],
        "git": identity["git_src"],
        "edition": identity["edition"],
        "args": variant.args,
        "cache": str(cache),
        "config_sha256": file_sha256(paths.config_file()),
        "inputs": input_fingerprint(source.input),
    }


def analyze_argv(variant: Variant, source: Source, project: Path) -> list[str]:
    return [
        *variant.command(),
        "analyze",
        str(source.input),
        "--style",
        "auto",
        "--out",
        str(project),
        "--json",
        *variant.args,
    ]


def bench_env(bench: Path, home: Path | None = None, cache: Path | None = None) -> dict[str, str]:
    """The variables every run gets: a bench home, the shared bench cache (a variant's own
    ``cache`` replaces it per run), and the user's models folder (as resolved before the home
    changes) unless one is set."""
    out = {
        "CUTPOINT_HOME": str((home or bench / "home").resolve()),
        "CUTPOINT_CACHE_DIR": str((cache or bench / "cache").resolve()),
    }
    if not os.environ.get("CUTPOINT_MODELS_DIR"):
        out["CUTPOINT_MODELS_DIR"] = str(paths.models_dir())
    return out


def run_job(
    variant: Variant,
    source: Source,
    project: Path,
    identity: dict[str, Any],
    *,
    cache: Path,
    rerun: bool,
    interval: float,
    ollama_url: str | None,
    seeded: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Analyze one source for one variant with ``cache`` as its cache (or reuse the matching
    earlier run). A command that cannot start is a failed job; a Ctrl+C (or any other
    exception) stops analyze (:func:`stop_analyze`) and is raised again."""
    stamp_path = project.with_name(project.name + STAMP_SUFFIX)
    stamp = job_stamp(identity, variant, source, cache, seeded)
    if not rerun and (project / "highlights.json").is_file():
        with contextlib.suppress(OSError, ValueError):
            if json.loads(stamp_path.read_text(encoding="utf-8")) == stamp:
                logger.info("%s / %s: reusing %s", variant.name, source.id, project)
                return {"status": "reused", "project": str(project), "samples": None}
    argv = analyze_argv(variant, source, project)
    project.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(FileNotFoundError):
        stamp_path.unlink()  # a stale stamp must not survive a failed run
    logger.info("%s / %s: %s", variant.name, source.id, shlex.join(argv))
    env = {**os.environ, "CUTPOINT_CACHE_DIR": str(cache)}
    t0 = time.monotonic()
    with Sampler(interval, ollama_url) as sampler:
        try:
            proc = subprocess.Popen(
                argv,
                env=env,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as err:
            logger.error("%s / %s: cannot start %s: %s", variant.name, source.id, argv[0], err)
            return {
                "status": "failed",
                "project": str(project),
                "returncode": None,
                "seconds": 0.0,
                # the error's text names a path: the results file and the report get its type
                "error": {"code": "start_failed", "message": f"could not start ({_err_kind(err)})"},
                "warnings": [],
                "samples": None,
            }
        try:
            stdout, _ = proc.communicate()
        except BaseException as err:
            stop_analyze(proc, err)
            raise
    seconds = round(time.monotonic() - t0, 1)
    envelope = parse_envelope(stdout)
    told = envelope.get("error") or None  # the CLI's own error: its message may hold a path
    ok = proc.returncode == 0 and (project / "highlights.json").is_file()
    out = {
        "status": "ok" if ok else "failed",
        "project": str(project),
        "returncode": proc.returncode,
        "seconds": seconds,
        # the results file and the report keep the error's code only; the message goes to the log
        "error": {"code": told.get("code")} if isinstance(told, dict) else None,
        "warnings": sorted(
            {
                w["code"]
                for w in envelope.get("warnings") or []
                if isinstance(w, dict) and w.get("code")
            }
        ),
        "samples": sampler.result(),
    }
    if ok:
        stamp_path.write_text(json.dumps(stamp, indent=2) + "\n", encoding="utf-8")
    else:
        logger.error(
            "%s / %s: analyze failed (exit %s)%s",
            variant.name,
            source.id,
            proc.returncode,
            f": {told}" if told else "",
        )
    return out


def stop_analyze(proc: subprocess.Popen[str], err: BaseException) -> None:
    """Let a stopped analyze clean up (its lock, ``progress.json``, its own ffmpeg): after a
    Ctrl+C or Ctrl+Break the child got the same signal, so it is waited for; after a SIGTERM to
    the bench (:class:`StopRequested`) or anything else it is asked to stop (terminate: SIGTERM,
    which ``cutpoint`` handles like Ctrl+C). If it is still running after :data:`STOP_S` it is
    killed. A second interrupt during the wait kills it at once."""
    try:
        if not isinstance(err, KeyboardInterrupt) or isinstance(err, StopRequested):
            proc.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(STOP_S)
    finally:
        if proc.poll() is None:
            proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(STOP_S)


def parse_envelope(stdout: str | None) -> dict[str, Any]:
    """The ``--json`` envelope (the last stdout line); {} when there is none."""
    lines = (stdout or "").strip().splitlines()
    try:
        data = json.loads(lines[-1]) if lines else {}
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


# -- scoring -----------------------------------------------------------------------------------


def score_detection(source: Source, hl: dict[str, Any]) -> dict[str, Any] | None:
    """The project's ``detection`` record against the labelled category; None without one."""
    det = hl.get("detection")
    if not isinstance(det, dict) or det.get("category") is None:
        return None
    ambiguous = bool(det.get("ambiguous"))
    right = det["category"] == source.category or det["category"] in source.also
    verdict = "ambiguous" if ambiguous else "right" if right else "sure_wrong"
    return {
        "category": det["category"],
        "ambiguous": ambiguous,
        "verdict": verdict,
        "style": det.get("style"),
        "fallback": det.get("fallback"),
        "decided_by": det.get("decided_by"),
        "reason": det.get("reason"),
        "sources": det.get("sources"),
    }


def _length(spans: Sequence[tuple[float, float]]) -> float:
    return sum((b - a for a, b in spans), 0.0)


def _subtract(
    spans: Sequence[tuple[float, float]], cut: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    """The parts of merged ``spans`` outside merged ``cut``."""
    out = []
    for a, b in spans:
        for c, d in cut:
            if d <= a or c >= b:
                continue
            if c > a:
                out.append((a, c))
            a = max(a, d)
        if a < b:
            out.append((a, b))
    return out


def _listed(spans: Sequence[tuple[float, float]]) -> list[list[float]]:
    return [[round(a, 2), round(b, 2)] for a, b in spans if b - a >= MENU_SPAN_MIN_S]


def score_menus(
    detected: Sequence[tuple[float, float]],
    labels: Sequence[dict[str, Any]],
    tolerance: float = MENU_TOLERANCE_S,
) -> dict[str, Any]:
    """Menu time of the detector (``detected``: its menu spans) against the menu-time
    ``labels`` (:func:`load_menu_file`), in seconds. With D the detected time, M the menu labels
    and N the neutral ones: ``menu_tp_s`` = |D and M|, ``menu_fp_s`` = |D outside M and N, each
    label widened by ``tolerance``|, ``menu_fn_s`` = |M narrowed by ``tolerance``, outside D|,
    ``menu_precision`` = tp / (tp + fp) and ``menu_recall`` = 1 - fn / |M narrowed by
    ``tolerance``|, the same base as fn (None when they divide by 0), with the false (``fp_spans``) and missed (``fn_spans``) spans of
    :data:`MENU_SPAN_MIN_S` or longer. ``menu_short_missed`` counts the menu labels of
    2 * ``tolerance`` or less (they have no narrowed span, so recall does not see them) that no
    detected span overlaps."""
    d = merge(detected)
    menu = merge((s["start"], s["end"]) for s in labels if s["menu"])
    every = merge((s["start"], s["end"]) for s in labels)
    wide = merge((a - tolerance, b + tolerance) for a, b in every)
    narrow = [(a + tolerance, b - tolerance) for a, b in menu if b - a > 2 * tolerance]
    short = [(a, b) for a, b in menu if b - a <= 2 * tolerance]
    short_missed = sum(not any(c < b and e > a for c, e in d) for a, b in short)
    fp, fn = _subtract(d, wide), _subtract(narrow, d)
    menu_s = _length(menu)
    narrow_s = _length(narrow)
    tp_s, fp_s, fn_s = _length(d) - _length(_subtract(d, menu)), _length(fp), _length(fn)
    return {
        "menu_s": round(menu_s, 2),
        "menu_narrow_s": round(narrow_s, 2),
        "neutral_s": round(_length(every) - menu_s, 2),
        "detected_s": round(_length(d), 2),
        "menu_tp_s": round(tp_s, 2),
        "menu_fp_s": round(fp_s, 2),
        "menu_fn_s": round(fn_s, 2),
        "menu_precision": tp_s / (tp_s + fp_s) if tp_s + fp_s > 0 else None,
        "menu_recall": 1 - fn_s / narrow_s if narrow_s > 0 else None,
        "menu_short_missed": short_missed,
        "tolerance_s": tolerance,
        "fp_spans": _listed(fp),
        "fn_spans": _listed(fn),
    }


def _err_kind(err: Exception) -> str:
    """An error's type and errno (``"FileNotFoundError, errno 2"``), never its text."""
    code = f", errno {err.errno}" if isinstance(err, OSError) and err.errno else ""
    return f"{type(err).__name__}{code}"


def _problem(what: str, err: Exception, how: str = "not readable") -> str:
    """A problem line for ``what`` (a prefix and the thing: ``"kills: events.json"``) from the
    error ``err`` of reading or scoring a project file: the error's type (and errno) only, as a
    project is the user's own (a ``--reuse`` folder) and an error's text holds its path or the
    file's content. A ``moment_eval.OwnText`` (a fixed text of the bench's or of moment_eval's)
    gives its message."""
    if isinstance(err, me.OwnText):
        return f"{what} {how} ({err})"
    return f"{what} {how} ({_err_kind(err)})"


def detected_menu_spans(project: Path) -> list[tuple[float, float]]:
    """The menu spans the OCR layer recorded in the project's ``events.json`` (``stats.ocr``,
    read with :func:`cutpoint.events.menu_spans.source_menu_spans`).

    Raises:
        Exception: No events.json, no OCR stats in it, or not one source (any error of a
        malformed file; the own checks are :class:`moment_eval.OwnText`).
    """
    ev = json.loads((project / "events.json").read_text(encoding="utf-8"))
    if not isinstance(ev, dict) or not (ev.get("stats") or {}).get("ocr"):
        raise me.OwnText("no OCR stats (stats.ocr): the HUD read did not run")
    if len(ev.get("sources") or []) != 1:
        raise me.OwnText("it must list one source for menu labels")
    return [(float(a), float(b)) for s in source_menu_spans(ev).values() for a, b in s]


def _file_name(path: Any) -> str:
    """The file name of a path of any system (a project made on Windows has ``\\``)."""
    return re.split(r"[\\/]", str(path))[-1]


def kill_events(project: Path, videos: Collection[str] | None) -> dict[str, Any]:
    """The kills of the project's ``events.json`` (``type`` ``kill``; a ``multikill`` is no
    kill) of the source files named one of ``videos`` (None: every source), without names: each
    ``{"t", "credited", "popup", "replay"}`` in time order. ``credited`` is the player's kill
    (``player_kill``, never on a replay kill), ``popup`` a credit the player's popup gave
    (``credit`` or ``entry`` ``"popup"``). Also its replay markers that count as replays
    (:func:`cutpoint.events.tracker.replay_spans`), a list of spans per source, and whether
    the run had player tags (``settings.ocr.tags``; None without OCR settings), never the tags.

    Raises:
        Exception: No events.json, or not one (any error of a malformed file).
    """
    ev = json.loads((project / "events.json").read_text(encoding="utf-8"))
    if not isinstance(ev, dict) or not isinstance(ev.get("events"), list):
        raise me.OwnText("no events list")
    events = [e for e in ev["events"] if videos is None or _file_name(e.get("source")) in videos]
    kills = []
    for e in events:
        if e.get("type") != "kill":
            continue
        d = e.get("details") or {}
        replay = bool(d.get("replay"))
        kills.append(
            {
                "t": float(e["start"]),
                "credited": bool(d.get("player_kill")) and not replay,
                "popup": "popup" in (d.get("credit"), d.get("entry")),
                "replay": replay,
            }
        )
    markers: dict[str, list[dict[str, Any]]] = {}  # per source: each has a timeline of its own
    for e in events:
        if e.get("type") == "replay":
            markers.setdefault(str(e.get("source")), []).append(
                {
                    "type": "replay",
                    "t": e["start"],
                    "end": e["end"],
                    "sightings": (e.get("details") or {}).get("sightings", 1),
                }
            )
    ocr = (ev.get("settings") or {}).get("ocr")
    return {
        "kills": sorted(kills, key=lambda k: k["t"]),
        "replay_spans": [replay_spans(m) for m in markers.values()],
        "tags_set": bool(ocr.get("tags")) if isinstance(ocr, dict) else None,
    }


def match_times(a: Sequence[float], b: Sequence[float], tolerance: float) -> list[tuple[int, int]]:
    """The most one-to-one pairs ``(i, j)`` of the sorted times ``a`` and ``b`` that are at most
    ``tolerance`` apart (in time order: the earlier of two unmatched times that cannot pair is
    passed over)."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tolerance:
            out.append((i, j))
            i, j = i + 1, j + 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def _kill_ratios(lab: dict[str, Any]) -> dict[str, Any]:
    """The shares of the kill label counts ``lab`` (None when they divide by 0)."""
    return lab | {
        "credit_recall": _ratio(lab["credit_hits"], lab["live_labels"]),
        "credit_precision": _ratio(lab["credited_covered_hits"], lab["credited_covered"]),
        "replay_marked": _ratio(lab["replay_hits"], lab["replay_labels"]),
    }


def score_kills(
    found: dict[str, Any], labels: dict[str, Any] | None, tolerance: float = KILL_TOLERANCE_S
) -> dict[str, Any]:
    """Kill counts of :func:`kill_events` ``found``: ``kills_read`` (not replays),
    ``credited`` (``credited_popup`` of them by the popup, ``credited_tags`` the rest),
    ``replay_kills``, ``replay_spans`` and ``replay_s`` (the replay markers, and their seconds
    merged per source),
    ``tags_set``. With kill ``labels`` (:func:`load_kill_file`), ``labels`` holds the counts
    of :data:`KILL_LABEL_COUNTS` and their shares: ``credit_recall`` = live labels matched to a
    credited kill / live labels; ``credit_precision`` = credited kills inside ``covered``
    matched to a live label / credited kills inside ``covered``; ``replay_marked`` = replay
    labels matched to a replay kill / replay labels; ``replay_credited`` = replay labels
    matched to a credited kill no live label took (should be 0). Matches are one to one
    within ``tolerance`` (:func:`match_times`)."""
    kills = found["kills"]
    credited = [k for k in kills if k["credited"]]
    replays = [k for k in kills if k["replay"]]
    out: dict[str, Any] = {
        "kills_read": len(kills) - len(replays),
        "credited": len(credited),
        "credited_tags": sum(not k["popup"] for k in credited),
        "credited_popup": sum(k["popup"] for k in credited),
        "replay_kills": len(replays),
        "replay_spans": sum(len(s) for s in found["replay_spans"]),
        "replay_s": round(sum(_length(merge(s)) for s in found["replay_spans"]), 2),
        "tags_set": found["tags_set"],
        "tolerance_s": tolerance,
        "labels": None,
    }
    if labels is None:
        return out
    live = [k["t"] for k in labels["kills"] if not k["replay"]]
    again = [k["t"] for k in labels["kills"] if k["replay"]]
    times = [k["t"] for k in credited]
    hits = match_times(live, times, tolerance)
    taken = {j for _, j in hits}
    # precision matches on its own: the recall matching may take a kill just outside
    # ``covered`` and leave the one inside unmatched
    inside = [t for t in times if any(a <= t <= b for a, b in labels["covered"])]
    rest = [t for j, t in enumerate(times) if j not in taken]
    out["labels"] = _kill_ratios(
        {
            "live_labels": len(live),
            "credit_hits": len(hits),
            "credited_covered": len(inside),
            "credited_covered_hits": len(match_times(live, inside, tolerance)),
            "replay_labels": len(again),
            "replay_hits": len(match_times(again, [k["t"] for k in replays], tolerance)),
            "replay_credited": len(match_times(again, rest, tolerance)),
        }
    )
    return out


def score_source(
    source: Source,
    project: Path,
    runs: int,
    seed: int,
    min_overlap: float,
    kill_tolerance: float = KILL_TOLERANCE_S,
) -> dict[str, Any]:
    """Detection, (with labels) ranking, (with menu labels) menu time and (in a ``gameplay-*``
    bucket or with kill labels) kill credit of one analyzed project. Without kill labels a
    project without a readable events.json gets ``kills`` None and no problem line; with them
    the problem lines name the error's type (and errno) only (:func:`_problem`): no content of
    a file, no path."""
    out: dict[str, Any] = {"detection": None, "ranking": None, "errors": []}
    if source.menus is not None:
        out["menus"] = None
        spans = None
        try:
            spans = detected_menu_spans(project)
        except Exception as err:  # noqa: BLE001 - report only: a malformed file must not stop the bench
            out["errors"].append(_problem("menus: events.json", err))
        if spans is not None:
            out["menus"] = score_menus(spans, source.menus)
    if source.kills is not None or source.bucket.startswith("gameplay-"):
        out["kills"] = None
        # events.json names a linked input's target (analyze resolves links); a --reuse project
        # may have been made from the input's own name
        videos = (
            {source.input.name, Path(os.path.realpath(source.input)).name}
            if source.input.is_file()
            else None
        )
        found = None
        try:
            found = kill_events(project, videos)
        except Exception as err:  # noqa: BLE001 - report only: a malformed file must not stop the bench
            if source.kills is not None:
                out["errors"].append(_problem("kills: events.json", err))
        if found is not None:
            out["kills"] = score_kills(found, source.kills, kill_tolerance)
    if source.ui_labels is not None:  # labels from the user's edits: reported only, never gated
        out["ranking_ui"] = None
        try:
            out["ranking_ui"] = me.evaluate_video(
                project, source.ui_labels, runs, seed, min_overlap, None
            )
        except Exception as err:  # report only: it must not stop the bench
            if not isinstance(err, me.OwnText):  # the traceback goes to the log only
                logger.warning("%s: ranking_ui not scored", source.id, exc_info=True)
            out["errors"].append(  # as ranking: below
                f"ranking_ui: {err}"
                if isinstance(err, me.OwnText)
                else _problem("ranking_ui:", err, "could not be scored")
            )
    try:
        hl = json.loads((project / "highlights.json").read_text(encoding="utf-8"))
        if not isinstance(hl, dict):
            raise me.OwnText("not a JSON object")
    except (OSError, ValueError) as err:
        out["errors"].append(_problem("highlights.json:", err))
        return out
    out["detection"] = score_detection(source, hl)
    if out["detection"] is None:
        out["errors"].append("highlights.json has no detection record")
    if source.labels is not None:
        try:
            out["ranking"] = me.evaluate_video(
                project, source.labels, runs, seed, min_overlap, None
            )
        except Exception as err:  # report only, as ranking_ui: a malformed file
            if not isinstance(err, me.OwnText):  # the traceback goes to the log only
                logger.warning("%s: ranking not scored", source.id, exc_info=True)
            out["errors"].append(
                f"ranking: {err}"
                if isinstance(err, me.OwnText)
                else _problem("ranking:", err, "could not be scored")
            )
    return out


def source_entry(source: Source) -> dict[str, Any]:
    return {
        "id": source.id,
        "input": str(source.input),
        "category": source.category,
        "bucket": source.bucket,
        "holdout": source.holdout,
        "labels": str(source.labels_path) if source.labels_path else None,
        "labels_sha256": file_sha256(source.labels_path) if source.labels_path else None,
        **({"also": list(source.also)} if source.also else {}),  # none: as before the key
        **(
            {"menus": str(source.menus_path), "menus_sha256": file_sha256(source.menus_path)}
            if source.menus_path
            else {}
        ),
        **(
            {"kills": str(source.kills_path), "kills_sha256": file_sha256(source.kills_path)}
            if source.kills_path
            else {}
        ),
        **(
            {"ui_labels": str(source.ui_labels_path), "ui_labels_sha256": source.ui_labels_sha256}
            if source.ui_labels is not None
            else {}
        ),
    }


def detection_summary(sources: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per bucket (and ``all``): right, ambiguous and sure-wrong counts and rates, the
    confusion (detected category -> sure, ambiguous) and the sources without a detection."""
    out: dict[str, dict[str, Any]] = {}
    for s in sources:
        for key in (s["bucket"], ALL):
            b = out.setdefault(
                key,
                {
                    "sources": 0,
                    "right": 0,
                    "ambiguous": 0,
                    "sure_wrong": [],
                    "missing": [],
                    "confusion": {},
                },
            )
            d = s.get("detection")
            if d is None:
                b["missing"].append(s["id"])
                continue
            b["sources"] += 1
            cell = b["confusion"].setdefault(d["category"], {"sure": 0, "ambiguous": 0})
            cell["ambiguous" if d["ambiguous"] else "sure"] += 1
            if d["verdict"] == "right":
                b["right"] += 1
            elif d["verdict"] == "ambiguous":
                b["ambiguous"] += 1
            else:
                b["sure_wrong"].append(s["id"])
    for b in out.values():
        n = b["sources"]
        b["accuracy"] = b["right"] / n if n else None
        b["ambiguous_rate"] = b["ambiguous"] / n if n else None
    return out


def _kind(metric: str) -> str:
    return "reference" if metric.startswith("ref") else metric.split("_")[0]


def ranking_summary(
    sources: Sequence[dict[str, Any]], which: str = "ranking"
) -> dict[str, dict[str, Any]]:
    """Per bucket (and ``all``): each metric summed over the labelled videos, the labels it is
    out of, how many videos beat the random control and in how many that cannot be judged
    (:func:`moment_eval.noise_verdict`, from the stored fields, so older files agree). ``which``
    is the ranking read: ``ranking`` (hand labels) or ``ranking_ui`` (labels from edits)."""
    out: dict[str, dict[str, Any]] = {}
    for s in sources:
        r = s.get(which)
        if r is None:
            continue
        for key in (s["bucket"], ALL):
            b = out.setdefault(key, {"videos": 0, "metrics": {}})
            b["videos"] += 1
            for name in RANK_METRICS:
                m = r["metrics"].get(name)
                if m is None:
                    continue
                agg = b["metrics"].setdefault(
                    name, {"value": 0.0, "of": 0, "videos": 0, "beats_noise": 0, "unjudged": 0}
                )
                agg["value"] += m["value"]
                agg["of"] += r["labels"][_kind(name)]
                agg["videos"] += 1
                agg["beats_noise"] += bool(m["beats_noise"])
                p95 = m.get("control_p95")
                agg["unjudged"] += (
                    p95 is not None and me.noise_verdict(name, m["value"], p95, r["labels"]) is None
                )
    return out


def _has_edit(ranking: dict[str, Any]) -> bool:
    return all(isinstance(ranking.get(key), dict) for key in EDITS)


def edit_summary(
    sources: Sequence[dict[str, Any]], unknown: Collection[str] = ()
) -> dict[str, dict[str, Any]]:
    """Per bucket (and ``all``), for each of :data:`EDITS`: the keeps, skips and references the
    labelled videos' edits contain (of their totals), their clips and seconds, summed from the
    fields moment_eval stores. A labelled video whose ranking has no edits (a results file from
    before them) or whose id is in ``unknown`` is left out of the sums and counted in
    ``unknown``."""
    out: dict[str, dict[str, Any]] = {}
    for s in sources:
        r = s.get("ranking")
        if r is None:
            continue
        known = s["id"] not in unknown and _has_edit(r)
        for key in (s["bucket"], ALL):
            b = out.setdefault(
                key,
                {
                    "videos": 0,
                    "unknown": 0,
                    **{
                        name: {
                            "clips": 0,
                            "seconds": 0.0,
                            **{k: {"contained": 0, "total": 0} for k in EDIT_KINDS},
                        }
                        for name in EDITS
                    },
                },
            )
            if not known:
                b["unknown"] += 1
                continue
            b["videos"] += 1
            for name in EDITS:
                e, agg = r[name], b[name]
                agg["clips"] += e["clips"]
                agg["seconds"] = round(agg["seconds"] + e["seconds"], 1)
                for k in EDIT_KINDS:
                    agg[k]["contained"] += len(e[k]["contained"])
                    agg[k]["total"] += e[k]["total"]
    return out


def edit_delta(pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """:func:`edit_summary` of A and B over the sources both ranked; one without the edits in
    either run is left out of both (counted in ``unknown``)."""
    ranked = [(x, y) for x, y in pairs if x.get("ranking") and y.get("ranking")]
    unknown = {
        y["id"] for x, y in ranked if not (_has_edit(x["ranking"]) and _has_edit(y["ranking"]))
    }
    return {
        "a": edit_summary([x for x, _ in ranked], unknown),
        "b": edit_summary([y for _, y in ranked], unknown),
    }


def menu_summary(sources: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per bucket (and ``all``): the menu seconds of the sources with menu labels summed, and
    precision and recall of the sums (as :func:`score_menus`). ``menu_short_missed`` is the sum,
    or None when a source has no count (a results file from before it)."""
    out: dict[str, dict[str, Any]] = {}
    for s in sources:
        m = s.get("menus")
        if m is None:
            continue
        for key in (s["bucket"], ALL):
            b = out.setdefault(
                key,
                {
                    "sources": 0,
                    "menu_s": 0.0,
                    "menu_narrow_s": 0.0,
                    **dict.fromkeys(MENU_METRICS, 0.0),
                    "menu_short_missed": 0,
                },
            )
            b["sources"] += 1
            for name in ("menu_s", *MENU_METRICS):
                b[name] = round(b[name] + m[name], 2)
            # results files from before menu_narrow_s have only menu_s
            b["menu_narrow_s"] = round(b["menu_narrow_s"] + m.get("menu_narrow_s", m["menu_s"]), 2)
            # ... and those from before menu_short_missed have no count: unknown, not 0
            short = m.get("menu_short_missed")
            if short is None or b["menu_short_missed"] is None:
                b["menu_short_missed"] = None
            else:
                b["menu_short_missed"] += short
    for b in out.values():
        tp, fp = b["menu_tp_s"], b["menu_fp_s"]
        b["menu_precision"] = tp / (tp + fp) if tp + fp > 0 else None
        narrow = b["menu_narrow_s"]
        b["menu_recall"] = 1 - b["menu_fn_s"] / narrow if narrow > 0 else None
    return out


def kill_summary(sources: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per bucket (and ``all``): the kill counts of the sources with kills summed (as
    :func:`score_kills`), how many had player tags set, and over those with kill labels
    (``labelled``) the label counts summed and the shares of the sums (``labels`` None
    without one)."""
    out: dict[str, dict[str, Any]] = {}
    for s in sources:
        k = s.get("kills")
        if k is None:
            continue
        for key in (s["bucket"], ALL):
            b = out.setdefault(
                key,
                {
                    "sources": 0,
                    "tags_set": 0,
                    **dict.fromkeys(KILL_METRICS, 0),
                    "replay_s": 0.0,
                    "labelled": 0,
                    "labels": None,
                },
            )
            b["sources"] += 1
            b["tags_set"] += bool(k["tags_set"])
            for name in KILL_METRICS:
                b[name] += k[name]
            b["replay_s"] = round(b["replay_s"] + k["replay_s"], 2)
            if k["labels"] is not None:
                b["labelled"] += 1
                lab = b["labels"] or dict.fromkeys(KILL_LABEL_COUNTS, 0)
                b["labels"] = {n: lab[n] + k["labels"][n] for n in KILL_LABEL_COUNTS}
    for b in out.values():
        if b["labels"] is not None:
            b["labels"] = _kill_ratios(b["labels"])
    return out


def _split_summary(sources: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out = {"detection": detection_summary(sources), "ranking": ranking_summary(sources)}
    menus = menu_summary(sources)
    kills = kill_summary(sources)
    ui = ranking_summary(sources, "ranking_ui")
    out |= {"menus": menus} if menus else {}
    return out | ({"kills": kills} if kills else {}) | ({"ranking_ui": ui} if ui else {})


def summarize(sources: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Detection, ranking and (with menu labels) menu summaries of the tune split, and of the
    holdout when present."""
    tune = [s for s in sources if not s["holdout"]]
    held = [s for s in sources if s["holdout"]]
    out = {"tune": _split_summary(tune)}
    if held:
        out["holdout"] = _split_summary(held)
    return out


# -- compare and gate --------------------------------------------------------------------------


@dataclass
class GateRules:
    ambiguous_pp: float = 5.0  # a bucket's ambiguous rate may rise this many points
    keep_drop: float = 1.0  # a bucket's keep_top20 / keep_30 / ref_30 may drop this many ...
    keep_drop_share: float = 0.10  # ... or this share of the baseline, whichever is more
    skip_rise: float = 1.0  # skip_top20 may rise this many ranges
    menu_fp_rise: float = 5.0  # menu_fp_s may rise this many seconds ...
    menu_fp_rise_share: float = 0.10  # ... or this share of the baseline, whichever is more
    menu_recall_drop: float = 0.05  # menu_recall may drop this much
    all_keep_drop: float = 1.0  # as keep_drop, for the sum over all buckets ...
    all_keep_drop_share: float = 0.10  # ... and keep_drop_share
    all_skip_rise: float = 1.0  # as skip_rise, for the sum over all buckets
    source_drop: float = 2.0  # one source's keep_30 / ref_30 may drop this many ...
    source_drop_share: float = 0.25  # ... or this share of its baseline, whichever is more
    accept_relabel: bool = False  # a source labelled differently in B is left out, not a FAIL
    paired_min_videos: int = 6  # the paired test judges with at least this many videos ...
    paired_min_keeps: int = 3  # ... that each have at least this many keep ranges ...
    paired_min_skips: int = 3  # ... and this many skip ranges
    paired_harm_margin: float = 0.03  # FAIL when the paired interval's low end is below -this
    paired_block_videos: int = 32  # ... with this many videos or more; below, a warning
    paired_gain: float = 0.05  # with claim_gain: the mean delta AUC must be at least this ...
    paired_alpha: float = 0.05  # ... with a sign-flip p below this
    paired_category_videos: int = 3  # a category with fewer videos cannot fail a claimed gain
    claim_gain: bool = False  # B claims a gain: the paired test must show it (else a FAIL)
    edit_keep_drop: float = 1.0  # the keeps the default edit contains may drop this many ...
    edit_keep_drop_share: float = 0.10  # ... or this share of the baseline, whichever is more
    edit_skip_rise: float = 1.0  # the skips it contains may rise this many


def compare_issues(a: dict[str, Any], b: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(warnings, refusals): settings that make the runs less comparable, and those that rule
    out the gate (deltas are still reported)."""
    warnings, refusals = [], []
    for key in ("kind", "schema"):
        if a.get(key) != b.get(key):
            refusals.append(f"{key} differs: {a.get(key)!r} -> {b.get(key)!r}")
    if a.get("edition") != b.get("edition"):
        refusals.append(
            f"edition differs: {a.get('edition')} -> {b.get('edition')}; compare lite against a "
            "lite baseline"
        )
    sa, sb = a.get("settings") or {}, b.get("settings") or {}
    if sa.get("min_overlap") != sb.get("min_overlap"):
        refusals.append(f"min_overlap differs: {sa.get('min_overlap')} -> {sb.get('min_overlap')}")
    for key in ("seed", "runs"):
        if sa.get(key) != sb.get(key):
            warnings.append(f"{key} differs: {sa.get(key)} -> {sb.get(key)} (beats noise shifts)")
    ta, tb = sa.get("kill_tolerance_s"), sb.get("kill_tolerance_s")
    if ta is not None and tb is not None and ta != tb:
        warnings.append(f"kill_tolerance_s differs: {ta} -> {tb} (kill labels are not compared)")
    return warnings, refusals


#: Per source, what must be the same in both runs for them to be compared. ``kills_sha256`` is
#: not one: kill labels that differ leave only the source's kill labels out (:func:`kill_delta`),
#: as kill credit never takes part in the gate.
LABEL_KEYS = ("category", "also", "bucket", "holdout", "labels_sha256", "menus_sha256")


def label_mismatches(a: dict[str, Any], b: dict[str, Any]) -> dict[str, list[str]]:
    """Per source in both runs, the :data:`LABEL_KEYS` that differ (labelled differently)."""
    by_id = {s["id"]: s for s in a["sources"]}
    out = {}
    for s in b["sources"]:
        o = by_id.get(s["id"])
        if o is not None:
            keys = [k for k in LABEL_KEYS if o.get(k) != s.get(k)]
            if keys:
                out[s["id"]] = keys
    return out


def _split_pairs(
    a: dict[str, Any], b: dict[str, Any], holdout: bool, skip: Sequence[str] = ()
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    by_id = {s["id"]: s for s in a["sources"]}
    return [
        (by_id[s["id"]], s)
        for s in b["sources"]
        if s["id"] in by_id and s["id"] not in skip and s["holdout"] == holdout
    ]


def _scored(s: dict[str, Any]) -> bool:
    return bool(s.get("detection") or s.get("ranking") or s.get("menus"))


def _dropped(
    a: dict[str, Any], b: dict[str, Any], holdout: bool, skip: Sequence[str] = ()
) -> list[str]:
    """Ids A scored that B does not list at all (a dropped source; a listed one that failed
    is in ``lost`` through its pair)."""
    in_b = {s["id"] for s in b["sources"]}
    return [
        s["id"]
        for s in a["sources"]
        if s["id"] not in in_b and s["id"] not in skip and s["holdout"] == holdout and _scored(s)
    ]


def ranking_not_compared(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]], holdout_pairs: Sequence[Any] = ()
) -> dict[str, Any]:
    """The hand-labelled sources of both runs (``pairs``, and the holdout's when it was viewed
    on both sides) that have no ranking to compare: A has none (B's may or may not). A source A
    ranked and B did not is in ``lost``, which fails the gate, so it is not listed twice.
    Information only: it never changes the verdict. ``labelled`` counts all the labelled pairs."""
    ids, labelled = [], 0
    for held, group in ((False, pairs), (True, holdout_pairs)):
        for x, y in group:
            if not (x.get("labels") and y.get("labels")):
                continue
            labelled += 1
            if not x.get("ranking"):
                ids.append(f"{y['id']} (holdout)" if held else y["id"])
    return {"ids": ids, "labelled": labelled}


def _covered(delta: dict[str, Any]) -> bool:
    """Whether any source was scored in both runs, for detection, ranking or menus."""
    return any(delta[k]["b"] for k in ("detection", "ranking", "menus"))


def kill_delta(pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """:func:`kill_summary` of A and B over the sources with kills in both. Their kill labels
    count only when both runs scored the same kill file (``kills_sha256``) with the same
    tolerance; the other sources with kill labels in either run are listed in ``relabelled``
    and counted without them. Reported only: never in the gate."""
    xs, ys, relabelled = [], [], []
    for x, y in pairs:
        kx, ky = x.get("kills"), y.get("kills")
        if not (kx and ky):
            continue
        same = (
            kx["labels"] is not None
            and ky["labels"] is not None
            and x.get("kills_sha256") == y.get("kills_sha256")
            and kx["tolerance_s"] == ky["tolerance_s"]
        )
        if not same:
            if kx["labels"] is not None or ky["labels"] is not None:
                relabelled.append(y["id"])
            x, y = x | {"kills": kx | {"labels": None}}, y | {"kills": ky | {"labels": None}}
        xs.append(x)
        ys.append(y)
    return {"a": kill_summary(xs), "b": kill_summary(ys), "relabelled": relabelled}


def ui_delta(pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """:func:`ranking_summary` of ``ranking_ui`` (labels from the user's edits) in A and B over
    the sources both ranked on the same keeps and skips (``ui_labels_sha256``); the sources
    whose hash differs (another export of their video's labels, or labels in one run only) are
    listed in ``relabelled``. Reported only: never in the gate."""
    xs, ys, relabelled = [], [], []
    for x, y in pairs:
        if x.get("ui_labels_sha256") != y.get("ui_labels_sha256"):
            relabelled.append(y["id"])
        elif x.get("ranking_ui") and y.get("ranking_ui"):
            xs.append(x)
            ys.append(y)
    return {
        "a": ranking_summary(xs, "ranking_ui"),
        "b": ranking_summary(ys, "ranking_ui"),
        "relabelled": relabelled,
    }


def split_delta(pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """Detection and ranking summaries of A and B over the sources both scored, per source
    changes, and the sources B lost."""
    det_pairs = [(x, y) for x, y in pairs if x.get("detection") and y.get("detection")]
    rank_pairs = [(x, y) for x, y in pairs if x.get("ranking") and y.get("ranking")]
    menu_pairs = [(x, y) for x, y in pairs if x.get("menus") and y.get("menus")]
    lost = [
        y["id"]
        for x, y in pairs
        if (x.get("detection") and not y.get("detection"))
        or (x.get("ranking") and not y.get("ranking"))
        or (x.get("menus") and not y.get("menus"))
    ]
    rows = []
    for x, y in pairs:
        row: dict[str, Any] = {"id": y["id"], "bucket": y["bucket"]}
        dx, dy = x.get("detection"), y.get("detection")
        if (dx and dx["category"], dx and dx["ambiguous"]) != (
            dy and dy["category"],
            dy and dy["ambiguous"],
        ):
            row["detection"] = {"old": _det_text(dx), "new": _det_text(dy)}
        rx, ry = x.get("ranking"), y.get("ranking")
        if rx and ry:
            deltas = {
                n: ry["metrics"][n]["value"] - rx["metrics"][n]["value"]
                for n in RANK_METRICS
                if n in rx["metrics"] and n in ry["metrics"]
            }
            deltas = {n: d for n, d in deltas.items() if d}
            if deltas:
                row["ranking"] = deltas
        mx, my = x.get("menus"), y.get("menus")
        if mx and my:
            deltas = {n: round(my[n] - mx[n], 2) for n in MENU_METRICS}
            deltas = {n: d for n, d in deltas.items() if d}
            if deltas:
                row["menus"] = deltas
        if len(row) > 2:
            rows.append(row)
    return {
        "detection": {
            "a": detection_summary([x for x, _ in det_pairs]),
            "b": detection_summary([y for _, y in det_pairs]),
        },
        "ranking": {
            "a": ranking_summary([x for x, _ in rank_pairs]),
            "b": ranking_summary([y for _, y in rank_pairs]),
        },
        "menus": {
            "a": menu_summary([x for x, _ in menu_pairs]),
            "b": menu_summary([y for _, y in menu_pairs]),
        },
        "edit": edit_delta(rank_pairs),
        "kills": kill_delta(pairs),
        "ranking_ui": ui_delta(pairs),
        "sources": rows,
        "lost": lost,
        "transcripts": transcript_identity(pairs),
    }


def _identical(x: dict[str, Any], y: dict[str, Any], key: str) -> str:
    """``same``, ``different``, ``old`` (a results file from before the key) or ``unknown`` (a
    run recorded no hash: no file in its cache, an unreadable one, a given folder)."""
    if key not in x or key not in y:
        return "old"
    if x[key] is None or y[key] is None:
        return "unknown"
    return "same" if x[key] == y[key] else "different"


def transcript_identity(pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """Per source in both runs, whether they scored the same transcript and dialogue reading
    and read the same analysis audio (:func:`_identical`), its word counts, whether each run
    reused the baseline's transcript and each run's analysis audio frames and reader."""
    return {
        "sources": [
            {
                "id": y["id"],
                "bucket": y["bucket"],
                "ranked": bool(x.get("ranking") and y.get("ranking")),
                "transcript": _identical(x, y, "transcript_sha256"),
                "words_text": _identical(x, y, "transcript_text_sha256"),
                "dialogue": _identical(x, y, "dialogue_sha256"),
                "words": [x.get("transcript_words"), y.get("transcript_words")],
                "reused": [x.get("transcript_reused"), y.get("transcript_reused")],
                "audio": _identical(x, y, "audio16k_pcm_sha256"),
                "frames": [x.get("audio16k_frames"), y.get("audio16k_frames")],
                "reader": [x.get("audio16k_reader"), y.get("audio16k_reader")],
            }
            for x, y in pairs
        ]
    }


NOISE_FIX = 'compare with `reuse: ["transcript", "dialogue"]` to remove it'


def transcript_notes(identity: dict[str, Any]) -> list[str]:
    """The note printed under a failed gate when labelled tune sources scored different
    transcripts (kept out of the gate's own record)."""
    ids = [r["id"] for r in identity["sources"] if r["ranked"] and r["transcript"] == "different"]
    if not ids:
        return []
    return [
        f"{len(ids)} labelled source(s) scored different transcripts ({', '.join(ids)}); these "
        'failures may be transcription noise; compare with reuse: ["transcript", "dialogue"]'
    ]


def transcript_warnings(identity: dict[str, Any], what: str, named: bool) -> list[str]:
    """The comparison's warnings for the ranked sources whose transcript (or, with the same
    transcript, dialogue reading) differs between the runs; ``named``: list their ids (never
    for a holdout that was not viewed). Never a gate failure."""
    ranked = [r for r in identity["sources"] if r["ranked"]]
    out = []
    tx = [r["id"] for r in ranked if r["transcript"] == "different"]
    dlg = [r["id"] for r in ranked if r["transcript"] == "same" and r["dialogue"] == "different"]
    for ids, text, noise in (
        (tx, "scored different transcripts of", "transcription noise"),
        (dlg, "used different dialogue readings, with the same transcript, of", "dialogue noise"),
    ):
        if ids:
            names = f" ({', '.join(ids)})" if named else ""
            out.append(
                f"the two runs {text} {len(ids)} labelled {what}source(s){names}: ranking "
                f"differences on them include {noise}; {NOISE_FIX}"
            )
    return out


def same_transcription(a: dict[str, Any], b: dict[str, Any]) -> bool | None:
    """Whether the two results files' variants transcribe alike: the same value (or none) of
    each :data:`TRANSCRIPTION_OPTIONS` in their ``variant.args``; None when either file does not
    record its args as a list of strings."""
    args = [(r.get("variant") or {}).get("args") for r in (a, b)]
    if not all(isinstance(x, list) and all(isinstance(v, str) for v in x) for x in args):
        return None
    return all(
        _option_value(args[0], o) == _option_value(args[1], o) for o in TRANSCRIPTION_OPTIONS
    )


AUDIO_REFUSAL = "the analysis audio differs on "  # what :func:`audio_refusal` starts with


def audio_refusal(identity: dict[str, Any]) -> str | None:
    """Why the gate is refused: the analysis audio differs on labelled tune sources and either
    run reused the transcript, which hides what the change does through speech recognition.
    Audio that is unknown, or a source without labels, does not refuse."""
    ids = [
        r["id"]
        for r in identity["sources"]
        if r["ranked"] and any(r["reused"]) and r.get("audio") == "different"
    ]
    if not ids:
        return None
    return (
        f"{AUDIO_REFUSAL}{len(ids)} labelled source(s) ({', '.join(ids)}) and "
        'the transcript was shared between the runs (the variant\'s "reuse" in the manifest), '
        "which hides what this change does through speech recognition: no verdict; remove "
        '"reuse" from that variant and run again (the transcript copied into its cache is '
        "removed), so each side has its own transcript, which is what users get"
    )


def audio_warnings(
    identity: dict[str, Any],
    what: str,
    named: bool,
    same_asr: bool | None,
    refused: bool = False,
) -> list[str]:
    """The comparison's warnings on the analysis audio of the ranked sources (``named``: as
    :func:`transcript_warnings`): audio that differs with a transcript reused on either side
    (the ranking did not see the change through speech recognition), audio that differs with
    each run's own, different transcript (the transcript follows the audio), and the same
    audio with two transcripts of the runs' own (speech recognition is not repeatable, #2084).
    The last two only when ``same_asr`` (:func:`same_transcription`): runs that transcribe
    differently on purpose (another ``--model`` or ``--language``, or unknown) give neither.
    Never a gate failure, but the first on the tune split refuses it (``refused``: the
    refusal says it, :func:`audio_refusal`). Rows from before the fields (``audio`` missing)
    give none."""
    ranked = [r for r in identity["sources"] if r["ranked"]]
    shared = [r for r in ranked if any(r["reused"])]
    own = [r for r in ranked if not any(r["reused"])] if same_asr else []
    cases = (
        (
            [r["id"] for r in shared if r.get("audio") == "different"],
            "the ranking was compared with a shared transcript, but this change alters the "
            "analysis audio of {n} labelled {what}source(s){names}: also run the comparison "
            "with each side's own transcript: users get that one",
        ),
        (
            [
                r["id"]
                for r in own
                if r.get("audio") == "different" and r["transcript"] == "different"
            ],
            "the analysis audio differs on {n} labelled {what}source(s){names}: the transcript "
            "differs because the analysis audio does, and ranking differences on them follow "
            "both",
        ),
        (
            [r["id"] for r in own if r.get("audio") == "same" and r["transcript"] == "different"],
            "the same analysis audio gave two transcripts of {n} labelled {what}source(s)"
            "{names}: speech recognition is not repeatable here, unless this change alters "
            "speech recognition",
        ),
    )
    out = []
    for i, (ids, text) in enumerate(cases):
        if ids and not (refused and i == 0):
            names = f" ({', '.join(ids)})" if named else ""
            out.append(text.format(n=len(ids), what=what, names=names))
    return out


def _det_text(d: dict[str, Any] | None) -> str:
    if d is None:
        return "none"
    return f"{d['category']}{'?' if d['ambiguous'] else ''}"


def gate(
    delta: dict[str, Any],
    rules: GateRules,
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
) -> list[str]:
    """The failed rules of the tune split (empty: pass); ``pairs`` are its (A, B) sources."""
    fails = [f"{sid}: scored in A, failed or unscored in B" for sid in delta["lost"]]
    da, db = delta["detection"]["a"], delta["detection"]["b"]
    old_wrong = set(da.get(ALL, {}).get("sure_wrong", []))
    fails += [
        f"{sid}: new sure-wrong detection"
        for sid in db.get(ALL, {}).get("sure_wrong", [])
        if sid not in old_wrong
    ]
    for bucket, bb in db.items():
        ba = da.get(bucket)
        if bucket == ALL or ba is None or bb["ambiguous_rate"] is None:
            continue
        rise = (bb["ambiguous_rate"] - (ba["ambiguous_rate"] or 0)) * 100
        if rise > rules.ambiguous_pp:
            fails.append(
                f"{bucket}: ambiguous rate up {rise:.1f} points (limit {rules.ambiguous_pp:g})"
            )
    ra, rb = delta["ranking"]["a"], delta["ranking"]["b"]
    for bucket, bb in rb.items():
        ba = ra.get(bucket)
        if ba is None:
            continue
        whole = bucket == ALL  # the sum over all buckets has limits of its own
        keep_drop = rules.all_keep_drop if whole else rules.keep_drop
        keep_share = rules.all_keep_drop_share if whole else rules.keep_drop_share
        skip_rise = rules.all_skip_rise if whole else rules.skip_rise
        ma, mb = ba["metrics"], bb["metrics"]
        for name in GATE_KEEPS:
            if name in ma and name in mb:
                drop = ma[name]["value"] - mb[name]["value"]
                allowed = max(keep_drop, keep_share * ma[name]["value"])
                if drop > allowed:
                    fails.append(f"{bucket}: {name} down {drop:g} (allowed {allowed:g})")
        if "skip_top20" in ma and "skip_top20" in mb:
            rise = mb["skip_top20"]["value"] - ma["skip_top20"]["value"]
            if rise > skip_rise:
                fails.append(f"{bucket}: skip_top20 up {rise:g} (allowed {skip_rise:g})")
    fails += _edit_gate(delta["edit"], rules, "edit")  # what plain ``clips`` exports
    return fails + _source_floor(pairs, rules) + _menu_gate(delta["menus"], rules)


def _source_floor(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]], rules: GateRules
) -> list[str]:
    """The sources both runs ranked whose :data:`SOURCE_KEEPS` fell by more than the larger of
    ``source_drop`` and ``source_drop_share`` of A's value (a bucket's sum can hide one source's
    collapse behind another's gain)."""
    fails = []
    for x, y in pairs:
        rx, ry = x.get("ranking"), y.get("ranking")
        if not (rx and ry):
            continue
        for name in SOURCE_KEEPS:
            mx, my = rx["metrics"].get(name), ry["metrics"].get(name)
            if mx is None or my is None:
                continue
            drop = mx["value"] - my["value"]
            allowed = max(rules.source_drop, rules.source_drop_share * mx["value"])
            if drop > allowed:
                fails.append(
                    f"{y['id']}: {name} down {drop:g} in this source, from {mx['value']:g} to "
                    f"{my['value']:g} (allowed {allowed:g})"
                )
    return fails


def _menu_gate(menus: dict[str, Any], rules: GateRules) -> list[str]:
    """The failed menu-time rules per bucket: false menu time up, menu recall down, more short
    menu labels missed."""
    fails = []
    for bucket, bb in menus["b"].items():
        ba = menus["a"].get(bucket)
        if bucket == ALL or ba is None:
            continue
        rise = bb["menu_fp_s"] - ba["menu_fp_s"]
        allowed = max(rules.menu_fp_rise, rules.menu_fp_rise_share * ba["menu_fp_s"])
        if rise > allowed:
            fails.append(f"{bucket}: menu_fp_s up {rise:.1f} s (allowed {allowed:.1f})")
        ra, rb = ba["menu_recall"], bb["menu_recall"]
        if ra is not None and rb is not None and ra - rb > rules.menu_recall_drop:
            fails.append(
                f"{bucket}: menu_recall down {ra - rb:.2f} (allowed {rules.menu_recall_drop:g})"
            )
        sa, sb = ba["menu_short_missed"], bb["menu_short_missed"]  # None: an older file
        if sa is not None and sb is not None and sb > sa:
            fails.append(
                f"{bucket}: menu_short_missed up {sb - sa}, from {sa} to {sb} (menu labels of "
                f"{2 * MENU_TOLERANCE_S:g} s or less that no detected span overlaps; allowed 0)"
            )
    return fails


def _edit_gate(edit: dict[str, Any], rules: GateRules, name: str) -> list[str]:
    """Per bucket and on ``all``, the ``name`` edit (of :data:`EDITS`) whose contained keeps
    fell by more than the larger of ``edit_keep_drop`` and ``edit_keep_drop_share`` of A's, or
    whose contained skips rose by more than ``edit_skip_rise``. A bucket with no source whose
    edits both runs stored is left out. ``edit`` fails the gate (:func:`gate`), and
    ``edit_highlights`` only warns (:func:`ranking_warnings`)."""
    gated = name == "edit"
    out = []
    for bucket, bb in edit["b"].items():
        ba = edit["a"].get(bucket)
        if ba is None or not bb["videos"]:
            continue
        ea, eb = ba[name], bb[name]
        keep_a, keep_b = ea["keep"]["contained"], eb["keep"]["contained"]
        allowed = max(rules.edit_keep_drop, rules.edit_keep_drop_share * keep_a)
        checks = [
            ("keep", "down", keep_a - keep_b, allowed),
            ("skip", "up", eb["skip"]["contained"] - ea["skip"]["contained"], rules.edit_skip_rise),
        ]
        for kind, word, worse, limit in checks:
            if worse > limit:
                a, b = ea[kind], eb[kind]
                note = "" if gated else "; does not fail the gate"
                out.append(
                    f"{bucket}: {name}_{kind} {word} {worse:g}, from {a['contained']}/{a['total']} "
                    f"to {b['contained']}/{b['total']} ({kind}s the {EDITS[name]} edit contains; "
                    f"allowed {limit:g}{note})"
                )
    return out


def ranking_warnings(delta: dict[str, Any], rules: GateRules) -> list[str]:
    """The :data:`WARN_KEEPS` and :data:`WARN_SKIPS` sums of the tune split that got worse by
    more than the gate's limits, with both values: they never fail the gate, as the baseline may
    be the odd one (#1502). Then the highlights edit's :func:`_edit_gate` lines."""
    out = []
    ra, rb = delta["ranking"]["a"], delta["ranking"]["b"]
    for bucket, bb in rb.items():
        ba = ra.get(bucket)
        if bucket == ALL or ba is None:
            continue
        for name in (*WARN_KEEPS, *WARN_SKIPS):
            ma, mb = ba["metrics"].get(name), bb["metrics"].get(name)
            if ma is None or mb is None:
                continue
            a, b = ma["value"], mb["value"]
            if name in WARN_KEEPS:
                worse, word = a - b, "down"
                allowed = max(rules.keep_drop, rules.keep_drop_share * a)
            else:
                worse, word, allowed = b - a, "up", rules.skip_rise
            if worse > allowed:
                out.append(
                    f"{bucket}: {name} {word} {worse:g}, from {a:g}/{ma['of']:g} in A to "
                    f"{b:g}/{mb['of']:g} in B (more than {allowed:g}; does not fail the gate)"
                )
    return out + _edit_gate(delta["edit"], rules, "edit_highlights")


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def paired_summary(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    rules: GateRules,
    seed: int | None = None,
) -> dict[str, Any]:
    """The paired A-vs-B test over the sources both runs ranked that have at least
    ``rules.paired_min_keeps`` keep and ``rules.paired_min_skips`` skip ranges: per video
    d = B's ``auc_keep_skip`` minus A's, its mean with a bootstrap interval
    (:func:`moment_eval.paired_bootstrap`) and a sign-flip p (:func:`moment_eval.sign_flip_p`),
    the per-video change in the ``keep_30`` share (hits / keeps), the mean d per category and
    the mean candidate length of each run. ``status``: ``no_field`` (a results file from before
    ``auc_keep_skip``), ``not_enough`` (fewer than ``rules.paired_min_videos`` such videos) or
    ``ok``."""
    seed = me.DEFAULT_SEED if seed is None else seed
    ranked = [(x["ranking"], y) for x, y in pairs if x.get("ranking") and y.get("ranking")]
    out: dict[str, Any] = {
        "claim_gain": rules.claim_gain,
        "min_videos": rules.paired_min_videos,
        "min_keeps": rules.paired_min_keeps,
        "min_skips": rules.paired_min_skips,
        "harm_margin": rules.paired_harm_margin,
        "block_videos": rules.paired_block_videos,
        "category_videos": rules.paired_category_videos,
        "gain": rules.paired_gain,
        "alpha": rules.paired_alpha,
        "ranked": len(ranked),
        "videos": [],
    }
    if any("auc_keep_skip" not in rx or "auc_keep_skip" not in y["ranking"] for rx, y in ranked):
        return out | {"status": "no_field"}
    for rx, y in ranked:
        ry = y["ranking"]
        keeps, skips = ry["labels"]["keep"], ry["labels"]["skip"]
        if keeps < rules.paired_min_keeps or skips < rules.paired_min_skips:
            continue
        out["videos"].append(
            {
                "id": y["id"],
                "category": y["category"],
                "graded": keeps + skips,
                "d": ry["auc_keep_skip"] - rx["auc_keep_skip"],
                "keep_30_share": (
                    ry["metrics"]["keep_30"]["value"] - rx["metrics"]["keep_30"]["value"]
                )
                / keeps,
                "length_a": rx.get("candidate_mean_s"),
                "length_b": ry.get("candidate_mean_s"),
            }
        )
    rows = out["videos"]
    d = [r["d"] for r in rows]
    cats: dict[str, list[float]] = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r["d"])
    lengths = {
        k: _mean([r[f"length_{k}"] for r in rows if r[f"length_{k}"] is not None]) for k in "ab"
    }
    return out | {
        "status": "ok" if len(rows) >= rules.paired_min_videos else "not_enough",
        "graded": sum(r["graded"] for r in rows),
        "auc": me.paired_bootstrap(d, me.PAIRED_RUNS, seed),
        "p": me.sign_flip_p(d, seed),
        "keep_30_share": me.paired_bootstrap(
            [r["keep_30_share"] for r in rows], me.PAIRED_RUNS, seed
        ),
        "categories": {
            c: {
                "videos": len(v),
                "mean": _mean(v),
                "judged": len(v) >= rules.paired_category_videos,
            }
            for c, v in sorted(cats.items())
        },
        "length_a": lengths["a"],
        "length_b": lengths["b"],
    }


def _paired_need(paired: dict[str, Any]) -> str:
    return (
        f"{len(paired['videos'])} videos with at least "
        f"{paired['min_keeps']} keeps and {paired['min_skips']} skips "
        f"({paired['min_videos']} are needed)"
    )


def paired_gate(paired: dict[str, Any], rules: GateRules) -> list[str]:
    """The failed paired rules. No-harm (every comparison with at least
    ``paired_block_videos`` videos; with fewer it is a warning in the report): the interval's low
    end is below ``-paired_harm_margin``. Claimed gain (``rules.claim_gain`` only): the mean is below
    ``paired_gain``, p is not below ``paired_alpha`` or the mean of a category with at least
    ``paired_category_videos`` videos is below the margin.
    Without enough labels, or with a results file from before ``auc_keep_skip``, the test gives
    no verdict: that fails a claimed gain only."""
    status, claim = paired["status"], rules.claim_gain
    if status == "no_field":
        return (
            [
                "paired test: the claimed gain cannot be checked: auc_keep_skip is not in this "
                "results file; re-run the bench"
            ]
            if claim
            else []
        )
    if status == "not_enough":
        return (
            [f"paired test: not enough labels to judge a claimed gain ({_paired_need(paired)})"]
            if claim
            else []
        )
    auc, margin = paired["auc"], rules.paired_harm_margin
    fails = []
    if auc["low"] < -margin and len(paired["videos"]) >= rules.paired_block_videos:
        fails.append(
            f"paired test: delta AUC interval [{auc['low']:+.3f}, {auc['high']:+.3f}] reaches "
            f"below -{margin:g} (no-harm is a non-inferiority test: B must show it is not worse "
            "by more than the margin, so an interval too wide to rule that out fails too)"
        )
    if claim:
        if auc["mean"] < rules.paired_gain:
            fails.append(
                f"paired test: claimed gain not shown: mean delta AUC {auc['mean']:+.3f} is "
                f"below {rules.paired_gain:g}"
            )
        if paired["p"] >= rules.paired_alpha:
            fails.append(
                f"paired test: claimed gain not shown: p={paired['p']:.3g} is not below "
                f"{rules.paired_alpha:g}"
            )
        fails += [
            f"paired test: claimed gain not shown: {cat} mean delta AUC {c['mean']:+.3f} is "
            f"below -{margin:g}"
            for cat, c in paired["categories"].items()
            if c["judged"] and c["mean"] < -margin
        ]
    return fails


def compare_results(
    a: dict[str, Any], b: dict[str, Any], rules: GateRules, holdout: bool = False
) -> dict[str, Any]:
    """B against A: deltas of the tune split (and with ``holdout`` of the holdout, when both
    runs viewed it), and the gate verdict of the tune split (``refused`` when the runs are not
    comparable). A source labelled differently in the two runs (:func:`label_mismatches`) is
    left out of both, with a warning; without ``holdout`` a source that is holdout in either run
    is left out silently, so no holdout id is named. A holdout flag that differs refuses the
    gate (without naming the source); a tune source A scored that was relabelled fails it
    unless ``rules.accept_relabel``."""
    warnings, refusals = compare_issues(a, b)
    skip = label_mismatches(a, b)
    held = {s["id"] for r in (a, b) for s in r["sources"] if s.get("holdout")}
    warnings += [
        f"{sid}: {', '.join(keys)} differ; left out of the comparison and the gate"
        for sid, keys in skip.items()
        if holdout or sid not in held
    ]
    if any("holdout" in keys for keys in skip.values()):
        refusals.append("a source's holdout flag differs between the runs")
    scored = {s["id"] for s in a["sources"] if _scored(s)}
    relabelled = [
        f"{sid}: {', '.join(keys)} differ between the runs; the source is left out, which fails "
        "the gate unless --accept-relabel is given"
        for sid, keys in skip.items()
        if sid in scored and sid not in held
    ]
    pairs = _split_pairs(a, b, False, list(skip))
    tune = split_delta(pairs)
    if tune["kills"]["relabelled"]:  # the tune split only: no holdout id is named
        warnings.append(
            "kill labels not compared (another kill file or tolerance): "
            + ", ".join(tune["kills"]["relabelled"])
        )
    if tune["ranking_ui"]["relabelled"]:  # the tune split only, as above
        warnings.append(
            "labels from your edits not compared (other keeps and skips, or in one run only): "
            + ", ".join(tune["ranking_ui"]["relabelled"])
        )
    tune["lost"] += _dropped(a, b, False, list(skip))
    out: dict[str, Any] = {
        "a": _run_name(a),
        "b": _run_name(b),
        "warnings": warnings,
        "refusals": refusals,
        "tune": tune,
        "paired": paired_summary(pairs, rules, (b.get("settings") or {}).get("seed")),
    }
    warnings += transcript_warnings(tune["transcripts"], "", True)
    same_asr = same_transcription(a, b)
    refusal = audio_refusal(tune["transcripts"])
    if refusal:
        refusals.append(refusal)
    warnings += audio_warnings(tune["transcripts"], "", True, same_asr, bool(refusal))
    viewed = holdout and a.get("holdout_viewed") and b.get("holdout_viewed")
    out["ranking_not_compared"] = ranking_not_compared(
        pairs, _split_pairs(a, b, True, list(skip)) if viewed else ()
    )
    if viewed:
        out["holdout"] = split_delta(_split_pairs(a, b, True, list(skip)))
        out["holdout"]["lost"] += _dropped(a, b, True, list(skip))
        warnings += transcript_warnings(out["holdout"]["transcripts"], "holdout ", True)
        warnings += audio_warnings(out["holdout"]["transcripts"], "holdout ", True, same_asr)
    else:  # counted only: no holdout id is named
        held_ids = transcript_identity(_split_pairs(a, b, True, list(skip)))
        warnings += transcript_warnings(held_ids, "holdout ", False)
        warnings += audio_warnings(held_ids, "holdout ", False, same_asr)
    if refusals:
        out["gate"] = {"verdict": "refused", "failures": []}
    else:
        warnings += ranking_warnings(tune, rules)
        fails = ([] if rules.accept_relabel else relabelled) + gate(tune, rules, pairs)
        fails += paired_gate(out["paired"], rules)
        if fails:
            out["gate"] = {"verdict": "fail", "failures": fails}
            out["transcript_notes"] = transcript_notes(tune["transcripts"])
        elif not _covered(tune):
            out["gate"] = {
                "verdict": "no_coverage",
                "failures": ["no source was scored in both runs: nothing was compared"],
            }
        else:
            out["gate"] = {"verdict": "pass", "failures": []}
    return out


def _run_name(r: dict[str, Any]) -> str:
    return f"{(r.get('variant') or {}).get('name', '?')} ({r.get('created', '?')})"


# -- report ------------------------------------------------------------------------------------


def _n(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v * 100:.0f}%"


def _detection_table(det: dict[str, Any]) -> list[str]:
    cats = list(CATEGORIES)
    lines = [
        "| bucket | sources | right | ambiguous | sure-wrong | accuracy | ambiguous rate | "
        + " | ".join(cats)
        + " | no detection |",
        "|---" * (8 + len(cats)) + "|",
    ]
    for bucket in [*[b for b in BUCKETS if b in det], ALL] if det else []:
        b = det[bucket]
        cells = []
        for c in cats:
            cell = b["confusion"].get(c, {"sure": 0, "ambiguous": 0})
            amb = f" +{cell['ambiguous']}?" if cell["ambiguous"] else ""
            cells.append(f"{cell['sure']}{amb}")
        lines.append(
            f"| {bucket} | {b['sources']} | {b['right']} | {b['ambiguous']} | "
            f"{len(b['sure_wrong'])} | {_pct(b['accuracy'])} | {_pct(b['ambiguous_rate'])} | "
            + " | ".join(cells)
            + f" | {len(b['missing'])} |"
        )
    wrong = det.get(ALL, {}).get("sure_wrong", [])
    if wrong:
        lines.append("")
        lines.append("Sure-wrong: " + ", ".join(wrong))
    missing = det.get(ALL, {}).get("missing", [])
    if missing:
        lines.append("")
        lines.append("No detection (failed run or no record): " + ", ".join(missing))
    return lines


def _ranking_table(rank: dict[str, Any]) -> list[str]:
    if not rank:
        return ["No labelled source was scored."]
    lines = [
        "| bucket | videos | " + " | ".join(REPORT_METRICS) + " | keep_30 beats noise |",
        "|---" * (3 + len(REPORT_METRICS)) + "|",
    ]
    for bucket in [*[b for b in BUCKETS if b in rank], ALL]:
        b = rank[bucket]
        cells = []
        for name in REPORT_METRICS:
            m = b["metrics"].get(name)
            cells.append(f"{_n(m['value'])}/{m['of']}" if m else "-")
        k30 = b["metrics"].get("keep_30")
        noise = f"{k30['beats_noise']}/{k30['videos']}" if k30 else "-"
        if k30 and k30["unjudged"]:
            noise += f" ({k30['unjudged']} cannot be judged)"
        lines.append(f"| {bucket} | {b['videos']} | " + " | ".join(cells) + f" | {noise} |")
    return lines


def _menu_row(label: str, m: dict[str, Any]) -> str:
    return (
        f"| {label} | {_n(m['menu_s'])} | {_n(m['menu_tp_s'])} | {_n(m['menu_fp_s'])} | "
        f"{_n(m['menu_fn_s'])} | {_pct(m['menu_precision'])} | {_pct(m['menu_recall'])} |"
    )


def _menu_table(menus: dict[str, Any], sources: Sequence[dict[str, Any]]) -> list[str]:
    """Menu time per source with menu labels, then per bucket (sums), then the false and
    missed spans."""
    lines = [
        "| source / bucket | menu s | tp s | fp s | fn s | precision | recall |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [_menu_row(s["id"], s["menus"]) for s in sources if s.get("menus")]
    lines += [_menu_row(f"**{b}**", menus[b]) for b in [*[b for b in BUCKETS if b in menus], ALL]]
    for s in sources:
        m = s.get("menus")
        if m and (m["fp_spans"] or m["fn_spans"]):
            false = ", ".join(f"{a:g}-{b:g}" for a, b in m["fp_spans"]) or "-"
            missed = ", ".join(f"{a:g}-{b:g}" for a, b in m["fn_spans"]) or "-"
            lines.append(f"- {s['id']}: false menu {false}; missed {missed}")
    return lines


KILL_HEAD = (
    "kills read | credited | by tags | by popup | replay kills | replay spans | replay s | "
    "credit recall | credit precision | replay marked | replay credited"
)
KILL_NOTE = (
    "Reported only, never gated. Tags set: whether the run had player tags (never the names); "
    "the label columns need a kill label file."
)


def _kill_cells(k: dict[str, Any]) -> list[str]:
    """The counts of :func:`score_kills` or :func:`kill_summary` ``k``, then its label shares
    and replays credited (``-`` without kill labels)."""
    cells = [*(str(k[n]) for n in KILL_METRICS), _n(k["replay_s"])]
    lab = k["labels"]
    if lab is None:
        return [*cells, "-", "-", "-", "-"]
    shares = [_pct(lab[n]) for n in ("credit_recall", "credit_precision", "replay_marked")]
    return [*cells, *shares, str(lab["replay_credited"])]


def _kill_table(kills: dict[str, Any], sources: Sequence[dict[str, Any]]) -> list[str]:
    """Kill credit per source with kills, then per bucket (sums)."""
    lines = [
        f"| source / bucket | tags set | {KILL_HEAD} |",
        "|---" * 13 + "|",
    ]
    for s in sources:
        k = s.get("kills")
        if k:
            lines.append(
                f"| {s['id']} | {_yes_no(k['tags_set'])} | " + " | ".join(_kill_cells(k)) + " |"
            )
    for b in [*[b for b in BUCKETS if b in kills], ALL]:
        k = kills[b]
        cells = " | ".join(_kill_cells(k))
        lines.append(f"| **{b}** | {k['tags_set']}/{k['sources']} | {cells} |")
    return [*lines, "", KILL_NOTE]


EDIT_TITLE = f"default edit (clips) / highlights ({me.HIGHLIGHTS_TOTAL:g} s)"
EDIT_UNKNOWN = "?: the edits are not in this results file; re-run the bench"


def _edit_cells(e: dict[str, Any]) -> list[str]:
    """Contained/total of each kind (``-`` without such labels), clips and seconds."""
    kinds = [f"{e[k]['contained']}/{e[k]['total']}" if e[k]["total"] else "-" for k in EDIT_KINDS]
    return [*kinds, str(e["clips"]), _n(e["seconds"])]


def _edit_head(per: Sequence[str]) -> list[str]:
    cols = [f"{label} {c}" for label in EDITS.values() for c in per]
    return ["| bucket | videos | " + " | ".join(cols) + " |", "|---" * (2 + len(cols)) + "|"]


def _edit_videos(b: dict[str, Any]) -> str:
    return f"{b['videos']}" + (f" +{b['unknown']}?" if b["unknown"] else "")


def _edit_table(edit: dict[str, Any]) -> list[str]:
    """Per bucket, what each of :data:`EDITS` contains (``?``: not in the results file)."""
    if not edit:
        return ["No labelled source was scored."]
    lines = _edit_head(("keep", "skip", "ref", "clips", "s"))
    for bucket in [*[b for b in BUCKETS if b in edit], ALL]:
        b = edit[bucket]
        cells = [c for name in EDITS for c in (_edit_cells(b[name]) if b["videos"] else ["?"] * 5)]
        lines.append(f"| {bucket} | {_edit_videos(b)} | " + " | ".join(cells) + " |")
    if edit[ALL]["unknown"]:
        lines += ["", EDIT_UNKNOWN]
    return lines


def _edit_delta_table(edit: dict[str, Any]) -> list[str]:
    """Per bucket, A -> B (delta) of what each of :data:`EDITS` contains."""
    ea, eb = edit["a"], edit["b"]
    if not eb:
        return ["No labelled source scored in both."]
    lines = _edit_head(("keep", "skip", "ref", "clips", "s"))
    for bucket in [*[b for b in BUCKETS if b in eb], ALL]:
        x, y = ea[bucket], eb[bucket]
        cells = []
        for name in EDITS:
            if not y["videos"]:
                cells += ["?"] * 5
                continue
            a, b = x[name], y[name]
            vals = [
                (a[k]["contained"], b[k]["contained"]) if b[k]["total"] else None
                for k in EDIT_KINDS
            ]
            vals += [(a["clips"], b["clips"]), (a["seconds"], b["seconds"])]
            cells += [
                "-" if p is None else f"{_n(p[0])} -> {_n(p[1])} ({round(p[1] - p[0], 1):+g})"
                for p in vals
            ]
        lines.append(f"| {bucket} | {_edit_videos(y)} | " + " | ".join(cells) + " |")
    if eb[ALL]["unknown"]:
        lines += ["", EDIT_UNKNOWN]
    return lines


def _kill_delta_lines(kills: dict[str, Any]) -> list[str]:
    """Per bucket, A -> B of the kill counts and label shares (none without kills in both)."""
    ka, kb = kills["a"], kills["b"]
    if not kb:
        return []
    lines = [
        "",
        "Kill credit (sources with kills in both; A -> B; reported only, never gated):",
        "",
    ]
    lines += [f"| bucket | tags set | {KILL_HEAD} |", "|---" * 13 + "|"]
    for bucket in [*[b for b in BUCKETS if b in kb], ALL]:
        x, y = ka[bucket], kb[bucket]
        tags = f"{x['tags_set']}/{x['sources']} -> {y['tags_set']}/{y['sources']}"
        cells = [f"{c} -> {d}" for c, d in zip(_kill_cells(x), _kill_cells(y), strict=True)]
        lines.append(f"| {bucket} | {tags} | " + " | ".join(cells) + " |")
    if kills["relabelled"]:
        ids = ", ".join(kills["relabelled"])
        lines += ["", f"Kill labels not compared (another kill file or tolerance): {ids}"]
    return lines


def _ranking_delta_rows(ra: dict[str, Any], rb: dict[str, Any]) -> list[str]:
    """Per bucket of :func:`ranking_summary` ``rb``, A -> B (delta) of each report metric."""
    lines = [
        "| bucket | " + " | ".join(REPORT_METRICS) + " |",
        "|---" * (1 + len(REPORT_METRICS)) + "|",
    ]
    for bucket in [*[b for b in BUCKETS if b in rb], ALL]:
        cells = []
        for name in REPORT_METRICS:
            x, y = ra[bucket]["metrics"].get(name), rb[bucket]["metrics"].get(name)
            cells.append(
                f"{_n(x['value'])} -> {_n(y['value'])} ({y['value'] - x['value']:+g})"
                if x and y
                else "-"
            )
        lines.append(f"| {bucket} | " + " | ".join(cells) + " |")
    return lines


UI_TITLE = "ranking on labels from your edits"
UI_APART = "`ui_labels`; reported only, never gated"
UI_NOTE = (
    "Labels from your own edits in `cutpoint ui` (Export clips), apart from the hand labels: "
    "they never decide the gate."
)


def _ui_delta_lines(ui: dict[str, Any]) -> list[str]:
    """Per bucket, A -> B of the ranking on labels from edits (none without it in both), then
    the sources whose labels from edits were not compared."""
    lines = []
    if ui["b"]:
        lines += ["", f"{UI_TITLE.capitalize()} ({UI_APART}; same labels in both; A -> B):", ""]
        lines += _ranking_delta_rows(ui["a"], ui["b"])
    if ui["relabelled"]:
        ids = ", ".join(ui["relabelled"])
        why = "other keeps and skips, or in one run only"
        lines += ["", f"Labels from your edits not compared ({why}): {ids}"]
    return lines


def _delta_lines(delta: dict[str, Any]) -> list[str]:
    lines = ["Detection (sources scored in both):", ""]
    lines += [
        "| bucket | accuracy | ambiguous rate | sure-wrong |",
        "|---|---|---|---|",
    ]
    da, db = delta["detection"]["a"], delta["detection"]["b"]
    for bucket in [*[b for b in BUCKETS if b in db], ALL] if db else []:
        x, y = da[bucket], db[bucket]
        lines.append(
            f"| {bucket} | {_pct(x['accuracy'])} -> {_pct(y['accuracy'])} | "
            f"{_pct(x['ambiguous_rate'])} -> {_pct(y['ambiguous_rate'])} | "
            f"{len(x['sure_wrong'])} -> {len(y['sure_wrong'])} |"
        )
    lines += ["", "Ranking (labelled sources scored in both; A -> B (delta)):", ""]
    ra, rb = delta["ranking"]["a"], delta["ranking"]["b"]
    if rb:
        lines += _ranking_delta_rows(ra, rb)
    else:
        lines.append("No labelled source scored in both.")
    lines += [
        "",
        f"{EDIT_TITLE.capitalize()} (labelled sources scored in both; A -> B (delta)):",
        "",
    ]
    lines += _edit_delta_table(delta["edit"])
    ma, mb = delta["menus"]["a"], delta["menus"]["b"]
    if mb:
        lines += ["", "Menu time (sources with menu labels scored in both; A -> B):", ""]
        lines += [
            "| bucket | tp s | fp s | fn s | precision | recall | short labels missed |",
            "|---|---|---|---|---|---|---|",
        ]
        unknown = False
        for bucket in [*[b for b in BUCKETS if b in mb], ALL]:
            x, y = ma[bucket], mb[bucket]
            cells = [f"{_n(x[n])} -> {_n(y[n])}" for n in MENU_METRICS]
            cells += [f"{_pct(x[n])} -> {_pct(y[n])}" for n in ("menu_precision", "menu_recall")]
            short = [r["menu_short_missed"] for r in (x, y)]
            unknown = unknown or None in short
            cells.append(" -> ".join("?" if v is None else str(v) for v in short))
            lines.append(f"| {bucket} | " + " | ".join(cells) + " |")
        if unknown:
            lines.append("")
            lines.append("?: short labels missed is not in this results file; re-run the bench")
    lines += _kill_delta_lines(delta["kills"])
    lines += _ui_delta_lines(delta["ranking_ui"])
    if delta["lost"]:
        lines += ["", "Scored in A, not in B: " + ", ".join(delta["lost"])]
    lines += ["", "Per source:", ""]
    if not delta["sources"]:
        lines.append("- no source changed")
    for row in delta["sources"]:
        parts = []
        if "detection" in row:
            parts.append(f"detection {row['detection']['old']} -> {row['detection']['new']}")
        parts += [f"{n} {d:+g}" for n, d in row.get("ranking", {}).items()]
        parts += [f"{n} {d:+g}" for n, d in row.get("menus", {}).items()]
        lines.append(f"- {row['id']} ({row['bucket']}): " + ", ".join(parts))
    return lines + _transcript_lines(delta["transcripts"])


IDENTICAL = {"same": "yes", "different": "no", "unknown": "unknown", "old": "unknown"}
TRANSCRIPT_OLD = "unknown: not in this results file; re-run the bench"
TRANSCRIPT_NONE = (
    "unknown: a run recorded no hash (no such file in its cache, such as no speech or no "
    "dialogue step, an unreadable one, or a --reuse ID=DIR folder)"
)


def _yes_no(v: bool | None) -> str:
    return "?" if v is None else "yes" if v else "no"


def _audio_how(row: dict[str, Any], state: str) -> str:
    """`` (frames A -> B, read by A -> B)`` for analysis audio that differs, else nothing."""
    if state != "different":
        return ""
    frames = " -> ".join("?" if f is None else str(f) for f in row.get("frames") or [None, None])
    readers = " -> ".join(r or "?" for r in row.get("reader") or [None, None])
    return f" (frames {frames}, read by {readers})"


def _transcript_lines(identity: dict[str, Any]) -> list[str]:
    """Whether the two runs scored the same transcripts and dialogue readings and read the same
    analysis audio: the counts, the sources where one differs, and the statement that the ranking is free of transcription
    noise when every ranked source had the same transcript."""
    rows = identity["sources"]
    if not rows:
        return []
    lines = ["", "Transcripts (sources in both runs):", ""]
    for key, name in (("transcript", "transcripts"), ("dialogue", "dialogue readings")):
        same = sum(r[key] == "same" for r in rows)
        unknown = sum(r[key] in ("old", "unknown") for r in rows)
        lines.append(f"- {name} identical on {same} of {len(rows)} sources ({unknown} unknown)")
    audio = [r.get("audio", "old") for r in rows]
    lines.append(
        f"- analysis audio identical on {audio.count('same')} of {len(rows)} sources "
        f"({audio.count('old') + audio.count('unknown')} unknown); it differs on "
        f"{audio.count('different')}"
    )
    ranked = [r for r in rows if r["ranked"]]
    if ranked and all(r["transcript"] == "same" for r in ranked):
        lines.append(
            "- transcripts identical on every labelled source scored in both runs: ranking "
            "differences are not transcription noise"
        )
    for r in rows:
        sound = r.get("audio", "old")
        if "different" in (r["transcript"], r["dialogue"], sound):
            words = " -> ".join("?" if w is None else str(w) for w in r["words"])
            text = {"same": " (same words)", "different": " (different words)"}
            how = text.get(r.get("words_text", ""), "") if r["transcript"] == "different" else ""
            lines.append(
                f"- {r['id']} ({r['bucket']}): transcript identical: "
                f"{IDENTICAL[r['transcript']]}{how}, dialogue identical: "
                f"{IDENTICAL[r['dialogue']]}, "
                f"words {words}, reused {' -> '.join(_yes_no(v) for v in r['reused'])}, "
                f"analysis audio identical: {IDENTICAL[sound]}{_audio_how(r, sound)}"
            )
    states = {r.get(k, "old") for r in rows for k in ("transcript", "dialogue", "audio")}
    for state, text in (("old", TRANSCRIPT_OLD), ("unknown", TRANSCRIPT_NONE)):
        if state in states:
            lines.append(f"- {text}")
    return lines


def _interval(s: dict[str, float], digits: int = 3) -> str:
    return f"{s['mean']:+.{digits}f} [{s['low']:+.{digits}f}, {s['high']:+.{digits}f}]"


def _paired_lines(paired: dict[str, Any]) -> list[str]:
    """The paired test: the AUC line, the secondary lines and what its verdict means here."""
    lines = [
        "Paired test (keep-vs-skip AUC per video, B minus A; videos ranked in both with at least "
        f"{paired['min_keeps']} keeps and {paired['min_skips']} skips):",
        "",
    ]
    claim = paired["claim_gain"]
    if paired["status"] == "no_field":
        decide = (
            "a FAIL, as --claim-gain was given"
            if claim
            else "advisory: the other gate rules decide"
        )
        return [*lines, f"- not in this results file; re-run the bench ({decide})"]
    rows, auc = paired["videos"], paired["auc"]
    if auc:
        p = paired["p"]
        lines.append(
            f"- Paired (n={len(rows)} videos, {paired['graded']} graded): mean delta AUC "
            f"{_interval(auc)}, p={p:.2g}"
        )
        lines.append(
            f"- delta keep_30 share (hits / keeps): {_interval(paired['keep_30_share'], 2)} "
            "(reported only, not gated)"
        )
        lines.append(
            "- per category (mean delta AUC, videos): "
            + ", ".join(
                f"{c} {v['mean']:+.3f} ({v['videos']}"
                + ("" if v["judged"] else ", too few to judge")
                + ")"
                for c, v in paired["categories"].items()
            )
        )
        la, lb = paired["length_a"], paired["length_b"]
        if la is not None and lb is not None:
            lines.append(
                f"- mean candidate length: A {la:.1f} s, B {lb:.1f} s (grades can favour long "
                "moments)"
            )
    if paired["status"] == "not_enough":
        decide = (
            "a FAIL, as --claim-gain was given"
            if claim
            else "advisory: the other gate rules decide"
        )
        return [*lines, f"- not enough labels to judge: {_paired_need(paired)} ({decide})"]
    margin, block = paired["harm_margin"], paired["block_videos"]
    if auc["low"] < -margin and len(rows) < block:
        lines.append(
            f"- WARNING: no harm not shown (lower end {auc['low']:+.3f} < {-margin:+.3f}); a "
            f"warning while fewer than {block} videos are graded, as so few videos cannot rule "
            "out harm even for a neutral change; the other gate rules decide"
        )
    elif auc["low"] < -margin:
        lines.append(
            f"- no-harm: FAIL, the interval's low end {auc['low']:+.3f} is below -{margin:g}. A "
            "non-inferiority test: B has to show it is not worse, so an interval too wide to "
            "rule out harm fails as well as a clear regression"
        )
    else:
        lines.append(
            f"- no-harm: pass, the interval's low end {auc['low']:+.3f} is above -{margin:g}"
        )
    worse = [c for c, v in paired["categories"].items() if v["judged"] and v["mean"] < -margin]
    if claim:
        shown = auc["mean"] >= paired["gain"] and paired["p"] < paired["alpha"] and not worse
        lines.append(
            f"- claimed gain (--claim-gain): {'shown' if shown else 'NOT shown'} (needs a mean of "
            f"at least {paired['gain']:g}, p below {paired['alpha']:g} and no category of "
            f"{paired['category_videos']} or more videos below -{margin:g})"
        )
    elif worse:
        lines.append(
            f"- WARNING: {', '.join(worse)} below -{margin:g} on average; fails only a claimed "
            "gain (--claim-gain)"
        )
    return lines


def compare_lines(cmp: dict[str, Any]) -> list[str]:
    lines = [f"## {cmp['b']} vs {cmp['a']}", ""]
    for w in cmp["warnings"]:
        lines.append(f"- WARNING: {w}")
    for r in cmp["refusals"]:
        lines.append(f"- WARNING: {r}; deltas only, no gate")
    if cmp["warnings"] or cmp["refusals"]:
        lines.append("")
    lines += ["### Tune split", "", *_delta_lines(cmp["tune"]), ""]
    lines += [*_paired_lines(cmp["paired"]), ""]
    if "holdout" in cmp:
        lines += [
            "### HOLDOUT (checking only; do not tune on it; not gated)",
            "",
            *_delta_lines(cmp["holdout"]),
            "",
        ]
    g = cmp["gate"]
    verdict = {
        "pass": "PASS",
        "fail": "FAIL",
        "refused": "NOT GIVEN (runs not comparable)",
        "no_coverage": "NOT GIVEN (no source scored in both runs)",
    }
    audio = [r.startswith(AUDIO_REFUSAL) for r in cmp["refusals"]]
    if g["verdict"] == "refused" and any(audio):  # not "runs not comparable"
        verdict["refused"] = (
            "NOT GIVEN (the analysis audio changed and the transcript was shared)"
            if all(audio)
            else "NOT GIVEN (see above)"
        )
    lines += [f"### Gate (tune split only): {verdict[g['verdict']]}", ""]
    lines += [f"- {f}" for f in g["failures"]]
    lines += [f"- note: {n}" for n in cmp.get("transcript_notes") or []]
    nc = cmp.get("ranking_not_compared") or {}
    if nc.get("ids"):  # information: the verdict above does not depend on it
        lines.append(
            f"- ranking not compared for {len(nc['ids'])} of {nc['labelled']} labelled sources: "
            + ", ".join(nc["ids"])
        )
    return lines


def _resources(results: Sequence[dict[str, Any]]) -> list[str]:
    lines = [
        "| variant | source | status | seconds | GPU MiB max | GPU util mean | Ollama VRAM MiB max | Ollama models |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        for s in r["sources"]:
            run = s.get("run") or {}
            summ = (run.get("samples") or {}).get("summary") or {}
            gpus = summ.get("gpu") or {}
            used = [g["memory_used_mib"]["max"] for g in gpus.values() if g["memory_used_mib"]]
            util = [g["util_pct"]["mean"] for g in gpus.values() if g["util_pct"]]
            vram = summ.get("ollama_vram_mib")
            lines.append(
                f"| {r['variant']['name']} | {s['id']} | {run.get('status', '-')} | "
                f"{run.get('seconds', '-')} | {max(used) if used else '-'} | "
                f"{max(util) if util else '-'} | {vram['max'] if vram else '-'} | "
                f"{', '.join(summ.get('ollama_models') or []) or '-'} |"
            )
    return lines


def render_report(results: Sequence[dict[str, Any]], comparisons: Sequence[dict[str, Any]]) -> str:
    first = results[0]
    lines = [f"# Cutpoint bench {first['created']}", ""]
    lines += [f"Manifest: `{first['manifest']}`", ""]
    lines += [
        "| variant | cutpoint | version | git | edition | args |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        c = r["cutpoint"]
        lines.append(
            f"| {r['variant']['name']} | `{shlex.join(c['cutpoint'])}` | {c['version']} | "
            f"{c['git'] or '-'} | {r['edition']} | `{shlex.join(r['variant']['args'])}` |"
        )
    if first["holdout_viewed"]:
        lines += ["", "**Holdout viewed** (`--holdout`): for the release check only."]
    for r in results:
        name = r["variant"]["name"]
        tune = r["summary"]["tune"]
        lines += ["", f"## {name}: detection (tune)", "", *_detection_table(tune["detection"])]
        lines += ["", f"## {name}: ranking (tune)", "", *_ranking_table(tune["ranking"])]
        if tune.get("ranking_ui"):
            ui = _ranking_table(tune["ranking_ui"])
            lines += ["", f"## {name}: {UI_TITLE} (tune; {UI_APART})", "", *ui, "", UI_NOTE]
        tuned_edit = edit_summary([s for s in r["sources"] if not s["holdout"]])
        lines += ["", f"## {name}: {EDIT_TITLE} (tune)", "", *_edit_table(tuned_edit)]
        if tune.get("menus"):
            tuned = [s for s in r["sources"] if not s["holdout"]]
            lines += ["", f"## {name}: menu time (tune)", "", *_menu_table(tune["menus"], tuned)]
        if tune.get("kills"):
            tuned = [s for s in r["sources"] if not s["holdout"]]
            lines += ["", f"## {name}: kill credit (tune)", "", *_kill_table(tune["kills"], tuned)]
        held = r["summary"].get("holdout")
        if held:
            lines += [
                "",
                f"## {name}: HOLDOUT (checking only; do not tune on it)",
                "",
                *_detection_table(held["detection"]),
                "",
                *_ranking_table(held["ranking"]),
                "",
                *_edit_table(edit_summary([s for s in r["sources"] if s["holdout"]])),
            ]
            if held.get("ranking_ui"):
                lines += ["", f"{UI_TITLE.capitalize()} ({UI_APART}):", ""]
                lines += _ranking_table(held["ranking_ui"])
            if held.get("menus"):
                shown = [s for s in r["sources"] if s["holdout"]]
                lines += ["", *_menu_table(held["menus"], shown)]
            if held.get("kills"):
                shown = [s for s in r["sources"] if s["holdout"]]
                lines += ["", *_kill_table(held["kills"], shown)]
        errs = [(s["id"], e) for s in r["sources"] for e in s.get("errors") or []]
        if errs:
            lines += ["", f"Problems ({name}):", ""] + [f"- {i}: {e}" for i, e in errs]
    for cmp in comparisons:
        lines += ["", *compare_lines(cmp)]
    lines += ["", "## Resources (sampled while each run went)", "", *_resources(results)]
    return "\n".join(lines) + "\n"


# -- main --------------------------------------------------------------------------------------


def run_bench(
    m: Manifest,
    bench: Path,
    variants: list[Variant],
    *,
    holdout: bool,
    rerun: bool,
    reuse: dict[str, Path],
    cache: Path,
    interval: float,
    ollama_url: str | None,
    runs: int,
    seed: int,
    min_overlap: float,
    argv: list[str],
    kill_tolerance: float = KILL_TOLERANCE_S,
) -> list[dict[str, Any]]:
    """Run (or reuse) and score every source for every variant; one results dict per variant.
    ``cache`` is the shared cache, for the variants without their own."""
    chosen = [s for s in m.sources if holdout or not s.holdout]
    created = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = []
    base_cache = variants[0].cache or cache
    for variant in variants:
        vcache = variant.cache or cache
        for w in reuse_warnings(variant, variants[0]):
            logger.warning("%s", w)
        if variant.reuse and vcache.resolve() == base_cache.resolve():
            logger.warning(
                "%s: reuse has no effect, the variant shares the baseline's cache", variant.name
            )
        identity = identify(variant, {**os.environ, "CUTPOINT_CACHE_DIR": str(vcache)})
        entries = []
        for source in chosen:
            seeded = None
            if source.id in reuse:
                project = reuse[source.id]
                run = {"status": "given", "project": str(project), "samples": None}
            else:
                project = bench / "runs" / variant.name / source.id
                failed = None
                own_cache = vcache.resolve() != base_cache.resolve()
                if own_cache and (
                    n := drop_seeded(
                        variant, source, vcache, project.with_name(project.name + STAMP_SUFFIX)
                    )
                ):
                    logger.info(
                        "%s / %s: removed %d transcript file(s) copied from the baseline "
                        "from %s's cache: this run makes its own",
                        variant.name,
                        source.id,
                        n,
                        variant.name,
                    )
                if variant.reuse and own_cache:
                    try:
                        seeded = seed_cache(
                            variant,
                            source,
                            base_cache,
                            vcache,
                            bench / "runs" / variants[0].name / f"{source.id}{STAMP_SUFFIX}",
                        )
                    except (OSError, ValueError) as err:
                        logger.error("%s", err)
                        failed = {
                            "status": "failed",
                            "project": str(project),
                            "returncode": None,
                            "seconds": 0.0,
                            "error": {
                                "code": "reuse_missing",
                                "message": reuse_missing_text(variant)
                                if isinstance(err, BaselineCacheMissing)
                                else f"could not seed the cache ({_err_kind(err)})",
                            },
                            "warnings": [],
                            "samples": None,
                        }
                run = failed or run_job(
                    variant,
                    source,
                    project,
                    identity,
                    cache=vcache,
                    rerun=rerun,
                    interval=interval,
                    ollama_url=ollama_url,
                    seeded=seeded,
                )
            entry = source_entry(source) | {"run": run}
            if run["status"] == "failed":
                why = (run.get("error") or {}).get("message")
                code = (run.get("error") or {}).get("code")
                err = (
                    f"analyze failed: {why}"
                    if why
                    else f"analyze failed ({code})"
                    if code
                    else "analyze failed"
                )
                entry |= {"detection": None, "ranking": None, "errors": [err]}
            else:
                entry |= score_source(source, project, runs, seed, min_overlap, kill_tolerance)
            if run["status"] in ("ok", "reused"):  # a given folder's cache is not known
                entry |= recorded_transcript(variant, source, project, vcache, seeded)
                entry |= recorded_audio(variant, source, vcache)
            else:
                entry |= dict.fromkeys(TRANSCRIPT_KEYS) | dict.fromkeys(AUDIO_KEYS)
            entries.append(entry)
        out.append(
            {
                "kind": KIND,
                "schema": SCHEMA,
                "created": created,
                "manifest": str(m.path),
                "bench": str(bench),
                "variant": variant.to_json(),
                "cutpoint": identity,
                "edition": identity["edition"],
                "args": argv,
                "settings": {
                    "runs": runs,
                    "seed": seed,
                    "min_overlap": min_overlap,
                    "kill_tolerance_s": kill_tolerance,
                    "sample_interval_s": interval,
                    "cache": str(vcache),
                    "holdout": holdout,
                },
                "holdout_viewed": holdout,
                "sources": entries,
                "summary": summarize(entries),
            }
        )
    return out


def load_results(path: Path) -> dict[str, Any]:
    """A results file of this script.

    Raises:
        ValueError: Not one (or not JSON).
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("kind") != KIND
        or not isinstance(data.get("sources"), list)
        or not all(isinstance(s, dict) and "id" in s for s in data["sources"])
    ):
        raise ValueError(f"{path}: not a results file of scripts/bench.py")
    return data


def _reuse_flags(values: Sequence[str], m: Manifest) -> dict[str, Path]:
    known = {s.id for s in m.sources}
    out = {}
    for v in values:
        sid, sep, folder = v.partition("=")
        if not sep or not folder:
            raise ValueError(f"--reuse {v!r}: expected ID=DIR")
        if sid not in known:
            raise ValueError(f"--reuse {v!r}: no source {sid!r} in the manifest")
        if not (Path(folder) / "highlights.json").is_file():
            raise ValueError(f"--reuse {v!r}: {folder} has no highlights.json")
        out[sid] = Path(folder)
    return out


def sampler_ollama_url() -> str | None:
    """Ollama's URL as the product finds it (``OLLAMA_HOST``, the bench home's config, the
    default); None when it is invalid."""
    from cutpoint import backends  # noqa: PLC0415

    try:
        return backends.ollama_url()
    except ValueError:
        return None


class _LogFile(logging.FileHandler):
    """The run's log file; a failed write (a full disk) drops it with one warning, so the run
    goes on with stderr only and the failure is not printed again for every line."""

    def handleError(self, record: logging.LogRecord) -> None:
        err = sys.exc_info()[1]
        if not isinstance(err, OSError):  # a malformed record, not the file: logging's own way
            super().handleError(record)
            return
        logging.getLogger().removeHandler(self)
        logger.warning("Log file write failed (%s); logging to stderr only", _err_kind(err))


@contextlib.contextmanager
def run_log(bench: Path, level: int) -> Iterator[Path | None]:
    """Also write the log of a run to ``<bench>/logs/<UTC time>.log`` (local diagnostics: full
    messages and paths; no result, report or comparison reads it). A file that cannot be opened
    is one warning, and the log stays on stderr. The handler is removed on exit."""
    root = logging.getLogger()
    path = bench / "logs" / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}.log"
    handler = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = _LogFile(path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
        handler.setLevel(level)
    except OSError as err:
        logger.warning("No log file (%s); logging to stderr only", _err_kind(err))
        path = None
    before = root.level
    if handler:
        root.addHandler(handler)
        if before == logging.NOTSET or before > level:
            root.setLevel(level)
    try:
        yield path
    finally:
        if path:
            logger.info("Log: %s", path)
        if handler:
            root.removeHandler(handler)
            root.setLevel(before)
            with contextlib.suppress(OSError):  # closing flushes: a full disk must not end the run
                handler.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("manifest", type=Path, nargs="?", help="the bench manifest (JSON)")
    ap.add_argument("--bench", type=Path, help="bench folder (default: the manifest's folder)")
    ap.add_argument("--home", type=Path, help="CUTPOINT_HOME of the runs (default <bench>/home)")
    ap.add_argument(
        "--cache",
        type=Path,
        help="shared CUTPOINT_CACHE_DIR of the runs (default <bench>/cache; a variant's own "
        "'cache' replaces it)",
    )
    ap.add_argument("--holdout", action="store_true", help="also run and report the holdout")
    ap.add_argument(
        "--rehash", action="store_true", help="print the manifest's holdout hash and stop"
    )
    ap.add_argument(
        "--variant",
        action="append",
        default=[],
        metavar="NAME:ARGS",
        help="a variant (replaces the manifest's); the first is the baseline",
    )
    ap.add_argument("--rerun", action="store_true", help="analyze again even if a run matches")
    ap.add_argument(
        "--reuse", action="append", default=[], metavar="ID=DIR", help="use this project folder"
    )
    ap.add_argument(
        "--sample-interval",
        type=float,
        default=DEFAULT_SAMPLE_S,
        help="seconds between resource samples (0: none; default 5)",
    )
    ap.add_argument("--compare", type=Path, nargs=2, metavar=("A", "B"), help="two results files")
    ap.add_argument("--runs", type=int, default=me.DEFAULT_RUNS, help="random span draws (1000)")
    ap.add_argument("--seed", type=int, default=me.DEFAULT_SEED, help="control seed (7)")
    ap.add_argument("--min-overlap", type=float, default=me.DEFAULT_MIN_OVERLAP)
    ap.add_argument(
        "--kill-tolerance",
        type=float,
        default=KILL_TOLERANCE_S,
        help=f"seconds a kill label may be from a kill read ({KILL_TOLERANCE_S:g})",
    )
    rules = GateRules()
    ap.add_argument("--gate-ambiguous-pp", type=float, default=rules.ambiguous_pp)
    ap.add_argument("--gate-keep-drop", type=float, default=rules.keep_drop)
    ap.add_argument("--gate-keep-drop-share", type=float, default=rules.keep_drop_share)
    ap.add_argument("--gate-skip-rise", type=float, default=rules.skip_rise)
    ap.add_argument("--gate-menu-fp-rise", type=float, default=rules.menu_fp_rise)
    ap.add_argument("--gate-menu-fp-rise-share", type=float, default=rules.menu_fp_rise_share)
    ap.add_argument("--gate-menu-recall-drop", type=float, default=rules.menu_recall_drop)
    ap.add_argument("--gate-all-keep-drop", type=float, default=rules.all_keep_drop)
    ap.add_argument("--gate-all-keep-drop-share", type=float, default=rules.all_keep_drop_share)
    ap.add_argument("--gate-all-skip-rise", type=float, default=rules.all_skip_rise)
    ap.add_argument("--gate-source-drop", type=float, default=rules.source_drop)
    ap.add_argument("--gate-source-drop-share", type=float, default=rules.source_drop_share)
    ap.add_argument("--gate-edit-keep-drop", type=float, default=rules.edit_keep_drop)
    ap.add_argument("--gate-edit-keep-drop-share", type=float, default=rules.edit_keep_drop_share)
    ap.add_argument("--gate-edit-skip-rise", type=float, default=rules.edit_skip_rise)
    ap.add_argument(
        "--accept-relabel",
        action="store_true",
        help="a source labelled differently in the two runs is left out of the gate without "
        "failing it (default: it fails the gate)",
    )
    ap.add_argument("--gate-paired-min-videos", type=int, default=rules.paired_min_videos)
    ap.add_argument("--gate-paired-min-keeps", type=int, default=rules.paired_min_keeps)
    ap.add_argument("--gate-paired-min-skips", type=int, default=rules.paired_min_skips)
    ap.add_argument("--gate-paired-harm-margin", type=float, default=rules.paired_harm_margin)
    ap.add_argument("--gate-paired-block-videos", type=int, default=rules.paired_block_videos)
    ap.add_argument("--gate-paired-category-videos", type=int, default=rules.paired_category_videos)
    ap.add_argument("--gate-paired-gain", type=float, default=rules.paired_gain)
    ap.add_argument("--gate-paired-alpha", type=float, default=rules.paired_alpha)
    ap.add_argument(
        "--claim-gain",
        action="store_true",
        help="B claims a ranking gain: the paired test must show it (a mean delta AUC of at "
        "least --gate-paired-gain, p below --gate-paired-alpha, no category below the harm "
        "margin), else the gate fails",
    )
    ap.add_argument(
        "--advice",
        action="store_true",
        help="exit 0 whatever the gate says (default: exit 3 on a FAIL or a gate not given "
        "for lack of coverage, 4 on a refused comparison)",
    )
    ap.add_argument("-v", "--verbose", action="store_true", help="debug output")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    rules = GateRules(
        args.gate_ambiguous_pp,
        args.gate_keep_drop,
        args.gate_keep_drop_share,
        args.gate_skip_rise,
        args.gate_menu_fp_rise,
        args.gate_menu_fp_rise_share,
        args.gate_menu_recall_drop,
        args.gate_all_keep_drop,
        args.gate_all_keep_drop_share,
        args.gate_all_skip_rise,
        args.gate_source_drop,
        args.gate_source_drop_share,
        args.accept_relabel,
        paired_min_videos=args.gate_paired_min_videos,
        paired_min_keeps=args.gate_paired_min_keeps,
        paired_min_skips=args.gate_paired_min_skips,
        paired_harm_margin=args.gate_paired_harm_margin,
        paired_block_videos=args.gate_paired_block_videos,
        paired_gain=args.gate_paired_gain,
        paired_alpha=args.gate_paired_alpha,
        paired_category_videos=args.gate_paired_category_videos,
        claim_gain=args.claim_gain,
        edit_keep_drop=args.gate_edit_keep_drop,
        edit_keep_drop_share=args.gate_edit_keep_drop_share,
        edit_skip_rise=args.gate_edit_skip_rise,
    )
    if args.compare:
        if args.manifest:
            ap.error("--compare takes two results files and no manifest")
        try:
            a, b = (load_results(p) for p in args.compare)
        except (OSError, ValueError) as err:
            logger.error("%s", err)
            return 2
        cmp = compare_results(a, b, rules, args.holdout)
        print("\n".join(compare_lines(cmp)))
        return gate_exit([cmp["gate"]["verdict"]], args.advice)
    if not args.manifest:
        ap.error("give a manifest or --compare A B")
    if args.runs < 1:
        ap.error("--runs must be at least 1")
    if not 0 < args.min_overlap <= 1:
        ap.error("--min-overlap must be above 0 and at most 1")
    if args.kill_tolerance < 0:
        ap.error("--kill-tolerance must be 0 or more")
    try:
        m = load_manifest(args.manifest)
        if args.rehash:
            print(holdout_hash(m.sources))
            logger.info('Store it in the manifest as "holdout_sha256"')
            return 0
        check_holdout_hash(m)
        variants = (
            check_variants([variant_flag(v) for v in args.variant]) if args.variant else m.variants
        )
        bench = (args.bench or args.manifest.parent).resolve()
        extra = [args.home, args.cache, *(v.cache for v in variants)]
        check_outputs([bench, *(d for d in extra if d)], m.sources)
        reuse = _reuse_flags(args.reuse, m)
    except ManifestError as err:
        logger.error("%s", err)
        return 2
    except (OSError, ValueError) as err:  # JSONDecodeError is a ValueError
        logger.error("%s", err)
        return 2
    with run_log(bench, logging.DEBUG if args.verbose else logging.INFO):
        try:
            with stop_signals_as_interrupt(), bench_lock(machine_lock()):
                os.environ.update(bench_env(bench, args.home, args.cache))
                if os.environ.pop(
                    "CUTPOINT_CONFIG", None
                ):  # the bench home's config.json, not yours
                    logger.warning(
                        "CUTPOINT_CONFIG is set and ignored: the bench and its runs read the bench "
                        "home's config.json"
                    )
                reset_state()  # the config of the bench home from here on
                results = run_bench(
                    m,
                    bench,
                    variants,
                    holdout=args.holdout,
                    rerun=args.rerun,
                    reuse=reuse,
                    cache=Path(os.environ["CUTPOINT_CACHE_DIR"]),
                    interval=args.sample_interval,
                    ollama_url=sampler_ollama_url() if args.sample_interval > 0 else None,
                    runs=args.runs,
                    seed=args.seed,
                    min_overlap=args.min_overlap,
                    argv=sys.argv[1:] if argv is None else list(argv),
                    kill_tolerance=args.kill_tolerance,
                )
                comparisons = [
                    compare_results(results[0], r, rules, args.holdout) for r in results[1:]
                ]
                report = render_report(results, comparisons)
                out_dir = bench / "results"
                out_dir.mkdir(parents=True, exist_ok=True)
                stamp = results[0]["created"]
                for r in results:
                    path = out_dir / f"{stamp}-{r['variant']['name']}.json"
                    path.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
                    logger.info("Wrote %s", path)
                report_path = out_dir / f"{stamp}-report.md"
                report_path.write_text(report, encoding="utf-8")
                logger.info("Wrote %s", report_path)
        except BenchBusyError as err:
            logger.error("%s", err)
            return 1
        except KeyboardInterrupt:
            logger.error("Interrupted; finished runs keep their stamps, so a re-run reuses them")
            return 130
        except (OSError, ValueError) as err:
            logger.error("%s: %s", type(err).__name__, err)
            return 1
    print(report)
    return gate_exit([c["gate"]["verdict"] for c in comparisons], args.advice)


if __name__ == "__main__":
    sys.exit(main())
