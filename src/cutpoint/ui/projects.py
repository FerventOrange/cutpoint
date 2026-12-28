"""Projects, their sources, moments, exports and resume state for ``cutpoint ui``."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import os
import re
import subprocess
import sys
import threading
import time
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, cast

from fastapi import HTTPException

from cutpoint import (
    cache,
    folders,
    insta360,
    jsonout,
    progress,
    projectdelete,
    runstate,
    stage,
    state,
    tsrepair,
    winvol,
)
from cutpoint.assemble import check_joins, sequence_joins
from cutpoint.assistant import context as ai_context
from cutpoint.assistant import ops as ai_ops
from cutpoint.clips import MIN_EXPORT_S
from cutpoint.config import (
    _remap_excluded,
    _strip_prefix,
    get_config,
    is_foreign_windows,
    norm_path,
    projects_dir,
    remap_source,
    source_path,
    unc_path,
)
from cutpoint.pano import x3
from cutpoint.projectfiles import (
    CRASHES,
    EVENTS_JSON,
    HIGHLIGHTS,
    MANIFEST,
    PANO_TIMINGS,
    check_candidates,
)
from cutpoint.segments import MAX_SEGMENTS, check_segments
from cutpoint.styles import ACTION_CAM
from cutpoint.ui.analysis import settle_context
from cutpoint.ui.common import (
    BUSY_TEXT,
    EVENT_KINDS,
    EVENTS_MAX,
    FINAL_FILE,
    MAX_EXCLUDES,
    MAX_GLOB,
    MAX_INPUTS,
    MEDIA_LOOKUP_S,
    META_FILE,
    RESUME_CHECK_S,
    SAFE_NAME,
    SOURCES_CACHE_MAX,
    SOURCES_CACHE_S,
    UI_DIR,
    PartlyDeleted,
    bad,
    cutpoint_cmd,
    finite_number,
    job_env,
    logger,
)
from cutpoint.ui.files import (
    _highlights,
    _inside,
    _is_project,
    _load,
    _own,
    _read_locked,
    _typed_path,
    _ui_folder,
    _values,
    partly_deleted,
    picked_filters,
    picked_inputs,
    read_meta,
    save_analysis_options,
)
from cutpoint.ui.jobs import parse_result
from cutpoint.ui.media import Media
from cutpoint.utils import (
    PANO_EXTS,
    VIDEO_EXTS,
    clip_files,
    file_stamp,
    find_videos,
    matches_glob,
    safe_is_file,
)


def project_dir(pid: str, *, partly: bool = False) -> Path:
    """The project folder ``pid`` (a direct child of the projects folder), else 404; 409 while
    it is being deleted, and 409 (:func:`refuse_partly_deleted`) for a partly deleted one unless
    ``partly`` (the list, its delete plan, Delete and Show folder take one)."""
    root = projects_dir()
    if not pid or pid.startswith(".") or any(c in pid for c in "/\\\0") or pid != pid.strip():
        raise bad("unknown project", 404)
    p = root / pid
    if p in DELETING:
        raise bad("this project is being deleted", 409)
    try:
        real = p.resolve()
        # the exact on-disk name: Windows also opens case and trailing-dot variants, and a
        # case-insensitive macOS volume keeps the typed case in resolve(). A name listed in
        # the other Unicode form (HFS+) is taken only if it is the very file the typed name
        # opens (a symlink or another folder of that name is not), and the exact name wins.
        ok = p.is_dir() and real.parent == root.resolve() and real.name == pid
        if ok:
            listed = os.listdir(root)  # noqa: PTH208
            if pid not in listed and not pid.isascii():
                want = unicodedata.normalize("NFC", pid)
                for n in listed:
                    if unicodedata.normalize("NFC", n) == want and os.path.samestat(
                        os.lstat(root / n), os.lstat(p)
                    ):
                        pid, p = n, root / n  # the listed spelling: DELETING and jobs use it
                        if p in DELETING:
                            raise bad("this project is being deleted", 409)
                        break
            ok = pid in listed
    except OSError:
        ok = False
    if not ok or not _is_project(p):
        raise bad("unknown project", 404)
    if not partly:
        refuse_partly_deleted(p)
    return p


def refuse_partly_deleted(p: Path) -> None:
    """409 when ``p`` is a partly deleted project (:func:`~cutpoint.ui.files.partly_deleted`):
    nothing but its delete may read or change it, so no job starts in it and its ``ui/meta.json``
    (the marker) is never written over."""
    if partly_deleted(p) is not None:
        raise PartlyDeleted


DELETING: set[Path] = set()  # projects being deleted now (under ``Jobs.lock``): see project_dir
# projects whose ranking is being applied now (under ``Jobs.lock``): no job starts on them
RERANKING: set[Path] = set()


class _Storage:
    """Which paths lie on storage that can hang, seen from the projects folder ``root``; told
    from the path alone, without asking the storage."""

    def __init__(self, root: Path) -> None:
        # where network file systems are mounted; on macOS every volume but the system's
        self.mounts: list[str] = []
        if sys.platform == "darwin":
            with contextlib.suppress(OSError), os.scandir("/Volumes") as volumes:
                self.mounts = [v.path for v in volumes if not v.is_symlink()]
        elif sys.platform != "win32":
            with contextlib.suppress(OSError):
                text = Path("/proc/mounts").read_text(encoding="utf-8", errors="replace")
                for line in text.splitlines():
                    fields = line.split()
                    if len(fields) > 2 and fields[2] in stage._NETWORK_FS:
                        self.mounts.append(fields[1].replace("\\040", " "))
        self.home = self._place(os.path.realpath(root) if self.mounts else str(root))

    def _place(self, path: str) -> str | None:
        """The network mount, or on Windows the server or drive, that holds ``path``; None for
        local storage, which on Windows takes in this machine's shares (``\\\\localhost``): the
        projects folder and a source there are compared, in any spelling of either (#1982)."""
        absolute = os.path.abspath(projectdelete.plain_path(path))  # noqa: PTH100
        if sys.platform != "win32":
            inside = [m for m in self.mounts if (absolute + "/").startswith(m.rstrip("/") + "/")]
            return max(inside, key=len, default=None)
        if projectdelete.on_fixed_drive(absolute):
            return None
        drive = os.path.splitdrive(unc_path(absolute))[0].lower().replace("/", "\\")
        if not drive.startswith("\\\\"):
            return drive
        host = drive.rsplit("\\", 1)[0]
        return None if host == "\\\\localhost" else host

    def remote(self, path: str) -> bool:
        return self._place(path) is not None

    def elsewhere(self, path: str) -> bool:
        """``path`` is on network or removable storage that does not hold the projects, so it is
        no file of a project."""
        return (place := self._place(path)) is not None and place != self.home


def valid_text(text: str) -> str:
    """``text`` as valid Unicode (a name Windows or Linux allows may not be), to send as JSON."""
    return text.encode("utf-8", "replace").decode()


def plain_text(text: str) -> str:
    """``text`` on one line and valid Unicode."""
    return valid_text(" ".join(text.split()))


def _links(folder: str, rule: projectdelete.SourceFolder, storage: _Storage) -> list[str]:
    """Where the video links in ``folder`` point, and the junctions ``find_videos`` goes into:
    what a project reads through its source folder but has elsewhere."""
    found: list[str] = []
    real = projectdelete.source_key(folder)
    stack = [] if storage.remote(real) else [real]
    while stack:
        here = stack.pop()
        try:
            with os.scandir(here) as entries:
                for e in entries:
                    if e.is_symlink():
                        if os.path.splitext(e.name)[1].lower() in rule.exts:  # noqa: PTH122
                            target = projectdelete.plain_path(os.readlink(e.path))  # noqa: PTH115
                            to = os.path.join(here, target)  # noqa: PTH118
                            if not storage.elsewhere(to):
                                found.append(to)
                    elif not rule.recursive or not e.is_dir(follow_symlinks=False):
                        continue
                    elif e.is_junction():
                        found.append(e.path)
                    elif not storage.remote(e.path) and not projectdelete.skipped_folder(
                        e.path, rule.exclude
                    ):
                        stack.append(e.path)
        except OSError:  # a file, or missing or unreadable: the listing finds nothing there
            continue
    return found


def _remap_rest(path: str, old: str, storage: _Storage) -> str | None:
    """:func:`_strip_prefix`, which resolves ``old``; on storage that can hang and does not hold the
    projects (an offline drive, often) ``old`` is compared only as spelled and in UNC form."""
    if is_foreign_windows(old) or not storage.elsewhere(old):
        return _strip_prefix(path, old)
    absolute = os.path.abspath(old)  # noqa: PTH100
    for text in (path, unc_path(path)):
        low = norm_path(text)
        for form in (norm_path(absolute), norm_path(unc_path(absolute))):
            if low == form or low.startswith(form + os.sep):
                return str(Path(text))[len(form) :].lstrip("\\/")
    return None


LOCK_WAIT_S = 2.0  # all the waiting for locked files of one protected_sources call


class _LockWait:
    """Reads project files, waiting for locked ones at most ``LOCK_WAIT_S`` in all."""

    def __init__(self) -> None:
        self.left = LOCK_WAIT_S

    def read(self, file: Path, wait: bool) -> Any:
        for attempt in range(cache.REPLACE_ATTEMPTS):
            try:
                return _read_locked(file)
            except PermissionError:
                pause = min(0.05 * 2**attempt, self.left)
                if not wait or pause <= 0 or attempt == cache.REPLACE_ATTEMPTS - 1:
                    raise
                self.left -= pause
                time.sleep(pause)
        raise AssertionError("unreachable")


def _read_there(d: Path, name: str, locks: _LockWait, wait: bool = True) -> dict[str, Any] | None:
    """The object in the project file ``d / name``; None when there is no such file.

    Raises:
        ValueError: It is there but cannot be read (with ``wait`` also after a short wait for a
            lock), is not a JSON object or is a link out of the project.
    """
    file = d / name
    try:
        if not _inside(d, name):
            raise FileNotFoundError
        data = locks.read(file, wait)
    except FileNotFoundError as err:
        if os.path.lexists(file):
            raise ValueError(f"{file} is a link that cannot be used") from err
        return None
    except OSError as err:
        raise ValueError(f"{file} cannot be read: {err}") from err
    except ValueError as err:
        if isinstance(err.__cause__, NotADirectoryError):  # a file named ui
            return None
        raise
    if not isinstance(data, dict):
        raise ValueError(f"{file} is not a JSON object")
    return data


DAMAGED_META_TEXT = (
    f"This project's {META_FILE} cannot be read, so Cutpoint did not write over it and nothing "
    "was changed. Delete the project, or analyze its videos again in a new project."
)


def meta_to_change(p: Path) -> dict[str, Any]:
    """``p``'s ``ui/meta.json`` for a change to be merged into, read as :func:`protected_sources`
    reads it: {} when there is none (a command-line project gets one). 409 when a link takes it
    outside the project (:func:`_own`), and :data:`DAMAGED_META_TEXT` when it is there but cannot
    be read as a JSON object: the change would write over the name and sources it may still hold
    (#2154). :func:`read_meta` gives {} for such a file, so the page still opens the project."""
    _own(p, META_FILE)
    try:
        return _read_there(p, META_FILE, _LockWait()) or {}
    except ValueError:
        raise bad(DAMAGED_META_TEXT, 409) from None


# per highlights.json: its file_stamp (mtime, size, file id) when it was last read in full and
# whether it was damaged then, so the project list parses a large one again only once it changed
_HIGHLIGHTS_CHECKED: dict[Path, tuple[tuple[int, int, int], bool]] = state.register_container(
    __name__, "_HIGHLIGHTS_CHECKED", {}
)


def _content(d: Path, name: str, locks: _LockWait) -> tuple[dict[str, Any] | None, bool | None]:
    """``(object, damaged)`` of the project file ``d / name`` (:func:`_read_there`): damaged True
    when it was read and is not valid, False when valid or missing, None (not known, so not
    damaged) when it could not be opened or read: any OSError, such as another program holding
    it or it not being ours to read (a PermissionError, which :class:`_LockWait` retries), an I/O
    error, a dropped network share or a path too long, or when it is a folder (checked first:
    Windows refuses to open one with a PermissionError, which would cost a wait). A link that
    cannot be used (dangling, or out of the project) comes as a FileNotFoundError: damaged."""
    if (d / name).is_dir():
        return None, None
    try:
        return _read_there(d, name, locks), False
    except ValueError as err:
        cause = err.__cause__
        if isinstance(cause, OSError) and not isinstance(cause, FileNotFoundError):
            return None, None
        return None, True


def _highlights_damaged(d: Path, locks: _LockWait) -> bool:
    """``d``'s ``highlights.json`` was read and cannot be used as the page uses it
    (:func:`~cutpoint.ui.files._highlights`); False when it is missing, a folder, or could not
    be opened or read (:func:`_content`), which is not cached: it is read again next time."""
    file = d / HIGHLIGHTS
    stamp = file_stamp(file)
    if stamp is not None and (seen := _HIGHLIGHTS_CHECKED.get(file)) and seen[0] == stamp:
        return seen[1]
    read, damaged = _content(d, HIGHLIGHTS, locks)
    if damaged is None:
        return False
    if read is not None:
        try:
            check_candidates(read, file)
        except ValueError:
            damaged = True
    if stamp is not None:
        _HIGHLIGHTS_CHECKED[file] = (stamp, damaged)
    return damaged


def damaged_view(d: Path, run: dict[str, Any] | None, locks: _LockWait) -> dict[str, Any] | None:
    """How the project list marks project ``d`` when its ``ui/meta.json`` or ``highlights.json``
    was read and is not valid (#1951): ``{"files": [names], "text": str}``, the text naming
    the files and what the user can do. None when both are valid, missing or could not be
    opened (:func:`_content`), and while a run holds the project (:func:`project_busy`): it may
    be writing them, so neither is read then."""
    if project_busy(d, run):
        return None
    files: list[str] = []
    meta, meta_damaged = _content(d, META_FILE, locks)
    if meta_damaged:
        files.append(META_FILE)
    if _highlights_damaged(d, locks):
        files.append(HIGHLIGHTS)
    if not files:
        return None
    if META_FILE in files:
        choices = "Delete the project, or analyze the videos again in a new project."
    elif meta_damaged is None or picked_inputs(meta or {}):
        # ui/meta.json not read now (meta_damaged None): its videos are unknown, not missing
        choices = "Analyze the videos again, or delete the project."
    else:  # no videos recorded (a command-line project): nothing to analyze again here
        choices = "Make a new project from the videos, or delete this one."
    return {"files": files, "text": f"Its {' and '.join(files)} cannot be read. {choices}"}


def _all_paths(values: Any) -> bool:
    return isinstance(values, list) and all(isinstance(x, str) and x for x in values)


def _check_meta(meta: dict[str, Any]) -> None:
    """Raises ValueError when ``ui/meta.json`` names its inputs in a shape Cutpoint never writes."""
    inputs, source = meta.get("inputs"), meta.get("source")
    if not (inputs is None or _all_paths(inputs)) or not (
        source is None or isinstance(source, str)
    ):
        raise ValueError("no valid inputs")


def _check_sources(hl: dict[str, Any], file: Path) -> None:
    """Raises ValueError when the ``highlights.json`` object ``hl`` does not tell its sources."""
    sources, st = hl.get("sources"), hl.get("settings")
    inputs = st.get("inputs") if isinstance(st, dict) else st
    if (
        not isinstance(sources, list)
        or not _all_paths([s.get("path") if isinstance(s, dict) else None for s in sources])
        or not (inputs is None or _all_paths(inputs))
    ):
        raise ValueError(f"{file} has no valid sources")


def _any_style(argv: list[str]) -> list[str]:
    """``argv`` with a built-in style for each ``--style``: the recorded one may be deleted. The
    option itself stays, as it can end the values of the one before (``--scan A --style X p``)."""
    out = list(argv)
    for i, arg in enumerate(argv):
        if arg == "--":
            break
        name, eq, _ = arg.partition("=")
        if len(name) > 3 and "--style".startswith(name):  # argparse takes a short spelling too
            if eq:
                out[i] = f"{name}={ACTION_CAM}"
            elif i + 1 < len(argv):
                out[i + 1] = ACTION_CAM
    return out


def _run_inputs(
    rec: dict[str, Any] | None, d: Path
) -> list[tuple[str, tuple[list[str], bool] | None]]:
    """The inputs of the unfinished run that ``rec``, the ``progress.json`` of ``d``, records, each
    with its ``(--exclude, --recursive)``.

    Raises:
        ValueError: The record does not tell them.
    """
    if rec is None or rec.get("status") == "done":  # as _is_project
        return []
    runstate.check_resumable(rec, d)
    from cutpoint import cli  # noqa: PLC0415 (only for such a project)

    try:
        a = cli.build_parser(quiet=True).parse_args(_any_style(rec["argv"]))
    except SystemExit as err:  # the command line of another version
        raise ValueError("unknown command line") from err

    def full(path: str) -> str:
        return path if is_foreign_windows(path) else os.path.join(rec["cwd"], path)  # noqa: PTH118

    if scan := getattr(a, "scan", None):  # 360 analyze: camera folders
        return [(full(x), None) for x in scan]
    filters = (getattr(a, "exclude", None) or [], getattr(a, "recursive", False))
    return [(full(x), filters) for x in getattr(a, "inputs", [])]


def protected_sources(deleting: Path) -> projectdelete.Sources:
    """Every source video or folder that a project under the projects folder reads (its picked
    inputs and the sources of its analysis), as recorded and where ``source_remap`` reads it,
    and how its source folders are listed: deleting a project never removes one.

    An analysed project ``deleting`` protects only what it recorded: the other videos a listing
    finds in its source folder may be its own finals and clips, which go with it.

    A project whose first analysis has not finished has the inputs of its recorded command. Another
    project with a file that should tell its sources but cannot be used is in ``unknown``.

    The storage of a source is not asked when it could hang and cannot hold the projects:
    a network or removable drive on Windows, and elsewhere a network mount that only
    ``source_remap`` or a link leads to. The old side of a ``source_remap`` entry is not
    asked on storage that can hang and does not hold the projects."""
    try:
        projects = sorted(d for d in projects_dir().iterdir() if d.is_dir())
    except OSError as err:  # the sources are unknown: nothing may go
        raise bad(f"could not read the projects folder: {err.strerror or err}", 500) from err
    found = projectdelete.Sources()
    storage = _Storage(projects_dir())
    remap, excluded = get_config().source_remap, get_config().source_remap_exclude
    scanned: set[tuple[str, projectdelete.SourceFolder]] = set()
    locks = _LockWait()

    def ask(path: str) -> bool:  # elsewhere source_key has asked the disk already
        return sys.platform != "win32" or not storage.elsewhere(path)

    def remapped(rule: projectdelete.SourceFolder, root: str) -> projectdelete.SourceFolder:
        return dataclasses.replace(rule, root=root, remapped=True)

    def add_folder(path: str, rule: projectdelete.SourceFolder) -> None:
        found.add_folder(path, rule, check=ask(path))
        todo = [path]
        while todo:
            folder = todo.pop()
            if (folder, rule) in scanned:
                continue
            scanned.add((folder, rule))
            for to in _links(folder, rule, storage):
                if os.path.splitext(to)[1].lower() in rule.exts:  # noqa: PTH122
                    found.add(to, rule.who, check=ask(to))
                else:  # a junction
                    found.add_folder(to, rule, check=ask(to))
                    todo.append(os.path.realpath(to))

    def add(path: str, who: str, rule: projectdelete.SourceFolder | None) -> None:
        found.add(path, who, check=ask(path))
        if rule:
            add_folder(path, rule)
        for old, new in remap:
            rest = _remap_rest(path, old, storage)
            if rest is None:
                below = _below(old, path) if rule else None
                if not rule or below is None or storage.elsewhere(new):
                    continue
                # only a part of the source folder is read elsewhere
                if rule.recursive or len(Path(below).parts) == 1:
                    if Path(old).suffix.lower() in rule.exts:
                        found.add(new, who, check=ask(new))
                    if rule.recursive:
                        if storage.elsewhere(old):
                            root = os.path.normcase(os.path.abspath(old))  # noqa: PTH100
                        else:
                            root = projectdelete.source_key(old)
                        add_folder(new, remapped(rule, root))
                continue
            target = os.path.join(new, rest) if rest else new  # noqa: PTH118
            if not storage.elsewhere(target):
                if not (excluded and _remap_excluded(path)):
                    found.add(target, who, check=ask(target))
                if rule:
                    add_folder(target, remapped(rule, projectdelete.source_key(path)))
            break  # remap_source uses the first prefix that matches

    for d in projects:
        try:
            os.lstat(d / UI_DIR)
        except FileNotFoundError:
            pass
        except OSError:  # a folder Cutpoint may not enter (lost+found), not known as a project
            continue
        meta: dict[str, Any] = {}
        hl: dict[str, Any] = {}
        run: list[tuple[str, tuple[list[str], bool] | None]] = []
        broken = None
        try:
            meta = _read_there(d, META_FILE, locks) or {}
            _check_meta(meta)
        except ValueError:
            broken = f"{META_FILE} cannot be read"
        parsed = False  # highlights.json reads: when it fails then, it is only incomplete
        try:
            if (read := _read_there(d, HIGHLIGHTS, locks, wait=not broken)) is not None:
                check_candidates(read, d / HIGHLIGHTS)  # as _highlights
                hl, parsed = read, True
                _check_sources(hl, d / HIGHLIGHTS)
        except ValueError:
            # valid JSON that does not tell its sources is incomplete, not unreadable (#1951)
            why = "is incomplete" if parsed else "cannot be read"
            read, broken = {}, broken or f"{HIGHLIGHTS} {why}"
        if read is None:
            why = "cannot be read"
            try:
                rec = _read_there(d, runstate.FILE, locks, wait=not broken)
                why = "does not tell its sources"
                run = _run_inputs(rec, d)
            except ValueError:
                if not picked_inputs(meta):
                    broken = broken or f"{runstate.FILE} {why}"
        folder = plain_text(d.name)
        who = plain_text(str(meta.get("name") or d.name))
        shown = who if who == folder else f"{who} (folder {folder})"
        if broken and d != deleting:
            found.unknown.append(f"project {shown}: its {broken}")
        st = hl.get("settings")
        st = st if isinstance(st, dict) else {}
        ex = st.get("exclude")
        recorded = (
            [g for g in ex if isinstance(g, str)] if isinstance(ex, list) else [],
            st.get("recursive") is True,
        )
        picked = picked_filters(meta)
        if not any(picked):  # as a new analysis from the page: routes.jobs.analyze_args
            picked = recorded
        exts = frozenset(PANO_EXTS if meta.get("kind") == "360" else VIDEO_EXTS)
        inputs = st.get("inputs")
        sources = hl.get("sources")
        sources = sources if isinstance(sources, list) else []
        sources = [s.get("path") for s in sources if isinstance(s, dict)]
        own = d == deleting and any(isinstance(x, str) and x for x in sources)
        raw = [
            *((x, picked) for x in picked_inputs(meta)),
            *((x, recorded) for x in (inputs if isinstance(inputs, list) else [])),
            *((x, None) for x in sources),
            *run,
        ]
        for path, filters in raw:
            if not isinstance(path, str) or not path:
                continue
            rule = None
            if filters and not own:
                rule = projectdelete.SourceFolder(who, filters[1], tuple(filters[0]), exts)
            try:
                if rule and rule.exclude:
                    rule = dataclasses.replace(rule, root=projectdelete.source_key(path))
                add(path, who, rule)
            except OSError:  # what this source protects is not known: as a damaged project
                if not broken and d != deleting:
                    broken = "sources cannot be checked"
                    found.unknown.append(f"project {shown}: its {broken}")
            except ValueError:
                pass
    return found


def _below(path: str, folder: str) -> str | None:
    """The part of ``path`` below ``folder``, or None (by path alone: neither is asked)."""
    if is_foreign_windows(path) or is_foreign_windows(folder):
        return _strip_prefix(path, folder) or None
    a, b = (os.path.normcase(unc_path(os.path.abspath(x))) for x in (path, folder))  # noqa: PTH100
    b = b.rstrip(os.sep) + os.sep
    return a[len(b) :] if a.startswith(b) else None


def _under(path: str, roots: list[str]) -> bool:
    """``path`` is one of ``roots`` or inside one (checked on both spelled and real paths)."""

    def forms(x: str) -> set[str]:
        return {os.path.normcase(os.path.abspath(x)), os.path.normcase(os.path.realpath(x))}  # noqa: PTH100

    for root in roots:
        for r in forms(root):
            if any(c == r or c.startswith(r.rstrip(os.sep) + os.sep) for c in forms(path)):
                return True
    return False


def _listed_folder(folder: Path) -> Path:
    """Where a picked folder is listed: in place, else at its ``source_remap`` target, as
    ``analyze`` lists it."""
    return folder if os.path.exists(folder) else remap_source(folder)  # noqa: PTH110 - any OSError: missing


def _pano_folder(source: str | Path) -> Path:
    """The camera folder of a 360 project's picked source: the folder, or a picked file's."""
    src = Path(str(source))
    return src.parent if src.suffix.lower() in PANO_EXTS else src


def find_picked(inputs: list[str], exclude: list[str], recursive: bool) -> list[Path]:
    """The videos ``analyze`` finds in ``inputs``, de-duplicated in input order. As ``analyze``
    does, a missing input is listed at its ``source_remap`` target: the videos keep the original
    spelling, and ``exclude`` is matched against it.

    Raises:
        OSError: If an input cannot be listed (missing, unreadable, stale mount).
    """
    found: list[Path] = []
    for x in inputs:
        target = Path(x)
        io = _listed_folder(target)
        if io == target:
            found += find_videos([target], exclude=exclude, recursive=recursive)
            continue
        base, orig = io.resolve(), target.resolve()
        for read in find_videos([io], recursive=recursive):
            f = orig / read.relative_to(base) if read.is_relative_to(base) else read
            # source_remap_exclude: it would be read at the missing original
            if not matches_glob(f, exclude) and remap_source(f) != f:
                found.append(f)
    return list(dict.fromkeys(found))


def source_entries(
    p: Path, hl: dict[str, Any] | None, listed: list[Path | str] | None = None
) -> list[dict[str, Any]]:
    """The project's playable-in-principle sources: ``[{path, id, name, duration}]``. The picked
    inputs it lists itself (before their analysis) are added to ``listed``, followed by the error
    message when that listing failed."""
    meta = read_meta(p)
    pano = meta.get("kind") == "360"
    picked = picked_inputs(meta)
    if picked:
        roots = [str(_pano_folder(x)) for x in picked] if pano else picked
    else:  # command-line project: the inputs its analysis recorded
        roots = [str(x) for x in ((hl or {}).get("settings") or {}).get("inputs") or []]
    paths: dict[str, float | None] = {}
    for s in (hl or {}).get("sources") or []:
        if isinstance(s, dict) and isinstance(s.get("path"), str):
            dur = s.get("duration")
            paths.setdefault(s["path"], dur if isinstance(dur, (int, float)) else None)
    if not paths and picked:
        if listed is not None:
            listed.extend(map(Path, picked))
        try:
            if pano:  # one .lrv per clip 360 analysis can use (those of meta.clips, if set)
                only = meta.get("clips") or None
                _, clips, _ = inspect_source(Path(picked[0]))
                found = [
                    g["lrv"]
                    for g in (clips[n] for n in _usable(clips))
                    if not only or any(_clip_wanted(g, w) for w in only)
                ]
            else:
                found = find_picked(picked, *picked_filters(meta))
            paths = dict.fromkeys(map(str, found))
        except OSError as err:  # find_videos: missing, unreadable, stale mount
            if listed is not None:
                listed.append(str(err))
    return [
        {
            "path": path,
            "id": hashlib.sha1(path.encode()).hexdigest()[:12],
            "name": Path(path).name,
            "duration": dur,
        }
        for path, dur in paths.items()
        if Path(path).is_absolute()
        and Path(path).suffix.lower() in (VIDEO_EXTS | {".lrv"} if pano else VIDEO_EXTS)
        and _under(path, roots)
    ]


class Sources:
    """Each project's :func:`source_entries`, kept while its inputs are unchanged, so media
    requests (each Range request, each still) do not reread and rescan a network share.

    The list depends only on ``ui/meta.json``, ``highlights.json`` and, before an analysis, the
    entries of the picked inputs; a folder's mtime changes when an entry directly inside it is
    added, removed or renamed. So a hit costs a stat per file and input, and any change to them
    rebuilds it, as does a change to ``source_remap`` or ``source_remap_exclude`` (``get_config``
    rereads an edited ``config.json``). ``SOURCES_CACHE_S`` bounds what stats cannot see (a
    sub-folder of a ``--recursive`` project changed, a link under a source retargeted, a
    filesystem with coarse mtimes). Callers must not change the entries."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        # project folder -> (built at, files stamped, their stamps, remap settings, entries);
        # oldest use first
        self.kept: dict[str, tuple[float, list[Path], list[Any], Any, list[dict[str, Any]]]] = {}

    def entries(self, p: Path) -> list[dict[str, Any]]:
        return self.listing(p)[0]

    def listing(self, p: Path) -> tuple[list[dict[str, Any]], str | None]:
        """``(entries, why the picked folder could not be listed or None)``."""
        key = str(p)
        with self.lock:
            hit = self.kept.get(key)
        cfg = get_config()
        remap = (cfg.source_remap, cfg.source_remap_exclude)
        if (
            hit is not None
            and time.monotonic() - hit[0] < SOURCES_CACHE_S
            and hit[3] == remap
            and [file_stamp(f) for f in hit[1]] == hit[2]
        ):
            with self.lock:
                if self.kept.get(key) is hit:
                    self.kept[key] = self.kept.pop(key)  # recently used: evicted last
            return hit[4], None
        # Each file is stamped before it is read: a change made meanwhile shows on the next request.
        files = [p / f"{UI_DIR}/meta.json", p / HIGHLIGHTS]
        at, stamps = time.monotonic(), [file_stamp(f) for f in files]
        meta = read_meta(p)
        picked = picked_inputs(meta)
        if picked and meta.get("kind") == "360":
            picked = [str(_pano_folder(picked[0]))]  # its .lrv files are listed, a file's too
        files += [_listed_folder(Path(x)) for x in picked]
        stamps += [file_stamp(f) for f in files[2:]]
        listed: list[Path | str] = []
        entries = source_entries(p, _highlights(p), listed)
        n = 2 + len(picked) if listed else 2  # the picked inputs count only while listed
        error = next((x for x in listed if isinstance(x, str)), None)
        with self.lock:
            self.kept.pop(key, None)
            if error is not None:  # an input could not be listed: the next request lists again
                return entries, error
            self.kept[key] = (at, files[:n], stamps[:n], remap, entries)
            while len(self.kept) > SOURCES_CACHE_MAX:
                del self.kept[next(iter(self.kept))]
        return entries, None

    def forget(self, p: Path) -> None:
        """Drop the kept list of the project folder ``p`` (it was deleted)."""
        with self.lock:
            self.kept.pop(str(p), None)


class MediaLookups:
    """The project folder (:func:`project_dir`) and source list (:class:`Sources`) the media
    routes serve from, kept for ``MEDIA_LOOKUP_S`` per project: a browser opens a fragmented MP4
    with hundreds of Range requests, and on a network share each folder check costs ~10 ms, so
    rechecking it for each one stalled playback ~16 s (#1014).

    Only found projects are kept: an unknown project is checked on every request (404). A project
    being deleted answers 409 at once (``DELETING`` is checked before the kept answer), and
    :meth:`forget` drops it once deleted, so it is 404 right after an in-app delete. A folder
    deleted, moved or changed outside the app (or a source added or removed meanwhile) is seen
    within ``MEDIA_LOOKUP_S``."""

    def __init__(self, sources: Sources) -> None:
        self.sources = sources
        self.lock = threading.Lock()
        # (projects folder, project id) -> (checked at, project folder, its source entries, the
        # content keys of its sources seen so far: source path -> :meth:`Media.key`)
        self.kept: dict[
            tuple[str, str], tuple[float, Path, list[dict[str, Any]], dict[str, str]]
        ] = {}
        # bumped by each forget: a check that started before one keeps nothing
        self.gen = 0

    def find(self, pid: str, sid: str) -> tuple[Path, dict[str, Any]]:
        """``(project folder, source entry)``, else 404 (unknown project or source) or 409."""
        key = (str(projects_dir()), pid)
        now = time.monotonic()
        with self.lock:
            hit, gen = self.kept.get(key), self.gen
        if hit is not None and now - hit[0] < MEDIA_LOOKUP_S and hit[1] not in DELETING:
            p, entries = hit[1], hit[2]
        else:
            p = project_dir(pid)  # 404 or 409: nothing kept
            entries = self.sources.entries(p)
            with self.lock:
                self.kept = {k: v for k, v in self.kept.items() if now - v[0] < MEDIA_LOOKUP_S}
                if gen == self.gen:  # no delete finished meanwhile: this answer still holds
                    self.kept[key] = (now, p, entries, {})
        entry = next((s for s in entries if s["id"] == sid), None)
        if entry is None:
            raise bad("unknown source", 404)
        return p, entry

    def content_key(self, pid: str, path: str) -> str | None:
        """:meth:`Media.key` of the source ``path`` of project ``pid`` (after :meth:`find`),
        kept as long as the project's kept answer is (``MEDIA_LOOKUP_S``), so repeated requests
        stat the source once. A source that goes missing is seen at once by the route's own stat;
        a changed one within ``MEDIA_LOOKUP_S``. A missing source is not kept."""
        key = (str(projects_dir()), pid)
        with self.lock:
            hit = self.kept.get(key)
            if hit is not None and time.monotonic() - hit[0] < MEDIA_LOOKUP_S:
                seen = hit[3].get(path)
                if seen is not None:
                    return seen
            else:
                hit = None
        found = Media.key(remap_source(path))
        if found is not None and hit is not None:
            with self.lock:
                hit[3][path] = found
        return found

    def forget(self, p: Path) -> None:
        """Drop the kept answer for the project folder ``p`` (it was deleted)."""
        with self.lock:
            self.gen += 1
            self.kept = {k: v for k, v in self.kept.items() if v[1] != p}


# How ``Refusal.why`` starts for each cause of a copy that could not be made
# (tsrepair._make_copy), as the stable code the page words its notice from; any other: "unknown"
_REFUSED_CAUSES = (
    ("too little free space", "no_space"),
    ("ffmpeg failed", "ffmpeg"),
    ("ffprobe failed", "ffmpeg"),
    ("the copy was wrong", "ffmpeg"),
)

# (source path, content key) -> (checked at, its refused view): the sources poll asks for every
# source again and again, and each ask stats the source and reads a file of its cache folder
_REFUSED_SEEN: dict[tuple[str, str], tuple[float, dict[str, Any] | None]] = (
    state.register_container(__name__, "_REFUSED_SEEN", {})
)


def refused_view(path: str, key: str) -> dict[str, Any] | None:
    """What the page shows of a source whose clips the export refuses (#2197), None when it
    refuses none: from when (``from_s``), whether all of it (``all``), whether times before the
    join occur again so a preview can show the wrong picture (``repeats``), and ``reason``
    (``no_space`` | ``ffmpeg`` | ``unknown``). ``key``: its :meth:`Media.key`. Read for the
    recorded ``path`` as the export reads it, kept ``MEDIA_LOOKUP_S``."""
    now = time.monotonic()
    hit = _REFUSED_SEEN.get((path, key))
    if hit is not None and now - hit[0] < MEDIA_LOOKUP_S:
        return hit[1]
    # the same expression as the export's (clips.plan_clips): the cache folder is named from
    # the path's stem, which a Windows-recorded path has on a POSIX host only as source_path
    # parses it, so both must reach one folder
    found = tsrepair.refusal(cast("Path", source_path(path)))
    view = None
    if found is not None:
        why = found.why
        view = {
            "from_s": found.from_s,
            "all": found.from_s <= 0,
            "repeats": found.repeats,
            "reason": next((c for start, c in _REFUSED_CAUSES if why.startswith(start)), "unknown"),
        }
    _REFUSED_SEEN[path, key] = (now, view)
    return view


_REMOTE: dict[str, bool] = state.register_container(
    __name__, "_REMOTE", {}
)  # project folder -> stage.is_remote of it, for the page (#1014)


def on_network(p: Path) -> bool:
    """Whether the project folder ``p`` is likely on a network or removable drive, checked once
    per folder and run. Windows asks the drive type (a UNC path is remote), so a local drive
    other than C: to E: is not named; elsewhere, or if Windows cannot say,
    :func:`cutpoint.stage.is_remote`."""
    key = str(p)
    # read and return locals: a delete may drop the entry meanwhile (forget_network)
    if (hit := _REMOTE.get(key)) is not None:
        return hit
    remote = False
    try:
        if sys.platform == "win32":
            try:
                kind = winvol.drive_type(p.anchor)
                remote = kind in (winvol.DRIVE_REMOVABLE, winvol.DRIVE_REMOTE)
                _REMOTE[key] = remote
                return remote
            except OSError:
                pass
        remote = stage.is_remote(p)
    except (OSError, ValueError):
        remote = False
    _REMOTE[key] = remote
    return remote


def forget_network(p: Path) -> None:
    """Drop what :func:`on_network` found for the project folder ``p`` (it was deleted)."""
    _REMOTE.pop(str(p), None)


def source_folder(p: Path) -> Path | None:
    """The folder holding the project's videos: the deepest folder shared by its picked inputs
    (a file's parent), or for a command-line project by its recorded sources. Never client
    input."""
    picked = picked_inputs(read_meta(p))
    try:
        if picked:
            # A picked folder that is gone must not fall back to its parent; only files step up.
            folders = []
            for source in picked:
                x = remap_source(Path(source))
                missing_file = not x.exists() and x.suffix.lower() in VIDEO_EXTS | PANO_EXTS
                is_file = x.is_file() or missing_file
                folders.append(x.parent if is_file else x)
        else:
            entries = source_entries(p, _highlights(p))
            folders = [remap_source(Path(s["path"])).parent for s in entries]
        try:
            folder = Path(os.path.commonpath(folders)) if folders else None
        except ValueError:  # on different drives: there is no one folder to show
            return None
        return folder if folder is not None and folder.is_dir() else None
    except OSError:  # unreadable or stale (permissions, network share): treat as gone
        return None


def _secs(v: Any) -> float | None:
    """``v`` as a positive, finite number of seconds, else None."""
    v = finite_number(v)
    return v if v is not None and v > 0 else None


def analysis_took(p: Path, meta: dict[str, Any], hl: dict[str, Any] | None) -> float | None:
    """Wall-clock seconds of the last analysis. ``timings.total_s`` covers the flat analysis
    only (a re-rank keeps it and adds ``timings.rerank_s``), not the scan, events and camera
    paths of ``360 analyze``, so a 360 project's time is ``total_s`` in
    ``pano_timings.json`` (every analyze run since #564; a ``--views-only`` run, which leaves
    ``highlights.json`` alone, keeps the earlier analysis keys and time and adds
    ``views_only_s``); None when they are missing, as in an older file."""
    if meta.get("kind") == "360":
        pano = _load(p, PANO_TIMINGS)
        pano = pano if isinstance(pano, dict) else {}
        if _secs(pano.get("analyze_s")) is not None and (whole := _secs(pano.get("total_s"))):
            return whole
        return None
    timings = (hl or {}).get("timings")
    return _secs(timings.get("total_s")) if isinstance(timings, dict) else None


def analysis_stats(hl: dict[str, Any] | None, took: float | None) -> dict[str, float] | None:
    """Seconds of video the last analysis read, from highlights.json, and the seconds it
    ``took`` (#459, see ``analysis_took``); None when either is unknown."""
    # analyzed_s: the part a recovered or cut-short read covered, else the whole source
    parts = [
        _secs(s.get("analyzed_s", s.get("duration")))
        for s in (hl or {}).get("sources") or []
        if isinstance(s, dict)
    ]
    video = [v for v in parts if v is not None]
    if took is None or not video or len(video) < len(parts):
        return None
    return {"video_s": round(sum(video), 3), "took_s": took}


def validate_segments(
    raw: Any, sources: list[dict[str, Any]], media: Media
) -> list[dict[str, Any]]:
    """Check a review against the project's sources; return the cleaned segments (``exact``
    kept only when true, a row's edge settings, :data:`cutpoint.segments.ROW_FLAGS`, only
    when set)."""
    by_path = {s["path"]: s for s in sources}

    def duration(path: str) -> float | None:
        return by_path[path]["duration"] or media.duration(remap_source(path))

    def fail(rule: str, i: int, row: Any, **info: Any) -> HTTPException:
        at = f"segment {i}: "
        match rule:
            case "list":
                return bad("segments must be a list")
            case "count":
                return bad(f"at most {MAX_SEGMENTS} segments")
            case "object":
                return bad(f"{at}object expected")
            case "id":
                return bad(f"{at}id must be a unique string of 1-64 characters")
            case "source":
                return bad(f"{at}source is not part of this project")
            case "number":
                return bad(f"{at}{info['key']} must be a number")
            case "range":
                return bad(f"{at}needs 0 <= start and end at least {MIN_EXPORT_S}s after start")
            case "unreadable":
                return bad(f"{at}source cannot be read")
            case "past":
                return bad(f"{at}end {info['end']:g}s is past the source's {info['duration']:g}s")
            case "label":
                return bad(f"{at}label must be text of at most {ai_ops.LABEL_MAX} characters")
            case "flag":
                return bad(f"{at}{info['key']} must be true or false")
        return bad(f"{at}exact must be true or false")

    return check_segments(raw, has_source=by_path.__contains__, duration=duration, fail=fail)


def validate_joins(raw: Any) -> list[dict[str, str]]:
    """The cleaned ``joins`` of a review: a clip pair by segment id (``a`` then ``b``) and its
    ``transition``. The ids need not be in the sequence now: a pair a reorder separated keeps
    its choice for when the two are next to each other again."""
    try:
        return check_joins(raw)
    except ValueError as e:
        raise bad(str(e)) from None


def _joins_of(review: Any) -> list[dict[str, str]]:
    """The joins saved in a ``review.json`` document; [] when it has none or they are invalid."""
    try:
        return validate_joins(review.get("joins", []) if isinstance(review, dict) else [])
    except HTTPException:
        return []


def clip_joins(folder: Path, joins: list[dict[str, Any]]) -> list[dict[str, Any]]:
    r"""Each join of the clips in ``folder``, in clip order: the two files (``from``, ``to``),
    their manifest ``id``\ s (``a``, ``b``; None for a clip it does not list) and the review's
    ``transition`` for the pair, None when ``joins`` has no choice for it."""
    from cutpoint.planning import manifest_entries  # noqa: PLC0415

    files = clip_files(folder)
    entries = manifest_entries(folder, files)
    chosen = {(j["a"], j["b"]): j["transition"] for j in joins}
    out = []
    for x, y in pairwise(files):
        a, b = entries.get(x.name, {}).get("id"), entries.get(y.name, {}).get("id")
        out.append({"from": x.name, "to": y.name, "a": a, "b": b, "transition": chosen.get((a, b))})
    return out


def export_joins(folder: Path, joins: list[dict[str, str]]) -> list[dict[str, str]]:
    r"""The review's ``joins`` as ``assemble --joins`` entries for the clips in ``folder``,
    through its manifest's ``id``\ s. Only pairs next to each other in the clip order: the
    others use the global transition, which is no mismatch to warn about."""
    return sequence_joins(folder, joins)


def load_exports(p: Path) -> list[dict[str, Any]]:
    data = _load(p, f"{UI_DIR}/exports.json")
    items = data.get("exports") if isinstance(data, dict) else None
    return [
        e
        for e in items or []
        if isinstance(e, dict) and isinstance(e.get("dir"), str) and SAFE_NAME.fullmatch(e["dir"])
    ]


EXPORTS_FILE = f"{UI_DIR}/exports.json"
# A damaged ui/exports.json that record_export kept aside (#2156): no reader takes it for the
# record; project delete trashes it with the rest of ui/
KEPT_EXPORTS = re.compile(r"exports\.kept-(\d{8}-\d{6})(?:-(\d+))?\.json")


def kept_exports(p: Path) -> list[str]:
    """The names of the records of exports kept aside in ``p``'s ``ui/`` (:data:`KEPT_EXPORTS`),
    newest first: by the time in the name, then its number. One listing, no file read; none when
    ``ui`` is missing, unreadable or a link out of the project."""
    if not _inside(p, UI_DIR):
        return []
    try:
        with os.scandir(p / UI_DIR) as it:
            found = [
                (m.group(1), int(m.group(2) or 1), e.name)
                for e in it
                if (m := KEPT_EXPORTS.fullmatch(e.name)) and e.is_file(follow_symlinks=False)
            ]
    except OSError:
        return []
    return [name for *_, name in sorted(found, reverse=True)]


def _exports_there(p: Path) -> tuple[list[dict[str, Any]], bool] | str:
    """``p``'s ``ui/exports.json`` for :func:`record_export` to rewrite: ``(its entries,
    False)``, ``([], False)`` when there is none; ``(the entries load_exports would keep, True)``
    when it is damaged: read, but empty, not UTF-8 JSON, not an object whose ``exports`` is a
    list, or with an entry that is not an object whose ``dir`` is a plain name (the whole file
    is then kept aside: no entry of it is dropped unseen). Why it cannot be read when it is there
    but unreadable (locked after :data:`LOCK_WAIT_S`, no permission, an I/O error): such a file
    is not damaged, nothing may move or replace it."""
    try:
        data = _LockWait().read(p / EXPORTS_FILE, True)
    except FileNotFoundError:
        return [], False
    except OSError as err:  # still locked
        return err.strerror or str(err)
    except ValueError as err:
        if isinstance(err.__cause__, NotADirectoryError):  # a file named ui: the write refuses
            return [], False
        if isinstance(err.__cause__, OSError):
            return err.__cause__.strerror or str(err.__cause__)
        return [], True  # not UTF-8 JSON (an empty file too)
    items = data.get("exports") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return [], True
    good = [
        e
        for e in items
        if isinstance(e, dict) and isinstance(e.get("dir"), str) and SAFE_NAME.fullmatch(e["dir"])
    ]
    return good, len(good) != len(items)


def _keep_exports(p: Path) -> Path:
    """Rename ``p``'s damaged ``ui/exports.json`` to ``ui/exports.kept-<UTC time>.json``
    (:data:`KEPT_EXPORTS`), never over an earlier kept one; the path it is kept at.

    Raises:
        OSError: It could not be renamed (it stays as it is).
    """
    folder = p / UI_DIR
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    kept = folder / f"exports.kept-{stamp}.json"
    n = 1
    while os.path.lexists(kept):  # never over an earlier kept record
        n += 1
        kept = folder / f"exports.kept-{stamp}-{n}.json"
    (p / EXPORTS_FILE).rename(kept)
    return kept


def record_export(
    p: Path, name: str, how: Literal["replace", "append", "update"] = "replace", **fields: Any
) -> str | None:
    """Record the clips folder ``name`` of ``p`` in ``ui/exports.json`` (:func:`_exports_there`,
    then rewritten whole by ``cache.save_json``; 409 when a link takes the file out of the
    project). ``how``:

    - ``replace``: ``{"dir": name, **fields}`` becomes the latest export, an earlier entry of
      ``name`` dropped (``edit`` and a resumed run write the same folder again);
    - ``append``: appended as is (``clips`` and ``extend`` write a fresh folder each);
    - ``update``: ``fields`` set on the entries of ``name``, their order kept (``assemble``'s
      final).

    The jobs that call it run one at a time serverwide (:class:`cutpoint.ui.jobs.Jobs`: a job
    stays running until this returned), so no two read, keep aside or rewrite it at once.
    Returns the WARNING for the job's log when the record was not the one Cutpoint wrote (#2156):
    a damaged file is kept aside (:func:`_keep_exports`) and a new one written with the entries
    it could read and this export; an unreadable one is left as it is and this export is not
    recorded (the export itself is done; project delete goes by ``.cutpoint-written.json``, not
    by this record). None when it was recorded as always. A record step that fails otherwise (the
    new record cannot be written: a full disk, no permission on ``ui/``) never fails the finished
    export either: it returns the WARNING, naming a file kept aside in this call; the next export
    then starts a new record (there is no ``ui/exports.json`` to read).
    """
    file = _own(p, EXPORTS_FILE)
    kept: list[Path] = []
    try:
        return _record(p, file, name, how, fields, kept)
    except OSError as err:
        why = (
            f"{EXPORTS_FILE} could not be written ({err.strerror or err}), so {name} is not "
            "recorded; the export itself is done"
        )
    except Exception as err:  # not the export's failure: a finished export stays done
        logger.exception("%s: recording export %s failed", p.name, name)
        why = (
            f"{EXPORTS_FILE} could not be updated ({type(err).__name__}), so {name} is not "
            "recorded; the export itself is done"
        )
    if kept:
        why += f"; the earlier record is kept as {UI_DIR}/{kept[0].name}"
    logger.warning("%s: %s", p.name, why)
    return why


def _record(
    p: Path, file: Path, name: str, how: str, fields: dict[str, Any], kept_now: list[Path]
) -> str | None:
    """:func:`record_export` up to its last guard; a file kept aside goes into ``kept_now``."""
    there = _exports_there(p)
    if isinstance(there, str):
        why = (
            f"{EXPORTS_FILE} could not be read ({there}), so Cutpoint left it as it is and did "
            f"not record {name} in it; the export itself is done"
        )
        logger.warning("%s: %s", p.name, why)
        return why
    items, damaged = there
    warning = None
    if damaged:
        try:
            kept = _keep_exports(p)
        except OSError as err:
            why = (
                f"{EXPORTS_FILE} cannot be read as a record of exports and could not be kept "
                f"aside ({err.strerror or err}), so Cutpoint left it as it is and did not record "
                f"{name} in it; the export itself is done"
            )
            logger.warning("%s: %s", p.name, why)
            return why
        kept_now.append(kept)
        warning = (
            f"The earlier record of exports ({EXPORTS_FILE}) could not be read, so Cutpoint kept "
            f"it as {UI_DIR}/{kept.name} and started a new record with {name}"
        )
        logger.warning("%s: %s", p.name, warning)
    if how == "update":
        for e in items:
            if e["dir"] == name:
                e.update(fields)
    else:
        if how == "replace":
            items = [e for e in items if e["dir"] != name]
        items.append({"dir": name, **fields})
    cache.save_json(file, {"exports": items}, remake=True)
    return warning


def _events_sig(p: Path) -> str | None:
    """``<mtime_ns>-<size>`` of the project's ``events.json`` and ``crashes.json`` (joined by
    ``+``, a missing file skipped), which changes when a run rewrites either; None when both are
    missing."""
    parts = []
    for name in (EVENTS_JSON, CRASHES):
        try:
            st = (p / name).stat()
        except OSError:
            continue
        parts.append(f"{st.st_mtime_ns}-{st.st_size}")
    return "+".join(parts) or None


def _rail_events(p: Path) -> list[dict[str, Any]]:
    """The time-located events of ``events.json`` the trim rail marks, cut to ``{source, start,
    end, kind, type, label, confidence}``: sounds (``audio``), on-screen text (``ocr``), camera
    telemetry such as crashes and talk stretches (``text``, labelled with their
    ``dialogue_title`` when they have one), plus the crashes of ``crashes.json`` that no
    telemetry crash of events.json already covers (``kind`` telemetry, ``type`` crash). No model
    descriptions and no coverage spans. At most ``EVENTS_MAX`` (the most confident), by start.
    [] when there are none or the files are unreadable."""
    doc = _load(p, EVENTS_JSON)
    raw = doc.get("events") if isinstance(doc, dict) else None
    out = []
    for e in raw if isinstance(raw, list) else []:
        if not isinstance(e, dict) or not isinstance(e.get("source"), str):
            continue
        if e.get("kind") not in EVENT_KINDS or str(e.get("type", "")).startswith("coverage"):
            continue
        start, end = finite_number(e.get("start")), finite_number(e.get("end"))
        conf = finite_number(e.get("confidence"))
        if start is None or end is None:
            continue
        label = e.get("type") if e["kind"] == "telemetry" else e.get("label")
        if e["kind"] == "text" and isinstance(e.get("title"), str) and e["title"].strip():
            label = e["title"].strip()
        out.append(
            {
                "source": e["source"],
                "start": start,
                "end": max(start, end),
                "kind": e["kind"],
                "type": str(e.get("type", ""))[:40],
                "label": str(label or e.get("type") or e["kind"])[:60],
                "confidence": None if conf is None else round(conf, 3),
            }
        )
    out += _crash_events(p, out)
    if len(out) > EVENTS_MAX:
        out = sorted(out, key=lambda e: -(e["confidence"] or 0.0))[:EVENTS_MAX]
    return sorted(out, key=lambda e: (e["source"], e["start"]))


CRASH_SAME_S = 2.0  # a crashes.json entry this close to a telemetry crash event is the same crash


def _crash_events(p: Path, have: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The ``crashes.json`` entries as telemetry crash events for the rail, without those within
    CRASH_SAME_S of a telemetry crash in ``have`` (same source) and those below the confidence
    floor (:func:`cutpoint.crash.crash_floor` of every confidence in the file)."""
    from cutpoint.config import fingerprint_matches  # noqa: PLC0415
    from cutpoint.crash import crash_floor  # noqa: PLC0415

    doc = _load(p, CRASHES)
    raw = doc.get("crashes") if isinstance(doc, dict) else None
    known = [
        (e["source"], e["start"], e["end"])
        for e in have
        if e["kind"] == "telemetry" and e["type"] == "crash"
    ]
    entries = [
        c
        for c in (raw if isinstance(raw, list) else [])
        if isinstance(c, dict)
        and isinstance(c.get("source"), str)
        and finite_number(c.get("confidence")) is not None
        and fingerprint_matches(c)
    ]
    floor = crash_floor(c["confidence"] for c in entries)
    out = []
    for c in entries:
        start, end, conf = finite_number(c.get("t0")), finite_number(c.get("t1")), c["confidence"]
        if conf < floor:
            continue
        if start is None or end is None:
            continue
        end = max(start, end)
        if any(
            src == c["source"] and start <= b + CRASH_SAME_S and end >= a - CRASH_SAME_S
            for src, a, b in known
        ):
            continue
        out.append(
            {
                "source": c["source"],
                "start": start,
                "end": end,
                "kind": "telemetry",
                "type": "crash",
                "label": "crash",
                "confidence": round(conf, 3),
            }
        )
    return out


TARGET_MAX_S = 36000  # the sequence's target length: up to 10 hours


def _valid_target(v: Any) -> bool:
    """Whether ``v`` is a usable target length (a number above 0, at most TARGET_MAX_S)."""
    v = finite_number(v)
    return v is not None and 0 < v <= TARGET_MAX_S


def _target_of(review: Any) -> float | None:
    """The target length saved in a ``review.json`` document, else None."""
    v = finite_number(review.get("target") if isinstance(review, dict) else None)
    return v if v is not None and 0 < v <= TARGET_MAX_S else None


def run_state(p: Path, analyzed: bool) -> dict[str, Any] | None:
    """The project's last recorded run (``progress.json``, :func:`cutpoint.runstate.read`) as
    the page shows it: ``command``, ``status`` and whether Resume continues it (``resumable``:
    interrupted, stopped for memory or ``partial``; also failed while there is no analysis, ``analyzed``
    False, which only Resume can finish). None without a readable record."""
    rec = runstate.read(p) if _inside(p, runstate.FILE) else None
    if rec is None or not runstate.known_command(rec):
        return None
    status = rec.get("status")
    resumable = status in runstate.RESUMABLE or (status == "failed" and not analyzed)
    steps = rec.get("steps")
    failed = sum(
        1
        for s in (steps.values() if isinstance(steps, dict) else ())
        if isinstance(s, dict) and s.get("state") == "failed"
    )
    # failed_steps: the steps that ended failed while a ``partial`` run went on (0: none known)
    return {
        "command": rec["command"],
        "status": status,
        "resumable": resumable,
        "failed_steps": failed if status == "partial" else 0,
    }


CLIPS_UI_RESUME = re.compile(r"\.(clips_ui_\d{8}-\d{6}(?:-\d+)?)\.cutpoint-resume")


def prune_resume_folders(p: Path) -> None:
    """Remove the hidden resume folders (:mod:`cutpoint.clipresume`) of stopped UI exports that
    can never be resumed (#716). Every UI export writes a new ``clips_ui_<stamp>`` folder and
    Resume replays only the project's last run, so once a later export has superseded a stopped
    one its ``.clips_ui_<stamp>.cutpoint-resume`` only takes disk space.

    Only a folder with Cutpoint's naming and its ``resume.json`` goes. It stays when
    ``progress.json`` still names its clips folder in the recorded command line of a run that
    has not finished, when a run holds the project's lock or the clips folder's, and when it
    cannot be told apart from what Cutpoint wrote. Never raises."""
    try:
        if folders.lock_held(p / runstate.LOCK_NAME):
            return
        rec = runstate.read(p) if _inside(p, runstate.FILE) else None
        if rec is None and os.path.lexists(p / runstate.FILE):
            return  # a record we cannot read may point at a folder that is resumable
        named: set[str] = set()
        if rec is not None and rec.get("status") != "done":
            named = {Path(a).name for a in rec.get("argv") or [] if isinstance(a, str)}
        for f in sorted(p.iterdir()):
            m = CLIPS_UI_RESUME.fullmatch(f.name)
            if (
                m is None
                or f.is_symlink()
                or f.is_junction()
                or not f.is_dir()
                or not (f / folders.RESUME_FILE).is_file()
                or m.group(1) in named
                or folders.lock_held(p / m.group(1))
            ):
                continue
            try:
                folders._remove_leftover(f, "the clips of a stopped export that was not resumed")
            except OSError as err:
                logger.warning(
                    "Could not remove %s (%s); it is removed after a later export", f, err
                )
                continue
            logger.info("Removed %s: a later export replaced the stopped one", f)
    except OSError as err:
        logger.warning("Could not look for old resume folders in %s: %s", p, err)


def project_busy(p: Path, run: dict[str, Any] | None) -> bool:
    """A run is going on the project: another process holds its run lock
    (``.analysis.run.cutpoint-lock``, :mod:`cutpoint.runstate`; one whose process is gone does
    not count), or ``run`` (:func:`run_state`) reads ``running``."""
    if run is not None and run["status"] == "running":
        return True
    return folders.lock_held(p / runstate.LOCK_NAME)


def resume_check(p: Path) -> dict[str, Any]:
    """What ``cutpoint resume <p>`` would continue: the ``--json`` envelope of its ``--dry-run``,
    run from the projects folder.

    Raises:
        HTTPException: 409 :data:`BUSY_TEXT` while the run is still going, 404 without a run to
            resume, 409 with the CLI's message when it refuses the record, 500 or 504 when the
            check could not run.
    """
    try:
        done = subprocess.run(
            cutpoint_cmd("resume", str(p), "--dry-run", "--json"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=job_env(),
            cwd=p.parent,
            timeout=RESUME_CHECK_S,
            check=False,
        )
    except subprocess.TimeoutExpired as err:
        raise bad("checking the run to resume took too long", 504) from err
    except OSError as err:
        raise bad(f"could not check the run to resume: {err}", 500) from err
    result = next((r for ln in reversed(done.stdout.splitlines()) if (r := parse_result(ln))), None)
    if result is None:
        raise bad(f"could not check the run to resume (exit code {done.returncode})", 500)
    err = result.get("error")
    if isinstance(err, dict):
        if err.get("code") == jsonout.FOLDER_BUSY:
            raise bad(BUSY_TEXT, 409)
        if err.get("code") == jsonout.NOT_FOUND:
            raise bad("this project has no run to resume", 404)
        raise bad(str(err.get("message") or "the run cannot be resumed"), 409)
    return result


def _skip_after(argv: list[str]) -> list[str]:
    """The steps a recorded command line gives ``--skip``."""
    steps = _values(argv, "--skip")
    return [s for s in progress.SKIPPABLE if s in steps]


def unrecorded_options(argv: list[str], detect_all: bool = False) -> tuple[list[str], bool]:
    """The options of an ``analyze`` or ``edit`` command line its analysis does not record: the
    ``--skip`` steps, and ``detect_all``: whether the UI left a ``--vision-detect-all`` out for
    its ``--no-vision-detect`` (:func:`~cutpoint.ui.analysis.detect_all_left_out`)."""
    return _skip_after(argv), detect_all


def analyzed(p: Path, options: tuple[list[str], bool]) -> None:
    """A run wrote the project's analysis: keep the ``options`` that does not record
    (:func:`unrecorded_options` of an ``analyze`` or ``edit``, else :func:`kept_options` from
    before the run) and settle the description."""
    skip, detect_all = options
    if skip or detect_all:  # else nothing: an older file never matches the new ``created``
        _ui_folder(p)
        save_analysis_options(p, skip, detect_all)
    settle_context(p)


def _recorded_picks(rec: dict[str, Any]) -> tuple[Path | None, dict[str, Any]]:
    """What a recorded ``clips`` command line exports, as :func:`stitch_first` takes it: its
    ``--segments`` file (relative to the record's ``cwd``), else its ``--top``, ``--ids`` and
    ``--max-total``."""
    argv = [str(a) for a in rec.get("argv") or []]
    if seg := _values(argv, "--segments"):
        return Path(str(rec.get("cwd") or ".")) / seg[0], {}
    top, total = _values(argv, "--top"), _values(argv, "--max-total")
    picks: dict[str, Any] = {"top": None, "ids": _values(argv, "--ids") or None, "max_total": None}
    with contextlib.suppress(ValueError):
        picks["top"] = int(top[0]) if top else None
    with contextlib.suppress(ValueError):
        picks["max_total"] = float(total[0]) if total else None
    return None, picks


def resumed(
    p: Path,
    rec: dict[str, Any],
    options: tuple[list[str], bool] | None,
    outputs: dict[str, Any],
    stamp: str,
) -> str | None:
    """A resumed run finished: record what its own job would have (the run that stopped never
    got there). An analysis keeps its ``options`` (:func:`analyzed`; None: no analysis); a clips
    folder of the project that ``clips`` or ``edit`` wrote (``outputs.clips_dir`` of the ``--json``
    envelope) becomes the latest export, with ``edit``'s final video. Returns
    :func:`record_export`'s WARNING, if any."""
    command, argv = rec.get("command"), [str(a) for a in rec.get("argv") or []]
    if options is not None:
        analyzed(p, options)
    clips_dir = outputs.get("clips_dir")
    if command not in ("clips", "edit") or not isinstance(clips_dir, str):
        return None
    name = Path(clips_dir).name
    if (
        not SAFE_NAME.fullmatch(name)
        or not _inside(p, name)
        or (p / name).resolve() != Path(clips_dir).resolve()
        or not (p / name / MANIFEST).is_file()
    ):
        return None  # not a clips folder of this project (an --out elsewhere)
    final = outputs.get("final") if command == "edit" else None
    final_name = Path(final).name if isinstance(final, str) else None
    if (
        final_name is None
        or not FINAL_FILE.fullmatch(final_name)
        or not (p / final_name).is_file()
        or (p / final_name).resolve() != Path(str(final)).resolve()
    ):
        final_name = None
    _ui_folder(p)
    return record_export(p, name, created=stamp, vertical="--vertical" in argv, final=final_name)


def current_export(p: Path) -> dict[str, Any] | None:
    """The latest export whose clips are still on disk, inside the project."""
    return next(
        (
            e
            for e in reversed(load_exports(p))
            if (p / e["dir"] / MANIFEST).is_file()
            and _inside(p, e["dir"])
            and _inside(p, f"{e['dir']}/manifest.json")
        ),
        None,
    )


def _newest_key(mtime_ns: int, name: str) -> tuple[int, tuple[tuple[int, int, str], ...], str]:
    """Sort key of a final, newest last: its modification time, then, for finals of one time
    (finals are stamped to an even second, :func:`cutpoint.folders.set_stamp`), its name in
    natural order: ``final.mp4`` < ``final-2.mp4`` < ``final-10.mp4``, as Cutpoint numbers a
    name taken (:func:`fresh_name`), so a higher number is newer and a name without one the
    oldest of its stem; other names of one time keep a fixed order by name.

    Never raises for any name: a run of decimal digits (``\\d``, any script) is compared by its
    value without :func:`int` (no limit on its length), as its digits' values with the leading
    zeros dropped, shorter first; anything else (``²``, ``①``) is text."""
    parts: list[tuple[int, int, str]] = []
    for c in re.split(r"(\d+)", Path(name).stem):
        if c and c.isdecimal():  # what \d matched: each has a decimal value
            digits = "".join(str(unicodedata.decimal(d)) for d in c).lstrip("0")
            parts.append((0, len(digits), digits))
        elif c:
            parts.append((1, 0, c))
    return mtime_ns, tuple(parts), name


def _final_names(p: Path) -> list[str]:
    """Finals in the project folder: the current export's first, then the newest first."""
    exp = current_export(p)
    final = (exp or {}).get("final")
    first = [final] if isinstance(final, str) and SAFE_NAME.fullmatch(final) else []
    found: list[tuple[int, str]] = []
    with contextlib.suppress(OSError), os.scandir(p) as it:
        for e in it:
            # a timeline next to its video is listed with it, not as a final of its own
            if FINAL_FILE.fullmatch(e.name) and (
                e.name.endswith(".mp4") or not (p / f"{Path(e.name).stem}.mp4").is_file()
            ):
                with contextlib.suppress(OSError):
                    found.append((e.stat().st_mtime_ns, e.name))
    found.sort(key=lambda f: _newest_key(*f), reverse=True)
    names = dict.fromkeys([*first, *(n for _, n in found)])  # in order, no duplicates
    return [n for n in names if (p / n).is_file() and _inside(p, n)]


def output_names(p: Path) -> list[str]:
    """Files of the finals inside the project: each video or timeline-only export (``assemble
    --format fcpxml|otio``), then the timelines and subtitles of the same name."""
    out: list[str] = []
    for final in _final_names(p):
        stem = Path(final).stem
        out += [
            final,
            *(
                f"{stem}{e}"
                for e in (".fcpxml", ".otio", ".srt")
                if (p / f"{stem}{e}").is_file() and _inside(p, f"{stem}{e}")
            ),
        ]
    # a timeline-only final is also its own timeline; a .fcpxml and .otio of one stem share their .srt
    return list(dict.fromkeys(out))


def chat_files(p: Path) -> list[dict[str, str]]:
    """The files of project ``p`` that AI Chat may name (:func:`cutpoint.assistant.context.project_files`):
    its analysis files that exist, its finals and the clips folder of its latest export."""
    present = [n for n in ai_context.FILE_HOLDS if (p / n).is_file() and _inside(p, n)]
    exp = current_export(p)
    return ai_context.project_files(present, output_names(p), exp["dir"] if exp else None)


def fresh_name(parent: Path, stem: str, exts: tuple[str, ...] = ("",)) -> str:
    """``stem`` or ``stem-N``: the first name no file ``name + ext`` already uses.

    A broken symlink counts as taken, so an output is never written through one.
    """
    n, name = 1, stem
    while any(os.path.lexists(parent / f"{name}{e}") for e in exts):
        n += 1
        name = f"{stem}-{n}"
    return name


def inspect_source(src: Path) -> tuple[list[Path], dict[str, dict[str, Any]], Counter[str]]:
    """Split a picked source into flat videos, Insta360 X3 clips and the suffixes of other files.

    One non-recursive listing of regular files (sub-folders are skipped); nothing is read or
    written. A folder gives its files; a file gives itself or, when it has an X3 camera name, the
    files of its clip next to it (one 360 file means that clip). Clips come from
    ``x3.group_files``; ``other`` counts the remaining suffixes, lower-cased ("no extension" when
    there is none).
    """
    f = insta360.parse_name(src) if src.is_file() else None
    if src.is_file() and f is None:
        files = [src]
    else:
        listed = sorted(p for p in (src.parent if f else src).iterdir() if safe_is_file(p))
        files = [
            p
            for p in listed
            if not f
            or (
                (g := insta360.parse_name(p))
                and (g["date"], g["time"], g["num"]) == (f["date"], f["time"], f["num"])
            )
        ]
    videos = [p for p in files if p.suffix.lower() in VIDEO_EXTS]
    other = Counter(
        p.suffix.lower() or "no extension"
        for p in files
        if p.suffix.lower() not in VIDEO_EXTS and not insta360.NAME_RE.match(p.name)
    )
    return videos, x3.group_files(files), other


def _clip_wanted(g: dict[str, Any], wanted: str) -> bool:
    """Whether ``wanted`` (a clip number, ``YYYYMMDD_HHMMSS_NNN`` or that with a folder tag,
    ``x3.recording_tags``) names the X3 clip group ``g``."""
    key = x3.clip_key(g["date"], g["time"], g["num"])
    return isinstance(wanted, str) and (  # a hand-edited meta.json may hold anything
        wanted in (g["num"], key)
        or bool(re.fullmatch(re.escape(key) + r"_[a-z0-9][a-z0-9-]{0,15}", wanted))
    )


def _usable(clips: dict[str, dict[str, Any]]) -> list[str]:
    """Numbers of the X3 clips 360 analysis can use: those with a ``_00_.insv`` and a ``.lrv``."""
    return sorted(n for n, g in clips.items() if "lens00" in g and "lrv" in g)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _suffix_counts(counts: Counter[str], limit: int = 5) -> str:
    """Counts such as "12 .insv, 3 .lrv": most first, then by name; at most ``limit`` types."""
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    text = ", ".join(
        f"{n} {'without extension' if k == 'no extension' else k}" for k, n in items[:limit]
    )
    rest = len(items) - limit
    return f"{text} and {_plural(rest, 'more type')}" if rest > 0 else text


def source_problem(src: Path) -> str | None:
    """Why ``src`` cannot become a UI project, or None when it can: flat videos, or Insta360 X3
    footage with at least one clip 360 analysis can use (never both in one folder).

    Raises:
        OSError: If the source cannot be listed.
    """
    if src.is_file() and src.suffix.lower() not in VIDEO_EXTS | PANO_EXTS:
        return "source is not a video file"
    if not src.is_file() and not src.is_dir():
        return "source must be a video file or a folder containing videos"
    videos, clips, other = inspect_source(src)
    names = "Insta360 files must keep their camera names (VID_..._00_NNN.insv)."
    if not clips and not videos:
        if not other:
            return "source must be a video file or a folder containing videos"
        if src.is_file():
            return names
        hint = f". {names}" if PANO_EXTS & other.keys() else ""
        return f"no supported videos found (found {_suffix_counts(other)}){hint}"
    if not clips:
        return None
    if videos:
        flat = _suffix_counts(Counter(p.suffix.lower() for p in videos))
        return (
            f"This folder mixes 360 footage ({_plural(len(clips), 'Insta360 clip')}) and regular "
            f"videos ({flat}). Put them in separate folders and make one project for each."
        )
    if not _usable(clips):
        parts = Counter(k for g in clips.values() for k in ("lens00", "lens10", "lrv") if k in g)
        label = {"lens00": "_00_.insv", "lens10": "_10_.insv", "lrv": ".lrv"}
        found = " and ".join(f"{parts[k]} {label[k]}" for k in label if parts[k])
        missing = " or ".join(
            label[k] for k in ("lens00", "lrv") if any(k not in g for g in clips.values())
        )
        nums = sorted(clips)
        named = ", ".join(nums[:5]) + (f" and {len(nums) - 5} more" if len(nums) > 5 else "")
        return (
            f"Found {found} but no matching {missing} (clip{'s' if len(nums) > 1 else ''} "
            f"{named}): 360 analysis needs both files of each clip."
        )
    return None


def inputs_problem(srcs: list[Path], exclude: list[str], recursive: bool) -> str | None:
    """Why several inputs, or one with ``--exclude`` or ``--recursive``, cannot become a UI
    project, or None when they can: each is a video file or a folder, none holds Insta360 footage
    (a 360 project takes one folder or file and neither option, as ``360 analyze``), and
    ``analyze`` would find at least one video in them.

    Raises:
        OSError: If an input cannot be listed.
    """
    for src in srcs:
        if src.is_file() or src.is_dir():
            clips = inspect_source(src)[1]
            # a folder may hold its videos in sub-folders only (--recursive)
            problem = source_problem(src) if src.is_file() or clips else None
        else:
            clips, problem = {}, "source must be a video file or a folder containing videos"
        if problem:
            return f"{src}: {problem}" if len(srcs) > 1 else problem
        if clips:
            return (
                f"{src} holds 360 footage (Insta360), which makes a project of its own: choose "
                "just its folder or file, without sub-folders or exclude patterns."
            )
    if find_picked([str(s) for s in srcs], exclude, recursive):
        return None
    left = " that the exclude patterns leave" if exclude else ""
    deeper = "" if recursive else " (sub-folders are searched only with --recursive)"
    return f"no videos found{left} in the chosen sources{deeper}"


def _body_inputs(body: dict[str, Any]) -> list[str]:
    """``source`` (one path) or ``sources`` (1 to ``MAX_INPUTS``, blank lines left out): absolute
    paths, each once."""
    source, sources = body.get("source"), body.get("sources")
    if sources is None:
        sources = [source]
    elif source is not None:
        raise bad("send source or sources, not both")
    elif isinstance(sources, list):
        sources = [x for x in sources if not isinstance(x, str) or x.strip()]
    if not isinstance(sources, list) or not 1 <= len(sources) <= MAX_INPUTS:
        raise bad(f"sources must list 1-{MAX_INPUTS} paths")
    sources = [_typed_path(x) for x in sources]
    for x in sources:
        if not (isinstance(x, str) and "\0" not in x and Path(x).is_absolute()):
            name = f"{x}: " if len(sources) > 1 and isinstance(x, str) else ""
            raise bad(f"{name}source must be an absolute path")
    if len({os.path.normcase(os.path.abspath(x)) for x in sources}) < len(sources):  # noqa: PTH100
        raise bad("each source can be chosen once")
    return sources


def _exclude_globs(body: dict[str, Any]) -> list[str]:
    """``exclude``: up to ``MAX_EXCLUDES`` ``analyze --exclude`` patterns, one line each."""
    v = body.get("exclude", [])
    if (
        not isinstance(v, list)
        or len(v) > MAX_EXCLUDES
        or not all(
            isinstance(g, str) and g.strip() and len(g) <= MAX_GLOB and not set(g) & set("\0\r\n")
            for g in v
        )
    ):
        raise bad(f"exclude must be up to {MAX_EXCLUDES} patterns of 1-{MAX_GLOB} characters")
    return v
