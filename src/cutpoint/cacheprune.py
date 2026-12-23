"""``cutpoint cache --prune DAYS``: remove the source cache folders not used for DAYS days;
``cutpoint cache --max-size SIZE`` and ``cache_max_size`` in ``config.json`` (#1058): remove
them, least recently used first, until the cache folder holds SIZE or less (:func:`cap`,
:func:`run_configured`).

Only the per-source folders of :func:`cutpoint.cache.source_dir` (``<name>[@offset]-<16 hex>``)
are removed, least recently used first. Their last use is the newest modification time of the
folder and of everything in it: :func:`cutpoint.cache.source_dir` sets the folder's to now when
a run uses it, and every write into it changes it too. Everything else in the cache folder
stays (the profile discovery and 360 check caches, the timeline index, symlinks, unknown
files). The profile discovery (``activity/``) and 360 check (``pano_vl/``) caches are a few KB
per footage or clip and stand for model calls, so they are not pruned by age; only
:func:`prune` (``--prune``, not :func:`cap`) removes their files of an older prompt or format
version (:func:`_stale_entries`; answers of another model stay), whatever their age (#1284). After a
prune that removed folders, the timeline index (:data:`cutpoint.stage.TIMELINE_INDEX`) drops the entries
of the copies that were in them.

A folder is kept when it was used within DAYS days, when it belongs to a project in the
projects folder (unless ``include_projects``), and always while it is in use: its project's
run lock (``<project>/.analysis.run.cutpoint-lock``) or a lock in the folder (tsrepair's
``.timeline.cutpoint-lock``) is held, or it cannot be read in full. A project's folders are
those of the sources its ``highlights.json``, ``progress.json``, ``pano.json``,
``ui/meta.json`` and ``clips*/manifest.json`` name, with their recovered parts
(``read_errors.json``); for a source that cannot be read, every folder named after it is kept.

The checks are made again just before a folder is removed, and once more after its rename
(a folder used meanwhile is renamed back), as a run can mark it used at any moment.

:func:`cap` removes the sound files of folders (``sound/``, :mod:`cutpoint.sound`: about 1.4 GB
per hour of a stereo track, made again by the next ``analyze`` of the source) before any folder,
least recently used first, of every folder that is not in use, also of projects (#1978). Each
under the lock of its sound folder, not waiting for another run that holds it; the folder's
modification time is put back, so it keeps its place in the order.

A folder is first renamed to ``.<name>.<8 hex>.cutpoint-prune`` (atomic, so no run sees it half
removed; on Windows a folder with an open file cannot be renamed and stays), then removed. A
removal that fails is a warning, and what is left of it goes on the next prune. One prune at a
time holds ``<cache>/.prune.cutpoint-lock``. Nothing outside the cache folder is touched and no
symlink is followed.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import shutil
import stat
import time
import uuid
from collections.abc import Collection, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from cutpoint import cache, folders, jsonout, paths, projectfiles, runstate, stage
from cutpoint.config import get_config, projects_dir
from cutpoint.errors import FolderBusyError
from cutpoint.projectfiles import PANO

logger = logging.getLogger(__name__)

DAY_S = 86400.0
FOLDER_NAME = re.compile(r".+-[0-9a-f]{16}")  # cache.source_dir: <stem[:40]>[@offset]-<sha16>
LEFTOVER = re.compile(r"\..+\.[0-9a-f]{8}\.cutpoint-prune")  # a folder a prune did not finish
LOCK_SUFFIX = ".cutpoint-lock"  # folders.lock_path: .<name>.cutpoint-lock
PRUNE_LOCK = "prune"  # swap_lock(<cache>/prune): .prune.cutpoint-lock
# Why a folder was kept (``kept`` of the report)
RECENT, PROJECT, IN_USE = "recent", "project", "in_use"


@dataclass
class Removed:
    """A folder removed (or, with ``dry_run``, that would be)."""

    path: Path
    bytes: int
    last_used: float  # seconds since the epoch

    def used_at(self) -> str:
        """``last_used`` as a local ISO time (``2026-11-18T09:30:00+01:00``)."""
        return datetime.fromtimestamp(self.last_used).astimezone().isoformat(timespec="seconds")


@dataclass
class Report:
    """What :func:`prune` did."""

    cache: Path
    days: int | None  # None: a size cap (:func:`cap`)
    include_projects: bool
    dry_run: bool
    size: int | None = None  # bytes in the cache folder before (None when it is missing)
    removed: list[Removed] = field(default_factory=list)
    sound: list[Removed] = field(default_factory=list)  # sound/ folders of :func:`cap`
    stale: list[Removed] = field(default_factory=list)  # ``activity/``, ``pano_vl/`` files
    kept: dict[str, int] = field(default_factory=lambda: {RECENT: 0, PROJECT: 0, IN_USE: 0})
    failed: list[Path] = field(default_factory=list)
    leftovers: int = 0  # bytes of unfinished earlier prunes removed
    max_size: int | None = None  # the cap of :func:`cap`, in bytes
    after: int | None = None  # bytes in the cache folder after :func:`cap` (estimated)
    over_cap: str | None = None  # the ``cache_over_cap`` message: :func:`warn_over_cap` logs it

    @property
    def freed(self) -> int:
        return sum(r.bytes for r in (*self.removed, *self.sound, *self.stale)) + self.leftovers


SIZE_UNITS = {"kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12}  # decimal, as human_size
SIZE = re.compile(r"(\d+(?:\.\d*)?|\.\d+)\s*(kb|mb|gb|tb)?", re.IGNORECASE)


def parse_size(value: object) -> int:
    """Bytes of a cache size: ``"50GB"``, ``"500 mb"``, ``"1.5TB"`` (KB, MB, GB or TB, decimal
    units as :func:`human_size`; any case, a space allowed) or a bare number of GB (``50``,
    ``"50"``), greater than 0.

    Raises:
        ValueError: For anything else; its message says what is expected.
    """
    if isinstance(value, int | float) and not isinstance(value, bool):
        number, unit = float(value), "gb"
    elif isinstance(value, str) and (m := SIZE.fullmatch(value.strip())):
        number, unit = float(m[1]), (m[2] or "gb").lower()
    else:
        raise ValueError("expected a size such as 50GB or 500MB (a bare number is GB)")
    if not math.isfinite(number) or round(number * SIZE_UNITS[unit]) < 1:
        raise ValueError("must be greater than 0")
    return round(number * SIZE_UNITS[unit])


def human_size(n: int) -> str:
    """``5.6 GB``, ``120 MB`` below 1 GB, ``100 KB`` below 1 MB, ``512 B`` below 1 KB."""
    if n < 1000:
        return f"{n} B"
    for unit, scale, digits in (("KB", 1e3, 0), ("MB", 1e6, 0)):
        text = f"{n / scale:.{digits}f}"
        if float(text) < 1000:  # the unit after rounding: never "1000 KB"
            return f"{text} {unit}"
    return f"{n / 1e9:.1f} GB"


def _is_link(entry: os.DirEntry[str]) -> bool:
    """A symlink, or a junction on Windows: never followed."""
    return entry.is_symlink() or entry.is_junction()


def tree_stats(folder: Path) -> tuple[int, float, bool]:
    """``(bytes, newest modification time, read in full)`` of ``folder`` and everything in
    it; symlinks and junctions count as themselves and are not followed."""
    try:
        st = folder.lstat()
    except OSError:
        return 0, 0.0, False
    total, newest, complete = 0, st.st_mtime, True
    todo = [folder]
    while todo:
        try:
            with os.scandir(todo.pop()) as it:
                entries = list(it)
        except OSError:
            complete = False
            continue
        for e in entries:
            try:
                st = e.stat(follow_symlinks=False)
            except OSError:
                complete = False
                continue
            newest = max(newest, st.st_mtime)
            if e.is_dir(follow_symlinks=False) and not _is_link(e):
                todo.append(Path(e.path))
            else:
                total += st.st_size
    return total, newest, complete


def cache_size() -> int | None:
    """Bytes in the cache folder (:func:`cutpoint.paths.cache_dir`), or None when it is
    missing. Creates nothing."""
    root = paths.cache_dir()
    if not root.is_dir():
        return None
    return tree_stats(root)[0]


def _project_sources(project: Path) -> list[str]:
    """The source paths a project's files name (shapes they do not have are skipped)."""
    out: list[Any] = []
    hl = projectfiles.load_highlights(project)
    if isinstance(hl, dict) and isinstance(hl.get("sources"), list):
        out += [s.get("path") for s in hl["sources"] if isinstance(s, dict)]
    rec = cache.load_json(project / runstate.FILE)
    if isinstance(rec, dict) and isinstance(rec.get("sources"), list):
        out += rec["sources"]
    pano = cache.load_json(project / PANO)
    if isinstance(pano, dict) and isinstance(pano.get("clips"), list):
        for c in pano["clips"]:
            if isinstance(c, dict):
                out.append(c.get("lrv"))
                insv = c.get("insv")
                out += insv if isinstance(insv, list) else []
    # cutpoint.ui.files.picked_inputs
    meta = cache.load_json(project / projectfiles.UI_DIR / "meta.json")
    if isinstance(meta, dict):
        out += meta["inputs"] if isinstance(meta.get("inputs"), list) else [meta.get("source")]
    for manifest in sorted(project.glob("clips*/manifest.json")):  # clips --segments picks too
        data = cache.load_json(manifest)
        if isinstance(data, dict) and isinstance(data.get("clips"), list):
            out += [c.get("source") for c in data["clips"] if isinstance(c, dict)]
    return [s for s in dict.fromkeys(out) if isinstance(s, str) and s]


def _source_folders(src: str) -> tuple[set[str], str | None]:
    """``(cache folder names of src and its recovered parts, None)``, or ``(set(), the name
    stem its folders start with)`` when ``src`` cannot be read (every such folder is kept)."""
    from cutpoint.sources import MAX_PARTS, READ_ERRORS_FILE  # noqa: PLC0415

    path = Path(src)
    names: set[str] = set()
    offset = 0.0
    try:
        for _ in range(MAX_PARTS):  # as cutpoint.sources.parts
            folder = cache.source_folder(path, offset)
            names.add(folder.name)
            nxt = (cache.load_json(folder / READ_ERRORS_FILE) or {}).get("resumed_at")
            if not isinstance(nxt, int | float) or nxt <= offset:
                break
            offset = float(nxt)
    except (OSError, ValueError):  # missing or unreadable (ValueError: a bad path)
        return names, path.stem[:40]
    return names, None


RUN_START_SLACK_S = 60.0  # a folder used this long before a run took its lock may be its
# cap keeps a folder used this recently: longer than mark_used's interval, so a folder read in
# the last hour always counts
RECENT_USE_S = 2 * cache.USED_INTERVAL_S


@dataclass
class _Owners:
    # os.path.normcase(folder name) -> its projects
    names: dict[str, set[Path]] = field(default_factory=dict)
    stems: dict[str, set[Path]] = field(default_factory=dict)  # stem of unreadable sources
    busy: set[Path] = field(default_factory=set)  # projects with a run going when listed
    all: list[Path] = field(default_factory=list)  # every project folder
    # run lock file -> when it was taken, of the runs going on (as listed, and as read again)
    busy_locks: dict[Path, float] = field(default_factory=dict)
    kept_by_run: bool = False  # used_by_a_run kept a folder

    @property
    def busy_since(self) -> float | None:
        """When the earliest run going on took its lock (None: no run)."""
        return min(self.busy_locks.values(), default=None)

    def projects(self, name: str) -> set[Path]:
        """The projects owning the cache folder ``name``."""
        out = set(self.names.get(os.path.normcase(name), ()))
        flags = re.IGNORECASE if os.path.normcase("A") != "A" else 0  # Windows: any case
        for stem, projects in self.stems.items():
            if re.fullmatch(re.escape(stem) + r"(@\d+)?-[0-9a-f]{16}", name, flags):
                out |= projects
        return out

    def owns(self, name: str, busy: bool = False) -> bool:
        projects = self.projects(name)
        return bool(projects & self.busy) if busy else bool(projects)

    def running(self, name: str) -> bool:
        """Whether a run of a project owning ``name`` holds its run lock now."""
        return any(folders.lock_held(p / runstate.LOCK_NAME) for p in self.projects(name))

    def used_by_a_run(self, newest: float, *, again: bool = False) -> bool:
        """Whether a folder last used at ``newest`` may belong to a run going on that its
        project's files do not name yet (a first ``analyze`` writes ``progress.json`` only
        after its first transcript): it was used at most :data:`RUN_START_SLACK_S` before
        a run took its lock. ``again``: read the run locks now, not as listed."""
        if again:
            fresh = _busy_locks(self.all)
            since = min(fresh.values(), default=None)
            self.busy_locks.update(fresh)
        else:
            since = self.busy_since
        kept = since is not None and newest >= since - RUN_START_SLACK_S
        self.kept_by_run |= kept
        return kept

    def earliest_lock(self) -> tuple[Path, float] | None:
        """The run lock file taken first, and when (None: no run)."""
        return min(self.busy_locks.items(), key=lambda kv: kv[1], default=None)


def _lock_taken(project: Path) -> tuple[Path, float] | None:
    """The run lock file of the run going on ``project`` and when it was taken (its
    modification time), or None when no run holds it."""
    if not folders.lock_held(project / runstate.LOCK_NAME):
        return None
    lock = folders.lock_path(project / runstate.LOCK_NAME)
    try:
        return (lock, lock.stat().st_mtime) if lock is not None else None
    except OSError:  # released meanwhile
        return None


def _busy_locks(projects: list[Path]) -> dict[Path, float]:
    """The run locks held on ``projects`` now, each with when it was taken."""
    return dict(got for p in projects if (got := _lock_taken(p)) is not None)


def _owners() -> _Owners:
    """The cache folders of the projects in the projects folder."""
    out = _Owners()
    try:
        projects = sorted(d for d in projects_dir().iterdir() if d.is_dir())
    except OSError:
        return out
    out.all = projects
    for d in projects:
        for src in _project_sources(d):
            got, stem = _source_folders(src)
            for name in got:
                out.names.setdefault(os.path.normcase(name), set()).add(d)
            if stem:
                out.stems.setdefault(stem, set()).add(d)
        if (taken := _lock_taken(d)) is not None:
            out.busy.add(d)
            out.busy_locks[taken[0]] = taken[1]
    return out


def _recently_used(newest: float, owners: _Owners, *, again: bool = False) -> bool:
    """Whether :func:`cap` keeps a folder last used at ``newest`` as in use, whoever owns it:
    a run going on may be using it (:meth:`_Owners.used_by_a_run`), or it was used within
    :data:`RECENT_USE_S` (a command that holds no run lock, such as ``detect`` or the AI
    Chat, marks its folders used once per :data:`cutpoint.cache.USED_INTERVAL_S`)."""
    return newest > time.time() - RECENT_USE_S or owners.used_by_a_run(newest, again=again)


def _locked(folder: Path) -> bool:
    """Whether a run holds a lock in ``folder`` (``.<name>.cutpoint-lock``)."""
    try:
        with os.scandir(folder) as it:
            locks = [e.name for e in it if e.name.startswith(".") and e.name.endswith(LOCK_SUFFIX)]
    except OSError:
        return True  # cannot tell: in use
    return any(folders.lock_held(folder / n[1 : -len(LOCK_SUFFIX)]) for n in locks)


def _rmtree(folder: Path) -> list[str]:
    """Remove ``folder`` (no symlink followed); the errors, empty when all of it went. A
    read-only file (Windows) is made writable and tried again, and a locked one retried
    briefly (:func:`cutpoint.cache.retry_locked`)."""
    errors: list[str] = []

    def onexc(func: Any, path: str, err: BaseException) -> None:
        if isinstance(err, FileNotFoundError):
            return
        if func not in (os.unlink, os.rmdir) or not isinstance(err, PermissionError):
            errors.append(f"{path}: {getattr(err, 'strerror', None) or err}")
            return
        try:
            if os.name == "nt":  # a read-only file cannot be deleted there
                with contextlib.suppress(OSError):
                    os.chmod(path, stat.S_IWRITE)  # noqa: PTH101
            cache.retry_locked(lambda: func(path), Path(path), "delete")
        except OSError as again:
            errors.append(f"{path}: {again.strerror or again}")

    shutil.rmtree(folder, onexc=onexc)
    return errors


def _used_since(folder: Path, cutoff: float) -> bool:
    """Whether ``folder`` itself was marked used (:func:`cutpoint.cache.mark_used`) or
    written into since ``cutoff``, or a lock in it is held; True if it cannot be read."""
    try:
        return folder.lstat().st_mtime > cutoff or _locked(folder)
    except OSError:
        return True


def _remove(
    folder: Path, report: Report, cutoff: float, owners: _Owners, *, recent: bool = False
) -> Removed | None:
    """Remove the cache folder ``folder`` if it is still unused since ``cutoff``; the
    removed folder, or None (it was used meanwhile, or a warning says why it stays).

    A run can mark it used at any moment, so the cheap checks are made again last thing
    before the rename, and once more after it: a folder used meanwhile is renamed back.
    ``recent``: also keep a folder :func:`_recently_used` (:func:`cap`)."""
    size, newest, complete = tree_stats(folder)
    if (
        not complete
        or newest > cutoff
        or (recent and _recently_used(newest, owners, again=True))
        or _locked(folder)
        or _used_since(folder, cutoff)  # the walk above takes a while
        or owners.running(folder.name)
    ):
        report.kept[IN_USE] += 1
        return None
    trash = folder.with_name(f".{folder.name}.{uuid.uuid4().hex[:8]}.cutpoint-prune")
    try:
        cache.retry_locked(lambda: folder.rename(trash), folder, "rename")
    except OSError as err:
        _failed(report, folder, f"it stays ({err.strerror or err})")
        return None
    if _used_since(trash, cutoff) or owners.running(folder.name):
        try:  # marked used just before the rename: give it back
            cache.retry_locked(lambda: trash.rename(folder), trash, "rename")
        except OSError as err:  # a run made the folder again meanwhile: it starts afresh
            _failed(
                report,
                folder,
                f"it was in use, but {trash.name} cannot go back ({err.strerror or err})",
            )
            return None
        report.kept[IN_USE] += 1
        return None
    errors = _rmtree(trash)
    if errors:
        _failed(report, folder, f"part of it is left in {trash.name} ({errors[0]})")
    return Removed(folder, size, newest)


def _remove_sound(folder: Path, report: Report, cutoff: float, owners: _Owners) -> Removed | None:
    """Remove the sound files of the cache folder ``folder`` (``sound/``) if it is still unused
    since ``cutoff``, holding their lock (not waiting); what was removed, or None (none there, in
    use, or a warning says why they stay). The folder's modification time is put back."""
    from cutpoint import sound  # noqa: PLC0415 - numpy and PyAV readers, only for a cap

    sub = folder / sound.FOLDER
    if not sub.is_dir() or sub.is_symlink():
        return None
    size = tree_stats(sub)[0]
    if report.dry_run:
        logger.info("Would remove the sound files %s (%s)", sub, human_size(size))
        report.sound.append(Removed(sub, size, cutoff))
        return report.sound[-1]
    if (
        _recently_used(cutoff, owners, again=True)
        or _used_since(folder, cutoff)
        or owners.running(folder.name)
    ):
        return None
    try:
        st = folder.stat()
        with folders.swap_lock(sub):
            (sub / sound.SIDECAR).unlink(missing_ok=True)  # first: no half folder counts
            errors = _rmtree(sub)
        os.utime(folder, ns=(st.st_atime_ns, st.st_mtime_ns))
    except FolderBusyError:  # another run makes them right now
        return None
    except OSError as err:
        _failed(report, sub, f"they stay ({err.strerror or err})", "sound files")
        return None
    if errors:
        _failed(report, sub, f"part of them is left ({errors[0]})", "sound files")
        size -= tree_stats(sub)[0]
    logger.info("Removed the sound files %s (%s)", sub, human_size(size))
    report.sound.append(Removed(sub, size, cutoff))
    return report.sound[-1]


def _failed(report: Report, folder: Path, why: str, what: str = "cache folder") -> None:
    message = f"Could not remove the {what} {folder}: {why}"
    logger.warning("%s", message)
    report.failed.append(folder)
    jsonout.warn("cache_remove_failed", message, [folder])


def _source_cache_folders(root: Path, report: Report) -> list[Path]:
    """The source cache folders in ``root``, by name. Removes what earlier prunes left
    (``report.leftovers``) unless ``report.dry_run``; skips symlinks and everything else."""
    out: list[Path] = []
    with os.scandir(root) as it:
        entries = sorted(it, key=lambda e: e.name)
    for e in entries:
        if not e.is_dir(follow_symlinks=False) or _is_link(e):
            continue
        path = Path(e.path)
        if LEFTOVER.fullmatch(e.name):
            if not report.dry_run:
                size = tree_stats(path)[0]
                if errors := _rmtree(path):
                    _failed(report, path, errors[0])
                else:
                    report.leftovers += size
            continue
        if FOLDER_NAME.fullmatch(e.name):
            out.append(path)
    return out


@contextlib.contextmanager
def _prune_lock(root: Path, dry_run: bool) -> Iterator[None]:
    if dry_run:
        yield
        return
    with folders.swap_lock(root / PRUNE_LOCK):
        yield


def _stale_entries(root: Path) -> list[tuple[Path, int, int]]:
    """The files of ``activity/`` and ``pano_vl/`` written by an older version than this one,
    which never reads them: ``(path, bytes, mtime_ns)``. An ``activity/`` file is stale when
    its ``version`` is below :data:`cutpoint.activity.DISCOVERY_VERSION`; a ``pano_vl/`` file
    when none of its keys has a version of :data:`cutpoint.pano.vlcheck.VL_VERSION` or more
    (an unreadable-as-JSON file or one without such keys, as an older file, is stale). A newer
    install shares this cache, so a newer version's file stays, as does a file that cannot be
    read. Regular files only."""
    from cutpoint import activity  # noqa: PLC0415 - only a prune needs the versions
    from cutpoint.pano import vlcheck  # noqa: PLC0415

    def discovery_current(data: object) -> bool:
        return (
            isinstance(data, dict)
            and isinstance(v := data.get("version"), int)
            and v >= activity.DISCOVERY_VERSION
        )

    out: list[tuple[Path, int, int]] = []
    for folder, current in (
        (activity.DISCOVERY_DIR, discovery_current),
        (vlcheck.VL_DIR, vlcheck.has_current_entries),
    ):
        try:
            with os.scandir(root / folder) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            continue
        for e in entries:
            if not e.name.endswith(".json") or not e.is_file(follow_symlinks=False):
                continue
            path = Path(e.path)
            try:
                st = e.stat(follow_symlinks=False)  # before the read: a later write changes it
                raw = path.read_bytes()
            except OSError:
                continue  # unreadable now: it stays
            try:
                data = json.loads(raw.decode("utf-8-sig"))
            except ValueError:
                data = None
            if not current(data):
                out.append((path, st.st_size, st.st_mtime_ns))
    return out


def _remove_stale(root: Path, report: Report) -> None:
    """Remove (``dry_run``: list) the files of :func:`_stale_entries` into ``report.stale``."""
    for path, size, mtime_ns in _stale_entries(root):
        if not report.dry_run:
            try:
                st = path.stat()
                if (st.st_mtime_ns, st.st_size) != (mtime_ns, size):
                    continue  # written meanwhile: it may be current now
                path.unlink()
            except FileNotFoundError:
                continue
            except OSError as err:
                _failed(report, path, f"it stays ({err.strerror or err})", "stale cache file")
                continue
        report.stale.append(Removed(path, size, mtime_ns / 1e9))


def prune(
    days: int, *, include_projects: bool = False, dry_run: bool = False, now: float | None = None
) -> Report:
    """Remove the source cache folders not used for ``days`` days, least recently used first
    (see the module docstring for what is kept), and the ``activity/`` and ``pano_vl/`` files
    of an older prompt or format version (``report.stale``), whatever their age or project
    (answers of another model stay; a newer version's files stay too).

    Args:
        days: Days without use (1 or more).
        include_projects: Also remove folders of projects in the projects folder (never one
            in use).
        dry_run: Only report what would be removed.
        now: The current time (seconds since the epoch; tests).

    Raises:
        ValueError: If ``days`` is below 1.
        FolderBusyError: If another prune is running.
    """
    if days < 1:
        raise ValueError(f"days must be 1 or more, not {days}")
    root = paths.cache_dir()
    report = Report(root, days, include_projects, dry_run)
    if not root.is_dir():
        return report
    cutoff = (time.time() if now is None else now) - days * DAY_S
    with _prune_lock(root, dry_run):
        owners = _owners()
        report.size = tree_stats(root)[0]
        found: list[tuple[float, Path]] = []
        for path in _source_cache_folders(root, report):
            _, newest, complete = tree_stats(path)
            if not complete or owners.owns(path.name, busy=True) or _locked(path):
                report.kept[IN_USE] += 1
            elif newest > cutoff:
                report.kept[RECENT] += 1
            elif not include_projects and owners.owns(path.name):
                report.kept[PROJECT] += 1
            else:
                found.append((newest, path))
        for newest, path in sorted(found, key=lambda f: f[0]):  # least recently used first
            if dry_run:
                report.removed.append(Removed(path, tree_stats(path)[0], newest))
            elif (done := _remove(path, report, cutoff, owners)) is not None:
                report.removed.append(done)
        if not dry_run and report.removed:
            _drop_timeline_entries(root, {os.path.normcase(r.path.name) for r in report.removed})
        _remove_stale(root, report)
    return report


def cap(
    max_size: int,
    *,
    include_projects: bool = False,
    dry_run: bool = False,
    keep: Collection[str] = (),
) -> Report:
    """Remove source cache folders, least recently used first, until the cache folder holds
    ``max_size`` bytes or less. What :func:`prune` keeps (except for its age) stays here too,
    and the folders named in ``keep``; a ``cache_over_cap`` warning says how much is left over
    and why when the cap cannot be met (``report.over_cap``; the caller logs it with
    :func:`warn_over_cap` after its own lines about the removals).

    Args:
        max_size: The cap in bytes (1 or more).
        include_projects: Also remove folders of projects in the projects folder (never one
            in use).
        dry_run: Only report what would be removed.
        keep: Names of cache folders to keep (the current run's sources).

    Raises:
        ValueError: If ``max_size`` is below 1.
        FolderBusyError: If another prune is running.
    """
    if max_size < 1:
        raise ValueError(f"max_size must be 1 byte or more, not {max_size}")
    root = paths.cache_dir()
    report = Report(root, None, include_projects, dry_run, max_size=max_size)
    if not root.is_dir():
        return report
    keep = {os.path.normcase(n) for n in keep}
    with _prune_lock(root, dry_run):
        owners = _owners()
        report.size = tree_stats(root)[0]
        found: list[tuple[float, Path, int]] = []
        spare: list[tuple[float, Path]] = []  # not in use: their sound files may go first
        stuck = {PROJECT: 0, IN_USE: 0}  # bytes kept for these reasons
        for path in _source_cache_folders(root, report):
            size, newest, complete = tree_stats(path)
            if (
                not complete
                or os.path.normcase(path.name) in keep
                or _recently_used(newest, owners)
                or owners.owns(path.name, busy=True)
                or _locked(path)
            ):
                report.kept[IN_USE] += 1
                stuck[IN_USE] += size
                continue
            spare.append((newest, path))
            if not include_projects and owners.owns(path.name):
                report.kept[PROJECT] += 1
                stuck[PROJECT] += size
            else:
                found.append((newest, path, size))
        total = report.size - report.leftovers
        for newest, path in sorted(spare, key=lambda f: f[0]):  # least recently used first
            if total <= max_size:
                break
            if (done := _remove_sound(path, report, newest, owners)) is not None:
                total -= done.bytes
                if owners.owns(path.name) and not include_projects:
                    stuck[PROJECT] -= done.bytes
        sizes = {r.path.parent: r.bytes for r in report.sound}
        failed = 0  # bytes of folders that could not be removed
        for newest, path, size in sorted(found, key=lambda f: f[0]):  # least recently used first
            size -= sizes.get(path, 0)  # its sound files are gone
            if total <= max_size:
                report.kept[RECENT] += 1
            elif dry_run:
                report.removed.append(Removed(path, size, newest))
                total -= size
            else:
                in_use = report.kept[IN_USE]
                # cutoff: its last use when listed, so a folder used since then stays
                done = _remove(path, report, newest, owners, recent=True)
                if done is not None:
                    report.removed.append(done)
                    total -= done.bytes
                elif report.kept[IN_USE] > in_use:
                    stuck[IN_USE] += size
                else:
                    failed += size
        report.after = total
        if not dry_run and report.removed:
            _drop_timeline_entries(root, {os.path.normcase(r.path.name) for r in report.removed})
    if total > max_size:
        report.over_cap = _over_cap(report, stuck, failed, owners)
    return report


def warn_over_cap(report: Report) -> None:
    """Log the ``cache_over_cap`` warning of :func:`cap`, if it has one."""
    if report.over_cap is not None:
        jsonout.log_warn("cache_over_cap", report.over_cap, [report.cache], logger=logger)


def _over_cap(report: Report, stuck: dict[str, int], failed: int, owners: _Owners) -> str:
    """The ``cache_over_cap`` message of :func:`cap`: how much is left over and why."""
    assert report.max_size is not None and report.after is not None
    why = []
    if stuck[PROJECT]:
        why.append(
            f"{human_size(stuck[PROJECT])} in {report.kept[PROJECT]} folder(s) of projects "
            "(cutpoint cache --max-size SIZE --all removes them)"
        )
    if stuck[IN_USE]:
        why.append(
            f"{human_size(stuck[IN_USE])} in {report.kept[IN_USE]} folder(s) in use "
            "(a run is using them, they were used within the last two hours, or they cannot be "
            "read in full)"
        )
    if failed:
        why.append(
            f"{human_size(failed)} in {len(report.failed)} folder(s) that could not be removed"
        )
    other = report.after - stuck[PROJECT] - stuck[IN_USE] - failed
    if other > 0:
        why.append(f"{human_size(other)} of other files, which are never removed")
    verb = "would stay" if report.dry_run else "stays"
    message = (
        f"The cache folder {verb} over its {human_size(report.max_size)} cap by "
        f"{human_size(report.after - report.max_size)} ({human_size(report.after)}): "
        + "; ".join(why or ["nothing more can be removed"])
    )
    if owners.kept_by_run and (earliest := owners.earliest_lock()) is not None:
        lock, taken = earliest
        message += (
            f"; the run lock {lock} (taken {datetime.fromtimestamp(taken):%Y-%m-%d %H:%M}) "
            "keeps every folder used since then: delete it if no run is active"
        )
    return message


def run_configured() -> Report | None:
    """The automatic pass at the end of ``analyze``, ``edit``, ``events`` and ``360 analyze``:
    :func:`cap` at ``cache_max_size`` of ``config.json``, keeping every folder of a project and
    the current run's sources (:func:`cutpoint.cache.used_folders`). Nothing without the key.
    Never raises: a bad value or a failure is a ``cache_cap_failed`` warning, as an interrupt
    (the run before it has finished)."""
    try:
        value = get_config().cache_max_size
        if value is None:
            return None
        try:
            max_size = parse_size(value)
        except ValueError as err:
            message = (
                f"{paths.config_file()}: cache_max_size is {value!r}: {err}; "
                "the cache size was not checked"
            )
            jsonout.log_warn("cache_cap_failed", message, [paths.config_file()], logger=logger)
            return None
        report = cap(max_size, keep=cache.used_folders())
    except (Exception, KeyboardInterrupt) as err:  # the run itself has succeeded
        logger.debug("cache size pass failed", exc_info=True)
        message = (
            "The cache size could not be checked against cache_max_size: "
            f"{str(err) or type(err).__name__}"
        )
        jsonout.log_warn("cache_cap_failed", message, logger=logger)
        return None
    if report.removed or report.sound:
        logger.info(
            "Cache over its %s cap: removed the sound files of %d folder%s and %d least recently "
            "used source cache folder%s (%s)",
            human_size(max_size),
            len(report.sound),
            "" if len(report.sound) == 1 else "s",
            len(report.removed),
            "" if len(report.removed) == 1 else "s",
            human_size(report.freed),
        )
    warn_over_cap(report)
    return report


def _drop_timeline_entries(root: Path, removed: set[str]) -> None:
    """Drop the entries of tsrepair's timeline index (:data:`cutpoint.stage.TIMELINE_INDEX`)
    whose copy was in one of the ``removed`` cache folders (names as ``os.path.normcase``
    gives them: an entry's case can differ from the disk's on Windows) and is still missing (a run may
    have made it again meanwhile). Under the index's lock; when another run holds it, the
    index stays as it is (readers reject an entry whose copy is missing), as when it cannot be
    written."""
    path = root / stage.TIMELINE_INDEX
    if not path.is_file():
        return
    try:
        with stage.index_lock(path):
            data = cache.load_json(path)
            if not isinstance(data, dict):
                return
            keep = {
                k: v
                for k, v in data.items()
                if not (
                    isinstance(v, dict)
                    and isinstance(file := v.get("file"), str)
                    # as tsrepair writes it (posix)
                    and os.path.normcase(file.split("/", 1)[0]) in removed
                    and not os.path.lexists(root / file)
                )
            }
            if len(keep) < len(data):
                cache.save_json(path, keep)
                logger.debug("timeline index: %d entries dropped", len(data) - len(keep))
    except (FolderBusyError, OSError) as err:
        logger.debug("timeline index not cleaned (%s)", err)
