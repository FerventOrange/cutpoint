"""Delete a project's own files (``cutpoint ui``, Settings > Delete this project).

Only what Cutpoint wrote goes: the result files and folders of a project folder (:data:`OWN_FILES`,
:data:`OWN_DIRS`, the finals and their subtitles and timelines, the hidden temporary, backup,
resume and lock names of a run) and, in each clips folder whose ``manifest.json`` Cutpoint wrote,
the manifest and the clips and ``.srt`` it lists, each only while its size and modification
time are those the manifest recorded when Cutpoint wrote it; in each ``<clips>_qa`` folder the
QA report and sheets. A clip or ``.srt`` changed since stays, listed with the reason, and so
does a whole clips folder whose manifest has no such record (an older version's) or was
changed. Everything else stays: staged footage copies, clips added by hand, HUD presets
(``hud_presets``, which a user may have calibrated), unknown files and folders, and anything that
is, or holds, a source video of a project (:class:`Sources`). A symlink or junction is never
followed; it stays (and with it the folder that holds it). The project folder itself goes only
once it is empty.

The files go to the Recycle Bin / Trash. ``send2trash`` deletes for good on Windows when an item
cannot be recycled (network, removable and ``subst`` drives, a bin set to delete at once, an item over the
bin's size limit) and in a container there is no trash: :func:`trash_blocker` finds those cases
first, and :func:`remove_items` then raises :class:`NoTrash` instead, so the page can ask.
"""

from __future__ import annotations

import contextlib
import fnmatch
import os
import re
import stat
import sys
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import send2trash

from cutpoint import cache, config, folders, planning, runstate, winvol
from cutpoint.projectfiles import (
    ACTIVITY,
    CRASHES,
    EVENTS_JSON,
    EVENTS_TXT,
    HIGHLIGHTS,
    MANIFEST,
    MIX_EXCLUDE,
    MIX_REPORT,
    MIX_SEGMENTS,
    MIX_SHEET,
    PANO,
    PANO_TIMINGS,
    PRE_EVENTS,
    PROGRESS,
    RERANK_BACKUP,
    TELEMETRY,
    TRANSCRIPT,
    UI_DIR,
)
from cutpoint.utils import VIDEO_EXTS, matches_glob

OWN_FILES = frozenset(
    {
        HIGHLIGHTS,
        PRE_EVENTS,
        RERANK_BACKUP,
        TRANSCRIPT,
        EVENTS_JSON,
        EVENTS_TXT,
        PROGRESS,
        ACTIVITY,
        CRASHES,
        TELEMETRY,
        MIX_SEGMENTS,
        MIX_REPORT,
        MIX_SHEET,
        MIX_EXCLUDE,
        PANO,
        PANO_TIMINGS,
    }
)
OWN_DIRS = frozenset(
    {
        UI_DIR,
        "crash_check",
        "visual_check",
        "action_cam_features",
        "discovery",
        "pano_paths",
        "pano_candidates",
    }
)
# Kept with a reason: discovered presets (``cutpoint events``) that the user is told to edit
KEPT_DIRS = {"hud_presets": "HUD presets you may have edited"}
# ``assemble``'s final.* / final_<x>.* and ``edit``'s <name>-final.*, with their subtitles
# (.srt, .ass) and timelines (.fcpxml, .otio) of the same name
FINAL_FILE = re.compile(r"(?:[^.].*-)?final(?:_.*)?\.(?:mp4|fcpxml|otio|srt|ass)")
FINAL_VIDEO = re.compile(r".*\.(?:mp4|fcpxml|otio)")
# Hidden names a run leaves in the project folder: .assemble-tmp-<id>, the staging, backup,
# resume and lock names of folders.py (.<name>.cutpoint-tmp|bak|resume|lock), the save marker of
# cache.SAVING (.<name>.cutpoint-saving), .<stem>.part.<ext> and the <name>.<8 hex>.bak backups
# a killed save left (cache._BACKUP) and its <name>.<8 random>.tmp temp files (cache.HeldOutputs)
HIDDEN_OWN = re.compile(
    r"\.assemble-tmp-[^/\\]+|\.[^/\\]+\.cutpoint-(?:tmp|bak|resume|lock|saving)"
    r"|\.[^/\\]+\.part\.\w+|[^/\\]+\.[0-9a-f]{8}\.bak|" + cache.HELD_TMP.pattern
)
# the ranking a failed Undo/Redo ranking swap keeps (cutpoint.rerank._keep_ranking): it goes to
# the trash with the rest of the project
KEPT_RANKING = re.compile(
    re.escape(Path(RERANK_BACKUP).stem) + r"\.kept-\d{8}-\d{6}(?:-\d+)?\.json"
)
LOCK_FILE = re.compile(r"\.(.+)\.cutpoint-lock")
RUN_LOCK = f".{runstate.LOCK_NAME}.cutpoint-lock"  # held by the delete itself, never in the plan
# What ``360 qa`` writes into ``<clips>_qa`` (cutpoint.pano.qa, qa_compare)
QA_FILE = re.compile(r"qa\.json|edge_gap\.json|(?:flagged|overview)_\d+\.jpg")


class NoTrash(OSError):
    """The Recycle Bin / Trash cannot take the files (none on this drive or here, say); nothing
    is lost: the files are still there, or in the trash."""


@dataclass
class Plan:
    """What deleting a project removes and keeps."""

    items: list[Path] = field(default_factory=list)  # files and folders to remove, each as one
    sizes: list[int] = field(default_factory=list)  # bytes inside each of ``items``
    files: int = 0  # files inside ``items``
    kept: list[str] = field(default_factory=list)  # what stays, with its reason when it has one
    deleted: list[str] = field(default_factory=list)  # names of the finals and timelines that go
    # the damaged projects that keep videos here (:attr:`Sources.unknown`)
    damaged: list[str] = field(default_factory=list)
    # the clips, ``.srt`` and manifests that go as Cutpoint wrote them, each with its
    # :func:`~cutpoint.folders.entry_stamp` then: one changed since stays (:func:`remove_items`)
    own: dict[Path, tuple[int, int, int]] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return sum(self.sizes)


def _is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _walk(path: Path) -> tuple[list[Path], list[Path]]:
    """``(paths to remove, paths kept)`` for ``path``.

    A folder with nothing kept inside goes as one path; otherwise its removable children go
    one by one. A link is kept, never followed."""
    if _is_link(path):
        return [], [path]
    try:
        if path.is_file():
            return [path], []
        if not path.is_dir():
            return [], [path]
        children = sorted(path.iterdir())
    except OSError:
        return [], [path]
    items: list[Path] = []
    kept: list[Path] = []
    for child in children:
        i, k = _walk(child)
        items += i
        kept += k
    return ([path] if not kept else items), kept


def _measure(path: Path) -> tuple[int, int]:
    """``(files, bytes)`` inside ``path`` (a file, or a folder with no link in it)."""
    try:
        if path.is_file():
            return 1, path.lstat().st_size
        children = list(path.iterdir())
    except OSError:
        return 0, 0
    files = size = 0
    for child in children:
        f, s = _measure(child)
        files += f
        size += s
    return files, size


def _listed(folder: Path) -> list[Path]:
    """The entries of ``folder`` now; none if it cannot be listed."""
    try:
        return sorted(folder.iterdir())
    except OSError:
        return []


def _only(folder: Path, pattern: re.Pattern[str]):
    """:func:`_walk` for a folder of which only the files matching ``pattern`` go; the folder
    goes as one path when nothing else is in it."""
    try:
        children = sorted(folder.iterdir())
    except OSError:
        return [], [folder]
    items: list[Path] = []
    kept: list[Path] = []
    for child in children:
        if pattern.fullmatch(child.name):
            i, k = _walk(child)
            items += i
            kept += k
        else:
            kept.append(child)
    return ([folder] if not kept else items), kept


CHANGED = "changed since Cutpoint wrote it"
UNSTAMPED = "made by an older version of Cutpoint, or its manifest.json was changed"


def _clips_folder(
    folder: Path,
) -> tuple[list[Path], list[tuple[Path, str | None]], dict[Path, tuple[int, int, int]]]:
    """:func:`_walk` for a folder that may hold clips, each kept path with its reason (or
    None), and the stamp of each file of Cutpoint's that goes (:attr:`Plan.own`). When Cutpoint
    wrote its ``manifest.json``, the manifest and the clips and ``.srt`` it lists go, each only
    while its size and mtime are those the manifest recorded
    (:func:`~cutpoint.folders.recorded_stamps`); one that is not stays (:data:`CHANGED`). A
    manifest without them (an older version's, or changed) keeps the whole folder
    (:data:`UNSTAMPED`). A ``<clips>_qa`` folder of ``360 qa`` loses its report and sheets."""
    manifest = folder / MANIFEST
    if folder.name.endswith("_qa") and (folder / "qa.json").is_file():
        items, left = _only(folder, QA_FILE)
        # each report and sheet is stamped like a clip, so :func:`_unchanged` re-lists the folder
        # before it goes whole (a file added since the plan stays)
        own = {
            c: stamp
            for c in _listed(folder)
            if QA_FILE.fullmatch(c.name) and c.is_file() and (stamp := folders.entry_stamp(c))
        }
        return items, [(k, None) for k in left], own
    if (
        not manifest.is_file()
        or _is_link(manifest)
        or planning.foreign_manifest(folder) is not None
    ):
        return [], [(folder, None)], {}
    if not (stamps := folders.recorded_stamps(folder)):
        return [], [(folder, UNSTAMPED)], {}
    try:
        children = sorted(folder.iterdir())
    except OSError:
        return [], [(folder, None)], {}
    keys = {config.path_key(c.name, folder) for c in children}
    # HFS+ lists a name decomposed that the manifest recorded composed (#1914); the other form
    # counts only while the recorded one is not there too (then it is a file of its own)
    composed = {_nfc(k): k for k in stamps}
    items: list[Path] = []
    kept: list[tuple[Path, str | None]] = []
    own: dict[Path, tuple[int, int, int]] = {}
    for child in children:
        key: str | None = config.path_key(child.name, folder)
        if key not in stamps:
            key = composed.get(_nfc(key))
            key = None if key in keys else key
        if key is None:
            kept.append((child, None))
        elif (stamp := folders.entry_stamp(child)) and folders._own(stamp, stamps[key]):
            items.append(child)
            own[child] = stamp
        else:
            kept.append((child, CHANGED))
    return ([folder] if not kept else items), kept, own


def _nfc(path: str) -> str:
    """``path`` with accents composed. They count as equal in both Unicode forms on every disk:
    HFS+ lists a name decomposed that a project recorded composed. Where both are two files,
    one too many stays."""
    return unicodedata.normalize("NFC", path)


def _file_id(st: os.stat_result) -> tuple[int, int] | None:
    """What :func:`os.path.samestat` compares; None without usable inode numbers (0 on some
    network shares), which would make every file the same one."""
    return (st.st_dev, st.st_ino) if st.st_ino else None


def _upwards(path: str) -> Iterator[str]:
    """``path`` and every folder above it."""
    while True:
        yield path
        parent = os.path.dirname(path)  # noqa: PTH120
        if parent == path:
            return
        path = parent


def skipped_folder(full: str, exclude: Sequence[str]) -> bool:
    """``find_videos`` does not list the sub-folder ``full`` because of ``exclude``."""
    full = full.replace("\\", "/").rstrip("/").lower() + "/"
    return any(fnmatch.fnmatchcase(full, x.lower().replace("\\", "/")) for x in exclude)


@dataclass(frozen=True)
class SourceFolder:
    """How a project reads a folder it has as its source (``find_videos``)."""

    who: str = field(compare=False)  # the project's name
    recursive: bool = False
    exclude: tuple[str, ...] = ()
    exts: frozenset[str] = frozenset(VIDEO_EXTS)
    root: str = ""  # the folder as recorded (:func:`source_key`): ``exclude`` is matched below it
    # this is where ``source_remap`` reads ``root``
    remapped: bool = False

    def skips(self, folder: str, below: tuple[str, ...], name: str) -> bool:
        """The listing leaves out the file ``name``, in the sub-folder ``below`` of ``folder``.
        Where its path has two spellings, both must be left out."""
        if not self.exclude and not self.remapped:
            return False
        roots = {self.root, config.unc_path(self.root)} | (set() if self.remapped else {folder})
        for root in roots:
            file = os.path.join(root, *below, name)  # noqa: PTH118
            if matches_glob(file, self.exclude):
                continue
            if self.remapped:
                if config._remap_excluded(file):
                    continue
            elif any(
                skipped_folder(os.path.join(root, *below[: n + 1]), self.exclude)  # noqa: PTH118
                for n in range(len(below))
            ):
                continue
            return False
        return True


class Sources:
    """The files and folders projects read, for :func:`make_plan`.

    Each is known by its path (:func:`source_key`) and by its file identity, which also matches
    another case on macOS, a Windows short name and a mapped drive's network path. A false match
    (inode numbers are not reliable on every file system) only keeps more."""

    def __init__(self) -> None:
        # each source and every folder above it (a folder that holds a source stays) -> project
        self.paths: dict[str, str] = {}
        self.ids: dict[tuple[int, int], str] = {}
        self.seen: set[str] = set()
        self.real: dict[str, str] = {}  # folder -> its source_key: resolved once for all its files
        # folders whose videos a project reads
        self.folders: dict[str | tuple[int, int], list[SourceFolder]] = {}
        self.exts: set[str] = set()  # what any of them looks for
        self.recursive = False  # one of them is listed with its sub-folders
        self.above: dict[Path, list[tuple[SourceFolder, str, tuple[str, ...]]]] = {}  # _rules
        # the projects whose files do not tell their sources, each with the reason
        self.unknown: list[str] = []

    def add(self, path: str, who: str, *, check: bool = True) -> None:
        """Project ``who`` reads the file or folder ``path``. Without ``check`` the disk is not
        asked for its identity (a drive that may hang)."""
        for p in _upwards(self._key(path)):
            if p in self.seen:
                break  # and so is every folder above it
            self.seen.add(p)
            self.paths.setdefault(_nfc(p), who)
            if check and (same := self._identity(p)):
                self.ids.setdefault(same, who)

    def add_folder(self, path: str, rule: SourceFolder, *, check: bool = True) -> None:
        """A project reads the videos in the folder ``path`` as ``rule`` says."""
        key = self._key(path)
        for k in (_nfc(key), self._identity(key) if check else None):
            if k is not None and rule not in (rules := self.folders.setdefault(k, [])):
                rules.append(rule)
        self.exts |= rule.exts
        self.recursive = self.recursive or rule.recursive
        self.above.clear()

    def _key(self, path: str) -> str:
        try:
            if sys.platform != "win32":
                folder, name = os.path.split(os.path.abspath(path))  # noqa: PTH100
                if name and folder not in self.real:
                    self.real[folder] = source_key(folder)
                if name and not os.path.islink(p := os.path.join(self.real[folder], name)):  # noqa: PTH114, PTH118
                    return os.path.normcase(p)
            return source_key(path)
        except OSError:  # it cannot be resolved: compared as spelled
            return os.path.normcase(os.path.abspath(path))  # noqa: PTH100

    @staticmethod
    def _identity(path: str) -> tuple[int, int] | None:
        try:
            return _file_id(os.stat(path))  # noqa: PTH116
        except (OSError, ValueError):  # missing or unreadable: its path and parents still count
            return None

    def holds(self, item: Path) -> str | None:
        """The project that reads a source that ``item`` is or holds.

        Raises:
            OSError: ``item`` cannot be checked.
        """
        if not self.paths:
            return None
        if who := self.paths.get(_nfc(source_key(str(item)))):
            return who
        same = _file_id(item.stat())
        return self.ids.get(same) if same else None

    def lists(self, item: Path) -> str | None:
        """The project that has a folder above a video that ``item`` is or holds as its source,
        and finds the video there (analysed already or not).

        Raises:
            OSError: ``item`` or a folder above it cannot be checked.
        """
        if not self.folders:
            return None
        if not stat.S_ISDIR(item.stat().st_mode):
            return self._reader(item.parent, [item.name])
        names: list[str] = []
        for child in item.iterdir():
            if child.is_dir():
                if who := self.lists(child):
                    return who
            else:
                names.append(child.name)
        return self._reader(item, names)

    def _reader(self, folder: Path, names: list[str]) -> str | None:
        """The project that finds one of the files ``names`` of ``folder``."""
        names = [n for n in names if Path(n).suffix.lower() in self.exts]
        for rule, root, below in self._rules(folder) if names else []:
            for name in names:
                if Path(name).suffix.lower() in rule.exts and not rule.skips(root, below, name):
                    return rule.who
        return None

    def _rules(self, folder: Path) -> list[tuple[SourceFolder, str, tuple[str, ...]]]:
        """The source folders that list the files in ``folder``, each with its path and the
        sub-folders from there to ``folder``."""
        if (known := self.above.get(folder)) is not None:
            return known
        found: list[tuple[SourceFolder, str, tuple[str, ...]]] = []
        below: tuple[str, ...] = ()
        for p in _upwards(source_key(str(folder))):
            same = _file_id(os.stat(p))  # noqa: PTH116
            rules = list(self.folders.get(_nfc(p), []))
            if same:
                rules += [r for r in self.folders.get(same, []) if r not in rules]
            for rule in rules:
                if not below or rule.recursive:
                    found.append((rule, p, below))
            if not self.recursive:
                break
            below = (os.path.basename(p), *below)  # noqa: PTH119
        self.above[folder] = found
        return found


MAY_USE = "may be used by a damaged project"


def _has_video(item: Path) -> bool:
    files = item.rglob("*") if item.is_dir() else [item]
    return any(f.suffix.lower() in VIDEO_EXTS for f in files)


def _why_kept(item: Path, protected: Sources, *, listed: bool) -> str | None:
    """Why ``item`` stays although it is Cutpoint's own, else None. ``listed``: a video that a
    project only finds in its source folder, or may use (:attr:`Sources.unknown`), counts too."""
    try:
        who = protected.holds(item) or (protected.lists(item) if listed else None)
    except OSError:
        return "could not be compared with the sources of your projects"
    if who:
        return f"used as a source by project {who}"
    if protected.unknown and listed and _has_video(item):
        return MAY_USE
    return None


def make_plan(project: Path, protected: Sources | None = None) -> Plan:
    """What deleting ``project`` removes and what stays (nothing is touched).

    ``protected`` has the source videos and folders of every project: an entry that is or holds
    one of them stays, as does a final or a clips folder with a video that a project finds in
    its source folder, and every one while the sources of a project are unknown
    (:attr:`Sources.unknown`). Such a listing also finds the previews and temporary videos in
    Cutpoint's own folders (:data:`OWN_DIRS`, :data:`HIDDEN_OWN`) below a ``--recursive``
    source; those go, or no project under it could be deleted."""
    plan = Plan()
    protected = protected or Sources()
    kept: list[tuple[Path, str | None]] = []
    for entry in sorted(project.iterdir()):
        if entry.name == RUN_LOCK:
            continue
        if _is_link(entry):
            items, left = [], [entry]
        elif entry.is_dir():
            if entry.name in KEPT_DIRS:
                kept.append((entry, KEPT_DIRS[entry.name]))
                continue
            if entry.name in OWN_DIRS or HIDDEN_OWN.fullmatch(entry.name):
                items, left = _walk(entry)
            else:
                items, why_left, own = _clips_folder(entry)
                plan.own |= own
                kept += why_left
                left = []
        elif (
            entry.name in OWN_FILES
            or FINAL_FILE.fullmatch(entry.name)
            or KEPT_RANKING.fullmatch(entry.name)
            or HIDDEN_OWN.fullmatch(entry.name)
        ):
            items, left = _walk(entry)
        else:
            items, left = [], [entry]
        kept += [(k, None) for k in left]
        listed = entry.name not in OWN_DIRS and not HIDDEN_OWN.fullmatch(entry.name)
        for item in items:
            if why := _why_kept(item, protected, listed=listed):
                kept.append((item, why))
            else:
                plan.items.append(item)
    for item in plan.items:
        files, size = _measure(item)
        plan.files += files
        plan.sizes.append(size)
        if item.parent == project and FINAL_VIDEO.fullmatch(item.name):
            plan.deleted.append(item.name)
    if any(why == MAY_USE for _, why in kept):
        plan.damaged = protected.unknown
        kept.sort(key=lambda k: k[1] != MAY_USE)  # first: the page shows only the start
    for path, why in kept:
        name = path.relative_to(project).as_posix() + ("/" if path.is_dir() else "")
        plan.kept.append(f"{name} ({why})" if why else name)
    return plan


def locked(project: Path) -> bool:
    """A run holds the project's lock or one of its clips folders' locks (a stale lock of a
    process that is gone does not count)."""
    if folders.lock_held(project / runstate.LOCK_NAME):
        return True
    try:
        names = [e.name for e in project.iterdir()]
    except OSError:
        return False
    return any(
        (m := LOCK_FILE.fullmatch(n)) is not None and folders.lock_held(project / m.group(1))
        for n in names
    )


# --- is there a trash that keeps what it is given?


def in_container() -> bool:
    """Running in a container (Docker, Podman): no desktop trash there."""
    return (
        sys.platform != "win32"
        and (Path("/.dockerenv").exists() or Path("/run/.containerenv").exists())
    ) or bool(os.environ.get("container"))  # noqa: SIM112 - the name podman and systemd set


def _bin_settings(guid: str) -> tuple[int, int | None]:
    """``(NukeOnDelete, MaxCapacity in MB or None)`` the Recycle Bin of the volume ``guid`` is
    set to (None: no capacity of its own, Windows' default applies).

    Raises:
        FileNotFoundError: The volume has no settings key of its own: Windows' defaults apply.
    """
    import winreg  # noqa: PLC0415

    if sys.platform != "win32":
        raise ImportError("the Windows registry exists only on Windows")

    key = rf"Software\Microsoft\Windows\CurrentVersion\Explorer\BitBucket\Volume\{guid}"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:  # type: ignore[attr-defined]
        try:
            nuke = int(winreg.QueryValueEx(k, "NukeOnDelete")[0])  # type: ignore[attr-defined]
        except FileNotFoundError:
            nuke = 0
        try:
            return nuke, int(winreg.QueryValueEx(k, "MaxCapacity")[0])  # type: ignore[attr-defined]
        except FileNotFoundError:
            return nuke, None


def _policy() -> tuple[bool, int | None]:
    """``(NoRecycleFiles, RecycleBinSize in percent or None)`` set by Group Policy (HKCU and HKLM
    ``...\\Policies\\Explorer``)."""
    import winreg  # noqa: PLC0415

    if sys.platform != "win32":
        raise ImportError("the Windows registry exists only on Windows")

    no_recycle, percent = False, None
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):  # type: ignore[attr-defined]
        try:
            with winreg.OpenKey(
                hive, r"Software\Microsoft\Windows\CurrentVersion\Policies\Explorer"
            ) as k:  # type: ignore[attr-defined]
                for name in ("NoRecycleFiles", "RecycleBinSize"):
                    try:
                        value = int(winreg.QueryValueEx(k, name)[0])  # type: ignore[attr-defined]
                    except FileNotFoundError:
                        continue
                    if name == "NoRecycleFiles":
                        no_recycle = no_recycle or value == 1
                    else:
                        percent = value
        except FileNotFoundError:
            continue
    return no_recycle, percent


def _default_capacity_mb(total_mb: int) -> int:
    """Windows' default Recycle Bin size for a volume of ``total_mb``: 10% up to 40 GB, then 5%
    of the rest, from 4 GB."""
    return total_mb // 10 if total_mb <= 40960 else 4096 + (total_mb - 40960) * 5 // 100


def windows_blocker(items: list[tuple[Path, int]]) -> str | None:
    """Why the Recycle Bin might not keep ``items`` (path, bytes), else None.

    Windows deletes for good what it cannot recycle: on a network, removable or ``subst`` drive, with
    ``NukeOnDelete`` or a Group Policy that turns the bin off, and when one operation holds more
    than the bin's size limit (it empties the oldest entries). Per volume the sum must fit in
    90% of the limit, less what the bin already holds. Unknown counts as a reason."""
    try:
        sizes: dict[str, int] = {}
        for path, size in items:
            drive = os.path.splitdrive(os.path.abspath(path))[0]  # noqa: PTH100
            if (
                len(drive) == 2
                and drive[1] == ":"
                and winvol.dos_target(drive).startswith("\\??\\")
            ):
                # realpath would show the real folder, but the Shell gets the X: paths and
                # recycles nothing there
                return "it is on a substituted drive (subst), which has no Recycle Bin"
            real = os.path.realpath(path)
            if real.startswith("\\\\"):
                return "it is on a network share, which has no Recycle Bin"
            root = winvol.mount_root(real)
            sizes[root] = sizes.get(root, 0) + size
        no_recycle, percent = _policy()
        for root, total in sizes.items():
            if winvol.drive_type(root) != winvol.DRIVE_FIXED:
                return f"{root} is not a fixed drive, so it has no Recycle Bin"
            if no_recycle:
                return "a Group Policy turns the Recycle Bin off"
            guid = winvol.volume_guid(root)
            try:
                nuke, capacity_mb = _bin_settings(guid)
            except FileNotFoundError:
                nuke, capacity_mb = 0, None
            if nuke:
                return f"the Recycle Bin of {root} is set to delete files at once"
            if capacity_mb is None:
                capacity_mb = _default_capacity_mb(winvol.volume_total_mb(root))
            if percent is not None:
                capacity_mb = winvol.volume_total_mb(root) * percent // 100
            room = capacity_mb * 2**20 * 9 // 10 - winvol.bin_used(root)
            if total > room:
                return f"the files are bigger than the room in the Recycle Bin of {root}"
    except (OSError, ValueError, AttributeError) as err:
        return f"Cutpoint cannot tell whether the Recycle Bin will keep the files ({err})"
    return None


def on_fixed_drive(absolute: str) -> bool:
    """Windows: ``absolute`` is on a local fixed drive (not a network or removable one)."""
    drive = os.path.splitdrive(absolute)[0]
    try:
        return (
            bool(drive)
            and not drive.startswith("\\\\")
            and winvol.drive_type(drive + "\\") == winvol.DRIVE_FIXED
        )
    except (OSError, AttributeError):
        return False


def plain_path(path: str) -> str:
    """``path`` without the ``\\\\?\\`` Windows takes before a drive path (``\\\\?\\D:\\a``) or a share
    (``\\\\?\\UNC\\server\\share``), which names the same file, and as a drive path a loopback
    share of one (``\\\\localhost\\D$\\a`` is ``D:\\a``); any other path is unchanged but for its
    separators (Windows takes ``/`` for ``\\``)."""
    if sys.platform == "win32" and not path.startswith("\\\\?\\"):
        path = path.replace("/", "\\")  # a ``\\\\?\\`` path takes no ``/``
    if path[:8].upper() == "\\\\?\\UNC\\":
        path = "\\\\" + path[8:]
    elif re.match(r"\\\\\?\\[A-Za-z]:", path):
        return path[4:]
    if m := re.match(r"\\\\localhost\\([A-Za-z])\$(?:\\|$)", path, re.IGNORECASE):
        return f"{m.group(1)}:\\{path[m.end() :]}"
    return path


def source_key(path: str) -> str:
    """Normcased path for comparing ``path`` with project items: resolved (``realpath``) only on
    a local fixed drive; a network or removable path is never resolved, which could hang."""
    absolute = os.path.abspath(plain_path(path))  # noqa: PTH100 - Path.resolve() would follow links
    if sys.platform == "win32" and not on_fixed_drive(absolute):
        return os.path.normcase(absolute)
    return os.path.normcase(os.path.realpath(absolute))


def trash_blocker(items: list[tuple[Path, int]]) -> str | None:
    """Why ``items`` (path, bytes) would not reach a trash that keeps them here, else None."""
    if in_container():
        return "there is no trash in a container"
    return windows_blocker(items) if sys.platform == "win32" else None


def _unchanged(plan: Plan) -> list[tuple[Path, int]]:
    """``plan``'s items (path, bytes) still there, less the files of :attr:`Plan.own` changed
    since the plan. A clips folder that was to go as one path goes so only while it holds just
    those files, unchanged; else only its unchanged ones go and the rest stays."""
    items: list[tuple[Path, int]] = []
    for path, size in zip(plan.items, plan.sizes, strict=True):
        if path in plan.own:
            if folders.entry_stamp(path) == plan.own[path]:
                items.append((path, size))
            continue
        files = {f: s for f, s in plan.own.items() if f.parent == path}
        if not files:
            if os.path.lexists(path):
                items.append((path, size))
            continue
        if _is_link(path) or not path.is_dir():
            continue
        same = [(f, s[1]) for f, s in files.items() if folders.entry_stamp(f) == s]
        try:
            whole = len(same) == len(files) and set(path.iterdir()) == set(files)
        except OSError:
            whole = False
        items += [(path, size)] if whole else same
    return items


def remove_items(plan: Plan, *, permanent: bool) -> None:
    """Remove ``plan``'s paths to the Recycle Bin / Trash, or for good with ``permanent``.

    The trash is one ``send2trash`` call for all of them, guarded first by
    :func:`trash_blocker`, which sums the sizes per volume. A clip, ``.srt`` or manifest
    changed since the plan stays, as does a file added to a clips folder since
    (:func:`_unchanged`).

    Raises:
        NoTrash: The trash cannot be trusted with them (:func:`trash_blocker`) or refused them
            (``TrashPermissionError``; on macOS the plain error for a volume without a trash);
            checked before any is moved, so nothing is lost.
        OSError: A path could not be deleted (a file in use, say); other items may be gone.
    """
    items = _unchanged(plan)
    if permanent:
        for item, _ in items:
            if item.is_dir() and not _is_link(item):
                folders._remove_leftover(item, "part of the project being deleted")
            else:
                item.unlink()
        return
    if why := trash_blocker(items):
        raise NoTrash(why)
    if not items:
        return
    try:
        send2trash.send2trash([str(p) for p, _ in items])
    except send2trash.TrashPermissionError as err:
        raise NoTrash(f"the trash refused {err.filename}") from err
    except OSError as err:
        if (
            sys.platform == "darwin"
            and not isinstance(err, PermissionError)
            and "trash" in str(err).lower()
        ):
            raise NoTrash(str(err)) from err  # a volume without a trash
        raise


def remove_folder(project: Path) -> None:
    """Remove the project folder if nothing is left in it."""
    with contextlib.suppress(OSError):
        project.rmdir()
