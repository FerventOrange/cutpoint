"""Delete a project's own files (``cutpoint ui``, Settings > Delete this project).

Only what Cutpoint wrote goes: the result files and folders of a project folder (:data:`OWN_FILES`,
:data:`OWN_DIRS`, the hidden temporary, backup, resume and lock names of a run); the finals and
their subtitles and timelines that its record of the files it wrote (``.cutpoint-written.json``,
:mod:`cutpoint.written`) lists, each only while its size and modification time are those
recorded, and then that record, last (one it cannot read stays, and so does one kept aside as
unreadable); in each clips folder whose ``manifest.json`` Cutpoint
wrote, the manifest and the clips and ``.srt`` it lists, each only while its size and
modification time are those the manifest recorded when Cutpoint wrote it; in each
``<clips>_qa`` folder the QA report and sheets its record lists, likewise. A final, clip,
``.srt`` or QA file changed since stays, listed with the reason, and so does a file named like a
final that no record lists (:data:`NOT_RECORDED`: an older version's, or the user's), a whole
clips folder whose manifest has no such record (an older version's) or was changed, and a whole
``<clips>_qa`` folder with no record (:data:`OLD_QA`). Folders and files are looked up in a
record by their real names as the folder lists them, never by the names the record holds.
Everything else stays: staged footage copies, clips added by hand, HUD presets
(``hud_presets``, which a user may have calibrated), unknown files and folders, and anything that
is, or holds, a source video of a project (:class:`Sources`). A symlink or junction is never
followed; it stays (and with it the folder that holds it). The project folder itself goes only
once it is empty.

A file goes only while its size and time are those the plan recorded, so anything added or
changed since the plan stays (:func:`remove_items`) and is counted in :attr:`Plan.kept`. When
something of Cutpoint's has to stay (a source of another project, a file in use, with the
record that lists it), the project stays listed as partly deleted: its ``ui/meta.json`` is left
as a marker that lists what stayed and the stamp of a ``highlights.json`` that could not be
removed (:func:`_write_marker`, :func:`highlights_stamp`), so a later delete, planned afresh, can
remove the rest; files of the user's alone never keep it listed. A clips
or ``<clips>_qa`` folder goes, file by file, with ``os.rmdir`` once it is empty, also to the
trash, and Cutpoint's own folders (``ui/`` and the others) go to the trash as one entry while
they hold only what the plan recorded. Known limit: those own folders are Cutpoint's by name, so
a file put into one before the plan is made goes with it.

The files go to the Recycle Bin / Trash. ``send2trash`` deletes for good on Windows when an item
cannot be recycled (network, removable and ``subst`` drives, a bin set to delete at once, an item over the
bin's size limit) and in a container there is no trash: :func:`trash_blocker` finds those cases
first, and :func:`remove_items` then raises :class:`NoTrash` instead, so the page can ask.
"""

from __future__ import annotations

import contextlib
import errno
import fnmatch
import ipaddress
import os
import re
import socket
import stat
import sys
import unicodedata
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import send2trash

from cutpoint import cache, config, folders, planning, runstate, winvol, written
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
    WRITTEN,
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
# The names older versions gave ``assemble``'s final.* / final_<x>.* and ``edit``'s
# <name>-final.*, with their subtitles (.srt, .ass) and timelines (.fcpxml, .otio): only for the
# reason a file that no record lists stays (:data:`NOT_RECORDED`), in any case (``Final.mp4``);
# none goes by its name
FINAL_FILE = re.compile(r"(?:[^.].*-)?final(?:_.*)?\.(?:mp4|fcpxml|otio|srt|ass)", re.IGNORECASE)
# of the recorded files that go, those :attr:`Plan.deleted` names
FINAL_VIDEO = re.compile(r".*\.(?:mp4|fcpxml|otio)")
# The lock of the record (cutpoint.written: folders.swap_lock) and the temp file a write of it
# killed hard leaves (cache.atomic_path: <name>.<pid>.<host>.<8 of tempfile's alphabet>.tmp)
RECORD_OWN = re.compile(
    re.escape(f".{WRITTEN}.cutpoint-lock")
    + "|"
    + re.escape(WRITTEN)
    + r"\.\d+\.[0-9a-f]{8}\.[a-z0-9_]{8}\.tmp"
)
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
# What ``360 qa`` writes into ``<clips>_qa`` (cutpoint.pano.qa, qa_compare): only for the reason
# a file that the folder's record does not list stays (:data:`NOT_RECORDED`)
QA_FILE = re.compile(r"qa\.json|edge_gap\.json|(?:flagged|overview)_\d+\.jpg")


class NoTrash(OSError):
    """The Recycle Bin / Trash cannot take the files (none on this drive or here, say); nothing
    is lost: the files are still there, or in the trash."""

    moved: bool = False  # set by remove_items: some files went to the trash before the refusal


@dataclass
class Plan:
    """What deleting a project removes and keeps."""

    items: list[Path] = field(default_factory=list)  # files and folders to remove
    sizes: list[int] = field(default_factory=list)  # bytes inside each of ``items``
    files: int = 0  # files inside ``items``
    # what stays, with its reason when it has one; after :func:`remove_items`, what is left
    kept: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)  # names of the finals and timelines that go
    # the damaged projects that keep videos here (:attr:`Sources.unknown`)
    damaged: list[str] = field(default_factory=list)
    # every file that goes, in ``items`` or inside one of them, with its
    # :func:`~cutpoint.folders.entry_stamp`: the clips, ``.srt`` and manifests as their manifest
    # recorded them, the finals and the QA reports and sheets of a ``<clips>_qa`` folder as
    # their record (:mod:`cutpoint.written`) has them and the other files as the plan found
    # them. One changed since stays (:func:`remove_items`)
    own: dict[Path, tuple[int, int, int]] = field(default_factory=dict)
    # the folders that go, in ``items`` or inside one of them: each only once it is empty
    dirs: set[Path] = field(default_factory=set)
    # the clips and ``<clips>_qa`` folders that go whole: their files go one by one, also to the
    # trash, and the folder only once it is empty
    stamped: set[Path] = field(default_factory=set)
    kept_paths: list[Path] = field(default_factory=list)  # the path of each of ``kept``
    # of ``kept_paths``, those of Cutpoint's that stay for a later delete (:func:`_held`)
    held: set[Path] = field(default_factory=set)
    project: Path | None = None
    moved: bool = False  # set by remove_items: something went to the trash
    # set by remove_items: the project stays listed as partly deleted (:data:`MARKER`)
    partly_deleted: bool = False
    marker_error: str | None = None  # set by remove_items: why the marker could not be written
    # set with ``marker_error``: the same in one short clause for the page, no path, no advice
    # (:func:`_marker_failed`)
    marker_reason_short: str | None = None
    # set by remove_items when a removal failed: the reason of the plan's own items that were
    # not reached (:data:`STOPPED_IN_USE`, :data:`STOPPED`), and the paths whose removal failed,
    # each with its reason (:data:`IN_USE`, :data:`NOT_REMOVED`), when the error names them
    stopped: str | None = None
    failed: dict[Path, str] = field(default_factory=dict)
    marker: Path | None = None  # set by remove_items: the marker it wrote (never in ``kept``)
    marker_kept: list[str] = field(default_factory=list)  # the ``kept`` the marker lists
    marker_at: str = ""  # the ``at`` of the marker it wrote: a rewrite checks it is still ours
    marker_highlights: dict[str, int] | None = None  # the marker's ``highlights`` stamp

    @property
    def size(self) -> int:
        return sum(self.sizes)

    @property
    def will_be_partly_deleted(self) -> bool:
        """The delete would leave something of Cutpoint's, so the project stays listed as
        partly deleted. A removal that fails can still make it so when this is False."""
        return bool(self.held)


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


CHANGED = "changed since Cutpoint wrote it"
UNSTAMPED = "made by an older version of Cutpoint, or its manifest.json was changed"
# a file named like a final or a QA file that no record lists (cutpoint.written)
NOT_RECORDED = "made by an older version of Cutpoint, or not by Cutpoint"
# the same in a folder with a record this version cannot read, in place or kept aside
# (_unread_record_here): such a file may be listed there
UNREAD_LISTED = "may be listed in a record this version of Cutpoint cannot read"
# a ``<clips>_qa`` folder without a record (an older version's); one whose record cannot be read
# stays whole with :data:`UNREADABLE_QA`
OLD_QA = "made by an older version of Cutpoint, or its files were changed"
# A record file this version cannot read (:func:`cutpoint.written.readable`): damaged, of a
# newer version. It stays, listed, with the files it may list: nothing Cutpoint cannot read goes.
# So does one a write kept aside (:func:`cutpoint.written.is_aside`), which is never read
UNREADABLE_RECORD = "Cutpoint cannot read this record (damaged, or written by a newer version)"
UNREADABLE_QA = "Cutpoint cannot read its record (damaged, or written by a newer version)"
# a record kept because an unchanged file it lists stays (a source of another project, say)
HELD_RECORD = "lists files of Cutpoint's that stay; a later delete needs it"
# a link, folder or other entry of the record's name: never followed, read or removed
ODD_RECORD = "not a plain file; Cutpoint does not follow or remove it"
ODD_QA = "its record is not a plain file; Cutpoint does not follow or remove it"
# an item of the plan whose removal failed: in use or read-only (a PermissionError, as
# cache.retry_locked words it), or for another reason
IN_USE = "could not be removed: in use or read-only"
NOT_REMOVED = "could not be removed"
# an item of the plan the delete did not reach: it stopped at an earlier error (in a trash call of
# several files on Windows, which moves none of them, each of the call's files that the error
# does not name)
STOPPED_IN_USE = "not removed: the delete stopped at a file that is in use or read-only"
STOPPED = "not removed: the delete stopped at an error"
# Plan.marker_reason_short when no kind of failure is known
MARKER_FAILED = "the marker file could not be written"


def _plain(path: Path) -> bool:
    """``path`` itself (a link is not followed) is a plain file."""
    found = folders.entry_stamp(path)
    return found is not None and stat.S_ISREG(found[0]) and not _is_link(path)


def _old_qa_reason(record: Path) -> str:
    """Why a ``<clips>_qa`` folder whose record lists nothing it can use stays whole."""
    if not os.path.lexists(record):
        return OLD_QA
    return UNREADABLE_QA if _plain(record) else ODD_QA


def _unreadable(record: Path) -> bool:
    """A record file is at ``record`` that this version cannot read (a valid one with no entry
    goes: it is Cutpoint's own)."""
    return os.path.lexists(record) and not written.readable(record.parent)


def _unread_record_here(folder: Path, children: list[Path]) -> bool:
    """``folder``, which lists ``children``, has a record this version cannot read: its own,
    a plain file (damaged, of a newer version), or one kept aside
    (:func:`cutpoint.written.is_aside`)."""
    record = folder / WRITTEN
    return (_plain(record) and not written.readable(folder)) or any(
        written.is_aside(c.name) for c in children
    )


def _is_record(path: Path) -> bool:
    """``path`` is the name of its folder's record (:data:`cutpoint.written.RECORD`)."""
    return config.path_key(path.name, path.parent) == config.path_key(WRITTEN, path.parent)


def _record_keys(folder: Path, children: list[Path], stamps: Collection[str]) -> dict[Path, str]:
    """The key in ``stamps`` (by :func:`~cutpoint.config.path_key`) of each of ``children``,
    the entries ``folder`` lists, that has one. HFS+ lists a name decomposed that was recorded
    composed (#1914); the other form counts only while the recorded one is not there too (then
    it is a file of its own). Only real names are looked up: a recorded name that no entry has
    (``x.mp4.``, a short name) finds nothing, so nothing goes for it."""
    keys = {config.path_key(c.name, folder) for c in children}
    composed = {_nfc(k): k for k in stamps}
    found: dict[Path, str] = {}
    for child in children:
        key: str | None = config.path_key(child.name, folder)
        if key not in stamps:
            key = composed.get(_nfc(key))
            key = None if key in keys else key
        if key is not None:
            found[child] = key
    return found


def _matches(path: Path, recorded: dict[str, int]) -> tuple[int, int, int] | None:
    """The :func:`~cutpoint.folders.entry_stamp` of ``path`` while it is a plain file with the
    size and time ``recorded`` (:func:`cutpoint.folders.owns`), else None."""
    stamp = folders.entry_stamp(path)
    return stamp if stamp is not None and folders.owns(stamp, recorded) else None


def _qa_folder(
    folder: Path,
) -> tuple[list[Path], list[tuple[Path, str | None]], dict[Path, tuple[int, int, int]]]:
    """:func:`_clips_folder` for a ``<clips>_qa`` folder of ``360 qa``: the files its record
    (:func:`cutpoint.written.recorded`) lists go, each only while it matches its entry, then the
    record and its lock and a killed write's temp file (:data:`RECORD_OWN`). A file the record
    does not list stays (:data:`NOT_RECORDED` for a QA file's name), and one changed since
    (:data:`CHANGED`); a folder whose record lists nothing stays whole (:data:`OLD_QA`, or
    :data:`UNREADABLE_QA` for a record that cannot be read)."""
    stamps = written.recorded(folder)
    if not stamps and not written.readable(folder):  # stays whole, its record with it
        return (
            [],
            [(folder, _old_qa_reason(folder / WRITTEN))],
            {},
        )
    try:
        children = sorted(folder.iterdir())
    except OSError:
        return [], [(folder, None)], {}
    keys = _record_keys(folder, children, stamps)
    unrecorded = UNREAD_LISTED if _unread_record_here(folder, children) else NOT_RECORDED
    items: list[Path] = []
    kept: list[tuple[Path, str | None]] = []
    own: dict[Path, tuple[int, int, int]] = {}
    for child in children:
        stamp = folders.entry_stamp(child)
        if stamp is None:
            continue  # gone already
        if not stat.S_ISREG(stamp[0]) or _is_link(child):  # a folder or link: never followed
            kept.append((child, None))
        elif _is_record(child) or RECORD_OWN.fullmatch(child.name):
            items.append(child)  # the record goes last (_remove_all, _clear)
            own[child] = stamp
        elif written.is_aside(child.name):
            kept.append((child, UNREADABLE_RECORD))
        elif (key := keys.get(child)) is None:
            kept.append((child, unrecorded if QA_FILE.fullmatch(child.name) else None))
        elif mine := _matches(child, stamps[key]):
            items.append(child)
            own[child] = mine
        else:
            kept.append((child, CHANGED))
    return ([folder] if not kept else items), kept, own


def _clips_folder(
    folder: Path,
) -> tuple[list[Path], list[tuple[Path, str | None]], dict[Path, tuple[int, int, int]]]:
    """:func:`_walk` for a folder that may hold clips, each kept path with its reason (or
    None), and the stamp of each file of Cutpoint's that goes (:attr:`Plan.own`). When Cutpoint
    wrote its ``manifest.json``, the manifest and the clips and ``.srt`` it lists go, each only
    while its size and mtime are those the manifest recorded
    (:func:`~cutpoint.folders.recorded_stamps`); one that is not stays (:data:`CHANGED`). A
    manifest without them (an older version's, or changed) keeps the whole folder
    (:data:`UNSTAMPED`). A ``<clips>_qa`` folder of ``360 qa`` loses the files its record lists
    (:func:`_qa_folder`)."""
    manifest = folder / MANIFEST
    if folder.name.endswith("_qa") and (
        (folder / "qa.json").is_file() or os.path.lexists(folder / WRITTEN)
    ):
        return _qa_folder(folder)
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
    keys = _record_keys(folder, children, stamps)
    items: list[Path] = []
    kept: list[tuple[Path, str | None]] = []
    own: dict[Path, tuple[int, int, int]] = {}
    for child in children:
        if (key := keys.get(child)) is None:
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
        self.checked: set[str] = set()  # of ``seen``, those whose identity was asked for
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
        asked for its identity (a drive that may hang). A drive's share of any computer
        (:func:`_drive_share`) also names the same path here."""
        if here := _drive_share(path):
            self._add(here, who, check=False)
        self._add(path, who, check=check)

    def _add(self, path: str, who: str, *, check: bool) -> None:
        for p in _upwards(self._key(path)):
            if p in self.seen and (not check or p in self.checked):
                break  # and so is every folder above it
            self.seen.add(p)
            self.paths.setdefault(_nfc(p), who)
            if check:
                self.checked.add(p)
                if same := self._identity(p):
                    self.ids.setdefault(same, who)

    def add_folder(self, path: str, rule: SourceFolder, *, check: bool = True) -> None:
        """A project reads the videos in the folder ``path`` as ``rule`` says (also at the same
        path here, for a drive's share of any computer: :func:`_drive_share`)."""
        if here := _drive_share(path):
            self._add_folder(here, rule, check=False)
        self._add_folder(path, rule, check=check)

    def _add_folder(self, path: str, rule: SourceFolder, *, check: bool) -> None:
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
    source; those go, or no project under it could be deleted.

    The finals, their subtitles and timelines go only as the project folder's record lists
    them (:func:`cutpoint.written.recorded`), each looked up by the name the folder lists and
    only while it matches its entry; one changed since stays (:data:`CHANGED`), one named like
    a final that the record does not list too (:data:`NOT_RECORDED`), and so does every one a
    record lists that is damaged or of a newer version (it reads as empty; then
    :data:`UNREAD_LISTED`): that record stays
    too (:data:`UNREADABLE_RECORD`), as does a record a write kept aside
    (:func:`cutpoint.written.is_aside`), unread. A record, a plain file, goes last, and only
    when every file it lists that still matches goes: one that stays (a source of another
    project, say) keeps it, so a later delete still finds that file Cutpoint's. A link or
    folder of its name stays."""
    plan = Plan(project=project)
    protected = protected or Sources()
    kept: list[tuple[Path, str | None]] = []
    stamps = written.recorded(project)
    entries = sorted(project.iterdir())
    keys = _record_keys(project, entries, stamps)
    unrecorded = UNREAD_LISTED if _unread_record_here(project, entries) else NOT_RECORDED
    finals: dict[Path, tuple[int, int, int]] = {}  # the recorded files that match, as recorded
    record: Path | None = None
    for entry in entries:
        if entry.name == RUN_LOCK:
            continue
        if _is_record(entry) and not _plain(entry):
            kept.append((entry, ODD_RECORD))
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
                if items == [entry]:
                    plan.stamped.add(entry)
        elif _is_record(entry):
            record = entry  # placed last
            continue
        elif written.is_aside(entry.name):  # never read: the finals only it lists stay
            kept.append((entry, UNREADABLE_RECORD))
            continue
        elif (
            entry.name in OWN_FILES
            or KEPT_RANKING.fullmatch(entry.name)
            or HIDDEN_OWN.fullmatch(entry.name)
            or RECORD_OWN.fullmatch(entry.name)
        ):
            items, left = _walk(entry)
        elif (key := keys.get(entry)) is None:
            kept.append((entry, unrecorded if FINAL_FILE.fullmatch(entry.name) else None))
            continue
        elif mine := _matches(entry, stamps[key]):
            items, left = [entry], []
            finals[entry] = mine
        else:
            kept.append((entry, CHANGED))
            continue
        kept += [(k, None) for k in left]
        listed = entry.name not in OWN_DIRS and not HIDDEN_OWN.fullmatch(entry.name)
        for item in items:
            if why := _why_kept(item, protected, listed=listed):
                kept.append((item, why))
                plan.held.add(item)
            else:
                plan.items.append(item)
                if item in finals:
                    plan.own[item] = finals[item]  # as recorded: checked again just before it goes
    # A record goes only when every file it lists that still matches goes: the folders where a
    # recorded, unchanged file stays (_why_kept) keep theirs, for a later delete
    held = {path.parent for path, _ in kept if path in finals or path in plan.own}
    for item in [i for i in plan.items if _is_record(i) and i.parent in held]:  # a <clips>_qa one
        plan.items.remove(item)
        plan.own.pop(item, None)
        kept.append((item, HELD_RECORD))
        plan.held.add(item)
    if record is not None:
        if why := _why_kept(record, protected, listed=True):
            kept.append((record, why))
            plan.held.add(record)
        elif _unreadable(record):
            kept.append((record, UNREADABLE_RECORD))
        elif project in held:
            kept.append((record, HELD_RECORD))
            plan.held.add(record)
        else:
            plan.items.append(record)  # last: a delete that stops part-way leaves it
    for item in plan.items:
        if item in plan.stamped:
            plan.dirs.add(item)
        else:
            _record(item, plan)
        files, size = _measure(item)
        plan.files += files
        plan.sizes.append(size)
        if item in finals and FINAL_VIDEO.fullmatch(item.name):
            plan.deleted.append(item.name)
    if any(why == MAY_USE for _, why in kept):
        plan.damaged = protected.unknown
        kept.sort(key=lambda k: k[1] != MAY_USE)  # first: the page shows only the start
    for path, why in kept:
        plan.kept.append(_kept_name(path, why, project))
        plan.kept_paths.append(path)
    return plan


def _record(path: Path, plan: Plan) -> None:
    """Put the file ``path`` in :attr:`Plan.own` with its stamp now, or the folder ``path`` in
    :attr:`Plan.dirs` with the files and folders in it (a link in it is not followed, nor taken:
    it keeps the folder)."""
    stamp = folders.entry_stamp(path)
    if stamp is None:
        return  # gone already
    if not stat.S_ISDIR(stamp[0]):
        plan.own.setdefault(path, stamp)
        return
    plan.dirs.add(path)
    for child in _listed(path):
        if not _is_link(child):
            _record(child, plan)


def _kept_name(path: Path, why: str | None, project: Path | None) -> str:
    """How :attr:`Plan.kept` names ``path``: relative to ``project``, ``/`` after a folder."""
    name = (path.relative_to(project).as_posix() if project else str(path)) + (
        "/" if path.is_dir() else ""
    )
    return f"{name} ({why})" if why else name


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
    90% of the limit, less what the bin already holds. Unknown counts as a reason.

    A share (``\\\\server\\share``, this machine's too: the Shell gets that path) and a drive that
    is not fixed are told from the path as spelled, before it is resolved: resolving asks the
    share, which may not answer or hang (#1904)."""
    try:
        sizes: dict[str, int] = {}
        for path, size in items:
            spelled = os.path.abspath(path)  # noqa: PTH100 - a string operation, asks no disk
            if re.match(r"[\\/]{2}[?.][\\/][A-Za-z]:", spelled):
                spelled = spelled[4:]
            if spelled[:2] in ("\\\\", "//"):
                if re.match(r"[\\/]{2}[?.][\\/]", spelled) and spelled[4:8].upper() != "UNC\\":
                    raise ValueError(f"{spelled} is a device path")
                return "it is on a network share, which has no Recycle Bin"
            drive = os.path.splitdrive(spelled)[0]
            if len(drive) == 2 and drive[1] == ":":
                if winvol.dos_target(drive).startswith("\\??\\"):
                    # realpath would show the real folder, but the Shell gets the X: paths and
                    # recycles nothing there
                    return "it is on a substituted drive (subst), which has no Recycle Bin"
                if winvol.drive_type(drive + "\\") != winvol.DRIVE_FIXED:
                    return f"{drive}\\ is not a fixed drive, so it has no Recycle Bin"
            real = os.path.realpath(spelled)
            if real.startswith("\\\\"):  # a link to a share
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


def _this_machine(host: str) -> bool:
    """The server ``host`` of a share is this machine: ``localhost``, a loopback address
    (``127.x.x.x``, or ``::1``, which a share spells ``0--1.ipv6-literal.net``) or the machine's
    own name, with or without a domain. Told from the name alone, as asking the network can hang;
    another name of the machine (its address on the network, an alias) is not known."""
    host = host.lower().rstrip(".")
    if host.endswith(".ipv6-literal.net"):
        host = host.removesuffix(".ipv6-literal.net").replace("-", ":").replace("s", "%")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        names = (socket.gethostname(), os.environ.get("COMPUTERNAME", ""), "localhost")
        return bool(host) and host.split(".")[0] in {n.lower().split(".")[0] for n in names if n}
    mapped = getattr(ip, "ipv4_mapped", None)
    return ip.is_loopback or (mapped is not None and mapped.is_loopback)


def _drive_share(path: str) -> str | None:
    """Windows: the drive path that the share of a drive of another computer, or of this one
    under a name :func:`_this_machine` does not know (its network address, an alias), would
    name here: ``\\\\192.168.1.5\\D$\\a`` -> ``D:\\a``. Whether that computer is this one
    is not known without asking the network, so a source there keeps the file at that path
    too: an unrelated file may stay, none goes (#2003). None for any other path."""
    if sys.platform != "win32":
        return None
    path = plain_path(path)
    if m := re.match(r"\\\\[^\\]+\\([A-Za-z])\$(?:\\|$)", path):
        return f"{m.group(1)}:\\{path[m.end() :]}"
    return None


def plain_path(path: str) -> str:
    """``path`` without the ``\\\\?\\`` or ``\\\\.\\`` Windows takes before a drive path
    (``\\\\?\\D:\\a``) or a share (``\\\\?\\UNC\\server\\share``), which names the same file; a
    share of this machine (:func:`_this_machine`) is spelled through ``localhost``, and its
    drive's share as the drive path (``\\\\127.0.0.1\\D$\\a`` is ``D:\\a``, #2003). Any other path
    is unchanged but for its separators (Windows takes ``/`` for ``\\``)."""
    if sys.platform == "win32" and not path.startswith("\\\\?\\"):
        path = path.replace("/", "\\")  # a ``\\\\?\\`` path takes no ``/``
    if path[:8].upper() in ("\\\\?\\UNC\\", "\\\\.\\UNC\\"):
        path = "\\\\" + path[8:]
    elif re.match(r"\\\\[?.]\\[A-Za-z]:", path):
        return path[4:]
    if (m := re.match(r"\\\\([^\\]+)\\", path)) and _this_machine(m.group(1)):
        rest = path[m.end() :]
        if d := re.match(r"([A-Za-z])\$(?:\\|$)", rest):
            return f"{d.group(1)}:\\{rest[d.end() :]}"
        return "\\\\localhost\\" + rest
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


def _unchanged(path: Path, plan: Plan) -> bool:
    """``path`` is a file of :attr:`Plan.own` with the stamp the plan recorded."""
    stamp = folders.entry_stamp(path)
    return stamp is not None and stamp == plan.own.get(path)


def _real_dir(path: Path, plan: Plan) -> bool:
    """``path`` is a folder of :attr:`Plan.dirs` and still a folder, not a link to one."""
    return path in plan.dirs and not _is_link(path) and path.is_dir()


def _unlink(path: Path, plan: Plan) -> None:
    """Delete the file ``path`` if it is unchanged (:func:`_unchanged`), retried briefly while
    it is locked, each try checked again (a program may save over it meanwhile); the last error
    names it."""

    def unlink() -> None:
        if _unchanged(path, plan):
            path.unlink()

    cache.retry_locked(unlink, path, "remove", lambda err: isinstance(err, PermissionError))


def _clear(folder: Path, plan: Plan, *, trash: bool = False) -> None:
    """Delete for good the files the plan recorded in ``folder``, each while it is unchanged
    (checked just before it goes), or with ``trash`` send them to the trash
    (:func:`_trash_unchanged`: on Windows in one call, all checked just before it); then
    ``folder`` and its recorded folders go, each with ``os.rmdir``: a folder with anything else
    in it, added since the plan say, stays. The folder's record (:mod:`cutpoint.written`) goes
    last, by itself: a removal that stops part-way leaves it for the next try."""
    files: list[Path] = []
    for child in sorted(_listed(folder), key=_is_record):
        if _real_dir(child, plan):
            _clear(child, plan, trash=trash)
        elif not trash:
            _unlink(child, plan)
        else:
            files.append(child)
    _trash_unchanged([f for f in files if not _is_record(f)], plan)
    _trash_unchanged([f for f in files if _is_record(f)], plan)
    with contextlib.suppress(OSError):
        cache.retry_locked(  # Windows may hold a file just deleted in it for a moment (145)
            partial(os.rmdir, folder),
            folder,
            "remove",
            lambda err: isinstance(err, PermissionError) or getattr(err, "winerror", None) == 145,
        )


def _parts(folder: Path, plan: Plan) -> tuple[list[Path], bool]:
    """What of ``folder`` goes to the trash now: ``([folder], True)`` while it holds only what the
    plan recorded, unchanged; else its parts that do, and False."""
    try:
        children = sorted(folder.iterdir())
    except OSError:
        return [], False
    parts: list[Path] = []
    whole = True
    for child in children:
        if _real_dir(child, plan):
            sub, all_in = _parts(child, plan)
            parts += sub
            whole = whole and all_in
        elif _unchanged(child, plan):
            parts.append(child)
        elif child not in plan.own or os.path.lexists(child):
            # listed, so something is there, even one Win32 cannot find under this path
            whole = False
    return ([folder], True) if whole else (parts, False)


def _left(path: Path, plan: Plan) -> list[Path]:
    """What is left of the plan's item ``path``: each file or folder that stays in it, or the
    folder itself when nothing is in it but it stays all the same."""
    if not os.path.lexists(path):
        return []
    if not _real_dir(path, plan):
        return [path]
    found = [x for child in _listed(path) for x in _left(child, plan)]
    return found or [path]


def _trash_unchanged(files: list[Path], plan: Plan) -> None:
    """Send the files of ``files`` still as the plan recorded them to the trash, each checked
    just before it goes. On Windows they go in one call, all checked just before it (one call
    per file is slow there): one changed while the call moves those before it goes too."""
    if sys.platform == "win32":
        _trash([f for f in files if _unchanged(f, plan)], plan)
        return
    for f in files:  # send2trash moves one path at a time here anyway
        if _unchanged(f, plan):
            _trash([f], plan)


def _trash(paths: list[Path], plan: Plan) -> None:
    if not paths:
        return
    try:
        send2trash.send2trash([str(p) for p in paths])
        plan.moved = True
    except send2trash.TrashPermissionError as err:
        _moved_some(paths, plan)
        raise NoTrash(f"the trash refused {err.filename}") from err
    except OSError as err:
        if (
            sys.platform == "darwin"
            and not isinstance(err, PermissionError)
            and "trash" in str(err).lower()
        ):
            _moved_some(paths, plan)
            raise NoTrash(str(err)) from err  # a volume without a trash
        raise


def _moved_some(paths: list[Path], plan: Plan) -> None:
    """A trash call that failed may have moved the first of ``paths`` already (off Windows
    send2trash moves them one at a time)."""
    plan.moved = plan.moved or any(not os.path.lexists(p) for p in paths)


def remove_items(plan: Plan, *, permanent: bool) -> None:
    """Remove ``plan``'s paths to the Recycle Bin / Trash, or for good with ``permanent``, and
    set :attr:`Plan.kept` to what is left.

    A file goes only while its stamp is the one the plan recorded (:attr:`Plan.own`): a clip,
    ``.srt``, QA report or other file changed since the plan stays. For good, every file goes by
    itself, checked just before it goes. To the trash, the files of a clips or ``<clips>_qa``
    folder (:attr:`Plan.stamped`) go each as an entry of their own, all checked just before one
    call; the folders go with ``os.rmdir``, which leaves one when anything else is in it. Any
    other folder of the plan (``ui/``, Cutpoint's other own folders) goes to the trash as one
    entry while it still holds only what the plan recorded, unchanged: it is listed again just
    before (a file added after that goes with it); otherwise only those files go. A link or
    junction is never followed. A folder's record of the files Cutpoint wrote
    (:mod:`cutpoint.written`) goes after the files it lists, by itself, so a removal that stops
    part-way leaves it for the next try. The files that make the folder a project go last,
    ``ui/`` and then ``highlights.json``, also after a removal that failed (its error is raised
    then): when something of Cutpoint's stays (:func:`_held`), ``ui/meta.json`` is left as the
    marker of a partly deleted project, so a later delete can remove the rest; those two go only
    once the marker is written (:func:`_remove_all`), and none is written when both still stand.
    The trash is first checked by :func:`trash_blocker`, for the project folder as spelled
    first, which sums the sizes per volume. :attr:`Plan.kept` is set also when a removal fails
    part-way.

    Known limits: a file replaced by one of the same size with its modification time set back
    counts as unchanged (the stamp is kind, size and time); on Windows the files of a folder go
    to the trash in one call, checked just before it, so one changed while the call runs goes
    too.

    Raises:
        NoTrash: The trash cannot be trusted with them (:func:`trash_blocker`), checked before any
            is moved, or refused them (``TrashPermissionError``; on macOS the plain error for a
            volume without a trash); nothing is lost: what went before is in the trash, the rest
            is where it was. Its ``moved`` is True when something went to the trash before.
        OSError: A path could not be deleted (a file in use, say); other items may be gone.
    """
    if not permanent:
        # the project folder as spelled first: nothing is asked of a share before its verdict
        # (#1904), and an item that cannot be found then still meets the check
        if plan.project and (why := trash_blocker([(plan.project, 0)])):
            raise NoTrash(why)
        there = zip(plan.items, plan.sizes, strict=True)
        if why := trash_blocker([(p, s) for p, s in there if os.path.lexists(p)]):
            raise NoTrash(why)
    # read before ui/ goes: the marker keeps some of its keys (KEEP_META_KEYS)
    meta = cache.load_json(plan.project / UI_DIR / META) if plan.project else None
    try:
        _remove_all(plan, permanent=permanent, meta=meta)
    except NoTrash as err:
        err.moved = plan.moved  # the trash refused part-way: what went before is gone here
        raise
    finally:
        _count_left(plan)
        _settle_marker(plan, meta)


def _remove(items: list[Path], plan: Plan, *, permanent: bool) -> None:
    """Remove ``items``; an error is noted (:func:`_note_failure`) and raised."""
    files: list[Path] = []  # files at the top of the plan: one trash call for those in a row
    try:
        for item in sorted(items, key=_is_record):  # each record after what it lists
            if _is_record(item) and item not in plan.dirs:
                _trash_unchanged(files, plan)  # by itself, after the files it lists
                files = []
            if _real_dir(item, plan):
                _trash_unchanged(files, plan)
                files = []
                if permanent or item in plan.stamped:
                    _clear(item, plan, trash=not permanent)
                else:
                    parts, _ = _parts(item, plan)
                    _trash(parts, plan)
            elif item not in plan.dirs:
                if permanent:
                    _unlink(item, plan)
                else:
                    files.append(item)
        _trash_unchanged(files, plan)
    except OSError as err:
        _note_failure(plan, err)
        raise


def _note_failure(plan: Plan, err: OSError) -> None:
    """Note why a removal failed, for the lines of what is left (:func:`_why_left`): the first
    error sets :attr:`Plan.stopped`; the path an error names, when it names exactly one still
    there, goes into :attr:`Plan.failed`. A trash call of several paths (send2trash on Windows)
    names them all: while more than one is there, which one failed is not known."""
    in_use = isinstance(err, PermissionError)
    if plan.stopped is None:
        plan.stopped = STOPPED_IN_USE if in_use else STOPPED
    f = err.filename
    if isinstance(f, (list, tuple)):
        there = [x for x in f if isinstance(x, (str, os.PathLike)) and os.path.lexists(x)]
        f = there[0] if len(there) == 1 else None
    if isinstance(f, (str, os.PathLike)) and f:
        plan.failed.setdefault(Path(f), IN_USE if in_use else NOT_REMOVED)


def _remove_all(plan: Plan, *, permanent: bool, meta: object) -> None:
    """Remove the plan's items: first all but ``ui/`` and ``highlights.json``, which make the
    folder a project; then ``ui/``, then ``highlights.json``, also when a removal before failed.
    When something of Cutpoint's stays (:func:`_held`), those two go only once the marker
    (:func:`_write_marker`) is safely written: for good, over ``ui/meta.json`` (the marker is not the
    file the plan recorded, so it stays); to the trash, first into ``.ui.cutpoint-tmp/``
    (:data:`STAGING`), moved to ``ui/`` once the old one went whole. A marker that cannot be
    written, or moved in, keeps both as they are (:attr:`Plan.marker_error`); a ``ui/meta.json``
    changed since the plan is never written over: it stays as any changed file does, and keeps
    the folder listed. So at any moment the old project or the marked one is there, but for a
    project without ``highlights.json``, to the trash, between the move of ``ui/`` and that of
    the marker.

    Raises:
        OSError: The first removal that failed, once the rest ran (a :class:`NoTrash` before
            ``ui/`` stops at once: nothing else is moved).
    """
    if plan.project is None:  # no project folder: nothing to mark
        _remove(plan.items, plan, permanent=permanent)
        return
    ui = plan.project / UI_DIR
    top = plan.project / HIGHLIGHTS
    in_ui = [i for i in plan.items if i == ui or ui in i.parents]
    last = [i for i in plan.items if i == top]
    identity = {*in_ui, *last}
    failed: OSError | None = None
    try:
        _remove([i for i in plan.items if i not in identity], plan, permanent=permanent)
    except NoTrash:
        raise
    except OSError as err:
        failed = err  # ui/ and highlights.json still go: the project is left marked
    try:
        held = _held(plan, skip=identity)
        if held and os.path.lexists(ui / META) and not _unchanged(ui / META, plan):
            plain = not _is_link(ui) and _plain(ui / META)
            why = "changed since the delete was planned" if plain else "is not a plain file"
            _marker_failed(plan, f"{UI_DIR}/{META} {why}")
            held = False  # left as it is, as any changed file: it keeps the folder listed
        kept = [k for p, k in _what_is_left(plan) if p not in identity] if held else []
        if held and permanent:
            if not (at := _write_marker(plan, meta, kept, ui / META)):
                plan.stopped = plan.stopped or STOPPED
                return  # ui/ and highlights.json stay: the folder stays the project it was
            _marked(plan, ui / META, kept, at)
        elif held:
            staging = plan.project / STAGING
            if not (at := _write_marker(plan, meta, kept, staging / META, new_folder=True)):
                plan.stopped = plan.stopped or STOPPED
                return
            try:
                _remove(in_ui, plan, permanent=permanent)
            except OSError:
                _drop(staging)  # highlights.json stays; _settle_marker marks what is left
                raise
            try:
                _move_in(staging, ui)
            except OSError as err:
                _drop(staging)
                short = (
                    f"{UI_DIR}/{META} is there already"
                    if isinstance(err, FileExistsError)
                    else _short_reason(err, f"{UI_DIR}/{META}")
                )
                _marker_failed(plan, str(err.strerror or err), short)
                plan.stopped = plan.stopped or STOPPED
                return  # highlights.json stays: the folder stays a project
            _marked(plan, ui / META, kept, at)
            _remove(last, plan, permanent=permanent)
            return
        _remove(in_ui, plan, permanent=permanent)
        _remove(last, plan, permanent=permanent)
    except OSError:
        if failed is None:
            raise
    finally:
        if failed is not None:
            raise failed  # the first error: the one the page names


# The keys of the old ``ui/meta.json`` the marker keeps, when it has them: what the project list
# shows of a partly deleted project
KEEP_META_KEYS = ("name", "kind")
META = "meta.json"  # in UI_DIR: the marker of a partly deleted project
# where the marker is written to the trash before ``ui/`` goes (a HIDDEN_OWN name: one a killed
# delete left goes with the next)
STAGING = f".{UI_DIR}.cutpoint-tmp"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _held(plan: Plan, skip: Collection[Path] = ()) -> bool:
    """Something of Cutpoint's is still there (after the removals) that a later delete needs the
    project listed for: a file or folder kept for a source of another project or with a record
    that lists one (:data:`HELD_RECORD`), as :attr:`Plan.held` has them, or one of the plan's own
    files, unchanged, or own folders, emptied, that could not be removed. Not: a file changed
    since (:data:`CHANGED`), one no record lists, an unreadable record, a file added since the
    plan, the marker itself. Items in ``skip`` do not count."""
    if any(p not in skip and os.path.lexists(p) for p in plan.held):
        return True
    return any(
        p != plan.marker and (_unchanged(p, plan) or _real_dir(p, plan))
        for item in plan.items
        if item not in skip
        for p in _left(item, plan)
    )


def _write_marker(
    plan: Plan,
    meta: object,
    kept: list[str],
    path: Path,
    *,
    new_folder: bool = False,
    highlights: dict[str, int] | None = None,
) -> str | None:
    """Write the marker of a partly deleted project to ``path`` (``ui/meta.json``, or the one in
    :data:`STAGING`): ``{"name": ..., "kind": ..., "partly_deleted": {"at": <UTC ISO time>,
    "kept": [...], "highlights": {"size": ..., "mtime_ns": ...}}}``, ``name`` and ``kind``
    (:data:`KEEP_META_KEYS`) only when the old ``meta`` has them, ``highlights`` only when it is
    given (:func:`highlights_stamp`: a ``highlights.json`` the delete could not remove). Atomic and flushed to disk; its folder is made when it is not there. With
    ``new_folder`` the folder must be one this call makes (:data:`STAGING`): one there already,
    made after the plan say, is not the delete's and is not touched. False when it failed
    (:attr:`Plan.marker_error`), with nothing left of it; else its ``at``."""
    old = meta if isinstance(meta, dict) else {}
    data: dict[str, object] = {k: old[k] for k in KEEP_META_KEYS if k in old}
    at = _now()
    data["partly_deleted"] = {"at": at, "kept": list(kept)} | (
        {"highlights": highlights} if highlights is not None else {}
    )
    folder = path.parent
    made = False
    in_the_way = f"a folder named {folder.name} is in the way"
    if new_folder and os.path.lexists(folder):
        _marker_failed(plan, in_the_way)
        return None
    try:
        if _is_link(folder) or (os.path.lexists(path) and not _plain(path)):
            raise NotADirectoryError(f"{UI_DIR}/{META} is not a plain file in a folder")
        if new_folder:
            try:
                os.mkdir(folder)  # noqa: PTH102 - fails when it is there: never one of the user's
            except FileExistsError:
                _marker_failed(plan, in_the_way)
                return None
            made = True
        else:
            made = not os.path.lexists(folder)
            folder.mkdir(exist_ok=True)
        cache.save_json(path, data, durable=True)
    except OSError as err:
        if made:  # the delete leaves what it would without the marker
            with contextlib.suppress(OSError):
                folder.rmdir()
        name = path.relative_to(plan.project).as_posix() if plan.project else path.name
        if folder.name == STAGING:  # gone again by the time anyone reads this: not named
            name = "the marker file"
        _marker_failed(plan, str(err.strerror or err), _short_reason(err, name))
        return None
    return at


def _marker_failed(plan: Plan, error: str, short: str | None = None) -> None:
    """The marker could not be written: :attr:`Plan.marker_error` is ``error`` (for the log),
    :attr:`Plan.marker_reason_short` ``short`` (for the page; ``error`` itself when not given:
    then it is short already)."""
    plan.marker_error = error
    plan.marker_reason_short = short or error


def _short_reason(err: OSError, name: str) -> str:
    """Why writing the file ``name`` (relative to the project) failed, in one short clause by
    the kind of ``err``: no path, no advice."""
    if isinstance(err, PermissionError):  # also cache.retry_locked's, which names the program
        return f"{name} is in use or read-only"
    if isinstance(err, NotADirectoryError):
        return f"{name} is not a plain file in a folder"
    if err.errno == errno.ENOSPC:
        return "the disk is full"
    if err.errno == errno.EROFS:
        return "the disk is read-only"
    return MARKER_FAILED


def _marked(
    plan: Plan, path: Path, kept: list[str], at: str, highlights: dict[str, int] | None = None
) -> None:
    """The marker is at ``path``, written ``at``, listing ``kept`` (and ``highlights``)."""
    plan.own.pop(path, None)  # not the file the plan recorded: it stays
    plan.marker = path
    plan.marker_kept = list(kept)
    plan.marker_at = at
    plan.marker_highlights = highlights
    plan.marker_error = None
    plan.marker_reason_short = None
    plan.partly_deleted = True


def _move_in(staging: Path, ui: Path) -> None:
    """Move the marker written in ``staging`` to ``ui/meta.json``: the folder itself when no
    ``ui/`` is left, else its file into a ``ui/`` that has no ``meta.json`` (something else of
    it stayed).

    Raises:
        OSError: It could not be moved (``staging`` is still there then).
    """
    if not os.path.lexists(ui):
        os.rename(staging, ui)  # noqa: PTH104
        return
    if _is_link(ui) or os.path.lexists(ui / META):
        raise FileExistsError(f"{UI_DIR}/{META} is there already")
    os.replace(staging / META, ui / META)  # noqa: PTH105
    _drop(staging)


def _drop(staging: Path) -> None:
    """Remove :data:`STAGING` and the marker in it, if they are there."""
    with contextlib.suppress(OSError):
        (staging / META).unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        staging.rmdir()


def highlights_stamp(project: Path) -> dict[str, int] | None:
    """``{"size", "mtime_ns"}`` of the project's ``highlights.json`` while it is a plain file
    (``lstat``: a link is not followed; the time as the disk reports it, not rounded), else
    None. A partly deleted project's marker has it (``partly_deleted.highlights``) when the delete
    could not remove that file: a ``highlights.json`` with another stamp is a new analysis."""
    stamp = folders.entry_stamp(project / HIGHLIGHTS)
    if stamp is None or not stat.S_ISREG(stamp[0]):
        return None
    return {"size": stamp[1], "mtime_ns": stamp[2]}


def _ours(path: Path, at: str) -> bool:
    """``path`` is still the marker this delete wrote ``at``."""
    data = cache.load_json(path) if _plain(path) else None
    mark = data.get("partly_deleted") if isinstance(data, dict) else None
    return isinstance(mark, dict) and mark.get("at") == at


def _settle_marker(plan: Plan, meta: object) -> None:
    """After the removals and the count: the marker lists what :attr:`Plan.kept` has now, and
    the stamp of a ``highlights.json`` that stayed (:func:`highlights_stamp`); it is written
    again when either differs (a removal of ``ui/`` or ``highlights.json`` failed), only while it
    is still the marker this delete wrote (else :attr:`Plan.marker_error`). One is written when
    something of Cutpoint's stays, this delete removed ``ui/meta.json`` or ``highlights.json``,
    and no ``ui/meta.json`` is there (``ui/`` failed part-way). None when both still stand (the
    trash refused, say): the folder is still the project it was."""
    if plan.project is None or not _held(plan):
        return
    path = plan.project / UI_DIR / META
    stamp = highlights_stamp(plan.project)
    if plan.marker is not None:
        if plan.marker_kept == plan.kept and plan.marker_highlights == stamp:
            return
        if not _ours(path, plan.marker_at):
            _marker_failed(plan, f"{UI_DIR}/{META} is no longer the marker this delete wrote")
            return
        if at := _write_marker(plan, meta, plan.kept, path, highlights=stamp):
            _marked(plan, path, plan.kept, at, stamp)
        return
    removed = any(
        p in plan.own and not os.path.lexists(p) for p in (path, plan.project / HIGHLIGHTS)
    )
    if (
        removed
        and not os.path.lexists(path)
        and (at := _write_marker(plan, meta, plan.kept, path, highlights=stamp))
    ):
        _marked(plan, path, plan.kept, at, stamp)


def _what_is_left(plan: Plan) -> list[tuple[Path, str]]:
    """What is left of the plan's items and of what it kept, each with its line in
    :attr:`Plan.kept` (the marker is not)."""
    left = [(p, k) for p, k in zip(plan.kept_paths, plan.kept, strict=True) if os.path.lexists(p)]
    for item in plan.items:
        left += [
            (p, _kept_name(p, _why_left(p, plan), plan.project))
            for p in _left(item, plan)
            if p != plan.marker
        ]
    return left


def _why_left(path: Path, plan: Plan) -> str | None:
    """Why ``path``, left of the plan's items, is still there: :data:`CHANGED` since the plan;
    else, for a file or folder the plan meant to remove, :data:`IN_USE` or :data:`NOT_REMOVED`
    when its own removal failed (:attr:`Plan.failed`), :data:`HELD_RECORD` for a record that
    lists a file of Cutpoint's that stays, unchanged, or :attr:`Plan.stopped` when the delete
    stopped before it. None for one added since the plan, which is not Cutpoint's."""
    if path in plan.own and not _unchanged(path, plan):
        return CHANGED
    if path not in plan.own and not _real_dir(path, plan):
        return None
    if why := plan.failed.get(path):
        return why
    if _is_record(path) and _lists_left(path, plan):
        return HELD_RECORD
    return plan.stopped


def _lists_left(record: Path, plan: Plan) -> bool:
    """The record ``record`` lists a file of its folder that the plan meant to remove and that
    is still there, unchanged (a later delete needs the record to find it Cutpoint's)."""
    folder = record.parent
    keys = _record_keys(folder, _listed(folder), written.recorded(folder))
    return any(p != record and p in plan.own and _unchanged(p, plan) for p in keys)


def _count_left(plan: Plan) -> None:
    """Set :attr:`Plan.kept` to what is left of the plan's items and of what it kept. A folder
    that stays empty (``os.rmdir`` refused it) counts as one: the page's "N file(s) stayed"
    then counts it as a file."""
    left = _what_is_left(plan)
    plan.kept_paths = [p for p, _ in left]
    plan.kept = [k for _, k in left]


def remove_folder(project: Path) -> None:
    """Remove the project folder if nothing is left in it."""
    with contextlib.suppress(OSError):
        project.rmdir()
