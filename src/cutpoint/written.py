"""The record of the files Cutpoint wrote into a folder: ``.cutpoint-written.json``.

Finals (the assembled video, its ``.srt`` and timelines) and the files of ``360 qa`` are
written through :func:`recorded_output` or :func:`save_recorded`. Each stamps the file
(:func:`cutpoint.folders.set_stamp`) before it is renamed onto its name, checks after the
rename that the name holds that stamp, and only then records it (:func:`record`). A file is
Cutpoint's only while it matches its entry exactly (:func:`cutpoint.folders.owns`); any other
is the user's.

Every failure leaves a file looking like the user's, never the reverse: a run stopped between
the rename and the record leaves no entry that matches the new file; a record that is missing,
damaged or of a newer version reads as empty (:func:`recorded`); when the record's lock stays
busy, or the record cannot be written, nothing is recorded.

A damaged record (bad JSON or UTF-8, not the shape of a version-1 record, an older version,
or no valid entry) is never written over: the next write first renames it, in its folder, to
the first free name of ``.cutpoint-written.unreadable.json``,
``.cutpoint-written.unreadable-2.json``, ... (:func:`is_aside`), and then starts a new record.
Cutpoint never reads, changes or deletes a record kept aside. When the rename fails, nothing is
written and nothing recorded, with one WARNING; when the new record then fails, the old one is
renamed back. A record of a newer version is left where that
version looks for it: nothing is recorded next to it, with one WARNING.

Known limit: :func:`record` checks the file against its stamp once more under the lock, then
writes the record (tens of milliseconds, a flush to disk). A file put at that name in between
with the same size and exactly the same even-second time is recorded as Cutpoint's; in
practice that is a copy of the same file with its time kept.

Format::

    {"version": 1, "files": [{"name": "final.mp4",
                              "stamp": {"size": 123, "mtime_ns": 1766448000000000000},
                              "by": "assemble"}]}

``name`` is a bare file name in the record's folder (any other entry is ignored); ``by`` is
for people and ignored by readers.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import re
import stat
import threading
import time
import unicodedata
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from typing import Any

from cutpoint import cache, folders, state
from cutpoint.config import path_key
from cutpoint.errors import FolderBusyError
from cutpoint.projectfiles import HIGHLIGHTS, PANO, UI_DIR, WRITTEN

logger = logging.getLogger(__name__)

RECORD = WRITTEN
VERSION = 1
LOCK_WAIT_S = 5.0  # how long record() waits for another run's lock on the record
_LOCK_POLL_S = 0.05
_IN_PROCESS = threading.Lock()  # held by the thread of this process that writes a record
_STEM, _SUFFIX = RECORD.removesuffix(".json"), ".json"
# the names an unreadable record is kept aside under (_keep_aside), in any case
_ASIDE = re.compile(re.escape(_STEM) + r"\.unreadable(?:-[0-9]+)?" + re.escape(_SUFFIX), re.I)
# the records (normcase path, entry_stamp) a WARNING named already: one per record and process
_WARNED: set[tuple[str, tuple[int, int, int] | None]] = state.register_container(
    __name__, "_WARNED", set()
)


def records_here(folder: Path) -> bool:
    """Whether a file written into ``folder`` is recorded without ``always``: the folder is a
    project's (it holds ``highlights.json``, ``pano.json`` or ``ui/``) or has a record already.
    Elsewhere (``--out`` into a folder of the user's) nothing is added."""
    return (
        (folder / HIGHLIGHTS).is_file()
        or (folder / PANO).is_file()
        or (folder / UI_DIR).is_dir()
        or (folder / RECORD).is_file()
    )


def is_aside(name: str) -> bool:
    """Whether ``name`` is one an unreadable record is kept aside under: ``.cutpoint-written
    .unreadable.json`` or ``.cutpoint-written.unreadable-<n>.json``, in any case."""
    return _ASIDE.fullmatch(name) is not None


def _aside_name(n: int) -> str:
    return f"{_STEM}.unreadable{'' if n == 1 else f'-{n}'}{_SUFFIX}"


def _stamp(raw: Any) -> dict[str, int] | None:
    """``raw`` as a stamp (``{"size", "mtime_ns"}``, both integers), or None."""
    if not isinstance(raw, dict):
        return None
    size, mtime = raw.get("size"), raw.get("mtime_ns")
    if not isinstance(size, int) or not isinstance(mtime, int):
        return None
    if isinstance(size, bool) or isinstance(mtime, bool):
        return None
    return {"size": size, "mtime_ns": mtime}


def _bare(name: Any) -> bool:
    """Whether ``name`` is a bare file name that an entry may have: also valid UTF-8 (no lone
    surrogate, on every system alike, so a record reads the same everywhere) that this file
    system can take (no NUL), so no path operation on it raises ValueError. A name Cutpoint
    wrote with a lone surrogate (not valid UTF-8 on Linux, hardly typeable on Windows) is
    never recorded, so it stays the user's: the safe side."""
    if not isinstance(name, str) or name in ("", ".", "..", RECORD) or "\0" in name:
        return False
    try:
        name.encode("utf-8")  # strict: Windows would take a lone surrogate (surrogatepass)
        os.fsencode(name)  # POSIX with a file-system encoding other than UTF-8
    except UnicodeEncodeError:
        return False
    return name == Path(name).name


def _key(name: str, folder: Path) -> str:
    """Key of ``name`` that the writer keeps one entry per: :func:`~cutpoint.config.path_key`
    with accents composed, so a name in either Unicode form (HFS+) is one entry."""
    return unicodedata.normalize("NFC", path_key(name, folder))


class _Untouchable(Exception):
    """The record is of a newer version (:class:`_Newer`), not a plain file or cannot be read:
    it is read as empty and never written over."""


class _Newer(_Untouchable):
    """The record is of a newer version: left as it is, with a WARNING (:func:`_warn_once`)."""


def _load(folder: Path) -> list[Any] | None:
    """The raw ``files`` list of ``folder``'s record when it is a version-1 record (a plain file
    whose JSON has ``version`` 1 and ``files`` a list); None when it is missing or damaged
    (then a writer may write it over). The one reader of the format: :func:`_entries` and
    :func:`readable` both use it.

    Raises:
        _Newer: If it is of a newer version.
        _Untouchable: If it is there but cannot be read, or is not a plain file (then it is not
            written over either).
    """
    path = folder / RECORD
    found = folders.entry_stamp(path)
    if found is None:
        return None
    if not stat.S_ISREG(found[0]):  # a folder, a link: never read through or written over
        raise _Untouchable("not a plain file")
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as err:
        raise _Untouchable(str(err)) from None
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (ValueError, RecursionError):  # bad JSON or UTF-8, too deep, a huge number: damaged
        return None
    version = data.get("version") if isinstance(data, dict) else None
    if isinstance(version, int) and not isinstance(version, bool) and version > VERSION:
        raise _Newer(f"version {version}")
    files = data.get("files") if isinstance(data, dict) else None
    if version != VERSION or not isinstance(files, list):
        return None
    return files


def _entry(raw: Any) -> dict[str, Any] | None:
    """``raw`` as an entry (a bare ``name`` and a ``stamp``, with ``by``), or None: the one rule
    for a valid entry, of :func:`_entries` and :func:`readable`."""
    name = raw.get("name") if isinstance(raw, dict) else None
    stamp = _stamp(raw.get("stamp")) if isinstance(raw, dict) else None
    if not _bare(name) or stamp is None:
        return None
    by = raw.get("by")
    return {"name": name, "stamp": stamp, "by": by if isinstance(by, str) else None}


def _entries(folder: Path) -> list[dict[str, Any]]:
    """The valid entries of ``folder``'s record, in order: none when it is missing or damaged.

    Raises:
        _Untouchable: See :func:`_load`.
    """
    return [e for raw in _load(folder) or [] if (e := _entry(raw)) is not None]


def readable(folder: Path) -> bool:
    """Whether ``folder``'s record is one this version reads: a plain file (a link is never
    followed) holding a version-1 record whose ``files`` is a list, either empty or with at
    least one valid entry (its invalid ones are ignored). False when it is missing, damaged
    (bad JSON or UTF-8, ``files`` not a list, another version, entries none of which is
    valid), of a newer version, a link or folder, or cannot be read.

    :func:`recorded` is ``{}`` both for a readable record with no entry and for one that is not
    readable: "not readable" must never be taken as "empty", as the record may list files of
    Cutpoint's that this version cannot see (a newer version's, say)."""
    try:
        files = _load(folder)
    except (_Untouchable, OSError, ValueError, RecursionError):
        return False
    return files is not None and (not files or any(_entry(raw) is not None for raw in files))


def recorded(folder: Path) -> dict[str, dict[str, int]]:
    """The stamps of ``folder``'s record by :func:`~cutpoint.config.path_key` of the name
    (``{"size", "mtime_ns"}``, compare with :func:`cutpoint.folders.owns`). Empty when the
    record is missing, damaged, of a newer version or not a plain file. Takes no lock: the
    record is replaced atomically."""
    try:
        return {path_key(e["name"], folder): e["stamp"] for e in _entries(folder)}
    except (_Untouchable, OSError, ValueError, RecursionError):
        return {}


def _still_ours(folder: Path, entry: dict[str, Any]) -> bool:
    """Whether the file of ``entry`` is still as recorded; False also when it cannot be
    looked at (a name too long, or not valid on this system): that entry is dropped."""
    try:
        return folders.owns(folders.entry_stamp(folder / entry["name"]), entry["stamp"])
    except (OSError, ValueError):
        return False


def _warn_once(folder: Path, why: str) -> None:
    """Log that nothing written into ``folder`` is recorded, because of its record (``why``):
    a WARNING the first time for that record (by its path and stamp) in this process, INFO
    after, so one run writing several files warns once."""
    record = folder / RECORD
    seen = (os.path.normcase(record), folders.entry_stamp(record))
    if seen in _WARNED:
        logger.info("Not recording in %s: its %s %s", folder, RECORD, why)
        return
    _WARNED.add(seen)
    logger.warning(
        "Not recording the files written into %s: its %s %s. It is left as it is; a project "
        "delete keeps the files written there.",
        folder,
        RECORD,
        why,
    )


def _keep_aside(folder: Path) -> Path | None:
    """Rename ``folder``'s record, a damaged one, to the first free name of :func:`is_aside` in
    ``folder`` (retried while Windows holds it: :func:`cutpoint.cache.retry_locked`), and give
    that path. None, with one WARNING per such record (:func:`_warn_once`), when that fails: it
    stays as it is.
    Under the record's lock; a name taken meanwhile by another program is skipped where the
    system says so (Windows), else replaced (POSIX renames over it)."""
    record = folder / RECORD
    try:
        for n in itertools.count(1):
            aside = folder / _aside_name(n)
            if os.path.lexists(aside):
                continue
            try:
                cache.retry_locked(partial(os.rename, record, aside), record, "rename")
            except FileExistsError:
                continue
            logger.info("Kept %s aside as %s: this version cannot read it", record, aside.name)
            return aside
    except OSError as err:
        _warn_once(folder, f"cannot be read by this version and could not be renamed aside ({err})")
    return None


def _put_back(aside: Path) -> None:
    """Rename ``aside`` back to its folder's record, when the new record did not get written:
    the folder is then as it was (a ``360 qa`` folder with no record would read as an older
    version's). Not when a record is there meanwhile (written, then its flush failed). A
    failure is logged (WARNING) naming both files."""
    record = aside.parent / RECORD
    try:
        if os.path.lexists(record):
            return
        cache.retry_locked(partial(os.rename, aside, record), aside, "rename")
    except OSError as err:
        logger.warning(
            "Could not rename %s back to %s after the new record failed (%s): Cutpoint never "
            "deletes it; rename it back by hand",
            aside,
            RECORD,
            err,
        )


def _write(path: Path, stamp: dict[str, int], by: str) -> None:
    """Add ``path`` with ``stamp`` to its folder's record, under the record's lock; a damaged
    record is kept aside first (:func:`_keep_aside`), one of a newer version left alone."""
    folder, name = path.parent, path.name
    try:
        files = _load(folder)
    except _Newer:
        _warn_once(folder, "was written by a newer version of Cutpoint")
        return
    except _Untouchable as why:
        logger.info("Not recording %s: %s is not ours to write (%s)", name, folder / RECORD, why)
        return
    entries = [e for raw in files or [] if (e := _entry(raw)) is not None]
    if not folders.owns(folders.entry_stamp(path), stamp):  # replaced meanwhile: not ours
        logger.debug("Not recording %s: it changed before it was recorded", path)
        return
    # there but not readable(): damaged (None while it is there), or no valid entry
    damaged = files is None and os.path.lexists(folder / RECORD)
    aside = None
    if (damaged or (files and not entries)) and (aside := _keep_aside(folder)) is None:
        return
    try:
        key = _key(name, folder)
        kept = [e for e in entries if _key(e["name"], folder) != key and _still_ours(folder, e)]
        kept.append({"name": name, "stamp": stamp, "by": by})
        data = {"version": VERSION, "files": kept}
        cache.save_bytes(folder / RECORD, cache.json_bytes(data), durable=True)
    except BaseException:  # also an interrupt: never leave the aside file with no record
        if aside is not None:
            _put_back(aside)
        raise


def record(path: Path, stamp: dict[str, int] | None, by: str) -> None:
    """Record the file ``path`` with ``stamp`` (:func:`cutpoint.folders.set_stamp`) in the
    record of its folder, made by ``by`` (``"assemble"``, ``"360 qa"``).

    The entry replaces any of the same name (:func:`~cutpoint.config.path_key`, either
    Unicode form); entries whose file is missing or no longer matches are dropped. A damaged
    record (no valid entry, say) is first kept aside (:func:`is_aside`), then a new one is
    started. Nothing is recorded when ``stamp`` is None, when ``path`` no longer matches it,
    when the record is not a plain file or cannot be read, when another run holds the
    record's lock (:func:`cutpoint.folders.swap_lock`) for :data:`LOCK_WAIT_S`, or when the
    record cannot be written: each is logged at INFO (DEBUG for a changed file) and the run
    goes on; nor when the record is of a newer version (left as it is) or a damaged one cannot
    be kept aside: a WARNING (:func:`_warn_once`). A file left out of the record is the user's,
    never the reverse.
    """
    if stamp is None:
        logger.debug("Not recording %s: its stamp could not be read", path)
        return
    lock_target = path.parent / RECORD
    deadline = time.monotonic() + LOCK_WAIT_S
    try:
        if lock_target.is_symlink():  # never lock or write through a link
            logger.info("Not recording %s: %s is not a plain file", path.name, lock_target)
            return
        # one thread of this process at a time: swap_lock alone lets two threads of one
        # process in together (#1928), and one entry would be lost
        if not _IN_PROCESS.acquire(timeout=max(0.0, deadline - time.monotonic())):
            logger.info("Not recording %s: %s stayed busy", path.name, lock_target)
            return
        try:
            with ExitStack() as held:
                while True:
                    try:
                        held.enter_context(folders.swap_lock(lock_target))
                        break
                    except FolderBusyError:
                        if time.monotonic() >= deadline:
                            logger.info("Not recording %s: %s stayed busy", path.name, lock_target)
                            return
                        time.sleep(_LOCK_POLL_S)
                _write(path, stamp, by)
        finally:
            _IN_PROCESS.release()
    except (OSError, ValueError, RecursionError) as err:
        logger.info("Not recording %s in %s: %s", path.name, lock_target, err)


def _settle(out: Path, stamp: dict[str, int] | None, by: str, always: bool) -> None:
    """Record ``out`` after its rename, only if it still holds ``stamp`` (the stamp taken
    before the rename) and its folder takes a record (``always`` or :func:`records_here`).
    Never raises but for an interrupt: ``out`` is in place, a failure here only leaves it out
    of the record."""
    try:
        if not (always or records_here(out.parent)):
            return
        if not folders.owns(folders.entry_stamp(out), stamp):
            logger.debug("Not recording %s: it is not as stamped before the rename", out)
            return
    except (OSError, ValueError) as err:
        logger.info("Not recording %s: %s", out, err)
        return
    record(out, stamp, by)


@contextmanager
def recorded_output(out: Path, *, always: bool = False, by: str = "cutpoint") -> Iterator[Path]:
    """:func:`cutpoint.folders.atomic_output` that records ``out``: yield the part file to
    write; after the block it is stamped (:func:`cutpoint.folders.set_stamp`), renamed onto
    ``out`` and, if ``out`` then holds that stamp, recorded (:func:`record`) when ``always``
    or :func:`records_here`. On failure in the block, nothing is renamed or recorded.

    Raises:
        FileExistsError: See :func:`cutpoint.folders.check_direct`.
    """
    with folders.atomic_output(out) as part:
        yield part
        stamp = folders.set_stamp(part)
    _settle(out, stamp, by, always)


def save_recorded(path: Path, data: bytes, *, always: bool = False, by: str = "cutpoint") -> None:
    """Write ``data`` to ``path`` atomically (:func:`cutpoint.cache.atomic_path`, flushed to
    disk by :func:`cutpoint.folders.set_stamp`) and record it as :func:`recorded_output` does.

    Raises:
        PermissionError: If ``path`` stays locked (:func:`cutpoint.cache.retry_locked`).
    """
    with cache.atomic_path(path) as tmp:
        tmp.write_bytes(data)
        stamp = folders.set_stamp(tmp)
    _settle(path, stamp, by, always)
