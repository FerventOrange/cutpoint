"""Output files and folders: atomic writes, all-or-nothing folder replaces and folder locks.

:func:`output_dir` creates a folder that a failed run removes again while empty;
:func:`atomic_output` writes a file under a temporary name (:func:`part_path`) renamed onto
it on success; :func:`staged_dir` and :func:`swap_in` replace a folder's files all or
nothing (:func:`recover_swap` finishes one a hard kill interrupted); :func:`check_not_sources`
refuses to overwrite a file the run reads; :func:`swap_lock` lets one run at a time work on a
folder. A staging folder with finished clips is kept as :func:`resume_path` for the next run
(:mod:`cutpoint.clipresume`). None of it runs ffmpeg.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import shutil
import socket
import stat
import tempfile
import threading
import time
import unicodedata
import uuid
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext, suppress
from functools import partial
from pathlib import Path
from typing import Any

from cutpoint import cache, procs, state
from cutpoint.cache import REPLACE_ATTEMPTS, created_dirs, load_json, make_dirs, save_json
from cutpoint.config import path_key
from cutpoint.errors import FolderBusyError, UserError
from cutpoint.movefile import move_new
from cutpoint.projectfiles import MANIFEST

logger = logging.getLogger(__name__)


@contextmanager
def output_dir(path: Path) -> Iterator[Path]:
    """Create the folder ``path``; on failure (Ctrl+C included) remove it again if this call
    created it and it is still empty, so a failed run leaves no empty folder behind.

    Missing parents are created too and removed the same way. A folder that existed before,
    or that holds anything, is always kept (:func:`cutpoint.cache.created_dirs`).
    """
    with created_dirs() as made:
        make_dirs(path, made)
        yield path


def part_path(out: Path) -> Path:
    """Temporary name :func:`atomic_output` writes ``out`` to: ``.<stem>.part<suffix>``.

    The suffix is kept so ffmpeg picks the muxer; the leading dot keeps it out of the
    clip listings (``assemble``, ``extend``).
    """
    return out.with_name(f".{out.stem}.part{out.suffix}")


def _fold(name: str) -> str:  # casefold: lower() keeps a Greek final sigma apart
    return unicodedata.normalize("NFC", name).casefold()


# folders exported into directly (staged_dir), each with the names (_fold) the run wrote there
_DIRECT: dict[Path, set[str]] = state.register_container(__name__, "_DIRECT", {})


@contextmanager
def _direct(dst: Path) -> Iterator[None]:
    _DIRECT[dst] = set()
    try:
        yield
    finally:
        _DIRECT.pop(dst, None)


def _added_meanwhile(out: Path) -> bool:
    """Whether ``out``, in a folder exported into directly, is there and not from this run."""
    ours = _DIRECT.get(out.parent)
    return ours is not None and _fold(out.name) not in ours and (out.exists() or out.is_symlink())


def check_direct(out: Path) -> None:
    """Fail if writing ``out`` would replace what someone put into a folder that is exported
    into directly (:func:`staged_dir`) since the run began; nothing to check elsewhere.

    Raises:
        FileExistsError: Naming it.
    """
    if _added_meanwhile(out):
        raise FileExistsError(
            f"Cannot replace {out.name} in {out.parent}: it was added while this run was "
            "exporting. Move it and the clips already exported out of the folder, then run "
            "again, or use --out with a new folder on that drive."
        )


def protect_direct(srt: Path, protected: set[str]) -> None:
    """Add ``srt`` to the ``protected`` names (:class:`~cutpoint.srt.ClipSubtitles`) where
    :func:`check_direct` would refuse it: that clip gets no subtitles, the run goes on."""
    if _added_meanwhile(srt):
        protected.add(path_key(srt.name, srt.parent))
    elif srt.parent in _DIRECT:
        _DIRECT[srt.parent].add(_fold(srt.name))


def new_temp(folder: Path, stem: str, ext: str) -> Path:
    """Create the empty file ``<stem><ext>`` in ``folder``, or ``<stem>.<token><ext>`` if that
    name is taken (any file, folder or link there: never written over or removed), and
    return it: a temporary that is provably this run's.

    Raises:
        OSError: If it cannot be created (a missing folder, no permission).
    """
    path = folder / f"{stem}{ext}"
    while True:
        try:
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
        except FileExistsError:
            pass
        except PermissionError:
            # Windows gives EACCES, not EEXIST, when a folder (or a file being deleted) has
            # the name: taken all the same; a real permission error recurs on the next name
            if not os.path.lexists(path):
                raise
        else:
            return path
        path = folder / f"{stem}.{uuid.uuid4().hex[:8]}{ext}"


def _new_part(out: Path) -> Path:
    """:func:`part_path` of ``out``, created by :func:`new_temp`."""
    return new_temp(out.parent, f".{out.stem}", f".part{out.suffix}")


@contextmanager
def atomic_output(out: Path) -> Iterator[Path]:
    """Yield :func:`part_path` of ``out`` to write to, renamed onto ``out`` on success.

    The temporary is created here, only where its name is free: a file already there (the
    user's, or a hard-killed run's, which is not provably Cutpoint's) is never written over or
    removed; a unique name (``.<stem>.<token>.part<suffix>``) is used instead.

    On any failure (Ctrl+C included) the partial file is removed and ``out`` is left as
    it was, so a truncated file never appears under the final name. On Windows the rename
    is retried briefly while another process (a virus scanner, a player) holds a file open.

    Raises:
        FileExistsError: See :func:`check_direct`.
    """
    part = _new_part(out)
    try:
        yield part
        check_direct(out)
        cache.retry_locked(lambda: part.replace(out), out, "replace")
        if out.parent in _DIRECT:
            _DIRECT[out.parent].add(_fold(out.name))
    except BaseException:
        # A still-locked part (Windows, right after Ctrl+C) must not replace the real error.
        with suppress(OSError):
            part.unlink(missing_ok=True)
        raise


# --- all-or-nothing folder replace (``clips --force``, ``extend --out <clips_dir> --force``,
# ``extend --out DIR --force`` into a non-empty DIR)
#
# A run exports into the hidden staging folder ``.<name>.cutpoint-tmp`` next to the output,
# then :func:`swap_in` moves the originals it replaces into ``.<name>.cutpoint-bak`` and the
# new files in. A file is Cutpoint's only while its size and mtime are those it recorded
# (manifest ``stamp``, :func:`save_manifest`); any other is the user's and is never replaced
# or deleted. Every move is :func:`~cutpoint.movefile.move_new`, which never takes a name that
# is in use. The backup holds a journal (every old and new name with its stamp) until the end;
# it is marked ``done`` once every new file is in. On any failure before that the originals
# are put back. A hard kill leaves the journal, so the next run's :func:`recover_swap` finishes
# the job: not done, the new files go back to staging and the originals return; done, the
# originals still as recorded are deleted. A file not as recorded stays, and so does the
# folder holding it.
# Both folders sit on the parent's file system, so :func:`staged_dir` refuses a ``dst`` that
# is a drive root (no parent to hold them), a mount point or a bind mount before any export,
# unless an empty one is exported into directly (``direct_if_empty``).

#
# A staging folder holding ``resume.json`` (finished clips, :mod:`cutpoint.clipresume`) is not
# removed on failure, Ctrl+C or after a hard kill: it is renamed to ``.<name>.cutpoint-resume``
# (:func:`resume_path`), whose matching clips the next run takes over. recover_swap leaves it.
# When swap_in refused to replace files of the user's, resume.json also has ``complete`` (every
# clip was finished) and ``refused``: their names, passed on from run to run until a swap works,
# so ``extend`` in place still plans a listed clip whose name such a file took (refused_names).
# For a run stopped or killed before its swap, resume.json holds ``planned`` from the start
# (record_plan): what changed since is added to ``refused`` when the folder is kept, also without
# a finished clip (``added``: those that had no file at the start). swap_in replaces ``planned``
# by ``swapping`` before it moves anything, so cutpoint's own new clips are never taken for the
# user's.

_SWAP_JOURNAL = ".cutpoint-swap.json"
_JOURNAL_VERSION = 2  # stamps; an older one has names only (_restore_unstamped)
RESUME_FILE = "resume.json"
_SWAP_PROBE = ".cutpoint-swap-probe"
_SWAP_FIX = "use --out with a folder on that drive"


def _root_error(dst: Path) -> ValueError:
    return ValueError(f"{dst} is a drive root; {_SWAP_FIX}")


def staging_path(dst: Path) -> Path:
    """Hidden staging folder of ``dst``: ``.<name>.cutpoint-tmp`` next to it.

    Raises:
        ValueError: If ``dst`` is a drive root.
    """
    res = dst.resolve()  # "." and ".." have no usable name; a symlink's target is the folder
    if not res.name:
        raise _root_error(dst)
    return res.with_name(f".{res.name}.cutpoint-tmp")


def resume_path(dst: Path) -> Path:
    """Hidden folder with the finished clips of an interrupted export into ``dst``:
    ``.<name>.cutpoint-resume`` next to it.

    Raises:
        ValueError: If ``dst`` is a drive root.
    """
    res = dst.resolve()
    if not res.name:
        raise _root_error(dst)
    return res.with_name(f".{res.name}.cutpoint-resume")


def _short(err: OSError) -> str:
    """Why ``err`` happened, without the hints of the errors it wraps: "is open in another
    program" for a lock (:func:`cutpoint.cache.retry_locked`), else the system's message."""
    root: BaseException = err
    while isinstance(root.__cause__, OSError):
        root = root.__cause__
    if isinstance(root, PermissionError) or isinstance(err, PermissionError):
        return f"is {cache._LOCK_HINT.removeprefix('it is ')}"
    return getattr(root, "strerror", None) or str(root)


def _read_record(folder: Path) -> dict[str, Any] | None:
    """The :data:`RESUME_FILE` in ``folder``, {} if it is no valid record, None if missing.

    Raises:
        OSError: If it cannot be read (locked): it may list finished clips.
    """
    path = folder / RESUME_FILE
    try:
        raw = cache.retry_locked(path.read_bytes, path, "read")
    except FileNotFoundError:
        return None
    try:
        rec = json.loads(raw.decode("utf-8-sig"))
    except ValueError:
        return {}
    return rec if isinstance(rec, dict) else {}


def _bare_names(names: Any) -> set[str]:
    """The plain file names in ``names`` of a record: never a path out of its folder."""
    if not isinstance(names, list | dict):
        return set()
    return {n for n in names if isinstance(n, str) and n and n == Path(n).name}


def record_plan(
    work: Path, stamps: Mapping[str, tuple[int, int, int] | None], absent: Iterable[str]
) -> None:
    """Write to the staging folder ``work``, before the first clip, what the run found in the
    folder it replaces: the ``stamps`` (:func:`entry_stamp`) of the files it may replace and the
    names ``absent``. If the run is stopped, what changed since is the user's
    (:func:`refused_names`)."""
    save_json(work / RESUME_FILE, {"planned": {**stamps, **dict.fromkeys(absent)}})


def _add_changed(rec: dict[str, Any], dst: Path) -> None:
    """Turn the ``planned`` of the record ``rec`` (:func:`record_plan`) into ``refused`` names:
    what is in ``dst`` and not as planned. Not a manifest.json that was there, as in
    :func:`swap_in`. ``added``: those that had no file when the run began."""
    planned = rec.pop("planned", None)
    before = _bare_names(rec.get("refused"))
    changed: set[str] = set()
    added: set[str] = set()
    for n in _bare_names(planned) if isinstance(planned, dict) else ():
        stamp = planned[n]
        if stamp is None:
            if _changed(dst / n, None):
                added.add(n)
        elif (
            isinstance(stamp, list)
            and len(stamp) == 3
            and all(isinstance(v, int) for v in stamp)
            and _fold(n) != MANIFEST
            and _changed(dst / n, (stamp[0], stamp[1], stamp[2]))
        ):
            changed.add(n)
    _add_refused(rec, before | changed | added, _bare_names(rec.get("added")) | (added - before))


def _add_refused(rec: dict[str, Any], refused: set[str], added: set[str]) -> None:
    for key, names in (("refused", refused), ("added", added)):
        if names:
            rec[key] = sorted(names)


def _keep_for_resume(tmp: Path, dst: Path) -> bool:
    """Rename the staging folder ``tmp`` of ``dst`` to :func:`resume_path` if its
    :data:`RESUME_FILE` lists finished clips or files of the user's (:func:`_add_changed`);
    False if there is nothing to keep. An older resume folder is removed only once ``tmp`` was
    renamed next to it, so a failure never loses finished clips. A run stopped before it took
    the older clips over leaves them there and only adds its names.

    Raises:
        PermissionError: If ``tmp`` cannot be renamed (a file in it is still open) or the older
            resume folder cannot be removed; ``tmp`` is left as it was.
        OSError: For any other failure, the same way.
    """
    rec = _read_record(tmp)
    if rec is None:
        return False
    keep = resume_path(dst)
    # a swap not done, not all put back: recover_swap needs tmp as it is
    if not _pending(dst):
        if rec.pop("swapping", None) and [p.name for p in tmp.iterdir()] == [RESUME_FILE]:
            return False  # killed right after the swap: every new file is in
        _add_changed(rec, dst)
        clips = _bare_names(rec.get("clips"))
        for n in clips:  # a hard kill while this run took the older clips over
            if not (tmp / n).is_file() and (keep / n).is_file():
                cache.retry_locked(partial((keep / n).replace, tmp / n), keep / n, "move")
        refused = _bare_names(rec.get("refused"))
        if not any((tmp / n).is_file() for n in clips):
            if not refused:
                return False
            if older := _read_record(keep):
                before = _bare_names(older.get("refused"))
                added = _bare_names(rec.get("added")) - before
                _add_refused(older, before | refused, _bare_names(older.get("added")) | added)
                save_json(keep / RESUME_FILE, older)
                return False
        save_json(tmp / RESUME_FILE, rec)
    new = keep.with_name(f"{keep.name}-new")
    try:
        if new.exists():  # a hard kill between the two renames below
            _remove_leftover(new, f"left over from keeping the finished clips of {dst}")
        cache.retry_locked(partial(tmp.replace, new), tmp, "rename")
    except OSError as err:
        what = PermissionError if isinstance(err, PermissionError) else OSError
        raise what(
            f"Cannot keep the finished clips of an interrupted export into {dst}: a file in "
            f"{tmp} {_short(err)}. Close it and re-run."
        ) from err
    try:
        if keep.exists():
            _remove_leftover(keep, f"the finished clips of an older interrupted export into {dst}")
        cache.retry_locked(partial(new.replace, keep), keep, "rename")
    except OSError:
        with suppress(OSError):  # back where the next run's recover_swap looks for it
            new.replace(tmp)
        raise
    logger.info(
        "Kept the finished clips in %s; the next run with the same clips takes them over", keep
    )
    return True


def backup_path(dst: Path) -> Path:
    """Hidden folder :func:`swap_in` moves the replaced originals of ``dst`` to.

    Raises:
        ValueError: If ``dst`` is a drive root.
    """
    res = dst.resolve()
    if not res.name:
        raise _root_error(dst)
    return res.with_name(f".{res.name}.cutpoint-bak")


def check_swap_target(dst: Path) -> None:
    """Fail before any export if ``dst`` cannot be replaced through :func:`staged_dir`.

    Raises:
        ValueError: If ``dst`` is a drive root or a mount point, saying what to do.
    """
    res = dst.resolve()
    if not res.name:
        # A volume mounted into a folder (C:\mnt\vol) resolves to the volume's own root on
        # Windows, so only a folder that is a root before resolving is a drive root.
        own = Path(os.path.abspath(dst))  # noqa: PTH100 - normalises "..", no resolving
        if not own.name or not own.is_mount():
            raise _root_error(dst)
    if not res.name or res.is_mount():
        raise ValueError(
            f"{dst} is a mount point, so the clips cannot be swapped in safely; {_SWAP_FIX}"
        )


def _check_rename(tmp: Path, dst: Path) -> None:
    """Fail if a file cannot be renamed from ``tmp`` into ``dst``.

    Catches what :func:`check_swap_target` cannot see: a Linux bind mount of a folder on the
    same device, where ``is_mount()`` is False but a rename across it fails with EXDEV.
    Any other error is left to :func:`swap_in`, which retries and names the file.

    Raises:
        ValueError: If ``dst`` is on another file system than ``tmp``.
    """
    probe = tmp / _SWAP_PROBE
    try:
        probe.touch()
        probe.rename(dst / _SWAP_PROBE)  # a leftover there is removed by recover_swap
    except OSError as err:
        with suppress(OSError):  # else swap_in would move it into dst
            probe.unlink(missing_ok=True)
        if err.errno == errno.EXDEV:
            raise ValueError(
                f"{dst} is on another file system than its parent folder (a mount point or "
                f"bind mount), so the clips cannot be swapped in safely; {_SWAP_FIX}"
            ) from err
        return
    with suppress(OSError):
        (dst / _SWAP_PROBE).unlink()


def _own(stamp: tuple[int, int, int] | None, recorded: Any) -> bool:
    """Whether a file with the :func:`entry_stamp` ``stamp`` is a plain file of the size and
    mtime ``recorded`` (``{"size", "mtime_ns"}``) says: Cutpoint's."""
    return (
        stamp is not None
        and stat.S_ISREG(stamp[0])
        and isinstance(recorded, dict)
        and [stamp[1], stamp[2]] == [recorded.get("size"), recorded.get("mtime_ns")]
    )


def _record(stamp: tuple[int, int, int]) -> dict[str, int]:
    return {"size": stamp[1], "mtime_ns": stamp[2]}


owns = _own  # public name, for cutpoint.written and its readers


def recorded_stamps(folder: Path) -> dict[str, Any]:
    """The stamps Cutpoint recorded in ``folder``'s manifest.json (:func:`save_manifest`), by
    :func:`~cutpoint.config.path_key` of the name: its clips, their ``.srt`` and the manifest
    itself. Empty if the manifest is missing, unreadable or not as it recorded itself (written
    by an older version, or changed): then nothing in ``folder`` is provably Cutpoint's."""
    path = folder / MANIFEST
    data = load_json(path)
    if not isinstance(data, dict) or not _own(entry_stamp(path), data.get("stamp")):
        return {}
    stamps: dict[str, Any] = {path_key(MANIFEST, folder): data["stamp"]}
    entries = data.get("clips")
    for e in entries if isinstance(entries, list) else ():
        for name_key, stamp_key in (("file", "stamp"), ("srt", "srt_stamp")):
            n = e.get(name_key) if isinstance(e, dict) else None
            if isinstance(n, str) and n and n == Path(n).name and stamp_key in e:
                stamps[path_key(n, folder)] = e[stamp_key]
    return stamps


def _read_journal(bak: Path) -> dict[str, Any] | None:
    """The swap journal in ``bak``, checked: version 2 (``old`` and ``new`` entries with
    ``name`` and ``stamp``, ``created``, ``done``) or an older version's (``old`` and ``new``
    names only, no stamps); None if it is missing.

    Raises:
        UserError: If it cannot be read or has another shape; the backup is left as is.
    """
    path = bak / _SWAP_JOURNAL
    if not (path.exists() or path.is_symlink()):
        return None
    journal = load_json(path)

    def names(key: str, stamped: bool) -> bool:
        items = journal.get(key) if isinstance(journal, dict) else None
        return isinstance(items, list) and all(
            isinstance(e, dict) and isinstance(e.get("name"), str) and "stamp" in e
            if stamped
            else isinstance(e, str)
            for e in items
        )

    stamped = isinstance(journal, dict) and journal.get("version") == _JOURNAL_VERSION
    if not (names("old", stamped) and names("new", stamped)):
        dst = bak.with_name(bak.name.removeprefix(".").removesuffix(".cutpoint-bak"))
        raise UserError(
            f"An earlier replace of {dst} was interrupted and its record {path} cannot "
            f"be read. The original files are in {bak}: move them back into {dst} by "
            f"hand, then delete {bak} and re-run."
        )
    return journal


def _pending(dst: Path) -> bool:
    """Whether a swap into ``dst`` was interrupted before every new file was in."""
    try:
        journal = _read_journal(backup_path(dst))
    except UserError:
        return True
    return journal is not None and journal.get("done") is not True


def _entry_name(entry: Any) -> str:
    """The name of a journal entry: version 2's ``{"name", "stamp"}`` or an older one's."""
    return entry["name"] if isinstance(entry, dict) else entry


def _journal_temp(name: str) -> bool:
    """Whether ``name`` in a backup folder is a temp file of a write of its journal on this
    computer (:func:`cutpoint.cache.atomic_path`): Cutpoint's own, swept once its run is gone,
    never a file to name to the user."""
    fields = name.removeprefix(f"{_SWAP_JOURNAL}.").split(".")
    return (
        name.startswith(f"{_SWAP_JOURNAL}.")
        and len(fields) == 4
        and fields[0].isdigit()
        and fields[1] == cache.host_tag()
        and fields[3] == "tmp"
    )


def _drop_journal(bak: Path, journal: dict[str, Any] | None = None) -> list[str]:
    """Remove the journal and ``bak`` once nothing else is in it (the temp files a dead run
    left beside the journal and, on Windows, beside each file ``journal`` names go too: a copy
    cut short); else the names left in it, which keep both. Only temp files of this run's
    journal writes (still held) keep ``bak`` alone, for the next run, and are not named."""
    for e in journal["old"] if journal else ():
        cache.sweep_stale_tmp(bak / _entry_name(e), partial=False)
    journal_file = bak / _SWAP_JOURNAL
    cache.sweep_stale_tmp(journal_file, partial=False)
    left = sorted(p.name for p in bak.iterdir() if p.name != _SWAP_JOURNAL)
    if not left:
        cache.retry_locked(partial(journal_file.unlink, missing_ok=True), journal_file, "delete")
        cache.retry_locked(bak.rmdir, bak, "remove")
    elif all(_journal_temp(n) for n in left):  # held by a scanner: the next run sweeps them
        with suppress(OSError):
            journal_file.unlink(missing_ok=True)
        return []
    return left


def _finish(dst: Path, bak: Path, journal: dict[str, Any]) -> None:
    """After a swap into ``dst`` is done: delete each original in ``bak`` that is still as
    the journal recorded it. One that changed since it was moved aside (an editor that still
    had it open) is the user's: put back into ``dst`` if its name is free there, else left in
    ``bak`` with a WARNING naming both. The journal and ``bak`` go once nothing else is in it.

    Raises:
        OSError: If ``bak`` cannot be listed or removed; the next run tries again.
    """
    taken: list[str] = []
    for e in journal["old"]:
        f = bak / e["name"]
        now = entry_stamp(f)
        try:
            if now is None:
                continue
            if _own(now, e["stamp"]):
                cache.retry_locked(partial(f.unlink, missing_ok=True), f, "delete")
            else:
                move_new(f, dst / e["name"])
                logger.warning(
                    "Put %s back into %s: it changed after it was moved aside, so it is yours",
                    e["name"],
                    dst,
                )
        except FileExistsError:
            taken.append(e["name"])
        except OSError as err:  # still open (a virus scanner): the next run tries again
            logger.warning("Could not delete %s (%s); the next run tries again", f, err)
    if taken:
        logger.warning(
            "%s in %s changed after it was moved aside, so it is yours, and a new file in %s "
            "has its name. Keep the one you want, move the other out of the way, then delete "
            "%s.",
            ", ".join(taken),
            bak,
            dst,
            bak,
        )
    if left := _drop_journal(bak, journal):
        unknown = sorted(set(left) - {e["name"] for e in journal["old"]})
        if unknown := [n for n in unknown if not _journal_temp(n)]:
            logger.warning(
                "%s holds files Cutpoint did not put there (%s): it is kept. Move what you want "
                "to keep out of it, then delete it.",
                bak,
                ", ".join(unknown),
            )


def _taken_error(dst: Path, bak: Path, taken: list[str], journal: dict[str, Any]) -> UserError:
    stamped = journal.get("version") == _JOURNAL_VERSION
    why = (
        "a file of yours has its name"
        if stamped
        else "a file has its name: the new one of that run, or yours (an older version did not "
        "record which)"
    )
    stamps = {e["name"]: e["stamp"] for e in journal["old"]} if stamped else {}
    if all(_own(entry_stamp(bak / n), stamps.get(n)) for n in taken):
        held = f"Cutpoint's earlier file is in {bak}"
        drop = f" (or delete {bak} to drop Cutpoint's)"
    else:  # changed since it was moved aside, or not provably Cutpoint's: yours too
        held = (
            f"The one in {bak} is not provably Cutpoint's (changed since it was moved aside, "
            "or not recorded), so it may be yours too"
        )
        drop = ""
    return UserError(
        f"An earlier replace of {dst} was interrupted. Cutpoint could not put back "
        f"{', '.join(taken)}: {why} in {dst}, and stays there. {held}. Keep the one you "
        f"want, move the other out of the way{drop}, then run again."
    )


def _roll_back(
    dst: Path, bak: Path, journal: dict[str, Any], back: Path | None = None, *, close: bool = True
) -> None:
    """Undo a swap into ``dst`` that is not done: each new file in ``dst`` that is as the
    journal recorded it goes back into ``back`` (the staging or resume folder it came from;
    deleted without one), then each original in ``bak`` returns into ``dst``. A new file not
    as recorded is the user's (edited since) and stays; an original whose name is taken stays
    in ``bak``. Nothing is ever moved onto another file.

    The journal (an older version's too: :func:`_restore_unstamped`) is removed last, and only
    once every original is back, so a rollback that fails half-way is redone by
    :func:`recover_swap`. A ``dst`` the swap created is removed when empty. With ``close``
    False, a version 2 journal is left for the caller to remove (:func:`_close_rollback`).

    Raises:
        UserError: Naming both files, if a name is taken by a file of the user's.
        OSError: The first other error, after every file was tried.
    """
    if journal.get("version") != _JOURNAL_VERSION:
        _restore_unstamped(dst, bak, journal)
        return
    errors: list[OSError] = []
    taken: list[str] = []
    olds = {path_key(e["name"], dst): e["name"] for e in journal["old"]}
    for e in reversed(journal["new"]):  # manifest.json first out
        n = e["name"]
        f = dst / n
        old = olds.get(path_key(n, dst))
        # not moved in (its original never left), or changed since: the user's
        if (old is not None and entry_stamp(bak / old) is None) or not _own(
            entry_stamp(f), e["stamp"]
        ):
            continue
        try:
            if back is None:
                cache.retry_locked(partial(f.unlink, missing_ok=True), f, "delete")
            else:
                try:
                    move_new(f, back / n)
                except FileExistsError:  # an older finished clip of that name: this is Cutpoint's
                    cache.retry_locked(partial(f.unlink, missing_ok=True), f, "delete")
        except OSError as err:
            errors.append(err)
    for e in reversed(journal["old"]):  # manifest.json last back in
        f = bak / e["name"]
        if (now := entry_stamp(f)) is None:  # never left dst, or is back
            continue
        try:
            move_new(f, dst / e["name"])
        except FileExistsError:
            if not _own(entry_stamp(dst / e["name"]), e["stamp"]):
                taken.append(e["name"])
                continue
            # killed in a linked or copied move, the original still in dst: the one in bak is
            # its twin, or a copy cut short (no one's provably, so it stays)
            if _own(now, e["stamp"]):
                try:
                    cache.retry_locked(partial(f.unlink, missing_ok=True), f, "delete")
                except OSError as err:
                    errors.append(err)
        except OSError as err:
            errors.append(err)
    if errors:
        raise errors[0]
    if taken:
        raise _taken_error(dst, bak, taken, journal)
    if close:
        _close_rollback(dst, bak, journal)


def _close_rollback(dst: Path, bak: Path, journal: dict[str, Any]) -> None:
    """Remove the journal and ``bak`` once every original is back, and a ``dst`` the swap
    created once empty (that even when the journal stays).

    Raises:
        OSError: If the journal or ``bak`` cannot be removed (held by another program): the
            next run's :func:`recover_swap` removes them.
    """
    for e in journal["new"]:  # a copy into dst cut short (Windows)
        cache.sweep_stale_tmp(dst / _entry_name(e), partial=False)
    try:
        left = _drop_journal(bak, journal)
    finally:
        if journal.get("created"):
            with suppress(OSError):  # not empty: something else was put there meanwhile
                dst.rmdir()
    if left := [n for n in left if not _journal_temp(n)]:
        logger.warning(
            "%s holds files Cutpoint did not put there (%s): it is kept. Move what you want to "
            "keep out of it, then delete it.",
            bak,
            ", ".join(left),
        )


def _restore_unstamped(dst: Path, bak: Path, journal: dict[str, Any]) -> None:
    """:func:`_roll_back` of an older version's journal, which has names but no stamps, so
    nothing it names is provably Cutpoint's: every original in ``bak`` returns into ``dst``
    whose name is free there; nothing is deleted or moved onto another file, and the new files
    that run had moved in stay.

    Raises:
        UserError: Naming the originals left in ``bak`` and what to do, if a name is taken.
        OSError: The first other error, after every file was tried.
    """
    errors: list[OSError] = []
    taken: list[str] = []
    for n in dict.fromkeys(journal["old"]):
        f = bak / n
        if entry_stamp(f) is None:  # never left dst, or is back
            continue
        try:
            move_new(f, dst / n)
        except FileExistsError:
            taken.append(n)
        except OSError as err:
            errors.append(err)
    if errors:
        raise errors[0]
    if taken:
        raise _taken_error(dst, bak, taken, journal)
    _close_rollback(dst, bak, journal)
    old = {path_key(n, dst) for n in journal["old"]}
    stay = [n for n in journal["new"] if path_key(n, dst) not in old and entry_stamp(dst / n)]
    if stay:
        logger.warning(
            "The files an interrupted replace by an older Cutpoint version had moved into %s "
            "stay there: %s. Move them out if you do not want them.",
            dst,
            ", ".join(stay),
        )


def recover_swap(dst: Path) -> None:
    """Clean up after a :func:`swap_in` or staged export killed hard (``taskkill /F``).

    With a journal not marked done the new files go back and the originals are put back
    (:func:`_roll_back`); with one marked done the originals still as recorded are deleted
    (:func:`_finish`). A backup without a journal is removed only when empty. A file of the
    user's is never deleted or replaced, and keeps the backup. A stale staging folder (only
    this tool's output) is removed, or
    renamed to :func:`resume_path` when it lists finished clips or the user replaced a file
    of ``dst`` (a hard kill during an export); an existing resume folder is left alone.

    Raises:
        UserError: If the journal is unreadable or malformed (the backup is left as is), or
            an original cannot be put back as a file of the user's has its name (naming both).
        PermissionError: If a leftover backup or staging folder cannot be removed (a file
            in it is still open); the next swap could not start with it in place. A staging
            folder with finished clips that cannot be kept for resume is left as it is.
    """
    if not dst.resolve().name:  # a drive root: nothing is ever staged next to it
        return
    with suppress(OSError):  # a probe of _check_rename left by a hard kill
        (dst / _SWAP_PROBE).unlink(missing_ok=True)
    tmp = staging_path(dst)
    # the new clips already moved in go back to their resumable folder, never deleted
    back = next((f for f in (tmp, resume_path(dst)) if (f / RESUME_FILE).is_file()), None)
    bak = backup_path(dst)
    if bak.exists():
        journal = _read_journal(bak)
        if journal is None:  # of an older version: nothing in it is provably Cutpoint's
            if left := _drop_journal(bak):
                logger.warning(
                    "%s, left over from an earlier replace of %s, holds files Cutpoint has no "
                    "record of (%s): it is kept. Move what you want to keep out of it, then "
                    "delete it.",
                    bak,
                    dst,
                    ", ".join(left),
                )
        elif journal.get("done") is True:
            _finish(dst, bak, journal)
        else:
            aside = any(entry_stamp(bak / _entry_name(e)) for e in journal["old"])
            _roll_back(dst, bak, journal, back)
            if aside:  # else nothing had been moved: only the record is cleaned up
                logger.warning("Put back the original files of %s from an interrupted replace", dst)
    keep = resume_path(dst)
    new = keep.with_name(f"{keep.name}-new")  # a hard kill inside _keep_for_resume
    if new.exists():  # the newer clips: they replace an older resume folder
        try:
            if keep.exists():
                _remove_leftover(
                    keep, f"the finished clips of an older interrupted export into {dst}"
                )
            cache.retry_locked(partial(new.replace, keep), keep, "rename")
        except OSError as err:
            logger.warning("Could not tidy up %s (%s); the next run tries again", new, err)
    # finished clips are kept (raises, leaving them, if they cannot be); else it goes
    if tmp.exists() and not _keep_for_resume(tmp, dst):
        _remove_leftover(tmp, f"left over from an interrupted export into {dst}")


def refused_names(dst: Path) -> list[str]:
    """The names of the user's files that stopped a swap into ``dst`` (:func:`swap_in`), or
    were put there while a run exported that was then stopped or killed, since the last swap
    that worked, still there or not, sorted."""
    if not dst.resolve().name:  # a drive root: nothing is ever staged next to it
        return []
    rec = load_json(resume_path(dst) / RESUME_FILE)
    return sorted(_bare_names(rec.get("refused"))) if isinstance(rec, dict) else []


def added_names(dst: Path) -> list[str]:
    """Those of :func:`refused_names` that had no file when their run began: no clip of the
    folder is missing once they are moved."""
    rec = None if not dst.resolve().name else load_json(resume_path(dst) / RESUME_FILE)
    return sorted(_bare_names(rec.get("added"))) if isinstance(rec, dict) else []


def _remove_leftover(path: Path, why: str) -> None:
    """Remove the folder ``path`` (retried briefly while a file in it is locked).

    Raises:
        PermissionError: Saying ``why`` it is there and how to fix it, if it stays locked
            (on Windows: a file in it is open in a player or a virus scanner, or a scanner
            briefly keeps it non-empty, error 145).
        OSError: Saying ``why`` it is there, for any other failure.
    """

    def locked(err: OSError) -> bool:
        return isinstance(err, PermissionError) or getattr(err, "winerror", None) == 145

    try:
        cache.retry_locked(partial(shutil.rmtree, path), path, "remove", locked)
    except OSError as err:
        if locked(err):
            raise PermissionError(
                f"Cannot remove {path}, {why}: {cache._LOCK_HINT}. Close it, or delete the folder, "
                f"and re-run. ({err.strerror or err})"
            ) from err
        raise OSError(
            f"Cannot remove {path}, {why}: {err.strerror or err}. Delete the folder and re-run."
        ) from err


def has_files(folder: Path) -> bool:
    """Whether the folder ``folder`` holds anything.

    Raises:
        PermissionError: Naming ``folder`` and saying to close the program that holds it, if
            it stays locked (Windows) after a few tries.
    """
    return cache.retry_locked(lambda: any(folder.iterdir()), folder, "read")


@contextmanager
def staged_dir(dst: Path, *, direct_if_empty: bool = False, resume: bool = False) -> Iterator[Path]:
    """Yield a fresh :func:`staging_path` of ``dst`` to export into, removed on failure
    (with ``resume``, renamed to :func:`resume_path` instead when it lists finished clips or
    the user replaced a file of ``dst`` meanwhile, :func:`record_plan`).

    The caller moves the result in with :func:`swap_in`, unless ``dst`` itself was yielded:
    with ``direct_if_empty``, an existing empty ``dst`` that cannot be staged (a drive root,
    a mount point or a bind mount) is exported into directly and kept on failure. Call
    :func:`recover_swap` first when ``dst`` is checked for existing files before this.

    Raises:
        ValueError: If ``dst`` is a drive root, a mount point or a bind mount that is not
            exported into directly, before the caller exports anything (see
            :func:`check_swap_target`).
        PermissionError: If ``dst`` is held open by another program (see :func:`has_files`).
        FileExistsError: If :func:`backup_path` is still there after :func:`recover_swap`.
    """
    direct = direct_if_empty and dst.exists() and not has_files(dst)
    try:
        check_swap_target(dst)
        stageable = True
    except ValueError:
        if not direct:
            raise
        stageable = False  # a root or mount point: no staging folder next to it
    if not stageable:
        with _direct(dst):
            yield dst
        return
    recover_swap(dst)
    if (bak := backup_path(dst)).exists():  # a file of the user's in it: swap_in needs it
        raise FileExistsError(
            f"Cannot replace files in {dst} while {bak} is there: it holds files left from an "
            f"earlier replace that Cutpoint may not delete. Move what you want to keep out of "
            f"it, delete the folder, then run again."
        )
    tmp = staging_path(dst)
    tmp.mkdir()
    work = tmp
    try:
        if dst.exists():
            try:
                _check_rename(tmp, dst)
            except ValueError:
                if not direct:
                    raise
                work = dst
                with suppress(OSError):  # still open (a virus scanner): recover_swap removes it
                    shutil.rmtree(tmp)
        with nullcontext() if work is tmp else _direct(dst):
            yield work
    except BaseException:
        # A still-locked part (Windows, right after Ctrl+C) must not replace the real error.
        try:
            # a direct export keeps its finished clips; a staged one keeps them for resume
            if work is tmp:
                kept = False
                if resume:
                    try:
                        kept = _keep_for_resume(tmp, dst)
                    except OSError as err:  # a file still locked right after Ctrl+C
                        kept = True
                        logger.warning(
                            "Kept the finished clips in %s (a file in it %s); the next run into "
                            "%s takes them over",
                            tmp,
                            _short(err),
                            dst,
                        )
                if not kept:
                    shutil.rmtree(tmp)
        except OSError as err:
            logger.warning("Could not remove %s (%s); the next run removes it", tmp, err)
        raise


def file_keys(path: Path) -> set[Any]:
    """Identities of the file ``path`` for :func:`same_file`: its resolved path (case-folded
    where names are case-insensitive) and, where the file system has them, its device and
    inode numbers, so a symlink, a hard link or another spelling of the same file matches.
    Empty if missing."""
    keys: set[Any] = set()
    try:
        st = path.stat()
    except OSError:
        return keys
    keys.add(path_key(str(path.resolve())))
    if st.st_ino:  # 0: no usable inode numbers (some network shares)
        keys.add((st.st_dev, st.st_ino))
    return keys


def same_file(path: Path, keys: set[Any]) -> bool:
    """True if ``path`` is one of the files whose :func:`file_keys` are in ``keys``."""
    return bool(file_keys(path) & keys)


def source_keys(reads: Iterable[tuple[str, Path, Iterable[Path]]]) -> set[Any]:
    """:func:`file_keys` of every file a run reads, given per source ``(source as recorded,
    path read (source_remap), files of a 360 source (PanoExporter.inputs))``."""
    keys: set[Any] = set()
    for s, p, pano_files in reads:
        for f in (Path(s), p, *pano_files):
            keys |= file_keys(f)
    return keys


def check_not_sources(dst: Path, names: Iterable[str], sources: set[Any]) -> None:
    """Fail before any export if writing ``names`` into ``dst`` would replace a source.

    ``sources`` holds the :func:`file_keys` of every file the run reads.

    Raises:
        ValueError: Naming the first such file.
    """
    for n in names:
        if same_file(dst / n, sources):
            raise ValueError(
                f"Cannot write {dst / n}: this run reads it as a source. Move the source out "
                f"of {dst}, or export into another folder (--out)."
            )


def is_folder(path: Path) -> bool:
    """Whether ``path`` is a real folder: a link to one is replaced like a file."""
    return path.is_dir() and not path.is_symlink()


def entry_stamp(path: Path) -> tuple[int, int, int] | None:
    """Kind, size and mtime (ns) of ``path`` itself (a link is not followed), None if missing."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return None
    return stat.S_IFMT(st.st_mode), st.st_size, st.st_mtime_ns


def set_stamp(path: Path, mtime_ns: int | None = None) -> dict[str, int] | None:
    """Set the mtime of the file ``path`` to ``mtime_ns`` (default: its own, rounded down to a
    whole, even second, which FAT's 2 s steps keep exactly), flush it to disk and return its
    stamp (manifest ``stamp``: ``{"size", "mtime_ns"}``) as the disk then reports it, also when
    it refused the time; None if it cannot be read."""
    try:
        st = path.stat()
        if mtime_ns is None:
            mtime_ns = st.st_mtime_ns - st.st_mtime_ns % 2_000_000_000
        with suppress(OSError), path.open("r+b") as f:  # flushed first, so it cannot move the time
            os.fsync(f.fileno())
        if mtime_ns != st.st_mtime_ns:
            with suppress(OSError):  # refused: what the disk shows is recorded
                os.utime(path, ns=(st.st_atime_ns, mtime_ns))
        st = path.stat()
    except OSError:
        return None
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def save_manifest(folder: Path, data: dict[str, Any]) -> None:
    """Write ``folder``'s manifest.json from ``data`` (with a ``clips`` list) with stamps
    (:func:`set_stamp`): ``stamp`` on each clip entry, ``srt_stamp`` on one with an ``.srt``,
    and its own ``stamp``. For that, a whole, even second is picked and the size recorded is
    the length of the bytes that record it (rendered again until they agree: more digits only
    make it longer, so this ends); the file is written and flushed, then set to that time. On
    a disk that keeps another time, its own stamp is left as written: it does not match."""
    for e in data["clips"]:
        for key, name in (("stamp", e["file"]), ("srt_stamp", e.get("srt"))):
            stamp = set_stamp(folder / name) if name else None
            if stamp is None:
                e.pop(key, None)
            else:
                e[key] = stamp
    now = time.time_ns()
    own = {"size": 0, "mtime_ns": now - now % 2_000_000_000}
    while True:
        raw = cache.json_bytes(data | {"stamp": own})
        if len(raw) == own["size"]:
            break
        own["size"] = len(raw)
    path = folder / MANIFEST
    cache.save_bytes(path, raw, durable=True)
    if set_stamp(path, own["mtime_ns"]) != own:
        logger.debug("%s: the disk did not keep its recorded size and time", path)


def _changed(path: Path, stamp: tuple[int, int, int] | None) -> bool:
    """Whether ``path`` is there but not as ``stamp`` (:func:`entry_stamp`) says."""
    now = entry_stamp(path)
    if now is None or stamp is None:
        return now is not None
    # 2 s: some file systems (FAT) round an mtime once it leaves the cache
    return now[:2] != stamp[:2] or abs(now[2] - stamp[2]) > 2_000_000_000


def _refuse(new: Path, names: Iterable[str]) -> None:
    """Record ``names`` as ``refused`` (and the export as ``complete``) in the
    :data:`RESUME_FILE` of the staging folder ``new``, if it has one; never a manifest.json:
    the next run is planned from it as it is by then."""
    rec = load_json(new / RESUME_FILE)
    refused = {n for n in names if _fold(n) != MANIFEST}
    if isinstance(rec, dict):
        rec |= {"complete": True, "refused": sorted(refused | _bare_names(rec.get("refused")))}
        with suppress(OSError):  # must not replace the real error
            save_json(new / RESUME_FILE, rec)


def _not_ours_error(dst: Path, taken: list[str]) -> FileExistsError:
    """For files the swap may not replace: not as Cutpoint recorded them (:func:`_own`)."""
    if any(_fold(n) == MANIFEST for n in taken):
        return FileExistsError(
            f"Cannot replace the clips in {dst}: Cutpoint cannot tell that they are its own (the "
            "folder was copied, synced or made by an older version, or its manifest.json was "
            "changed). Nothing was changed. Rename the folder, or use --out with a new one."
        )
    return FileExistsError(
        f"Cannot replace {', '.join(taken)} in {dst}: not as Cutpoint wrote it (added, changed "
        "or renamed since?), so it is yours. Nothing was changed. Move or rename it, then run "
        "again."
    )


def _done_on_disk(bak: Path) -> bool:
    """Whether the journal in ``bak`` says done: then the new set is complete, and a rollback
    cut short would leave :func:`recover_swap` to delete the originals it did not put back."""
    try:
        journal = _read_journal(bak)
    except UserError:
        return False
    return journal is not None and journal.get("done") is True


def _split(
    dst: Path, recorded: dict[str, Any], names: Iterable[str]
) -> tuple[dict[str, tuple[str, tuple[int, int, int]]], dict[str, str]]:
    """The files of ``names`` in ``dst``, by path_key: Cutpoint's (name and
    :func:`entry_stamp`, as ``recorded``) and the user's (name)."""
    # one file per path_key (the first spelling): a case variant would move it twice
    found: dict[str, tuple[str, tuple[int, int, int]]] = {}
    for n in names:
        if (now := entry_stamp(dst / n)) is not None:
            found.setdefault(path_key(n, dst), (n, now))
    ours = {k: v for k, v in found.items() if _own(v[1], recorded.get(k))}
    # another spelling of one of them (a FUSE folder that folds case path_key does not know)
    same = {(_fold(n), now) for n, now in ours.values()}
    return ours, {
        k: n for k, (n, now) in found.items() if k not in ours and (_fold(n), now) not in same
    }


def check_own_files(dst: Path, names: Iterable[str] = ()) -> None:
    """Stop a run that will write ``names`` and manifest.json into ``dst`` before it exports,
    where :func:`swap_in` would stop after: a file at one of those names that is not as
    Cutpoint recorded it (any, when ``dst``'s manifest.json is not: nothing there is provably
    Cutpoint's).

    Raises:
        FileExistsError: Naming the folder (a manifest.json not as recorded) or the files.
    """
    if not dst.is_dir():
        return
    names = [*names, MANIFEST]
    keys = {path_key(n, dst) for n in names}
    data = load_json(dst / MANIFEST)
    entries = data.get("clips") if isinstance(data, dict) else None
    listed = [  # first, as the swap looks: the spelling recorded where the folder folds names
        n
        for e in (entries if isinstance(entries, list) else ())
        if isinstance(e, dict)
        for n in (e.get("file"), e.get("srt"))
        if isinstance(n, str) and n and n == Path(n).name
    ]
    _, theirs = _split(dst, recorded_stamps(dst), [*listed, *names])
    if taken := sorted(n for k, n in theirs.items() if k in keys):
        raise _not_ours_error(dst, taken)


def swap_in(new: Path, dst: Path, old: Iterable[str] = ()) -> None:
    """Move every file of ``new`` into ``dst``, all or nothing, and remove ``new``.

    Only files of Cutpoint's are replaced or deleted: those whose size and mtime are as its
    manifest.json in ``dst`` recorded them (:func:`recorded_stamps`), the manifest too. The
    files ``old`` (names in ``dst``) and those the new files replace are moved to
    :func:`backup_path` first, each checked again once moved (one put there at that moment
    goes back), and deleted, if still as recorded, only after every new file is in. An ``old``
    file that is not Cutpoint's and that no new file replaces stays, with a WARNING. On any
    failure (a locked file, a name taken meanwhile, Ctrl+C) the originals are put back and the
    error is re-raised. If even that fails, the backup is kept and the next run puts them back
    (:func:`recover_swap`). A missing ``dst`` is created, and removed again on failure.

    Raises:
        FileExistsError: If a new file would replace one that is not Cutpoint's, or one is put
            at a new name meanwhile; nothing was moved (or all was put back), and a
            :data:`RESUME_FILE` in ``new`` records them as ``refused`` (:func:`_refuse`).
        PermissionError: Naming the file, if one stays locked (see
            :func:`cutpoint.cache.retry_locked`).
    """
    created = not dst.exists()
    # manifest.json last in, first out: it never lists a clip that is not there; the resume
    # record stays in new until every file is in (a failed swap keeps the clips resumable)
    names = sorted(
        (p.name for p in new.iterdir() if p.name != RESUME_FILE),
        key=lambda n: (_fold(n) == MANIFEST, n),
    )
    recorded = {} if created else recorded_stamps(dst)
    ours, theirs = _split(dst, recorded, [] if created else [*old, *names])
    new_keys = {path_key(n, dst) for n in names}
    if taken := sorted(n for k, n in theirs.items() if k in new_keys):
        # a manifest not as recorded: no clip is provably either's, so none is refused
        _refuse(new, [] if any(_fold(n) == MANIFEST for n in taken) else taken)
        raise _not_ours_error(dst, taken)
    kept = sorted(theirs.values())
    olds = sorted((n for n, _ in ours.values()), key=lambda n: (_fold(n) != MANIFEST, n))
    journal: dict[str, Any] = {
        "version": _JOURNAL_VERSION,
        "created": created,
        "done": False,
        "old": [{"name": n, "stamp": recorded[path_key(n, dst)]} for n in olds],
        "new": [{"name": n, "stamp": _record(now)} for n in names if (now := entry_stamp(new / n))],
    }
    if (rec := _read_record(new)) is not None:  # from here on, changes in dst are this run's
        rec.pop("planned", None)
        save_json(new / RESUME_FILE, rec | {"swapping": True})
    bak = backup_path(dst)
    bak.mkdir()
    refused: list[str] = []
    held: PermissionError | None = None
    try:
        save_json(bak / _SWAP_JOURNAL, journal, durable=True)
        if created:
            dst.mkdir()
        for e in journal["old"]:
            n = e["name"]
            try:
                move_new(dst / n, bak / n)
            except FileNotFoundError:  # deleted meanwhile
                continue
            if not _own(entry_stamp(bak / n), e["stamp"]):  # put there at the last moment
                move_new(bak / n, dst / n)
                if path_key(n, dst) in new_keys:
                    refused.append(n)
                    raise _not_ours_error(dst, [n])
                kept.append(n)
        cache._fsync_dir(bak)
        for n in names:
            try:
                move_new(new / n, dst / n)
            except FileExistsError as err:  # put there meanwhile
                refused.append(n)
                raise _not_ours_error(dst, [n]) from err
        cache._fsync_dir(dst)
        try:
            save_json(bak / _SWAP_JOURNAL, journal | {"done": True}, durable=True)
        except PermissionError as err:  # its own record, held (a virus scanner on Windows)
            held = err
            raise
    except BaseException:
        if _done_on_disk(bak):  # stopped in the flush of "done": recover_swap finishes it
            raise
        try:
            _roll_back(dst, bak, journal, new, close=False)
        except BaseException as err:  # a second Ctrl+C too: say where the originals are
            logger.error(
                "Could not put back every original file of %s (%s): the rest are in %s. "
                "The next Cutpoint run on this folder puts them back.",
                dst,
                err or type(err).__name__,
                bak,
            )
            if not isinstance(err, Exception):
                raise
            held = None  # not put back: the original error stands
        else:  # every original is back
            try:
                _close_rollback(dst, bak, journal)
            except OSError as err:  # its record still held: recover_swap removes it next run
                logger.debug("Could not remove %s yet (%s); the next run does", bak, err)
        if refused:
            _refuse(new, refused)
        if held is not None:  # put back: say so
            raise PermissionError(
                f"Cannot finish replacing the files of {dst}: Cutpoint's own record "
                f"{bak / _SWAP_JOURNAL} {_short(held)}, so the old files are put back. Run "
                "again."
            ) from held
        raise
    # The new set is complete: the originals still as recorded are no longer needed.
    record = new / RESUME_FILE  # at once: its refused names are cutpoint's own clips now
    with suppress(OSError):  # still open (a virus scanner): recover_swap removes it later
        cache.retry_locked(partial(record.unlink, missing_ok=True), record, "delete")
    try:
        _finish(dst, bak, journal)
    except OSError as err:  # still open (a virus scanner): recover_swap finishes it later
        logger.warning("Could not tidy up %s (%s); the next run does", bak, err)
    with suppress(OSError):  # still open (a virus scanner): recover_swap removes it later
        new.rmdir()
    if kept:
        logger.warning(
            "Kept %s in %s: not as Cutpoint wrote it (added or changed since), so it is yours. "
            "The new manifest.json does not list it.",
            ", ".join(kept),
            dst,
        )


# --- one run at a time per folder (``clips``, ``extend``, ``assemble``)
#
# Each run holds the lock file ``.<name>.cutpoint-lock`` next to the folder (beside its
# staging and backup folders) while it recovers, exports and swaps, so a second run never
# removes the first one's staging folder. The file is created atomically (O_EXCL) and holds
# the run's process id, host and a token; it is removed on exit, Ctrl+C included. One left by
# a hard kill is stale once its process is gone, and the next run on the same host takes it.

_LOCK_UNWRITTEN_S = 30.0  # an empty lock older than this was never written (a hard kill)
_HELD_LOCKS: dict[str, str] = {}  # path_key -> token of the locks this process holds
_HELD_GUARD = threading.Lock()  # one compare-and-drop at a time (_hold, _drop_held)


def _hold(key: str, token: str) -> None:
    """Mark the lock (or take-over file) ``key`` as held by this process, the run ``token``."""
    with _HELD_GUARD:
        _HELD_LOCKS[key] = token


def _drop_held(key: str, token: str) -> None:
    """Forget that this process holds ``key``, if the run ``token`` still does: another thread
    may hold it now (a get-then-del without the guard dropped that thread's marker)."""
    with _HELD_GUARD:
        if _HELD_LOCKS.get(key) == token:
            del _HELD_LOCKS[key]


def lock_path(dst: Path) -> Path | None:
    """Lock file of ``dst``: ``.<name>.cutpoint-lock`` next to it (None for a drive root,
    which nothing is ever staged next to)."""
    res = dst.resolve()
    return res.with_name(f".{res.name}.cutpoint-lock") if res.name else None


def _read_lock(lock: Path) -> tuple[bytes, dict[str, Any] | None] | None:
    """``(raw bytes, parsed record or None)`` of ``lock``, or None if it is gone."""
    try:
        raw = lock.read_bytes()
    except FileNotFoundError:
        return None
    except OSError:  # being written or removed right now (Windows): treat as unreadable
        return b"", None
    return raw, _parse_lock(raw)


def _parse_lock(raw: bytes) -> dict[str, Any] | None:
    """The record in the lock content ``raw``, or None if it is empty or garbled."""
    try:
        rec = json.loads(raw.decode("utf-8"))
    except ValueError:
        return None
    return rec if isinstance(rec, dict) and isinstance(rec.get("pid"), int) else None


def _lock_record(token: str, pid: int | None = None) -> bytes:
    """What this process writes into a lock file (and a take-over file) it creates. ``pid``
    0: a take-over file given up, of no process (stale at once, :func:`procs.pid_alive`)."""
    return json.dumps(
        {
            "pid": os.getpid() if pid is None else pid,
            "host": socket.gethostname(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "token": token,
        }
    ).encode("utf-8")


def _lock_stale(lock: Path, rec: dict[str, Any] | None) -> bool:
    """Whether the lock ``lock`` with the record ``rec`` belongs to no running process."""
    if rec is None:  # empty or garbled: a run is writing it, or one was killed before it did
        try:
            return time.time() - lock.stat().st_mtime > _LOCK_UNWRITTEN_S
        except OSError:
            return False
    held = path_key(str(lock)) in _HELD_LOCKS
    return not owner_alive(rec["pid"], rec.get("host"), lock, held)


def owner_alive(pid: int, host: Any, path: Path, held: bool) -> bool:
    """Whether the process ``pid`` on ``host`` that wrote ``path`` (a lock or a run record)
    is still running: True for a run on another computer (cannot tell); for this process,
    ``held`` (a run still going holds it, else it is left over); else
    :func:`cutpoint.procs.pid_alive`, ``path``'s mtime telling a reused id apart."""
    if host != socket.gethostname():
        return True
    if pid == os.getpid():
        return held
    try:
        written = path.stat().st_mtime
    except OSError:
        written = None
    return procs.pid_alive(pid, written)


def lock_held(dst: Path) -> bool:
    """Whether a run holds the lock of ``dst`` (:func:`swap_lock`) now: its lock file is there
    and not stale (a run on another computer counts as holding it). Only reads."""
    lock = lock_path(dst)
    got = _read_lock(lock) if lock is not None else None
    return lock is not None and got is not None and not _lock_stale(lock, got[1])


def _busy_error(dst: Path, lock: Path, rec: dict[str, Any] | None) -> FolderBusyError:
    """``dst``: what the message names as in use (the folder, or ``swap_lock``'s subject)."""
    if rec is None:
        who = "Another cutpoint run is starting on"
    else:
        host = rec.get("host")
        on = f" on {host}" if host and host != socket.gethostname() else ""
        since = f", started {rec['started']}" if rec.get("started") else ""
        who = f"Another cutpoint run (process {rec['pid']}{on}{since}) is using"
    return FolderBusyError(
        f"{who} {dst}. Wait until it has finished, or stop it, and run again. If no other run "
        f"is active, delete {lock} and run again."
    )


def _content(path: Path) -> bytes | None:
    """The bytes of ``path``, or None if it is gone or cannot be read now (open elsewhere)."""
    try:
        return path.read_bytes()
    except OSError:
        return None


def _still(lock: Path, raw: bytes) -> bool | None:
    """Whether ``lock`` still holds ``raw``: False once it is gone or another run's lock,
    None if it cannot be read now (open elsewhere, Windows: taken for held)."""
    try:
        return lock.read_bytes() == raw
    except FileNotFoundError:
        return False
    except OSError:
        return None


def _claim_stale(claim: Path, content: bytes) -> bool:
    """Whether the take-over file ``claim`` that holds ``content`` is no run's going on. One
    given up (pid 0) is, whatever computer wrote it: all never-written locks share one name."""
    rec = _parse_lock(content)
    return (rec is not None and rec["pid"] == 0) or _lock_stale(claim, rec)


def _remove_claim(claim: Path) -> None:
    """Remove the take-over file ``claim`` (best effort: one left is stepped over)."""
    with suppress(OSError):  # still open elsewhere (Windows)
        cache.retry_locked(partial(claim.unlink, missing_ok=True), claim, "delete")


def _give_up_claim(claim: Path, token: str) -> None:
    """Mark the take-over file ``claim`` as given up (a record of no process) without removing
    it: its number stays taken, so no run that stepped over it shares the take-over with one
    that would create it again (best effort: one left as it is is ours until this process
    ends, :func:`_lock_stale`)."""
    with suppress(OSError):

        def rewrite() -> None:
            with claim.open("r+b") as f:
                f.write(_lock_record(token, pid=0))
                f.truncate()

        cache.retry_locked(rewrite, claim, "write")


def _take_stale(lock: Path, raw: bytes, rec: dict[str, Any] | None) -> None:
    """Remove the stale lock ``lock`` whose content was ``raw`` (record ``rec``), if it still is.

    The lock file is never moved (#1928: one moved away and put back could replace a lock
    another run created meanwhile). Only the run that holds a take-over file
    ``<lock>.<hash of raw>.<n>.takeover`` removes the lock. It creates the file (O_EXCL) and
    writes its record into it as into a lock, so a take-over file is judged as a lock is
    (:func:`_lock_stale`): only a stale one (a run that is gone, one given up, or an empty one
    older than :data:`_LOCK_UNWRITTEN_S`) is stepped over, to the next number. Right before
    removing the lock it checks again that its take-over file is still its own and not stepped
    over, and that the lock is still ``raw``. While the lock may still be ``raw``, no number is
    freed again (a run that stops marks its file given up); once it is not, the files go. Any
    error (on Windows a file open elsewhere) leaves the lock alone; :func:`swap_lock` tries
    again or reports it busy.
    """
    if _still(lock, raw) is not True:  # unreadable now (open elsewhere, Windows): held
        return
    stem = f"{lock.name}.{hashlib.sha256(raw).hexdigest()[:12]}"
    token = uuid.uuid4().hex
    mine = _lock_record(token)
    passed: list[Path] = []  # stale take-over files this call stepped over
    gone = False
    n = 0
    while True:  # each number is taken once while raw is the lock
        claim = lock.with_name(f"{stem}.{n}.takeover")
        try:
            fd = os.open(claim, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            break
        except FileExistsError:
            pass
        except OSError:  # delete pending or access denied (Windows): taken
            return
        try:
            other = claim.read_bytes()
        except FileNotFoundError:  # removed meanwhile (raw is no more): try this number again
            continue
        except OSError:  # open elsewhere (Windows): being written by another take-over
            return
        if not _claim_stale(claim, other):
            return  # a run still going takes it over (another thread of this one included)
        passed.append(claim)
        n += 1
    try:  # straight after os.open: the descriptor is closed whatever happens
        try:
            _hold(path_key(str(claim)), token)  # before the write, as swap_lock: ours wait
            os.write(fd, mine)
        finally:
            os.close(fd)
        if (still := _still(lock, raw)) is not True:
            gone = still is False
            return
        if not _lock_stale(lock, rec):
            return
        # Last checks, right before the removal: a pause since (a debugger, a sleep, a clock
        # step) may have let another run step over this take-over and take the lock
        if _content(claim) != mine or lock.with_name(f"{stem}.{n + 1}.takeover").exists():
            return
        if (still := _still(lock, raw)) is not True:
            gone = still is False
            return
        try:
            lock.unlink()
        except FileNotFoundError:
            pass
        except OSError:  # open elsewhere (Windows): left alone
            return
        gone = True
        logger.info("Removed %s, left by a cutpoint run that is no longer running", lock)
    finally:
        try:
            if gone:  # raw is no more: its take-over files are of no use
                for path in passed:
                    if (seen := _content(path)) is not None and _claim_stale(path, seen):
                        _remove_claim(path)
                if _content(claim) == mine:
                    _remove_claim(claim)
            elif _content(claim) == mine:
                _give_up_claim(claim, token)
        finally:  # Ctrl+C included: a file left with our record is then stale to this process
            _drop_held(path_key(str(claim)), token)


def _dir_writable(folder: Path) -> bool:
    """Whether a file can be created in ``folder`` (a probe file, removed again)."""
    try:
        fd, name = tempfile.mkstemp(dir=folder, prefix=".cutpoint-probe.")
    except OSError:
        return False
    os.close(fd)
    with suppress(OSError):
        Path(name).unlink()
    return True


def _open_lock(lock: Path) -> int | None:
    """Create ``lock`` exclusively and return its descriptor, or None if its folder is
    read-only (nothing can be staged there either, so there is nothing to protect).

    A PermissionError is retried briefly: on Windows a lock another run is removing is
    "delete pending" for a moment.

    Raises:
        FileExistsError: If another run's lock is there.
        PermissionError: If the folder is writable but the lock still cannot be created.
        OSError: Any other error.
    """
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            return os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            raise
        except OSError as err:
            if err.errno == errno.EROFS:
                return None
            if err.errno not in (errno.EACCES, errno.EPERM):
                raise
            if attempt < REPLACE_ATTEMPTS - 1:
                time.sleep(min(0.05 * 2**attempt, 0.5))
                continue
            if not _dir_writable(lock.parent):
                return None
            raise PermissionError(
                f"Cannot create the lock file {lock}: {err.strerror or err}. If no other "
                "cutpoint run is active, delete it and run again."
            ) from err
    raise AssertionError("unreachable")


@contextmanager
def swap_lock(dst: Path, subject: Path | None = None) -> Iterator[None]:
    """Hold the lock of the folder ``dst`` (:func:`lock_path`) for one run. ``subject``: what
    the busy message names as in use instead of ``dst`` (e.g. the project of a run lock).

    Missing parent folders are created (removed again on failure while empty, as
    :func:`output_dir`). The lock is removed on exit, Ctrl+C included; one left by a run that
    was killed hard is taken over once its process is gone (same host only).

    Raises:
        FolderBusyError: If another run holds it, naming its process and the lock file.
    """
    lock = lock_path(dst)
    if lock is None:
        yield
        return
    with output_dir(lock.parent):
        token = uuid.uuid4().hex
        key = path_key(str(lock))
        data = _lock_record(token)
        for _ in range(3):
            try:
                fd = _open_lock(lock)
            except FileExistsError:
                found = _read_lock(lock)
                if found is None:  # removed meanwhile: try again
                    continue
                raw, rec = found
                if not _lock_stale(lock, rec):
                    raise _busy_error(subject or dst, lock, rec) from None
                _take_stale(lock, raw, rec)
                continue
            if fd is None:
                logger.info("Not locking %s: %s is read-only", dst, lock.parent)
                yield
                return
            # Added before the write, so a thread that reads the written record (our pid)
            # before swap_lock returns finds the lock held, not left over.
            _hold(key, token)
            try:
                try:
                    os.write(fd, data)
                finally:
                    os.close(fd)
            except BaseException:
                _drop_held(key, token)
                raise
            break
        else:
            found = _read_lock(lock)
            raise _busy_error(subject or dst, lock, found[1] if found else None)
        try:
            yield
        finally:
            # Held until the file is gone, so no thread of this process takes it for stale
            # while it is removed; dropped whatever happens here (Ctrl+C included), else
            # a lock left behind would read as held for the rest of this process.
            try:
                found = _read_lock(lock)
                if found is not None and found[0] == data:  # never another run's lock
                    try:
                        cache.retry_locked(lock.unlink, lock, "delete")
                    except OSError as err:  # a stale lock: the next run takes it over
                        logger.warning("Could not remove %s (%s)", lock, err)
            finally:
                # Only our own marker: another thread may have taken the lock meanwhile.
                _drop_held(key, token)
