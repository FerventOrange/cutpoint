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
import json
import logging
import os
import shutil
import socket
import stat
import tempfile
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


@contextmanager
def atomic_output(out: Path) -> Iterator[Path]:
    """Yield :func:`part_path` of ``out`` to write to, renamed onto ``out`` on success.

    On any failure (Ctrl+C included) the partial file is removed and ``out`` is left as
    it was, so a truncated file never appears under the final name. On Windows the rename
    is retried briefly while another process (a virus scanner, a player) holds a file open.

    Raises:
        FileExistsError: See :func:`check_direct`.
    """
    part = part_path(out)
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
# new files in. The backup holds a journal (the old and new names) until every new file is
# in; on any failure the originals are put back. A hard kill leaves the journal, so the next
# run's :func:`recover_swap` finishes the job: journal present, put the originals back;
# backup without journal, the new set was complete, drop the backup.
# Both folders sit on the parent's file system, so :func:`staged_dir` refuses a ``dst`` that
# is a drive root (no parent to hold them), a mount point or a bind mount before any export,
# unless an empty one is exported into directly (``direct_if_empty``).

#
# A staging folder holding ``resume.json`` (finished clips, :mod:`cutpoint.clipresume`) is not
# removed on failure, Ctrl+C or after a hard kill: it is renamed to ``.<name>.cutpoint-resume``
# (:func:`resume_path`), whose matching clips the next run takes over. recover_swap leaves it.
# When swap_in refused to replace files of the user's, resume.json also has ``complete`` (every
# clip was finished) and ``refused``: their names, passed on from run to run until a swap works.
# A later run that needs such a name stops while anything is there under it (check_refused).
# For a run stopped or killed before its swap, resume.json holds ``planned`` from the start
# (record_plan): what changed since is added to ``refused`` when the folder is kept, also without
# a finished clip (``added``: those that had no file at the start). swap_in replaces ``planned``
# by ``swapping`` before it moves anything, so cutpoint's own new clips are never taken for the
# user's.

_SWAP_JOURNAL = ".cutpoint-swap.json"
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
    # with a journal, swap_in could not put everything back: recover_swap needs tmp as it is
    if not (backup_path(dst) / _SWAP_JOURNAL).exists():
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


def _restore(dst: Path, bak: Path, journal: dict[str, Any], back: Path | None = None) -> None:
    """Put the originals in ``bak`` back into ``dst`` and drop the new-only files there
    (with ``back``, the folder they came from: move every new file already in ``dst`` back
    into it first, so a failed swap loses none of them).

    Both steps are best effort: one locked file does not stop the others. The journal is
    removed last and only if every file went back, so a restore that fails half-way is
    redone by :func:`recover_swap`. A ``dst`` the swap created is removed when empty.

    Raises:
        OSError: The first error, after every file was tried.
    """
    errors: list[OSError] = []
    old = {path_key(n, dst) for n in journal["old"]}
    moved_as = journal.get("moved_as", {})  # missing in an older version's journal
    for name in journal["new"] if back is not None else ():
        f = dst / name
        orig = bak / moved_as.get(name, name)  # bak may not ignore case though dst does
        # moved in already: it is no longer in back (an original never left dst otherwise)
        if (
            not (back / name).exists()
            and (f.exists() or f.is_symlink())
            # a name of an original too: only once that original left dst
            and (path_key(name, dst) not in old or orig.exists() or orig.is_symlink())
        ):
            try:
                cache.retry_locked(partial(f.replace, back / name), f, "move back")
            except OSError as err:
                errors.append(err)
    for name in journal["old"]:
        src = bak / name
        if src.exists() or src.is_symlink():  # else it never left dst
            try:
                cache.retry_locked(partial(src.replace, dst / name), dst / name, "restore")
            except OSError as err:
                errors.append(err)
    for name in journal["new"]:
        # never a user file: swap_in records every existing name as old, also a new name that
        # is another spelling of an original
        if path_key(name, dst) not in old:
            f = dst / name
            try:
                cache.retry_locked(partial(f.unlink, missing_ok=True), f, "delete")
            except OSError as err:
                errors.append(err)
    if errors:
        raise errors[0]
    (bak / _SWAP_JOURNAL).unlink()
    bak.rmdir()
    if journal.get("created"):
        with suppress(OSError):  # not empty: something else was put there meanwhile
            dst.rmdir()


def recover_swap(dst: Path) -> None:
    """Clean up after a :func:`swap_in` or staged export killed hard (``taskkill /F``).

    With a journal the originals are put back; a backup without one is from a completed
    swap and is removed. A stale staging folder (only this tool's output) is removed, or
    renamed to :func:`resume_path` when it lists finished clips or the user replaced a file
    of ``dst`` (a hard kill during an export); an existing resume folder is left alone.

    Raises:
        UserError: If the journal is unreadable or malformed; the backup is left as is.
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
        path = bak / _SWAP_JOURNAL
        if not (path.exists() or path.is_symlink()):
            # Nothing in it is needed, but it must go: the next swap_in creates it anew.
            _remove_leftover(bak, f"left over from a finished replace of {dst}")
        else:
            journal = load_json(path)
            if not (
                isinstance(journal, dict)
                and all(
                    isinstance(journal.get(k), list) and all(isinstance(n, str) for n in journal[k])
                    for k in ("old", "new")
                )
            ):
                raise UserError(
                    f"An earlier replace of {dst} was interrupted and its record {path} cannot "
                    f"be read. The original files are in {bak}: move them back into {dst} by "
                    f"hand, then delete {bak} and re-run."
                )
            _restore(dst, bak, journal, back)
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


def check_refused(dst: Path, touched: Iterable[str]) -> None:
    """Fail if a file an earlier run into ``dst`` refused to replace (:func:`refused_names`) is
    still there, edited or not, under one of ``touched``, the names this run writes, replaces
    or removes: under a listed name it would pass for one of Cutpoint's own.

    Raises:
        FileExistsError: Naming it; the finished clips stay for the next run.
    """
    refused = refused_names(dst)
    if not refused:
        return
    keys = {path_key(n, dst) for n in touched}
    still = [n for n in refused if path_key(n, dst) in keys and entry_stamp(dst / n) is not None]
    if still:
        raise FileExistsError(
            f"Cannot replace {', '.join(still)} in {dst}: added or changed since an earlier run "
            "began, so not a file this run may replace. Move or rename it, then run again "
            "(finished clips are kept)."
        )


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


def hidden_spellings(
    folder: Path, names: Iterable[str], listing: Iterable[str]
) -> dict[str, list[str]]:
    """The ``names`` that exist in ``folder`` though its ``listing`` does not show them, each
    with the listed names it can be (one, if size and mtime tell): the folder ignores case (or
    merges Unicode forms) and :func:`~cutpoint.config.path_key` does not know, as on network
    and FUSE folders that give each spelling its own inode number.

    No listed name is like it: an empty list, so the caller must not take the name for free.
    One ``lstat`` per name that is not listed, none for the others (more only if several
    listed names are like it).

    Raises:
        OSError: If a name cannot be looked up.
    """

    shown = list(listing)
    keys = {path_key(n, folder) for n in shown}
    hidden: dict[str, list[str]] = {}
    for n in dict.fromkeys(names):
        if path_key(n, folder) in keys:
            continue
        try:
            st = (folder / n).lstat()
        except FileNotFoundError:
            continue
        like = [s for s in shown if _fold(s) == _fold(n)]
        if len(like) > 1:  # the folder keeps case or Unicode forms apart: which one is it?
            stats = {s: (folder / s).lstat() for s in like}
            same = [
                s
                for s, o in stats.items()
                if (o.st_size, o.st_mtime_ns) == (st.st_size, st.st_mtime_ns)
            ]
            like = same if len(same) == 1 else like
        hidden[n] = like
    return hidden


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


def swap_in(
    new: Path,
    dst: Path,
    old: Iterable[str] = (),
    planned: Mapping[str, tuple[int, int, int] | None] | None = None,
) -> None:
    """Move every file of ``new`` into ``dst``, all or nothing, and remove ``new``.

    The files ``old`` (names in ``dst``) and those the new files replace are moved to
    :func:`backup_path` first and deleted only after every new file is in. On any failure
    (a locked file, Ctrl+C) the originals are put back and the error is re-raised. If even
    that fails, the backup is kept and the next run puts them back (:func:`recover_swap`).
    A missing ``dst`` is created, and removed again on failure.

    ``planned``: the files in ``dst`` the run may replace, with their :func:`entry_stamp`
    when it was planned (None: not checked).

    Raises:
        FileExistsError: If a new file would replace one that is listed under another spelling
            and not in ``old`` (:func:`hidden_spellings`), or one that is not in ``planned`` or
            has changed since; nothing was moved, and a :data:`RESUME_FILE` in ``new`` records
            them as ``refused``, but not a manifest.json that was there when the run was
            planned: the next run is planned from it as it is by then.
        PermissionError: Naming the file, if one stays locked (see
            :func:`cutpoint.cache.retry_locked`).
    """
    created = not dst.exists()
    # manifest.json last in, first out: it never lists a clip that is not there; the resume
    # record stays in new until every file is in (a failed swap keeps the clips resumable)
    names = sorted(
        (p.name for p in new.iterdir() if p.name != RESUME_FILE),
        key=lambda n: (n == MANIFEST, n),
    )
    old = list(old)
    listing = [] if created else [p.name for p in dst.iterdir()]
    hidden = {} if created else hidden_spellings(dst, [*old, *names], listing)
    # the last check: such a file may have been put there since the run was planned
    taken = {s for n in names if n in hidden for s in hidden[n] or [n]}
    late = taken.difference(old)
    if planned is not None:
        ours = {path_key(s, dst) for n in planned for s in hidden.get(n) or [n]}
        free = {path_key(n, dst) for n in names} - ours
        late |= {s for s in listing if path_key(s, dst) in free}
        late |= {n for n, stamp in planned.items() if _changed(dst / n, stamp)}
    if late:
        edited = {n for n in late if _fold(n) == MANIFEST and (planned or {}).get(n) is not None}
        refused = late - edited
        rec = load_json(new / RESUME_FILE)
        if isinstance(rec, dict):
            refused_before = _bare_names(rec.get("refused"))
            rec |= {"complete": True, "refused": sorted(refused | refused_before)}
            with suppress(OSError):  # must not replace the real error
                save_json(new / RESUME_FILE, rec)
        if not edited:
            todo = "Move or rename it, then run again."
        else:
            todo = f"Move or rename {', '.join(sorted(refused))}. " if refused else ""
            todo += (
                f"Leave {MANIFEST} in the folder and run again: that run goes by it as it is "
                "then, and replaces it. If it is not a Cutpoint manifest any more, put "
                "Cutpoint's back first."
            )
        raise FileExistsError(
            f"Cannot replace {', '.join(sorted(late))} in {dst}: not a file this run may replace "
            f"(added, renamed or changed while it ran?). {todo}"
        )
    if (rec := _read_record(new)) is not None:  # from here on, changes in dst are this run's
        rec.pop("planned", None)
        save_json(new / RESUME_FILE, rec | {"swapping": True})
    # one file per path_key (the first spelling): a case variant would move it twice
    found = [n for n in [*old, *names] if (dst / n).exists() or (dst / n).is_symlink()]
    shown = {n: s[0] if len(s := hidden.get(n, [])) == 1 else n for n in found}
    present = {path_key(shown[n], dst): shown[n] for n in reversed(found)}
    olds = [] if created else sorted(present.values(), key=lambda n: (n != MANIFEST, n))
    # every new name that was there is recorded as old too, in its own spelling: _restore must
    # not delete the original under it, whatever path_key says by then
    also = [n for n in names if n in shown and n not in olds]
    # the name each of those has in the backup
    moved_as = {n: present[path_key(shown[n], dst)] for n in also}
    journal = {"old": [*olds, *also], "new": names, "created": created, "moved_as": moved_as}
    bak = backup_path(dst)
    bak.mkdir()
    try:
        save_json(bak / _SWAP_JOURNAL, journal, durable=True)
        if created:
            dst.mkdir()
        for n in olds:
            cache.retry_locked(partial((dst / n).replace, bak / n), dst / n, "replace")
        for n in names:
            cache.retry_locked(partial((new / n).replace, dst / n), dst / n, "replace")
    except BaseException:
        try:
            if (bak / _SWAP_JOURNAL).exists():
                _restore(dst, bak, journal, new)
            else:
                bak.rmdir()
        except BaseException as err:  # a second Ctrl+C too: say where the originals are
            logger.error(
                "Could not put back every original file of %s (%s): the rest are in %s. "
                "The next cutpoint run on this folder puts them back.",
                dst,
                err or type(err).__name__,
                bak,
            )
            if not isinstance(err, Exception):
                raise
        raise
    # The new set is complete: the backup is no longer needed.
    journal_path = bak / _SWAP_JOURNAL
    cache.retry_locked(journal_path.unlink, journal_path, "delete")
    record = new / RESUME_FILE  # at once: its refused names are cutpoint's own clips now
    with suppress(OSError):  # still open (a virus scanner): recover_swap removes it later
        cache.retry_locked(partial(record.unlink, missing_ok=True), record, "delete")
    try:
        shutil.rmtree(bak)
    except OSError as err:  # still open (a virus scanner): recover_swap removes it later
        logger.warning("Could not remove %s (%s); the next run removes it", bak, err)
    with suppress(OSError):  # still open (a virus scanner): recover_swap removes it later
        new.rmdir()


# --- one run at a time per folder (``clips``, ``extend``, ``assemble``)
#
# Each run holds the lock file ``.<name>.cutpoint-lock`` next to the folder (beside its
# staging and backup folders) while it recovers, exports and swaps, so a second run never
# removes the first one's staging folder. The file is created atomically (O_EXCL) and holds
# the run's process id, host and a token; it is removed on exit, Ctrl+C included. One left by
# a hard kill is stale once its process is gone, and the next run on the same host takes it.

_LOCK_UNWRITTEN_S = 30.0  # an empty lock older than this was never written (a hard kill)
_HELD_LOCKS: set[str] = set()  # path_key of the locks this process holds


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
    try:
        rec = json.loads(raw.decode("utf-8"))
    except ValueError:
        return raw, None
    return raw, rec if isinstance(rec, dict) and isinstance(rec.get("pid"), int) else None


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


def _take_stale(lock: Path, raw: bytes) -> None:
    """Remove the stale lock ``lock`` whose content was ``raw``.

    It is first renamed to a name of this process, so of two runs that both found it stale,
    only one removes it; a lock that another run created meanwhile is put back.
    """
    moved = lock.with_name(f"{lock.name}.{os.getpid()}.stale")
    try:
        lock.replace(moved)
    except OSError:  # another run took it first, or has it open (Windows): try again
        return
    try:
        if moved.read_bytes() == raw:
            moved.unlink()
            logger.info("Removed %s, left by a cutpoint run that is no longer running", lock)
            return
    except OSError:
        pass
    with suppress(OSError):  # a fresh lock of another run: give it back
        moved.rename(lock)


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
        data = json.dumps(
            {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "token": token,
            }
        ).encode("utf-8")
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
                _take_stale(lock, raw)
                continue
            if fd is None:
                logger.info("Not locking %s: %s is read-only", dst, lock.parent)
                yield
                return
            # Added before the write, so a thread that reads the written record (our pid)
            # before swap_lock returns finds the lock held, not left over.
            _HELD_LOCKS.add(key)
            try:
                try:
                    os.write(fd, data)
                finally:
                    os.close(fd)
            except BaseException:
                _HELD_LOCKS.discard(key)
                raise
            break
        else:
            found = _read_lock(lock)
            raise _busy_error(subject or dst, lock, found[1] if found else None)
        try:
            yield
        finally:
            _HELD_LOCKS.discard(key)
            found = _read_lock(lock)
            if found is not None and found[0] == data:  # never another run's lock
                try:
                    cache.retry_locked(lock.unlink, lock, "delete")
                except OSError as err:  # a stale lock: the next run takes it over
                    logger.warning("Could not remove %s (%s)", lock, err)
