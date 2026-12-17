"""Move a file to a free name, never onto another file (:func:`move_new`)."""

from __future__ import annotations

import ctypes
import errno
import logging
import os
import shutil
import stat
import sys
import tempfile
from contextlib import suppress
from functools import partial
from pathlib import Path

from cutpoint import cache

logger = logging.getLogger(__name__)

_AT_FDCWD = -100
_RENAME_NOREPLACE = 1

# the system or this file system has no refusing rename, or src and dst are on two disks
_NO_RENAME = {errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV}

# Windows: open() follows a link at dst and fails on a folder with EACCES, so the copy goes to
# a name of its own beside dst and is renamed, which refuses any taken name there
_BESIDE = sys.platform == "win32"


def move_new(src: Path, dst: Path) -> None:
    """Move the file ``src`` to ``dst``, a name nothing has yet; size and mtime (ns) stay.

    The file system itself refuses a taken name (a file, a folder, a link, also a dangling one,
    or what it takes for the same name), so nothing can slip in after a check. Tried in order: a
    rename that refuses (Windows, Linux), a hard link, a copy; after the last two the old name is
    removed. macOS has no such rename here and is untested. Every move across disks copies.

    - The rename moves a link or a folder itself, on Windows also to a case-only spelling of
      ``src`` (or to ``src``). A hard link takes the link itself; the copy refuses both.
    - The copy is created exclusively: at ``dst`` itself, on Windows at
      ``<dst name>.<pid>.<host>.<random>.tmp`` beside it, renamed onto ``dst`` when complete
      (:func:`cutpoint.cache.sweep_stale_tmp` removes one a dead run left). It keeps size and
      mtime, the mode bits only as far as the umask allows (always writable by the owner), no
      extended attributes or alternate data streams.
    - On an error ``src`` is still there and ``dst`` is not this file: a link or copy is taken
      back if the old name cannot be removed (if that fails too, both stay, with a WARNING).
    - A crash or Ctrl+C can leave the file under both names, or a partial copy (at ``dst``, on
      Windows at the ``.tmp`` name), or come when the move is done.
    - Another file put at ``src`` meanwhile stays, except in the microseconds between the last
      look at it and its removal. A write into ``src`` goes with a link; the copy refuses the
      file if it changed while copied, and keeps it at ``src`` if later. On NFS a link that
      worked but was reported as failed gives FileExistsError, with both names on the file.
    - The copy and the link are taken back by name after a last look at them (on Windows once
      the copy was renamed onto ``dst``): a file put at that name in the microseconds between is
      deleted.

    Raises:
        FileExistsError: If ``dst`` is taken (or replaced during the copy); ``src`` stays as it
            was.
        PermissionError: If ``src`` stays locked (:func:`cutpoint.cache.retry_locked`).
        OSError: For any other failure, also a copy whose mtime the disk cannot keep exactly.
    """
    try:
        cache.retry_locked(partial(_rename_new, src, dst), src, "move")
        return
    except OSError as err:
        if err.errno not in _NO_RENAME:
            raise
    try:
        # the link itself; Windows has no such option and does so anyway
        os.link(src, dst, follow_symlinks=os.link not in os.supports_follow_symlinks)
    except FileExistsError:
        raise
    except OSError:  # no links here: if it was anything else, the copy fails of it too
        _copy_new(src, dst)
    _remove_old(src, dst)


def _rename_new(src: Path, dst: Path) -> None:
    """Rename in one step that fails if ``dst`` is taken.

    Raises:
        OSError: With an errno of ``_NO_RENAME`` where that is not possible.
    """
    if sys.platform == "win32":
        os.rename(src, dst)  # noqa: PTH104 - refuses a taken name on Windows
        return
    rename = None
    if sys.platform == "linux":
        rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    code = errno.ENOSYS
    if rename is not None:
        c_path = ctypes.c_char_p
        rename.argtypes = (ctypes.c_int, c_path, ctypes.c_int, c_path, ctypes.c_uint)
        if rename(_AT_FDCWD, os.fsencode(src), _AT_FDCWD, os.fsencode(dst), _RENAME_NOREPLACE) == 0:
            return
        code = ctypes.get_errno()
    raise OSError(code, os.strerror(code), str(src), None, str(dst))


def _stamp(path: Path) -> tuple[int, int] | None:
    """Size and mtime (ns) of ``path`` itself, None if missing. No inode number: some network
    and FUSE folders give each name of one file its own."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return None
    return st.st_size, st.st_mtime_ns


def _create(dst: Path, mode: int) -> tuple[int, Path]:
    """A new, empty file for the copy to ``dst``: its descriptor and name (see ``_BESIDE``)."""
    if _BESIDE:  # the name atomic_path gives, so sweep_stale_tmp knows a leftover
        prefix = f"{dst.name}.{os.getpid()}.{cache.host_tag()}."
        fd, name = tempfile.mkstemp(dir=dst.parent, prefix=prefix, suffix=".tmp")
        return fd, Path(name)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    return os.open(dst, flags, mode), dst


def _copy_new(src: Path, dst: Path) -> None:
    """Copy ``src`` to ``dst``, created here or not at all, flushed to disk. On failure only
    the file created here is removed."""
    st = src.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise OSError(errno.EINVAL, "Cannot copy a link or folder to move it", str(src))
    times = st.st_atime_ns, st.st_mtime_ns
    made = out = None
    try:
        fd, out = _create(dst, stat.S_IMODE(st.st_mode) & 0o777 | stat.S_IWUSR)
        made = os.fstat(fd)  # before src is opened: removed again if that fails
        with os.fdopen(fd, "wb") as f, src.open("rb") as fin:
            shutil.copyfileobj(fin, f, 1 << 20)
        if os.utime not in os.supports_fd:  # Windows: closed, as it sets the time on close
            os.utime(out, ns=times)
        try:  # from here only through the file itself, never its name
            fd = os.open(out, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
        except OSError as err:  # a folder, a link, nothing or another's file there now
            if err.errno not in (errno.EISDIR, errno.ELOOP, errno.ENOENT) and _same(made, out):
                raise
            raise FileExistsError(errno.EEXIST, "Replaced while it was copied", str(out)) from err
        with os.fdopen(fd, "r+b") as f:
            if not os.path.samestat(made, os.fstat(f.fileno())):
                raise FileExistsError(errno.EEXIST, "Replaced while it was copied", str(out))
            if os.utime in os.supports_fd:
                os.utime(f.fileno(), ns=times)
            os.fsync(f.fileno())
            now = os.fstat(f.fileno())
        if _stamp(src) != (st.st_size, st.st_mtime_ns):
            raise OSError(errno.EBUSY, "Changed while it was moved", str(src))
        if (now.st_size, now.st_mtime_ns) != (st.st_size, st.st_mtime_ns):
            raise OSError(errno.EIO, "The copy has not the same size and time", str(dst))
        if not os.path.samestat(made, out.lstat()):  # replaced since it was reopened
            raise FileExistsError(errno.EEXIST, "Replaced while it was copied", str(out))
        if out != dst:
            cache.retry_locked(partial(_rename_new, out, dst), out, "move")
    except BaseException:
        with suppress(OSError):
            if made is not None and out is not None and os.path.samestat(made, out.lstat()):
                _discard(out)
        raise


def _same(made: os.stat_result, path: Path) -> bool:
    """Whether ``path`` is still the file ``made`` (False if nothing is there)."""
    try:
        return os.path.samestat(made, path.lstat())
    except FileNotFoundError:
        return False


def _remove_old(src: Path, dst: Path) -> None:
    """Remove ``src``, linked or copied to ``dst``, while both have the same size and time;
    take ``dst`` back if that fails."""

    def remove() -> None:
        if _stamp(src) == _stamp(dst):  # else someone put another file there: it stays
            src.unlink(missing_ok=True)

    try:
        cache._fsync_dir(dst.parent)  # a crash must not lose the new name after the old one
        cache.retry_locked(remove, src, "move")
    except BaseException:
        with suppress(OSError):
            # Ctrl+C can come right after the old name went: dst is the only one then
            if (stamp := _stamp(src)) is not None and stamp == _stamp(dst):
                _discard(dst)
        raise


def _discard(path: Path) -> None:
    try:
        cache.retry_locked(partial(path.unlink, missing_ok=True), path, "delete")
    except OSError as err:
        logger.warning("Could not remove %s (%s); the original is still there too", path, err)
