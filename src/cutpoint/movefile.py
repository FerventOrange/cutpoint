"""Move a file to a free name, never onto another file (:func:`move_new`)."""

from __future__ import annotations

import ctypes
import errno
import logging
import os
import shutil
import stat
import sys
from contextlib import suppress
from functools import partial
from pathlib import Path

from cutpoint import cache

logger = logging.getLogger(__name__)

_AT_FDCWD = -100
_RENAME_NOREPLACE = 1  # Linux
_RENAME_EXCL = 4  # macOS

# the system or this file system has no refusing rename, or src and dst are on two disks
_NO_RENAME = {errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV}

_Stamp = tuple[int, int]


def move_new(src: Path, dst: Path) -> None:
    """Move the file ``src`` to ``dst``, a name nothing has yet; size and mtime (ns) stay.

    The file system itself refuses a taken name (a file, a folder, a link, also a dangling one,
    or what it takes for the same name), so nothing can slip in after a check. Tried in order: a
    rename that refuses, a hard link, an exclusively created copy; after the last two the old
    name is removed.

    A link is moved itself, not its target; the copy refuses one, as it would read the target.

    On any error ``src`` is still there and ``dst`` is not this file: a link or copy is taken
    back if the old name cannot be removed (if that fails too, both stay, with a WARNING). A
    crash or Ctrl+C can leave the file under both names, or come when the move is done; a crash
    can also leave a partial copy at ``dst``.
    A file someone else puts at ``src`` meanwhile stays there.

    Raises:
        FileExistsError: If ``dst`` is taken; both stay as they were.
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
        stamp = _copy_new(src, dst)
    else:
        stamp = _stamp(dst)
    _remove_old(src, dst, stamp)


def _rename_new(src: Path, dst: Path) -> None:
    """Rename in one step that fails if ``dst`` is taken.

    Raises:
        OSError: With an errno of ``_NO_RENAME`` where that is not possible.
    """
    if sys.platform == "win32":
        os.rename(src, dst)  # noqa: PTH104 - refuses a taken name on Windows
        return
    libc = ctypes.CDLL(None, use_errno=True)
    old, new = os.fsencode(src), os.fsencode(dst)
    path, number = ctypes.c_char_p, ctypes.c_int
    if sys.platform == "darwin":
        rename = getattr(libc, "renamex_np", None)
        types, args = (path, path, ctypes.c_uint), (old, new, _RENAME_EXCL)
    else:
        rename = getattr(libc, "renameat2", None)
        types = (number, path, number, path, ctypes.c_uint)
        args = (_AT_FDCWD, old, _AT_FDCWD, new, _RENAME_NOREPLACE)
    code = errno.ENOSYS
    if rename is not None:
        rename.argtypes = types
        if rename(*args) == 0:
            return
        code = ctypes.get_errno()
    raise OSError(code, os.strerror(code), str(src), None, str(dst))


def _stamp(path: Path) -> _Stamp | None:
    """Size and mtime (ns) of ``path`` itself, None if missing. No inode number: some network
    and FUSE folders give each name of one file its own."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return None
    return st.st_size, st.st_mtime_ns


def _copy_new(src: Path, dst: Path) -> _Stamp:
    """Copy ``src`` to ``dst``, created here or not at all, flushed to disk; the
    :func:`_stamp` of both. On failure only the file created here is removed."""
    st = src.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise OSError(errno.EINVAL, "Cannot copy a link or folder to move it", str(src))
    stamp = st.st_size, st.st_mtime_ns
    mode = stat.S_IMODE(st.st_mode) & 0o777 | stat.S_IWUSR
    made = None
    try:
        with (
            src.open("rb") as fin,
            open(dst, "xb", opener=lambda p, flags: os.open(p, flags, mode)) as out,
        ):
            made = os.fstat(out.fileno())
            shutil.copyfileobj(fin, out, 1 << 20)
        os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))  # closed: Windows sets it on close
        with dst.open("r+b") as out:
            os.fsync(out.fileno())
        if _stamp(src) != stamp:
            raise OSError(errno.EBUSY, "Changed while it was moved", str(src))
        if _stamp(dst) != stamp:
            raise OSError(errno.EIO, "The copy has not the same size and time", str(dst))
    except BaseException:
        with suppress(OSError):
            if made is not None and os.path.samestat(made, dst.lstat()):
                _discard(dst)
        raise
    return stamp


def _remove_old(src: Path, dst: Path, stamp: _Stamp | None) -> None:
    """Remove ``src``, linked or copied to ``dst``, while it still has the size and time
    ``stamp``; take ``dst`` back if that fails."""

    def remove() -> None:
        if _stamp(src) == stamp:  # else someone put another file there: it stays
            src.unlink(missing_ok=True)

    try:
        cache._fsync_dir(dst.parent)  # a crash must not lose the new name after the old one
        cache.retry_locked(remove, src, "move")
    except BaseException:
        with suppress(OSError):
            # Ctrl+C can come right after the old name went: dst is the only one then
            if stamp is not None and _stamp(src) == _stamp(dst) == stamp:
                _discard(dst)
        raise


def _discard(dst: Path) -> None:
    try:
        cache.retry_locked(partial(dst.unlink, missing_ok=True), dst, "delete")
    except OSError as err:
        logger.warning("Could not remove %s (%s); the original is still there too", dst, err)
