"""The one ffmpeg build Cutpoint is tested with: where it comes from, its install and its check.

``cutpoint setup --only ffmpeg`` downloads the build of this system (:data:`BUILDS`, the ones CI
runs the tests with) into ``<tools>/ffmpeg/<build>/``; :func:`cutpoint.ffmpeg_utils.find_tool`
looks there before ``PATH``. Another ffmpeg is used too, with one warning per command
(:func:`arm`). A build is recognised by the version it prints, not by its folder, so a copy on
``PATH`` counts as tested. (The Docker image installs it with ``cutpoint setup --only ffmpeg`` too, into its
``CUTPOINT_TOOLS_DIR``.) There is no tested build for macOS and the other systems not in :data:`BUILDS`:
the installers use the package manager's ffmpeg there.

To change a build: see "Changing the ffmpeg build" in CONTRIBUTING.md.
"""

from __future__ import annotations

import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import uuid
import zipfile
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path, PurePosixPath
from typing import IO, Any

from cutpoint import folders, jsonout, paths, state
from cutpoint.cache import retry_locked
from cutpoint.errors import DownloadError, FFmpegNotFoundError

logger = logging.getLogger(__name__)

TOOLS = ("ffmpeg", "ffprobe")
SETUP_COMMAND = "cutpoint setup --only ffmpeg"
NOT_TESTED = "ffmpeg_not_tested"  # the --json warning code
MARKER = ".cutpoint-ffmpeg-build"  # in each build folder Cutpoint made; holds the build's version
# The temporary folders this module makes in root(): ``_unpack_into``'s and ``_remove_others``'s.
_OUR_TEMP = re.compile(r"\.(?:.+\.)?[0-9a-f]{32}\.tmp")


@dataclass(frozen=True)
class Build:
    """A pinned ffmpeg archive. ``version``: what ``ffmpeg -version`` prints after "version"."""

    version: str
    url: str
    size: int
    sha256: str

    @property
    def archive(self) -> str:
        return self.url.rpartition("/")[2]

    @property
    def name(self) -> str:
        """The archive's name without its suffix: the folder it is installed in."""
        return self.archive.removesuffix(".zip").removesuffix(".tar.xz")


BUILDS: dict[tuple[str, str], Build] = {
    # gyan.dev full build; "shared": the programs use the DLLs beside them
    ("win32", "x64"): Build(
        version="9.0.2-full_build-www.gyan.dev",
        url="https://github.com/GyanD/codexffmpeg/releases/download/9.0.2/"
        "ffmpeg-9.0.2-full_build-shared.zip",
        size=99899672,
        sha256="8d31e162f1616e37aab3fa2db991b97e1b8dbeb1c8465fd81a81be16ff91b328",
    ),
    # BtbN static GPL builds. BtbN deletes its daily builds after a while (the last one of a month
    # stays longer), so the x64 one is mirrored in this repo's release ffmpeg-n9.0.2.
    ("linux", "x64"): Build(
        version="n9.0.2-48-gd4070a14ce-20261108",
        url="https://github.com/FerventOrange/cutpoint/releases/download/ffmpeg-n9.0.2/"
        "ffmpeg-n9.0.2-48-gd4070a14ce-linux64-gpl-9.0.tar.xz",
        size=152704556,
        sha256="bf5e935a51afb65ddd14bf67104361508bcc7c77026a66d7e193a05a56ab8d77",
    ),
    ("linux", "arm64"): Build(
        version="n9.0.2-39-g7adfbe40dc-20261031",
        url="https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-10-31-12-59/"
        "ffmpeg-n9.0.2-39-g7adfbe40dc-linuxarm64-gpl-9.0.tar.xz",
        size=128664064,
        sha256="6cad88ae5bcec356cfc5d7979a036cc4007128201928a0cf243df3db483276cc",
    ),
}
_MACHINES = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}


def build_for_here() -> Build | None:
    """The tested build of this system, None when there is none (macOS, other processors)."""
    return BUILDS.get((sys.platform, _MACHINES.get(platform.machine().lower(), "")))


def root() -> Path:
    """The folder of the installed builds: ``<tools>/ffmpeg``."""
    return paths.tools_dir() / "ffmpeg"


def _exe(folder: Path, name: str) -> Path:
    return folder / "bin" / (f"{name}.exe" if sys.platform == "win32" else name)


def programs() -> list[Path]:
    """Where the tested ffmpeg and ffprobe are once installed (``[]`` without a build)."""
    build = build_for_here()
    return [_exe(root() / build.name, name) for name in TOOLS] if build else []


def installed_tool(name: str) -> Path | None:
    """The installed tested ``name``, None unless both programs are there."""
    found = programs()
    if not found or not all(p.is_file() for p in found):
        return None
    return found[TOOLS.index(name)]


@state.register_cache
@cache
def version_of(exe: str) -> str | None:
    """The version ``exe -version`` prints (``9.0.2-full_build-www.gyan.dev``, ``6.1.1-3ubuntu5``);
    None when it does not run or prints something else."""
    try:
        proc = subprocess.run(
            [exe, "-version"],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.match(r"ff(?:mpeg|probe) version (\S+)", proc.stdout)
    return found[1] if found and proc.returncode == 0 else None


# ---------- which ffmpeg this run uses ----------


def _source(name: str, exe: str) -> str:
    from cutpoint.ffmpeg_utils import _on_path  # noqa: PLC0415 - imports this module

    if paths.env(name.upper()):
        return "env"
    if Path(exe).is_relative_to(root()):
        return "cutpoint"
    return "path" if _on_path(name) == exe else "folder"


def status() -> dict[str, Any]:
    """The ffmpeg and ffprobe Cutpoint uses, for ``cutpoint capabilities``.

    ``status``: ``tested``, ``other`` or ``none_for_this_system``; ``source`` (of ffmpeg):
    ``env`` (``CUTPOINT_FFMPEG``), ``cutpoint`` (its own folder), ``path`` or ``folder`` (a usual
    Windows folder); ``path``, ``version``, ``ffprobe_path``, ``ffprobe_version``; ``expected``:
    the tested version, ``command``: what installs it (None when tested or there is no build).

    Raises:
        FFmpegNotFoundError: If either program is missing.
    """
    from cutpoint.ffmpeg_utils import find_tool  # noqa: PLC0415 - imports this module

    ffmpeg, ffprobe = (find_tool(name) for name in TOOLS)
    versions = [version_of(ffmpeg), version_of(ffprobe)]
    build = build_for_here()
    kind = "none_for_this_system"
    if build:
        kind = "tested" if versions == [build.version] * 2 else "other"
    return {
        "status": kind,
        "source": _source("ffmpeg", ffmpeg),
        "path": ffmpeg,
        "version": versions[0],
        "ffprobe_path": ffprobe,
        "ffprobe_version": versions[1],
        "expected": build.version if build else None,
        "command": SETUP_COMMAND if kind == "other" else None,
    }


def describe(info: dict[str, Any]) -> str:
    """``ffmpeg <version> (<path>)`` of a :func:`status`; names ffprobe too when it is from
    another build."""
    text = f"ffmpeg {info['version'] or 'of an unknown version'} ({info['path']})"
    if info["ffprobe_version"] != info["version"]:
        other = info["ffprobe_version"] or "of an unknown version"
        text += f" with ffprobe {other} ({info['ffprobe_path']})"
    return text


def how_to_fix(info: dict[str, Any]) -> str:
    """What to do about a :func:`status` that is ``other``."""
    chosen = [f"CUTPOINT_{n.upper()}" for n in TOOLS if paths.env(n.upper())]
    if chosen:
        them = "them" if len(chosen) > 1 else "it"
        return (
            f"{' and '.join(chosen)} chose it, at your own risk. For the tested one, unset {them}"
            f" and run: {info['command']}"
        )
    return f"To get the tested one: {info['command']}"


_arm_lock = threading.Lock()
_armed = False


def arm() -> None:
    """Make the next :func:`used` check the build: the CLI calls it once per command, so a
    command that never runs ffmpeg says nothing."""
    global _armed
    with _arm_lock:
        _armed = True


def used(exe: str) -> None:
    """``find_tool`` found ``exe``: after :func:`arm`, warn once when ffmpeg and ffprobe are not
    the tested build (INFO where there is none)."""
    global _armed
    with _arm_lock:
        check, _armed = _armed, False
    if not check:
        return
    if all(not paths.env(n.upper()) and installed_tool(n) for n in TOOLS):
        return  # the installed build was checked when it was installed
    try:
        info = status()
    except FFmpegNotFoundError:  # the other program is missing: its own lookup says so
        return
    if info["status"] == "none_for_this_system":
        logger.info("Using %s; there is no tested ffmpeg build for this system", describe(info))
    elif info["status"] == "other":
        jsonout.log_warn(
            NOT_TESTED,
            f"Using {describe(info)}, not the build Cutpoint is tested with "
            f"({info['expected']}); results can differ. {how_to_fix(info)}",
            logger=logger,
        )


# ---------- install ----------


def install() -> None:
    """Download the tested build into Cutpoint's folder, unless it is there and runs.

    An archive already in :func:`root` (put there by hand, for a computer without internet) is
    used when its SHA256 matches. The new build appears under its name only once both programs
    ran, so a stopped install leaves nothing half done. Other builds Cutpoint made there are
    removed; folders it did not make are left alone.

    Raises:
        DownloadError: The archive could not be downloaded or is not the pinned one, or its
            programs do not run here.
        FolderBusyError: Another ``cutpoint setup`` is installing it.
    """
    from cutpoint.events.setup import download  # noqa: PLC0415 - events.setup imports this module

    build = build_for_here()
    if build is None:
        logger.info(
            "There is no tested ffmpeg build for this system (%s %s): install ffmpeg 6.1 or newer "
            "yourself (macOS: brew install ffmpeg)",
            sys.platform,
            platform.machine(),
        )
        return
    home = root()
    dst = home / build.name
    home.mkdir(parents=True, exist_ok=True)
    with folders.swap_lock(dst):
        if _runs(dst, build):
            logger.info("have ffmpeg %s", build.version)
        else:
            archive = home / build.archive
            try:
                download(build.url, archive, build.size, build.sha256)
            except (OSError, DownloadError) as err:
                raise DownloadError(
                    f"Could not download ffmpeg: {err}. Run it again to continue, or download "
                    f"{build.url} yourself, put it in {home} and run: {SETUP_COMMAND}"
                ) from err
            _unpack_into(archive, dst, build)
            archive.unlink(missing_ok=True)
            logger.info("ffmpeg %s -> %s", build.version, dst)
        _remove_others(home, dst)


def _runs(folder: Path, build: Build) -> bool:
    """Whether both programs in ``folder`` run and are ``build``."""
    version_of.cache_clear()  # the files may have changed since
    return all(version_of(str(_exe(folder, name))) == build.version for name in TOOLS)


def _unpack_into(archive: Path, dst: Path, build: Build) -> None:
    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.tmp")
    try:
        logger.info("unpacking %s", archive.name)
        (tmp / "bin").mkdir(parents=True)
        (tmp / MARKER).write_text(build.version + "\n", encoding="utf-8")
        for name, src in _members(archive):
            out = tmp / name
            with out.open("wb") as fh:
                shutil.copyfileobj(src, fh, 1 << 20)
            if out.parent != tmp:
                out.chmod(0o755)
        if not _runs(tmp, build):
            raise DownloadError(
                f"The ffmpeg of {archive.name} does not run on this computer as version "
                f"{build.version}. Cutpoint can use another ffmpeg (6.1 or newer) from PATH"
            )
        if dst.exists():  # incomplete or changed
            if not _ours(dst):
                raise DownloadError(
                    f"{dst} is not a folder Cutpoint made, so it is left as it is. Move or "
                    f"rename it, then run: {SETUP_COMMAND}"
                )
            # Renamed first: a delete stopped by a locked file would leave the folder without
            # its marker, and a failed rename leaves it whole. _remove_others removes leftovers.
            gone = dst.with_name(f".{uuid.uuid4().hex}.tmp")
            retry_locked(partial(os.replace, dst, gone), dst, "replace")
            shutil.rmtree(gone, ignore_errors=True)
        retry_locked(partial(os.replace, tmp, dst), dst, "write")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _wanted(member: str) -> str | None:
    """Where the archive member ``<top>/bin/<file>`` or ``<top>/LICENSE*`` goes, else None. Only
    these two shapes, so no member can be written outside the folder."""
    match PurePosixPath(member).parts:
        case (_, "bin", file) if file != ".." and "\\" not in file and ":" not in file:
            return None if file.startswith("ffplay") else f"bin/{file}"
        case (_, "LICENSE" | "LICENSE.txt"):
            return "LICENSE"
    return None


def _members(archive: Path) -> Iterator[tuple[str, IO[bytes]]]:
    """``(name in the build's folder, open file)`` of each file of ``archive`` that is kept."""
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if not info.is_dir() and (name := _wanted(info.filename)):
                    with zf.open(info) as src:
                        yield name, src
        return
    with tarfile.open(archive, "r|*") as tf:
        for member in tf:
            if member.isfile() and (name := _wanted(member.name)):
                src = tf.extractfile(member)
                assert src is not None  # a regular file
                with src:
                    yield name, src


def _ours(folder: Path) -> bool:
    """Whether Cutpoint made ``folder``: a build folder holding :data:`MARKER`."""
    return not folder.is_symlink() and (folder / MARKER).is_file()


def _remove_others(home: Path, keep: Path) -> None:
    """Remove the other builds Cutpoint made in ``home`` and the temporary folders stopped installs
    left. Anything else there (a user's own ffmpeg, say) is left alone. One whose program is
    running is kept on Windows (its folder cannot be renamed)."""
    for old in home.iterdir():
        if old == keep or old.is_symlink() or not old.is_dir():
            continue
        if not (_ours(old) or _OUR_TEMP.fullmatch(old.name)):
            continue
        gone = home / f".{uuid.uuid4().hex}.tmp"
        with suppress(OSError):
            old.replace(gone)
            shutil.rmtree(gone)
            logger.info("removed the older %s", old.name)
