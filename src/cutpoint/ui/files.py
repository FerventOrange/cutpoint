"""Reading and writing a project's files for ``cutpoint ui``."""

from __future__ import annotations

import contextlib
import json
import os
import stat
from pathlib import Path
from typing import Any, overload

from cutpoint import cache, projectdelete, runstate
from cutpoint.projectfiles import HIGHLIGHTS, check_candidates
from cutpoint.ui.common import ANALYSIS_FILE, MARKER_KEY, MAX_KEPT_NAMES, META_FILE, UI_DIR, bad
from cutpoint.utils import file_stamp


def read_meta(p: Path) -> dict[str, Any]:
    meta = _load(p, f"{UI_DIR}/meta.json")
    return meta if isinstance(meta, dict) else {}


def partly_deleted(p: Path) -> dict[str, Any] | None:
    """The marker a delete that had to keep something of Cutpoint's left in ``p``'s own
    ``ui/meta.json`` (:func:`cutpoint.projectdelete._write_marker`), for display only:
    ``{"at": str | None, "kept": [str, ...], "kept_total": int}``, ``kept`` cut at
    :data:`MAX_KEPT_NAMES` (as the delete reply cuts its ``kept_names``) and ``kept_total`` the
    count of its text lines. None when the file has no marker, and when ``highlights.json`` is a
    plain file in ``p`` whose stamp (:func:`cutpoint.projectdelete.highlights_stamp`) is not the
    one the marker recorded for the ``highlights.json`` the delete could not remove (or the
    marker has none, or one of another shape): an analysis written since makes it a normal
    project again. Any other
    shape reads as a marker with what of it is text. Never raises; nothing decides a file
    operation from it."""
    try:
        meta = _load(p, META_FILE)  # None when a link takes it outside the folder
    except (ValueError, RecursionError):  # a JSON nested too deep
        return None
    mark = meta.get(MARKER_KEY) if isinstance(meta, dict) else None
    if mark is None:
        return None
    mark = mark if isinstance(mark, dict) else {}
    try:
        plain = stat.S_ISREG(os.lstat(p / HIGHLIGHTS).st_mode)
    except OSError:
        plain = False  # not there (or not readable): the marker decides
    if plain and projectdelete.highlights_stamp(p) != _stamp(mark.get("highlights")):
        return None  # a new analysis; the one the delete could not remove has the marker's stamp
    kept = mark.get("kept")
    lines = [x for x in kept if isinstance(x, str)] if isinstance(kept, list) else []
    at = mark.get("at")
    return {
        "at": at if isinstance(at, str) else None,
        "kept": lines[:MAX_KEPT_NAMES],
        "kept_total": len(lines),
    }


def _stamp(value: object) -> dict[str, int] | None:
    """A marker's ``highlights`` stamp (``{"size", "mtime_ns"}``, both ints, not bools) as
    :func:`cutpoint.projectdelete.highlights_stamp` gives it; None for any other shape."""
    if not isinstance(value, dict):
        return None
    got = {k: value.get(k) for k in ("size", "mtime_ns")}
    if any(type(v) is not int for v in got.values()):
        return None
    return got  # type: ignore[return-value]


def picked_inputs(meta: dict[str, Any]) -> list[str]:
    """The files and folders a UI project was made from (``analyze``'s inputs), else []. One
    input is ``source``; several are ``inputs`` too, ``source`` being the first."""
    inputs = meta.get("inputs")
    if isinstance(inputs, list) and inputs and all(isinstance(x, str) and x for x in inputs):
        return list(inputs)
    return [str(meta["source"])] if meta.get("source") else []


def picked_filters(meta: dict[str, Any]) -> tuple[list[str], bool]:
    """``(analyze --exclude patterns, --recursive)`` a UI project was made with."""
    ex = meta.get("exclude")
    globs = [g for g in ex if isinstance(g, str)] if isinstance(ex, list) else []
    return globs, meta.get("recursive") is True


def _inside(p: Path, name: str) -> bool:
    """``p / name`` still lies inside ``p`` once symlinks and junctions are resolved."""
    try:
        return (p / name).resolve().is_relative_to(p.resolve())
    except OSError:  # unreadable path; a symlink loop resolves in place (3.13) and fails on read
        return False


def _load(p: Path, name: str) -> Any | None:
    """The project file ``p / name`` as JSON; None (as if missing) when a link takes it outside."""
    try:
        return cache.load_json(p / name) if _inside(p, name) else None
    except RecursionError:  # nested too deep to parse: as a file that is not valid JSON
        return None


def _highlights(p: Path) -> dict[str, Any] | None:
    """The project's ``highlights.json``; None when missing, outside or not an object, or when
    a candidate is not an object (as for a file that is not valid JSON: analyze rewrites it)."""
    return highlights_of(p, highlights_bytes(p))


def highlights_bytes(p: Path) -> bytes | None:
    """The bytes of the project's ``highlights.json`` (from a hold when it has them, as
    :func:`_load` reads it); None when missing, unreadable or a link takes it outside."""
    return cache.load_bytes(p / HIGHLIGHTS) if _inside(p, HIGHLIGHTS) else None


def highlights_of(p: Path, raw: bytes | None) -> dict[str, Any] | None:
    """:func:`_highlights` of the bytes ``raw`` of ``p``'s ``highlights.json`` read already
    (:func:`highlights_bytes`)."""
    try:
        hl = None if raw is None else json.loads(raw.decode("utf-8-sig"))
        check_candidates(hl, p / HIGHLIGHTS)
    except (ValueError, RecursionError):  # not JSON or UTF-8, nested too deep, or a bad candidate
        return None
    return hl if isinstance(hl, dict) else None


def highlights_version(p: Path) -> str | None:
    """What changes whenever the project's ``highlights.json`` is rewritten or replaced (its
    mtime in ns, size and file id), for the page's status poll; None when missing, unreadable
    or a link takes it outside."""
    stamp = file_stamp(p / HIGHLIGHTS) if _inside(p, HIGHLIGHTS) else None
    return None if stamp is None else "-".join(str(n) for n in stamp)


def _read_locked(file: Path) -> Any:
    """:func:`cache.read_json` that raises a lock's PermissionError as is, so
    :func:`cache.retry_locked` waits it out."""
    try:
        return cache.read_json(file)
    except ValueError as err:
        if isinstance(err.__cause__, PermissionError):
            raise err.__cause__ from None
        raise


def _own(p: Path, name: str) -> Path:
    """``p / name`` to write, else 409 when a symlink or junction takes it outside the project."""
    if not _inside(p, name):
        raise bad(f"{name} resolves outside the project folder; remove the link", 409)
    return p / name


def _ui_folder(p: Path, sub: str = "", made: list[Path] | None = None) -> None:
    """Create ``p/ui`` (and ``p/ui/<sub>``) if missing; 409 when one is a file or a dangling link
    (never followed). The levels created here are added to ``made``, deepest first."""
    for name in (UI_DIR, f"{UI_DIR}/{sub}") if sub else (UI_DIR,):
        _own(p, name)
        folder = p / name
        try:
            try:
                folder.mkdir()
            except FileNotFoundError:
                if name == UI_DIR or folder.parent.exists():
                    raise
                # ui went after the check above (a failed proxy build removes it while empty):
                # make it again, not the project folder
                folder.parent.mkdir(exist_ok=True)
                folder.mkdir()
        except OSError as err:
            if folder.is_dir():  # already there (as mkdir(exist_ok=True))
                continue
            if isinstance(err, (FileExistsError, NotADirectoryError)):
                raise bad(f"{p.name}/{name} is not a folder; remove or rename it", 409) from None
            raise
        if made is not None:
            made.insert(0, folder)


def _is_project(d: Path) -> bool:
    """``d`` holds UI metadata or an analysis of its own (not one a link points to), or the
    ``progress.json`` of a first analysis that stopped before writing one (#109; one of a run
    that finished has nothing to show or resume)."""
    if any((d / n).is_file() and _inside(d, n) for n in (f"{UI_DIR}/meta.json", HIGHLIGHTS)):
        return True
    rec = runstate.read(d) if _inside(d, runstate.FILE) else None
    return rec is not None and rec.get("status") != "done"


def _values(argv: list[str], flag: str) -> list[str]:
    """The tokens a command line gives ``flag``: after it, up to the next option, or the one
    value of ``flag=value`` (as argparse reads both; a repeated flag: its last)."""
    for i, t in reversed(list(enumerate(argv))):
        if t == flag:
            rest = argv[i + 1 :]
            return rest[: next((j for j, r in enumerate(rest) if r.startswith("-")), len(rest))]
        if t.startswith(f"{flag}="):
            return [t[len(flag) + 1 :]]
    return []


@overload
def _typed_path(x: str) -> str: ...
@overload
def _typed_path(x: Any) -> Any: ...
def _typed_path(x: Any) -> Any:
    """A source as typed or pasted: without surrounding blanks (a CRLF line's ``\\r`` too) and
    one pair of surrounding double quotes (Windows' Copy as path), then a leading ``~`` as
    :func:`os.path.expanduser` reads it on this OS (left as typed when it cannot)."""
    if isinstance(x, str):
        x = x.strip()
        if len(x) > 1 and x[0] == x[-1] == '"':
            x = x[1:-1]
        if x.startswith("~"):
            # a NUL or an unencodable ~user is the callers' error; unlike Path's, a missing
            # home folder leaves the path as typed
            with contextlib.suppress(ValueError):
                x = os.path.expanduser(x)  # noqa: PTH111
    return x


def save_analysis_options(p: Path, skip: list[str], detect_all: bool) -> None:
    """Remember what the analysis just written does not record, with its ``created`` stamp: its
    ``--skip`` and (``detect_all``) a ``--vision-detect-all`` its ``--no-vision-detect`` left out."""
    hl = _highlights(p) or {}
    cache.save_json(
        _own(p, ANALYSIS_FILE),
        {
            "skip": skip,
            **({"vision_detect_all": True} if detect_all else {}),
            "created": hl.get("created"),
        },
        remake=True,
    )
