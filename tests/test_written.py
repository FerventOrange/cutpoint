"""The record of the files Cutpoint wrote (``.cutpoint-written.json``): a file is Cutpoint's only
while it matches its entry, and every failure leaves it looking like the user's."""

from __future__ import annotations

import json
import os
import threading
import unicodedata
from pathlib import Path

import pytest

from cutpoint import folders, written
from cutpoint.projectfiles import HIGHLIGHTS

_STAMP = {"size": 1, "mtime_ns": 2_000_000_000}


def _project(tmp_path: Path) -> Path:
    (tmp_path / HIGHLIGHTS).write_text("{}", encoding="utf-8")
    return tmp_path


def _owned(path: Path) -> bool:
    stamps = written.recorded(path.parent)
    key = written.path_key(path.name, path.parent)
    return key in stamps and folders.owns(folders.entry_stamp(path), stamps[key])


def _names(folder: Path) -> list[str]:
    data = json.loads((folder / written.RECORD).read_text(encoding="utf-8"))
    return [e["name"] for e in data["files"]]


def test_recorded_stamp_is_the_final_file_and_a_later_file_is_not_owned(tmp_path: Path) -> None:
    p = _project(tmp_path)
    out = p / "final.mp4"
    with written.recorded_output(out, by="assemble") as part:
        part.write_bytes(b"one")
    stamp = written.recorded(p)[written.path_key("final.mp4", p)]
    _kind, size, mtime_ns = folders.entry_stamp(out) or (0, 0, 0)
    assert stamp == {"size": size, "mtime_ns": mtime_ns}
    assert _owned(out)
    first = dict(stamp)
    written.save_recorded(out, b"second write", always=True)  # overwrite updates the entry
    assert _owned(out)
    assert written.recorded(p)[written.path_key("final.mp4", p)] != first
    out.unlink()
    out.write_bytes(b"the user's")  # dropped at the name after the write
    assert not _owned(out)


def test_crash_after_replace_before_record_leaves_the_file_not_owned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = _project(tmp_path)
    out = p / "final.mp4"
    written.save_recorded(out, b"old final")
    old = written.recorded(p)

    def crash(*_a: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(written, "record", crash)
    with pytest.raises(KeyboardInterrupt), written.recorded_output(out) as part:
        part.write_bytes(b"new")
    assert out.read_bytes() == b"new"
    assert written.recorded(p) == old
    assert not _owned(out)


def test_body_raising_leaves_neither_file_nor_entry(tmp_path: Path) -> None:
    p = _project(tmp_path)
    out = p / "final.mp4"
    with pytest.raises(RuntimeError), written.recorded_output(out) as part:
        part.write_bytes(b"half")
        raise RuntimeError("encoder failed")
    assert not out.exists()
    assert written.recorded(p) == {}
    assert sorted(c.name for c in p.iterdir()) == [HIGHLIGHTS]


ASIDE = ".cutpoint-written.unreadable.json"
UNREADABLE = pytest.mark.parametrize(
    "raw",
    [
        b"{not json",
        b'{"version": 1, "files": 3}',
        b'{"version": 0, "files": []}',
        b'{"version": 1, "files": ' + b"[" * 200_000 + b"]" * 200_000 + b"}",  # too deep
        json.dumps({"version": 1, "files": [{"name": "\ud800x", "stamp": _STAMP}]}).encode(),
        json.dumps({"version": 1, "files": [{"name": "a\0b", "stamp": _STAMP}]}).encode(),
        b'{"version": 1, "files": [{"name": "x.mp4"}, {"name": "a/b", "stamp": 1}]}',
    ],
    ids=[
        "bad-json",
        "no-list",
        "version-0",
        "deep",
        "surrogate-name",
        "nul-name",
        "no-valid-entry",
    ],
)


@UNREADABLE
def test_an_unreadable_record_is_kept_aside_and_a_new_one_started(
    tmp_path: Path, raw: bytes
) -> None:
    """Bug: the next export wrote a fresh record over one Cutpoint could not read (damaged, or
    with no valid entry). Now that record is renamed aside, byte for byte, and a new one holds
    this run's files only."""
    p = _project(tmp_path)
    (p / written.RECORD).write_bytes(raw)
    assert written.recorded(p) == {}
    out = p / "final.mp4"
    written.save_recorded(out, b"x")
    assert out.read_bytes() == b"x"
    assert (p / ASIDE).read_bytes() == raw
    assert _names(p) == ["final.mp4"] and _owned(out)
    assert sorted(c.name for c in p.iterdir()) == sorted(
        [ASIDE, written.RECORD, HIGHLIGHTS, "final.mp4"]
    )
    assert written.is_aside(ASIDE) and not written.is_aside(written.RECORD)


def test_a_second_unreadable_record_takes_the_next_name(tmp_path: Path) -> None:
    """A record kept aside is never written over: the next one takes ``-2``, then ``-3``."""
    p = _project(tmp_path)
    (p / written.RECORD).write_bytes(b"{first")
    written.save_recorded(p / "final.mp4", b"x")
    (p / written.RECORD).write_bytes(b"{second")
    written.save_recorded(p / "final.srt", b"1")
    (p / written.RECORD).write_bytes(b"{third")
    written.save_recorded(p / "final.otio", b"t")
    assert (p / ASIDE).read_bytes() == b"{first"
    assert (p / ".cutpoint-written.unreadable-2.json").read_bytes() == b"{second"
    assert (p / ".cutpoint-written.unreadable-3.json").read_bytes() == b"{third"
    assert _names(p) == ["final.otio"]


def test_a_newer_record_stays_in_place_and_nothing_is_recorded(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A newer version's record stays where that version looks for it, byte for byte: no file
    aside, no new record, one WARNING for the run's files (a later delete keeps them)."""
    p = _project(tmp_path)
    raw = b'{"version": 2, "files": [{"name": "final.mp4", "stamp": {"size": 1, "mtime_ns": 2}}]}'
    (p / written.RECORD).write_bytes(raw)
    with caplog.at_level("INFO", logger="cutpoint.written"):
        for name in ("final.mp4", "final.srt"):
            written.save_recorded(p / name, b"x")
    assert (p / written.RECORD).read_bytes() == raw
    assert sorted(c.name for c in p.iterdir()) == sorted(
        [written.RECORD, HIGHLIGHTS, "final.mp4", "final.srt"]
    )
    assert not _owned(p / "final.mp4") and not _owned(p / "final.srt")
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "written by a newer version of Cutpoint" in warnings[0]


@UNREADABLE
def test_an_unreadable_record_that_cannot_be_renamed_is_left_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, raw: bytes
) -> None:
    """Locked or read-only: nothing is written over it and nothing recorded, one WARNING for
    the run's files (a later delete keeps them, the safe side)."""
    p = _project(tmp_path)
    (p / written.RECORD).write_bytes(raw)

    def refuse(*_a: object) -> None:
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(written.os, "rename", refuse)
    monkeypatch.setattr(written.cache.time, "sleep", lambda _s: None)  # retry_locked's waits
    with caplog.at_level("INFO", logger="cutpoint.written"):
        for name in ("final.mp4", "final.srt"):
            written.save_recorded(p / name, b"x")
    assert (p / written.RECORD).read_bytes() == raw
    assert sorted(c.name for c in p.iterdir()) == sorted(
        [written.RECORD, HIGHLIGHTS, "final.mp4", "final.srt"]
    )
    assert not _owned(p / "final.mp4") and not _owned(p / "final.srt")
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "could not be renamed aside" in warnings[0].getMessage()


@pytest.mark.parametrize("error", [OSError(28, "No space left on device"), KeyboardInterrupt()])
def test_a_record_kept_aside_goes_back_when_the_new_one_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    """The rename aside worked, the new record did not: the old one is renamed back, so the
    folder never has an aside file and no record (a ``360 qa`` folder would then read as an
    older version's and lose its sheets)."""
    p = _project(tmp_path)
    (p / written.RECORD).write_bytes(b"{damaged")
    real = written.cache.save_bytes

    def fail(path: Path, *a: object, **k: object) -> None:
        if path.name == written.RECORD:
            raise error
        real(path, *a, **k)

    monkeypatch.setattr(written.cache, "save_bytes", fail)
    if isinstance(error, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            written.save_recorded(p / "final.mp4", b"x")
    else:
        written.save_recorded(p / "final.mp4", b"x")
    assert (p / written.RECORD).read_bytes() == b"{damaged"
    assert sorted(c.name for c in p.iterdir()) == sorted([written.RECORD, HIGHLIGHTS, "final.mp4"])
    assert not _owned(p / "final.mp4")


def test_an_interrupt_right_after_the_rename_aside_puts_the_record_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl+C in the first call after the rename aside, before the new record is written: the
    old record is back under its name, byte for byte, and no file is left aside."""
    p = _project(tmp_path)
    (p / written.RECORD).write_bytes(b"{damaged")
    real = written._key
    calls = {"n": 0}

    def interrupt_once(name: str, folder: Path) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            assert (p / ASIDE).is_file()  # called after the rename aside
            raise KeyboardInterrupt
        return real(name, folder)

    monkeypatch.setattr(written, "_key", interrupt_once)
    with pytest.raises(KeyboardInterrupt):
        written.save_recorded(p / "final.mp4", b"x")
    assert (p / written.RECORD).read_bytes() == b"{damaged"
    assert sorted(c.name for c in p.iterdir()) == sorted([written.RECORD, HIGHLIGHTS, "final.mp4"])


def test_a_failed_rename_back_is_warned_of(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    p = _project(tmp_path)
    (p / written.RECORD).write_bytes(b"{damaged")
    real = os.rename

    def first_only(src: object, dst: object) -> None:
        if Path(str(dst)).name == written.RECORD:
            raise PermissionError(13, "Access is denied")
        real(src, dst)

    def fail(*_a: object, **_k: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(written.os, "rename", first_only)
    monkeypatch.setattr(written.cache.time, "sleep", lambda _s: None)
    monkeypatch.setattr(written.cache, "save_bytes", fail)
    with caplog.at_level("WARNING", logger="cutpoint.written"):
        written.save_recorded(p / "final.mp4", b"x")
    assert (p / ASIDE).read_bytes() == b"{damaged" and not (p / written.RECORD).exists()
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and ASIDE in warnings[0] and written.RECORD in warnings[0]


def test_a_valid_empty_record_is_not_kept_aside(tmp_path: Path) -> None:
    p = _project(tmp_path)
    (p / written.RECORD).write_bytes(b'{"version": 1, "files": []}')
    written.save_recorded(p / "final.mp4", b"x")
    assert _names(p) == ["final.mp4"] and _owned(p / "final.mp4")
    assert not any(written.is_aside(c.name) for c in p.iterdir())


def test_a_record_that_cannot_be_read_now_is_not_kept_aside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read that fails (Windows: another program holds it) is no sign of damage: the record
    stays as it is, under its name, and nothing is recorded."""
    p = _project(tmp_path)
    raw = b'{"version": 1, "files": [{"name": "a.mp4", "stamp": {"size": 1, "mtime_ns": 2}}]}'
    (p / written.RECORD).write_bytes(raw)
    real = Path.read_bytes

    def refuse(self: Path) -> bytes:
        if self.name == written.RECORD:
            raise PermissionError(13, "Access is denied", str(self))
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", refuse)
    written.save_recorded(p / "final.mp4", b"x")
    monkeypatch.undo()
    assert (p / written.RECORD).read_bytes() == raw
    assert not any(written.is_aside(c.name) for c in p.iterdir())
    assert not _owned(p / "final.mp4")


def test_a_readable_record_is_updated_in_place(tmp_path: Path) -> None:
    """No file aside, and the record is written as before: the plain JSON of its entries."""
    p = _project(tmp_path)
    written.save_recorded(p / "final.mp4", b"x", by="assemble")
    written.save_recorded(p / "final.srt", b"1", by="assemble")
    entries = [
        {"name": n, "stamp": written.recorded(p)[written.path_key(n, p)], "by": "assemble"}
        for n in ("final.mp4", "final.srt")
    ]
    expected = written.cache.json_bytes({"version": 1, "files": entries})
    assert (p / written.RECORD).read_bytes() == expected
    assert sorted(c.name for c in p.iterdir()) == sorted(
        [written.RECORD, HIGHLIGHTS, "final.mp4", "final.srt"]
    )


@pytest.mark.parametrize(("marker", "always", "recorded"), [
    (None, False, False),  # --out into a folder of the user's: nothing appears there
    (None, True, True),  # a _qa folder
    ("ui", False, True),
])  # fmt: skip
def test_record_only_in_a_project_or_always(
    tmp_path: Path, marker: str | None, always: bool, recorded: bool
) -> None:
    if marker:
        (tmp_path / marker).mkdir()
    written.save_recorded(tmp_path / "x.srt", b"1", always=always)
    assert (tmp_path / written.RECORD).exists() is recorded


def test_one_entry_per_name_and_stale_entries_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = _project(tmp_path)
    nfd = unicodedata.normalize("NFD", "café.mp4")
    written.save_recorded(p / nfd, b"a")
    written.save_recorded(p / "gone.srt", b"b")
    (p / "gone.srt").unlink()
    written.save_recorded(p / unicodedata.normalize("NFC", "café.mp4"), b"c")
    assert _names(p) == [unicodedata.normalize("NFC", "café.mp4")]
    monkeypatch.setattr(written, "path_key", lambda name, folder=None: name.lower())  # FAT
    written.save_recorded(p / "final.mp4", b"d")
    written.save_recorded(p / "Final.mp4", b"e")
    assert _names(p)[-1:] == ["Final.mp4"]
    assert "final.mp4" not in _names(p)


def test_an_entry_that_is_not_a_bare_name_is_ignored(tmp_path: Path) -> None:
    p = _project(tmp_path)
    (p / "sub").mkdir()
    inner = p / "sub" / "x.mp4"
    inner.write_bytes(b"x")
    stamp = folders.set_stamp(inner)
    (p / "ok.mp4").write_bytes(b"ok")
    ok = folders.set_stamp(p / "ok.mp4")
    files = [{"name": n, "stamp": stamp, "by": "?"} for n in ("sub/x.mp4", "../x.mp4", "..")]
    data = {"version": 1, "files": [*files, {"name": "ok.mp4", "stamp": ok}]}
    (p / written.RECORD).write_text(json.dumps(data), encoding="utf-8")
    assert written.recorded(p) == {written.path_key("ok.mp4", p): ok}


def test_an_entry_that_cannot_be_looked_at_is_dropped(tmp_path: Path) -> None:
    """A name too long for the disk (or invalid here) must not stop every later record."""
    p = _project(tmp_path)
    data = {"version": 1, "files": [{"name": "a" * 300, "stamp": _STAMP}]}
    (p / written.RECORD).write_text(json.dumps(data), encoding="utf-8")
    written.save_recorded(p / "final.mp4", b"x")
    assert _names(p) == ["final.mp4"]
    assert _owned(p / "final.mp4")


def test_two_threads_record_both_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = _project(tmp_path)
    monkeypatch.setattr(written, "LOCK_WAIT_S", 60.0)  # 8 flushed writes take turns
    go = threading.Barrier(8)
    errors: list[BaseException] = []

    def write(n: int) -> None:
        try:
            go.wait()
            written.save_recorded(p / f"final_{n}.mp4", b"%d" % n)
        except BaseException as err:  # noqa: BLE001 - reported by the assert below
            errors.append(err)

    threads = [threading.Thread(target=write, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert sorted(_names(p)) == sorted(f"final_{n}.mp4" for n in range(8))
    assert all(_owned(p / f"final_{n}.mp4") for n in range(8))
    assert sorted(c.name for c in p.iterdir()) == sorted(
        [HIGHLIGHTS, written.RECORD, *(f"final_{n}.mp4" for n in range(8))]
    )


def test_lock_held_elsewhere_records_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The documented outcome of a lock that stays busy: the file is written, not recorded."""
    p = _project(tmp_path)
    monkeypatch.setattr(written, "LOCK_WAIT_S", 0.2)
    with folders.swap_lock(p / written.RECORD):
        written.save_recorded(p / "final.mp4", b"x")
    assert (p / "final.mp4").read_bytes() == b"x"
    assert not (p / written.RECORD).exists()


@pytest.mark.parametrize("hook", ["record", "records_here"])
def test_file_replaced_after_the_rename_is_not_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    """The user's file put at the name right after the rename, of the same size: the check
    after the rename (``records_here``: before it) or the one under the lock (``record``)
    leaves it out of the record."""
    p = _project(tmp_path)
    out = p / "final.mp4"
    real = getattr(written, hook)

    def swap_then_real(*args: object, **kwargs: object) -> object:
        _kind, _size, mtime_ns = folders.entry_stamp(out) or (0, 0, 0)
        out.write_bytes(b"user")  # same size as Cutpoint's
        os.utime(out, ns=(mtime_ns, mtime_ns - 2_000_000_000))
        return real(*args, **kwargs)

    monkeypatch.setattr(written, hook, swap_then_real)
    with written.recorded_output(out) as part:
        part.write_bytes(b"ours")
    assert out.read_bytes() == b"user"
    assert not _owned(out)
    assert not (p / written.RECORD).exists() or "final.mp4" not in _names(p)


@pytest.mark.parametrize("kind", ["symlink", "folder"])
def test_record_that_is_not_a_plain_file_is_left_alone(tmp_path: Path, kind: str) -> None:
    p = _project(tmp_path)
    rec = p / written.RECORD
    users = tmp_path / "notes.json"
    users.write_bytes(b'{"mine": 1}')
    if kind == "folder":
        rec.mkdir()
    else:
        try:
            rec.symlink_to(users)
        except OSError:
            pytest.skip("symlinks are not supported here")
    out = p / "final.mp4"
    written.save_recorded(out, b"x")
    assert out.read_bytes() == b"x"
    assert not _owned(out)
    assert written.recorded(p) == {}
    assert users.read_bytes() == b'{"mine": 1}'
    assert rec.is_dir() if kind == "folder" else rec.is_symlink()


VALID_EMPTY = b'{"version": 1, "files": []}'
ONE_VALID = json.dumps(
    {
        "version": 1,
        "files": [
            {"name": "x.mp4"},
            {"name": "y.mp4", "stamp": {"size": 1, "mtime_ns": 2}},
            {"name": "../z.mp4", "stamp": {"size": 1, "mtime_ns": 2}},
        ],
    }
).encode()


@pytest.mark.parametrize(
    ("kind", "raw", "expected"),
    [
        ("file", VALID_EMPTY, True),  # no entry, still a record of this version
        # entries none of which is valid: damaged, not empty
        (
            "file",
            b'{"version": 1, "files": [{"name": "x.mp4"}, {"name": "a/b", "stamp": 1}]}',
            False,
        ),
        ("file", ONE_VALID, True),  # the invalid entries are ignored
        ("missing", b"", False),
        ("file", b'{"version": 1, "files": [', False),  # bad JSON
        ("file", b'{"version": 2, "files": []}', False),  # newer
        ("file", b'{"version": 0, "files": []}', False),
        ("file", b'{"version": 1, "files": {}}', False),  # files not a list
        ("link", VALID_EMPTY, False),  # never followed
        ("folder", b"", False),
        ("unreadable", VALID_EMPTY, False),
    ],
)
def test_readable_tells_a_valid_record_from_one_that_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, raw: bytes, expected: bool
) -> None:
    """``recorded`` is ``{}`` for an empty record and for one that cannot be read alike;
    ``readable`` tells them apart."""
    folder = tmp_path / "f"
    folder.mkdir()
    path = folder / written.RECORD
    if kind == "link":
        (tmp_path / "elsewhere.json").write_bytes(raw)
        try:
            path.symlink_to(tmp_path / "elsewhere.json")
        except OSError:
            pytest.skip("no symlinks here")
    elif kind == "folder":
        path.mkdir()
    elif kind != "missing":
        path.write_bytes(raw)
    if kind == "unreadable":
        real = Path.read_bytes

        def refuse(self: Path) -> bytes:
            if self.name == written.RECORD:
                raise PermissionError(13, "Access is denied", str(self))
            return real(self)

        monkeypatch.setattr(Path, "read_bytes", refuse)
    assert written.recorded(folder) == (
        {"y.mp4": {"size": 1, "mtime_ns": 2}} if raw == ONE_VALID else {}
    )
    assert written.readable(folder) is expected
