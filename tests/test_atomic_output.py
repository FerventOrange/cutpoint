"""Exports appear under their final name only when complete."""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import (
    hard_link,
    link_file,
    media_info,
    messages,
    on_moves,
    remap,
    run_json,
    stamp_manifest,
    write,
)
from cutpoint import (
    assemble,
    cache,
    cli,
    clips,
    encode,
    extend,
    ffmpeg_utils,
    folders,
    planning,
    procs,
)
from cutpoint.errors import FFmpegError, FolderBusyError
from export_helpers import install_fake_export


@pytest.fixture(autouse=True)
def cpu_encoder(monkeypatch):
    """Runs with two or more clips choose the number of parallel exports (#464) from the
    encoder: pin libx264 so no test probes this machine's GPUs."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")


def _dies_midway(exc: BaseException):
    def run(args, **_kw):
        Path(args[-1]).write_bytes(b"truncated")  # ffmpeg had started writing
        raise exc

    return run


FAILURES = [FFmpegError("ffmpeg failed (exit 1)"), KeyboardInterrupt()]


def test_interrupted_clip_export_leaves_no_file(monkeypatch, tmp_path):
    """Any failure is cleaned up the same way (see test_gpu_encode for an ffmpeg error)."""
    exc = KeyboardInterrupt()
    monkeypatch.setattr(encode, "run", _dies_midway(exc))
    src = tmp_path / "src.mp4"
    with pytest.raises(type(exc)):
        encode.export_clip_checked(
            src,
            media_info(src),
            0.0,
            2.0,
            tmp_path / "001.mp4",
            encode.OutputFormat(1920, 1080, 30),
            False,
        )
    assert list(tmp_path.iterdir()) == []


def test_interrupted_assemble_leaves_no_final_video(monkeypatch, tmp_path):
    exc = KeyboardInterrupt()
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / "001.mp4").write_bytes(b"x")
    monkeypatch.setattr(assemble, "probe", media_info)
    monkeypatch.setattr(assemble, "baked_fades", lambda d, files: [0.0] * len(files))

    def concat_copy(files, out, infos, fades, peaks=None):
        out.write_bytes(b"truncated")
        raise exc

    monkeypatch.setattr(assemble, "concat_copy", concat_copy)
    with pytest.raises(type(exc)):
        assemble.assemble(clips, tmp_path / "final.mp4")
    assert list(tmp_path.glob("*.mp4")) == [] and sorted(p.name for p in clips.iterdir()) == [
        "001.mp4"
    ]


def test_stop_signal_cancels_a_command_like_ctrl_c(monkeypatch):
    """A UI cancel (SIGTERM) or Windows Ctrl+Break (SIGBREAK) unwinds as exit 130.

    The caller's handler is left alone afterwards.
    """
    stop = signal.SIGBREAK if os.name == "nt" else signal.SIGTERM

    def cancelled(_args):
        signal.raise_signal(stop)
        return 0

    monkeypatch.setattr(cli, "_cmd_paths", cancelled)
    before = signal.getsignal(stop)

    assert cli.main(["paths"]) == 130
    assert signal.getsignal(stop) is before


# --- exit codes, failed-run cleanup, locked files ---


@pytest.mark.parametrize(
    ("rc", "shown"),
    [
        (3752568763, "-542398533 (0xDFABA7BB)"),  # Windows crash code, reported unsigned
        (-9, "-9"),  # POSIX: killed by SIGKILL
    ],
)
def test_ffmpeg_failure_shows_crash_codes_readably(monkeypatch, rc, shown):
    monkeypatch.setattr(ffmpeg_utils, "find_tool", lambda name: name)
    monkeypatch.setattr(ffmpeg_utils, "stage_inputs", lambda cmd: cmd)
    monkeypatch.setattr(
        ffmpeg_utils.subprocess,
        "Popen",
        lambda cmd, **_kw: SimpleNamespace(communicate=lambda timeout: ("", "boom"), returncode=rc),
    )
    with pytest.raises(FFmpegError, match=rf"\(exit {re.escape(shown)}\)"):
        ffmpeg_utils.run(["ffmpeg", "-i", "x"])


def _project(home: Path) -> tuple[Path, Path]:
    project = home / "projects" / "p"
    project.mkdir(parents=True)
    src = project / "src.mp4"
    src.write_bytes(b"x")
    seg = project / "seg.json"
    seg.write_text(
        json.dumps([{"source": str(src), "start": 0.0, "end": 2.0, "label": "a"}]),
        encoding="utf-8",
    )
    return project, seg


@pytest.mark.parametrize("preexisting", [False, True], ids=["created", "preexisting"])
def test_failed_export_leaves_no_new_empty_clips_folder(monkeypatch, home, preexisting):
    """#109: a failed fresh run leaves no folder it created and no partial clips (#160: the
    clips are still staged, so the first clip is not left behind when the second fails)."""
    project, seg = _project(home)
    out = project / "clips"
    if preexisting:
        out.mkdir()

    def leftovers() -> list[str]:
        return sorted(p.name for p in out.iterdir()) if out.exists() else []

    def second_clip_fails(src, info, start, end, dest, *_a, **_kw):
        if dest.name.startswith("001"):
            dest.write_bytes(b"new")
        else:
            raise FFmpegError("ffmpeg failed (exit 1)")

    segments = json.loads(seg.read_text(encoding="utf-8"))
    seg.write_text(json.dumps([*segments, {**segments[0], "label": "b"}]), encoding="utf-8")
    monkeypatch.setattr(clips, "probe", media_info)
    monkeypatch.setattr(clips, "export_clip_checked", second_clip_fails)
    with pytest.raises(FFmpegError):
        clips.export_clips(project, selection=clips.Selection(segments=seg))
    assert leftovers() == []
    assert out.is_dir() is preexisting
    # #109 phase 6: the finished first clip is kept for the next run, hidden next to clips
    assert sorted(p.name for p in project.iterdir() if p.name.startswith(".")) == [
        ".clips.cutpoint-resume"
    ]
    assert sorted(p.name for p in (project / ".clips.cutpoint-resume").iterdir()) == [
        "001_a.mp4",
        "resume.json",
    ]

    def broken_probe(_path):
        raise FFmpegError("ffprobe failed")

    monkeypatch.setattr(clips, "probe", broken_probe)
    with pytest.raises(FFmpegError):
        clips.export_clips(project, selection=clips.Selection(segments=seg))
    assert out.is_dir() is preexisting


def _locked(winerror: int) -> PermissionError:
    err = PermissionError(13, "The process cannot access the file")
    err.winerror = winerror
    return err


def _old_clip(project: Path) -> Path:
    """``clips/001_a.mp4`` of an earlier run (its manifest.json lists it)."""
    old = project / "clips" / "001_a.mp4"
    old.parent.mkdir()
    old.write_bytes(b"x")
    (old.parent / "manifest.json").write_text(
        json.dumps({"clips": [{"file": old.name}]}), encoding="utf-8"
    )
    stamp_manifest(old.parent)
    return old


def _fake_export(monkeypatch):
    """Export without ffmpeg: every clip is the bytes b"new"."""
    monkeypatch.setattr(clips, "probe", media_info)
    install_fake_export(monkeypatch, clips)


@pytest.mark.usefixtures("no_sleep")
def test_clips_force_retries_a_lock_that_clears(monkeypatch, home):
    project, seg = _project(home)
    old = _old_clip(project)
    _fake_export(monkeypatch)
    attempts = []

    def before(src, _target):
        if src == old and not attempts:
            attempts.append(1)
            raise _locked(32)

    on_moves(monkeypatch, before)
    clips.export_clips(project, selection=clips.Selection(segments=seg), force=True)
    assert attempts and old.read_bytes() == b"new"


@pytest.mark.usefixtures("no_sleep")
def test_locked_final_video_names_the_file(monkeypatch, tmp_path):
    out = tmp_path / "final.mp4"

    def replace(self, target):
        raise _locked(32)

    monkeypatch.setattr(Path, "replace", replace)
    with (
        pytest.raises(PermissionError, match="open in another program") as exc,
        folders.atomic_output(out) as part,
    ):
        part.write_bytes(b"x")
    assert str(out) in str(exc.value)
    assert not folders.part_path(out).exists()


@pytest.mark.parametrize("winerror", [None, 2])
@pytest.mark.usefixtures("no_sleep")
def test_non_lock_permission_error_is_reraised_unchanged(monkeypatch, tmp_path, winerror):
    out = tmp_path / "final.mp4"
    # without a winerror it is POSIX's: on Windows os.replace always has one
    monkeypatch.setattr(folders.cache, "_ON_WINDOWS", False)

    def replace(self, target):
        err = PermissionError(13, "denied")
        if winerror is not None:
            err.winerror = winerror
        raise err

    monkeypatch.setattr(Path, "replace", replace)
    with (
        pytest.raises(PermissionError) as exc,
        folders.atomic_output(out) as part,
    ):
        part.write_bytes(b"x")
    assert "another program" not in str(exc.value)
    assert exc.value.errno == 13
    assert exc.value.strerror == "denied"
    assert not folders.part_path(out).exists()


# --- all-or-nothing replace of a clips folder (clips --force, in-place extend --force)

NAMES = ["001_a.mp4", "002_b.mp4", "003_c.mp4"]


class _HardKill(BaseException):
    """Stands in for taskkill /F: nothing after it runs, the folder stays as it is."""


def _setup(home: Path, monkeypatch) -> Path:
    """Project with three old clips, a manifest, user notes and a stubbed encoder."""
    monkeypatch.setattr(ffmpeg_utils.time, "sleep", lambda _s: None)
    project = home / "projects" / "p"
    src = project / "src.mp4"
    clips_dir = project / "clips"
    clips_dir.mkdir(parents=True)
    src.write_bytes(b"x")
    (project / "seg.json").write_text(
        json.dumps(
            [{"source": str(src), "start": i * 5.0, "end": i * 5.0 + 2, "label": n[4]}
             for i, n in enumerate(NAMES)]
        ),
        encoding="utf-8",
    )  # fmt: skip
    entries = [
        {
            "file": n,
            "source": str(src),
            "start": 10.0,
            "end": 20.0,
            "pick": {"start": 10.0, "end": 20.0},
        }
        for n in NAMES
    ]
    fmt = {"width": 1920, "height": 1080, "fps": 30, "vertical": False}
    for n in NAMES:
        (clips_dir / n).write_bytes(b"old " + n.encode())
    (clips_dir / "manifest.json").write_text(
        json.dumps({"format": fmt, "clips": entries}), encoding="utf-8"
    )
    stamp_manifest(clips_dir)
    _fake_export(monkeypatch)
    monkeypatch.setattr(extend, "probe", media_info)
    monkeypatch.setattr(extend, "export_clip_checked", clips.export_clip_checked)
    monkeypatch.setattr(planning.sources, "readable_range", lambda src, t, d: (0.0, d))
    return project


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}


def _argv(cmd: str, project: Path, *extra: str) -> list[str]:
    if cmd == "clips":
        return ["clips", "p", "--segments", str(project / "seg.json"), *extra]
    clips_dir = str(project / "clips")
    return ["extend", clips_dir, "--seconds", "1", "--no-speech-aware", "--out", clips_dir, *extra]


def _only_original_folders(project: Path, resume: bool = False) -> None:
    """No staging, backup or lock left; with ``resume``, the kept finished clips (#109)."""
    kept = [".clips.cutpoint-resume"] if resume else []
    assert sorted(p.name for p in project.iterdir()) == [*kept, "clips", "seg.json", "src.mp4"]


@pytest.mark.parametrize("exc", FAILURES, ids=["ffmpeg-error", "ctrl-c"])
def test_clips_force_that_fails_before_the_swap_keeps_the_old_clips(monkeypatch, home, exc):
    project = _setup(home, monkeypatch)
    before = _snapshot(project / "clips")
    calls = []

    def export(src, info, start, end, out, *_a, **_kw):
        calls.append(out)
        if len(calls) == 2:
            raise exc
        out.write_bytes(b"new")

    monkeypatch.setattr(clips, "export_clip_checked", export)
    assert cli.main(_argv("clips", project, "--force")) == (
        130 if isinstance(exc, KeyboardInterrupt) else 1
    )
    assert len(calls) == 2
    assert _snapshot(project / "clips") == before
    _only_original_folders(project, resume=True)  # the finished first clip


def _fail_nth_swap_replace(monkeypatch, project: Path, n: int, mode: str, folder: str = "clips"):
    """Fail the n-th distinct move in or out of the folder (retries of it included)."""
    clips_dir = project / folder
    seen: list[tuple[Path, Path]] = []

    def before(src, target):
        if {src.parent.name, target.parent.name} & {folder, f".{folder}.cutpoint-bak"}:
            if (src, target) not in seen:
                seen.append((src, target))
            if seen[n - 1 : n] == [(src, target)]:
                if mode == "ctrl-c":
                    raise KeyboardInterrupt
                raise _locked(32)

    on_moves(monkeypatch, before)
    assert clips_dir.is_dir()
    return seen


@pytest.mark.parametrize(
    ("cmd", "n", "mode"),
    [
        ("clips", 1, "lock"),
        ("clips", 3, "ctrl-c"),
        ("clips", 5, "lock"),
        ("clips", 8, "ctrl-c"),
        ("extend", 5, "lock"),  # extend shares swap_in with clips
    ],
    ids=["clips-first", "clips-backing-up", "clips-moving-in", "clips-last", "extend-moving-in"],
)
def test_failed_swap_puts_every_original_back(monkeypatch, home, caplog, cmd, mode, n):
    project = _setup(home, monkeypatch)
    before = _snapshot(project / "clips")
    seen = _fail_nth_swap_replace(monkeypatch, project, n, mode)
    rc = cli.main(_argv(cmd, project, "--force"))
    assert len(seen) >= n, "the swap never reached the failing move"
    if mode == "lock":
        assert rc == 1
        assert "open in another program" in caplog.text
        assert seen[n - 1][0].name in caplog.text  # names the file to close
    else:
        assert rc == 130
    assert _snapshot(project / "clips") == before
    # #109: a failed swap keeps the new clips for the next run (Ctrl+C before a clip too)
    _only_original_folders(project, resume=(project / ".clips.cutpoint-resume").exists())


@pytest.mark.parametrize(
    ("fail", "n"),
    [("export-ctrl-c", 0), ("lock", 4)],
)
def test_extend_out_force_into_a_non_empty_folder_stays_unchanged_when_it_fails(
    monkeypatch, home, fail, n
):
    """#147: extend --out DIR --force swaps like in place, so a failure leaves DIR as it was."""
    project = _setup(home, monkeypatch)
    out = project / "out"
    shutil.copytree(project / "clips", out)
    (out / "notes.txt").write_text("keep me", encoding="utf-8")
    before = _snapshot(out)
    if fail == "export-ctrl-c":
        calls = []

        def export(src, info, start, end, dst, *_a, **_kw):
            calls.append(dst)
            if len(calls) == 2:
                raise KeyboardInterrupt
            dst.write_bytes(b"new")

        monkeypatch.setattr(extend, "export_clip_checked", export)
        seen = None
    else:
        seen = _fail_nth_swap_replace(monkeypatch, project, n, fail, folder="out")
    clips_dir = str(project / "clips")
    argv = [
        "extend",
        clips_dir,
        "--seconds",
        "1",
        "--no-speech-aware",
        "--out",
        str(out),
        "--force",
    ]
    assert cli.main(argv) == (1 if fail == "lock" else 130)
    if seen is not None:
        assert len(seen) >= n, "the swap never reached the failing move"
    assert _snapshot(out) == before
    kept = [".out.cutpoint-resume"]  # the finished clips: of a Ctrl+C or a failed swap (#109)
    assert sorted(p.name for p in project.iterdir()) == [
        *kept,
        "clips",
        "out",
        "seg.json",
        "src.mp4",
    ]


def test_extend_out_finishes_a_killed_earlier_replace_before_checking_it_is_empty(
    monkeypatch, home
):
    """#147: a hard-killed `extend --out DIR --force` left DIR empty and its originals in a backup."""
    project = _setup(home, monkeypatch)
    out = project / "out"
    out.mkdir()
    bak = project / ".out.cutpoint-bak"
    bak.mkdir()
    (bak / "001_a.mp4").write_bytes(b"old out")
    journal = {"old": ["001_a.mp4"], "new": ["001_a.mp4"], "created": False}
    (bak / ".cutpoint-swap.json").write_text(json.dumps(journal), encoding="utf-8")
    argv = ["extend", str(project / "clips"), "--seconds", "1", "--no-speech-aware"]
    assert cli.main([*argv, "--out", str(out)]) == 1  # restored, so not empty: needs --force
    assert (out / "001_a.mp4").read_bytes() == b"old out"
    assert not bak.exists()


@pytest.mark.parametrize("cmd", ["clips", "extend-out"])
@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("drive root", "is a drive root"),
        ("mount point", "is a mount point"),
        ("volume mount", "is a mount point"),
        ("bind mount", "is on another file system than its parent folder"),
    ],
)
def test_force_refuses_a_root_or_mount_before_exporting(
    monkeypatch, home, caplog, cmd, kind, message
):
    """#160, #147: the staging folder sits next to the clips folder (``extend-out``: next to
    ``--out``), so a drive root (no name, crashed with "empty name"), a mount point or a bind
    mount (a rename into it fails with EXDEV) is refused with one ERROR line before any export,
    and nothing is left behind."""
    project = _setup(home, monkeypatch)
    clips_dir = project / "clips"
    if cmd == "extend-out":  # only the --out folder is made to look like a mount or a root
        out = project / "out"
        shutil.copytree(clips_dir, out)
        clips_dir = out
    (clips_dir / "notes.txt").write_text("keep me", encoding="utf-8")
    before = _snapshot(clips_dir)
    real_is_mount, real_resolve, real_rename = Path.is_mount, Path.resolve, Path.rename
    if kind == "mount point":
        monkeypatch.setattr(
            Path,
            "is_mount",
            lambda self: self.resolve() == clips_dir.resolve() or real_is_mount(self),
        )
    elif kind in ("drive root", "volume mount"):
        # A nameless path stands in for the root; nothing is ever opened at the real root.
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, *a, **kw: (
                Path(clips_dir.anchor) if self == clips_dir else real_resolve(self, *a, **kw)
            ),
        )
        if kind == "volume mount":  # #185: a volume mounted into a folder resolves to a root
            monkeypatch.setattr(
                Path, "is_mount", lambda self: self == clips_dir or real_is_mount(self)
            )
    else:

        def rename(self, target):
            if self.name == folders._SWAP_PROBE:
                raise OSError(errno.EXDEV, "Invalid cross-device link")
            return real_rename(self, target)

        monkeypatch.setattr(Path, "rename", rename)

    def export(*_a, **_kw):
        raise AssertionError("exported before the folder was refused")

    monkeypatch.setattr(clips, "export_clip_checked", export)
    monkeypatch.setattr(extend, "export_clip_checked", export)
    if cmd == "extend-out":
        argv = [*_argv("extend", project)[:-2], "--out", str(clips_dir), "--force"]
    else:
        argv = _argv(cmd, project, "--force")
    assert cli.main(argv) == 1
    assert message in _errors(caplog)
    assert _snapshot(clips_dir) == before
    top = ["clips", "seg.json", "src.mp4"] + (["out"] if cmd == "extend-out" else [])
    assert sorted(p.name for p in project.iterdir()) == sorted(top)


def test_swap_target_that_resolves_to_a_nameless_root(monkeypatch, tmp_path):
    """#185: a folder that is already a root before resolving (a drive root, or a UNC share
    root on Windows) is refused as a drive root although ``is_mount()`` is True for it; a
    volume mounted into a named folder is a mount point instead (the ``volume mount`` case
    above). The error names the folder as given."""
    dst = root = Path(tmp_path.anchor)
    monkeypatch.setattr(Path, "resolve", lambda self, *a, **kw: root if self == dst else self)
    monkeypatch.setattr(Path, "is_mount", lambda self: self == dst)
    with pytest.raises(ValueError, match="is a drive root") as err:
        folders.check_swap_target(dst)
    assert str(dst) in str(err.value)


@pytest.mark.parametrize("kind", ["drive root", "mount point", "bind mount"])
def test_clips_into_an_empty_root_or_mount_point_exports_directly(monkeypatch, home, caplog, kind):
    """#160: nothing is replaced in an empty folder, so no staging folder is needed and
    ``clips`` without --force works there as before."""
    project = _setup(home, monkeypatch)
    clips_dir = project / "clips"
    shutil.rmtree(clips_dir)
    clips_dir.mkdir()
    real_is_mount, real_resolve = Path.is_mount, Path.resolve
    if kind == "mount point":
        monkeypatch.setattr(
            Path,
            "is_mount",
            lambda self: self.resolve() == clips_dir.resolve() or real_is_mount(self),
        )
    elif kind == "bind mount":
        real_rename = Path.rename

        def rename(self, target):
            if self.name == folders._SWAP_PROBE:
                raise OSError(errno.EXDEV, "Invalid cross-device link")
            return real_rename(self, target)

        monkeypatch.setattr(Path, "rename", rename)
    else:
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, *a, **kw: (
                Path(clips_dir.anchor) if self == clips_dir else real_resolve(self, *a, **kw)
            ),
        )
    assert cli.main(_argv("clips", project)) == 0
    assert all((clips_dir / n).read_bytes() == b"new" for n in NAMES)
    _only_original_folders(project)


def _killed_mid_swap(monkeypatch, project: Path, cmd: str, n: int) -> dict[str, bytes]:
    """Run the command until the n-th move, then 'kill' it: no rollback or cleanup runs."""
    before = _snapshot(project / "clips")
    clips_dir = project / "clips"
    real_unlink = Path.unlink
    moves = []
    dead = []

    def kill(src, target):
        if dead:
            raise _HardKill
        if {src.parent.name, target.parent.name} & {"clips", ".clips.cutpoint-bak"}:
            moves.append(src)
            if len(moves) == n:
                dead.append(1)
                raise _HardKill

    def unlink(self, *a, **kw):
        if dead:
            raise _HardKill
        return real_unlink(self, *a, **kw)

    with monkeypatch.context() as m:  # the process is gone afterwards: real calls again
        on_moves(m, kill)
        m.setattr(Path, "unlink", unlink)
        with pytest.raises(_HardKill):
            cli.main(_argv(cmd, project, "--force"))
    assert clips_dir.is_dir() and _snapshot(clips_dir) != before
    return before


@pytest.mark.parametrize("cmd", ["clips", "extend"])
@pytest.mark.parametrize("n", [3, 6], ids=["while-backing-up", "while-moving-in"])
def test_next_run_after_a_kill_mid_swap_restores_the_originals(monkeypatch, home, cmd, n):
    project = _setup(home, monkeypatch)
    before = _killed_mid_swap(monkeypatch, project, cmd, n)
    assert (project / ".clips.cutpoint-bak").is_dir()
    # Without --force the run refuses (clips) or writes elsewhere (extend); either way it
    # starts by putting the originals back.
    argv = _argv(cmd, project)
    if cmd == "extend":
        argv[argv.index("--out") + 1] = str(project / "elsewhere")
    cli.main(argv)
    assert _snapshot(project / "clips") == before
    assert not (project / ".clips.cutpoint-bak").exists()
    assert not (project / ".clips.cutpoint-tmp").exists()


def test_backup_without_a_journal_is_kept_and_stops_a_swap_until_emptied(monkeypatch, home, caplog):
    project = _setup(home, monkeypatch)
    clips_dir = project / "clips"
    for n in NAMES:  # the finished new set
        (clips_dir / n).write_bytes(b"new")
    bak = project / ".clips.cutpoint-bak"
    bak.mkdir()
    (bak / "001_a.mp4").write_bytes(b"old")  # the leftover originals, journal already gone
    before = _snapshot(clips_dir)
    cli.main(_argv("clips", project))
    assert _snapshot(clips_dir) == before
    # no record says the file is Cutpoint's: it stays, and no swap starts until it is moved
    assert (bak / "001_a.mp4").read_bytes() == b"old"
    assert cli.main(_argv("clips", project, "--force")) == 1
    assert "Move what you want to keep" in caplog.text and str(bak) in caplog.text
    assert _snapshot(clips_dir) == before
    (bak / "001_a.mp4").unlink()
    cli.main(_argv("clips", project))  # an empty one goes
    assert not bak.exists()


@pytest.mark.parametrize("cmd", ["clips", "extend"])
def test_force_replaces_clips_and_keeps_the_users_other_files(monkeypatch, home, caplog, cmd):
    project = _setup(home, monkeypatch)
    clips_dir = project / "clips"
    (clips_dir / "notes.txt").write_text("keep me", encoding="utf-8")
    (clips_dir / "extra").mkdir()
    (clips_dir / "extra" / "a.txt").write_text("deep", encoding="utf-8")
    (clips_dir / "009_gone.mp4").write_bytes(b"stale")
    assert cli.main(_argv(cmd, project, "--force")) == 0
    assert (clips_dir / "notes.txt").read_text(encoding="utf-8") == "keep me"
    assert (clips_dir / "extra" / "a.txt").read_text(encoding="utf-8") == "deep"
    # not in the old manifest: not made by cutpoint, so neither command replaces it
    assert (clips_dir / "009_gone.mp4").read_bytes() == b"stale"
    assert all((clips_dir / n).read_bytes() == b"new" for n in NAMES)
    manifest = (clips_dir / "manifest.json").read_text(encoding="utf-8")
    assert "cutpoint-tmp" not in manifest
    assert [c["file"] for c in json.loads(manifest)["clips"]] == NAMES
    _only_original_folders(project)
    # extend --out DIR (not the input folder) keeps the user's files too, and says so
    if cmd != "extend":
        return
    out = project / "out"
    shutil.copytree(clips_dir, out, ignore=shutil.ignore_patterns("extra"))
    (out / "notes.txt").write_text("keep me", encoding="utf-8")
    (out / "009_gone.mp4").write_bytes(b"stale")
    argv = ["extend", str(clips_dir), "--seconds", "1", "--no-speech-aware", "--out", str(out)]
    caplog.clear()
    assert cli.main([*argv, "--force"]) == 0
    assert (out / "notes.txt").read_text(encoding="utf-8") == "keep me"
    assert (out / "009_gone.mp4").read_bytes() == b"stale"
    assert "009_gone.mp4" in caplog.text
    assert all((out / n).read_bytes() == b"new" for n in NAMES)
    out_manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [c["file"] for c in out_manifest["clips"]] == NAMES


@pytest.mark.parametrize("journal", ["", "[]"], ids=["zero-length", "wrong-shape"])
def test_backup_with_a_corrupt_journal_is_kept_and_named(monkeypatch, home, caplog, journal):
    project = _setup(home, monkeypatch)
    bak = project / ".clips.cutpoint-bak"
    bak.mkdir()
    (bak / "001_a.mp4").write_bytes(b"precious original")
    (bak / ".cutpoint-swap.json").write_text(journal, encoding="utf-8")
    before = _snapshot(bak)
    assert cli.main(_argv("clips", project)) == 1
    assert ".clips.cutpoint-bak" in caplog.text
    assert _snapshot(bak) == before


def test_rollback_with_one_stuck_original_restores_the_rest_and_finishes_next_run(
    monkeypatch, home
):
    project = _setup(home, monkeypatch)
    clips_dir = project / "clips"
    before = _snapshot(clips_dir)
    locked = {"001_a.mp4": None, "003_c.mp4": None}  # moving 003 in fails, then 001 is stuck

    def stuck_move(src, _target):
        stuck = (
            src.name == "003_c.mp4" and src.parent.name == ".clips.cutpoint-tmp",
            src.name == "001_a.mp4" and src.parent.name == ".clips.cutpoint-bak",
        )
        if locked and any(stuck):
            raise _locked(32)

    on_moves(monkeypatch, stuck_move)
    assert cli.main(_argv("clips", project, "--force")) == 1
    bak = project / ".clips.cutpoint-bak"
    assert (bak / "001_a.mp4").read_bytes() == before["001_a.mp4"]  # the stuck one
    assert (bak / ".cutpoint-swap.json").exists()
    for name in ("002_b.mp4", "003_c.mp4", "manifest.json"):  # the rest came back
        assert (clips_dir / name).read_bytes() == before[name]
    # #109: the new clips stay resumable, in the staging folder or kept for resume
    kept = next(
        f
        for f in (project / ".clips.cutpoint-tmp", project / ".clips.cutpoint-resume")
        if (f / "resume.json").is_file()
    )

    def new_clips(folder: Path) -> None:
        for name in NAMES:
            assert (folder / name).read_bytes() == b"new"
        listed = json.loads((folder / "resume.json").read_text(encoding="utf-8"))["clips"]
        assert sorted(listed) == NAMES

    new_clips(kept)

    locked.clear()  # the lock is gone; no --force needed to recover
    cli.main(_argv("clips", project))
    assert _snapshot(clips_dir) == before
    _only_original_folders(project, resume=True)  # the new clips of the failed swap (#109)
    new_clips(project / ".clips.cutpoint-resume")


def test_failed_swap_keeps_an_original_named_in_another_case_than_its_replacement(
    tmp_path, monkeypatch
):
    """Old ``001_A.mp4`` (a hand-edited manifest) and new ``001_a.mp4`` are one file on a
    case-insensitive file system: undoing the swap puts the original back and does not then
    delete it as a new-only file."""
    dst = tmp_path / "clips"
    write(dst / "001_a.mp4", "old")
    if not (dst / "001_A.MP4").exists():
        pytest.skip("case-sensitive file system")
    monkeypatch.setattr(folders, "path_key", lambda p, _folder=None: p.lower())
    folders.save_manifest(dst, {"clips": [{"file": "001_A.mp4"}]})  # Cutpoint's, as edited
    old_manifest = (dst / "manifest.json").read_bytes()
    new = tmp_path / "staged"
    write(new / "001_a.mp4", "new")
    write(new / "manifest.json", "new manifest")
    monkeypatch.setattr(cache.time, "sleep", lambda _s: None)

    def locked_manifest(src, _dst):
        if src == new / "manifest.json":  # the last one moved in
            raise PermissionError(13, "locked")

    on_moves(monkeypatch, locked_manifest)

    with pytest.raises(PermissionError):
        folders.swap_in(new, dst, ["001_A.mp4", "manifest.json"])

    assert (dst / "001_a.mp4").read_text(encoding="utf-8") == "old"
    assert (dst / "manifest.json").read_bytes() == old_manifest
    assert sorted(p.name.lower() for p in dst.iterdir()) == ["001_a.mp4", "manifest.json"]


def test_clips_force_with_dot_as_out_inside_the_clips_folder(monkeypatch, home):
    project = _setup(home, monkeypatch)
    clips_dir = project / "clips"
    monkeypatch.chdir(clips_dir)  # the CLI passes Path(".") on unchanged
    assert cli.main(_argv("clips", project, "--out", ".", "--force")) == 0
    assert all((clips_dir / n).read_bytes() == b"new" for n in NAMES)
    _only_original_folders(project)


# --- --force replaces only what an earlier run made; a source is never replaced ---


def _warnings(caplog) -> str:
    return "\n".join(messages(caplog))


def _errors(caplog) -> str:
    return "\n".join(messages(caplog, "ERROR"))


def _segments(path: Path, src: Path, labels: str = "a") -> None:
    path.write_text(
        json.dumps(
            [{"source": str(src), "start": i * 5.0, "end": i * 5.0 + 2, "label": c}
             for i, c in enumerate(labels)]
        ),
        encoding="utf-8",
    )  # fmt: skip


def test_clips_force_keeps_a_source_and_other_files_in_the_output_folder(monkeypatch, home, caplog):
    out = home / "projects" / "p" / "clips"
    out.mkdir(parents=True)
    src = out / "source.mp4"
    src.write_bytes(b"precious source")
    (out / "readme.txt").write_text("hi", encoding="utf-8")
    _segments(home / "seg.json", src)
    _fake_export(monkeypatch)
    argv = ["clips", "p", "--segments", str(home / "seg.json"), "--out", str(out), "--force"]
    assert cli.main(argv) == 0
    assert src.read_bytes() == b"precious source"
    assert (out / "readme.txt").read_text(encoding="utf-8") == "hi"
    assert (out / "001_a.mp4").read_bytes() == b"new"
    assert "source.mp4" in _warnings(caplog)


@pytest.mark.parametrize("kind", ["plain", "symlink"])
def test_clips_force_refuses_a_new_clip_name_that_is_a_source(monkeypatch, home, caplog, kind):
    project, seg = _project(home)
    out = project / "clips"
    out.mkdir()
    if kind == "plain":
        src = out / "001_a.mp4"
        src.write_bytes(b"precious source")
    else:
        src = project / "real.mp4"
        src.write_bytes(b"precious source")
        link_file(out / "001_a.mp4", src)
    _segments(seg, src)
    (out / "notes.txt").write_text("keep", encoding="utf-8")
    exported = []
    _fake_export(monkeypatch)
    monkeypatch.setattr(clips, "export_clip_checked", lambda *a, **_kw: exported.append(a))
    before = sorted(p.name for p in out.iterdir())
    assert cli.main(["clips", "p", "--segments", str(seg), "--force"]) == 1
    assert "001_a.mp4" in _errors(caplog)
    assert not exported
    assert src.read_bytes() == b"precious source"
    assert sorted(p.name for p in out.iterdir()) == before
    assert sorted(p.name for p in project.iterdir() if p.name.startswith(".")) == []


def _write_old_set(project: Path, manifest: str | None) -> Path:
    out = project / "clips"
    for n in (*NAMES, "009_user.mp4", ".004_x.part.mp4"):
        (out / n).write_bytes(b"old")
    if manifest is None:
        (out / "manifest.json").unlink()
    else:
        (out / "manifest.json").write_text(manifest, encoding="utf-8")
        with suppress(ValueError):  # one that cannot be read gets no stamps
            stamp_manifest(out)
    return out


def test_clips_force_replaces_only_clips_of_the_old_manifest(monkeypatch, home, caplog):
    project = _setup(home, monkeypatch)
    _segments(project / "seg.json", project / "src.mp4")  # one clip: 002 and 003 are dropped
    out = _write_old_set(project, (project / "clips" / "manifest.json").read_text("utf-8"))
    assert cli.main(_argv("clips", project, "--force")) == 0
    assert sorted(p.name for p in out.glob("*.mp4") if not p.name.startswith(".")) == [
        "001_a.mp4",
        "009_user.mp4",
    ]
    assert (out / "001_a.mp4").read_bytes() == b"new"
    assert (out / "009_user.mp4").read_bytes() == b"old"
    # no record says a .part.mp4 is Cutpoint's: it stays
    assert (out / ".004_x.part.mp4").read_bytes() == b"old"
    assert "009_user.mp4" in _warnings(caplog)


@pytest.mark.parametrize("manifest", [None, "{not json"], ids=["missing", "unreadable"])
def test_clips_force_without_a_readable_manifest_replaces_no_clip(
    monkeypatch, home, caplog, manifest
):
    project = _setup(home, monkeypatch)
    _segments(project / "seg.json", project / "src.mp4")
    out = _write_old_set(project, manifest)
    exported = []
    monkeypatch.setattr(clips, "export_clip_checked", lambda *a, **_kw: exported.append(a))
    if manifest is not None:  # #145: an unreadable manifest.json may not be cutpoint's
        before = _snapshot(out)
        assert cli.main(_argv("clips", project, "--force")) == 1
        assert "Cutpoint cannot tell that they are its own" in _errors(caplog)
        assert not exported
        assert _snapshot(out) == before
        (out / "manifest.json").rename(out / "manifest.mine.json")
        caplog.clear()
    before = _snapshot(out)
    assert cli.main(_argv("clips", project, "--force")) == 1
    assert "Cannot replace 001_a.mp4" in _errors(caplog)
    assert "so it is yours" in _errors(caplog)
    assert not exported
    assert _snapshot(out) == before
    # moved out of the way: the new clip is written and every other file stays
    (out / "001_a.mp4").rename(out / "001_mine.mp4")
    _fake_export(monkeypatch)
    assert cli.main(_argv("clips", project, "--force")) == 0
    if manifest is not None:
        assert (out / "manifest.mine.json").read_text(encoding="utf-8") == manifest
    assert (out / "001_a.mp4").read_bytes() == b"new"
    for n in ("001_mine.mp4", "002_b.mp4", "003_c.mp4", "009_user.mp4"):
        assert (out / n).read_bytes() == b"old"
    assert "manifest.json" in _warnings(caplog)


@pytest.mark.parametrize("cmd", ["clips", "extend-out"])
def test_force_refuses_a_hand_added_clip_under_a_new_clips_name_before_exporting(
    monkeypatch, home, caplog, cmd
):
    """A clip the old manifest.json does not list is never replaced, even when the new run
    writes its name: the run stops before any export and names it."""
    project = _setup(home, monkeypatch)
    out = project / "clips"
    if cmd == "clips":
        _segments(project / "seg.json", project / "src.mp4", "ad")  # 001_a.mp4, 002_d.mp4
        (out / "002_d.mp4").write_bytes(b"mine")
        name, argv, module = "002_d.mp4", _argv("clips", project, "--force"), clips
    else:  # out lists 001 and 003 only; extend writes 002_b.mp4 there too
        out = project / "out"
        shutil.copytree(project / "clips", out)
        data = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        data["clips"] = [e for e in data["clips"] if e["file"] != "002_b.mp4"]
        (out / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
        stamp_manifest(out)  # as Cutpoint would have written it
        name, module = "002_b.mp4", extend
        argv = ["extend", str(project / "clips"), "--seconds", "1", "--no-speech-aware"]
        argv += ["--out", str(out), "--force"]
    before = _snapshot(out)
    exported = []
    monkeypatch.setattr(module, "export_clip_checked", lambda *a, **_kw: exported.append(a))
    assert cli.main(argv) == 1
    errors = _errors(caplog)
    assert name in errors
    assert "so it is yours" in errors
    assert "Move or rename" in errors
    assert not exported
    assert _snapshot(out) == before
    assert sorted(p.name for p in project.iterdir() if p.name.startswith(".")) == []


def _point_manifest_at(clips_dir: Path, name: str, source: Path) -> None:
    path = clips_dir / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for e in data["clips"]:
        if e["file"] == name:
            e["source"] = str(source)
    path.write_text(json.dumps(data), encoding="utf-8")
    stamp_manifest(clips_dir)


@pytest.mark.parametrize("where", ["in-place", "out-is-source-folder"])
def test_extend_refuses_to_overwrite_a_source_before_exporting(monkeypatch, home, caplog, where):
    project = _setup(home, monkeypatch)
    clips_dir = project / "clips"
    if where == "in-place":
        src, out = clips_dir / "001_a.mp4", clips_dir
    else:
        out = project / "footage"
        out.mkdir()
        src = out / "001_a.mp4"
        src.write_bytes(b"precious source")
    _point_manifest_at(clips_dir, "001_a.mp4", src)
    exported = []
    monkeypatch.setattr(extend, "export_clip_checked", lambda *a, **_kw: exported.append(a))
    before_src, before_out = src.read_bytes(), sorted(p.name for p in out.iterdir())
    argv = ["extend", str(clips_dir), "--seconds", "1", "--no-speech-aware"]
    assert cli.main([*argv, "--out", str(out), "--force"]) == 1
    assert "001_a.mp4" in _errors(caplog)
    assert not exported
    assert src.read_bytes() == before_src
    assert sorted(p.name for p in out.iterdir()) == before_out
    assert not (project / ".clips.cutpoint-tmp").exists()


# --- a leftover that cannot be removed stops the run with a hint ---


@pytest.mark.parametrize("leftover", [".clips.cutpoint-tmp"])  # a backup: see above
def test_locked_leftover_folder_stops_the_run_until_it_is_released(
    monkeypatch, home, caplog, leftover
):
    project = _setup(home, monkeypatch)
    stale = project / leftover
    stale.mkdir()
    (stale / "001_a.mp4").write_bytes(b"old")  # no journal: nothing in it is needed
    locked = [True]
    real_rmtree = shutil.rmtree

    def rmtree(path, *a, **kw):
        if locked and Path(path) == stale:
            raise _locked(32)
        return real_rmtree(path, *a, **kw)

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    argv = _argv("clips", project, "--force")
    assert cli.main(argv) == 1
    assert "open in another program" in caplog.text
    assert leftover in caplog.text
    assert stale.exists()

    locked.clear()
    assert cli.main(argv) == 0
    assert all((project / "clips" / n).read_bytes() == b"new" for n in NAMES)
    _only_original_folders(project)


# --- a manifest-listed clip that this run reads as a source is kept, however it is reached ---


@pytest.mark.parametrize("kind", ["old-clip", "hard-link"])
def test_clips_force_keeps_an_old_clip_that_is_this_runs_source(monkeypatch, home, caplog, kind):
    project = _setup(home, monkeypatch)
    out = project / "clips"
    kept = out / "003_c.mp4"
    if kind == "old-clip":
        source = kept
        expected = b"old 003_c.mp4"
    else:
        kept.unlink()
        source = project / "src.mp4"
        hard_link(kept, source)
        expected = source.read_bytes()
    _segments(project / "seg.json", source)
    assert cli.main(_argv("clips", project, "--force")) == 0
    assert kept.read_bytes() == expected
    assert not (out / "002_b.mp4").exists()
    warned = _warnings(caplog)
    assert "reads as a source" in warned
    assert "003_c.mp4" in warned


def test_clips_force_json_names_the_kept_source_in_a_kept_sources_warning(
    monkeypatch, home, capsys
):
    project = _setup(home, monkeypatch)
    kept = project / "clips" / "003_c.mp4"
    _segments(project / "seg.json", kept)

    code, doc = run_json(capsys, _argv("clips", project, "--force"))

    assert code == 0 and doc["ok"] is True
    [warning] = [w for w in doc["warnings"] if w["code"] == "kept_sources"]
    assert warning["files"] == [str(kept)]
    assert "003_c.mp4" in warning["message"]
    assert kept.read_bytes() == b"old 003_c.mp4"


@pytest.mark.parametrize("kind", ["old-clip", "hard-link"])
def test_extend_out_force_keeps_a_listed_clip_that_is_this_runs_source(monkeypatch, home, kind):
    """DIR's manifest lists 003_c, which this run does not re-export but reads as a source:
    it is kept, not removed as a listed clip the run does not write."""
    project = _setup(home, monkeypatch)
    clips_dir = project / "clips"
    out = project / "out"
    shutil.copytree(clips_dir, out)
    (clips_dir / "003_c.mp4").unlink()  # rejected during review: not re-exported
    kept = out / "003_c.mp4"
    if kind == "old-clip":
        _point_manifest_at(clips_dir, "001_a.mp4", kept)
    else:
        kept.unlink()
        hard_link(kept, project / "src.mp4")  # every clip's source
    expected = kept.read_bytes()
    argv = ["extend", str(clips_dir), "--seconds", "1", "--no-speech-aware", "--out", str(out)]
    assert cli.main([*argv, "--force"]) == 0
    assert kept.read_bytes() == expected
    assert (out / "001_a.mp4").read_bytes() == b"new"


@pytest.mark.parametrize(("name", "rc"), [("003_c.mp4", 0), ("001_a.mp4", 1)])
def test_clips_force_and_a_clip_reached_through_source_remap(
    monkeypatch, home, caplog, tmp_path, name, rc
):
    """An old clip this run reads through source_remap is kept; a new clip's name refused."""
    project = _setup(home, monkeypatch)
    out = project / "clips"
    gone = tmp_path / "gone"
    remap(home, monkeypatch, gone, out)
    _segments(project / "seg.json", gone / name)
    before = _snapshot(out)
    assert cli.main(_argv("clips", project, "--force")) == rc
    if rc:
        assert _snapshot(out) == before
    else:
        assert (out / name).read_bytes() == b"old " + name.encode()
        assert "reads as a source" in _warnings(caplog)


@pytest.mark.parametrize(("winerror", "read_only_hint"), [(32, False), (5, True)])
@pytest.mark.usefixtures("no_sleep")
def test_lock_hint_mentions_read_only_only_for_access_denied(
    monkeypatch, tmp_path, winerror, read_only_hint
):
    def op():
        raise _locked(winerror)

    with pytest.raises(PermissionError, match="open in another program") as exc:
        cache.retry_locked(op, tmp_path / "x.json", "write")
    assert ("read-only" in str(exc.value)) is read_only_hint


# --- #145: assemble recovers leftovers; one run at a time; renamed clips; foreign manifests ---


@pytest.mark.parametrize("n", [3, 6], ids=["while-backing-up", "while-moving-in"])
def test_assemble_first_puts_back_the_originals_of_a_killed_replace(monkeypatch, home, caplog, n):
    project = _setup(home, monkeypatch)
    before = _killed_mid_swap(monkeypatch, project, "clips", n)
    assert (project / ".clips.cutpoint-bak").is_dir()
    write(project / ".clips.cutpoint-tmp" / "003_c.mp4", "half an export")
    seen: dict[str, bytes] = {}

    def joined(clips_dir, *_a):
        seen.update(_snapshot(clips_dir))
        return project / "final.mp4"

    monkeypatch.setattr(assemble, "_write_mp4", joined)
    caplog.clear()
    assert cli.main(["assemble", str(project / "clips")]) == 0
    assert seen == before  # the clips were put back before they were listed
    assert "Put back the original files" in _warnings(caplog)  # as clips says it
    _only_original_folders(project, resume=True)  # no backup, staging or lock left; #109


def test_assemble_removes_a_leftover_staging_folder(monkeypatch, home):
    project = _setup(home, monkeypatch)
    before = _snapshot(project / "clips")
    stale = project / ".clips.cutpoint-tmp"
    stale.mkdir()
    (stale / "001_a.mp4").write_bytes(b"half an export")
    monkeypatch.setattr(assemble, "_write_mp4", lambda *_a: project / "final.mp4")
    assert cli.main(["assemble", str(project / "clips")]) == 0
    assert _snapshot(project / "clips") == before
    _only_original_folders(project)


@pytest.mark.parametrize("second", ["clips", "extend", "assemble"])
def test_a_second_run_on_the_folder_is_refused_and_keeps_the_first_ones_staging(
    monkeypatch, home, caplog, second
):
    project = _setup(home, monkeypatch)
    clips_dir = project / "clips"
    tmp = project / ".clips.cutpoint-tmp"
    argv = {
        "clips": _argv("clips", project, "--force"),
        "extend": _argv("extend", project, "--force"),
        "assemble": ["assemble", str(clips_dir)],
    }[second]
    codes = []

    def export(src, info, start, end, out, *_a, **_kw):
        out.write_bytes(b"new")
        if not codes:  # while the first run is exporting into its staging folder
            codes.append(cli.main(argv))
            assert out.parent == tmp and out.exists()  # the second run left it alone

    def joined(*_a):
        raise AssertionError("assembled while another run was exporting")

    monkeypatch.setattr(clips, "export_clip_checked", export)
    monkeypatch.setattr(assemble, "_write_mp4", joined)
    assert cli.main(_argv("clips", project, "--force")) == 0
    assert codes == [1]
    errors = _errors(caplog)
    assert "Another cutpoint run" in errors
    assert str(project / ".clips.cutpoint-lock") in errors
    assert all((clips_dir / n).read_bytes() == b"new" for n in NAMES)
    _only_original_folders(project)


def _lock_record(pid: int, host: str | None = None) -> bytes:
    host = socket.gethostname() if host is None else host
    rec = {"pid": pid, "host": host, "started": "2026-10-27 10:00:00", "token": "theirs"}
    return json.dumps(rec).encode("utf-8")


@pytest.mark.parametrize(
    ("data", "held"),
    [
        (None, False),
        (_lock_record(4321), True),  # a live process on this host
        (_lock_record(1234), False),  # its process is gone
        (_lock_record(1234, "other-pc"), True),  # another computer: cannot tell
        (b"", True),  # created, not yet written
    ],
    ids=["none", "running", "dead", "other-host", "starting"],
)
def test_lock_held_tells_a_live_lock_from_a_stale_one(monkeypatch, tmp_path, data, held):
    dst = tmp_path / "clips"
    if data is not None:
        (tmp_path / ".clips.cutpoint-lock").write_bytes(data)
    monkeypatch.setattr(procs, "pid_alive", lambda pid, _t=None: pid == 4321)
    assert folders.lock_held(dst) is held
    if data is not None:  # it only reads
        assert (tmp_path / ".clips.cutpoint-lock").read_bytes() == data


@pytest.mark.parametrize("holder", ["running", "other-host", "starting"])
def test_lock_of_another_run_stops_the_run_before_anything_is_touched(
    monkeypatch, home, caplog, capsys, holder
):
    project = _setup(home, monkeypatch)
    clips_dir = project / "clips"
    tmp = project / ".clips.cutpoint-tmp"  # the other run's staging folder
    tmp.mkdir()
    (tmp / "001_a.mp4").write_bytes(b"theirs")
    lock = project / ".clips.cutpoint-lock"
    data = {
        "running": _lock_record(4321),
        "other-host": _lock_record(4321, "other-pc"),
        "starting": b"",  # created, not yet written
    }[holder]
    lock.write_bytes(data)
    monkeypatch.setattr(
        procs, "pid_alive", lambda pid, _t=None: pid == 4321 and holder == "running"
    )
    before = _snapshot(clips_dir)
    for argv in (_argv("clips", project, "--force"), _argv("extend", project, "--force")):
        caplog.clear()
        assert cli.main(argv) == 1
        errors = _errors(caplog)
        assert str(lock) in errors
        assert "If no other run is active, delete" in errors
        if holder == "starting":
            assert "is starting on" in errors
        else:
            assert "process 4321" in errors
            assert ("on other-pc" in errors) is (holder == "other-host")
    monkeypatch.setattr(assemble, "_write_mp4", lambda *_a: pytest.fail("assembled"))
    code, doc = run_json(capsys, ["assemble", str(clips_dir)])
    assert code == 1
    assert doc["error"]["code"] == "folder_busy"
    assert (tmp / "001_a.mp4").read_bytes() == b"theirs"
    assert lock.read_bytes() == data
    assert _snapshot(clips_dir) == before


@pytest.mark.parametrize("left", ["dead-process", "never-written", "this-process"])
def test_stale_lock_of_a_killed_run_is_taken_over(monkeypatch, home, caplog, left):
    project = _setup(home, monkeypatch)
    lock = project / ".clips.cutpoint-lock"
    if left == "never-written":
        lock.write_bytes(b"")
        old = time.time() - 3600
        os.utime(lock, (old, old))
    else:  # a run killed hard (taskkill /F); "this-process": by an earlier call in this one
        lock.write_bytes(_lock_record(os.getpid() if left == "this-process" else 4321))
    monkeypatch.setattr(procs, "pid_alive", lambda pid, _t=None: pid != 4321)
    caplog.set_level("INFO")
    assert cli.main(_argv("clips", project, "--force")) == 0
    assert f"Removed {lock}" in caplog.text
    assert all((project / "clips" / n).read_bytes() == b"new" for n in NAMES)
    _only_original_folders(project)  # the run's own lock is gone too


@pytest.mark.parametrize("pause", ["write", "close"])
def test_second_thread_cannot_take_a_lock_being_created(monkeypatch, tmp_path, pause):
    """Thread A created the lock file and is paused before its record is written ("write":
    the file is empty) or after ("close": the record has this process's id): thread B of the
    same process is stopped, never judging the lock left over. Only "close" reproduces #1373
    (the record is written, the key was not yet added); "write" guards the empty-file path."""
    dst = tmp_path / "out"
    inside, release = threading.Event(), threading.Event()
    real = {"write": os.write, "close": os.close}

    def hook(name):
        def wrapped(fd, *a):
            if threading.current_thread().name == "holder" and name == pause:
                inside.set()
                assert release.wait(10)
            return real[name](fd, *a)

        return wrapped

    monkeypatch.setattr(os, "write", hook("write"))
    monkeypatch.setattr(os, "close", hook("close"))
    held = threading.Event()

    def hold():
        with folders.swap_lock(dst):
            held.set()

    holder = threading.Thread(target=hold, name="holder")
    holder.start()
    try:
        assert inside.wait(10)
        with pytest.raises(FolderBusyError), folders.swap_lock(dst):
            pytest.fail("locked by the other thread")
        assert folders.lock_path(dst).exists()
    finally:
        release.set()
        holder.join(10)
    assert held.is_set()
    assert not folders.lock_path(dst).exists()
    assert folders.path_key(str(folders.lock_path(dst))) not in folders._HELD_LOCKS


def test_second_thread_cannot_take_a_lock_while_it_is_being_removed(monkeypatch, tmp_path):
    """A second thread cannot treat a held lock as stale while its owner removes it."""
    dst = tmp_path / "out"
    lock = folders.lock_path(dst)
    inside, release = threading.Event(), threading.Event()
    real_unlink = Path.unlink

    def paused_unlink(path, *args, **kwargs):
        if path == lock and threading.current_thread().name == "holder":
            inside.set()
            assert release.wait(10)
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", paused_unlink)

    def hold():
        with folders.swap_lock(dst):
            pass

    holder = threading.Thread(target=hold, name="holder")
    holder.start()
    try:
        assert inside.wait(10)
        with pytest.raises(FolderBusyError), folders.swap_lock(dst):
            pytest.fail("locked by the other thread")
        assert lock.exists()
    finally:
        release.set()
        holder.join(10)
    assert not holder.is_alive()
    assert not lock.exists()


def test_a_finished_run_leaves_the_marker_of_the_run_that_took_its_lock(monkeypatch, tmp_path):
    """The lock is taken again right after its file is removed: the new holder's marker stays."""
    dst = tmp_path / "out"
    lock = folders.lock_path(dst)
    key = folders.path_key(str(lock))
    unlinked, release = threading.Event(), threading.Event()
    second_in, second_done = threading.Event(), threading.Event()
    real_unlink = Path.unlink

    def unlink_then_pause(path, *args, **kwargs):
        result = real_unlink(path, *args, **kwargs)
        if path == lock and threading.current_thread().name == "holder":
            unlinked.set()
            assert release.wait(10)
        return result

    monkeypatch.setattr(Path, "unlink", unlink_then_pause)

    def hold():
        with folders.swap_lock(dst):
            pass

    def take_over():
        with folders.swap_lock(dst):
            second_in.set()
            assert second_done.wait(10)

    holder = threading.Thread(target=hold, name="holder")
    second = threading.Thread(target=take_over, name="second")
    holder.start()
    try:
        assert unlinked.wait(10)
        second.start()
        assert second_in.wait(10)
        release.set()
        holder.join(10)
        assert not holder.is_alive()
        assert key in folders._HELD_LOCKS
        with pytest.raises(FolderBusyError), folders.swap_lock(dst):
            pytest.fail("locked by the second thread")
    finally:
        release.set()
        second_done.set()
        holder.join(10)
        second.join(10)
    assert not lock.exists()
    assert key not in folders._HELD_LOCKS


def test_lock_is_not_held_when_its_removal_is_interrupted(monkeypatch, tmp_path):
    """A Ctrl+C during removal drops the held marker, so a leftover lock is not held forever."""
    dst = tmp_path / "out"
    lock = folders.lock_path(dst)
    key = folders.path_key(str(lock))
    real_unlink = Path.unlink

    def interrupted_unlink(path, *args, **kwargs):
        if path == lock:
            raise KeyboardInterrupt
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", interrupted_unlink)
    with pytest.raises(KeyboardInterrupt), folders.swap_lock(dst):
        pass
    assert key not in folders._HELD_LOCKS

    monkeypatch.setattr(Path, "unlink", real_unlink)
    with folders.swap_lock(dst):
        pass
    assert not lock.exists()


@pytest.mark.parametrize("failing", ["write", "close"])
def test_lock_is_not_held_when_its_record_cannot_be_written(monkeypatch, tmp_path, failing):
    dst = tmp_path / "out"
    real_close = os.close

    def write(fd, data):
        raise OSError(errno.ENOSPC, "No space left on device")

    def close(fd):
        real_close(fd)
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(os, failing, write if failing == "write" else close)
    with pytest.raises(OSError, match=r"No space|Input/output"), folders.swap_lock(dst):
        pytest.fail("not locked")
    assert folders.path_key(str(folders.lock_path(dst))) not in folders._HELD_LOCKS


def test_a_run_never_removes_a_lock_it_does_not_own(monkeypatch, home):
    """Its lock taken over meanwhile (another run judged it stale): the other one's stays."""
    project = _setup(home, monkeypatch)
    lock = project / ".clips.cutpoint-lock"
    theirs = _lock_record(4321)

    def export(src, info, start, end, out, *_a, **_kw):
        out.write_bytes(b"new")
        lock.write_bytes(theirs)

    monkeypatch.setattr(clips, "export_clip_checked", export)
    assert cli.main(_argv("clips", project, "--force")) == 0
    assert lock.read_bytes() == theirs


def _failing_lock_open(monkeypatch, err: OSError, times: int | None = None) -> list[int]:
    """``os.open`` of a lock file raises ``err`` (the first ``times`` calls; None: always)."""
    real_open = os.open
    calls: list[int] = []

    def open_(path, *a, **kw):
        if str(path).endswith(".cutpoint-lock"):
            calls.append(1)
            if times is None or len(calls) <= times:
                raise err
        return real_open(path, *a, **kw)

    monkeypatch.setattr(os, "open", open_)
    return calls


@pytest.mark.parametrize("kind", ["read-only-fs", "no-permission"])
@pytest.mark.usefixtures("no_sleep")
def test_assemble_of_a_folder_whose_parent_is_read_only_runs_without_a_lock(
    monkeypatch, home, caplog, kind
):
    """Nothing can be staged next to such a folder, so there is nothing to protect."""
    project = _setup(home, monkeypatch)
    if kind == "read-only-fs":
        _failing_lock_open(monkeypatch, OSError(errno.EROFS, "Read-only file system"))
    else:  # the lock cannot be created and neither can any other file there
        _failing_lock_open(monkeypatch, PermissionError(errno.EACCES, "Permission denied"))
        monkeypatch.setattr(folders, "_dir_writable", lambda _folder: False)
    monkeypatch.setattr(assemble, "_write_mp4", lambda *_a: project / "final.mp4")
    caplog.set_level("INFO")
    assert cli.main(["assemble", str(project / "clips")]) == 0
    assert "Not locking" in caplog.text
    _only_original_folders(project)


@pytest.mark.usefixtures("no_sleep")
def test_lock_that_is_briefly_not_creatable_is_retried_and_taken(monkeypatch, home):
    """Windows: a lock another run is removing is "delete pending" for a moment."""
    project = _setup(home, monkeypatch)
    calls = _failing_lock_open(monkeypatch, PermissionError(errno.EACCES, "Access denied"), 1)
    held = []
    monkeypatch.setattr(
        assemble, "_write_mp4", lambda *_a: held.append(lock_file(project).exists())
    )
    assert cli.main(["assemble", str(project / "clips")]) == 0
    assert len(calls) == 2
    assert held == [True]
    _only_original_folders(project)


@pytest.mark.usefixtures("no_sleep")
def test_lock_not_creatable_in_a_writable_folder_stops_the_run(monkeypatch, home, caplog):
    project = _setup(home, monkeypatch)
    _failing_lock_open(monkeypatch, PermissionError(errno.EACCES, "Access denied"))
    monkeypatch.setattr(assemble, "_write_mp4", lambda *_a: pytest.fail("assembled"))
    assert cli.main(["assemble", str(project / "clips")]) == 1
    assert f"Cannot create the lock file {lock_file(project)}" in _errors(caplog)


def lock_file(project: Path) -> Path:
    return project / ".clips.cutpoint-lock"


@pytest.fixture
def win_pid_alive(monkeypatch):
    """:func:`procs.pid_alive` takes its Windows branch: on Windows as it is; elsewhere with a
    stand-in kernel32 that has every process running (STILL_ACTIVE), so the creation-time
    comparison runs on POSIX too. The tests patch ``procs._win_created``."""
    if sys.platform == "win32":
        return
    import ctypes  # noqa: PLC0415

    class Kernel32:
        """The calls pid_alive makes; ``argtypes``/``restype`` are set on these as attributes."""

        def __init__(self, *_a, **_kw) -> None:
            self.OpenProcess = lambda access, inherit, pid: 1
            self.GetExitCodeProcess = self._exit_code
            self.CloseHandle = lambda handle: 1

        @staticmethod
        def _exit_code(handle, code) -> int:
            code._obj.value = 259  # STILL_ACTIVE; ``code`` is ctypes.byref(DWORD)
            return 1

    monkeypatch.setattr(procs, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ctypes, "WinDLL", Kernel32, raising=False)


@pytest.mark.usefixtures("win_pid_alive")
@pytest.mark.parametrize(("offset", "alive"), [(-60.0, True), (60.0, False)])
def test_pid_alive_takes_a_process_created_after_the_lock_for_another_one(
    monkeypatch, offset, alive
):
    """A running process with the lock's id, created after the lock was written, got the id
    after the lock's own process ended."""
    written = time.time()
    monkeypatch.setattr(procs, "_win_created", lambda _k32, _h: written + offset)
    assert procs.pid_alive(os.getpid(), written) is alive
    assert procs.pid_alive(os.getpid())  # no time to compare: running


@pytest.mark.usefixtures("win_pid_alive")
@pytest.mark.parametrize(
    ("offset", "alive"),
    [(0.005, True), (procs._CREATED_SLACK, True), (procs._CREATED_SLACK + 0.5, False)],
)
def test_pid_alive_allows_clock_slack_after_the_lock(monkeypatch, offset, alive):
    """A lock written right after its process started is not a reused id."""
    written = 1_000_000.0
    monkeypatch.setattr(procs, "_win_created", lambda _k32, _h: written + offset)
    assert procs.pid_alive(os.getpid(), written) is alive


@pytest.mark.parametrize("raw", [b"{", b"[" * 100_000 + b"]" * 100_000], ids=["garbled", "deep"])
def test_a_lock_nested_too_deeply_is_a_garbled_one(raw):
    """No record: :func:`folders._lock_stale` then judges it by its age, as for a garbled one."""
    assert folders._parse_lock(raw) is None


@pytest.mark.parametrize("raw", ["{", "[" * 100_000 + "]" * 100_000], ids=["garbled", "deep"])
def test_a_resume_record_nested_too_deeply_is_no_valid_record(tmp_path, raw):
    (tmp_path / folders.RESUME_FILE).write_text(raw, encoding="utf-8")
    assert folders._read_record(tmp_path) == {}


def test_stale_lock_check_passes_the_locks_mtime(monkeypatch, tmp_path):
    lock = tmp_path / ".x.cutpoint-lock"
    lock.write_bytes(_lock_record(4321))
    seen = []
    monkeypatch.setattr(procs, "pid_alive", lambda pid, not_after=None: seen.append(not_after))
    folders._lock_stale(lock, json.loads(lock.read_bytes()))
    assert seen == [lock.stat().st_mtime]


def test_owner_alive_is_the_one_rule_of_locks_and_run_records(monkeypatch, tmp_path):
    """A402: another host cannot be told (alive); this process: ``held``; any other process:
    :func:`procs.pid_alive` with the file's mtime (None once the file is gone)."""
    rec = tmp_path / "progress.json"
    rec.write_bytes(b"{}")
    seen = []
    monkeypatch.setattr(procs, "pid_alive", lambda pid, t=None: seen.append((pid, t)) or False)
    here = socket.gethostname()
    assert folders.owner_alive(4321, f"not-{here}", rec, False) is True
    assert folders.owner_alive(os.getpid(), here, rec, True) is True
    assert folders.owner_alive(os.getpid(), here, rec, False) is False
    assert seen == []
    assert folders.owner_alive(4321, here, rec, True) is False
    assert folders.owner_alive(4321, here, tmp_path / "gone", True) is False
    assert seen == [(4321, rec.stat().st_mtime), (4321, None)]


def test_pid_alive_counts_a_process_it_cannot_open_as_alive():
    """Windows: the System process (4) cannot be opened (access denied); POSIX: init (1)
    belongs to root, so signal 0 is refused (EPERM)."""
    if sys.platform != "win32" and os.geteuid() == 0:
        pytest.skip("root may signal init")
    assert procs.pid_alive(4 if sys.platform == "win32" else 1)


def test_stale_lock_replaced_meanwhile_by_a_live_one_is_left_alone(monkeypatch, home):
    """Judged stale from an old reading, the lock on disk is another run's fresh one by the
    time it is taken over: it stays unchanged and the run stops. #1928: it was moved aside and
    put back, and a third run that took the lock in between had it replaced (two holders)."""
    project = _setup(home, monkeypatch)
    lock = lock_file(project)
    live = _lock_record(1111)
    lock.write_bytes(live)
    old = _lock_record(4321)
    monkeypatch.setattr(folders, "_read_lock", lambda _p: (old, json.loads(old)))
    monkeypatch.setattr(procs, "pid_alive", lambda pid, not_after=None: False)
    third: list[bool] = []

    def moving(real):
        def move(src, *a, **kw):
            result = real(src, *a, **kw)
            if Path(src) == lock and not lock.exists():  # a third run starts right then
                with suppress(FolderBusyError), folders.swap_lock(project / "clips"):
                    third.append(True)
            return result

        return move

    monkeypatch.setattr(os, "replace", moving(os.replace))
    monkeypatch.setattr(os, "rename", moving(os.rename))
    with pytest.raises(FolderBusyError), folders.swap_lock(project / "clips"):
        pytest.fail("locked")
    assert lock.read_bytes() == live
    assert third == []
    assert [p.name for p in project.glob(f"{lock.name}*")] == [lock.name]


@pytest.mark.slow
def test_pid_alive_sees_a_child_exit():
    """The Windows path (OpenProcess + GetExitCodeProcess) or os.kill(pid, 0) elsewhere."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert procs.pid_alive(child.pid)
    finally:
        child.kill()
        child.wait()
    assert not procs.pid_alive(child.pid)
    assert not procs.pid_alive(0)


def test_manifest_records_each_clips_size_and_that_cutpoint_wrote_it(monkeypatch, home):
    project = _setup(home, monkeypatch)
    clips_dir = project / "clips"
    for argv in (_argv("clips", project, "--force"), _argv("extend", project, "--force")):
        assert cli.main(argv) == 0
        data = json.loads((clips_dir / "manifest.json").read_text(encoding="utf-8"))
        assert data["generator"] == "cutpoint"
        assert [(e["file"], e["size"]) for e in data["clips"]] == [(n, 3) for n in NAMES]


def _sized_set(project: Path) -> Path:
    """The old clips get distinct sizes, recorded in their manifest entries."""
    clips_dir = project / "clips"
    path = clips_dir / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for i, e in enumerate(data["clips"]):
        (clips_dir / e["file"]).write_bytes(b"old" * (i + 2))
        e["size"] = 3 * (i + 2)
    path.write_text(json.dumps(data), encoding="utf-8")
    stamp_manifest(clips_dir)
    return clips_dir


def test_clips_force_names_a_clip_renamed_during_review_as_its_own(monkeypatch, home, caplog):
    project = _setup(home, monkeypatch)
    clips_dir = _sized_set(project)
    (clips_dir / "003_c.mp4").rename(clips_dir / "001b_c.mp4")  # moved up during review
    (clips_dir / "009_mine.mp4").write_bytes(b"mine")
    assert cli.main(_argv("clips", project, "--force")) == 0
    warnings = _warnings(caplog)
    assert "001b_c.mp4" in warnings and "009_mine.mp4" in warnings
    assert (clips_dir / "001b_c.mp4").read_bytes() == b"old" * 4  # kept, never deleted
    assert (clips_dir / "009_mine.mp4").read_bytes() == b"mine"


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("renamed", {"001b.mp4": "003_c.mp4"}),
        ("copy", {}),  # the exported clip is still there: the copy is not it
        ("same-size-entries", {}),
        ("same-size-clips", {}),
        ("no-size", {}),  # written before sizes were recorded: by name only
    ],
)
def test_manifest_entries_recognises_a_renamed_clip_only_when_unambiguous(tmp_path, case, expected):
    entries = [
        {"file": "001_a.mp4", "size": 1},
        {"file": "002_b.mp4", "size": 2},
        {"file": "003_c.mp4", "size": 3},
    ]
    write(tmp_path / "001_a.mp4", b"a")
    write(tmp_path / "001b.mp4", b"ccc")
    if case == "copy":
        write(tmp_path / "003_c.mp4", b"ccc")
        expected = {"003_c.mp4": "003_c.mp4"}
    elif case == "same-size-entries":
        entries[1]["size"] = 3
    elif case == "same-size-clips":
        write(tmp_path / "001c.mp4", b"ccc")
    elif case == "no-size":
        del entries[2]["size"]
    write(tmp_path / "manifest.json", json.dumps({"clips": entries}))
    found = planning.manifest_entries(tmp_path, sorted(tmp_path.glob("*.mp4")))
    assert {n: e["file"] for n, e in found.items()} == {"001_a.mp4": "001_a.mp4", **expected}


@pytest.mark.parametrize(("key", "matched"), [(str.lower, False), (str, True)])
def test_manifest_entries_counts_a_case_variant_on_disk_as_the_listed_clip(
    tmp_path, monkeypatch, key, matched
):
    """On a case-insensitive file system (path_key folds case) the listed ``003_C.mp4`` is the
    ``003_c.mp4`` on disk, so ``x.mp4`` of the same size is not it renamed; on a
    case-sensitive one the listed clip is gone. Patched, so both run on every OS."""
    monkeypatch.setattr(planning, "path_key", lambda p, _folder=None: key(p))
    write(tmp_path / "003_c.mp4", b"ccc")
    write(tmp_path / "x.mp4", b"ccc")
    write(tmp_path / "manifest.json", json.dumps({"clips": [{"file": "003_C.mp4", "size": 3}]}))
    found = planning.manifest_entries(tmp_path, [tmp_path / "x.mp4"])
    assert ("x.mp4" in found) is matched


def test_assemble_reads_the_baked_fade_of_a_renamed_clip(tmp_path):
    entries = [{"file": "001_a.mp4", "size": 1, "audio_fade": 0.25}]
    entries.append({"file": "002_b.mp4", "size": 2, "audio_fade": 0.5})
    write(tmp_path / "manifest.json", json.dumps({"clips": entries}))
    files = [write(tmp_path / "001_a.mp4", b"a"), write(tmp_path / "000_b.mp4", b"bb")]
    files.append(write(tmp_path / "003_mine.mp4", b"mine"))
    assert assemble.baked_fades(tmp_path, files) == [0.25, 0.5, 0.0]


def _source_in_clips_folder(project: Path) -> Path:
    """Every clip of the manifest is cut from ``clips/footage.mp4``."""
    clips_dir = project / "clips"
    src = clips_dir / "footage.mp4"
    src.write_bytes(b"precious source")
    for n in NAMES:
        _point_manifest_at(clips_dir, n, src)
    return src


def test_extend_names_a_source_in_the_clips_folder_as_a_source(monkeypatch, home, caplog):
    project = _setup(home, monkeypatch)
    src = _source_in_clips_folder(project)
    argv = ["extend", str(project / "clips"), "--seconds", "1", "--no-speech-aware"]
    assert cli.main([*argv, "--out", str(project / "out")]) == 0
    warnings = _warnings(caplog)
    assert "footage.mp4: a source of these clips" in warnings
    assert "added by hand" not in warnings
    caplog.clear()
    assert cli.main([*argv, "--out", str(project / "clips"), "--force"]) == 0  # in place
    warnings = _warnings(caplog)
    assert "Kept footage.mp4" in warnings
    assert "added by hand" not in warnings
    assert src.read_bytes() == b"precious source"


def test_extend_names_a_clip_renamed_during_review(monkeypatch, home, caplog):
    project = _setup(home, monkeypatch)
    clips_dir = _sized_set(project)
    (clips_dir / "003_c.mp4").rename(clips_dir / "001b_c.mp4")
    argv = ["extend", str(clips_dir), "--seconds", "1", "--no-speech-aware"]
    assert cli.main([*argv, "--out", str(project / "out")]) == 0
    warnings = _warnings(caplog)
    assert "001b_c.mp4" in warnings and "renamed during review" in warnings
    caplog.clear()
    assert cli.main([*argv, "--out", str(clips_dir), "--force"]) == 0  # in place: it stays
    assert "001b_c.mp4" in _warnings(caplog)
    assert (clips_dir / "001b_c.mp4").read_bytes() == b"old" * 4


@pytest.mark.parametrize("cmd", ["clips", "extend-out"])
@pytest.mark.parametrize(
    "manifest",
    [{"generator": "resolve", "clips": [{"file": "001_a.mp4"}]}, {"name": "My app"}, [1, 2]],
    ids=["other-generator", "other-shape", "not-an-object"],
)
def test_force_refuses_a_manifest_cutpoint_did_not_write(monkeypatch, home, caplog, cmd, manifest):
    project = _setup(home, monkeypatch)
    out = project / ("clips" if cmd == "clips" else "out")
    if cmd == "clips":  # the old clips stay: the manifest is checked before them
        argv = _argv("clips", project, "--force")
    else:
        argv = [*_argv("extend", project)[:-1], str(out), "--force"]
    write(out / "manifest.json", json.dumps(manifest))
    write(out / "notes.txt", "keep")
    before = _snapshot(out)
    exported = []
    monkeypatch.setattr(clips, "export_clip_checked", lambda *a, **_kw: exported.append(a))
    monkeypatch.setattr(extend, "export_clip_checked", lambda *a, **_kw: exported.append(a))
    assert cli.main(argv) == 1
    errors = _errors(caplog)
    assert (
        f"Cannot replace the clips in {out}: Cutpoint cannot tell that they are its own" in errors
    )
    assert "Rename the folder, or use --out with a new one" in errors
    assert not exported
    assert _snapshot(out) == before
    assert sorted(p.name for p in project.iterdir() if p.name.startswith(".")) == []


# --- staged_dir(direct_if_empty) and retry_locked(locked=) ---


def test_failed_direct_export_into_an_empty_mount_keeps_the_clips_already_written(
    monkeypatch, home, caplog
):
    """#160: an empty folder that cannot be swapped is exported into directly; a failing
    export leaves the earlier clips (nothing was replaced) and no staging folder or warning."""
    project = _setup(home, monkeypatch)
    clips_dir = project / "clips"
    shutil.rmtree(clips_dir)
    clips_dir.mkdir()
    real_rename = Path.rename

    def rename(self, target):
        if self.name == folders._SWAP_PROBE:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    calls = []

    def export(src, info, start, end, out, *_a, **_kw):
        calls.append(out)
        if len(calls) == 2:
            raise FFmpegError("ffmpeg failed (exit 1)")
        out.write_bytes(b"new")

    monkeypatch.setattr(clips, "export_clip_checked", export)
    assert cli.main(_argv("clips", project)) == 1
    assert len(calls) == 2
    assert [p.name for p in clips_dir.glob("001_*")] != []
    assert not (project / ".clips.cutpoint-tmp").exists()
    assert "Could not remove" not in caplog.text


@pytest.mark.parametrize("retry", [True, False])
@pytest.mark.usefixtures("no_sleep")
def test_retry_locked_predicate_picks_what_is_retried_and_reraises_the_last_unchanged(
    tmp_path, retry
):
    errs = [_locked(32) for _ in range(cache.REPLACE_ATTEMPTS)]
    calls = []

    def op():
        calls.append(1)
        raise errs[len(calls) - 1]

    with pytest.raises(OSError) as exc:
        cache.retry_locked(op, tmp_path / "x", "remove", lambda e: retry)
    tries = cache.REPLACE_ATTEMPTS if retry else 1
    assert exc.value is errs[tries - 1]  # not reworded, though winerror 32 would be
    assert len(calls) == tries


@pytest.mark.parametrize(
    ("error", "parts"),
    [
        # the folder, why it is there, the cause, what to do about it
        (
            _locked(32),
            ["Cannot remove {p}", "open in another program", "The process cannot access"],
        ),
        (
            OSError(errno.EIO, "Input/output error"),
            ["Cannot remove {p}", "Input/output error"],
        ),
    ],
)
@pytest.mark.usefixtures("no_sleep")
def test_remove_leftover_messages(monkeypatch, tmp_path, error, parts):

    def rmtree(*_a, **_kw):
        raise error

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    expected_type = PermissionError if isinstance(error, PermissionError) else OSError
    with pytest.raises(expected_type) as exc:
        folders._remove_leftover(tmp_path, "why")
    assert type(exc.value) is expected_type
    for part in parts:
        assert part.format(p=tmp_path) in str(exc.value)
    assert exc.value.__cause__ is error


def test_extract_audio_leaves_no_temp_wav_when_ffmpeg_fails_midway(monkeypatch, tmp_path):
    """The interrupt that waits for ffmpeg first is the test after the _Child runner tests."""
    dst = tmp_path / "cache" / "a.wav"
    exc = FFmpegError("ffmpeg failed")

    def run(args, *_a, **_kw):
        Path(args[-1]).write_bytes(b"partial")  # ffmpeg had started writing
        raise exc

    monkeypatch.setattr(ffmpeg_utils, "run_progress", run)
    with pytest.raises(FFmpegError) as err:
        ffmpeg_utils.extract_audio(tmp_path / "a.mp4", dst, media_info(tmp_path / "a.mp4"))
    assert err.value is exc
    assert list(dst.parent.iterdir()) == []


# --- #199: an interrupted ffmpeg exits before its partial output is removed ---


class _Child:
    """Stand-in for the ffmpeg ``Popen`` of ``run`` and ``run_progress``; it never sleeps.

    The first ``communicate`` or ``wait`` (``run_progress`` reads ``stdout`` in a thread and
    waits) raises ``raises`` once (then it is running). The child exits ``exits_after`` s
    into a ``wait`` (None: only when killed, never when ``unkillable``); ``on_exit`` runs as it
    exits. ``calls`` records wait/kill/close.
    """

    def __init__(self, raises=None, exits_after=0.0, unkillable=False, on_exit=None) -> None:
        self.raises, self.exits_after = raises, exits_after
        self.unkillable, self.on_exit = unkillable, on_exit
        self.returncode = None
        self.calls: list[tuple] = []
        self.stdout = self  # run_progress reads and closes it
        self.stderr = None  # as a real Popen whose stderr is no pipe

    def _raise_once(self) -> None:
        if self.raises is not None:
            err, self.raises = self.raises, None
            raise err

    def __iter__(self):
        return iter(["out_time_us=1000000\n"])

    def close(self) -> None:
        self.calls.append(("close",))

    def communicate(self, timeout=None):
        self._raise_once()
        self.wait()
        return "", ""

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self._raise_once()
        self.calls.append(("wait", timeout))
        if self.returncode is None:
            if self.exits_after is None or (timeout is not None and timeout < self.exits_after):
                raise subprocess.TimeoutExpired("ffmpeg", timeout)
            self._exit(0)
        return self.returncode

    def kill(self) -> None:
        self.calls.append(("kill",))
        if not self.unkillable:
            self._exit(-9)

    def _exit(self, code: int) -> None:
        self.returncode = code
        if self.on_exit is not None:
            self.on_exit()


@pytest.fixture
def child(monkeypatch):
    """Every ffmpeg started is ``state.proc``; its argv is ``state.cmd``."""
    state = SimpleNamespace(proc=_Child(), cmd=None)
    # the grace as one wait: these pin the policy; its steps: tests/test_prompt_interrupt.py
    monkeypatch.setattr(procs, "STEP_S", float("inf"))

    def popen(cmd, **_kw):
        state.cmd = cmd
        return state.proc

    monkeypatch.setattr(ffmpeg_utils, "find_tool", lambda name: name)
    monkeypatch.setattr(ffmpeg_utils.subprocess, "Popen", popen)
    return state


_RUNNERS = {
    "run": lambda: ffmpeg_utils.run(["ffmpeg", "-i", "x.mp4", "out.mp4"]),
    "run_progress": lambda: ffmpeg_utils.run_progress(["ffmpeg", "-i", "x.mp4", "o.mp4"], 9, "t"),
}
# the wait for an interrupted child: run()'s get the shorter grace (their output is removed)
_SOFT = {"run": ("wait", procs.INTERRUPT_GRACE_S), "run_progress": ("wait", procs.SOFT_STOP_S)}


def _waits_and_kills(proc: _Child) -> list[tuple]:
    return [c for c in proc.calls if c[0] != "close"]


@pytest.mark.parametrize("runner", _RUNNERS)
def test_interrupted_ffmpeg_is_waited_for_and_the_interrupt_reraised(child, runner):
    """It got the Ctrl+C too and exits within its grace: no kill."""
    exc = KeyboardInterrupt()
    child.proc = _Child(raises=exc, exits_after=_SOFT[runner][1] / 2)
    with pytest.raises(KeyboardInterrupt) as err:
        _RUNNERS[runner]()
    assert err.value is exc
    assert _waits_and_kills(child.proc) == [_SOFT[runner]]
    assert child.proc.returncode == 0


@pytest.mark.parametrize("runner", _RUNNERS)
@pytest.mark.parametrize("unkillable", [False, True], ids=["killed", "unkillable"])
def test_interrupted_ffmpeg_still_running_after_soft_stop_is_killed(child, runner, unkillable):
    """Still running after its grace: killed and waited for (SOFT_STOP_S), bounded both times."""
    exc = KeyboardInterrupt()
    child.proc = _Child(raises=exc, exits_after=None, unkillable=unkillable)
    with pytest.raises(KeyboardInterrupt) as err:
        _RUNNERS[runner]()
    assert err.value is exc
    assert _waits_and_kills(child.proc) == [_SOFT[runner], ("kill",), _SOFT["run_progress"]]
    assert (child.proc.returncode is None) is unkillable


@pytest.mark.parametrize("runner", _RUNNERS)
def test_ffmpeg_is_killed_at_once_on_other_errors(child, runner):
    """Not an interrupt: the child got no signal, so it is killed without the soft wait."""
    exc = MemoryError()
    child.proc = _Child(raises=exc, exits_after=None)
    with pytest.raises(MemoryError) as err:
        _RUNNERS[runner]()
    assert err.value is exc
    assert _waits_and_kills(child.proc) == [("kill",), ("wait", procs.SOFT_STOP_S)]


_HOLDS_STDOUT = """\
import subprocess, sys
sys.stdout.write("out_time_us=2500000\\nprogress=end\\n")
sys.stdout.flush()
# A grandchild that inherits stdout and outlives this process, until the test lets it go.
subprocess.Popen([sys.executable, "-c", sys.argv[1], sys.argv[2]], stdout=sys.stdout)
"""
_WAITS_FOR_FLAG = """\
import os, sys, time
deadline = time.monotonic() + 60
while not os.path.exists(sys.argv[1]) and time.monotonic() < deadline:
    time.sleep(0.05)
"""


@pytest.mark.slow
def test_run_progress_returns_when_ffmpeg_exits_while_another_process_holds_its_stdout(
    monkeypatch, tmp_path
):
    """#338: EOF on the progress pipe waits for every holder; the exit of ffmpeg is enough."""
    flag = tmp_path / "release"
    argv = [sys.executable, "-c", _HOLDS_STDOUT, _WAITS_FOR_FLAG, str(flag)]
    monkeypatch.setattr(ffmpeg_utils, "_command", lambda tool, args: argv)
    t0 = time.monotonic()
    try:
        res = ffmpeg_utils.run_progress(["ffmpeg", "out.wav"], 2.5, "t")
        elapsed = time.monotonic() - t0
    finally:
        flag.touch()  # the grandchild exits
    assert res.out_time == 2.5
    assert elapsed < ffmpeg_utils.PROGRESS_DRAIN_S + 20  # it held the pipe for up to 60 s


def test_interrupted_extract_audio_removes_its_temp_wav_after_ffmpeg_exits(
    monkeypatch, tmp_path, child
):
    """Like Windows: the .tmp.wav cannot be removed while ffmpeg is running."""
    dst = tmp_path / "cache" / "a.wav"
    child.proc = _Child(
        raises=KeyboardInterrupt(),
        exits_after=1.0,
        on_exit=lambda: Path(child.cmd[-1]).write_bytes(b"finalized"),
    )
    unlink = Path.unlink

    def locked_unlink(self, *a, **kw):
        if child.proc.returncode is None:
            raise PermissionError(errno.EACCES, "in use by ffmpeg", str(self))
        unlink(self, *a, **kw)

    monkeypatch.setattr(Path, "unlink", locked_unlink)
    dst.parent.mkdir()
    with pytest.raises(KeyboardInterrupt):
        ffmpeg_utils.extract_audio(tmp_path / "a.mp4", dst, media_info(tmp_path / "a.mp4"))
    assert child.cmd[-1].endswith(".tmp.wav")
    assert list(dst.parent.iterdir()) == []
