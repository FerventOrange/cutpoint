"""The tested ffmpeg build (cutpoint.ffmpeg_build): its install, the lookup and the warning."""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from cutpoint import capabilities, cli, ffmpeg_build, ffmpeg_utils, reset_state
from cutpoint.errors import DownloadError, FFmpegNotFoundError

EXE = ".exe" if sys.platform == "win32" else ""
REAL_ARM = ffmpeg_build.arm  # conftest stubs it
VERSION = "9.9-tested"


def banner(name: str, version: str = VERSION) -> bytes:
    return f"{name} version {version} Copyright (c)".encode()


def archive_bytes(kind: str, version: str = VERSION, extra: dict[str, bytes] | None = None):
    files = {
        f"top/bin/ffmpeg{EXE}": banner("ffmpeg", version),
        f"top/bin/ffprobe{EXE}": banner("ffprobe", version),
        f"top/bin/ffplay{EXE}": b"not needed",
        "top/bin/avcodec-63.dll": b"dll",
        "top/LICENSE.txt": b"GPL",
        "top/doc/ffmpeg.html": b"doc",
        **(extra or {}),
    }
    out = io.BytesIO()
    if kind == "zip":
        with zipfile.ZipFile(out, "w") as zf:
            for name, data in files.items():
                zf.writestr(name, data)
    else:
        with tarfile.open(fileobj=out, mode="w:xz") as tf:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return out.getvalue()


@pytest.fixture(autouse=True)
def fake_programs(monkeypatch):
    """A program's "output" is its file's text."""

    def run(cmd, **_):
        return SimpleNamespace(returncode=0, stdout=Path(cmd[0]).read_text())

    monkeypatch.setattr(
        ffmpeg_build,
        "subprocess",
        SimpleNamespace(
            run=run, DEVNULL=subprocess.DEVNULL, SubprocessError=subprocess.SubprocessError
        ),
    )
    for name in ("CUTPOINT_FFMPEG", "CUTPOINT_FFPROBE"):
        monkeypatch.delenv(name, raising=False)


def pin(monkeypatch, tmp_path: Path, kind: str = "zip", **kw) -> ffmpeg_build.Build:
    """Pin a small archive, served from a file, as this system's build."""
    data = archive_bytes(kind, **kw)
    suffix = "zip" if kind == "zip" else "tar.xz"
    served = tmp_path / "served" / f"ffmpeg-{hashlib.sha256(data).hexdigest()[:6]}.{suffix}"
    served.parent.mkdir(exist_ok=True)
    served.write_bytes(data)
    build = ffmpeg_build.Build(
        VERSION, served.as_uri(), len(data), hashlib.sha256(data).hexdigest()
    )
    monkeypatch.setattr(ffmpeg_build, "build_for_here", lambda: build)
    return build


def on_path(monkeypatch, tmp_path: Path, ffmpeg: str = "7.1", ffprobe: str = "7.1") -> Path:
    """Only these ffmpeg and ffprobe on PATH."""
    folder = tmp_path / "other"
    folder.mkdir(exist_ok=True)
    for name, version in (("ffmpeg", ffmpeg), ("ffprobe", ffprobe)):
        exe = folder / f"{name}{EXE}"
        exe.write_bytes(banner(name, version))
        exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(folder))
    reset_state()
    return folder


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_setup_installs_the_build_and_cutpoint_uses_it_before_path(monkeypatch, tmp_path, kind):
    other = on_path(monkeypatch, tmp_path)
    build = pin(monkeypatch, tmp_path, kind)
    assert Path(ffmpeg_utils.find_tool("ffmpeg")).parent == other
    assert cli.main(["setup", "--only", "ffmpeg"]) == 0
    reset_state()
    folder = ffmpeg_build.root() / build.name
    assert Path(ffmpeg_utils.find_tool("ffmpeg")) == folder / "bin" / f"ffmpeg{EXE}"
    assert Path(ffmpeg_utils.find_tool("ffprobe")) == folder / "bin" / f"ffprobe{EXE}"
    kept = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    assert kept == {
        f"bin/ffmpeg{EXE}",
        f"bin/ffprobe{EXE}",
        "bin/avcodec-63.dll",
        "LICENSE",
        ffmpeg_build.MARKER,
    }
    assert [p.name for p in ffmpeg_build.root().iterdir()] == [build.name]  # no archive, no temp


def test_an_archive_put_there_by_hand_needs_no_network(monkeypatch, tmp_path):
    build = pin(monkeypatch, tmp_path)
    ffmpeg_build.root().mkdir(parents=True)
    (tmp_path / "served" / build.archive).rename(ffmpeg_build.root() / build.archive)
    ffmpeg_build.install()
    assert ffmpeg_build.installed_tool("ffmpeg")


def test_a_failed_download_names_the_archive_and_the_folder(monkeypatch, tmp_path):
    build = pin(monkeypatch, tmp_path)
    (tmp_path / "served" / build.archive).unlink()
    with pytest.raises(DownloadError) as err:
        ffmpeg_build.install()
    assert build.url in str(err.value) and str(ffmpeg_build.root()) in str(err.value)
    assert ffmpeg_build.installed_tool("ffmpeg") is None


def test_a_build_that_does_not_run_here_is_not_installed(monkeypatch, tmp_path):
    pin(monkeypatch, tmp_path, version="other")
    with pytest.raises(DownloadError, match="does not run on this computer"):
        ffmpeg_build.install()
    assert ffmpeg_build.installed_tool("ffmpeg") is None
    assert not [p for p in ffmpeg_build.root().iterdir() if p.is_dir()]


def test_setup_repairs_a_damaged_install_and_leaves_a_good_one(monkeypatch, tmp_path):
    pin(monkeypatch, tmp_path)
    ffmpeg_build.install()
    ffmpeg, ffprobe = ffmpeg_build.programs()
    stamp = ffmpeg.stat().st_mtime_ns
    ffmpeg_build.install()
    assert ffmpeg.stat().st_mtime_ns == stamp
    ffprobe.unlink()
    assert ffmpeg_build.installed_tool("ffmpeg") is None  # never one of the two
    ffmpeg_build.install()
    assert ffmpeg_build.installed_tool("ffprobe") == ffprobe


def test_a_delete_stopped_by_a_locked_file_keeps_the_build_cutpoints(monkeypatch, tmp_path):
    pin(monkeypatch, tmp_path)
    ffmpeg_build.install()
    ffmpeg, ffprobe = ffmpeg_build.programs()
    folder = ffmpeg.parent.parent
    ffprobe.unlink()
    rmtree = shutil.rmtree

    def locked_rmtree(path, ignore_errors=False, **kw):  # NTFS: the marker goes first
        (Path(path) / ffmpeg_build.MARKER).unlink(missing_ok=True)
        if not ignore_errors:
            raise PermissionError(13, "in use", str(path))
        rmtree(path, ignore_errors=True)

    monkeypatch.setattr(ffmpeg_build.shutil, "rmtree", locked_rmtree)
    ffmpeg_build.install()
    monkeypatch.setattr(ffmpeg_build.shutil, "rmtree", rmtree)
    assert (folder / ffmpeg_build.MARKER).is_file()
    assert ffmpeg_build.installed_tool("ffprobe") == ffprobe


def test_a_failed_rename_leaves_the_broken_build_and_its_marker(monkeypatch, tmp_path):
    pin(monkeypatch, tmp_path)
    ffmpeg_build.install()
    ffmpeg, ffprobe = ffmpeg_build.programs()
    folder = ffmpeg.parent.parent
    ffprobe.unlink()
    replace = os.replace

    def locked_replace(src, dst):
        if Path(src) == folder:
            raise PermissionError(13, "in use", str(src))
        replace(src, dst)

    monkeypatch.setattr(ffmpeg_build.os, "replace", locked_replace)
    with pytest.raises(PermissionError):
        ffmpeg_build.install()
    monkeypatch.setattr(ffmpeg_build.os, "replace", replace)
    assert (folder / ffmpeg_build.MARKER).is_file() and ffmpeg.is_file()
    ffmpeg_build.install()  # a later setup still repairs it
    assert ffmpeg_build.installed_tool("ffprobe") == ffprobe


def test_a_new_build_replaces_the_older_one(monkeypatch, tmp_path):
    old = pin(monkeypatch, tmp_path)
    ffmpeg_build.install()
    new = pin(monkeypatch, tmp_path, extra={"top/bin/new.dll": b"x"})
    assert ffmpeg_build.installed_tool("ffmpeg") is None
    ffmpeg_build.install()
    assert old.name != new.name
    assert [p.name for p in ffmpeg_build.root().iterdir()] == [new.name]


def test_folders_cutpoint_did_not_make_survive_install(monkeypatch, tmp_path):
    """A user's own ffmpeg in the tools folder (C:\\tools\\ffmpeg\\bin) is not Cutpoint's to remove."""
    home = ffmpeg_build.root()
    (home / "bin").mkdir(parents=True)
    (home / "bin" / f"ffmpeg{EXE}").write_bytes(b"theirs")
    (home / "my-build" / "bin").mkdir(parents=True)
    leftover = home / f".ffmpeg-old.{'a' * 32}.tmp"  # an install stopped before its marker
    leftover.mkdir()
    build = pin(monkeypatch, tmp_path)
    ffmpeg_build.install()
    assert (home / "bin" / f"ffmpeg{EXE}").read_bytes() == b"theirs"
    assert sorted(p.name for p in home.iterdir()) == sorted(["bin", "my-build", build.name])


def test_a_folder_with_the_build_name_that_cutpoint_did_not_make_is_kept(monkeypatch, tmp_path):
    build = pin(monkeypatch, tmp_path)
    theirs = ffmpeg_build.root() / build.name / "bin"
    theirs.mkdir(parents=True)
    (theirs / "notes.txt").write_text("mine")
    with pytest.raises(DownloadError, match="not a folder Cutpoint made"):
        ffmpeg_build.install()
    assert (theirs / "notes.txt").read_text() == "mine"


def test_plain_setup_installs_the_models_when_ffmpeg_fails(monkeypatch, tmp_path):
    from cutpoint.events import setup  # noqa: PLC0415

    def fail():
        raise DownloadError("Could not download ffmpeg: offline")

    ran = []
    monkeypatch.setattr(ffmpeg_build, "install", fail)
    for name in ("check_python_packages", "install_panns", "install_visual", "install_voice"):
        monkeypatch.setattr(setup, name, lambda name=name: ran.append(name))
    monkeypatch.setattr(setup, "install_whisper", lambda model: ran.append("whisper") or {})
    assert cli.main(["setup"]) == 1
    assert ran == [
        "check_python_packages",
        "whisper",
        "install_panns",
        "install_visual",
        "install_voice",
    ]


def test_the_error_of_setup_without_ffmpeg_says_how_to_retry_it(monkeypatch):
    from cutpoint.events import setup  # noqa: PLC0415

    def fail():
        raise DownloadError("The ffmpeg of x.zip does not run on this computer")

    monkeypatch.setattr(ffmpeg_build, "install", fail)
    monkeypatch.setattr(setup, "install_voice", lambda: None)
    args = SimpleNamespace(only=["ffmpeg", "voice"])
    with pytest.raises(DownloadError) as err:
        setup.run_args(args)
    assert "does not run" in str(err.value) and ffmpeg_build.SETUP_COMMAND in str(err.value)


def test_setup_json_without_a_build_has_the_entry_the_installers_look_for(
    monkeypatch, tmp_path, capsys
):
    """install.sh and install.ps1 fall back to the old install when this exact text is in the
    output of ``setup --only ffmpeg --json``: keep the three in step."""
    monkeypatch.setenv("CUTPOINT_TOOLS_DIR", str(tmp_path))
    monkeypatch.setattr(ffmpeg_build, "build_for_here", lambda: None)
    assert cli.main(["setup", "--only", "ffmpeg", "--json"]) == 0
    out = capsys.readouterr().out
    root = Path(__file__).resolve().parents[1]
    assert '"ffmpeg": {"files": []}' in out
    assert '"ffmpeg": {"files": []}' in (root / "install.sh").read_text(encoding="utf-8")
    assert r'"ffmpeg": \{"files": \[\]\}' in (root / "install.ps1").read_text(encoding="utf-8")


@pytest.mark.parametrize("member", ["top/bin/../../evil", "../bin/evil/x", "/bin/../evil", "evil"])
def test_a_member_outside_the_two_folders_is_not_unpacked(monkeypatch, tmp_path, member):
    pin(monkeypatch, tmp_path, extra={member: b"evil"})
    ffmpeg_build.install()
    assert not [p for p in tmp_path.rglob("*") if p.name in ("evil", "x")]


# ---------- the warning ----------


@pytest.fixture
def armed(monkeypatch):
    monkeypatch.setattr(ffmpeg_build, "arm", REAL_ARM)
    yield
    monkeypatch.setattr(ffmpeg_build, "_armed", False)


def lookup(a=None) -> int:
    for name in ("ffmpeg", "ffprobe"):
        ffmpeg_utils.find_tool(name)
    return 0


def warned(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


def command(monkeypatch) -> None:
    """A CLI command that only looks both programs up."""
    monkeypatch.setattr(cli, "_cmd_paths", lookup)
    assert cli.main(["paths"]) == 0


def test_another_ffmpeg_is_used_with_one_warning_per_command(monkeypatch, tmp_path, caplog, armed):
    pin(monkeypatch, tmp_path)
    folder = on_path(monkeypatch, tmp_path)
    command(monkeypatch)
    (line,) = warned(caplog)
    assert "7.1" in line and str(folder) in line and VERSION in line
    assert "cutpoint setup --only ffmpeg" in line


def test_a_command_without_ffmpeg_does_not_warn(monkeypatch, tmp_path, caplog, armed):
    pin(monkeypatch, tmp_path)
    on_path(monkeypatch, tmp_path)
    assert cli.main(["paths"]) == 0
    assert warned(caplog) == []


def test_the_tested_build_on_path_does_not_warn(monkeypatch, tmp_path, caplog, armed):
    """The Docker image's copy in /usr/local/bin."""
    pin(monkeypatch, tmp_path)
    on_path(monkeypatch, tmp_path, VERSION, VERSION)
    command(monkeypatch)
    assert warned(caplog) == []


def test_programs_of_two_builds_are_both_named(monkeypatch, tmp_path, caplog, armed):
    pin(monkeypatch, tmp_path)
    on_path(monkeypatch, tmp_path, VERSION, "6.1")
    command(monkeypatch)
    (line,) = warned(caplog)
    assert "ffprobe 6.1" in line


def test_an_ffmpeg_chosen_by_variable_beats_the_installed_one_and_warns(
    monkeypatch, tmp_path, caplog, armed
):
    pin(monkeypatch, tmp_path)
    ffmpeg_build.install()
    folder = on_path(monkeypatch, tmp_path)
    monkeypatch.setenv("CUTPOINT_FFMPEG", str(folder / f"ffmpeg{EXE}"))
    command(monkeypatch)
    (line,) = warned(caplog)
    assert "CUTPOINT_FFMPEG chose it" in line
    assert capabilities._ffmpeg_missing() is None  # the user's choice: no banner


def test_no_tested_build_for_the_system_is_no_warning(monkeypatch, tmp_path, caplog, armed):
    monkeypatch.setattr(ffmpeg_build, "build_for_here", lambda: None)
    on_path(monkeypatch, tmp_path)
    command(monkeypatch)
    assert warned(caplog) == []
    assert ffmpeg_build.status()["status"] == "none_for_this_system"
    assert capabilities._ffmpeg_missing() is None
    assert cli.main(["setup", "--only", "ffmpeg"]) == 0


# ---------- capabilities and the UI's banner ----------


def test_capabilities_offers_the_build_until_it_is_installed(monkeypatch, tmp_path):
    build = pin(monkeypatch, tmp_path)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(ffmpeg_utils.sys, "platform", "linux")  # no usual Windows folders
    reset_state()
    with pytest.raises(FFmpegNotFoundError, match="cutpoint setup --only ffmpeg"):
        ffmpeg_utils.find_tool("ffmpeg")
    entry = capabilities._ffmpeg_missing()
    assert entry["component"] == "ffmpeg" and entry["size_bytes"] == build.size


def test_capabilities_lists_another_ffmpeg_and_not_the_installed_build(monkeypatch, tmp_path):
    pin(monkeypatch, tmp_path)
    on_path(monkeypatch, tmp_path)
    assert capabilities._ffmpeg_missing()["command"] == "cutpoint setup --only ffmpeg"
    ffmpeg_build.install()
    reset_state()
    assert capabilities._ffmpeg_missing() is None
