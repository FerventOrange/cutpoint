"""``install.sh`` and ``install.ps1``: an ffmpeg older than 6.1 gets a warning, never a stop (#1900)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.script

ROOT = Path(__file__).resolve().parents[2]
SH = shutil.which("sh")
PWSH = shutil.which("pwsh")

# banner -> too old
CASES = [
    ("ffmpeg version 4.4.2-0ubuntu0.22.04.1", True),
    ("ffmpeg version 5.1.9-0+deb12u1", True),
    ("ffmpeg version 6.0", True),
    ("ffmpeg version 6.1", False),
    ("ffmpeg version 6.1.1-3ubuntu5", False),
    ("ffmpeg version 7.1", False),
    ("ffmpeg version n7.1", False),
    ("ffmpeg version 10.0", False),
    ("ffmpeg version N-12345-gabcdef", False),
    ("ffmpeg version 2025-01-02-git-abc-full_build", False),
    ("", False),
]
IDS = [c[0] or "empty" for c in CASES]


def _fake(tmp_path: Path, name: str, banner: str) -> Path:
    path = tmp_path / name
    path.write_text(f"#!/bin/sh\necho '{banner} Copyright (c) 2000-2026 the FFmpeg developers'\n")
    path.chmod(0o755)
    return path


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CUTPOINT_")}
    env.update(extra)
    return env


def _path_wins(tmp_path: Path, name: str, env: dict[str, str]) -> bool:
    """Whether sh finds the stand-in ``name`` in ``tmp_path`` first (Git's sh on Windows may
    put its own tools ahead of PATH, and then a stand-in cannot be tested)."""
    res = subprocess.run(
        [SH, "-c", f"command -v {name}"], env=env, capture_output=True, text=True,
        timeout=60, check=False, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    return tmp_path.name in res.stdout


@pytest.fixture
def functions(tmp_path) -> Path:
    """install.sh without its last line, so sourcing it defines the functions and runs nothing."""
    text = (ROOT / "install.sh").read_text(encoding="utf-8")
    assert text.rstrip().endswith('main "$@"')
    path = tmp_path / "functions.sh"
    path.write_text(text.rstrip()[: -len('main "$@"')], encoding="utf-8", newline="\n")
    return path


def _check(functions: Path, tmp_path: Path, **env: str) -> tuple[str, str]:
    res = subprocess.run(
        [SH, "-c", '. "$1"; FFMPEG_OLD=0; warn_old_ffmpeg; echo "old=$FFMPEG_OLD rc=$?"', "sh", str(functions)],
        env=_env(tmp_path, **env), capture_output=True, text=True, timeout=60, check=False,
        stdin=subprocess.DEVNULL,
    )  # fmt: skip
    return res.stdout.strip(), res.stderr


@pytest.mark.skipif(SH is None, reason="no sh")
@pytest.mark.parametrize(("banner", "old"), CASES, ids=IDS)
def test_sh_warns_below_6_1_only(functions, tmp_path, banner, old):
    fake = _fake(tmp_path, "ffmpeg", banner)
    out, err = _check(functions, tmp_path, CUTPOINT_FFMPEG=str(fake))
    assert out == f"old={int(old)} rc=0"
    assert ("needs 6.1 or newer" in err) is old


@pytest.mark.skipif(SH is None, reason="no sh")
def test_sh_says_nothing_without_ffmpeg(functions, tmp_path):
    out, err = _check(functions, tmp_path, CUTPOINT_FFMPEG=str(tmp_path / "missing"))
    assert out == "old=0 rc=0"
    assert err == ""


@pytest.mark.skipif(SH is None, reason="no sh")
@pytest.mark.parametrize("piped", [False, True], ids=["file", "piped"])
@pytest.mark.parametrize("lite", [False, True], ids=["full", "lite"])
def test_sh_dry_run_warns_about_an_installed_old_ffmpeg(tmp_path, piped, lite):
    ffmpeg = _fake(tmp_path, "ffmpeg", "ffmpeg version 5.1.9-0+deb12u1")
    ffprobe = _fake(tmp_path, "ffprobe", "ffprobe version 5.1.9-0+deb12u1")
    args = ["--dry-run", *(["--lite"] if lite else [])]
    # A stand-in uname, so the dry run also works on a Windows host (Git's sh).
    uname = tmp_path / "uname"
    uname.write_text('#!/bin/sh\n[ "$1" = -m ] && echo x86_64 || echo Linux\n')
    uname.chmod(0o755)
    env = _env(tmp_path, CUTPOINT_FFMPEG=str(ffmpeg), CUTPOINT_FFPROBE=str(ffprobe))
    env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"
    if not _path_wins(tmp_path, "uname", env):
        pytest.skip("this sh does not take a stand-in uname from PATH")
    if piped:
        cmd, stdin = [SH, "-s", "--", *args], (ROOT / "install.sh").read_bytes()
    else:
        cmd, stdin = [SH, str(ROOT / "install.sh"), *args], subprocess.DEVNULL
    res = subprocess.run(
        cmd, env=env, input=stdin if piped else None, stdin=None if piped else stdin,
        capture_output=True, timeout=120, check=False,
    )  # fmt: skip
    err = res.stderr.decode("utf-8", "replace")
    assert res.returncode == 0, err
    assert "ffmpeg 5.1 is too old" in err


@pytest.mark.skipif(SH is None, reason="no sh")
def test_sh_a_foreign_timeout_does_not_hide_an_old_ffmpeg(functions, tmp_path):
    """A ``timeout`` that is another program (Windows' timeout.exe, old busybox) must not stop
    ffmpeg from running."""
    foreign = tmp_path / "foreign-timeout"
    foreign.mkdir()
    (foreign / "timeout").write_text("#!/bin/sh\necho 'not the coreutils timeout' >&2\nexit 1\n")
    (foreign / "timeout").chmod(0o755)
    fake = _fake(tmp_path, "ffmpeg", "ffmpeg version 5.1.9-0+deb12u1")
    env = _env(tmp_path, CUTPOINT_FFMPEG=str(fake))
    env["PATH"] = f"{foreign}{os.pathsep}{env['PATH']}"
    if not _path_wins(foreign, "timeout", env):
        pytest.skip("this sh does not take a stand-in timeout from PATH")
    res = subprocess.run(
        [SH, "-c", '. "$1"; FFMPEG_OLD=0; warn_old_ffmpeg; echo "old=$FFMPEG_OLD"', "sh", str(functions)],
        env=env, capture_output=True, text=True, timeout=60, check=False,
        stdin=subprocess.DEVNULL,
    )  # fmt: skip
    assert res.stdout.strip() == "old=1"
    assert "needs 6.1 or newer" in res.stderr


def test_sh_summary_and_ps1_say_not_ready_when_old():
    sh = (ROOT / "install.sh").read_text(encoding="utf-8")
    ps = (ROOT / "install.ps1").read_text(encoding="utf-8")
    assert "Editing:   not ready (ffmpeg is older than 6.1)" in sh
    assert "Editing:   not ready (ffmpeg is older than 6.1)" in ps


@pytest.mark.skipif(PWSH is None, reason="no pwsh")
@pytest.mark.parametrize(("banner", "old"), CASES, ids=IDS)
def test_ps1_version_check(tmp_path, banner, old):
    text = (ROOT / "install.ps1").read_text(encoding="utf-8")
    body = "\n".join(
        re.search(rf"^ {{4}}function {name}.*?^ {{4}}\}}\r?$", text, re.M | re.S).group(0)
        for name in ("ConvertTo-VersionPart", "Test-FfmpegTooOld")
    )
    script = tmp_path / "check.ps1"
    script.write_text(body + "\nWrite-Output (Test-FfmpegTooOld $args[0])\n", encoding="utf-8")
    res = subprocess.run(
        [PWSH, "-NoProfile", "-File", str(script), banner],
        capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert res.stdout.strip() == ("True" if old else "False"), res.stderr


def _ps_fake(tmp_path: Path, name: str, banner: str | None) -> Path:
    """A stand-in tool: a script that prints ``banner``, or (None) an empty file that cannot start."""
    path = tmp_path / (f"{name}.exe" if banner is None else f"{name}.cmd")
    path.write_text("" if banner is None else f"@echo off\r\necho {banner}\r\n")
    return path


def _ps_dry_run(shell: str, tmp_path: Path, ffmpeg: Path, ffprobe: Path, *, iex: bool):
    env = _env(
        tmp_path, CUTPOINT_FFMPEG=str(ffmpeg), CUTPOINT_FFPROBE=str(ffprobe),
        CUTPOINT_LITE="1", CUTPOINT_DRY_RUN="1",
    )  # fmt: skip
    script = ROOT / "install.ps1"
    if iex:
        args = [shell, "-NoProfile", "-Command"]
        args.append(f'Get-Content -Raw -LiteralPath "{script}" | Invoke-Expression')
    else:
        args = [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)]
    return subprocess.run(
        args, env=env, capture_output=True, text=True, timeout=300, check=False,
        stdin=subprocess.DEVNULL,
    )  # fmt: skip


# install.ps1 stops outside Windows, so these runs need a Windows host.
_SHELLS = (
    [s for s in (shutil.which("pwsh"), shutil.which("powershell")) if s]
    if sys.platform == "win32"
    else []
)


@pytest.mark.skipif(not _SHELLS, reason="needs PowerShell on Windows")
@pytest.mark.parametrize("iex", [False, True], ids=["file", "iex"])
@pytest.mark.parametrize("shell", _SHELLS, ids=lambda p: Path(p).stem)
def test_ps1_dry_run_goes_on_with_an_ffmpeg_that_cannot_start(tmp_path, shell, iex):
    ffmpeg = _ps_fake(tmp_path, "ffmpeg", None)
    ffprobe = _ps_fake(tmp_path, "ffprobe", "ffprobe version 6.1")
    res = _ps_dry_run(shell, tmp_path, ffmpeg, ffprobe, iex=iex)
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "ffmpeg: found" in out
    assert "too old" not in out
    assert "Dry run: nothing was changed" in out


@pytest.mark.skipif(not _SHELLS, reason="needs PowerShell on Windows")
@pytest.mark.parametrize("iex", [False, True], ids=["file", "iex"])
@pytest.mark.parametrize("shell", _SHELLS, ids=lambda p: Path(p).stem)
def test_ps1_dry_run_warns_about_an_old_ffmpeg_and_goes_on(tmp_path, shell, iex):
    banner = "ffmpeg version 5.1.9-0+deb12u1 Copyright (c) 2000-2026 the FFmpeg developers"
    ffmpeg = _ps_fake(tmp_path, "ffmpeg", banner)
    ffprobe = _ps_fake(tmp_path, "ffprobe", "ffprobe version 5.1.9")
    res = _ps_dry_run(shell, tmp_path, ffmpeg, ffprobe, iex=iex)
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "ffmpeg 5.1.9-0+deb12u1 is too old" in out
    assert "Copyright" not in out
    assert "Dry run: nothing was changed" in out
