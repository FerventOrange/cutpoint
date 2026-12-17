"""``install.sh`` and ``install.ps1`` and ffmpeg.

Windows and Linux (lite and full): the tested build comes from ``cutpoint setup --only ffmpeg``, run
after Cutpoint is installed, and an ffmpeg the user has is left alone. A system with no tested build
(setup reports no files) gets ffmpeg the old way, from WinGet or the package manager, and Cutpoint then
uses it with its "not tested" warning. macOS keeps Homebrew's, untested; an ffmpeg older than 6.1 gets
a warning there, never a stop (#1900).
"""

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


def _has_ollama(directory: str) -> bool:
    return any((Path(directory) / n).exists() for n in ("ollama", "ollama.exe"))


def _sh_dry_run(tmp_path: Path, system: str, args: list[str], piped: bool, **env_vars: str):
    """``install.sh --dry-run`` as ``system`` (a stand-in uname, so it also works on a Windows host)."""
    uname = tmp_path / "uname"
    uname.write_text(f'#!/bin/sh\n[ "$1" = -m ] && echo x86_64 || echo {system}\n')
    uname.chmod(0o755)
    env = _env(tmp_path, **env_vars)
    # No Ollama, whatever this computer has: none on PATH and no server (a curl that fails), so a
    # full run prints the Ollama hint, which names sudo.
    (tmp_path / "curl").write_text("#!/bin/sh\nexit 22\n")
    (tmp_path / "curl").chmod(0o755)
    kept = [d for d in env["PATH"].split(os.pathsep) if d and not _has_ollama(d)]
    env["PATH"] = os.pathsep.join([str(tmp_path), *kept])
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
    return (
        res.returncode,
        res.stdout.decode("utf-8", "replace"),
        res.stderr.decode("utf-8", "replace"),
    )


@pytest.mark.skipif(SH is None, reason="no sh")
@pytest.mark.parametrize("piped", [False, True], ids=["file", "piped"])
@pytest.mark.parametrize("lite", [False, True], ids=["full", "lite"])
def test_sh_macos_keeps_homebrews_ffmpeg_and_warns_when_old(tmp_path, piped, lite):
    ffmpeg = _fake(tmp_path, "ffmpeg", "ffmpeg version 5.1.9-0+deb12u1")
    ffprobe = _fake(tmp_path, "ffprobe", "ffprobe version 5.1.9-0+deb12u1")
    args = ["--dry-run", *(["--lite"] if lite else [])]
    rc, out, err = _sh_dry_run(
        tmp_path, "Darwin", args, piped, CUTPOINT_FFMPEG=str(ffmpeg), CUTPOINT_FFPROBE=str(ffprobe)
    )
    assert rc == 0, err
    assert "ffmpeg 5.1 is too old" in err
    assert "macOS has no tested build; Homebrew's is used, untested." in out
    assert "cutpoint setup --only ffmpeg" not in out


@pytest.mark.skipif(SH is None, reason="no sh")
def test_sh_macos_installs_ffmpeg_with_brew_when_there_is_none(tmp_path):
    (tmp_path / "brew").write_text("#!/bin/sh\nexit 0\n")
    (tmp_path / "brew").chmod(0o755)
    missing = str(tmp_path / "missing")
    rc, out, err = _sh_dry_run(
        tmp_path,
        "Darwin",
        ["--dry-run", "--lite"],
        False,
        CUTPOINT_FFMPEG=missing,
        CUTPOINT_FFPROBE=missing,
    )
    assert rc == 0, err
    assert "+ brew install ffmpeg" in out
    assert "macOS has no tested build; Homebrew's is used, untested." in out


@pytest.mark.skipif(SH is None, reason="no sh")
@pytest.mark.parametrize("piped", [False, True], ids=["file", "piped"])
@pytest.mark.parametrize("lite", [False, True], ids=["full", "lite"])
def test_sh_linux_installs_the_tested_build_and_leaves_another_ffmpeg_alone(tmp_path, piped, lite):
    ffmpeg = _fake(tmp_path, "ffmpeg", "ffmpeg version 5.1.9-0+deb12u1")
    ffprobe = _fake(tmp_path, "ffprobe", "ffprobe version 5.1.9-0+deb12u1")
    args = ["--dry-run", *(["--lite"] if lite else [])]
    rc, out, err = _sh_dry_run(
        tmp_path, "Linux", args, piped, CUTPOINT_FFMPEG=str(ffmpeg), CUTPOINT_FFPROBE=str(ffprobe)
    )
    assert rc == 0, err
    assert "+ cutpoint setup --only ffmpeg" in out
    # after Cutpoint itself is installed, before its check
    assert (
        out.index("uv tool install")
        < out.index("+ cutpoint setup --only ffmpeg")
        < out.index("+ cutpoint --version")
    )
    # no package manager for ffmpeg (other lines, such as the Ollama hint, may name sudo)
    ffmpeg_lines = "\n".join(line for line in (out + err).splitlines() if "ffmpeg" in line)
    for other in ("apt-get", "dnf", "pacman", "zypper", "brew", "sudo"):
        assert other not in ffmpeg_lines
    assert (
        "too old" not in err
    )  # the user's ffmpeg is not looked at; the tested build is used instead


@pytest.mark.skipif(SH is None, reason="no sh")
def test_sh_linux_no_ffmpeg_skips_the_build(tmp_path):
    rc, out, err = _sh_dry_run(tmp_path, "Linux", ["--dry-run", "--lite", "--no-ffmpeg"], False)
    assert rc == 0, err
    assert "ffmpeg: skipped (--no-ffmpeg)" in out
    assert "+ cutpoint setup --only ffmpeg" not in out


NO_BUILD = '{"ok": true, "outputs": {"components": {"ffmpeg": {"files": []}}}}'
HAS_BUILD = '{"ok": true, "outputs": {"components": {"ffmpeg": {"files": [{"path": "x", "status": "found"}]}}}}'


def _stand_ins(tmp_path: Path, report: str, rc: int = 0) -> Path:
    """A stand-in ``cutpoint`` (prints ``report``), ``apt-get`` and ``sudo`` that log what runs."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "log"
    (bin_dir / "cutpoint").write_text(
        f"#!/bin/sh\n[ \"$1\" = --version ] && echo 'cutpoint 0.7.0' && exit 0\n"
        f"echo \"cutpoint $*\" >> '{log.as_posix()}'\necho '{report}'\nexit {rc}\n"
    )
    (bin_dir / "apt-get").write_text(f"#!/bin/sh\necho \"apt-get $*\" >> '{log.as_posix()}'\n")
    (bin_dir / "sudo").write_text('#!/bin/sh\n[ "$1" = -n ] && shift\nexec "$@"\n')
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    return log


def _install_ffmpeg_sh(
    functions: Path, tmp_path: Path, *, no_ffmpeg: int = 0, user_ffmpeg: bool = False
):
    """Runs install_ffmpeg for real (not a dry run) with the stand-ins first on PATH."""
    if user_ffmpeg:
        tools = {
            "CUTPOINT_FFMPEG": str(_fake(tmp_path, "ffmpeg", "ffmpeg version 7.0")),
            "CUTPOINT_FFPROBE": str(_fake(tmp_path, "ffprobe", "ffprobe version 7.0")),
        }
    else:  # set and not a file: not found, whatever is installed on this computer
        tools = {
            "CUTPOINT_FFMPEG": str(tmp_path / "none"),
            "CUTPOINT_FFPROBE": str(tmp_path / "none"),
        }
    env = _env(tmp_path, **tools)
    env["PATH"] = f"{tmp_path / 'bin'}{os.pathsep}{env['PATH']}"
    if not _path_wins(tmp_path / "bin", "apt-get", env):
        pytest.skip("this sh does not take stand-ins from PATH")
    res = subprocess.run(
        [SH, "-c", f'. "$1"; DRY_RUN=0; NO_FFMPEG={no_ffmpeg}; OS=Linux; install_ffmpeg', "sh", str(functions)],
        env=env, capture_output=True, text=True, timeout=60, check=False, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    log = tmp_path / "log"
    return res, log.read_text() if log.exists() else ""


@pytest.mark.skipif(SH is None, reason="no sh")
def test_sh_linux_without_a_tested_build_uses_the_package_manager(functions, tmp_path):
    _stand_ins(tmp_path, NO_BUILD)
    res, log = _install_ffmpeg_sh(functions, tmp_path)
    assert res.returncode == 0, res.stderr
    assert "cutpoint setup --only ffmpeg --json" in log
    assert "apt-get update" in log
    assert "apt-get install -y ffmpeg" in log
    assert "no tested build for this system" in res.stdout


@pytest.mark.skipif(SH is None, reason="no sh")
def test_sh_linux_with_a_tested_build_never_uses_the_package_manager(functions, tmp_path):
    _stand_ins(tmp_path, HAS_BUILD)
    res, log = _install_ffmpeg_sh(functions, tmp_path)
    assert res.returncode == 0, res.stderr
    assert "cutpoint setup --only ffmpeg --json" in log
    assert "apt-get" not in log


@pytest.mark.skipif(SH is None, reason="no sh")
def test_sh_linux_a_warning_with_no_files_is_not_a_missing_build(functions, tmp_path):
    report = HAS_BUILD.replace('"outputs"', '"warnings": [{"files": []}], "outputs"')
    _stand_ins(tmp_path, report)
    res, log = _install_ffmpeg_sh(functions, tmp_path)
    assert res.returncode == 0, res.stderr
    assert "apt-get" not in log


@pytest.mark.skipif(SH is None, reason="no sh")
def test_sh_linux_a_cutpoint_without_the_ffmpeg_component_uses_the_package_manager(
    functions, tmp_path
):
    """Cutpoint 0.4.0 to 0.7.0 refuses ``setup --only ffmpeg`` (exit 2)."""
    _stand_ins(tmp_path, "", rc=2)
    res, log = _install_ffmpeg_sh(functions, tmp_path)
    assert res.returncode == 0, res.stderr
    assert "apt-get install -y ffmpeg" in log
    assert "cutpoint 0.7.0 has no tested build to install" in res.stdout


@pytest.mark.skipif(SH is None, reason="no sh")
def test_sh_linux_a_failed_setup_warns_and_does_not_fall_back(functions, tmp_path):
    _stand_ins(tmp_path, HAS_BUILD, rc=1)
    res, log = _install_ffmpeg_sh(functions, tmp_path)
    assert res.returncode == 0
    assert "cutpoint setup --only ffmpeg failed" in res.stderr
    assert "apt-get" not in log


@pytest.mark.skipif(SH is None, reason="no sh")
def test_sh_linux_without_a_tested_build_leaves_the_users_ffmpeg_alone(functions, tmp_path):
    _stand_ins(tmp_path, NO_BUILD)
    res, log = _install_ffmpeg_sh(functions, tmp_path, user_ffmpeg=True)
    assert res.returncode == 0, res.stderr
    assert "apt-get" not in log
    assert "ffmpeg: found" in res.stdout


@pytest.mark.skipif(SH is None, reason="no sh")
def test_sh_linux_no_ffmpeg_skips_both_paths(functions, tmp_path):
    _stand_ins(tmp_path, NO_BUILD)
    res, log = _install_ffmpeg_sh(functions, tmp_path, no_ffmpeg=1)
    assert res.returncode == 0, res.stderr
    assert log == ""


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


def test_sh_summary_says_not_ready_when_old():
    sh = (ROOT / "install.sh").read_text(encoding="utf-8")
    assert "Editing:   not ready (ffmpeg is older than 6.1)" in sh


def _ps_dry_run(shell: str, tmp_path: Path, *args: str, iex: bool):
    env = _env(tmp_path, CUTPOINT_LITE="1", CUTPOINT_DRY_RUN="1")
    env.update(
        {
            "CUTPOINT_FFMPEG": str(tmp_path / "ffmpeg.exe"),
            "CUTPOINT_FFPROBE": str(tmp_path / "ffprobe.exe"),
        }
    )
    for name in args:  # e.g. CUTPOINT_NO_FFMPEG=1
        key, _, value = name.partition("=")
        env[key] = value
    (tmp_path / "ffmpeg.exe").write_text("")  # a user's ffmpeg that cannot even start: never run
    script = ROOT / "install.ps1"
    if iex:
        cmd = [shell, "-NoProfile", "-Command"]
        cmd.append(f'Get-Content -Raw -LiteralPath "{script}" | Invoke-Expression')
    else:
        cmd = [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)]
    return subprocess.run(
        cmd, env=env, capture_output=True, text=True, timeout=300, check=False,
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
@pytest.mark.parametrize("lite", ["1", "0"], ids=["lite", "full"])
def test_ps1_installs_the_tested_build_and_leaves_another_ffmpeg_alone(tmp_path, shell, iex, lite):
    res = _ps_dry_run(shell, tmp_path, f"CUTPOINT_LITE={lite}", iex=iex)
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "+ cutpoint setup --only ffmpeg" in out
    # after Cutpoint itself is installed, before its check
    assert (
        out.index("uv tool install")
        < out.index("+ cutpoint setup --only ffmpeg")
        < out.index("+ cutpoint --version")
    )
    assert "Gyan.FFmpeg" not in out  # no WinGet ffmpeg
    assert "too old" not in out
    assert "Dry run: nothing was changed" in out


@pytest.mark.skipif(not _SHELLS, reason="needs PowerShell on Windows")
@pytest.mark.parametrize("shell", _SHELLS, ids=lambda p: Path(p).stem)
def test_ps1_no_ffmpeg_skips_the_build(tmp_path, shell):
    res = _ps_dry_run(shell, tmp_path, "CUTPOINT_NO_FFMPEG=1", iex=False)
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "ffmpeg: skipped (-NoFfmpeg)" in out
    assert "+ cutpoint setup --only ffmpeg" not in out


def _ps_functions(*names: str) -> str:
    text = (ROOT / "install.ps1").read_text(encoding="utf-8")
    return "\n".join(
        re.search(rf"^ {{4}}function {re.escape(n)}\b.*?^ {{4}}\}}\r?$", text, re.M | re.S).group(0)
        for n in names
    )


def _ps_install_ffmpeg(
    shell: str, tmp_path: Path, report: str, *, rc: int = 0, user_ffmpeg=False, no_ffmpeg=False
):
    """Runs Install-Ffmpeg for real (not a dry run); cutpoint is a stand-in, so are Say, Warn and
    Invoke-Run (it prints the command instead of running winget)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "cutpoint.cmd").write_text(
        f'@echo off\r\nif "%1"=="--version" (echo cutpoint 0.7.0& exit /b 0)\r\necho {report}\r\nexit /b {rc}\r\n'
    )
    (bin_dir / "winget.cmd").write_text("@exit /b 0\r\n")
    if user_ffmpeg:
        (tmp_path / "ffmpeg.exe").write_text("")
        (tmp_path / "ffprobe.exe").write_text("")
    env = _env(
        tmp_path,
        CUTPOINT_FFMPEG=str(tmp_path / "ffmpeg.exe"),
        CUTPOINT_FFPROBE=str(tmp_path / "ffprobe.exe"),
    )
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    body = _ps_functions(
        "ConvertTo-VersionPart", "Find-MediaTool", "Test-Ffmpeg", "Test-FfmpegTooOld",
        "Warn-OldFfmpeg", "Install-FfmpegOldWay", "Install-Ffmpeg",
    )  # fmt: skip
    script = tmp_path / "run.ps1"
    script.write_text(
        "$FFMPEG_ID = 'Gyan.FFmpeg'\n"
        f"$S = @{{ DryRun = $false; NoFfmpeg = ${str(no_ffmpeg).lower()}; FfmpegMissing = $false; FfmpegOld = $false }}\n"
        "function Say([string]$t) { Write-Output $t }\n"
        'function Warn([string]$t) { Write-Output "WARNING: $t" }\n'
        "function Have([string]$n) { return [bool](Get-Command $n -ErrorAction SilentlyContinue) }\n"
        "function Show-Cmd([string[]]$w) { Write-Output ('+ ' + ($w -join ' ')) }\n"
        "function Invoke-Run([string[]]$w) { Write-Host ('+ ' + ($w -join ' ')); return $true }\n"
        "function Update-SessionPath { }\n" + body + "\nInstall-Ffmpeg\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        env=env, capture_output=True, text=True, timeout=120, check=False, stdin=subprocess.DEVNULL,
    )  # fmt: skip
    return res.stdout + res.stderr


PS_NO_BUILD = '{"ok": true, "outputs": {"components": {"ffmpeg": {"files": []}}}}'.replace(
    ",", "^,"
)
PS_HAS_BUILD = (
    '{"ok": true, "outputs": {"components": {"ffmpeg": {"files": [{"path": "x"}]}}}}'.replace(
        ",", "^,"
    )
)


@pytest.mark.skipif(not _SHELLS, reason="needs PowerShell on Windows")
@pytest.mark.parametrize("shell", _SHELLS, ids=lambda p: Path(p).stem)
def test_ps1_without_a_tested_build_uses_winget(tmp_path, shell):
    out = _ps_install_ffmpeg(shell, tmp_path, PS_NO_BUILD)
    assert "+ winget install --id Gyan.FFmpeg -e" in out, out


@pytest.mark.skipif(not _SHELLS, reason="needs PowerShell on Windows")
@pytest.mark.parametrize("shell", _SHELLS, ids=lambda p: Path(p).stem)
def test_ps1_with_a_tested_build_never_uses_winget(tmp_path, shell):
    out = _ps_install_ffmpeg(shell, tmp_path, PS_HAS_BUILD)
    assert "+ cutpoint setup --only ffmpeg --json" in out, out
    assert "winget" not in out


@pytest.mark.skipif(not _SHELLS, reason="needs PowerShell on Windows")
@pytest.mark.parametrize("shell", _SHELLS, ids=lambda p: Path(p).stem)
def test_ps1_a_failed_setup_warns_and_does_not_fall_back(tmp_path, shell):
    out = _ps_install_ffmpeg(shell, tmp_path, PS_NO_BUILD, rc=1)
    assert "cutpoint setup --only ffmpeg failed" in out, out
    assert "winget" not in out


@pytest.mark.skipif(not _SHELLS, reason="needs PowerShell on Windows")
@pytest.mark.parametrize("shell", _SHELLS, ids=lambda p: Path(p).stem)
def test_ps1_without_a_tested_build_leaves_the_users_ffmpeg_alone(tmp_path, shell):
    out = _ps_install_ffmpeg(shell, tmp_path, PS_NO_BUILD, user_ffmpeg=True)
    assert "ffmpeg: found" in out, out
    assert "winget" not in out


@pytest.mark.skipif(not _SHELLS, reason="needs PowerShell on Windows")
@pytest.mark.parametrize("shell", _SHELLS, ids=lambda p: Path(p).stem)
def test_ps1_no_ffmpeg_skips_both_paths(tmp_path, shell):
    out = _ps_install_ffmpeg(shell, tmp_path, PS_NO_BUILD, no_ffmpeg=True)
    assert "skipped (-NoFfmpeg)" in out
    assert "cutpoint setup" not in out.replace("Later: cutpoint setup", "")
    assert "winget" not in out


@pytest.mark.skipif(not _SHELLS, reason="needs PowerShell on Windows")
@pytest.mark.parametrize("shell", _SHELLS, ids=lambda p: Path(p).stem)
def test_ps1_a_warning_with_no_files_is_not_a_missing_build(tmp_path, shell):
    report = PS_HAS_BUILD.replace('"outputs"', '"warnings": [{"files": []}]^, "outputs"')
    out = _ps_install_ffmpeg(shell, tmp_path, report)
    assert "+ cutpoint setup --only ffmpeg --json" in out, out
    assert "winget" not in out


@pytest.mark.skipif(not _SHELLS, reason="needs PowerShell on Windows")
@pytest.mark.parametrize("shell", _SHELLS, ids=lambda p: Path(p).stem)
def test_ps1_a_cutpoint_without_the_ffmpeg_component_uses_winget(tmp_path, shell):
    """Cutpoint 0.4.0 to 0.7.0 refuses ``setup --only ffmpeg`` (exit 2)."""
    out = _ps_install_ffmpeg(shell, tmp_path, "usage: cutpoint setup", rc=2)
    assert "cutpoint 0.7.0 has no tested build to install" in out, out
    assert "+ winget install --id Gyan.FFmpeg -e" in out, out
