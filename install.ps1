# Cutpoint installer for Windows (PowerShell 5.1 and 7).
#
#   irm https://github.com/FerventOrange/cutpoint/releases/latest/download/install.ps1 | iex
#   $env:CUTPOINT_LITE = 1; irm https://github.com/FerventOrange/cutpoint/releases/latest/download/install.ps1 | iex
#
# Installs uv when it is missing, then Cutpoint as a uv tool with the right torch build for this
# machine, then the ffmpeg build Cutpoint is tested with (cutpoint setup --only ffmpeg; a system with
# no tested build: WinGet's). Re-running it upgrades or switches mode.
# Run `.\install.ps1 -Help` for the options. `irm | iex` cannot pass parameters, so every
# option also has a CUTPOINT_* environment variable. ASCII only (Windows PowerShell 5.1
# reads a file without a byte order mark as ANSI).
#
# Release stamping: the release process sets the line below to the version just published on
# PyPI (for example: $CUTPOINT_VERSION_DEFAULT = "0.4.0") together with install.sh, and
# attaches/serves the script from that tag. The env var CUTPOINT_VERSION overrides it at run time.
param(
    [switch]$Lite,
    [switch]$Yes,
    [switch]$DryRun,
    [switch]$Cpu,
    [switch]$Cuda,
    [string]$Source = "",
    [switch]$NoFfmpeg,
    [switch]$Ollama,
    [switch]$NoOllama,
    [switch]$Help
)

function Invoke-CutpointInstaller {
    param(
        [bool]$Lite, [bool]$Yes, [bool]$DryRun, [bool]$Cpu, [bool]$Cuda,
        [string]$Source, [bool]$NoFfmpeg, [bool]$Ollama, [bool]$NoOllama, [bool]$Help, [object[]]$Extra
    )

    $CUTPOINT_VERSION_DEFAULT = "0.7.0"

    # uv is installed from this pinned installer when missing (keep in step with install.sh and the Dockerfile pin).
    $UV_VERSION = "0.13.15"
    # SHA256 of that version's installer script (https://astral.sh/uv/$UV_VERSION/install.ps1),
    # checked before it runs. Bump it with UV_VERSION; `python scripts/check_uv_pin.py --urls`
    # prints the new one.
    $UV_INSTALLER_SHA256 = "ab1a3b4b52f2dd7637847cfab4e04f8d83b3b9f300e343dca89b69e1d67263ee"
    # Oldest uv that has `uv tool install --torch-backend`.
    $UV_MIN_MAJOR = 0
    $UV_MIN_MINOR = 13

    $GIT_URL = "https://github.com/FerventOrange/cutpoint.git"
    $PYTHON_VERSION = "3.13"
    $CUDA_BACKEND = "cu126"
    $OLLAMA_MODEL = "qwen3.5:9b"
    $OLLAMA_URL = "http://127.0.0.1:11434"
    $OLLAMA_WINGET_ID = "Ollama.Ollama"
    $FFMPEG_ID = "Gyan.FFmpeg"
    $OLLAMA_DOWNLOAD_URL = "https://ollama.com/download"

    # Native commands print their own errors; the script checks $LASTEXITCODE.
    $ErrorActionPreference = "Continue"

    # All mutable state lives here so the nested functions can change it.
    $S = @{
        Lite = $Lite; Yes = $Yes; DryRun = $DryRun; NoFfmpeg = $NoFfmpeg
        Torch = ""; FlagTorch = ""; Source = $Source
        Backend = "none"; BackendWhy = ""
        BinDir = ""; OrigPath = ""; BinOnPath = $false
        Req = ""; NoSources = $false
        FfmpegMissing = $false; FfmpegOld = $false; InstalledVersion = "?"
        SetupDone = "no"; OllamaDone = "no"
        OllamaChoice = ""; OllamaStatus = "not checked"; OllamaUp = $false; OllamaHint = ""
        Version = ""
    }

    # ------------------------------------------------------------ output helpers

    function Say([string]$Text) { [Console]::Out.WriteLine($Text) }
    function Warn([string]$Text) { [Console]::Error.WriteLine("WARNING: $Text") }
    function Die([string]$Text) {
        [Console]::Error.WriteLine("ERROR: $Text")
        throw "CPEXIT:1"
    }

    function Test-On([string]$Value) {
        if ([string]::IsNullOrEmpty($Value)) { return $false }
        return -not ($Value -in @("0", "no", "false", "off"))
    }

    function Have([string]$Name) {
        return [bool](Get-Command $Name -ErrorAction SilentlyContinue)
    }

    function Get-Usage {
        return @'
Cutpoint installer

Usage: install.ps1 [options]
       irm https://github.com/FerventOrange/cutpoint/releases/latest/download/install.ps1 | iex

Installs uv when missing, then Cutpoint as a uv tool (run again to upgrade;
do not use `uv tool upgrade`, it drops the torch build), then the ffmpeg build Cutpoint
is tested with (a system with no tested build: WinGet's). An ffmpeg you have is left alone.

Modes:
  (default)         Full: every feature. With an NVIDIA GPU: CUDA torch and GPU libraries
                    ("cutpoint[all]", several GB). Without: CPU torch ("cutpoint[events]").
  -Lite             Lite: no torch, no events/GPU extras ("cutpoint"). Analyze, clips,
                    assemble and edit work on the CPU. The lite installer does not offer, install
                    or start Ollama; one you install yourself still works with lite.

Options:
  -Yes              Answer yes to the optional steps (install Ollama, cutpoint setup, Ollama model).
  -Ollama           Install Ollama when it is missing, without asking. Full mode only: with -Lite
                    it prints a warning and is ignored.
  -NoOllama         Never offer to install Ollama (full mode; lite never offers it).
  -DryRun           Print every command that would run and change nothing.
  -Cpu              Force CPU torch even when an NVIDIA GPU is found.
  -Cuda             Force CUDA torch (cu126) even when no NVIDIA GPU is found.
  -Source SRC       pypi (default; the pinned release), git or git@REF (branch, tag or commit
                    of the GitHub repository), or a local path (checkout, wheel or sdist).
  -NoFfmpeg         Do not install ffmpeg.
  -Help             Show this help.

Environment (`irm | iex` cannot pass parameters; a parameter wins over its variable; any value
except empty, 0, no, false or off counts as on, in any letter case):
  CUTPOINT_LITE=1          same as -Lite
  CUTPOINT_YES=1           same as -Yes
  CUTPOINT_DRY_RUN=1       same as -DryRun
  CUTPOINT_NO_FFMPEG=1     same as -NoFfmpeg
  CUTPOINT_OLLAMA=1|0      same as -Ollama / -NoOllama
  CUTPOINT_TORCH=cpu|cuda  same as -Cpu / -Cuda
  CUTPOINT_SOURCE=SRC      same as -Source
  CUTPOINT_VERSION=X.Y.Z   release to install for -Source pypi (default: the version in this script)
  CUTPOINT_NO_MODIFY_PATH=1  do not run `uv tool update-shell`
  UV_TOOL_DIR, UV_TOOL_BIN_DIR, XDG_BIN_HOME   where uv puts tools and their commands
                           (default: %APPDATA%\uv\tools and ~\.local\bin)

Optional prompts (the Ollama install defaults to No, "cutpoint setup" and the model pull default
to Yes: Enter accepts them; with no interactive console the answer is No unless -Yes is given):
  - Install Ollama (full mode only; the lite installer skips this step), when it is not found. Ollama runs the
    local AI models for --vision rating and the AI assistant. It uses
    `winget install --id Ollama.Ollama -e`, or prints the download link (https://ollama.com/download)
    when winget is missing or fails. Afterwards it waits for the server; it starts `ollama serve`
    (hidden) only when the Ollama app has not. A declined or failed Ollama install never fails the
    Cutpoint install.
  - "cutpoint setup" (model weights, about 2.5 GB, 3.5 GB with an NVIDIA GPU), full mode only.
  - Pull qwen3.5:9b (about 6.6 GB), full mode only, when Ollama is running.
'@
    }

    # Wrong command line: usage and the message on stderr, exit 2.
    function Bad-Usage([string]$Text) {
        [Console]::Error.WriteLine((Get-Usage))
        [Console]::Error.WriteLine("ERROR: $Text")
        throw "CPEXIT:2"
    }

    # Print one argument so it can be pasted into PowerShell.
    function Quote-Arg([string]$Arg) {
        if ($Arg -match '^[A-Za-z0-9_./:=@%+,\\-]+$') { return $Arg }
        if ($Arg -match '["$`]') { return "'" + $Arg.Replace("'", "''") + "'" }
        return '"' + $Arg + '"'
    }

    function Show-Cmd([string[]]$Words) {
        $out = ""
        foreach ($w in $Words) { $out += " " + (Quote-Arg $w) }
        Say "+$out"
    }

    # Print the command; run it unless -DryRun. Returns $true when it succeeded (or was dry).
    function Invoke-Run([string[]]$Words) {
        Show-Cmd $Words
        if ($S.DryRun) { return $true }
        $exe = $Words[0]
        $rest = @()
        if ($Words.Count -gt 1) { $rest = $Words[1..($Words.Count - 1)] }
        & $exe @rest | Out-Host
        return ($LASTEXITCODE -eq 0)
    }

    # True when the console can answer prompts (also under `irm | iex`, where stdin is the console).
    function Test-Interactive {
        if (-not [Environment]::UserInteractive) { return $false }
        try { if ([Console]::IsInputRedirected) { return $false } } catch { return $false }
        return $true
    }

    # Ask "question" [$true]: returns $true for yes. Default No; with $true as the second argument
    # the default is Yes (Enter accepts). With -Yes it is always yes; with no interactive console
    # (or a dry run) it is always no, whatever the default.
    function Ask([string]$Question, [bool]$DefaultYes = $false) {
        if ($S.Yes) {
            Say "$Question yes (-Yes)"
            return $true
        }
        if ($S.DryRun) {
            Say "$Question no (dry run does not prompt)"
            return $false
        }
        if (-not (Test-Interactive)) {
            Say "$Question no (no terminal to ask; use -Yes to accept)"
            return $false
        }
        $hint = if ($DefaultYes) { "[Y/n]" } else { "[y/N]" }
        $raw = $null
        try { $raw = Read-Host "$Question $hint" } catch {
            Say "$Question no (cannot read the console; use -Yes to accept)"
            return $false
        }
        # Read-Host at the end of input (Ctrl+Z / Ctrl+D) returns nothing: that is no answer, so No.
        if ($null -eq $raw) {
            Say "$Question no (no answer; use -Yes to accept)"
            return $false
        }
        $reply = [string]$raw
        if ($reply.Trim() -eq "") { return $DefaultYes }
        return ($reply.Trim() -match '^(y|yes)$')
    }

    # ------------------------------------------------------------ arguments

    function Read-Arguments {
        if ($Extra -and $Extra.Count -gt 0) {
            Bad-Usage "unknown option: $($Extra[0])"
        }
        if ($Cpu -and $Cuda) { Bad-Usage "-Cpu and -Cuda contradict each other" }
        if ($Cpu) { $S.FlagTorch = "cpu"; $S.Torch = "cpu" }
        if ($Cuda) { $S.FlagTorch = "cuda"; $S.Torch = "cuda" }
        if ($Lite -and $S.FlagTorch) {
            Bad-Usage "-Lite has no torch, so it cannot be combined with -$((Get-Culture).TextInfo.ToTitleCase($S.FlagTorch))"
        }
        if (Test-On $env:CUTPOINT_LITE) { $S.Lite = $true }
        if (Test-On $env:CUTPOINT_YES) { $S.Yes = $true }
        if (Test-On $env:CUTPOINT_DRY_RUN) { $S.DryRun = $true }
        if (Test-On $env:CUTPOINT_NO_FFMPEG) { $S.NoFfmpeg = $true }
        if ($Ollama -and $NoOllama) { Bad-Usage "-Ollama and -NoOllama contradict each other" }
        if ($env:CUTPOINT_OLLAMA) {
            if (Test-On $env:CUTPOINT_OLLAMA) { $S.OllamaChoice = "1" } else { $S.OllamaChoice = "0" }
        }
        if ($Ollama) { $S.OllamaChoice = "1" }
        if ($NoOllama) { $S.OllamaChoice = "0" }
        if (-not $S.Source) { $S.Source = [string]$env:CUTPOINT_SOURCE }
        if (-not $S.Torch) {
            switch ([string]$env:CUTPOINT_TORCH) {
                "" { }
                "cpu" { $S.Torch = "cpu" }
                "cuda" { $S.Torch = "cuda" }
                default { Die "CUTPOINT_TORCH must be cpu or cuda, got: $($env:CUTPOINT_TORCH)" }
            }
        }
        if (-not $S.Source) { $S.Source = "pypi" }
        $S.Version = $env:CUTPOINT_VERSION
        if (-not $S.Version) { $S.Version = $CUTPOINT_VERSION_DEFAULT }
        if ($S.Source -eq "pypi") { Test-Version $S.Version }
    }

    # A part with more digits than fit an int (0.99999999999.0) counts as a huge number, not a
    # cast error: it is not older than anything.
    function ConvertTo-VersionPart([string]$Digits) {
        $t = $Digits.TrimStart('0')
        if ($t.Length -gt 9) { return 999999999 }
        if ($t.Length -eq 0) { return 0 }
        return [int]$t
    }

    # Releases before 0.4.0 need the ui extra for the browser workspace, which this installer no
    # longer asks for. Only major.minor are compared, numerically; a leading v and a pre-release
    # suffix (0.4.0rc1) are ignored, so 0.4.0rc1 counts as 0.4.0. A version that does not start
    # with N.N is left to uv to reject. Keep in step with check_version in install.sh.
    function Test-Version([string]$Version) {
        if ($Version -match '^v?(\d+)\.(\d+)') {
            if ((ConvertTo-VersionPart $Matches[1]) -eq 0 -and (ConvertTo-VersionPart $Matches[2]) -lt 4) {
                Die "Cutpoint $Version is older than 0.4.0, the oldest release this installer can install; install it with pip or uv directly, or use a newer version."
            }
        }
    }

    # ------------------------------------------------------------ platform

    function Test-Platform {
        if ($PSVersionTable.PSEdition -eq "Core" -and -not $IsWindows) {
            Die "This installer supports Windows. On Linux and macOS use install.sh."
        }
    }

    function Get-Arch {
        $a = $env:PROCESSOR_ARCHITEW6432
        if (-not $a) { $a = $env:PROCESSOR_ARCHITECTURE }
        return [string]$a
    }

    # Only real "GPU n:" lines count; nvidia-smi's NVML errors mention "GPU" but list none.
    function Test-Nvidia {
        $candidates = @("nvidia-smi")
        if ($env:SystemRoot) { $candidates += (Join-Path $env:SystemRoot "System32\nvidia-smi.exe") }
        if ($env:ProgramFiles) { $candidates += (Join-Path $env:ProgramFiles "NVIDIA Corporation\NVSMI\nvidia-smi.exe") }
        foreach ($smi in $candidates) {
            $cmd = Get-Command $smi -ErrorAction SilentlyContinue
            if (-not $cmd) { continue }
            try {
                $lines = @(& $cmd.Source -L 2>$null)
                foreach ($line in $lines) {
                    if ("$line" -match '^GPU [0-9]') { return $true }
                }
            } catch { }
        }
        return $false
    }

    function Select-Backend {
        $S.Backend = "none"
        $S.BackendWhy = ""
        if ($S.Lite) {
            if ($S.Torch) {
                if ($S.FlagTorch) {
                    Warn "-$((Get-Culture).TextInfo.ToTitleCase($S.FlagTorch)) is ignored in lite mode (lite has no torch)."
                } else {
                    Warn "CUTPOINT_TORCH is ignored in lite mode (lite has no torch)."
                }
            }
            $S.BackendWhy = "lite mode"
            return
        }
        $arch = Get-Arch
        $x64 = ($arch -in @("AMD64", "x86_64"))
        switch ($S.Torch) {
            "cpu" { $S.Backend = "cpu"; $S.BackendWhy = "-Cpu" }
            "cuda" {
                if (-not $x64) { Die "CUDA torch is not available on $arch." }
                $S.Backend = $CUDA_BACKEND
                $S.BackendWhy = "-Cuda"
            }
            default {
                if (Test-Nvidia) {
                    if ($x64) {
                        $S.Backend = $CUDA_BACKEND
                        $S.BackendWhy = "NVIDIA GPU found"
                    } else {
                        $S.Backend = "cpu"
                        $S.BackendWhy = "NVIDIA GPU found, but $arch has no $CUDA_BACKEND wheels"
                    }
                } else {
                    $S.Backend = "cpu"
                    $S.BackendWhy = "no NVIDIA GPU found"
                }
            }
        }
    }

    # ------------------------------------------------------------ bin dir and PATH

    function Normalize-Dir([string]$Dir) {
        try { $full = [IO.Path]::GetFullPath([Environment]::ExpandEnvironmentVariables($Dir)) } catch { return $Dir }
        $root = [IO.Path]::GetPathRoot($full)
        if ($full -ne $root) { $full = $full.TrimEnd('\', '/') }
        return $full
    }

    function Test-InPath([string]$PathValue, [string]$Dir) {
        $want = Normalize-Dir $Dir
        foreach ($entry in ($PathValue -split ';')) {
            if (-not $entry.Trim()) { continue }
            if ((Normalize-Dir $entry.Trim('"')) -ieq $want) { return $true }
        }
        return $false
    }

    # Same order as uv: UV_TOOL_BIN_DIR, XDG_BIN_HOME, $XDG_DATA_HOME/../bin, ~/.local/bin.
    function Get-DefaultBinDir {
        if ($env:UV_TOOL_BIN_DIR) { $dir = $env:UV_TOOL_BIN_DIR }
        elseif ($env:XDG_BIN_HOME) { $dir = $env:XDG_BIN_HOME }
        elseif ($env:XDG_DATA_HOME) { $dir = Join-Path $env:XDG_DATA_HOME "..\bin" }
        else {
            $home_ = $env:USERPROFILE
            if (-not $home_) { $home_ = $HOME }
            if (-not $home_) { Die "USERPROFILE is not set." }
            $dir = Join-Path $home_ ".local\bin"
        }
        return (Normalize-Dir $dir)
    }

    # Put the bin dir first on PATH; BinOnPath records whether the user's own PATH had it.
    function Use-BinDir {
        $S.BinOnPath = Test-InPath $S.OrigPath $S.BinDir
        if (-not (Test-InPath $env:PATH $S.BinDir)) {
            $env:PATH = "$($S.BinDir);$($env:PATH)"
        }
    }

    function Initialize-Path {
        $S.OrigPath = [string]$env:PATH
        $S.BinDir = Get-DefaultBinDir
        Use-BinDir
    }

    # Once uv is there, take the directory from uv itself.
    function Sync-BinDir {
        if ($S.DryRun) { return }
        $uvbin = ""
        try { $uvbin = [string](& uv tool dir --bin 2>$null | Select-Object -First 1) } catch { return }
        if ($LASTEXITCODE -ne 0 -or -not $uvbin) { return }
        $uvbin = Normalize-Dir $uvbin.Trim()
        if ($uvbin -ine $S.BinDir) {
            $S.BinDir = $uvbin
            Use-BinDir
        }
    }

    # Pick up PATH changes made by installers that ran in this session (winget, uv).
    function Update-SessionPath {
        $parts = @()
        foreach ($scope in @("Machine", "User")) {
            $v = [Environment]::GetEnvironmentVariable("Path", $scope)
            if ($v) { $parts += ($v -split ';') }
        }
        foreach ($p in $parts) {
            if ($p.Trim() -and -not (Test-InPath $env:PATH $p)) {
                $env:PATH = "$($env:PATH);$p"
            }
        }
    }

    # ------------------------------------------------------------ ffmpeg

    # Where Cutpoint finds ffmpeg or ffprobe (ffmpeg_utils.find_tool): the file CUTPOINT_FFMPEG /
    # CUTPOINT_FFPROBE names when it is set (set and not a file: not found, as there), else PATH,
    # else the WinGet Links and Packages folders and the usual ffmpeg folders. Returns the path, or "".
    function Find-MediaTool([string]$Name) {
        $envValue = [Environment]::GetEnvironmentVariable("CUTPOINT_$($Name.ToUpper())")
        if ($envValue) {
            if (Test-Path -LiteralPath $envValue -PathType Leaf) { return $envValue }
            return ""
        }
        $cmd = Get-Command $Name -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($cmd) { return [string]$cmd.Source }
        $roots = @()
        if ($env:LOCALAPPDATA) {
            $roots += (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links")
            $roots += (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages")
        }
        $roots += "C:\ffmpeg\bin"
        if ($env:ProgramFiles) { $roots += (Join-Path $env:ProgramFiles "ffmpeg\bin") }
        foreach ($root in $roots) {
            if (-not (Test-Path -LiteralPath $root -PathType Container)) { continue }
            $hit = Get-ChildItem -LiteralPath $root -Recurse -Filter "$Name.exe" -File -ErrorAction SilentlyContinue |
                Sort-Object { $_.FullName.Length } | Select-Object -First 1
            if ($hit) { return $hit.FullName }
        }
        return ""
    }

    function Test-Ffmpeg {
        return ((Find-MediaTool "ffmpeg") -and (Find-MediaTool "ffprobe")) -as [bool]
    }

    # True when the first line of `ffmpeg -version` names a release older than 6.1. A git build or
    # text with no version number is not old: nothing is said then.
    function Test-FfmpegTooOld([string]$Banner) {
        if ($Banner -notmatch '^ffmpeg version n?(\d+)\.(\d+)') { return $false }
        $major = ConvertTo-VersionPart $Matches[1]
        $minor = ConvertTo-VersionPart $Matches[2]
        return ($major -lt 6) -or ($major -eq 6 -and $minor -lt 1)
    }

    # Warns when the ffmpeg Cutpoint will use is older than 6.1 and sets FfmpegOld. It never stops the install.
    function Warn-OldFfmpeg {
        $exe = Find-MediaTool "ffmpeg"
        if (-not $exe) { return }
        $first = $null
        # An ffmpeg that cannot start (empty or damaged exe) throws here: say nothing, go on.
        try { $first = (& $exe -version 2>$null | Select-Object -First 1) } catch { return }
        if ($first -and (Test-FfmpegTooOld ([string]$first))) {
            $S.FfmpegOld = $true
            $v = if ([string]$first -match '^ffmpeg version (\S+)') { $Matches[1] } else { "" }
            Warn "ffmpeg $v is too old: Cutpoint needs ffmpeg 6.1 or newer. Install a newer build and set CUTPOINT_FFMPEG and CUTPOINT_FFPROBE to it."
        }
    }

    # A system with no tested build (see Install-Ffmpeg): ffmpeg from WinGet, as before. An ffmpeg
    # you already have is not touched. Cutpoint uses the one installed here and says it is not the
    # tested build.
    function Install-FfmpegOldWay {
        if (Test-Ffmpeg) {
            Say "ffmpeg: found ($(Find-MediaTool 'ffmpeg'))"
            Warn-OldFfmpeg
            return
        }
        $S.FfmpegMissing = $true
        if (-not (Have "winget")) {
            Say "ffmpeg: no tested build for this system, and not found."
            Warn "winget is not available: install ffmpeg yourself (winget install --id $FFMPEG_ID -e, or https://www.gyan.dev/ffmpeg/builds/)."
            return
        }
        Say "ffmpeg: no tested build for this system; installing one with winget ($FFMPEG_ID)."
        $ok = Invoke-Run @("winget", "install", "--id", $FFMPEG_ID, "-e", "--accept-package-agreements", "--accept-source-agreements")
        if (-not $ok) {
            Warn "winget install failed; run: winget install --id $FFMPEG_ID -e"
        }
        if (-not $S.DryRun) {
            Update-SessionPath
            if (Test-Ffmpeg) { $S.FfmpegMissing = $false; Warn-OldFfmpeg }
        }
    }

    # The tested build, into Cutpoint's own folder (lite and full alike). An ffmpeg you already
    # have is not touched; Cutpoint prefers the tested one and says so when it uses another.
    # Whether this system has a tested build is asked of Cutpoint (ffmpeg_build.py is the one list):
    # without one, setup installs nothing and reports no files, and the old way follows.
    function Install-Ffmpeg {
        if ($S.NoFfmpeg) {
            Say "ffmpeg: skipped (-NoFfmpeg). Later: cutpoint setup --only ffmpeg"
            return
        }
        Say "ffmpeg: installing the build Cutpoint is tested with (100-150 MB)."
        Show-Cmd @("cutpoint", "setup", "--only", "ffmpeg", "--json")
        if ($S.DryRun) {
            Say "  (a system with no tested build gets ffmpeg from winget instead)"
            return
        }
        $report = ((& cutpoint setup --only ffmpeg --json | ForEach-Object { "$_" }) -join "`n")
        if ($LASTEXITCODE -eq 2) {
            # Cutpoint 0.4.0 to 0.7.0 has no ffmpeg component: the command line is refused (exit 2).
            $ver = [string]((& cutpoint --version 2>&1 | Select-Object -First 1))
            Say "ffmpeg: $ver has no tested build to install; using the old way."
            Install-FfmpegOldWay
            return
        }
        if ($LASTEXITCODE -ne 0) {
            Warn "cutpoint setup --only ffmpeg failed; run it again later."
            return
        }
        # The ffmpeg entry itself (a warning can carry "files": [] too).
        if ($report -match '"ffmpeg": \{"files": \[\]\}') { Install-FfmpegOldWay }
    }

    # ------------------------------------------------------------ uv

    function Get-UvVersionText {
        try {
            $t = [string](& uv --version 2>$null | Select-Object -First 1)
            if ($t -match '^uv\s+(\S+)') { return $Matches[1] }
        } catch { }
        return ""
    }

    function Test-UvVersionOk {
        $v = Get-UvVersionText
        if ($v -notmatch '^(\d+)\.(\d+)') { return $false }
        # An oversized part is read as a huge number (new enough), never a cast error.
        $major = ConvertTo-VersionPart $Matches[1]
        $minor = ConvertTo-VersionPart $Matches[2]
        if ($major -gt $UV_MIN_MAJOR) { return $true }
        return ($major -eq $UV_MIN_MAJOR -and $minor -ge $UV_MIN_MINOR)
    }

    function Install-Uv {
        $url = "https://astral.sh/uv/$UV_VERSION/install.ps1"
        if ($S.DryRun) {
            Say "+ Invoke-WebRequest $url -OutFile <tmp>, check its SHA256 is $UV_INSTALLER_SHA256"
            Say "+ `$env:UV_INSTALL_DIR='$($S.BinDir)'; `$env:UV_NO_MODIFY_PATH='1'; powershell -File <tmp>"
            return
        }
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        } catch { }
        $tmp = Join-Path ([IO.Path]::GetTempPath()) ("uv-install-" + [guid]::NewGuid().ToString("N") + ".ps1")
        try {
            Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $tmp
        } catch {
            Remove-Item -Force -ErrorAction SilentlyContinue $tmp
            Die "Could not download $url"
        }
        $got = (Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($got -ne $UV_INSTALLER_SHA256) {
            Remove-Item -Force -ErrorAction SilentlyContinue $tmp
            Die "The uv installer from $url has SHA256 $got, expected ${UV_INSTALLER_SHA256}: not running it. Install uv yourself (https://docs.astral.sh/uv/) and run again."
        }
        Say "+ powershell <uv installer $UV_VERSION, SHA256 checked>"
        $psExe = (Get-Process -Id $PID).Path
        $oldDir = $env:UV_INSTALL_DIR
        $oldMod = $env:UV_NO_MODIFY_PATH
        $env:UV_INSTALL_DIR = $S.BinDir
        $env:UV_NO_MODIFY_PATH = "1"
        try {
            & $psExe -NoProfile -ExecutionPolicy Bypass -File $tmp | Out-Host
            $rc = $LASTEXITCODE
        } finally {
            $env:UV_INSTALL_DIR = $oldDir
            $env:UV_NO_MODIFY_PATH = $oldMod
            Remove-Item -Force -ErrorAction SilentlyContinue $tmp
        }
        if ($rc -ne 0) {
            Die "The uv installer failed. Install uv yourself (https://docs.astral.sh/uv/) and run again."
        }
        if (-not (Have "uv")) {
            Die "uv was installed but is not on PATH ($($S.BinDir)). Open a new terminal and run again."
        }
    }

    function Confirm-Uv {
        if (Have "uv") {
            if (Test-UvVersionOk) {
                Say "uv: found (uv $(Get-UvVersionText))"
                return
            }
            Say "uv: $(Get-UvVersionText) is older than $UV_MIN_MAJOR.$UV_MIN_MINOR (needed for --torch-backend)."
            if ($S.DryRun) {
                Say "+ uv self update $UV_VERSION"
                return
            }
            if (Invoke-Run @("uv", "self", "update", $UV_VERSION)) {
                if (Test-UvVersionOk) { return }
            }
            Die "Could not upgrade uv here (it was probably installed with pip, WinGet or Scoop). Upgrade it that way to $UV_MIN_MAJOR.$UV_MIN_MINOR or newer, or remove it so this script can install its own, then run again."
        }
        Say "uv: not found. Installing uv $UV_VERSION."
        Install-Uv
    }

    # ------------------------------------------------------------ cutpoint

    # Sets Req (the requirement) and NoSources.
    function Resolve-Source {
        # The browser workspace and the keyring are core dependencies: no ui/keyring extras.
        # Keep in step with install.sh.
        # Releases before 0.4.0 had a real `ski` extra (action-cam telemetry); this script no longer requests it.
        if ($S.Backend -eq "none") { $extra = "" }
        elseif ($S.Backend -eq "cpu") { $extra = "[events]" }
        else { $extra = "[all]" }
        $S.NoSources = $false
        $src = $S.Source
        if ($src -eq "pypi") {
            $S.Req = "cutpoint$extra==$($S.Version)"
        } elseif ($src -eq "git" -or $src.StartsWith("git@")) {
            $ref = $src.Substring(3).TrimStart("@")
            $suffix = ""
            if ($ref) { $suffix = "@$ref" }
            $S.Req = "cutpoint$extra @ git+$GIT_URL$suffix"
            $S.NoSources = $true
        } else {
            if (-not (Test-Path -LiteralPath $src)) {
                Die "-Source path does not exist: $src"
            }
            $full = (Resolve-Path -LiteralPath $src).ProviderPath
            $full = $full.TrimEnd('\', '/')
            if ($full -match '^[A-Za-z]:$') { $full += "\" }
            $enc = $full.Replace("%", "%25").Replace(" ", "%20").Replace("#", "%23").Replace("?", "%3F").Replace("\", "/")
            if ($enc.StartsWith("//")) { $url = "file:$enc" } else { $url = "file:///$enc" }
            $S.Req = "cutpoint$extra @ $url"
            # The checkout's own [tool.uv.sources] pins torch to the cu126 index and would beat
            # --torch-backend; a PyPI wheel has no such table, so ignore it to match a release.
            $S.NoSources = $true
        }
    }

    function Install-Cutpoint {
        $words = @("uv", "tool", "install", $S.Req)
        if ($S.Backend -ne "none") { $words += @("--torch-backend", $S.Backend) }
        $words += @("--python", $PYTHON_VERSION, "--reinstall")
        if ($S.NoSources) { $words += "--no-sources" }
        if (-not $S.Lite) {
            if ($S.Backend -eq $CUDA_BACKEND) {
                Say "Downloading Cutpoint with CUDA torch and GPU libraries (several GB); this can take a while."
            } else {
                Say "Downloading Cutpoint with CPU torch (about 600 MB to download, about 2 GB on disk); this can take a while."
            }
        }
        if (-not (Invoke-Run $words)) {
            Die "uv tool install failed. Fix the error above and run again."
        }
    }

    function Update-Shell {
        if (Test-On $env:CUTPOINT_NO_MODIFY_PATH) { return }
        if ($S.BinOnPath) { return }
        Show-Cmd @("uv", "tool", "update-shell")
        if ($S.DryRun) { return }
        # uv skips the registry when the bin dir is on PATH, and Initialize-Path put it there: ask uv
        # with the PATH the user had. It exits 2 with "already up-to-date" on a re-run, which is fine.
        $newPath = $env:PATH
        $env:PATH = $S.OrigPath
        try {
            $uvExe = (Get-Command uv -ErrorAction SilentlyContinue)
            if (-not $uvExe) { $uvExe = Get-Command (Join-Path $S.BinDir "uv.exe") -ErrorAction SilentlyContinue }
            $text = ""
            $rc = 1
            if ($uvExe) {
                $text = ((& $uvExe.Source tool update-shell 2>&1 | ForEach-Object { "$_" }) -join "`n")
                $rc = $LASTEXITCODE
            }
        } finally {
            $env:PATH = $newPath
        }
        if ($rc -eq 0) {
            Say $text
        } elseif ($text -match "already up-to-date") {
            Say "Shell configuration is already up to date."
        } else {
            [Console]::Error.WriteLine($text)
            Warn "uv tool update-shell failed; add $($S.BinDir) to PATH yourself."
        }
    }

    function Test-Install {
        if ($S.DryRun) {
            Say "+ cutpoint --version"
            Say "+ cutpoint capabilities --json"
            return
        }
        if (-not (Have "cutpoint")) {
            Die "cutpoint is not on PATH after the install ($($S.BinDir)). Open a new terminal and run: cutpoint --version"
        }
        Show-Cmd @("cutpoint", "--version")
        $ver = ((& cutpoint --version 2>&1 | ForEach-Object { "$_" }) -join "`n")
        if ($LASTEXITCODE -ne 0) { Die "cutpoint --version failed: $ver" }
        $S.InstalledVersion = $ver.Trim()
        Say $S.InstalledVersion
        Show-Cmd @("cutpoint", "capabilities", "--json")
        $caps = ((& cutpoint capabilities --json 2>$null | ForEach-Object { "$_" }) -join "`n")
        # Installed is not the same as ready to edit: without ffmpeg and ffprobe nothing can be cut.
        if ($caps -match '"ffmpeg_missing"') { $S.FfmpegMissing = $true }
        if ($LASTEXITCODE -eq 0 -and $caps -match '"ok":\s*true') {
            Say "capabilities: ok"
            $S.FfmpegMissing = $false  # found off PATH too (WinGet folders, CUTPOINT_FFMPEG)
        } elseif ($S.FfmpegMissing) {
            Warn "ffmpeg or ffprobe was not found, so Cutpoint cannot edit yet (cutpoint capabilities says where it looks)."
        } else {
            Warn "cutpoint capabilities --json did not report ok; run 'cutpoint capabilities' to see why."
        }
    }

    # ------------------------------------------------------------ ollama

    function Test-OllamaServer {
        try {
            $null = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 -Uri "$OLLAMA_URL/api/version"
            return $true
        } catch { return $false }
    }

    # Wait up to about 20 seconds for the server.
    function Wait-Ollama {
        for ($n = 0; $n -lt 20; $n++) {
            if (Test-OllamaServer) { return $true }
            Start-Sleep -Seconds 1
        }
        return (Test-OllamaServer)
    }

    # True when the ollama command is usable; also finds the per-user install that is not on PATH yet.
    function Find-Ollama {
        if (Have "ollama") { return $true }
        if ($env:LOCALAPPDATA) {
            $dir = Join-Path $env:LOCALAPPDATA "Programs\Ollama"
            if (Test-Path -LiteralPath (Join-Path $dir "ollama.exe")) {
                $env:PATH = "$($env:PATH);$dir"
                return $true
            }
        }
        return $false
    }

    # The Ollama app normally starts the server itself; start `ollama serve` (hidden) only when it did not.
    function Start-OllamaServe {
        if ($S.DryRun) {
            Say "+ ollama serve   (hidden; only when the server is not up after 20 s)"
            return $true
        }
        Say "Ollama is not answering at ${OLLAMA_URL}: starting 'ollama serve' in the background."
        try {
            Start-Process -FilePath (Get-Command ollama).Source -ArgumentList "serve" -WindowStyle Hidden
        } catch { return $false }
        return (Wait-Ollama)
    }

    # Install Ollama with winget; returns $true when it succeeded (or is only planned).
    function Install-OllamaPackage {
        if (-not (Have "winget")) {
            Warn "Ollama not installed: winget is not available; download Ollama from $OLLAMA_DOWNLOAD_URL"
            $S.OllamaStatus = "skipped (winget not found; download Ollama from $OLLAMA_DOWNLOAD_URL)"
            return $false
        }
        $ok = Invoke-Run @("winget", "install", "--id", $OLLAMA_WINGET_ID, "-e", "--silent", "--accept-package-agreements", "--accept-source-agreements")
        if (-not $ok) {
            Warn "The Ollama install failed; install it later from $OLLAMA_DOWNLOAD_URL (or: winget install --id $OLLAMA_WINGET_ID -e)"
            $S.OllamaStatus = "failed (install it from $OLLAMA_DOWNLOAD_URL)"
            return $false
        }
        return $true
    }

    # Offer to install Ollama; sets OllamaStatus and OllamaUp (true when the server is, or in a dry run
    # would be, up). Never fails the install.
    function Invoke-OllamaOffer {
        $S.OllamaUp = $false
        $S.OllamaHint = ""
        if (Find-Ollama) {
            $S.OllamaStatus = "already installed"
            if (Test-OllamaServer) {
                $S.OllamaUp = $true
            } elseif (-not $S.DryRun) {
                $S.OllamaHint = "Ollama is installed but not running; start it, then: ollama pull $OLLAMA_MODEL"
            }
            return
        }
        if (Test-OllamaServer) {
            $S.OllamaStatus = "server running at $OLLAMA_URL (no ollama command; not installed)"
            return
        }
        if ($S.OllamaChoice -eq "0") {
            $S.OllamaStatus = "skipped (-NoOllama or CUTPOINT_OLLAMA=0)"
            return
        }
        if ($S.OllamaChoice -ne "1" -and -not (Ask "Install Ollama (local AI models for vision rating and the AI assistant)?")) {
            $S.OllamaStatus = "declined"
            return
        }
        if ($S.OllamaChoice -eq "1") {
            Say "Installing Ollama (-Ollama or CUTPOINT_OLLAMA=1)."
        }
        if (-not (Install-OllamaPackage)) { return }
        $S.OllamaStatus = "installed"
        if ($S.DryRun) {
            Say "+ wait up to 20 s for $OLLAMA_URL/api/version"
            $null = Start-OllamaServe
            $S.OllamaUp = $true
            return
        }
        Update-SessionPath
        if (-not (Find-Ollama)) {
            Warn "ollama is not on PATH after the install; open a new terminal."
            $S.OllamaStatus = "installed (not on PATH yet; open a new terminal)"
            return
        }
        if ((Wait-Ollama) -or (Start-OllamaServe)) {
            $S.OllamaUp = $true
        } else {
            Warn "Ollama is installed but the server did not start; run: ollama serve"
            $S.OllamaStatus = "installed (server not running; start it with: ollama serve)"
        }
    }

    function Invoke-OptionalDownloads {
        $S.SetupDone = "no"
        $S.OllamaDone = "no"
        $S.OllamaStatus = "not checked"
        $S.OllamaUp = $false
        # The lite installer does not offer or install Ollama (one the user installs still works); setup is full-only too.
        if ($S.Lite) {
            $S.OllamaStatus = "not installed by lite"
            if ($S.OllamaChoice -eq "1") {
                Warn "The lite installer does not install Ollama, so -Ollama / CUTPOINT_OLLAMA=1 is ignored (an Ollama you install yourself still works)."
            }
            return
        }
        Invoke-OllamaOffer
        if (Ask "Download models now with 'cutpoint setup' (about 2.5 GB, 3.5 GB with an NVIDIA GPU)?" $true) {
            if (Invoke-Run @("cutpoint", "setup")) {
                $S.SetupDone = "yes"
            } else {
                Warn "cutpoint setup failed; run it again later."
                $S.SetupDone = "failed"
            }
        }
        if ($S.OllamaUp) {
            if (Ask "Pull $OLLAMA_MODEL with Ollama (about 6.6 GB)?" $true) {
                if (Invoke-Run @("ollama", "pull", $OLLAMA_MODEL)) {
                    $S.OllamaDone = "yes"
                } else {
                    Warn "ollama pull failed; run it again later."
                    $S.OllamaDone = "failed"
                }
            }
        }
    }

    function Write-Summary {
        Say ""
        if ($S.DryRun) {
            Say "Dry run: nothing was changed."
            return
        }
        if ($S.Lite) { $mode = "lite (no torch, no events/GPU extras)" } else { $mode = "full" }
        $tools = "?"
        try { $t = [string](& uv tool dir 2>$null | Select-Object -First 1); if ($t) { $tools = $t } } catch { }
        Say "Cutpoint is installed."
        Say "  Mode:      $mode"
        Say "  Torch:     $($S.Backend) ($($S.BackendWhy))"
        Say "  Version:   $($S.InstalledVersion)"
        Say "  Source:    $($S.Source)"
        Say "  Installed: $tools\cutpoint (command in $($S.BinDir))"
        Say "  Ollama:    $($S.OllamaStatus)"
        if ($S.FfmpegMissing) { Say "  Editing:   not ready (ffmpeg and ffprobe not found)" } elseif ($S.FfmpegOld) { Say "  Editing:   not ready (ffmpeg is older than 6.1)" } else { Say "  Editing:   ready" }
        Say ""
        Say "Next steps:"
        if (-not $S.BinOnPath) {
            Say "  - Open a new terminal so cutpoint is on your PATH (or: `$env:PATH = `"$($S.BinDir);`$env:PATH`")."
        }
        if ($S.FfmpegMissing) {
            Say "  - Install ffmpeg and ffprobe (not found): cutpoint setup --only ffmpeg (no tested build for this system: winget install --id $FFMPEG_ID -e)"
        }
        if ($S.FfmpegOld) {
            Say "  - Install ffmpeg 6.1 or newer and set CUTPOINT_FFMPEG and CUTPOINT_FFPROBE to it."
        }
        if ($S.OllamaHint) {
            Say "  - $($S.OllamaHint)"
        }
        if ($S.OllamaUp -and $S.OllamaDone -ne "yes") {
            if ($S.OllamaDone -eq "failed") {
                Say "  - The model pull failed; run it again (about 6.6 GB): ollama pull $OLLAMA_MODEL"
            } else {
                Say "  - Pull the vision model (about 6.6 GB): ollama pull $OLLAMA_MODEL"
            }
        }
        if ($S.OllamaDone -eq "yes") {
            Say "  - Ollama model pulled: $OLLAMA_MODEL (used by --vision and AI Chat)."
        }
        if ((-not $S.Lite) -and $S.SetupDone -ne "yes") {
            Say "  - Download the models (about 2.5 GB, 3.5 GB with an NVIDIA GPU): cutpoint setup"
        }
        Say "  - Start the browser workspace: cutpoint ui"
        Say "  - Edit a video: cutpoint edit PATH-TO-VIDEO"
        Say "  - Instructions for AI agents: cutpoint guide"
        if ($S.Lite) {
            Say "  - Lite has no torch: for every feature run this installer again without -Lite."
        }
        Say '  - Upgrade or switch mode: run this installer again (not "uv tool upgrade", it drops the torch build).'
    }

    # ------------------------------------------------------------ main

    try {
        if ($Help) {
            [Console]::Out.WriteLine((Get-Usage))
            return 0
        }
        Read-Arguments
        Test-Platform
        Initialize-Path
        Select-Backend
        Resolve-Source

        if ($S.Lite) {
            Say "Cutpoint installer: lite mode, source $($S.Source)"
        } else {
            Say "Cutpoint installer: full mode, torch $($S.Backend) ($($S.BackendWhy)), source $($S.Source)"
        }
        if ($S.DryRun) { Say "Dry run: printing commands, changing nothing." }

        Confirm-Uv
        Sync-BinDir
        Install-Cutpoint
        Update-Shell
        Install-Ffmpeg
        Test-Install
        Invoke-OptionalDownloads
        Write-Summary
        # Package installed but nothing can be edited: fail, unless ffmpeg was opted out of.
        if ((-not $S.DryRun) -and $S.FfmpegMissing -and (-not $S.NoFfmpeg)) { return 1 }
        return 0
    } catch {
        $m = "$($_.Exception.Message)"
        if ($m -match '^CPEXIT:(\d+)$') { return [int]$Matches[1] }
        [Console]::Error.WriteLine("ERROR: $m")
        return 1
    }
}

# Everything is defined above; this is what runs, so a truncated download does nothing.
$cutpointExit = Invoke-CutpointInstaller -Lite ([bool]$Lite) -Yes ([bool]$Yes) -DryRun ([bool]$DryRun) `
    -Cpu ([bool]$Cpu) -Cuda ([bool]$Cuda) -Source $Source -NoFfmpeg ([bool]$NoFfmpeg) `
    -Ollama ([bool]$Ollama) -NoOllama ([bool]$NoOllama) -Help ([bool]$Help) -Extra $args
Remove-Item -Path Function:\Invoke-CutpointInstaller -ErrorAction SilentlyContinue
if ($PSCommandPath) {
    # Run as a file: report the exit code. (Under `irm | iex` there is no file and exit would close the terminal.)
    exit $cutpointExit
}
# Under `irm | iex` the script-level parameters and $cutpointExit live in the caller's scope: remove them.
$global:LASTEXITCODE = [int]$cutpointExit
Remove-Variable -Name Lite, Yes, DryRun, Cpu, Cuda, Source, NoFfmpeg, Ollama, NoOllama, Help, cutpointExit -ErrorAction SilentlyContinue
if ($global:LASTEXITCODE -ne 0) { throw "Cutpoint installer failed (exit $global:LASTEXITCODE)." }
