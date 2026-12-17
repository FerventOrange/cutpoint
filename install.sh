#!/bin/sh
# Cutpoint installer for Linux (and macOS, CPU only).
#
#   curl -LsSf https://github.com/FerventOrange/cutpoint/releases/latest/download/install.sh | sh
#   curl -LsSf https://github.com/FerventOrange/cutpoint/releases/latest/download/install.sh | sh -s -- --lite
#
# Installs uv when it is missing, then Cutpoint as a uv tool with the right torch build for this
# machine, then the ffmpeg build Cutpoint is tested with (cutpoint setup --only ffmpeg). macOS:
# Homebrew's ffmpeg; a system with no tested build: the package manager's. Re-running it upgrades
# or switches mode.
# Run `sh install.sh --help` for the options. POSIX sh; checked with shellcheck, sh -n, dash -n.
#
# Release stamping: the release process sets the line below to the version just published on
# PyPI (for example: sed -i 's/^CUTPOINT_VERSION_DEFAULT=.*/CUTPOINT_VERSION_DEFAULT="0.4.0"/'
# install.sh) and attaches/serves the script from that tag. The env var CUTPOINT_VERSION
# overrides it at run time.
CUTPOINT_VERSION_DEFAULT="0.7.0"

# uv is installed from this pinned installer when missing (keep in step with the Dockerfile pin).
UV_VERSION="0.13.15"
# SHA256 of that version's installer script (https://astral.sh/uv/$UV_VERSION/install.sh), checked
# before it runs. Bump it with UV_VERSION; `python scripts/check_uv_pin.py --urls` prints the new one.
UV_INSTALLER_SHA256="5a0906a450d34d1fe2a5436538ca85129d0bd906a358aad064e0a4936ea4c277"
# Oldest uv that has `uv tool install --torch-backend`.
UV_MIN_MAJOR=0
UV_MIN_MINOR=13

GIT_URL="https://github.com/FerventOrange/cutpoint.git"
PYTHON_VERSION="3.13"
CUDA_BACKEND="cu126"
OLLAMA_MODEL="qwen3.5:9b"
OLLAMA_URL="http://127.0.0.1:11434"

usage() {
  cat <<'EOF'
Cutpoint installer

Usage: install.sh [options]

Installs uv when missing, then Cutpoint as a uv tool (run again to upgrade), then the ffmpeg
build Cutpoint is tested with (macOS: Homebrew's, untested; a system with no tested build: your
package manager's). An ffmpeg you have is left alone.

Modes:
  (default)         Full: every feature. With an NVIDIA GPU: CUDA torch and GPU libraries
                    ("cutpoint[all]", several GB). Without: CPU torch ("cutpoint[events]").
  --lite            Lite: no torch, no events/GPU extras ("cutpoint"). Analyze, clips,
                    assemble and edit work on the CPU. The lite installer does not offer, install
                    or start Ollama; one you install yourself still works with lite.

Options:
  --yes, -y         Answer yes to the optional steps (install Ollama on macOS, cutpoint setup, Ollama model).
  --ollama          Install Ollama when it is missing, without asking (macOS; on Linux the
                    installer prints Ollama's command instead). Full mode only: with --lite
                    it prints a warning and is ignored.
  --no-ollama       Never offer to install Ollama (full mode; lite never offers it).
  --dry-run         Print every command that would run and change nothing.
  --cpu             Force CPU torch even when an NVIDIA GPU is found.
  --cuda            Force CUDA torch (cu126) even when no NVIDIA GPU is found.
  --source SRC      pypi (default; the pinned release), git or git@REF (branch, tag or commit
                    of the GitHub repository), or a local path (checkout, wheel or sdist).
  --no-ffmpeg       Do not install ffmpeg.
  --help, -h        Show this help.

Environment (a flag wins over its variable; empty, 0, no, false and off, in any case, count as off;
any other value counts as on):
  CUTPOINT_LITE=1          same as --lite
  CUTPOINT_YES=1           same as --yes
  CUTPOINT_DRY_RUN=1       same as --dry-run
  CUTPOINT_NO_FFMPEG=1     same as --no-ffmpeg
  CUTPOINT_OLLAMA=1|0      same as --ollama / --no-ollama
  CUTPOINT_TORCH=cpu|cuda  same as --cpu / --cuda
  CUTPOINT_SOURCE=SRC      same as --source
  CUTPOINT_VERSION=X.Y.Z   release to install for --source pypi (default: the version in this script)
  CUTPOINT_NO_MODIFY_PATH=1  do not run `uv tool update-shell`
  UV_TOOL_DIR, UV_TOOL_BIN_DIR, XDG_BIN_HOME   where uv puts tools and their commands
                           (default: ~/.local/share/uv/tools and ~/.local/bin)

Optional prompts (they read from /dev/tty, so they also work under `curl | sh`; the Ollama
install defaults to No, "cutpoint setup" and the model pull default to Yes: Enter accepts them;
with no terminal the answer is No unless --yes is given):
  - Install Ollama (full mode only; the lite installer skips this step), when it is not found. Ollama runs the
    local AI models for --vision rating and the AI assistant. macOS: `brew install ollama`, or the
    download link when Homebrew is missing; afterwards it runs `brew services start ollama` and,
    only when that fails, starts `ollama serve` in the background (log:
    ~/.local/state/cutpoint/ollama-serve.log). Linux: it does not ask and prints Ollama's official
    command (curl -fsSL https://ollama.com/install.sh | sh) for you to run: that script needs sudo
    and has no published checksum, so this installer never runs it. A declined or failed
    Ollama install never fails the Cutpoint install.
  - "cutpoint setup" (model weights, about 2.5 GB, 3.5 GB with an NVIDIA GPU), full mode only.
  - Pull qwen3.5:9b (about 6.6 GB), full mode only, when Ollama is running.
EOF
}

# ---------------------------------------------------------------- output helpers

say() { printf '%s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

have() { command -v "$1" >/dev/null 2>&1; }

is_on() {
  case "${1:-}" in
    '' | 0 | [Nn][Oo] | [Ff][Aa][Ll][Ss][Ee] | [Oo][Ff][Ff]) return 1 ;;
    *) return 0 ;;
  esac
}

# Print one argument so it can be pasted into a shell.
quote_arg() {
  case "$1" in
    '' | *[!A-Za-z0-9_./:=@%+,-]*)
      case "$1" in
        *'"'* | *'$'* | *'`'* | *\\* | *'!'*)
          printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
          ;;
        *) printf '"%s"' "$1" ;;
      esac
      ;;
    *) printf '%s' "$1" ;;
  esac
}

show_cmd() {
  out=""
  for a in "$@"; do
    out="$out $(quote_arg "$a")"
  done
  say "+${out}"
}

# Print the command; run it unless --dry-run.
run() {
  show_cmd "$@"
  if [ "$DRY_RUN" = 1 ]; then
    return 0
  fi
  "$@"
}

# True when a terminal can be opened for prompts (also under `curl | sh`).
has_tty() { (: </dev/tty) 2>/dev/null; }

# Reads one line from the terminal into $reply (a function so tests can fake the terminal).
read_tty_reply() {
  reply=""
  # EOF or an error with nothing typed is not Enter: it is No
  read -r reply </dev/tty || { [ -n "$reply" ] || reply=n; }
}

# ask "question" [yes]: prints the question and returns 0 for yes. Default No; with a second
# argument "yes" the default is Yes (Enter accepts). With --yes it is always yes; with no terminal
# (or a dry run) it is always no, whatever the default.
ask() {
  if [ "$ASSUME_YES" = 1 ]; then
    say "$1 yes (--yes)"
    return 0
  fi
  if [ "$DRY_RUN" = 1 ]; then
    say "$1 no (dry run does not prompt)"
    return 1
  fi
  if ! has_tty; then
    say "$1 no (no terminal to ask; use --yes to accept)"
    return 1
  fi
  if [ "${2:-}" = yes ]; then
    printf '%s [Y/n] ' "$1" >&2
  else
    printf '%s [y/N] ' "$1" >&2
  fi
  read_tty_reply
  case "$reply" in
    y | Y | yes | YES | Yes) return 0 ;;
    "") [ "${2:-}" = yes ] ;;
    *) return 1 ;;
  esac
}

# ---------------------------------------------------------------- arguments

# Wrong command line: usage and the message on stderr, exit 2.
bad_usage() {
  usage >&2
  printf 'ERROR: %s\n' "$1" >&2
  exit 2
}

parse_args() {
  LITE=0
  ASSUME_YES=0
  DRY_RUN=0
  NO_FFMPEG=0
  TORCH=""
  FLAG_TORCH=""
  OLLAMA_CHOICE=""
  FLAG_OLLAMA=""
  LITE_FLAG=0
  SOURCE=""
  is_on "${CUTPOINT_LITE:-}" && LITE=1
  is_on "${CUTPOINT_YES:-}" && ASSUME_YES=1
  is_on "${CUTPOINT_DRY_RUN:-}" && DRY_RUN=1
  is_on "${CUTPOINT_NO_FFMPEG:-}" && NO_FFMPEG=1
  SOURCE=${CUTPOINT_SOURCE:-}
  if [ -n "${CUTPOINT_OLLAMA:-}" ]; then
    if is_on "$CUTPOINT_OLLAMA"; then OLLAMA_CHOICE=1; else OLLAMA_CHOICE=0; fi
  fi
  while [ $# -gt 0 ]; do
    case "$1" in
      --lite)
        LITE=1
        LITE_FLAG=1
        ;;
      --yes | -y) ASSUME_YES=1 ;;
      --dry-run) DRY_RUN=1 ;;
      --no-ffmpeg) NO_FFMPEG=1 ;;
      --ollama | --no-ollama)
        case "$1" in
          --ollama) want=1 ;;
          *) want=0 ;;
        esac
        if [ -n "$FLAG_OLLAMA" ] && [ "$FLAG_OLLAMA" != "$want" ]; then
          bad_usage "--ollama and --no-ollama contradict each other"
        fi
        FLAG_OLLAMA=$want
        OLLAMA_CHOICE=$want
        ;;
      --cpu | --cuda)
        want=${1#--}
        if [ -n "$FLAG_TORCH" ] && [ "$FLAG_TORCH" != "$want" ]; then
          bad_usage "--cpu and --cuda contradict each other"
        fi
        FLAG_TORCH=$want
        TORCH=$want
        ;;
      --source)
        case "${2:-}" in
          '' | -*) bad_usage "missing value for --source (pypi, git[@ref] or a path)" ;;
        esac
        SOURCE=$2
        shift
        ;;
      --source=*) SOURCE=${1#--source=} ;;
      --help | -h)
        usage
        exit 0
        ;;
      *)
        bad_usage "unknown option: $1"
        ;;
    esac
    shift
  done
  if [ "$LITE_FLAG" = 1 ] && [ -n "$FLAG_TORCH" ]; then
    bad_usage "--lite has no torch, so it cannot be combined with --$FLAG_TORCH"
  fi
  if [ -z "$TORCH" ]; then
    case "${CUTPOINT_TORCH:-}" in
      '') ;;
      cpu | cuda) TORCH=${CUTPOINT_TORCH} ;;
      *) die "CUTPOINT_TORCH must be cpu or cuda, got: $CUTPOINT_TORCH" ;;
    esac
  fi
  [ -n "$SOURCE" ] || SOURCE=pypi
  CUTPOINT_VERSION=${CUTPOINT_VERSION:-$CUTPOINT_VERSION_DEFAULT}
  [ "$SOURCE" != pypi ] || check_version
}

# Print a run of digits as a number that fits shell arithmetic: leading zeros dropped, more than
# 9 digits (0.99999999999.0) a huge value, so a test on it never errors.
clamp_num() {
  _n=$1
  while [ "${_n#0}" != "$_n" ]; do _n=${_n#0}; done
  [ -n "$_n" ] || _n=0
  if [ "${#_n}" -gt 9 ]; then _n=999999999; fi
  printf '%s\n' "$_n"
}

# Releases before 0.4.0 need the ui extra for the browser workspace, which this installer no
# longer asks for. Only major.minor are compared, numerically; a leading v and a pre-release
# suffix (0.4.0rc1) are ignored, so 0.4.0rc1 counts as 0.4.0. A version that does not start
# with N.N is left to uv to reject.
check_version() {
  _ver=${CUTPOINT_VERSION#v}
  _mm=$(printf '%s\n' "$_ver" | sed -n 's/^\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1 \2/p')
  [ -n "$_mm" ] || return 0
  _major=$(clamp_num "${_mm% *}")
  _minor=$(clamp_num "${_mm#* }")
  if [ "$_major" -eq 0 ] && [ "$_minor" -lt 4 ]; then
    die "Cutpoint $CUTPOINT_VERSION is older than 0.4.0, the oldest release this installer can install; install it with pip or uv directly, or use a newer version."
  fi
}

# ---------------------------------------------------------------- platform

detect_os() {
  OS=$(uname -s 2>/dev/null || echo unknown)
  ARCH=$(uname -m 2>/dev/null || echo unknown)
  case "$OS" in
    Linux | Darwin) ;;
    *) die "This installer supports Linux and macOS. On Windows use install.ps1." ;;
  esac
}

nvidia_found() {
  [ "$OS" = Linux ] || return 1
  for smi in nvidia-smi /usr/lib/wsl/lib/nvidia-smi; do
    if have "$smi" || [ -x "$smi" ]; then
      if "$smi" -L 2>/dev/null | grep -q '^GPU [0-9]'; then
        return 0
      fi
    fi
  done
  [ -r /proc/driver/nvidia/version ]
}

choose_backend() {
  BACKEND=none
  BACKEND_WHY=""
  if [ "$LITE" = 1 ]; then
    if [ -n "$TORCH" ]; then
      if [ -n "$FLAG_TORCH" ]; then
        warn "--$FLAG_TORCH is ignored in lite mode (lite has no torch)."
      else
        warn "CUTPOINT_TORCH is ignored in lite mode (lite has no torch)."
      fi
    fi
    BACKEND_WHY="lite mode"
    return 0
  fi
  case "$TORCH" in
    cpu)
      BACKEND=cpu
      BACKEND_WHY="--cpu"
      ;;
    cuda)
      [ "$OS" = Linux ] || die "CUDA torch is not available on $OS."
      BACKEND=$CUDA_BACKEND
      BACKEND_WHY="--cuda"
      ;;
    *)
      if nvidia_found; then
        case "$ARCH" in
          x86_64 | amd64)
            BACKEND=$CUDA_BACKEND
            BACKEND_WHY="NVIDIA GPU found"
            ;;
          *)
            BACKEND=cpu
            BACKEND_WHY="NVIDIA GPU found, but $ARCH has no $CUDA_BACKEND wheels (use --cuda to try)"
            ;;
        esac
      else
        BACKEND=cpu
        BACKEND_WHY="no NVIDIA GPU found"
      fi
      ;;
  esac
}

# ---------------------------------------------------------------- bin dir and PATH

# Drop "name/.." pairs textually so string comparisons with PATH entries work (the directories
# need not exist yet, so no cd).
norm_dir() {
  nd=$1
  while :; do
    nd_next=$(printf '%s' "$nd" | sed 's|/[^/][^/]*/\.\./|/|; s|/[^/][^/]*/\.\.$||')
    [ "$nd_next" != "$nd" ] || break
    nd=$nd_next
  done
  printf '%s' "$nd"
}

# Same order as uv: UV_TOOL_BIN_DIR, XDG_BIN_HOME, $XDG_DATA_HOME/../bin, ~/.local/bin.
default_bin_dir() {
  if [ -n "${UV_TOOL_BIN_DIR:-}" ]; then
    BIN_DIR=$UV_TOOL_BIN_DIR
  elif [ -n "${XDG_BIN_HOME:-}" ]; then
    BIN_DIR=$XDG_BIN_HOME
  elif [ -n "${XDG_DATA_HOME:-}" ]; then
    BIN_DIR=$XDG_DATA_HOME/../bin
  else
    [ -n "${HOME:-}" ] || die "HOME is not set."
    BIN_DIR=$HOME/.local/bin
  fi
  BIN_DIR=$(norm_dir "$BIN_DIR")
}

# True when directory $1 is an entry of the PATH-style list $2. Entries are compared as
# directories: a trailing slash, "//", "/./" or a leading "~" (an unexpanded home) do not hide it.
dir_in_path() {
  dip_want=$(printf '%s' "$1" | sed 's|/\./|/|g; s|//*|/|g; s|/\.$||; s|\(.\)/$|\1|')
  dip_rest=$2:
  while [ -n "$dip_rest" ]; do
    dip_entry=${dip_rest%%:*}
    dip_rest=${dip_rest#*:}
    # shellcheck disable=SC2088 # matching a literal ~ in a PATH entry, not expanding it
    case "$dip_entry" in
      "~" | "~/"*) dip_entry=${HOME:-}${dip_entry#"~"} ;;
    esac
    dip_entry=$(printf '%s' "$dip_entry" | sed 's|/\./|/|g; s|//*|/|g; s|/\.$||; s|\(.\)/$|\1|')
    [ "$dip_entry" = "$dip_want" ] && return 0
  done
  return 1
}

# Put BIN_DIR first on PATH; BIN_ON_PATH records whether the user's own PATH had it.
use_bin_dir() {
  if dir_in_path "$BIN_DIR" "$ORIG_PATH"; then
    BIN_ON_PATH=1
  else
    BIN_ON_PATH=0
  fi
  case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *)
      PATH="$BIN_DIR:$PATH"
      export PATH
      ;;
  esac
}

setup_path() {
  ORIG_PATH=$PATH
  default_bin_dir
  use_bin_dir
}

# Once uv is there, take the directory from uv itself.
sync_bin_dir() {
  [ "$DRY_RUN" = 1 ] && return 0
  uvbin=$(uv tool dir --bin 2>/dev/null) || return 0
  [ -z "$uvbin" ] || uvbin=$(norm_dir "$uvbin")
  if [ -n "$uvbin" ] && [ "$uvbin" != "$BIN_DIR" ]; then
    BIN_DIR=$uvbin
    use_bin_dir
  fi
}

# ---------------------------------------------------------------- ffmpeg

# Run a command as root: directly, through sudo (sudo -n without a terminal), or just print it.
priv_run() {
  if [ "$(id -u)" = 0 ]; then
    run "$@"
  elif have sudo; then
    if has_tty; then
      run sudo "$@"
    else
      run sudo -n "$@"
    fi
  else
    show_cmd "$@"
    warn "sudo is not available: run the command above as root."
    return 1
  fi
}

# Where Cutpoint finds ffmpeg or ffprobe (ffmpeg_utils.find_tool, which also looks in the WinGet
# folders on Windows only): the file CUTPOINT_FFMPEG / CUTPOINT_FFPROBE names when it is set (set
# and not a file: not found, as there), else the one on PATH. Prints the path; returns 1 if none.
find_media_tool() {
  case "$1" in
    ffmpeg) fm_env=${CUTPOINT_FFMPEG:-} ;;
    *) fm_env=${CUTPOINT_FFPROBE:-} ;;
  esac
  if [ -n "$fm_env" ]; then
    [ -f "$fm_env" ] || return 1
    printf '%s\n' "$fm_env"
    return 0
  fi
  command -v "$1" 2>/dev/null
}

have_ffmpeg() { find_media_tool ffmpeg >/dev/null && find_media_tool ffprobe >/dev/null; }

# Warns when the ffmpeg Cutpoint will use is older than 6.1 and sets FFMPEG_OLD=1. A git build
# or a version it cannot read has no number: nothing is said. It never stops the install.
warn_old_ffmpeg() {
  wo_bin=$(find_media_tool ffmpeg) || return 0
  wo_to=""
  # Only the real timeout: another program of that name (Windows, old busybox) would not run ffmpeg.
  timeout 5 true >/dev/null 2>&1 </dev/null && wo_to="timeout 20"
  wo_ver=$($wo_to "$wo_bin" -version 2>/dev/null </dev/null |
    sed -n '1s/^ffmpeg version n\{0,1\}\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1 \2/p')
  [ -n "$wo_ver" ] || return 0
  wo_major=${wo_ver% *}
  wo_minor=${wo_ver#* }
  if [ "$wo_major" -lt 6 ] || { [ "$wo_major" -eq 6 ] && [ "$wo_minor" -lt 1 ]; }; then
    FFMPEG_OLD=1
    warn "ffmpeg $wo_major.$wo_minor is too old: Cutpoint needs 6.1 or newer. Install a newer build and set CUTPOINT_FFMPEG and CUTPOINT_FFPROBE to it."
  fi
}

# macOS has no tested build: Homebrew's ffmpeg, installed here before Cutpoint.
install_ffmpeg_mac() {
  if have_ffmpeg; then
    say "ffmpeg: found ($(find_media_tool ffmpeg))"
    warn_old_ffmpeg
  elif [ "$NO_FFMPEG" = 1 ]; then
    say "ffmpeg: not found, skipped (--no-ffmpeg). Install ffmpeg and ffprobe before using Cutpoint."
    FFMPEG_MISSING=1
    return 0
  else
    FFMPEG_MISSING=1
    say "ffmpeg: not found. Installing it with Homebrew."
    if have brew; then
      run brew install ffmpeg || warn "brew install ffmpeg failed; install ffmpeg yourself."
    else
      warn "Install ffmpeg (for example with Homebrew: brew install ffmpeg)."
    fi
    if [ "$DRY_RUN" != 1 ] && have_ffmpeg; then
      FFMPEG_MISSING=0
      warn_old_ffmpeg
    fi
  fi
  say "ffmpeg: macOS has no tested build; Homebrew's is used, untested."
}

# A system with no tested build (see install_ffmpeg): ffmpeg from the package manager, as before.
# An ffmpeg you already have is not touched. Cutpoint uses the one installed here and says it is
# not the tested build.
install_ffmpeg_old_way() {
  if have_ffmpeg; then
    say "ffmpeg: found ($(find_media_tool ffmpeg))"
    warn_old_ffmpeg
    return 0
  fi
  say "ffmpeg: no tested build for this system; installing one with your package manager (sudo may ask for your password)."
  if have apt-get; then
    if ! { priv_run apt-get update && priv_run apt-get install -y ffmpeg; }; then
      warn "Could not install ffmpeg; run: sudo apt-get install ffmpeg"
    fi
  elif have dnf; then
    priv_run dnf install -y ffmpeg ||
      warn "Could not install ffmpeg; Fedora needs RPM Fusion for it (https://rpmfusion.org)."
  elif have pacman; then
    priv_run pacman -S --needed --noconfirm ffmpeg ||
      warn "Could not install ffmpeg; run: sudo pacman -S ffmpeg"
  elif have zypper; then
    priv_run zypper --non-interactive install ffmpeg ||
      warn "Could not install ffmpeg; openSUSE Leap may need the Packman repository."
  else
    warn "No supported package manager (apt-get, dnf, pacman, zypper) found: install ffmpeg yourself."
  fi
  if [ "$DRY_RUN" != 1 ] && have_ffmpeg; then
    warn_old_ffmpeg
  fi
}

# Linux: the tested build, into Cutpoint's own folder (lite and full alike). An ffmpeg you
# already have is not touched; Cutpoint prefers the tested one and says so when it uses another.
# Whether this system has a tested build is asked of Cutpoint (ffmpeg_build.py is the one list):
# without one, setup installs nothing and reports no files, and the old way follows.
install_ffmpeg() {
  if [ "$NO_FFMPEG" = 1 ]; then
    say "ffmpeg: skipped (--no-ffmpeg). Later: cutpoint setup --only ffmpeg"
    return 0
  fi
  say "ffmpeg: installing the build Cutpoint is tested with (100-150 MB)."
  if [ "$DRY_RUN" = 1 ]; then
    show_cmd cutpoint setup --only ffmpeg --json
    say "  (a system with no tested build gets ffmpeg from the package manager instead)"
    return 0
  fi
  show_cmd cutpoint setup --only ffmpeg --json
  if_rc=0
  if_out=$(cutpoint setup --only ffmpeg --json) || if_rc=$?
  if [ "$if_rc" = 2 ]; then
    # Cutpoint 0.4.0 to 0.7.0 has no ffmpeg component: the command line is refused (exit 2).
    say "ffmpeg: $(cutpoint --version 2>&1 | head -n 1) has no tested build to install; using the old way."
    install_ffmpeg_old_way
    return 0
  elif [ "$if_rc" != 0 ]; then
    warn "cutpoint setup --only ffmpeg failed; run it again later."
    return 0
  fi
  # The ffmpeg entry itself (a warning can carry "files": [] too).
  case "$if_out" in
    *'"ffmpeg": {"files": []}'*) install_ffmpeg_old_way ;;
  esac
}

# ---------------------------------------------------------------- uv

uv_version_ok() {
  v=$(uv --version 2>/dev/null | awk '{print $2}')
  [ -n "$v" ] || return 1
  major=${v%%.*}
  rest=${v#*.}
  minor=${rest%%.*}
  major=${major%%[!0-9]*}
  minor=${minor%%[!0-9]*}
  [ -n "$major" ] && [ -n "$minor" ] || return 1
  major=$(clamp_num "$major")
  minor=$(clamp_num "$minor")
  if [ "$major" -gt "$UV_MIN_MAJOR" ]; then
    return 0
  fi
  [ "$major" -eq "$UV_MIN_MAJOR" ] && [ "$minor" -ge "$UV_MIN_MINOR" ]
}

# SHA256 of file $1 (lowercase hex), or nothing when no hashing tool is found.
sha256_of() {
  if have sha256sum; then
    sha256sum < "$1" | awk '{print $1}'
  elif have shasum; then
    shasum -a 256 < "$1" | awk '{print $1}'
  elif have openssl; then
    openssl dgst -sha256 < "$1" | awk '{print $NF}'
  fi
}

install_uv() {
  url="https://astral.sh/uv/$UV_VERSION/install.sh"
  if [ "$DRY_RUN" = 1 ]; then
    say "+ curl -LsSf $url -o <tmp>, check its SHA256 is $UV_INSTALLER_SHA256"
    say "+ UV_INSTALL_DIR=$BIN_DIR UV_NO_MODIFY_PATH=1 sh <tmp>"
    return 0
  fi
  tmp=$(mktemp "${TMPDIR:-/tmp}/uv-install.XXXXXX") || die "Could not create a temporary file."
  if have curl; then
    curl -LsSf "$url" -o "$tmp" || {
      rm -f "$tmp"
      die "Could not download $url"
    }
  elif have wget; then
    wget -qO "$tmp" "$url" || {
      rm -f "$tmp"
      die "Could not download $url"
    }
  else
    rm -f "$tmp"
    die "Neither curl nor wget found: install one of them (or uv from https://docs.astral.sh/uv/) and run again."
  fi
  got=$(sha256_of "$tmp")
  if [ -z "$got" ]; then
    rm -f "$tmp"
    die "No sha256sum, shasum or openssl found to check the uv installer: install uv yourself (https://docs.astral.sh/uv/) and run again."
  fi
  if [ "$got" != "$UV_INSTALLER_SHA256" ]; then
    rm -f "$tmp"
    die "The uv installer from $url has SHA256 $got, expected $UV_INSTALLER_SHA256: not running it. Install uv yourself (https://docs.astral.sh/uv/) and run again."
  fi
  say "+ sh <uv installer $UV_VERSION, SHA256 checked>"
  if ! UV_INSTALL_DIR="$BIN_DIR" UV_NO_MODIFY_PATH=1 sh "$tmp"; then
    rm -f "$tmp"
    die "The uv installer failed. Install uv yourself (https://docs.astral.sh/uv/) and run again."
  fi
  rm -f "$tmp"
  have uv || die "uv was installed but is not on PATH ($BIN_DIR). Open a new terminal and run again."
}

ensure_uv() {
  if have uv; then
    if uv_version_ok; then
      say "uv: found ($(uv --version 2>/dev/null))"
      return 0
    fi
    say "uv: $(uv --version 2>/dev/null) is older than $UV_MIN_MAJOR.$UV_MIN_MINOR (needed for --torch-backend)."
    if [ "$DRY_RUN" = 1 ]; then
      say "+ uv self update $UV_VERSION"
      return 0
    fi
    if run uv self update "$UV_VERSION"; then
      uv_version_ok && return 0
    fi
    die "Could not upgrade uv here (it was probably installed with pip, a package manager or Homebrew). Upgrade it that way to $UV_MIN_MAJOR.$UV_MIN_MINOR or newer, or remove it so this script can install its own, then run again."
  fi
  say "uv: not found. Installing uv $UV_VERSION."
  install_uv
}

# ---------------------------------------------------------------- ollama

OLLAMA_INSTALL_URL="https://ollama.com/install.sh"
OLLAMA_DOWNLOAD_URL="https://ollama.com/download"

ollama_up() {
  if have curl; then
    curl -fsS -m 2 "$OLLAMA_URL/api/version" >/dev/null 2>&1
  elif have wget; then
    wget -q -T 2 -O /dev/null "$OLLAMA_URL/api/version" 2>/dev/null
  else
    return 1
  fi
}

# Wait up to about 20 seconds for the server.
wait_ollama() {
  n=0
  while [ "$n" -lt 20 ]; do
    ollama_up && return 0
    sleep 1
    n=$((n + 1))
  done
  ollama_up
}

# Start `ollama serve` in the background (macOS, when the brew service does not) and wait for it.
start_ollama_serve() {
  olog="${XDG_STATE_HOME:-$HOME/.local/state}/cutpoint/ollama-serve.log"
  if [ "$DRY_RUN" = 1 ]; then
    say "+ nohup ollama serve > $olog 2>&1 &   (only when 'brew services start ollama' fails)"
    return 0
  fi
  mkdir -p "${olog%/*}" || return 1
  say "Ollama is not answering at $OLLAMA_URL: starting 'ollama serve' in the background (log: $olog)."
  nohup ollama serve >"$olog" 2>&1 </dev/null &
  wait_ollama
}

# Sets OLLAMA_WHY and returns 1 when Ollama cannot be installed here (macOS only: brew).
ollama_can_install() {
  OLLAMA_WHY=""
  if ! have brew; then
    OLLAMA_WHY="Homebrew not found; download Ollama from $OLLAMA_DOWNLOAD_URL"
    return 1
  fi
  return 0
}

# Run the install (macOS: brew); returns 1 on failure.
ollama_install() {
  run brew install ollama
}

# Offer to install Ollama; sets OLLAMA_STATUS and OLLAMA_UP (1 when the server is, or in a dry
# run would be, up). Never fails the install.
offer_ollama() {
  OLLAMA_UP=0
  OLLAMA_HINT=""
  if have ollama; then
    OLLAMA_STATUS="already installed"
    if ollama_up; then
      OLLAMA_UP=1
    elif [ "$DRY_RUN" != 1 ]; then
      OLLAMA_HINT="Ollama is installed but not running; start it, then: ollama pull $OLLAMA_MODEL"
    fi
    return 0
  fi
  if ollama_up; then
    OLLAMA_STATUS="server running at $OLLAMA_URL (no ollama command; not installed)"
    return 0
  fi
  if [ "$OLLAMA_CHOICE" = 0 ]; then
    OLLAMA_STATUS="skipped (--no-ollama or CUTPOINT_OLLAMA=0)"
    return 0
  fi
  if [ "$OS" != Darwin ]; then
    # Ollama's Linux script runs with sudo and has no published checksum to check it against,
    # so print the command instead of running it.
    OLLAMA_STATUS="not installed (Linux: install it yourself, see Next steps)"
    OLLAMA_HINT="Install Ollama yourself (this installer does not run its script: it needs sudo and has no published checksum): curl -fsSL $OLLAMA_INSTALL_URL | sh (read it first, or follow https://docs.ollama.com/linux), then: ollama pull $OLLAMA_MODEL"
    # A dry run prints no summary.
    [ "$DRY_RUN" = 1 ] && say "Ollama: not found. $OLLAMA_HINT"
    return 0
  fi
  if [ "$OLLAMA_CHOICE" != 1 ] && ! ask "Install Ollama (local AI models for vision rating and the AI assistant)?"; then
    OLLAMA_STATUS="declined"
    return 0
  fi
  if ! ollama_can_install; then
    warn "Ollama not installed: $OLLAMA_WHY"
    OLLAMA_STATUS="skipped ($OLLAMA_WHY)"
    return 0
  fi
  if [ "$OLLAMA_CHOICE" = 1 ]; then
    say "Installing Ollama (--ollama or CUTPOINT_OLLAMA=1)."
  fi
  if ! ollama_install; then
    warn "The Ollama install failed; install it later from $OLLAMA_DOWNLOAD_URL"
    OLLAMA_STATUS="failed (install it from $OLLAMA_DOWNLOAD_URL)"
    return 0
  fi
  OLLAMA_STATUS="installed"
  if [ "$DRY_RUN" = 1 ]; then
    say "+ brew services start ollama"
    say "+ wait up to 20 s for $OLLAMA_URL/api/version"
    start_ollama_serve
    OLLAMA_UP=1
    return 0
  fi
  if ! have ollama; then
    warn "ollama is not on PATH after the install; open a new terminal."
    OLLAMA_STATUS="installed (not on PATH yet; open a new terminal)"
    return 0
  fi
  if run brew services start ollama; then
    if wait_ollama; then
      OLLAMA_UP=1
    else
      warn "The ollama service is not answering; check: brew services info ollama"
      OLLAMA_STATUS="installed (service not answering: brew services info ollama)"
    fi
    return 0
  fi
  if start_ollama_serve && ollama_up; then
    OLLAMA_UP=1
  else
    warn "Ollama is installed but the server did not start; run: ollama serve"
    OLLAMA_STATUS="installed (server not running; start it with: ollama serve)"
  fi
}

# ---------------------------------------------------------------- cutpoint

# Sets REQ (the requirement) and NO_SOURCES.
resolve_source() {
  # The browser workspace and the keyring are core dependencies: no ui/keyring extras.
  # Releases before 0.4.0 had a real `ski` extra (action-cam telemetry); this script no longer requests it.
  if [ "$BACKEND" = none ]; then
    extra=""
  elif [ "$BACKEND" = cpu ]; then
    extra="[events]"
  else
    extra="[all]"
  fi
  NO_SOURCES=0
  case "$SOURCE" in
    pypi)
      REQ="cutpoint${extra}==$CUTPOINT_VERSION"
      ;;
    git | git@*)
      ref=${SOURCE#git}
      ref=${ref#@}
      REQ="cutpoint${extra} @ git+$GIT_URL${ref:+@$ref}"
      NO_SOURCES=1
      ;;
    *)
      if [ ! -e "$SOURCE" ]; then
        die "--source path does not exist: $SOURCE"
      fi
      dir=$(dirname -- "$SOURCE")
      base=$(basename -- "$SOURCE")
      if abs=$(CDPATH='' cd -- "$dir" 2>/dev/null && pwd); then
        case "$abs" in
          /) abs_path="/$base" ;;
          *) abs_path="$abs/$base" ;;
        esac
      else
        abs_path=$SOURCE
      fi
      [ "$base" != . ] || abs_path=$abs
      enc=$(printf '%s' "$abs_path" | sed 's/%/%25/g; s/ /%20/g; s/#/%23/g; s/?/%3F/g')
      REQ="cutpoint${extra} @ file://$enc"
      # The checkout's own [tool.uv.sources] pins torch to the cu126 index and would beat
      # --torch-backend; a PyPI wheel has no such table, so ignore it to match a release.
      NO_SOURCES=1
      ;;
  esac
}

install_cutpoint() {
  set -- uv tool install "$REQ"
  if [ "$BACKEND" != none ]; then
    set -- "$@" --torch-backend "$BACKEND"
  fi
  set -- "$@" --python "$PYTHON_VERSION" --reinstall
  if [ "$NO_SOURCES" = 1 ]; then
    set -- "$@" --no-sources
  fi
  if [ "$LITE" = 0 ]; then
    if [ "$BACKEND" = "$CUDA_BACKEND" ]; then
      say "Downloading Cutpoint with CUDA torch and GPU libraries (several GB); this can take a while."
    else
      say "Downloading Cutpoint with CPU torch (about 600 MB to download, about 2 GB on disk); this can take a while."
    fi
  fi
  run "$@" || die "uv tool install failed. Fix the error above and run again."
}

update_shell() {
  if is_on "${CUTPOINT_NO_MODIFY_PATH:-}"; then
    return 0
  fi
  if [ "$BIN_ON_PATH" = 1 ]; then
    return 0
  fi
  # uv skips the rc files when the bin dir is on PATH, and setup_path put it there: ask uv with
  # the PATH the user had.
  show_cmd uv tool update-shell
  if [ "$DRY_RUN" = 1 ]; then
    return 0
  fi
  # uv picks the rc files from $SHELL; some bare environments (containers, env -i) lack it.
  # It exits 2 with "already up-to-date" on a re-run, which is fine.
  if shell_out=$(env PATH="$ORIG_PATH" SHELL="${SHELL:-/bin/bash}" "$(command -v uv)" tool update-shell 2>&1); then
    say "$shell_out"
    return 0
  fi
  case "$shell_out" in
    *"already up-to-date"*) say "Shell configuration is already up to date." ;;
    *)
      printf '%s\n' "$shell_out" >&2
      warn "uv tool update-shell failed; add $BIN_DIR to PATH yourself."
      ;;
  esac
}

verify() {
  if [ "$DRY_RUN" = 1 ]; then
    say "+ cutpoint --version"
    say "+ cutpoint capabilities --json"
    return 0
  fi
  have cutpoint || die "cutpoint is not on PATH after the install ($BIN_DIR). Open a new terminal and run: cutpoint --version"
  show_cmd cutpoint --version
  INSTALLED_VERSION=$(cutpoint --version 2>&1) || die "cutpoint --version failed: $INSTALLED_VERSION"
  say "$INSTALLED_VERSION"
  show_cmd cutpoint capabilities --json
  caps=$(cutpoint capabilities --json 2>/dev/null) && CAPS_OK=1 || CAPS_OK=0
  case "$caps" in
    *'"ok": true'*) ;;
    *) CAPS_OK=0 ;;
  esac
  # Installed is not the same as ready to edit: without ffmpeg and ffprobe nothing can be cut.
  case "$caps" in
    *'"ffmpeg_missing"'*) FFMPEG_MISSING=1 ;;
  esac
  if [ "$CAPS_OK" = 1 ]; then
    say "capabilities: ok"
    FFMPEG_MISSING=0 # found off PATH too (CUTPOINT_FFMPEG)
  elif [ "$FFMPEG_MISSING" = 1 ]; then
    warn "ffmpeg or ffprobe was not found, so Cutpoint cannot edit yet (cutpoint capabilities says where it looks)."
  else
    warn "cutpoint capabilities --json did not report ok; run 'cutpoint capabilities' to see why."
  fi
}

optional_downloads() {
  SETUP_DONE="no"
  OLLAMA_DONE="no"
  OLLAMA_STATUS="not checked"
  OLLAMA_UP=0
  # The lite installer does not offer or install Ollama (one the user installs still works); setup is full-only too.
  if [ "$LITE" = 1 ]; then
    OLLAMA_STATUS="not installed by lite"
    if [ "$OLLAMA_CHOICE" = 1 ]; then
      warn "The lite installer does not install Ollama, so --ollama / CUTPOINT_OLLAMA=1 is ignored (an Ollama you install yourself still works)."
    fi
  else
    offer_ollama
  fi
  if [ "$LITE" = 0 ]; then
    if ask "Download models now with 'cutpoint setup' (about 2.5 GB, 3.5 GB with an NVIDIA GPU)?" yes; then
      if run cutpoint setup; then
        SETUP_DONE=yes
      else
        warn "cutpoint setup failed; run it again later."
        SETUP_DONE=failed
      fi
    fi
  fi
  if [ "$OLLAMA_UP" = 1 ]; then
    if ask "Pull $OLLAMA_MODEL with Ollama (about 6.6 GB)?" yes; then
      if run ollama pull "$OLLAMA_MODEL"; then
        OLLAMA_DONE=yes
      else
        warn "ollama pull failed; run it again later."
        OLLAMA_DONE=failed
      fi
    fi
  fi
}

summary() {
  say ""
  if [ "$DRY_RUN" = 1 ]; then
    say "Dry run: nothing was changed."
    return 0
  fi
  if [ "$LITE" = 1 ]; then
    mode="lite (no torch, no events/GPU extras)"
  else
    mode="full"
  fi
  tools=$(uv tool dir 2>/dev/null || echo "?")
  say "Cutpoint is installed."
  say "  Mode:      $mode"
  say "  Torch:     $BACKEND ($BACKEND_WHY)"
  say "  Version:   $INSTALLED_VERSION"
  say "  Source:    $SOURCE"
  say "  Installed: $tools/cutpoint (command in $BIN_DIR)"
  say "  Ollama:    $OLLAMA_STATUS"
  if [ "${FFMPEG_MISSING:-0}" = 1 ]; then
    say "  Editing:   not ready (ffmpeg and ffprobe not found)"
  elif [ "${FFMPEG_OLD:-0}" = 1 ]; then
    say "  Editing:   not ready (ffmpeg is older than 6.1)"
  else
    say "  Editing:   ready"
  fi
  say ""
  say "Next steps:"
  if [ "$BIN_ON_PATH" = 0 ]; then
    say "  - Open a new terminal so cutpoint is on your PATH (or: export PATH=\"$BIN_DIR:\$PATH\")."
  fi
  if [ "${FFMPEG_MISSING:-0}" = 1 ]; then
    say "  - Install ffmpeg and ffprobe (not found): cutpoint setup --only ffmpeg (macOS: brew install ffmpeg)"
  fi
  if [ "${FFMPEG_OLD:-0}" = 1 ]; then
    say "  - Install ffmpeg 6.1 or newer and set CUTPOINT_FFMPEG and CUTPOINT_FFPROBE to it."
  fi
  if [ -n "${OLLAMA_HINT:-}" ]; then
    say "  - $OLLAMA_HINT"
  fi
  if [ "$OLLAMA_UP" = 1 ] && [ "$OLLAMA_DONE" != yes ]; then
    if [ "$OLLAMA_DONE" = failed ]; then
      say "  - The model pull failed; run it again (about 6.6 GB): ollama pull $OLLAMA_MODEL"
    else
      say "  - Pull the vision model (about 6.6 GB): ollama pull $OLLAMA_MODEL"
    fi
  fi
  if [ "$OLLAMA_DONE" = yes ]; then
    say "  - Ollama model pulled: $OLLAMA_MODEL (used by --vision and AI Chat)."
  fi
  if [ "$LITE" = 0 ] && [ "$SETUP_DONE" != yes ]; then
    say "  - Download the models (about 2.5 GB, 3.5 GB with an NVIDIA GPU): cutpoint setup"
  fi
  say "  - Start the browser workspace: cutpoint ui"
  say "  - Edit a video: cutpoint edit PATH-TO-VIDEO"
  say "  - Instructions for AI agents: cutpoint guide"
  if [ "$LITE" = 1 ]; then
    say "  - Lite has no torch: for every feature run this installer again without --lite."
  fi
  say "  - Upgrade or switch mode: run this installer again."
}

main() {
  FFMPEG_MISSING=0
  FFMPEG_OLD=0
  INSTALLED_VERSION="?"
  parse_args "$@"
  detect_os
  setup_path
  choose_backend
  resolve_source

  if [ "$LITE" = 1 ]; then
    say "Cutpoint installer: lite mode, source $SOURCE"
  else
    say "Cutpoint installer: full mode, torch $BACKEND ($BACKEND_WHY), source $SOURCE"
  fi
  [ "$DRY_RUN" = 0 ] || say "Dry run: printing commands, changing nothing."

  [ "$OS" != Darwin ] || install_ffmpeg_mac
  ensure_uv
  sync_bin_dir
  install_cutpoint
  update_shell
  [ "$OS" = Darwin ] || install_ffmpeg
  verify
  optional_downloads
  summary
  # Package installed but nothing can be edited: fail, unless ffmpeg was opted out of.
  if [ "$DRY_RUN" = 0 ] && [ "$FFMPEG_MISSING" = 1 ] && [ "$NO_FFMPEG" = 0 ]; then
    exit 1
  fi
}

# Everything is defined above; this last line is what runs, so a truncated download does nothing.
main "$@"
