# Getting started

## Requirements

| Requirement | Notes |
|---|---|
| Python 3.13 | `pyproject.toml` pins `>=3.13,<3.14`. uv installs it for you; use that uv-managed Python, not the Microsoft Store build. |
| [uv](https://docs.astral.sh/uv/) | Manages the virtual environment and dependencies. |
| ffmpeg and ffprobe 6.1 or newer | Decoding, loudness, encoding. `cutpoint setup --only ffmpeg` gets the build Cutpoint is tested with (Windows, Linux). Working NVIDIA/AMD encoders are probed; libx264 is the software fallback. |
| NVIDIA GPU (recommended) | Whisper transcription uses CUDA when the `gpu` extra is installed and falls back to the CPU otherwise. The optional `events` layers pick the GPU automatically and run on the CPU otherwise, much more slowly. |
| Ollama (optional) | Several optional steps use it, some of them on by default ([the full list](#optional-ollama-for-frame-rating-and-ai-chat)); everything works without it. |
| Disk space | Caches and models live under the data folder. Models for `cutpoint setup` are large (see [Download models](#download-models-only-for-cutpoint-events)). Clips and finals are re-encoded, so budget for them in the project folder. |

Windows and Linux are tested (CI runs the tests on both). Lite
transcribes on the CPU. For GPU Whisper on an NVIDIA GPU, use the full install, which includes
the `gpu` extra (the CUDA libraries cuBLAS and cuDNN, about 3.6 GB).

## Install

Run the installer. It installs uv when it is missing, then Cutpoint as a global `cutpoint` command
with the torch build for your machine, then the ffmpeg build Cutpoint is tested with (100 to 150 MB,
the same one in the Docker image), by running `cutpoint setup --only ffmpeg`. Lite gets it too. An
ffmpeg you already have is left alone. Where there is no tested build (macOS, Windows on ARM, other rare systems),
the installer uses Homebrew's, WinGet's or your package manager's ffmpeg instead; Cutpoint uses it and
warns once per command that it is not the tested build.

Linux and macOS (macOS gets CPU torch only):

```bash
curl -LsSf https://github.com/FerventOrange/cutpoint/releases/latest/download/install.sh | sh
```

Windows (PowerShell):

```powershell
irm https://github.com/FerventOrange/cutpoint/releases/latest/download/install.ps1 | iex
```

- **Pinned to a release.** Releases after 0.4.0 (0.4.0 and earlier have no such files)
  have `install.sh`, `install.ps1` and `SHA256SUMS` as assets, with that
  release's version stamped in as the default (`--source pypi` installs exactly it). Replace
  `X.Y.Z` with a release tag such as `0.5.0` (tags have no `v`):
  `curl -LsSf https://github.com/FerventOrange/cutpoint/releases/download/X.Y.Z/install.sh | sh`
  and `irm https://github.com/FerventOrange/cutpoint/releases/download/X.Y.Z/install.ps1 | iex`.
  The commands above use the newest release. To verify a download first, fetch the script and `SHA256SUMS` from the same
  release, then run `sha256sum -c --ignore-missing SHA256SUMS` (Linux) or
  `shasum -a 256 -c --ignore-missing SHA256SUMS` (macOS). On Windows compare
  `(Get-FileHash install.ps1 -Algorithm SHA256).Hash` with the line for `install.ps1` in `SHA256SUMS`.

`sh install.sh --help` and `.\install.ps1 -Help` list every option and variable. `irm | iex`
cannot pass parameters, so on Windows each option also has a `CUTPOINT_*` variable; the variables
work in `install.sh` too. A flag wins over its variable, and an empty value or
`0` counts as off. So do `no` and `false`: on Windows in any case, in `install.sh` exactly as
`no`, `NO`, `false` or `FALSE`. Any other value counts as on.

### Full or lite

| Edition | What you get | How to ask for it |
|---|---|---|
| Full (default) | Every feature. With an NVIDIA GPU: CUDA torch and the GPU libraries (several GB). Without: CPU torch | No option |
| Lite | No torch, no `events` or `gpu` extras; the lite installer does not install Ollama (one you install yourself still works for vision and the AI Chat). `analyze`, `clips`, `assemble`, `edit` and `cutpoint ui` still run on the CPU | `sh -s -- --lite`, `curl ... \| CUTPOINT_LITE=1 sh`, `.\install.ps1 -Lite`, or `$env:CUTPOINT_LITE = 1` before `irm \| iex` |

```bash
curl -LsSf https://github.com/FerventOrange/cutpoint/releases/latest/download/install.sh | sh -s -- --lite
```

```powershell
$env:CUTPOINT_LITE = 1; irm https://github.com/FerventOrange/cutpoint/releases/latest/download/install.ps1 | iex
```

To go from lite to full, run the installer again without `--lite` (`-Lite`) and with
`CUTPOINT_LITE` unset (`Remove-Item Env:CUTPOINT_LITE` in PowerShell, `unset CUTPOINT_LITE` in a
shell). If the variable is still set, the installer installs lite again. `--lite` cannot be
combined with `--cpu` or `--cuda`. `cutpoint capabilities` shows the edition.

### Other options

- `--source SRC` (`-Source`, `CUTPOINT_SOURCE`; for example `sh -s -- --source git`, or
  `$env:CUTPOINT_SOURCE = 'git'` before `irm | iex`): `pypi` (the default, the pinned release), `git`
  or `git@REF` (a branch, tag or commit of the GitHub repository), or a local path (a checkout,
  wheel or sdist). `CUTPOINT_VERSION=X.Y.Z` picks the release for `pypi`; the installers refuse a version below 0.4.0 (exit 1, nothing installed). A `git@REF` or local source is not checked, but it also needs 0.4.0 or later: older releases need the `ui` extra, which the installers no longer ask for.
- `--cpu` / `--cuda` (`CUTPOINT_TORCH=cpu|cuda`): force the CPU or the CUDA (cu126) torch build.
- `--no-ffmpeg` (`CUTPOINT_NO_FFMPEG=1`): do not install ffmpeg (later: `cutpoint setup --only ffmpeg`).
  `CUTPOINT_NO_MODIFY_PATH=1`: do not run `uv tool update-shell`.
- `--dry-run` (`-DryRun`): print every command and change nothing.

### Prompts

In full mode the installer asks up to three optional questions. They
read from the terminal, so they also work under `curl | sh`; with no terminal the answer is No.

1. Install Ollama, when it is not found (`winget` on Windows, `brew` on macOS; on Linux the
   installer does not ask and prints Ollama's install command). A declined or failed Ollama
   install never fails the Cutpoint install. Without it, and without a hosted Vision model allowed in the Models tab, the footage check of `--style auto`
   has no model to ask ([what then happens](#optional-ollama-for-frame-rating-and-ai-chat)).
2. Run `cutpoint setup` (model weights, about 2.5 GB, 3.5 GB with an NVIDIA GPU). Enter means yes.
3. Pull the `qwen3.5:9b` model (about 6.6 GB), when Ollama is running. Enter means yes.

Lite asks none of them. To skip the prompts: `--yes` (`-Yes`, `CUTPOINT_YES=1`) answers yes to
all; `--ollama` / `--no-ollama` (`-Ollama` / `-NoOllama`, `CUTPOINT_OLLAMA=1|0`) decide only the
Ollama question. The Ollama question defaults to No; the other two default to Yes. If you answer No,
run `cutpoint setup` later; `cutpoint capabilities` lists the files still missing.

### Upgrade

Run the installer again. Do not use `uv tool upgrade` or a plain `uv tool install`: they drop the
torch build chosen for your machine.

The installer remembers none of your earlier options. Give the same ones again: without `--lite`
a lite install becomes full, and without `--source` a git or path install goes back to PyPI.

### Other sources

The installers install from PyPI, from `github.com/FerventOrange/cutpoint` (`--source git[@REF]`)
or from a local path. For a fork, or a wheel or sdist URL, install the tool with uv and choose the
torch build yourself. Use `cpu`, or `cu126` with an NVIDIA GPU:

```bash
uv tool install "cutpoint[events,gpu] @ URL" --torch-backend cu126 --python 3.13 --reinstall --no-sources
```

Without `--torch-backend`, uv picks a torch build that may not match the machine. The `--lite`
equivalent is `"cutpoint @ URL"` (no `--torch-backend`). The runtime hints print
this form with the extras in use.

To install into your own virtual environment instead, use `uv pip` or `pip`. For CUDA torch add
the PyTorch index; an already-installed CPU torch also needs a reinstall:

```bash
uv pip install "cutpoint[events,gpu]" --index https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match --reinstall-package torch --reinstall-package torchvision
pip install "cutpoint[events,gpu]" --extra-index-url https://download.pytorch.org/whl/cu126 --force-reinstall
```

Without an NVIDIA GPU, leave out the index and reinstall flags and `gpu`. A plain PyPI install of
torch is CPU-only on Windows. Check the result with `cutpoint capabilities`.

### From a clone

Install uv. On Windows:

```powershell
winget install --id astral-sh.uv -e
```

On Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
. "$HOME/.local/bin/env"
```

Get the code and install it:

```powershell
git clone https://github.com/FerventOrange/cutpoint.git
cd cutpoint
uv sync
uv run cutpoint setup --only ffmpeg
uv run cutpoint --help
```

`setup --only ffmpeg` downloads the ffmpeg build Cutpoint is tested with (100 to 150 MB). There is
none for macOS: use `brew install ffmpeg` there (not tested). In a plain `cutpoint setup`, a failed
ffmpeg download does not stop the model downloads; setup exits 1 at the end, and
`cutpoint setup --only ffmpeg` retries only ffmpeg.

In a clone, `uv sync` installs everything, including the `events` and `gpu` extras (the `full`
dependency group, about 7 GB or more with torch). For a lite environment without them, use
`uv sync --no-group full` (and `uv run --no-group full ...`, or set `UV_NO_GROUP=full`). The lite
install is enough for `analyze`, `clips`, `extend`, `assemble`, `stage`, `cutpoint ui` and the
subscription proxy. The lite installer does not offer or install Ollama; one you install yourself still works for
vision and the AI Chat, and hosted API providers and subscription providers work without the full
edition or a local model download.

### Browser workspace

```bash
uv run cutpoint ui
```

Open the complete URL printed in the terminal, including `#t=…`. Create a project from one or
more local videos or folders (one full path per line; "Choose video…" and "Choose folder…" add a
line, or type or paste the paths; the
buttons are hidden where the computer has no file dialog, such as Docker) and leave the highlight style on "Auto (detect from footage)", the default, or choose one (`action-cam` is best with GoPro or Insta360 telemetry). Run analysis (the header then shows what the footage was detected as; click it to see why or to analyze again in another style), preview candidates, adjust their
start/end times, and add them
to the sequence. Reorder and save the sequence, export clips, then assemble a final video.
The final preview includes download links for the final video or, with a timeline output format,
the FCPXML or OTIO file, plus the `.srt` subtitles.

If a run stopped (interrupted, `low_memory`, partial, or failed before `highlights.json` was written), the
project page offers **Resume analysis**, **Resume export**, **Resume one-click edit**, **Resume crash detection** or **Resume closer look**, matching
the stopped run. It first shows a dialog with what `cutpoint resume --dry-run` reports: the
status, the steps done so far, any warnings and the command it will replay (check it before
confirming: a recorded `--force` is replayed too). Confirm to replay the run with the same options,
keeping the work it finished. A project with only a `progress.json` (a first command-line
analysis that stopped) is listed as "(interrupted)" in the project menu, and a run that finished with failed steps as "(incomplete: N failed)"; its Resume runs it again. A project whose `highlights.json` or `ui/meta.json` cannot be read is listed as "(damaged)", with a line that names the file and what to do (see [`ui`](commands.md#ui)). While another run holds
the project, the page says "Analysis is running on this project; wait for it to finish" and
checks again every 5 seconds. Export always writes a fresh clips folder; **Resume export** is
how a cancelled export continues, and the page then shows "N clips taken over from the stopped
export". See [`resume`](commands.md#resume).

The workspace is local-only and supports standard video. Source files are never modified.
Insta360 X3 folders and files (`.insv`, `.lrv`) make 360 projects, analyzed and reframed as by
the CLI ([360 video](workflows/360.md#in-the-ui)); a folder mixing 360 and regular videos is refused.
Analysis can download a Whisper model when speech transcription first needs it, just as the
CLI does. When files the install expects are missing (models, the tested ffmpeg), the workspace shows a banner
listing each with its size and command (the `missing_models` of `cutpoint capabilities`; checked
once when the page loads, and Dismiss hides that list). Its Download button runs
`cutpoint setup --only ...` for the ffmpeg, Whisper, PANNs, CLIP and Silero parts as a job, only after
you confirm. The Ollama vision model is listed only when Vision uses Ollama and is switched on
(the rating or the detection's vision), and that Ollama answers without the model; its own
Download asks Ollama to pull it, as a job showing the percent, after a confirmation that names
the Ollama's host and the size: the model is stored on the machine that Ollama runs on.
Nothing downloads without that confirmation. Selecting a browser-incompatible source prepares
a cached preview conversion, which may take time and extra disk space.

Use `--port 8766` if the default port is occupied. Stop the server with Ctrl+C; this also stops
its running jobs. In a lite environment, keep `--no-group full` and every extra you use in the command.

The startup URL grants access to local footage: keep it private. The token is stored only in the
current browser tab's session storage. After restarting the server, open its newly printed URL.

### Hosted models and subscriptions

**Use at your own risk** when using a hosted API or subscription provider. In the Models tab,
choose Chat and Vision independently; saving a model does not grant permission. Hosted model
catalogs and requests load only after consent for that role. Ollama/Local shows no risk warning.
Activity detection always uses Ollama, not the hosted Vision selection; an Ollama on another
machine needs the Vision consent for it there too.

For Claude Code, Codex or Antigravity subscriptions, sign in under Connected accounts in
`cutpoint ui`, which starts the proxy for you. To sign in from the command line, run
`uv run cutpoint proxy` in a dedicated terminal, then `uv run cutpoint login claude-code` (or
`codex` / `antigravity`). It works in lite too, and needs a native OS keyring; the first start
downloads a checksum-verified CLIProxyAPI binary (about 24 MB). How credentials are stored and
cleaned up: [`proxy`](commands.md#proxy) and [`login`](commands.md#login).

### Optional extras

| Extra | Adds |
|---|---|
| `events` | `cutpoint events` and crash detection: torch and torchvision (CUDA 12.6 builds on Windows and Linux), PANNs, RapidOCR, open_clip. The venv grows to about 7 GB, including about 3.6 GB of CUDA wheels even without a GPU. |
| `gpu` | CUDA libraries (cuBLAS, cuDNN, about 3.6 GB) so Whisper transcribes on an NVIDIA GPU. Without it Whisper uses the CPU. |
| `all` | `events` and `gpu`. |

The development tools (pytest, ruff, pre-commit) are the `dev` dependency group, not an extra; a
clone's `uv sync` installs it.

With `--no-group full`, `uv sync` makes the environment match exactly the extras you name, so it
removes the packages of any extra you leave out. List every extra you use each time:

```powershell
uv sync --no-group full --extra events --extra gpu
```

A plain `uv sync` keeps everything (`events` and `gpu` through the `full` group, plus the `dev`
tools). It includes the large torch download of `events`.

With an NVIDIA GPU, `uv sync --no-group full --extra gpu` is the minimum for GPU Whisper.

To add a missing extra later, use the form that matches how you installed Cutpoint. In a clone a
plain `uv sync` already has every extra; in a lite environment use `uv sync --no-group full
--extra X` plus your other extras. For a tool install, run the installer again (without
`--lite`, see [Full or lite](#full-or-lite)). Do not use `uv tool install --reinstall`: it drops
the torch build for your GPU.

The installer picks the torch build. To check a tool install, run `& "$(uv tool dir)\cutpoint\Scripts\python.exe" -c "import torch; print(torch.cuda.is_available())"`
(`True` means the GPU is used). On Linux:
`"$(uv tool dir)/cutpoint/bin/python" -c "import torch; print(torch.cuda.is_available())"`. See [ffmpeg and GPU](troubleshooting/ffmpeg-gpu.md#events-is-very-slow).

The repository also has wrappers that use `.venv` without activating it: `.\cutpoint <command>`
(PowerShell) and `cutpoint <command>` from cmd. If PowerShell blocks scripts, use
`.\cutpoint.cmd`. On Linux, `./cutpoint <command>` is a POSIX sh wrapper that runs
`.venv/bin/python -m cutpoint`.

### Docker (Linux, CPU only)

The repository `Dockerfile` builds an Ubuntu 24.04 image with the browser workspace and the tested ffmpeg
build (installed with `cutpoint setup --only ffmpeg`, so it is the same one as on your computer; the image build downloads it). uv is pinned to an exact
release and image digest, and the container runs as the non-root user `cutpoint` (uid 1000).
No model weights are downloaded at build or start-up. No GPU is forwarded, so inference and video
encoding run on the CPU. Create your footage folder first, then:

```bash
docker build -t cutpoint .
docker run --rm --network host \
  --mount source=cutpoint-data,target=/data \
  --mount type=bind,source="$HOME/Videos",target=/footage,readonly \
  cutpoint
```

Open the **complete** `http://127.0.0.1:8765/#t=…` URL printed in the log; the token is
required. The UI binds to loopback only, so Docker's bridge port publishing (`-p`) cannot reach it.
On Linux, `--network host` is required ([host networking](https://docs.docker.com/engine/network/drivers/host/)).

Files the container writes into a bind mount belong to uid 1000 on the host. If your host user is
not uid 1000, match it so projects stay yours, either at run time (the `/data` volume must then
be writable by that uid, so prefer a bind mount such as `--mount type=bind,source="$HOME/cutpoint-data",target=/data`):

```bash
mkdir -p "$HOME/cutpoint-data"
docker run --rm --network host --user "$(id -u):$(id -g)" \
  --mount type=bind,source="$HOME/cutpoint-data",target=/data \
  --mount type=bind,source="$HOME/Videos",target=/footage,readonly \
  cutpoint
```

or at build time, which also keeps the named volume writable:
`docker build --build-arg CUTPOINT_UID="$(id -u)" --build-arg CUTPOINT_GID="$(id -g)" -t cutpoint .`

This applies to Docker Engine on Linux. With Docker Desktop on Windows or macOS, bind-mounted files
already belong to your user, so skip `--user` (from a WSL shell `$(id -u)` works as written); with
rootless Docker, files are mapped to your subordinate uid range.

A `Permission denied` on `/data` with a volume from the 0.2.0 image: see
[storage troubleshooting](troubleshooting/storage.md#docker-volume-from-the-020-image).

Inside the UI, choose sources under `/footage`; the bind mount is read-only, so your videos are never
modified. The `cutpoint-data` volume is `CUTPOINT_HOME=/data` and keeps projects, models and the
Hugging Face cache (`HF_HOME=/data/huggingface`) between runs. The only automatic download is the
Whisper model on first transcription (`cutpoint setup --only whisper` fetches it ahead of
time).

For `cutpoint events`, build with `--build-arg INSTALL_EVENTS=true` (tag it `cutpoint:events`) and
download the models explicitly into the same volume:

```bash
docker build --build-arg INSTALL_EVENTS=true -t cutpoint:events .
docker run --rm --mount source=cutpoint-data,target=/data cutpoint:events setup
```

If you run with `--user` and a bind mount, pass the same `--user` and
`--mount type=bind,source="$HOME/cutpoint-data",target=/data` flags to `setup`, so the models land
in the directory you actually mount. The models are a large download (see [Download models](#download-models-only-for-cutpoint-events)), and so are the Python dependencies (they include CUDA libraries
even though the container runs on the CPU). Then run the UI as above with `cutpoint:events`.

## First run

```powershell
uv run cutpoint paths
```

This prints every folder Cutpoint uses. Nothing is created until a command needs it.

### Where data is stored: CUTPOINT_HOME

Models, caches, your styles and (by default) projects live in one folder, `CUTPOINT_HOME`:

- Windows: `%LOCALAPPDATA%\cutpoint`
- Linux and macOS: `$XDG_DATA_HOME/cutpoint`, or `~/.local/share/cutpoint`

Set the `CUTPOINT_HOME` environment variable to move it, for example to a larger drive:

```powershell
setx CUTPOINT_HOME D:\cutpoint-data       # new shells only
```

```bash
export CUTPOINT_HOME=/data/cutpoint
```

Set the variable or edit `config.json` yourself. See
[Configuration](configuration.md) for the full layout.

Projects go to `<CUTPOINT_HOME>\projects` unless you set `projects_dir` in `config.json` or
`CUTPOINT_PROJECTS_DIR`. A bare name such as `--out my-edit` is placed there.

### Download models (only for `cutpoint events`)

`analyze`, `clips`, `extend` and `assemble` need no model download beyond the Whisper model,
which is fetched into the Hugging Face cache on first use. To fetch it ahead of time (in every
install, also Cutpoint lite): `uv run cutpoint setup --only whisper` (`--whisper-model NAME`
for another model). Once it is cached, runs load it without a Hugging Face Hub request.

For `cutpoint events`, install the `events` extra and run:

```powershell
uv run cutpoint setup
```

This downloads about 2.5 GB (3.5 GB with an NVIDIA GPU): the Whisper model into the Hugging
Face cache, and into `CUTPOINT_HOME` the tested ffmpeg, the PANNs sound-event checkpoint, CLIP ViT-L/14, a Faster
R-CNN person detector, an aesthetic head and Silero VAD. Downloads resume if
interrupted. Choose parts with `--only`:

```powershell
uv run cutpoint setup --only panns voice
```

Valid components: `ffmpeg`, `pip`, `whisper`, `panns`, `visual`, `voice`. `setup` installs no Python
packages; the `pip` step only checks them and prints the install command. The VLM layer of
`cutpoint events` downloads nothing here: it uses the shared vision model (see
[Ollama](#optional-ollama-for-frame-rating-and-ai-chat)).

### Optional: Ollama for frame rating and AI Chat

Ollama runs local models. Cutpoint works without it. These features use it:

- The vision check of `--style auto` (on by default, `--no-vision-detect` skips it): footage the
  detection is unsure about, and camera footage without telemetry, is shown to the vision model.
  `--vision-detect-all` shows it every source. Without a vision model (the installer's Ollama
  question defaults to No), the check cannot ask one and the sources stay as the picture and
  sound decided them. When unsure sources make up at least half of the footage of the detected category, auto uses its
  fallback: the `gaming` style when the footage leans to gameplay, else `action` (`funny` for
  `--kind funny-moments` either way), with the `style_ambiguous` warning. Action footage without telemetry
  is only recognised by the vision model.
- `analyze` and `edit` steps that read frames or text with a model: the HUD map and the gameplay
  feed labels (vision model, also off with `--no-vision-detect`; the overlay layer only with `cutpoint events --layers overlay`), and the dialogue reader of `gaming` footage
  (a text model: an Ollama you name with `--ollama-url` or `--ollama-model`, else the AI Chat
  model (a hosted one needs your chat consent), else the vision model; see
  [Dialogue reader](commands.md#dialogue-reader)). Each is skipped when no model answers.
- The HUD map is off with `--no-hud-map` or `"hud_map": false` ([hud_map](configuration.md#hud_map)).
- `analyze --vision` and `edit --vision`: a vision model rates the default edit's moments and a few just below its cut. It is off
  unless you ask for it per run or turn it on by default with "Rate frames with vision
  model" in the UI's Models tab, which saves [`"vision": true`](configuration.md#vision)
  in `config.json` (unticking removes the key) (`--no-vision` then skips it for one run). In `cutpoint ui`, that setting is
  the only switch for the rating: every analysis there follows it. `--no-vision` turns off only
  the rating; "Recognize footage with vision model" in the same tab
  ([`vision_detect`](configuration.md#vision_detect), `--no-vision-detect`) turns off the vision
  check and the HUD map above. The model is unloaded from GPU memory as soon
  as the rating is done.
- The VLM layer of `cutpoint events` (and `edit --events`): the same vision model describes
  candidate windows from frames, the transcript and the other layers' hints. Without Ollama, it
  can use a hosted (API or subscription) Vision model chosen in the Models tab once you allowed vision requests
  there ([`vision_assistant`](configuration.md#vision_assistant)); with neither, the layer is
  skipped with a WARNING and earlier descriptions are kept.
- `360 director --vl-check` and discovering an activity profile (`analyze` and `edit` do it
  without `--vision` whenever a local Ollama answers; see
  [action-cam](workflows/action-cam.md#activity-profiles)).
- The [AI Chat](commands.md#ai-chat) tab in `cutpoint ui`, when its provider is `ollama` (the
  default). The hosted providers (OpenAI-compatible, Anthropic) do not need Ollama.

**Install Ollama.**

The one-step installers (`install.sh` on macOS, `install.ps1` on Windows) ask whether to
install Ollama in full mode (default No): `--ollama` / `-Ollama` installs without asking,
`--no-ollama` / `-NoOllama` never asks, `CUTPOINT_OLLAMA=1|0` does the same, and `--yes` / `-Yes`
answers yes. They install it with `brew` on macOS and
`winget install --id Ollama.Ollama -e` on Windows (with the download link when winget is missing
or fails), make sure the server is running and then offer the `qwen3.5:9b` pull. On Linux
`install.sh` does not install Ollama: Ollama's script needs sudo and has no published checksum, so
the installer prints its command (below) for you to run instead. Lite mode
(`--lite` / `-Lite`) does not install Ollama: it skips this step (an Ollama you install yourself still works), and `--lite --ollama` / `-Lite -Ollama`
prints a warning and installs nothing. To do it by hand:

| System | Install |
|---|---|
| Windows | The installer from <https://ollama.com/download>, or `winget install Ollama.Ollama` |
| macOS | The app from <https://ollama.com/download>, or `brew install ollama` |
| Linux | `curl -fsSL https://ollama.com/install.sh \| sh` (read the script first, or follow the [manual install](https://docs.ollama.com/linux)) |
| Docker | `docker run -d --gpus=all -v ollama:/root/.ollama -p 127.0.0.1:11434:11434 --name ollama ollama/ollama` (drop `--gpus=all` without the NVIDIA Container Toolkit) |

**Check that it runs.** `ollama --version` prints the version and `ollama list` lists the pulled
models. Opening `http://127.0.0.1:11434` (the default port) answers "Ollama is running". On Linux
the installer sets up a service; on Windows and macOS the app runs it in the background; `ollama
serve` starts it by hand.

**Pull the model.**

```powershell
ollama pull qwen3.5:9b         # vision model for --vision and the AI Chat model, about 6.6 GB
```

`qwen3.5:9b` is the default vision model and the AI Chat's model, so one download is enough.
`qwen3-vl:8b` (about 6 GB), the default vision model before, still works: pull it and pass
`analyze --ollama-model qwen3-vl:8b` or set `CUTPOINT_VISION_MODEL`. Models of this size want
about 8 GB of GPU memory to run fast; on the CPU they work but reply slowly. For another model,
set `CUTPOINT_VISION_MODEL` or pass `analyze --ollama-model`, and choose the chat model in the
Models tab under Chat role ([`assistant.model`](configuration.md#assistant)).

**Point Cutpoint at it.** The server is found through `OLLAMA_HOST`, else
[`ollama_url`](configuration.md#ollama_url) in `config.json`, else `http://127.0.0.1:11434`;
`analyze --ollama-url` overrides it for one run and `assistant.url` sets
it for the chat. For an Ollama on another machine use that machine's address. The AI Chat treats
it as hosted and asks for [consent](commands.md#ai-chat) before the first message, Vision sends
it frames only after "Allow vision requests" in the Models tab, and the Models tab
refuses a URL with a user name or password.

**Turn it on.** Run `analyze --vision` or `edit --vision`, or set `"vision": true`. For the chat,
open the AI Chat tab in `cutpoint ui` on an analyzed project. If it does not connect, see
[Ollama is not reachable](troubleshooting/models.md#ollama-is-not-reachable).

### ffmpeg lookup

Cutpoint finds ffmpeg through `CUTPOINT_FFMPEG` / `CUTPOINT_FFPROBE` (full paths), then the
tested build that `cutpoint setup` puts in its own folder, then `PATH`, then (Windows) the WinGet
package folder. With any other ffmpeg than the tested build it warns once per command; see
[ffmpeg and GPU](troubleshooting/ffmpeg-gpu.md#the-warning-not-the-build-cutpoint-is-tested-with).

## Your first edit

Use any video. Here one file becomes a highlights cut (with the installer, drop `uv run`):

```powershell
uv run cutpoint analyze D:\Videos\clip.mp4 --out my-edit
uv run cutpoint clips my-edit --top 8
uv run cutpoint assemble projects/my-edit/clips --transition fade --loudnorm
```

On Linux: `uv run cutpoint analyze ~/Videos/clip.mp4 --out my-edit`.

You do not need to choose a style or say what the footage is. Without `--style`, Cutpoint
detects the footage and picks the style (`--style auto`). Give `--style NAME` to override it.

1. `analyze` writes `highlights.json` (ranked candidates) and `transcript.txt` to the project.
2. `clips` exports `clips\001_<label>.mp4`, `002_...` and a `manifest.json`.
3. Review the clips. To reorder, remove or trim them, edit the project's sequence in
   `cutpoint ui`, or with `cutpoint sequence show my-edit --json` and
   `cutpoint sequence apply my-edit ops.json --base <base_key>`. Join it directly with
   `cutpoint assemble my-edit --sequence`, or export its clips again with
   `cutpoint clips my-edit --sequence --force` (this replaces the clips from step 2).
4. `assemble` joins the clips into `final.mp4` with `final.srt` subtitles (`--format fcpxml`
   or `otio` writes that timeline for an editor instead). To join an exported clips folder as
   it is, delete the clips you do not want and rename to reorder (`005_x.mp4` to
   `001b_x.mp4`, and its `005_x.srt` to `001b_x.srt`); it joins them in filename order.

The styles you can override with are `gaming`, `action`, `sport`, `funny`, `commentary` and `action-cam`; see
[Configuration](configuration.md#styles). More recipes: [Workflows](workflows/README.md).

Next: [Using Cutpoint from an agent](agents.md), or [Troubleshooting](troubleshooting/README.md)
if something fails.
