# ffmpeg and GPU problems

## ffmpeg or ffprobe not found

The installers (`install.ps1`, `install.sh`, lite too) and the Docker image already run the command below. If it failed or you used `--no-ffmpeg`, on Windows and Linux (x64, and Linux on ARM) run it yourself to get the ffmpeg build Cutpoint is tested with:

```text
cutpoint setup --only ffmpeg
```

It is a download of 100 to 150 MB into Cutpoint's own folder (`tools/ffmpeg`, see `cutpoint paths`);
another ffmpeg on your computer is not changed. `cutpoint capabilities` shows which ffmpeg is used.

Cutpoint looks for ffmpeg in this order: `CUTPOINT_FFMPEG` / `CUTPOINT_FFPROBE` (full paths), the
tested build in its own folder, `PATH`, then (Windows) the WinGet package folder.

The browser previews use the same lookup. You do not need to add the tested build to `PATH`.

**Without internet on that computer:** run the command once. It fails and prints the address of the
archive and the folder to put it in. Download the archive elsewhere, copy it there and run the
command again: it checks the file and unpacks it.

Where there is no tested build (macOS, Windows on ARM, other rare systems) the installer installs ffmpeg the old way when none is found: `brew install ffmpeg`, `winget install --id Gyan.FFmpeg -e`, or your Linux package manager. Cutpoint uses it, untested.

To use an ffmpeg of your own (6.1 or newer), set the variables:

```powershell
setx CUTPOINT_FFMPEG C:\tools\ffmpeg\bin\ffmpeg.exe
setx CUTPOINT_FFPROBE C:\tools\ffmpeg\bin\ffprobe.exe
```

Open a new shell afterwards; `setx` does not change the current one. On Linux:

```bash
export CUTPOINT_FFMPEG=/opt/ffmpeg/bin/ffmpeg
export CUTPOINT_FFPROBE=/opt/ffmpeg/bin/ffprobe
```

## The warning "not the build Cutpoint is tested with"

Cutpoint uses any ffmpeg from 6.1 on, but its tests run with one build per system (9.0.2).
With another one it warns once per command, because results can differ: filters and encoders
change between versions, and some builds leave libraries out. To get the tested build, run
`cutpoint setup --only ffmpeg`. If `CUTPOINT_FFMPEG` or `CUTPOINT_FFPROBE` is set, it is used
first: unset it too.

## GPU support today

Only NVIDIA is complete; the rest of the table is what runs on the GPU now and what stays on the
CPU. Work for other vendors needs contributors with that hardware.

| | NVIDIA | AMD, Linux | AMD, Windows | Intel | Apple |
|---|---|---|---|---|---|
| Transcription (faster-whisper) | GPU (CUDA, with the `gpu` extra) | CPU | CPU | CPU | CPU |
| torch models (CLIP, Faster R-CNN, PANNs, crash check, 360 views) | GPU (CUDA) | CPU | CPU | CPU | CPU |
| Visual layer and full frame index | yes (the frame index for gameplay, funny and commentary footage needs `--visual-index`) | no visual layer; light frame index for action, action-cam and general footage, other footage with `--visual-index` | same as AMD, Linux | same as AMD, Linux | same as AMD, Linux |
| Video decode | NVDEC | VAAPI (8-bit H.264 only) | CPU | CPU | CPU |
| Video encode (`auto`) | NVENC | AMF or VAAPI, whichever works | AMF | VAAPI on Linux; Windows: CPU | CPU (libx264) |
| Silero VAD and OCR | CPU | CPU | CPU | CPU | CPU |

- A torch build for the GPU counts: with a ROCm torch build on AMD, `torch.cuda` reaches the
  GPU, but the installers install CUDA torch on NVIDIA machines and CPU torch otherwise.
- `cutpoint capabilities` reports which vendors are present (`gpu_vendors_present`: `nvidia`,
  `amd`, `intel`, `apple`) and which GPU backend torch reaches (`torch.backend`). A found Intel
  or Apple GPU is reported only: neither is used for transcription or torch models (an Intel
  GPU may still encode through VAAPI on Linux).
- The vision and dialogue models run in Ollama, which handles its own GPU.

## Which video encoder is used, and why not the GPU

Clip export, `assemble` (also with `--captions`) and 360 renders encode H.264 with the first
encoder that works, found by really encoding a short test clip with each candidate: NVENC, then
AMF on Windows, or VAAPI and AMF on Linux. If none works the log says
`No GPU video encoder works; encoding with libx264`. Otherwise it says which one it picked, for
example `Video encoder: h264_vaapi on /dev/dri/renderD128`. The output format is the same either
way; the CPU path is slower. Quality is set per encoder from the same number (CRF for libx264,
CQ for NVENC, QP for AMF and VAAPI), not by a fixed bitrate.

Check what works on this machine:

```bash
cutpoint capabilities
cutpoint capabilities --json
```

`--json` writes one [result envelope](../commands.md#json-output) on stdout; the report is under
`outputs`, and the `torch_no_cuda` and `sdk_needs_nvidia` warnings, if any, are in `warnings`:

```json
{"ok": true, "command": "capabilities", "schema": 1, "project": null,
 "outputs": {"torch": {"...": "..."}, "insta360_sdk": {"...": "..."}, "...": "..."},
 "warnings": [], "error": null}
```

The report keeps three things apart: which GPU vendors are present (hardware only), which
encoders are listed by your ffmpeg and which of them really encode, and what transcription uses.
An AMD or NVIDIA GPU being present does not make an encoder usable; a listed encoder can still
fail (for example `h264_nvenc` or `h264_amf` listed on a machine without that driver).

To choose one yourself, set `video_encoder` in `config.json` or `CUTPOINT_VIDEO_ENCODER` to `auto`,
`nvenc`, `amf`, `vaapi` or `cpu` (see [configuration](../configuration.md#video_encoder)). A named
GPU encoder that does not work stops the command with
`video_encoder 'X' cannot encode on this machine (...)` and the ffmpeg error; it never falls back
silently. Use `cpu` to force libx264 and `auto` to go back to detection.

With `auto`, the probe only proves that a short test clip encodes. If a GPU encode then fails on
real footage, Cutpoint logs one WARNING, redoes that clip, 360 render or final video once on the
CPU (libx264) and uses the CPU for the rest of the run. A forced GPU encoder is not retried; its
error tells you to set `CUTPOINT_VIDEO_ENCODER=cpu` or `"video_encoder": "cpu"` in `config.json`.

Clips, `extend`, 360 renders and `final.mp4` are written to a hidden `.<name>.part.mp4` and
renamed when complete, so a failed or cancelled export leaves no partial file under the real
name. A hard kill (SIGKILL, or the UI cancel on Windows) can leave a hidden `.part.mp4`; commands
ignore it; `clips --force`, `extend --out DIR --force` and in-place `extend` remove it. `clips` (except into an empty drive root or mount point), in-place `extend` and `extend --out DIR --force` into a non-empty `DIR` export into a hidden
`.<folder>.cutpoint-tmp` (and `.<folder>.cutpoint-bak` while swapping); the next run on that
folder removes them and, if the swap was cut short, puts the old clips back. If the record of the swap in the backup folder cannot be read (for
example after a power loss), the run stops with an ERROR naming the backup folder and deletes
nothing; move the files from it back into the clips folder, delete the backup folder, and re-run.

Common causes when the GPU encoder is not used:

- **NVENC:** no NVIDIA GPU, a driver that is too old for the ffmpeg build (the tested Linux
  build was made for driver 610 or newer; check `nvidia-smi`), an ffmpeg build without NVENC, or too many simultaneous NVENC sessions on consumer GPUs.
- **VAAPI (Linux, AMD or Intel):** no `/dev/dri/renderD*` device, no permission on it (your user
  needs the `render` or `video` group), a missing Mesa/VAAPI driver, or an ffmpeg build without
  VAAPI. Every render node is tried in name order and the first one that encodes is used, so a
  machine with two GPUs (for example an iGPU and a dGPU) picks whichever node works first.
- **AMF:** needs an ffmpeg build with AMF and AMD's driver. It was not exercised on a real
  Windows machine while this was written, so run `cutpoint capabilities` there and use
  `CUTPOINT_VIDEO_ENCODER=cpu` if it fails.

Decoding follows the GPU found here: NVDEC with an NVIDIA GPU, VAAPI on the render nodes of an
AMD GPU (Linux); a vendor that is not present is not tried. Analysis, HUD OCR, 360 view sampling
and 360 renders decode that way, and the UI's preview proxies encode with NVENC or VAAPI when exports use them (AMF proxies stay on libx264). VAAPI
decodes only limited-range 8-bit 4:2:0 H.264; HEVC, 10-bit, 4:4:4 and full-range (`yuvj420p`) sources decode on the CPU. Each decoder
must pass a one-clip test decode first, and a failing one falls back to the CPU. Transcription,
OCR and the other models stay on the CPU on an AMD GPU.

To decode on the CPU whatever the GPU, set `CUTPOINT_VIDEO_DECODER=cpu`; the log then says
`Video decoder: CPU (CUTPOINT_VIDEO_DECODER=cpu)`. Unset (or any other value) goes back to
detection. Encoding is chosen separately (`CUTPOINT_VIDEO_ENCODER`).

- A clip export that stalls on an auto-chosen GPU encoder is exported once more on the CPU (that
  clip only; later clips use the GPU again), with an `export_stalled` warning. A second stall
  stops the run and keeps the finished clips for the next run.
- In `assemble`, a stalled ffmpeg run of the final is run once more on the CPU when an
  auto-chosen GPU encoder was in use. All its runs and measurements share that one retry, and a
  second stall leaves an earlier final of that name as it was.
- HDR (HLG, PQ) and BT.2020 footage needs `zscale` in the ffmpeg build to be tone-mapped to SDR;
  without it a WARNING says so and the clip keeps its colours.

## Choosing the encoder

- `video_encoder` in `config.json` or `CUTPOINT_VIDEO_ENCODER` selects `auto`, `nvenc`, `amf`,
  `vaapi` or `cpu`, and `CUTPOINT_VIDEO_DECODER=cpu` keeps decoding on the CPU.
- `auto` uses software when no hardware probe succeeds and redoes a failed GPU export once on the
  CPU. An explicit GPU encoder that is not available fails.
- `cutpoint capabilities` tests each encoder with a short encode, so an encoder ffmpeg lists but
  cannot use is not reported as usable. AMD transcription runs on the CPU with the current
  faster-whisper runtime.
- To force a CPU run set `CUDA_VISIBLE_DEVICES=-1`; an empty value does not hide the GPU on
  Windows. The full CLIP layer does not run on the CPU.

## Whisper runs on the CPU, or CUDA / cuDNN / cuBLAS errors

Transcription uses CUDA when it can and falls back to CPU (`small` model by default instead of
`medium`). The CUDA runtime libraries (cuBLAS, cuDNN) are in the `gpu` extra, not the base
install. With an NVIDIA GPU but no `gpu` extra, Cutpoint logs one line and uses the CPU:

```
INFO NVIDIA GPU found, but the CUDA libraries for whisper are not installed (...); transcribing on the CPU. For GPU transcription add the 'gpu' extra: <command>
```

- Add the `gpu` extra with the command in that line. For a tool install that is the installer
  again (it adds the `gpu` extra when it finds an NVIDIA GPU); in a clone, `uv sync`.
- Update the NVIDIA driver. On Linux the pip-installed CUDA libraries are preloaded
  automatically; if Whisper still falls back to the CPU, check the driver with `nvidia-smi`.
- AMD GPUs are not used for transcription: faster-whisper has no AMD GPU backend in Cutpoint, so
  on an AMD machine it always runs on the CPU (`cutpoint capabilities` shows `cpu`). That is
  normal, not an error.
- To force a smaller model, pass `analyze --model small`.
- When the memory guard finds too little VRAM, Whisper without `--model` runs `small` on the CPU
  when it is downloaded already, else `medium` with a `WARNING` naming the `cutpoint setup`
  command for `small`. An explicit `--model` is kept.
- A later run without `--model` transcribes that source again with `medium` when it fits on the
  GPU then, else reuses the `small` transcript (an INFO line names it); after a CUDA failure,
  `--model medium` transcribes it again. A transcript an explicit `--model small` made is never
  reused this way, and each fallback or reuse gives a `transcript_fallback` warning.

## torch and the Insta360 SDK in `capabilities`

`cutpoint capabilities` also checks torch (the `events` extra) and the Insta360 Media SDK. Both
checks download and change nothing. A usable NVIDIA driver means the Linux kernel driver is loaded
or `nvidia-smi -L` lists a GPU (on Windows, the second test). The torch warning uses only this
test; the SDK check (`nvidia_gpu_present`) also counts an NVIDIA display adapter.

torch line and `outputs.torch` JSON keys:

| Line or key | Meaning |
|---|---|
| `torch: not installed (...)` / `installed: false` | The `events` extra is missing (Cutpoint lite; `edition` is `lite`); `fix` holds the install command |
| `installed but does not load (...)` / `error` | torch is installed but importing it failed (for example a DLL); the error text is kept |
| `version`, `cuda_build` | torch version and the CUDA version it was built for; `null` for a CPU-only build |
| `cuda_available` | `true` when torch reaches the GPU (`uses the GPU`), `false` for `runs on the CPU` |
| `backend`, `backend_version` | The GPU backend torch reaches: `cuda` (NVIDIA), `rocm` (a ROCm build, from `torch.version.hip`), `xpu` (Intel), `mps` (Apple) or `none`; and the CUDA or ROCm version of the build (`null` when there is none). `xpu` and `mps` are only reported: Cutpoint does not use them yet. `null` when torch is not installed or does not load |
| `warning` | Set only when a usable NVIDIA driver is present but torch runs on the CPU |
| `fix` | The install command: set when torch is not installed, or with `warning` |

What to do about the warning:

- **CPU-only build on an NVIDIA machine** (the default PyPI install on Windows): `events`, crash
  detection and 360 views run on the CPU, much slower. Run the command printed after `Fix:`. It
  is chosen for your install type: the installer again for a tool install (it installs CUDA torch
  when it finds an NVIDIA GPU), `uv sync` in a clone, else `uv pip` or `pip` with the extras in use.
  See also [`events` is very slow](#events-is-very-slow).
- **CUDA build that cannot use the GPU:** the driver is probably too old for that CUDA version.
  Update the NVIDIA driver (check `nvidia-smi`); for a build other than CUDA 12.6 the fix also
  offers the CUDA 12.6 reinstall command.

SDK line and `outputs.insta360_sdk` JSON keys:

| Key | Meaning |
|---|---|
| `found`, `path`, `origin`, `version` | Whether the SDK executable exists, where it was looked up, how it was configured and its version. `origin` is `none` when nothing is configured or installed |
| `error` | The `pano` config section is malformed; the SDK was not checked |
| `nvidia_gpu_present` | `true` when an NVIDIA display adapter or a usable driver was found |
| `warning` | Set when `nvidia_gpu_present` is `false`: the SDK needs an NVIDIA GPU and stitching will likely fail |

`cutpoint 360 stitch` logs the same warning before it runs. Without an NVIDIA GPU, use
`--pano-source studio` (an Insta360 Studio export) or the dual-fisheye preview; see
[360 and the Insta360 SDK](360.md). If the SDK is not found, see that page too.

## Captions fail on Linux

`assemble --captions` needs fontconfig and a font; the font is chosen with `fc-match sans-serif`.

```bash
sudo apt install fontconfig fonts-dejavu-core
```

## Out of GPU memory

`cutpoint events` runs its layers one after another so only one model is loaded at a time.
Close other GPU programs (games, other models). The VLM layer, run by the Ollama vision model, is
the heaviest; lower its request size with `events --frames 12`, or skip it with `--no-vlm`.
Ollama models are unloaded only when the memory guard finds too little free memory for a model
(`memory_guard` in `config.json`; with `0` they are never unloaded for memory), and the vision model is unloaded when the VLM layer is done.

## `events` is very slow

PANNs, the voice layer and the visual layer pick the GPU automatically when the installed
torch has CUDA. With CPU-only torch they still work, but the visual layer takes roughly ten
times longer. Check with `uv run python -c "import torch; print(torch.cuda.is_available())"`.
In a clone, `uv sync` installs the CUDA 12.6 builds on Windows and Linux.

For a tool install, run the installer again: it installs CUDA torch when it finds an NVIDIA GPU.
Do not use `uv tool upgrade` or a plain `uv tool install`: they drop the torch build for your GPU.

## Slow or odd video decoding

- Hardware decoding (NVDEC, or VAAPI on an AMD GPU) is used for HUD OCR. If it fails on your GPU, pass
  `events --no-hwaccel`.
- To keep every decode on the CPU (analysis, HUD OCR, 360, UI proxies), set
  `CUTPOINT_VIDEO_DECODER=cpu`.
- 10-bit or exotic codecs may fall back to CPU decoding, which is slower but correct.
