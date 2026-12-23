# Troubleshooting

Start with `cutpoint -v <command> ...`: `-v` turns on debug logging and prints tracebacks. Errors
are logged as `ERROR` lines and the command exits with status 1 (2 for a bad command line, 130
when interrupted).

| Symptom | Page |
|---|---|
| ffmpeg not found, GPU encoder issues (NVENC, AMF, VAAPI), slow encoding, CUDA or cuDNN errors, out of GPU memory, CPU-only torch on an NVIDIA machine (`capabilities` warning) | [ffmpeg and GPU](ffmpeg-gpu.md) |
| Ollama not reachable or model not pulled (`--vision`, the `events` VLM layer, AI Chat), model downloads fail, missing module, `setup` problems | [Models and Ollama](models.md) |
| Disk full, slow or network drives, read errors, damaged files | [Storage](storage.md) |
| 360 clips, SDK not found, stitching fails | [360 and the Insta360 SDK](360.md) |

## Quick checks

```powershell
cutpoint paths                  # where Cutpoint looks for data
cutpoint capabilities           # ffmpeg is found (PATH, CUTPOINT_FFMPEG, WinGet folders)
nvidia-smi                      # driver and GPU are visible (NVIDIA)
```

## Common messages

| Message or symptom | Fix |
|---|---|
| `... not available in Cutpoint lite` followed by an install command | An optional extra (`events` or `gpu`) is missing. Run the printed command: the installer again without `--lite` / `-Lite` and with `CUTPOINT_LITE` unset for a tool install, `uv sync` in a clone |
| A command works in `uv run` but not as plain `cutpoint` | The tool is not on `PATH`. Use `uv run cutpoint` in a clone, run the installer (see [Getting started](../getting-started.md#install); `--source <path>` for a clone), or use the wrappers `.\cutpoint.cmd` / `.\cutpoint.ps1` (Windows) or `./cutpoint` (Linux, needs `uv sync`) |
| PowerShell refuses to run `cutpoint.ps1` | Use `.\cutpoint.cmd`, or `uv run cutpoint` |
| `clips` refuses to write | The output folder is not empty. Use another `--out`, or `--force` to replace its clips (they are replaced only when the new export succeeds). After `cutpoint resume`, which takes no `--force`, run the command the message names |
| `clips` or `extend` says `<folder> is a drive root`, `is a mount point` or `is on another file system than its parent folder` | The new clips are staged next to the folder and moved in, which cannot work at a drive root or across a mount. Nothing was exported or changed. Re-run with `--out` pointing at a folder on that drive |
| `clips`, `extend` or `assemble` stops with an ERROR naming `.<folder>.cutpoint-bak` | An earlier replace was cut short (for example a power loss) and its record in that hidden folder cannot be read. Nothing is deleted. Move the files from the backup folder back into the clips folder, delete the backup folder, and re-run |
| `Another cutpoint run ... is using <folder>` or `Another cutpoint run is starting on <folder>` (an empty or unreadable lock file; `folder_busy` with `--json`) | Another run holds the folder's lock. Wait for it or stop it, then re-run. Delete `.<folder>.cutpoint-lock` only if no run is active (for example after a crash, or a run on another computer). A `.<folder>.cutpoint-lock.*.takeover` file next to it is left by a take-over; delete it only when no run is active |
| `low_memory` (`ERROR` about too little free memory for a model) | Cutpoint freed cached models and Ollama's, and memory was still short. Close other programs, then run the command the `ERROR` line names: `cutpoint resume <project>`, or the same command again when no `progress.json` was written yet. `memory_guard` in `config.json` sets the reserve in GB (`0` turns the check off). `--batch-size` does not help here: the guard already frees cached models, and the need is per model. See [Memory guard](../commands.md#memory-guard) |
| `needs_analyze` on `rerank` (`ERROR` ... `needs analyze`) | The project's caches lack a feature the new style needs (the message names it: an offline source, a missing scene pass, an event layer that never ran, an action-cam style, ...). Run the command it names (`cutpoint rerank <project> --style NAME --analyze`), which analyzes the project again with that style (minutes to hours; cached work is reused). See [rerank](../commands.md#rerank) |
| `folder_busy` on `analyze`, `edit`, `events`, `crashes`, `profile`, `360 analyze`, `clips` or a saving `rerank` | A run holds `<project>/.analysis.run.cutpoint-lock`. Wait for it; a lock left by a process that is gone is taken over (on this computer; a lock from another computer is not). Delete the file only if no run is active |
| A hidden `.<folder>.cutpoint-resume` next to a clips folder | An export failed or was interrupted and kept its finished clips. The next `clips` or `extend` run with the same clips (or `cutpoint resume <project>`) encodes only the missing ones. Delete it to start over. In `cutpoint ui`, the folders of earlier stopped exports are removed when a later export ends; the one `cutpoint resume` would continue stays |
| `cutpoint ui` shows a project as "(interrupted)" or "(incomplete: N failed)", or a **Resume analysis**, **Resume export**, **Resume one-click edit**, **Resume crash detection** or **Resume closer look** button | The project's last run stopped, or finished with failed steps. The button shows what `cutpoint resume --dry-run` reports and, once confirmed, continues the run. "Analysis is running on this project; wait for it to finish" means another run holds the project: the page checks again every 5 seconds |
| `Cannot replace the clips in <folder>: Cutpoint cannot tell that they are its own` | `clips --force`, `extend` or `edit` stopped before exporting, because the folder's `manifest.json` is not as Cutpoint recorded it (copied, synced, made by an older version, or edited). Nothing was changed. Rename the folder, or use `--out` with a new one |
| `assemble` joined the wrong clips or order | It uses the `.mp4` files in the folder now, in natural filename order. Rename or delete files and run it again, or edit the sequence (`cutpoint ui`, or `sequence apply`) and use `--sequence` |
| `analyze` on `gaming` or `funny` runs out of GPU memory during `transcribe` or `reactions`, or the PC is sluggish then | The HUD OCR runs in the background during those steps ([analysis steps](../commands.md#analysis-steps)). Set `CUTPOINT_ANALYZE_OVERLAP=0` to run it in its turn; the results are the same. A background OCR read that runs out of GPU memory, or finds too little RAM free for its OCR engine, is read again after transcription. If that read again runs out of GPU memory or still finds too little RAM free, or any other HUD OCR read runs out of GPU memory, the run stops with `low_memory`: close other programs, then run `cutpoint resume <project>` |
| Results look stale after a code or setting change | Analysis is cached per source file in `<CUTPOINT_HOME>\cache`. The cache is safe to delete, or recompute layers with `events --force LAYER` |
| Wrong clips in `highlights.json` for silent footage | Scoring is heuristic and works best with voice or mic audio. Silent gameplay relies on loudness, scene cuts and vision only. Pick segments yourself with `clips --segments` |
| Whisper hallucinated text such as "Yeah. Yeah. Yeah." | Long loops of one phrase are filtered; a short burst such as "No! No! No!" is kept. Delete `cache\<source>\transcript-*.json` to re-transcribe with the full filter |
| `--vision` ratings stay the same on every rerun | Ratings are cached per source and per frame times, model and prompt, and the cache records the Ollama model's digest: a model pulled again under the same tag is rated again, and with Ollama down the cached ratings for the tag are used. Delete `cache\<source>\vision-ratings.json` to ask Ollama again |

If none of this helps, open an issue with the command, the log lines around the error, your OS
and GPU, and the output of `cutpoint paths`. Remove private paths first. Do not paste Insta360
SDK files, documentation or output.
