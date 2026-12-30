# Architecture

For contributors. The package is `src/cutpoint/`; `cli.py` is the entry point for `cutpoint`.

## Pipeline

```mermaid
flowchart TD
    SRC[/"Sources"/] --> ANA["analyze"]
    ANA --> HL[("highlights.json, transcript.txt")]
    HL -.-> EV["events (optional)"]
    EV -.-> EVF[("events.json, events.txt, re-ranked highlights.json")]
    HL --> CL["clips"]
    EVF -.-> CL
    CL --> CLF[("clips/NNN_label.mp4, manifest.json")]
    CLF -.-> EXT["extend (optional)"]
    EXT -.-> EXF[("clips_ext#60;S#62;s/")]
    CLF --> ASM["assemble"]
    EXF -.-> ASM
    ASM --> FIN[("final.mp4, or final.fcpxml / final.otio (--format); final.srt")]
```

Variants of the same path:

```mermaid
flowchart LR
    V1["clips --vertical"] --> V2[("clips_vertical/")] --> V3["assemble"] --> V4[("final_vertical.mp4")]
    A1["assemble #60;project#62;"] --> A2[(".assemble-tmp-#60;id#62;/ (temporary clips, removed)")] --> A3[("final.mp4")]
    E1["edit"] --> E2["analyze + clips + assemble (--no-keep-clips: the temporary path)"]
```

Each stage reads the previous stage's files in the project folder, so any stage can be re-run
or replaced by hand-edited input (`clips --segments`). Per-source results are cached in
`<CUTPOINT_HOME>\cache`, keyed by path, size and modification time. [Pipeline](pipeline.md) has
a detailed diagram of each analyze step, the background OCR and the `edit --kind` presets.

## Modules

| Module | Role |
|---|---|
| `cli.py`, `__main__.py` | argparse entry point and error handling (exit codes 0, 1, 2, 130); `python -m cutpoint` |
| `edit.py` | `cutpoint edit`: analyze, clips and assemble in one run |
| `kinds.py` | `edit --kind` presets (`KINDS`), import-free for the parser |
| `jsonout.py`, `progress.py` | `--json` result envelope; `CUTPOINT_PROGRESS` lines |
| `capabilities.py` | `cutpoint capabilities` report |
| `skill/` | `cutpoint skill` and the packaged `SKILL.md` |
| `ui/`, `web/` | Loopback browser workspace; static ES modules, project/review API, scoped media/proxies, and isolated CLI subprocess jobs: `app.py` builds the app and runs the server, `common.py` (constants, child-process helpers), `files.py` (project files), `projects.py`, `analysis.py` and `jobs.py` (command lines and child jobs), `lanes.py` (background workers), `media.py` (proxies, stills, envelopes), `pano_previews.py` (360 director previews), `picker.py` (native file pickers), `ranking.py`, `settings.py`, `labels.py` (opt-in local benchmark labels from edits) |
| `ui/routes/` | The API routers of `cutpoint ui`, one module per group: `assistant.py`, `jobs.py`, `media.py`, `projects.py`, `ranking.py`, `settings.py`; `shared.py` holds their shared helpers |
| `cache.py`, `state.py`, `utils.py` | JSON cache files and atomic writes, `retry_locked` for files another program holds; project state; shared helpers |
| `errors.py` | Shared exceptions: `FFmpegError`, `FFmpegNotFoundError`, `EncoderUnavailableError`, `FolderBusyError` |
| `procs.py` | Child processes: isolated start, low priority, soft stop and tree kill, Windows job object so children end with Cutpoint, liveness check |
| `folders.py` | Output folders: temporary part files, atomic outputs, staged swap of a clips folder with recovery, source safety checks, folder locks |
| `written.py` | `.cutpoint-written.json`: the record of the finals and QA files Cutpoint wrote into a folder, each with its stamp, so a file is provably Cutpoint's only while unchanged |
| `paths.py`, `config.py` | `CUTPOINT_HOME` and every data location; `config.json`, projects folder, source remap |
| `projectfiles.py` | Names of the files Cutpoint writes into a project folder, and the `highlights.json` loader; stdlib only at import |
| `projectdelete.py` | The own files and folders of a project, for Settings > Delete this project in `cutpoint ui`; nothing the user added is removed |
| `runstate.py` | `progress.json` and the project run lock of the long project commands; read by `resume` |
| `intervals.py` | Time intervals `(start, end)`: merge, overlap (half-open) and the free stretch around a time; stdlib only |
| `segments.py` | One rule set for a review's segment list, shared by the review UI and the AI Chat ops |
| `memguard.py`, `winvol.py` | Memory guard: a model loads only when its memory is free; Windows drive and volume queries |
| `movefile.py` | Moves a file to a free name, never onto another file (untested on macOS) |
| `hub.py`, `imageio.py` | One copy of the Hugging Face Hub warnings on stderr; picture files read and written through bytes (non-ASCII paths on Windows) |
| `analyze.py`, `snap.py`, `sources.py`, `scenes.py`, `vision_step.py`, `crash_moments.py`, `reanalyze.py` | Signals, peak picking, merging, `highlights.json`; snapping of candidate edges to scene cuts, sentence and word edges (`snap.py`); cached audio and transcripts per source; scene cuts (`scenes.py`); the vision step of the ranking (`vision_step.py`); crash moments outside action-cam (`crash_moments.py`); re-analysis and the candidate ids it keeps (`reanalyze.py`) |
| `features.py`, `scorer.py`, `dsp.py`, `audio_tracks.py` | Named scoring features and the weighted scorer; signal processing; audio track selection |
| `vision_record.py` | The vision rating's record on a candidate: the blend into its score, and whether the rating (and the default edit's skip mark) still holds for its span; stdlib only, so `scorer.py` and the event layers import it without a cycle through `analyze.py` |
| `pool_record.py` | The visual pool's mark on a candidate (`POOL`, `is_pool`); stdlib only, so `scorer.py` and the event scoring import it without a cycle through `actioncam.py` |
| `ad_mark.py` | The ads rule's mark on a candidate (`ad_status`, `is_ad_dropped`); stdlib only, so the default fit, planning, the vision step and the AI Chat's offers import it without a cycle |
| `dialogue_mark.py` | What marks a candidate as a dialogue stretch: a `dialogue-` entry in `signals.events.nominated`, or `widened_from`; stdlib only |
| `transcript_head.py` | The `# <path>` heading of a `transcript.txt` section (without a recovered part's ` (from <clock>)`), parsed once for `events/common.py` and `assistant/context.py`; stdlib only |
| `default_fit.py`, `repeats.py`, `selfcheck.py`, `visual_pool.py` | The default moment selection that fits a style's `target_total`; repeat damping of keys a source says or shows often; self-checks of a finished analysis (`settings.self_checks`); visual candidates (`v001`...) for `action-cam`, `action` and `sport` |
| `category.py` | Footage category detection: `--style auto` and `cutpoint detect` |
| `rerank.py` | `cutpoint rerank`: re-rank an analysed project with another style from its caches |
| `sequence.py`, `moments.py` | `cutpoint sequence`: the AI Chat's edit ops on a project's sequence (`ui/review.json`); the analysis moments as the UI and the chat see them (`moments_view`), without FastAPI |
| `timing.py` | The timing map of a recording: where each picture and sound stream starts and ends and where its timestamps jump, read once from the packets with PyAV (no decoding, the same whichever ffmpeg is installed); cached per source as `timing.json` |
| `sound.py` | One float WAV per audio track of a recording on its clock, made in the timing map's pass and cached per source in `sound/` (off with `CUTPOINT_SOUND_FILES=0`) by `analyze` and, for a recording without them, by `clips` and `extend` before they plan (`for_export`); `usable` says whether a source's readers may use them (else ffmpeg reads all of its sound), `write_mix` makes the analysis WAV and the audio events' track WAVs from them with ffmpeg's samples (each track made mono as `-ac 1` does, several summed at the first one's rate and resampled once, as `amix` does), `read_window` the short windows and the track comparison, all on ffmpeg's `-ss` clock (#1978); `span` gives the samples of one track's file in a range of that clock, which `encode` reads as extra ffmpeg inputs for a flat clip's sound (trimmed to the sample, `_file_audio`), the picture read from the recording as for a silent clip, and for the `--compress-peaks` loudness of that clip (`file_momentary`, the same inputs and mix); `pano/render.py` reads them the same way for a 360 clip's sound (`_file_sound`, `_file_audio`) when they are usable (a 360 export makes them first like a flat one), and the `--compress-peaks` loudness of a 360 clip is measured from them over the window its render reads (`pano.render.sound_window`); without usable files `encode` reads the recording's sound as before (`_source_audio`). Of an MP4/MOV the pass reads the sound packets only: the picture's timing comes from the file's index and its first and last group of pictures (`timing.from_index`); other containers, and an MP4 whose index cannot stand for its packets (fragmented, an edit list that leaves pictures out, cut short, a gap of over 10 s in its timestamps, a cover-art picture, no picture at all, or a first and last group of pictures together over the larger of 64 MB and 5 % of the file), are read whole once; the saving is on large files and slow or network drives (on a fast local disk it is not quicker: two opens) |
| `tsrepair.py`, `envelope.py` | Joined `.ts` and `.mpg` recordings whose timestamps jump (read through a stream copy in the cache); audio peak envelope for the UI's trim rail |
| `cacheprune.py` | `cutpoint cache --prune` and `--max-size`: remove source cache folders not used for a number of days, or the least recently used until the cache fits a size cap (also the `cache_max_size` pass at the end of `analyze`, `edit`, `events` and `360 analyze`) |
| `srt.py` | Subtitles of clips and finals |
| `activity.py` | Activity profiles (`cutpoint profile`, `activity.json`) |
| `transcribe.py`, `vision.py`, `backends.py` | faster-whisper wrapper (Whisper's retry sampling seeded and the model loaded again for each recording it transcribes, so a recording gets the same transcript on the same machine and library versions, #2081); Ollama client; Ollama URL handling |
| `assistant/` | Backend of the `cutpoint ui` assistant: `providers.py` (Ollama, OpenAI-compatible, Anthropic, xAI and the `claude-code`, `codex` and `antigravity` subscription providers), `keys.py` (API keys), `cliproxy.py`, `_proxy_guardian.py`, `proxy_credentials.py`, `proxy_tls.py`, `private_files.py` (the `cutpoint proxy` daemon, its supervisor, keyring credentials and recovery journal, loopback TLS identity, private files), `session.py` (turns), `host.py` (what a turn's parts need of it), `prompting.py`, `toolcalls.py`, `proposing.py`, `offers.py` (a turn's prompt, read tools, proposal checks and the proposals and suggestions code builds itself), `context.py`, `ranking.py` (the ranking preview tool), `ops/`, `edges.py`, `amounts.py` (the edit ops, clip ends, edit time of the range ops), `cutmenu.py` (the cut menus of each clip edge and the subset-sum choice of `fit_to`'s shorten, and `blocked`, what its result line names as holding the rest), `intent.py`, `intent_reader.py` (what a message asks for: by its words, and read by the chat model), `pacing.py`, `window.py`, `topup.py` (mix pacing, the lengths an edit may have, filling a short proposal), `lookfor.py`, `watch.py`, `words.py` (the `look_for`, `view_moment` and `find_words` tools), `talk.py`, `best_talk.py` (read the whole transcript for the exchanges that fit a theme; the `best_talk` tool made of it), `dialogue_only.py` (a request to keep only the dialogue, or to start over with it, built from the dialogue marks without the chat model's turn), `errtext.py` (error text without folders), `store.py` (`ui/assistant/chat.json`, `history.json`); the page side is the AI Chat tab in `web/chat.js` ([AI Chat](commands.md#ai-chat)) |
| `assistant/ops/` | `__init__.py` (the edit ops), `claims.py` (what a proposal changes: `diff`, `change_counts`, and `summary_gap`, which checks the model's summary against them), `walls.py` (clip-edge protection: pinning the clips next to an exact row and guarding its footage, and the clips that would run on over new footage), `ranges.py` (the range ops `cut_range` and `keep_range`: the cut a range op makes in the rows, where its edges go, the row it makes; also `OpsError`), `tighten.py` (the `tighten` op: its sizes, the pause cuts of one clip and the note on what it left as it was), `length.py` (the length ops `shorten` and `fit_to`: the cuts they make, which clips a fit keeps, how it makes the edit longer, the fit it picks, and their lines), `sentences.py` (the `snap` op: the sentence ends of a source's words, the cut it moves each edge to, the limits that stop a move, and its line) |
| `styles.py` | Built-in styles and learned styles |
| `stylefiles.py` | The user's own style files in the styles folder (`cutpoint style`) |
| `library.py` | Shared rules of the profile and style libraries: name rule, reserved names, case-clash check, finding and deleting library files, "name or file" targets (used by `activity.py` and `stylefiles.py`) |
| `planning.py`, `clips.py`, `encode.py` | Moment selection and padding; ordering, export and manifest; format choice and frame-accurate encode; `scripts/moment_eval.py` is the ranking benchmark against the owner's labels (measure every ranking change with it); `scripts/bench.py` runs `analyze --style auto` on labelled footage of every category and reports detection and ranking per bucket, A vs B ([Benchmark](workflows/benchmark.md)) |
| `clipresume.py` | Finished clips of an interrupted `clips` or `extend` export, taken over by the next run |
| `color.py` | `--color auto` / `underwater`: per-clip measurement, grade estimate, numpy simulation and veto, per-source cache; `scripts/color_eval.py` is its development harness |
| `tail.py`, `boundaries.py`, `crop.py` | Smart tails, speech-aware in/out points, cropping |
| `extend.py` | Re-export a clips folder with padding |
| `assemble.py`, `timeline.py` | Concat or crossfade, loudness, captions; FCPXML 1.10 and OTIO writers |
| `stage.py` | Local copies of slow sources; staged-read lookup used by ffmpeg calls |
| `ffmpeg_build.py` | The tested ffmpeg build per system: download, install, the warning about another one |
| `ffmpeg_utils.py` | ffmpeg discovery, probing, loudness, encoder choice, read-error detection |
| `telemetry.py`, `actioncam.py`, `crash.py`, `mix.py` | Action-cam module; `scripts/refmatch.py` is the action-cam scorer's development harness (fits learned styles to a reference edit; your own styles come from `cutpoint style`, `stylefiles.py`) |
| `insta360.py` | Insta360 X3 file names and the `_00_.insv` IMU trailer, below `pano/` so the core reads X3 telemetry without importing it |
| `extras.py` | Maps missing optional modules to the extra and install command |
| `events/` | `cutpoint events`: layers for audio (`audio_events.py`), HUD OCR (`killfeed.py` entry point, frame reading and segments; `ocr_engine.py` OCR backend and shared lanes; `ocr_read.py` region reads to events; `feed_parser.py` kill feed rows and player tags; `tracker.py` event tracker and kill, banner, replay and streak rules; `score_readout.py` score readouts; `menu_rules.py` menu-screen rules; `regions.py`, `discover.py`, `discover_run.py` (discovery of one OCR layer), `game_fit.py` (HUD fit check), `hud_map.py` and `feed_labels.py` (vision HUD map and region labels), `menu_spans.py`, `ad_time.py` (moments in ad reads trimmed or dropped), `text.py`, `styles.py` (text rows cut where their style changes), `picture.py` (the picture inside black bars), `ocr_prefetch.py`, `ocr_raw.py`), voice (`voice.py`), dialogue reader (`dialogue.py`), ads reader (`ads.py`, on the dialogue reader's pieces and backend), confirmed explosions (`explosions.py`), visual (`visual.py`), overlays of non-gameplay footage (`overlays.py`), model windows (`vlm_windows.py`, through the shared vision client in `vision.py`), `pipeline.py` to run them, `layers.py` (layer names, import-free for the parser), `scoring.py` and `tails.py` to feed results back, `report.py` and `sheets.py` (`events.txt`, contact sheets), `common.py`, `eventtypes.py`, `paths.py`, `cli.py`; `setup.py` downloads models (and ffmpeg) |
| `pano/` | `cutpoint 360`: `x3.py` (clip discovery), `geometry.py` (IMU levelling), `boxes.py` (box overlap), `views.py`, `director.py`, `render.py`, `stitch.py` (SDK wrapper), `qa.py`, `qa_compare.py`, `qa_horizon.py`, `qa_paths.py`, `vlcheck.py`, `candidates.py` (camera paths of the candidates), `repair.py`, `project.py` (`pano.json` and the `pano` config section), `cli.py`. Not optional code: `telemetry.py`, `analyze.py`, `mix.py` and `actioncam.py` import `pano.x3` or `pano.views`; only the SDK stitch is optional |

See [360 director](workflows/360-director.md) for the 360 design.

## Conventions

- Optional heavy dependencies (torch, open_clip, RapidOCR) are imported lazily inside functions.
- Source videos are read-only. Outputs go to the project folder.
- Long GPU work runs in layers so only one model is loaded at a time.
- The browser workspace shares the pipeline's result files. It stores review choices and export
  history under `<project>/ui/`, and runs one heavy CLI job at a time rather than keeping models
  inside the HTTP server: no models stay loaded while idle (the AI Chat's visual search loads the
  CLIP text model there and drops it after 10 minutes without a search). Each UI export gets a
  fresh destination.
- Tests are CPU-only and do not need models or footage. See [CONTRIBUTING.md](../CONTRIBUTING.md).
