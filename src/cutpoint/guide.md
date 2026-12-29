# Cutpoint for AI agents

You are an AI agent asked to edit video with Cutpoint. This file is what you need. Read this any
time with `cutpoint guide`. If you are instead changing this repository's code, read
[CONTRIBUTING.md](https://github.com/FerventOrange/cutpoint/blob/main/CONTRIBUTING.md).

Cutpoint finds the best moments in long recordings, exports them as numbered clips and
assembles a finished video. It runs locally, never modifies source videos, and writes
everything into a project folder.

## Goal

Cutpoint is a universal AI footage editor: it takes footage and nothing else, detects what is
in it and scores from that. Do not ask the user what the footage is or which style to use. Let
Cutpoint detect it: without `--style`, `analyze` and `edit` run `--style auto`. Today auto picks only gameplay, action-cam, action, talk or general
footage; for sport or a funny edit, use the user's words (`--style sport`, `--kind
funny-moments`). Name a style only when the user asks for something specific. When the user says
what the footage is, pass their words with `--context "<the user's words>"` on `analyze` or
`edit` (do not ask for them). `--activity` is an option of `profile` and `crashes`, not of
`analyze` or `edit`. Steer the result with `--kind`, `--max-total`, a custom style
(`cutpoint style`) or `--segments` for the user's own picks.

## Status: what you can rely on

| Available now | Planned (do not call; it does not exist yet) |
|---|---|
| CLI `cutpoint` with the commands below | Clip order chosen by a local model |
| `--context TEXT` on `analyze` and `edit` (also `detect`): the user's words about the footage, given before the analysis, go to the footage question of `--style auto` (a hint; the frames decide), the crash step's activity profile (as `crashes --context`) and the vision rating, dialogue and `events` VLM prompts; no scoring weight. Recorded as `settings.context` in `highlights.json` (`crashes --context` and `profile --context` update it) and reused by `events`, `rerank` and `resume` | |
| `--player NAME` on `analyze`, `edit` and `events` (repeatable): an optional hint, the user's in-game name, so the kills in a game's kill feed count as theirs ("your kills", the funny-style death bonus). Only when the user already told you their name; never ask for it, and footage without a game HUD ignores it. It replaces `player_tags` in `config.json`; kept in `events.json` and used again by `rerank --analyze`, `resume` and a later `events` while `player_tags` is not set; `--player=` (empty) forgets it; write it with the `=`, as PowerShell 5.1 drops an empty `""` argument. It is only matched against the feed text on this computer; it is in no model prompt | |
| `cutpoint edit`: analyze, clips and assemble in one command | |
| `cutpoint resume <project>`: re-runs an interrupted, failed or partial run from its `progress.json` | |
| `cutpoint rerank <project> --style NAME`: re-ranks an analysed project with another style from its caches, in seconds (`--dry-run` previews; `needs_analyze` when a feature the style needs is missing, `--analyze` then analyzes again) | |
| `cutpoint analyze` includes the reaction, keyframe and crash steps, for `gaming` a `dialogue` step (a text model marks funny or heated talk) and for every style an `ads` step (the same model marks ad and sponsor reads); crashes in `crashes.json` become moments (not for 360) | |
| Result files in the project folder (JSON and text), `.srt` subtitles next to clips and finals | |
| Activity profiles for crash detection and the action-cam and 360 layers: `cutpoint profile <project>`, `--context` on `profile` and `crashes`. Cutpoint ships only `base` and `generic`; every other profile is discovered from the footage or made by the user or their agent | |
| Profile library: `cutpoint profile list\|show\|create\|validate\|delete` (`create NAME --from FILE`; `--json`) | |
| Overlay layer (`overlay` in `cutpoint events --layers`; off by default: `analyze`, `edit`, `rerank --analyze` and a plain `events` do not run it; `cutpoint events <project> --layers overlay` does, and `resume` only for an interrupted `events --layers overlay`) for `sport`, `action`, `action-cam` and `commentary` footage: the vision model points at a scoreboard, speed or altitude gauges or lower-thirds (`commentary` only), OCR confirms and reads them; confirmed changes add at most 3 points per moment, boost only (`action-cam`: gauges are recorded but add no points). Needs a vision model to read new frames; without one, in lite, or when the layer is not asked for, it reads none, but overlay events found earlier with vision are kept and still count (in `analyze`, `events`, `rerank` and `resume`). Recorded as `settings.overlays` (kept events counted) | |
| Footage category detection: `cutpoint detect`, and `--style auto`, the default of `analyze` and `edit` (an explicit `--style NAME` wins; unsure footage, and camera footage without telemetry, is shown to the vision model unless `--no-vision-detect` (or `"vision_detect": false` in `config.json`; `--no-vision` skips only the rating), and if it is still unsure Auto uses `gaming` when it leans to gameplay, else `action`; `detect` shows `decided_by`). `--vision-detect-all` on `analyze`, `edit` and `detect` (off by default; `"vision_detect_all": true` in `config.json`) shows every source to the vision model, about one call per source; it settles unsure sources and changes a sure one only when it is gameplay in which the vision answer and the read HUD text both see no game (then Action, General or, long and mostly spoken, Talk; `decided_by` `vision + HUD text`; in lite, with no text read, it stays unsure gameplay); never on the vision answer alone | |
| Frame index for the AI Chat's visual search: `--visual-index` on `analyze` and `edit` (off by default; `"visual_index": true` in `config.json`) also writes the CLIP frame embeddings for `gaming`, `funny` and `commentary` footage; `action`, `sport` and `action-cam` always have them. Without a CUDA GPU (full install, CLIP weights present) `analyze`'s keyframes step writes a light index for the chat only instead (CLIP on the CPU, one frame every ~10 s plus a few per moment; same footage rule; `--skip keyframes` skips it); it ranks nothing, and a later GPU index replaces it. An out-of-memory stop is a WARNING and a `step_failed` warning, and `analyze` continues | |
| VLM layer of `cutpoint events` through the shared vision model: Ollama with `qwen3.5:9b`, or a hosted Vision model the user allowed in the Models tab of `cutpoint ui` | |
| `--json` result envelope on stdout: `paths`, `cache`, `analyze`, `detect`, `clips`, `assemble`, `edit`, `extend`, `capabilities`, `mix`, `stage`, `setup`, `crashes`, `profile`, `style ...`, `events`, `resume`, `rerank`, `sequence ...`, `360 ...` | |
| Sequence edits: `cutpoint sequence show\|apply <project>` (the AI Chat's ops on the sequence `cutpoint ui` edits, `ui/review.json`), exported with `--sequence` on `clips` and `assemble <project>` | |
| Custom styles: `cutpoint style list\|show\|create\|validate\|delete\|features` (weights over a built-in style, used with `--style NAME`; `applies_to` is stored only, `--style auto` ignores it) | |
| Agent skill: `cutpoint skill install` (Claude Code), `cutpoint skill print` | |
| Cache cleanup: `cutpoint cache --prune DAYS` removes source cache folders not used for DAYS days, `cutpoint cache --max-size SIZE` (`50GB`, `500MB`; a bare number is GB) the least recently used ones until the cache fits (`--all` also those of projects, `--dry-run` lists them); `cutpoint paths` shows the cache size. With `cache_max_size` in the user's `config.json`, `analyze`, `edit`, `events` and `360 analyze` end with that pass on their own (never project folders or folders in use) | |
| Color grade with a 3D LUT the user supplies: `--lut FILE` and `--lut-strength` on `clips` and `edit` | Color matching between clips |
| Automatic color correction per clip: `--color auto\|underwater` and `--color-strength` on `clips` and `edit` (not with `--lut`) | |
| Output format on `assemble` and `edit`: `--format mp4` (default: the final video, no timelines) or `--format fcpxml\|otio` (only that timeline, referencing the kept clips, no encode) | |
| Final video without keeping clips: `assemble <project>` (with `--top`, `--ids`, `--segments`, `--max-total` and the `clips` export options) and `edit --no-keep-clips` | |
| Single joins on `assemble`: `--joins FILE` (`{"joins": [{"from": "001_a.mp4", "to": "002_b.mp4", "transition": "cut"\|"fade"}]}`), `--transition` for the others; not on `edit` | |
| Action-cam and 360 modules: `crashes`, `mix`, `360 ...` (see the workflow pages). On a 360 project, `clips` and `assemble <project>` stitch the moments' recordings with the Insta360 SDK first, as `cutpoint ui` does (hours for long footage; `--no-stitch` exports from the preview) | |
| Commands the user runs, not you: `ui` (browser workspace), `proxy`, `login`, `logout` (subscription logins for the hosted models of `ui`). They have no `--json` | |

If the user asks for "edit this video and make it a montage" in one step, use
[One command](#one-command); to choose the moments yourself, use the loop below it.

To let Claude Code find Cutpoint on its own, the user can install the skill with
`cutpoint skill install` (ask first: it writes to their Claude Code settings folder); see
[docs/agents.md](https://github.com/FerventOrange/cutpoint/blob/main/docs/agents.md#install-the-skill-claude-code).

## Calling the CLI

- If installed with the installer (see
  [docs/getting-started.md](https://github.com/FerventOrange/cutpoint/blob/main/docs/getting-started.md#install)), run `cutpoint <command> ...`; from a
  clone, `uv run cutpoint <command> ...`. The examples below use `uv run cutpoint`; with a tool
  install, drop `uv run`. First-time setup is in
  [docs/getting-started.md](https://github.com/FerventOrange/cutpoint/blob/main/docs/getting-started.md).
  Check it works with `cutpoint paths` (or `uv run cutpoint paths`).
- Exit codes: `0` success, `1` error, `130` interrupted, `2` bad arguments. To stop a run from a
  program on Windows and keep the cleanup, see
  [docs/reference.md](https://github.com/FerventOrange/cutpoint/blob/main/docs/reference.md#stopping-a-run).
- Logs and errors go to stderr as `HH:MM:SS LEVEL message`; errors are `ERROR` lines. Use
  `cutpoint -v <command>` (flag before the command) for debug output and tracebacks.
- Paths inside a project must start with `projects/<name>/...` or be absolute; a bare name
  means the project itself. Forward slashes work on every OS; do not use backslashes in bash.
- Results are files. Read the JSON files below instead of parsing logs. `--json` (on the commands in
  the Status table) also writes one JSON object to stdout, with the file paths and warnings:
  `ok`, `command`, `schema`, `project`, `outputs`, `warnings` (`code`, `message`, `files`) and
  `error` (`code`, `message`, or `null`). `error.code` is `bad_args` (exit 2 for the command
  line, 1 when a command rejects an option value itself, such as a `--lut` file or
  `--clip-override`), `not_found`,
  `ffmpeg_missing`, `missing_extra`, `output_not_empty`, `folder_busy` (another run holds the folder's lock: wait or retry), `needs_analyze` (`rerank`: a feature the style needs is missing; `outputs.missing` names it and `outputs.analyze_command` the command that analyzes again: ask the user first, it takes minutes to hours, unless they already said to analyze again for this change), `low_memory` (too little free
  memory for a model: tell the user to close other programs, then run the command the ERROR line names (`cutpoint resume <project>`, or the same command again when no progress.json was written yet)),
  `export_stalled` / `measure_stalled` (ffmpeg stopped making progress twice and the run stopped; `measure_stalled` is the `--compress-peaks` measurement of `clips` or `extend`, any other stuck run is `export_stalled`; the same words are the code of the first, retried stall in `warnings`),
  `stale` (`sequence apply --base`: the sequence changed; `show` again), `interrupted` (130) or `error`.
  Read `warnings`: each has a `code` and a `message`; tell the user what the message says. Every code, the command that gives it and what it means is in the table at [docs/reference.md#warning-codes](https://github.com/FerventOrange/cutpoint/blob/main/docs/reference.md#warning-codes).
  Warnings whose handling matters most, besides the ones named elsewhere in this guide:
  - `clip_after_join_refused` (`clips`, `extend`; so `edit` and `assemble <project>`): the clip of a recording whose repaired stream copy could not be made was not exported; `clips` leaves it out, `extend` in place leaves the file that was already there as it was. Tell the user the message and what `timeline_remux_failed` says (free space in the cache folder or check ffmpeg), then run the same command again.
  - `ad_cut_in_sequence` (`--sequence`, the workspace export): a row of a saved sequence was shortened to leave an ad out. Tell the user the clip is shorter than the saved row; the saved sequence is unchanged.

  With `CUTPOINT_PROGRESS=1`, stderr also has `PROGRESS {...}` lines per step (`analyze` has 8 steps, `edit` 10). Keys of both:
  [docs/reference.md#json-output](https://github.com/FerventOrange/cutpoint/blob/main/docs/reference.md#json-output)
  and [#progress-output](https://github.com/FerventOrange/cutpoint/blob/main/docs/reference.md#progress-output).
- Custom styles: run `style list`, `style show` and `style features` before `style create`; never invent feature names (`style features` lists them). `style delete` asks nothing: only delete a style you created. A project analyzed with a deleted style keeps working with its built-in base (`style_base` in `highlights.json`); an older file without it needs `analyze` again.
- Commands are re-runnable. Per-source results are cached (path, size, modification time).
- `clips` refuses a non-empty output folder without `--force`. `--force` replaces only the files
  Cutpoint wrote (size and time still as its `manifest.json` recorded them), once every new clip
  is exported; every other file stays, sources included. Clips renamed, changed since export or
  added by hand stay and are assembled: a WARNING names them. Tell
  the user; move them out only if you exported them, and never delete a file you did not
  export. If a new clip needs the name of such a file, the run stops before exporting with an
  `ERROR` naming it; tell the user to move or rename it. To keep every file of an existing
  folder, export into a new one with `clips <project> --out projects/<project>/<new folder>` (or an
  absolute path), then `assemble` that folder: nothing is replaced.
- `analyze`, `edit`, `events`, `crashes`, `profile`, `360 analyze`, `clips` and a saving `rerank` hold
  `<project>/.analysis.run.cutpoint-lock` while they run. A second run gets `folder_busy`: wait
  or retry; delete the lock file only if you are sure no run is active.
- A `clips` or `extend` run that fails or is interrupted keeps its finished clips in the
  hidden `.<folder>.cutpoint-resume` next to the clips folder (never in it, so `assemble` sees
  none of them). The next run into that folder with the same clips encodes only the missing ones
  (`cutpoint resume <project>` replays an `edit` or `clips` run); a run with other clips removes
  the folder. Leave it alone; it is not a clips folder.
- One run at a time works on a clips folder (lock file `.<folder>.cutpoint-lock`). If `clips`,
  `extend` or `assemble` stops with an `ERROR` that another run holds the lock, wait for it;
  delete the lock file only if you are sure no run is active. If `clips --force` or `extend`
  stops because Cutpoint cannot tell that the clips are its own (the folder was copied, synced or
  made by an older version, or its `manifest.json` was changed), tell the user to rename the
  folder or use `--out` with a new one; never delete or overwrite their files.
- Transcription, `analyze` steps, `events` and export can take minutes to hours. Run them in the background or
  with a long timeout.
- Never modify or delete the user's source videos. You may delete or rename clips in a project's
  `clips` folder during review.
- Use the real options: `cutpoint <command> --help` is authoritative;
  [docs/commands.md](https://github.com/FerventOrange/cutpoint/blob/main/docs/commands.md)
  explains them.

## One command

```powershell
uv run cutpoint edit D:\Videos\clip.mp4 --kind funny-moments
```

- `--kind` is `highlights` (default; up to 3 min, chronological, crossfades), `montage` (up to
  60 s, best first, crossfades), `clips` (the 10 best; the clips are the deliverable) or
  `funny-moments` (funny style, 8 moments, chronological, burned-in captions).
- Options: `--style`, `--top`, `--max-total`, `--vertical`, `--force` and `--events` override
  the kind. `--no-keep-clips` exports the clips into a temporary folder that is removed after
  the join (not with `--kind clips`). `--format fcpxml|otio` writes that timeline instead of
  the final video (clips kept). `--vision` adds the optional frame rating, which also reads what was said in each moment
  except for `action-cam` (Ollama by default;
  the Vision role in the `cutpoint ui` Models tab can route it to a hosted provider). It is off
  for every style unless `"vision": true` in the user's `config.json` turns it on; `--no-vision`
  then skips it (the rating only). `--no-vision-detect` (`"vision_detect": false`) sends no new frames for the footage check of `--style auto`, the gameplay HUD map and the gameplay feed labels; HUD presets found earlier are kept (INFO line each; OCR and pixel rules instead; `settings.vision_detect_off`, which `events`, `resume` and `rerank --analyze` follow; a later `events --layers overlay` then reads no new frames either, and overlay events found earlier are kept; the `events` VLM layer and the activity discovery still send frames); pass it only when the user wants no frames sent. An explicit `--ollama-url` or `--ollama-model` wins over a hosted Vision
  provider and over the AI Chat model for dialogue reading, and also applies to the
  crash/profile step. An `--ollama-url` on another machine, or a hosted Vision provider in the
  Models tab, needs the user's Vision consent (Models tab); without it vision is skipped with a
  `vision_consent_needed` warning: tell the user. An invalid port in `--ollama-url` exits 2 (`bad_args`).
  A login in `--ollama-url` (`user:password@`) is not saved in `highlights.json` or
  `progress.json`: `resume`, `events`, `rerank --analyze` and a re-analysis take it from
  `OLLAMA_HOST` or an Ollama URL in `config.json` for the same host and port, else give
  `--ollama-url` with it again (an Ollama that answers 401 or 403 skips vision with a WARNING).
  `--vision-top`, `--ollama-url`, `--ollama-model` and `--skip` work as on
  `analyze`; `--visual-index` and `--no-visual-index` as on `analyze` (the frame embeddings for
  the visual search of `cutpoint ui`, off by default; they change no ranking);
  `--ocr-det-skip` and `--no-ocr-det-skip` as on `analyze` (faster gameplay HUD reading, off
  by default; `"ocr_det_skip": true` in `config.json`); `--hud-map` and `--no-hud-map` as on
  `analyze` (the vision HUD map at HUD discovery, on by default; `"hud_map": false` in
  `config.json`); `--vision-detect-all` and
  `--no-vision-detect-all` as on `analyze` (every source to the vision model in `--style auto`,
  off by default; only when the user asks for a closer footage check);
  `--context "<the user's words>"` as on
  `analyze` (what the footage is, when the user said it);
  `--compress-peaks`, `--lut`, `--lut-strength`, `--color` and `--color-strength` as on `clips`.
- Outputs: the project `<projects>/clip` (`--out NAME` to change it) with the clips,
  `final.mp4` and `clip-final.mp4` plus `.srt` subtitles. The last log lines name the final
  video, its subtitles and the clips folder (`none (temporary, removed)` with
  `--no-keep-clips`). To change the cut, review and re-assemble as in steps 5-7 below; that
  updates `final.mp4` and `final.srt`, not the `clip-final` copies.
- A non-empty clips folder needs `--force` (ask the user first, as for `clips --force`); with
  `--no-keep-clips` it is left alone.

## The full edit

Given a request such as "edit D:\Videos\clip.mp4 into a funny-moments montage":

1. **Style: let Auto pick.** Give none: `--style auto` is the default of `analyze` and `edit`. It picks one from the footage (see
   `cutpoint detect`) and, when it cannot tell, uses `gaming` if its best guess is gameplay, else `action` (a
   `style_ambiguous` warning names the style used). Unsure footage, and camera footage without
   telemetry, is shown to the vision model first (on by default; Ollama, or the hosted Vision model the user allowed; `--no-vision-detect` skips
   it; a `vision_check_missing` warning means it decided without that check: tell the user). `funny-moments` detects the footage too, to choose its analysis steps, and always uses
   the `funny` style. Name a style only when
   the user asks for one: `funny`, `gaming`, `action`, `sport`, `commentary`
   (long talk), `action-cam` (helmet-, chest- or bike-mounted action-cam footage with
   GoPro or Insta360 X3 telemetry; `ski` is not a style). An explicit `--style NAME` wins.
   `clips`, `events` and `assemble` use the style recorded in `highlights.json`. Running `analyze` or `edit` again without `--style` detects the footage again; pass `--style NAME` to keep a project's earlier style.
2. **Analyze.**

   ```powershell
   uv run cutpoint analyze D:\Videos\clip.mp4 --out clip-edit
   ```

   On Linux: `uv run cutpoint analyze ~/Videos/clip.mp4 --out clip-edit`.
   `edit` detects the footage the same way.

   Writes `highlights.json` and `transcript.txt` into the project folder
   (`<projects>/clip-edit`, see `cutpoint paths`). It also runs the reaction, keyframe and crash
   steps it can and writes `events.json` and `events.txt`; a step is skipped with an INFO line
   when the extra or model files are missing, and `--skip reactions keyframes crashes dialogue ads`,
   given after the paths, leaves them out. In every style with speech it runs `ads`: a text model
   marks ad and sponsor reads (`ad` rows, `AD` lines in `events.txt`; no score changes); with speech
   but no usable text model or consent an `ads_not_checked` warning says nothing was marked (tell
   the user once). For `gaming` it also runs `dialogue`: a text model reads
   the whole transcript and marks funny or heated talk (`DIALOGUE` lines in `events.txt`), each
   stretch a candidate that keeps its whole length and is labelled with a short title of who or
   what the bit is about (`dialogue_title`; its slug is the label and clip file name). A candidate such a stretch overlaps is widened
   to it and candidates it joins become one, but only when the result stays within 90 s (a longer
   stretch is a candidate of its own and the others stay as they are), so a candidate id from an
   earlier run can be absorbed:
   it stays in `highlights.json` under `widened_from.absorbed` but is no longer a candidate, and
   `--ids` rejects it. Read the file again. A fresh run into an existing project keeps the ids of unchanged spans and numbers new ones above `settings.last_candidate_id`, which never goes down. A widened candidate drops a silence of 8 s or more
   (no speech in the transcript) before or after its original moment. A hosted AI Chat model needs the user's chat
   consent for it (`chat_consent_needed` warning: tell the user); with `--max-total` such a
   candidate longer than the cap is dropped, not trimmed. A stretch over 90 s overlaps the candidates
   inside it: `--top` and `--max-total` skip the overlapping one, and `--ids` leaves out an id that
   overlaps one named before it (`overlapping_ids_dropped` warning: tell the user which), so name
   the one you want first.
3. **Optional, for the VLM layer or to force layers:**
   `uv run cutpoint events clip-edit` (needs the `events` extra and `cutpoint setup`; the VLM
   layer needs Ollama with `qwen3.5:9b`, or a hosted Vision model the user allowed in the
   Models tab of `cutpoint ui`, and is skipped with a WARNING when neither answers). It adds
   the VLM layer, re-ranks `highlights.json` and rewrites `events.json` and `events.txt`. If it
   reports a missing module, tell the user how to add the extra (see
   [When something fails](#when-something-fails)).
4. **Choose moments.** Read `highlights.json` (`candidates` with `id`, `source`, `start`, `end`,
   `score` 0-100, `label` (a dialogue title's slug, else the `events` VLM window's label, else a
   banner's words or the analysis label), `transcript`; `suggested_top`) and, for banter and funny moments,
   `transcript.txt` (`[file.mp4 00:12:31.4-00:12:38.9] text`). `suggested_top` is how many
   moments plain `clips` takes: the best that fit the style's target length, skipping longer
   ones and any longer than a third of it except a dialogue stretch (if none fits, the best one).
   A moment with `ad_status: "dropped"` lies in an ad or sponsor read: no automatic pick
   (`--top`, `--max-total`, the default) takes it, but `--ids` can (an `ad_in_pick` warning:
   tell the user); `trimmed` ones had an ad cut off. `--top` with that number is not the same pick (it takes
   the N best whatever their length), so for the default edit run `clips` without `--top`.
   Then either:
   - take the top N: `uv run cutpoint clips clip-edit --top 8` (or `--max-total 60` for a
     length cap, `--ids h001 h004`), or
   - export your own picks with a segments file:

     ```json
     [
       {"source": "D:/Videos/clip.mp4", "start": 312.4, "end": 330.0, "label": "intro"},
       {"source": "D:/Videos/clip.mp4", "start": 1204.0, "end": 1219.5, "label": "joke"}
     ]
     ```

     `uv run cutpoint clips clip-edit --segments segments.json`, or
   - build the project's sequence with ops (step 5; `{"op": "add", "id": "h001"}` per
     moment) and export it: `uv run cutpoint clips clip-edit --sequence`.
5. **Review.** Clips are `clips\001_<label>.mp4`, `002_...`, and `clips\manifest.json` maps each
   to its source and times. Tell the user what was exported. To drop, reorder or trim clips,
   edit the sequence, not the files. It is the one `cutpoint ui` shows (`ui/review.json`), empty
   until `cutpoint ui` or `sequence apply` saves one; an open page with unsaved edits replaces
   it when it saves.
   - `uv run cutpoint sequence show clip-edit --json`: `rows` (`cli_id` `h001`, `id`, source,
     planned start and end, `len`, `edit_from`/`edit_to` in seconds of the edited video,
     `exact`, `smart_tail` and `speech_aware` (`false`: off for that clip), `sticky_start` and
     `sticky_end` (`true`: that edge stays where the user dragged or rolled it, or where `shorten`, `snap` or a plain `trim` moved it)), `length` and `base_key`.
   - `uv run cutpoint sequence apply clip-edit ops.json --base <base_key> --json` (`-` reads
     stdin; `--dry-run` first), ops a JSON list:

     ```json
     [{"op": "remove", "id": "h004"}, {"op": "move", "id": "h007", "to": 1},
      {"op": "trim", "id": "h002", "end": 1219.5}, {"op": "cut_range", "edit_from": 30, "edit_to": 34.5}]
     ```

     `add` (`id`, `at`?, `start`?, `end`?; without `exact` an edge that would fall in a dialogue stretch or event moves to the span's nearer edge), `add_range` (`file`, `start`, `end`, `at`?: an
     exact source range), `remove` (`id`), `move` (`id`, `to`), `rename` (`id`, `label`: the clip's new name, 1-200
     characters of one line, as a rename in `cutpoint ui`; the exported file name is its slug), `trim` (`id`, `start`?,
     `end`? in source seconds, or `start_delta`/`end_delta`; without `exact` the edges it moves are sticky), `cut_range`/`keep_range`
     (`edit_from`, `edit_to`), `shorten` (`seconds` or `to`, each clip's length after the cut (exactly one; `to` takes no `from`; a clip at or under it stays), `ids`?, `from`?: `start`, `end`, `each`,
     `evenly`; never lengthens; the edges it moves are sticky; an edge that would fall in a dialogue stretch or event moves to the span's edge, so that clip gives less; a clip that stays keeps every dialogue stretch it plays whole, an event may be cut out whole, and a stretch across the edge of two touching clips is one piece (from `start` or `end` the two go together or neither); from `start` or `end`, clip by clip in order: a clip that fits in what is left goes, the next gives all it can at its first edge and the one after gives the rest, until it lands or no clip is left (a clip that can give nothing passes the rest on, and none is passed over while one before it could still give); `evenly` takes free room first, then shares the rest by clip length, a clip that cannot give its share passing it on), `fit_to` (`seconds`: the whole edit's length, `bound`? (`exact`, the default, and `about`: landing at the length or up to 0.5 s or 3% under it, whichever is more, plus 0.05 s; `at_most`: never over it; `at_least`: never under it, up to 0.5 s or 3% over): keeps the best-scoring clips that fit, removing plain clips only when the cut is over about 25% of the edit or shortening alone cannot reach the length (the line says `removed N clips, keeping the best that fit`), shortens the rest evenly, lengthens clip ends when the edit is shorter, never adds moments; a clip `tighten` made is removed whole or kept whole; exact clips that are not tightened pieces and sticky edges stay; no cut falls inside an event or a dialogue stretch the clip plays, an event may be cut out whole, a clip that stays keeps every dialogue stretch it plays whole, and a stretch across the edge of two touching clips is one piece (neither clip is cut into its part, and the two are removed or kept together); an error when already within that; the line says how far short or over it stopped), `tighten` (`mode`?: `dead_air`, the default, cuts pauses over `max_pause`? (2 s, 2-10) to a 1 s beat
     and leaves no piece under 4 s, or `every_pause` shrinks each pause over `max_pause` (1 s, 0.6-10) to it, no piece under 1.5 s; `ids`?;
     the clips become exact pieces), `snap` (moves planned cuts to sentence ends: `to`? `sentence_end`, the only value; `edges`? `both`, the default, `end` or `start`;
     `direction`? `nearest`, the default, `later` or `earlier`; `max_move`? (8 s, 0.5-10); `ids`?; the cuts it moves are sticky;
     never into a dialogue stretch, an event or another clip of the source; exact clips and sticky edges stay; nothing to move is an error),
     `order` (`ids`: every row once), `sort` (`by`: `time`, `score`, `length`;
     `desc`?). Ids are `h001` or a row's `id`; positions count from 1 (an `at` or `to` of 0 is the first); `"exact": true` (on
     `add`, `trim`, the range ops and `shorten`) cuts at exactly the times given.
     A plain edge of an `add` in the ad of a moment trimmed for one is exported at the trim
     (`ad_cut_in_sequence`); pass `"exact": true` to keep it.
     `outputs.line` is the result for the user. The AI Chat's `color` and `set_output` ops are
     refused: give their flags to `clips` or `assemble` instead (the message names them).
     A wrong op is `bad_args` and `stale` means the sequence changed (`show` again);
     either way nothing is written.
   - Export it again: `uv run cutpoint clips clip-edit --sequence --force` (ask first, as for
     `clips --force`), or assemble it directly (step 6). `--sequence` exports at the edges
     `show` plans with the default timing options (`--extend*`, `--tail-*`, `--event-*`,
     `--speech-max-*` move them); exact rows cut hard.

   Only to assemble an exported clips folder as it is: delete clips the user rejects and
   rename to reorder (for example `005_x.mp4` to `001b_x.mp4`, and its `005_x.srt` to
   `001b_x.srt`, so `final.srt` keeps its subtitles).
6. **Assemble.**

   ```powershell
   uv run cutpoint assemble projects/clip-edit/clips --transition fade --loudnorm
   ```

   Writes `final.mp4` and `final.srt` in the project folder, and no timelines. If the user
   wants to keep editing in DaVinci Resolve or Final Cut Pro, add `--format fcpxml` (or
   `--format otio`): it writes only `final.fcpxml` (or `final.otio`) and `final.srt`,
   referencing the clips, without making `final.mp4`. From the sequence:
   `uv run cutpoint assemble clip-edit --sequence --transition fade --loudnorm` exports it into
   a temporary folder and joins it with the joins saved with it (`--joins` replaces them,
   `--transition` sets the others).
7. **Report** the paths of `final.mp4` (or the timeline) and the clips folder.

If the user wants only the final video and does not want to review clips, skip steps 4-6:
`uv run cutpoint assemble clip-edit --top 8 --transition fade --loudnorm` (also `--ids`,
`--segments`, `--sequence`, `--max-total` and the `clips` export options such as `--vertical`) exports the
moments into a temporary folder, writes `final.mp4` and `final.srt`, and removes the temporary
clips, also when it fails or is interrupted; an existing `clips` folder is not touched. With
`--json` a `temporary_clips` warning says the clips were not kept.

Variants:

| Request | Do |
|---|---|
| Short clip or reel for social media | `clips <project> --vertical --max-total 60`, then `assemble projects/<project>/clips_vertical --captions` |
| Highlights of a specific length | `clips <project> --max-total <seconds>` (or `fit_to` on the sequence) |
| "Extra" instruction such as "only funny moments" or "keep the speech intact" | Use `--kind funny-moments`, `rerank <project> --style funny` or `--max-total`, filter candidates by `transcript`/`label`, or use `--segments`. The CLI does not parse these instructions |
| The user says what the footage is ("downhill mtb, chest mount, muddy lens") | Before the analysis: `analyze <input> --context "<the user's words>"` (or on `edit`). For a project analysed without it, before `crashes`, run `profile <project> --context "<the user's words>"`; check the choice with `profile <project> --json` (`outputs.name` and `outputs.source`; a `context_not_applied` warning means the user's words were not used; with `vision_consent_needed` the user's Ollama is on another machine and needs their Vision consent in the Models tab: tell them). `--activity NAME` takes a name from `profile list` (an unknown name is `bad_args`). Cutpoint ships no sport profiles: discovery writes one from the footage, named after the activity (without a model: the nearest library profile, else `generic`), cached per footage, so a new project over the same files gets the same one; a failed discovery (an unusable answer, a timeout or a connection error) is not, so the next run asks again; `--refresh-profile` asks the model again and writes it again with `--context` or while no library profile matches the footage; otherwise `profile delete NAME` first. When the user asks for a profile of their own, write the JSON (the JSON block of `profile show generic`, or `outputs.profile` with `--json`, is the format; the whole output is not valid; an optional `mix` section names, weighs or leaves out the `cutpoint mix` categories and picks the opener, see the action-cam page) and save it with `profile create NAME --from FILE` (`profile validate` checks it first); never edit the profile files by hand |
| Re-rank an analysed project with another style ("more talk", "only the funny bits") | `rerank <project> --style NAME --dry-run` shows the new top moments (`was`: the rank before, `new` for a new span); without `--dry-run` it saves them and keeps the file before as `highlights.before-rerank.json` (copy it back to undo; `cutpoint ui` has Undo/Redo ranking, one step, hidden once the project changed since). Unchanged spans keep their ids, spans of the ranking before the last rerank get theirs back (switching style and back restores the ids) and new spans get new ones: read `highlights.json` again before `clips --ids`. Vision ratings come from the cache only. `events` and `rerank --analyze` keep the re-ranked style, but running `analyze` or `edit` again without `--style` detects the footage again: pass `--style NAME` to keep it (`cutpoint ui` keeps the re-ranked style itself). `needs_analyze`: tell the user what is missing and, with their OK (an OK they already gave to analyze again covers it), run `outputs.analyze_command` (`rerank ... --analyze`; for a 360 project `360 analyze ... --style NAME`) |
| A run was interrupted or failed | `resume <project>` (`--dry-run` shows the recorded command and step counts). It replays the recorded command line, including a recorded `--force`, and takes no `--force` itself; a record of 0.7.0 or older with `--no-vision` is replayed with `--no-vision-detect` (`resume_vision_detect_off`). Status `done`: nothing to resume |
| Room to trim in an editor | `clips ... --extend 1.5` or `extend <clips_dir> --seconds 2` |
| The user asks to fix dull, washed-out or tinted colors | `clips <project> --color auto` (or on `edit`); `--color underwater` only for underwater footage or when an INFO line suggests it. Clips that look good, log footage, 360 clips and clips a safety check vetoes stay as they are: tell the user which clips were not graded and why, from `color.skip` of each clip in `clips/manifest.json` (codes: [docs/commands.md](https://github.com/FerventOrange/cutpoint/blob/main/docs/commands.md#clips), **Automatic color**). `assemble <project>` (mp4) and `edit --no-keep-clips` keep no manifest: use the per-clip INFO lines of the run instead |
| The user gives a LUT for log or flat footage ("use my GoPro Flat LUT") | `clips <project> --lut <file>.cube` (or on `edit`); `--lut-strength 0.5` for half the grade. Only with a LUT the user names; never pick one for them |
| 360 (Insta360 X3) footage | [docs/workflows/360.md](https://github.com/FerventOrange/cutpoint/blob/main/docs/workflows/360.md) |
| Action-cam with telemetry | `analyze <input>` (Auto picks `action-cam` when the files with telemetry make up at least half of the footage by duration, or more of it than gameplay and than the other footage; `--style action-cam` forces it when the user asks for it, for example for a trip where only a few files carry telemetry), then [docs/workflows/action-cam.md](https://github.com/FerventOrange/cutpoint/blob/main/docs/workflows/action-cam.md) |
| Gameplay with kill feeds | [docs/workflows/game-streams.md](https://github.com/FerventOrange/cutpoint/blob/main/docs/workflows/game-streams.md) |

## Project files

| File | Written by | Content |
|---|---|---|
| `highlights.json` | `analyze` (written once, at the end), `events`, `rerank` (`settings.reranked`: `from`, the style before, and `requested`, the style asked for then; `settings.style_requested` is the re-ranked style) | Ranked candidates (`h001`...) and settings (`settings.last_candidate_id`: the highest id given; `settings.must_include_crash`); crashes from `crashes.json` are candidates too (not for 360): `crash`, `crash_confidence`, `crash_forced` (confidence at least `must_include_crash`, default 0.6: kept and ranked first), new ones with `kind` `crash` (an `events` re-run rebuilds them from the current `crashes.json`, not for 360 or `settings.crash_moments` false); in `gaming`, events can add candidates of their own: `signals.events.nominated` names the events, `grid_score` is the score before the events; `gaming` has no fixed cap on candidates; action, sport and action-cam projects also list visual candidates last (`v001`..., `"pool": "visual"`, `kind` `view`, `crew` or `cruise`, `score` 0-10); `settings.overlays` (overlay layer: `v`, `kinds`, `model`, `calls`, `events`, `confirmed`, `skipped`; absent when it did not run); `settings.feed_rediscovered` (gameplay sources whose kill feed region read almost nothing while payoff banners read, so their HUD was discovered again under a key of their own: `source`, `from`, `to`; absent when none); `settings.discovery_cut_short` (HUD presets read with whose discovery a vision timeout cut short, so their kill feed may be missing: `preset`, `sources`, `steps`, `tries` (of this run's vision model; without one, the most of any model), `cap`, `stopped` when it is not discovered again; absent when nothing is cut short; cleared after a discovery completes; each such run warns `discovery_timed_out`: tell the user the message) |
| `highlights.before-rerank.json` | `rerank` (on save), `ui` apply | The `highlights.json` the last `rerank` replaced (one backup, for one undo); `cutpoint ui` writes it too, only when the user clicks to apply a ranking; its Undo/Redo ranking swaps the two files |
| `highlights.before-rerank.kept-<date>-<time>.json` | `ui` Undo/Redo ranking, only after a disk error | The only copy of the ranking before a swap that could neither finish nor be undone (a WARNING names it): tell the user; copying it over `highlights.json` brings that ranking back. Never delete it yourself |
| `ui/exports.kept-<date>-<time>.json` | `ui` export, only when `ui/exports.json` is damaged | The record of the earlier exports that could not be read, kept byte for byte when an export started a new `ui/exports.json` (a WARNING in the job's log names it); Cutpoint never reads it, project delete removes it with `ui/`. Never delete it yourself |
| `transcript.txt` | `analyze` | Time-stamped transcript |
| `events.json`, `events.txt` | `analyze`, `events` | Detected sounds, HUD events, model descriptions, talk stretches and ad reads (`kind` `text`, `type` `dialogue` or `ad`) |
| `clips/manifest.json` | `clips`, `extend` | Per clip: source, start, end, score, label, tail, crop, lut or color, srt |
| `clips/001_<label>.srt`, ... | `clips`, `extend` | Subtitles of each clip, from the cached transcript |
| `final.mp4`, `final.srt` | `assemble` (`--format mp4`, the default) | Result and subtitles |
| `final.fcpxml` or `final.otio`, `final.srt` | `assemble --format fcpxml` or `--format otio` | Timeline referencing the clips (no `final.mp4`) and subtitles |
| `<name>-final.mp4` (or `.fcpxml` / `.otio`), `<name>-final.srt` | `edit` | Copy of the final video (or timeline) and its subtitles; `<name>` is the first input's name (a file's name without extension, or the folder's name) |
| `.cutpoint-written.json` | `assemble`, `edit`, `360 qa` (in its `<dir>_qa/` and `<dir>_paths_qa/` folders) | The finals, their `.srt` and timelines (`360 qa`: `qa.json`, sheets, `edge_gap.json`) Cutpoint wrote, each with its size and modification time; never edit it. A damaged one is renamed to `.cutpoint-written.unreadable.json` (then `-2`, ...) instead of written over, and is never deleted; one of a newer version is left as it is, and nothing is recorded next to it |
| `.assemble-tmp-<id>/` | `assemble <project>`, `edit --no-keep-clips` | Temporary clips, removed when the run ends; never edit them |
| `crashes.json`, `telemetry.json`, `mix_segments.json` | action-cam commands; `crashes.json` also `analyze` (action footage) | See the action-cam page |
| `progress.json` | `analyze`, `edit`, `events`, `crashes`, `profile`, `360 analyze`, `clips` | Last run: `command`, `argv`, `cwd`, `status` (`done`, `partial`: a step failed or a source was skipped and `resume` re-runs it, `interrupted`, `failed`, `low_memory`), `steps`. A first `analyze` or `edit` writes it only after its first source is transcribed. Read by `resume` |
| `.<folder>.cutpoint-resume/` | `clips`, `extend` (after a failed or interrupted export) | Finished clips kept for the next run; not a clips folder, leave it alone |
| `activity.json` | `profile`, `crashes` | Activity profile in use: `name`, `source`, `profile` |

## When something fails

Read the `ERROR` line, then
[docs/troubleshooting/README.md](https://github.com/FerventOrange/cutpoint/blob/main/docs/troubleshooting/README.md).
The usual causes: ffmpeg not found (`cutpoint setup --only ffmpeg` gets the tested build; ask the user first; `cutpoint capabilities` checks it) or older than 6.1 (`cutpoint capabilities` shows the ffmpeg Cutpoint uses and its version), a missing optional extra, Ollama not reachable (only
affects `--vision` and the vision check of `--style auto`), a non-empty output folder.

Whisper runs on the CPU unless the `gpu` extra is installed; if the user has an NVIDIA GPU and
`transcribe` logs an INFO line about missing CUDA libraries, add `gpu` with the install command
for their install (next list).

Cutpoint comes as full (every feature) or lite (no torch: no `events` and `gpu` extras).
`cutpoint capabilities --json` names it in `outputs.edition`. `outputs.missing_models` lists the model files this install lacks (`component`, `name`, `path`, `size_bytes`, `command`, `status`); tell the user and run its `command` only after they agree (the downloads are large). A feature that needs a missing extra
says it is "not available in Cutpoint lite" and prints the command for the install. Tell the user the
command for theirs:

- Tool install (the installer): run the installer again without `--lite` (`-Lite` for
  `install.ps1`) and with `CUTPOINT_LITE` unset, or it installs lite again. It picks the torch
  build for the machine and is also how to upgrade (`uv tool upgrade` drops the torch build).
  `curl -LsSf https://github.com/FerventOrange/cutpoint/releases/latest/download/install.sh | sh`
  (Linux, macOS) or
  `irm https://github.com/FerventOrange/cutpoint/releases/latest/download/install.ps1 | iex`
  (Windows PowerShell). A tool installed from git or a local path needs its source again; the
  hint prints both commands with it, for example
  `curl -LsSf .../install.sh | sh -s -- --source git@main` and
  `$env:CUTPOINT_SOURCE = 'git@main'; irm .../install.ps1 | iex`. The installers only install
  from github.com/FerventOrange/cutpoint; for a fork the hint prints a `uv tool install` command
  with `--torch-backend` instead, as for a wheel or sdist URL.
- From a clone: `uv sync`. It installs every extra (a large download with torch and CUDA); a
  lite clone was synced with `--no-group full` or `UV_NO_GROUP=full`, so drop those.

`ui` and `keyring` are not extras any more: the browser workspace and the keyring are in every install.

## Rules

- Ask the user before running `cutpoint setup` (about 2.5 GB of downloads, 3.5 GB with an
  NVIDIA GPU), `cutpoint stage` (copies footage to local disk), `clips --force` or `edit --force`
  over an existing folder or `cutpoint skill install` (writes to their Claude Code settings
  folder).
- Ask the user before running `cutpoint cache --prune` or `cutpoint cache --max-size`
  (rebuilding the caches costs minutes to hours of analysis); with `--dry-run` they need no OK.
  Never add `cache_max_size` to the user's `config.json` yourself: the automatic pass it turns
  on is theirs to choose.
- Do not paste Insta360 SDK files, documentation or output into any file or message, other than
  `error:` lines.
- Do not invent options. Check `--help`.
