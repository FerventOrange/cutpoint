# Reference

This page holds the machine-facing reference of Cutpoint: the `--json` envelope, its error and
warning codes and `outputs` keys, progress lines, sequence ops, result files and the workspace
endpoints. Scripts and AI agents read it; people choosing options read the
[command reference](commands.md).

Contents:

- [JSON output](#json-output): [Error codes](#error-codes), [Warning codes](#warning-codes),
  [outputs keys](#outputs-keys), [events outputs](#events-outputs)
- [Progress output](#progress-output)
- [Stopping a run](#stopping-a-run)
- [Sequence ops](#sequence-ops)
- [Result files](#result-files): [highlights.json](#highlightsjson),
  [clips/manifest.json](#clipsmanifestjson), [progress.json](#progressjson),
  [events.json](#eventsjson)
- [Workspace endpoints](#workspace-endpoints)

## JSON output

`--json` makes a command write its result as exactly one JSON object on stdout. Logs, errors and
the output of child processes such as ffmpeg stay on stderr, so stdout can be parsed as is. Exit
codes are unchanged.

```json
{"ok": true, "command": "clips", "schema": 1, "project": "D:\\cutpoint\\projects\\clip",
 "outputs": {"clips_dir": "D:\\cutpoint\\projects\\clip\\clips", "count": 8, "...": "..."},
 "warnings": [{"code": "kept_clips", "message": "Kept 005_x.mp4 in ...", "files": ["..."]}],
 "error": null}
```

| Key | Content |
|---|---|
| `ok` | `true` unless the command failed |
| `command` | The command as typed, such as `analyze` or `360 qa` (`resume`: the command it replays) |
| `schema` | `1` |
| `project` | Absolute path of the project folder, or `null` without one (`paths`, `cache`, `capabilities`, `setup`, `stage`, `360 status` alone) |
| `outputs` | Object: the files written (absolute path strings) and key facts, per command [below](#outputs-keys) |
| `warnings` | List of `{"code", "message", "files"}`. `files` is a list of absolute paths and may be empty |
| `error` | `null`, or `{"code", "message"}`. `message` is the `ERROR` line printed on stderr |

With a failure, `ok` is `false` and `outputs` holds whatever was recorded before it. `edit` gives
one envelope with the warnings of all its steps.

<details>
<summary>Details: which commands have --json</summary>

- Every command and verb has `--json` but `ui`, `guide`, `skill`, `proxy`, `login` and `logout`.
  This includes every `360` subcommand.
- `360 qa --json-only` skips the contact sheets. It is a different option from `--json`.

</details>

### Error codes

| `error.code` | Exit | Meaning | What to do |
|---|---|---|---|
| `bad_args` | 2, or 1 | The command line or an option value is invalid: exit 2 from the parser, exit 1 when the command checks the value itself | Fix the option the message names |
| `not_found` | 1 | An input, project or file is missing | Check the path the message names |
| `ffmpeg_missing` | 1 | ffmpeg or ffprobe is not found | Follow the message: `cutpoint setup --only ffmpeg` where a tested build exists, an ffmpeg install, or `CUTPOINT_FFMPEG` / `CUTPOINT_FFPROBE` |
| `missing_extra` | 1 | An optional extra is not installed: the feature is not in Cutpoint lite | Run the install command the message gives |
| `output_not_empty` | 1 | A file or folder is in the way | See `--force` of the command |
| `folder_busy` | 1 | Another cutpoint run holds the folder's lock (`.<folder>.cutpoint-lock`) | Wait for that run to end, then retry |
| `needs_analyze` | 1 | `rerank`: the caches lack a feature the style needs | Run `outputs.analyze_command` |
| `stale` | 1 | `sequence apply --base KEY`: the sequence or `highlights.json` changed since `KEY` was read. Nothing was written | Read the sequence again and redo the ops |
| `low_memory` | 1 | Too little free memory to load a model, also after Cutpoint freed cached models | Close other programs, then run the command the `ERROR` line names |
| `export_stalled` | 1 | `clips`, `extend`, `assemble` (so `edit`): ffmpeg stalled twice on the same clip or final | Follow the message. The first stall is the warning of the same name |
| `measure_stalled` | 1 | As `export_stalled`, for a `--compress-peaks` loudness measurement in `clips` or `extend` | Follow the message |
| `interrupted` | 130 | Ctrl+C, Ctrl+Break or SIGTERM | See [Stopping a run](#stopping-a-run) |
| `error` | 1 | Anything else. An unexpected error is reported as a bug in Cutpoint | Read the `ERROR` line. `-v` prints the traceback; report a bug with that output |

<details>
<summary>Details: errors</summary>

- A parser error also writes an envelope, then exits 2 (such as `rerank --dry-run --analyze`).
- `bad_args`, exit 1: a bad `--crop`, an odd or non-positive `--size`, `--clip-override`,
  `--ids`, an unknown `--activity`, `mix --quotas`, `360 director --out-name`, `stage` with no
  inputs.
- Also: a `--lut` that is not `.cube`/`.3dl` or cannot be loaded, `--lut-strength` without
  `--lut`, `--color` or `--color-strength` with `--lut`, `--color-strength` with no `--color`
  correction, an unknown style in
  `pano.default_style`, a `profile create` file that is not valid JSON, a wrong `sequence apply`
  op.
- Also these combinations: `extend` with no padding and `--no-speech-aware`; `360 qa --compare`
  with `--paths`, `--fps`, `--size` or `--json-only`; `360 qa --paths` with `--size` or
  `--json-only`.
- Also: `360 stitch --top` or `--max-total` with `--clips`, `--from-clips` or `--segments`, and an
  unknown `--clips` name.
- Also: `assemble <project> --force` with `--format mp4`, `assemble <clips_dir>` with an option
  that only works from a project, and `edit --format fcpxml|otio` with `--no-keep-clips`.
- `folder_busy`: `analyze`, `edit`, `events`, `crashes`, `profile`, `360 analyze`, `clips` and a
  saving `rerank` hold `<project>/.analysis.run.cutpoint-lock`.
- `needs_analyze`: `outputs.missing` names each missing feature. `outputs.analyze_command` is
  `rerank ... --analyze`, or `360 analyze ... --style NAME` for a 360 project.
- `low_memory`: the command named is `cutpoint resume <project>`, or the same command again when
  no `progress.json` was written yet.

</details>

### Warning codes

A warning never stops the run. `files` names what the warning is about. "(so `edit`)" means the
command that `edit` runs gives it there too.

| `warnings[].code` | Command(s) | What happened | What to do or tell the user |
|---|---|---|---|
| `resume_sources_changed` | `resume` | Sources of the recorded run are missing now | Tell the user: `files` names them |
| `resume_clips_kept` | `resume` | A `partial` `edit` had exported its clips: they are kept, from the ranking before the failed step | `clips <project> --force` exports them again; `assemble <project>` joins them |
| `resume_vision_detect_off` | `resume` | A record of cutpoint 0.7.0 or older with `--no-vision`: the replay adds `--no-vision-detect` | Nothing |
| `resume_args_changed` | `analyze`, `edit`, `events`, `crashes`, `profile`, `360 analyze`, `clips` | This run replaced the `progress.json` of an interrupted run with other options or of another command | Nothing. `cutpoint resume` now continues this run |
| `kept_clips` | `clips`, `extend` (so `edit`) | `.mp4` files Cutpoint did not write, or changed since export, stayed in the folder | Move them out of the folder if they are not part of the edit: `assemble` includes them. Do not delete them: Cutpoint did not write them as they are |
| `kept_sources` | `clips`, `extend` | A file the run reads, or the clips were cut from, was not replaced | Move the files out if they are not part of the edit: `assemble` includes them |
| `kept_srt` | `clips`, `extend` (so `edit`) | `.srt` files Cutpoint did not write were not replaced | Tell the user those clips got no new subtitles |
| `skipped_clips` | `extend` | Files without a manifest entry were not re-exported | Tell the user: the message gives the reason per file |
| `missing_clips` | `extend` in place | Clips of `manifest.json` are gone from the folder and left the new manifest | Tell the user `assemble` no longer includes them |
| `grade_dropped` | `clips` (so `edit`) | `--force` replaced graded clips and this run grades none | Give `--lut` or `--color` again |
| `temporary_clips` | `assemble <project>`, `edit --no-keep-clips` | The clips were exported to a temporary folder and removed after the join | To keep clips, export with `clips` and assemble the clips folder |
| `temporary_clips_left` | `assemble <project>`, `edit --no-keep-clips` | A temporary clips folder could not be removed (a file is open) | Delete it, or the next such run removes it |
| `nested_clip_dropped` | `clips`, `extend` (so `edit`, `assemble <project>`) | A clip lies inside a longer clip of the same source and was left out | Nothing. The longer clip shows it |
| `overlapping_ids_dropped` | `clips`, `assemble <project>`, `360 director` with `--ids` | A named id overlaps one named before it in the same source and was left out | Tell the user: no stretch is exported twice |
| `join_unmatched` | `assemble --joins` | A pair of the joins file is not two neighbouring clips in this order | Tell the user that join uses `--transition` |
| `join_no_room` | `assemble --joins` | A Fade join has no room next to a clip | Tell the user it is a cut |
| `crossfade_no_room` | `assemble --transition fade` (so `edit`) | One frame is more than 45% of the shortest clip | Tell the user: joined with cuts |
| `sequence_joins_dropped` | `assemble <project> --sequence` | The joins in `ui/review.json` are invalid; none is used | Set them again in `cutpoint ui`, or fix the file |
| `sticky_edges_overlap` | `clips --sequence`, `assemble <project> --sequence` | Two fixed edges of clips of one source overlap and were split | Move one of them out of the other clip |
| `sticky_edge_dropped_clip` | `clips`, `assemble <project>` (`--sequence` or `--segments`) | A fixed edge would leave a clip shorter than 1 s, so that clip was left out | Tell the user: the message names the clip |
| `cache_remove_failed` | `cache`, the cache cap pass | A cache folder could not be removed (open file or no permission) | Close the program; the next `cache` run removes the rest |
| `cache_over_cap` | `cache --max-size`, the cache cap pass | The cache is still over the cap after every removable folder went | Read the message. `cache --max-size SIZE --all` also removes the cache folders of projects |
| `cache_cap_failed` | the cache cap pass | The cache size was not checked. The command itself succeeded | Fix `cache_max_size` in `config.json`, or retry |
| `vision_unavailable` | `analyze` | Vision rating was asked for but did not run, or stopped | Check the provider and model the message names |
| `vision_consent_needed` | `analyze`, `detect`, `events`, `360 director` (so `edit`, `360 analyze`), `profile`, `crashes` | The Vision provider lacks the Vision consent. Nothing was sent | Allow vision in the Models tab of `cutpoint ui`, or add the key the message names to `vision_assistant.consent` |
| `chat_consent_needed` | `analyze` (so `edit`) | The text model of the dialogue and ads steps (a hosted AI Chat model, or an Ollama on another machine) lacks the AI Chat consent. No transcript was sent | Allow it in the AI Chat tab of `cutpoint ui`, or add the key to `assistant.consent` |
| `ads_not_checked` | `analyze` (so `edit`) | A source has speech but no ad check: no usable text model, no consent (beside `chat_consent_needed`), or no piece answered. Nothing new is marked there; earlier ad marks of that source, if any, are kept. Once per run; not with `--skip ads` | Set up the AI Chat model or a local Ollama (and its consent), run again, or pass `--skip ads` |
| `ad_in_pick` | `clips` (so `assemble`), `360 director` | `--ids` or `--sequence` has moments dropped as ads (a trimmed one holds no ad), or a `--segments` span overlaps ad reads by 0.1 s or more (its share in the message). They are exported as they are. Once per run | Tell the user which moments hold an ad; pick others if they did not mean it |
| `ad_cut_in_sequence` | `clips` / `assemble` `--sequence`, the workspace export (its job log and its warnings list) | A row saved before its moment's ad trim, or with an edge in or past the ad that is not sticky (dragged, rolled, `trim`, `shorten`) or exact, is exported trimmed (old and new range in the message). ui/review.json stays. Once per run | Tell the user which clip is shorter and why |
| `vlm_unavailable` | `events` (so `edit --events`) | The VLM layer's vision model is not available, or stopped answering | Tell the user cached descriptions were used. Run again to describe the rest |
| `vision_check_missing` | `analyze`, `detect` (so `edit`) | `--style auto` decided unsure sources without the vision answer | Start a vision model, allow the Vision consent, or give `--style` |
| `context_not_applied` | `crashes`, `profile`, `analyze`, `edit`, `events` (crash step or layer) | `--context` was not applied to the activity profile | Read the reason in the message: Ollama or the LLM did not answer, or gave no usable profile |
| `feed_quiet` | `analyze`, `events`, `rerank` (so `edit`) | `gaming`: a kill feed region reads almost nothing, so kills are probably missed | Check the discovered feed region's box, or ignore it if the game has no kill feed |
| `feed_no_kills` | `analyze`, `events`, `rerank` (so `edit`) | `gaming`: a feed region reads lines but almost no kills | Check the region's box and `kill_words`, or copy the `feed` region from `events --discover-regions`' `proposal.json` |
| `feed_missing` | `analyze`, `events`, `rerank` (so `edit`) | `gaming` with `player_tags`: no kill feed region, so no kills are read | Move the HUD preset away and run `cutpoint events <project>` again, or copy the `feed` region from `proposal.json` |
| `kills_uncredited` | `analyze`, `events`, `rerank` (so `edit`) | `gaming` with `player_tags`: no kill is credited to the player | Check `player_tags` against the name in the feed, and that the feed region reads |
| `signal_dominates` | `analyze`, `events`, `rerank` (so `edit`) | One OCR text or kind of evidence is behind most top moments | Check it is real and not a misread. The ranking was not changed |
| `label_dominates` | `analyze`, `events`, `rerank` (so `edit`) | One detected label is on over 15% of the candidates | Check what that detection reads in `events.json` |
| `preset_unreadable` | `analyze`, `events`, `rerank`, `clips` (so `edit`) | A source's HUD preset could not be read; its events used the default event types | Fix the preset, or move it out of the presets folder, then run `cutpoint events <project>` |
| `discovery_timed_out` | `analyze`, `events`, `rerank --analyze` (so `edit`, `resume`) | The vision model timed out in HUD discovery; kill feed regions may be missing | Follow the message's hint: the next run with a vision model that answers retries; once the tries are used, delete the preset file it names |
| `preset_relabelled` | `analyze`, `events` (so `edit`) | An old discovered HUD preset was labelled again and replaced; the old file is kept | Hand-edited regions are only in the old file |
| `preset_rediscovered` | `analyze`, `events` (so `edit`) | An old discovered preset of non-16:9 footage was discovered again; the old file is kept | Hand-edited regions are only in the old file |
| `export_stalled` | `clips`, `extend`, `assemble` (so `edit`) | An ffmpeg run stalled or ran too long; it was stopped and run once more | Nothing. A second stall stops the run |
| `measure_stalled` | `clips`, `extend` (so `edit`, `assemble <project>`) | A `--compress-peaks` loudness measurement stalled; it was run again | Nothing. A second stall stops the run |
| `read_error_trimmed` | `clips`, `extend` (so `edit`, `assemble <project>`) | A source could not be read to the clip's end, so the clip ends early | Tell the user the source is damaged there |
| `read_errors_in_clip` | `clips`, `extend` (so `edit`, `assemble <project>`) | A clip is complete but ffmpeg reported read errors inside it | Check the clip |
| `sound_unreadable` | `clips`, `extend` (so `edit`, `assemble <project>`) | A clip is silent: its recording's sound could not be decoded | Tell the user the clip is silent |
| `sound_damaged` | `clips`, `extend` (so `edit`, `assemble <project>`) | Part of a clip's sound could not be decoded and is silent | Tell the user where: the message names it |
| `sound_gap` | `clips`, `extend` (so `edit`, `assemble <project>`) | A clip has no sound for over half a second: the recording has a gap there | Tell the user where: the message names it |
| `sound_unconfirmed` | `clips`, `extend` (so `edit`, `assemble <project>`) | An MPEG-TS/PS clip came out silent and Cutpoint cannot confirm the recording is | Check the clip. If that part is quiet, nothing needs doing |
| `log_footage` | `clips`, `extend` (so `edit`, `assemble <project>`) | A 10-bit source looks like log footage; the clips keep that look | Give the camera's LUT with `--lut FILE`, or apply it in an editor |
| `color_on_gaming` | `clips` (so `edit`) | `--color` was given for `gaming` footage: game graphics are graded too | Check the clips. `--color auto` or `--lut` fits games better |
| `event_tails_no_events` | `clips` (so `edit`, `assemble <project>`) | `--event-tails` was given but there is no `events.json` | Run `cutpoint events` |
| `loudness_below_target` | `assemble` (so `edit`) | `--loudnorm` left the final more than 1 LU below -14 LUFS | Add `--compress-peaks light` or `strong`, if not used yet |
| `true_peak_over_ceiling` | `assemble` (so `edit`) | The final's true peak is still above the ceiling after the limiter passes | Tell the user; the message gives the peak |
| `earlier_output` | `assemble` (so `edit`) | A final of another format from an earlier run is next to the new one | Tell the user: it may not match |
| `clips_without_captions` | `assemble --captions` (so `edit --kind funny-moments`) | Clips without subtitles got no burned-in captions | Run `cutpoint analyze` on their source, then export the clips again |
| `mixed_frame_rates` | `assemble` (so `edit`, also `--format fcpxml` and `otio`) | The clips have different frame rates; the first clip's rate is used | Export the clips again, or leave out the clips of another rate |
| `stale_srt` | `assemble`, `edit` | No clip has subtitles, so an earlier run's subtitles file was left | Tell the user it does not match the new final |
| `step_failed` | `analyze` (so `edit`), `crashes`, `events` | An analysis step failed or a source was not read; the run went on without it | Read the `ERROR` or `WARNING` line |
| `read_stopped_early` | `analyze` (so `edit`) | A source's read stopped before its end; the rest was left out | Use `--recover`, or check the file |
| `transcript_fallback` | `analyze` (so `edit`) | Whisper ran `small` on the CPU instead of `medium` on the GPU | Close the programs using the GPU and run again |
| `action_cam_no_telemetry` | `analyze` (so `edit`, `360 analyze`) | An action-cam style on footage without camera telemetry | Give `--style action` (or `auto`) |
| `timeline_remuxed` | `analyze`, `detect`, `clips`, `events` (so `edit`, `assemble <project>`, `rerank --analyze`) | A joined MPEG-TS/PS recording was read through a stream copy in its cache folder | Nothing. The copy is about the recording's size |
| `timeline_remux_failed` | `analyze`, `detect`, `clips`, `events` (so `edit`, `assemble <project>`, `rerank --analyze`) | Such a recording got no stream copy; footage after its first join may be left out or wrong | For too little space (the WARNING says which), free space in the cache folder and run again; report an ffmpeg failure or a copy that failed its check |
| `clip_after_join_refused` | `clips`, `extend` (so `edit`, `assemble <project>`) | A clip reaches the first join of a recording with no stream copy (`timeline_remux_failed`), or (after a jump back) the first time that occurs again, or the join is unknown. Left out (`extend` in place keeps it): it would freeze or have the wrong sound | Tell the user which; fix what `timeline_remux_failed` says |
| `style_ambiguous` | `analyze`, `detect` (so `edit`) | `--style auto` could not tell the category; it used its best guess | Give `--style` |
| `style_sources_disagree` | `analyze`, `detect` (so `edit`) | Over 10% of the footage looks like another category; the project still gets one style | Analyze them apart, or give `--style` |
| `unknown_profile` | `style create`, `style validate` | A `profile` or `applies_to` profile is not in the [library](commands.md#profile) | Nothing: it is kept, but nothing matches it yet |
| `feature_not_computed` | `style create`, `style validate` | A weight names a feature the style's base never measures | Remove it: it only lowers every score |
| `invalid_style` | `style list` | A file in the styles folder is not a usable style | Run `style validate NAME` |
| `invalid_profile` | `profile list` | A file in the profiles folder is not a usable activity profile | Run `profile validate NAME` |
| `profile_entry_ignored` | `profile create`, `profile validate` | An entry of the profile was dropped; the rest is saved or checked | Tell the user: the message names it |
| `ffmpeg_not_tested` | Any command that runs ffmpeg | ffmpeg or ffprobe is not the tested build; it is used anyway | Follow the fix in the message. See [ffmpeg and GPU](troubleshooting/ffmpeg-gpu.md#the-warning-not-the-build-cutpoint-is-tested-with) |
| `torch_no_cuda`, `sdk_needs_nvidia` | `capabilities`, `360 stitch` (the second only) | The warnings of the report | Follow the fix in the message. See [GPU troubleshooting](troubleshooting/ffmpeg-gpu.md#torch-and-the-insta360-sdk-in-capabilities) |
| `exclusions_ignored` | `mix` | Exclusions whose source is relative to a drive's current folder were ignored | Tell the user those exclusions were not applied |
| `content_qa_failed` | `mix` | The content checks of the mix failed | Tell the user: the message names them |
| `nothing_staged_under_input` | `stage --clear` | An input that no longer exists has no staged copy recorded | Nothing |
| `events_extra_missing` | `setup` | Python packages for `events` are missing | Run the install command the message gives |
| `footage_unreachable` | `crashes`, `events` (so `360 analyze`) | A source is not reachable (offline drive, moved file) and was skipped | Reconnect it and run again |
| `no_telemetry` | `crashes`, `events` (crash layer) | A source has no IMU telemetry; its crashes come from the transcript only | Nothing |
| `no_visual_layer` | `crashes`, `events` (crash layer) | A source has no visual layer, so crashes are found without what the camera sees | Run `cutpoint events` first when the message says so |
| `force_layer_not_run` | `events` | `--force` names a layer this run does not run (or `crash` with `--only`), so that layer is not run again. The run went on | Add the layer to the layers the message lists, for example `--layers audio ocr vlm visual --force audio visual`; run `crash` without `--only` |
| `highlights_not_updated` | `crashes`, `events` | A source could not be reached, so `highlights.json` is unchanged | Run again once the source is back |
| `pano_mixed_sources` | `clips` (so `edit`), `extend`, `assemble <project>` | The run's 360 clips are not rendered like-for-like | Export with `--pano-source dfisheye` to compare |
| `stitch_skipped` | `clips`, `assemble <project>` | A 360 export could not stitch first; it used the 360 preview | See [auto stitch](workflows/360.md#auto-stitch-on-export) |
| `stitch_failed` | `360 stitch`, `clips`, `assemble <project>` | A clip's stitch failed; an export goes on from the 360 preview | Read its log: `files` names it |
| `stitch_unverified` | `360 stitch`, `clips`, `assemble <project>` | A stitched file has another frame count or is not 2:1; it is kept and used | Restitch it with `--force` |
| `stale_timings_kept` | `360 analyze` | The run failed and the old `pano_timings.json` could not be removed | Delete it, or rerun `360 analyze` |
| `duplicate_clip_numbers` | `360 scan`, `360 analyze --scan` | Several recordings have the same clip number | Name them by id in `--clips` and `--only` |
| `same_stamp_recordings` | `360 scan`, `360 analyze --scan` | Recordings in several folders have the same date, time and number | Name them by id in `--clips` and `--only`, and stitch both again |
| `events_not_in_highlights` | `360 analyze` | A source was not reachable, so `highlights.json` lacks the events | Rerun `360 analyze` once the footage is back |
| `not_a_360_clip` | `360 director`, `360 stitch` | A selected moment or source is not a 360 clip and was skipped | Nothing |
| `vl_check_unavailable` | `360 director` | `--vl-check` could not run or stopped answering | Check the vision model, or allow the Vision consent |
| `qa_clips_skipped` | `360 qa` | Clips that could not be checked | Tell the user: the message gives the error per clip |
| `qa_clips_unmatched` | `360 qa --compare` | Clips in only one of the two `qa.json` files | Nothing |
| `qa_source_mismatch` | `360 qa --compare` | A `qa.json` was written for another folder than `<dir>` | Check the paths |
| `qa_fps_mismatch` | `360 qa --compare` | The two `qa.json` were checked at different `--fps` | Run both at the same `--fps` |
| `qa_clips_stale` | `360 repair` | QA clips with no matching segment, missing, or newer than the QA | Re-run `360 qa` |

<details>
<summary>Clips folder and resume</summary>

- `resume_sources_changed`: a source found through `source_remap` counts as found.
- `kept_clips` from `extend` in place: those clips were not extended and leave its
  `manifest.json`, so a later `extend` skips them too.
- `missing_clips`: no spelling of the clip is in the folder and the last interrupted run's resume
  folder does not list it.
- `grade_dropped`: a grade is a `lut` or `color` recorded in the manifest.

</details>

<details>
<summary>Sequence and sticky edges</summary>

- `sequence_joins_dropped`: an old format, an unknown transition, a duplicate pair or a value that
  is no list. `--joins` replaces the saved joins.
- A fixed edge is one dragged or rolled in `cutpoint ui` (`sticky_start`, `sticky_end`), or an
  edge of a clip with `"speech_aware": false`.

</details>

<details>
<summary>Cache cap</summary>

- The cache cap pass is the [`cache_max_size`](configuration.md#cache_max_size) pass of `analyze`,
  `edit`, `events` and `360 analyze`. It never removes project folders or folders in use.
- It removes only per-source cache folders and the `sound/` files in them (also of projects'
  folders). Other files stay, also the older-version files only `cache --prune` removes.
- `cache_cap_failed`: `cache_max_size` is not a valid size (`files` names `config.json`), another
  `cache` run held the lock, or the pass failed. A value that is neither string nor number stops
  every command, exit 1.

</details>

<details>
<summary>Vision and consent</summary>

- `vision_unavailable`: also after 3 moments in a row with no usable reply, or one call over
  120 s.
- `vision_consent_needed`: for a hosted provider, or an Ollama that is not `localhost`, loopback or
  the proxy's port. Key: `vision-v2:<provider>@<host>[:port]` in
  [`vision_assistant`](configuration.md#vision_assistant).
- `chat_consent_needed`: key `assistant-v3:<provider>@<host>` in
  [`assistant`](configuration.md#assistant). The Vision consent does not count.
- `vlm_unavailable`: the layer stops after 2 timed-out windows with no answer between them, or 3
  windows in a row with no usable reply.
- `vision_check_missing` is expected in Cutpoint lite without a vision model. It is not given with
  `--no-vision-detect`, `"vision_detect": false` or an explicit `--style`.

</details>

<details>
<summary>Kill-feed self-checks</summary>

- These checks never change a score. They are also in `highlights.json` `settings.self_checks`.
- `feed_quiet`: under 100 distinct lines per hour of gameplay (at least 0.5 h). A source whose
  vision descriptions mention under 10 kills is skipped.
- `feed_no_kills`: 100 or more lines per hour but fewer than 5 kill rows, while the game shows
  kills elsewhere.
- `feed_missing`, `kills_uncredited`: the descriptions mention 10 or more kills (or the feed read
  5 or more). A `player_popup` kill counts as credited.
- `signal_dominates`: more than half, and at least 4, of the top moments. `label_dominates`: at
  least 40 candidates; fallback, reaction and keyword labels do not count.

</details>

<details>
<summary>HUD presets</summary>

- `discovery_timed_out`: retried up to 3 times per preset and model, and recorded in
  `settings.discovery_cut_short` of `events.json` and `highlights.json`.
- `preset_relabelled`, `preset_rediscovered`: the old file is `<game>.json.before-label<n>` or
  `<game>.json.before-geometry<n>`.

</details>

<details>
<summary>Export stalls and sound</summary>

- `export_stalled`: no CPU or disk activity for `CUTPOINT_STALL_TIMEOUT` (default 120 s), or past
  20 times the clip's length (at least 10 minutes). The retry uses libx264 when a GPU encoder was
  auto-chosen.
- `sound_unreadable`, `sound_damaged`, `sound_unconfirmed` are recorded as `"sound"` in the
  manifest entry. `sound_gap` counts only when no other track sounds then.

</details>

<details>
<summary>Stream copy of joined recordings</summary>

- `timeline_remuxed`: the copy is `timeline.mpg` for an MPEG program stream whose codecs a program stream can hold, otherwise `timeline.mkv`; kept until the cache is cleared.
- `timeline_remux_failed`: less free space than 1.05 times the recording, ffmpeg failed, or the copy came out wrong (it failed its check); the WARNING says which. For a program stream whose Matroska copy failed too, after its `timeline.mpg`, it says why each failed.
  `clips` and `events` stop instead for a source the analysis read through a copy.
- `clip_after_join_refused`: the join's time and why are kept with the recording's verdict in its cache folder; each new run tries the copy again, and a copy it makes ends the refusal. Without the recording's timing map, or when its times start over at the join, every clip of it is refused; when no clip is left, the run stops with an error and leaves the clips folder as it was.

</details>

<details>
<summary>Transcript, analysis and style</summary>

- `transcript_fallback`: only without `--model`. After a CUDA failure the `small` transcript is
  kept; `--model medium` redoes it.
- `action_cam_no_telemetry`: with no telemetry in any source, `action` is used and
  `settings.style_fallback` records it. Otherwise the style stays and `files` names the sources
  without telemetry.
- `style_ambiguous`: the guess is `gaming` for gameplay, else `action` (`funny` for
  `funny-moments`).

</details>

<details>
<summary>360 export</summary>

- `pano_mixed_sources`: stitched and dual fisheye sources are mixed, or an equirect lacks IMU
  levelling. See [360 video](workflows/360.md#render-sources).
- `stitch_skipped`: an invalid `pano.auto_stitch`, no SDK, no NVIDIA GPU, or too little free space.
- `same_stamp_recordings`: the id is `YYYYMMDD_HHMMSS_NNN_<folder>`. An earlier
  `VID_<stamp>_NNN.equirect.mp4` is not used and can be deleted.

</details>

### outputs keys

`project` is as in the envelope table. Keys per command:

| Command | `outputs` |
|---|---|
| `paths` | `home`, `config`, `cache`, `models`, `tools`, `stage`, `styles`, `presets`, `profiles`, `projects`, `missing`, `cache_bytes` |
| `cache` | `cache`, `days` or `max_size_bytes`, `all`, `dry_run`, `removed`, `stale`, `count`, `freed_bytes`, `kept`, `failed`, `cache_bytes`, `cache_bytes_after` |
| `resume` | `resume` (`argv`, `status_before`, `done_before`), `resumed`, and the replayed command's outputs |
| `rerank` | `highlights`, `backup`, `saved`, `analyzed`, `style`, `from`, `candidates`, `suggested_top`, `top`, `before`, `new_ids`, `dropped_ids`, `notes`, `seconds`; with `needs_analyze`: `missing`, `analyze_command` |
| `sequence show` | `sequence`, `rows`, `length`, `base_key` |
| `sequence apply` | `sequence`, `dry_run`, `base_key_before`, `base_key`, `rows`, `diff`, `length_before`, `length`, `adjustments`, `line`, `notes`, `removed` |
| `analyze` | `highlights`, `transcript`, `candidates`, `visual_candidates`, `suggested_top`, `style`, `detection` |
| `detect` | `category`, `ambiguous`, `reason`, `scores`, `suggest`, `decided_by`, `sources`, `pending`, `styles` |
| `clips` | `clips_dir`, `manifest`, `clips`, `count`, `total_seconds`, `taken_over` |
| `extend` | As `clips`, and `seconds` (`{"start", "end"}`) |
| `assemble` | `format`, `final` or `fcpxml` or `otio`, `srt`, `duration`, `clip_count`, `joins` |
| `edit` | `kind`, the outputs of `analyze`, `clips` and `assemble`, `copy`, `copy_srt` |
| `capabilities` | The report's own keys, such as `edition`, `ffmpeg`, `torch`, `insta360_sdk`, `missing_models` |
| `mix` | `segments`, `report`, `sheet`, `moments`, `count`, `total_seconds`, `target_seconds`, `categories`, `content_qa_pass` |
| `stage` | `stage_dir`. Staging: `files`, `copied`, `skipped`, `bytes`, `read_s`, `mb_per_s`. `--list`: `files`. `--clear`: `removed` |
| `setup` | `components`: one key per component |
| `crashes` | `crashes`, `count`, `candidates`, `activity_file`, `profile_name` |
| `events` | See [events outputs](#events-outputs) |
| `profile <project>` | The `activity.json` record's own keys, and `activity_file` |
| `profile list`, `show`, `create`, `validate`, `delete` | Per verb, in the details below |
| `style list`, `show`, `create`, `validate`, `delete`, `features` | Per verb, in the details below |
| `360 scan` | `pano`, `timings`, `clips`, `count`, `total_seconds` |
| `360 analyze` | `timings`, `views`; the outputs of `360 scan`, `analyze` and `events`, and `candidate_paths`, when they run |
| `360 status` | `sdk` (`exe`, `origin`, `found`, `runs`, `timed_out`, `version`); with a project, `clips` (each `id`, `mode`, `duration`, `views`, `render`, `render_file`) |
| `360 director` | `paths_dir`, `paths` (each `path`, `preview`), `count`, `vl_check` |
| `360 stitch` | `clips`, `dry_run`. Never the SDK's own output |
| `360 qa` | `qa_dir`, `report`, `mode`, `sheets`, `clips`, `count`, `passed`, `score`, `by_mode`, `by_self_method`; other keys with `--compare` |
| `360 repair` | The repair report's own keys, and `exclude_file` (`null` without exclusions) |

<details>
<summary>Details: paths, cache, rerank and sequence</summary>

- `cache`: `days` comes with `--prune`; `max_size_bytes` and `cache_bytes_after` (estimated) with
  `--max-size`. `freed_bytes` is what would be freed with `--dry-run`.
- `cache`: `removed` has each `path`, `bytes`, `last_used`. `kept` counts `recent`, `project` and
  `in_use` folders.
- `rerank`: `backup` is `highlights.before-rerank.json` when saved, else `null`.
- `rerank`: `top` and `before` hold the first `--top` moments (`rank`, `id`, `source`, `start`,
  `end`, `score`, `label`). `top` adds `was`, the rank before or `null`.
- `sequence apply`: `diff` has per row `id`, `label`, `changes`, `before`, `after`. `length` is in
  planned seconds. `adjustments` has a line per range op; `removed` lists ids.

</details>

<details>
<summary>Details: analyze, detect, clips, assemble and edit</summary>

- `analyze`: `candidates` and `visual_candidates` are counts. `suggested_top` is the number of
  moments the default `clips` picks.
- `detect`: `category` is `gameplay`, `action-cam`, `action`, `talk` or `general`. `scores` is the
  share per category. `suggest` is `commentary` for talky gameplay, else `null`.
- `detect`: `decided_by` lists the evidence, most footage first: `telemetry`, `static HUD`,
  `HUD text`, `camera tags`, `360 frame`, `speech`, `vision` or `vision + HUD text`. Empty when
  ambiguous.
- `detect`: `sources` has each `path`, `duration`, `category`, `ambiguous`, `reason`,
  `decided_by`, `gameplay` (0-1), `speech` and `vision_check` (`asked`, `answered`, `why_not`).
- `clips`: `clips` has each `file`, `srt`, `label`, `source`, `start`, `end`, `score`, and
  `sound` when set. `taken_over` counts clips taken over from a stopped export (missing for
  temporary clips).
- `assemble`: `joins` (with `--joins`) is one `{from, to, transition}` per matched pair.
- `edit`: `copy` and `copy_srt` are the `<name>-final` files (`copy_srt` `null` if none).

</details>

<details>
<summary>Details: mix, stage, setup, crashes, profile and style</summary>

- `mix`: `moments` has each `id`, `source`, `start`, `end`, `duration`, `category`. `categories`
  has per category `n` and `seconds`.
- `setup`: each component has `files` (each `path`, `bytes`, `status`: `downloaded`, `found` or
  `missing`). `pip` adds `installed` and `missing`; `whisper` adds `model`, `path`, `status`.
- `crashes`: `candidates` is strongest first: `id`, `source`, `t0`, `t1`, `confidence`,
  `confirmed`, `origin` (`telemetry` or `words`), `clip`, and `sheet` when written.
- `profile <project>`: `version`, `request`, `name`, `source`, `profile`, and when set `scores`,
  `description`, `described_by`, `model`.
- `profile list`: `profiles_dir`, `profiles` (each `name`, `type`, `source`, `floor`, `valid`,
  `problems`, `path`, `description`). `profile show` adds `profile`, without `valid`, `problems`.
- `profile create`: `name`, `path`, `replaced`, `profile`. `profile validate`: `name`,
  `path`, `type`, `valid`, `problems`, `notes`. `profile delete`: `name`, `path`.
- `style list`: `styles_dir`, `styles` (each `name`, `type`, `valid`, `problems`, `warnings`,
  `source`, `base`, `description`, `profile`, `applies_to`, `path`).
- `style show`: `name`, `type`, `source`, `base`, `kind`, `description`, `profile`, `applies_to`,
  `path`, `hash`, `mask_friends`, `must_include_crash`, `weights` (`feature`, `weight`, `from`).
- `style create`: `name`, `path`, `replaced`, `style`. `style validate`: `name`, `path`, `type`,
  `valid`, `problems`, `notes`. `style delete`: `name`, `path`. `style features`: `features`.

</details>

<details>
<summary>Details: 360 commands</summary>

- `360 analyze`: `timings` is `pano_timings.json` (`views`, `analyze_s`, `events_s`, `paths_s`,
  `scan_s`, `total_s`; `views_only_s` with `--views-only`). It is `null` after a failed run.
- `360 analyze`: `views` has `cached` and `computed`. `events` is added unless `--views-only` or
  `--no-events`; `candidate_paths` unless `--views-only`.
- `candidate_paths` has `dir`, `candidates`, `computed`, `cached`, `skipped`, `failed`, `seconds`
  and `flags`. See [360 video](workflows/360.md#camera-paths-of-the-candidates).
- `360 stitch`: `clips` has each `clip`, `output`, `status` (`ok`, `failed`, `exists`,
  `dry-run`), `seconds`, `log_file`, `estimated_gb`, `verify`.
- `360 qa`: `clips` has each `file`, `score`, `pass`, `fails`.
- `360 qa --compare`: `edge_gap`, `mode` (`compare`), `rendered`, `paths`, `clips`, `count`,
  `rendered_only`, `causes`, `other_detail`, `by_mode`, `by_self_method`. See
  [360 video](workflows/360.md#where-the-two-qas-disagree).

</details>

### events outputs

| Key | Content |
|---|---|
| `events`, `events_txt` | The `events.json` and `events.txt` paths |
| `layers` | This run's layers |
| `count`, `windows` | Events, and model windows |
| `highlights` | Its path once re-ranked; `null` with `--no-rescore` or when the action-cam re-rank was skipped |
| `highlights_backup` | `highlights.pre-events.json`, when this run created it |
| `crashes` | The `crashes.json` path, from the `crash` layer (when written) |
| `sheets` | Contact sheet paths (`--sheets`) |
| `discovery` | Per game `proposal`, `overlay`, `preset`, `installed`, `suggested` (when discovery ran) |

An action-cam re-rank re-runs `analyze`, so its outputs are added too.

## Progress output

With `CUTPOINT_PROGRESS=1` in the environment, `analyze`, `edit` and `360 analyze` print one line
per state change on stderr:

```text
PROGRESS {"step":"reactions","index":2,"total":8,"label":"Reactions","state":"running","pct":40,"detail":null}
```

| Key | Content |
|---|---|
| `step` | Step name, from the table below. A stable API |
| `index`, `total` | Position from 1, and the number of steps of the command |
| `label` | Display name |
| `state` | `running`, `done`, `skipped` or `failed` |
| `pct` | 0 to 100, or `null` when there is no cheap measure |
| `detail` | Short text (a skip reason, an error) or `null` |

Steps run in table order. A step that does not apply is `skipped` with the reason in `detail`.

| `step` | `label` | `analyze` (8) | `edit` (10) | `360 analyze` (4) |
|---|---|---|---|---|
| `transcribe` | Transcription | 1 | 1 | |
| `reactions` | Reactions | 2 | 2 | |
| `keyframes` | Keyframes | 3 | 3 | |
| `crashes` | Crashes | 4 | 4 | |
| `dialogue` | Dialogue | 5 | 5 | |
| `ads` | Ads | 6 | 6 | |
| `ranking` | Ranking | 7 | 7 | |
| `vision` | Vision rating | 8 | 8 | |
| `clips` | Clips | | 9 | |
| `assemble` | Assemble | | 10 | |
| `scan` | Read 360 clips | | | 1 (skipped without `--scan`) |
| `views` | 360 views | | | 2 |
| `analyze` | Transcription and ranking | | | 3 |
| `events` | Events and re-rank | | | 4 (skipped with `--no-events`) |

<details>
<summary>Details: progress</summary>

- `dialogue` is `skipped` for every style but `gaming`; `ads` runs for every style whose
  transcript has speech, when a text model is there.
- `transcribe`'s `pct` covers each source's audio extract (its first 10%), then Whisper. `scan` and
  `views` report the clip as `detail`.
- While `edit` makes a recording's sound files, `clips`' `detail` is
  `reading the sound of <name>: N%`.
- A step that starts with part of its work cached (a rerun, a `--batch-size` boundary) logs
  `<name>: N/M done, continuing` and sends the same text as `detail`.
- `events` (layers `audio`, `voice`, `visual`, `ocr`, `overlay`, `crash`, `vlm`, `write`) and
  `crashes` (`profile`, `inputs`, `dense`, `result`) record steps only in `progress.json`, with
  no `PROGRESS` lines.
- On Ctrl+C the current step ends `failed` with detail `cancelled`; on a fatal error, with the
  error text. Later steps are not emitted.
- After Ctrl+C or a failure, `progress.json` shows the step `failed`. After a hard kill it stays
  `running` (see [progress.json](#progressjson)).

</details>

## Stopping a run

Ctrl+C (and Ctrl+Break on Windows) exits `130` and removes partial files. `taskkill /F`,
`Stop-Process` and `Popen.terminate()`/`kill()` stop it without cleanup: exit `1`, or `-1` from
`Stop-Process`.

<details>
<summary>Details: stopping</summary>

- A hung ffmpeg or ffprobe that the run waits for is killed within a few seconds. A second Ctrl+C
  kills it at once.
- The frame grabs of analysis and the loudness measurements that plan an export of more than one
  clip kill their ffmpeg at once. Those of AI Chat's watching wait for it first (see
  [Known limits](known-limits.md#clips-and-project-folders)).
- From a program on Windows, start Cutpoint with `CREATE_NEW_PROCESS_GROUP` and send
  `CTRL_BREAK_EVENT`. `CTRL_C_EVENT` to a process id is not delivered.
- To get `130`, run `.venv\Scripts\cutpoint.exe` (or the tool-installed `cutpoint`) directly.
  Under `uv run`, Cutpoint still cleans up but uv exits `0xC000013A`.

</details>

## Sequence ops

Sequence ops are the edits of the AI Chat. `cutpoint sequence apply` runs the same ops from a
file, with the same checks and the same planner that picks a cut's edges, and saves the result in
`ui/review.json`. The commands are in [sequence](commands.md#sequence).

The ops file is a JSON list of objects, each with an `op` and its fields. `-` reads the list from
standard input.

```json
[
  {"op": "remove", "id": "h003"},
  {"op": "add_range", "file": "a.mp4", "start": 12.5, "end": 18.0, "at": 1},
  {"op": "fit_to", "seconds": 60, "bound": "at_most"}
]
```

| Op | Fields (`?`: optional) | What it does |
|---|---|---|
| `add` | `id`, `at`?, `start`?, `end`?, `exact`? | Add a moment (default: last, the moment's own range). |
| `add_range` | `file`, `start`, `end`, `at`?, `label`? | Add an exact range of a project source, not tied to a moment. |
| `remove` | `id` | Remove a row. |
| `move` | `id`, `to` | Move a row to a position. |
| `rename` | `id`, `label` | New label: trimmed, 1-200 characters of one line. The exported file name is its slug. |
| `trim` | `id`, `start`?, `end`? (or `start_delta`?, `end_delta`?), `exact`? | Move a clip's edges, in source seconds (deltas: seconds added, negative is earlier). |
| `cut_range` | `edit_from`, `edit_to`, `exact`? | Cut that stretch of the edited video, in the seconds `show` gives. |
| `keep_range` | `edit_from`, `edit_to`, `exact`? | Keep only that stretch, as `cut_range`. |
| `shorten` | `seconds` or `to`, `from`?, `ids`?, `exact`? | Take seconds off the edit, or cut each clip to `to` seconds. |
| `fit_to` | `seconds`, `bound`? | Make the whole edit that long. |
| `tighten` | `mode`?, `max_pause`?, `ids`? | Cut the pauses between words inside clips. |
| `snap` | `to`?, `edges`?, `direction`?, `max_move`?, `ids`? | Move cuts to sentence ends. |
| `order` | `ids` | Every sequence id once, in the new order. |
| `sort` | `by` (`time`, `score`, `length`), `desc`? | Sort the rows. |

The chat also proposes `color` and `set_output` ops. `sequence apply` refuses both: use
`clips --color` for the color, and the flags of `clips` or `assemble <project> --sequence` for the
output settings (the message names them, such as `--vertical --captions --transition fade`).

An op names a moment by its id (`h001`, as `clips --ids` takes it) or a sequence row by its `id`
from `sequence show`. Positions count from 1; an `at` or `to` of 0 is the first. `"exact": true`
on `add`, `trim`, `cut_range`, `keep_range` or `shorten` cuts at exactly the times given or worked
out, and the row becomes exact: the export cuts it there, with no tail, padding or speech-aware
move. An `add_range` row is always exact.

<details>
<summary>Details: shorten and fit_to</summary>

- `shorten`: give exactly one of `seconds` and `to`. `to` is each clip's length after the cut and
  takes no `from`. A clip already at or under `to` stays; a shorten never lengthens.
- `from`: `evenly` (default: free room first, then shared by clip length), `each` (`seconds` off
  every clip), `start` or `end` (clip by clip from the opening or the close).
- Shortening by the whole edit or more is an error. The amount lands within 0.5 s or 3% of it,
  whichever is more.
- `fit_to` `bound`: `exact` (default) and `about` land at the length or up to 0.5 s or 3% under
  (whichever is more), with 0.05 s of slack either side. `at_most`: the same, never over.
  `at_least`: at the length or up to 0.5 s or 3% over (plus 0.05 s), never under.
- `fit_to` removes the lowest-scoring clips when it cuts more than 25% of the edit or shortening
  cannot reach the length, then shortens the rest as `evenly`. A shorter edit gets longer clip
  ends; it never adds moments.
- A cut never falls inside a word, a dialogue stretch or an event. A clip that stays keeps every
  dialogue stretch it plays whole; an event may be cut out whole.
- A dialogue stretch across the edge of two touching clips is one piece: neither clip is cut into
  it, and the two are removed or kept together. The pieces of one tightened clip go or stay as one.
- Exact clips (other than tightened pieces), sticky edges and clips without a moment score stay.
- `fit_to` on an edit already within the bound is an error. When it stops short or over, the
  line says so with the length it reached.

</details>

<details>
<summary>Details: tighten and snap</summary>

- Both take `ids` (default: every clip; `"id"` is taken for one clip). Exact clips and clips
  without a transcript stay. Nothing to cut or move is an error.
- `tighten` `mode` `dead_air` (default): each pause over `max_pause` (default 2 s, 2-10) becomes a
  1 s beat, and no piece is left under 4 s.
- `mode` `every_pause`: each pause over `max_pause` (default 1 s, 0.6-10) shrinks to `max_pause`,
  and no piece is left under 1.5 s.
- No word is cut and the breaths around words stay; a pause inside an event and its reaction
  stays. A tightened clip becomes exact pieces joined with hard cuts: the first keeps its id, all
  keep its label.
- `snap` `to`: `sentence_end` (the only value). `edges`: `both` (default), `end` or `start`.
  `direction`: `nearest` (default; a tie goes later), `later` or `earlier`.
- `max_move`: default 8 s, 0.5-10. An end goes up to 0.4 s after a sentence's last word, a start
  up to 0.15 s before its first word.
- A sentence ends after a word ending in `.`, `!`, `?`, `…`, `。`, `！` or `？`. In a source with
  none of these marks, a pause of 0.7 s or more ends one.
- A snapped cut never lands in a dialogue stretch or event, never reaches another clip of its
  source, and leaves the clip at least 0.1 s. Each cut it moves is sticky.

</details>

<details>
<summary>Details: trim, cut_range, keep_range and sticky edges</summary>

- `trim`: an end moved later snaps to the end of the utterance it lands in, never past the
  source's end (not on an exact row).
- An edge moves outward at most 10 s per apply (from the row before the apply): `trim`, `snap`,
  `fit_to` and lengthening stay within it.
- `cut_range` and `keep_range`: rows wholly inside the stretch go (`keep_range`: wholly outside),
  rows across an edge are shortened, and a cut inside one row splits it. `from`/`to` and
  `start`/`end` are taken for `edit_from`/`edit_to`.
- A range op's edge moves at most 3 s to the nearest pause, out of a dialogue stretch or event.
- Each edge a `shorten`, a plain `trim` or a `snap` moves on a plain row is sticky: the export adds
  no speech-aware move, padding or tail there.
- Any other op that moves a sticky edge, and a piece's new inner edge, are not sticky: the export
  plans them. A row's pieces keep its `smart_tail` and `speech_aware` settings.
- An edge an exact op did not set keeps its planned lead or tail. A plain clip the export would
  hide inside an exact row keeps its planned edges, unless the op grew a row over it.

</details>

<details>
<summary>Details: add and add_range</summary>

- `add_range` takes the source as `file`: the file name `sequence show` and the AI Chat show (a
  bare file name when it is unique in the project, else `folder/name`), or the source's full
  path as `highlights.json` has it.
- Without `file`, `source` is read the same way. An unknown or ambiguous name is `bad_args`, and
  the message lists the project's files.
- An `add_range` row's id is `r` and a hash of the range, so the same ops give the same ids.
- `add` on a plain clip: an edge given in a dialogue stretch or event moves to the span's nearer
  edge, unless that leaves the clip under 0.1 s.

</details>

### sequence show rows

`sequence show --json` gives `outputs.rows` (one object per row), `outputs.length` (planned
seconds in all), `outputs.base_key` and `outputs.sequence` (the file path). A project with no
saved sequence has no rows.

| Field | What it is |
|---|---|
| `pos` | Position, from 1. |
| `id` | The row's id, for ops. |
| `cli_id` | The moment's CLI id (`h001`), or `null` for a row of no moment. |
| `source` | The source's path. |
| `start`, `end` | The row's range in the source, in seconds. |
| `planned_start`, `planned_end` | The range the export plans (Smart tails and Speech-aware cuts on). |
| `len` | The planned length. |
| `edit_from`, `edit_to` | Where it sits in the edited video, in seconds of the planned total. |
| `exact` | `true`: the export cuts at exactly `start` and `end`. |
| `smart_tail`, `speech_aware` | `false`: off for that clip; `true` otherwise. |
| `sticky_start`, `sticky_end` | `true`: that edge stays where it was dragged, rolled or cut. |
| `label` | The clip's label. |
| `ad_cut` | Only when `true`: a row saved before its moment was trimmed for an ad is planned with the trimmed edge: only an edge not dragged (sticky), moved or `exact`; a clip with its smart edges off still follows. ui/review.json keeps the saved range. |

The text table's `edges` column names the settings (`exact`, `no tail`, `no speech-aware`,
`start sticky`, `end sticky`).

`sequence apply --json` gives the same `rows`, `length` and `base_key` for the result, plus
`base_key_before`, `length_before`, `diff`, `adjustments` and `notes` (lines for the user),
`removed` (row ids), `dry_run` and `line`: the one-line summary, the change counts and the
planned length before and after.

<details>
<summary>Details: --base, stale and --dry-run</summary>

- `--base KEY` (the `base_key` of `show`) applies only while the sequence and `highlights.json`
  are unchanged. Otherwise the error is `stale` and nothing is written: run `show` again.
- Without `--base` the ops apply to the sequence as read; the save still checks that the file did
  not change since.
- `--dry-run` shows the result and writes nothing. A wrong op is `bad_args` (exit 1).
- An open `cutpoint ui` page shows the new sequence when it has no unsaved edits. A CLI apply is
  not in the AI Chat's history.

</details>

## Result files

The files of a project that scripts read. Cutpoint writes each one atomically; edit none of them
by hand unless this section says so.

### highlights.json

Written by `analyze` (once, at the end), `events` and `rerank`.

| Key | What it is |
|---|---|
| `style`, `style_kind` | The style that scored the moments, and its kind. |
| `style_base` | The built-in style it is based on (its own name for a built-in one). |
| `detection` | How `--style auto` picked the style (only with `auto`). |
| `settings` | How the analysis ran (below). |
| `timings` | Seconds per step, and `total_s`. |
| `suggested_top` | The number of moments the default `clips` edit picks. |
| `sources` | Per source: `path`, `duration`, `width`, `height`, `fps`, and `timeline` or `read_errors` when present. |
| `candidates` | The moments, best first (below); `dropped` ad moments after the others, before the visual pool. |

| Candidate field | What it is |
|---|---|
| `id` | `h001`, `h002`, ... (`v001`, ... for the visual pool). |
| `source`, `source_index` | The source's path and its place in `sources`. |
| `start`, `end`, `duration` | The span in the source, in seconds. |
| `score` | The moment's score. |
| `label` | Its name, also the clip's file name slug. |
| `label_source` | What the analysis named the label after: `keyword` (a phrase said), `event` (an events nominee), `crash` or `analysis` (a fallback or an action-cam pick's own label). The `label_dominates` self-check reads it; older files lack it. |
| `transcript` | The words said in the span (`transcript_unsure` when set). |
| `kind` | The kind of moment, when it has one. |
| `pool` | `visual` for a candidate of the visual pool. |
| `signals` | The scores per signal; `signals.events.nominated` names the events that made a nominated candidate. |
| `grid_score` | A nominated candidate's score from the grids. |
| `crash`, `crash_confidence`, `crash_forced`, `must_include` | A crash moment: the crash, its confidence (0-1), and whether it is in every edit. |
| `widened_from` | A candidate the dialogue reader widened: its earlier `start`, `end`, `transcript`, and `absorbed`. |
| `dialogue_title` | The title of the dialogue stretch the moment was made or widened for. |
| `ad_status` | The part of the moment outside the ad or sponsor reads is kept (`trimmed`): the longer side when the ad is in the middle, the longest stretch with several. A moment left shorter than its style's minimum, or covered by ads for half its length or more, is `dropped`: only `--ids` picks it. |
| `ad_share` | The share (0-1) of its span in ad reads, when above 0 (its span before a trim). |
| `ad_spans` | Up to 3 ad reads it overlaps: `start`, `end`, `reason`. |
| `ad_trimmed_from` | A trimmed moment's span before: `start`, `end`, `transcript`, `transcript_unsure`, and its `min_start` / `max_end` if it had them. Each re-rank trims again from it. An action-cam moment keeps the score of that span: its grid scores are not rerun. |
| `min_start`, `max_end` | A trimmed moment's edge at an ad: no lead-in, tail, padding (`--extend`, `extend`) or speech-aware move of its clip goes past it into the ad. Gone when the ad rows are. |

| `settings` key | What it is |
|---|---|
| `last_candidate_id` | The highest id ever given; new spans get ids above it. It never goes down. |
| `style_requested` | The style asked for: `auto`, the re-ranked style, or the action-cam style that fell back. |
| `reranked` | After `rerank`: `from` (the style before) and `requested`. |
| `style_fallback` | An action-cam style ran as `action` for lack of telemetry: `from` and `reason`. |
| `style_hash` | Which version of the style scored this (recorded only). |
| `context` | The `--context` text, when given. `events`, `rerank` and re-analyses read it. |
| `must_include_crash` | The crash confidence from which a crash is in every edit. |
| `crash_moments` | `false` in a 360 project (no crash moments). |
| `vision_detect_off` | `true` after `--no-vision-detect`: later runs send no new frames for the detection. |
| `overlays` | What the overlay layer did (absent for gameplay; `skipped` when it did not run: `not run: earlier events kept`, `vision off`, `no vision client`, `no vision consent`, `no vision model answers`, `no sample frames`, `no answer`, `too few answers`). |
| `self_checks` | Findings of the self-check: `code`, `message`, `hint`. Absent when none. |
| `feed_rediscovered` | Sources whose HUD was discovered again for a misplaced feed. Absent when none. |
| `rerank_backup` | The backup of the last re-rank, which gives ids back. |
| `ads` | The `ads` step's reading: `backend` (`hosted`, `local` or `remote`), `model`, `sources_read` (sources with a piece read), `spans` (ad rows found), `pieces_failed` (pieces with no usable reply, asked again next run; 0 if none). Absent when the step did not read. Its time is `timings.ads_s`. |

### highlights.before-rerank.json

The `highlights.json` the last `rerank` replaced (one backup: the next save replaces it).
`cutpoint ui` writes it when the user applies a ranking; its Undo ranking swaps the two files. A
`highlights.before-rerank.kept-<date>-<time>.json` is the only copy of a ranking a failed swap
left: copy it over `highlights.json` to bring it back, and do not delete it.

### transcript.txt

Written by `analyze`. One line per stretch of speech, broken at pauses of 0.6 s and at sentence
ends: `[<source name> HH:MM:SS.s-HH:MM:SS.s] <text>`.

### events.json

`events.json` and its readable form `events.txt` are written by `analyze` and `events`. They hold
the detected sounds, HUD events, model descriptions and talk stretches (`kind` `text`, `type`
`dialogue`), with `settings` (`layers`, `layers_ran`, `ocr`, `vlm`, and `feed_rediscovered` when
set), `timings` and `stats`.
Its top-level keys: `version`, `created`, `project`, `settings`, `timings`, `stats` (with
`event_counts`), `sources`, `events`, `windows` (the model descriptions).

| Text row `type` | What it is |
|---|---|
| `dialogue` | Talk the dialogue reader marked: `label` (its kind), `title`, `description`, `confidence` (strength 0-1), `details` (`rating`, `backend`, `model`, `first_line`, `last_line`), `transcript_stamp`. |
| `ad` | An ad or sponsor read the `ads` step marked: `label` `ad`, `title` `""`, `description` (the model's reason), `confidence` `null`, `details` (`backend`, `model`, `first_line`, `last_line`), `transcript_stamp`. It adds no points and nominates nothing. `events.txt` shows it as `AD`. |

Both are `kind` `text`, with `source`, `fingerprint`, `start`, `end`. A run that does not read
them (`events`, `--skip dialogue`, `--skip ads`) keeps those of unchanged files and transcripts.

### clips/manifest.json

Written by `clips` and `extend` in the clips folder (`clips_vertical` with `--vertical`). The
file has `"generator": "cutpoint"` and its own `stamp`; the header's `smart_tail.enabled` and
`speech_aware.enabled` are `true` when at least one clip got them. Its `format.fps` is the clips'
frame rate: a number when whole (`30`), else a string (`"30000/1001"`).

| Clip field | What it is |
|---|---|
| `source`, `start`, `end`, `score`, `label` | The moment the clip was cut from. |
| `tail`, `crop`, padding and speech moves | How its edges and picture were set. |
| `lut` and `lut_strength`, or `color` | The grade: a LUT, or `color` (`method`, `strength`, `levels`, `params`, `skip`, `before`, `predicted`, `vetoes`). |
| `compress_peaks`, `compress_peaks_makeup_db` | The peak compression baked in and the clip's makeup in dB. The file is tagged with the container comment `cutpoint:compress_peaks`. |
| `exact`, `kind`, `audio_mix` | Exact edges, the moment's kind, and the version of the sound's mix (`--reuse` exports a clip again when it is older or missing). |
| `size`, `stamp` | Size in bytes, and `size` and `mtime_ns`: a file is Cutpoint's only while it matches. |
| `srt`, `srt_stamp` | Its subtitle file and that file's stamp. |
| `sound` | `unconfirmed`, `unreadable` or `damaged` (see [warning codes](#warning-codes)); absent otherwise. |
| `read_error` | A truncated export that was retried, or read errors inside a clip of full length: `failure_time`, `messages`, `retried`, `end`. `failure_time` is null when the retry worked or the clip has full length. |

Colour measurements are cached per source in `color/` in the source's cache folder.

A clip that gets no grade records why in `color.skip`:

| Code | Why the clip is not graded |
|---|---|
| `good` | It already looks good. |
| `log` | Log or flat 10-bit footage: use `--lut` with the camera's LUT. |
| `360` | A 360 clip. |
| `no_frames` | Its frames could not be decoded. |
| `veto_clipped` | The grade would clip more than the levels intend. |
| `veto_cast` | The grade would make the colour cast worse. |
| `veto_m3` | The picture would be over 25% more colourful. |
| `veto_m3_drop` | With `auto`, the picture would lose over 15% of its colourfulness. |
| `veto_faded` | Underwater, the median saturation would fall below 0.63 of its value. |
| `veto_both` | Underwater, both the per-channel and the luma grade were vetoed. |

### progress.json

Written by `analyze`, `edit`, `events`, `crashes`, `profile`, `360 analyze` and `clips`, which
hold `.analysis.run.cutpoint-lock` while they run. `resume` reads it. `clips` writes it only in a
project with `highlights.json` or `pano.json`, and never over another command's interrupted
record.

| Key | What it is |
|---|---|
| `version`, `generator` | Format version and the writer. |
| `command`, `argv`, `cwd` | The command, its argument list and its working directory. |
| `options_key` | Identifies the command and options. |
| `status` | See below. |
| `pid`, `host`, `started`, `updated` | The process, its computer and times. |
| `exit_code`, `error` | Exit code and `{code, message}` of a finished run. |
| `sources` | The sources of the run. |
| `steps` | Per step: `state`, `done`, `total`, `pct`. `edit` adds `steps.clips.manifest`. |

| `status` | Meaning |
|---|---|
| `running` | The run is going, or was killed hard (`resume` reads a gone process as `interrupted`). |
| `done` | Finished (exit 0). |
| `partial` | Finished, but a step failed; `resume` re-runs it. |
| `interrupted` | Stopped by Ctrl+C (exit 130). |
| `low_memory` | Stopped by the memory guard (exit 1). |
| `failed` | Stopped by an error (exit 1). |

### Other files

- `activity.json` (`profile`, `crashes`): the activity profile in use: `name`,
  `source` (`flag`, `library`, `synthesized`, `context` or `fallback`), `scores`, `description`,
  `profile`. A discovered profile adds `discovery` (`describe_s`, `attempts`, per attempt
  `synth_s`, `answered`, `timed_out`; `cached: true` when an earlier result was reused). `crashes.json`
  records the profile step in `timings.profile_s`.
- `mix_report.json` (`mix`): the content QA checks a length of 0.75-1.25 times the target
  (`content_qa.length_window_s`). `mix_exclude.json` (`mix --exclude-file`) lists spans to leave
  out.
- `crashes.json`, `telemetry.json`, `mix_segments.json`: action-cam files, see
  [action-cam](workflows/action-cam.md).
- `ui/review.json`: the sequence `cutpoint ui` edits and exports, with its target length, joins
  and each row's edge settings. Edit it through `sequence apply` or the workspace, not by hand.
- `ui/exports.json`: the record of the exports from `cutpoint ui`. A damaged one is kept as
  `ui/exports.kept-<date>-<time>.json`; do not delete that file yourself.
- `ui/labels.json` ([`ui_labels`](configuration.md#ui_labels) on): the keeps, skips and moved-clip
  pairs of the last "Export clips" of the sequence: `rows` and `pairs`, plus, when all its
  moments are from one video, `video`, `keep`, `skip` and, when known, `duration`. The benchmark reads its rows
  as a source's `ui_labels` (see [Labels from your edits](workflows/benchmark.md#labels-from-your-edits)),
  never as hand `labels`. Each skip row has `why`:
  `removed` (you removed it from the sequence) or `rejected` (an AI Chat proposal you discarded
  would have added it).
- `ui/labels-state.json` ([`ui_labels`](configuration.md#ui_labels) on): the moments you removed
  and those the model's proposals you discarded would have added, kept across exports, the pairs
  of each clip you moved yourself (by drag, a row's arrows or Alt+arrow keys) and the neighbour
  that move put it beside, cleared by the "Export clips" of the sequence that wrote them and by
  a reorder saved without a move of yours, and `order`, the sequence at the last save it tracked. A field of another
  type, or a damaged file, reads as empty.

### Hidden folders and lock files

| Name | Written by | Leave alone, or safe to delete when |
|---|---|---|
| `.<folder>.cutpoint-resume/` | `clips`, `extend` after a failed or interrupted export | Finished clips for the next run; not a clips folder. Leave it alone. |
| `.<folder>.cutpoint-tmp/` | `clips --force`, `extend` | The new clips, swapped in only when every clip succeeded. The next `clips`, `extend` or `assemble` puts it back or removes it. |
| `.<folder>.cutpoint-bak/` | `clips --force`, `extend` while swapping | The old clips. The next `clips`, `extend` or `assemble` puts it back or removes it. |
| `.<folder>.cutpoint-lock` | `clips`, `extend`, `assemble` on their output folder | Delete only when no run is active. |
| `.<folder>.cutpoint-lock.*.takeover` | a run that took over the lock of a killed run | Delete only when no run is active. |
| `.cutpoint-written.json` | the commands that write a final, its `.srt` and timelines in a project | Lists those files with size and time; `--out` into another folder adds none. |
| `.cutpoint-written.unreadable.json` (`-2`, `-3`, ...) | the next write after a damaged record | A damaged record kept aside. Cutpoint never deletes it; `360 qa` stops in a folder that holds one. |
| `.prune.cutpoint-lock` | `cache` in the cache folder | One prune at a time; a second gets `folder_busy`. |
| `.analysis.run.cutpoint-lock` | the commands that write `progress.json` | Delete only when no run is active. |
| `.assemble-tmp-<id>/` | `assemble <project>`, `edit --no-keep-clips` | Temporary clips, removed when the run ends. Do not edit them. |

## Workspace endpoints

These are local endpoints of the `cutpoint ui` workspace on 127.0.0.1, an interface for its page,
stable only as far as this section documents them. Paths start with `/api`; `<id>` is a project.

| Method and path | What it does | Body / returns | Errors |
|---|---|---|---|
| `POST /api/pick` | Open a file or folder dialog. | | |
| `GET`, `PUT /api/settings` | Read or save the workspace settings. | Returns the projects folder, the vision default, `compress_peaks`, `compress_peaks_set`, `color`. | 400 bad value or no known key; 409 `CUTPOINT_PROJECTS_DIR` set, a job runs while the folder moves, or a refused value; 500 save failed |
| `GET /api/projects` | List projects. | A damaged project has `damaged` (`files`, `text`). | |
| `GET /api/projects/<id>` | The project view. | `gaming`, `preset_problem`, `preset_taken`, `analyze_options`, `ranking_key`, `ranking_undo`. | |
| `GET /api/projects/<id>/sources` | Sources and proxy state (polled every 2 s while proxies build). | | |
| `GET /api/projects/<id>/sources/<sid>/envelope` | The sound envelope. | `peaks` per 0.05 s, 0 to 1, at most 6000. | 202 `{"pending": true}` while decoding; 404 unknown source |
| `GET /api/projects/<id>/status` | Polled while another run holds the project. | `busy`, `highlights_version`, `pano`. | |
| `GET /api/projects/<id>/events` | The events of `events.json`, without the model's descriptions. | | |
| `POST /api/projects/<id>/jobs` | Start a job (analyze, clips, assemble, `extend`, `edit`, ...). | Analyze: `model`, `language`, `max_candidates`, `must_include_crash`, `no_scenes`, `recover`, `skip`, `context`, `vision`. | 400 bad value, `color` with `lut`, `fade_dur` with Cut; 404 unknown project; 409 busy or partly deleted |
| `GET /api/jobs` | Running and finished jobs. | `progress`, status, the first 20 `warnings` and `warnings_more`. | |
| `GET /api/projects/<id>/delete-plan` | What a delete would remove and keep. | `name`, `size`, `files`, `deleted`, `kept`, `damaged`, `partly_deleted`, counts. | |
| `DELETE /api/projects/<id>` | Delete the project (`{"permanent": true}` for the second ask). | `deleted`, `kept`, `partly_deleted`, `kept_names`, `marker`. | 409 while a job, render or chat turn runs; 409 `no_trash` |
| `GET /api/projects/<id>/assistant` | The AI Chat state. | `consent` (`needed`, `key`, `host`, `missing_key`, `missing_kind`). | |
| `POST .../assistant/turns` | Start a chat turn. | Takes the edge settings of `.../edges`. | 400 bad setting; 409 while consent is needed |
| `GET .../assistant/turns/<turn>?after=<n>` | The turn's events from `n`. | | 404 unknown turn |
| `POST .../assistant/turns/<turn>/cancel` | Cancel a turn. | | 404 unknown turn |
| `POST .../assistant/proposals/<proposal>/applied` | Record a proposal the page applied. | `color`, `output`, edge settings; `rebased` when planned again. | 404 unknown proposal; 409 `base_key` no longer matches, or a range, length, tighten or snap op under other settings |
| `DELETE .../assistant/chat` | Clear the chat. | | |
| `GET .../assistant/history` | The applied changes. | | |
| `POST .../assistant/history/<change>/revert` | Propose a revert; writes nothing. | A `revert-<change>` proposal with a `base_key`. | 409 other sequence or no key |
| `POST /api/projects/<id>/edges` | The edge settings the chat plans with. | `smart_tail`, `speech_aware`, `event_tails`, `event_window`, `tail_min`, `tail_max`, `speech_max_*`, `extend_*`. | 400 bad value |
| `POST /api/assistant/consent` | Record consent for the `key` of `consent`. | | 409 provider changed, or local; 500 save failed |
| `POST .../assistant/frames-consent` | Consent to send frames. | | 409 provider changed, local, or no chat consent |
| `POST /api/assistant/key`, `.../key/clear` | Save or clear a provider key (`provider`, `key`). | `keys`, `key_hosts`; never a key. | |
| `GET /api/assistant/models?provider=` | The provider's models (`&refresh=1`). | `state`, `models` (`id`, `name`), `message`. | 400 unknown provider; 409 the provider's error |
| `POST .../ranking/preview` | Preview a ranking (`{style}`); writes nothing. | `ready` with `base`, `from`, `top`, `before`, counts, `suggested_top`, `notes`. | 400 `auto` or unknown style; 409 `folder_busy`, `needs_analyze` |
| `POST .../ranking/apply` | Save the ranking (`{style, base}`). | | As preview, and 409 `stale` |
| `POST .../ranking/undo` | Swap back the ranking (`{base}`). | `action`. | 409 `stale`, `folder_busy` |

A 360 project or one without an analysis gets 409 with no `code` from the ranking endpoints. A
partly deleted project answers 409 to every request but Delete.

<details>
<summary>Details: job fields and chat events</summary>

- `GET /api/projects/<id>` `analyze_options` has `must_include_crash_default` (`null` for 360).
  `ranking_undo` is set while `highlights.json` keeps the seal (`settings.rerank_undo`) and the
  backup matches.
- The clips job takes `crop`, `size`, `audio_fade`, `color`, `color_strength` (0-1) and
  `compress_peaks`; the assemble job takes `fade_dur` and `audio_fade`.
- A job's status can be `cancelling`. A delete whose marker failed answers `"marker": "failed"`
  with `marker_reason` and `marker_reason_short`.
- Chat turn events: `frames_consent` (`id`, `key`, `host`); `tool` events `view_moment` (`id`,
  `frames`, `cached`, `error`) and `find_words` (`query`, `found`, `hits`).
- `look_for` events: `query`, `found`, `new`, `weak`, `unconfirmed`, `possible` (`id`, `source`,
  `start`, `end`, `label`, `confidence`), `error` and `reason`.
- `best_talk` events: `theme`, `found`, `compared`. A running turn has `progress` (`tool`, `step`,
  `done`, `total`, `found`), else null.
- A `proposal` event can carry `talk` (`theme`, `themes`, `picks`), `color`, `output` (with
  `timing_after` and `length_before`) and `moments`.
- `models?provider=` takes `ollama`, `anthropic`, `openai`, `xai` or `custom`; `state` is `ok`,
  `key_needed`, `consent_needed`, `unsupported` or `error`.
- `ranking/preview` returns `new_ids_count` and `dropped_count`, or `ready: false` with `missing`,
  `can_analyze` and `message`.

</details>
