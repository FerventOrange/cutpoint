# Configuration

Cutpoint needs no configuration for a first run. Everything below is optional.

## Data folder: CUTPOINT_HOME

`cutpoint paths` prints the resolved locations. The default root is `%LOCALAPPDATA%\cutpoint`
on Windows and `~/.local/share/cutpoint` (or `$XDG_DATA_HOME/cutpoint`) elsewhere. Set the
`CUTPOINT_HOME` environment variable to change it.

```text
CUTPOINT_HOME/
  config.json      settings (optional)
  cache/           per-source analysis cache; safe to delete
  models/          PANNs, CLIP, detector, aesthetic head, Silero VAD
  tools/           CLIProxyAPI binary (subscription models of the Models tab)
  stage/           local copies made by `cutpoint stage`; disposable
  styles/          your styles (`cutpoint style`; JSON, editable)
  presets/         HUD presets written by region discovery
  profiles/        activity profiles: discovered by `analyze`, `edit`, `profile` or `crashes`, or made with `cutpoint profile create` (JSON)
  projects/        project folders, unless `projects_dir` says otherwise
  sdk/insta360/    optional: your own Insta360 Media SDK (see docs/insta360-sdk.md)
  360-stitched/    optional: SDK stitch output (large)
  360-studio/      optional: Insta360 Studio equirect exports
  cliproxy/        `cutpoint proxy` state: auths/ (working files while it runs), run/,
                   keys.json, credential-recovery.enc; private to your user
```

`tools/cliproxy/` holds the CLIProxyAPI build `cutpoint proxy` downloads.

Folders are created when a command needs them.

## Environment variables

All optional.

| Variable | Purpose |
|---|---|
| `CUTPOINT_HOME` | Data root |
| `CUTPOINT_CONFIG` | Alternative path to `config.json` |
| `CUTPOINT_CACHE_DIR` | Cache location |
| `CUTPOINT_MODELS_DIR`, `CUTPOINT_TOOLS_DIR` | Model weights; the tested ffmpeg build and the CLIProxyAPI binary |
| `CUTPOINT_PROJECTS_DIR` | Projects folder (overrides `projects_dir`) |
| `CUTPOINT_STAGE_DIR` | Folder for `cutpoint stage` copies (overrides `stage_dir`) |
| `CUTPOINT_STYLES_DIR` | Your styles (see [Custom styles](#custom-styles)) |
| `CUTPOINT_FFMPEG`, `CUTPOINT_FFPROBE` | Full paths to ffmpeg and ffprobe, used instead of the tested build (see [ffmpeg lookup](getting-started.md#ffmpeg-lookup)) |
| `CUTPOINT_VIDEO_ENCODER` | Video encoder for exported clips, assembled videos and rendered 360 clips: `auto` (default), `nvenc`, `amf`, `vaapi` or `cpu`. Overrides `video_encoder` |
| `CUTPOINT_EXPORT_WORKERS` | Clips `clips` and `edit` export at once: `auto` (default) or a number from 1 to 3. Overrides `export_workers` |
| `CUTPOINT_VIDEO_DECODER` | `cpu` decodes every video on the CPU instead of NVDEC or VAAPI (analysis, HUD OCR, 360, UI proxies); unset or any other value detects the GPU decoder as usual (see [GPU troubleshooting](troubleshooting/ffmpeg-gpu.md#which-video-encoder-is-used-and-why-not-the-gpu)) |
| `CUTPOINT_ANALYZE_OVERLAP` | `0` turns off the background HUD OCR of `analyze` (on by default where it applies; see [analysis steps](commands.md#analysis-steps)). An escape hatch: the output is the same either way |
| `CUTPOINT_ANALYZE_SCENE_OVERLAP` | Opt-in: `1` detects the scene cuts of each source in `analyze` while Whisper transcribes it, instead of after. Helps on long sources where both take about as long (long talks, screen recordings). Same output either way, apart from `timings` (see [analysis steps](commands.md#analysis-steps)) |
| `CUTPOINT_SCENE_DECODE` | How the full scene detection pass of `analyze` decodes a source. `auto` (default, also any other value) splits it between NVDEC and the CPU, which decode the two parts of the source at once (about 1/3 faster), when an NVIDIA GPU decodes it, it is 8-bit 4:2:0 H.264 (the CPU decodes HEVC too slowly to help) in MP4, MOV, M4V or MKV whose video starts with the file, 2 to 30 minutes long, the machine has at least 6 logical CPUs (2 are left free) and nothing else uses the CPU then: no background HUD OCR read and no Whisper on the CPU (with `CUTPOINT_ANALYZE_SCENE_OVERLAP=1`); otherwise one decode, as before. `gpu`: always one decode (on the GPU decoder when there is one), as before this option. `cpu`: one decode on the CPU. `hybrid`: split whenever NVDEC decodes the source (a whole source of up to 30 minutes without read errors), also when it is short, not H.264 or the CPU is busy (for measuring; only MP4, MOV, M4V or MKV: other containers decode in one pass). The scene cuts match those of one decode, apart from a rare cut where the frames the CPU and NVDEC decode differ slightly; if a part of the split fails, a WARNING says so and the source decodes in one pass |
| `CUTPOINT_SOUND_FILES` | On by default: `analyze` first saves each recording's sound tracks, one WAV per track on the recording's clock, in its cache folder (`sound/`, about 1.4 GB per hour of a 48 kHz stereo track, kept after the analysis), and reads its analysis audio, the audio events' tracks, short sound windows and the track comparison from them. The clip exports of `clips` and `extend` (so `edit` and `assemble <project>`) read a flat clip's sound from them too, with the same mix, fades and peak compression: one ffmpeg run per clip, and a clip where the files have no sound gets its silent track at once, without a `sound_unconfirmed` warning; a clip that ends in a pause of a track's sound (no packets there), or after the end of its sound, also of its only track, keeps silence to its end instead of ending its sound there: its audio is as long as its picture, its fade-out at the clip's end (the sound stops as abruptly as in the recording). With `--compress-peaks`, the loudness that sets such a clip's compression is measured from the same samples, placed, padded and summed the same way, so what is measured is what is exported, without reading the recording; a clip where the files have no sound is not measured (it counts as silent). A recording without sound files that count (not analysed yet, removed by the cache limit, or out of date) gets them first: before it plans, measures or encodes anything, the export makes them as `analyze` does (an INFO line `Reading the sound of <name> for its sound files (once)`, then the progress lines `analyze` shows; in `edit` the `detail` of its `clips` step says `reading the sound of <name>: N%`), once per recording, and later exports and analyses use them. A recording whose files cannot be made (too little free space, a read-only cache, sound PyAV cannot read) gets one WARNING saying why and that its sound is read from the recording; files removed between the check and the export or the measurement (with an INFO line) are read from the recording's own sound too, for the export and for that measurement. A 360 clip's export makes them the same way (for the recording its sound is read from: the `.lrv`, else the `_00_` `.insv`; `extend` of a clip exported by a version whose manifest names the `.insv` of a recording with a `.lrv` makes them for that `.insv`, which the render does not read) and reads them with the same audio graph as a flat clip when they are usable, else the recording's own sound; its `--compress-peaks` loudness is measured as its render reads its sound: from the files over the same span, else from the recording. A recording without audio has nothing to make. `0` turns that off: ffmpeg reads the sound, as before, and the exports run the same ffmpeg commands as before. A recording whose sound files cannot be made or used (a track whose sound changes its sample rate or channel layout, a track of more than two channels whose file names no speakers, too little free space) is read with ffmpeg either way, an INFO or WARNING line says why, once per recording and run; one with a track that did not decode cleanly is read with ffmpeg by the analysis, the previews, the waveform and a 360 clip's export, while a flat clip's export takes its sound from the files when they list every packet that failed (see the known limits), with a `sound_damaged` warning for a clip whose sound is damaged. Sound files that are out of date (a file of them missing or of the wrong size, files made by another version of Cutpoint or from another copy of the recording, such as its repaired stream copy, than the one read now) are made again by the next `analyze` or clip export; a preview, which makes none, reads the recording until then. Making the files reads only the sound of an MP4 or MOV recording, and its first and last group of pictures: the picture's timing comes from the file's index. Other containers such as MKV and TS, and an MP4 or MOV whose index cannot stand for its packets (fragmented, an edit list that leaves pictures out, cut short, a gap of over 10 s in its timestamps, a cover-art picture, no picture at all, or a first and last group of pictures together over the larger of 64 MB and 5 % of the file), are read whole once, so the first analysis of a large MKV or TS recording takes about as long as reading the file. The saving is on large files and slow or network drives; on a fast local disk making the files of an MP4 is not quicker (the file is opened twice). When the switch is on, cached analysis audio made by ffmpeg is made once more, with its transcript. The analysis audio and the audio events' track WAVs made from the files have the same samples and length as ffmpeg's extraction (except after a join of a recording read through its repaired stream copy, where the sound is put on its timestamps, up to 20 ms from ffmpeg's): checked against ffmpeg's filter chain on Linux, Windows and ARM, and against the ffmpeg program where it decodes the track as the sound files have it (see the limits below for ffmpeg 6; as ffmpeg does, a track whose sound starts up to 1 ms before or after the recording's start is put at its start; on ARM, a single track that is not AAC, or an AAC track with a short first frame or whose timestamps jump, can still differ from the ffmpeg program by one step of 16-bit on rare rounding ties); analysis audio an earlier version made from the files is made once more, with its transcript (that of a recording read through a repaired stream copy, made from sound files before #2185, without it: see the known limits). Known limits: the files stay in the cache (about 1.4 GB per hour per stereo track, 4.1 GB for 5.1); they are made only when the drive has room for them (4 bytes per sample and channel, times 1.05: about 1.45 GB per hour of a 48 kHz stereo track) plus a reserve for the rest of the analysis (632 kB per second of the recording, about 2.3 GB per hour, plus 1 GB); sound files that cannot be used for a recording (a track whose sound changes its rate or layout, a start or timestamp jump ffmpeg places differently) are kept too, though nothing reads them, so its next analysis does not decode it again; a recording that falls back to ffmpeg is decoded twice (once for the files); the analysis audio of an MP4 can end up to about 32 ms earlier than ffmpeg's (ffmpeg 6 keeps the end padding of an AAC track, also inside a mix where that track ends before another one, and decodes the AAC priming of an MKV, which puts its sound 0.33 ms later than the files do; ffmpeg 9 does neither); the short sound windows and the track comparison read from the files differ from ffmpeg's reads in their first samples and in a few samples elsewhere; on recordings with many timestamp corrections (seen on ShadowPlay files) it can differ from ffmpeg's locally by up to about 15 ms around a correction while the whole file lines up; an MP4 or MOV whose picture timestamps are out of order outside its first and last group of pictures (not valid H.264 or HEVC) can get a picture end in its timing map that differs from reading the whole file, and so can the length in the sound files' sidecar; the track WAVs are the same |
| `CUTPOINT_STALL_TIMEOUT` | Seconds a clip export's ffmpeg, or one of `assemble`'s own ffmpeg runs (a join, a piece of a fade, the loudness pass, the loudness measurements), may show no CPU or disk activity before it is stopped and run once more (default 120; see [clips](commands.md#clips) and [assemble](commands.md#assemble)). The loudness measurements of `clips --compress-peaks` use the same window and are run once more after a stall. A source or clips folder on a network share or a disk that sleeps can block a read that long; set more (e.g. 600) to wait longer. `0` turns the check off, and the time limit of 20 times the length of what a run writes with it. An escape hatch |
| `CUTPOINT_FADE_COPY` | `0` re-encodes the whole video of `assemble --transition fade` instead of stream-copying between the fades (see [assemble](commands.md#assemble)). An escape hatch: the same number of frames at the same times, the same audio and the same timelines either way |
| `CUTPOINT_PANNS_URL` | URL for the PANNs checkpoint, tried before the built-in mirrors (see [models troubleshooting](troubleshooting/models.md#cutpoint-setup-fails-or-is-incomplete)) |
| `CUTPOINT_VISION_MODEL` | Ollama vision model for the features in the [Ollama list](getting-started.md#optional-ollama-for-frame-rating-and-ai-chat) (default `qwen3.5:9b`; `qwen3-vl:8b`, the earlier default, still works); the AI Chat falls back to it when `qwen3.5:9b` is not pulled |
| `CUTPOINT_INSTA360_SDK` | Full path to the SDK's `MediaSDKTest` executable (overrides `pano.sdk_exe`) |
| `OLLAMA_HOST` | Ollama URL; overrides `ollama_url` (a bare `host:port` gets `http://`) |
| `CUTPOINT_CLIPROXY_PORT` | Loopback port of the [`cutpoint proxy`](commands.md#proxy) daemon (default 18317, or the port saved at the last start) |
| `CUTPOINT_CLIPROXY_BINARY` | CLIProxyAPI executable for `cutpoint proxy` to run instead of the pinned build it downloads; not hash-checked, so each start logs a WARNING naming it |
| `CUTPOINT_PROGRESS` | `1` adds `PROGRESS {...}` lines per step on stderr (see [progress output](commands.md#progress-output)) |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `XAI_API_KEY`, `CUTPOINT_ASSISTANT_API_KEY` | API keys of the hosted models in `cutpoint ui`, each sent only to its own host (see [assistant](#assistant)) |

## config.json

Put `config.json` in `CUTPOINT_HOME` (or point `CUTPOINT_CONFIG` at it). Copy
[`config.example.json`](../config.example.json) and keep only the keys you need. Keys starting
with `_` are ignored.

```json
{
  "projects_dir": "D:\\Videos\\cutpoint-projects",
  "source_remap": {
    "D:\\Videos": "E:\\Videos-backup"
  },
  "source_remap_exclude": ["*unverified*"],
  "stage_dir": "C:\\Cutpoint\\stage",
  "player_tags": ["YourGameName"],
  "ollama_url": "http://127.0.0.1:11434",
  "video_encoder": "auto",
  "export_workers": "auto",
  "memory_guard": 2,
  "visual_index": false,
  "ocr_det_skip": false,
  "hud_map": true,
  "vision_detect_all": false,
  "compress_peaks": "off",
  "color": "off",
  "analysis": {"skip": []},
  "assistant": {"provider": "ollama", "model": "", "context_tokens": 50000}
}
```

JSON needs doubled backslashes in Windows paths, or use forward slashes.

### projects_dir

Where project folders live. Default `<CUTPOINT_HOME>\projects`. A project argument that is a bare
name (`my-edit`) or starts with `projects/` is placed here. That applies to `analyze --out`,
`clips <project>`, `events <project>`, and, with a `projects/` prefix, to `clips --out`,
`clips --segments`, `assemble <clips_dir>` and `assemble --out`. Absolute paths, and relative
paths that exist in the current folder, are used as given. The UI's Settings (gear) dialog writes
this key.

### source_remap and source_remap_exclude

`{"old prefix": "new prefix"}`. A source under an old prefix is read from the new prefix when
the file exists there. Use it when footage moves to another drive or you work from a backup
copy. Projects keep the original paths in their records, so nothing has to be re-analysed;
only reads are redirected. `analyze` also accepts an input whose original path is gone when
the remap maps it to an existing location, and still records the original spelling. The analysis cache key uses the canonical (original) path, size and
modification time, so a copy that preserves the modification time keeps its cache.
`source_remap_exclude` is a list of file-name or path globs (a single string is rejected) that are never remapped (for example a
copy you have not verified).

Projects analyzed with a remap by cutpoint 0.1.0 recorded the copy paths. Run `analyze` again to
record the original paths, then run `crashes` and `events` again: their existing results still
name sources by the copy path, so event boosts and crash must-includes stop matching until
they are regenerated.

On Windows, a prefix on a mapped network drive matches in either form: `Z:\Footage` and
`\\server\share\Footage` are the same folder, also while `Z:` is disconnected. Projects name
sources on a mapped drive in UNC form (`settings.inputs` keeps your spelling).

A key spelled the Windows way (`D:\Videos`) also works on Linux and macOS: it matches
Windows-style sources case-insensitively with either slash (drive-letter forms), for example
`D:\Videos` -> `/mnt/d/Videos`. A network path (`\\server\share\...`) must be written with
backslashes in both the key and the source (in JSON, `"\\\\server\\share"`).

Prefix and key matching is case-sensitive on Linux (`source_remap` prefixes, `stage` keys), except
for Windows-form `source_remap` keys and the `stage` keys of Windows-form sources (above; when
reading a staged copy, case below the `source_remap` prefix must match the staged file, and files
there that differ only in case are staged separately), and case-insensitive on Windows.

### stage_dir

Local folder for `cutpoint stage` copies. Default `<CUTPOINT_HOME>\stage`.

### player_tags

Your in-game name(s) for game-HUD OCR in `cutpoint events`, so kills and deaths are attributed
to you. Matching is fuzzy (OCR variants, tight for short tags; see
[game streams](workflows/game-streams.md)) and ignores `_ . -` and spaces. `--player NAME` on `cutpoint events`, `analyze` and `edit`
overrides it per run. Default: none.

### ollama_url

Ollama base URL, used by every feature that runs on Ollama (see the
[list](getting-started.md#optional-ollama-for-frame-rating-and-ai-chat)). `events` also uses it to build crash profiles, and the
[memory guard](#memory_guard) to unload Ollama's models when a model does not fit. `OLLAMA_HOST`
overrides it. Default `http://127.0.0.1:11434` (not `localhost`, which can hang on some Windows machines;
see [troubleshooting](troubleshooting/models.md)).

### vision

`true`, `false`, or no key (the default). It is the per-moment frame rating only: with no key or `false` it is off. The footage check of `--style auto` and the other vision uses follow [`vision_detect`](#vision_detect), not this key. With `true`, `analyze` and `edit` rate the default edit and the moments below its cut with the
configured vision model
([getting started](getting-started.md#optional-ollama-for-frame-rating-and-ai-chat)) unless
`--no-vision` is given; with `false` or no key, only `--vision` turns it on for one run. The UI's
Models tab writes `true` when you tick "Rate frames with vision model" and removes the key when you untick it, and
every analysis the UI starts ("Analyze footage" or "Analyze again") passes its value at that
moment as `--vision` or `--no-vision` (neither when there is no key); "Look closer with vision during the analysis" in the Analyze dialog changes it for one run. Other values are rejected.
A rating covers a moment's frames and, except for `action-cam`, the speech in it (the Vision
consent already covers these transcript excerpts). `true` also makes a missing consent of the
footage check a `vision_consent_needed` warning.

### vision_detect

`true`, `false`, or no key (the default: on). The detection's vision: the footage check of
`--style auto` and `cutpoint detect` (unsure footage and camera footage without telemetry go to
the vision model), the gameplay HUD map and its top-up, the gameplay feed labels and the overlay
reads of `events --layers overlay`. With `false`, as
[`--no-vision-detect`](commands.md#analyze) on every run (also `events` and the re-analyses
of `rerank --analyze` and `crashes --reanalyze`, whatever the project recorded), none of these
sends new frames to a vision model (OCR and pixel rules instead), and `--vision-detect-all` asked for only here is off
too; `--vision-detect` turns it on for one run. With `true`, a missing consent of the footage
check is a `vision_consent_needed` warning. To send no frames for the analysis at all, set
`false` and leave [`vision`](#vision) off. Not covered by either key: the VLM layer of `events`,
and activity profile discovery (`analyze`, `edit`, `events`, `crashes`, `profile`), which still
asks a local Ollama model to describe a few frames when no library profile matches, and without
one uses the nearest library profile, the best CLIP activity term or the `generic` profile. The
Models tab of `cutpoint ui` writes `false` when you untick "Recognize footage with vision model"
and removes the key when you tick it; every analysis the UI starts passes `--no-vision-detect`
or `--vision-detect` while the key is set. A project analysed with the detection's vision off
keeps it off in its re-analyses and in `events` even with `true`. Up to 0.7 this was part of
`"vision": false`, which now turns off only the rating; to keep sending no frames, set
`"vision_detect": false`. Other values are rejected.

### visual_index

`true` or `false` (default). With `true`, `analyze` and `edit` also write the CLIP frame
embeddings (about one per second) that the AI Chat's visual search (`look_for`) reads, for
`gaming`, `funny` and `commentary` footage too, unless `--no-visual-index` is given; `action`,
`sport` and `action-cam` footage always has them. With `false` or no key, only
`--visual-index` turns it on for one run. It changes no ranking, costs GPU time in the
`keyframes` step (see [analysis time](commands.md#typical-cost)) and needs the `events` extra, its
model files and a CUDA GPU. Without a CUDA GPU the same footage gets the light frame index instead (see the `keyframes` step in [commands](commands.md#analyze)). Sources with telemetry: the crashes step also reads them, so
`crashes.json` can differ; the ranking does not. Also set in `cutpoint ui` Settings > Analysis.
Other values are rejected.

### ui_labels

`true` or `false` (default). With `true`, each "Export clips" of the sequence in `cutpoint ui`
saves your choices on that project as labels for Cutpoint's own ranking tests, in the project's
`ui/labels.json` (see [other files](reference.md#other-files)):

- The moments you exported are keeps.
- The moments that left the sequence are skips, however they left (a removal, Undo, Clear, an
  applied proposal or auto-fill), unless they are back in it at the export.
- A moment that the model of an AI Chat proposal you discarded (its Discard button) would have
  added is a skip, unless you added it to the sequence before the export. The moments code added
  to that proposal to fill it give no label. A proposal you did not discard (one a newer proposal
  replaced, one you left alone, or one Clear chat removed) gives no label.
- A moment you never had in the sequence and no discarded proposal offered gives no label.
- A clip you moved yourself, by drag, a row's arrows or Alt+arrow keys, gives "this before that"
  pairs with the neighbours that move put it beside, if they are still next to it at the export.
  A clip that comes between them later (a proposal, auto-fill, an add) ends that pair and gives
  none. Sort, an applied proposal, auto-fill, Undo, Redo and reorders saved with this setting off
  give no pairs; saved without a move of yours, they also drop those of earlier moves. Each
  export starts afresh: a move saved while an export runs counts at the next one.

Nothing is uploaded or sent to a model, and the file goes when the project is deleted. With
`false`, no labels are saved, no choices are tracked, and a Discard sends nothing. Set in
`cutpoint ui` Settings > Labels. Other values are rejected.

### ocr_det_skip

`true` or `false` (default). With `true`, the HUD text reading (OCR) of gameplay in `analyze`,
`edit` and `events` skips the text detection of a HUD region that has not changed since the
last time detection ran there, and keeps that result. This makes the read faster on footage with
a still HUD; on two test clips it saved a third and a tenth of the detection calls and lost no
event. `--no-ocr-det-skip` turns it off for one run; with `false` or no key, only
`--ocr-det-skip` turns it on. A read with it is cached apart from one without it, so switching
reads the footage again once. `events` without the flag uses the setting the analysis used
(`settings.ocr_det_skip` in `highlights.json`; no entry means off, older projects too), not
this key; this key applies there only when no analysis is recorded. Other values are rejected.

### hud_map

`true` (default) or `false`. The vision HUD map of gameplay HUD discovery in `analyze`, `edit`
and `events` (see [game streams](workflows/game-streams.md)):

- With `true` or no key, a game's first discovery asks the vision model to point at the HUD
  regions, and a discovered preset without a map is topped up once. Its webcam box is what the
  menu check reads beside a webcam.
- With `false`, neither runs: no map call, no top-up, no `hud_map_tried.json` entry, and no new
  preset gets a webcam box.
- `--no-hud-map` / `--hud-map` set it for one run.
- An analysis with it off records `settings.hud_map_off` in `highlights.json`; `events` and
  the re-analyses of `rerank --analyze` then keep it off. Without that entry (older projects
  too) they follow this key.
- Not affected: the feed labels, their re-discovery and the footage check.
- With it off, regions a map found earlier stay in the preset and are read, until the preset
  is discovered again (a label update, stale feed parts, or a geometry update of footage that
  is not 16:9); the old file is kept beside the new one.
- [`vision_detect`](#vision_detect) `false` keeps it off whatever this key says.
- Other values are rejected.

### vision_detect_all

`true` or `false` (default). With `true`, `--style auto` (`analyze`, `edit`) and `detect` show
every source to the vision model, not only the unsure ones, as
[`--vision-detect-all`](commands.md#detect) does. It settles unsure sources and changes a sure
one only when it is gameplay in which the vision answer and the read HUD text both see no game
(then Action, General or, long and mostly spoken, Talk); never on the vision answer alone. It costs about one
vision call per source. `--no-vision-detect-all` turns it off for one run; with `false` or no
key, only `--vision-detect-all` turns it on. `--no-vision-detect` or `"vision_detect": false`
turns it off too. The Analysis options of `cutpoint ui` start from it before a project's first Auto
analysis. Other values are rejected.

### vision_assistant

The model that rates frames and describes the windows of the `events` VLM layer, chosen
independently of the chat model. The same keys as
[`assistant`](#assistant) (`provider`, `model`, `url`, `consent`), but `provider` is `ollama`
(default), an API (`anthropic`, `openai` or `xai`, with your API key from the environment or the
keyring, as for the assistant; analyses started in `cutpoint ui` read it from the keyring only,
which the Vision role's key field in the Models tab sets) or a subscription (`claude-code`,
`codex` or `antigravity`). With `ollama`, `model` and `url` are the Ollama model and URL
(`--ollama-model`, `CUTPOINT_VISION_MODEL` and `--ollama-url` still win); an Ollama URL on
another machine (not `localhost` or a loopback address) or on the Cutpoint proxy's port is
hosted and needs the Vision consent
below, else vision is skipped with a WARNING. With an API provider, choose a `model`
that accepts images; each request sends frames and the words said in the moment, and is billed to your API key. Subscription
providers use only their official host; a `url` for them is rejected. An API provider may have a
`url` (an OpenAI-compatible or self-hosted server); one on this machine (`localhost` or a
loopback address) needs no Vision consent, because nothing leaves it, except on the port of the
[`cutpoint proxy`](commands.md#proxy) (the running proxy's port, else `CUTPOINT_CLIPROXY_PORT`,
the port saved at its last start, or 18317), which forwards to hosted models.
The Models tab fetches the catalog from this configured Ollama URL, including custom servers.
Without this section the frame rater uses Ollama. The Models tab of `cutpoint ui` writes it.
Catalogs and frames go to a hosted provider only after you allow it there
(`vision_assistant.consent`, via "Allow vision requests"); choosing or saving a model never
grants it. Once allowed, the provider receives video frames, transcript excerpts and
times, with "source 1", "source 2" ... instead of file names (a vision model on this machine
gets the file names), and detected on-screen text (such as player names) and telemetry (for frame ratings, the
`events` window descriptions and the footage check of `--style auto` and `cutpoint detect`, a few frames of an unsure source or of camera footage without telemetry), never the video file. The AI Chat assistant gets other data
(analysis results and whole transcripts; frames only when you allow them for a project), so this
consent is separate from the assistant's: agreeing to one never covers the other. Entries are `vision-v2:<provider>@<host>` (for example
`vision-v2:codex@chatgpt.com`, or `vision-v2:ollama@192.168.1.5:11434`: the host has its port
when that is not the scheme's default); an entry without the `vision-v2:` prefix, saved by an earlier
version under a narrower description, no longer counts, and the Models tab asks again.
**Use at your own risk** when selecting a hosted provider.
An explicit `--ollama-url` and/or `--ollama-model` on `analyze` or `edit` wins over a hosted provider here (VLM layer of events, feed labels, `analyze --vision`, the footage check of `--style auto` and `cutpoint detect`): that run uses the Ollama, with the usual default for a flag left out, and sends nothing to the hosted model; an Ollama on another machine needs this Vision consent, else the step is skipped with `vision_consent_needed`. Without the flags the provider is used, and ratings
from hosted providers have no logprob-based score. Activity detection for `profile`, `crashes` and the crash step of
`analyze` always uses Ollama, independently of this selection; an Ollama on another machine
needs this Vision consent for its URL there too, else the profile falls back without the model.

### compress_peaks

`off` (default), `light` or `strong`: the [peak compression](commands.md#peak-compression)
that `clips`, `assemble` and `edit` use when `--compress-peaks` is not given (`light` and
`strong` include a makeup gain that keeps the overall loudness, at most 6 and 10 dB). Other
values are rejected. `cutpoint ui` starts its "Compress Audio Peaks" slider on this value (Light when the key is unset) and passes the choice
to its exports and assemblies; it does not change the key.

### color

`off` (default), `auto` or `underwater`: the [automatic color correction](commands.md#clips)
that `clips` and `edit` use when `--color` is not given. It never applies to `gaming` footage
(only an explicit `--color` grades it) nor to a run with `--lut`. Other values are rejected.
`cutpoint ui` starts its "Color" slider on the choice you saved for the project, else on this
value (Off when the key is unset), and always at Off for gaming projects. It passes the choice to
its exports and presets; it does not change the key.

### analysis

`{"skip": [...]}`. Analysis steps that `analyze` and `edit` leave out by default: any of
`reactions`, `keyframes`, `crashes` and `dialogue`. `--skip` on the command overrides it for one run.
Default: none. Other step names are rejected.

### video_encoder

`auto` (default), `nvenc`, `amf`, `vaapi` or `cpu` (libx264). `CUTPOINT_VIDEO_ENCODER` overrides it. `auto` really encodes a short test clip with each candidate (NVENC, then AMF on Windows or VAAPI and AMF on Linux; on Linux every `/dev/dri/renderD*` node is tried) and uses the first one that works, else libx264. A named GPU encoder that does not work is an error, not a silent fallback (the error suggests `cpu`). With `auto`, a GPU encode that fails on real footage is redone once on the CPU with a WARNING, and the rest of the run uses the CPU. `cutpoint capabilities` shows what works on this machine.

### export_workers

How many clips `clips` and `edit` export at once. `auto` (default) exports 2 at a time with a GPU encoder (`video_encoder`), which otherwise sits mostly idle on short clips, and 1 with libx264, which already uses every core. A number sets it; values are clamped to 1-3, as consumer NVIDIA cards allow only a few NVENC sessions at once. `CUTPOINT_EXPORT_WORKERS` overrides it. A run with a 360 clip exports one clip at a time.

The clips, their names and manifest.json are the same as with 1, and the per-clip log lines come in clip order; warnings from an export are logged when they happen. 

Failure handling: the first failure or Ctrl+C stops every export in progress and removes its partial file. With `video_encoder` `auto`, when a GPU encode fails and is redone on the CPU, a clip after it that was already encoding on the GPU at that moment keeps its GPU encode; clips that start later, during the redo too, are encoded on the CPU (with 1, every clip after the failed one is encoded on the CPU). It has the same frames and length; only the encoder differs. When NVENC has no free encode session (consumer NVIDIA drivers limit them, and ShadowPlay or OBS may hold one), the clip is not redone on the CPU: the rest of the run exports one clip at a time (one INFO line, "NVENC has no free encode session; exporting one clip at a time") and the clip is encoded on the GPU again once it runs alone; only if that fails too is it redone on the CPU as above.

### cache_max_size

A size cap for the cache folder, such as `"50GB"` or `"500MB"` (`KB`, `MB`, `GB` or `TB`, any
case, a space allowed, decimal units as `cutpoint paths` shows the cache size; a bare number such
as `50` is GB). No key (the default): no cap, the cache grows until you clean it with
[`cutpoint cache`](commands.md#cache). With a cap, every successful `analyze`, `edit`, `events`
and `360 analyze` ends with the pass of `cutpoint cache --max-size` (see
[Size cap](commands.md#size-cap)): it removes source cache folders, least recently used first,
until the cache folder holds the cap or less. Before any folder, it removes the sound files (`sound/`, see `CUTPOINT_SOUND_FILES`) of folders not in use, project folders included, least recently used first; the next `analyze` or clip export of that source makes them again. It never removes the folders of projects in the
projects folder, folders in use or the run's own sources; a removed folder is made again when its
source is analysed again, which can take minutes to hours. When the cap cannot be met, a
`cache_over_cap` WARNING says how much is left over and why. A value that is not a string or a
number stops every command with one ERROR (exit 1). A string or number that is not a valid size
is a WARNING (`cache_cap_failed`) and no pass, and so is a pass that fails; neither fails the
command.

### memory_guard

GB of RAM left free when a model loads (default `2`; `0` turns the memory guard off). Before
Whisper, the event layers' models or the vision model load, Cutpoint checks that the model's
estimated need plus this much RAM is free (on the GPU: the model's VRAM, and this much RAM);
when it is not, it frees cached models and unloads Ollama's, and if that does not help it stops
with `low_memory` (exit 1) so `cutpoint resume <project>` can continue later. Whisper, PANNs
and the crash check's CLIP short of VRAM run on the CPU instead. Checked on Linux and Windows. With `0`
the guard also never unloads Ollama's models, so a model Ollama still holds stays in memory while
the audio and other models load: your free memory must cover both (`ollama stop <model>` frees
one; Ollama drops an idle model after its `keep_alive`, 5 minutes by default). See
[docs/commands.md](commands.md#memory-guard).

### assistant

Settings for the `cutpoint ui` [AI Chat tab](commands.md#ai-chat), served by the UI's API
(`/api/projects/{id}/assistant`, token header only). It writes `ui/assistant/chat.json` and
`history.json` in the project. There is no API key setting (see below).

The UI's Models tab offers a Provider, so no base URL is typed: it saves `provider`
and `model`, with `url` empty (the preset's own). API providers and subscription logins are
separate entries with their own credentials and model lists:

| Preset | `provider` | Base URL | Model |
|---|---|---|---|
| None (local Ollama) | `ollama` | `ollama_url` (`OLLAMA_HOST`) | any pulled model; empty: the first pulled of `qwen3.5:9b` and the vision model, else `qwen3.5:9b` |
| Anthropic API | `anthropic` | `https://api.anthropic.com` | empty: `claude-sonnet-5-5`; `claude-opus-5-5` offered; an API key |
| OpenAI API | `openai` | `https://api.openai.com/v1` | needed: an OpenAI model name; `gpt-6-astra`, `gpt-6.1-sol`, `gpt-6.1-terra` and `gpt-6-luna` offered; an API key |
| Grok (xAI) | `xai` | `https://api.x.ai/v1` | needed: an xAI model name; `grok-4.7`, `grok-4.6`, `grok-4.5`, `grok-4.3` and `grok-build-0.1` offered |
| Claude Code subscription | `claude-code` | Anthropic via `cutpoint proxy` | models advertised by the proxy (`GET /v1/models`); local subscription session, no API key |
| Codex subscription | `codex` | OpenAI via `cutpoint proxy` | models advertised by the proxy (`/codex/models`); local subscription session, no API key |
| Antigravity subscription | `antigravity` | Google Cloud via `cutpoint proxy` | models advertised by the proxy (`fetchAvailableModels`); local subscription session, no API key |

A `url` set in `config.json` that is not the preset's (OpenRouter, LM Studio, a LAN Ollama) keeps
working and shows as "Custom (from config.json)": its base URL is read-only (edit the file to
change it), its model can be changed there, and choosing a preset and saving replaces it. The Model dropdown lists the models the provider offers (Refresh
asks again; see [AI Chat](commands.md#ai-chat)), and Other model… takes any other id.

- `provider`: `ollama` (default), `openai` (OpenAI API, or a server that speaks its API: LM Studio,
  vLLM, llama-server), `anthropic` (Anthropic API), `xai` (Grok, OpenAI-compatible), or a
  subscription login: `claude-code`, `codex` or `antigravity`. `openai` at
  `api.openai.com` uses the Responses API (`/v1/responses`) and asks OpenAI not to store the
  chat (`store: false`); any other `url` uses `/v1/chat/completions`.
- `model`: the model name. Empty (default): for Ollama the first that is pulled of
  `qwen3.5:9b` and the vision model (`CUTPOINT_VISION_MODEL`), else `qwen3.5:9b` (not
  pulled: the chat names the `ollama pull` command); for Anthropic
  `claude-sonnet-5-5` (`claude-opus-5-5` is stronger, slower and costs more); for an
  OpenAI-compatible server its only model (`/v1/models`); OpenAI and xAI need a name.
- `url`: the base URL. Empty (default): `ollama_url`, `https://api.openai.com/v1`,
  `https://api.anthropic.com` or `https://api.x.ai/v1`. An OpenAI-compatible URL with no path gets `/v1`
  (`http://localhost:1234` is `http://localhost:1234/v1`). A URL with a backslash, a user name or
  password (`https://name@host`), or a host that reads differently to different URL parsers is
  refused, and redirects are not followed (by Ollama either) (set the
  address the server redirects to instead).
- `context_tokens`: the model's context size, a whole number of at least 2048. Default 50000 for
  Ollama; for another server on this machine, the context it reports for the loaded model (LM
  Studio's loaded instance, llama.cpp's `/props`), else 24576; 32768 for a hosted one; more lets the model see more
  moments and turns. Ollama is asked for that much context (`num_ctx`), which takes memory: set
  a smaller number if the model does not fit. A reply cut off at the end of the context is
  asked again with less in the conversation once, then the chat shows an error naming the size.
  AI Chat on Ollama also sends temperature 1.0, presence_penalty 1.5, top_k 20, top_p 0.95 and
  num_predict 16384 (fixed; the Vision role keeps the model's own); its reading of your message
  (`read_intent`) uses temperature 0 and no presence_penalty, with the same context.
- `consent`: the hosted providers the user agreed to send project text to, as
  `assistant-v3:<provider>@<host>` (for example `assistant-v3:anthropic@api.anthropic.com`; the
  host has its port when that is not the scheme's default); the AI Chat tab adds them. An entry without the `assistant-v3:` prefix (including `assistant-v2:`), saved by an earlier version
  under a shorter description, no longer counts, and AI Chat asks again. Version 3 names the whole
  transcripts that `cutpoint analyze` sends to a hosted chat model (or an Ollama on another machine) for
  its [dialogue reader](commands.md#dialogue-reader), and that AI Chat sends when you ask it to choose
  by [what is said](commands.md#ai-chat); without it the `analyze` step is skipped with a
  `chat_consent_needed` warning.
  The assistant gets analysis results (moment labels, scores and detection signals,
  vision descriptions, transcript snippets, file names without paths, times) and your messages, and
  whole transcripts (sent by the dialogue reader during `analyze`, and when you ask the chat to choose by what is said); frames only when you allow them for a project; never video or audio.
  This consent never covers the [Vision role](#vision_assistant), which has its own.
  Remove an entry to be asked again. A provider is local when its host is `localhost` or a
  loopback address, except on the port of the [`cutpoint proxy`](commands.md#proxy) (the running
  proxy's port, else `CUTPOINT_CLIPROXY_PORT`, the port saved at its last start, or 18317), which forwards to hosted models; any other host, a LAN address too,
  is hosted.
- `read_intent`: `true` (default) or `false`. With `true`, AI Chat first asks its own model what
  your message asks for (the length of the whole video, an edit, advice, a removal, clearing the
  sequence, a mix of kinds, dialogue, clips chosen by what is said), as a small JSON answer, so a message in any language gets
  the length target, the nudges and the mix that English wording gets. It is one short extra
  request per message to the same provider and model (only your message, which the chat sends
  anyway; the same consent), and a second one when the message adds clips about a subject (one
  particular thing, or more about it). The two together are given up after 25 s for Ollama on this
  machine and 15 s for other models (hosted or another machine); when only the second one is not
  answered by then, or fails, the first answer is used without it (and asked again next time). Both
  are asked at temperature 0 where the provider takes
  it (not through the subscription providers). The English rules still read every message and
  win where they find something; the model only fills in what they did not, gives no length where
  English rules set every time in the message aside as no length of the video (a place, a change, a
  clip's length or time taken off, such as "the first 5 minutes" or "30 s longer"), and allows no
  removal of clips where the message has an English trim, cut or shorten word or any such time.
  `false` reads messages with the English rules alone.
- `frames_consent`: the projects whose video frames AI Chat may send to a hosted provider
  (`view_moment`, see [AI Chat](commands.md#ai-chat)): an object from a project folder to its
  `frames-v1:<provider>@<host>` entries, for example
  `{"D:\\Cutpoint\\projects\\dive": ["frames-v1:anthropic@api.anthropic.com"]}`; the allow box
  in AI Chat adds them. Each watched moment sends one image of 6 to 9 frames from its clip with
  their times, its transcript lines and detected sounds. Neither `consent` nor the Vision
  consent covers it. A provider on this machine needs none, except on the Cutpoint proxy's
  port. Remove an entry to be asked again.

Other values are rejected.

Hosted API providers also display **Use at your own risk**. Ollama/Local has no risk warning;
the existing consent requirement still applies to a remote host.

API keys are never read from or written to `config.json`. A key belongs to a provider and the
host of its base URL. It is taken, in order, from:

| Source | Used for |
|---|---|
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `XAI_API_KEY` | that provider's own host only: `api.anthropic.com` / `api.openai.com` / `api.x.ai`. An OpenAI key is never sent to OpenRouter, a LAN server or a server on this machine, and an xAI key never anywhere but `api.x.ai` (not to the `openai` provider with an `api.x.ai` URL either) |
| The native OS keyring (a plaintext backend such as keyrings.alt is never used; service `cutpoint`) | saved from the Models tab (Save key) for the provider and base URL saved there. The user is `anthropic`, `openai` or `xai` for the provider's own host, else `<provider>@<host>` (for example `openai@openrouter.ai`) |
| `CUTPOINT_ASSISTANT_API_KEY` | custom and self-hosted base URLs only (for example an OpenRouter key, or a key for your own server). Never sent to `api.anthropic.com`, `api.openai.com` or `api.x.ai`, not even when no other key is set: those need their own variable or a keyring key. The [Vision role](#vision_assistant) uses it only when its key goes to the same host as the assistant's (an API provider); for another host, save the Vision key in the Models tab |

A preset's key is for its own host, so it can be saved before the settings. For a custom base
URL, save the model settings first, then save the key for it. The key is sent
only to the host it belongs to, in a request header, and only over `https://` unless the server
is on this machine (a key with an `http://` base URL on another machine is refused). `cutpoint
ui` takes these variables out of its own environment when it starts, so jobs, ffmpeg and file
dialogs never see them; they are also redacted from log lines and error messages. An
OpenAI-compatible server on this machine needs no key. Ollama takes none.

Subscription providers (`claude-code`, `codex`, `antigravity`): **Use at your own risk**.
They use no API keys: they sign in through the local [`cutpoint proxy`](commands.md#proxy)
daemon (CLIProxyAPI on `127.0.0.1:18317`, HTTPS with a private per-start TLS identity), and
their credentials live in the native OS keyring. Model catalogs come from the proxy only after
consent for the selected role. How credentials, working files, recovery and process lifetime
are handled is described once, under [`proxy`](commands.md#proxy).

### pano

Settings for the optional 360 module. Every key is optional.

| Key | Meaning |
|---|---|
| `sdk_exe` | Path of the Insta360 Media SDK executable. `CUTPOINT_INSTA360_SDK` overrides it. Default: auto-detected under `<CUTPOINT_HOME>\sdk\insta360\`. See [insta360-sdk.md](insta360-sdk.md) |
| `stitched_dir` | Where `cutpoint 360 stitch` writes equirects. Default `<CUTPOINT_HOME>\360-stitched`. About 54 GB per hour of footage |
| `stitch_timeout_s` | Kill one clip's stitch after this many seconds. Default: no limit |
| `auto_stitch` | `true` (default) or `false`. When true, the SDK runs and an NVIDIA GPU is present, "Export clips" in `cutpoint ui`, `clips <project>` and `assemble <project>` first stitch the recordings a 360 export needs (about 54 GB per hour of footage in `stitched_dir`). `false` exports from the dual-fisheye preview; `--no-stitch` does so for one command-line export. See [360 video](workflows/360.md#auto-stitch-on-export) |
| `stitch_args` | SDK arguments placed after the input and output. Replaces the defaults. See [insta360-sdk.md](insta360-sdk.md) |
| `studio_dirs` | Folders searched for Insta360 Studio equirect exports. Default `<CUTPOINT_HOME>\360-studio`; `_stitched\`, `export\` and `Export\` next to the camera files are always searched |
| `default_style` | `--style` of `cutpoint 360 analyze` when none is given. Default `action-cam` |
| `cmd_every` | Frames between virtual-camera updates when rendering. Default 1. 2 renders faster but leaves camera shake on every other frame. `--pano-cmd-every` overrides it |
| `level_strength` | Horizon lock of the stabilised view, 0 to 1. 1 keeps the horizon level; 0 lets the view lean with the camera's smoothed tilt. Default 0.7 |
| `tilt_follow_s` | Smoothing in seconds of the tilt the view follows when `level_strength` is below 1. Default 0.5 |
| `max_follow_deg` | Largest camera lean, in degrees from the clip's average attitude, that the view follows when `level_strength` is below 1. A larger lean (a fall, the camera being handled) is followed as this much. Default 30 |
| `imu_offset_s` | Time offset in seconds between the motion sensor and the video, if a clip's correction looks early or late. Default 0 |
| `equirect_yaw_offset` | Degrees added to the director's yaw for Studio exports whose yaw 0 is not the camera's forward direction. Default 0 |
| `director` | `DirectorParams` overrides for `cutpoint 360 director`, for example `{"max_speed": 35, "min_hold_s": 3.0}`. `--param KEY=VALUE` overrides them. Unknown keys and bad values are errors. People at the frame edge are fixed with these tuning keys: `w_shift`, `w_widen`, `include_margin` (0.06), `include_pad_deg` (5.0, degrees of yaw, 0 or more), `include_check_pad_deg` (1.5, degrees, 0 or more), `near_soft_as_hard` (false; `true` or `false`), `include_max_shift`, `include_min_subject_h`, `include_bridge_s`, `exclude_clear_deg`, `near_min_h_deg`, `near_min_score`, `near_box_scale`, `cut_min_gain_s` and `cut_min_gap_s`. `upright_hold_s` (default 30 s; 0 follows the camera) sets how slowly the view of a handheld or pole-mounted clip follows the camera's heading. See [360 director](workflows/360-director.md#director) |

## Styles

A style tells `analyze` how to score and how long clips and the final cut should be.

| Style | Clip length | Target total | Notes |
|---|---|---|---|
| `gaming` | 4-12 s | 90 s | Loudness and hype words (with a delivery cue), capped keywords |
| `action` | 3-12 s | 60 s | Loudness and scene cuts, plus laughter |
| `sport` | 5-20 s | 90 s | Crowd loudness, "goal", "what a ...", laughter |
| `funny` | 4-20 s | 60 s | Laughter-heavy |
| `commentary` | 20-120 s | 12.5 min | Speech continuity, sentence-snapped, chronological |
| `action-cam` | 2-10 s by moment type | 150 s | Action-cam telemetry, model tags and sound events; lifts and stops masked |

Keywords said often in a source count less each time, in every style, and in `gaming`,
`action`, `sport` and `action-cam` a hype word said flat (no laughter, other strong keyword or
loudness jump near it) counts 0.3 of its weight; see [Candidates](commands.md#candidates).
Custom styles inherit both from their base.

`action-cam` is the telemetry-driven action-cam style (`ski` is not a style: it is an unknown name like any other). Speed, airtime and crash scoring need GoPro HERO 9-13 telemetry (or the Insta360 X3 IMU); a source without it is scored from audio, speech and model features only, over those features alone, so its moments rank with the others; when no source has any, `analyze` and `edit` use the `action` style instead with an `action_cam_no_telemetry` warning (see [workflows/action-cam.md](workflows/action-cam.md)).

### Custom styles

Your own styles are JSON files in `<CUTPOINT_HOME>\styles\<name>.json` (or `CUTPOINT_STYLES_DIR`).
They appear as extra `--style` choices. Manage them with [`cutpoint style`](commands.md#style) or
edit the file by hand; `cutpoint style validate NAME` checks it. Schema 1:

```json
{
  "schema": 1,
  "name": "bmx",
  "base": "action",
  "source": "hand",
  "description": "BMX park sessions",
  "profile": "my-park",
  "applies_to": {"categories": ["action-cam"], "profiles": ["my-park"]},
  "weights": {"scene": 0.4}
}
```

| Field | Meaning |
|---|---|
| `schema` | `1` |
| `name` | The file name without `.json`; letters, digits, `-` and `_`, not a built-in name or `auto` |
| `base` | A built-in style (not another style of yours) |
| `weights` | Optional. Partial overrides of the base's weights: feature names from `cutpoint style features`, numbers of 0 or more |
| `source` | `hand`, `fitted` or `assistant` |
| `description` | Optional text |
| `profile` | Optional activity profile name; stored only, with a warning if no such profile exists |
| `applies_to` | Optional `categories` and `profiles` lists; stored only (a later phase may use it to match footage to a style; `--style auto` does not) |
| `mask_friends` | Optional, action-cam bases: `true` for the hard lift/stop mask (no clips on lifts or stops; the default), `false` for the soft one (the `stopped` weight decides). A number also works: above 0 is `true`, 0 or less `false` |
| `must_include_crash` | Optional number from 0 to 1 |

Other keys are kept as they are. A style file is checked strictly; one that fails is not used and
`cutpoint style list` says why. A weight on a feature the base never measures only warns
(`feature_not_computed`).

A style whose weights give `scene` 0 (as `funny` and `commentary` do) skips the full scene
detection pass of `analyze` on sources up to 30 minutes and detects cuts only around the
candidate edges, to snap them, decoded on the CPU (see [analyze](commands.md#analyze)).

Style definitions live in `src/cutpoint/styles.py`.

A style file of an older Cutpoint is not used, and `analyze`, `style show`, `style validate` and
`style list` name the file and what to change (Cutpoint never rewrites it): a file without
`schema` needs `"schema": 1` and a `source`; in an action-cam style, the weight of laughter heard
over the wind noise is `voice_laughter`, not `laughter`; a `taste` weight (a removed feature)
must be deleted.

## Activity profiles

Crash detection, the action-cam ranking, `mix`, the visual layer's contact sheets and the 360
views, QA, vision check and director use an activity profile per project
(`<project>\activity.json`, written by the crash step). Cutpoint ships only `base` (the
floor) and `generic`, in `src/cutpoint/presets/activities/`. Every other profile is in
`<CUTPOINT_HOME>\profiles\<name>.json`: discovered with the local models (`"source":
"discovered"`) or made by you or your AI agent with `cutpoint profile create` (`"source":
"hand"`). A file there named `generic` replaces the built-in one for profile selection. Manage
them with `cutpoint profile list|show|create|validate|delete`. Nothing has to be edited: see [action-cam workflow](workflows/action-cam.md#activity-profiles). When the crash layer runs
in an `events` run, the contact sheets are written after it and use the profile it chose; a run
without the crash layer (for example `--layers visual`) on a project with no `activity.json` uses
the `generic` captions. Scorer weights from
profiles and profiles for games are planned.

## HUD presets

Game-HUD OCR regions come from a preset, looked up in this order:

1. `<project>\hud_presets\<game>.json`
2. `<CUTPOINT_HOME>\presets\<game>.json` (region discovery writes here)

No game presets are bundled. The first preset whose `game` key (or file name, without `game`)
matches wins: 1 overrides 2. To make a preset for a game, write one
in folder 1 or 2, or let region discovery create it. The user folder (2) is trusted.
A key Windows reserves as a device name (`con`, `nul`, `com1`...) gets a `~` after its first
part: `con` is saved as `con~.json` (its discovery folder is `discovery\con~`). An existing
`con.json` is still used. `match` hints ignore case and Unicode form (accents composed or not).
A `"builtin"` key, which older presets may have, is ignored.

If Cutpoint cannot save a relabelled HUD preset, it warns and keeps using the existing preset.
When the cache is writable, later runs skip the relabel until the preset file, vision model or
labelling version changes.

Without `--game`, a source's game key is the `game` of the first preset whose `match` hints occur
in its path. Otherwise it is made from a name: the game in a recorder-style file name
(`Some Game 2024.11.14 - 19.01.53.09.DVR.mp4` gives `some-game`), else the parent folder's name,
else the file name without extension. A name that says nothing about the game is skipped:
`videos`, `vods`, `captures`, `recordings`, `clips`, `gameplay`, `footage`, `desktop`,
`downloads`, `src`, `replay`, `game`, a name of one or two characters, only digits and dashes (a date), or
no letters or digits at all; so `Desktop 2024.11.14 - 19.01.53.09.DVR.mp4` takes the folder's
name. Videos in such a folder are discovered once per file name, except videos named by a date or
number only (OBS: `2026-11-08 19-01-53.mkv`) or by such a skipped recorder name and a date (OBS
replay buffer `Replay 2026-11-08 19-01-53.mkv`, `Desktop 2024.11.14 - 19.01.53.09.DVR.mp4`):
those in one folder share the key of the first of them by name, so one session gets one
discovery and the fit check below splits other games off. A preset
saved under the folder's name by an older version (such as `vods.json`) no longer matches on its
own: pass `--game vods` to keep using it. The name
is lower-cased, every character that is not a letter, digit or combining mark becomes `-`, and
those of any script stay (`vidéo ünï 日本` gives `vidéo-ünï-日本`; an empty result is `game`). A preset written
by an older version under the ASCII-only key (`Café Racer` gave `caf-racer`) is no longer found:
the next run discovers the HUD again and saves it under the new key (the old file stays, unused).
A `match` hint in the old preset, `--game <old key>` or renaming the file keeps the old preset.

**HUD fit check.** The key from a folder or file name is a first guess: one folder can hold
several games. Once that key has a preset (found, or discovered in this run), each source keyed
this way is checked against it: does its HUD text (OCR text along the screen edges, outside the
big-text area) land in the same places on screen as in the footage the preset was made from?
The screen is split into a grid of 16 x 12 cells; per cell, the check counts the share of
gameplay frames with edge text in it and compares the two grids (cosine similarity, at least
0.57 fits; the preset's regions play no part). Discovery stores the preset's grid in the preset
(`discovery.fit_ref`). On footage that is not 16:9, the grid and the menu test are those of
the game picture inside the black bars, so a letterboxed or vertical recording's HUD lands in
the same cells as on 16:9 footage; the preset keeps that picture (`fit_ref.picture`, none for
16:9). A preset's regions only match the picture it was discovered on, so a source whose
picture differs (an edge more than 1% of the 1920 x 1080 reference away: 19 px across, 11 px
down) does not fit, even with too little edge text to tell, and sources of different pictures
never fit one group; the INFO line then says `its picture differs from the preset's (size or
place in the frame)` instead of a score. A preset whose `fit_ref` was made before it kept the
picture and that is not known to be of 16:9 footage (non-16:9, or its
`discovery.source_resolution` missing or unreadable) gets its `fit_ref` made again once from
this project's `discovery/<key>` frames when they are still there (no OCR; its regions stay);
otherwise it is compared in reference cells, as before, and never makes a misfit for the
picture. A preset without a `fit_ref` (written by hand, or by an older version) decides
nothing: its sources keep the first guess. To give an older preset the fit check, run
`cutpoint events <project> --discover-regions` on a folder
where that game is the majority: discovery runs again and its sources are compared with each
other as in a new discovery (the largest group leads, see below); the preset gets
only a `discovery.fit_ref` made from the sources that fit (its regions and every other key stay
as they are; an INFO line `Added the HUD fit check to the preset '<key>' (its regions are
unchanged)` says so, and nothing is written when the footage has too little edge text to tell),
and a source that does not fit is split off as below. With `--discover-regions` over a preset
that has a `fit_ref`, the sources are checked against it instead; its `fit_ref` is made again
from those that fit (and those with too little text to tell), and stays as it is when none fits. A source discovered with others is
compared with the rest of that run: each source is tried as the start of a group that the
others join when they fit it, and the group with the most gameplay frames in total keeps the key
(on a tie, the group of more sources), so the game most of the footage shows keeps it even when
the longest single file is of another game. A source
that does not fit gets a key of its own and its own discovery (or the key of a source split off
before it in the same run, when its text lands like that one's), and an INFO line says so:
`<file> does not fit the HUD preset '<key>' (score 0.12); discovering it as '<new key>'`. Its key
is a slug of its file name, or `<folder key>-<6 hex digits>` (from its path) when that name says
nothing about the game or is taken. A preset discovered in the same run is then made again from
the sources that fit. For a source with a preset, the check OCRs 2 short bursts of 4 frames;
a source discovery just read uses those frames when it has 8 gameplay frames. With too little text to tell
(fewer than 4 gameplay frames or 15 edge text boxes) the source keeps the first guess. Sources of
one game in one folder still share one discovery run.

The decisions are kept per source in `<project>\discovery\game_keys.json`, with the file's
digest and the first guess, so later runs and every step read the same key without checking
again; a changed file or a changed first guess is checked again. The file also keeps the first
name of each folder of date-named videos, so deleting the oldest recording or a folder that is
offline changes no key. The key is also kept per footage, in the file's cache folder
(`game_key.json`; it goes when that cache folder is removed, see `cutpoint cache`): a new
project over the same file reads it with that preset and skips the check, while the preset
still loads, with an INFO line. When the footage has no record (made by an older version, or
its cache folder was removed), a run over a project that decided it writes the record from that
decision, while its preset loads. A source keeps the last decision made for it in any project
until its preset is deleted; `--game` or `--discover-regions` decides it again. To skip the
check, name the game with `--game KEY` or add a `match` hint to its preset (neither is fit-checked; a `--game` key must be a plain name that works on every OS, else `bad_args`: not empty, `.` or `..`; no `/`, `\`, `:`, `<`, `>`, `"`, `|`, `?`, `*` or control characters; no space at the start and no space or `.` at the end; not starting with `_` (Cutpoint's own folders, such as `_fit`) and not `game_keys.json`; at most 240 bytes. A `--game` key that differs only in case or Unicode form from an installed preset, or from a `discovery` folder when no preset has that name (`--game Valorant` with `valorant.json`), is refused too, naming that file or folder (names are compared as NTFS and APFS do: Unicode form and case, so `strasse` and `straße` differ), because the two would be one file on Windows and macOS; a game Cutpoint detects from the file name is not refused: it uses the existing preset, else the existing folder (`valorant` uses `Valorant.json`, one INFO line; a preset with the exact name wins over any folder), and when two presets fit equally it warns, naming both, and uses neither; a preset whose `game` is such a name is still used for reading, with a WARNING, but is not refitted or discovered again); to check every
source again, run with `--discover-regions`.

**A feed region that misses.** A preset that fits a source can still place its kill feed
region away from where that source draws the feed (another mode of the same game). When a
gameplay source's feed reads under 100 lines per hour of gameplay (at least 0.5 h) while the HUD
read 5 or more payoff banners (or player popup kills no feed kill took) outside the feed, the
rule of the `feed_quiet` self-check, the
OCR layer discovers that source's HUD again, alone, and reads it again with the result: it gets
a key and a preset of its own as a source that does not fit does (recorded in `game_keys.json`
with the key it had, so later runs read it with that preset), and an INFO line names it. The
game's preset stays as it is. This needs a vision model (not with `--no-vision-detect`) and runs once
per source: a source moved before is never moved again (also after `--discover-regions`), and
if its own preset reads nothing too, `feed_quiet` warns. A discovery that fails or makes no
preset does not count: the source keeps its key and a later run tries again. Sources named by `--game` or a `match` hint are not moved. The moved sources
are listed in `settings.feed_rediscovered` of `events.json` and `highlights.json` (`source`,
`from`, `to`; absent when none).

A HUD preset whose discovery a vision timeout cut short (`discovery.vision_incomplete` in the
preset) is listed in `settings.discovery_cut_short` of `events.json` and `highlights.json` on each
run that reads footage with it: `preset` (the game key), `sources`, `steps` (`HUD map`,
`feed labels`), `tries` (the discoveries again a timeout cut short; of this run's vision model;
without one, the most of any model), `cap` (3) and `stopped` (why it is not discovered again;
absent while it is). It is absent when nothing is cut short and
cleared after a discovery completes. Each such run warns `discovery_timed_out` again, also
without a vision model.

The OCR layer also keeps its raw read of each source (the text it read per frame) in the source's
cache folder, `ocr-raw-*`. When an update changes only how that text is interpreted, the next run
replays the raw read in seconds instead of reading the footage again; a change of the preset's
regions or `feed.newest`, or of the OCR frame rate, reads it again, and an interrupted read resumes
near where it stopped. `--force ocr` drops the raw read too. It holds OCR text: it is git-ignored and
never written inside a git checkout.

Discovery leaves out menu and scoreboard frames (text across most of the screen centre, or
far more text than the recording usually shows), so a busy game HUD is not mistaken for a menu.
With a JSON preset, the OCR layer applies the same test to the text it detects in the preset's
regions other than feeds (a full kill feed is no menu) and drops what menu frames show. It also
treats a screen that holds still as a menu (hangar and crew screens show as little text as a busy
HUD): a 32x18 grey thumbnail of the HUD area within 3 grey levels of the first frame, more than 2 s
from any feed sighting or kill, for at least 5 s when new menu text shows (at least 2 text lines
that are no preset phrase, first read in the still stretch or up to 2 s before it, each on screen
for at least half of it); without new menu text it needs at least 10 s plus another menu frame
(box, list or text screen) within 15 s, however long it holds still, so still gameplay
(respawn and spectator waits, a preparation phase, an idle player, scoped moments of about 6 s) keeps its
banners; it runs only when the bounding box of the
preset's regions is at least a quarter of the frame. Feed sightings and kills first read before a menu are kept (icon and log kill lines lose
their sightings on menu frames); those first read inside a menu are kept only when the feed changed: first read
more than 2 s (`static_feed_guard_s`) after the menu or a screen inside it opened, and fewer than 3 rows
(`text_together`) of that feed on the same frame (icon and log kill lines also need two team colours).
A kill also seen after the menu is kept, timed from there. A discovered kill feed takes in the rows above and below
it that show only when the feed is full (up to twice its height), counted from its outermost
rows seen in enough frames, so a stray box at its edge does not stop the growth. A row is added
when it shows in 5% of the feed's frames (at least 2) and in 2 bursts with changing text; as a
full feed is rare, a row seen in only 2 frames is also added when those frames are in 2 bursts,
it shows a different text in each burst (ignoring case, digits and punctuation, so a static label
is not added) and at least half of its frames show the full feed (the feed's row next to it and
all others but one, as OCR misses a box now and then; so a notice or chat line next to the feed
is not added).

Discovery also proposes up to 2 `score` regions (`score`, `score2`) where a small number holds
still and now and then changes, such as a round score or a counter (see
[game streams](workflows/game-streams.md#score-readout)). Such an entry has `"kind": "score"`,
`"gate": "read"` (detection and recognition on every frame it is due), `"every": 3` and
`"upscale": 2.5` (the crop is read enlarged to 2.5 times its 1920x1080 reference size; 1, the
default, reads it as decoded and is left out of the entry). For a game that already has a preset
without a `score` region, they are only written to `suggested_regions` in `proposal.json`, like
the extra notices below.

Discovery also proposes up to 2 extra `notice` regions (`extra_notice`, `extra_notice2`) where
text keeps showing outside every other region, including small text inside the big-text area
(see [game streams](workflows/game-streams.md)). Their entries carry `"origin": "outside"`; the
loader ignores this key, so it changes neither the region nor any cache key, and you can keep,
move or delete such a region like any other. For a game that already has a preset, they are
only written to `suggested_regions` in `<project>\discovery\<game>\proposal.json`: copy the
entries you want into the preset's `regions`. Regions in the preset that carry
`"origin": "outside"` count against the 2, so a preset with 2 of them gets no more
suggestions.

### Event types and prompt keys

A preset may add these optional keys. Without them, scoring, clip tails and VLM windows behave as
before.

```json
{
  "title": "Example Game",
  "view": "first-person",
  "hype": "  hype: 0-1 ...\n",
  "events": [
    {"name": "objective",
     "when": [{"type": "banner", "prefix": ["OBJECTIVE CAPTURED"]}],
     "score": 6, "max": 2, "payoff": true, "tail_s": 2.5, "seed": 1.5}
  ]
}
```

- `title`, `view`, `hype`: the game name, the camera view and the hype rubric line in the VLM
  prompt. Unset `title`: a name built from the game key (`some-game` becomes "Some Game"); unset `view`: not mentioned; unset `hype`: the generic rubric, which asks about kills and deaths only when the OCR layer found kills in the source or the preset's `feed` lists `kill_words`, and otherwise describes hype in neutral terms (close calls, successes and fails, teamwork, reactions). A `hype` value is trimmed, then indented and ended with a newline, so a plain one-liner works.
- `events`: custom event types. Each has `name` (the key in `signals.events`), `when` (matchers;
  any one is enough) and optional `score` (points per event, clamped to 0-12; unset: no boost),
  `max` (events counted per candidate, clamped to 1-3, default 1), `payoff` (true: the event ends
  a clip tail), `tail_s` (seconds kept after the payoff, clamped to 0-10) and `seed` (priority when choosing
  VLM windows, clamped to 0-3). Unset `payoff`, `tail_s` and `seed` keep the built-in rules.
  Two more fields: `reaction` (points added once per candidate when a reaction follows one of
  the type's events, clamped to 0-12; unset: none) and `styles` (a style name or a list of names;
  `score` and `reaction` count only in a project with one of these styles, and a style of yours
  counts through its base; unset: every style). `styles` gates the points and the VLM
  seed: matching and tail payoffs ignore it. An unknown style name invalidates the entry. When `reaction` applies
  to the project's style, the evidence in `signals.events` gains `<name>_reaction` (0 or 1);
  otherwise the key is absent.
- A matcher is an OCR event `type` (such as `kill`, `banner` or `multikill`) plus at most one
  test (with `"kind": "audio"` it matches an audio event instead, `type` being the sound's label,
  such as `Explosion`; `kind` is `"ocr"` by default): `prefix` or `contains` (lists of upper-case label text; the label must start with, or
  contain, one of them) or `flag` (one or more space-separated fields of the event that must be set
  (true or non-empty), such as `player`, `teamkill` or `player_kill`; a field written `!name` must be
  unset or false, for example `"flag": "player !verb"`). A lone `!` or `!!` is invalid: the type is
  skipped with a warning.
- Preset types are checked before the built-in ones (`teamkills`, `self_kills`, `player_deaths`,
  `player_kills`, `banners`, `score_changes`, `announcements`, `explosions`); the first matching type wins, and a type with a built-in's name replaces it.
  `score_changes` matches a `score` event (an on-screen number that stepped by one, read in a
  `score` region, see [game streams](workflows/game-streams.md#score-readout)) and adds 6 points
  each, a kill's worth, at most 3 counted, in every style. It is a tail payoff and a VLM seed like
  a won round (1.3). In open-list styles (`gaming`) a score change no candidate covers makes a
  moment of its own, at most one a minute per source. A preset type named `score_changes`
  replaces it without that limit.
  `announcements` matches a `bigtext` event with `announce` set (a learned big-text pop-up, see
  [game streams](workflows/game-streams.md#learned-announcements)) and adds 3 points each, at most
  2 counted, in every style; per source, a line shown often counts less each time (up to
  max(3, 3 per hour) times in full, above that each at sqrt(allowance / count), keyed by its
  learned words), while banners, kills and score changes, which are outcomes, keep their points
  however often they come. It has no tail payoff and is boost-only: it adds its points to a
  candidate that already exists, but never makes a moment of its own (not in `gaming` either) and
  never seeds a VLM window. A preset type named `announcements` replaces it and behaves like any
  preset type.
  `self_kills` matches a kill where the player is both killer and victim (`player_kill` and
  `player_death` set; a teamkill stays a teamkill) and adds 3 points each, half a kill, at most 3
  counted, in every style; it is not a player kill, and like a death it stays a tail payoff and a
  VLM seed.
  `explosions` matches an audio `Explosion` that is `confirmed` (the loudness jumps at least 6 LU
  over the 3 s before it, those 3 s are not near-silent, at least -50 LUFS, and the 3 s before it
  to 0.2 s after hold less than 0.4 s of near-black: a boom after a black screen gets
  `after_black`) and adds 4 points each, at most 2 counted, in the gaming, action and sport styles.
  In `gaming` a confirmed boom can nominate a moment of its own. Own gunfire can pass, and quiet or
  microphone-heavy mixes get no explosions. The thresholds are in `settings.explosions` of `events.json`.
  A preset type's `seed` applies only within its `styles`: in another style the built-in seed rule
  decides (a boom is no seed there). In `events.txt` and in the AI Chat's "heard" list, booms that are
  not `confirmed` are marked `unconfirmed` or left out (`unconfirmed, after black` in `events.txt`
  after a black screen).
  `player_deaths` matches the player's own deaths (not a self-kill) and adds no per-event boost, so a death
  does not count as a kill; it stays a tail payoff and a VLM seed. Its default is `reaction` 8 with
  `styles` `["funny"]`: with `--style funny`, a candidate where the player dies and someone
  reacts gets +8, once. A reaction is laughter, a scream or speech that starts within 6 s after
  the death; speech counts only after a 1.5 s pause before the death, so continuous banter and
  laughter already running do not count. It is rescored from the cache without re-running
  `events`. Other styles are unchanged. It needs the player's name in
  [`player_tags`](#player_tags) or `--player`; without it no event is a player event.
- Scored types add to the highlight boost, which stays capped, and show up as evidence in
  `signals.events`. The `prefix` phrases of `banner` matchers are also added to the OCR phrases of
  generic presets, after the generic banners.
- Names `laughter`, `scream`, `boost` and `vlm`, and names ending in `_reaction`, are reserved, and a `payoff` must be true or false.
  Such entries, and other invalid ones, are skipped with a WARNING shown once. Entries of `events`
  that are not objects are dropped without a warning.
- Changing scores, `max` or tails does not re-run OCR. A preset in the user folder
  never gets a separate VLM cache key. A project preset gets one only when its prompt (name, view,
  hype) differs from the user preset for the same game key, or from the default
  prompt if there is none; its windows are then described again once. Seeds do not affect the
  key. After adding a user-folder preset with `title`, `view` or `hype`, or editing those fields in one, run
  `cutpoint events <project> --force vlm` to describe the windows again.

See [game streams](workflows/game-streams.md).
