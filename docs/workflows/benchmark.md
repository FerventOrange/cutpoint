# Cross-category benchmark

`scripts/bench.py` measures detection and ranking on labelled footage of every category. Run it
before and after a change to scoring or detection, and put its delta in the pull request. It is
a development script, not part of the package: it runs `cutpoint analyze --style auto` on each
source, scores the result and writes a report. It never changes the manifest, the labels or the
footage.

Keep the manifest, the label files and the footage out of the repository: they describe private
footage. The paths on this page are examples (on Windows, for example `H:/cutpoint-scratch/bench`).

## Manifest

One JSON file. Paths in it are relative to the manifest's folder.

```json
{
  "schema": 1,
  "holdout_sha256": "<printed by --rehash>",
  "sources": [
    {"id": "race-night", "input": "footage/race-night.mp4", "category": "gameplay",
     "bucket": "gameplay-nokills", "labels": "labels/race-night.json", "holdout": false},
    {"id": "trail-day", "input": "footage/trail-day", "category": "action-cam",
     "bucket": "actioncam-telemetry", "holdout": false, "note": "folder of chapters"},
    {"id": "podcast-3", "input": "footage/podcast-3.mp4", "category": "talk",
     "bucket": "talk", "labels": "labels/podcast-3.json", "holdout": true}
  ]
}
```

| Field | Meaning |
|---|---|
| `id` | Unique name: letters, digits, `.`, `_`, `-`. It names the run folder |
| `input` | A file or a folder, as `analyze` takes it |
| `category` | The true footage category: `action-cam`, `gameplay`, `action`, `talk` or `general` |
| `also` | Optional list of further categories a detection may give and still count right, for footage that honestly fits more than one (`"also": ["action"]`). An unknown category is an error |
| `bucket` | The group it is reported in (next table) |
| `labels` | Optional moment label file. Without it the source is scored for detection only |
| `menus`, `menus_sha256` | Optional menu-time label file and its sha256 (see [Menu-time labels](#menu-time-labels)) |
| `kills`, `kills_sha256` | Optional kill label file and its sha256 (see [Kill labels](#kill-labels)) |
| `ui_labels` | Optional `ui/labels.json` of `cutpoint ui` (a copy is safest: each "Export clips" rewrites it). The rows of the video named like the input are read; the input must be one file. Scored and reported apart, never gated (see [Labels from your edits](#labels-from-your-edits)) |
| `holdout` | `true` keeps the source out of tuning (see [Holdout](#holdout)) |
| `note` | Optional free text |
| `variants` (top level) | Optional, see [Variants](#variants-a-vs-b) |

The manifest is checked before anything runs: an unknown category or bucket, a duplicate id, a
missing input or label file, or a label file whose own `holdout` disagrees with the manifest is
an error (exit 2). A label file without `holdout` is fine.

### Buckets

The labeller sets the bucket; the script does not derive it.

| Bucket | Footage |
|---|---|
| `gameplay-kills` | Gameplay with a kill feed or other HUD events |
| `gameplay-nokills` | Gameplay without them (racing, building, cleaning games) |
| `actioncam-telemetry` | Action-cam footage with GoPro or Insta360 X3 telemetry |
| `actioncam-notelemetry` | Action-cam footage without telemetry (category `action`) |
| `talk` | Podcasts, talking heads, commentary |
| `vlog` | Vlogs and other general footage |
| `mixed` | A source of several categories. Its `category` is the category of most of the footage by duration, set by the labeller |

## Labels

Label files are the `scripts/moment_eval.py` format and load unchanged: `video` (the file
name of the source), `keep` and `skip` (moments judged good or not good), `reference` (ranges of
a hand edit), and optional `duration`, `holdout` and `note`. Times are seconds; the bench also
takes `"mm:ss"` and `"h:mm:ss"` strings (with decimals, such as `"1:15.5"`).

```json
{"video": "race-night.mp4", "duration": "1:02:10",
 "keep": [["12:31", "12:39"], [2210.5, 2224]],
 "skip": [["40:02", "40:08"]],
 "reference": []}
```

A file with only `reference` ranges (and empty `keep` and `skip`) is fine: it is scored on the
`ref_*` metrics only. The metrics are those of `moment_eval.py` (its docstring explains them):
`keep_top10`/`keep_top20` and `skip_top10`/`skip_top20` (labels hit by the 10 or 20 best
candidates), `keep_15`/`keep_30` and `ref_15`/`ref_30` (labels hit when the best candidates fill
15% or 30% of the video), each against a random control ("beats noise"; "cannot be judged" when
even hitting every label would not beat the control's 95th percentile, as with one or two
labels). `refsec_15`/`refsec_30` (the share of the reference seconds covered) are kept in each
source's result, but the bench neither sums nor gates them. Each source's result also has
`auc_keep_skip`, the keep-vs-skip AUC of the ranking (see [Paired test](#paired-test)), and
`candidate_mean_s`, the mean length of the ranked candidates.

### Making keep/skip labels

Three development scripts make and check label files for one analysed source (#1392). Keep
their pool, label and result files out of the repository, like the footage. The options shown
are examples; every option without a default must be given.

1. `scripts/label_pool.py` picks the moments to judge: the `--top` best candidates of each
   `--project` (one analysed project folder per variant, ranked as `moment_eval.py` ranks
   them), overlapping or touching ones merged into one moment, plus random windows from the
   rest of the source. A merged moment longer than `--max-moment` seconds is split into the
   fewest equal pieces that are each at most that long; each piece is judged on its own and
   keeps the origins of the merged moment, and one exactly that long is not split. The random
   windows are `--random-share` of the whole pool, take their lengths from the candidate
   moments after the split (so none is longer than `--max-moment`), and never share time with
   a pooled candidate moment (the top `--top` of each project) or with each other.
   Lower-ranked candidates are not avoided, so a random window may overlap one. The same input
   and `--seed` give the same pool. The pool file lists each moment's start,
   end and where it came from (project and rank, or random). An existing pool file is not
   overwritten.

   `--max-moments N` (optional; no cap without it) caps the pool, so one long source does
   not take most of the grading. When the pool has more than N moments, `round(N ×
   --random-share)` random windows (at most as many as were made) and the rest of N in
   candidate moments (at most as many as there are; random windows then fill up to N) are
   kept. Each kind is thinned by one rule: of its `n` moments in time order, those at index
   `(j × n + o) // k` for `j` = 0 to k − 1 are kept, with the offset `o` (0 to n − 1) drawn
   by `--seed`. The kept candidates are so spread evenly over the source's candidate moments
   in time order, whatever their variant or rank, and the pieces of one split moment keep
   their share (k × pieces / n, rounded down or up). Ids are numbered in time order over the
   moments kept, and the pool file records `"cap": {"max_moments": N, "dropped": D}`.

   ```powershell
   uv run --offline python scripts/label_pool.py --video race-night.mp4 --project runs/base/race-night --project runs/novis/race-night --top 30 --max-moment 30 --random-share 0.25 --seed 7 --max-moments 20 --out pool.json
   ```

2. `scripts/label_review.py` serves a review page on `127.0.0.1` (a free port; it prints the
   address) until Ctrl+C. The page plays each moment with `--pad` seconds before and after
   (ffmpeg cuts 720p clips into a temporary folder; the source is only read) in a random
   order set by `--seed`, and shows no origin, rank, score or time in the source. Without
   `--precut` the clips are cut as the page needs them, the current one and the next
   `--ahead` (default 3); a clip not cut yet can take a while on a large source. With
   `--precut` every clip is cut first, with a progress line per clip (n of N, time so far, an
   estimate of the rest) and the folder's size at the end, and only then is the address
   printed. Ctrl+C, SIGTERM, Ctrl+Break or an error stop a running ffmpeg (asked first,
   killed after 3 s) and remove the folder, also during the pre-cut. After a hard kill of the
   script, or closing the console on Windows, ffmpeg is ended by a job object on Windows; on
   Linux and macOS the cut running then finishes its one clip on its own. The folder is left
   behind and removed at the next start, which
   removes only `cutpoint-label-review-*` folders in the system temp folder whose owner
   process is gone (a running session keeps its folder however long it is open) or, without
   an owner file, that are older than a day, and says so. Keys: K keep, S skip, U unsure,
   B back, R play again, Space play or pause; a held key answers once. The clips carry no
   camera tags (no timecode, no GPS location, no chapters). One measurement, on one machine
   with one 4K HEVC source: about 18 MB and 15 s per clip with `--precut` (20 moments: about
   360 MB and 5 minutes); yours will differ. On Windows, a session started with Ctrl+C
   disabled (for example in a new process group) inherits that and ignores Ctrl+C; Ctrl+Break
   still stops it. An answer is taken only
   for a moment the page has been given (the current one or one reached before); one for a
   moment further on is refused and nothing is skipped. A cut that takes longer than 120 s
   (or 20 times the clip's length, if more) is stopped and shown as an error. Each answer is
   saved at once to
   `--out`, a label file of the format above with `keep` and `skip` ranges, plus `unsure`
   ranges, `labelled_by` (with `--labelled-by`) and the review state (`review`), which the
   bench ignores. Run the same command again to go on where you stopped. A file at `--out`
   that is not the review of this pool and seed is refused, and so is a `--labelled-by` other
   than the one the file has. A label file whose answers so far are all unsure cannot be read
   by the bench or `label_agree.py` until it has one keep or skip.

   ```powershell
   uv run --offline python scripts/label_review.py --pool pool.json --video footage/race-night.mp4 --out labels/race-night.json --seed 7 --pad 2 --labelled-by owner --precut
   ```

3. `scripts/label_agree.py` compares two label files of one pool, such as a draft against the
   owner's. Each moment takes a file's keep, skip or unsure label when ranges of that list hit
   it by the overlap rule (`--min-overlap`, default 0.5). Over the moments both files call keep
   or skip it gives the counts, the agreement share, Cohen's kappa, and the draft's keep
   precision and recall against the owner, each with a 95% bootstrap interval over the moments
   (`--runs`, default 1000, `--seed`, default 7) and the number of resamples where it was not
   defined, and the coverage: the moments compared as a share of the moments the owner calls
   keep or skip. With `--min-agreement`, `--min-kappa`, `--min-keep-precision`,
   `--min-keep-recall` or `--min-coverage` it gives a verdict: ACCEPT when every given
   threshold is met, else REJECT, which exits 3. Any threshold needs `--min-coverage` and
   `--judge`: the metrics are held to their value (`--judge estimate`) or to the interval's
   lower end (`--judge lower`; a metric not defined in more than 2.5% of the resamples has
   none and fails), and the coverage to its value. `--judge` without a threshold is an error.
   `--json FILE` also writes the results.

   ```powershell
   uv run --offline python scripts/label_agree.py --pool pool.json --owner labels/race-night.json --draft drafts/race-night.json --min-kappa 0.6 --min-coverage 0.9 --judge lower
   ```

## Menu-time labels

A source may also have a menu-time label file (`menus`): where the footage shows menus, lobbies
and result screens. The bench then scores the menu test of the OCR layer, the menu spans it
records in the project's `events.json` (`stats.ocr.<file name>.menu_spans`), against it. It is
a separate file so a source can have moment labels, menu labels or both, and editing one does
not change the hash of the other.

```json
{"schema": 1, "video": "match-3.mp4", "duration": 600.0, "reviewed": false,
 "labelled_by": "free text",
 "menus": [
   {"start": 80.5, "end": "3:30.5", "category": "select", "note": "hangar"},
   {"start": 398.5, "end": 406.5, "category": "replay", "unsure": true, "why": "free text"}
 ]}
```

- `video` is the source's file name; the input must be one file (a folder input is refused).
- Spans are sorted and do not overlap; times are seconds or `"mm:ss"` / `"h:mm:ss"` strings and
  end within `duration` when it is given. `unsure` is true or false; `note`, `why`,
  `labelled_by` and `reviewed` are for the labeller. Unsure spans are scored like the others.
- `category` is menu time the detector should find (`lobby`, `select`, `settings`, `map`,
  `scoreboard`, `results`, `loading`) or neutral time it is neither expected to flag nor
  punished for flagging (`cutscene`, `replay`, `banner`, `offgame`, `overlay` for a tactical
  overlay over the live game, such as an in-battle map). Unlabelled time is gameplay.
- `menus_sha256` in the manifest is the file's sha256; a manifest whose hash does not match is
  refused, and the error prints the hash to store after checking the file.

Per source, in seconds, with D the detected menu time, M the menu labels and N the neutral ones,
each label edge given 1 s of tolerance (labels are about 1 s accurate):

| Metric | Meaning |
|---|---|
| `menu_tp_s` | Detected menu time inside menu labels |
| `menu_fp_s` | Detected menu time outside every label (widened by 1 s): gameplay flagged as menu, which costs moments |
| `menu_fn_s` | Menu label time (narrowed by 1 s) the detector missed |
| `menu_precision` | tp / (tp + fp) |
| `menu_narrow_s` | Menu label time narrowed by 1 s: the base of recall |
| `menu_recall` | 1 - fn / menu label time narrowed by 1 s (the same base as fn) |

Seconds rather than matched spans: an error costs time (a moment is dropped at half menu time
and trimmed at menu edges), and the detector's spans are split by its read rate. Buckets sum the
seconds and take the ratios of the sums. A source with menu labels whose project has no
`events.json`, no OCR stats in it, or more than one source gets a problem line and no score.

## Kill labels

- Every source in a `gameplay-*` bucket, and every source with a kill label file (`kills`), is reported on the kills in its project's `events.json`; a kill label file adds how well the player's kills were credited.
- Kill credit is reported only: it never fails the gate or changes the exit code.

```json
{"schema": 1, "video": "match-3.mp4", "duration": 600.0, "labelled_by": "draft", "reviewed": false,
 "covered": [[0, 600]],
 "kills": [{"t": "1:02.5", "replay": false, "frame_sha256": "<hex>", "unsure": false}]}
```

- `video` is the source's file name; the input must be one file (a folder input is refused).
- `kills` are the player's kills, at `t`: when the kill's row first shows in the kill feed, in seconds or `"mm:ss"` / `"h:mm:ss"`, within `duration` when it is given, and inside a `covered` stretch. `replay` is true for a kill shown again in a killcam or replay.
- `covered` lists the sorted `[start, end]` stretches where every kill of the player is listed; credit precision counts only there.
- `unsure` is true or false and scored like the others; `frame_sha256`, `labelled_by`, `reviewed` and a kill's `note` (one line of text, never copied into the results) are for the labeller. The file holds no names, and a key not shown above is refused.
- `kills_sha256` in the manifest is the file's sha256; a manifest whose hash does not match is refused, and the error prints the hash to store.

Per source, from `events.json` (events of type `kill` of the source's file; a `multikill` is not a kill):

| Metric | Meaning |
|---|---|
| `kills_read` | Kills read that are not replays |
| `credited` | Kills credited to the player (`player_kill`); a replay kill is never counted |
| `credited_tags`, `credited_popup` | Of those, credited by the player tags, and by the player's popup (`credit` or `entry` is `popup`) |
| `replay_kills` | Kills marked as shown again in a replay |
| `replay_spans`, `replay_s` | Replay markers that count as a replay (read twice or shown 1.5 s), and their seconds |
| `tags_set` | Whether the run had player tags (`settings.ocr.tags`); never the tags |
| `credit_recall` | With labels: live labels matched to a credited kill / live labels |
| `credit_precision` | With labels: credited kills inside `covered` matched to a live label / credited kills inside `covered` |
| `replay_marked` | With labels: replay labels matched to a replay kill / replay labels |
| `replay_credited` | With labels: replay labels matched to a credited kill no live label took (should be 0) |

- A label and a kill match one to one when they are at most 1.5 s apart (`--kill-tolerance`); the results file records it as `kill_tolerance_s`.
- Buckets sum the counts and take the shares of the sums. A source with kill labels whose project has no readable `events.json` gets a problem line that quotes nothing of the file, and no score; one without kill labels is left out silently.
- No tag, killer, victim, event label or description is written to the results, the logs or the report: only counts, times and yes/no.
- `kills_sha256` is not one of the fields that make a source labelled differently: a comparison leaves out only the kill labels of a source whose kill file or tolerance differs, and names it in a WARNING.
- Events are matched to a file input by file name, also for a symlinked input (its target's name) and for a project made on Windows.

## Labels from your edits

- A source's `ui_labels` is the `ui/labels.json` that "Export clips" of `cutpoint ui` writes when labels from your edits are on (#1077): its `keep` and `skip` rows of the video whose file name is the input's (in any letter case) are ranked as `ranking_ui`, with the same metrics as hand labels.
- One file can serve several sources, one per video; two sources that would read the same video's rows, a source with no row, rows of two videos whose names differ only in letter case, a folder input or a bad row of its video (named by its number) refuse the manifest (exit 2). Videos no source reads are left out, counted in one INFO line.
- A symlinked input's rows are those of its target's file name, as `cutpoint ui` names it. Exactly one video name of the file may match the input's or its target's name in any letter case; rows of two such names are refused.
- `why`, `rank`, `score`, `candidate` and the order `pairs` are not read: no metric uses the order of the edit.
- They never take part in the gate, the coverage, the lost sources or the paired test, and a file with `labelled_by` `ui` given as `labels` is refused.
- Each source records `ui_labels_sha256`, the hash of its own keeps and skips: another export that leaves that video's rows as they were keeps it.
- A comparison reports `ranking_ui` only for the sources whose `ui_labels_sha256` is the same in both runs; the others are named in a WARNING and the rest of their scores are still compared.
- A holdout source's labels from edits are scored and reported only with `--holdout`.

## Holdout

Holdout sources are for the release check: never tune on them.

- By default they are neither analyzed nor reported.
- `--holdout` also runs them and reports them in a separate HOLDOUT section, and the results
  file records `"holdout_viewed": true`. The gate never uses them.
- `holdout_sha256` pins the holdout set: the sha256 of the sorted holdout ids joined by
  newlines. If the manifest's holdout ids do not give it, the bench refuses to run (exit 2), so a
  source cannot move in or out of the holdout unnoticed. With holdout sources and no hash it
  refuses too and prints the hash to add.
- To change the holdout set on purpose, edit the manifest, run `--rehash`, and store the hash it
  prints as `holdout_sha256`. `--rehash` prints the hash and stops; the script never rewrites
  the manifest.

## Running

```powershell
uv run --offline python scripts/bench.py H:/cutpoint-scratch/bench/manifest.json
```

Per source and variant, one job at a time:
`<cutpoint> analyze <input> --style auto --out <bench>/runs/<variant>/<id> --json <variant args>`.

- `<bench>` is the manifest's folder, or `--bench DIR`. The bench refuses a folder that holds a
  source file or is inside a source folder: it never writes next to the footage.
- `<cutpoint>` is `python -m cutpoint` with the interpreter that runs the script, so the
  checkout and environment you run the bench from are the ones measured. A variant's `cutpoint`
  points elsewhere.
- Every run gets `CUTPOINT_HOME=<bench>/home` (`--home DIR` to change it),
  `CUTPOINT_CACHE_DIR=<bench>/cache` (`--cache DIR` to change it, or the variant's own
  `cache`, see [Variants](#variants-a-vs-b)) and your models folder (`CUTPOINT_MODELS_DIR`,
  unless you set it). The bench home keeps discovered profiles, HUD presets and settings out of
  your own home and the same between runs. Put a `config.json` in `<bench>/home` for settings
  such as `ollama_url` or `vision`; without one the defaults apply. The shared cache keeps
  transcripts and probes between variants and runs.
- A run is reused when its stamp (`<bench>/runs/<variant>/<id>.stamp.json`) matches: the
  cutpoint command, its version, the checkout's git commit (with a hash of the uncommitted
  changes and untracked files under `src`; only for the default cutpoint), the edition, the
  variant's args, the cache folder, the sha256 of the config file the run reads (`config.json`
  of the bench home), and the size and time of the input files. `--rerun` analyzes again. A
  variant that points at another checkout records only its version, so use `--rerun` after
  changing that checkout.
- `CUTPOINT_CONFIG` is cleared for the bench and its runs, so they read `config.json` of the bench home; when it was set, the bench logs a WARNING that it is ignored (without its value).
- Put `player_tags` in `<bench>/home/config.json` to measure kill credit; the bench reports only whether tags were set, never the names. Adding it re-runs every source once.
- `--reuse ID=DIR` scores an existing project folder for that source instead of running it
  (for every variant).
- One bench at a time per machine: `cutpoint-bench.lock` in the temporary folder (`/tmp` on
  Linux, `%TEMP%` on Windows) holds the bench's process id for the whole run, and a second bench
  stops with an error, whatever its bench folder. A lock whose process is gone is replaced (on
  Windows the check opens the process; it never signals it). Delete the file only if no bench
  is running.
- Ctrl+C, on Windows Ctrl+Break (or `CTRL_BREAK_EVENT` sent to a bench started with
  `CREATE_NEW_PROCESS_GROUP`), and on Linux and macOS SIGTERM to the bench stop it: the running
  analyze gets 30 s to clean up before it is killed, the bench removes its lock and exits 130,
  as `cutpoint` does. Ctrl+C and Ctrl+Break reach analyze too, so the bench waits for it; a
  SIGTERM to the bench alone (`kill <pid>`) does not reach analyze, so the bench passes it on
  (terminates analyze, which `cutpoint` handles like Ctrl+C). Send it to the bench's pid, not
  its process group (`kill -- -PGID`, GNU `timeout`, a systemd stop): analyze would then get it
  twice, which can cut its cleanup short. Under `uv run` on Windows the bench still
  cleans up but uv exits `0xC000013A`; run `.venv\Scripts\python.exe scripts\bench.py` to get
  130 (see [Stopping a run](../commands.md#stopping-a-run)). Finished runs keep their stamps, so
  the next run reuses them. A `cutpoint` command
  that cannot start (a wrong path) is a failed job with the message, and the bench goes on.
- While each job runs, a background thread samples every 5 s (`--sample-interval`, 0 for none)
  Ollama's loaded models (`/api/ps` at `OLLAMA_HOST`, the bench home's `ollama_url` or the
  default) and `nvidia-smi` (memory used and total, utilization per GPU). A missing nvidia-smi
  or an Ollama that does not answer is recorded as unavailable. The raw samples and their
  min, max and mean are in the results file; the report has a summary per job.

Analysis takes long: run it in the background or overnight.

### Full and lite

The bench works on both editions. The edition is recorded in each results file
(`cutpoint capabilities` for a variant with its own `cutpoint`). For lite, run it from a lite
environment: a clone synced with `uv sync --no-group full`, then
`uv run --no-group full --offline python scripts/bench.py ...`. Compare a lite run against a lite
baseline: lite against full gives the deltas with a warning, but no gate.

## Variants (A vs B)

A variant is `{"name": ..., "args": [...], "cutpoint": ..., "cache": ...}`: extra `analyze`
options, optionally another cutpoint to run, and optionally a cache folder of its own (relative
to the manifest). `args` and `cutpoint` are lists, or strings split like a command line: with
POSIX rules on Linux and macOS, and on Windows with Windows rules, which keep backslashes in
paths (`H:\cutpoint-main\.venv\Scripts\cutpoint.exe` works) and take the surrounding
quotes off a quoted token (`"C:\My Tools\cutpoint.exe"`). Give them in the manifest's
`variants` or as `--variant NAME:ARGS` flags (which replace the manifest's):

```powershell
uv run --offline python scripts/bench.py manifest.json --variant base: --variant "novis:--no-vision-detect --no-vision"
```

A baseline made with the old `--no-vision` variant is still a no-vision run; new runs need the options above.

```json
"variants": [
  {"name": "base", "args": []},
  {"name": "novis", "args": ["--no-vision-detect", "--no-vision"]}
]
```

Caches: Cutpoint's cache keys on the source and on cache versions, not on the code. A shared
cache is right when variants differ only in options (`--no-vision-detect --no-vision`); to compare two code
versions, give each variant its own `cache`, so the second one does not read what the first
one computed:

```json
"variants": [
  {"name": "main", "cutpoint": ["uv", "run", "--project", "H:/cutpoint-main", "cutpoint"],
   "cache": "cache-main"},
  {"name": "branch", "cache": "cache-branch"}
]
```

Separate caches make Whisper run again for each variant, and its transcript can differ by
hundreds of lines, which changes the dialogue cache key and so the dialogue stretches the
variant ranks: the comparison then measures that noise. Give a variant
`"reuse": ["transcript", "dialogue"]` to start from the baseline's results instead:

```json
{"name": "branch", "cache": "cache-branch", "reuse": ["transcript", "dialogue"]}
```

Before the variant runs a source, the baseline's `transcript-*.json` and
`fallback-transcript-*.json` (`transcript`) and `dialogue-*.json` (`dialogue`) of that source
are copied into the variant's cache; everything else runs as usual. The baseline (the first
variant) runs all its sources first, and a variant that reuses fails a source whose baseline
cache has none of these files (the log names the baseline's cache; the results file and the report only say how to run it again, with no path) instead of running
without them. The copied files' hashes are part of the variant's reuse stamp, so a changed
baseline transcript runs the variant again. `reuse` needs a `cache` of its own for the variant
(with a shared cache it has no effect, and the bench says so), is not allowed on the baseline and
is a manifest field only (not in `--variant`). A variant that reuses the transcript but has a
different `--model` or `--language` than the baseline gets a WARNING naming the option: the
baseline's transcript is used anyway.

The bench lists what it copied in `bench-seeded.json` in the variant's cache (file name, size and
sha256 per cache folder). A run of that variant without `reuse` (or without a kind in it)
removes the copies of the kinds it no longer reuses that still match the list, with one log line
(`removed N transcript file(s) copied from the baseline ...`), so the run makes its own; a file
the variant made itself since is left alone. Only the bench's own
records say a file was copied: the list, or for a cache seeded before it existed the variant's
previous job stamp (`runs/<variant>/<id>.stamp.json`, its `reuse` key) with the same sha256. A
file in neither is the variant's own and stays, even when it equals the baseline's. A transcript copied in an earlier run and still in
the cache is recorded as `transcript_reused: true`.

Each results file records per source what the run was given to rank:

| Field | Meaning |
|---|---|
| `transcript_sha256` | sha256 of the transcript analyze read from the run's cache: per video of the source, all its parts (a recovered read's later parts, which `read_errors.json` links, as analyze reads them), the `transcript-*.json` file of the model and language its `highlights.json` records, parsed and dumped as canonical JSON (sorted keys, no whitespace), so key order and layout do not change it; the segments' and words' text, times and probabilities as cached. Any part of a recovered video (one with later parts) without a readable transcript, its first part included, makes it `null`, never a hash of the other parts or videos; a video of one part without a transcript (no speech) is left out |
| `transcript_text_sha256` | The same over the words' text alone, in order: a transcript that differs only in its times has the same one |
| `dialogue_sha256` | The same over the dialogue reading (file name and content) in each video's cache folder. The run does not record which reading it used, so it is given only when the run read dialogue (no `--skip dialogue`, dialogue stretches in its `events.json`) and each folder holds at most one finished `dialogue-*.json` (an unfinished `*.pieces.json` does not count); with several, or without the step, it is `null` |
| `transcript_words` | The transcript's number of words |
| `transcript_reused` | `true` when the variant's transcript was copied from the baseline's cache (`reuse`) |
| `audio16k_pcm_sha256` | sha256 of the analysis audio (`audio16k.wav`) the run's analysis read from its cache: per video of the source, all its parts as for `transcript_sha256`, each WAV's format (channels, sample width, rate) and PCM frames, not the file, so a header that differs (ffmpeg writes a LIST chunk the sound files' writer does not) does not change it. `reuse` copies no analysis audio: each run extracts its own, also when it reuses the transcript. Any part of a recovered video without a readable WAV makes it `null`; a video of one part without one (no audio) is left out |
| `audio16k_frames` | The analysis audio's number of frames (16 kHz samples), all parts |
| `audio16k_reader` | Which reader made it, as `audio16k-clock.json` says: `sound files` (the record names the sound files, which only a WAV made from them gets), `ffmpeg` (any other record), both joined by ` + ` when the parts differ; `null` when a part has no readable record (a cache from before it) |

A hash is `null` when the run's cache has no such file (no speech, no dialogue step), the file
cannot be read or has another shape, or the source was given with `--reuse ID=DIR` (the bench
does not know that folder's cache); the bench then logs one debug note and goes on. A comparison reports them
under each split's per-source list (see [The report](#the-report)).

A comparison of two separate runs of long sources carries transcription noise: Whisper retries
the windows it is unsure of by sampling, so the same commit on the same files with fresh caches
can give another transcript, and the ranking follows it. Measured once, on one machine and one
72-minute source: the same commit run twice gave `keep_top20` 8 and 4, and failed the gate
against itself. So answer ranking questions with `reuse: ["transcript", "dialogue"]`, and
compare separate runs only to ask whether a change moves the transcript itself.

A change that alters the analysis audio is benchmarked twice: with a shared transcript (`reuse`,
its own effect on scoring) and with each side's own transcript (what users get). The shared
transcript hides what the audio does through Whisper: on one real recording, 579 of 45.5 million
samples of `audio16k.wav` that differed changed the transcript and all but one of the top 20
(#2100). The comparison prints per source whether the analysis audio and the transcript were
identical. The shared-transcript run of such a change prints the deltas, gives no verdict and
exits 4; the verdict comes from the run with each side's own transcript (remove `reuse` from the
variant: the transcript copied into its cache is removed on the next run).

The first variant is the baseline; each other one is compared against it. Without variants
there is one, `base`. `--compare A.json B.json` compares two earlier results files the same way
and prints the comparison (it writes no file); a file that is not a bench results file is an
error (exit 2). It warns when the editions, schema, overlap rule, seed or number of control runs
differ. Each results file records per source its category, its `also` list (only when given),
bucket, holdout flag and the sha256 of its label and menu label files: a source where these differ between the two runs was labelled differently,
so it is named in a warning and left out of the comparison and the gate. A tune source that A
scored and that was labelled differently also fails the gate, one line per source, unless
`--accept-relabel` is given: relabelling is allowed, but it has to be deliberate. A source whose
holdout flag differs between the runs refuses the gate ("a source's holdout flag differs between
the runs", deltas only), without naming the source. A holdout source (in either run) is named in
a warning only with `--holdout`. The holdout is compared only with `--holdout` (and when both
runs viewed it).

## The report

Each run writes `<bench>/results/<timestamp>-<variant>.json` per variant and
`<timestamp>-report.md`, and prints the report:

- Each run also writes the log it prints to stderr to `<bench>/logs/<UTC timestamp>.log`, local only: it holds full messages (an analyze failure's text) and paths that the results and the report never hold, and none of them names it. If it cannot be opened, the run warns once and logs to stderr only.
- Per variant, detection (tune split) per bucket: sources, right (sure and the labelled
  category), ambiguous, sure-wrong (sure and another category: these get the wrong style with no
  fallback), accuracy, ambiguous rate, and the confusion: per detected category the sure count and
  `+N?` ambiguous ones. Sure-wrong sources and sources without a detection (a failed run) are
  listed.
- Per variant, ranking per bucket: `keep_top10`, `keep_top20`, `skip_top10`, `skip_top20`,
  `keep_15`, `keep_30`, `ref_30`, each summed over the labelled videos as hits/labels, and how
  many videos' `keep_30` beats noise (with how many cannot be judged). This count is not gated.
- Per variant, the default edit (clips) / highlights (180 s) per bucket: over the labelled
  videos, how many keeps, skips and references the default edit contains (what plain `clips`
  exports; moment_eval's `edit`) and the same for the 180 s highlights edit (`edit_highlights`),
  of how many, with their clips and seconds. A video whose results file has no edits is left out
  and counted as `+N?` (all `?` when none has them), with a note to re-run the bench.
- Per variant, with menu labels, menu time per source and per bucket (menu, tp, fp and fn
  seconds, precision, recall) and each source's false and missed spans of 1 s or more.
- Per variant, with kills, kill credit per source and per bucket (see [Kill labels](#kill-labels)).
- Per variant, with `ui_labels`, the ranking on labels from your edits per bucket, as the ranking table, under its own title: reported only, never gated (see [Labels from your edits](#labels-from-your-edits)).
- With `--holdout`, the same for the holdout, apart.
- Per comparison, the per-bucket deltas (accuracy, ambiguous rate, sure-wrong count, the ranking
  sums, the default and highlights edits, the menu seconds and the short menu labels missed as
  A -> B), the sources that changed, the [paired test](#paired-test) and the gate verdict. A
  results file from before the short menu label count shows it as `?`, and one from before
  `auc_keep_skip` gives no paired test, each with a note to re-run the bench.
- Per comparison, with kills in both runs, the kill credit per bucket as A -> B (reported only, never gated), and the sources whose kill labels were not compared.
- Per comparison, the ranking on labels from your edits per bucket as A -> B (delta) over the sources with the same `ui_labels_sha256` in both runs (reported only, never gated), and the sources whose labels from edits were not compared.
- Per comparison, under the per-source list, whether the two runs scored the same transcripts
  (the fields under [Variants](#variants-a-vs-b)): `transcripts identical on N of M sources (K
  unknown)` and the same for `dialogue readings`, then one line per source where either differs
  (`- <id> (<bucket>): transcript identical: no (same words), dialogue identical: yes, words
  10234 -> 10234, reused no -> yes`; `(same words)` or `(different words)` tells a change of
  times alone from one of the words). When every labelled source scored in both runs had the same transcript, it
  says `transcripts identical on every labelled source scored in both runs: ranking differences
  are not transcription noise`. A source is unknown when a results file is from before the
  fields (`unknown: not in this results file; re-run the bench`) or a run recorded no hash.
  A labelled source (ranked in both runs) whose transcript differs gives a WARNING: `the two
  runs scored different transcripts of <n> labelled source(s) (<ids>): ranking differences on
  them include transcription noise; compare with reuse: ["transcript", "dialogue"] to remove
  it`, and one whose transcript is the same but whose dialogue reading differs gives the same
  WARNING about different dialogue readings. When the gate fails and labelled sources scored
  different transcripts, a line under the failures says so: `- note: <n> labelled source(s)
  scored different transcripts (<ids>); these failures may be transcription noise; compare with
  reuse: ["transcript", "dialogue"]`. These warnings and the note never fail the gate or change
  the exit code. A source without labels whose transcript differs is listed but gives no warning:
  its ranking is not scored. Holdout sources are counted (`<n> labelled holdout source(s)`)
  even without `--holdout`, but named only with it. An old results file gives unknowns and no
  warning.
- The same for the analysis audio: `analysis audio identical on N of M sources (K unknown); it
  differs on D`, and a source whose analysis audio differs is listed too, each listed line ending
  `analysis audio identical: no (frames 43680000 -> 43680000, read by ffmpeg -> sound files)`
  (`yes`, or `unknown` for an old results file or a run without the WAV). The analysis audio
  that differs on a labelled tune source whose transcript either run reused REFUSES the gate (no
  PASS or FAIL, exit 4, the refusal names the sources: remove `reuse` from the variant and run
  again: the copied transcript is removed, each side has its own; `--advice` exits 0 as for any refusal; unknown audio
  and sources without labels do not refuse; a holdout source only warns, as it is not gated).
  Two WARNINGs on labelled sources only, that never fail the gate or change the exit code: the
  analysis audio differs and both runs' own transcripts differ (`... the transcript differs
  because the analysis audio does, and ranking differences on them follow both`); it is the
  same and both runs' own transcripts differ (`the same analysis audio gave two transcripts of
  <n> labelled source(s) (<ids>): speech recognition is not repeatable here, unless this change
  alters speech recognition`, which the fixed seed of #2084 should prevent). These two are not given when the two
  variants' `--model` or `--language` differ, or a results file does not record its args: their
  transcripts differ on purpose.
- Resources: per job the status (`ok`, `reused`, `given`, `failed`), seconds, the GPU memory peak,
  the mean GPU use and Ollama's loaded VRAM and models.

## The gate

A FAIL, or a comparison where no source was scored in both runs (the gate is then "not given"),
makes the bench exit 3, so a scoring change can be gated in a script or CI. `--advice` prints the
verdict and exits 0 whatever it is, a refused comparison included. A comparison that is refused
(different editions, schema or overlap rule, a holdout flag that differs, or analysis audio
that changed with a shared transcript) gives deltas only, no gate, and exits 4. The gate checks the tune split only; the holdout is checked by hand at
release. B fails when, over the sources both runs scored:

| Rule | Threshold flag (default) |
|---|---|
| A source that A scored failed, has no result in B or is missing from B | - |
| A source is sure-wrong in B and was not in A | - |
| A bucket's ambiguous rate rose more than the limit | `--gate-ambiguous-pp` (5 points) |
| A tune source A scored was labelled differently in B (see [Variants](#variants-a-vs-b)) | `--accept-relabel` (off) |
| A bucket's summed `keep_top20`, `keep_30` or `ref_30` fell by more than the larger of N ranges and a share of A's sum | `--gate-keep-drop` (1), `--gate-keep-drop-share` (0.10) |
| A bucket's summed `skip_top20` rose by more than N | `--gate-skip-rise` (1) |
| The same two rules on the sums over all buckets (`all`), with limits of their own | `--gate-all-keep-drop` (1), `--gate-all-keep-drop-share` (0.10), `--gate-all-skip-rise` (1) |
| One source's `keep_30` or `ref_30` fell by more than the larger of N ranges and a share of A's value | `--gate-source-drop` (2), `--gate-source-drop-share` (0.25) |
| What a bucket's (or `all`'s) default edit contains, the edit plain `clips` exports: the keeps (`edit_keep`) fell by more than the larger of N and a share of A's count, or the skips (`edit_skip`) rose by more than N | `--gate-edit-keep-drop` (1), `--gate-edit-keep-drop-share` (0.10), `--gate-edit-skip-rise` (1) |
| A bucket's summed `menu_fp_s` rose by more than the larger of N seconds and a share of A's sum | `--gate-menu-fp-rise` (5), `--gate-menu-fp-rise-share` (0.10) |
| A bucket's `menu_recall` fell by more than N | `--gate-menu-recall-drop` (0.05) |
| More of a bucket's menu labels of 2 s or less (too short for recall, which narrows each by 1 s at both ends) have no detected menu span overlapping them | - |
| The paired test's 95% interval of the mean delta AUC reaches below minus the harm margin, with at least N qualifying videos (no-harm; with fewer, a warning; see [Paired test](#paired-test)) | `--gate-paired-harm-margin` (0.03), `--gate-paired-block-videos` (32) |
| With `--claim-gain`: the paired test does not show the gain, or has too few labels to judge | `--gate-paired-gain` (0.05), `--gate-paired-alpha` (0.05), `--gate-paired-category-videos` (3) |

A comparison also prints, under the gate, `ranking not compared for N of M labelled sources: <ids>` for hand-labelled sources in both runs that A has no ranking for (holdout ids, marked, only with `--holdout` and the holdout viewed in both). It is information only and never changes the verdict; a source A ranked and B did not fails the gate as above and is not listed.

Each failed limit is one line naming the bucket or source, the metric, the change and what was
allowed. The short menu label rule needs the count in both files: a results file from before it
has none, so it shows `?` for that rule and passes it; re-run old baselines before trusting it.
The edit rules read the edits each results file already stores per labelled video, so older
files are gated without a re-run; a video whose edits are missing in either file is left out of
them (shown as `?`). The edits' references are reported, not gated.

The 180 s highlights edit (`edit_highlights_keep`, `edit_highlights_skip`) has the same limits
as the default edit but only gives a warning: what users get by default is the `clips` edit.

`keep_top10`, `keep_15`, `ref_15` and `skip_top10` have the same limits as the bucket metrics
above, but only give a warning with the value of both runs. They never fail the gate: the baseline may have been the
weak or lucky one, so look at both values.

No gate is given (only deltas, with a warning) when the runs are of different editions (lite
against full), schemas or overlap rules, or when a source's holdout flag differs between them.

### Paired test

The paired test compares the order of variant A's and variant B's moments on the same labelled
videos, rather than each against random placement:

- Per video, `auc_keep_skip` is the keep-vs-skip AUC (Mann-Whitney) of the 20 best candidates,
  the same top 20 as `keep_top20`, in both runs. Each keep and skip range is placed at the rank
  of the best-ranked of those 20 that hits it (the overlap rule); a range none of them hits is
  below every rank, even when a candidate below rank 20 hits it. A (keep, skip) pair scores 1
  when the keep is placed higher, 0.5 when one candidate is the best to hit both, and 0
  otherwise, including when neither is hit. So returning fewer candidates can never raise the
  AUC, candidates after rank 20 never change it, and dropping a candidate that hits a skip
  still raises it. 1 puts every keep above every skip; 0.5 is chance when every range is hit.
  Two limits remain. A list can gain by bringing more labelled ranges into its top 20, even in
  random order; each skip brought in raises `skip_top20`, which is gated. And one long candidate
  in the top 20 that hits a keep and a skip ties them at 0.5: the mean candidate length line
  shows it; `skip_top20` rises only if the skip was not already in the top 20; no rule gates it.
- A video takes part when both runs ranked it and it has at least 3 keep and 3 skip ranges
  (`--gate-paired-min-keeps`, `--gate-paired-min-skips`). Its difference is d = B's AUC minus
  A's.
- The report prints `Paired (n=11 videos, 214 graded): mean delta AUC +0.031 [-0.004, +0.066],
  p=0.09`: the mean of d, its 95% interval (2000 bootstrap resamples of the videos, seeded with
  the runs' `--seed`) and the two-sided p of a paired sign-flip test (exact up to 16 videos,
  10,000 random flips above). Below it come the per-video change in the `keep_30` share (hits /
  keeps), which is reported only and never gated, the mean d per category with its number of
  videos, and the mean candidate length of each variant. Grades can favour long moments, so a
  gain that comes with much longer candidates may be a length effect.
- **No-harm**, in every comparison: B has to show that it is not worse by more than 0.03
  (`--gate-paired-harm-margin`): the interval's low end must not be below -0.03. This is a
  non-inferiority test, so a wide interval counts against B as well as a clear regression. A
  change that leaves every video's AUC as it was always shows no harm.
  - From 32 qualifying videos on (`--gate-paired-block-videos`), a violation fails the gate.
  - With 6 to 31, the numbers are printed and a violation is a warning only, for example
    `WARNING: no harm not shown (lower end -0.120 < -0.030); a warning while fewer than 32
    videos are graded, ...`. The other gate rules decide and the exit code does not change. The
    reason: with fewer videos the interval is so wide that most changes with no real effect
    could not show no harm either (see the table below).
- **Claimed gain**, only with `--claim-gain` (for example a ranking change or a default that is
  meant to help), judged in full from 6 videos on, whatever the no-harm size. The gate fails
  unless the observed mean is at least 0.05 (`--gate-paired-gain`), p is below 0.05
  (`--gate-paired-alpha`) and no category with at least 3 qualifying videos
  (`--gate-paired-category-videos`) has a mean below -0.03. A smaller category is listed with its
  number of videos and marked "too few to judge". Without `--claim-gain`, a category below -0.03
  is a warning only.
- **Not enough labels to judge**: fewer than 6 such videos (`--gate-paired-min-videos`). The
  report says so. Without `--claim-gain` this is advisory and the other gate rules decide; with
  it, the gate fails. A results file from before `auc_keep_skip` is treated the same way, with
  "not in this results file; re-run the bench".

How much the test can see. These shares are simulated with the bench's own code (2000 trials
per row, per-video differences drawn from a normal distribution with a spread of 0.07 AUC around
the true mean); they are not measured on real grades:

| qualifying videos | the interval contains the true mean | a change with no real effect shows no harm | a true +0.05 passes a claimed gain | a true +0.08 passes | a change with no real effect wrongly passes a claim | no-harm |
|---|---|---|---|---|---|---|
| 6 | 0.86 | 0.29 | 0.18 | 0.43 | 0.011 | warning |
| 10 | 0.90 | 0.34 | 0.45 | 0.87 | 0.010 | warning |
| 15 | 0.91 | 0.43 | 0.51 | 0.95 | 0.004 | warning |
| 32 | 0.93 | 0.69 | 0.50 | 0.99 | 0.000 | blocks |

- A true gain of exactly 0.05 passes a claimed gain about half the time at any number of videos,
  because the rule needs the observed mean to reach 0.05. Only a larger true gain passes
  reliably.
- With 6 videos only six positive differences can pass: one unchanged video already gives
  p = 0.0625 (five videos are never enough).
- At small numbers the 95% interval covers the true mean less often than 95% of the time (86% at
  6 videos, 90% at 10). That makes no-harm slightly easier to pass there.
- So with few videos the test can catch a large loss and confirm a large gain, but it cannot
  tell a small loss from no change: "no harm not shown" below 32 videos usually means "too few
  labels", not "worse". Today only a few labelled sources have 3 keeps and 3 skips, so the
  paired test usually reports "not enough labels to judge".
