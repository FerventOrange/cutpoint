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
15% or 30% of the video), each against a random control ("beats noise").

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
uv run --offline python scripts/bench.py manifest.json --variant base: --variant novis:--no-vision
```

```json
"variants": [
  {"name": "base", "args": []},
  {"name": "novis", "args": ["--no-vision"]}
]
```

Caches: Cutpoint's cache keys on the source and on cache versions, not on the code. A shared
cache is right when variants differ only in options (`--no-vision`); to compare two code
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
cache has none of these files (the error names the baseline's cache and says how to run it again) instead of running
without them. The copied files' hashes are part of the variant's reuse stamp, so a changed
baseline transcript runs the variant again. `reuse` needs a `cache` of its own for the variant
(with a shared cache it has no effect, and the bench says so), is not allowed on the baseline and
is a manifest field only (not in `--variant`). A variant that reuses the transcript but has a
different `--model` or `--language` than the baseline gets a WARNING naming the option: the
baseline's transcript is used anyway.

The first variant is the baseline; each other one is compared against it. Without variants
there is one, `base`. `--compare A.json B.json` compares two earlier results files the same way
and prints the comparison (it writes no file); a file that is not a bench results file is an
error (exit 2). It warns when the editions, schema, overlap rule, seed or number of control runs
differ. Each results file records per source its category, its `also` list (only when given),
bucket, holdout flag and the sha256 of its label and menu label files: a source where these differ between the two runs was labelled differently,
so it is named in a warning and left out of the comparison and the gate. The holdout is
compared only with `--holdout` (and when both runs viewed it).

## The report

Each run writes `<bench>/results/<timestamp>-<variant>.json` per variant and
`<timestamp>-report.md`, and prints the report:

- Per variant, detection (tune split) per bucket: sources, right (sure and the labelled
  category), ambiguous, sure-wrong (sure and another category: these get the wrong style with no
  fallback), accuracy, ambiguous rate, and the confusion: per detected category the sure count and
  `+N?` ambiguous ones. Sure-wrong sources and sources without a detection (a failed run) are
  listed.
- Per variant, ranking per bucket: `keep_top10`, `keep_top20`, `skip_top10`, `skip_top20`,
  `keep_15`, `keep_30`, `ref_30`, each summed over the labelled videos as hits/labels, and how
  many videos' `keep_30` beats noise.
- Per variant, with menu labels, menu time per source and per bucket (menu, tp, fp and fn
  seconds, precision, recall) and each source's false and missed spans of 1 s or more.
- With `--holdout`, the same for the holdout, apart.
- Per comparison, the per-bucket deltas (accuracy, ambiguous rate, sure-wrong count, the ranking
  sums and the menu seconds as A -> B), the sources that changed, and the gate verdict.
- Resources: per job the status (`ok`, `reused`, `given`, `failed`), seconds, the GPU memory peak,
  the mean GPU use and Ollama's loaded VRAM and models.

## The gate

A FAIL, or a comparison where no source was scored in both runs (the gate is then "not given"),
makes the bench exit 3, so a scoring change can be gated in a script or CI. `--advice` prints the
verdict and exits 0 either way. A comparison that is refused (different editions, schema or
overlap rule) gives deltas only, no gate, and exits 0. The gate checks the tune split only; the
holdout is checked by hand at release. B fails when, over the sources both runs scored:

| Rule | Threshold flag (default) |
|---|---|
| A source that A scored failed, has no result in B or is missing from B | - |
| A source is sure-wrong in B and was not in A | - |
| A bucket's ambiguous rate rose more than the limit | `--gate-ambiguous-pp` (5 points) |
| A bucket's summed `keep_top20` or `keep_30` fell by more than the larger of N ranges and a share of A's sum | `--gate-keep-drop` (1), `--gate-keep-drop-share` (0.10) |
| A bucket's summed `skip_top20` rose by more than N | `--gate-skip-rise` (1) |
| A bucket's summed `menu_fp_s` rose by more than the larger of N seconds and a share of A's sum | `--gate-menu-fp-rise` (5), `--gate-menu-fp-rise-share` (0.10) |
| A bucket's `menu_recall` fell by more than N | `--gate-menu-recall-drop` (0.05) |
| Fewer of a bucket's videos beat noise on `keep_30` | - |

`keep_top10`, `keep_15` and `skip_top10` have the same limits as the metrics above, but only give a
warning with the value of both runs. They never fail the gate: the baseline may have been the
weak or lucky one, so look at both values.

No gate is given (only deltas, with a warning) when the runs are of different editions (lite
against full), schemas or overlap rules.
