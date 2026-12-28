# Storage, slow drives and damaged files

## Disk space

| What | Where | Size |
|---|---|---|
| Models for `events` | `<CUTPOINT_HOME>\models` | about 2 GB (the Ollama vision model is stored by Ollama) |
| Analysis cache | `<CUTPOINT_HOME>\cache` | grows with footage; safe to delete; the sound files of each recording (`sound/`) take about 1.4 GB per hour of a stereo track, so 12.6 GB for a recording of 2 h 17 min with four tracks (`CUTPOINT_SOUND_FILES=0` turns them off; a size cap removes them first); while scene cuts are detected, a temporary proxy of up to about 0.6 MB per source second (16:9; up to 1 MB for 10-bit video, more for portrait), removed after the scan |
| Staged copies | `<CUTPOINT_HOME>\stage` | a full copy of each staged source; `cutpoint stage --clear` frees it |
| Projects | `projects_dir` | clips and finals are re-encoded video |
| 360 stitches | `pano.stitched_dir` | about 54 GB per hour of footage |

If the system drive is small, move things: `CUTPOINT_HOME` for everything, or
`projects_dir`, `stage_dir` and `pano.stitched_dir` individually
([Configuration](../configuration.md)). `cutpoint stage` refuses a copy that would leave less than
5 GB free.

## Footage on slow or network storage

Every pass over a source reads it again: audio extraction, scene proxy, OCR decode, model
frames and clip export. On a network share, a USB disk or a cloud-synced folder this adds up.
Copy the sources to a local disk once:

```powershell
cutpoint stage D:\Videos\session1        # files and/or folders; --exclude GLOB
cutpoint stage --list                    # what is staged and how long each read took
cutpoint stage --clear                   # delete the copies
```

After that, every ffmpeg and ffprobe read of a staged source uses the local copy. Projects,
caches, manifests and timelines keep the original path, so clearing the stage only makes reads
slow again. Files already staged with the same size and modification time are skipped.

Notes:

- `stage` does not resume a partial copy after a network drop; the next run restarts that file.
- If the footage is too large to stage at once, process it in parts: stage part A, run
  `analyze` and `events`, `cutpoint stage --clear`, stage part B, then run the whole set. The
  caches of part A carry over.
- Moved footage? Use `source_remap` in `config.json` to read from the new location without
  re-analysing ([Configuration](../configuration.md#source_remap-and-source_remap_exclude)).
- `crashes` and `events` skip sources that are offline or moved (warning `footage not reachable`)
  and fail with `No footage of <project> is reachable` if none is. Reconnect the footage and rerun.
- If the original path is gone but `source_remap` maps it to an existing location, `analyze`,
  `crashes` (default `--reanalyze`) and action-cam `events` read from the new location and re-analyze.
- They instead warn `path(s) not found where analyze recorded them, even through source_remap
  ...; highlights.json left unchanged` and exit 0 when re-analysis would fail, drop a source or
  re-key one: for example a file moved out of a folder input that still exists, or a 0.1.0
  project that recorded the copy path. Rerun `analyze` on the new location, then
  `crashes`/`events` (they match sources by path).
- Projects analyzed before inputs were stored as absolute paths keep relative ones until
  `analyze` runs again.
- Action-cam telemetry reads only the metadata and GPMF chunks, but over slow storage staging
  still helps. Crash detection reads only the telemetry
  track and needs no staging.
- `stage --clear` with inputs clears each input on its own; an input that no longer exists, also
  through `source_remap`, clears the copies recorded under its path. An input with no copies gives
  a warning, and the others are still cleared.

## Preview slow to start in `cutpoint ui`

When the preview player waits for data over 5 s, a note over the picture names the likely
reason: the project folder is on a network or external drive, or the video is a fragmented MP4 (as some
cameras and screen recorders write it), which the browser opens in hundreds of small reads.
Short clips in Play sequence show it most. The note goes once playback starts. To make it faster,
keep `projects_dir` on a local disk, or remux the video into a plain MP4
(`ffmpeg -i in.mp4 -c copy -movflags +faststart out.mp4`) and use that copy.

## Flaky network links while writing

If the link drops during long writes, keep writes local and copy once:

1. Export clips and finals to a local folder: `cutpoint clips ... --out <local dir>`.
2. Copy to the network location under a temporary name, verify the size with ffprobe, then rename.
3. Run `assemble` with a local `--out`.

## Read errors and damaged files

A failing disk or damaged file can make ffmpeg exit successfully with a silently truncated
output. Cutpoint checks for this.

- `analyze` warns with the file name, the approximate failure time and how much was not
  analysed, and records `read_errors` for that source in `highlights.json`. Analysis of that
  source stops at the failure.
- `analyze --recover` probes a few seconds of audio at growing distances past the failure,
  and resumes at the first readable point as an extra virtual source. No copy of the video is
  made, and times stay absolute in the original file.
- `clips` checks each export for truncation, retries the read once, and re-encodes to end
  cleanly if it is still short, with a `read_error` record in `manifest.json`.
- `events --avoid "GLOB@START-END"` keeps a range from ever being decoded.
- On Windows a bad sector often shows up as `Error during demuxing: Permission denied`.
- A truncated clip is re-encoded to end cleanly with `failure_time` set in its `read_error`
  record; a resumed export encodes such a clip again.
- A clip of full length is kept even when ffmpeg printed read errors; its `read_error` record
  then has `failure_time` null and only the messages.

Best fix: copy the file to a healthy disk (or let `cutpoint stage` do it) and point
`source_remap` at the copy.

## Joined recordings that stop halfway

A `.ts` or `.mpg` recording joined from several (a restarted recorder, files appended to one
another) can have timestamps that jump back at each join, so it looks half as long as it plays.
Cutpoint finds this and reads a stream copy remuxed into the cache instead (an INFO line naming
the jumps, the `timeline_remuxed` warning). The copy needs free space of about the recording's
size in the cache folder; without it a WARNING (`timeline_remux_failed`) says only part of the
file may be read, and no clip from its first join on (after a jump back, from the first time that occurs again) is exported. Free space and run again (an export started from `cutpoint ui` is a new run and tries the copy again, so no restart is needed; the workspace shows a notice on the recording until a copy exists), or delete the cache folder of sources you no longer
use (the copies are kept until the cache is cleared; `cutpoint stage --clear` does not remove
them).

A smaller forward gap in the timestamps (under 10 s) needs no copy: the analysis audio and the
waveform hold silence for it, so the audio stays as long as the video. An analysis audio made
by an older version that left such a gap out (a false READ ERROR with no ffmpeg message, and a
transcript a few seconds early after the gap) is extracted again once, with an INFO line.

## Left-over folders

- A file of yours that took the name of a new clip, its `.srt` or `manifest.json` during a run is
  never replaced; it stops every later run that needs that name until you move or rename it.
  After that, `extend` in place makes the clip again only if the stopped run had finished it,
  else it is left out with `missing_clips`.
- A lock from a run on another computer (a network folder) is not taken over: delete
  `.<folder>.cutpoint-lock` by hand if no run is active. A take-over leaves a
  `.<folder>.cutpoint-lock.*.takeover` file: delete it only when no run is active.

## The cache keeps a folder

- A folder counts as used when a run reads or writes it; older folders count from their last
  write. On Windows a folder with an open file stays, and so does a folder that cannot be read in
  full.
- A source that is offline keeps every folder named after it (`--all` removes them).
- With `--max-size`, a folder used a minute before a running run took its run lock stays. When
  that keeps the cache over the cap, `cache_over_cap` names the oldest such lock file, which a
  run on another computer may have left: delete it if no run is active.
- The profile discovery cache (`activity`) and the 360 check cache (`pano_vl`) are not removed by
  age; `--prune` removes only their files of an older prompt or format version (`stale` in
  `--json`). The timeline index drops the entries of removed folders unless another run is
  writing it.
- A running `cutpoint ui` uses new staged copies, and a changed `stage_dir` or `source_remap`,
  without a restart.

## Docker volume from the 0.2.0 image

The 0.2.0 image ran as root, so an existing `cutpoint-data` volume is root-owned and newer images
fail with `Permission denied` on `/data`. Fix the volume once (use the build-arg uid:gid instead
of `1000:1000` if you changed them):

```bash
docker run --rm --user 0 --entrypoint chown \
  --mount source=cutpoint-data,target=/data cutpoint -R 1000:1000 /data
```
