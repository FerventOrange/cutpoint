# Known limits

Things Cutpoint does not handle yet, or handles only in part. Most are rare or have been seen
only in generated test media. Each line names the issue it came from, and is removed when the
limit is fixed.

## Gameplay and kill feed

- A popup line "<kill word> by <name>" is kept apart from your own kills only when the word is the English "by"; in another language such a line can count as your own kill. (#1582)
- A solid kill icon that fills most of the space between two names can go unseen, and that feed row then gives no kill. Seen only in generated test images. (#1608)
- During HUD discovery, a small text log just under a much larger banner can be merged into the banner's region. Seen only in generated test images. (#1609)
- When one kill-feed row is read as a kill, then for a few seconds as a notice, then as a kill again, it can count as two kills. Seen only in generated tests. (#1675)
- When a kill's feed row was read as two separate notices before the kill itself was read, the earlier notice can stay as an extra event next to the kill. Seen only in generated tests. (#1680)
- Two kill-feed rows that overlap on screen can be read as one line when the text is very small, as on a low-resolution or letterboxed video; their kills can then be merged or missed. Seen only in generated tests. (#1681)
- A kill feed whose rows fade out within seconds, in the same screen region as stream chat, can be dropped together with the chat, so its kills are lost. No real footage like this has been found. (#1700)
- Without a preset's own `kill_words`, only "killed", "eliminated", "destroyed" and "assist" count as kill words, so a kill-feed line such as "shot down" or "crashed" gives no kill. Feeds like that are untested on real footage, as none has been found. (#1225)
- When the vision model does not answer, the reminder that a HUD discovery was cut short says to check that it is running. It says the same when the real cause is a missing or rejected key of a hosted model, or a model without the abilities needed. (#2162)
- A discovered HUD preset whose `source` was changed by hand so that it is no longer "discovered" keeps its cut-short mark and is never discovered again, although the reminder says it will be. (#2162)
- After a reload, the workspace shows the cut-short reminder only in the warnings of the job that gave it, not from the saved `settings.discovery_cut_short`; a plain `rerank` copies that record without a warning. (#2162)

## Talk

- The transcript goes to the dialogue reader as plain lines, so speech that sounds like an instruction to the model can change which talk stretches are marked funny or heated. Nothing else in the analysis is affected. (#1142)
- A recording gets the same transcript on every fresh analysis only on the same machine with the same GPU driver and library versions, whatever else is analysed with it; another GPU, driver or faster-whisper/ctranslate2 version can give a different one, and so can, when Whisper runs on the CPU, another number of CPU threads (a different machine, or `OMP_NUM_THREADS`). The first fresh analysis after this fix can also differ once from a transcript cached before it. (#2081)

## Vision

- Hosted Vision models are sent no fixed seed, so their ratings of the same moments can differ between runs. Ollama ratings repeat with the same model setup; use Ollama when you need repeatable ratings. (#1866)

## AI Chat

- The pause-removal offer that code adds after "tighten it" or "cut the dead air" is held back when the message negates or says keep and the English patterns read no pauses request, so "no more dead air please" or "keep it tight" get only the model's reply; "leave the silences in", and negations in other languages, can still get the offer. (#1462)
- For ops other than `snap`, a result line calls a clip "lengthened" or "shortened" by its range in the source, so a trim outward that stops the export from adding its usual tail can read "lengthened" when the exported clip got shorter. (#2164)
- An abbreviation that ends in a period ("Dr.", "e.g.") counts as a sentence end, for the `snap` op as for the ops that cut ranges. (#2164)
- A transcript where only some words carry punctuation gets no pause fallback, so the `snap` op finds no sentence end inside a long stretch without punctuation. (#2164)
- When a `fit_to` comes short of the length asked, its result line can leave out the speech or event that kept a plain clip whole and name only exact clips or clips at their shortest; the edit itself is right. (#1886)
- When an event and its reaction keep a clip from giving its share, the result line of a `shorten` that comes short can say the rest would cut into speech, also where there are no words; the edit itself is right. (#1864)
- A `shorten` of a plain clip inside one long word (no pause to cut at) can store an end far later than the clip's own, near the end of the word, and keeps it fixed: a 3 s clip inside a 35 s word got an end 27 s later. The planned clip still gets shorter, but with smart tails and speech-aware cuts turned off afterwards it exports at that length. (#1863)

## Rerank

- After a cache prune followed by a `cutpoint analyze` that stopped before its event layers, `cutpoint rerank` can rank without the visual moments and not say so. Run the same `cutpoint analyze` command again (same inputs, `--out` and `--style`) and let it finish to get them back. (#1918)
- After a cache prune followed by such a stopped `analyze`, a source with sound can be taken as silent, so `cutpoint rerank` asks for no new voice analysis and ranks without it. Run the same `cutpoint analyze` command again (same inputs, `--out` and `--style`) and let it finish to get it back. (#1918)
- When the visual layer decodes no frames of a source, `cutpoint rerank` asks for a new analysis every time, even right after one. Re-ranking that project then needs `--analyze`. (#1918)
- When the HUD text reading finds no region inside a source's frame, a later `cutpoint events` run without the OCR layer makes `cutpoint rerank` ask for a new analysis although the reading ran. (#1918)
- When crash detection skips a source whose inputs do not load (a warning says so), that source still counts as checked, and `cutpoint rerank` ranks it without crash moments. (#1918)
- In a project whose `events.json` was written by Cutpoint 0.7.0 or earlier, a source file replaced later still counts as checked for crashes. Run `cutpoint events <project> --layers crash` after replacing a source. (#1918)

## Sound and timing

- When a recording holds two copies of the same audio track that were encoded separately (two AAC encodes of the same sound), both are often kept in the mix, so that sound plays louder. Bit-identical copies, as OBS writes them, are left out. (#1865)
- A clip export from a recording without sound files (not analysed yet, removed by the cache limit, incomplete, made by another version of Cutpoint or from another copy of the recording) makes them first, for the whole recording also when only a short clip of it is exported: on a synthetic 10-minute recording with two 48 kHz stereo AAC tracks (Linux, local disk) that took about 1.5 s per minute of recording for an MKV and 0.5 s for an MP4 or TS (a synthetic recording with a small picture; MKV and TS are read whole, so a real one takes about as long as reading the file), and 0.46 GB of cache (about 1.4 GB per hour per stereo track); a large MKV or TS recording is read whole once, which takes about as long as reading the file (55 to 70 s for a 47-minute five-track recording of 3.9 GB, measured on Windows). Without room on the drive for them the export reads the recording's sound, with one WARNING. The sound files are made in one pass that is not watched for a stall the way an ffmpeg run is: a drive that stops answering stops it as it stops `analyze`; Ctrl+C stops it at once. (#1978)
- A clip takes its sound from the recording's sound files only when they can be used: from one whose sound did not all decode in more places than its sound files list (over 1000 failed packets in a track that has some sound), or one with a track of more than two channels whose sound file names no speakers (for example an AAC 5.1(side) track as some encoders write it), the sound is read from the recording, where a silent clip of a `.ts` or `.mpg` with several audio tracks can still get a `sound_unconfirmed` warning. (#1978)
- A gap in the sound of one audio track while another track of the clip sounds gets no `sound_gap` warning (for example a microphone track that lost its packets under game sound); a recorder that stops writing every audio track at once in silence still gets one for each clip in which it is silent for one continuous stretch of over half a second. (#1957)
- Where every audio track of a clip's mix is damaged at the same place, the clip's `sound_damaged` warning names each track but it gets no `sound_gap` warning, although it is silent there. (#1978)
- A clip cut across a place where the recording's sound changes its channel layout (seen on a `.ts` joined from stereo and mono parts) gets more sound than it is long, with a silent stretch at the change as long as the clip ran before it: a 6 s clip whose sound changes 2 s in had 8 s of sound, 2 s of it silent, measured on ffmpeg 6.1 and 9, with the sound files on or off. A clip that does not cross a change is right. The analysis hears the same added silence at every change (a 30 s recording with two changes was heard as 60 s), so what it finds after the first change is not where it is in the recording. (#1978)
- The sound files list at most 1000 gaps of an audio track; in a recording whose audio timestamps jitter so much that the list is full (about 5 minutes of such a recording), a clip from later in it gets no `sound_gap` warning for a hole in its sound. Its sound is still exported as the recording has it. (#1978)
- The preview of a joined `.ts` or `.mpg` recording that needed a repaired stream copy reads the recording itself, so its picture and sound follow the recording's own clock, while its export follows the repaired copy's; such a preview, and its audio level under the filmstrip, never take their sound from the sound files.
- When `cutpoint ui` cannot read where a recording's audio tracks start (a WARNING says so), the preview made before under the right name can be kept but not used, so the preview is encoded once more under another name; the next run that reads the starts deletes that copy. It costs time and disk space only. (#1921)
- With `--compress-peaks`, the loudness that sets the compression of a clip of a recording whose sound files cannot be made or used is measured from the recording's own sound, as its export reads it (a 360 clip from its planned start, which its render moves up to the next whole frame: up to one frame later). A clip whose sound comes from the sound files is measured from them (a 360 clip over the span its render reads), at the rate of its tracks (a 44.1 kHz track is measured before the export resamples it to 48 kHz, within about 0.1 LU). Sound files removed by the cache limit after a clip was measured from them, but before its export, make that clip export the recording's own sound with the compression measured from the files. (#1978)

## Clips and project folders

- Deleting a project keeps the finals, their subtitles and timelines, and the `<clips>_qa` folders that a version of Cutpoint before the record of written files (`.cutpoint-written.json`) made: they are listed as made by an older version, and you remove them by hand. (#2058)
- In a folder set to be case-sensitive on Windows, a copy of a recorded final with the same size and modification time, under a name that differs from it only in case, is taken for the recorded final and deleted with the project. (#2058)
- A clip of a `.ts` or `.mpg` recording made with intra refresh (no full key frames, as some low-latency encoders write) whose refresh period is longer than 2 s can start with a still of its first whole frame, for up to that period, when it starts soon after a refresh began; a frame taken from it there can be that frame too. Seen only in generated test media. (#2091)
- A preview window of a `.ts` or `.mpg` recording whose key frames are more than 12 s apart can start on a later picture when its key frames cannot be read; with key frames up to a minute apart, a window takes a little longer to build (about 2 s on a 1080p60 file). (#2091)
- In a preview window of a 60 fps recording, the first four or so frames step through the picture at half speed before the preview runs at its 30 fps; the picture then sits about 50 ms behind the sound. Seen in the review of #2094; older than it.
- The stall check of a clip export watches ffmpeg's CPU and disk activity, so an ffmpeg that hangs while it keeps the CPU busy is stopped only at the time limit (20 times the clip's length, at least 10 minutes). A wrapper script, shim or launcher used as ffmpeg (`CUTPOINT_FFMPEG`, a Chocolatey or Scoop shim) is watched and stopped together with everything it starts; a wrapper that keeps starting processes (a sleep loop, for example) hides a stall until the time limit, and one that starts ffmpeg in the background and ends at once is not watched at all. A process a wrapper leaves holding its output open keeps the run from ending until that process ends, the stall check stops it (when it shows no activity) or the time limit does; the time limit also ends such a run when the stall check could never see that process (it started just as the wrapper ended). On macOS that activity is not read yet: there only the time limit applies, and stopping reaches the processes ffmpeg's process still has as children (not those a wrapper that already ended left behind). The clip export, with the loudness measurements of `clips --compress-peaks`, and the runs of `assemble`, with its own measurements (the loudness of the final after each pass, `--compress-peaks`), are watched; the 360 render is not watched. (#2088)
- A hung ffmpeg or ffprobe that the run itself waits for is killed within a few seconds of Ctrl+C. During the frame grabs of analysis and the loudness measurements that plan an export, Ctrl+C kills their ffmpeg at once (a plan of a single clip: within a few seconds, as any run). (#2088, #2117)
- Ctrl+C takes effect only once each ffmpeg running there has ended during the frame grabs of AI Chat's watching (they get no Ctrl+C), and during the frame grabs of analysis for an ffmpeg started through a wrapper script (only the wrapper is killed) or a grab that is held up outside ffmpeg, and during the loudness measurements that plan an export when `CUTPOINT_STALL_TIMEOUT=0` for an ffmpeg started through a wrapper script (only the wrapper is killed). (#2117)
- Ctrl+C in the instant an ffmpeg or ffprobe is being started can still leave a process behind in one narrow case: inside the system call that creates it, before Cutpoint holds it. The window lasts a few instructions. (#2088)
- An ffmpeg under the stall check (a clip export, an `assemble` encode, the loudness measurements that plan an export) and whatever it started end with Cutpoint on Windows, also when Cutpoint itself ends without stopping them (a crash, ended in Task Manager, its console window closed); with `CUTPOINT_STALL_TIMEOUT=0` this does not apply. On Linux and macOS a Cutpoint that is killed outright (`kill -9`, a crash) leaves them running until they finish (an ffmpeg 7 or later may end sooner, at its next message to Cutpoint). Ctrl+C and Stop in the browser workspace end them on every system.
- An `assemble` that is killed outright (the process ended by the system or a task manager; not Ctrl+C and not Stop in the browser workspace, which let it clean up) can leave hidden files beside the final whose names start with a dot and the final's name, such as `.final.part.mp4`, `.final.stage.mp4`, `.final.part.graph.txt` and `.final.part.concat.txt` (also with `.stage` for `.part`) and a `.final.part.fadecopy` folder. A later run writes under other names and does not remove them; you delete them by hand. Older than #2088.
- On Windows, a run whose own lock file other runs were reading at the moment it finished may leave the lock behind with a WARNING; other runs see the folder as busy until that run's process has ended, then take it over; a lock left by a run on another computer stays until you delete the lock file. (#2138)
- A `sound` value in an interrupted export's record that Cutpoint does not write (edited by hand, or from a newer version) is copied into `clips/manifest.json` unchecked, for a flat clip and for a 360 clip. (#2115)
- When a graphics-card encoder was chosen automatically and one piece of a fade join stalls, that piece is made again on the CPU and no longer matches the others, so the whole video is encoded again: the result is right, the join takes several times longer. (#2088)
- In the workspace's project menu, a link that loops back on itself is not marked "(damaged)". (#2163)
- A project file that can never be read (its permissions, a network share that stays down) is never marked "(damaged)": each load of the project list tries it again and can wait up to the shared 2 s for it. (#2163)
- The first load of the project list after `cutpoint ui` starts reads every project's analysis file once, so it takes longer with many or large projects; later loads use a cache. (#2163)
- When a damaged `ui/exports.json` was kept aside and the new record then cannot be written (a full disk), the earlier record stays aside until the next export, and Extend and Assemble ask for an export first. (#2168)
- Two `cutpoint ui` servers on one projects folder can lose each other's entry in `ui/exports.json`; no file is lost. (#2168)
- Save sequence writes over a `ui/review.json` that holds valid JSON which is not an object; Cutpoint itself never writes such a file. (#2168)

## 360

- `360 qa` holds no lock on its output folder: two runs into the same folder at the same time can interleave their files. (#2112)
- A QA output folder that cannot be listed is treated as having no record kept aside, so the check that refuses such a folder passes it. (#2112)
- `360 qa` looks up each clip in `manifest.json` by its exact name, so on a disk that lists accented names decomposed (HFS+) a clip with such a name finds no entry: it is left out of the check without a warning, and a folder of only such clips stops with "no rendered clips". (#1925)
- A 360 clip that an older version exported silent because its sound could not be read gets no `"sound"` mark in the manifest when a newer version takes it over from an interrupted export. (#2115)
- The 360 export of a recording without usable sound files has no "sound could not be confirmed" case: where a flat clip of a `.ts` or `.mpg` recording with several audio tracks is exported silent and marked `"unconfirmed"`, a 360 clip whose sound cannot be confirmed and that ffmpeg then fails to write for lack of audio ends with that ffmpeg error. (#2115)
- When one lens file of a 360 recording is cut off and the clip's sound comes from that same file, the sound stops a frame after the picture without a fade-out. (#2157)
- A lens file of a 360 recording that is valid but shorter than the other is reported as a read error at its end. (#2157)
- A damaged stretch in the middle of a recording, where the file goes on afterwards, makes the picture stand still for about two seconds in a clip, flat or 360, without a warning: the errors ffmpeg's decoder reports there are not counted as read errors. (#2157)

## Install and CI

- The Ollama model download in the workspace shows the percent of the largest layer only: a model whose second layer is as large as the first, or whose large layer comes after a small one, stays at 99 % during that layer, with the layer named beside it. (#2165)
- The missing-models banner hides the Ollama model when vision is off or the Vision role is a hosted provider, but activity detection can still ask a local Ollama then. (#2165)
- One job runs at a time in the workspace, so an analysis is refused while a model downloads; start it again when the download ends. (#2165)

## For contributors

- Boxes are grouped into text rows in three ways that give different results: `_lines` and `_frame_lines` in `events/discover.py` and `by_centre` in `events/feed_parser.py`. Merge them only with a bench run that shows no lost events. (#1266)
- The reuse key of a saved 360 camera path is built in three places (`pano/render.py` `PanoExporter.path_for`, `pano/cli.py` `_plan_key`, `pano/candidates.py` `path_key`), so about 14 tests in the `tests/test_pano_*.py` files and `tests/test_project_activity_prompts.py` check the same rule at each one. Once the keys are one function, keep one key test and one wiring test per caller. (#1279)
- `MENU` is defined in `events/menu_rules.py` and imported by name into `events/ocr_read.py`, so a test that changes it must patch both modules. The check that `import cutpoint.cli` loads no heavy module (`tests/test_cli_smoke.py`) is marked `slow`, so the fast suite skips it and only CI runs it. (#1282)
