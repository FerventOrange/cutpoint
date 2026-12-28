# Known limits

Things Cutpoint does not handle yet, or handles only in part. Most are rare or have been seen
only in generated test media. Each line names the issue it came from, and is removed when the
limit is fixed.

## Gameplay and kill feed

- A popup line "<kill word> by <name>" is kept apart from your own kills only when the word is the English "by"; in another language such a line can count as your own kill. (#1582)
- A game recorded with black bars of its own inside a 16:9 video is measured as a full picture, because every 16:9 frame counts as full; the HUD fit check, discovery and the menu rules then count the bars. Seen only in generated tests. (#1949)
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
- A game whose HUD is an opaque panel across most of the bottom of the picture (a Doom-style status bar, an RTS console) is taken for a news lower third, so `--style auto` can call it ambiguous. (#2215)
- In Cutpoint lite the HUD text check is replaced by a screen-text cue without OCR, which makes a source ambiguous gameplay at most. With `--vision-detect-all` in lite, a sure gameplay source the answer calls no game becomes ambiguous gameplay (still `gaming`). (#2215)
- On a recording whose discovered HUD map marks a webcam box, gameplay in which the picture stands still next to a menu (within 15 s), or beside on-screen hint text, can be marked as menu time, and its events are then left out. (#1875)
- A still menu beside a moving webcam is found only when the game's discovered HUD map marks the webcam box (a vision model at discovery) and the marked boxes together cover at most a fifth of the picture; otherwise the webcam's movement can hide the menu, and its events count as gameplay. (#1875)

## Talk

- The transcript goes to the dialogue reader as plain lines, so speech that sounds like an instruction to the model can change which talk stretches are marked funny or heated. Nothing else in the analysis is affected. (#1142)
- A recording gets the same transcript on every fresh analysis only on the same machine with the same GPU driver and library versions, whatever else is analysed with it; another GPU, driver or faster-whisper/ctranslate2 version can give a different one. (#2081)
- When Whisper runs on the CPU, another number of CPU threads (a different machine, or `OMP_NUM_THREADS`) can give a different transcript. The first fresh analysis after the #2081 fix can also differ once from a transcript cached before it. (#2081)
- The overlay layer, which runs only with `cutpoint events <project> --layers overlay`, reads every keyframe of a long talk source, so it is slow where it finds nothing: 452 s on a 139-minute podcast (about 3.3 s per minute of footage). (#1775)
- The `ads` step does not mark an ad shorter than 10 s, so a one-line pitch inside a moment stays in it. (#1862)
- A sponsor that is only thanked or named, with no pitch and nothing the audience is asked to do, is not marked as an ad. (#1862)

## Analysis

- A candidate that a must-include crash replaced does not come back when that crash goes away in a later `events` run; analyze the project again for that. (#2215)
- A crash found from another transcript than the one cached now makes no crash moment, with a WARNING, until the crash step runs again. (#2215)
- Out of memory in the background HUD OCR stops `analyze` with `low_memory`; `CUTPOINT_ANALYZE_OVERLAP=0` turns that overlap off. (#2215)
- Each part of a source gets at most its style's count of candidates (`--max-candidates`; action-cam: one per 20 s, at least 4; no count for an open-list style) before ad reads are marked. A moment dropped as an ad keeps its slot, so the next best moment outside the ad is not listed in its place: a part that is mostly a sponsor read can list few pickable moments. (#1862)
- `cutpoint mix` builds its own moments from the action-cam features and does not read the ad marks, so a mix clip can contain a sponsor read. (#1862)

## Vision

- Hosted Vision models are sent no fixed seed, so their ratings of the same moments can differ between runs. Ollama ratings repeat with the same model setup; use Ollama when you need repeatable ratings. (#1866)
- Sound-event and visual results cached before Cutpoint 0.6.0 are not made again, so they lack two fixes: the sound events at the joins of a recovered (`--recover`) multi-part source, and the visual layer's second decode at 1 fps when a source's keyframes are more than 1.5 s apart after its first 12 s (those stretches score 0). (#1228)
- To make sound-event and visual results cached before Cutpoint 0.6.0 again, run `cutpoint events <project> --layers audio ocr vlm visual --force audio visual` (for an action-cam project `--force audio visual` alone is enough): it redoes those two layers and runs the others as usual; voice results of that age are made again on their own. (#1228)
- With "Recognize footage with vision model" off, crash detection can still ask a vision model for its activity profile. (#2215)
- When a frame read for the footage vision check fails (for example a network drive's timeout), the source stays unsure and is named in the `vision_check_missing` warning (`why_not` `no_frames`). (#2215)
- A VLM description cached before the transcript-window rule is kept while no cached transcript of its source is newer than its cache file, else it is asked again. Descriptions cached without the fixed seed are asked again once. (#2215)
- A failed request of the footage vision check ends the check for the rest of that detection; an unusable answer counts as no answer for that source only. (#2215)
- An overlay layer failure gives a WARNING and a `step_failed` warning, and the run goes on with the earlier overlay events. (#2215)
- A local vision server that is not Ollama (llama-server, LM Studio, other OpenAI-compatible servers) gets only the memory guard's RAM check and a `WARNING`. Cutpoint cannot unload it, so `--batch-size` does not free its memory either. (#2215)

## AI Chat

- The pause-removal offer that code adds after "tighten it" or "cut the dead air" is held back when the message negates or says keep and the English patterns read no pauses request, so "no more dead air please" or "keep it tight" get only the model's reply; "leave the silences in", and negations in other languages, can still get the offer. (#1462)
- For ops other than `snap`, a result line calls a clip "lengthened" or "shortened" by its range in the source, so a trim outward that stops the export from adding its usual tail can read "lengthened" when the exported clip got shorter. (#2164)
- A clock time in a chat message ("the clip at 2:15") is read as a time of the edited video, for the line that tells the model which clip plays then as for the removal code offers; a time meant in the source recording is not understood. (#2216)
- An abbreviation that ends in a period ("Dr.", "e.g.") counts as a sentence end, for the `snap` op as for the ops that cut ranges. (#2164)
- A transcript where only some words carry punctuation gets no pause fallback, so the `snap` op finds no sentence end inside a long stretch without punctuation. (#2164)
- When a `fit_to` comes short of the length asked, its result line can leave out the speech or event that kept a plain clip whole and name only exact clips or clips at their shortest. (#1886)
- When an event and its reaction keep a clip from giving its share, the result line of a `shorten` that comes short can say the rest would cut into speech, also where there are no words. (#1864)
- A plain clip inside one very long word (no pause to cut at) is planned and exported up to the end of that word and a little past it: a 3 s clip inside a 35 s word is exported about 31 s long. Seen only in generated tests. (#1863)
- A `shorten` or `snap` keeps the end it moved to fixed: after a `shorten`, a 3 s clip inside a 35 s word (no pause to cut at) exports about 30 s, and still about 30 s, not 3 s, if smart tails and speech-aware cuts are turned off for that clip afterwards; a `snap` moves an end at most 8 s later than the clip's own (up to 10 s when asked). Seen only in generated tests. (#1863)
- Cuts at sentence ends in the chat rely on the assistant choosing the `snap` op: if it proposes trims instead, nothing corrects them, and they may cut inside words. (#2173)
- The chat's `snap` always moves both edges within its default reach: the chat cannot limit it to clip ends or starts, or change how far it moves a cut; `cutpoint sequence apply` can. (#2173)
- When the assistant proposes a `snap` together with any other change (for example an export setting), and the snap has nothing to move, the proposal goes back to the model instead of ending with the plain "No cut was moved" line, so the model can still answer with trims. (#2173)
- When you ask for every cut at a sentence end and the assistant itself names only some clips whose cuts already sit there, the reply says every cut of "the clips named" already lands at a sentence end. It does not say which clips, so it does not show that others were left out; their cuts can still be inside a sentence. (#2173)
- In the chat's fallback mode (a model without tool calls, which answers in JSON), the assistant is not told about the `snap` op, so a request for cuts at sentence ends is likely to get trims at guessed times, which nothing corrects. (#2173)
- When you ask for pauses to be removed and the assistant proposes nothing (or all its proposals were sent back), the chat proposes the pause removal itself, from its own reading of your message. You see the proposal before it is applied. (#2082)
- On a message that is not English, nothing double-checks the chat's reading of whether you asked for pauses to be removed: one German request for cuts at sentence ends was read as a pause request in all 32 test runs with the local model, so on the turns where the assistant proposed nothing (about 1 in 32) the chat offered a pause removal. You see the proposal before it is applied. (#2082)
- When the assistant tries to add a moment it found by looking at frames without confirming it, the muted line the chat shows for the refused proposal ("Not accepted, asked again: … confirm it with view_moment first, or tell the user it is uncertain") is the instruction written for the model, not a sentence for you. (#681)
- With `assistant.read_intent` off, or when the model's reading of a message fails, the model chooses its tools alone, and a small local model often searches the moments instead of using `best_talk`. (#2215)
- Whisper's word times are not always exact, so a word placed with `add_range` or cut at with `find_words` can start or end a little early or late: trim the row if it does. (#2215)
- `look_for` match bars are calibrated for CLIP ViT-L/14. A source whose frame index records another model is skipped, and the `look_for` result tells the model how many sources "have a frame index made with another CLIP model". (#2215)
- A `best_talk` conversation over twice the length asked (or the project's target) is left out; when all are, a shorter whole one inside is looked for, and the reply names what was left out. (#2215)
- `best_talk` leaves out a conversation with a clip in it that was cut at exact times, and the reply says how much plays twice when a clip in the sequence plays part of an added one. (#2215)
- A `best_talk` part the model gave no usable answer for is named in the reply; Cancel keeps the parts already read for the next time. (#2215)
- Repairs of the assistant's ops cover only simple slips (a fractional `at`, a negative position, a `remove` of a missing clip, an `add` of a clip already there). A position in words, an `add` of an existing clip with its own times or a `shorten` of more than the whole edit is sent back to the model. (#2215)
- A weak or unconfirmed `look_for` window is never added before `view_moment` showed it; the chat lists it as "possible" with **Add to sequence**, and your click confirms it. (#2215)
- `best_talk` is offered only when the footage has at least 5 minutes with 90 words or more; adverts are left out unless you ask for them. (#2215)
- Requests such as "beauty shots" work without moment ids only when the project has the cues for them (action-cam telemetry, the `events` vision layer or visual-pool moments); "my kills" needs kills the kill feed credited to you. (#2215)
- Watching moments is not offered to `gpt-3.5`, `o1-mini`, `o3-mini`, `grok-3`, `grok-code`, `grok-build` and `grok-2` models without `vision` or `image`, nor to Ollama models that do not list `vision`. A server that refuses the image is not offered it again until `cutpoint ui` restarts. (#2215)
- A message can watch 1 moment with a context of 8192 tokens or less, 2 under 24576, else 4. (#2215)
- The model's reading of a message gives up after 25 s on a local Ollama and 15 s elsewhere; the English rules then decide alone. (#2215)
- A removal read in another language lets a proposal remove clips only when the message has no English trim, cut or shorten word; `look_for` takes a short English description. (#2215)
- Time off inside a range with no end named ("cut 10 s out of 2:00 to 3:00") is shown as the assistant proposed it. (#2215)
- Pressing Ctrl+C again while `cutpoint proxy` waits for its helper to stop starts that wait over, and a failure of it is only logged; a third press ends it before it knows the helper has stopped. The detached helper still stops CLIProxyAPI. (#2222)
- A turn is saved to the chat history only when it ends: if Cutpoint stops while the assistant is asked for the answer after a proposal, that proposal is missing from the history. (#2204)
- The chat's model is not shown moments that are mostly an ad, so asking for one by name makes it search, and it finds and adds one less reliably than a listed moment (12 of 16 runs against 16 of 16 on the local model). The moments list still shows it with its Ad badge, and you can add it from there. (#1862)

## Rerank

- After a cache prune followed by a `cutpoint analyze` that stopped before its event layers, `cutpoint rerank` can rank without the visual moments and not say so. Run the same `cutpoint analyze` command again (same inputs, `--out` and `--style`) and let it finish to get them back. (#1918)
- After a cache prune followed by such a stopped `analyze`, a source with sound can be taken as silent, so `cutpoint rerank` asks for no new voice analysis and ranks without it. Run the same `cutpoint analyze` command again (same inputs, `--out` and `--style`) and let it finish to get it back. (#1918)
- When the visual layer decodes no frames of a source, `cutpoint rerank` asks for a new analysis every time, even right after one. Re-ranking that project then needs `--analyze`. (#1918)
- When the HUD text reading finds no region inside a source's frame, a later `cutpoint events` run without the OCR layer makes `cutpoint rerank` ask for a new analysis although the reading ran. (#1918)
- When crash detection skips a source whose inputs do not load (a warning says so), that source still counts as checked, and `cutpoint rerank` ranks it without crash moments. (#1918)
- In a project whose `events.json` was written by Cutpoint 0.7.0 or earlier, a source file replaced later still counts as checked for crashes. Run `cutpoint events <project> --layers crash` after replacing a source. (#1918)
- An `events.json` written before `settings.layers_ran` existed counts its `layers` only when its `sources` hold every source of the project. (#2215)

## Styles

- A project analyzed with a style that was then deleted logs an INFO line naming the built-in base; an older `highlights.json` without `style_base` needs a new analysis. (#2215)

## Sound and timing

- When a recording holds two copies of the same audio track that were encoded separately (two AAC encodes of the same sound), both are often kept in the mix, so that sound plays louder. Bit-identical copies, as OBS writes them, are left out. (#1865)
- A clip export from a recording without sound files (not analysed yet, removed by the cache limit, incomplete, made by another version of Cutpoint or from another copy of the recording) makes them first, for the whole recording also when only a short clip of it is exported: about 1.4 GB of cache per hour per stereo track, and a large MKV or TS takes about as long as reading the file. (#1978)
- Making the sound files of a synthetic 10-minute recording with two 48 kHz stereo AAC tracks and a small picture (Linux, local disk) took about 1.5 s per minute of recording for an MKV and 0.5 s for an MP4 or TS, and 0.46 GB of cache; a 47-minute five-track recording of 3.9 GB took 55 to 70 s on Windows. (#1978)
- Without room on the drive for the sound files, the export reads the recording's sound, with one WARNING. Making them is not watched for a stall: a drive that stops answering stops it as it stops `analyze`; Ctrl+C stops it at once. (#1978)
- When a recording's sound files cannot be used (a track that has some sound and over 1000 failed packets, or one of more than two channels with no speaker names, such as some AAC 5.1(side) tracks), a clip's sound is read from the recording itself; a silent clip of a `.ts` or `.mpg` with several audio tracks can then get `sound_unconfirmed`. (#1978)
- When the sound files are off (`CUTPOINT_SOUND_FILES=0`) or unusable, or a part is read with `analyze --recover`, and ffprobe reads no packet of an audio track at the start of an MKV or MPEG recording yet exits normally (a disk error during the read), that track is taken to start with the earliest one and the read counts as complete. (#1921)
- With the sound files off or unusable, or with `analyze --recover`, a read that finds no first packet of an MKV or MPEG audio track yet exits normally also leaves analysis audio an earlier version cached with the wrong timing unchecked. (#1921)
- A gap in one audio track while another track of the clip sounds gets no `sound_gap` warning (for example a microphone that lost packets under game sound). A recorder that stops writing every track at once still gets one for each clip with one unbroken stretch of over half a second without sound. (#1957)
- Where every audio track of a clip's mix is damaged at the same place, the clip's `sound_damaged` warning names each track but it gets no `sound_gap` warning, although it is silent there. (#1978)
- A clip cut across a place where the recording's sound changes channel layout (seen on a `.ts` joined from stereo and mono parts) gets, with the sound files on or off, a silent stretch at the change as long as the clip ran before it: a 6 s clip whose sound changes 2 s in had 8 s of sound, 2 s of it silent (ffmpeg 6.1 and 9). A clip that does not cross a change is right. (#1978)
- The analysis hears the same added silence at every channel-layout change (a 30 s recording with two changes was heard as 60 s), so what it finds after the first change is not where it is in the recording. (#1978)
- The sound files list at most 1000 gaps per audio track; in a recording whose audio timestamps jitter so much that the list fills (about 5 minutes of it), a clip from later gets no `sound_gap` warning for a hole in its sound. The sound is still exported as the recording has it. (#1978)
- A joined `.ts` or `.mpg` recording read through a repaired stream copy and analysed before 0.9.0 keeps its transcripts, loudness, sound events and voice data, which can be up to 20 ms off after a join, until it is analysed again; its analysis audio and clips are made again on their timestamps. (#2185)
- In a joined `.ts` or `.mpg` recording read through a repaired stream copy, the sound after a join is left as before 0.9.0 (up to 20 ms off the picture) when the sound just before the join ends more than 5 ms from where the timestamps put it, a sound frame there does not decode, sound and picture do not jump by about the same amount there (within 1 s), or the timestamps could not be read. (#2185)
- In such a recording the sound after a join can also be left as before 0.9.0 on a track whose first sound packet does not decode, and on a track's later joins after one of its joins was left. `cutpoint --verbose <command>` logs, only while the recording's sound files are made, the joins of the repaired stream copy that no sound frame ended at, and says when the copy has no timing map. (#2185)
- If the first sound after a join is itself stamped a few ms wrong, it stays that many ms off the picture. (#2185)
- A joined `.ts` or `.mpg` recording that already had its repaired stream copy before 0.9.0 keeps the timing map it had then, so the sound after a join that map missed (a picture just before the join stamped with a time from after it) stays up to 20 ms off until the recording's cache folder is removed. (#2198)
- If `cutpoint ui` cannot read where the audio tracks of a `.mkv`, `.ts` or `.mpg` with two or more audio tracks start (a WARNING says so), an earlier preview of it is not used: the preview is made again under another name, and the next run that reads the starts deletes the extra copy. It costs only time and disk space. (#1921)
- A recording whose analysis wrote no record of its audio tracks (a span failed to decode, or a `.ts` was analysed from its timeline copy) has a preview and a waveform that mix every track, so a copied track still plays twice in them. (#2177)
- A preview or waveform built while the analysis of its recording runs, before the record of its audio tracks is written, mixes every track and is then kept, as the name of a preview has no track set. (#2177)
- A preview made before the analysis of its recording wrote the record of its audio tracks mixes every track, while a waveform made after it shows the analysis track set, so for one recording the sound you hear and the waveform under the filmstrip can differ. (#2177)
- With `--compress-peaks`, the loudness that sets a clip's compression is measured from the sound files when the clip uses them, and otherwise from the recording's own sound, as the export reads it. (#1978)
- A 360 clip measured from the recording's own sound is measured from its planned start, which its render moves to the next whole frame (up to one frame later); one measured from the sound files is measured over the span its render reads. Any clip measured from the sound files is measured at its tracks' rate: a 44.1 kHz track before the export resamples it to 48 kHz (within about 0.1 LU). (#1978)
- If the cache limit removes the sound files after a clip was measured from them but before its export, that clip is exported with the recording's own sound and the compression measured from the files. (#1978)
- A preview proxy made by an earlier version keeps its sound and tracks, except that of a recording with audio packets that did not decode whose sound files a clip export reads: it is made once more from those files, as is its waveform. A preview never makes the sound files. (#2215, #2237)
- In `cutpoint ui`, Play sequence skips a clip whose preview cannot be built. (#2215)
- A clip of a recording without audio, or without sound in its range, gets a silent track as long as the clip, and the truncation check then looks at its video only. (#2215)
- A clip of a `.ts` or `.mpg` with several audio tracks, read from the recording's own sound, is exported silent with `sound_unconfirmed` only when no audio packet of its tracks reaches into its range (1 s before to 10 s past it). Otherwise, or when the check fails, the export stops on ffmpeg 7 and later. (#2215)
- A recording whose sound did not all decode is read from its sound files by a flat clip (a 360 clip reads the recording itself): the clip has silence where the sound is damaged, with a `sound_damaged` warning naming the tracks and where. (#2215)
- `--loudnorm` can land below -14 LUFS on peaky material; a WARNING names the level when it is over 1 LU below. (#2215)
- On a set whose peak-compression makeup gain reaches its cap, the result ends below `off`; on stereo the compressor acts about 2-3 dB later. (#2215)

## Clips and project folders

- A resumed clip export takes over the clips an interrupted run finished by the Cutpoint version, not by the ffmpeg build, so after ffmpeg is changed or updated in between, one export can mix clips made by different ffmpeg versions. (#1907)
- Deleting a project keeps the finals, their subtitles and timelines, and the `<clips>_qa` folders that a version of Cutpoint before the record of written files (`.cutpoint-written.json`) made: they are listed as made by an older version, and you remove them by hand. (#2058)
- In a folder set to be case-sensitive on Windows, a copy of a recorded final with the same size and modification time, under a name that differs from it only in case, is taken for the recorded final and deleted with the project. (#2058)
- A clip of a `.ts` or `.mpg` recording made with intra refresh (no full key frames) and a refresh period over 2 s, starting soon after a refresh began, can open on a still of its first whole frame for up to that period; so can a frame taken there. Seen only in generated test media. (#2091)
- A clip of a `.ts` or `.mpg` recording that starts more than 5 minutes after the last key frame can open on a still of the next key frame, and so can a frame taken there. (#2230)
- A clip of an MP4, MOV, MKV or WebM recording made by an older version differs in its first frame from one made now for about half of all cut times: it started on the frame after the one on screen at the cut, shown twice. (#2194)
- A clip of an MP4, MOV or MKV recording whose sound is read from the recording, not from its sound files, decodes from the key frame before its own, so it is slower: +0.1 to 0.6 s at 720p and 1080p, 4.2 to 5.6 s against 2.4 s for a 2 s 4K 120 fps HEVC clip. Every clip of an MKV or WebM with B-frames is read from the key frame before its own too, so it is slower. (#2194)
- The AMD (AMF) and Intel (QSV) encoders are not tested on real hardware; the clip-start fix was measured with the software encoder and NVENC. (#2194)
- A preview window of a `.ts` or `.mpg` recording whose key frames are more than 12 s apart can start on a later picture when its key frames cannot be read. (#2091)
- A preview window of a `.ts` or `.mpg` recording with key frames up to a minute apart takes a little longer to build (about 2 s on a 1080p60 file), as its read starts at the key frame before its picture. (#2091)
- When the stream copy of a joined `.ts` or `.mpg` recording fails (for example for lack of space in the cache folder), one run does not try it again (`cutpoint edit` keeps reading the recording as it is, with the `timeline_remux_failed` warning, until it is run again); each analysis or export started from `cutpoint ui` is a new run and tries again. (#1052)
- For a `.ts` or `.mpg` recording whose timestamps jump back and whose repaired stream copy could not be made, the workspace's preview, waveform, stills and frame grabs can show footage from after the join at a time before it; the workspace shows a notice on the source and the export refuses its clips, until a later run (an export or an analysis) makes the copy. (#2197)
- A preview window, a still or a clip of a `.ts` or `.mpg` recording whose key frames are more than a minute apart decodes up to 5 minutes of the recording before its picture, so it takes longer to build; a recording with a key frame within a minute before the picture is read as before the wider key-frame scan. (#2230)
- On a generated 1080p60 `.ts` file with a key frame every 4 minutes (ffmpeg 6.1.1, software encoder, another test suite running beside it), a 4 s clip 235 s after its key frame took 35 s and a still 26 s; before the key-frame scan was widened they took 9 s and 7 s and showed the key frame 5 s later, the wrong picture. (#2230)
- In a preview window of a 60 fps recording, the first four or so frames step through the picture at half speed before the preview runs at its 30 fps; the picture then sits about 50 ms behind the sound. Seen in the review of #2094; older than it. (#2095)
- The stall check of a clip export watches ffmpeg's CPU and disk activity, so an ffmpeg that hangs while keeping the CPU busy is stopped only at the time limit (20 times the clip's length, at least 10 minutes). (#2088)
- A wrapper script or shim used as ffmpeg (`CUTPOINT_FFMPEG`, a Chocolatey or Scoop shim) is stopped together with everything it starts, but one that keeps starting processes hides a stall until the time limit, and one that starts ffmpeg in the background and ends at once is not watched. (#2088)
- A process a wrapper leaves holding its output open keeps the run from ending until that process ends, the stall check stops it (when it shows no activity) or the time limit does; the time limit also ends such a run when the stall check could never see that process (it started just as the wrapper ended). (#2088)
- On macOS ffmpeg's activity is not read: only the time limit applies, and stopping reaches only the processes ffmpeg still has as children, not those a wrapper that already ended left behind. (#2088)
- The clip export, the loudness measurements of `clips --compress-peaks`, and the runs of `assemble` with its own measurements (the loudness of the final after each pass, `--compress-peaks`) are watched; the 360 render is not. (#2088)
- Time the computer sleeps does not count toward the stall check, and counts at most 10 s per sleep toward the time limit. While the computer is so busy that Cutpoint cannot check ffmpeg for more than 10 s at a time, again and again, the stall check judges nothing, and a stalled ffmpeg is stopped only at the time limit. (#2174)
- A hung ffmpeg or ffprobe that the run itself waits for is killed within a few seconds of Ctrl+C. During the frame grabs of analysis and the loudness measurements that plan an export, Ctrl+C kills their ffmpeg at once (a plan of a single clip: within a few seconds, as any run). (#2088, #2117)
- Ctrl+C takes effect only once the ffmpeg has ended in these cases: the frame grabs of AI Chat's watching (they get no Ctrl+C); the frame grabs of analysis with a wrapper script as ffmpeg or a grab held up outside ffmpeg; and the loudness measurements that plan an export with `CUTPOINT_STALL_TIMEOUT=0` and a wrapper script. With a wrapper only the wrapper is killed. (#2117)
- Ctrl+C in the instant an ffmpeg or ffprobe is being started can still leave a process behind in one narrow case: inside the system call that creates it, before Cutpoint holds it. The window lasts a few instructions. (#2088)
- On Windows, an ffmpeg under the stall check (a clip export, an `assemble` encode, the loudness measurements that plan an export) and whatever it started end with Cutpoint even when Cutpoint is killed, crashes or its console window is closed; with `CUTPOINT_STALL_TIMEOUT=0` they do not. (#2139)
- On Linux and macOS a Cutpoint that is killed outright (`kill -9`, a crash) leaves the ffmpeg runs under the stall check and what they started running until they finish (ffmpeg 7 or later may end sooner, at its next message to Cutpoint). Ctrl+C and Stop in the browser workspace end them on every system. (#2139)
- An `assemble` killed outright (not by Ctrl+C or Stop in the browser workspace, which let it clean up) can leave hidden files beside the final that start with a dot and the final's name: `.final.part.mp4`, `.final.stage.mp4`, `.final.part.graph.txt` and `.final.part.concat.txt` (also with `.stage` for `.part`) and a `.final.part.fadecopy` folder. Older than #2088.
- A later run of `assemble` writes under other names and does not remove the hidden files a killed one left; delete them by hand. Older than #2088.
- On Windows, a run whose lock file other runs were reading as it finished may leave the lock behind with a WARNING; other runs see the folder as busy until that process has ended, then take it over. A lock left by a run on another computer stays until you delete the lock file. (#2138)
- A `sound` value in an interrupted export's record that Cutpoint does not write (edited by hand, or from a newer version) is copied into `clips/manifest.json` unchecked, for a flat clip and for a 360 clip. (#2115)
- When a graphics-card encoder was chosen automatically and one piece of a fade join stalls, that piece is made again on the CPU and no longer matches the others, so the whole video is encoded again: the result is right, the join takes several times longer. (#2088)
- In the workspace's project menu, a link that loops back on itself is not marked "(damaged)". (#2163)
- A project file that can never be read (its permissions, a network share that stays down) is never marked "(damaged)": each load of the project list tries it again and can wait up to the shared 2 s for it. (#2163)
- The first load of the project list after `cutpoint ui` starts reads every project's analysis file once, so it takes longer with many or large projects; later loads use a cache. (#2163)
- When a damaged `ui/exports.json` was kept aside and the new record then cannot be written (a full disk), the earlier record stays aside until the next export, and Extend and Assemble ask for an export first. (#2168)
- Two `cutpoint ui` servers on one projects folder can lose each other's entry in `ui/exports.json`; no file is lost. (#2168)
- Save sequence writes over a `ui/review.json` that holds valid JSON which is not an object; Cutpoint itself never writes such a file. (#2168)
- On Windows, a delete keeps a file at the path of a source that another project names through a drive share of another computer (`\\<computer>\D$\...`), as Cutpoint cannot tell whether that computer is this one: an unrelated file may stay, none goes. (#2215)
- A delete counts a file replaced by one of the same size with its modification time set back as unchanged, and removes it. (#2215)
- In `cutpoint ui`, a source whose filmstrip stills fail 3 times gets no filmstrip until the page reloads; the rail keeps its ticks. (#2215)
- `cutpoint events` skips footage that is not reachable (offline drive, moved file) with a `footage_unreachable` warning, and fails before writing anything when none is reachable. A skipped source has no events in `events.json` and the action-cam re-rank is skipped: rerun once the footage is back. (#2215)
- Clips exported before keyframes were forced at each end, AMF exports and clips added by hand use the keyframes they have, so a fade join re-encodes more of them; a join that would need over 60 % re-encoded re-encodes the whole video. (#2215)
- An export of moments from sources of different frame rates (25 with 29.97, even 29.97 with 59.94 or 23.976 with 24) is made at 30 fps, or 60 when a source is above 50 fps, so some source frames show twice or are left out. (#2186)
- A source at another rate than 23.976, 24, 25, 29.97, 30, 50, 59.94 or 60 fps (48, 100 or 120) is exported at 30 or 60 fps too, leaving out or repeating frames. (#2186)
- In an `assemble` with mixed frame rates, the clips are joined at the first clip's rate (first by name), with a `mixed_frame_rates` warning; no clip is refused. (#2215)
- An empty drive root or mount point is exported into directly with no resume folder, each clip under a temporary name until complete. A failed run there may keep the finished clips, with `export_workers` above 1 also clips after the failed one, some without `.srt`. (#2215)
- A clips folder copied from another machine or exported with `clips --out` elsewhere gets its 360 path files under the clips folder's parent (`pano_paths\<out folder>`), never in the recorded project. (#2215)
- Text output to a stdout whose encoding lacks a character (a redirected cp1252 console on Windows) shows it as an escape; `--json` output is always ASCII. (#2215)
- A non-empty output folder that is a drive root, a mount point or a bind mount is refused by `clips --force` and `extend` before any export; use `--out` with a folder on that drive. (#2215)
- A clip renamed during review is recognised by its size only when its exported name is gone and no other file or entry has that size. `extend` then drops it from `manifest.json`, so a later `extend` skips it while `assemble` still includes it. (#2215)
- A `.srt` of yours under a new clip's subtitle name stays, and that clip gets no subtitles. (#2215)
- The manifest's `source`, `read_from` and `lut` are read as recorded: a clips folder from someone else names files on your machine. (#2215)
- Temporary clips (`assemble <project>`, `edit --no-keep-clips`) keep no resume folder. (#2215)
- `assemble <project>` checks before the export that the project's drive holds the clips, the final and its working copy (estimated at 20 Mb/s, scaled by frame size and by frame rate above 30 fps) plus 1 GB. (#2215)
- With `--transition fade --audio-transition cut` the `.fcpxml` has no audio crossfade and leaves the audio cut to the editor; on the OTIO audio track a clip without audio leaves a gap. (#2215)

## 360

- `360 qa` holds no lock on its output folder: two runs into the same folder at the same time can interleave their files. (#2112)
- A QA output folder that cannot be listed is treated as having no record kept aside, so the check that refuses such a folder passes it. (#2112)
- `360 qa` looks up each clip in `manifest.json` by its exact name, so on a disk that lists accented names decomposed (HFS+) a clip with such a name finds no entry: it is left out of the check without a warning, and a folder of only such clips stops with "no rendered clips". (#1925)
- A 360 clip that an older version exported silent because its sound could not be read gets no `"sound"` mark in the manifest when a newer version takes it over from an interrupted export. (#2115)
- The 360 export of a recording without usable sound files has no "sound could not be confirmed" case: where a flat clip of a `.ts` or `.mpg` recording with several audio tracks is exported silent and marked `"unconfirmed"`, a 360 clip whose sound cannot be confirmed and that ffmpeg then fails to write for lack of audio ends with that ffmpeg error. (#2115)
- When one lens file of a 360 recording is cut off and the clip's sound comes from that same file, the sound stops a frame after the picture without a fade-out. (#2157)
- A lens file of a 360 recording that is valid but shorter than the other is reported as a read error at its end. (#2157)
- When a 360 clip's sound is read from a `.ts` or `.mpg` lens file by its timestamps (no sound files, and an audio track left out while none kept starts with the file), the render reads each lens file from a fixed 12 s before the moment, not from the key frame before it: with key frames more than 12 s apart, a rendered moment can show a frame from the wrong time. (#2230)
- A 360 render read at 13.0 s of a generated 4 fps file with 62.5 s between key frames showed frame 250 where frame 52 was due; this has not been seen on real 360 footage. (#2230)
- A damaged stretch in the middle of a recording, where the file goes on afterwards, makes the picture stand still for about two seconds in a clip, flat or 360, without a warning: the errors ffmpeg's decoder reports there are not counted as read errors. (#2157)
- `cutpoint 360 stitch` holds the lock of each stitched clip's output file while the SDK runs: a second run that reaches the same file does not wait, it stops with the folder-busy message. (#2222)

## Install and CI

- The Ollama model download in the workspace shows the percent of the largest layer only: a model whose second layer is as large as the first, or whose large layer comes after a small one, stays at 99 % during that layer, with the layer named beside it. (#2165)
- The missing-models banner hides the Ollama model when vision is off or the Vision role is a hosted provider, but activity detection can still ask a local Ollama then. (#2165)
- One job runs at a time in the workspace, so an analysis is refused while a model downloads; start it again when the download ends. (#2165)
- When the Whisper model is missing and the download fails because of a TLS or certificate problem (for example behind a proxy that inspects traffic), `analyze` says there is no connection to the model host, although the computer is online. `cutpoint -v analyze ...` also prints the underlying error, which names the certificate problem. (#2182)
- `cutpoint capabilities --json` lists a missing Whisper model only for the default size, so an analysis with another `--model` size has no entry in `missing_models` when that model is not downloaded. (#2182)
- On Linux, an AMD graphics card decodes on the GPU (VAAPI) only 8-bit limited-range 4:2:0 H.264 sources; any other source (10-bit, HEVC, 4:2:2, full-range) is decoded on the CPU without a message, which is slower, and an Intel card has no GPU decode. NVIDIA cards are not affected. (#883)
- The memory guard reads free RAM on Linux and Windows only; elsewhere there is no check. (#2215)
- The memory guard reads free VRAM for the first entry of `CUDA_VISIBLE_DEVICES` (an index in `nvidia-smi`'s numbering, or a GPU UUID), else GPU 0. When that entry is empty or starts with `-`, or names a GPU `nvidia-smi` does not list, the guard does not check VRAM; whether the models then run on the GPU is a separate matter ([ffmpeg-gpu](troubleshooting/ffmpeg-gpu.md)). (#2215)

## Memory guard

- With `memory_guard` `0`, Cutpoint never frees Ollama's models because memory is short: free memory must cover Ollama's model and the other models together. (#2215)

## For contributors

- Boxes are grouped into text rows in three ways that give different results: `_lines` and `_frame_lines` in `events/discover.py` and `by_centre` in `events/feed_parser.py`. Merge them only with a bench run that shows no lost events. (#1266)
- The reuse key of a saved 360 camera path is built in three places (`pano/render.py` `PanoExporter.path_for`, `pano/cli.py` `_plan_key`, `pano/candidates.py` `path_key`), so about 14 tests in the `tests/test_pano_*.py` files and `tests/test_project_activity_prompts.py` check the same rule at each one. Once the keys are one function, keep one key test and one wiring test per caller. (#1279)
- `MENU` is defined in `events/menu_rules.py` and imported by name into `events/ocr_read.py`, so a test that changes it must patch both modules. The check that `import cutpoint.cli` loads no heavy module (`tests/test_cli_smoke.py`) is marked `slow`, so the fast suite skips it and only CI runs it. (#1282)
