# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `fit_to` keeps the best clips that fit, removes a tightened clip whole, and stays under an "at most" or over an "at least" length; Auto-fill never adds back a clip the proposal removed (#1781).

- The `fit_to` sequence op and the AI Chat fit the whole edit to a length you ask for, and `shorten` can set each clip's length with `to` (#1370, #1369).

- The AI Chat can rename clips in the sequence, and `cutpoint sequence apply` takes the same `rename` op (#1712).
- The `feed_no_kills` self-check warns when the kill feed reads many lines but almost no kills while the game shows kills (#1512).
- The Models tab keeps a centred Save models and Discard changes bar pinned at the top, shown only while there are unsaved changes (and for a moment after a save), with an Unsaved changes mark below the buttons; it asks before you leave the tab or close the page with unsaved model changes (#1617).

- The Storyboard shows the AI Chat's suggested clips in place while a proposal is previewed, and marks the clips an applied change added as New until the next edit (#1578).

- HUD discovery's vision labels name a player's own score popup, whose kill lines count as the player's kills, and place regions on the game picture inside black bars; every discovered game is labelled again once; a popup line naming the player's killer is not their kill (#1534, #1559, #1576).

- AI Chat cuts an exact amount of the edit ("trim 30 seconds", "cut the first 5 minutes") and picks the cut points at sentence ends (#1354).

- The installers answer Yes on Enter to the `cutpoint setup` and `qwen3.5:9b` prompts (still No with no terminal unless `--yes`), and `cutpoint capabilities` lists the missing model files in `missing_models` (#1484).

- `cutpoint ui` has a CC button that shows captions from the cached transcript on the stage preview, and the final video player shows `final.srt` as captions (#1548).

- The `cutpoint ui` workspace works better with the keyboard and screen readers, through native controls (#1548).

- The Export captions tooltip in `cutpoint ui` names the clips' subtitles as the source (#1555).

### Changed

- `cutpoint cache --prune` also removes profile discovery and 360 check cache files of an older prompt or format version (answers of another model stay), and the 360 check drops such verdicts (#1284).

- Action-cam laughter and yells are heard with the same sound classes as the reactions step, now also baby laughter, applause, bellows and battle cries; the next `analyze` reads each source's voice layer again (#1479).
- `assemble --model` and the Captions model choice of `cutpoint ui` are removed: burned-in captions come from the clips' subtitles, so no model transcribes them (#1481).
- Cutpoint now needs Python 3.13 (#1487).
- HUD discovery reads ultrawide and letterboxed gameplay at about the text size of 16:9 footage; such footage's discovery frames are read again once (#1592).
- An activity-profile discovery the model answered unusably is no longer cached for the footage: the next run asks the model again (#1479).
- `--color underwater` also grades clips that do not look underwater, such as blue water; a clip its grade would wash out, such as very deep blue water, is still left as it is (#1479).
- With `--vision-detect-all`, footage that looked like gameplay but in which the vision model and the HUD text both see no game is no longer treated as gameplay: `--style auto` picks `action` (or `commentary` for long talk) instead of `gaming` (#1479).
- When a check stops the per-channel correction of `--color underwater`, such as one that would wash the clip out, it grades the clip with the luma levels of `--color auto` instead, under the same checks (#1539).
- Cutting dead air keeps whole exchanges: `tighten` now only cuts pauses over 2 s, leaving a 1 s beat and no piece under 4 s, unless you ask to cut every pause (`"mode": "every_pause"`); its summary says how many pieces it leaves, the shortest, and how many longer pauses it kept to avoid pieces under 4 s (1.5 s with `every_pause`) (#1711).
- AI Chat and `cutpoint sequence apply` `shorten` and `fit_to` answer faster on long sequences: each op checks the source files once instead of on every planning step (#1769).

### Fixed

- Gameplay with a stream chat overlay no longer has chat read as menus or kills after a HUD preset is relabelled (#1846).
- For a part you name, the AI Chat no longer sends back a shorten that stays inside it because another op of the proposal, such as a tighten, changes clips elsewhere (#1832).
- When you ask the AI Chat to cut a range ("cut 2:00 to 3:00"), a proposal that shortens clips outside it is sent back once (#1831).
- Without a reading of the intent model, the AI Chat reads "trim the first 5 minutes" or "trim the last minute" as time off that edge, and sends back a shorten that cuts elsewhere (#1830).
- An AI Chat proposal no longer changes export settings the message did not name (loudness, Smart tails and the like next to "vertical"): they are left out, and the proposal says so (#1821).
- For "about" a length, the AI Chat no longer calls an edit within fit_to's tolerance short and sends the model to fit_to (#1816).
- The AI Chat understands lengths ("2 to 3 minutes", "30 s longer", "half that"), parts to keep or cut, pauses, export settings and renames in any language, works out the numbers itself and adds moments when the clips have no room left (#1787, #1811).
- The AI Chat no longer drops an export setting such as vertical when it refits a proposal to the length asked (#1817).
- When you ask the AI Chat for a shorter edit with no length, in any language, a proposal that would make the edit longer is sent back once (#1815, #1833).
- For "at least" a length, the AI Chat no longer overshoots far past it (Auto-fill stops once the edit reaches it, longer proposals are sent back) and no longer says the edit is still short after Auto-filling (#1782).
- The AI Chat keeps the part you name in "keep only 2:00 to 3:00" instead of cutting it out (#1788).
- For "trim the first 5 minutes" or "trim the last minute", the AI Chat asks the model again when its proposal changes clips outside that part (#1814).
- The AI Chat no longer reads "don't remove the intro" or "never clear the timeline" as a request to remove clips, so the guard against dropping half the clips stays on (#1750).
- Event windows of footage that is not gameplay are no longer described as a video game; they are read again once (#1796).
- The AI Chat's fit line names what stopped it (exact clips, edges you set) when it only removed clips, not always speech (#1768, #1780).
- An AI Chat proposal applied after the sequence changed keeps its Auto-filled marks (#1699).
- A local model that Ollama stops for repeating itself is asked once more, then the chat says so in plain words instead of showing Ollama's error (#987).
- The `cutpoint ui` trim rail no longer marks crashes of a source replaced at the same path (#1496).
- The `kills_uncredited` self-check names each recording whose kill feed read no kills although the vision model saw many, also when another recording's kills are credited (#1798).
- The AI Chat no longer takes a kill feed that read no kills, while the vision model saw many, for a working one (#1799).
- Menus and death screens also score low in gameplay whose kills can't be read; its event windows are read again once (#1795).
- Vision ratings score menus, loadout and spawn screens, death screens, scoreboards and replays low, and the event windows of games with kills cap the hype of a window the model says is not live play at 1; both are read again once, and a `--window-at` window is described exactly as asked (#1739).
- A quiet chat panel no longer turns a chat line into a kill in feeds with coloured plates (#1793).
- The `kills_uncredited` self-check points at the kill feed region, not `player_tags`, when the feed read no kills although the vision model saw some (#1790).
- Icon kill feeds that draw the weapon icon and the victim's name on team-coloured plates read their kills (#1789).
- A kill feed that HUD discovery split into killer and victim halves is read as one feed where the vision HUD map found it, so its kills count again; games whose HUD map found a kill feed are discovered again once (#1706).
- Two analyses of the same footage with `--vision` rate the same moments however fast the model is (no `vision_time_share` time cap any more, a stuck model is stopped only when one call takes over 120 s) (#1708).
- Laughter on a quiet track of a multi-track recording is found (#1709).
- Dialogue stretches of a source with no laughter, scream or cheering are ranked by the dialogue model's rating (#1709).
- A busy game log in a discovered feed region is no longer taken for stream chat and keeps its events: a line misread a little differently on each frame counts once (#1611).
- The AI Chat's tighten counts pauses, not cuts, when an event splits one (#1716).
- The AI Chat's tighten no longer cuts laughter or other sounds the transcript or analysis heard between words (#1721).
- Icon kill feeds read the vehicle in brackets into `killer_vehicle` and `victim_vehicle` and keep weapon text out of the victim's name (#1349).
- Lower-thirds are read on footage whose keyframes are 8 to 30 s apart (#1764).
- In Cut mode, "Play across the cut" shows a Fade between clips of two slow files on the first press: the first clip waits up to 5 s for the second (#1288).
- The overlay layer reads scoreboards whose digits sit in boxes of their own or stacked in rows, gauge peaks on footage with keyframes seconds apart, and name lines inside a news band (#1348).
- `--style auto` no longer calls broadcast or camera footage gameplay from a static overlay alone (a score bug, chyron, logo or FPV OSD): without a screen recorder's tags the vision model decides; game recordings without such tags (OBS) are asked once too, and get `style_ambiguous` without a vision model (#1347).
- An audio track that starts later than another keeps its delay in the analysis audio, exported clips, the waveform and the preview; analysis audio and previews of such recordings are made again once (#1724).
- A HUD discovery whose vision calls time out now warns (`discovery_timed_out`) and is discovered again on the next run, instead of silently keeping a preset without the kill feed (#1086).
- AI Chat no longer offers a ranking preview when you ask for a length ("a 60 second cut of the funniest bits"), and its moment search finds funny and laughing moments by "funniest", "funnier" or "laughing" (#1371).
- A HUD preset discovered again for new labels or inside black bars tests the run's sources against its earlier fit check instead of passing every source (#1603).
- Hosted Claude models that refuse forced tool use, such as Claude Sonnet 5.5, answer the AI Chat's intent reading and hosted Vision requests again, through structured output (#1733).
- Asking AI Chat to start over now gets a proposal to remove every clip, with a button to rebuild from the best moments, instead of a question back (#1368).
- An AI Chat add with its own start or end no longer leaves an edge inside a dialogue stretch or an event; the edge moves out and the summary says so (#1375).
- AI Chat adds the moments when the model sends `order` for an empty sequence (#1372).
- AI Chat keeps the number of a same-named file (`clip.mp4 (2)`) for the whole chat, even when a source is added ahead of it (#1291).
- Kill feeds and banners in Chinese, Japanese, Thai and Indic scripts, names and words read with or without their accents, and transcript keywords in non-Latin scripts are matched correctly; such footage is interpreted again once (#1095).
- AI Chat shows its answer to a question you ask together with an edit above the proposal (not its working notes, and not when Cutpoint filled or reordered the proposal), and remembers which of its proposals you did not apply (#1713).
- Vision prompts no longer name screens of particular games, so the event windows of games with kills and the cached vision ratings are read again once (#1222).
- Icon kill names stay whole when fewer than half their visible letters have the side's own
  colour, while clearly foreign glued text is trimmed when enough own-coloured letters identify
  the name (#1615).
- A joined `.ts` or `.mpg` read through its timeline copy is no longer transcribed again after the #1064 fix, and a fresh analysis matches main (#1735).
- Transcripts, subtitles and waveforms of .ts and .mpg recordings whose sound starts after the picture line up with the video again; such recordings are transcribed again once (#1064).
- In the Models tab, keyboard focus moves to the vision provider after Allow instead of falling to the page, and the volume, chat suggestions, video frames and Other styles groups are native fieldsets (#1620, #1563).
- The dialogue reader sees each transcript line's time, so it sizes talk stretches better, and its stretches no longer overlap or last under 8 s; dialogue is read again once (#1479).
- Discovery's top-up step recognises menus over letterboxed gameplay the same way the main pass does (#1594).
- Menus over letterboxed or non-16:9 gameplay are recognised the same way discovery recognises them; such footage is interpreted again once (#1593).
- A recording wider than 16:9 whose picture fills the frame is no longer treated as having black bars, and its picture rectangle stays inside the frame; such recordings' HUD text is read again once (#1641).
- A game log next to stream chat in one discovered region keeps its events (#1532).
- An exact cut no longer hides a clip next to it (#1466).
- An exact AI Chat cut no longer takes more of the edit than asked when clips are padded (#1694).
- An exact AI Chat 'shorten' no longer makes a clip next to it play footage the edit did not have, or footage the shorten cut (#1702).
- An exact AI Chat cut or keep goes through where a clip next to it would run on, which keeps its edges instead (#1705).
- AI Chat 'shorten every clip' now takes close to the amount asked from continuous talk: the edges it cuts stay where they are cut (#1488).
- AI Chat 'shorten' no longer starts or ends a clip in the middle of a dialogue stretch or event: it keeps the stretch whole and takes less from that clip (#1692).
- An AI Chat trim now stays where it was asked when exported, instead of the export moving the edge again (#1691).
- Rows of a menu or scoreboard drawn over the kill feed are no longer counted as kills (#1531).
- Kill entries that wrap onto two rows of an icon kill feed are read as kills, not notices; gameplay footage is interpreted again once (#1601).
- The audio window read straight from a source (no cached WAV covers it) is on the same clock as the analysis audio, so after a timestamp gap it lands at the same time (#1290).
- Login and TLS files on a drive without Full control (e.g. a second drive) are no longer refused; errors name the path (#1283).
- `cutpoint ui` refuses a project name that differs from its folder by case or a trailing dot on Windows (#1286).
- `analyze --recover` on a file cut off mid-way no longer fails when the footage after the damage has no data: it finishes and says the rest could not be recovered (#1634).
- An MKV whose audio ends before its picture is no longer reported as a read error (#1637).
- The vision rating's log line shortens the model's label (#1671).
- A 360 project keeps the recording copy whose moved file exists (#1670).
- A funny or heated talk stretch no longer loses its first or last words to a nearby scene cut (#1657).
- `360 scan` and `360 analyze --scan` find a moved folder through `source_remap` (#1659).
- Model reply warnings no longer show the reply text; it is logged with -v (#1648).
- The visual layer decodes only the keyframe gaps of a source again at 1 fps, not the whole source (#1480).
- `reset_state` resets the remaining failure and logged-once flags, and each 360 preview tries the GPU encoder again (#1480).
- `resume` and `edit` find recorded sources that were moved and remapped (#1480).
- A funny or heated talk stretch keeps its whole span when another moment overlaps it: the other moment is shortened or dropped instead, and a stretch overlapping an earlier one only by its lead-in starts where that ends (#1479).
- A talk stretch whose first words begin before the previous stretch ends now starts at its first word instead of after it (#1661).
- OCR worker threads are shut down when the OCR engine is released (#1480).
- A kill feed row read as a kill in some frames and as a notice in others is one kill, from the first time the row was seen, not also a notice; gameplay footage is read again once (#1600).
- The subscription proxy reuses its installed binary and closes its connections (#1480).
- One slow vision request no longer ends the events VLM layer; two timeouts without an answer between them do (#1480).
- A hosted Anthropic Vision model gets the answer format, so the overlay, HUD map and kill-feed labels read its replies (#1639).
- Score counters close together on a game picture inside black bars are no longer read as one (#1590).
- `analyze --json` gives a `read_stopped_early` warning naming a source whose read stopped early and where (#1510).
- A recording whose audio ends before its picture is no longer reported as a READ ERROR (#1510).
- The Models tab locks its fields while Save models is writing, so an edit made meanwhile is no longer lost when the saved values fill the form (#1619).
- A new project over footage that already has a HUD preset keeps that preset instead of discovering a duplicate when the short fit check scores low (#1587).
- The HUD fit check now decides on letterboxed and vertical gameplay, and footage of another picture size than a preset's gets a preset of its own (#1591).
- HUD discovery on vertical, letterboxed and ultrawide gameplay measures its grid, row, padding and menu limits on the game picture, so nearby HUD text is no longer merged or dropped; such presets are discovered again once (#1571).
- Kill feed lines with a weapon icon between the names, with or without weapon text, are split at the right place, and text lines are no longer read as kills (#1575).
- Labels that move with the camera on a busy game HUD no longer make gameplay count as a menu, so its moments and kills are kept (#1573).
- Dragging a clip's edge while the sequence plays pauses it and plays on from just before the new end on release, instead of skipping to the next clip (#1577).
- Moving or removing clips while the sequence plays continues with the clip that now follows the playing one, not the old order (#1579).
- HUD discovery and OCR on vertical and letterboxed gameplay measure text sizes, region sizes, side feeds and centred text against the game picture itself, so feeds and banners there are found again; such footage is discovered and read again once (#1533).
- The HUD OCR of vertical and letterboxed gameplay keeps close text lines and feed names apart and notices new text on the smaller game picture, so it finds more notices and kills (#1565).
- Big HUD banners and notices on 16:9 footage below 1080p, and on letterboxed pictures, are no longer missed (#1570).
- AI Chat no longer makes a deleted project's folder again when it caches a timeline sheet (#1551).
- AI Chat reads a message ending in a full-width "？" or Arabic "؟" as a question, so a colour question in those languages stays advice (#1549).
- In `cutpoint ui`, "Assemble again to apply the joins" no longer stays after assembling a sequence with a word splice and Fade (#1481).
- Reverting an AI Chat color change whose color is already back says there is nothing to revert, instead of offering it again (#1481).
- Saving the sequence just before switching projects no longer marks the new project as changed, and a save during another save keeps the newest edit (#1481).
- A double click on Make, the settings button or Delete this project sends one request (#1481).
- A job in `cutpoint ui` stopped by another run on the project names that run (an analysis, an export, or an export or join of its clips) instead of always saying an analysis is running (#1481).
- `assemble --captions` (and `edit --kind funny-moments`) burns in the clips' subtitles instead of transcribing the final video again; a clip without subtitles gets none and a warning names it (#1481).
- 360 director previews being rendered stop when `cutpoint ui` exits (#1481).
- `final.srt` uses a clip's own subtitles when its source's transcript is no longer cached (#1481).
- After logging out of the last subscription, `cutpoint ui` no longer starts the subscription proxy for a saved login that is gone (#1481).
- The Moments grid names each moment's kind as the AI Chat does, also from what the vision model saw and the speech around it (#1481).

- The browser workspace stays lighter on long projects: it no longer reads the whole project every second while another run holds it or a 360 director preview renders, filters the Moments list faster and loads each model list once when the Models tab opens (#1481).
- A re-analysis such as `rerank --analyze` records the time of its new analysis, so the vision time cap of a later run over cached sources follows it (#1543).
- `clips --ids` and `assemble <project> --ids` no longer export an overlapping stretch twice: an id that overlaps one named before it is left out with a warning (#1479).
- HUD regions land on the HUD of 21:9, 4:3 and vertical footage; such footage is discovered and read again once (#1265).
- Phone clips with a rotation tag are read, analysed and exported upright at the size they play, instead of squashed or as landscape (#1032).
- `analyze --vision` on a project whose sources are already cached rates enough moments to matter, instead of one (#1479).
- The footage check of `--style auto` runs in Cutpoint lite when a vision model answers, and one unusable answer no longer stops it for the other sources (#1479).
- The project list and the open project call a run that ended with failed steps "incomplete: N failed" instead of "interrupted"; Resume still runs it again (#1520).
- `config.example.json` no longer sets `"vision": false`, which turned off the footage check of `--style auto`; its notes say what `false` does (#1477).
- The dialogue step on Ollama finds the same talk stretches each time it reads the same transcript (#1454).
- The installers find ffmpeg through `CUTPOINT_FFMPEG`/`CUTPOINT_FFPROBE` (and the WinGet folders) like Cutpoint does (#1490).
- `install.sh` no longer says "open a new terminal" when `~/.local/bin` is already on PATH, written with a trailing slash or `~` (#1484).
- `cutpoint capabilities` and the installers report a missing ffmpeg instead of success, and `CUTPOINT_LITE=False` or `off` no longer installs lite (#1476).
- AI Chat lists unused moments at the length they would export, so "make it 30 s longer" adds about that much (#1391).
- AI Chat lengths and the preview update after a re-transcription or a HUD preset edit, without a re-analysis (#1390).
- AI Chat: an unexpected error in one edit no longer ends the turn (#1393).
- A result file that cannot be written, or a run killed while saving, no longer leaves a project half-updated: the old files are put back (#1480).
- Resuming a partly failed `edit` keeps its exported clips and says how to export them again (#1480).
- A HUD text read that fails on one source skips only that source, and `resume` re-reads it (#1480).
- A bug in Cutpoint now prints its traceback instead of looking like a bad setting (#1480).
- AI Chat keeps "under" and "at least" lengths, spreads clips only when asked, keeps its summary within 500 characters, shows when earlier messages were left out, and reads LM Studio's or llama.cpp's context (#1478).
- `clips` and `assemble` on a 360 project stitch the recordings first, as the UI export does; `--no-stitch` skips it (#1405).
- Gameplay banners such as CLUTCH, HEADSHOT, FIRST BLOOD, YOU WIN and GAME OVER are found without a preset and count as highlights (#1479).
- A HUD region the vision model calls stream chat is no longer read as a kill feed (#1479).
- The default pick keeps a whole dialogue stretch longer than a third of the target length when it fits (#1479).
- The `feed_quiet` self-check warns when the kill feed reads nothing while the rest of the HUD is read (#1491).
- A source replaced at the same path no longer brings back its old dialogue or crashes, and two sources with one file name keep their own transcript lines (#1479).
- Crashes in footage without telemetry are no longer held to a confidence of 0.60 (#1479).
- Excited repeats such as "No! No! No!" stay in the transcript (#1479).
- A score that moves by more than one at once (tennis 15, 30, 40) keeps its score events instead of switching the readout off (#1479).
- Banners and on-screen lines in Chinese, Cyrillic and other scripts no longer damp each other as repeats (#1479).
- A discovered kill feed whose new rows appear at the top gets every kill read, not only those that change its bottom row (#1479).
- A second kill by the same player within a few seconds is counted as its own kill when the victim differs (#1479).
- A HUD event whose last reads were on a menu screen now ends at its last read before the menu (#1479).
- A dialogue stretch over 90 s in a source with no other moment no longer scores 0 (#1479).
- Extend padding no longer makes two clips of one source play the same footage twice: the gap between them is shared (#1475).
- A gameplay source whose kill feed sits elsewhere than its game's preset expects gets its HUD discovered again on its own (#1491).
- Cut mode on a narrow window keeps the Clip/Cut/Sequence switch under the pictures and above the Jobs bar, and measures again after a resize (#1473).
- Joins of 100 or more clips no longer fail on Windows for a too-long command line (#1480).
- A `cache_max_size` of the wrong type in `config.json` is a config error (#1511).
- An unknown `--style` is `bad_args` on every command (#1285).
- An unexpected error is reported as a bug with a traceback; an out-of-memory error stops as `low_memory` (#1498).

## [0.6.0] - 2026-11-29

### Highlights

- Auto is the default: `analyze` and `edit` detect the footage, including a new Action category, and `--context` carries your own words about it (#899, #958, #1068).
- Re-rank an analysed project with another style in seconds, from the CLI (`cutpoint rerank`) or the UI with preview and Undo/Redo (#902).
- Overlay layer (first version) looks for scoreboards, speed and altitude gauges and lower-thirds on sport, action, action-cam and commentary footage (#1069).
- Vision rating costs less (time cap, parallel frame grabs) and no longer renames moments (#909, #913).
- The AI Chat reads requests in other languages too, finds exact word splices and knows the project's files (#1010, #1167).
- Cache control with `cutpoint cache --prune` and `--max-size`, self-checks that warn when a detection silently failed, and a broad hardening pass (#1058, #1073, #1085).

### Added

- `cutpoint cache --prune DAYS` and `--max-size SIZE` (#1058; also `"cache_max_size"` in `config.json`) remove old source cache folders.
- `cutpoint rerank <project> --style NAME` re-ranks from the caches, with `--dry-run` and `needs_analyze` when a feature is missing (#902).
- `cutpoint ui`: ranking preview and apply in another style, Undo/Redo ranking, and a header that shows what the footage was detected as and changes the style in one step (#880, #897, #902).
- AI Chat reads length, edits, removals and mixes with its own model too, so messages in other languages get them as English does (#1167, #1357).
- AI Chat `find_words` and `add_range` for exact word splices (`exact` segments), and it names the project's files when asked.
- Cutpoint lite: Auto uses a screen-text cue in place of the HUD text check (#904).
- Footage category Action, found by `--style auto` and `cutpoint detect` (#958).
- `--context TEXT` on `analyze`, `edit` and `detect` steers detection, profiles and vision prompts (#1068).
- Overlay layer for non-gameplay footage; confirmed overlay changes add at most 3 points per moment (#1069).
- Vision HUD map for gameplay, and `--vision-detect-all` to show every source to the vision model (#1069).
- Self-checks at the end of `analyze`, `events` and `rerank` warn when a detection probably failed silently (#1073).
- Light frame index for the AI Chat's visual search on a full install without a CUDA GPU (#989).
- Mix categories can be named and weighted in an activity profile (#1085).
- `vision_time_share` caps the vision rating at a share of the analyze time, and `settings.vision` records its cost (#909).
- `scripts/bench.py`, a labelled cross-category detection benchmark for development (#900).

### Changed

- **BREAKING:** `--style auto` is the default of `analyze` and `edit` (was `gaming` and `action`); give `--style NAME` for the old behavior (#899).
- **BREAKING:** Vision no longer renames moments or clips; its description is kept in `vision_label` (#913).
- **BREAKING:** `--vision-top` caps the total moments rated and ratings are centred per prompt kind (#909).
- **BREAKING:** action-cam footage without telemetry falls back to `action`, and sources without telemetry in a mixed project score again (#939, #950).
- **BREAKING:** HUD preset regions read with the `det` gate by default (#1085).
- **BREAKING:** API keys are read from and saved to the native OS keyring only.
- **BREAKING:** action-cam vision tags and timing keys renamed (run `cutpoint events` again on older projects), crash confidences drop without a model and for model-written phrases (#916, #932), and HUD presets under old ASCII keys are discovered again.
- **BREAKING:** discovered activity profiles keep the generic prompt wording, and the no-model fallback is always `generic` (#916).
- `--no-vision` also turns off the gameplay HUD map, the overlay layer and gameplay feed labels (#1069).
- Hype keywords weigh less when repeated, moments longer than a third of the target length leave the default edit, and an `events` VLM window's label can name a moment (#1071).
- Activity profile discovery gives the same profile for the same footage and caches it per footage (#932, #947).
- Faster: scene detection on NVIDIA machines (#730), cut joins of clips that differ only in audio (stream copy), `events` re-runs, and every `cutpoint` start.
- The installers no longer ask for the `ui` and `keyring` extras, and `install.sh` no longer runs Ollama's Linux install script.

### Fixed

- AI Chat on local Ollama asks once more when a tool call cannot be read, instead of failing about 1 message in 5 (#1351, #1360).
- AI Chat shows a plain line instead of raw tool notes on proposals (#1353, #1359).
- AI Chat no longer calls kills "yours" that the kill feed did not credit to the player (#1072).
- AI Chat no longer ends with "no answer after 8 rounds" or stops after announcing a look-up (#988, #1013).
- 360: two X3 cameras started together are no longer taken for one recording; tagged ids also list their previews in the UI (#1106, #1355).
- `rerank` to a style with overlays stops with `needs_analyze` when the overlay layer never ran (#1301).
- A cut join with a clip whose audio stream comes before its video no longer makes a garbled `final.mp4` (#1238).
- `cutpoint setup` finishes a download that another program held open instead of refusing it for ever (#1339).
- Scene cuts, joined `.ts`/`.mpg` recordings, 21:9 and non-Latin HUD text, and MPEG-TS read errors give correct results.
- Moment ids stay stable when an analysis runs again into a project.
- A stalled or unreachable vision server or Ollama no longer holds a run for hours.
- Damaged or half-written caches are read again instead of failing, and many `cutpoint ui` crashes and stalls are fixed (#1085).

### Removed

- **BREAKING:** the `ski` extra, the special `--style ski` message, the 360 director's legacy baselines, and `CUTPOINT_ANALYZE_SHARED_DECODE=split` (#1085).
- **BREAKING:** older style files without `schema` and `extend` manifests without `pick` no longer load.
- **BREAKING:** `/api/projects/suggest-style`; `POST /projects` without `style` creates an `auto` project.
- **BREAKING:** the AI Chat no longer falls back to the `qwen3-vl:8b` Ollama model.
- Dev scripts `style_auto_eval.py`, `loudness_eval.py`, `vision_prior_eval.py` and `convert_aesthetic_head.py` (#1085).

### Security

- The installers check the SHA256 of uv's installer script before running it.
- `cutpoint ui` media links carry a read-only token, the page sends a Content-Security-Policy, and request bodies over 16 MiB are refused (#1085).
- An Ollama login in `--ollama-url`, API key variables and proxy tokens no longer reach project files, logs or child programs.
- Hosted vision models get `source N` instead of file names; 360 `pano.json` no longer stores the camera serial number.
- ffmpeg inputs are limited to the `file` and `pipe` protocols, and `PATH` lookups use absolute directories only (#1085).

## [0.5.0] - 2026-11-10

### Highlights

- Footage detection: `cutpoint detect` and `--style auto` tell gameplay, action cam, talk and general footage apart, ask the vision model about unsure footage and use `gaming` for a gameplay guess (#513, #896, #898).
- Activity profiles are discovered from the footage; only `base` and `generic` ship, and `cutpoint profile list|show|create|validate|delete` manages the library (#906).
- Gaming streams: a dialogue reader marks funny or heated talk, detected events become moments, and the HUD reader learns announcements, score readouts and explosions (#779, #772, #800, #801).
- Resume and memory safety: `cutpoint resume`, resumable clip exports, `--batch-size` and a memory guard with a `low_memory` error (#109).
- Custom scoring styles with `cutpoint style`, and crashes become moments for every style except 360 (#843, #486).
- `cutpoint ui` is redesigned (Graphite theme, filmstrip trim, Cut mode with per-cut transitions) and has a Models tab for the Chat and Vision models, including subscriptions.

### Added

- `cutpoint profile list|show|create|validate|delete` manage the activity profile library in `<CUTPOINT_HOME>/profiles`, with `--json` (#906).
- Activity profile discovery also runs for action-cam footage, and in `analyze` and `edit` whenever a local Ollama answers, without `--vision` (#906).
- `--style auto` and `cutpoint detect` show unsure footage to the vision model; `detect` takes `--vision`/`--no-vision`, `--ollama-url` and `--ollama-model`, and results gain `decided_by` (#513, #896, #898).
- Footage category detection: `cutpoint detect <inputs> [--json]` and opt-in `--style auto` on `analyze` and `edit`, with a HUD text check for unsure sources (#513).
- `cutpoint style list|show|create|validate|delete|features` manages your own scoring styles, used with `--style NAME` (#843).
- Crashes in `crashes.json` become moments for every style except 360, with a Crashes filter and crash badge in `cutpoint ui` (#486).
- A `dialogue` analyze step for `gaming`: a text model marks funny or heated talk, and each stretch becomes a moment titled by what it is about (#779, #782).
- In `gaming`, detected events can create moments of their own, and the candidate list has no fixed cap (#772).
- Learned on-screen announcements, on-screen score readouts and confirmed explosions in the audio become events (#800, #801).
- HUD region discovery labels regions with the vision model and ignores stream chat (#787, #776).
- `--ocr-det-skip` / `--no-ocr-det-skip` (and `"ocr_det_skip"` in `config.json`) for faster gameplay HUD reading, off by default (#807).
- `--visual-index` / `--no-visual-index` (and `"visual_index"` in `config.json`) write the frame embeddings for the AI Chat's visual search, off by default (#789).
- `cutpoint resume <project> [--dry-run] [--json]` re-runs an interrupted or failed run from `progress.json`; `cutpoint ui` offers Resume too (#109).
- Resumable `clips` and `extend` exports keep finished clips for the next run (#109).
- `--batch-size N` on `analyze`, `events`, `crashes` and `360 analyze` unloads models between sources on long runs (#109, #713).
- Memory guard: Cutpoint checks free memory before a model loads and stops with the `low_memory` error when short (`memory_guard` in `config.json`) (#109).
- `cutpoint setup --only whisper` downloads the Whisper model ahead of time; runs load Whisper from the local cache first (#651).
- `assemble <project>` and `edit --no-keep-clips` make the final video without keeping clips (#519).
- `assemble --joins FILE` sets single joins to `cut` or `fade`; Cut mode in `cutpoint ui` sets them per cut (#774).
- Visual candidates: `action-cam`, `action` and `sport` analyses also list scenic views, group shots and cruising runs (#645).
- AI Chat can search the timeline by a text query (`look_for`), set Color, watch a moment and see what analysis saw (#529, #640, #634).
- A Models tab in `cutpoint ui` sets the Chat and Vision models; Vision can use Ollama, the Anthropic, OpenAI and xAI APIs or a subscription (#575, #616).
- `cutpoint proxy`, `cutpoint login` and `cutpoint logout` for Claude Code, Codex and Antigravity subscriptions; `cutpoint ui` starts the proxy itself (#831).
- `cutpoint ui`: Delete this project, Select all in the sequence, multi-source projects, Analysis options, Export picture and audio options, and a single-key shortcuts switch (#746, #745, #546, #549, #550, #748).
- `install.sh` and `install.ps1` offer to install Ollama in full mode; releases attach the installers and `SHA256SUMS` (#525, #531, #696).

### Changed

- **BREAKING:** Cutpoint ships only the `base` and `generic` activity profiles; `hike`, `moto`, `mtb`, `skate`, `ski`, `snowboard` and `surf` are removed, and `--activity` takes only a library name (#906).
- **BREAKING:** the `ski` style is renamed `action-cam`, with no alias; `--style ski` is refused; a `config.json`, project or learned preset that says `ski` stops with an error: analyse again.
- **BREAKING:** action-cam projects keep their features in `action_cam_features/` (was `ski_features/`) (#610).
- **BREAKING:** the `events` VLM layer uses the shared vision model (Ollama `qwen3.5:9b` or the hosted Vision model); the llama-server + Qwen2.5-Omni stack is removed, with the `events` options `--ctx`, `--image-max-tokens`, `--frame-height` and `--no-audio` and `setup --force`, and `cutpoint setup` downloads about 2 GB instead of 8 GB.
- **BREAKING:** the AI Chat consent is version 3, as whole transcripts now go to a hosted chat model during `analyze`; users of one are asked again.
- When `--style auto` is still unsure it uses `gaming` for a gameplay guess, else the General style (`action`) (#896, #898).
- The default vision model is `qwen3.5:9b` instead of `qwen3-vl:8b` (#475).
- `--vision` rates a moment's frames together with what was said in it (#770).
- `assemble` and `edit` have `--format mp4|fcpxml|otio` (#519).
- `--must-include-crash` and the default `must_include_crash` (0.6) apply to every non-360 style (#486).
- Scenic view moments are 5-7 s instead of 3-5 s (#738).
- The `PROGRESS` steps of `analyze` are now 7 and of `edit` 9 (new `dialogue` step).
- The default kill words are generic only.
- `cutpoint ui` has a new look, the Graphite theme, as the default, with a rebuilt center stage, moments grid and side column (#747, #750).
- Faster analysis: styles that do not weigh scenes skip full scene detection, scene detection stays on the GPU, and HUD discovery spends less time on the vision model (#730, #845).
- `assemble --loudnorm` applies one gain to the whole edit, then the limiter, and warns when the edit stays below -14 LUFS (#523).

### Removed

- **BREAKING:** `cutpoint setup --torch-cuda` is gone.
- **BREAKING:** `cutpoint events --preset-scope package` is gone; use `user` or leave it out.
- **BREAKING:** `cutpoint refmatch` and `cutpoint fit` are gone; they are now the development script `scripts/refmatch.py` (`uv run python scripts/refmatch.py match|fit`); learned styles still load.
- **BREAKING:** the personal taste head and its `taste` feature are gone; learned styles rank without it.
- **BREAKING:** `cutpoint 360 check` is gone; use `360 qa <clips_dir>`.
- **BREAKING:** `assemble` with `--format mp4` no longer writes `final.fcpxml` and `final.otio`.

### Fixed

- Busy gameplay beside a kill feed, or with many notices on screen, is no longer taken for a menu (#858, #891).
- A recording that is not 16:9 no longer skips all HUD text reading (#873).
- Stream chat, clock-stamped logs and menu banners no longer over-flag kills and moments (#776, #777, #790).
- Whisper can write laughter markers, and laughter is counted once and more strictly (#791, #792).
- `clips` without `--top`, `--ids` or `--max-total` no longer takes one long moment as the whole edit (#786).
- A vision rating no longer counts once a moment is widened or trimmed (#802).
- An explicit `--ollama-url` or `--ollama-model` now wins over the hosted models and reaches the events and crash steps; a bad port in `OLLAMA_HOST` or `ollama_url` no longer fails a run (#816, #818, #839, #840).
- The VLM layer of `events` no longer invents kills or enemies in games without combat (#596).
- A source that ends loud no longer has its last moment picked again and again (#771).
- `cutpoint detect` and `--style auto` no longer take camera footage with a news lower third for gameplay (#701).
- Vision no longer sends frames to an Ollama on another machine without the user's consent (#631).
- Requests to Ollama no longer follow redirects (#719).
- AI Chat proposes sequences reliably with a local model, reaches length targets and understands more edit phrasings (#733, #737, #739, #743, #864).
- `clips` and `assemble` fill gaps in a source's audio timestamps, so the audio ends with the video (#545).
- HLG exports, previews and stills keep their real saturation (#548).
- 360 clips filmed upright or handheld keep a steady heading and no longer spin (#547).
- Recordings with copied audio tracks are analysed at the level of one track (#685).
- 10-bit sources decode on the GPU in crash detection, the visual index and 360 QA (#870).

### Security

- The PANNs audio checkpoint loads as weights only, so a tampered file cannot run code (#598).
- `CUTPOINT_ASSISTANT_API_KEY` is never sent to `api.anthropic.com`, `api.openai.com` or `api.x.ai` (#504).

## [0.4.0] - 2026-10-29

### Highlights

- One-step installers: `install.sh` for Linux and `install.ps1` for Windows.
- Editions: Cutpoint is full (every feature) or lite (no torch) (#502).
- Automatic color correction per clip with `--color auto|underwater` (#290, #494).
- `cutpoint ui` AI Chat: ask a model to find, add, remove, reorder or trim moments, with Ollama or your own provider (#346).
- Faster exports and runs: parallel NVENC exports, faster fade joins and fewer ffprobe calls (#464, #463, #372).

### Added

- `install.sh`: one-step Linux installer that installs uv and ffmpeg when missing and picks CUDA or CPU torch; `--lite` installs without torch.
- `install.ps1`: the same one-step installer for Windows.
- Editions: Cutpoint is full (every feature) or lite (no torch: no `events` or `gpu` extra) (#502).
- `clips` and `edit --color auto|underwater` and `--color-strength 0-1`: automatic color correction per clip (#290).
- `cutpoint ui` AI Chat: find, add, remove, reorder or trim moments with a local model or your own AI provider (#346).
- `assemble --audio-transition cut|crossfade` sets the audio join apart from `--transition` (#466).
- `cutpoint ui`: Light and Dark themes, a Color slider in Export, a sorted and filtered Moments list, candidate ids on moment cards and a filmstrip on the trim rail (#445, #461, #469, #487, #261).
- `cutpoint ui` One-Click Edit: Highlights, Montage, Clips and Funny moments presets.
- `cutpoint ui`: "Export clips" of a 360 project first stitches the recordings it needs.

### Changed

- A feature that needs a missing extra says it is "not available in Cutpoint lite" and how to install it (#502).
- `--color underwater` grades only clips that look underwater (#494).
- Packaging: the `ui`, `keyring` and `ski` packages are core dependencies, so every install runs `cutpoint ui` and the 360 and telemetry commands.
- `cutpoint ui`: Smart edges is split into Speech-aware cuts and Smart tails.
- Faster `assemble --transition fade`: only the video around each join is re-encoded (#463).
- Faster exports with a GPU encoder: `clips` and `edit` export 2 clips at a time with NVENC (#464).
- Faster runs: a source is probed with ffprobe once per run (#372).
- HUD region discovery is about 22 % faster on a first run (#443).

### Fixed

- `assemble`: the audio and container of `final.mp4` end with the video (#473).
- `cutpoint ui` stills of BT.709 and HDR sources show the same colours as their exports (#441).
- HLG (HDR) exports, `cutpoint ui` previews and stills are brighter, as they came out too dark (#449).
- 360 renders no longer tilt the horizon when the camera turns over in a clip (#442).
- HUD region discovery finds icon kill feeds (#433).
- `clips --force` and `extend` work on macOS and other case-insensitive drives (#247).
- Highlight candidates in game menus and lobbies are left out (#440).
- Parallel exports with NVENC no longer switch to libx264 (#470).

## [0.3.0] - 2026-10-27

### Highlights

- `cutpoint edit <video...> --kind highlights|montage|clips|funny-moments` goes from footage to a finished video with `.srt` subtitles in one command.
- Agent support: a `--json` result envelope on stdout for the main commands, and `cutpoint skill install` / `skill print` for Claude Code.
- Color and audio: HDR and BT.2020 footage is tone mapped to SDR Rec.709, `--lut` applies your 3D LUT, and `--compress-peaks` evens out loud peaks.
- Analysis: `analyze` and `edit` run the reactions, keyframes and crashes steps themselves; game HUD reading ignores menus and the Ollama vision rating is opt-in.
- Safer exports and cancelling: exports are all or nothing, Ctrl+C removes partial files, and a lock stops two runs on one clips folder.
- `cutpoint ui` is a fuller workspace: trim handles, whole-source scrubbing, fast previews, Play sequence, Insta360 360 projects and Settings.

### Added

- `cutpoint edit <video...> --kind highlights|montage|clips|funny-moments` runs analyze, clips and assemble in one command (#2).
- SRT subtitles next to each clip and the final video (#5).
- `--json` result envelope on stdout for the main commands (#4).
- `cutpoint skill install [--dir DIR] [--force]` installs a Claude Code skill; `skill print` prints it (#1).
- `--lut FILE` and `--lut-strength 0-1` on `clips` and `edit` (#290).
- `--compress-peaks off|light|strong` on `clips`, `assemble` and `edit` (#326).
- `analyze` and `edit` run the reactions, keyframes and crashes steps.
- Linux AMD GPUs decode H.264 with VAAPI (#22).
- `cutpoint capabilities` reports torch and the usable decoders and encoders (#22).
- `cutpoint ui`: whole-source preview and trim, fast previews of sources the browser cannot play, Insta360 X3 projects and a Settings dialog (#324, #352, #323, #325, #320, #341, #142, #353).
- HUD presets can define event types with an `events` list (#8).

### Changed

- **BREAKING:** `clips --force` and `extend` refuse a `manifest.json` Cutpoint did not write (#145).
- Exported clips are always tagged BT.709 (#289, #290).
- The Ollama vision rating is opt-in for every style (`--vision`).
- `analyze` writes `events.json` and `events.txt` (and `crashes.json` for action footage) (#408).
- Decoding follows the GPUs detected (#22, #429).
- Less CPU time in analysis: the HUD OCR runs in the background and on fewer threads (#372, #374, #375, #376, #402, #403).
- The `all` extra includes `ui` (#122).

### Removed

- The built-in Rainbow Six Siege HUD preset and the bundled War Thunder preset (`wt.json`) (#8).
- The in-browser "Browse" button and folder browser in the UI's New Project Source field.

### Fixed

- HDR (HLG or PQ) and BT.2020 footage no longer comes out washed out (#289, #412).
- Clips of a recording with the same audio on several tracks are no longer too loud and clipped (#365).
- Audio and subtitle sync in `assemble` with hard cuts and fades (#235, #238, #243, #250).
- `assemble --loudnorm` no longer fails on ffmpeg builds without libsoxr.
- Exports are all or nothing: partial files no longer stay behind (#109, #147, #160, #185).
- `clips --force` and `extend` replace only what Cutpoint made (#145, #213, #239).
- With `video_encoder` `auto`, a GPU encode that fails is redone on the CPU (#109, #113).
- Cancelling and Ctrl+C wait for ffmpeg and remove partial files (#125, #148, #189, #194, #199, #225, #229, #257).
- HUD OCR menu detection leaves out lobbies, map select, result screens and other menus (#312, #319, #409).
- `--vision`: the Ollama rating no longer outranks the analysis (#284).
- `analyze --language` no longer reuses a transcript cached for another language (#371).
- An ffmpeg step that reports progress no longer waits forever (#338).
- Windows paths and `source_remap` on mapped drives, also from Linux (#119, #149, #163, #175, #181, #186, #193).
- A wrongly typed `config.json` value gives one `ERROR` line and exit 1 (#126, #137, #138, #140, #150, #200, #228).
- Windows with the `events` and `gpu` extras no longer fails with `WinError 127` when importing torch (#215).

### Security

- `cutpoint ui` ignores an `exports.json` entry whose export folder or final video points outside the project (#141, #155).
- `cutpoint ui` treats a project metadata file that a link resolves to outside the project as missing (#168).
- Docker image: uv is pinned by version and digest (#112).

## [0.2.0] - 2026-10-22

### Highlights

- Optional `ui` extra and `cutpoint ui`: a browser workspace for analysis, moment preview, trim and reordering, clip export and final assembly.
- AMD GPU video encoding (VAAPI/AMF) next to NVENC, with software fallback, and `cutpoint capabilities` to report what is usable.
- Linux support: llama.cpp downloaded by `cutpoint setup`, a `./cutpoint` wrapper and a Docker recipe for the browser workspace.
- Footage on moved or remapped drives (`source_remap`) and offline footage is handled across the commands.
- `cutpoint setup` downloads faster and verifies what it downloads.

### Added

- Optional `ui` extra and `cutpoint ui`: a loopback-only browser workspace for standard-video projects.
- AMD video encoding (VAAPI/AMF) alongside NVENC, probed at run time, with software fallback.
- llama.cpp backends: Windows Vulkan/CPU assets alongside CUDA, and Linux downloads by `cutpoint setup`.
- Linux Docker recipe for the CPU browser workspace.
- `cutpoint --version`, and a `./cutpoint` POSIX shell wrapper.

### Changed

- **Upgrade note:** the CUDA libraries for GPU Whisper moved to the `gpu` extra; NVIDIA users: add the `gpu` extra (#27).
- **Upgrade note:** CLIP-derived caches change, because the CLIP model for `events` and `crashes` now uses `ViT-L-14-quickgelu`; run `cutpoint events` again before `crashes`, `profile` or `mix`.
- **Upgrade note:** `video_encoder` `auto` now selects AMF (Windows, AMD) or VAAPI (Linux, AMD and Intel); set `"video_encoder": "cpu"` to keep software encoding.
- Project paths can be written `projects/<name>/...` on every OS.
- `cutpoint setup` downloads the PANNs checkpoint from a Hugging Face mirror first (#30, #52).

### Fixed

- `source_remap` and moved footage work across `analyze`, `crashes`, `events`, `clips`, `extend` and the `360` commands (#77, #78, #80, #91, #92, #95).
- Commands that read cached data no longer fail on offline footage (#15, #46, #57, #67, #82).
- Missing-extra messages give the install command that matches the install type (#34, #50, #61, #71, #83, #96, #104).
- `cutpoint events` and `cutpoint 360 analyze` check their model files and tools before they start (#23, #31).
- `cutpoint setup` verifies llama.cpp downloads against their sha256 digest (#35, #36, #59, #70).
- `crashes`: camera knocks while boarding a lift no longer count as a crash (#15).
- `cutpoint 360 director`, `extend` and `360 repair` keep a backup of a file they replace (#15, #48, #58, #60, #68, #69, #81).
- The Ollama default URL is `http://127.0.0.1:11434`, as `localhost` could hang on some Windows machines (#15, #49).
- Linux: GPU Whisper finds the pip-installed CUDA libraries (#33).

## [0.1.0] - 2026-10-21

First public release.

### Added

- Agent-driven command-line interface (`cutpoint`) with `AGENTS.md` instructions, so a coding
  agent can run the edit and read the result files (`highlights.json`, `manifest.json`,
  `events.json`, `transcript.txt`).
- `cutpoint guide` prints the agent guide (AGENTS.md); it ships in the package for PyPI installs.
- Core pipeline: `analyze` (transcription and scene scoring), `clips` (trimmed, numbered clips,
  optional vertical 9:16 crop) and `assemble` (`final.mp4`, DaVinci Resolve timelines).
- Game-stream events with HUD OCR (`cutpoint events`).
- Action-cam telemetry (GoPro GPMF GPS/IMU) and crash detection, with activity profiles
  (`--context` on `profile` and `crashes`, `cutpoint profile`).
- `cutpoint mix`: variety selection of an action day's moments (runs, jumps, crashes, lifts,
  scenery, social), played in arc order by `cutpoint clips --mix`.
- 360 module for Insta360 footage:
  - stitching through the Insta360 Media SDK, which you obtain yourself (see
    `docs/insta360-sdk.md`);
  - a virtual-camera director with subject framing and a wider framing option;
  - per-frame stabilization with a 70% horizon lock;
  - QA and repair of rendered clips.
- Local models only: Ollama (Qwen vision) for frame rating, plus optional downloaded audio,
  OCR and visual models. No API credits are spent on video.
- Windows and Linux support.

### Known limitations

Planned and not yet available: an agent skill, `cutpoint edit` (one-command editing),
`cutpoint init` (first-run setup), JSON output on stdout for every command, SRT transcripts,
and activity profiles for layers other than crash detection.

[Unreleased]: https://github.com/FerventOrange/cutpoint/compare/0.6.0...HEAD
[0.6.0]: https://github.com/FerventOrange/cutpoint/compare/0.5.0...0.6.0
[0.5.0]: https://github.com/FerventOrange/cutpoint/compare/0.4.0...0.5.0
[0.4.0]: https://github.com/FerventOrange/cutpoint/compare/0.3.0...0.4.0
[0.3.0]: https://github.com/FerventOrange/cutpoint/compare/0.2.0...0.3.0
[0.2.0]: https://github.com/FerventOrange/cutpoint/compare/0.1.0...0.2.0
[0.1.0]: https://github.com/FerventOrange/cutpoint/releases/tag/0.1.0
