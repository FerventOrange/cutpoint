# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.0] - 2026-12-26

### Highlights

- One sound and timing source: the analysis, clip exports, previews, the waveform and 360 clips read each recording's sound from per-track sound files, so late, empty or copied tracks stay in place and a silent clip of a `.ts` or `.mpg` no longer stops an export (#1978, #2131, #2132, #2148).
- Damaged sound no longer stops an export: the clip gets the sound that decodes, silence where it is damaged and a warning; a clip that goes silent is reported (#2137).
- A stuck ffmpeg is stopped and retried once instead of waiting forever, also on a computer too busy to check it on time (#2088, #2174).
- Ctrl+C and Stop end ffmpeg within seconds, on Windows too, and on Windows a clip export's or `assemble`'s ffmpeg no longer outlives a Cutpoint that crashes or is ended from Task Manager (#2088, #2129, #2139).
- Safer project files: a clips folder or project file Cutpoint cannot prove its own is kept, a damaged project is marked in the workspace, and a damaged project file or record of exports is not written over (#1993, #2163, #2155, #2168).
- AI Chat moves cuts to sentence ends with the new `snap` op instead of trimming at guessed times (#2164, #2173).

### Added

- `cutpoint ui` shows a banner listing the model files the install expects and lacks, with each command; Download runs `cutpoint setup` as a job after a confirmation (#1718).
- AI Chat makes an edit from what people say: ask for a theme, or the best conversations, and it reads the whole transcript and proposes whole conversations (#1870).
- `cutpoint setup --only ffmpeg` (also part of `cutpoint setup`) installs the one ffmpeg build Cutpoint is tested with, 9.0.2, into Cutpoint's own folder on Windows and Linux; if it fails, setup still installs the models and then exits 1; `cutpoint capabilities` shows which ffmpeg is used (#1984).
- `--style auto` and `cutpoint detect` record per source whether the vision footage check answered (`vision_check`), and warn with `vision_check_missing` when a check that could have changed the category got no answer (#2052)
- `--player` on `analyze` and `edit`, and a field in the Analyze dialog, give your in-game name so the kills in a game's kill feed count as yours; `--player=` forgets it; a later `events` reuses it (#2063)
- The web UI keeps a project that could only be partly deleted in the project list, marked "Partly deleted" with the files left, and offers only Delete for it (#2072)
- The web UI shows a finished job's warnings under the Jobs status line, not only in the job log (#2074)
- A clip exported silent with a `sound_unconfirmed` warning is marked `"sound": "unconfirmed"` in `clips/manifest.json` (and in the `--json` clip list), so it can still be found after the run (#2079).
- The Export panel names clips exported silent because their sound could not be confirmed ("Silent: sound not confirmed"), so you can check them (#2085)
- A clip export whose ffmpeg stops making progress (no CPU or disk activity for 2 minutes) is stopped and retried once instead of waiting forever; `CUTPOINT_STALL_TIMEOUT` sets the wait (#2088).
- While an export first reads a recording's sound, the workspace's Jobs line says so, with how far it is (#2146)
- The project menu of cutpoint ui marks a project whose highlights.json or ui/meta.json cannot be read as "(damaged)", names the file and says what to do (#2163)
- sequence apply takes a snap op that moves clip cuts to the nearest sentence end and keeps them there in the export (#2164)
- The workspace's missing-models banner downloads a missing Ollama vision model onto that Ollama as a job with its progress, and lists it only when Vision uses that Ollama (#2165)
- AI Chat: "make every cut land at the end of a sentence" moves the cuts to sentence ends with the snap op, instead of trims at guessed times that cut into words (#2173)

### Changed

- The overlay layer is off by default: `analyze`, `edit` and a plain `events` no longer run it, `cutpoint events <project> --layers overlay` does, and overlay events found earlier are kept (#1485).
- The oldest ffmpeg Cutpoint supports is now 6.1 (was 5.1); the docs, installer and error hints say so (#1900).
- The agent guide behind `cutpoint guide` moved to `src/cutpoint/guide.md` and the root `AGENTS.md` is now a short contributor file; `docs/commands.md#json-output` lists every `warnings` code (#1624).
- AI Chat: when your message says in full which part to keep or cut, how long to make the edit or how much to take off, and the assistant's proposal misses it, Cutpoint now builds that edit itself and shows it first, with the assistant's proposal as the suggestion "As the assistant proposed", instead of asking the model again; "keep only 2 to 3 minutes" keeps that range rather than fitting the edit to 2 to 3 minutes, and an export setting you did not ask to change is left out with a line instead of being sent back (#1842, #1462)
- A fit to a length in the AI Chat now chooses each clip's cut from every pause it could cut at, so it lands more often and plans far less; a clip that stays keeps each dialogue stretch it plays whole, may lose an event whole, and the line names what kept it from cutting more (#1884)
- Shorten in the AI Chat now chooses its cuts as a fit to a length does, from every pause each clip edge could be cut at: it no longer cuts a whole dialogue stretch out of a clip that stays, keeps a stretch across two touching clips in one piece, from the start or end takes all a clip can give before cutting the next, never passing over one that could give, and plans the edit far fewer times (#1886)
- The analysis now reads each recording's sound from saved per-track files, which keeps late, empty or copied tracks in place; the cache keeps about 1.4 GB per hour per stereo track of each recording, speech recognition runs once more for recordings already analysed, and the audio tracks are compared again, so an export of a project analysed before may include other tracks (`CUTPOINT_SOUND_FILES=0` turns this off) (#1978)
- Changelog lines go into one file per change in `changelog.d/`, joined at release (#1983).
- Cutpoint uses its tested ffmpeg build before one on `PATH`, and warns once per command when it uses another one (#1984).
- The installers (install.ps1, install.sh, lite too) and the Docker image install the tested ffmpeg build with `cutpoint setup --only ffmpeg` instead of WinGet, apt, dnf, pacman or zypper; an ffmpeg you have is left alone. A system with no tested build (macOS, Windows on ARM, other rare ones) keeps the old install (Homebrew, WinGet or the package manager) and Cutpoint warns that it is not the tested one (#1989).
- `clips --force`, `extend` and `edit --force` stop before encoding when a clips folder made before this version, or one with an edited manifest, cannot be proved Cutpoint's; rename it or use `--out` (#1993).
- AI Chat: a few harmless slips in the assistant's edit (an `add` or `add_range` whose `at` is a time of the edit rather than a position, which now goes in after the clip playing at that time, an `add` at a negative position, a `remove` of a clip that is not there or an `add` of a clip already there) are repaired by Cutpoint instead of asking the model again, so these turns take one model call; the proposal says what the assistant asked and what Cutpoint changed, and a clip already there that Cutpoint moves gets "Leave it where it is" as a suggestion (#1997).
- `--no-vision` and `"vision": false` now turn off only the per-moment vision rating, no longer the footage check, HUD map, kill-feed labels and overlay reads: to keep sending no frames, add `"vision_detect": false` to config.json (or pass `--no-vision-detect`); detect's `--vision` is now `--vision-detect` (#2041)
- `assemble --captions` no longer writes `<output>.ass` next to the video, so it can't replace a file of yours with that name; the captions are still burned in and `final.srt` holds their text (#2043)
- `extend` in place now says that a clip you renamed (also in case only) was kept as it is, not extended and left out of manifest.json; a refused file is named as it is spelled on disk (#2048)
- Cutpoint records the finals and 360 QA files it writes; `360 qa` no longer replaces a QA file you changed, and keeps a sheet it did not write (#2053)
- A clip without sound in a `.ts` or `.mpg` recording with several audio tracks no longer stops the export on ffmpeg 7 and later: it gets a silent track and a `sound_unconfirmed` warning that names it, on every ffmpeg version (#2070).
- The clips manifest also marks a clip whose sound could not be read (`"sound": "unreadable"`, with the `sound_unreadable` warning) (#2079)
- In the AI Chat, "tighten it" takes out pauses, "tighten it by 20 seconds" shortens, and "delete the clip at 1:30" removes the clip that plays there, built by code when the model's proposal misses it (#2082)
- A run stopped because ffmpeg stalled twice reports the error code `export_stalled` or `measure_stalled` in `--json`, not `error` (#2088).
- `assemble` now also stops a hung loudness measurement of the final or of `--compress-peaks`, as it does its other ffmpeg runs, and runs it once more under the same one retry per final (#2109)
- The Jobs status line says plainly when an export, assembly or loudness measurement ended because ffmpeg got stuck twice, and shows the message with what to do (#2110)
- The Export panel names clips that are silent because their sound could not be read, next to those whose sound could not be confirmed (#2113)
- A clip of an analysed recording now has sound as long as the clip also when the recording's sound ends inside it, and a recording whose sound files cannot be used says so once in the log (#2119)
- With `--compress-peaks`, a clip of an analysed recording is measured from the same saved sound its export reads, so how strongly it is compressed and levelled can change slightly (#2121)
- Previews in `cutpoint ui` of an analysed recording take their sound from its sound files: every track mixed and placed as in clips; previews made earlier keep their sound; a mono recording's preview then plays at its clip's level (about 3 dB lower than before) (#2122)
- The waveform in `cutpoint ui` of an analysed recording is computed from its sound files, every track mixed; waveforms made earlier are computed again once (#2130)
- A clip export from a recording that was not analysed yet, or whose sound files the cache limit removed, now reads its sound once into sound files first, and every clip takes its sound from them (#2131)
- A 360 clip takes its sound from the recording's sound files when they can be used, as a flat clip does: one render, and a clip without sound in its range is silent at once (#2132)
- A clip from a recording whose sound is damaged in places now gets the sound that decodes, silence where it is damaged and a `sound_damaged` warning, so one bad audio track no longer stops an export; a clip that goes silent for over half a second because sound is missing gets a `sound_gap` warning (#2137)
- The Export panel also names clips whose sound is silent in part because it could not be decoded in the recording (#2142)
- A 360 clip's export makes the recording's sound files first when they are missing, and measures its `--compress-peaks` compression from them (#2148)
- `clips` says when it ignores `--size` or a crop because the export has 360 clips (#2150)

### Fixed

- Audio: a duplicate audio track that starts later than the first is now left out of the mix (#1761).
- Rerank: after `events --layers overlay`, it no longer asks for a new analysis for layers whose results are still there for every source (#1873).
- AI Chat: a "make it shorter" proposal that adds clips you did not ask for and makes the edit longer is sent back (#1852).
- AI Chat: on Windows, a private login or key file swapped while it is being checked is refused (#1860).
- Recordings whose audio tracks end at different times keep all their sound in the analysis, clips, preview and waveform; affected audio is made again once (#1917).
- Vision rating: Ollama rating requests carry a fixed seed and a fixed context size, so the same frames repeat their rating with the same model setup; `analyze` rates moments with older cached ratings again (`rerank` leaves them unrated until then), and ratings can still differ between setups, as a hosted model's can (#1771).
- Crossfade joins with a long row of very short clips no longer re-encode the whole video on Windows (#1480).
- Clips whose display matrix mirrors the picture come out right in the final video, alone or mixed with others (#1936).
- Games with black bars around them in a vertical or ultrawide video get the same still and text menu checks as without bars (#1665).
- Crossfade joins no longer play clips that carry a rotation tag partly upside down or turned twice (#1902).
- A clip without any sound in its range, such as one after the recording's audio has ended, is exported with a silent audio track; on ffmpeg 7 and later it stopped the whole export (#1955).
- Menus that hold still behind a stream's chat overlay are found as menu time again (#1850).
- 360 clips and previews have the sound of every audio track, as flat clips do, not only the first track's (#1931).
- Audio: some duplicate audio tracks (mainly speech and music) that play up to 1 ms off the other one are now left out of the mix, so the sound is no longer too loud (#1897).
- AI Chat: a cut in a different place than the part you named, such as "remove 0:40-1:00", is sent back (#1851).
- 360: the levelled view is upright right after a gap in the camera's motion data; clips exported before keep the tilt until exported again (#1867).
- Audio: when an audio track ends early and another track holds the same sound for longer, the longer one is now used, so the sound no longer stops early (#1889).
- Exported clips, 360 renders and crash checks keep their last frame on ffmpeg 7.1, and 360 renders from two lens files on older versions too (#1899).
- 360: after a hard fall the levelled view is upright again at once, not upside down or tilted for up to 20 s (#1518).
- MKV, MPEG-TS and MPEG-PS (`.mpg`) recordings with an audio track that starts seconds after the others get their old analysis audio and `cutpoint ui` preview made again once, with that track in time (#1878).
- A preset hint now matches a file name with accents typed in either Unicode form, composed or decomposed (#1728).
- Deleting a project with an accented name keeps a video another project uses as its source, also on macOS disks that store names decomposed (HFS+) (#1914).
- On-screen overlays: one vision call that times out no longer stops the reading (#1758).
- AI Chat: "cut 2:00 to 3:00" answered with a new length for the whole edit is corrected to that cut, no longer to keeping only that part (#1840).
- Deleting a project keeps every video another project uses, also one in its source folder that is not analysed yet, read through `source_remap` or spelled differently (#1933).
- Deleting a project keeps its final videos and clips while another project's files cannot be read, and keeps the videos a stopped first analysis uses (#1942).
- Deleting a project keeps a video or folder another project has typed with a `\\?\` prefix on Windows, as it does without it (#1948).
- `cutpoint ui`: deleting a project with a locked file whose name is not valid Unicode answers that the file is in use, no longer an error (#1950).
- `clips --force` no longer stops at a folder named like a clip's `.srt` when that clip has no transcript, so gets no `.srt`; with a transcript it still stops (#1964).
- `clips --force` with the clips folder open in another program on Windows stops before the export, names the folder and says to close it and re-run (#1961).
- `highlights.json` of action-cam projects records what the overlay layer did (#1776).
- A damaged or cut-off spot inside a clip is noticed in recordings without audio too: the clip ends before it and you are told (#1952).
- On-screen overlays: text in pictures and on full-screen cards no longer counts as a name caption (#1773).
- Clip labels, clip file names and the project folders `cutpoint ui` makes keep the letters and accents of every script (`001_東京の夜.mp4`) (#1745, #1872).
- `cutpoint ui`: Describe the footage and Look closer with vision can be set before an analysis, the first one too, in every style (#1068).
- A game whose key is a Windows device name (`con`, `nul`, `com1`...) gets a preset and discovery folder name every OS accepts; presets already saved under such a name still load (#1729).
- `clips --force` and `extend --force` no longer replace your own clip or subtitles whose name differs from a new one only in upper or lower case on network and FUSE folders that ignore case (#1930).
- `clips --force` no longer replaces your own clip whose name differs from an exported one only in upper or lower case when the folder also holds a hard link of that kind (`README` and `readme`) (#1913).
- `clips`, `edit` and `extend` no longer delete a folder of yours named like a new clip or its `.srt`, nor a file you add under such a name during the export: they stop and name it (#1937, #1938).
- `extend` no longer stops at a folder named like a clip's `.srt` when that clip has no transcript, so gets no `.srt` (#1962).
- Crossfades and re-encoded cut joins work on ffmpeg 7.1 (#1881).
- AI Chat: the check that a private login or key file was not swapped uses the 128-bit file id on Windows, as ReFS (Dev Drive) does not keep the 64-bit one unique (#1685).
- AI Chat: when a fit to a length falls short, its line names speech as well as exact clips when speech kept a clip from being cut (#1805).
- Times read from the picture of a `.ts` or `.mpg` recording whose sound starts before its picture (on-screen text, the visual index) are no longer early or late (#1725).
- AI Chat keeps the lengths and ranges its model read: "the video is 2 minutes long" is no longer a length to fit to, and "cut out 1:00 to 1:30" removes no clip (#1749).
- The fallback reading of a cut takes nothing off when any negation comes before the trim verb, reads "shorten/tighten the first N" as no amount (tighten asks the pauses), "remove the first N" as time off that edge, and an edge after the length ("trim 10 s off the end") (#1839).
- AI Chat reads in any language whether you ask to add clips, keep only some, or change an export setting: "make it shorter, I didn't ask you to add clips" no longer lets a proposal add clips that make the edit longer, and "keep only the kills" may remove most of them (#1855).
- Events: the vision model's window descriptions on Ollama are asked with the same fixed seed as the ratings, so a run on an empty cache repeats; descriptions cached before are asked again once, and kept while no vision model answers (#1871).
- On Windows, deleting a project on a network share or a drive that is not fixed now asks at once before deleting for good, instead of saying Cutpoint cannot tell whether the Recycle Bin keeps the files (#1904).
- Joined `.ts` and `.mpg` recordings are recognised by the timestamps in the file, the same on every ffmpeg version; with ffmpeg 7.1 the end of some was left out of the analysis (#1908).
- `cutpoint events` no longer looks for a game HUD in footage that is not gameplay, unless `--discover-regions` or `--game` asks for it; a preset made from such footage before is still used until you delete it (#1909).
- Deleting a project removes a clip, its `.srt` and the clips folder's `manifest.json` only while each is as Cutpoint wrote it; a clip you changed since, and the clips folder of a project made by an older version, stay and are listed with the reason, and clips with accented names on an HFS+ disk no longer stay behind (#1914).
- 360: after an update that makes the cached orientation track outdated, `360 qa` computes it before the horizon check of exported clips (a recording it cannot read is named), and `360 status` shows `views:old?` instead of `yes` for a view layer the new track may reject (#1916).
- Taking over a folder lock left by a killed run no longer lets two runs hold the same folder at once, or loses the lock of a run that is still going (#1928).
- `extend --reuse` no longer copies a clip exported before the last fix of the sound: `manifest.json` records the audio mix of each clip (`audio_mix`), and a clip made with an older one, or from a manifest without it, is exported again once (#1940).
- `extend` in place makes a clip again that a stopped or killed run had finished, once you moved the file of yours that stopped it, and names any other clip missing from the folder in the new `missing_clips` warning instead of dropping it silently (#1956).
- Clips of `.ts` and `.mpg` recordings with a duplicate audio track start at the right moment and keep their sound (#1968).
- Clips of an analysed recording take their sound from its sound files, so a silent clip of a `.ts` or `.mpg` no longer stops the export, gets a "sound not confirmed" warning or uses memory that grows with the recording (#1978)
- Deleting a project keeps a file another project uses as its source when that source is recorded as a loopback share path such as `\\localhost\H$\...` (#1982)
- Clips: a file of yours in a clips folder is never replaced or deleted when an export is interrupted or runs at the same moment; Cutpoint replaces only files whose size and time are as it recorded them (#1993).
- `clips --force` and `extend` keep a clip you trimmed, replaced or renamed, and your edited subtitles, instead of replacing them; they stop before encoding only when a new clip needs that name (#1996).
- AI Chat and `cutpoint sequence apply`: an `add`, `add_range` or `move` at position 0 puts the clip first, as the assistant means it, where an `add` at 0 went last and a `move` to 0 was refused (#1997).
- AI Chat: with overlapping speakers, a gap after one speaker's word that another speaker's longer word still covers is no longer taken for a pause, so a range cut, a tighten, a shorten or a fit to a length no longer cuts there through that word (#1999)
- A joined .ts or .mpg recording whose clock jumps back and later returns is repaired like other joined recordings (#2001).
- On Windows, deleting a project keeps a file another project uses as a source when that project names it through `127.0.0.1`, `::1`, `localhost.`, this computer's name or a drive share such as `\\<computer>\D$` of any computer, not only through `localhost` (#2003).
- Deleting a project no longer removes a file added to a `<clips>_qa` folder just before its files are removed (#2018).
- Deleting a project removes the clips, their `.srt`, the manifest and the QA files one by one, also to the Recycle Bin / Trash, and keeps any file added to or changed in a clips or QA folder meanwhile, or added to `ui/` while the delete runs; the number of items the delete says stayed is now what is left (#2023).
- Deleting a project keeps every video another project may use when that project's sources cannot be read, instead of dropping the protection (#2030)
- A transcript made again no longer reuses the crashes, kept dialogue or vision window descriptions made from the old one (#2032)
- The memory guard no longer lets the visual models load on the CPU with less free memory than CLIP needs (#2035)
- A 360 stitch in which no video can be read is now a failed stitch, so the export uses the 360 preview instead of failing (#2038)
- edit --kind funny-moments now runs the analysis steps that fit the footage: no game HUD reading on talk or vlogs, crash detection on action footage; the funny style itself is unchanged (#2042)
- Deleting a project names the right file when one is in use, a locked `ui/review.json` says once what to do, and the delete reply lists the files that stayed (#2050).
- Exporting a clip with no sound in its range no longer hangs now and then with ffmpeg 9.0.2 (#2057)
- Deleting a project no longer removes a file of yours named like a final, such as `wedding-final.mp4`; only finals and QA files Cutpoint recorded go (#2058).
- One-Click Edit repeats the vision choices of the last analysis and says so in its log (#2060)
- A project whose delete had to keep a file of Cutpoint's, such as a final another project uses, stays in the list as partly deleted, so a later delete can remove the rest (#2067).
- Deleting a project to the Recycle Bin names the file that is in use, and the delete dialog mentions final videos and clips only when it moves some (#2069)
- A 360 clip export gives picture and sound graphs of their own, as a flat clip does, so ffmpeg 9.0.2 no longer hangs on a 360 clip without sound (#2076)
- After a project delete that could not finish, the page gives the reason in one short phrase and tells a read-only file from one in use (#2077)
- A fresh analysis of the same recording now gives the same transcript every time on the same machine, also when other recordings are analysed with it; Whisper loads again before each further recording it transcribes, which adds up to about 20 s per further recording (#2081).
- Ctrl+C stops a run within a few seconds when the ffmpeg or ffprobe it waits for hangs, on Windows too (#2088).
- A clip, a preview frame or an analysis frame from a `.ts` or `.mpg` recording shows the right picture, not a later frame or no picture at all (#2091).
- A browser preview window of an MPEG-TS or MPEG-PS recording now starts on the frame you asked for, not frozen on a frame up to one key frame interval later (#2094)
- After updating, the frame index of a .ts or .mpg recording is made again once where that is quick (with an NVIDIA GPU, or the light index without one): its frame times were on an older clock (#2099)
- `assemble`'s own ffmpeg runs (the join, the pieces of a fade, the loudness and captions pass) are now stopped when they hang, run once more, and then end the run with an error that says what to do, instead of running forever; an earlier final is left as it was (#2101)
- `360 qa` stops, changing nothing, when its output folder holds a record of written files that was kept aside (`.cutpoint-written.unreadable.json`), instead of replacing or deleting QA files that record may list (#2112)
- A 360 clip exported silent because its sound could not be read has "sound": "unreadable" in clips/manifest.json, as other clips do (#2115)
- Ctrl+C stops analysis within a few seconds while it grabs frames, even when an ffmpeg hangs (#2117)
- Ctrl+C while `clips --compress-peaks` or `assemble` measure loudness to plan an export now stops within a second or two, on Windows too (#2123)
- Starting the proxy on Windows no longer fails now and then with a PermissionError while another Cutpoint process checks the proxy's folder (#2126)
- On Windows a second Cutpoint process no longer makes the proxy's key or credential writes fail for a moment, and reading the proxy's keys while they are rewritten no longer fails (#2127)
- Ctrl+C right as ffmpeg or ffprobe starts no longer leaves it running after Cutpoint exits (#2129)
- A Ctrl+C right after the 360 stitcher starts no longer leaves it running (#2133)
- Ctrl+C right as a watched ffmpeg starts no longer leaves running what it had started (an ffmpeg behind a wrapper script) (#2134)
- On Windows, a folder whose lock file is still being removed is reported as busy instead of stopping with a permission error (#2138)
- On Windows, a clip export's or assemble's ffmpeg no longer keeps running when Cutpoint crashes or is ended from Task Manager (#2139)
- A 360 clip's "director path re-planned" line says when the moment's kind differs, and the help says that --size and --crop do not apply to 360 clips (#2149)
- --game refuses a name that clashes with an existing preset or that Windows cannot store, instead of writing over the preset, and a detected game uses an existing preset spelt in another case (#2152)
- Changing a project's style or description in the workspace no longer writes over a damaged ui/meta.json: the change is refused and the page says why (#2155)
- A 360 clip whose recording has one lens file cut off or written shorter ends where that file ends and is reported as cut short, instead of keeping its length with half of the picture standing still (#2157)
- A HUD discovery cut short by vision model timeouts is warned about again on every later run that reads with its preset, with how to retry, and is recorded in highlights.json settings (#2162)
- An export no longer waits for good when a wrapper used as ffmpeg leaves a process holding its output open that the stall check cannot see: the time limit ends it (#2166)
- An export no longer writes over a damaged record of the project's exports: the old file is kept as ui/exports.kept-<date>-<time>.json, and the job's log and the Export panel say so (#2168).
- A stalled or runaway ffmpeg is stopped at its time limit also on a computer too busy to check it on time (#2174)
- A copied sound track no longer plays twice in the preview or counts twice in the waveform of an analysed recording; previews made before are kept. (#2177)

## [0.7.0] - 2026-12-15

### Highlights

- AI Chat fits the edit to a length you ask for: `fit_to` keeps the best clips that fit, removes a tightened clip whole, and stays under "at most" or over "at least" (#1781, #1782, #1370).
- AI Chat reads lengths, parts to keep or cut, pauses, export settings and renames in more languages, and works out the numbers itself (#1787, #1811, #1833).
- AI Chat cuts exact amounts and ranges ("trim 30 seconds", "cut 2:00 to 3:00") and keeps only a range you name ("keep only 2:00 to 3:00"); a shorten that changes clips outside a range you cut is sent back (#1354, #1788, #1831).
- Kill feeds and HUD reading work on far more footage: icon feeds on team-coloured plates, vertical, letterboxed and ultrawide gameplay, and Chinese, Japanese, Thai and Indic scripts (#1789, #1533, #1571, #1095).
- A new `feed_no_kills` self-check, and sharper `feed_quiet` and `kills_uncredited` checks, warn when the kill feed reads nothing or too little (#1512, #1491, #1798).
- `cutpoint ui` gets captions on the stage preview, a pinned Save models bar, better keyboard and screen reader support, and the AI Chat's suggested clips in the Storyboard (#1548, #1617, #1578).

### Added

- `fit_to` sequence op and AI Chat fit the whole edit to a length; `shorten` can set each clip's length with `to` (#1370, #1369).
- AI Chat renames clips, and `cutpoint sequence apply` takes the same `rename` op (#1712).
- AI Chat cuts an exact amount of the edit ("trim 30 seconds") and picks the cut points at sentence ends (#1354).
- AI Chat and `cutpoint sequence apply` `tighten` cut dead air inside clips, keeping whole exchanges: pauses over 2 s, or every pause with `"mode": "every_pause"` (#1711, #1386).
- `feed_no_kills` self-check warns when the kill feed reads many lines but almost no kills (#1512).
- `cutpoint ui`: CC button for captions on the stage preview and `final.srt` captions in the final player, and the workspace works better with the keyboard and screen readers (#1548, #1620, #1563).
- `cutpoint ui`: Models tab keeps a Save models and Discard changes bar at the top and asks before you leave with unsaved changes (#1617).
- `cutpoint ui`: Storyboard shows the AI Chat's suggested clips in place and marks added clips as New (#1578).
- HUD discovery's vision labels name a player's own score popup and place regions on the game picture inside black bars (#1534, #1559, #1576).
- The installers answer Yes on Enter to the `cutpoint setup` and `qwen3.5:9b` prompts, and `cutpoint capabilities` lists `missing_models` (#1484).

### Changed

- **BREAKING:** Cutpoint now needs Python 3.13 (was 3.12) (#1487).
- **BREAKING:** `assemble --model` and the Captions model choice of `cutpoint ui` are removed: `assemble --captions` burns in the clips' subtitles, and a clip without subtitles gets none, with a warning (#1481).
- **BREAKING:** the vision rating has no time cap any more: `vision_time_share` is ignored and `settings.vision` drops `share`, `budget_s`, `budget_base` and `capped`, `skipped_by_cap` becomes `skipped_by_limit` and `stopped` reads `"stuck_call"` instead of `"time_cap"`; two analyses of the same footage rate the same moments, and a stuck model is stopped when one call takes over 120 s (#1708).
- **BREAKING:** `clips` and `assemble` on a 360 project stitch the recordings first, as the UI export does; `--no-stitch` keeps the old behaviour (#1405).
- **BREAKING:** `--style auto` no longer calls footage gameplay from a static overlay alone (score bug, chyron, logo, FPV OSD); game recordings without a screen recorder's tags ask the vision model and get `style_ambiguous` without one (#1347).
- The first `analyze` after upgrading reads some caches again once (HUD discovery, vision ratings and event windows, dialogue, transcripts of .ts/.mpg with late audio), so it takes longer on existing projects.
- AI Chat `shorten` and `fit_to` answer faster on long sequences (#1769).
- `cutpoint cache --prune` also removes profile discovery and 360 check files of an older prompt or format version (#1284).
- Action-cam laughter and yells use the reactions step's sound classes (#1479).
- HUD discovery reads ultrawide and letterboxed gameplay at the text size of 16:9 footage (#1592).
- `--color underwater` also grades clips that do not look underwater, such as blue water, and falls back to the luma levels of `--color auto` when a check stops its per-channel correction (#1479, #1539).
- Footage with no game seen by the vision model or the HUD text is no longer treated as gameplay with `--vision-detect-all` (#1479).

### Fixed

- AI Chat: no longer drops an export setting when it refits, changes settings you did not name, or reads "don't remove the intro" as a removal (#1817, #1821, #1750).
- AI Chat: "trim the first 5 minutes" is read as time off that edge even without the intent model, "shorter" with no amount is read in any language, and a proposal that cuts elsewhere or makes the edit longer is sent back (#1830, #1814, #1815, #1833).
- AI Chat: "about" and "at least" lengths no longer overshoot or wrongly report an edit as short (#1816, #1782).
- AI Chat: exact cuts no longer hide a neighbour clip or take more than asked, and shortens no longer make a neighbour play footage the edit did not have or start or end a clip inside a dialogue stretch (#1466, #1694, #1702, #1692).
- AI Chat: a shorten inside a part you name is no longer sent back because another op of the proposal, such as a tighten, changes clips elsewhere (#1832).
- AI Chat: `tighten` counts pauses, not cuts, and keeps laughter and other sounds heard between words (#1716, #1721); a trim stays where asked on export (#1691).
- AI Chat: Auto-filled marks survive a re-apply, a local Ollama model that repeats itself is asked once more, and its answers appear above proposals (#1699, #987, #1713).
- AI Chat: "start over" proposes removing every clip; adds keep dialogue and events whole, "30 s longer" adds about that much, and same-named files keep their number (#1368, #1375, #1372, #1391, #1291); an unexpected error in one edit no longer ends the turn (#1393).
- Hosted Claude models that refuse forced tool use answer intent reading and Vision requests again (#1733); hosted Anthropic Vision gets the answer format (#1639).
- Self-checks `kills_uncredited` and the AI Chat no longer mistake a kill feed that read no kills for a working one (#1790, #1798, #1799).
- Kill feeds: icon feeds, split killer and victim halves, wrapped rows, menu rows over the feed, chat panels and game logs beside chat no longer give wrong or missing kills (#1789, #1706, #1601, #1531, #1793, #1611, #1532).
- Vision ratings score menus, loadout, death screens, scoreboards and replays low, and event windows of non-gameplay footage are no longer described as a video game (#1739, #1795, #1796).
- HUD discovery and OCR on vertical, letterboxed and ultrawide gameplay find feeds, banners and notices again (#1533, #1565, #1570, #1571, #1591, #1593, #1594, #1641).
- Phone clips with a rotation tag are read and exported upright; 21:9, 4:3 and vertical HUD regions land on the HUD (#1032, #1265).
- Audio that starts later than another track or than the picture (.ts, .mpg, multi-track) lines up in analysis, exports, waveform and preview (#1724, #1064, #1735).
- Laughter on quiet tracks and dialogue stretches without laughter are found and ranked; talk stretches no longer overlap or lose words (#1709, #1479, #1657, #1661).
- Lower-thirds, scoreboards and gauges are read on footage with sparse keyframes (#1764, #1348).
- A HUD discovery whose vision calls time out warns (`discovery_timed_out`) and runs again (#1086).
- `analyze --recover` on a cut-off file finishes, and MKV with audio ending before the picture is no longer a read error (#1634, #1637, #1510); `analyze --json` warns with `read_stopped_early` naming a source whose read stopped early (#1510).
- `cutpoint ui`: Models tab, double-click and save races no longer lose edits; trim rail, playback during drags and moves, and job messages are corrected (#1619, #1496, #1577, #1579, #1481).
- A failed write or killed run no longer leaves a project half-updated; `resume` and `edit` find moved sources, and resuming a partly failed `edit` keeps its exported clips (#1480).
- A HUD text read that fails on one source skips only that source, and joins of 100 or more clips no longer fail on Windows for a too-long command line (#1480).
- Login and TLS files on a drive without Full control are no longer refused (#1283); `cutpoint ui` refuses a project name that differs from its folder by case on Windows (#1286).
- Installers find ffmpeg via `CUTPOINT_FFMPEG`, the installers and `cutpoint capabilities` report a missing ffmpeg instead of success, and `CUTPOINT_LITE=off` no longer installs lite (#1490, #1476).
- `config.example.json` no longer turns off the footage check of `--style auto`; an unknown `--style` and a wrong `cache_max_size` are clear errors (#1477, #1285, #1511); bugs print a traceback and out-of-memory stops as `low_memory` (#1498).
- Model reply warnings no longer show the reply text; it is logged with -v (#1648).
- After logging out of the last subscription, `cutpoint ui` no longer starts the subscription proxy for a saved login that is gone (#1481).
- `clips --ids` and `assemble --ids` leave out an id that overlaps one named before it, with a warning; Extend padding no longer makes two clips of one source play the same footage twice (#1479, #1475).
- A source replaced at the same path no longer brings back its old dialogue or crashes, and two sources with one file name keep their own transcript lines (#1479).
- Gameplay with a stream chat overlay no longer has chat read as menus or kills after a HUD preset is relabelled (#1846).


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

[Unreleased]: https://github.com/FerventOrange/cutpoint/compare/0.8.0...HEAD
[0.8.0]: https://github.com/FerventOrange/cutpoint/compare/0.7.0...0.8.0
[0.7.0]: https://github.com/FerventOrange/cutpoint/compare/0.6.0...0.7.0
[0.6.0]: https://github.com/FerventOrange/cutpoint/compare/0.5.0...0.6.0
[0.5.0]: https://github.com/FerventOrange/cutpoint/compare/0.4.0...0.5.0
[0.4.0]: https://github.com/FerventOrange/cutpoint/compare/0.3.0...0.4.0
[0.3.0]: https://github.com/FerventOrange/cutpoint/compare/0.2.0...0.3.0
[0.2.0]: https://github.com/FerventOrange/cutpoint/compare/0.1.0...0.2.0
[0.1.0]: https://github.com/FerventOrange/cutpoint/releases/tag/0.1.0
