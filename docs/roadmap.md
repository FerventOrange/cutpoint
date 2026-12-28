# Roadmap

Cutpoint is meant to be a universal AI footage editor: you give it footage and nothing else, it
detects what is in the video and scores the moments from that. Settings such as the style are
overrides, and what you ask for, such as funny moments or a length, steers the result. This
page shows what has shipped and the milestones that come next. Future versions have no dates.

## Shipped

```mermaid
---
title: "Cutpoint releases"
---
timeline
    2026-10-21 : 0.1.0 first public release
               : analyze, clips, assemble pipeline
               : AGENTS.md agent-driven CLI
               : Game HUD OCR events
               : Action-cam telemetry and crashes
               : Insta360 360 module
    2026-10-22 : 0.2.0 cutpoint ui browser workspace
               : AMD and NVENC encoding, capabilities
               : Linux llama.cpp setup and Docker
    2026-10-27 : 0.3.0 cutpoint edit, one command to a finished video
               : --json envelope and Claude Code skill
               : HDR tone mapping and LUTs
               : Safer exports, locks, hardened UI
    2026-10-29 : 0.4.0 one-line installers, full and lite
               : AI Chat assistant with BYO providers
               : Automatic color and underwater grade
               : 360 auto-stitch on export
    2026-11-10 : 0.5.0 Vision role, local or hosted with consent
               : Subscription proxy for hosted models
               : Visual overhaul, filmstrip trim, Cut mode
               : Per-cut transitions
               : Gaming analysis with event candidates
               : Dialogue reader for funny and heated talk
               : Visual index for AI Chat search
               : Crash moments and custom styles
               : --style auto, detect the footage category
               : Activity profiles discovered from the footage
               : Resume for interrupted runs
               : Timeline format choice, FCPXML or OTIO
    2026-11-29 : 0.6.0 Auto is the default for analyze and edit
               : Action footage category
               : --context carries your words about the footage
               : Re-rank with another style in seconds
               : Overlay layer, first version
               : Cheaper vision rating, no renaming
               : AI Chat reads requests in other languages
               : Cache size control and self-checks
               : Hardening pass across CLI and UI
    2026-12-15 : 0.7.0 AI Chat fits the edit to a length
               : AI Chat reads requests in more languages, with range cuts and renames
               : Kill feeds and HUD read on more footage
               : Self-checks warn when the kill feed reads little
    2026-12-26 : 0.8.0 Safe files and one clock
               : Exports, deletes and the clips folder no longer replace or remove a file of yours
               : Analysis, clips, previews and 360 read one saved sound and timing source
               : Stalled or hung ffmpeg runs are stopped and retried
               : One tested ffmpeg build, installed by setup and the installers
               : AI Chat moves cuts to sentence ends (snap)
```

The footage category is already detected for each source. Known limits are listed in
[Known limits](known-limits.md).

## 0.9.0: Labels first, then ranking

- **Done when:** the tune set has labelled sources in every bucket (gameplay with a kill feed, action-cam with telemetry, talk, vlog), a label pool is drafted for an action-cam ride without telemetry, and each scoring change in 0.9.0 shows a tune-set gain with no bucket worse.
- **Measured by:** the bench on the labelled tune set (keep/skip in the top 10 and 20, reference overlap, pairwise order), with the owner's labelled holdout run only at release, and an owner blind grade at release.
- Labels first: opt-in local labels from UI edits, where an exported moment is a keep and a removed one a skip ([#1077](https://github.com/FerventOrange/cutpoint/issues/1077)).
- Labels first: more labelled videos ([#1392](https://github.com/FerventOrange/cutpoint/issues/1392)). Six label pools come from the 2026-12-22 pilot; the three gameplay pools are graded first, the other three later.
- Labels first: kill labels are drafted after the pool grades, then kill credit and replay kills in the bench ([#1088](https://github.com/FerventOrange/cutpoint/issues/1088)). The kill-feed fixes they measure are in 0.11.0.
- Models earn their cost: the local dialogue reader stays on unless the bench shows harm ([#1486](https://github.com/FerventOrange/cutpoint/issues/1486)), per-region OCR rate ([#1083](https://github.com/FerventOrange/cutpoint/issues/1083)) and then the HUD-map top-up ([#1485](https://github.com/FerventOrange/cutpoint/issues/1485)).
- Scoring: score per second for long dialogue ([#1087](https://github.com/FerventOrange/cutpoint/issues/1087)), corroboration and variety ([#1076](https://github.com/FerventOrange/cutpoint/issues/1076)), black bars in text and menu rules ([#1949](https://github.com/FerventOrange/cutpoint/issues/1949)).
- Ad and sponsor segments are built end to end; the issue stays open for the owner's grading of the detected ad stretches and for hosted models and other footage ([#1862](https://github.com/FerventOrange/cutpoint/issues/1862)).
- Two talk holdout sources, a podcast and a vlog, are to be replaced by fresh ones never used for tuning; the two used ones then join the tune set ([#1392](https://github.com/FerventOrange/cutpoint/issues/1392)).
- A logo or other text that stays on screen or keeps coming back gives no announcement points ([#1909](https://github.com/FerventOrange/cutpoint/issues/1909)).
- Vision rating on by default, after the labelled set shows a gain ([#1392](https://github.com/FerventOrange/cutpoint/issues/1392)).
- Exports keep the picture's timing: a clip of an MP4, MOV or MKV recording starts on the frame shown at the cut ([#2194](https://github.com/FerventOrange/cutpoint/issues/2194)), and an export keeps its sources' frame rate when they all share one ([#2186](https://github.com/FerventOrange/cutpoint/issues/2186)).
- Joined program streams and stream copies: a joined `.mpg` gets a stream copy ([#2197](https://github.com/FerventOrange/cutpoint/issues/2197)), a jump ahead is not missed by the timing map ([#2198](https://github.com/FerventOrange/cutpoint/issues/2198)), and a clip of a recording read through its stream copy no longer judders at some start times ([#2200](https://github.com/FerventOrange/cutpoint/issues/2200)).

## 0.10.0: Auto everywhere and parity

- **Done when:** a mixed folder, an audio-only podcast and a lite install each give a sensible edit with no flags, and every request the AI Chat can serve has a CLI and agent equivalent.
- **Measured by:** a category accuracy run on the labelled sources (full and lite, with and without vision) with no source worse, a parity table checked by tests (chat operation to CLI command), and `cutpoint edit` on an audio file and on a mixed folder end to end on real footage.
- The tune set gets a labelled mixed-footage source, with the category per segment ([#903](https://github.com/FerventOrange/cutpoint/issues/903)).
- Category per segment of one project ([#903](https://github.com/FerventOrange/cutpoint/issues/903)) and mixed 360 and flat folders ([#341](https://github.com/FerventOrange/cutpoint/issues/341)).
- Measure detection on lite installs ([#904](https://github.com/FerventOrange/cutpoint/issues/904)) and Auto following a Talk best guess without vision ([#914](https://github.com/FerventOrange/cutpoint/issues/914)).
- Audio-only input such as podcasts ([#908](https://github.com/FerventOrange/cutpoint/issues/908)).
- Auto can pick the sport category ([#2026](https://github.com/FerventOrange/cutpoint/issues/2026)).
- Custom styles used by `--style auto`, phase 3 of [#514](https://github.com/FerventOrange/cutpoint/issues/514).
- AI Chat pacing for every kind of footage ([#1493](https://github.com/FerventOrange/cutpoint/issues/1493)), themed talk edits from the CLI and agents ([#1870](https://github.com/FerventOrange/cutpoint/issues/1870)), the AI Chat runs CLI commands you approve ([#706](https://github.com/FerventOrange/cutpoint/issues/706)).
- Remove the old sound path, step 6 of [#1978](https://github.com/FerventOrange/cutpoint/issues/1978), only after one release with no sound problem, counted from 0.9.0 because 0.8.0 had one, fixed in [#2189](https://github.com/FerventOrange/cutpoint/pull/2189) ([#2158](https://github.com/FerventOrange/cutpoint/issues/2158)).
- Leave out chosen audio tracks ([#1630](https://github.com/FerventOrange/cutpoint/issues/1630)) and set each track's level ([#1632](https://github.com/FerventOrange/cutpoint/issues/1632)).
- Loudness against game audio ([#512](https://github.com/FerventOrange/cutpoint/issues/512)).

## 0.11.0: Depth

- **Done when:** the kill-feed fixes raise labelled kill recall and precision, and the 360 ski bench passes the owner's hand check (the camera holds the subject or the direction).
- **Measured by:** the kill-label bench built in 0.9.0 ([#1088](https://github.com/FerventOrange/cutpoint/issues/1088)), the OCR CPU A/B rules from [#1432](https://github.com/FerventOrange/cutpoint/issues/1432), the 360 `qa --compare` edge-cut rate against the 9% baseline ([#11](https://github.com/FerventOrange/cutpoint/issues/11)), and the caption splice rate for [#1011](https://github.com/FerventOrange/cutpoint/issues/1011).
- Kill-feed parser fixes after the kill labels ([#1602](https://github.com/FerventOrange/cutpoint/issues/1602), [#1606](https://github.com/FerventOrange/cutpoint/issues/1606), [#1612](https://github.com/FerventOrange/cutpoint/issues/1612), [#1613](https://github.com/FerventOrange/cutpoint/issues/1613)) and the real round score on long recordings ([#872](https://github.com/FerventOrange/cutpoint/issues/872)).
- Detect the player's name from the footage, after the kill labels ([#2062](https://github.com/FerventOrange/cutpoint/issues/2062)).
- A newer OCR model, with merged kill-feed boxes ([#1432](https://github.com/FerventOrange/cutpoint/issues/1432)).
- 360: clean-up pass in the UI ([#344](https://github.com/FerventOrange/cutpoint/issues/344)), AI Chat director edits and manual framing ([#707](https://github.com/FerventOrange/cutpoint/issues/707)), the wearer classifier tagging distant people ([#1519](https://github.com/FerventOrange/cutpoint/issues/1519)).
- Editing: editable transcript ([#260](https://github.com/FerventOrange/cutpoint/issues/260)), re-timed words ([#1011](https://github.com/FerventOrange/cutpoint/issues/1011)), vertical video that follows the subject ([#1382](https://github.com/FerventOrange/cutpoint/issues/1382)).

## On hold

No milestone until the condition in each issue is met.

- Chat and editing: model-chosen clip order ([#2](https://github.com/FerventOrange/cutpoint/issues/2)), llama.cpp provider, voice input and attachments for the AI Chat, music bed under speech ([#1383](https://github.com/FerventOrange/cutpoint/issues/1383)), color correction stages 3 to 6 ([#290](https://github.com/FerventOrange/cutpoint/issues/290)).
- 360: stereographic projection ([#9](https://github.com/FerventOrange/cutpoint/issues/9)), GPU remap ([#10](https://github.com/FerventOrange/cutpoint/issues/10)), edge cuts with wider framing ([#11](https://github.com/FerventOrange/cutpoint/issues/11)), per-clip IMU time offset ([#13](https://github.com/FerventOrange/cutpoint/issues/13)).
- Hardware: Intel QSV and Apple VideoToolbox ([#448](https://github.com/FerventOrange/cutpoint/issues/448)), GPU vendors ([#1434](https://github.com/FerventOrange/cutpoint/issues/1434)).
- Ranking, waiting for labels: visual blast signal ([#874](https://github.com/FerventOrange/cutpoint/issues/874)), vision window budget ([#1074](https://github.com/FerventOrange/cutpoint/issues/1074)), vision scores per video ([#1075](https://github.com/FerventOrange/cutpoint/issues/1075)), words seen by frame rating ([#1528](https://github.com/FerventOrange/cutpoint/issues/1528)), vision priors ([#1529](https://github.com/FerventOrange/cutpoint/issues/1529)).
- UI research: source timeline ([#1719](https://github.com/FerventOrange/cutpoint/issues/1719)), grouped clips ([#1720](https://github.com/FerventOrange/cutpoint/issues/1720)).

This page is updated at each release. The [CHANGELOG](https://github.com/FerventOrange/cutpoint/blob/main/CHANGELOG.md) has the details.
