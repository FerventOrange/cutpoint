# Game streams and gameplay recordings

Cutpoint detects gameplay and uses the `gaming` style (`--style auto`, the default). Give
`--style gaming` when detection picks another style. `--style commentary` suits long stream VODs where the talk matters more than the action. `analyze` also runs the sound-event and HUD-text steps (kill feeds, round banners) when the `events`
extra and models are installed, which re-rank the candidates and let clips run on to the payoff
after the banter; otherwise those steps are skipped with an INFO line. The optional `events`
command adds the model descriptions (`vlm` layer) and can force layers.

For `gaming`, `analyze` also runs a `dialogue` step: a text model reads the whole transcript and marks funny or heated talk, and those stretches become candidates that keep the whole stretch. A candidate such a stretch overlaps is widened to it, and candidates it joins become one, but only when the result stays within 90 s (a longer stretch is a candidate of its own), so an id seen in an earlier `highlights.json` can be gone. A widened candidate drops a silence of 8 s or more (no speech in the transcript) before or after its original moment. See [Dialogue reader](../commands.md#dialogue-reader); `--skip dialogue` leaves it out.

```powershell
cutpoint analyze D:\Videos\Game --out match-night
cutpoint events match-night --player YourGameName     # optional: VLM layer, forced layers; needs the `events` extra and `cutpoint setup`
cutpoint clips match-night --top 8
cutpoint assemble projects/match-night/clips --transition fade --loudnorm
```

Set `player_tags` in [`config.json`](../configuration.md#player_tags) once instead of passing
`--player` every time. Your own deaths are told apart from your kills only when your name is set
this way; without it no event counts as yours.

Your name is an optional hint, never a requirement: `analyze` and `edit` take `--player NAME` too
(`cutpoint analyze D:\Videos\Game --out match-night --player YourGameName`, also a field in the
UI's Analyze dialog), and without it the analysis still finds and ranks the moments. It replaces
`player_tags` for that run and stays in `events.json`, so a re-analysis and a later `events` use
it again; `--player=` (empty) forgets it. Footage that is not gameplay ignores it. The name is only matched against the HUD text on
your computer; no model prompt contains it.

With `--style funny`, a moment where you die and someone reacts (laughter, a scream, or speech
after a pause, within 6 s) gets +8 points, so a friend's warning after the fact ranks higher.
This needs your name set, as above; other styles are unchanged.

## Explosions

The audio layer also keeps PANNs "Explosion" sounds (Explosion, Boom, Eruption). Gameplay is full
of booms, so one counts only when it is `confirmed`: the loudness jumps at least 6 LU over the 3 s
before it, and those 3 s are not near-silent (at least -50 LUFS). A loud boom right after a black
screen is not confirmed: when the 3 s before it to 0.2 s after hold at least 0.4 s of near-black
(mean luma 0.03 or less, such as a loading screen ending; a single dark frame does not count), the
row gets `after_black: true`. Each row in
`events.json` has `loud_jump`, `backing` (a scene cut or OCR text nearby; recorded only, not
required) and `confirmed`. The thresholds are in `settings.explosions`.

Confirmed booms are the built-in event type `explosions`: 4 points each, at most 2 per candidate,
in the gaming, action and sport styles. In `gaming` a boom can nominate a moment of its own.

Limits: your own gunfire can pass, and quiet or microphone-heavy mixes get no explosions. The
first run after updating re-runs the audio model once per source (new class group).

## What `events` adds

| Layer | Detects |
|---|---|
| `audio` | Laughter, screams, cheering, explosions (PANNs) |
| `ocr` | Kill-feed rows (who killed whom, your kills and deaths), round banners, notices, multi-kills, learned announcements, on-screen score changes |
| `vlm` | The shared vision model (Ollama `qwen3.5:9b`, or a hosted (API or subscription) Vision model you allowed in the Models tab) describes candidate windows from frames, the transcript and the other layers' hints |

Outputs (written by `analyze` and by `events`): `events.json` and `events.txt`. `events.txt` interleaves the transcript with the
events by time, which is the easiest file to read when picking segments:

```text
[match.mp4 00:06:31.0] OCR kill: YourGameName > EnemyName. (player kill)
[match.mp4 00:06:36.8] AUDIO: Laughter (0.13, 1.6s)
```

`highlights.json` is re-ranked: sound events and kills near a candidate boost its score, and
the best model window is blended in at 35%. Re-running is idempotent.

With `events.json` present, `clips` also applies event tails: if a payoff starts within
`--event-window` seconds (default 10) after the last word, the clip ends on it. Use
`--no-event-tails` to turn that off.

## HUD presets

OCR regions come from a per-game preset (lookup order in
[Configuration](../configuration.md#hud-presets)). No game presets are bundled. Region discovery creates
one (below); to override it, write your own, in `<CUTPOINT_HOME>\presets` or in a project `hud_presets` folder. The game is
picked from the file or folder name, or set with `--game KEY` (how the name becomes a key:
[Configuration](../configuration.md#hud-presets)). A source whose HUD text lands in other places on
screen than in the footage of that name's preset gets a key and a discovery of its own (the HUD
fit check, same page), as does a source whose game picture differs from the preset's (letterboxed,
vertical or ultrawide footage: another size or place in the frame). Presets without a known 16:9
size (non-16:9, or the size missing or unreadable) made before the check kept the picture are
refreshed once from the project's discovery frames, or else compared in reference cells. To give an older preset the fit check, run
`cutpoint events <project> --discover-regions` on a folder
where that game is the majority; it adds only the check's reference to the preset, made from the
sources that fit.

For a game without a preset, `analyze` (`gaming` and `funny` styles) and `events` run region discovery automatically on its gameplay footage; footage that is not gameplay gets none unless `--discover-regions` or `--game` is given; `analyze` logs `first run for <game>: discovering HUD regions`, which can take several minutes on CPU OCR. It samples bursts of
frames, finds text that changes quickly (kill feeds, banners, notices), ignores static HUD and
world text, and writes a proposal to `<project>\discovery\<game>\` (`proposal.json`, `overlay.jpg`)
and installs it as a preset. A stack of score popups (30% or more of its rows a "+" number alone,
such as "+10" over a label) gets no region, and no extra notice is proposed inside it;
`proposal.json` lists it as a `popup` proposal with `score_rows` evidence. Check `overlay.jpg`, then edit the preset JSON to calibrate.
A discovered kill feed grows by the oldest rows that show only when the feed is full (up to
twice its height). Discovery also notes where new rows appear: when, between frames of a burst,
new rows show at the top, in the top row's place, and push the rows already there down (at least 3 times and in three quarters of the changes
seen), the preset gets `"feed": {"newest": "top"}`, so a full feed's new kills are read; otherwise
the bottom row is read as the newest. Kill feeds without kill words: when at least 30% of the frames with text in a
region at a screen edge show two names split by an icon gap (in at least 3 bursts, with at least 4 different names, at least one of them on both sides of an icon gap somewhere in the region),
discovery proposes it as a `feed` even if names repeat or it shows one row at a time. A short clip
in which no player both kills and dies is therefore not found as a feed. The written
preset then gets `"feed": {"row_notices": true}`. The parser reads icon lines (exactly two names
split by an icon gap) as kills only with a preset whose `feed` has `row_notices` and no team
`colors`, that is a discovered icon feed; the feed's other rows (a name and text, such as
"X has found the bombs") become notices; such rows that stay longer than 20 s, like lobby text, are
dropped. A kill row read as a notice in the frames where its icon gap was missed is one kill, from
the first time the row was seen. With such a preset, menu and scoreboard frames produce no OCR events outside the kill feed,
and icon kills read on menu frames (a settings row such as "Subtitles | Enabled") are dropped too;
an icon kill first read as a still screen opens is not taken as feed activity, so a still menu
is still found as one.
In such a feed, a kill entry that wraps onto two rows (a name, a part in brackets and more text
over a name and a part in brackets, the rows right below each other and lined up) is read as one
kill, the top row's name as the killer.
A region proposed as a `feed` needs a score of at least 0.02, as a banner or notice does (every
feed that reaches it is kept, however strong another feed is; the label step sorts out chat), and a
group of text whose rows change text height (stream chat over a battle log) is split into one
proposal per text size. Then the shared vision model (Ollama, or the hosted Vision model of the
Models tab of `cutpoint ui`) looks at up to four crops of each proposal and says what it is:
`kill_feed`, `player_popup`, `chat`, `notice`, `banner`, `menu`, `readout` or `other`. It does not draw a box; it
names the rectangles discovery found. The crops are of moments whose text there differs, and an
answer of `kill_feed`, `player_popup`, `readout` or `notice` is asked once more with other crops:
kept only when both answers agree, else the rules decide. A `kill_feed` proposal becomes the feed region, a `feed`
the model calls `chat` is left out of the preset (chat is no kill feed and no HUD), and one it
calls anything else but `kill_feed` becomes a `notice`. A `player_popup` proposal (the short lines
near the centre that tell the player what they just did, such as a kill with its points) becomes a
`player_popup` region: a line there with a kill word (killed, destroyed, eliminated, or the
preset's own `kill_words`) is a kill of the player, without `player_tags`; an assist word an assist;
its other lines are read as notices, also a kill word followed by "by" and a word ("Foe downed by Kip": the player was killed), unless the line has points ("+150") or a count ("(x2)"), which keep it a kill (English "by" only). A popup kill within 6 s of a kill the feed read is that kill
(the feed's row is credited to the player, `credit: "popup"`, and counted once); one within 6 s of
a death of the player is dropped. A popup kill or assist read only on frames taken for a menu
counts when it turns up more than 2 s after the screen it is on opened (gameplay the menu test
mistook for a menu); one that shows up to 2 s after a screen opens, also right after other menu
frames, is a results screen's line and is dropped. The labels are saved in the preset (`discovery.labels`,
and `label` on the regions, `discovery.label_v` their version), so this runs once per game. A
discovered preset labelled by an older version is discovered again once, the next time the vision
model answers (your `player_tags`, phrases and `feed` keys are kept, the old file is kept as
`<game>.json.before-label<version>`, `--json` warning `preset_relabelled`); without a model it stays as it is. A call that times out is skipped, and 2 in a row stop the calls for that game; such a discovery gives the `discovery_timed_out` warning and is discovered again on the next run where the model answers (up to 3 tries per preset and model; delete the preset to try again). Until then each run that reads footage with that preset, also one without a vision model, gives the warning again with the tries used or the advice to delete the preset, and records it in `settings.discovery_cut_short` of `highlights.json`. The preset of a game with a `kill_feed` region also gets
`"feed": {"row_notices": true}`, so icon lines in it are read as kills. It runs whenever the vision model
answers: a local Ollama, or an Ollama on another machine or a hosted provider only with your
Vision consent (otherwise the `vision_consent_needed` warning). Without a model an INFO line says
so and the rules decide alone. An Ollama model is loaded first (up to 300 s); when Ollama runs it
on the CPU alone (no GPU memory in `ollama ps`) nothing is asked, an INFO line says so and the
rules decide. Each proposal then gets up to 60 s and all of them 120 s together, the likely kill
feeds first; a proposal that runs out of time ends the labelling and the labels so far are kept.
About 3.5 s per proposal on a GPU, at most 12 proposals.

- The vision HUD map below and its top-up run by default; `--no-hud-map` or `"hud_map": false`
  in `config.json` ([hud_map](../configuration.md#hud_map)) turns them off. The feed labels run
  either way.
- A region at least 90% inside another region of the same kind (a banner in a banner) is left
  out at discovery and at a top-up; a kill feed keeps its parts, and kinds never mix.

Before the labels, the vision model also points at the HUD itself (the vision HUD map). It is
shown up to three full gameplay frames of the discovery, picked so that they cover the
proposals, one call each, and asked to box the kill feed, the score, objective banners and a
replay or killcam marker, and to box stream chat, a webcam and captions so they are ignored; it
only points and does not judge moments. Your `--context` words go into that prompt. OCR then
judges every box: a box counts when the model drew it on two of the frames (or on one when OCR
reads it in many bursts; the third frame is skipped when the first two agree) and the discovery
OCR reads text there (a kill feed in at least 3 bursts, with lines that change; a score with
digits). Its region is the OCR text in the box, padded, never the model's box itself, and covers
at most 15% of the screen (a banner 25%, and its text shows in at most half the frames). A box
that overlaps a proposal names it, and a score readout names every score proposal at least half
inside it (it is not
asked again in the labels); one that does not becomes a region of its own (`"origin": "vision"`
in the preset: `vision_feed`, `vision_score`, `vision_banner`, `replay`). A kill feed with
proposals at least half inside its box (discovery can split a feed's rows at the icon between
the names) becomes `vision_feed` over its box and those proposals (on the picture; its box alone
when that would cover more than the kill feed's 15% cap), and those proposals are left out, so
the feed is read once and in full. A discovered preset whose vision HUD map found a kill feed,
made before this rule, is discovered again once when the vision model answers; the cached model
answers are reused, the `preset_relabelled` warning names the old file, kept as
`<game>.json.before-feedparts1`, and regions you edited by hand are only in that file. With a vision kill feed,
a rule `feed` region in which OCR finds no feed lines becomes a `notice`, while a feed inside a
chat box is labelled `chat` and left out (one in a webcam or caption box is labelled `other` and
becomes a `notice`). A replay marker counts only when the discovery OCR
reads there,
again and again (in at least 2 bursts; misreads such as "DREPLAY" for "REPLAY" count as the
same), a text like the one the model read in it: that text is learned from the footage and saved
with the region (`marker`). Text in a kill feed (the streamer's own kill line) is never taken for
the marker, the region leaves the feed out, and a marker box on a banner or notice (a bomb
notice) is left out with an INFO line. Map and labels share one model load and budget (60 s more for the map).
The map is saved in the preset (`discovery.hud_map`) and its answers are cached per frame in
`<project>\discovery\<game>\hud_map.json`. Without a model, in Cutpoint lite or without Vision
consent for an Ollama on another machine or a hosted model, discovery is as before.

A game that already has a discovered preset in `<CUTPOINT_HOME>\presets` without
`discovery.hud_map` is topped up once, the first time `analyze` or `events` runs for it with the
vision model answering (`The HUD preset for '<game>' has no vision HUD map yet` in the log): a
discovery runs on the project's sources, the map is made, and its confirmed regions are added to
the preset, which is rewritten in place. This happens to a discovered preset you edited by hand
too. A preset `feed` region in which OCR finds no feed lines becomes a `notice` (`"was": "feed"`)
and the map's kill feed is added (a notice or banner region where the map sees the feed is
turned into it), so a preset whose kills stayed at 0 starts reading them; a score or replay
region is added only when the preset has none. The preset records the map and the changes
(`discovery.hud_map.top_up`, with every rewritten region as it was in `originals`), so it is not
topped up again. Before the top-up's discovery the model is loaded; when it runs on the CPU
alone, does not load or gives no map (`No vision HUD map for the preset` in the log), the
attempt is recorded in the cache folder (`hud_map_tried.json`) and not made again until the
preset file or the vision model changes. `analyze` stops its background HUD reading before a
top-up and reads the sources with the topped-up preset. Project presets
(`hud_presets/<game>.json`) and presets without a `discovery` block (written by hand) are never
touched; for those, move or rename the
preset and run `analyze` or `events` again, or run `events --discover-regions` (it leaves the
preset's regions alone, at most adds the HUD fit check's `discovery.fit_ref`, and writes
`projects/<name>/discovery/<game>/proposal.json`) and copy the proposal's regions by hand. A new
or changed region needs new OCR reads (no cache replay).

Replays: text like the region's `marker` in a `replay` region (at least 3 letters, read at least
twice or kept on screen for 1.5 s; each OCR line on its own and no more than twice the marker's
length, so a feed row with a name such as "Playmaker" is none) marks a replay on screen; other
text there, such as a round notice or a player's name, does not. A kill read during it, or
within one read interval after it, is a kill shown again (a killcam or end-of-round replay).
So is a kill read within 8 s after a replay or after the last kill so taken, up to 20 s after
the marker is gone (a replay goes on from another point of view), and a kill read again with the
killer and victim of a live kill read before a replay started, within 60 s of it and no later
after the replay's start than the live kill was before it, plus 8 s (a replay runs at about real
speed; a kill of the player or a death of the player). Such a kill is no kill or death of the player and no teamkill, and it
stays in `events.json` marked `replay`, scoring nothing, like another player's kill
(`replay_of` names the time of the live read of the same kill). A kill read before the marker
shows is live and keeps its credit, also when the replay right after it shows it again. Without
a replay found in the footage, a kill read twice with the same names stays two kills. `events.txt` shows the `replay` flag. The marker's text is picked with what the
model read in it; a replay marker that is on screen in none of the map's frames is not found.

Menus with little text (hangar or crew screens) are found because they hold still: a frame is a
static screen when a small grey thumbnail of the HUD area (the regions but `score` ones, and without the rows of a
feed region that read as [stream chat](#stream-chat-in-a-feed-region), which scroll on over a menu) stays nearly the same, with no feed
sighting or kill within 2 s, for at least 5 s when new menu text shows (at least 2 text lines
that are no preset phrase, first read in that stretch or just before it, each on screen for at
least half of it; one gameplay notice is not enough). Without new menu text the screen needs at
least 10 s plus another menu frame (box, list or text screen) within 15 s, however long it
holds still, so still gameplay (respawn and spectator waits, a preparation phase, an idle player, scoped
moments of about 6 s) keeps its banners. Feed sightings and kills first read before a menu are kept (icon and log kill lines lose their sightings on menu frames); those first read inside a menu
are kept only when the feed changed: first read more than 2 s (`static_feed_guard_s`) after the menu or a
screen inside it opened, and fewer than 3 rows (`text_together`) of that feed on the same frame (icon and
log kill lines also need two team colours). A kill also seen after the menu is kept, timed from there. Menus that keep moving (lobbies, operator select, deploy maps, result screens with
animated backgrounds) are found by their text: a frame is a text screen when at least 5 lines
of new menu text are on screen at once, each staying 6 to 60 s, at least 3 of them first read
within 2 s of each other (a menu opens at once; gameplay labels arrive one by one), for at
least 3 s, with no feed sighting or kill within 2 s (a busy gameplay moment, with name tags,
labels and notices piling up, goes on beside the kill feed; a lobby does not). The rows a
discovered icon feed reads as no kill count as one line together, however many are on screen
at once, so a full feed whose rows the parser cannot read as kills is no text screen; only
three or more rows first read in the same frame count each (a feed adds its rows one at a time,
two for a double kill; a screen whose text lies in the feed's area opens with all of it at once). A line on screen
for over 60 s, or from within 6 s of the start of the read to within 6 s of its end for at least half of it (also when a scoreboard hides it for a while), is part of
the HUD and does not count. A line read at least twice whose height on screen spans 48 px or more (on a 16:9 picture;
less on a smaller game picture inside the frame, as for text sizes)
while its region never held still in between (a label that moves with the camera) does not count
either; regions read in full every time keep all their lines. A gap of up to 15 s between two menu or text screens, with no feed
sighting or kill in between (a loading or matchmaking screen), is menu time too; a still screen
does not count as an end of such a gap. These tests run only when the preset's regions (but `score` ones) span at least a quarter of the frame,
or of the game picture when a frame that is not 16:9 has black bars around it
(`static_area`), since a few small corner regions see too little of the screen.
`stats.ocr.<source>.menu_frames` in `events.json` reports how many frames were left out,
`static_frames` how many of them held still and `text_frames` how many were text screens;
`menu_spans` lists those frames as `[start, end]` spans in seconds. `<source>` is the file
name, or for a name two sources share the name and a short digest of its path (`rec.mp4~1a2b3c4d`).
Highlight candidates in menu time are left out too, by `analyze` and when `events` re-ranks
`highlights.json`: a candidate with half or more of its time in menu spans is dropped, and one
that starts or ends in a menu span is trimmed to its gameplay part when what is left is at least
the style's minimum clip length (menu time only in the middle is kept). An `INFO` line per
source counts the candidates dropped, trimmed and kept with menu time inside. `--ids` picks from
the candidates that are left; a `--segments` file is exported as given.
With `cutpoint -v`, the OCR layer logs one line per frame that is a menu or has an OCR event:
the time, the box count of the regions other than feeds, the centre cover, the recording's
median box count, the thresholds (cover, list, jump), how long the screen held still, whether new
menu text showed (`menu text yes`, `no`, or `-` near feed activity), how many staying lines
were on screen (without such moving lines) and how many of them were first read together (`staying lines`) and the
rule that decided (`cover`, `jump`, `list`, `static`, `text` or `none`). Discovery logs how a kill feed grew (`Feed growth ...`: the row pitch, the frames with
a full feed, what a row needs, and above and below every row tried, with its frames (how many
with a full feed), bursts, label variety and sighting variety, ending in `ok: frames` (seen in
enough frames), `ok: varied` (fewer frames, but a different text per burst while the feed is
full) or `stop: <reason>` (`limit`, `screen edge`, `frames`, `bursts` or `variety`)). These lines hold no OCR text, so they can be shared when tuning a preset.
Force or skip it with `--discover-regions` and `--no-discover`.

OCR reads only inside the preset's regions, so discovery also looks for text that keeps showing
outside all of them (the discovered regions and the screen-centre big-text check, which reads
only text at least 36 px tall) but too rarely to be found as changing text, such as a brief
objective message at the top edge. From the frames it already read, it keeps text lines with
at least 4 letters (60% of the characters) that are not static labels, groups lines that stay
at one screen anchor (left edge, right edge or centre) and proposes up to 2 extra `notice`
regions, `extra_notice` and `extra_notice2`, for lines seen in at least 3 bursts. Left
out are a line that is, for 80% of its sightings, one or two texts (misreads and
cut-off reads count as the same text; the same phrase with another name does not) and shows in
more than 2 bursts per text and in at least 30% of the frames of those bursts, such as a map or
mode label or a lobby line (a notice that recurs but shows in only one of the 4 frames of each
burst stays; text in 2 of them is taken for a label, as a name plate that shows now and then
would otherwise become a region, so a two-frame notice that repeats one text in 3 or more
bursts is left out); a
line that is mostly short readouts (at most 8 letters and digits, with a digit or mixed case) of
at most 4 texts with digits left out, such as a gauge (a column of short player names has more
texts and stays); stacked lines that are mostly such labels; and a line seen mostly in frames
with far more text than usual (a partial scoreboard). When the preset already has regions with
`"origin": "outside"`, they count against the 2. These regions carry `"origin": "outside"`, which the preset loader ignores. A new
preset gets them with the other regions; the INFO line `Discovery: text shows outside the ...
regions` gives their rectangles, burst and frame counts, never the text. For a game that already
has a preset, `--discover-regions` never changes the preset's regions (it only adds the HUD fit
check's `discovery.fit_ref`): the extra regions are listed under
`suggested_regions` in `proposal.json` (with sample texts in the `proposals` evidence) and an
INFO line says to copy them into the preset's `regions` to have OCR read them. `overlay.jpg`
draws them in magenta.

A preset JSON has `regions` (`name`, `x`, `y`, `w`, `h`, `kind`: `feed`, `notice`, `banner`, `score` (see [Score readout](#score-readout)) or `player_popup` (the player's own score popup: its kill lines are the player's kills); optional `gate`: `det` (default: text detection, recognition only when the text layout changed) or `read` (detection and recognition every time, for `score`); an older preset's `"gate": "mask"` reads as `det`, with one WARNING; optional `every`; optional `upscale`, for `read`: read the crop enlarged to this many times its reference size),
`banner_phrases`, `player_tags`, `match` hints and optional `feed` settings. Coordinates are in
1920x1080 reference pixels. A 16:9 video fills the reference; any other is fitted whole and
centred at one scale (see [Limits](#limits)), so a hand-written preset made for non-16:9 footage maps
differently now and may need its coordinates adjusted. A small example, saved as
`my-game.json`:

```json
{
  "match": ["my game"],
  "regions": [
    {"name": "feed", "x": 1500, "y": 100, "w": 400, "h": 300, "kind": "feed", "gate": "det"},
    {"name": "banner", "x": 660, "y": 80, "w": 600, "h": 100, "kind": "banner", "gate": "det", "every": 3}
  ],
  "banner_phrases": ["VICTORY"],
  "player_tags": ["MyName"]
}
```

A preset can also define its own event types (what an event is worth, how clip tails end, which
moments the vision model describes first) and the game name used in the vision prompt; see
[Event types and prompt keys](../configuration.md#event-types-and-prompt-keys).

## Learned announcements

Pop-ups that are no preset phrase can still count. A big-text line that comes back as a short
pop-up all through one source is learned as an announcement: its event in `events.json`
gets `announce: true` and `announce_words` (the learned words) in `details`, and counts as the
`announcements` event type. Any line counts, a one-word line too. A line is learned by its words
of 4 letters or more; a short line with digits, a shorter word and no such word ("4 VS 5") by
its shape, digits as `#` ("# VS #"); the shape needs a word of 2 letters or more, so one letter beside digits is never learned. Such digit lines make no event otherwise. A bare number
("+100", "12:34") is never learned. A `score` region's reads never become text events or announcements, and a line another region reads with its box centre inside a `score` region is dropped (the region's other lines stay). A word must show at least 10 times,
in at least 4 different 10-minute stretches (so a source of at least 30 minutes), with a median
gap of at least 30 s, and at most a fifth of its appearances may stay longer than 30 s (labels
and place names stay). Reads within 8 s of each other are one appearance. Only big text is
learned: notice-sized lines (item and action prompts recur there), feed rows and banners never
are, and text that stays on a screen (the same word with the same name beside it
3 times in a row, each within 60 s) keeps only its first. Learning runs on the cached reads, so
it needs no new OCR.

An announcement is boost-only: it adds 3 points (at most 2 counted) to a candidate that already
exists, and it never makes a moment of its own or seeds a vision window, in `gaming` too. A line
shown often in a source (a phase or team caption every round) counts less each time: up to
max(3, 3 per hour) times in full, above that each at sqrt(allowance / count), keyed by its
learned words. Round banners, kills and score changes are outcomes and keep their points.

A moment a round banner or multikill nominated is labelled with the banner's words
(`won-round`, `match-point`), unless the `events` VLM window over it names it (see
[Candidates](../commands.md#candidates)).

## Score readout

A small number on the HUD that holds still and now and then steps by one, such as a round score,
a lap or a counter that counts down, can make events. Discovery looks for it in the frames it
already reads: a box that holds a number of 1 or 2 digits (one stray glyph beside it, such as an
icon stuck to the digit, is allowed; never a clock with `:`, a share with `%` or a pop-up
starting with `+`), at one screen spot in at least 6 bursts, one value all through 80% of those
bursts (a timer, ammo or a speed changes within the seconds of a burst), at least 2 values over
the bursts and none above 30. Up to 2 such spots become `score` regions (`score`, `score2`),
read once a second (every 3rd frame at the default 3 fps) and enlarged to 2.5 times their
reference size, as thin digits read far better that way. For a game that already has a preset,
`--discover-regions` lists them under `suggested_regions` in `proposal.json` (unless the preset
has a `score` region) and leaves the preset alone; copy them into its `regions` to read them.
Presets discovered before this have none, and are not discovered again for it. A new region
means new OCR reads (no cache replay).

A value counts once it is read twice in a row with a confidence of 0.7 or more. A change is an
event when the new value is one more or one less than the old, the old one stayed at least 15 s
and the HUD showed no number for at most 60 s in between. Each spot keeps the direction of its
first change: a counter that counts down is fine, and a step back afterwards is no event.
Anything else (a reset between matches) is taken as the new value without an event, a
value that comes back within 15 s is a misread, and reads on menu frames are left out. A spot
whose value changes more often than every 15 s (median) or that shows more than 12 values is no
score (a fast-changing clock or ammo) and makes no events. A move up of two or more (a spot whose first change was up) is an event too when the new value
is plausible: it stays 15 s, is read at least four times, is at most 60 s after the old one and
does not fall back to the old value within a minute. A move that is not plausible, and any drop
of two or more in a spot that counts down, is ignored on its own; a spot with three of them is no
score (a count of items, gadgets placed or charges used, that drops by several at a time or jumps
back and forth). A jump up in a spot that counts down is a reset and changes nothing. A slow counter that only ever steps by one (lives, grenades) still makes events. Each change is an OCR event of `type` `score` in
`events.json`, labelled like `4 > 3`, at the last read of the old value, with `before`,
`after`, `seen_at` (the first read of the new value), `gap_s`, `region` and `slot` (the spot's
centre x in reference pixels) in `details`; `events.txt` shows it as `OCR score: 4 > 3` and the
vision model gets the hint `on-screen score: 4 > 3`. It counts as the `score_changes` event type
(see [Event types and prompt keys](../configuration.md#event-types-and-prompt-keys)).
`stats.ocr.<source>.score_slots` in `events.json` lists per spot its reads, values, changes
and whether it was disabled; the log has one INFO line per source naming the disabled spots. A `score` region is left out of the HUD area the static-screen
test compares, so adding one does not change the other regions' events.

## Kill feed rows without a preset

Without a preset (or with one that sets no `kill_words`), these generic kill words read text rows:
`destroyed`, `killed`, `eliminated` and `assist`. A game's own verbs (`shot down`, `crashed`,
`has crashed`, `wrecked`, `set afire`, ...) are not default words, so `Kip shot down Alder` is not
read unless a preset's `kill_words` lists the word (`"crashed": "crash"` for a crash verb). Region
discovery does not learn kill words: write them into the preset's `feed`. A name's bracket group
(`Kip (Tiger II)`) is kept as the vehicle of the kill only with the preset's own `kill_words`. On an
icon feed (`Kip (Tiger II) [icon] Alder (Zeta)`, no kill word) the groups are always the
`killer_vehicle` and `victim_vehicle`, and pale text after the icon that OCR glued to the victim's
name (a weapon's name) is left out of it.

A clock-stamped log
(`2:20 Name destroyed` over a wrapped line) is joined into one row first; only the kill words read
such a log.

On any feed, a `:` or `;` (also full width) before `assist`, `crashed` or a word that reads as a kill
makes the row chat, so `Marlin: killed that corner` gives no event. This holds with a preset's own
`kill_words`. A clock that starts the row (`2:20`, `[2:20]`, `(2:20)`, `#2:20`) and a clan tag's own
colon (`[A:B] Kip destroyed Alder`) do not count; a colon elsewhere does, also in `Kip 2:20 destroyed
Alder`.

Player tags (`--player`) tolerate OCR variants: spaces and punctuation are ignored, look-alike
letters (`0`/`O`, `1`/`I`, `5`/`S`) are one, and a clan tag or weapon read with the name still
matches. A tag shorter than 5 letters and digits must match a whole word of the name. A longer tag
may also be read with a letter dropped or added (7 letters or more), or with two (12 or more) or
three (16 or more) letters wrong, and one read as another counts only from 12 letters: a 9-letter
`Emberfall` matches `Emberfal`, not `Emberwall`. A row cut at the wrong place between the names
(`Stonhar,QQ` and `uillmerefox7`) is credited to the side that holds most of the tag, and to
neither when the halves are equal; this is done for a tag of 7 letters or more only. A name that only has your tag inside it matches, as before; a name that needs an edit to hold a shorter tag (under 12 letters) matches only as a whole name or word (`Dunmorrow` is no `Dunmore`).
Two kills by one killer within a few seconds are two kills when the victims' names clearly differ;
the same victim read with an OCR error (`8oxer` for `Boxer`) stays one kill.
A recurring system line that was read as a kill row (a notice that comes back five times in the
feed region, 10 s or more apart) gives no kill; a notice that is a kill's own row does not count towards that.

Limits: a `name verb name` row with any other verb stays unread unless a preset's `kill_words` lists
it. A feed that writes a colon before its kill word (`Kip: killed Alder`) reads as chat and gives no
kill. On a feed not labelled chat (see
[Stream chat in a feed region](#stream-chat-in-a-feed-region)), chat without a colon still reads as a
kill, as `bro just killed that corner` does, and a row whose colon OCR lost on one frame can still
read as a kill. Clock-stamped chat without a colon can also be read as
a kill by the log join: with a later clock-stamped row such as `12:31 Alder left` below them,
`12:30 Kip he got destroyed` and `that was so bad` join into one row with a kill word. The two rows
alone are no log and give no kill. A log kill seen only inside a menu span is not kept, even if it is
real.

## Stream chat in a feed region

A stream overlay can put the chat where discovery finds a "feed". When the vision model answers
during discovery, a region it labels chat is left out (see above; a preset discovered before
this keeps the region, labelled `chat`, but it is not read). Without it, or for a chat it
did not see, a chat shows far more different
text lines than a kill feed, so a discovered feed region is judged by the distinct lines it read per
hour over the whole OCR pass (text boxes read with low confidence or under 3 letters and digits are
not counted, and a line read again with a few letters misread counts once):

- 6000 lines per hour or more, on at least 10 minutes of footage: the region is chat and gives no
  events, except from log rows at its edge (see below). An INFO line says so.
- 3000 to 6000 lines per hour, on at least 10 minutes of footage: it stays a feed, with a WARNING
  that it may be chat.
- Under 10 minutes of decoded footage at the chat rate: it stays a feed, with a WARNING that the
  footage is too short to tell. Under 10 minutes below the chat rate, it stays a feed with no
  warning.

A hand-made preset is never relabelled: its feed stays a feed, with a WARNING when it reads like
chat. A preset made by discovery has `"source": "discovered"`; if you edit it by hand it keeps that
key and is still relabelled, so remove the key to stop it.

A discovered region at the chat rate can also hold the game's log, above or below the chat. Its
rows are split where the text height changes or where a row's own rate of lines crosses the
chat rate, and a block of rows at the top or the bottom of the region that reads at a feed's rate
keeps its events (one row only below the unsure rate). Kill lines read from icons, with no kill
word, are the exception: in a region that reads as chat they are dropped, and its notice rows
count as no menu text. The other rows stay chat. A chat box that
mixes log and chat lines in the same rows still goes wholly to chat, so those log events are lost.
A log whose rows are rarely on screen (a fading kill feed), chat faster than the region is read, or a
row that never changes (a header, an input line), is not split off: the region goes wholly to chat.

The OCR stats list each feed region under `feed_regions`: `label` (`chat` or `feed`),
`lines_per_hour`, `lines` (the distinct lines read), `merged` (those lines once the close OCR
variants of one line, read again within 20 s, count once; `lines_per_hour` is of these), `hours`,
and `dropped`, the events removed from a chat region by type.
A chat region also has `bands`, its rows top to bottom: `y0` and `y1` (reference px), `text_h`,
`lines`, `merged`, `lines_per_hour` and `label` (`feed` or `unsure` for the rows whose events are kept, else
`chat`).
A kept region can also have `unsure`, `too_short` or `chat_like` (hand-made preset) set to true.
The raw text stays in the raw OCR cache.

The label and the row rule of [Kill feed rows without a preset](#kill-feed-rows-without-a-preset) are
separate. The label drops a discovered feed at the chat rate, all but its log rows. The row rule
looks at one row, on any feed: a `:` or `;` before the kill word makes that row chat, also on short
clips, on feeds below the rate and on hand-made presets, where the label removes nothing. Other rows
of those feeds are read as usual. Cached OCR interpretation is redone once after the update.

## Limits

- OCR samples 3 frames per second, so event times are accurate to about 0.3 s.
- Recordings that are not 16:9 (21:9, 4:3, vertical) are fitted whole and centred into the 16:9
  frame HUD regions are measured in, at one scale, so regions keep their shape. Discovery
  crops the black bars off a letterboxed picture and reads it at about the text size of 16:9
  footage (ultrawide gets a larger decode, up to the size the OCR detection reads, so 32:9 stays a
  little smaller; 16:9, 4:3 and 16:10 without bars are read as before);
  the OCR read still reads the whole frame. Discovery and the OCR read find the picture between such black bars
  (once per recording, cached) and measure feeds at its edges, centred text, region sizes and
  text heights against it, so feeds, banners and notices on such a picture are classed and
  sized as on a 16:9 recording. Discovery's grid, row, slot and padding sizes and its menu test
  follow the picture too, as do the spots the OCR read tells score counters apart by and its
  menu test's centre cover. A discovered preset of such footage from an earlier version is
  discovered again once in place (your `player_tags`, phrases and `feed` keys are kept, the old
  file is kept as `<game>.json.before-geometry<version>`, `--json` warning
  `preset_rediscovered`; one the vision model labelled only when the model answers), and its HUD
  text is read again once. 16:9 recordings are not checked for
  bars.
- Text colours are unreliable on bright backgrounds, so colour-based teamkill detection is off
  for discovered presets.
- The vision model's window descriptions are a soft signal: they boost a candidate but never lower it.
- Stream layouts with the game in a box: HUD regions cannot be remapped into the box. Crop the
  clips instead with
  `--crop auto` or a per-segment `"crop": "W:H:X:Y"`.
- `--avoid "GLOB@START-END"` marks ranges that are never decoded. Passing the complement of the
  windows you care about restricts OCR to them, which saves hours on long VODs. Each range is
  widened by 2 s on both sides.
