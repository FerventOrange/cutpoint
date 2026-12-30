# Command reference

Each command has a short summary, a usage line, an options table and folded Details blocks that
open on click. `cutpoint <command> --help` gives the full option list of your installed version.
JSON keys, error and warning codes and result-file fields are in the [Reference](reference.md).

In the examples, `cutpoint` means `uv run cutpoint` (or the installed tool):

```powershell
uv run cutpoint analyze D:\Videos\ride.mp4 --out ride
```

| Command | What it does |
|---|---|
| [`ui`](#ui) | Open the local browser editing workspace (127.0.0.1 only) |
| [`capabilities`](#capabilities) | Report GPU vendors, working encoders, transcription, torch and Insta360 SDK support |
| [`edit`](#edit) | Analyze, export clips and assemble the final video with subtitles in one command |
| [`analyze`](#analyze) | Find and rank highlight candidates |
| [`detect`](#detect) | Detect the footage category and the style `--style auto` picks |
| [`events`](#events) | Detect sounds and HUD events, and describe windows with a model |
| [`clips`](#clips) | Export moments as numbered clips |
| [`extend`](#extend) | Re-export a clips folder with more padding, keeping names and order |
| [`assemble`](#assemble) | Join clips into one video, or write their timeline |
| [`stage`](#stage) | Copy sources on slow or network storage to a local folder once |
| [`crashes`](#crashes) | Action-cam module: find crashes and wipeouts and write `crashes.json` |
| [`rerank`](#rerank) | Re-rank an analyzed project with another style from its caches |
| [`sequence`](#sequence) | Show the project's sequence (the one `cutpoint ui` edits) or change it with the AI Chat's edit ops |
| [`resume`](#resume) | Re-run an interrupted, failed or partial run from its `progress.json` |
| [`profile`](#profile) | Pick or discover the project's activity profile, and manage your profile library |
| [`style`](#style) | List, show, create, validate and delete your own scoring styles |
| [`mix`](#mix) | Action-cam module: pick a varied set of moments and write `mix_segments.json` |
| [`setup`](#setup) | Install the tested ffmpeg build and the models |
| [`paths`](#paths) | Print the resolved data folders |
| [`cache`](#cache) | Remove source cache folders by age or down to a size cap |
| [`guide`](#guide) | Print the guide for AI agents driving Cutpoint |
| [`skill`](#skill) | Install or print the Claude Code skill for AI agents |
| [`proxy`](#proxy) | Run the CLIProxyAPI daemon for subscription logins |
| [`login`](#login), [`logout`](#login) | Add or remove a subscription login for the hosted models of `cutpoint ui` |
| [`360 ...`](workflows/360.md) | Insta360 X3 module: scan, analyze, director, stitch, qa, repair |

Facts that hold for every command:

| Topic | Rule |
|---|---|
| Exit codes | `0` success, `1` failure, `2` an argument error from the parser, `130` stopped with Ctrl+C ([Stopping a run](#stopping-a-run)) |
| Logs | Logs and errors go to stderr. `--json` writes one object on stdout ([JSON output](#json-output)) |
| `-v` | `-v` / `--verbose` / `--debug` (before the command) turns on debug logging and prints tracebacks. `--version` prints the version |
| Project paths | A bare name (`my-edit`) or one starting with `projects/` goes in the [projects folder](configuration.md#projects_dir). Absolute paths, and relative paths that exist here, are used as given |

## JSON output

`--json` makes a command write its result as one JSON object on stdout, with error and warning
codes. Reference: [JSON output](reference.md#json-output).

## Stopping a run

Ctrl+C exits `130` and removes partial files; a hard kill does not clean up. Reference:
[Stopping a run](reference.md#stopping-a-run).

## Progress output

`CUTPOINT_PROGRESS=1` makes `analyze`, `edit` and `360 analyze` print `PROGRESS` lines on stderr.
Reference: [Progress output](reference.md#progress-output).

## ui

The browser workspace: create and open projects, analyze footage, review and trim moments, build a
sequence, export clips and assemble a final video. It is part of every install, lite included. It
runs until you stop it with Ctrl+C.

```powershell
uv run cutpoint ui
```

| Option | Default | What it does |
|---|---|---|
| `--port PORT` | `8765` | The port on `127.0.0.1` to serve on. If the port is busy, `cutpoint ui` exits 1 with an `ERROR` naming it: pass another `--port`. |

**Writes:** the usual Cutpoint files in the project folder; review choices, previews and caches
under `<project>/ui/`; exports in new `clips_ui_*` folders and finals under new `final_ui_*` names.

Open the complete printed URL, including `#t=…`, and keep it private: it grants access to your
local footage. The server binds only to `127.0.0.1` (no remote access). Video files are not
uploaded: a hosted model you enable after consent receives only what its role needs, such as frames
or text. Source videos are never changed.

What you can do:

- **Projects and analysing:** create and open projects, analyze, pause and resume, analyze again
  in another style.
- **Moments and sequence:** search, sort and filter the ranked moments; add, remove, rename,
  reorder and trim clips; undo and redo.
- **Player and previews:** play, trim on the trim rail, Storyboard, Play sequence and Cut mode.
- **Export:** export clips, assemble the final video, Extend export and One-Click Edit.
- **Models and AI Chat:** choose the Chat and Vision models, allow hosted requests, and ask the
  [AI Chat](#ai-chat) for edits.
- **Settings:** projects folder, display choices, keyboard, and Delete this project.
- **Labels (off by default):** Settings > Labels saves your keep and skip choices on this
  computer as labels for Cutpoint's own ranking tests, in the project's `ui/labels.json` at each
  Export clips ([`ui_labels`](configuration.md#ui_labels)). Nothing is uploaded or sent to a model.
- **Labels and the AI Chat:** with Labels on, a moment the model of a proposal you Discard picked
  is a skip, unless it is in the exported sequence; the moments auto-fill added give no label. A
  proposal you do not discard gives no label. Order pairs come only from clips you moved
  yourself.

A camera folder or file of Insta360 X3 footage makes a 360 project, analyzed with `360 analyze
--scan` (see [360 video](workflows/360.md#in-the-ui)); its moments preview through the director's
camera path ([Director preview](workflows/360.md#director-preview-and-camera-path-flags)).

| Key | Where | What it does |
|---|---|---|
| Space | page, volume controls | Play or pause (in Cut mode: play across the cut) |
| Escape | menus, dialogs, Play sequence, Export panel | Close, stop, or go back |
| `M` | page | Mute or unmute previews |
| `I` or `[` / `O` or `]` | page (not in Cut mode) | Set the clip's start / end at the playhead |
| Ctrl+S (Cmd+S) | page | Save the sequence |
| Ctrl+Z / Ctrl+Y or Ctrl+Shift+Z | page (not in a text field) | Undo / redo a sequence edit |
| Ctrl+A (Cmd+A) | Sequence list | Tick every clip |
| Arrow keys, PageUp/PageDown, Home/End | trim handles, trim rail, Cut roll, splitters | Move by a small step, a large step, or to the end (Shift: larger step) |
| Alt+Left / Alt+Right | Storyboard | Move the clip in the sequence |
| Shift+Enter | Storyboard | Play the sequence from that clip |
| Ctrl+wheel | trim rail | Zoom (the wheel alone pans) |

`M`, `I`, `O`, `[` and `]` are single-key shortcuts: turn them off in Settings > Keyboard. They act
when no text field, menu, dialog or splitter has the focus.

<details>
<summary>Details: projects and analysing</summary>

- New project takes full paths of videos and folders, one per line ("Choose video…" and "Choose
  folder…" open the system dialog where the computer running `cutpoint ui` has one). "Include
  sub-folders" adds `--recursive`; "Skip files matching" takes `--exclude` patterns, one per line.
- A folder that mixes 360 and regular video is refused, as is a project with no video left.
- A joined `.ts` or `.mpg` recording whose stream copy could not be made shows a notice above the
  moments, before any export, saying from when its clips are refused and what to fix; the next
  export of its clips tries the copy again, and the notice goes once a copy exists.
- "Analyze footage" runs with no options; "Analysis options…" maps each control to one `analyze`
  flag. A blank field or unticked box passes no flag, so the CLI default applies.
- The options start with what the last analysis used, so "Analyze again" repeats it.
- "Pause analysis" cancels the job; Resume continues from the last transcribed video.
- The style button after the project name shows the detected category. Choosing another style runs
  `analyze --style <style>` again.
- A style change deletes nothing: sequence, clips, finals and AI Chat stay.
- "Look closer with vision" ticked in the options does not grant consent: without it the rating is
  skipped with a `vision_consent_needed` warning.
- "Refine without analyzing again" runs [`crashes`](#crashes) `--context` (Apply description) or
  [`events`](#events) (Look closer with vision). Not before the first analysis or in lite.
- A project listed as "Name (damaged)" has a `highlights.json` or `ui/meta.json` that cannot be
  read. The line names the file and what to do.
- Until you act, Cutpoint never writes over the damaged file: its style and description cannot
  change. See
  [Troubleshooting](troubleshooting/README.md#common-messages).

</details>

<details>
<summary>Details: moments, sequence and trimming</summary>

- Search finds a label, spoken words, a file name or a candidate id such as `h001`. Sort, filter
  and the kind filter (Action, Scenic, Funny, Dialogue, Crashes) narrow the list.
- Sequence and clip file names use `label` in `highlights.json` (see [Candidates](#candidates)).
- A moment mostly in an ad shows "Ad", has no rank and is listed last; Add still takes it. One
  shortened to leave an ad out shows "Ad cut", with its length before on hover.
- The trim rail marks ad and sponsor reads of `events.json` as "Ad" stretches.
- Click the sequence total to set a target length (`4:00` or seconds). It cuts nothing and is
  saved in `ui/review.json`.
- Undo and Redo step through add, remove, reorder, rename, trim, reset and applied AI Chat changes.
  They keep 50 steps, cleared when another project opens.
- Drag the gold edges of the trim rail, or Tab to one: arrows 0.1 s, Shift 1 s, PageUp/PageDown
  5 s. A clip stays at least 0.1 s long.
- An edge you drag or nudge sticks: the export cuts exactly there, with no speech-aware move, tail
  or Extend padding. "Reset to moment" restores the analyzed times.
- Save sequence (Ctrl+S) keeps the sequence. Leaving with unsaved changes asks first.

</details>

<details>
<summary>Details: player and previews</summary>

- A source the browser cannot play gets a preview proxy; the part around the selected moment is
  ready first.
- Previews apply no peak compression and no colour grade. HDR is previewed as SDR.
- CC shows captions from the cached transcript; it transcribes nothing.
- "Play sequence" plays each clip in order with hard cuts. Escape or Stop ends it.
- The Storyboard shows one block per clip, as wide as its exported length: click to open, drag to
  reorder.
- Cut mode shows the last frame of one clip and the first of the next. "Play across the cut" plays
  3 s either side; the Cuts strip sets each cut to Cut, Fade or Default.
- "Roll the cut" moves both edges by the same amount (up to 3 s), so the length stays. It is one
  undo step and needs saving.
- Slow or failed previews: see [Preview slow to
  start](troubleshooting/storage.md#preview-slow-to-start-in-cutpoint-ui) and
  [Known limits](known-limits.md#sound-and-timing).

</details>

<details>
<summary>Details: export</summary>

- The Export panel maps each control to one `clips` or `assemble` flag (`--speech-aware` and
  `--smart-tail` together as Smart edges). A blank field or Default sends none.
- Choices are remembered per browser. Settings > "Show advanced export options" shows the advanced
  ones; hidden, they are still sent.
- By default the export is the Sequence. Top moments or Candidate ids export from the ranked
  moments instead.
- Assemble uses the latest successful UI export, not later sequence changes.
- Exports go to new `clips_ui_*` folders and finals to new `final_ui_*` names, so earlier exports
  are never overwritten. Each export is recorded in `ui/exports.json`.
- "Show Exports Folder" opens the latest `clips_ui_*` folder, or the project folder once that
  export is assembled.
- **Extend export** runs [`extend`](#extend) on the latest export into a new `clips_ui_*` folder.
- **One-Click Edit** (Experimental) runs `cutpoint edit --kind <preset>` and writes `clips` and
  `final.mp4` (`clips_vertical`, `final_vertical.mp4`). If earlier clips exist it asks before
  replacing them and passes `--force` only when you confirm.
- One-Click Edit is off, with the reason, for 360 projects and analyses with non-default options.
- Jobs run one at a time with logs and Cancel. A cancelled or failed export can leave a partial
  folder, which is not offered for assembly.
- Warnings such as clips exported silent show under the options. See
  [Troubleshooting](troubleshooting/README.md#common-messages).

</details>

<details>
<summary>Details: models, hosted providers and consent</summary>

- The Models tab sets a provider and model for each role: Chat (the
  [`assistant`](configuration.md#assistant) of AI Chat) and Vision
  ([`vision_assistant`](configuration.md#vision_assistant), which rates frames).
- Anthropic API, OpenAI API and xAI API use an API key, saved in the system keyring per provider
  and host. The page never receives a key.
- `cutpoint ui` takes the API key variables out of its environment at start: the analyses it
  starts get none, so their Vision role uses the key saved in this tab.
- Claude Code, Codex and Antigravity subscriptions use a login under "Connected accounts"; the UI
  starts the [proxy](#proxy) itself (see also [`login`](#login)). **Use at your own risk.**
- Every hosted API and subscription provider shows **Use at your own risk**; Ollama does not.
- Nothing goes to a hosted provider before you allow it, once per role, provider and host. The
  answer is saved in `config.json` and is versioned: a wider data set asks again.
- A hosted Vision provider gets video frames, transcript excerpts, file names and times, on-screen
  text and telemetry only after "Allow vision requests". Saving never grants it.
- Chat consent and Vision consent never cover each other. What the Chat sends: see
  [AI Chat](#ai-chat).
- "Rate frames with vision model" (off; [`vision`](configuration.md#vision)) and "Recognize
  footage with vision model" (on; [`vision_detect`](configuration.md#vision_detect)) are saved in
  `config.json` and apply to every analysis the UI starts. Off, recognition sends no new frames.

</details>

<details>
<summary>Details: deleting a project</summary>

- Settings > "Delete this project" names the project and the size to delete and lists what stays.
- Deleted, only what Cutpoint wrote: its result files, the `ui/` folder and its other folders, and
  the finals, clips and `.srt` its records list.
- A recorded file goes only while its size and modification time match the record. A file you
  changed since stays: "changed since Cutpoint wrote it".
- A file added after the page listed the delete, also while it runs, stays.
- **Never deleted:** your source videos, staged footage copies, clips you added, `hud_presets`,
  unknown files and folders, and anything that is or holds a source of any project.
- Also kept, with the reason: a final no record lists, finals or clips another project uses, and a
  record Cutpoint cannot read.
- A file you put into `ui/` or another Cutpoint folder goes with it. Symlinks and junctions are
  never followed.
- Files go to the Recycle Bin / Trash. Where that is not possible, the page asks a second time
  before deleting for good.
- Delete waits while a job, preview render or AI Chat turn runs on the project.
- When something of Cutpoint's has to stay, the project is listed as "Partly deleted"; a later
  delete removes the rest.
- Rare cases: see [Known limits](known-limits.md#clips-and-project-folders).

</details>

Reference: [workspace endpoints](reference.md#workspace-endpoints).

### AI Chat

The AI Chat tab of `cutpoint ui` is an assistant that proposes edits to the sequence of an
analyzed project. It only proposes: nothing changes until you click **Apply**, and Undo takes an
applied change back.

By default it uses a local Ollama model; a hosted model is used only after you choose it in the
Models tab and agree to send it the project's data ([`assistant`](configuration.md#assistant)).

Type a request and press Enter or Send (Shift+Enter starts a new line). The reply shows the steps
the model took, and Cancel stops it. A card shows the proposal: Apply replaces the working
sequence (Save keeps it), Preview marks the changes in the Sequence tab, Discard drops it.
"Clear chat" deletes the conversation only; the sequence and applied changes stay.

#### What you can ask

| Request | Example | What you get |
|---|---|---|
| Add, remove, reorder | "take out clip 2 and start with the beach" | `add`, `remove` and `move` ops on the card |
| Fit to a length | "make it one minute long" | A proposal within 15% of that length, filled in code if it comes short |
| Keep or cut a range | "drop everything before 1:30" | A `keep_range`, `cut_range` or `shorten` of that part |
| Cut at spoken words | "start clip 3 when he says 'ready'" | A cut on the word times of the transcript (`find_words`) |
| Remove pauses | "take the gaps out of the second clip" | A `tighten` op |
| Cuts at sentence ends | "let every clip finish its sentence" | One `snap` op |
| A mix of moments | "put a funny bit between the action clips" | The proposal reordered so the kinds alternate |
| Re-rank by a style | "rank the scenic moments first" | A ranking preview card with the new top 10 (not for a mix request) |
| Questions | "how long is the edit now?" | An answer, no proposal |
| Color and export settings | "make it vertical and grade the colour" | A `color` or `set_output` change on the same card |

#### What Cutpoint corrects or builds itself

| Rule | When | What you see |
|---|---|---|
| Length check | A proposal is more than 15% off the length you asked | The model is asked again, up to 3 times; then the closest proposal not more than 15% over is offered |
| Auto-fill | The proposal is still more than 15% short | Clips lengthened and moments added, marked "Auto-filled" |
| Mass removal | A proposal removes half or more of the clips when you did not ask to remove clips, keep only some or make it shorter; clips of a cut range do not count | It is sent back and never used |
| Repaired slips | An `add` with a fractional `at`, an `add` of a clip already there, a `remove` of a clip not there | The op repaired; the summary says what changed |
| Built from your message | Your message says in full what to keep, cut, shorten, fit, or which clip to remove at a time, and the proposal misses it | Cutpoint's edit first, the model's as "As the assistant proposed" |
| Unasked export setting | A proposal changes an export setting you did not ask about | It is left out ("Left out loudness normalization: you didn't ask to change it.") |
| Auto-spread | You ask to mix kinds | `move`, `add` and `remove` ops marked "Auto-spread" |
| Pause removal | You ask to remove pauses and the model proposes nothing | Cutpoint proposes the pause removal |
| Snap to words | A trim lands within 0.1 s of a `find_words` hit edge | The cut moved onto the word edge and made exact |
| Cut at spoken words | The proposal's `cut_range` or `keep_range` carries the recording's times of words `find_words` found in the same message, and Cutpoint would show that proposal as it is | The range moved to where the edit plays the words; the summary says so |
| Clip at a time | Your message names one clock time (m:ss) and no other number | The model is told which clip plays then in the edited video; nothing shows on the page |
| Clip length | You ask for a clip to be N seconds long, the assistant proposes taking N seconds off it, and both the English patterns and the assistant's reading give that clip length | A `shorten` to N first ("as you asked"); the assistant's version as the second choice |
| Answer after the proposal | You ask a question and an edit in one message, and the assistant still gives no answer after being asked once | The proposal first; then the assistant's answer in plain text if it gave one, else one more request for a one-sentence answer, shown after the proposal when the model gives one |

The chat edits with the ops of [`sequence`](#sequence), with these limits:

- `snap` takes clip names (`ids`) only and moves both edges within the default reach of 8 s. Use
  `cutpoint sequence apply` for ends or starts only, or another reach.
- `color` and `set_output` are proposed by the chat only; `cutpoint sequence apply` refuses them.
  `set_output` settings are saved in this browser and do not change `--sequence` exports.
- If the sequence changed since the proposal, or you changed Smart edges or Cut Timing, Apply plans
  it again; a `cut_range`, `keep_range`, `shorten`, `fit_to`, `tighten` or `snap` must be asked
  again.
- **Use this ranking** on a ranking card writes `highlights.json` and keeps
  `highlights.before-rerank.json`, as [`rerank`](#rerank) does. **Undo ranking** swaps the two
  files back and Redo swaps again: one step only, hidden once the project changed after it.

<details>
<summary>Details: lengths and amounts</summary>

- Lengths are read in any form ("~4 min", "240 s", "1:30"). The model sees each clip's length as
  it will export.
- Auto-fill lengthens clips that end mid-speech or are under 5 s, by at most 10 s per end, then adds
  moments, never more than 15% over.
- When the reply has text only and the sequence is short of the length asked, the fill is shown
  beside it, labelled "the assistant didn't propose an edit".
- A range kept wins over a length of the same numbers: "keep only 2 to 3 minutes" is the range.
- A "cut 2 minutes" the model sent as 2 seconds is rebuilt in minutes.
- A time in a place ("the clip at 3:00"), a change ("30 s longer") or a clip's length ("each clip
  5 s") is not read as the video's length.
- Themed picks for talk footage (`best_talk`) keep conversations whole, so the edit can be 25%
  longer than asked. The reply gives the real length.
- A request about what is said ("only the scary stories they tell") gets the themed picker even
  when the model answers without asking for it: the chat runs it with the subject of your
  message. A request for new clips about a topic, or naming what a new video should be about,
  gets the picker offered first, and the model decides; a message about a topic or the talk that
  asks for no new clips keeps it on offer. A filled edit that cannot set the export settings you
  named says so.
- After such a themed pick, when the reading of your message asks for the export or names a
  setting, a short second reading gives each export setting a value: on, off, fade or cut, or
  none when your message does not mention it. Cutpoint sets every setting that is not none,
  also one you only turn off ("no subtitles"); an off is sent as off, also for loudness
  normalisation, which the Export panel turns on by default. The chat model's own values for
  those are not used. A setting only the chat's word match finds is left to the model as
  before, and so is everything when every value is none or there is no second reading
  (`assistant.read_intent` off, a failed or invalid answer).
- Moments that are mostly an ad are left out of the moments the chat's model picks from, so it
  does not take one as one of the best; a clip already in the edit stays in view. Ask for one by
  name ("the sponsor read") and the chat can still add it.
- The model's moment searches (`find_moments`, `look_for`) leave such moments out too, unless the
  query has two words of 3 or more letters of the moment's title ("meal box") or one of 5 or more
  ("sponsor"), or your message names its id or title (its own or the one the moments list
  shows); what it says does not count.
- The model's word search (`find_words`) leaves out a hit that starts inside such a moment, or inside
  the ad cut out of a moment, unless your message names that moment's id or title; a search whose
  words are said only there reads as one nobody says.
- When the model adds such a moment by an id it was never given (no search or details result in
  this chat found it, and your message names neither its id nor its title), or adds a range
  (`add_range`) that lies half or more inside one, the proposal goes back to it once; if it adds
  it again, the chat leaves that add out and says so, and when nothing else is left the turn ends
  with that line and how to add it anyway. `sequence apply` adds it by id as before.
- A chat edge the model marks exact inside the ad cut out of a moment stays there only when your
  message gives a time ("35:05", "2105 s", "from 12 minutes"); otherwise the export holds it out
  of the ad and warns of the shortened row. Dragged edges and `sequence apply` are unchanged.
- The same holds for a chat trim of such a moment's clip, or of a piece a cut left of it: without
  a time in your message, an edge it puts into or past the cut-out ad stops at the ad's edge, and
  an end the phrase snap would carry into the ad stops at the last phrase end before it. An edge
  you dragged into the ad stays, moved no further out. A trim that then changes nothing goes back
  to the model.
- A chat range (`add_range`) that lies half or more inside the ad cut out of a moment goes back to
  the model once, told it lies in that ad, and is then left out with a line naming the moment,
  unless your message gives a time or names that moment.
- A time here is a position, not a length: a clock time ("35:05") always counts, and a number
  with a unit ("2105 s") counts unless the chat reads it as the length you ask for ("make it 60
  seconds long", "5 seconds longer").
- When such an exact edge is held out of the ad, the whole op becomes plain: its other edge may
  move as a plain edge does.
- The model sees which of the moments it is shown are mostly an ad or had an ad cut out, and a
  proposal's rows show the same "Ad" / "Ad cut" badges as the moments list.
- Themed talk picks leave out a conversation that is half or more in an ad, unless you ask for
  adverts.
- Fitting the edit to a length removes a clip that is mostly an ad before any other clip, unless
  you set its edges.
- A request to keep only the dialogue, or to start over with only the dialogue, and nothing
  more, is built by Cutpoint from the dialogue marks, without the chat model's turn (it needs
  the reading of your message, so not with `assistant.read_intent` off): the clips of
  moments a talk stretch made or widened stay in their order, the other moments are removed and
  a clip that is not an analysed moment (added by hand, a range) stays as it is, as one proposal
  to review. It says that only removals were made: ask next to reorder, trim or add clips. A
  short second reading checks whether your message asks for more as well (another clip, a part,
  an order): the edit is built from the marks all the same, and the proposal says instead that
  the other part is not done yet, so ask for it next.

</details>

<details>
<summary>Details: what is sent to the model</summary>

- A provider is hosted unless it runs on this machine; an Ollama on another machine and the
  Cutpoint [proxy](#proxy) count as hosted.
- Before the first message to a hosted provider, the tab asks once per provider and host. Until
  you agree nothing is sent, not even the model list or a key check.
- After consent it gets the analysis results (moment labels, scores, detection signals, vision
  descriptions, transcript snippets, file names, times) and your messages.
- The consent also covers whole transcripts sent for the [dialogue reader](#dialogue-reader) and
  `best_talk`. It is saved in `config.json` as `assistant.consent` (`assistant-v3:<provider>@<host>`).
- Never sent: full paths, audio, and video frames unless you allow frames for the project.
- Only a chat model on this machine gets the project folder and folder names. A hosted model gets
  file names only, numbered when two sources share a name (`clip.mp4 (2)`).
- Watching a moment sends one image of 6 frames (9 for a clip over 12 s) with its transcript lines.
  An Ollama on this machine needs no consent for it.
- That image costs about 1,500 image tokens on Claude, or about 750 when the model's context is
  under 24,576 tokens and the image is sent at half size.
- Any other provider gets frames only after "Allow for this project", saved as
  `assistant.frames_consent` (`frames-v1:<provider>@<host>`); remove the entry to take it back.
- Neither the chat consent nor the Vision consent covers frames for the chat, and the chat consent
  never covers the Vision role.
- Visual search (`look_for`) sends no frame: it compares your words with the local frame index.
- Hosted API and subscription providers show **Use at your own risk**; Ollama does not.
- `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `XAI_API_KEY` go only to their own API host.
  `CUTPOINT_ASSISTANT_API_KEY` is only for custom base URLs, and a key goes only over `https://`.
- Keys are read from the environment at start, then the OS keyring. The page never receives a key.

</details>

<details>
<summary>Details: models and limits</summary>

- The local default is Ollama with `qwen3.5:9b`; presets and custom base URLs are in
  [`assistant`](configuration.md#assistant). To install Ollama, see
  [getting started](getting-started.md#optional-ollama-for-frame-rating-and-ai-chat).
- Context size is [`assistant.context_tokens`](configuration.md#assistant) (50000 for Ollama when
  unset).
- A model on this machine has 300 s per reply, a hosted one 180 s. A hosted reply is not streamed,
  so Cancel takes effect when it arrives.
- The model reads your request in any language; what the English rules find wins. Turn the model's
  reading off with `assistant.read_intent`: `false`.
- The chat needs an analyzed project. A turn has at most 8 model replies; the last one answers
  with what it found and offers something it can do instead.
- Visual search needs a frame index: `analyze` writes one for `action`, `sport` and `action-cam`;
  other styles need [`--visual-index`](#analyze).
- What the chat cannot do yet: see [Known limits](known-limits.md#ai-chat).

</details>

## capabilities

Reports what this install and machine can do: the edition (full or lite), ffmpeg, GPUs and the
usable video encoders, the transcription device, torch, the Insta360 Media SDK and the models
that are not downloaded yet. It downloads nothing.

```powershell
uv run cutpoint capabilities --json
```

| Option | Default | What it does |
|---|---|---|
| `--json` | off | Print the report as one [result envelope](reference.md#json-output) on stdout. |

**Writes:** nothing.

`missing_models` lists the downloads this install can use and does not have, each with the
`command` that gets it. An agent runs that command only after the user agrees. Without ffmpeg the
command exits 1 with `ffmpeg_missing` (see
[ffmpeg or ffprobe not found](troubleshooting/ffmpeg-gpu.md#ffmpeg-or-ffprobe-not-found)).

Reference: [outputs keys](reference.md#outputs-keys).

## edit

Makes a finished video from footage in one command: it runs [`analyze`](#analyze),
[`clips`](#clips) and [`assemble`](#assemble) with the settings of a kind. Nothing is written next
to the source videos: a project folder that holds one of them is refused.

```powershell
uv run cutpoint edit D:\footage\session --kind montage
```

| Kind | Length / count | Order | Transition | Extras |
|---|---|---|---|---|
| `highlights` (default) | up to 180 s | chronological | fade | loudness-normalised |
| `montage` | up to 60 s | by score | fade | loudness-normalised |
| `clips` | the 10 best | by score | cut | loudness-normalised; the clips are the result |
| `funny-moments` | the 8 best | chronological | cut | loudness-normalised, burned-in captions |

Every kind analyzes with `--style auto`; `funny-moments` always uses the `funny` style.

- No kind picks a moment that lies in an ad or sponsor read (`ad_status: "dropped"`, see
  [Candidates](#candidates)).

| Option | Default | What it does |
|---|---|---|
| `--kind KIND` | `highlights` | What to make (table above). |
| `--style STYLE` | `auto` | As on [analyze](#analyze). |
| `--out DIR` | `<projects>\<name>` | Project folder; `<name>` is the first input's name without extension. |
| `--top N` | the kind's | Keep the N best moments. |
| `--max-total S` | the kind's | Cap the total length in seconds: the best moments that fit. |
| `--vertical` | off | 9:16 1080x1920 center crop. |
| `--force` | off | Replace the clips of an earlier run, as `clips --force`. |
| `--keep-clips` / `--no-keep-clips` | keep | `--no-keep-clips` exports into a temporary folder, removed after the join. |
| `--format mp4\|fcpxml\|otio` | `mp4` | As on [assemble](#assemble). |
| `--events` | off | Also run [`events`](#events) with its defaults to re-rank the moments. |
| `--vision` / `--no-vision` | `vision`, else off | As on [analyze](#analyze). |
| `--vision-top N` | as on analyze | As on [analyze](#analyze). |
| `--ollama-url URL` | as on analyze | As on [analyze](#analyze); also for the `--events` VLM layer. |
| `--ollama-model NAME` | as on analyze | As on [analyze](#analyze); also for the `--events` VLM layer. |
| `--context TEXT` | none | As on [analyze](#analyze); also for `--events`. |
| `--player TAG` | as on analyze | As on [analyze](#analyze); also for `--events`. |
| `--skip STEP ...` | `analysis.skip`, else none | As on [analyze](#analyze). |
| `--visual-index` / `--no-visual-index` | `visual_index`, else off | As on [analyze](#analyze). |
| `--ocr-det-skip` / `--no-ocr-det-skip` | `ocr_det_skip`, else off | As on [analyze](#analyze). |
| `--no-hud-map` / `--hud-map` | `hud_map`, else on | As on [analyze](#analyze). |
| `--vision-detect` / `--no-vision-detect` | `vision_detect`, else on | As on [detect](#detect). |
| `--vision-detect-all` / `--no-vision-detect-all` | `vision_detect_all`, else off | As on [detect](#detect). |
| `--compress-peaks off\|light\|strong` | `compress_peaks`, else off | As on [clips](#clips-options) ([peak compression](#peak-compression)). |
| `--lut FILE` | no grade | As on [clips](#clips-options). |
| `--lut-strength 0-1` | `1` | As on [clips](#clips-options). |
| `--color off\|auto\|underwater` | `color`, else off | As on [clips](#clips-options). |
| `--color-strength 0-1` | `1` | As on [clips](#clips-options). |
| `--json` | off | One [result envelope](reference.md#json-output) on stdout for the whole run. |

**Writes:** a project with the clips in `clips` (unless `--no-keep-clips`), `final.mp4` and
`final.srt`, and the copies `<name>-final.mp4` and `<name>-final.srt` (hard links where the file
system allows).

A non-empty clips folder stops the run before the analysis unless you give `--force`, which
replaces those clips. To change the cut afterwards, edit the sequence ([`ui`](#ui) or
[`sequence`](#sequence)) or delete clips, and run `assemble`: that updates `final.mp4` and
`final.srt`, not the `<name>-final` copies.

<details>
<summary>Details: options of the kinds</summary>

- `--top` and `--max-total` replace only that value of the kind: `--kind montage --top 5` takes
  the 5 best moments that fit in 60 s.
- `--style auto` picks the style from the footage as [`detect`](#detect) does. Unclear footage
  gets `gaming` when it leans to gameplay, else `action`.
- `--vertical` names the outputs `clips_vertical`, `final_vertical.mp4` and
  `<name>-final_vertical.mp4`.
- `--format fcpxml` or `otio` writes only that timeline, referencing the kept clips, and copies it
  to `<name>-final.fcpxml` or `.otio`.
- `--no-keep-clips` leaves an existing clips folder untouched and removes its temporary folder
  also after a failure or Ctrl+C. It is refused (exit 2) with `--kind clips`, a timeline
  `--format` or `--force`.
- `--events` needs the `events` extra and `cutpoint setup`; it leaves out the layers of the
  `--skip` steps.
- `--lut`, `--color` and `--events` are checked before the analysis starts; `--lut` and `--color`
  do not go together.
- Re-runs reuse the cached analysis of each source.
- Ctrl+C exits `130` and removes partial files, as in the other commands.

</details>

## analyze

Reads the footage, finds and ranks its moments, and writes them to `highlights.json` in a project
folder. It detects what the footage is unless you name a style. Source videos are never modified.

```powershell
uv run cutpoint analyze <file|folder> [<file|folder> ...] [--style STYLE] [--out DIR] [--json]
```

**Style and detection**

| Option | Default | What it does |
|---|---|---|
| `--style NAME` | `auto` | `auto`, `gaming`, `action`, `sport`, `funny`, `commentary`, `action-cam`, or a style of yours ([`style`](#style)). |
| `--context TEXT` | none | What the footage is, in your words (one line, up to 500 characters): a hint for the models, no scoring weight. |
| `--vision-detect` / `--no-vision-detect` | `vision_detect` in `config.json`, else on | Send frames to the vision model to recognize unsure footage, map a game's HUD and label its kill feed. |
| `--vision-detect-all` / `--no-vision-detect-all` | `vision_detect_all`, else off | With `--style auto`, show every source to the vision model, not only the unsure ones ([detect](#detect)). |
| `--player TAG` | `player_tags`, else the project's last one | Your in-game name (repeatable), so the kill feed's kills count as yours; `--player=` forgets it. |
| `--must-include-crash CONF` | the style's, 0.6 | Crashes with at least this confidence (0-1) become must-include moments ([Crash moments](#crash-moments)). |
| `--max-candidates N` | auto | Candidates per source before merging ([Candidates](#candidates)). |

**Inputs and output**

| Option | Default | What it does |
|---|---|---|
| `--out DIR` | `<projects>\<input name>` | Project folder; a bare name goes under the projects folder. |
| `--exclude GLOB` | none | Skip files whose name or full path matches (repeatable). |
| `--recursive` / `--no-recursive` | off | Search the sub-folders of folder inputs. |
| `--json` | off | Print the result as one [result envelope](reference.md#json-output) on stdout. |

**Transcription and scenes**

| Option | Default | What it does |
|---|---|---|
| `--model NAME` | `medium` on CUDA, `small` on CPU | Whisper model. |
| `--language CODE` | auto-detect | Force the transcription language, such as `en`. |
| `--no-scenes` | off | Skip scene detection. |

**Vision rating**

| Option | Default | What it does |
|---|---|---|
| `--vision` / `--no-vision` | `vision` in `config.json`, else off | Rate the default edit and the moments just below its cut with the vision model; changes only the rating. |
| `--vision-top N` | the edit's moments + max(2, 30%), at most 24 | The most moments sent to vision, those closest to the cut first. |
| `--ollama-url URL` | `vision_assistant.url`, `OLLAMA_HOST`, `ollama_url`, `http://127.0.0.1:11434` | The Ollama to use; given, it wins over a hosted Vision provider. |
| `--ollama-model NAME` | `CUTPOINT_VISION_MODEL`, `vision_assistant.model`, `qwen3.5:9b` | The Ollama model; given, it wins over a hosted Vision provider. |

**Steps and memory**

| Option | Default | What it does |
|---|---|---|
| `--skip STEP ...` | `analysis.skip` in `config.json`, else none | Leave out `reactions`, `keyframes`, `crashes`, `dialogue` and/or `ads` ([Analysis steps](#analysis-steps)); give it after the inputs. |
| `--visual-index` / `--no-visual-index` | `visual_index`, else off | Also write frame embeddings for the AI Chat's visual search on gameplay and talk footage; changes no ranking. |
| `--ocr-det-skip` / `--no-ocr-det-skip` | `ocr_det_skip`, else off | Skip text detection in a HUD region that has not changed: a faster HUD read. |
| `--no-hud-map` / `--hud-map` | `hud_map`, else on | `--no-hud-map`: gameplay HUD discovery asks the vision model for no HUD map and tops up no preset; no new preset gets a webcam box for the menu check. Regions a map found earlier are kept. Recorded for `events` and re-analyses. |
| `--batch-size N` | `0` (keep loaded) | Close each model after N sources and load it again, to give memory back; results are the same. |
| `--recover` | off | After a read error, go on past the bad region ([Storage](troubleshooting/storage.md#read-errors-and-damaged-files)). |

**Writes:** in the project folder: `highlights.json`, `transcript.txt`, `events.json`,
`events.txt`, and for action footage `crashes.json`, `crash_check\` and `activity.json`
(`action-cam` also `telemetry.json` and `action_cam_features\`). Caches go to each source's cache
folder.

Each source is cached on its own, so a re-run, or adding a file to an analyzed set, processes only
what is new. `--out` defaults to the input's name under the projects folder (several inputs: their
common parent folder's name). A failed or cancelled run leaves the earlier result files as they
were.

<details>
<summary>Details: choosing a style and context</summary>

- `auto` detects gameplay, action cam, action, talk or general footage ([detect](#detect)). It
  never picks `sport` or `funny`; name those, or name any style when detection gets it wrong.
- Unclear footage gets `gaming` when it leans to gameplay, else `action`, with a
  `style_ambiguous` warning.
- A run without `--style` detects again: pass `--style NAME` to keep a style. `clips`, `events`
  and `assemble` use the style recorded in `highlights.json`.
- `action-cam` on footage without camera telemetry runs as `action`, with an
  `action_cam_no_telemetry` warning.
- `--context` goes to the footage question of `auto`, the crash step's activity profile, the
  `--vision` prompts, the dialogue reader and the `events` VLM windows. It is sent only where those
  steps already send data, under the same consents.
- `--context` is recorded for `events`, `rerank` and `resume`. A new `analyze` without it records
  none.
- `--player` is matched against the HUD text on this computer and goes into no model prompt.
  Write `--player=-Name` for a name that starts with a dash.

</details>

<details>
<summary>Details: vision</summary>

- Vision rating (`--vision`) is off by default. It rates the default edit (what `clips` takes
  without options) plus a few moments below its cut, and can move them across the cut.
- Vision rating costs one model call per moment, up to 24 plus the edit's moments.
- Frames go to the [`vision_assistant`](configuration.md#vision_assistant) model: a local Ollama,
  or a hosted provider only once you allowed vision requests in the Models tab. `--ollama-url` or
  `--ollama-model` sends nothing to a hosted provider.
- An Ollama on another machine needs the Vision consent too; without it vision is skipped with a
  `vision_consent_needed` warning.
- The footage check (`--vision-detect`) is on by default and sends a few frames only for unsure
  sources. `--no-vision-detect` sends no new frames for it, the HUD map and the kill feed labels;
  the `events` VLM layer and the crash step's activity discovery still send frames.
- Ratings are cached per source and model, so a re-run asks only for moments not rated yet.
- Ollama gets a fixed seed, so the same setup rates the same again. A hosted model gets none.
- A call that takes over 120 s stops the rating; the moments not rated yet stay unrated, with a
  `vision_unavailable` warning.

</details>

<details>
<summary>Details: what a run keeps</summary>

- `highlights.json` and the other result files are written together at the end. A cancelled
  first run leaves none; after transcription starts the folder keeps `progress.json` for
  [`resume`](#resume).
- A new run replaces the project's `crash_check\` sheets and `action_cam_features\`.
- Kept outside the project on purpose: the per-source caches, a HUD preset found by discovery and
  an activity profile in the profile library.
- `highlights.pre-events.json` keeps the ranking before events, written the first time the
  analysis is ranked with events.
- A forced `--language` is cached apart, and `clips`, `extend` and `assemble` subtitle from that
  transcript.

</details>

Reference: [highlights.json fields](reference.md#result-files).

### Analysis steps

The steps run in this order, one model loaded at a time. A step that fails logs an `ERROR`, adds
a `step_failed` warning and the run goes on without it.

| # | Step | What it does | Runs for | `--skip` |
|---|---|---|---|---|
| 1 | `transcribe` | Whisper transcription, scoring and scene detection | every style | no |
| 2 | `reactions` | Sound events (laughter, screams, cheering) | every style, with the `events` extra | `reactions` |
| 3 | `keyframes` | Game HUD text for `gaming` and `funny`; the visual layer for `action`, `action-cam` and `sport` | not `commentary` without `--visual-index` | `keyframes` |
| 4 | `crashes` | Crash detection | action cam, action and sport footage | `crashes` |
| 5 | `dialogue` | A text model reads the transcript for talk worth keeping ([Dialogue reader](#dialogue-reader)) | `gaming`, with speech and a model | `dialogue` |
| 6 | `ads` | The same text model marks ad and sponsor reads ([Ads reader](#ads-reader)) | every style, with speech and a model | `ads` |
| 7 | `ranking` | Re-ranks with the events, leaves out HUD menu time, writes the result files | every style | no |
| 8 | `vision` | Rates moments on frames | with `--vision` | no |

Without the `events` extra or its model files a step is skipped with an `INFO` line and nothing is
downloaded: `cutpoint setup` adds them. The `overlay` and `vlm` layers are not part of `analyze`:
run [`events`](#events) for them.

<details>
<summary>Details: steps</summary>

- `keyframes` runs HUD region discovery once per game without a preset; the vision model points
  at the HUD and OCR confirms it ([Game streams](workflows/game-streams.md#hud-presets)).
- Without a CUDA GPU, action footage gets only a light frame index for the AI Chat, which never
  affects ranking.

</details>

#### Dialogue reader

The `dialogue` step, for `gaming`, has a text model read each source's whole transcript and mark
stretches worth keeping (funny, heated, back-and-forth talk, stories). Each stretch can widen a
candidate or become a new one.

- It needs a text model: `--ollama-url` or `--ollama-model` when given, else the AI Chat model,
  else a local Ollama. With no model it is skipped with an INFO line.
- The whole transcript goes to a hosted model only with the
  [AI Chat consent](configuration.md#assistant); an Ollama on another machine needs it too.
  Without it the step is skipped with `chat_consent_needed`.
- A candidate a stretch overlaps is widened to the whole stretch only while the result stays
  within 90 s, else the stretch becomes a candidate of its own. A widened candidate starts after,
  and ends before, 8 s or more without speech.
- The candidate gets the stretch's title (3 to 6 words) as its label, which names its clip file.
- A later `--skip dialogue` run keeps the earlier dialogue events of unchanged transcripts.

#### Ads reader

The `ads` step, for every style with speech, has the same text model (one choice per run) read
each source's whole transcript and mark ad and sponsor reads. Each one is an `ad` row of
`events.json` (`AD` in `events.txt`).

- The ranking shortens a moment that overlaps an ad, keeping its longest part outside the ad, and
  leaves a moment out of the automatic picks when it is half or more ad or when the part left is
  shorter than the style's minimum length (`ad_status` in
  [highlights.json](reference.md#highlightsjson)).
- An ad is a sponsor read (a speaker naming a sponsor that pays for the show and pitching it) or
  the creator's own sales pitch (merchandise, a membership or a course), with an offer or a call
  to act. Talk about a company, money or a recommendation, thanks to supporters and a short
  like-and-subscribe line are not ads.
- Its readings are cached per source, so a re-analysis with the same transcript asks nothing.
- Speech with no usable text model or consent, or a source none of whose pieces the model
  answered, gives one `ads_not_checked` warning per run.
- A later `--skip ads` run (or `events`) keeps the earlier ad rows of unchanged transcripts.

### Crash moments

After the crash step, the crashes in `crashes.json` become moments in every style except 360
projects.

| Crash confidence | Effect |
|---|---|
| at least `--must-include-crash` (default 0.6) | a must-include moment with its reaction: it replaces the moments it overlaps and ranks first |
| at least max(0.2, 0.6 x the strongest crash) | ranked like any moment |
| lower | no moment |

`--must-include-crash 0` forces none. A re-run of `events` rebuilds crash moments from the current
`crashes.json`; a moment whose crash is unchanged keeps its id.

### Candidates

Candidates are the moments `highlights.json` lists, best first. They come from the strongest
peaks of each source's audio and transcript, up to `--max-candidates`. Boundaries snap to scene cuts
and never cut a word.

- Ids (`h001`, ...) are stable: a moment whose span is unchanged keeps its id in a re-run, and new
  spans get new ids.
- A dialogue stretch that widens a candidate can absorb others: their ids are then no longer
  candidates, and `--ids` rejects them.
- `suggested_top` is how many moments the default `clips` edit picks. `--top` replaces that count.
- Long dialogue stretches can overlap: a pick skips a candidate that mostly overlaps one already
  picked from the same source.
- `--max-total` and the `montage` kind skip a dialogue candidate longer than the time left; they
  do not trim it.
- `gaming` has an open list: events no candidate covers add candidates of their own, so a long
  video can have more moments.
- `action-cam`, `action` and `sport` list a few scenery and steady-motion moments last (`v001`,
  ...). They are not in `suggested_top` and not re-ranked by `events`.
- Crash moments above the threshold are must-include and rank first ([Crash moments](#crash-moments)).
- A moment with an ad or sponsor read (the `ads` step) keeps the part outside it
  (`ad_status: "trimmed"`, same id): the longer side of an ad in the middle, the longest stretch
  with several. One half or more in ads, or left under the style's minimum length, is
  `dropped`: listed after the others and in no automatic pick. A crash moment that must be
  included is never changed.
- `--vision` never changes a label, and a rated moment never passes an unrated one.

Reference: [candidate fields](reference.md#result-files).

#### Typical cost

Measured on 1080p gaming footage (RTX 3080 10 GB), rounded:

| Run | Total | Breakdown | GPU memory peak |
|---|---|---|---|
| GPU, one 7.4 min file, first run | about 8.5 min | `transcribe` 76 s, `reactions` 5 s, `keyframes` 7 min (about 4 min of it HUD discovery), `ranking` under 1 s | about 4 GB |
| GPU, 2 x 10 min files, first run | about 17 min | `transcribe` 2.7 min, `reactions` 26 s, `keyframes` 14 min (about 7 min of it discovery) | about 3.7 GB |
| GPU, 72 min 1080p60 gameplay, `--visual-index` | | visual index about 373 s per hour of video, about 25 MB per hour of cache | |
| Cached re-run | about 5 s | | |
| CPU only, one 10 min file, discovery done | about 5.7 min | `transcribe` 2 min, `reactions` 16 s, `keyframes` 3.4 min (OCR on the CPU) | |
| CPU only, 60 s action clip | 25 s | `keyframes` writes only the light frame index for the AI Chat | |

`keyframes` dominates first runs. HUD discovery runs once per game. To force a CPU run, set
`CUDA_VISIBLE_DEVICES=-1`; the transcript is cached per Whisper model, the other step results are
reused across GPU and CPU runs.

## detect

Tells which category the footage is and which style `--style auto` would use, without analyzing
it. The flow is drawn in [Pipeline: Style auto](pipeline.md#style-auto---style-auto-cutpoint-detect).

```powershell
uv run cutpoint detect D:\footage\session --json
```

| Option | Default | What it does |
|---|---|---|
| `--exclude GLOB` | none | Skip files whose name or full path matches (repeatable). |
| `--recursive` / `--no-recursive` | off | Search the sub-folders of folder inputs. |
| `--vision-detect` / `--no-vision-detect` | `vision_detect` in `config.json`, else on | Show unsure sources to the vision model (the vision check). |
| `--vision-detect-all` / `--no-vision-detect-all` | `vision_detect_all`, else off | Show every source to the vision model, not only the unsure ones. |
| `--ollama-url URL` | as on [analyze](#analyze) | As on [analyze](#analyze). |
| `--ollama-model NAME` | as on [analyze](#analyze) | As on [analyze](#analyze). |
| `--context TEXT` | none | The user's words about the footage, a hint in the vision question; the answer still comes from the frames. |
| `--json` | off | One [result envelope](reference.md#json-output) on stdout. |

**Writes:** nothing in a project; only caches in each source's cache folder.

| Category | Evidence | Style of `--style auto` |
|---|---|---|
| Action cam | Camera telemetry (GoPro GPMF, Insta360 X3 IMU) in at least half of the footage | `action-cam` |
| Gameplay | A static HUD or HUD text that stays in place | `gaming` |
| Talk | Not gameplay, and speech covers at least 55% of a source of 8 minutes or more | `commentary` |
| Action | Sport or fast activity from a camera that rides along, without telemetry (vision answer) | `action` |
| General | Anything else | `action` |

`edit --kind funny-moments` uses `funny` for every category. The project gets one category, by
the share of the footage duration. Unclear footage gets `gaming` when the best guess is gameplay,
else `action`, with a `style_ambiguous` warning.

Decision order per source:

1. Container tags and camera telemetry.
2. 24 small frames: a static HUD.
3. HUD text check (8 frames read by OCR), for a source still unsure between gameplay and general.
4. Vision check (6 frames), for a source still unsure, or General by camera tags alone.
5. Fallback: `gaming` or `action`, with `style_ambiguous`.

| `decided_by` | Meaning |
|---|---|
| `telemetry` | Camera telemetry: Action cam |
| `static HUD` | Overlay pixels that stay put while the picture moves |
| `HUD text` | HUD text that stays in place |
| `camera tags` | A phone or camera make in the tags: General |
| `360 frame` | A 2:1 frame at 3840 px wide or more: General |
| `vision` | The vision answer |
| `vision + HUD text` | With `--vision-detect-all`: the answer and the read text both see no game |
| `speech` | Talk, after transcription |
| `null` | Ambiguous: nothing decided |

<details>
<summary>Details: vision check and consent</summary>

- The vision check sends 6 frames at 640 px to Ollama, or to the hosted Vision provider allowed in
  the Models tab of `cutpoint ui`. A hosted provider, or an Ollama on another machine, needs the
  Vision consent.
- Without a model or consent the check is skipped with one INFO line and the source stays unsure.
  With `--vision-detect` given, a missing consent is a `vision_consent_needed` warning.
- A source is Talk only once it has a transcript: `detect` uses one from an earlier `analyze`.
- Gameplay with a lot of speech stays gameplay; an INFO line suggests `--style commentary`.
- Answers are cached per model and host, apart from answers given with `--context`.

</details>

<details>
<summary>Details: --vision-detect-all</summary>

- Every source without telemetry is shown to the vision model, about one vision call per source.
  It turns the vision check on and is refused with `--no-vision-detect` (`bad_args`).
- It settles unsure sources, and changes a sure source only when it is gameplay in which the
  vision answer and the read HUD text both see no game; never on the vision answer alone.

</details>

Reference: [detect outputs keys](reference.md#outputs-keys).

## events

Adds event layers (sound, HUD text, speech, frames, crashes, overlays, model descriptions) to an
analyzed project and re-ranks its moments. [`analyze`](#analysis-steps) already runs the layers it
can: use `events` for the `vlm` and `overlay` layers, or to rerun layers with other options. It
needs the `events` extra and `cutpoint setup`.

```powershell
uv run cutpoint events D:\projects\session --layers audio ocr vlm
```

| Option | Default | What it does |
|---|---|---|
| `--layers LAYER ...` | `audio ocr vlm` (action-cam: `audio voice visual crash vlm`) | Layers to run; the others still contribute cached results. |
| `--no-vlm` | off | Run the default layers without `vlm`. |
| `--only GLOB` | all | Only sources whose file name matches (repeatable). |
| `--force LAYER ...` | none | Ignore the cached results of these layers. |
| `--no-rescore` | off | Do not touch `highlights.json`. |
| `--sheets` | off | Write the visual layer's contact sheets to `<project>\visual_check`, to check it by eye. |
| `--avoid "GLOB@START-END"` | none | Never decode this range (repeatable); recorded read errors are always avoided. |
| `--batch-size N` | `0` (keep loaded) | As on [analyze](#analyze). |
| `--json` | off | One [result envelope](reference.md#json-output) on stdout. |
| `--audio-floor GROUP=P` | built in | Floor of the sound rule per group (`Laughter`, `Scream`, `Cheering`, `Explosion`), 0 to 1. |
| `--game KEY` | `auto` | HUD preset key ([Configuration](configuration.md#hud-presets)). |
| `--player TAG` | as on analyze | As on [analyze](#analyze). |
| `--ocr-fps F` | `3` | Frames per second the HUD OCR reads. |
| `--no-hwaccel` | off | Decode on the CPU for the OCR. |
| `--ocr-det-skip` / `--no-ocr-det-skip` | as the analysis read it | As on [analyze](#analyze). |
| `--no-hud-map` / `--hud-map` | off when the analysis ran with it off, else `hud_map`, else on | As on [analyze](#analyze). |
| `--discover-regions` / `--no-discover` | gameplay without a preset | Force or turn off HUD region discovery. |
| `--discover-bursts N` | `40` | Frame bursts discovery samples, 4 frames each. |
| `--preset-scope user\|project` | `user` | Where a newly discovered preset is saved. |
| `--max-windows N` | `60` (action-cam 60-150) | Windows the VLM layer describes. |
| `--window S` | `15` | Window length in seconds. |
| `--pre S` | `3` | Seconds before an event. |
| `--post S` | `12` | Seconds after an event. |
| `--window-at "GLOB@START-END"` | none | Always describe this window (repeatable). |
| `--frames N` | `14` | Frames per window, 12 to 16. |
| `--no-transcript` | off | Do not send the transcript excerpt to the model. |

**Writes:** `events.json` and `events.txt`, and a re-ranked `highlights.json` (the original is
kept as `highlights.pre-events.json`). The `crash` layer writes `crashes.json`.

| Layer | What it finds | Needs | On by default |
|---|---|---|---|
| `audio` | Sound events: laughter, screams, cheering, per audio track too | `events` extra | yes |
| `ocr` | Game HUD text: kill feeds, round banners ([game streams](workflows/game-streams.md)) | a HUD preset or discovery | yes, not for action-cam |
| `voice` | Wind-robust speech and laughter | `events` extra | action-cam only |
| `visual` | Frame embeddings, people, scenery and group scores | `events` extra | action-cam only |
| `crash` | Runs `cutpoint crashes` | an action-cam project | action-cam only |
| `overlay` | Scoreboards, gauges and lower-thirds of footage that is not gameplay | a vision model and OCR | no |
| `vlm` | Descriptions of candidate windows by the vision model | a vision model; the Vision consent for a hosted one | yes |

`events` reads the footage that `highlights.json` names and never writes to it. In a project
folder from someone else, check those paths first. Every layer is cached per source.

<details>
<summary>Details: overlay layer</summary>

- Off by default: it runs only with `--layers overlay`. `analyze`, `edit` and `rerank` never run
  it.
- It reads scoreboards in `action` and `sport`, speed or altitude gauges in `action`, `sport` and
  `action-cam`, and lower-thirds in `commentary`. Gameplay styles read none.
- The vision model points at the overlay and OCR confirms and reads it.
- A confirmed change adds at most 3 points to a moment (scoreboard 3, gauge peak 2, lower-third 1).
  It only boosts: the vision model never scores a moment on its own.
- In `action-cam` projects gauges are recorded but add no points.
- It reads new frames only with a vision model: not in Cutpoint lite, with `--no-vision-detect`
  or without a model. A hosted model is used only under the Vision consent and gets no file paths.
- Overlay events found earlier are kept and still count in `analyze`, `events`, `rerank` and
  `resume`.
- What it read and skipped is recorded in `settings.overlays` of `highlights.json`.

</details>

<details>
<summary>Details: VLM layer</summary>

- The vision model describes candidate windows from their frames, the transcript excerpt and the
  other layers' hints. No audio is sent; a model not on this machine sees `source N` instead of
  the file name.
- It uses Ollama with `qwen3.5:9b`, or the hosted Vision model of the Models tab once vision
  requests are allowed there; without that consent it warns `vision_consent_needed`.
- A cached description is reused while the transcript of its window is unchanged. If the model
  does not answer, the layer keeps its cached descriptions.

</details>

Reference: [events.json](reference.md#result-files), [events outputs](reference.md#outputs-keys).

## clips

Exports a project's moments as video files, one per moment, in playback order. Every clip gets
the same resolution, frame rate, pixel format and audio, so the clips join losslessly in
[`assemble`](#assemble) or an editor.

The frame rate is the sources' own when every source of the exported moments has the same one
and it is 23.976, 24, 25, 29.97, 50 or 59.94 fps; otherwise it is 60 fps when a source is above
50 fps, else 30 (a 360 source counts; the INFO line `Frame rate ...` says which and why).

- When every source of the exported moments is 50 fps, the clips are exported at 50 (it was
  30): the export takes longer and the clips are a little larger, as there are more frames.

```powershell
uv run cutpoint clips projects/my-edit
uv run cutpoint clips projects/my-edit --top 8 --vertical
```

| Way | Option | What is exported |
|---|---|---|
| Default pick | none | The best moments that fit the style's target length. |
| Your pick | `--top N`, `--ids h001 h004`, `--max-total S` | The top N, the named candidates in that order, or the best that fit in S seconds. |
| Exact segments | `--segments FILE` | The listed segments as given, in the listed order (no `highlights.json` needed). |
| Sequence | `--sequence` | The project's [sequence](#sequence) (`ui/review.json`) in its order. |

- Moments marked `ad_status: "dropped"` ([Candidates](#candidates)) are never in the default
  pick, `--top` or `--max-total`. `--ids` exports them as stored and `--segments` spans are
  not trimmed; both give one `ad_in_pick` warning.

**Writes:** `001_<label>.mp4`, `002_<label>.mp4`, ... with a `001_<label>.srt` each, and
`manifest.json`, into `<project>/clips` (`clips_vertical` with `--vertical`).

`<label>` is the moment's label in lower case with `-` between words (`Let's go!` is `lets-go`).
Each `.srt` comes from the source's cached transcript; nothing is transcribed. The command
refuses a non-empty folder without `--force` (see [Replacing clips](#replacing-clips---force)).

Cutpoint keeps hidden folders and lock files beside the clips folder; leave them alone:
[list](reference.md#result-files).

Reference: [clips/manifest.json](reference.md#result-files).

### Replacing clips (--force)

`--force` exports into a hidden folder first and changes the clips folder only once every new
clip is exported. What it does to the folder:

- **Replaced:** only the clips and `.srt` files the old `manifest.json` lists, while they are
  unchanged since that export, and that manifest.
- **Kept:** every other file: your sources, clips you renamed or added by hand, and listed clips
  changed since the export.
- **Warned:** a WARNING (`kept_clips`) names the kept `.mp4` files, because `assemble` includes
  every `.mp4` in the folder. Move them out if they are not part of the edit.
- **Stops before exporting:** when a kept file (a hand-made clip, or a source) has the name of a
  new clip. Move or rename it.
- **Refused:** a `manifest.json` that is not as Cutpoint wrote it (copied, edited, older version).
  The run stops and changes nothing.
- Without a `manifest.json`, the new clips are added and every other file stays. A failed or
  cancelled run leaves the old clips as they were.
- The safe alternative: `--out` with a new, empty folder.

### Resuming an export

When a `clips` or `extend` run fails, is stopped or is killed, its finished clips are kept in
the hidden `.<folder>.cutpoint-resume` next to the clips folder. The clips folder stays as it
was, so `assemble` never sees a partial clip.

The next run into that folder (the same command, or [`cutpoint resume <project>`](#resume))
takes over the finished clips whose settings are unchanged, encodes the others and removes the
resume folder. Delete it by hand to start over.

### Folder lock

One run at a time works on a folder. `clips`, `extend` and `assemble` hold the lock file
`.<folder>.cutpoint-lock` next to it while they run. A second run stops with an `ERROR` naming
the process that holds it. A lock left by a killed run is taken over once its process is gone.

### Clips options

`project` is the project folder; a bare name is looked up in the projects folder.

**Choosing moments**

| Option | Default | What it does |
|---|---|---|
| `--top N` | fits the style's target | Exports the top N moments by score. |
| `--ids ID ...` | | Exports these candidate ids in this order. |
| `--segments FILE` | | Exports the segments of a JSON file exactly, in its order (shape below). |
| `--sequence` | | Exports the project's sequence at the edges `cutpoint sequence show` plans. |
| `--mix` | | Action-cam module: exports `mix_segments.json` in arc order (runs `cutpoint mix` first if missing). |
| `--max-total S` | | Keeps the best-scoring moments that fit in S seconds. |
| `--order` | `story` | `chronological`, `score`, `story` or `arc`; `chronological` for `commentary`, `arc` with `--mix`. |
| `--json` | | Prints the result as one [JSON envelope](reference.md#json-output) on stdout. |

`--top`, `--ids`, `--segments`, `--sequence` and `--mix` exclude each other. The segments file
(relative `source` paths resolve against its folder):

```json
[
  {"source": "D:/Videos/stream.mp4", "start": 3782.9, "end": 3789.7, "label": "banter"},
  {"source": "D:/Videos/stream.mp4", "start": 4464.5, "end": 4507.0, "label": "fight", "tail": 2.5}
]
```

| Optional key | What it does |
|---|---|
| `tail` | Extends the end by exactly this many seconds (no detection). |
| `smart_tail` | `false` turns off smart and event tails for the segment. |
| `speech_aware` | `false` keeps both edges exactly as given. |
| `sticky_start`, `sticky_end` | `true` keeps that edge exactly as given. |
| `kind` | The moment's dominant feature; recorded and passed on by `extend`. |
| `crop` | `auto`, `none` or `W:H:X:Y`; overrides `--crop`. |
| `extend`, `extend_start`, `extend_end` | Padding for this segment. |
| `speech_max_extend`, `speech_max_lead` | Speech-aware caps for this segment. |
| `min_start`, `max_end` | Source times the clip never extends past. |
| `exact` | `true` cuts at exactly `start` and `end` with a 10 ms audio fade. |

**Timing**

| Option | Default | What it does |
|---|---|---|
| `--smart-tail` / `--no-smart-tail` | on, per style | Extends a clip that ends on speech until the reaction settles. |
| `--tail-min S` | style, 1.5 | Guaranteed tail after the last word. |
| `--tail-max S` | style, 5 | Longest extension after the last word. |
| `--event-tails` / `--no-event-tails` | on with `events.json` | Extends a clip to cover a payoff event (kill, banner, laughter, VLM moment) soon after the speech. |
| `--event-window S` | 10 | The payoff must start within S seconds after the speech. |
| `--extend S` | 0 | Pads both ends of every clip, after the tails ("handles" for an editor). |
| `--extend-start S` | | Padding before the start; overrides `--extend`. |
| `--extend-end S` | | Padding after the end; overrides `--extend`. |
| `--speech-aware` / `--no-speech-aware` | on, per style | Moves in and out points that fall mid-utterance to the utterance's start or end. |
| `--speech-max-extend S` | 8 | Most seconds an end moves later to finish an utterance. |
| `--speech-max-lead S` | 5 | Most seconds a start moves earlier to catch an utterance's start. |

<details>
<summary>Timing: speech-aware cuts, tails and sticky edges</summary>

- Padding stops at the source's ends. Where two clips of one source meet, the gap is shared, so
  no footage plays twice.
- Speech-aware cuts run last, on the final in and out points. Clips of one source never overlap.
- A clip wholly inside another clip of its source is dropped (`nested_clip_dropped`).
- A clip that reaches the first join of a joined recording that got no stream copy is dropped (`clip_after_join_refused`), after a jump back from the first time that occurs again; the tails, padding and speech-aware moves of the others stop there.
- With `--sequence`, the Export setting or `--no-speech-aware` decides for every row, and
  `--no-smart-tail` also turns off event tails.
- A segment key `exact: true` cuts at exactly `start` and `end`; `assemble` joins it with hard cuts.
- A sticky edge (`sticky_start`, `sticky_end`) gets no speech-aware move, no padding and no tail.
  The other edge still adjusts.
- An overlapping neighbour gives way to a sticky edge. `cutpoint ui` makes an edge sticky when you
  drag or roll it.
- So an edge you dragged wins over one Cutpoint chose: the neighbouring clip gets shorter. A
  warning appears only when the neighbour is left out or two dragged edges overlap.

</details>

**Picture**

| Option | Default | What it does |
|---|---|---|
| `--vertical` | | Centre-crops to 9:16, 1080x1920; default folder `clips_vertical`. |
| `--size WxH` | orientation with most footage | Output resolution, short side capped at 1080 by default; ignored with `--vertical` and with 360 clips. |
| `--crop auto\|none\|W:H:X:Y` | `project.json`, else none | Crops borders before scaling; `auto` detects black borders per source (cached). |
| `--lut FILE` | no grade | Grades every clip with a 3D LUT (`.cube` or `.3dl`) made for the footage's log or flat profile. |
| `--lut-strength 0-1` | 1 | How much of the `--lut` grade to apply. |
| `--color off\|auto\|underwater` | `color` in `config.json`, else off | Automatic colour correction per clip; not with `--lut`. |
| `--color-strength 0-1` | 1 | How much of the `--color` correction to apply. |

A per-source crop goes in `<project>\project.json`: `{"crop": {"Stream*.mp4": "auto"}}`. A
segment's `crop` wins over `--crop`, which wins over `project.json`.

- A phone clip stored landscape with a rotation tag comes out upright without the tag: give a
  `crop` in the pixels of the upright picture.
- When 16:9 and 8:7 sources mix, pass `--size 1920x1080` and a `crop` on the 8:7 segments.

<details>
<summary>Colour: automatic colour and LUTs</summary>

- Use the LUT made for the footage's profile and Rec.709 output (for example GoPro Flat to
  Rec.709). A LUT made for other footage distorts the colours, and Cutpoint cannot tell.
- Cutpoint ships no LUTs. The LUT applies to every clip, 360 renders included.
- A `clips --force` re-run needs `--lut` again; `extend` grades with the LUT the manifest records.
- `auto` stretches levels, balances white and adds vibrance to dull clips. `underwater` also
  restores red.
- Clips that already look good, log or flat footage (use `--lut`) and 360 clips are not graded.
  Each records why: [color.skip codes](reference.md#result-files).
- `gaming` footage is graded only with an explicit `--color`; `color` in `config.json` never
  applies to it.
- Clips from YUV footage are BT.709. HDR footage is tone-mapped to SDR.

</details>

**Sound**

| Option | Default | What it does |
|---|---|---|
| `--audio-fade S` | 0.25 | Audio fade in and out baked into every clip; 0 is off. |
| `--compress-peaks off\|light\|strong` | `compress_peaks` in `config.json`, else off | Bakes [peak compression](#peak-compression) and a true-peak limiter into every clip. |

<details>
<summary>Sound</summary>

- A clip without sound in its range gets a silent track.
- Loudness normalisation is `assemble --loudnorm`, not a `clips` option.
- Sound warnings: `sound_unconfirmed`, `sound_unreadable`, `sound_damaged`, `sound_gap`
  ([warning codes](reference.md#warning-codes)).

</details>

**Output folder**

| Option | Default | What it does |
|---|---|---|
| `--out DIR` | `<project>/clips` | Clips folder; `clips_vertical`, `clips_mix` or `clips_mix_vertical` to match. |
| `--force` | | Replaces the clips an earlier run made in a non-empty folder (see [Replacing clips](#replacing-clips---force)). |

**360**

| Option | Default | What it does |
|---|---|---|
| `--pano-source auto\|sdk\|studio\|dfisheye` | `auto` | Renders from the SDK stitch, a Studio equirect export or the raw dual fisheye. |
| `--pano-cmd-every N` | 1 | Updates the virtual camera every N frames; higher is faster and less smooth. |
| `--no-stitch` | stitch | Exports without stitching the moments' recordings with the Insta360 SDK first. |

<details>
<summary>360 projects</summary>

- By default `clips` stitches the moments' recordings that are not stitched yet, as "Export clips"
  in `cutpoint ui` does.
- It does not with `--pano-source studio` or `dfisheye`, nor with `pano.auto_stitch` false.
- When the stitch cannot run or fails, the clips export from the 360 preview
  (`stitch_skipped`, `stitch_failed`; see [360 video](workflows/360.md#auto-stitch-on-export)).
- An export with 360 clips is 1920x1080 (1080x1920 with `--vertical`); 360 clips are not cropped.

</details>

`clips` has no encoder option: it uses a working NVIDIA or AMD encoder, else libx264
([which encoder](troubleshooting/ffmpeg-gpu.md#which-video-encoder-is-used-and-why-not-the-gpu)).

## extend

Re-exports an existing clips folder with more padding, or with speech-aware edges only, for when
you trim in an editor and want more room. Only the `.mp4` files still in the folder are
re-exported, with their names and order, so deletions and renames from review are kept. They
keep the frame rate the folder's `manifest.json` records.

```powershell
uv run cutpoint extend projects/my-edit/clips --seconds 2          # clips_ext2s
uv run cutpoint extend projects/my-edit/clips --start 1 --end 3    # clips_ext1-3s
uv run cutpoint extend projects/my-edit/clips                      # speech edges only, clips_speech
```

| Option | Default | What it does |
|---|---|---|
| `clips_dir` | | The clips folder to re-export. |
| `--seconds S` | 0 | Padding added to both ends. |
| `--start S` | | Padding before the start; overrides `--seconds`. |
| `--end S` | | Padding after the end; overrides `--seconds`. |
| `--out DIR` | sibling folder | `<clips_dir>_ext<S>s`, `_ext<A>-<B>s`, or `_speech` without padding. |
| `--force` | | Writes into a non-empty folder, or with `--out <clips_dir>` over the input folder. |
| `--speech-aware` / `--no-speech-aware` | on | Moves mid-utterance in and out points to the utterance's edges, as on `clips`. |
| `--speech-max-extend S` | 8 | Most seconds an end moves later. |
| `--speech-max-lead S` | 5 | Most seconds a start moves earlier. |
| `--audio-fade S` | 0.25 | Audio fade baked into every clip; 0 is off. |
| `--clip-override GLOB KEY=S` | | Sets `speech_max_extend`, `speech_max_lead`, `extend`, `extend_start` or `extend_end` for matching names; repeatable. |
| `--reuse DIR` | | Copies a clip from an earlier output when nothing about it changed, instead of re-encoding. |
| `--pano-source` | recorded per clip, else `auto` | 360 clips: as on `clips`. |
| `--pano-cmd-every N` | 1 | 360 clips: as on `clips`. |
| `--json` | | Prints the result as one [JSON envelope](reference.md#json-output) on stdout. |

**Writes:** the re-exported clips, their `.srt` files and `manifest.json` in the output folder.

The input folder is never overwritten unless you pass `--out <clips_dir> --force`. A failed run
leaves it as it was (see [Resuming an export](#resuming-an-export)).

<details>
<summary>Details: what is re-exported and replaced</summary>

- `--no-speech-aware` with no padding is refused. An `exact` clip gets no padding or move.
- Each clip keeps the grade and peak compression its manifest entry records.
- `--force` replaces only the clips and `.srt` files the target `manifest.json` lists, unchanged
  since that export, once all clips are exported. Listed clips not re-exported are removed,
  except one refused at a join (`clip_after_join_refused`): it stays as it is, still listed.
- Every other file stays; a WARNING names `.mp4` files left there. A name clash or a manifest
  Cutpoint did not write stops the run before any export.

</details>

## assemble

Joins the clips of a folder into one final video, or writes an editor timeline for them. Given a
project instead, it exports the moments first and keeps no clips (see
[Assemble from a project](#assemble-from-a-project)).

```powershell
uv run cutpoint assemble projects/my-edit/clips --transition fade --loudnorm
uv run cutpoint assemble projects/my-edit --top 8 --format fcpxml
```

| Option | Default | What it does |
|---|---|---|
| `clips_dir\|project` | | A clips folder, or a project folder (see below). |
| `--out FILE` | `<project>/final.mp4` | Output file; `final_vertical.mp4` for `clips_vertical` or `--vertical`; the extension follows `--format`. |
| `--format mp4\|fcpxml\|otio` | `mp4` | Writes the joined video, or only a Final Cut Pro / DaVinci Resolve or OpenTimelineIO timeline. |
| `--transition cut\|fade` | `cut` | How clips join: a hard cut or a crossfade. |
| `--audio-transition cut\|crossfade` | follows `--transition` | How the audio joins; `crossfade` needs `--transition fade`. |
| `--fade-dur S` | 0.25 | Crossfade length, rounded to whole frames. |
| `--joins FILE` | | Sets single joins from a JSON file (shape below); every other join uses `--transition`. |
| `--loudnorm` | | Normalises to -14 LUFS, true peak below -1.5 dBTP. |
| `--captions` | | Burns in captions made from the clips' subtitles. |
| `--json` | | Prints the result as one [JSON envelope](reference.md#json-output) on stdout. |
| `--audio-fade S` | 0.25 | On a clips folder, adds the fade to clips that have none baked in. |
| `--compress-peaks off\|light\|strong` | `compress_peaks` in `config.json`, else off | On a clips folder, applies [peak compression](#peak-compression) to clips not exported with it. |
| `--top`, `--ids`, `--segments`, `--sequence`, `--max-total`, `--order` | | From a project: choose the moments, as on [`clips`](#clips-options). |
| `--vertical`, `--size`, `--crop`, `--lut`, `--lut-strength`, `--color`, `--color-strength` | | From a project: picture, as on `clips`. |
| `--smart-tail` / `--no-smart-tail`, `--tail-min`, `--tail-max`, `--event-tails` / `--no-event-tails`, `--event-window`, `--extend`, `--extend-start`, `--extend-end` | | From a project: timing, as on `clips`. |
| `--speech-aware` / `--no-speech-aware`, `--speech-max-extend`, `--speech-max-lead` | | From a project: speech-aware cuts, as on `clips`. |
| `--pano-source`, `--pano-cmd-every`, `--no-stitch` | | From a project: 360, as on `clips`. |
| `--force` | | From a project with `fcpxml` or `otio`: replaces the clips in a non-empty clips folder, as `clips --force`. |

```json
{"joins": [{"from": "001_a.mp4", "to": "002_b.mp4", "transition": "cut"}]}
```

`from` and `to` are two adjacent clips in filename order; `transition` is `cut` or `fade`. A pair
that does not match gets a WARNING and uses `--transition`.

| Format | Files |
|---|---|
| `mp4` | `final.mp4` and `final.srt` |
| `fcpxml` | `final.fcpxml` and `final.srt`; references the clips by absolute path, so keep them |
| `otio` | `final.otio` and `final.srt`; references the clips by absolute path, so keep them |

The clips are the `.mp4` files in the folder, in natural filename order (`2_x` before `10_x`):
move out any file that is not part of the edit. `--loudnorm` and `--captions` are refused with
`fcpxml` and `otio`.

<details>
<summary>Details: joins, sound and captions</summary>

- The audio follows each join: a cut join is an audio cut, a fade join uses `--audio-transition`.
  There is one `--fade-dur` for all fades.
- `--transition cut --audio-transition crossfade` is refused (`bad_args`, exit 2).
- A fade with no room becomes a cut. An `exact` clip is always joined with hard cuts.
- `--captions` burns 2-4 word captions from the subtitles of `final.srt`; nothing is transcribed.
- With a timeline format, `--audio-fade` and `--compress-peaks` do not apply.
- Other formats of the same name left by an earlier run are not removed; a WARNING names them.

</details>

### Assemble from a project

`cutpoint assemble <project>` makes the final video without keeping clips. The positional is a
project when it holds `highlights.json` (a bare name is looked up in the projects folder) or when
`--segments` or `--sequence` is given. Anything else is a clips folder, and the project options
are then refused (`bad_args`).

- The moments are chosen as `clips` chooses them. `--mix` is not offered: pass
  `--segments <project>/mix_segments.json --order arc`.
- `--sequence` uses the joins saved with it, as `cutpoint ui` does; `--joins` replaces them.
- With `--format mp4` the clips go into a temporary folder in the project, removed after success,
  failure or Ctrl+C. An existing clips folder is never touched, and `--force` is refused.
- With `fcpxml` or `otio` the clips are kept in the folder `clips` uses; a non-empty folder needs
  `--force`, as `clips --force`.
- To review, rename or delete clips before the join, use `clips` and then `assemble <clips_dir>`.

### Peak compression

`--compress-peaks light|strong` (`clips`, `assemble`, `edit`; `compress_peaks` in `config.json`)
pulls sudden loud moments, such as shouts, gunshots and mic bumps, down toward the speech level
and evens out loudness between clips. It is off by default, and `off` leaves the output unchanged.

| Value | Effect |
|---|---|
| `off` | No compression. |
| `light` | Milder compression; quiet clips are boosted less. |
| `strong` | Stronger compression and full levelling between clips. |

Use it when loud bursts drown the speech. Prefer `light` when background noise matters more than
even loudness: the boost of quiet clips raises their noise. On a 12-clip test with `--loudnorm`,
`light` lowered the loudest moment above speech from 12.2 dB to 7.5 dB, `strong` to 5.2 dB.

`clips` bakes it into each clip and records it in `manifest.json`, so `assemble` does not
compress those clips again and `extend` applies the same value.

## stage

Copies sources on slow or network storage to a local folder once. Later ffmpeg and ffprobe reads
of those files use the copy. Projects, caches, manifests and timelines keep the original path.

```powershell
uv run cutpoint stage D:\Videos\session1
```

| Option | Default | What it does |
|---|---|---|
| `inputs ...` | | Files and folders to stage, or to clear with `--clear`. |
| `--exclude GLOB` | | Skip files whose name or full path matches. Repeatable. |
| `--recursive`, `--no-recursive` | `--no-recursive` | Search the sub-folders of folder inputs. |
| `--list` | | List the staged copies. |
| `--clear` | | Delete staged copies: all, or those of the given inputs, selected as staging would. |
| `--json` | | One [JSON envelope](reference.md#json-output) on stdout. |

**Writes:** copies in the stage folder (`cutpoint paths`). A copy that would leave less than 5 GB
free is refused. `--clear` deletes only staged copies, never the sources.

See [slow storage](troubleshooting/storage.md#footage-on-slow-or-network-storage).

## crashes

Action-cam module. Finds crashes and wipeouts in an analysed project from IMU data and visual,
audio and transcript evidence. `clips` always exports confident crashes.

```powershell
uv run cutpoint crashes ride
```

| Option | Default | What it does |
|---|---|---|
| `--dense`, `--no-dense` | on | Confirm the best candidates on densely decoded frames (GPU). |
| `--dense-top N` | `15` | Candidates that get the dense confirm. |
| `--sheets N` | `15` | Contact sheets of the top N candidates in `crash_check\` (`0`: none). |
| `--lead S` | `5` | Clip lead-in before the first impact. |
| `--max-after S` | `30` | Aftermath cap after the last impact. |
| `--max-clip S` | `40` | Crash clip length cap. |
| `--force` | | Recompute the IMU grids and the dense confirm. |
| `--reanalyze`, `--no-reanalyze` | on | Re-run the cached analysis so must-include crashes reach `highlights.json`. |
| `--batch-size N` | `0` | Close the dense confirm's CLIP model after N windows to free memory. Same results. `0` keeps it loaded. |
| `--activity NAME` | found or discovered | Activity profile, as on [`profile`](#profile). |
| `--context TEXT` | | What the video is, in your words, as on [`profile`](#profile). |
| `--refresh-profile` | | Build the profile again, as on [`profile`](#profile). |
| `--ollama-url URL` | as `analyze` | The Ollama server for the profile. |
| `--ollama-model NAME` | as [`analyze`](#analyze) | The Ollama model for the profile. |
| `--json` | | One [JSON envelope](reference.md#json-output) on stdout. |

**Writes:** `crashes.json` and contact sheets in `crash_check\`; with `--reanalyze`,
`highlights.json`.

The visual check needs the `events` extra, which Cutpoint lite leaves out. See
[action-cam workflow](workflows/action-cam.md).

<details>
<summary>Details</summary>

- The visual prompts and crash words come from the project's activity profile. A frame's crash
  score is never below that of `--activity generic`.
- When a source is not reachable, it is skipped, and so is the reanalyze step: `highlights.json`
  stays as it is.

</details>

## rerank

Re-ranks an analysed project with another style in seconds, from the caches its analysis left.
It prints the new top moments with their rank before (`new` for a span the earlier ranking lacks).

```powershell
uv run cutpoint rerank ride --style funny --dry-run
```

| Option | Default | What it does |
|---|---|---|
| `--style NAME` | required | A built-in style or one of yours (`cutpoint style list`), not `auto`. |
| `--dry-run` | | Show the new ranking and write nothing. |
| `--analyze` | | When the caches lack a feature the style needs, analyze again (minutes to hours) instead of stopping. |
| `--top N` | `10` | Moments shown. |
| `--json` | | One [JSON envelope](reference.md#json-output) on stdout. |

**Writes:** `highlights.json`. The file before is kept as `highlights.before-rerank.json`. There is
one backup and one undo: the next save replaces it. Copy it back, or use Undo ranking in
`cutpoint ui`.

- Moment ids: a moment whose span is unchanged keeps its id, and an id never names another span.
  Read `highlights.json` again before you pass `--ids` to `clips`.
- Ads: the moments in the ad reads of `events.json` are trimmed or dropped again from their own
  spans, as in `analyze`; a trimmed moment keeps its id.
- A feature the style needs is missing: `rerank` stops with `needs_analyze` (exit 1) and names
  the command to run. `--analyze` runs it instead (a 360 project: `cutpoint 360 analyze`).

<details>
<summary>Details</summary>

- `rerank` reads cached loudness, transcript, scene cuts, `events.json`, `crashes.json` and cached
  vision ratings. It asks no model, and a rating is per style, so moments are often unrated.
- `analyze` or `edit` again without `--style` detects the footage again. Pass `--style NAME` to
  keep the re-ranked style. `cutpoint ui` keeps it.
- `rerank --analyze` is not resumable by `cutpoint resume`. Running it again reuses its caches.
- The save holds the project's run lock (`folder_busy` while another run works on it).

</details>

## sequence

Shows and edits the project's sequence: the one `cutpoint ui` shows, edits and exports
(`ui/review.json`). `apply` runs a JSON list of edit ops, with the checks of the AI Chat.

```powershell
uv run cutpoint sequence show ride --json
uv run cutpoint sequence apply ride ops.json --base KEY --dry-run
```

| Sub-command | What it does |
|---|---|
| `show <project>` | List each clip with its planned range and edge settings, the total and a `base_key`. |
| `apply <project> OPS` | Apply a JSON list of ops (`OPS` is a file, `-` reads standard input) and save. |

| Option | Default | What it does |
|---|---|---|
| `--dry-run` | | `apply`: show the result and write nothing. |
| `--base KEY` | | `apply`: the `base_key` from `show`. |
| `--out FILE` | | `apply`: write the result as a new segments file for `clips --segments` instead. |
| `--json` | | `show`, `apply`: one [JSON envelope](reference.md#json-output) on stdout. |

**Writes:** `ui/review.json` (`apply`), or the `--out FILE`. A `ui/review.json` that cannot be read
is never written over.

| Op | What it does |
|---|---|
| `add` | Add a moment. |
| `add_range` | Add an exact source range. |
| `remove` | Remove a clip. |
| `move` | Move a clip to a position. |
| `rename` | Rename a clip. |
| `trim` | Move a clip's edges. |
| `cut_range` | Cut a stretch of the edited video. |
| `keep_range` | Keep only a stretch of the edited video. |
| `shorten` | Take seconds off, or cut each clip to a length. |
| `fit_to` | Make the whole edit a given length. |
| `tighten` | Cut the pauses between words. |
| `snap` | Move cuts to sentence ends. |
| `order` | Put the clips in a new order. |
| `sort` | Sort the clips by time, score or length. |

- With `--base`, the ops apply only while the sequence and `highlights.json` are unchanged since
  `show`. Without it, they apply to the sequence as read now.
- A changed sequence gives `stale`, and nothing is written. Run `show` again.
- `--dry-run` shows the result of the ops and writes nothing. A wrong op writes nothing either.

The AI Chat's `color` and `set_output` changes are refused: give `clips` the flags instead.

Reference: [sequence ops](reference.md#sequence-ops).

## resume

Re-runs the last `analyze`, `edit`, `events`, `crashes`, `profile`, `360 analyze` or `clips` of a
project that was interrupted or failed. It replays the command line recorded in `progress.json`,
and per-source caches make it continue where the run stopped.

```powershell
uv run cutpoint resume ride --dry-run
```

| Option | Default | What it does |
|---|---|---|
| `--dry-run` | | Print the command and its step counts, and run nothing. |
| `--json` | | One [JSON envelope](reference.md#json-output) on stdout. |

**Writes:** whatever the replayed command writes.

A project folder from someone else replays their command, which reads paths on your machine:
check it with `--dry-run` first. A finished run (`done`) is not run again.

<details>
<summary>Details</summary>

- `resume` has no `--force` of its own. A `--force` among the recorded options is replayed.
- An `edit` keeps the clips it already exported when `clips/manifest.json` is unchanged.
- A login in `--ollama-url` is not saved in `progress.json`. See
  [Ollama is not reachable](troubleshooting/models.md#ollama-is-not-reachable).

</details>

Reference: [progress.json](reference.md#progressjson), [exit codes](reference.md#error-codes).

### Memory guard

Before a model loads (Whisper, PANNs, the visual models, CLIP, OCR, Ollama's vision model),
Cutpoint checks that enough memory is free. It first frees cached models and unloads Ollama's.
When memory is still short, the run stops with `low_memory` (exit 1) before loading the model.

| Setting | Default | What it does |
|---|---|---|
| `memory_guard` (`config.json`) | `2` | GB of RAM kept free on top of the model's need. `0` turns the check off. |

What to do: close other programs, then run `cutpoint resume <project>`, which the `ERROR` line
names. It applies to `analyze`, `edit`, `events`, `crashes` and every other run that loads a model.

<details>
<summary>Details</summary>

- A model on the GPU needs free VRAM instead. Whisper, PANNs and the crash check's CLIP short of
  VRAM run on the CPU instead, with a `WARNING`.
- `ollama stop <model>` frees a model. A hosted Vision provider needs no local memory.
- See [Whisper runs on the CPU](troubleshooting/ffmpeg-gpu.md#whisper-runs-on-the-cpu-or-cuda--cudnn--cublas-errors)
  and [Ollama context size](troubleshooting/models.md#ollama-context-size).

</details>

### Run lock and progress.json

`analyze`, `edit`, `events`, `crashes`, `profile`, `360 analyze` and `clips` hold a run lock on
the project while they run and record themselves in `<project>/progress.json`, which `resume`
reads. A second run on the project stops with `folder_busy`, naming the process. Wait for it, or
delete the lock file if no run is active.

Reference: [progress.json and lock files](reference.md#result-files).

## profile

Picks or discovers the project's activity profile: what a crash looks and sounds like in this
footage. `crashes` and the `crash` layer of `events` use it. The sub-commands manage your profile
library and read no project.

```powershell
uv run cutpoint profile ride --context "enduro race, mud on the lens"
uv run cutpoint profile list
```

| Sub-command | What it does |
|---|---|
| `profile <project>` | Pick or discover the profile and write `activity.json`. |
| `list` | Built-in and your profiles, with `source` and whether each is valid. |
| `show NAME` | A profile's captions, words and wording, and its file. |
| `create NAME --from FILE` | Save a profile of your own (`source: hand`). `NAME` replaces the file's own name. |
| `validate NAME\|FILE` | Check a profile by name or `.json` path and list every problem. Exit 1 if invalid. |
| `delete NAME` | Delete one of your profiles. It asks nothing. |

| Option | Default | What it does |
|---|---|---|
| `--activity NAME` | found or discovered | `generic` or a profile of your library. |
| `--context TEXT` | | What the video is, in your words. The local LLM turns it into extra crash captions and slang. |
| `--refresh-profile` | | Ignore `activity.json` and the cached profile, and build it again. |
| `--ollama-url URL` | as [`analyze`](#analyze) | The Ollama server that builds the profile. |
| `--ollama-model NAME` | as [`analyze`](#analyze) | The Ollama model that builds the profile. |
| `--from FILE` | | `create`: the profile JSON (`-` reads standard input). |
| `--force` | | `create`: replace your profile of this name. |
| `--json` | | Every form: one [JSON envelope](reference.md#json-output) on stdout. |

**Writes:** `activity.json` in the project; a discovered profile in your library,
`<CUTPOINT_HOME>/profiles` (see `cutpoint paths`).

Cutpoint ships only `base` (the floor every profile inherits) and `generic`, which cannot be
created, replaced or deleted. The format is the JSON block of `cutpoint profile show generic --json`.
An Ollama on another machine gets frames and the `--context` text only after you give it Vision
consent in the Models tab of `cutpoint ui`.

<details>
<summary>Details</summary>

- Discovery needs the visual layer of `events` and Ollama with a Qwen model, as does `--context`
  ([install](getting-started.md#optional-ollama-for-frame-rating-and-ai-chat)).
- A failed discovery, or a run without a model, uses the nearest library profile, else `generic`.
- A project with an `activity.json` keeps its recorded profile. `--refresh-profile` replaces it.
- A changed `--context` rebuilds the profile. A new `--ollama-model` needs `--refresh-profile`.
- To start over, run `cutpoint profile delete NAME`, then `--refresh-profile`.
- A project named like a sub-command is given as `projects/<name>`.
- An optional `mix` section serves [`mix`](#mix): see [Action cam](workflows/action-cam.md#a-varied-mix).

</details>

Reference: [activity.json](reference.md#result-files).

## style

Manages your own scoring styles: weight overrides over a built-in style, used with `--style NAME`
on `analyze`, `edit` and `rerank`. They are JSON files in `<CUTPOINT_HOME>/styles`
([format](configuration.md#custom-styles)). Nothing here reads footage or a project.

```powershell
uv run cutpoint style features
uv run cutpoint style create bmx --base action --weight scene=0.4 --weight speech=0.1 --description "BMX park"
uv run cutpoint analyze D:\Videos\ride.mp4 --style bmx --out ride
```

| Sub-command | What it does |
|---|---|
| `list` | The built-in styles and yours, with `source`, `base`, `applies_to` and validity. |
| `show NAME` | The effective weights, where each comes from (`base` or `style`), and the style `hash`. |
| `create NAME` | Save a style (`source: hand`). Needs `--base`, or a `--from` file that has one. |
| `validate NAME\|FILE` | Check a style by name or `.json` path and list every problem. Exit 1 if invalid. |
| `delete NAME` | Delete one of your styles. It asks nothing. Built-in styles cannot be deleted. |
| `features` | The feature names weights can use, their layer, and whether this install has them. |

| Option | Default | What it does |
|---|---|---|
| `NAME` | | `create`: letters, digits, `-` and `_`; not a built-in style name and not `auto`. |
| `--base STYLE` | | `create`: the built-in style it builds on. |
| `--from FILE` | | `create`: start from this style JSON. The other options replace its values; `--weight` adds to its weights. |
| `--weight FEATURE=W ...` | | `create`: a feature weight, 0 or more, over the base's. |
| `--description TEXT` | | `create`: what the style is for. |
| `--applies-to KIND:NAME ...` | | `create`: `category:NAME` (`action-cam`, `gameplay`, `action`, `talk`, `general`) or `profile:NAME`. Stored only. |
| `--profile NAME` | | `create`: an activity profile name. Stored only. |
| `--force` | | `create`: replace your style of this name. |
| `--json` | | Every form: one [JSON envelope](reference.md#json-output) on stdout. |

**Writes:** `create` writes `<CUTPOINT_HOME>/styles/NAME.json`; `delete` removes it. Cutpoint never
rewrites a style file by itself.

Never invent feature names: `cutpoint style features` lists them. An unknown name is refused.

<details>
<summary>Details</summary>

- An existing name without `--force` is `output_not_empty`.
- `--style auto` does not use `--applies-to` yet.
- A project analyzed with a style you then delete keeps working with the built-in base its
  `highlights.json` records.

</details>

## mix

Action-cam module. Picks a varied set of moments (runs, jumps, crashes with reactions, lift
rides, views, social) under per-category quotas.

```powershell
uv run cutpoint mix ride --target 180
```

| Option | Default | What it does |
|---|---|---|
| `--target S` | `240` | Edit length in seconds. |
| `--quotas CAT=SHARE,...` | `run=.35,social=.2,crash=.12,scenery=.1,lift=.1,jump=.06,flex=.07` | Category shares, over the defaults and the profile's `mix` shares (normalised). |
| `--out FILE` | `mix_segments.json` | Segments file (relative: inside the project). |
| `--exclude-file FILE` | `mix_exclude.json` | Source spans to leave out (relative: inside the project; written by `cutpoint 360 repair`). |
| `--json` | | One [JSON envelope](reference.md#json-output) on stdout. |

**Writes:** `mix_segments.json`, `mix_report.json` and `mix_sheet.jpg`. When nothing is selected,
`mix` exits 1 and writes no files: raise `--target` or loosen the exclusions.

## setup

Downloads the ffmpeg build Cutpoint is tested with, the Whisper model and the models for
`events`: about 2.5 GB, 3.5 GB with an NVIDIA GPU. Without it, a run downloads the Whisper model
it needs on first use.

```powershell
uv run cutpoint setup
uv run cutpoint setup --only whisper --whisper-model large-v3
```

| Option | Default | What it does |
|---|---|---|
| `--only COMPONENT ...` | all | Components to install: `ffmpeg`, `pip`, `whisper`, `panns`, `visual`, `voice`. |
| `--whisper-model NAME` | `medium` with CUDA, `small` without | A faster-whisper name (such as `large-v3`) or Hugging Face repo id. Needs `whisper` in `--only`. |
| `--json` | | One [JSON envelope](reference.md#json-output) on stdout. |

**Writes:** `tools/ffmpeg` in the data folder; the Whisper model in the Hugging Face cache; the
other models in the models folder (`cutpoint paths`).

The `ffmpeg` step removes an older build Cutpoint installed in `tools/ffmpeg`, never folders it did
not make. Do not run it while another run uses that build. See
[setup problems](troubleshooting/models.md#cutpoint-setup-fails-or-is-incomplete).

<details>
<summary>Details</summary>

- `ffmpeg`: 100 to 150 MB (Windows and Linux). `whisper`: `medium` (about 1.5 GB) or `small`
  (about 0.5 GB). `visual`: CLIP ViT-L/14 (about 1.7 GB), a Faster R-CNN detector (167 MB), an
  aesthetic head. `voice`: Silero VAD. `pip` installs nothing: it checks the `events` extra.
- `whisper` works in Cutpoint lite. The `visual` step needs the `events` extra.
- `setup` does not download the vision model of the VLM layer (Ollama or a hosted model).

</details>

## paths

Prints the resolved data folders: `CUTPOINT_HOME`, config, cache (with its size), models, tools,
stage, styles, HUD presets, activity profiles and projects.

```powershell
uv run cutpoint paths
```

| Option | Default | What it does |
|---|---|---|
| `--json` | | One [JSON envelope](reference.md#json-output) on stdout. |

**Writes:** nothing.

## cache

Removes the cache folders of sources, least recently used first: by age with `--prune`, or down
to a size with `--max-size`. A removed folder is made again when its source is analysed again,
which can take minutes to hours.

```powershell
uv run cutpoint cache --prune 90 --dry-run
uv run cutpoint cache --max-size 50GB
```

| Option | Default | What it does |
|---|---|---|
| `--prune DAYS` | | Remove the source cache folders not used for this many days (1 or more). |
| `--max-size SIZE` | | Remove them until the cache folder holds `SIZE` or less ([Size cap](#size-cap)). |
| `--all` | | Also remove the cache folders of projects in the projects folder. |
| `--dry-run` | | List what would be removed and remove nothing. |
| `--json` | | One [JSON envelope](reference.md#json-output) on stdout. |

Give one of `--prune` and `--max-size`. Run with `--dry-run` first to see the list.

**Removes:** source cache folders. `--prune` also removes the files of an older prompt or format
version in the profile discovery cache (`activity`) and the 360 check cache (`pano_vl`), whatever
their age. It never removes:

- the cache folders of projects in the projects folder (unless `--all`), or a project folder;
- a folder in use, also with `--all` (a run lock is held, or it was used since the prune started);
- your activity profile library (`profiles`) or any other file. Symlinks are never followed.

<details>
<summary>Details</summary>

- A folder that cannot be removed is a `WARNING`, and the run goes on.
- One prune runs at a time. A second gets `folder_busy`.

</details>

### Size cap

`SIZE` is a number with `KB`, `MB`, `GB` or `TB` (`50GB`, `500 MB`), in decimal units. A bare
number is GB. The size counts everything in the cache folder, but only source cache folders and
their `sound/` files are removed. Otherwise what `--prune` keeps stays, the older-version
files only `--prune` removes too, and so does a folder used within the last two hours.

The `sound/` files go first, also those of the cache folders of projects, and the next `analyze`
makes them again.

[`cache_max_size`](configuration.md#cache_max_size) in `config.json` is your choice: it is not set
by default. When you set it, the same pass runs after every successful `analyze`, `edit`, `events`
and `360 analyze`, and never removes the folders of the run's own sources.

<details>
<summary>Details</summary>

- When the cap cannot be met, one `WARNING` (`cache_over_cap`) says how much is over and why.
- The pass after a run never fails the command: a problem is a `WARNING` and the command exits 0.

</details>

## guide

Prints the guide for AI agents driving Cutpoint ([guide.md](../src/cutpoint/guide.md)), for an
install from PyPI with no repository to read.

```powershell
uv run cutpoint guide
```

No options. **Writes:** nothing.

## skill

Installs or prints the Claude Code skill for agents driving Cutpoint. The skill is short and points
the agent to `cutpoint guide`.

```powershell
uv run cutpoint skill install
uv run cutpoint skill print
```

| Sub-command | What it does |
|---|---|
| `install` | Copy the skill to `<DIR>/cutpoint/SKILL.md`. |
| `print` | Print the skill to stdout, for agents without a skills folder. |

| Option | Default | What it does |
|---|---|---|
| `--dir DIR` | `~/.claude/skills` (`$CLAUDE_CONFIG_DIR/skills` when set) | `install`: the skills folder. |
| `--force` | | `install`: replace an installed skill that differs. |

**Writes:** `<DIR>/cutpoint/SKILL.md` (`install`). A skill that differs (an older one or your
edits) is an error naming the file; `--force` replaces it.

## proxy

Runs the local [CLIProxyAPI](https://github.com/router-for-me/CLIProxyAPI) proxy in the
foreground. Subscription providers (Claude Code, Codex, Antigravity) send their sign-in and model
requests through it, on `127.0.0.1` only.

**Use at your own risk:** the subscription proxy connects to third-party endpoints with your login.

```powershell
uv run cutpoint proxy
```

| Option | Default | What it does |
|---|---|---|
| `--port PORT` | `18317` or `CUTPOINT_CLIPROXY_PORT` | Port on `127.0.0.1`. |

**Writes:** the binary in `<CUTPOINT_HOME>/tools/cliproxy/`; settings, local keys and working files
under `<CUTPOINT_HOME>/cliproxy/`; subscription credentials in the OS keyring.

- Credentials are stored in the OS keyring (Windows Credential Manager, macOS Keychain, Secret
  Service or KWallet). Without a working keyring, the proxy does not start.
- When saving to the keyring fails at stop, they are kept encrypted in
  `<CUTPOINT_HOME>/cliproxy/credential-recovery.enc`, with its key in the keyring.
- While the proxy runs, CLIProxyAPI keeps plaintext working copies in
  `<CUTPOINT_HOME>/cliproxy/auths/`. Cutpoint saves them to the keyring and removes them when it
  stops.
- A hard kill or a lost host can leave those working copies behind.
- Ctrl+C stops the proxy (exit 130). `cutpoint logout PROVIDER` removes a provider's sessions.
- Cutpoint writes the proxy's settings with its debug log, log file and request log off, so it
  keeps no log of prompts or errors.

`cutpoint ui` starts this proxy when it needs it and stops it on exit. Run `cutpoint proxy` in its
own terminal for `cutpoint login` and for command-line runs whose Vision or AI Chat model is a
subscription. The UI never stops a proxy started this way.

<details>
<summary>Details</summary>

- The first run downloads the binary (about 24 MB, pinned version 8.0.47) from the CLIProxyAPI
  GitHub releases, and checks it against a pinned SHA-256.
- The port is saved in `keys.json`. `--port` wins, then `CUTPOINT_CLIPROXY_PORT`, then the saved port.
- It works in full and lite installs, without local models or PyTorch.

</details>

See [troubleshooting](troubleshooting/README.md) when the proxy does not start or credentials are lost.

## login

`login` signs in to a Claude Code, Codex (ChatGPT) or Antigravity subscription through the running
`cutpoint proxy`. `logout` removes that provider's sessions from it. **Use at your own risk:**
the login connects to third-party endpoints.

```powershell
uv run cutpoint login claude-code
uv run cutpoint logout claude-code
```

| Sub-command | What it does |
|---|---|
| `login PROVIDER` | Open the provider's sign-in page in your browser. It completes through a local callback. |
| `logout PROVIDER` | Remove the provider's sessions, also from the OS keyring. |

| Option | Default | What it does |
|---|---|---|
| `PROVIDER` | | `claude-code`, `codex` or `antigravity`. |
| `--no-browser` | | `login`: print the URL and do not open a browser. |

**Writes:** subscription credentials in the OS keyring, never in `config.json`.

Requests to a subscription provider go to the vendor's hosted service. They need your consent
for that provider in AI Chat or the Models tab, as with any hosted provider. Antigravity sign-in
may create a free-tier project when your account has none, and asks before it continues.

Set `assistant.provider` (Chat) or `vision_assistant.provider` (Vision) to the provider name to use
it. The Models tab of `cutpoint ui` shows the login status under Connected accounts.

<details>
<summary>Details</summary>

- Ctrl+C exits 130 and cancels a pending sign-in.
- Activity detection for `profile` and `crashes` stays on Ollama, whatever the Vision provider.

</details>
