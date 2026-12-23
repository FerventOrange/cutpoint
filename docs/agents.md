# Setting up an agent to use Cutpoint

Cutpoint is a command-line tool, so any agent that can run shell commands can drive it:
Claude Code, Codex, Grok CLI, or a script. Analysis runs locally (ffmpeg, Whisper, optional
Ollama models), so the agent only issues commands and reads small JSON and text
files. Video files are never uploaded, and local models are the default for the model features. A
hosted provider is used only after you give consent in the Models tab or AI Chat of `cutpoint ui`.
AI Chat then sends analysis results as text (moment labels, scores and detection signals,
vision descriptions, transcript snippets, file names, times), whole transcripts (sent by the dialogue reader during `analyze`, and when you ask the chat to choose by what is said), and video frames only for a project where you allowed
them for that provider and host (`frames-v1:<provider>@<host>`, one timeline sheet of 6 to 9
frames per moment the assistant watches). A hosted Vision role sends still frames, transcript
excerpts and times, with "source 1", "source 2" ... instead of file names (a vision model on this
machine gets the file names in the `events` window descriptions), and detected on-screen text (such as player names) and telemetry
(for frame ratings and the `events` window descriptions), never the video file. The AI Chat
assistant gets other data, so Vision has its own consent: agreeing for AI Chat never covers Vision,
or the reverse. Both consents are versioned (`assistant-v3:<provider>@<host>` and
`vision-v2:<provider>@<host>` in `config.json`, the host with its port when that is not the
default, such as `192.168.1.5:8080`): a consent saved by an earlier version, under a shorter
description, no longer counts, so you are asked again (AI Chat consent is at version 3: `cutpoint analyze` now also sends whole transcripts to a hosted chat model for its dialogue reader, and AI Chat when you ask it to choose by what is said, so users of one are asked again; Vision is unchanged). An Ollama on this machine (`localhost` or
a loopback address, except on the port of the Cutpoint proxy, which forwards to hosted models)
needs no consent; an Ollama on another machine is hosted and needs the same consents: until Vision is allowed for it, vision steps skip it with a WARNING.

The instructions the agent itself should follow are in [guide.md](../src/cutpoint/guide.md) in
`src/cutpoint`; `cutpoint guide` prints the same text, so an agent using the installed
`cutpoint` command can read it too. This page is for the person setting it up.

## What exists today

The list of what is available and what is planned is the "Status" table in
[guide.md](../src/cutpoint/guide.md#status-what-you-can-rely-on). One item is not in that table: the Python
library (`import cutpoint`) is available, with no stable API promise yet.

## Give the agent access

The agent needs a shell and the path to the repository. Add a note to its project instructions
file (`CLAUDE.md`, `AGENTS.md` or your tool's equivalent):

```markdown
Video editing: use the Cutpoint CLI (`uv run cutpoint ...` in D:\tools\cutpoint).
Run `uv run cutpoint guide` first. Never edit source videos.
```

On Linux, for example `uv run cutpoint ...` in ~/tools/cutpoint, and run `uv run cutpoint guide` first.

With a tool install (the installer) there is no repository path:

```markdown
Video editing: use the Cutpoint CLI (`cutpoint ...`). Run `cutpoint guide` and follow it first.
Never edit source videos.
```

## Install the skill (Claude Code)

Claude Code can find Cutpoint on its own, without a note in its instructions, once the
Cutpoint skill is installed:

```text
cutpoint skill install
```

This writes `~/.claude/skills/cutpoint/SKILL.md` (`$CLAUDE_CONFIG_DIR/skills/cutpoint/SKILL.md`
when that variable is set), the Claude Code user skills folder, so every project sees it. Use `--dir` for another folder: a project's `.claude/skills`
(`cutpoint skill install --dir .claude/skills`) or another agent's skills folder. If an
installed skill differs (an older version or your own edits), the command stops with an error
naming the file; add `--force` to replace it. Re-run it after upgrading Cutpoint. See
[commands](commands.md#skill).

The skill is short: it covers the first run, the edit loop and the rules, and tells the agent to
run `cutpoint guide` for everything else.

Other CLIs (Codex, Grok CLI, scripts) do not use this skill folder; they work from the guide,
through the repository file or `cutpoint guide`, as set up above. To give such an agent the
skill text anyway, `cutpoint skill print` prints it to stdout.

## Example requests

These work today:

- "Using Cutpoint (D:\tools\cutpoint, run `cutpoint guide` first), find the funniest moments in
  D:\Videos\stream.mp4 (Linux: ~/Videos/stream.mp4), export the top 6 clips and tell me their
  labels and lengths."
- "Make a 60 second vertical highlights video from ~/Videos/ride.mp4 with Cutpoint."
- "Read the transcript in the `stream-funny` project, pick the three best banter exchanges and
  export them as clips."
- "Find the crashes in the `bike-park` project. It's downhill mountain biking with a chest
  mount, and the lens gets muddy."

An agent pointed at Cutpoint can do "edit this video and make it a montage" in one step with
`cutpoint edit <video> --kind montage`. With the skill installed, Claude Code also picks up a
bare request such as "edit this video" with no pointer to Cutpoint; other agents need the
pointer above.

## Limits to know

- Scoring is heuristic and works best with voice or mic audio. Review the clips before assembling.
- Free-text instructions are mostly applied by the agent when choosing moments. The exception
  is what the footage is: the agent passes the user's description with `cutpoint analyze
  <video> --context "..."` (or `edit`). It steers footage detection, the crash profile and the
  model prompts (vision rating, dialogue, events VLM), not the scoring weights. For a project
  analysed without it, `cutpoint profile <project> --context "..."` or `crashes --context`
  also update the project's recorded description. You do not need to say what the video is; if
  you do ("my first day mountain biking, chest mount"), no file needs editing.
- Optional modules need extras and models: see [Getting started](getting-started.md).
