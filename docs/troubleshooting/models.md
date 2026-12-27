# Models and Ollama

## Ollama is not reachable

`analyze` and `edit` use Ollama for several steps (the [full list](../getting-started.md#optional-ollama-for-frame-rating-and-ai-chat)),
among them the optional `--vision` rating, which is off unless you pass
`--vision` (or turn it on in the Models tab in `cutpoint ui`, which sets `"vision": true` in
`config.json`; see [configuration](../configuration.md#vision)). If the server or model is not available
then, it logs a WARNING (a `vision_unavailable` warning with `--json`) and continues without the
rating; if some of the moments to rate have cached ratings, it uses those instead. The local AI
Chat and `360 director --vl-check` use it too, and so does discovering an activity profile:
`analyze` and `edit` do that whenever a local Ollama answers, without `--vision`, and only log an
INFO line when it is not usable. To install it, see
[getting started](../getting-started.md#optional-ollama-for-frame-rating-and-ai-chat).

1. Start Ollama and pull the model: `ollama pull qwen3.5:9b` (a model-not-found message means
   it is not pulled; `ollama list` shows what is). The AI Chat uses the same model. If you set
   `CUTPOINT_VISION_MODEL` or pass `--ollama-model` (`qwen3-vl:8b`, the earlier default, still
   works), pull that model instead.
2. Check the server: open `http://127.0.0.1:11434` in a browser; it answers "Ollama is running".
3. The default URL is already `http://127.0.0.1:11434`. If you set `localhost` yourself, note that
   on Windows it can resolve to the IPv6 address `::1` while Ollama listens on IPv4 only. Use the
   IPv4 address:

   ```powershell
   setx OLLAMA_HOST http://127.0.0.1:11434
   ```

   On Linux: `export OLLAMA_HOST=http://127.0.0.1:11434` (add it to your shell profile).

   or set `"ollama_url": "http://127.0.0.1:11434"` in `config.json`, or pass
   `analyze --ollama-url http://127.0.0.1:11434`.
4. A bare `host:port` in `OLLAMA_HOST` gets `http://` added. A wildcard bind address such as
   `0.0.0.0:11434` is turned into `127.0.0.1`.
5. For another model, use `CUTPOINT_VISION_MODEL` or `analyze --ollama-model NAME`.

Replies in the AI Chat or `--vision` ratings that take very long usually mean the model runs on
the CPU (it did not fit in GPU memory); a smaller model or a GPU helps.

If an AI Chat turn ends with "The local model wrote a tool call Ollama could not read (twice)",
Ollama's parser failed on the model's tool call two times in a row (the chat asks again once on its
own, with the model's own thinking setting). Send the message again, or pick another model in the Models tab.

The VLM layer of `cutpoint events` uses the same vision model as `--vision`: Ollama with
`qwen3.5:9b` (`CUTPOINT_VISION_MODEL` changes it), or the hosted (API or subscription) Vision
model of the Models tab once you allowed vision requests there. When neither answers, `events` logs
`VLM: vision model ... not available`, keeps the window descriptions it has cached and goes on
with the other layers. Check the points above, or pull the model with `ollama pull qwen3.5:9b`.

- An Ollama that answers 401 or 403 makes `analyze --vision` skip vision with a WARNING. Give
  `--ollama-url` with the login (`http://user:password@host:11434`), or put it in `OLLAMA_HOST`
  or an Ollama URL in `config.json`.
- A bad port in `OLLAMA_HOST`, `ollama_url`, the Models-tab Vision URL or the AI Chat Ollama URL
  makes the vision step skip, without stopping the run. Fix the port and run again (an
  `--ollama-url` with a bad port exits 2 instead).
- A login in `--ollama-url` is not saved: `progress.json` and `highlights.json`
  (`settings.ollama_url`) record the URL without it. `cutpoint resume` and re-runs take the login
  from `OLLAMA_HOST` or an Ollama URL in `config.json` with the same scheme, host and port; else
  give `--ollama-url` with the login again.

## `cutpoint setup` fails or is incomplete

- Downloads resume. Run `cutpoint setup` again, or only the failing part:
  `cutpoint setup --only visual`.
- Components: `pip` (only checks Python packages), `whisper`, `panns`, `visual`, `voice`.
- `CLIP weights not found in .../models/clip; run: cutpoint setup --only visual`: a step that
  uses CLIP found no weights there. Only `cutpoint setup` downloads them; other commands load
  them from disk and never download. Check `CUTPOINT_MODELS_DIR` points at the folder setup used.
- `Faster R-CNN detector weights not found in .../models/torch/hub/checkpoints; run: cutpoint
  setup --only visual`: the visual layer, `360 analyze` or `360 qa` found no detector checkpoint
  there (`TORCH_HOME/hub/checkpoints` when you set `TORCH_HOME`). Only `cutpoint setup`
  downloads it; other commands load it from disk and never download.
- Behind a proxy or offline, download manually and place files under `CUTPOINT_HOME` using the
  folder layout in [Configuration](../configuration.md#data-folder-cutpoint_home).
- `panns` downloads the checkpoint from a Hugging Face copy of the Zenodo record (CC BY 4.0)
  first, then from Zenodo, and checks size and sha256. A source that fails or starts too slowly is
  skipped. The class-label list is fetched over https and checked by size and sha256. To use your own copy, set `CUTPOINT_PANNS_URL`; it is tried first.
- `Could not download Cnn14_DecisionLevelMax_mAP=0.385.pth from any mirror`: every source failed;
  the message lists the reason for each. Check the network, run `cutpoint setup --only panns`
  again (partial downloads resume), or set `CUTPOINT_PANNS_URL`.
- `voice` downloads the Silero VAD model pinned to release v6.2.3 and checks size and sha256.
  `cutpoint setup` replaces an older copy; a download that fails the check keeps the file there before.
- Disk space: see [Storage](storage.md#disk-space) for sizes. Move the data folder with `CUTPOINT_HOME` or
  `CUTPOINT_MODELS_DIR` if the system drive is small.
- A failed `ffmpeg` step does not stop the other steps: `setup` runs them, then exits 1 with the
  ffmpeg error. `cutpoint setup --only ffmpeg` retries only it.
- An `ffmpeg` install that works is left as it is, and Cutpoint's build is used before one on
  `PATH`. Once the Whisper model is cached, runs load it without a Hugging Face Hub request.

## Ollama context size

- Ollama reloads a model asked for another context size (`num_ctx`), about 7 s for `qwen3.5:9b`.
  AI Chat asks for 50000 (`context_tokens`); vision requests need 8192 (16384 for the VLM layer
  and dialogue reading, 12288 for a rating's retry).
- Before each request, vision asks a local Ollama which context the model is loaded with
  (`/api/ps`) and uses it when larger, so chatting while an analysis rates frames loads the model
  once. A remote Ollama, or one that does not answer `/api/ps`, gets what the request needs.
- The larger context costs VRAM: measured on an RTX 3080, `qwen3.5:9b` takes 5.46 GiB at 8192
  and 6.67 GiB at 50000.
- Ollama drops an idle model after its `keep_alive` (5 minutes by default); a run unloads its
  vision model when its VLM layer is done. Ollama's model needs the size Ollama reports, in RAM
  and VRAM together.

## Activity profile discovery

- A failed discovery (unusable answer, timeout, connection error) is not kept, so the next run
  asks again. The run uses the nearest library profile, else `generic` (`source: fallback`), with
  CLIP's three best activity terms in `description`.
- In `analyze` and `edit` discovery runs whenever a local Ollama answers, and a problem is one
  INFO line; `profile`, `crashes`, `events` and a run given `--context` warn.
- A re-discovery of the same footage overwrites that footage's discovered file and renames it
  when the activity differs.
- A crash caption that fits more than 10% of the keyframes is dropped, and the model's own crash
  phrases are capped at 0.75.

## Subscription proxy

- `CUTPOINT_CLIPROXY_BINARY` overrides the proxy executable without the checksum check, with a
  WARNING on each start.
- Startup refuses an occupied port and waits up to 120 seconds for the proxy to answer (an INFO
  line says it is still waiting, for example at a keyring unlock prompt). It fails at once if the
  supervisor exits.
- A missing, locked or failing keyring stops startup or saving; file-based keyrings are rejected
  and there is no plaintext fallback. TLS needs the `cryptography` package; where it has no wheel,
  a source build needs its [Rust/OpenSSL prerequisites](https://cryptography.io/en/latest/installation/).
- If saving to the keyring fails at stop, the latest working files are encrypted into
  `<CUTPOINT_HOME>/cliproxy/credential-recovery.enc` (key in the OS keyring) and the plaintext
  files removed; the next start recovers it first. Do not delete that file if you need the latest
  refreshed credentials; corrupt recovery data fails closed.
- Killing the supervisor too, losing the host, or failing to write both the keyring and the
  recovery file can leave plaintext working files. Removing a file is not secure erasure of
  snapshots or backups: use encrypted OS storage, including swap. The protection does not cover
  same-user malware or administrators.
- An unsuccessful login (polling error, timeout, Ctrl+C) tries to cancel the pending sign-in,
  best-effort when the proxy is unreachable. An enabled, unexpired account stays connected during
  a provider error or rate-limit cooldown; requests then report the proxy's condition.

## Missing Python packages

`events` needs the `events` extra, which Cutpoint lite leaves out. A missing module produces an
error that says the feature is not available in Cutpoint lite, with the install command: the
installer again without `--lite` / `-Lite` and with `CUTPOINT_LITE` unset for a tool install,
`uv sync` in a clone. Action-cam telemetry
and the 360 module are in every install.

## Whisper model download

The Whisper model downloads into the Hugging Face cache on first use, with an INFO line such as
`Downloading Whisper medium (~1.5 GB) on first use (cutpoint setup --only whisper fetches it
ahead of time)`. Once it is cached, runs load it without a Hugging Face Hub request. To fetch it
before a run, use `cutpoint setup --only whisper` (`--whisper-model NAME` for another model);
an interrupted download resumes. If that fails (offline, proxy), pre-download it on a machine
with access, or set `HF_HOME` to a folder that already has it, or pass a model folder to
`--model`. Use `analyze --model small` for a smaller download.

Without the model in the cache and without a connection to the model host (or with
`HF_HUB_OFFLINE=1`), `analyze` stops with `not_found`. The message names the Whisper model and the
`cutpoint setup` command that fetches it (with offline mode on, turn it off first:
`HF_HUB_OFFLINE` or `TRANSFORMERS_OFFLINE`); the Hub library's own text is shown with `-v`. An
answer of the model host (429, a server error) keeps the library's own message.

## Wrong language or poor transcript

Force the language with `analyze --language en`. It transcribes the footage again in that
language (an earlier auto-detected transcript stays cached for other projects). A transcript
made with `--language` by an earlier Cutpoint version was cached under the plain name, so a run
without `--language` still reuses it; delete `cache\<source>\transcript-*.json` to transcribe
the source again. Music-heavy or very quiet audio produces poor transcripts; scoring then
relies more on loudness and scene cuts.
