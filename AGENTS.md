# Cutpoint: instructions for contributors

Cutpoint finds the best moments in long recordings, exports them as clips and assembles a
finished video. It is a Python 3.13 CLI (`src/cutpoint/`, entry point `cli.py`) with a loopback
browser workspace (`cutpoint ui`).

This file is for changing this repository's code. If you are an agent that only runs `cutpoint`
to edit video, read the user guide instead: run `cutpoint guide`, or open
[src/cutpoint/guide.md](src/cutpoint/guide.md).

## Read when needed

- [CONTRIBUTING.md](CONTRIBUTING.md): setup, tests, commits, changelog fragments, releasing. It
  is the source for everything below.
- [docs/architecture.md](docs/architecture.md): pipeline and what each module does.
- [docs/commands.md](docs/commands.md): every command and option.
- [docs/reference.md](docs/reference.md): the `--json` result envelope and the table of
  `warnings` codes ([json-output](docs/reference.md#json-output)).
- [src/cutpoint/guide.md](src/cutpoint/guide.md): the CLI user guide for agents that run
  Cutpoint. It ships in the wheel and is what `cutpoint guide` prints.
- [src/cutpoint/skill/SKILL.md](src/cutpoint/skill/SKILL.md): the Claude Code skill, the short
  form of the guide.

## Commands

Requirements: Python 3.13 (a uv-managed one), uv, ffmpeg. A GPU is not needed for the tests.

```powershell
uv sync --locked --no-group full --group ocr-test   # light setup as CI runs it, no torch
uv run --no-group full pytest            # full suite in CI's environment; parallel by default (-n auto)
uv sync                                  # everything, including torch (events, vision, GPU work)
uv run pytest -m "not slow and not ffmpeg"   # quicker local run
uv run pytest -n 0 path/to/test_file.py  # serial, needed for pdb
uvx ruff@0.17.1 check src tests scripts
uvx ruff@0.17.1 format --check src tests scripts
uvx pyright@1.1.414 --pythonpath .venv/bin/python   # blocking in CI; after uv sync; on Windows .venv/Scripts/python.exe
npx --yes @biomejs/biome@2.6.9 lint src/cutpoint/web   # blocking in CI
npm ci && npm test                       # when you change src/cutpoint/web/*.js (Node 22 or newer)
uv run python scripts/changelog.py --check   # validates changelog.d/ fragments
```

Line length is 100 (ruff settings are in `pyproject.toml`). Each test has a 300 s limit.

## Layout

- `src/cutpoint/`: the package. `cli.py` is the argparse entry point; each stage (`analyze`,
  `clips`, `assemble`, `edit`, ...) has its own module. See docs/architecture.md.
- `src/cutpoint/ui/` and `src/cutpoint/web/`: the browser workspace (FastAPI routes, static ES
  modules).
- `src/cutpoint/skill/`: the packaged `SKILL.md` and `cutpoint skill`.
- `src/cutpoint/guide.md`: the packaged user guide (`cutpoint guide`).
- `tests/`: pytest suite (`tests/js` for the web modules, `tests/scripts` for `scripts/`).
- `scripts/`: development scripts (benchmark, evals, changelog check), not shipped.
- `docs/`: user and contributor documentation. `changelog.d/`: one fragment per change.

## Conventions

- Design principle: Cutpoint is a universal AI footage editor, so the user gives it footage and
  nothing else. New features detect, not ask; a setting is an override. Do not ship hand-made
  per-game or per-sport presets or rules.
- Source videos are never modified; outputs go to the project folder.
- Import heavy optional dependencies lazily and mark the import (`# noqa: PLC0415`).
- AI Chat's English regexes (`src/cutpoint/assistant/intent.py`) are a frozen fallback and get no
  new pattern; fix a misread message in the reader's prompt (`intent_reader.py`).
- Tests: only for logic that is valuable and easy to get wrong; no models, GPU or real footage
  (build small synthetic inputs); use `tmp_path`, `monkeypatch` and free ports, never a fixed
  path or port. Every real bug gets one regression test naming the bug in its docstring. Mock
  only at process boundaries (ffmpeg, SDK, Ollama). See "Writing tests" in CONTRIBUTING.md.
- Mark tests `slow`, `ffmpeg`, `hardware` or `script` as CONTRIBUTING.md describes.
- When a command, option or rule in the guide changes, update `SKILL.md` too
  (`tests/test_skill.py` checks that the commands and options it names exist).
- A new `warnings` code gets a row in the table in docs/reference.md#warning-codes. Update the docs
  in `docs/` when behaviour changes, and document only what the code does.
- Branch from `main`. Commit format: `<type>/<scope> : <description>` (types: `feat`, `fix`,
  `docs`, `chore`, `refactor`, `test`). One topic per pull request.
- A user-facing change adds one fragment `changelog.d/<number>.<type>.md` (type `added`,
  `changed`, `fixed`, `removed` or `security`): one line, the effect for the user, ending
  `(#<number>)`. Never edit `CHANGELOG.md` by hand.
- A change to scoring, ranking or footage detection reports its delta on the benchmark
  (`scripts/bench.py`, docs/workflows/benchmark.md).

## Boundaries

- Never commit media files, model weights, caches or `config.json`.
- Never commit the Insta360 SDK or paste its output or documentation into issues, pull requests
  or docs (docs/insta360-sdk.md).
