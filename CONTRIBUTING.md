# Contributing

Thanks for helping. Bug reports, fixes, docs and focused features are welcome.

## Set up

Requirements: Python 3.13 (a uv-managed one, not the Microsoft Store build), [uv](https://docs.astral.sh/uv/), ffmpeg (`uv run cutpoint setup --only ffmpeg` gets the build CI tests with; 6.1 or newer works). A GPU is not needed for the
tests.

```powershell
git clone https://github.com/FerventOrange/cutpoint.git
cd cutpoint
uv sync --locked --no-group full --group ocr-test
```

This is the light environment CI runs: no torch. `--locked` fails if `uv.lock` is out of date,
and `--group ocr-test` adds CPU OCR for the slow discovery end-to-end test (leave it out if you
do not run that test). The dev tools (pytest with pytest-xdist and pytest-timeout, ruff,
pre-commit) are a default dependency group, so no flag is needed. Set `UV_NO_GROUP=full` to make
every `uv run` skip the `full` group too.

For work on events, vision or GPU code, install everything with a plain `uv sync`. It also
installs the `full` group (events and gpu extras: torch and CUDA, about 7 GB or more); with the
light setup, add `--extra events` when working on the events module only. See
[Optional extras](docs/getting-started.md#optional-extras).

## Check your change

```powershell
uv run --no-group full pytest
uvx ruff@0.17.1 check src tests scripts
uvx ruff@0.17.1 format --check src tests scripts
uvx pyright@1.1.414 --pythonpath .venv/bin/python   # blocking in CI; after uv sync; on Windows .venv/Scripts/python.exe
npx --yes @biomejs/biome@2.6.9 lint src/cutpoint/web   # blocking in CI
```

`uv run --no-group full pytest` is the full suite in the same environment as CI, without
torch (or set `UV_NO_GROUP=full`). A plain `uv run pytest` also syncs the `full` group.
Tests run in parallel by default (pytest-xdist, `-n auto --dist loadfile` in `pyproject.toml`:
one worker per CPU, each test file on one worker). Use `-n 0` to run serially, which you need for
`pdb` / `--pdb` and for readable output while debugging, or `-n 4` to cap the workers. Tests must
not share state: use `tmp_path`, `monkeypatch` and free ports, never a fixed path or port.
Each test has a time limit of 300 s (pytest-timeout, `timeout` in `pyproject.toml`). A test over it
fails with its name and where it was waiting, and the rest of the suite still reports. One that is
waiting on child processes it started (a hung ffmpeg) is failed 30 s early, at 270 s, with the
children's command lines, and the children are killed. A test that really needs longer takes
`@pytest.mark.timeout(600)`; a debugger run is not limited, and `--timeout=0` turns the limit off.
Both runs deselect only tests marked `hardware`. CI also syncs `--group ocr-test` (CPU OCR for
the slow discovery end-to-end test). For a
quicker local run, skip the slow and ffmpeg tests (about a third of the time):

```powershell
uv run pytest -m "not slow and not ffmpeg"
uv run pytest -m hardware
```

The second command runs the hardware tests (real GPU, such as the VAAPI encode), which CI lacks.
A `-m` on the command line replaces the default one. Markers (declared in `pyproject.toml`):

- `slow`: spawns real subprocesses or interpreters, or runs longer than about 2 s. Add
  `@pytest.mark.slow`.
- `ffmpeg`: runs real ffmpeg or ffprobe. Use `needs_ffmpeg` from `conftest` (it also skips
  without ffmpeg); otherwise add `@pytest.mark.ffmpeg`.
- `hardware`: needs GPU hardware that CI lacks.
- `script`: tests a development script in `scripts/` (in `tests/scripts/`, marked with
  `pytestmark`); `-m "not hardware and not script"` runs the product suite alone.

CI runs the same lint and format checks. Optionally install the hooks with
`uv run pre-commit install`; they run ruff on commit. Ruff settings (line length 100, rule set)
are in `pyproject.toml`.

CI runs the tests on Windows and Linux. A change must pass on both: a test of platform-specific
behaviour needs a skip marker with its reason. A job on Ubuntu's ffmpeg 6.1 (the minimum) runs the
`ffmpeg` tests; it is informational for now and does not block a merge.

When you change `src/cutpoint/web/*.js`, also run `npm ci && npm test` (Node 22 or newer; the
harness is in `tests/js`). Older Node, such as 20, is not supported, even where the suite passes.

## Writing tests

Add tests only for cases that deserve them: logic that is valuable and easy to get wrong. Tests
must not need models, a GPU or real footage; build small synthetic inputs instead. Tests that need
ffmpeg skip themselves when Cutpoint cannot find it (`CUTPOINT_FFMPEG`, the tested build, `PATH`, the WinGet folders).

- Test behaviour the pipeline (analyze -> clips -> assemble, mix -> director -> qa -> repair ->
  render, stitch) or an agent depends on: outputs, `--json` shapes, exit codes, file layout. Not
  internal structure.
- Every real bug gets one regression test naming the bug in its docstring. No variants.
- Always test data safety (never overwrite/delete user files, partial-file cleanup, backups,
  SDK/NDA guards). One test per guarantee.
- Test algorithm decisions (director, QA, crash, mix, stabilization) with small synthetic inputs;
  assert the decision, not exact floats.
- Don't test constants, dataclass defaults, one-line wrappers, log wording, or inputs
  argparse/config validation/our callers already reject.
- A test never asserts a known defect as the right result: mark it `xfail(strict=True)` with the
  issue id.
- One table-driven test per rule, at most 3-4 cases: valid, a typical invalid, the boundary that
  matters (more when there are several boundaries that matter).
- Mock only at process boundaries (ffmpeg, SDK, Ollama) and assert outcomes, not just that a mock
  was called.
- Before adding a test, check whether an existing test already covers the path; extend it instead.

## Commits and pull requests

- Branch from `main`; do not commit to `main` directly.
- Commit format: `<type>/<scope> : <description>`, for example
  `fix/clips : keep audio fade when extending` or `docs/readme : add quickstart`. Types used in
  this repository include `feat`, `fix`, `docs`, `chore`, `refactor`, `test`.
- Keep a pull request to one topic. Describe what changed and how you checked it.
- Update the docs in `docs/` when behaviour changes. Only document what the code does.
- `docs/commands.md` and `docs/reference.md`: lines stay under 400 characters and table cells under 300 (`tests/test_docs_size.py`): new behaviour is a new table row or a short bullet under Details.
- A user-facing change adds one fragment file to `changelog.d/`, never a line to `CHANGELOG.md`
  (two pull requests then never edit the same file). Name it `<issue or PR number>.<type>.md`
  with `<type>` one of `added`, `changed`, `fixed`, `removed` or `security`, for example
  `1975.fixed.md`. It holds one line
  in the style of `CHANGELOG.md`, without the leading `- `: the effect for the user, and the
  number as `(#1975)`. `python scripts/changelog.py --check` validates the fragments; a test does
  the same in CI. Lines already in `[Unreleased]` stay where they are.
- A pull request that changes scoring, ranking or footage detection reports its delta on the
  cross-category benchmark (`scripts/bench.py`, see [docs/workflows/benchmark.md](docs/workflows/benchmark.md)):
  the per-bucket deltas and the gate verdict against a baseline of the same edition.

## Code conventions

- Source videos are never modified; outputs go to the project folder.
- Import heavy optional dependencies lazily and mark the import (see existing `noqa: PLC0415`).
- AI Chat's English regexes (`src/cutpoint/assistant/intent.py`) are a frozen fallback: after a
  model answer they only switch flags on (they fill numbers only when the answer has none), and
  they get no new pattern; a message read wrong becomes a row in `scripts/intent_eval.py` and is
  fixed in the reader's prompt (`intent_reader.py`).
- Do not commit media files, model weights, caches or `config.json`.
- Never commit the Insta360 SDK or paste its output or documentation into issues, pull requests
  or docs. See [docs/insta360-sdk.md](docs/insta360-sdk.md).

Split a large file only in a move-only pull request: no behaviour change, one file at a time,
and only where merge conflicts or chains of fixes show a need. The test suite and the JS tests
pass unchanged, and the pull request holds only the move, with no fixes or features mixed in.

## Design principle

Cutpoint is a universal AI footage editor: the user gives it footage and nothing else. It
detects the kind of footage, the activity, the HUD layout and the moments, and scores from
that. Style, activity and vision settings are overrides, never prerequisites. What the user
asks for (funny moments, a length, a custom style from AI Chat or their agent) steers the
scoring for that project.

- The test for any change: does the user still have to say what the footage is?
- New features should detect, not ask. A setting is an override.
- Do not ship hand-made per-game or per-sport presets or rules. Layouts and profiles are
  discovered from the footage, or made by the user or their agent.

## Agent docs

`src/cutpoint/guide.md` is the CLI user guide for agents that run Cutpoint. It ships in the wheel
and is what `cutpoint guide` prints; the root `AGENTS.md` is the short file for contributors. The Claude Code skill,
`src/cutpoint/skill/SKILL.md`, is its short form: when a command, option or rule in the guide
changes, update the skill too. `tests/test_skill.py` checks that every command and option the
skill names exists.

## Releasing

1. Bump `version` in `pyproject.toml`. Run `python scripts/changelog.py`: it appends the
   `changelog.d/` fragments to `[Unreleased]` in `CHANGELOG.md` and deletes them. Then turn
   `## [Unreleased]` into the `## [X.Y.Z] - date` entry (add its compare link at the bottom) and
   put an empty `## [Unreleased]` above it.
2. Set `CUTPOINT_VERSION_DEFAULT` to the new version in `install.sh` and `install.ps1`.
3. Merge the pull request.
4. Create a GitHub release with tag `X.Y.Z` (no `v` prefix) and the CHANGELOG notes.

Asset-mirror releases (`ffmpeg-*`, `models-*`; they hold files for CI, Docker and `cutpoint
setup`, not Cutpoint versions) must never be marked Latest, because the install hints use
`releases/latest/download/...` and would 404. Create them with
`gh release create <tag> --latest=false ...` (in the web UI, untick "Set as the latest release").
Only the `X.Y.Z` releases above may be Latest.

Publishing an `X.Y.Z` release runs `.github/workflows/release.yml`, which builds the package, checks
that its version equals the tag, and publishes it to PyPI with Trusted Publishing.
Once PyPI has it, the workflow attaches `install.sh` and `install.ps1` with the release version
stamped in as the default, plus `SHA256SUMS`, to the release (#684; `scripts/stamp_installers.py`).

To test the release pipeline without releasing, run the Release workflow manually (Actions tab,
"Run workflow"). It builds `<pyproject version>.dev<run number>` and publishes it to TestPyPI
only, never to PyPI. It also stamps and checksums the installers and uploads them as an `installers`
workflow artifact only, not to a release. One-time setup first: add a pending trusted publisher on test.pypi.org for
project `cutpoint` (owner `FerventOrange`, repository `cutpoint`, workflow `release.yml`,
environment `testpypi`), and create a `testpypi` environment in the repository settings.

## Changing the ffmpeg build

`src/cutpoint/ffmpeg_build.py` pins one build per system. `cutpoint setup --only ffmpeg` installs it
for users, and CI installs it the same way and runs the tests with it. To change it:

1. Take a build from a place that keeps its files: gyan.dev's GitHub releases do, BtbN's daily
   builds are deleted. Mirror a BtbN build in a new `ffmpeg-<version>` release here, together with
   its complete source (ffmpeg, the build scripts and every library built in): it is GPL software.
2. Change its entry in `BUILDS`: `url`, `size`, `sha256`, and `version`, the word after
   `ffmpeg version` in the output of `ffmpeg -version`.
3. Nothing else pins it: the installers and the `Dockerfile` run `cutpoint setup --only ffmpeg`.
4. Check that CI passes, and that an NVIDIA, an AMD and a CPU export work where you can.

## The aesthetic head file

`cutpoint setup --only visual` downloads the LAION improved-aesthetic-predictor head
(`sac+logos+ava1-l14-linearMSE`, Apache-2.0) as a numpy `.npz`, pinned by `AESTHETIC_SIZE` and
`AESTHETIC_SHA256` in `src/cutpoint/events/setup.py`. The upstream file is a pickled `.pth`
(`torch.save` zip). To make the `.npz` again:

1. Read the `.pth` without torch, with a restricted unpickler that allows only
   `collections.OrderedDict` and torch's `_rebuild_tensor_v2` / `_rebuild_parameter`, and
   `torch.load(path, weights_only=True)` as well when torch is installed. Both must give the same
   float32 arrays (a few `layers.N.weight` / `layers.N.bias` tensors).
2. Save them with `np.savez(dst, **state_dict)`, keys and values unchanged, then load the `.npz`
   with `allow_pickle=False` and check every array is equal.
3. Pin the size and sha256 of that exact file. `np.savez` output differs byte for byte on every
   run (zip timestamps), so convert once, upload that file to the mirrors listed in
   `AESTHETIC_MIRRORS`, and pin its digest.

## Layout

See [docs/architecture.md](docs/architecture.md).
