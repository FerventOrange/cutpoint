"""Isolate every test from the real user data (CUTPOINT_HOME, env, LOCALAPPDATA)."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import json
import logging
import os
import subprocess
import sys
import time
import types
import warnings
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

# No test reaches the Hugging Face Hub: huggingface_hub reads these once, at its import, which
# must come after them (cutpoint imports it lazily; xdist workers inherit them).
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from cutpoint import (  # after the offline switches above
    analyze,
    cache,
    clips,
    config,
    ffmpeg_build,
    ffmpeg_utils,
    folders,
    movefile,
    paths,
    reset_state,
)
from cutpoint.errors import FFmpegNotFoundError
from cutpoint.ffmpeg_utils import MediaInfo, find_tool

# Fixtures moved out of test_analyze_steps, test_batch_size, test_event_candidates, test_planning
# and test_ui, registered here so no test module imports them from those files.
pytest_plugins = [
    "analyze_steps_helpers",
    "batch_size_helpers",
    "event_candidates_helpers",
    "export_helpers",
    "planning_helpers",
    "timeout_helpers",
    "ui_helpers",
    "_watchdog",
]


def pytest_configure(config: pytest.Config) -> None:
    # tests/scripts: the development scripts in scripts/; `-m "not script"` skips them
    config.addinivalue_line(
        "markers", "script: tests a development script in scripts/, not the product"
    )
    # tests/test_dialogue: tests of the text-model choice itself (:func:`no_text_model`)
    config.addinivalue_line(
        "markers", "text_model: the real dialogue.choose_backend (the test fakes the network)"
    )

    # Windows DLL load order (#215, see transcribe._load_torch_first): once a test has loaded the
    # transcription stack's CUDA/cuDNN DLLs (ctranslate2), the first `import torch` in that
    # process fails. A serial run happens to import torch early (test_assistant_lookfor); under
    # pytest-xdist each worker sees the files in another order, so import it first, in every
    # process that runs tests (not in the xdist controller). A lite install has no torch.
    serial_or_worker = hasattr(config, "workerinput") or not config.getoption("numprocesses", None)
    if sys.platform == "win32" and serial_or_worker and importlib.util.find_spec("torch"):
        try:
            import torch  # noqa: F401, PLC0415
        except (ImportError, OSError, RuntimeError) as err:  # as in transcribe._load_torch_first
            warnings.warn(
                f"importing torch up front failed: {err}", pytest.PytestWarning, stacklevel=1
            )


NO_MODELS = "tests must not load models: fake faster_whisper.WhisperModel at the boundary"
_real_models = False  # the running test is marked `hardware` (:func:`no_real_models`)


def _guard_whisper(module: types.ModuleType) -> None:
    """The real ``faster_whisper.WhisperModel`` fails the test (a ``pytest.fail``, which no
    ``except Exception`` of the product swallows) before it loads or downloads a model."""
    cls = module.WhisperModel
    real = cls.__init__
    if getattr(real, "_no_models", False):
        return

    def init(self, *args, **kwargs):
        if not _real_models:
            pytest.fail(f"{NO_MODELS} (WhisperModel{args!r})", pytrace=True)
        real(self, *args, **kwargs)

    init._no_models = True  # type: ignore[attr-defined]
    cls.__init__ = init


class _WhisperGuardFinder(importlib.abc.MetaPathFinder):
    """Guards the real ``faster_whisper`` when it is imported, not before: conftest does not
    import it (ctranslate2, av), and a test's fake module in ``sys.modules`` is left alone."""

    def find_spec(self, name, path=None, target=None):
        if name != "faster_whisper":
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        run = loader.exec_module

        def exec_module(module: types.ModuleType) -> None:
            run(module)
            _guard_whisper(module)

        loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


def _install_model_guard() -> None:
    real = sys.modules.get("faster_whisper")
    if real is not None and hasattr(real, "WhisperModel"):
        _guard_whisper(real)
    if not any(isinstance(f, _WhisperGuardFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _WhisperGuardFinder())


_install_model_guard()


@pytest.fixture(autouse=True)
def no_real_models(request: pytest.FixtureRequest):
    """A real Whisper model fails the test with :data:`NO_MODELS`, unless it is marked
    ``hardware`` (the Hub stays off: ``HF_HUB_OFFLINE`` above)."""
    global _real_models
    _real_models = request.node.get_closest_marker("hardware") is not None
    yield
    _real_models = False


NO_TEXT_MODEL = "no text model is available (AI Chat model or a local Ollama)"


@pytest.fixture(autouse=True)
def no_text_model(request: pytest.FixtureRequest):
    """No test reaches a real text model through the dialogue or ads steps (#1862): the
    backend choice (:func:`cutpoint.events.dialogue.choose_backend`) answers as on a machine
    without one, with :data:`NO_TEXT_MODEL`, whatever the host runs (an Ollama, a configured
    AI Chat model). A test with a fake backend patches ``choose_backend`` over this one; a test
    of the choice itself is marked ``text_model`` and fakes the network.

    It patches through a context of its own, as ``no_host_probes`` does (#1607)."""
    if request.node.get_closest_marker("text_model") is not None:
        yield
        return
    from cutpoint.events import dialogue  # noqa: PLC0415

    def no_model(*_args, **_kwargs) -> dialogue.Choice:
        return dialogue.Choice(reason=NO_TEXT_MODEL)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(dialogue, "choose_backend", no_model)
        yield


def _resolve_ffmpeg() -> dict[str, str]:
    """ffmpeg and ffprobe as Cutpoint finds them, resolved once before ``isolated_env`` clears
    ``CUTPOINT_*`` and moves ``LOCALAPPDATA``; empty when either is missing."""
    try:
        return {name: find_tool(name) for name in ("ffmpeg", "ffprobe")}
    except FFmpegNotFoundError:
        return {}


_FFMPEG = _resolve_ffmpeg()


def _same_file(found: str | None, exe: str) -> bool:
    """Whether ``found`` is ``exe`` (Windows: ``ffmpeg.EXE`` from PATHEXT is ``ffmpeg.exe``)."""
    return found is not None and os.path.normcase(found) == os.path.normcase(exe)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path):
    """Point CUTPOINT_HOME and every platform default at ``tmp_path``; yields the home.

    It patches through a context of its own, not the test's ``monkeypatch``: a test that calls
    ``monkeypatch.undo()`` must not drop the isolation (#1607)."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        yield from _isolate(tmp_path, monkeypatch)


def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in list(os.environ):
        if name.startswith("CUTPOINT_"):
            monkeypatch.delenv(name)
    # ffmpeg found off PATH (CUTPOINT_FFMPEG, the tested build of `cutpoint setup`, WinGet
    # folders) stays found once those are cleared, also by tests that run plain `ffmpeg`.
    for name, exe in _FFMPEG.items():
        if not _same_file(ffmpeg_utils._on_path(name), exe):
            monkeypatch.setenv("PATH", str(Path(exe).parent), prepend=os.pathsep)
        if not _same_file(ffmpeg_utils._on_path(name), exe):  # a CUTPOINT_FFMPEG named otherwise
            monkeypatch.setenv(f"CUTPOINT_{name.upper()}", exe)
    # no warning about the developer's own ffmpeg in a test of a command's output
    monkeypatch.setattr(ffmpeg_build, "arm", lambda: None)
    # A user's TORCH_HOME would point paths.detector_weights() at their real checkpoint. The
    # setenv records its value (or its absence), so a TORCH_HOME apply_torch_home sets during
    # the test is undone too.
    monkeypatch.setenv("TORCH_HOME", "")
    monkeypatch.delenv("TORCH_HOME")
    # A user's OLLAMA_HOST would move backends.ollama_url() (and the VLM cache key) off the
    # default; setenv first, as for TORCH_HOME, so one a test sets is undone too.
    monkeypatch.setenv("OLLAMA_HOST", "")
    monkeypatch.delenv("OLLAMA_HOST")
    home = tmp_path / "home"
    monkeypatch.setenv("CUTPOINT_HOME", str(home))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "profile"))
    monkeypatch.setenv("HOME", str(tmp_path / "profile"))
    monkeypatch.setattr(config, "_drive_remote", lambda d: None)  # no real mapped drives
    reset_state()
    assert paths.home() == home, "isolation failed: CUTPOINT_HOME not honoured"
    yield home
    reset_state()


class _NoNvidiaSmi:
    """Stands in for ``subprocess`` inside the modules that probe the GPU: an ``nvidia-smi``
    command fails as if the tool were missing; every other command goes to the real
    ``subprocess.run``, looked up at call time so tests that patch it still work."""

    def __getattr__(self, name: str):
        return getattr(subprocess, name)

    @staticmethod
    def run(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and cmd and Path(str(cmd[0])).stem == "nvidia-smi":
            raise FileNotFoundError("nvidia-smi")
        return subprocess.run(cmd, *args, **kwargs)


@pytest.fixture(autouse=True)
def one_export_worker(isolated_env: Path):
    """One export worker in every test, whatever the host's encoder.

    Auto (:func:`cutpoint.clips.parallel_workers`) probes the encoder with a real ffmpeg
    encode and picks two workers on a GPU (NVENC); tests that record the fake encoder's calls
    in order would then see them in any order. A test of two workers, or of the choice itself,
    sets or deletes ``CUTPOINT_EXPORT_WORKERS`` itself.

    It runs after ``isolated_env`` (which drops every CUTPOINT_ variable) and patches through
    a context of its own, as that does (#1607)."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("CUTPOINT_EXPORT_WORKERS", "1")
        yield


@pytest.fixture(autouse=True)
def no_host_probes():
    """Keep the host out of the tests: no ``nvidia-smi`` spawn (the GPU probes see no GPU) and no
    gcc/ld/ldconfig run by ``ctypes.util.find_library`` (keyring's macOS backend calls it on
    import), and no read of the host's free RAM (the memory guard is off, as on an unknown
    platform), and no ``/api/ps`` probe of the context Ollama has the vision model loaded with
    (it asks for the context it needs, #732). A test of a probe patches ``subprocess.run`` or the
    probe itself, as before.

    It patches through a context of its own, not the test's ``monkeypatch``: a test that calls
    ``monkeypatch.undo()`` must not drop the stubs (#1607)."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        _stub_host_probes(monkeypatch)
        yield


def _stub_host_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes.util  # noqa: PLC0415

    from cutpoint import memguard  # noqa: PLC0415

    monkeypatch.setattr(memguard, "ram_free", lambda: None)
    monkeypatch.setattr(memguard, "ollama_context", lambda url, model: None)

    monkeypatch.setattr(memguard, "subprocess", _NoNvidiaSmi())  # every nvidia-smi query
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: None)
    # no footage question to a vision model the host runs (#898): the detection of unsure
    # footage stays as the frames decide it; tests of the question put the client back
    from cutpoint import category  # noqa: PLC0415

    monkeypatch.setattr(category.FootageVision, "client", lambda self: None)
    # no intent request before a chat turn the UI starts (#1167): a scripted provider answers
    # the turn only; tests of the reader give a turn its reader or put reader_for back
    from cutpoint.assistant import intent_reader  # noqa: PLC0415

    monkeypatch.setattr(intent_reader, "reader_for", lambda provider: None)


@pytest.fixture
def mem(monkeypatch):
    """The memory guard's view (#109): free RAM and VRAM in GB (``vram`` None: no GPU known),
    and the calls of free_models / unload_ollama; ``after`` is the RAM free once they ran."""
    from cutpoint import analyze, memguard  # noqa: PLC0415
    from cutpoint.events import common  # noqa: PLC0415

    gb = memguard.GIB
    state = SimpleNamespace(ram=64.0, vram=None, after=None, freed=0, unloaded=0)

    def free_models() -> None:
        state.freed += 1

    def unload_ollama(url: str | None = None) -> list[str]:
        state.unloaded += 1
        if state.after is not None:
            state.ram = state.after
        return []

    monkeypatch.setattr(memguard, "ram_free", lambda: None if state.ram is None else state.ram * gb)
    monkeypatch.setattr(
        memguard, "vram_free", lambda: None if state.vram is None else state.vram * gb
    )
    monkeypatch.setattr(analyze, "free_models", free_models)
    monkeypatch.setattr(common, "unload_ollama", unload_ollama)
    return state


@pytest.fixture
def home(isolated_env: Path) -> Path:
    return isolated_env


def patch_ui(monkeypatch: pytest.MonkeyPatch, name: str, value) -> None:
    """Patch `cutpoint.ui.<name>` in every `cutpoint.ui` module that holds the same object.

    `cutpoint.ui` may be a facade over submodules: patching the facade alone would not reach the
    submodule that reads `name`. Every loaded module of `cutpoint.ui` (the module itself and
    `cutpoint.ui.*`) whose `name` is the facade's object is patched; undone at teardown.
    """
    import cutpoint.ui as facade  # noqa: PLC0415

    missing = object()
    old = getattr(facade, name, missing)
    if old is missing:
        raise AssertionError(f"patch_ui: cutpoint.ui has no {name!r}")
    patched = 0
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not (mod_name == "cutpoint.ui" or mod_name.startswith("cutpoint.ui.")):
            continue
        if getattr(mod, name, missing) is old:
            monkeypatch.setattr(mod, name, value)
            patched += 1
    if not patched:
        raise AssertionError(f"patch_ui: no cutpoint.ui module holds {name!r}")


@pytest.fixture
def no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """No real key variable, keyring, remembered key or cached model list reaches a test.

    Opt in by name or with ``pytestmark = pytest.mark.usefixtures("no_keys")``.
    """
    from assistant_helpers import NoRing  # noqa: PLC0415
    from cutpoint.assistant import keys, providers  # noqa: PLC0415

    for name in keys.ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(keys, "_keyring", NoRing)
    monkeypatch.setattr(keys, "_SEEN", set())
    monkeypatch.setattr(keys, "_CAPTURED", {})
    monkeypatch.setattr(providers, "_MODELS", {})


@pytest.fixture
def ui_client() -> Iterator:
    """A ``cutpoint ui`` app on port 8765 and a ``TestClient`` with its token header.

    ``with`` runs the app's shutdown (jobs.shutdown kills any job still running). A test file
    that needs stubs in place before the app exists builds its own ``client`` on this one,
    listing the stub fixtures first.
    """
    from fastapi.testclient import TestClient  # noqa: PLC0415

    from cutpoint import ui  # noqa: PLC0415

    port = 8765
    app = ui.create_app(port)
    with TestClient(app, base_url=f"http://127.0.0.1:{port}") as c:
        c.headers["X-Cutpoint-Token"] = app.state.token
        yield c


def stamp_manifest(folder: Path) -> None:
    """Write ``folder``'s hand-made manifest.json again as Cutpoint does, with the size and
    time of each listed file and its own (:func:`cutpoint.folders.save_manifest`): from then
    on those files are Cutpoint's, which a swap may replace."""
    path = folder / "manifest.json"
    folders.save_manifest(folder, json.loads(path.read_text(encoding="utf-8")))


def on_moves(monkeypatch: pytest.MonkeyPatch, before: Callable[[Path, Path], None]) -> None:
    """Call ``before(src, dst)`` ahead of each move of a file: ``Path.replace`` and the
    rename of :func:`cutpoint.movefile.move_new` (inside its retries, as a lock is)."""
    real_replace, real_rename = Path.replace, movefile._rename_new

    def replace(self: Path, target: str | os.PathLike[str]) -> Path:
        before(self, Path(target))
        return real_replace(self, target)

    def rename(src: Path, dst: Path) -> None:
        before(Path(src), Path(dst))
        real_rename(src, dst)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(movefile, "_rename_new", rename)


def write(path: Path, text: str | bytes = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def transcribed_both(path: Path) -> Path:
    """``path`` with a cached detected-language ("hello") and German ("hallo") transcript
    (#371), each one segment at 101.0-101.4 s."""
    write(path)
    for name, word in (("transcript-small.json", "hello"), ("transcript-small-de.json", "hallo")):
        segment = {
            "start": 101.0,
            "end": 101.4,
            "text": word,
            "words": [{"start": 101.0, "end": 101.4, "word": word}],
        }
        cache.save_json(cache.source_dir(path) / name, [segment])
    return path


# Invented activity profiles: Cutpoint ships only ``base`` and ``generic``, so the tests put
# these into the isolated user library (add_profile) or use them directly.
SLED = {  # every feature: lift captions, a replaced floor entry, its own wording
    "name": "glacier-sled",
    "description": "An invented test activity: sledding on a glacier.",
    "detect": ["a first-person view of a sled on a glacier"],
    "incident": {
        "pos": ["a sled tipped over on the ice", "a blurry spinning view of ice"],
        "neg": ["a sled gliding on smooth ice"],
        "words": {"tipped the sled": 1.0, "ice in my face": 0.8},
    },
    "highlight": {"pos": ["a wide glacier under a blue sky"], "neg": ["sled runners close up"]},
    "lift": {"pos": ["riding a cable car above a glacier"], "neg": ["sledding down the ice"]},
    "low_info": ["a flat white image"],
    "exclude_base": ["a dark blurry image"],
    "vl": {"video": "sledding", "gear": "sled rope"},
    "vlm": {
        "video": "first-person glacier sledding video",
        "edit": "sledding highlight edit",
        "rate_edit": "sledding highlight edit",
        "tags": {"transit": "on a cable car"},
    },
}
HOP = {  # captions only: the floor's wording, no lifts
    "name": "puddle-hop",
    "description": "An invented test activity: hopping over puddles.",
    "detect": ["a first-person view of jumping over a puddle"],
    "incident": {
        "pos": ["a boot splashing into a puddle"],
        "neg": ["walking on a dry path"],
        "words": {"soaked my boot": 0.9},
    },
    "highlight": {"pos": ["a person in mid-air over a puddle"], "neg": []},
    "low_info": ["a close-up of wet pavement"],
}


def add_profile(raw: dict, name: str | None = None) -> dict:
    """Write ``raw`` into the user's profile library (as ``name``, default its own); returns
    the library profile."""
    from cutpoint import activity  # noqa: PLC0415

    name = name or raw["name"]
    path = write(paths.profiles_dir() / f"{name}.json", json.dumps({**raw, "name": name}))
    activity._FILES.pop(str(path), None)
    return activity.library()[name]


@pytest.fixture
def pinned_prior(monkeypatch: pytest.MonkeyPatch) -> dict[tuple[str, str], float]:
    """The vision rating prior (``vision.RATING_PRIOR``, #909, #948) fixed at 3.2 (frames) and
    5.1 (speech) in every style group, so a test's hand-computed centres hold when the shipped
    prior is re-fitted."""
    from cutpoint import vision  # noqa: PLC0415

    for group in vision.PRIOR_GROUPS:
        monkeypatch.setitem(vision.RATING_PRIOR, (group, "frames"), 3.2)
        monkeypatch.setitem(vision.RATING_PRIOR, (group, "speech"), 5.1)
    return vision.RATING_PRIOR


def set_config(home: Path, **data) -> None:
    """Write ``config.json`` under ``home`` and drop the cached copy."""
    write(home / "config.json", json.dumps(data))
    config.get_config.cache_clear()


def remap(home: Path, monkeypatch: pytest.MonkeyPatch, old, new, exclude=()) -> None:
    """``source_remap`` from ``old`` to ``new``; paths compare as plain spellings, on any OS.

    It also replaces ``config._prefix_forms``, so on a POSIX host a Windows-recorded prefix
    (``D:\\Gone``) never matches. A test that needs one uses ``set_config(home, source_remap=...)``.
    """
    data = {"source_remap": {str(old): str(new)}}
    if exclude:
        data["source_remap_exclude"] = list(exclude)
    set_config(home, **data)
    monkeypatch.setattr(config, "_prefix_forms", lambda p: (config.norm_path(p),))


def load_script(name: str):
    """The development script ``scripts/<name>.py`` as a module (loaded once; the scripts are
    not part of the package). Its tests are marked ``script``."""
    import importlib.util  # noqa: PLC0415

    key = f"cutpoint_script_{name}"
    if key not in sys.modules:
        path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(key, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module  # dataclasses look their module up by name
        spec.loader.exec_module(module)
    return sys.modules[key]


def media_info(path: Path = Path("v.mp4"), duration: float = 100.0, **over) -> MediaInfo:
    """A 1920x1080, 30 fps, H.264 + AAC 48 kHz stereo probe result; ``over`` replaces fields."""
    fields = {
        "path": path, "duration": duration, "vduration": duration, "width": 1920, "height": 1080,
        "fps": Fraction(30), "pix_fmt": "yuv420p", "vcodec": "h264", "audio_streams": 1,
        "acodec": "aac", "sample_rate": 48000, "channels": 2,
    }  # fmt: skip
    return MediaInfo(**(fields | over))


def ffmpeg_found() -> bool:
    """True when ffmpeg and ffprobe resolve as Cutpoint finds them (PATH, ``CUTPOINT_FFMPEG``,
    the WinGet folders), not only on ``PATH``."""
    return bool(_FFMPEG)


_skip_without_ffmpeg = pytest.mark.skipif(not ffmpeg_found(), reason="ffmpeg not found")


def needs_ffmpeg(test):
    """Skip without ffmpeg/ffprobe, and mark the test ``ffmpeg`` (it runs the real tools)."""
    return pytest.mark.ffmpeg(_skip_without_ffmpeg(test))


KEYS = {"ok", "command", "schema", "project", "outputs", "warnings", "error"}


def envelope(out: str) -> dict:
    """``out`` must be exactly one JSON object (and a newline)."""
    doc, end = json.JSONDecoder().raw_decode(out)
    assert out[end:] == "\n"
    assert isinstance(doc, dict) and set(doc) == KEYS
    assert doc["schema"] == 1 and isinstance(doc["ok"], bool)
    assert isinstance(doc["command"], str) and isinstance(doc["outputs"], dict)
    assert isinstance(doc["warnings"], list)
    assert doc["project"] is None or isinstance(doc["project"], str)
    if doc["ok"]:
        assert doc["error"] is None
    else:
        assert set(doc["error"]) == {"code", "message"}
    return doc


def run_json(capsys, argv: list[str]) -> tuple[int, dict]:
    """Run ``cutpoint <argv> --json``: exit code and the one envelope on stdout."""
    from cutpoint import cli  # noqa: PLC0415

    code = cli.main([*argv, "--json"])
    return code, envelope(capsys.readouterr().out)


def warning_codes(doc_or_warnings: dict | list[dict]) -> list[str]:
    """The ``code`` of each warning in an envelope (or in its ``warnings`` list)."""
    warnings = doc_or_warnings["warnings"] if isinstance(doc_or_warnings, dict) else doc_or_warnings
    return [w["code"] for w in warnings]


def link_file(link: Path, target: Path) -> None:
    """Make ``link`` a file symlink to ``target`` (skip where files cannot be linked)."""
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create a file symlink here")


def link_dir(link: Path, target: Path) -> None:
    """Make ``link`` a directory link to ``target``: a symlink, or a junction on Windows."""
    try:
        link.symlink_to(target, target_is_directory=True)
        return
    except (OSError, NotImplementedError):
        if sys.platform != "win32":
            pytest.skip("cannot create a directory symlink here")
    done = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, check=False
    )
    if done.returncode != 0:
        pytest.skip("cannot create a symlink or junction here")


def hard_link(link: Path, target: Path) -> None:
    try:
        os.link(target, link)
    except (OSError, NotImplementedError, AttributeError) as err:
        pytest.skip(f"hard links are not supported here: {err}")


def messages(caplog: pytest.LogCaptureFixture, level: str = "WARNING", logger=None) -> list[str]:
    """Messages logged at exactly ``level`` (optionally only by logger name ``logger``)."""
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelname == level and (logger is None or r.name == logger)
    ]


def warned_about(caplog: pytest.LogCaptureFixture, text: str) -> list[str]:
    """Messages logged at WARNING or above that contain ``text``."""
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING and text in r.getMessage()
    ]


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Opt-in: ``time.sleep`` records its argument instead of waiting; returns the list."""
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", slept.append)
    return slept


@pytest.fixture
def windows(monkeypatch: pytest.MonkeyPatch):
    """Returns ``set(flag)``, which makes ``clips._WINDOWS`` report Windows (or not)."""
    return lambda flag=True: monkeypatch.setattr(clips, "_WINDOWS", flag)


@pytest.fixture
def moved(home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A 360 clip recorded under ``old/`` whose footage now lives in ``new/`` (``source_remap``)."""
    from pano_helpers import INSV, LRV, x3clip  # noqa: PLC0415

    old, new = tmp_path / "old", tmp_path / "new"
    for name in (*INSV, LRV):
        write(new / name)  # the old folder is gone; no stitched file anywhere
    remap(home, monkeypatch, old, new)
    return x3clip(lrv=str(old / LRV), insv=[str(old / n) for n in INSV]), old, new


VIDEO_SEGMENTS = [
    {
        "start": 3.0,
        "end": 4.5,
        "text": " ha ha that was great",
        "words": [
            {"start": 3.0, "end": 3.3, "word": " ha"},
            {"start": 3.3, "end": 3.6, "word": " ha"},
            {"start": 3.6, "end": 3.9, "word": " that"},
            {"start": 3.9, "end": 4.1, "word": " was"},
            {"start": 4.1, "end": 4.5, "word": " great"},
        ],
    }
]


class StubTranscriber:
    """No whisper: every source "says" VIDEO_SEGMENTS."""

    model_name, device = "stub", "cpu"

    def __init__(self, language: str | None = None, **_kw) -> None:
        self.language = language

    def transcribe(self, _wav: Path) -> list[dict]:
        return VIDEO_SEGMENTS

    def close(self) -> None:
        pass


@pytest.fixture
def video(home, tmp_path, monkeypatch) -> Path:
    """A 10 s 160x120 video, quiet with two loud bursts; the transcriber stubbed.

    Does not skip by itself: tests using it need ``@needs_ffmpeg``.
    """
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setattr(analyze, "Transcriber", StubTranscriber)
    out = tmp_path / "videos" / "clip.mp4"
    out.parent.mkdir()
    loud = "volume=enable='between(t,2,4.5)+between(t,7,8.5)':volume=30"
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
         "testsrc=size=160x120:rate=10:duration=10", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=48000:duration=10", "-af", f"volume=0.02,{loud}",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)],
        check=True,
    )  # fmt: skip
    return out


@pytest.fixture
def case_insensitive(monkeypatch):
    """Call with a folder to make it case-insensitive: ``config.folds_case`` is True for it,
    and ``Path.exists`` / ``is_file`` / ``is_symlink`` / ``replace`` find a name there in
    another case (``replace`` onto a name in another case replaces that file)."""
    folders: set[Path] = set()
    real_folds = config.folds_case
    real = {n: getattr(Path, n) for n in ("exists", "is_file", "is_symlink", "replace")}

    def actual(p: Path) -> Path:
        p = Path(p)
        if p.parent.absolute() in folders and not os.path.lexists(p) and p.parent.is_dir():
            for entry in p.parent.iterdir():
                if entry.name.lower() == p.name.lower():
                    return entry
        return p

    def replace(self: Path, target: str | os.PathLike[str]) -> Path:
        target = Path(target)
        if (variant := actual(target)) != target:
            variant.unlink()
        return real["replace"](actual(self), target)

    for name in ("exists", "is_file", "is_symlink"):
        monkeypatch.setattr(
            Path, name, lambda self, *a, _f=real[name], **k: _f(actual(self), *a, **k)
        )
    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(
        config,
        "folds_case",
        lambda f: Path(f).absolute() in folders or real_folds(f),
    )
    return lambda folder: folders.add(Path(folder).absolute())
