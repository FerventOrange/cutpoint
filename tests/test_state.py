"""Tests for cutpoint.state / cutpoint.reset_state and call-time settings."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import os
import pkgutil
import sys
from collections import deque
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import requests

import cutpoint
from conftest import write
from cutpoint import (
    backends,
    config,
    encode,
    features,
    ffmpeg_build,
    ffmpeg_utils,
    reset_state,
    stage,
    state,
    styles,
    vision,
)
from cutpoint.errors import FFmpegError
from cutpoint.events import common

# Import every module so the registry is complete (``__main__`` modules run the CLI).
for _mod in pkgutil.walk_packages(cutpoint.__path__, "cutpoint."):
    if not _mod.name.endswith("__main__"):
        importlib.import_module(_mod.name)


def _module_state() -> dict[str, object]:
    """Module-level state of every imported Cutpoint module, by ``module.name``: the containers
    (set, dict, list, deque) that are empty now, on import (a filled one is a constant table),
    and the globals a function of the module rebinds (``global NAME``: flags, handles)."""
    found: dict[str, object] = {}
    for mod in list(sys.modules.values()):
        if mod is None or not mod.__name__.startswith("cutpoint"):
            continue
        for name, obj in list(vars(mod).items()):
            if isinstance(obj, set | dict | list | deque) and not obj:
                found[f"{mod.__name__}.{name}"] = obj
        try:
            tree = ast.parse(inspect.getsource(mod))
        except (OSError, TypeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Global):
                for name in node.names:
                    found[f"{mod.__name__}.{name}"] = getattr(mod, name, None)
    return found


# Taken on import, before a test fills anything.
MODULE_STATE = _module_state()


def _fill_find_tool(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    mp.setenv("CUTPOINT_FFMPEG", str(write(tmp / "ffmpeg.exe")))
    ffmpeg_utils.find_tool("ffmpeg")


def _fill_ffmpeg_version(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    ffmpeg_build.version_of(str(tmp / "missing"))


def _fill_encoder(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    def fail(*a, **k):
        raise FFmpegError("no GPU encoder")

    mp.setattr(ffmpeg_utils, "run", fail)
    ffmpeg_utils.video_encoder()  # fills encoder_error (the probes) and video_encoder


def _fill_decoder(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    def fail(*a, **k):
        raise FFmpegError("no GPU decoder")

    mp.setattr(ffmpeg_utils, "run", fail)
    # a candidate whatever GPU (or none, on CI) this machine has, so the probe cache is filled
    mp.setattr(ffmpeg_utils, "decoder_candidates", lambda: [ffmpeg_utils.HwDecoder("cuda")])
    ffmpeg_utils.gpu_decoder()  # fills decoder_error (the probes) and gpu_decoder


def _fill_soxr(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    mp.setattr(ffmpeg_utils, "run", lambda *a, **k: "")
    ffmpeg_utils.has_soxr()


def _fill_filters(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    mp.setattr(ffmpeg_utils, "run", lambda *a, **k: "")
    ffmpeg_utils.ffmpeg_filters()


def _fill_script_option(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    mp.setattr(ffmpeg_utils, "run", lambda *a, **k: "")
    ffmpeg_utils._script_option()


def _fill_key_frame(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    mp.setattr(ffmpeg_utils, "ffprobe_json", lambda *a, **k: {"packets": []})
    ffmpeg_utils._key_frame(tmp / "v.ts", (0, 0, 0), 1.4, 5.0, 0.001)


def _fill_grid_anchor(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    mp.setattr(ffmpeg_utils, "ffprobe_json", lambda *a, **k: {"packets": []})
    ffmpeg_utils._grid_anchor(tmp / "v.mkv", (0, 0, 0), 1.4, 3000, 50, Fraction(1, 1000))


def _fill_picture_lead(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    mp.setattr(ffmpeg_utils, "first_frame_time", lambda *a, **k: 1.9)
    ffmpeg_utils._picture_lead(tmp / "v.ts", (0, 0, 0), 1.4, False)


def _fill_empty_sound_fails(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    mp.setattr(ffmpeg_utils, "run", lambda *a, **k: "")
    encode._empty_sound_fails()


def _fill_hstack_check(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    from cutpoint.pano import render  # noqa: PLC0415

    mp.setattr(render, "run", lambda *a, **k: "")
    render.hstack_cuts_last_frame()


def _fill_aesthetic(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    from cutpoint.events import visual  # noqa: PLC0415

    mp.setattr(visual, "_AESTHETIC_DIMS", (2, 1))
    head = tmp / "head.npz"
    np.savez(
        head, **{"l.0.weight": np.ones((1, 2), np.float32), "l.0.bias": np.ones(1, np.float32)}
    )
    visual._aesthetic_layers(head)


def _fill_torch_home(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    from cutpoint.events import paths as epaths  # noqa: PLC0415

    mp.delenv("TORCH_HOME", raising=False)
    epaths.apply_torch_home()


# conftest stubs config._drive_remote per test; keep the real cached function to fill.
_REAL_DRIVE_REMOTE = config._drive_remote


def _fill_checked(tmp: Path, mp: pytest.MonkeyPatch) -> None:
    f = tmp / "private.json"
    f.write_text("{}", encoding="utf-8")
    importlib.import_module("cutpoint.assistant.cliproxy")._checked_private(f)


# How to put one item into each registered lru/functools cache.

CACHE_FILLERS: dict[str, Callable[[Path, pytest.MonkeyPatch], None]] = {
    "cutpoint.config.get_config": lambda t, m: config.get_config(),
    "cutpoint.config._prefix_forms": lambda t, m: config._prefix_forms(str(t)),
    "cutpoint.config._drive_remote": lambda t, m: _REAL_DRIVE_REMOTE("Z:"),
    "cutpoint.stage._stage_index": lambda t, m: stage._stage_index(),
    "cutpoint.stage.staged_path": lambda t, m: stage.staged_path("-"),
    "cutpoint.ffmpeg_build.version_of": _fill_ffmpeg_version,
    "cutpoint.ffmpeg_utils.find_tool": _fill_find_tool,
    "cutpoint.ffmpeg_utils._probe_stamp": lambda t, m: (
        _fill_find_tool(t, m),
        ffmpeg_utils._probe_stamp(""),
    ),
    "cutpoint.ffmpeg_utils.encoder_error": _fill_encoder,
    "cutpoint.ffmpeg_utils.decoder_error": _fill_decoder,
    "cutpoint.ffmpeg_utils.gpu_decoder": _fill_decoder,
    "cutpoint.ffmpeg_utils.has_soxr": _fill_soxr,
    "cutpoint.ffmpeg_utils.ffmpeg_filters": _fill_filters,
    "cutpoint.ffmpeg_utils._script_option": _fill_script_option,
    "cutpoint.encode._empty_sound_fails": _fill_empty_sound_fails,
    "cutpoint.ffmpeg_utils._key_frame": _fill_key_frame,
    "cutpoint.ffmpeg_utils._grid_anchor": _fill_grid_anchor,
    "cutpoint.ffmpeg_utils._picture_lead": _fill_picture_lead,
    "cutpoint.pano.render.hstack_cuts_last_frame": _fill_hstack_check,
    "cutpoint.events.visual._aesthetic_layers": _fill_aesthetic,
    "cutpoint.events.paths._TORCH_HOME_SET": _fill_torch_home,
    "cutpoint.features.installed_extras": lambda t, m: features.installed_extras(),
    "cutpoint.styles._warn_reserved": lambda t, m: styles._warn_reserved("auto.json"),
    "cutpoint.events.feed_parser._find_tag": lambda t, m: importlib.import_module(
        "cutpoint.events.feed_parser"
    )._find_tag("MARIGOLD", "MARIGLD"),
    "cutpoint.activity.default_prompts": lambda t, m: importlib.import_module(
        "cutpoint.activity"
    ).default_prompts(),
    "cutpoint.activity.vocabulary": lambda t, m: importlib.import_module(
        "cutpoint.activity"
    ).vocabulary(),
    "cutpoint.pano.candidates.code_id": lambda t, m: importlib.import_module(
        "cutpoint.pano.candidates"
    ).code_id(),
    "cutpoint.ffmpeg_utils._PROBE_FILE_BUSY": lambda t, m: m.setattr(
        ffmpeg_utils, "_PROBE_FILE_BUSY", True
    ),
    "cutpoint.transcribe._cpu_notice_logged": lambda t, m: m.setattr(
        importlib.import_module("cutpoint.transcribe"), "_cpu_notice_logged", True
    ),
    "cutpoint.assistant.cliproxy._CHECKED": _fill_checked,
    "cutpoint.assistant.cliproxy._session_cache": lambda t, m: m.setattr(
        importlib.import_module("cutpoint.assistant.cliproxy"),
        "_session_cache",
        requests.Session(),
    ),
    "cutpoint.assistant.context._transcript_rows": lambda t, m: importlib.import_module(
        "cutpoint.assistant.context"
    )._transcript_rows("# a.mp4"),
    "cutpoint.assistant.context._source_lines": lambda t, m: importlib.import_module(
        "cutpoint.assistant.context"
    )._source_lines("# a.mp4\n", "a.mp4"),
    "cutpoint.assistant.intent._set_aside": lambda t, m: importlib.import_module(
        "cutpoint.assistant.intent"
    )._set_aside("cut 2 minutes"),
    "cutpoint.assistant.intent.names_part": lambda t, m: importlib.import_module(
        "cutpoint.assistant.intent"
    ).names_part("trim the first 5 minutes"),
    "cutpoint.assistant.intent._first_negator_end": lambda t, m: importlib.import_module(
        "cutpoint.assistant.intent"
    )._first_negator_end("don't trim 30 s"),
    "cutpoint.assistant.intent._removes_edge": lambda t, m: importlib.import_module(
        "cutpoint.assistant.intent"
    )._removes_edge("remove the first 5 minutes"),
}


def _fill(name: str, tmp: Path, mp: pytest.MonkeyPatch) -> None:
    if name in CACHE_FILLERS:
        CACHE_FILLERS[name](tmp, mp)
        return
    module, attr = name.rsplit(".", 1)
    obj = getattr(importlib.import_module(module), attr)
    if isinstance(obj, set):
        obj.add("x")
    elif isinstance(obj, list):
        obj.append(True)
    else:
        obj["x"] = 1


def test_every_module_cache_is_registered():
    names = set(state._REGISTRY)
    unregistered = [
        f"{mod.__name__}.{obj.__qualname__}"
        for mod in list(sys.modules.values())
        if mod is not None and mod.__name__.startswith("cutpoint")
        for obj in list(vars(mod).values())
        if hasattr(obj, "cache_clear")
        and not isinstance(obj, type)  # e.g. the state._Cached protocol
        and getattr(obj, "__module__", None) == mod.__name__
    ]
    assert unregistered
    assert [n for n in unregistered if n not in names] == []


# Module state that lives for the whole process on purpose: reset_state leaves it.
PROCESS_STATE = {
    "cutpoint.folders._HELD_LOCKS": "the folder locks this process holds, until released",
    "cutpoint.progress._RUNS": "the progress runs active now, innermost last",
    "cutpoint.cache._HOLDS": "the output holds open now (hold_outputs)",
    "cutpoint.pano.candidates._LOCKS": "one lock per clip source; a running preview holds one",
    "cutpoint.ui.projects.DELETING": "projects the UI is deleting now",
    "cutpoint.ui.projects.RERANKING": "projects the UI is re-ranking now",
    "cutpoint.ui.settings._checks": "the model checks running now, ended with the UI server",
    "cutpoint.ui.settings._checks_closed": "set as the UI server stops: no new model check starts",
    "cutpoint.runstate._ACTIVE": "the run recorder of the command running now",
    "cutpoint.runstate._RESUMING": "the record the running `cutpoint resume` replays",
    "cutpoint.procs._JOB_HANDLE": "the Windows job object that ends the children with the process",
    "cutpoint.ffmpeg_build._armed": "the command running now has not looked ffmpeg up yet",
    "cutpoint.jsonout._active": "the --json result of the command running now",
    "cutpoint.assistant.keys._SEEN": "every key read, masked in logs for the whole process",
    "cutpoint.assistant.keys._CAPTURED": "key variables taken out of os.environ; only copy left",
    "cutpoint.transcribe._dll_dirs_added": "the CUDA DLL folders are added once per process",
    "cutpoint.transcribe._torch_loaded": "torch is imported once per process",
    "cutpoint.hub._hub_handler_removed": "huggingface_hub's stderr handler, removed once per process",
    "cutpoint.events.common._PENDING": "highlights of an analysis in progress (pending_highlights)",
    "cutpoint.events.common._PENDING_TRANSCRIPTS": "its transcript, popped when the block ends",
    "cutpoint.assistant.cliproxy._status_gen": "a generation counter: must never go back",
    "cutpoint.events.visual._text_used": "idle clock of the CLIP text model (registered, model)",
    "cutpoint.events.visual._text_timer": "its idle-unload timer, which clears itself",
}


def test_every_module_container_is_registered():
    """#1480: module-level containers and rebound globals (flags such as "failed once" or
    "logged once") are registered with reset_state, or listed in PROCESS_STATE with a reason."""
    cleared = {id(getattr(e.clear, "__self__", None)) for e in state._REGISTRY.values()}
    kept = {id(MODULE_STATE[n]) for n in PROCESS_STATE if n in MODULE_STATE}

    def container(obj: object) -> bool:
        return isinstance(obj, set | dict | list | deque)

    assert "cutpoint.ffmpeg_utils._PROBE_FILE_BUSY" in MODULE_STATE  # a rebound flag
    assert "cutpoint.category._TEXT_FAILED" in MODULE_STATE  # a container
    unregistered = [
        name
        for name, obj in MODULE_STATE.items()
        if name not in state._REGISTRY
        and name not in PROCESS_STATE
        and not (container(obj) and (id(obj) in cleared or id(obj) in kept))  # also re-exports
    ]
    assert unregistered == []
    assert [n for n in PROCESS_STATE if n not in MODULE_STATE] == []  # no stale entries


@pytest.mark.parametrize("name", sorted(state._REGISTRY))
def test_reset_state_clears_entry(name, tmp_path, monkeypatch):
    entry = state._REGISTRY[name]
    _fill(name, tmp_path, monkeypatch)
    assert entry.size() > 0
    reset_state(models=True)
    assert entry.size() == 0


def test_reset_state_keeps_models_by_default(tmp_path, monkeypatch):
    models = [e for e in state._REGISTRY.values() if e.model]
    assert "cutpoint.events.visual._TEXT_MODEL" in [e.name for e in models]
    for entry in models:
        _fill(entry.name, tmp_path, monkeypatch)
    reset_state()
    assert all(e.size() > 0 for e in models)
    reset_state(models=True)
    assert all(e.size() == 0 for e in models)


def test_register_dict_cache_gives_cache_api_and_is_reset(monkeypatch):
    monkeypatch.setattr(state, "_REGISTRY", dict(state._REGISTRY))  # keep the real one clean
    store = {"a": 1, "b": 2}

    def fn():
        return store

    assert state.register_dict_cache(fn, store) is fn
    assert fn.cache_info().currsize == 2
    reset_state()
    assert store == {}
    assert fn.cache_info().currsize == 0
    store["c"] = 3
    fn.cache_clear()
    assert store == {}


def test_config_edit_picked_up_without_reset(home, tmp_path):
    """#137: an edited config.json is re-read; a broken one raises every time, not cached."""
    cfg = home / "config.json"

    def edit(text: str, step: int) -> None:
        write(cfg, text)
        os.utime(cfg, ns=(step * 10**9, step * 10**9))  # distinct stamp, whatever the size

    edit(json.dumps({"projects_dir": str(tmp_path / "a")}), 1)
    assert config.projects_dir() == tmp_path / "a"
    edit(json.dumps({"projects_dir": str(tmp_path / "b")}), 2)
    assert config.projects_dir() == tmp_path / "b"
    edit("{broken", 3)
    for _ in range(2):
        with pytest.raises(ValueError):
            config.projects_dir()
    edit(json.dumps({"projects_dir": str(tmp_path / "c")}), 4)
    assert config.projects_dir() == tmp_path / "c"


def test_cutpoint_home_change_picked_up_after_reset(home, tmp_path, monkeypatch):
    assert config.projects_dir() == home / "projects"
    monkeypatch.setenv("CUTPOINT_HOME", str(tmp_path / "other"))
    reset_state()
    assert config.projects_dir() == tmp_path / "other" / "projects"


# -- Ollama URL -----------------------------------------------------------------------
def test_ollama_url_default_config_and_env(home, monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert backends.ollama_url() == "http://127.0.0.1:11434"
    write(home / "config.json", json.dumps({"ollama_url": "http://cfg:1/"}))
    reset_state()
    assert backends.ollama_url() == "http://cfg:1"
    monkeypatch.setenv("OLLAMA_HOST", "remote:11434")  # read at call time: no reset needed
    assert backends.ollama_url() == "http://remote:11434"


@pytest.mark.parametrize(
    ("host", "url"),
    [
        ("0.0.0.0", "http://127.0.0.1:11434"),
        ("myhost", "http://myhost:11434"),
        ("[::1]:11434", "http://[::1]:11434"),
        ("https://h/", "https://h"),
    ],
)
def test_ollama_url_normalised(host, url, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", host)
    assert backends.ollama_url() == url


def test_ollama_url_bad_port_raises_but_unload_does_not(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "host:abc")
    with pytest.raises(ValueError, match="invalid port"):
        backends.ollama_url()
    monkeypatch.setattr(common.requests, "get", lambda *a, **k: pytest.fail("no request"))
    assert common.unload_ollama() == []


def test_vision_and_unload_use_the_same_url(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://gpu-box:1234")
    seen: list[str] = []

    def fake_get(url, **k):
        seen.append(url)
        raise requests.ConnectionError

    monkeypatch.setattr(common.requests, "get", fake_get)
    monkeypatch.setattr(vision, "ollama_allowed", lambda url: True)  # consent is tested elsewhere
    assert common.unload_ollama() == []
    assert seen == ["http://gpu-box:1234/api/ps"]
    assert vision.VisionRater().url == "http://gpu-box:1234"


# -- TORCH_HOME -----------------------------------------------------------------------
def test_torch_home_follows_cutpoint_home_but_not_the_user(home, tmp_path, monkeypatch):
    from cutpoint.events import paths as epaths  # noqa: PLC0415

    monkeypatch.delenv("TORCH_HOME", raising=False)
    epaths.apply_torch_home()
    assert os.environ["TORCH_HOME"] == str(home / "models" / "torch")
    monkeypatch.setenv("CUTPOINT_HOME", str(tmp_path / "other"))
    epaths.apply_torch_home()  # still ours: follows the new home
    assert os.environ["TORCH_HOME"] == str(tmp_path / "other" / "models" / "torch")
    reset_state()  # undoes our value
    assert "TORCH_HOME" not in os.environ
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "mine"))
    epaths.apply_torch_home()  # the user's own value is kept
    assert os.environ["TORCH_HOME"] == str(tmp_path / "mine")


# -- Vision / visual cache: unreachable inputs degrade quietly --------------------------
def _non_json() -> object:
    raise ValueError("Expecting value")


@pytest.mark.parametrize(
    "body",
    [_non_json, lambda: ["llava"]],
    ids=["non-json", "not-an-object"],
)
def test_vision_unavailable_when_ollama_reply_is_not_a_json_object(monkeypatch, body):
    resp = SimpleNamespace(raise_for_status=lambda: None, json=body)
    monkeypatch.setattr(vision.requests, "get", lambda *_a, **_k: resp)
    assert vision.VisionRater(url="http://x:1", model="m").available() is False


@pytest.mark.parametrize("module", ["voice", "visual"])
def test_offline_footage_has_no_voice_or_visual_data(home, tmp_path, caplog, module):
    layer = importlib.import_module(f"cutpoint.events.{module}")
    load = getattr(layer, f"load_{module}")
    with caplog.at_level("WARNING"):
        assert load(tmp_path / "gone.mp4") is None
    assert caplog.text.count("not reachable") == 1
