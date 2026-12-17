"""``missing_models`` of ``cutpoint capabilities``: the model files this install lacks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import requests

from cutpoint import backends, capabilities, ffmpeg_build, transcribe, vision
from cutpoint.events import paths as event_paths


@pytest.fixture(autouse=True)
def no_tested_ffmpeg_build(monkeypatch):
    """No tested ffmpeg build for this system, so ``missing_models`` has no ffmpeg entry whatever
    ffmpeg the machine has (it lists the build when another one is in use; test_ffmpeg_build
    covers that)."""
    monkeypatch.setattr(ffmpeg_build, "build_for_here", lambda: None)


@pytest.fixture
def no_whisper_no_ollama(monkeypatch):
    """Leave only the torch model files: whisper present, no Ollama entry."""
    monkeypatch.setattr(capabilities, "_whisper_missing", lambda: None)
    monkeypatch.setattr(capabilities, "_ollama_model", lambda: None)


def _make(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def _components(edition):
    return {m["component"]: m for m in capabilities.missing_models(edition)}


def _all_model_files():
    snap = event_paths.clip_dir() / "models--timm--vit_large_patch14_clip_224.openai" / "snapshots"
    return [
        event_paths.panns_ckpt(),
        event_paths.panns_labels(),
        snap / "abc" / "open_clip_model.safetensors",
        event_paths.detector_weights(),
        event_paths.aesthetic_head(),
        event_paths.silero_vad(),
    ]


def test_a_removed_model_file_is_listed(isolated_env, no_whisper_no_ollama):
    for f in _all_model_files():
        _make(f)
    assert capabilities.missing_models("full") == []
    event_paths.panns_labels().unlink()
    got = _components("full")
    assert list(got) == ["panns"]
    entry = got["panns"]
    assert entry["command"] == "cutpoint setup --only panns"
    assert entry["path"] == str(event_paths.panns_labels())
    assert entry["size_bytes"] == 14675  # only the missing file
    assert entry["status"] == "missing"
    assert set(entry) == {"component", "name", "path", "size_bytes", "command", "status"}


def test_lite_lists_only_what_it_can_use(isolated_env, no_whisper_no_ollama):
    assert _components("full").keys() == {"panns", "visual", "voice"}  # nothing is downloaded here
    assert capabilities.missing_models("lite") == []


def test_whisper_missing_is_listed_with_its_setup_command(isolated_env, monkeypatch):
    monkeypatch.setattr(capabilities, "_ollama_model", lambda: None)
    monkeypatch.setattr(transcribe, "cached_model", lambda name: None)
    monkeypatch.setattr(transcribe, "default_model", lambda device=None: "small")
    (entry,) = capabilities.missing_models("lite")
    assert entry["component"] == "whisper" and entry["name"] == "Whisper small"
    assert entry["command"] == "cutpoint setup --only whisper"
    assert entry["size_bytes"] == 480_000_000
    assert "faster-whisper-small" in entry["path"]
    monkeypatch.setattr(transcribe, "cached_model", lambda name: "/cache/small")
    assert capabilities.missing_models("lite") == []


def _rater(monkeypatch, **kw):
    fields = {"via": None, "consent_needed": None, "model": "qwen3.5:9b", "host": "h:1", "url": "u"}
    monkeypatch.setattr(vision, "VisionRater", lambda: SimpleNamespace(**{**fields, **kw}))


def _tags(monkeypatch, names=None, error=None):
    calls = []

    def get(url, path, *, timeout):
        calls.append((url, path, timeout))
        if error:
            raise error
        return {"models": [{"name": n} for n in names]}

    monkeypatch.setattr(backends, "ollama_get", get)
    return calls


def test_ollama_model_not_pulled_is_listed(monkeypatch):
    _rater(monkeypatch)
    calls = _tags(monkeypatch, ["other:1b"])
    entry = capabilities._ollama_model()
    assert entry["command"] == "ollama pull qwen3.5:9b" and entry["status"] == "missing"
    assert entry["size_bytes"] == 6_600_000_000 and entry["path"] == "h:1"
    assert calls == [("u", "/api/tags", (1, 1))]  # one short request


def test_ollama_model_pulled_is_not_listed(monkeypatch):
    _rater(monkeypatch)
    _tags(monkeypatch, ["qwen3.5:9b"])
    assert capabilities._ollama_model() is None


def test_unreachable_ollama_says_so_and_never_fails(monkeypatch):
    _rater(monkeypatch)
    _tags(monkeypatch, error=requests.ConnectionError("refused"))
    assert capabilities._ollama_model()["status"] == "unreachable"


@pytest.mark.parametrize("override", [{"via": object()}, {"consent_needed": "vision-v2:host"}])
def test_ollama_is_left_out_for_a_hosted_model_or_a_remote_without_consent(monkeypatch, override):
    _rater(monkeypatch, **override)
    calls = _tags(monkeypatch, [])
    assert capabilities._ollama_model() is None
    assert calls == []  # not even a request


def _text(extra):
    data = {
        "edition": "full",
        "gpu_vendors_present": {"nvidia": False, "amd": False},
        "video_encoders": {},
        "active_video_encoder": {"kind": None, "error": "none", "requested": "auto"},
        "transcription": {"engine": "e", "device": "cpu", "note": "n"},
        "torch": {"installed": False, "fix": "f", "warning": None},
        "insta360_sdk": {
            "error": None,
            "found": False,
            "path": None,
            "nvidia_gpu_present": False,
            "warning": None,
        },
        **extra,
    }
    return capabilities.format_report(data)


def test_format_report_names_missing_models():
    assert "Models: none missing" in _text({"missing_models": []})
    entry = {
        "name": "Silero VAD",
        "size_bytes": 2_327_524,
        "command": "cutpoint setup --only voice",
        "status": "missing",
    }
    text = _text({"missing_models": [entry, {**entry, "name": "m", "status": "unreachable"}]})
    assert "Model missing: Silero VAD, about 2 MB; get it with: cutpoint setup --only voice" in text
    assert "Ollama did not answer" in text
