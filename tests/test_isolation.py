"""``isolated_env`` and ``no_host_probes`` keep their patches (the test's home, the host-probe
stubs) even after the test calls ``monkeypatch.undo()`` (#1607: the real user cache was written to)."""

import ctypes.util
from pathlib import Path

import pytest

from cutpoint import memguard, paths


def test_monkeypatch_undo_keeps_the_isolated_home(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CUTPOINT_NOTHING", "1")
    monkeypatch.undo()
    for folder in (paths.home(), paths.cache_dir()):
        assert folder.is_relative_to(tmp_path), folder


def test_monkeypatch_undo_keeps_the_host_probe_stubs(monkeypatch):
    monkeypatch.undo()
    assert memguard.ram_free() is None
    assert memguard.ollama_context("http://localhost:11434", "m") is None
    assert ctypes.util.find_library("c") is None
    # the stand-in raises before any process starts: the host's nvidia-smi is never run
    with pytest.raises(FileNotFoundError):
        memguard.subprocess.run(["nvidia-smi"])
