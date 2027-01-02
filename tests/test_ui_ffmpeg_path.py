"""Executable discovery for preview processes started by the UI."""

import sys

import pytest

from cutpoint.ui.common import spawn


@pytest.mark.slow
def test_preview_ffmpeg_outside_path(monkeypatch, tmp_path):
    """Preview encoding failed with WinError 2 when ffmpeg was installed off PATH."""
    monkeypatch.setenv("CUTPOINT_FFMPEG", sys.executable)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    with spawn(["ffmpeg", "-c", "print('preview')"], low_priority=False) as proc:
        output, _ = proc.communicate(timeout=10)

    assert proc.returncode == 0
    assert output.strip() == "preview"
