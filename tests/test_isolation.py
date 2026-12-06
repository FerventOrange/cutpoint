"""``isolated_env`` keeps the test's home even after the test calls ``monkeypatch.undo()``
(#1607: the real user cache was written to)."""

from pathlib import Path

from cutpoint import paths


def test_monkeypatch_undo_keeps_the_isolated_home(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CUTPOINT_NOTHING", "1")
    monkeypatch.undo()
    for folder in (paths.home(), paths.cache_dir()):
        assert folder.is_relative_to(tmp_path), folder
