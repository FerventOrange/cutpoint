"""A source whose stream copy could not be made carries ``refused`` in the project view and the
sources poll (#2197), read as the export reads it; any other view is as before."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from conftest import media_info, patch_ui
from cutpoint import cache, tsrepair
from cutpoint.ui import projects as ui_projects


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, ui_client: TestClient) -> TestClient:
    patch_ui(monkeypatch, "probe", lambda path: media_info(Path(path), duration=10.0))
    return ui_client


def _project(client: TestClient, tmp_path: Path) -> tuple[str, Path]:
    folder = tmp_path / "footage"
    folder.mkdir()
    source = folder / "rec.ts"
    source.write_bytes(b"x" * 100)
    res = client.post("/api/projects", json={"name": "Trip", "source": str(folder)})
    assert res.status_code == 200, res.text
    return res.json()["id"], source


def _refuse(source: Path, **entry: Any) -> None:
    """What ``tsrepair`` saves with the verdict of a recording whose copy could not be made."""
    verdict = tsrepair.Verdict(1, 10.0, 20.0, True, True).to_json()
    cache.save_json(
        cache.source_dir(source) / tsrepair.TIMELINE_FILE, {**verdict, "refused": entry}
    )


def _view(client: TestClient, pid: str) -> dict[str, Any]:
    return client.get(f"/api/projects/{pid}").json()["sources"][0]


def test_a_source_without_a_refusal_has_no_refused_field(client, tmp_path) -> None:
    pid, source = _project(client, tmp_path)
    assert "refused" not in _view(client, pid)
    verdict = tsrepair.Verdict(1, 10.0, 20.0, True, True).to_json()  # a copy was made: no entry
    cache.save_json(cache.source_dir(source) / tsrepair.TIMELINE_FILE, verdict)
    ui_projects._REFUSED_SEEN.clear()
    assert "refused" not in _view(client, pid)


@pytest.mark.parametrize(
    ("why", "reason"),
    [
        ("too little free space in /cache (1.0 MB free, 2.0 MB needed)", "no_space"),
        ("ffmpeg failed: Can't write packet", "ffmpeg"),
        ("ffprobe failed: boom", "ffmpeg"),
        ("the copy was wrong: its timestamps still jump", "ffmpeg"),
        ("the copy was wrong: x; as mpeg: ffmpeg failed: y", "ffmpeg"),
        ("", "unknown"),
        ("something else", "unknown"),
    ],
)
def test_a_refused_source_says_from_when_and_why_in_a_few_codes(client, tmp_path, why, reason):
    pid, source = _project(client, tmp_path)
    _refuse(source, from_s=3725.5, why=why, repeats=True)
    assert _view(client, pid)["refused"] == {
        "from_s": 3725.5,
        "all": False,
        "repeats": True,
        "reason": reason,
    }


def test_a_refusal_of_all_of_a_source_is_marked_all(client, tmp_path) -> None:
    pid, source = _project(client, tmp_path)
    _refuse(source, from_s=None, why="ffmpeg failed: boom")  # where the join is was not read
    assert _view(client, pid)["refused"] == {
        "from_s": 0.0,
        "all": True,
        "repeats": False,
        "reason": "ffmpeg",
    }


def test_the_sources_poll_carries_it_and_reads_one_file_per_source_for_a_while(
    client, tmp_path, monkeypatch
) -> None:
    pid, source = _project(client, tmp_path)
    _refuse(source, from_s=5.0, why="ffmpeg failed: boom")
    calls = []
    real = tsrepair.refusal
    monkeypatch.setattr(tsrepair, "refusal", lambda p: calls.append(p) or real(p))
    for _ in range(3):
        got = client.get(f"/api/projects/{pid}/sources").json()["sources"][0]
        assert got["refused"]["from_s"] == 5.0
    assert len(calls) == 1  # the poll repeats every 2 s: not a read of the cache each time
    assert calls[0] == Path(source)  # the path the project records, as the export asks


@pytest.mark.skipif(sys.platform != "win32", reason="drive letters")
def test_a_drive_letter_of_the_other_case_gives_the_export_s_answer(client, tmp_path) -> None:
    _pid, source = _project(client, tmp_path)
    _refuse(source, from_s=5.0, why="ffmpeg failed: boom")
    spelled = str(source)
    other = spelled[0].swapcase() + spelled[1:]
    assert other != spelled
    found = ui_projects.refused_view(other, "a")  # keys differ: neither answer is the kept one
    assert found is not None
    assert found == ui_projects.refused_view(spelled, "b")
