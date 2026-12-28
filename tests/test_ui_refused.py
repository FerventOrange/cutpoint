"""A source whose stream copy could not be made carries ``refused`` in the project view and the
sources poll (#2197), read as the export reads it; any other view is as before."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from conftest import media_info, patch_ui, set_config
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


def _refuse(source: Any, **entry: Any) -> None:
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


@pytest.mark.parametrize(
    "spelling",
    ["D:\\Gone\\rec.ts", "d:\\Gone\\rec.ts", "D:/Gone/rec.ts", "\\\\nas\\share\\Gone\\rec.ts"],
    ids=["backslash", "lower drive", "forward slashes", "UNC"],
)
def test_the_lookup_is_the_export_s_own_path_so_both_reach_one_cache_folder(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spelling: str
) -> None:
    """#2249 F1: the cache folder is named from the path's stem, and a path recorded on Windows
    has a different stem as a POSIX path than as the export reads it (``source_path``): with
    ``source_remap`` reaching the files, the notice must be found where the export refuses."""
    from cutpoint.config import source_path  # noqa: PLC0415

    folder = tmp_path / "reached"
    folder.mkdir()
    (folder / "rec.ts").write_bytes(b"x" * 100)
    # the real remap, as the product reads it: a Windows prefix is compared the Windows way on
    # any host (conftest's ``remap`` swaps that for plain spellings, which on POSIX never match)
    old = "\\\\nas\\share\\Gone" if spelling.startswith("\\\\") else "D:\\Gone"
    set_config(home, source_remap={old: str(folder)})
    exports = source_path(spelling)  # what clips.plan_clips passes to tsrepair.refusal
    _refuse(exports, from_s=5.0, why="ffmpeg failed: boom")
    asked: list[object] = []
    real = tsrepair.refusal
    monkeypatch.setattr(tsrepair, "refusal", lambda p: asked.append(p) or real(p))
    ui_projects._REFUSED_SEEN.clear()

    found = ui_projects.refused_view(spelling, "key")

    assert found is not None
    assert asked == [exports] and type(asked[0]) is type(exports)


@pytest.mark.parametrize(
    "spelling",
    ["/nowhere/mounted/rec.ts", "Q:\\Gone\\rec.ts", "Q:/Gone/rec.ts", "\\\\nas\\gone\\rec.ts"],
)
def test_a_source_that_is_not_reachable_has_no_notice_and_raises_nothing(spelling: str) -> None:
    """A drive that is not mounted (a Windows-recorded project on Linux, an unplugged disk): the
    lookup finds no notice; the export reports the missing source itself."""
    assert ui_projects.refused_view(spelling, "key") is None


def test_the_route_answers_for_a_source_that_went_missing_without_a_notice(
    client, tmp_path
) -> None:
    pid, source = _project(client, tmp_path)
    _refuse(source, from_s=5.0, why="ffmpeg failed: boom")
    assert "refused" in _view(client, pid)
    source.unlink()
    ui_projects._REFUSED_SEEN.clear()
    res = client.get(f"/api/projects/{pid}")
    assert res.status_code == 200, res.text
    assert not any("refused" in s for s in res.json()["sources"])
    assert client.get(f"/api/projects/{pid}/sources").status_code == 200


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
