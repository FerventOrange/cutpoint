"""A partly deleted project in ``cutpoint ui`` (#2067): the marker's reader, the list entry, the
one guard on every route but the list, Delete and Show folder, and what the delete replies say.

Runs on every OS: the projects are written as files, the trash is a folder in ``tmp_path`` and a
file in use is a raised ``PermissionError``; only the row with a real Windows handle and the
rows that need a link (where one cannot be made) skip, each with its reason."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from conftest import link_dir, link_file, patch_ui, write
from cutpoint import projectdelete, ui, written
from cutpoint.ui import files as ui_files
from cutpoint.ui.common import MAX_KEPT_NAMES, PARTLY_DELETED_TEXT

AT = "2026-12-23T10:00:00+00:00"
KEPT = ["final.mp4 (used as a source by project Other)", ".cutpoint-written.json (why)"]


@pytest.fixture(autouse=True)
def bin_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in Recycle Bin inside tmp_path (as test_ui_delete): no real file is trashed."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()

    def fake(paths: list[str]) -> None:
        for p in paths:
            shutil.move(p, bin_ / f"{len(list(bin_.iterdir()))}-{Path(p).name}")

    monkeypatch.setattr(projectdelete.send2trash, "send2trash", fake)
    monkeypatch.setattr(projectdelete, "trash_blocker", lambda items: None)
    return bin_


def marked(name: str = "trip", meta: object = None, *, kind: str | None = None) -> Path:
    """A folder as a delete that kept a final leaves it: the final, its record and the marker."""
    p = ui.projects_dir() / name
    if meta is None:
        meta = {"name": "My Trip", "partly_deleted": {"at": AT, "kept": KEPT}}
        if kind:
            meta["kind"] = kind
    write(p / "ui" / "meta.json", meta if isinstance(meta, str) else json.dumps(meta))
    write(p / "final.mp4", "v")
    return p


def analysed(name: str) -> Path:
    """A project the delete has nothing to do with."""
    p = ui.projects_dir() / name
    write(p / "ui" / "meta.json", json.dumps({"name": name.title()}))
    write(p / "highlights.json", '{"sources": []}')
    return p


def files_of(p: Path) -> dict[str, bytes]:
    return {f.relative_to(p).as_posix(): f.read_bytes() for f in p.rglob("*") if f.is_file()}


# --- the reader


MANY = [f"f{i}.mp4" for i in range(MAX_KEPT_NAMES + 50)]


@pytest.mark.parametrize(
    ("meta", "want"),
    [
        ({"name": "A"}, None),  # no marker: a normal project
        ({"partly_deleted": None}, None),
        ([1, 2], None),  # not an object
        ("{not json", None),
        (
            {"name": "A", "partly_deleted": {"at": AT, "kept": KEPT}},
            {"at": AT, "kept": KEPT, "kept_total": 2},
        ),
        ({"partly_deleted": "yes"}, {"at": None, "kept": [], "kept_total": 0}),
        (
            {"partly_deleted": {"at": 5, "kept": ["a", 3, None, {"x": 1}, ["b"], "c"]}},
            {"at": None, "kept": ["a", "c"], "kept_total": 2},
        ),
        (
            {"partly_deleted": {"at": AT, "kept": MANY}},
            {"at": AT, "kept": MANY[:MAX_KEPT_NAMES], "kept_total": len(MANY)},
        ),
        ({"partly_deleted": {"kept": "final.mp4"}}, {"at": None, "kept": [], "kept_total": 0}),
    ],
    ids=["no-key", "null", "list", "bad-json", "marker", "not-a-dict", "mixed", "huge", "str"],
)
def test_the_reader_reads_any_shape_and_never_raises(meta: object, want: object) -> None:
    assert ui_files.partly_deleted(marked(meta=meta)) == want


@pytest.mark.parametrize(
    ("highlights", "read"),
    [("file", False), ("folder", True), ("none", True)],
    ids=["a-plain-file-wins", "a-folder-does-not", "no-analysis"],
)
def test_a_new_analysis_wins_over_the_marker(highlights: str, read: bool) -> None:
    """A folder analysed again (from the command line) after a partly delete is a normal
    project: only a plain ``highlights.json`` counts."""
    p = marked()
    if highlights == "file":
        write(p / "highlights.json", '{"sources": []}')
    elif highlights == "folder":
        (p / "highlights.json").mkdir()
    assert (ui_files.partly_deleted(p) is not None) is read


@pytest.mark.parametrize("how", ["ui-folder", "meta-file"])
def test_the_reader_does_not_read_a_marker_through_a_link(tmp_path: Path, how: str) -> None:
    """Only the project's own ``ui/meta.json`` is read: a link out of the folder reads as no
    marker (link_dir / link_file skip where this OS cannot make one)."""
    outside = tmp_path / "elsewhere"
    write(outside / "meta.json", json.dumps({"partly_deleted": {"at": AT, "kept": KEPT}}))
    p = ui.projects_dir() / "trip"
    p.mkdir(parents=True)
    if how == "ui-folder":
        link_dir(p / "ui", outside)
    else:
        (p / "ui").mkdir()
        link_file(p / "ui" / "meta.json", outside / "meta.json")
    assert ui_files.partly_deleted(p) is None


# --- the list


def test_the_list_shows_what_is_left_and_nothing_of_the_analysis(ui_client: TestClient) -> None:
    marked("a-trip", kind="360")
    write(ui.projects_dir() / "a-trip" / "progress.json", '{"status": "interrupted"}')
    marked("b-trip", {"partly_deleted": {"kept": MANY}})  # no name, no kind, no time
    again = marked("c-trip")
    write(again / "highlights.json", '{"sources": []}')  # analysed again: a normal project
    listed = ui_client.get("/api/projects").json()["projects"]
    assert listed[0] == {
        "id": "a-trip",
        "name": "My Trip",
        "kind": "360",
        "partly_deleted": {"at": AT, "kept": KEPT, "kept_total": 2},
    }
    assert listed[1] == {
        "id": "b-trip",
        "name": "b-trip",
        "kind": "video",
        "partly_deleted": {"at": None, "kept": MANY[:MAX_KEPT_NAMES], "kept_total": len(MANY)},
    }
    assert "partly_deleted" not in listed[2] and listed[2]["name"] == "My Trip"
    assert ui_client.get("/api/projects/c-trip").status_code == 200  # no guard either


# --- the guard: one row per route family it covers, then the routes left open


GUARDED = [
    ("GET", "/api/projects/trip", None),  # the workspace
    ("GET", "/api/projects/trip/status", None),
    ("GET", "/api/projects/trip/sources", None),
    ("GET", "/api/projects/trip/resume", None),
    ("PUT", "/api/projects/trip/review", {"segments": []}),
    ("PUT", "/api/projects/trip/target", {"seconds": 30}),
    ("POST", "/api/projects/trip/jobs", {"action": "analyze"}),
    ("POST", "/api/projects/trip/jobs", {"action": "events"}),
    ("POST", "/api/projects/trip/jobs", {"action": "clips"}),
    ("POST", "/api/projects/trip/jobs", {"action": "assemble"}),
    ("POST", "/api/projects/trip/jobs", {"action": "edit"}),
    ("POST", "/api/projects/trip/ranking/preview", {"style": "gaming"}),
    ("POST", "/api/projects/trip/ranking/apply", {"style": "gaming"}),
    ("POST", "/api/projects/trip/ranking/undo", {}),
    ("GET", "/api/projects/trip/events", None),
    ("GET", "/api/projects/trip/sources/abc", None),  # media
    ("GET", "/api/projects/trip/sources/abc/frame?t=1", None),
    ("POST", "/api/projects/trip/sources/abc/prepare", {}),
    ("GET", "/api/projects/trip/outputs/final.mp4", None),
    ("POST", "/api/projects/trip/director/1", {}),
    ("GET", "/api/projects/trip/assistant", None),  # the AI Chat
    ("POST", "/api/projects/trip/assistant/turns", {"text": "hi"}),
    ("DELETE", "/api/projects/trip/assistant/chat", None),
    ("POST", "/api/projects/trip/edges", {}),
]


@pytest.mark.parametrize(("method", "url", "body"), GUARDED, ids=[g[1][19:] for g in GUARDED])
def test_every_other_route_answers_409_and_changes_nothing(
    ui_client: TestClient, method: str, url: str, body: object
) -> None:
    p = marked()
    before = files_of(p)
    res = ui_client.request(method, url, json=body)
    assert res.status_code == 409, res.text
    assert res.json() == {"detail": PARTLY_DELETED_TEXT, "code": "partly_deleted"}
    assert files_of(p) == before  # the marker is not written over, nothing is added
    assert ui_client.app.state.jobs.jobs == {}  # type: ignore[attr-defined]


def test_a_job_resolved_before_the_delete_kept_part_does_not_start(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The start of a job checks again under the jobs lock (as for a delete under way): a
    folder that became partly deleted after it was resolved gets no job."""
    source = write(ui.projects_dir().parent / "videos" / "a.mp4")
    p = ui.projects_dir() / "trip"
    meta = {"name": "My Trip", "source": str(source), "style": "auto"}
    write(p / "ui" / "meta.json", json.dumps(meta))
    jobs = ui_client.app.state.jobs  # type: ignore[attr-defined]
    real_start = jobs.start

    def delete_meanwhile(*args, **kwargs):  # the delete ran between the route's checks
        marked()
        return real_start(*args, **kwargs)

    def no_process(*args, **kwargs):
        raise AssertionError("a job started in a partly deleted folder")

    monkeypatch.setattr(jobs, "start", delete_meanwhile)
    monkeypatch.setattr(type(jobs), "_popen", staticmethod(no_process))
    res = ui_client.post("/api/projects/trip/jobs", json={"action": "analyze"})
    assert (res.status_code, res.json()["detail"]) == (409, PARTLY_DELETED_TEXT), res.text
    assert jobs.jobs == {}
    assert "partly_deleted" in ui_files.read_meta(p)  # not written over


@pytest.mark.parametrize("route", ["list", "delete-plan", "show-folder", "delete"])
def test_the_list_delete_and_show_folder_stay_open(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    p = marked()
    if route == "list":
        assert [x["id"] for x in ui_client.get("/api/projects").json()["projects"]] == ["trip"]
    elif route == "delete-plan":  # a fresh plan: the marker decides nothing in it
        got = ui_client.get("/api/projects/trip/delete-plan").json()
        assert (got["name"], got["partly_deleted"]) == ("My Trip", False)
        assert got["kept"] == [
            "final.mp4 (made by an older version of Cutpoint, or not by Cutpoint)"
        ]
    elif route == "show-folder":
        opened: list[Path] = []
        patch_ui(monkeypatch, "folder_opener", lambda: opened.append)
        res = ui_client.post("/api/projects/trip/reveal", params={"target": "project"})
        assert res.status_code == 200 and opened == [p]
    else:  # nothing of Cutpoint's is held now: the rest goes, the marker with it
        res = ui_client.request("DELETE", "/api/projects/trip")
        assert res.status_code == 200, res.text
        assert res.json()["partly_deleted"] is False and "marker" not in res.json()
        assert sorted(files_of(p)) == ["final.mp4"]  # not recorded: the user's
        assert ui_client.get("/api/projects").json()["projects"] == []


# --- the replies of real deletes


def project(name: str = "trip") -> Path:
    """A project whose final Cutpoint recorded, and another project, Other, that reads it."""
    p = ui.projects_dir() / name
    write(p / "ui" / "meta.json", json.dumps({"name": "My Trip", "kind": "video", "source": "x"}))
    write(p / "ui" / "review.json", "{}")
    write(p / "highlights.json", '{"sources": []}')
    p.joinpath("final.mp4").parent.mkdir(parents=True, exist_ok=True)
    written.save_recorded(p / "final.mp4", b"v" * 50, always=True, by="test")
    other = ui.projects_dir() / "other"
    meta = {"name": "Other", "source": str(p / "final.mp4"), "inputs": [str(p / "final.mp4")]}
    write(other / "ui" / "meta.json", json.dumps(meta))
    return p


def test_a_kept_source_keeps_the_project_listed_until_a_later_delete(
    ui_client: TestClient,
) -> None:
    p = project()
    plan = ui_client.get("/api/projects/trip/delete-plan").json()
    assert plan["partly_deleted"] is True
    res = ui_client.request("DELETE", "/api/projects/trip")
    assert res.status_code == 200, res.text
    got = res.json()
    assert got["partly_deleted"] is True and "marker" not in got
    entry = next(x for x in ui_client.get("/api/projects").json()["projects"] if x["id"] == "trip")
    assert entry["name"] == "My Trip" and entry["kind"] == "video"
    assert entry["partly_deleted"]["kept"] == got["kept_names"]  # same lines, same order
    assert entry["partly_deleted"]["kept_total"] == got["kept"]
    assert ui_client.get("/api/projects/trip").status_code == 409
    shutil.rmtree(ui.projects_dir() / "other")  # the final is no one's source now
    assert ui_client.get("/api/projects/trip/delete-plan").json()["partly_deleted"] is False
    again = ui_client.request("DELETE", "/api/projects/trip").json()
    assert (again["partly_deleted"], again["kept"]) == (False, 0)
    assert not p.exists()


@pytest.mark.parametrize("in_use", [False, True], ids=["done", "a-file-in-use"])
def test_a_marker_that_cannot_be_written_is_said(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, in_use: bool
) -> None:
    """A folder made in the marker's staging place after the plan (one the delete did not make)
    is never used: the reply says the marker failed, and why, also the 409 of a file in use;
    the project stays as it was."""
    p = project()
    if in_use:
        write(p / "visual_check" / "a.jpg")
        real_trash = projectdelete.send2trash.send2trash

        def held(paths: list[str]) -> None:
            if any(Path(x).name in ("a.jpg", "visual_check") for x in paths):
                raise PermissionError(13, "in use", paths[0])
            real_trash(paths)

        monkeypatch.setattr(projectdelete.send2trash, "send2trash", held)
    real = projectdelete.make_plan

    def plan_then_block(*args, **kwargs) -> projectdelete.Plan:
        plan = real(*args, **kwargs)
        (p / projectdelete.STAGING).mkdir()
        return plan

    monkeypatch.setattr(projectdelete, "make_plan", plan_then_block)
    res = ui_client.request("DELETE", "/api/projects/trip")
    assert res.status_code == (409 if in_use else 200), res.text
    got = res.json()
    assert got["partly_deleted"] is False and got["marker"] == "failed"
    assert got["marker_reason"] == f"a folder named {projectdelete.STAGING} is in the way"
    assert got["marker_reason_short"]  # one clause for the page
    assert json.loads((p / "ui" / "meta.json").read_text(encoding="utf-8"))["name"] == "My Trip"
    assert ui_client.get("/api/projects/trip").status_code == 200  # the old project, not marked


def test_a_file_in_use_answers_409_with_the_project_partly_deleted(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trash refuses a file in use (raised as send2trash does on Windows): the rest goes,
    the reply says the project is partly deleted, and it is listed with only Delete."""
    p = project()
    shutil.rmtree(ui.projects_dir() / "other")
    write(p / "visual_check" / "a.jpg")
    real = projectdelete.send2trash.send2trash

    def held(paths: list[str]) -> None:
        if any(Path(x).name == "a.jpg" or Path(x).name == "visual_check" for x in paths):
            raise PermissionError(13, "in use", paths[0])
        real(paths)

    monkeypatch.setattr(projectdelete.send2trash, "send2trash", held)
    res = ui_client.request("DELETE", "/api/projects/trip")
    assert res.status_code == 409, res.text
    assert res.json()["partly_deleted"] is True and res.json()["detail"].startswith(
        "A file is in use"
    )
    assert not (p / "highlights.json").exists() and (p / "visual_check" / "a.jpg").is_file()
    assert ui_client.get("/api/projects/trip").status_code == 409
    # the stopped delete's reply, the list entry and the marker carry the same lines
    entry = next(x for x in ui_client.get("/api/projects").json()["projects"] if x["id"] == "trip")
    assert res.json()["kept_names"] and res.json()["kept"] == len(res.json()["kept_names"])
    assert entry["partly_deleted"]["kept"] == res.json()["kept_names"]
    assert ui_files.read_meta(p)["partly_deleted"]["kept"] == res.json()["kept_names"]
    monkeypatch.setattr(projectdelete.send2trash, "send2trash", real)
    assert ui_client.request("DELETE", "/api/projects/trip").json()["partly_deleted"] is False
    assert not p.exists()


@pytest.mark.parametrize(
    ("winerror", "name", "want"),
    [
        (32, "final.srt", "A file is in use (final.srt); close it and try again."),
        (None, None, "A file is in use; close it and try again."),
        (
            5,
            "final.srt",
            "A file could not be removed (final.srt): it is read-only or not permitted;"
            " change that and try again.",
        ),
        (
            5,
            None,
            "A file could not be removed: it is read-only or not permitted;"
            " change that and try again.",
        ),
    ],
    ids=["sharing-violation", "no-winerror", "access-denied", "access-denied-no-name"],
)
def test_the_409_tells_a_read_only_file_from_one_in_use(
    winerror: int | None, name: str | None, want: str
) -> None:
    """A read-only file was said to be "in use": Windows tells them apart (5 versus 32). A
    pure function of the exception: ``winerror`` is set by hand, so it runs on every OS."""
    from cutpoint.ui.routes.projects import refused_text  # noqa: PLC0415

    err = PermissionError(13, "x")
    if winerror is not None:
        err.winerror = winerror  # type: ignore[attr-defined]
    assert refused_text(err, name) == want


@pytest.mark.parametrize(
    ("short", "keys"),
    [("the disk is full", True), (None, False), ("", False)],
    ids=["short", "none", "empty"],
)
def test_marked_sends_the_short_reason_only_when_there_is_one(
    short: str | None, keys: bool
) -> None:
    """``marker_reason`` stays the long text; ``marker_reason_short`` is omitted when empty."""
    from types import SimpleNamespace  # noqa: PLC0415

    from cutpoint.ui.routes.projects import marked as reply_marked  # noqa: PLC0415

    plan = SimpleNamespace(
        project=None, partly_deleted=False, marker_error="long text", marker_reason_short=short
    )
    got = reply_marked(plan)  # type: ignore[arg-type]
    assert got["marker"] == "failed" and got["marker_reason"] == "long text"
    assert ("marker_reason_short" in got) is keys
    if keys:
        assert got["marker_reason_short"] == short


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows locks a file against delete")
def test_a_really_held_file_leaves_the_project_partly_deleted(ui_client: TestClient) -> None:
    """A real handle without share-delete, as a player holds a file, on a permanent delete."""
    import ctypes  # noqa: PLC0415 - Windows only
    from ctypes import wintypes  # noqa: PLC0415

    p = project()
    shutil.rmtree(ui.projects_dir() / "other")
    busy = write(p / "visual_check" / "a.jpg")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    kernel.CreateFileW.argtypes += [
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    # GENERIC_READ, read and write sharing without FILE_SHARE_DELETE, OPEN_EXISTING
    handle = kernel.CreateFileW(str(busy), 0x80000000, 0x3, None, 3, 0x80, None)
    assert handle not in (None, ctypes.c_void_p(-1).value)
    try:
        res = ui_client.request("DELETE", "/api/projects/trip", json={"permanent": True})
    finally:
        kernel.CloseHandle(handle)
    assert res.status_code == 409, res.text
    assert res.json()["partly_deleted"] is True
    assert "partly_deleted" in ui_files.read_meta(p)
    assert (
        ui_client.request("DELETE", "/api/projects/trip", json={"permanent": True}).json()[
            "partly_deleted"
        ]
        is False
    )
    assert not p.exists()


# --- a highlights.json the delete could not remove (the marker has its stamp)


def leftover(stamp: object = "same") -> Path:
    """A marked folder with a ``highlights.json`` of 1 byte and the marker's ``highlights``:
    the file's own stamp (``"same"``), or ``stamp`` as given."""
    p = marked()
    write(p / "highlights.json", "1")
    meta = json.loads((p / "ui" / "meta.json").read_text(encoding="utf-8"))
    meta["partly_deleted"]["highlights"] = (
        projectdelete.highlights_stamp(p) if stamp == "same" else stamp
    )
    write(p / "ui" / "meta.json", json.dumps(meta))
    return p


def mtime(p: Path) -> int:
    return (p / "highlights.json").stat().st_mtime_ns


@pytest.mark.parametrize(
    ("change", "partly"),
    [
        ("none", True),  # the leftover itself: the marker wins
        ("rewritten", False),  # another size: a new analysis
        ("touched", False),  # the same size, another time: a new analysis
        ("not-a-dict", False),  # a stamp of another shape: as if it had none
        ("missing-key", False),
        ("not-an-int", False),
        ("bools", False),  # True == 1 == the size: a bool is still not a size
        ("link", True),  # not a plain file: no analysis, the marker decides
        ("folder", True),
    ],
)
def test_the_marker_wins_over_the_highlights_json_it_recorded(
    ui_client: TestClient, tmp_path: Path, change: str, partly: bool
) -> None:
    p = leftover()
    m = mtime(p)
    if change == "rewritten":
        write(p / "highlights.json", "12")
    elif change == "touched":
        import os  # noqa: PLC0415

        os.utime(p / "highlights.json", ns=(m, m + 2_000_000_000))
    elif change == "link":
        (p / "highlights.json").unlink()
        link_file(p / "highlights.json", write(tmp_path / "other.json", "1"))
    elif change == "folder":
        (p / "highlights.json").unlink()
        (p / "highlights.json").mkdir()
    elif change != "none":
        stamp = {
            "not-a-dict": [1, m],
            "missing-key": {"size": 1},
            "not-an-int": {"size": "1", "mtime_ns": m},
            "bools": {"size": True, "mtime_ns": m},
        }[change]
        p = leftover(stamp)
    assert (ui_files.partly_deleted(p) is not None) is partly
    (entry,) = ui_client.get("/api/projects").json()["projects"]
    assert ("partly_deleted" in entry) is partly
    assert ui_client.get("/api/projects/trip/delete-plan").status_code == 200  # always open
    if change != "folder":  # a folder named highlights.json does not open as a project either
        assert ui_client.get("/api/projects/trip").status_code == (409 if partly else 200)


def test_the_reply_and_the_list_agree_when_a_new_analysis_wins(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review F3: a ``highlights.json`` written again as the delete ends (a new analysis) makes
    the folder a normal project: the reply says not partly deleted, as the list shows it."""
    p = project()
    shutil.rmtree(ui.projects_dir() / "other")
    target = p / "highlights.json"
    real_unlink, real_remove = Path.unlink, projectdelete.remove_items

    def unlink(self: Path, *args, **kwargs) -> None:
        if self == target:
            raise PermissionError(13, "in use", str(self))
        real_unlink(self, *args, **kwargs)

    def remove_then_analyse(*args, **kwargs) -> None:
        try:
            real_remove(*args, **kwargs)
        finally:
            write(target, '{"sources": [], "new": true}')

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(projectdelete, "remove_items", remove_then_analyse)
    res = ui_client.request("DELETE", "/api/projects/trip", json={"permanent": True})
    assert res.status_code == 409, res.text
    assert res.json()["partly_deleted"] is False
    (entry,) = ui_client.get("/api/projects").json()["projects"]
    assert "partly_deleted" not in entry


@pytest.mark.parametrize("held", ["raised", "windows-handle"])
def test_a_held_highlights_json_keeps_the_project_partly_deleted(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, held: str
) -> None:
    """A delete that cannot remove ``highlights.json`` (in use): the reply and the list say
    partly deleted, with ``highlights.json`` among what stayed; the workspace does not open, and
    a delete once it is free removes the folder."""
    if held == "windows-handle" and sys.platform != "win32":
        pytest.skip("only Windows locks a file against delete")
    p = project()
    shutil.rmtree(ui.projects_dir() / "other")
    target = p / "highlights.json"
    close = lambda: None  # noqa: E731
    if held == "raised":
        real = Path.unlink

        def unlink(self: Path, *args, **kwargs) -> None:
            if self == target:
                raise PermissionError(13, "in use", str(self))
            real(self, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", unlink)
        close = lambda: monkeypatch.setattr(Path, "unlink", real)  # noqa: E731
    else:
        import ctypes  # noqa: PLC0415 - Windows only
        from ctypes import wintypes  # noqa: PLC0415

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
        kernel.CreateFileW.argtypes += [
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.CreateFileW(str(target), 0x80000000, 0x3, None, 3, 0x80, None)
        assert handle not in (None, ctypes.c_void_p(-1).value)
        close = lambda: kernel.CloseHandle(handle)  # noqa: E731
    try:
        res = ui_client.request("DELETE", "/api/projects/trip", json={"permanent": True})
        assert res.status_code == 409, res.text
        assert res.json()["partly_deleted"] is True and target.is_file()
        (entry,) = ui_client.get("/api/projects").json()["projects"]
        kept = entry["partly_deleted"]["kept"]
        assert f"highlights.json ({projectdelete.IN_USE})" in kept
        assert ui_client.get("/api/projects/trip").status_code == 409
    finally:
        close()
    again = ui_client.request("DELETE", "/api/projects/trip", json={"permanent": True})
    assert again.status_code == 200, again.text
    assert again.json()["partly_deleted"] is False and not p.exists()
