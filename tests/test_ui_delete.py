"""Delete a project (Settings): the plan, what stays, the trash, locks and links."""

from __future__ import annotations

import contextlib
import json
import logging
import ntpath
import os
import random
import re
import shutil
import socket
import sys
import threading
import unicodedata
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("httpx")
from fastapi import HTTPException
from fastapi.testclient import TestClient

from conftest import link_dir, link_file, patch_ui, write
from cutpoint import (
    cache,
    config,
    folders,
    projectdelete,
    projectfiles,
    runstate,
    ui,
    winvol,
    written,
)
from cutpoint.ui import projects as ui_projects
from cutpoint.ui import ranking as ui_ranking
from cutpoint.ui.common import MAX_KEPT_NAMES
from cutpoint.ui.routes import assistant as assistant_routes
from cutpoint.ui.routes import jobs as jobs_routes
from cutpoint.ui.routes import projects as ui_project_routes

REAL_TRASH_BLOCKER = projectdelete.trash_blocker


@pytest.fixture(autouse=True)
def bin_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in Recycle Bin inside tmp_path: no test ever trashes a real file."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()

    def fake(paths: list[str]) -> None:
        for p in paths:
            shutil.move(p, bin_ / f"{len(list(bin_.iterdir()))}-{Path(p).name}")

    monkeypatch.setattr(projectdelete.send2trash, "send2trash", fake)
    # never probe the host's registry or container state
    monkeypatch.setattr(projectdelete, "trash_blocker", lambda items: None)
    return bin_


def manifest(folder: Path, clips: list[str], *, stamped: bool = True) -> None:
    """``folder``'s manifest.json listing ``clips`` and their ``.srt``, with the stamps
    :func:`folders.save_manifest` records (written last, as a run does); without ``stamped`` as
    an older version wrote it."""
    entries = [{"file": c, "srt": Path(c).with_suffix(".srt").name} for c in clips]
    data = {"generator": "cutpoint", "clips": entries}
    if stamped:
        folders.save_manifest(folder, data)
    else:
        write(folder / "manifest.json", json.dumps(data))


def recorded(path: Path, text: str = "x") -> Path:
    """``path`` written as Cutpoint writes a final or a QA file: recorded in its folder's
    ``.cutpoint-written.json`` (:mod:`cutpoint.written`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    written.save_recorded(path, text.encode(), always=True, by="test")
    return path


def make(name: str = "trip") -> Path:
    """A project with Cutpoint's result files (its finals recorded as Cutpoint writes them), one
    clips folder and a few files of the user's."""
    p = ui.projects_dir() / name
    write(p / "ui" / "meta.json", json.dumps({"name": "My Trip"}))
    write(p / "ui" / "proxy" / "a.mp4", "x" * 1000)
    write(p / "highlights.json", '{"sources": []}')
    write(p / "transcript.txt", "hello")
    write(p / "progress.json", "{}")
    recorded(p / "final.mp4", "v" * 500)
    recorded(p / "final.srt")
    recorded(p / "trip-final.mp4")
    write(p / "clips" / "001_a.mp4", "c" * 100)
    write(p / "clips" / "001_a.srt")
    write(p / "clips" / "002_b.mp4")
    manifest(p / "clips", ["001_a.mp4", "002_b.mp4"])
    stale = write(p / ".clips.cutpoint-lock")  # a lock file a killed run left (never written)
    os.utime(stale, (0, 0))
    write(p / ".clips_ui_20260101-101010.cutpoint-resume" / "resume.json")
    return p


def test_the_plan_names_the_size_and_what_stays(ui_client: TestClient) -> None:
    p = make()
    write(p / "notes.txt", "mine")
    write(p / "clips" / "hand-made.mp4")
    write(p / "staged" / "copy.mp4")
    got = ui_client.get("/api/projects/trip/delete-plan").json()
    assert got["name"] == "My Trip"
    assert got["size"] >= 1600
    assert got["kept_count"] == 3
    assert sorted(got["kept"]) == ["clips/hand-made.mp4", "notes.txt", "staged/"]
    assert got["deleted"] == ["final.mp4", "trip-final.mp4"] and got["deleted_count"] == 2
    assert got["deleted_clips"] == 3 and got["kept_unrecorded"] == ""
    assert p.joinpath("highlights.json").is_file()  # a plan removes nothing


def test_the_plan_of_an_older_version_counts_no_final_or_clip(ui_client: TestClient) -> None:
    """The dialog said it moves "the final videos and exported clips" for a project with no
    record, whose finals and clips stay: the plan counts what goes, and says a final stays
    only because no record lists it."""
    p = ui.projects_dir() / "trip"
    write(p / "ui" / "meta.json", json.dumps({"name": "My Trip"}))
    write(p / "final.mp4", "v")
    write(p / "clips" / "001_a.mp4")
    manifest(p / "clips", ["001_a.mp4"], stamped=False)
    got = ui_client.get("/api/projects/trip/delete-plan").json()
    assert got["deleted_count"] == 0 and got["deleted_clips"] == 0
    assert got["kept_unrecorded"] == projectdelete.NOT_RECORDED and any(
        x.startswith("final.mp4 (") for x in got["kept"]
    )


def test_the_leftovers_of_a_killed_save_are_cutpoints_own(ui_client: TestClient) -> None:
    """The save marker and the ``<name>.<8 hex>.bak`` backups go with the project; a file
    that only looks alike stays."""
    p = make()
    write(p / ".held-outputs.cutpoint-saving", "[]")
    write(p / "highlights.json.0123abcd.bak", "{}")
    write(p / "highlights.json.k3x9_q2z.tmp", "half")
    write(p / "notes.0123.bak", "mine")
    write(p / "render.download.tmp", "mine")
    write(p / "notes.20261203.tmp", "mine")
    got = ui_client.get("/api/projects/trip/delete-plan").json()
    assert sorted(got["kept"]) == ["notes.0123.bak", "notes.20261203.tmp", "render.download.tmp"]


def test_delete_trashes_cutpoints_files_and_keeps_the_rest(
    ui_client: TestClient, bin_dir: Path
) -> None:
    p = make()
    write(p / "notes.txt", "mine")
    write(p / "clips" / "hand-made.mp4")
    write(p / "staged" / "copy.mp4")
    res = ui_client.request("DELETE", "/api/projects/trip", json={})
    assert res.status_code == 200, res.text
    # kept_names: what stayed, relative to the project folder, as the dialog lists it
    assert res.json()["kept"] == 3 and "kept_names" in res.json()
    assert sorted(res.json()["kept_names"]) == ["clips/hand-made.mp4", "notes.txt", "staged/"]
    left = sorted(f.relative_to(p).as_posix() for f in p.rglob("*") if f.is_file())
    assert left == ["clips/hand-made.mp4", "notes.txt", "staged/copy.mp4"]
    assert any("final" in f.name for f in bin_dir.iterdir())
    assert ui_client.get("/api/projects/trip").status_code == 404  # no longer a project


def test_a_project_with_only_cutpoint_files_goes_whole(
    ui_client: TestClient, bin_dir: Path
) -> None:
    p = make()
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert not p.exists()  # the folder goes once it is empty, the run lock file included
    trashed = {f.name.split("-", 1)[1] for f in bin_dir.iterdir()}
    assert trashed >= {"ui", "001_a.mp4", "manifest.json", "final.mp4"}  # clips: file by file
    assert "clips" not in trashed
    assert ui_client.get("/api/projects").json()["projects"] == []
    assert not ui.DELETING


def test_permanent_deletes_without_the_trash(ui_client: TestClient, bin_dir: Path) -> None:
    p = make()
    write(p / "notes.txt", "mine")
    res = ui_client.request("DELETE", "/api/projects/trip", json={"permanent": True})
    assert res.status_code == 200, res.text
    assert not list(bin_dir.iterdir())
    assert [f.name for f in p.iterdir()] == ["notes.txt"]


def test_a_project_made_again_under_the_same_name_keeps_nothing_of_the_deleted_one(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    make()
    make("other")
    app = ui_client.app
    old, other = ui.project_dir("trip"), ui.project_dir("other")
    previews, planners = app.state.previews, app.state.planners
    sources, turns = app.state.sources, app.state.assistant
    undo_seen: dict[Path, object] = {}
    remote: dict[str, bool] = {}
    monkeypatch.setattr(ui_ranking, "_UNDO_SEEN", undo_seen)
    patch_ui(monkeypatch, "_REMOTE", remote)
    for q in (old, other):
        sources.kept[str(q)] = (0.0, [], [], None, [{"path": "x.mp4"}])
        undo_seen[q] = (("k", 1, 1), {"action": "undo", "style": "gaming"})
        remote[str(q)] = True
        turns.turns[f"t-{q.name}"] = (str(q), SimpleNamespace(status="done", cancel=lambda: None))
        previews.outcomes[(q, "h001")] = {"state": "failed", "reason": "x", "ident": "h001-a"}
        previews.done[(q, "h001")] = {"ident": "h001-a", "name": "h001-a"}
        previews.memo[q] = ("sig", {})
        previews.ready_memo[q] = (0.0, "sig", {})
        previews.pruned.add(q)
        planners[q] = object()
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    make()
    p = ui.project_dir("trip")
    assert (p, "h001") not in previews.outcomes and (p, "h001") not in previews.done
    assert p not in previews.memo and p not in previews.ready_memo
    assert p not in previews.pruned and p not in planners
    assert str(p) not in sources.kept and p not in undo_seen and str(p) not in remote
    assert turns.of(str(p)) == []
    # another project keeps what this run knows of it
    assert (other, "h001") in previews.outcomes and (other, "h001") in previews.done
    assert other in previews.memo and other in previews.ready_memo
    assert other in previews.pruned and other in planners
    assert str(other) in sources.kept and other in undo_seen and str(other) in remote
    assert len(turns.of(str(other))) == 1


@pytest.mark.parametrize(
    ("error", "status", "forgotten"),
    [
        (OSError(5, "I/O error"), 500, True),
        (PermissionError(13, "Access is denied", "final.mp4"), 409, True),
        (projectdelete.NoTrash("the trash refused final.mp4"), 409, False),
        (projectdelete.NoTrash("the trash refused final.mp4"), 409, True),
        (None, 200, True),
    ],
    ids=["os-error", "file-in-use", "no-trash", "no-trash-after-a-move", "deleted"],
)
def test_a_delete_that_fails_half_way_forgets_the_project(
    ui_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    error: OSError | None,
    status: int,
    forgotten: bool,
) -> None:
    """A delete that failed after removing files kept this run's state of the project, so a
    project made again under the name saw the deleted one's. A trash refused before anything
    moved removed nothing; one refused after a move (#2023: a trash call per folder) did."""
    p = make()
    app = ui_client.app
    app.state.planners[p] = object()
    app.state.sources.kept[str(p)] = (0.0, [], [], None, [{"path": "x.mp4"}])
    real = projectdelete.remove_items
    plans: list[projectdelete.Plan] = []

    def fail(plan: projectdelete.Plan, *, permanent: bool) -> None:
        plans.append(plan)
        if error is None:
            real(plan, permanent=permanent)
            return
        if forgotten:  # a file went before the error
            (p / "final.mp4").unlink()
            if isinstance(error, projectdelete.NoTrash):
                error.moved = True  # as remove_items sets it
        projectdelete._count_left(plan)  # as remove_items does on a failure: what is left
        raise error

    monkeypatch.setattr(projectdelete, "remove_items", fail)
    res = ui_client.request("DELETE", "/api/projects/trip")
    assert res.status_code == status, res.text
    if isinstance(error, OSError) and not isinstance(error, projectdelete.NoTrash):
        # how much is left, for the page to say (remove_items sets plan.kept on a failure too)
        assert res.json()["kept"] == len(plans[0].kept) > 0
    assert (p not in app.state.planners) is forgotten
    assert (str(p) not in app.state.sources.kept) is forgotten
    assert not ui.DELETING


@pytest.mark.parametrize("refused_at", [0, 1])
def test_a_refused_trash_says_whether_anything_went_before(
    monkeypatch: pytest.MonkeyPatch, refused_at: int
) -> None:
    """#2023 review: the trash now takes several calls, so one refused part-way follows files
    that went: the route must then forget what it kept for the project."""
    p = make()
    plan = projectdelete.make_plan(p)
    real = projectdelete.send2trash.send2trash
    calls: list[int] = []

    def trash(paths: list[str]) -> None:
        calls.append(1)
        if len(calls) > refused_at:
            raise projectdelete.send2trash.TrashPermissionError(paths[0])
        real(paths)

    monkeypatch.setattr(projectdelete.send2trash, "send2trash", trash)
    with pytest.raises(projectdelete.NoTrash) as caught:
        projectdelete.remove_items(plan, permanent=False)
    assert caught.value.moved is bool(refused_at)


def test_a_trash_call_refused_after_its_first_path_went_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2023 review: off Windows send2trash moves the paths of one call one at a time, so a call
    refused at a later path (on another device, say) has moved the first: that counts as moved."""
    p = make()
    plan = projectdelete.make_plan(p)
    real = projectdelete.send2trash.send2trash

    def trash(paths: list[str]) -> None:
        real(paths[:1])
        raise projectdelete.send2trash.TrashPermissionError(paths[1])

    monkeypatch.setattr(projectdelete.send2trash, "send2trash", trash)
    with pytest.raises(projectdelete.NoTrash):
        projectdelete._trash([p / "final.mp4", p / "highlights.json"], plan)
    assert plan.moved is True


def test_a_chat_request_running_during_delete_leaves_no_planner(ui_client: TestClient) -> None:
    make()
    app = ui_client.app
    p = ui.project_dir("trip")
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert not p.exists()
    assert assistant_routes.edge_planner(app, p) is not None  # the running request's call
    assert p not in app.state.planners


def test_permanent_must_be_a_boolean(ui_client: TestClient) -> None:
    make()
    res = ui_client.request("DELETE", "/api/projects/trip", json={"permanent": "yes"})
    assert res.status_code == 400


def test_no_trash_answers_with_a_code_and_deletes_nothing_more(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = make()

    def refuse(paths: list[str]) -> None:
        raise projectdelete.send2trash.TrashPermissionError(paths[0])

    monkeypatch.setattr(projectdelete.send2trash, "send2trash", refuse)
    res = ui_client.request("DELETE", "/api/projects/trip", json={})
    assert res.status_code == 409
    assert res.json()["code"] == "no_trash"
    assert "Trash" in res.json()["detail"]
    assert not ui.DELETING
    assert (p / "highlights.json").is_file()
    res = ui_client.request("DELETE", "/api/projects/trip", json={"permanent": True})
    assert res.status_code == 200, res.text
    assert not p.exists()


def test_a_foreign_manifest_keeps_its_folder(ui_client: TestClient) -> None:
    p = make()
    write(p / "mine" / "manifest.json", json.dumps({"generator": "other", "clips": []}))
    write(p / "mine" / "a.mp4")
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert (p / "mine" / "a.mp4").is_file() and (p / "mine" / "manifest.json").is_file()


def test_an_untouched_clips_folder_goes_whole() -> None:
    p = make()
    plan = projectdelete.make_plan(p)
    assert p / "clips" in plan.items and not any(k.startswith("clips") for k in plan.kept)


@pytest.mark.parametrize("change", ["size", "mtime"])
def test_a_clip_changed_since_cutpoint_wrote_it_stays_with_the_reason(
    ui_client: TestClient, change: str
) -> None:
    p = make()
    clip = p / "clips" / "001_a.mp4"
    if change == "size":
        st = clip.stat()
        write(clip, "trimmed")
        os.utime(clip, ns=(st.st_atime_ns, st.st_mtime_ns))  # only the size tells
    else:
        os.utime(clip, ns=(clip.stat().st_atime_ns, clip.stat().st_mtime_ns + 2_000_000_000))
    plan = ui_client.get("/api/projects/trip/delete-plan").json()
    assert plan["kept"] == [f"clips/001_a.mp4 ({projectdelete.CHANGED})"]
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert sorted(f.name for f in (p / "clips").iterdir()) == ["001_a.mp4"]


@pytest.mark.parametrize("hand_made", [False, True])
def test_a_clip_changed_after_the_plan_stays(hand_made: bool) -> None:
    """With a file of the user's in the folder its clips go one by one, else the folder as one
    path: either way a clip changed between the plan and the removal stays."""
    p = make()
    if hand_made:
        write(p / "clips" / "hand-made.mp4")
    plan = projectdelete.make_plan(p)
    clip = p / "clips" / "001_a.mp4"
    os.utime(clip, ns=(clip.stat().st_atime_ns, clip.stat().st_mtime_ns + 2_000_000_000))
    projectdelete.remove_items(plan, permanent=False)
    left = ["001_a.mp4", "hand-made.mp4"] if hand_made else ["001_a.mp4"]
    assert sorted(f.name for f in (p / "clips").iterdir()) == left


def test_a_file_added_to_a_clips_folder_after_the_plan_stays() -> None:
    p = make()
    plan = projectdelete.make_plan(p)
    assert p / "clips" in plan.items  # it was to go whole
    write(p / "clips" / "added.mp4", "mine")
    projectdelete.remove_items(plan, permanent=True)
    assert [f.name for f in (p / "clips").iterdir()] == ["added.mp4"]


def test_a_file_added_to_a_qa_folder_after_the_plan_stays() -> None:
    """Issue #2018: a ``<clips>_qa`` folder that held only its report and sheets went as one
    path, so a file added between the plan and the removal went with it; the folder is now
    re-listed and only the QA files go when anything else is in it."""
    p = make()
    recorded(p / "clips_qa" / "qa.json", "{}")
    recorded(p / "clips_qa" / "flagged_01.jpg")
    plan = projectdelete.make_plan(p)
    assert p / "clips_qa" in plan.items  # it was to go whole
    write(p / "clips_qa" / "added.txt", "mine")
    projectdelete.remove_items(plan, permanent=True)
    assert [f.name for f in (p / "clips_qa").iterdir()] == ["added.txt"]


@pytest.mark.parametrize("permanent", [False, True])
@pytest.mark.parametrize("moment", ["earlier", "own"])
def test_a_file_added_while_the_folders_go_stays_with_its_folder(
    monkeypatch: pytest.MonkeyPatch, moment: str, permanent: bool
) -> None:
    """Issue #2023: a clips or ``<clips>_qa`` folder that held only Cutpoint's files went in one
    step after its last listing, so a file added after it went too: while an earlier item of the
    plan went (``clips/`` before ``clips_qa/``) or while the folder's own files went. The files
    Cutpoint recorded now go one by one, also to the trash, then the folder with ``os.rmdir``,
    which leaves it when anything else is in it."""
    p = make()
    recorded(p / "clips_qa" / "qa.json", "{}")
    recorded(p / "clips_qa" / "flagged_01.jpg")
    plan = projectdelete.make_plan(p)
    assert {p / "clips", p / "clips_qa"} <= set(plan.items)  # both were to go whole
    added = p / "clips_qa" / "added.txt"
    trigger = "clips" if moment == "earlier" else "qa.json"

    def drop(path: object) -> None:  # a user saves a file into clips_qa at that moment
        if trigger in Path(os.fsdecode(path)).parts and not added.exists():
            write(added, "mine")

    if permanent:
        name = "rmdir" if moment == "earlier" else "unlink"
        real = getattr(os, name)

        def call(path, *args, **kwargs):
            drop(path)
            return real(path, *args, **kwargs)

        monkeypatch.setattr(os, name, call)
    else:
        fake = projectdelete.send2trash.send2trash

        def trash(paths: list[str]) -> None:
            for x in paths:
                drop(x)
            fake(paths)

        monkeypatch.setattr(projectdelete.send2trash, "send2trash", trash)
    projectdelete.remove_items(plan, permanent=permanent)
    assert added.read_text(encoding="utf-8") == "mine"
    assert [f.name for f in (p / "clips_qa").iterdir()] == ["added.txt"]
    assert not (p / "clips").exists()


def test_the_reply_counts_what_is_left(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #2023: the reply counted ``kept`` from the plan, so it said 0 when a clip changed
    after the plan stayed, and with it its folder and the project folder."""
    p = make()
    clip = p / "clips" / "001_a.mp4"
    real = projectdelete.make_plan

    def plan_then_edit(*args, **kwargs) -> projectdelete.Plan:
        plan = real(*args, **kwargs)
        os.utime(clip, ns=(clip.stat().st_atime_ns, clip.stat().st_mtime_ns + 2_000_000_000))
        return plan

    monkeypatch.setattr(projectdelete, "make_plan", plan_then_edit)
    res = ui_client.request("DELETE", "/api/projects/trip", json={"permanent": True})
    assert res.status_code == 200, res.text
    assert res.json() == {
        "deleted": "trip",
        "kept": 1,
        "kept_names": [f"clips/001_a.mp4 ({projectdelete.CHANGED})"],
        "partly_deleted": False,  # a changed clip is the user's: it does not keep it listed
    }
    assert [f.relative_to(p).as_posix() for f in p.rglob("*")] == ["clips", "clips/001_a.mp4"]


@pytest.mark.parametrize("permanent", [False, True])
def test_a_file_added_to_a_folder_of_cutpoints_after_the_plan_stays(permanent: bool) -> None:
    """Finding H2 of the Windows file-safety audit: only clips folders were checked again before
    the removal, so a file added to ``ui/`` (or any folder Cutpoint owns by name) between the
    plan and the removal went with it."""
    p = make()
    plan = projectdelete.make_plan(p)
    assert p / "ui" in plan.items  # it was to go whole
    write(p / "ui" / "notes.txt", "mine")
    write(p / "ui" / "proxy" / "deep" / "mine.mp4", "mine")
    projectdelete.remove_items(plan, permanent=permanent)
    left = sorted(f.relative_to(p).as_posix() for f in p.rglob("*"))
    assert left == ["ui", "ui/notes.txt", "ui/proxy", "ui/proxy/deep", "ui/proxy/deep/mine.mp4"]
    assert sorted(plan.kept) == ["ui/notes.txt", "ui/proxy/deep/"]


@pytest.mark.parametrize("permanent", [False, True])
def test_a_folder_turned_into_a_link_after_the_plan_is_not_followed(
    tmp_path: Path, permanent: bool
) -> None:
    """The files go one by one through the folders the plan recorded: one moved out and linked
    back since (its files keep their size and time) is not entered."""
    p = make()
    plan = projectdelete.make_plan(p)
    elsewhere = tmp_path / "elsewhere"
    (p / "ui" / "proxy").rename(elsewhere)
    link_dir(p / "ui" / "proxy", elsewhere)
    projectdelete.remove_items(plan, permanent=permanent)
    assert (elsewhere / "a.mp4").read_text(encoding="utf-8") == "x" * 1000
    assert [f.name for f in (p / "ui").iterdir()] == ["proxy"]
    assert plan.kept == ["ui/proxy/"]


def test_a_file_saved_over_while_its_removal_is_retried_stays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review of #2023: the stamp was checked once and a locked file then tried again for about
    0.75 s, so a file a program saved over and let go meanwhile went although it changed."""
    p = make()
    plan = projectdelete.make_plan(p)
    target = p / "final.mp4"
    real = Path.unlink
    held: list[Path] = []

    def unlink(self: Path, *args, **kwargs) -> None:
        if self == target and not held:
            held.append(self)
            write(target, "saved again")  # by the player that held it
            raise PermissionError(13, "in use", str(self))
        real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    projectdelete.remove_items(plan, permanent=True)
    assert target.read_text(encoding="utf-8") == "saved again"


def test_a_listed_file_its_path_cannot_find_keeps_its_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review of #2023: a name the listing gives but Win32 cannot find under the plain path (a
    trailing dot or space, a path over MAX_PATH) counted as gone, so ``ui/`` went whole to the
    trash with the user's file in it."""
    p = make()
    plan = projectdelete.make_plan(p)
    odd = write(p / "ui" / "notes.", "mine")
    real = os.path.lexists
    monkeypatch.setattr(os.path, "lexists", lambda x: False if Path(x) == odd else real(x))
    projectdelete.remove_items(plan, permanent=False)
    assert odd.read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize("winerror", [None, 145])
def test_a_folder_that_cannot_be_removed_stays_and_is_counted(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, winerror: int | None
) -> None:
    """Review of #2023: a folder ``os.rmdir`` refuses (held open: PermissionError; Windows still
    finishing a delete in it: 145) stays once its files are gone, and the delete answers 200 and
    counts it (it answered 409 before)."""
    p = make()
    real = os.rmdir

    def rmdir(path, *args, **kwargs) -> None:
        if Path(os.fsdecode(path)) == p / "clips":
            err = PermissionError(13, "in use") if winerror is None else OSError(39, "not empty")
            if winerror:
                err.winerror = winerror  # type: ignore[attr-defined]
            raise err
        real(path, *args, **kwargs)

    monkeypatch.setattr(os, "rmdir", rmdir)
    res = ui_client.request("DELETE", "/api/projects/trip", json={"permanent": True})
    assert res.status_code == 200, res.text
    assert res.json() == {
        "deleted": "trip",
        "kept": 1,
        "kept_names": ["clips/"],
        "partly_deleted": True,  # an own folder that could not go keeps it listed (#2067)
    }
    assert (p / "clips").is_dir() and not list((p / "clips").iterdir())


@pytest.mark.parametrize("failing", ["highlights.json", "visual_check/a.jpg"])
def test_a_file_in_use_stops_the_delete_and_the_project_can_be_deleted_again(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    """Review of #2023: a file that stays locked stops the delete (409) with what comes after it
    still there and counted. ``ui/`` went in name order, before ``visual_check/`` say, so when
    a later item failed the project had left the list (its ``ui/meta.json`` was gone) and could
    not be deleted again; it now goes last. Since #2067 ``ui/`` and ``highlights.json`` go after
    the failure too, and ``ui/meta.json`` is left as the marker of a partly deleted project."""
    p = make()
    write(p / "visual_check" / "a.jpg")
    target = p / failing
    plans: list[projectdelete.Plan] = []
    real_plan = projectdelete.make_plan

    def plan_of_delete(*args, **kwargs) -> projectdelete.Plan:
        plans.append(real_plan(*args, **kwargs))
        return plans[-1]

    monkeypatch.setattr(projectdelete, "make_plan", plan_of_delete)
    real = Path.unlink

    def unlink(self: Path, *args, **kwargs) -> None:
        if self == target:
            raise PermissionError(13, "in use", str(self))
        real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    res = ui_client.request("DELETE", "/api/projects/trip", json={"permanent": True})
    assert res.status_code == 409, res.text
    # the permanent path names the file in use; the reply counts what is left (all of it here)
    assert res.json() == {
        "detail": f"A file is in use ({target.name}); close it and try again.",
        "kept": len(plans[-1].kept),
        "kept_names": plans[-1].kept[:MAX_KEPT_NAMES],
        "partly_deleted": True,
    }
    assert target.is_file() and plans[-1].partly_deleted  # #2067: ui/meta.json is the marker
    assert f"{failing} ({projectdelete.IN_USE})" in plans[-1].kept
    assert not any(k.startswith("ui/meta.json") for k in plans[-1].kept)
    marker = json.loads((p / "ui" / "meta.json").read_text(encoding="utf-8"))
    assert marker["partly_deleted"]["kept"] == plans[-1].kept
    assert [x["id"] for x in ui_client.get("/api/projects").json()["projects"]] == ["trip"]
    # only Delete is available, also where highlights.json stayed: the marker has its stamp
    assert ui_client.get("/api/projects/trip").status_code == 409
    monkeypatch.setattr(Path, "unlink", real)
    assert ui_client.request("DELETE", "/api/projects/trip", json={"permanent": True}).json() == {
        "deleted": "trip",
        "kept": 0,
        "kept_names": [],
        "partly_deleted": False,
    }
    assert not p.exists()


def test_an_srt_goes_only_as_recorded() -> None:
    """The ``.srt`` of a listed clip that the manifest has no stamp for is the user's."""
    p = make()
    write(p / "clips" / "002_b.srt", "mine")  # after the manifest: not recorded
    plan = projectdelete.make_plan(p)
    assert plan.kept == ["clips/002_b.srt"]
    assert {p / "clips" / "001_a.srt", p / "clips" / "manifest.json"} <= set(plan.items)


def test_a_manifest_without_stamps_keeps_the_whole_folder(ui_client: TestClient) -> None:
    p = make()
    manifest(p / "clips", ["001_a.mp4", "002_b.mp4"], stamped=False)
    plan = ui_client.get("/api/projects/trip/delete-plan").json()
    assert plan["kept"] == [f"clips/ ({projectdelete.UNSTAMPED})"]
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert sorted(f.name for f in (p / "clips").iterdir()) == [
        "001_a.mp4", "001_a.srt", "002_b.mp4", "manifest.json",
    ]  # fmt: skip


def test_a_manifest_changed_by_hand_keeps_the_whole_folder() -> None:
    p = make()
    path = p / "clips" / "manifest.json"
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert projectdelete.make_plan(p).kept == [f"clips/ ({projectdelete.UNSTAMPED})"]


def test_a_clip_listed_decomposed_by_hfs_goes() -> None:
    """HFS+ lists an accented name decomposed (NFD) that the manifest recorded composed (NFC),
    so the exact-name check kept the clip after the project was deleted (#1914)."""
    p = ui.projects_dir() / "trip"
    nfc = unicodedata.normalize("NFC", "001_café.mp4")
    write(p / "clips" / nfc, "c" * 10)
    manifest(p / "clips", [nfc])
    # as HFS+ shows it: a rename keeps the size and time recorded
    (p / "clips" / nfc).rename(p / "clips" / unicodedata.normalize("NFD", nfc))
    plan = projectdelete.make_plan(p)
    assert plan.kept == [] and plan.items == [p / "clips"]


@pytest.mark.skipif(sys.platform == "darwin", reason="APFS and HFS+ keep one of the two forms")
def test_the_other_unicode_form_of_a_recorded_clip_next_to_it_stays() -> None:
    p = ui.projects_dir() / "trip"
    nfc = unicodedata.normalize("NFC", "001_café.mp4")
    write(p / "clips" / nfc, "c" * 10)
    manifest(p / "clips", [nfc])
    nfd = p / "clips" / unicodedata.normalize("NFD", nfc)
    shutil.copy2(p / "clips" / nfc, nfd)  # same size and time, a file of the user's
    plan = projectdelete.make_plan(p)
    assert plan.kept == [f"clips/{nfd.name}"]
    assert p / "clips" / nfc in plan.items


def test_a_manifest_cannot_name_a_file_outside_its_folder(
    ui_client: TestClient, tmp_path: Path
) -> None:
    p = make()
    outside = write(tmp_path / "outside.mp4")
    manifest(p / "clips", ["../../outside.mp4", "001_a.mp4"])
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert outside.is_file()


@pytest.mark.parametrize("what", ["run", "clips", "job", "progress"])
def test_a_running_job_or_lock_refuses_with_409(
    ui_client: TestClient, what: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = make()
    if what == "run":
        ctx = folders.swap_lock(p / runstate.LOCK_NAME)
    elif what == "clips":
        ctx = folders.swap_lock(p / "clips")
    elif what == "job":
        job = ui.Job("trip", "clips")  # running until it ends
        ui_client.app.state.jobs.jobs[job.id] = job
        ctx = None
    else:
        ctx = None
        write(
            p / "progress.json",
            json.dumps({"command": "analyze", "status": "running", "pid": 1, "host": "elsewhere"}),
        )
    if ctx is not None:
        with ctx:
            res = ui_client.request("DELETE", "/api/projects/trip")
    else:
        res = ui_client.request("DELETE", "/api/projects/trip")
    assert res.status_code == 409, res.text
    assert (p / "highlights.json").is_file() and (p / "clips" / "001_a.mp4").is_file()


def test_a_job_of_another_project_does_not_refuse(ui_client: TestClient) -> None:
    make()
    job = ui.Job("other", "clips")
    ui_client.app.state.jobs.jobs[job.id] = job
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200


def test_a_link_out_of_the_project_is_not_followed(ui_client: TestClient, tmp_path: Path) -> None:
    p = make()
    elsewhere = tmp_path / "elsewhere"
    write(elsewhere / "precious.mp4")
    write(elsewhere / "highlights.json")
    link_dir(p / "ui" / "linked", elsewhere)  # inside a folder Cutpoint owns
    link_dir(p / "pano_paths", elsewhere)  # a Cutpoint folder that is itself a link
    link_file(p / "events.json", elsewhere / "highlights.json")
    plan = ui_client.get("/api/projects/trip/delete-plan").json()
    assert {"ui/linked/", "pano_paths/", "events.json"} <= set(plan["kept"])
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert (elsewhere / "precious.mp4").is_file() and (elsewhere / "highlights.json").is_file()
    assert (p / "ui" / "linked").exists() and not (p / "ui" / "meta.json").exists()
    assert not (p / "highlights.json").exists() and not (p / "clips").exists()


def test_a_linked_clips_folder_is_not_followed(ui_client: TestClient, tmp_path: Path) -> None:
    p = make()
    elsewhere = tmp_path / "elsewhere"
    write(elsewhere / "001_a.mp4")
    manifest(elsewhere, ["001_a.mp4"])
    link_dir(p / "more_clips", elsewhere)
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert (elsewhere / "001_a.mp4").is_file() and (elsewhere / "manifest.json").is_file()


def test_unknown_project_is_404(ui_client: TestClient) -> None:
    assert ui_client.request("DELETE", "/api/projects/nope").status_code == 404
    assert ui_client.get("/api/projects/nope/delete-plan").status_code == 404


def test_delete_needs_the_session_token(ui_client: TestClient) -> None:
    make()
    res = ui_client.request("DELETE", "/api/projects/trip", headers={"X-Cutpoint-Token": "wrong"})
    assert res.status_code == 403


def test_a_plain_permission_error_is_not_a_missing_trash(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = make()

    def locked(paths: list[str]) -> None:
        raise PermissionError(13, "Access is denied", paths[0])

    monkeypatch.setattr(projectdelete.send2trash, "send2trash", locked)
    res = ui_client.request("DELETE", "/api/projects/trip")
    assert res.status_code == 409
    assert "code" not in res.json() and "in use" in res.json()["detail"]
    assert (p / "highlights.json").is_file() and (p / "clips" / "001_a.mp4").is_file()
    assert not ui.DELETING


def test_a_locked_file_with_a_name_that_is_not_valid_unicode_answers_409(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The message could not be encoded as JSON, so the answer was 500 (#1950)."""
    caplog.set_level(logging.CRITICAL)  # a record with that name cannot be sent by xdist
    p = make()
    name = "bad\udcff.mp4"

    def locked(paths: list[str]) -> None:
        raise PermissionError(13, "Access is denied", name)

    monkeypatch.setattr(projectdelete.send2trash, "send2trash", locked)
    res = ui_client.request("DELETE", "/api/projects/trip")
    assert res.status_code == 409
    assert "A file is in use (bad" in res.json()["detail"]
    assert (p / "final.mp4").is_file()


@pytest.mark.parametrize("kind", ["no_trash", "other"])
def test_the_other_delete_failures_name_a_file_that_is_not_valid_unicode_too(
    ui_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    kind: str,
) -> None:
    caplog.set_level(logging.CRITICAL)
    make()
    name = "bad\udcff.mp4"
    error = (
        projectdelete.NoTrash(f"the trash refused {name}")
        if kind == "no_trash"
        else OSError(5, name)
    )

    def fail(paths: list[str]) -> None:
        raise error

    monkeypatch.setattr(projectdelete.send2trash, "send2trash", fail)
    res = ui_client.request("DELETE", "/api/projects/trip")
    assert res.status_code == (409 if kind == "no_trash" else 500) and "bad" in res.json()["detail"]


@pytest.fixture
def windows_probe(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The Windows probes of :func:`projectdelete.windows_blocker`, answering for a healthy
    fixed drive C: with a 1 GB bin (128 GB volume); a test changes one answer."""
    probe = SimpleNamespace(
        drive=3,
        dos_target=r"\Device\HarddiskVolume3",
        nuke=0,
        mb=1024,
        guid="{1}",
        total_mb=131072,
        used=0,
        policy=(False, None),
        settings_missing=False,
    )
    monkeypatch.setattr(winvol, "mount_root", lambda path: "C:\\")
    monkeypatch.setattr(winvol, "drive_type", lambda root: probe.drive)
    monkeypatch.setattr(winvol, "dos_target", lambda drive: probe.dos_target)
    monkeypatch.setattr(winvol, "volume_total_mb", lambda root: probe.total_mb)
    monkeypatch.setattr(winvol, "bin_used", lambda root: probe.used)
    monkeypatch.setattr(projectdelete, "_policy", lambda: probe.policy)

    def guid(root: str) -> str:
        if probe.guid is None:
            raise OSError("no volume")
        return probe.guid

    def settings(g: str) -> tuple[int, int]:
        if probe.settings_missing:
            raise FileNotFoundError("no bin settings")
        if probe.nuke is None:
            raise PermissionError("denied")
        return probe.nuke, probe.mb

    monkeypatch.setattr(winvol, "volume_guid", guid)
    monkeypatch.setattr(projectdelete, "_bin_settings", settings)
    return probe


MB100 = 100 * 1024**2
ITEM = Path("C:/p/ui")


def test_windows_probe_trusts_a_fixed_drive_with_room(windows_probe: SimpleNamespace) -> None:
    assert projectdelete.windows_blocker([(ITEM, 1024)]) is None
    assert projectdelete.windows_blocker([(ITEM, 900 * 1024**2)]) is None  # under 90% of 1 GB


@pytest.mark.parametrize(
    ("change", "text"),
    [
        ({"drive": 4}, "not a fixed drive"),  # a network drive (removable: the same branch)
        ({"nuke": 1}, "delete files at once"),
        ({"mb": 10}, "bigger than the room"),
        ({"nuke": None}, "cannot tell"),
        ({"guid": None}, "cannot tell"),
        ({"policy": (True, None)}, "Group Policy"),
        ({"used": 1000 * 1024**2}, "bigger than the room"),
        ({"policy": (False, 1), "total_mb": 500}, "bigger than the room"),
    ],
)
def test_windows_probe_refuses_what_the_bin_may_delete_for_good(
    windows_probe: SimpleNamespace, change: dict, text: str
) -> None:
    for k, v in change.items():
        setattr(windows_probe, k, v)
    assert text in projectdelete.windows_blocker([(ITEM, MB100)])


def test_two_items_that_fit_alone_but_not_together_are_refused(
    windows_probe: SimpleNamespace,
) -> None:
    half = 600 * 1024**2  # each under 90% of 1 GB, together over it
    assert projectdelete.windows_blocker([(ITEM, half)]) is None
    assert "bigger than the room" in projectdelete.windows_blocker([(ITEM, half), (ITEM, half)])


def test_a_volume_without_settings_uses_the_windows_default(
    windows_probe: SimpleNamespace,
) -> None:
    windows_probe.settings_missing = True  # 128 GB volume: default bin = 4096 + 90112 * 5 // 100 MB
    assert projectdelete.windows_blocker([(ITEM, 1024**3)]) is None
    assert "bigger than the room" in projectdelete.windows_blocker([(ITEM, 9 * 1024**3)])
    windows_probe.total_mb = 1000  # small volume: 10% = 100 MB, 90 MB usable
    assert projectdelete.windows_blocker([(ITEM, 80 * 1024**2)]) is None
    assert "bigger than the room" in projectdelete.windows_blocker([(ITEM, 95 * 1024**2)])
    assert projectdelete._default_capacity_mb(40960) == 4096
    assert projectdelete._default_capacity_mb(131072) == 4096 + 90112 * 5 // 100


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("\\\\nas\\share\\p\\ui", "network share"),
        ("//nas/share/p/ui", "network share"),
        ("\\\\?\\UNC\\nas\\share\\p\\ui", "network share"),
        ("\\\\localhost\\C$\\p\\ui", "network share"),  # the Shell recycles nothing there either
        ("Z:\\p\\ui", "Z:\\ is not a fixed drive"),  # a mapped network drive
    ],
)
def test_windows_probe_refuses_a_network_share_without_asking_it(
    windows_probe: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, path: str, text: str
) -> None:
    """Issue #1904: the probe resolved the path (``realpath``) before it looked for a share, so
    it asked the share: one that did not answer (WinError 64) gave "cannot tell", and a dead one
    could hang. The spelled path now tells, and nothing is asked before the verdict."""

    def asked(p: str) -> str:
        raise AssertionError(f"asked the storage of {p}")

    windows_probe.drive = 4  # DRIVE_REMOTE
    fake = SimpleNamespace(abspath=ntpath.abspath, splitdrive=ntpath.splitdrive, realpath=asked)
    monkeypatch.setattr(projectdelete, "os", SimpleNamespace(path=fake))
    assert text in projectdelete.windows_blocker([(Path(path), 1)])


def test_a_project_on_a_share_is_refused_before_any_of_its_items_is_asked(
    windows_probe: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review of #1904: only the items found (``lexists``, which asks the share) met the check;
    when the share did not answer none was found, nothing was refused, and Windows would have
    deleted for good what it was given. The project folder as spelled is checked first."""

    def asked(p: str) -> bool:
        raise AssertionError(f"asked the storage of {p}")

    moved: list[str] = []
    monkeypatch.setattr(projectdelete.send2trash, "send2trash", moved.extend)
    monkeypatch.setattr(projectdelete, "trash_blocker", REAL_TRASH_BLOCKER)
    monkeypatch.setattr(projectdelete, "in_container", lambda: False)
    monkeypatch.setattr(projectdelete.sys, "platform", "win32")
    fake = SimpleNamespace(
        abspath=ntpath.abspath,
        splitdrive=ntpath.splitdrive,
        realpath=asked,
        lexists=lambda p: False,
    )
    monkeypatch.setattr(projectdelete, "os", SimpleNamespace(path=fake))
    project = Path("\\\\nas\\share\\cp\\projects\\trip")
    plan = projectdelete.Plan(items=[project / "highlights.json"], sizes=[1], project=project)
    with pytest.raises(projectdelete.NoTrash, match="network share"):
        projectdelete.remove_items(plan, permanent=False)
    assert moved == []


@pytest.mark.parametrize(
    ("target", "blocked"),
    [
        (r"\??\H:\scratch\p", True),
        (r"\Device\HarddiskVolume3", False),
        ("\\Device\\LanmanRedirector\\;Z:000\nas\\share", False),
        ("", False),  # QueryDosDevice failed: behaves as before
    ],
)
def test_windows_probe_refuses_a_subst_drive(
    windows_probe: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, target: str, blocked: bool
) -> None:
    # abspath of a drive path is the same on every OS only on Windows, so make it explicit
    monkeypatch.setattr(projectdelete.os.path, "splitdrive", lambda p: ("X:", p[2:]))
    windows_probe.dos_target = target
    reason = projectdelete.windows_blocker([(Path("X:/p/ui"), 1)])
    if blocked:
        assert "substituted drive (subst)" in reason
    else:
        assert reason is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows subst drives")
def test_a_real_subst_drive_is_refused(tmp_path: Path) -> None:
    import ctypes  # noqa: PLC0415
    import string  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    used = ctypes.windll.kernel32.GetLogicalDrives()  # type: ignore[attr-defined]
    free = [c for i, c in enumerate(string.ascii_uppercase) if not used >> i & 1][::-1]
    if not free:
        pytest.skip("no free drive letter")
    drive = f"{free[0]}:"
    (tmp_path / "p").mkdir()
    try:
        subprocess.run(["subst", drive, str(tmp_path)], check=True, capture_output=True)
    except subprocess.CalledProcessError:
        pytest.skip(f"subst {drive} failed")
    try:
        reason = projectdelete.windows_blocker([(Path(drive + r"\p"), 1)])
        assert reason is not None and "subst" in reason
        assert projectdelete.windows_blocker([(tmp_path / "p", 1)]) != reason
    finally:
        subprocess.run(["subst", drive, "/D"], check=False)


def test_two_items_over_the_limit_together_ask_first_and_move_nothing(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, windows_probe: SimpleNamespace
) -> None:
    p = make()
    write(p / "ui" / "proxy" / "big.mp4", b"x" * 700)
    moved: list[str] = []
    monkeypatch.setattr(projectdelete.send2trash, "send2trash", moved.extend)
    monkeypatch.setattr(projectdelete, "trash_blocker", projectdelete.windows_blocker)
    windows_probe.mb = 1  # 1 MB bin: 90% of it is about 920 KB
    plan = projectdelete.make_plan(p)
    plan.sizes = [600 * 1024] * len(plan.items)  # each alone fits, the sum does not
    with pytest.raises(projectdelete.NoTrash):
        projectdelete.remove_items(plan, permanent=False)
    assert moved == [] and (p / "highlights.json").is_file()


def test_macos_volume_without_a_trash_is_a_missing_trash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    f = write(tmp_path / "x.txt")
    plan = projectdelete.Plan(items=[f], sizes=[1], own={f: folders.entry_stamp(f)})

    def refuse(paths: list[str]) -> None:
        raise OSError("The item can't be moved to the trash on this volume")

    monkeypatch.setattr(projectdelete.send2trash, "send2trash", refuse)
    monkeypatch.setattr(projectdelete, "trash_blocker", lambda items: None)
    monkeypatch.setattr(projectdelete.sys, "platform", "darwin")
    with pytest.raises(projectdelete.NoTrash):
        projectdelete.remove_items(plan, permanent=False)
    monkeypatch.setattr(projectdelete.sys, "platform", "linux")  # other systems: not a NoTrash
    with pytest.raises(OSError) as err:
        projectdelete.remove_items(plan, permanent=False)
    assert not isinstance(err.value, projectdelete.NoTrash) and f.is_file()


@pytest.mark.parametrize(
    ("left", "named"),
    [
        (["b.json"], "b.json"),
        (["b.json", "c.mp4"], None),
        (["a.mp4", "b.json", "c.mp4"], None),
        ([], None),
        (["ui"], None),
    ],
    ids=["one-left", "several-left", "none-gone", "all-gone", "a-folder-left"],
)
def test_a_list_of_paths_names_only_the_one_still_there(
    tmp_path: Path, left: list[str], named: str | None
) -> None:
    """Windows hand check: a trash call of several paths fails with them all as ``filename``,
    and the 409 named the first, usually in the bin already. Only the one path still there is
    named, never a folder (review of #2050: ``ui/`` goes as one path, so a file in use inside
    it left the folder and the 409 said ``A file is in use (ui)``)."""
    paths = [tmp_path / n for n in ("a.mp4", "b.json", "c.mp4", "ui")]
    for x in paths:
        if x.name in left:
            x.mkdir() if x.name == "ui" else x.write_text("x")
    err = PermissionError(None, "The process cannot access the file", [str(x) for x in paths], 32)
    assert ui_project_routes.in_use_name(err) == named


@pytest.mark.parametrize(
    ("held", "named"),
    [
        (["b.json"], "b.json"),
        ([], None),
        (["a.mp4", "c.mp4"], None),
        (["ui"], None),
        (["ui", "c.mp4"], None),
        ("raises", None),
    ],
    ids=["one-held", "none-held", "two-held", "folder-held", "folder-and-file-held", "probe-fails"],
)
def test_of_several_paths_left_the_held_file_is_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, held: list[str] | str, named: str | None
) -> None:
    """Windows hand check: a Recycle Bin delete of a folder's files stops at the first file a
    player holds and leaves the rest, so five paths were left and the 409 named none. The held
    one is named when exactly one left path is held; a folder among the left paths (a file
    inside it may be held too) gives no name; a probe that raises gives no name, never a 500.
    Runs on every platform: the probe is stubbed (the real one is Windows only, see the next
    test), the files are plain temp files and one folder."""
    folder = ["ui"] if "ui" in held else []  # a folder is among the left paths in two rows
    paths = [tmp_path / n for n in ("a.mp4", "b.json", "c.mp4", *folder)]
    for x in paths:
        x.mkdir() if x.name == "ui" else x.write_text("x")

    def probe(path: Path) -> bool:
        if held == "raises":
            raise OSError("cannot probe")
        return path.name in held

    monkeypatch.setattr(ui_project_routes, "is_held", probe)
    err = PermissionError(None, "The process cannot access the file", [str(x) for x in paths], 32)
    assert ui_project_routes.in_use_name(err) == named


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows locks a file against delete")
@pytest.mark.parametrize(
    ("share", "readonly", "held"),
    [(0x3, False, True), (0x7, False, False), (0x7, True, False)],
    ids=["without-share-delete", "full-sharing", "read-only"],
)
def test_is_held_sees_a_file_opened_without_share_delete(
    tmp_path: Path, share: int, readonly: bool, held: bool
) -> None:
    """A real handle, as a player holds a final: opened for reading with ``share`` (0x3 is
    read and write without FILE_SHARE_DELETE, 0x7 adds it). The probe finds only the first held
    (a read-only file, held with full sharing, is refused DELETE access as access denied: not held), a free file and
    a folder are not held, and it changes nothing: size, times and attributes of both files
    are as before."""
    import ctypes  # noqa: PLC0415 - Windows only
    from ctypes import wintypes  # noqa: PLC0415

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
    busy, free = tmp_path / "busy.mp4", tmp_path / "free.mp4"
    busy.write_text("held")
    free.write_text("free")
    if readonly:
        busy.chmod(0o444)

    def snap(path: Path) -> tuple[int, ...]:
        st = os.lstat(path)
        born = getattr(st, "st_birthtime_ns", None) or st.st_ctime_ns
        return (st.st_size, st.st_atime_ns, st.st_mtime_ns, born, st.st_file_attributes)

    before = snap(busy), snap(free)
    # GENERIC_READ, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL
    handle = kernel.CreateFileW(str(busy), 0x80000000, share, None, 3, 0x80, None)
    assert handle not in (None, ctypes.c_void_p(-1).value)
    try:
        assert ui_project_routes.is_held(busy) is held
        assert ui_project_routes.is_held(free) is False
        assert ui_project_routes.is_held(tmp_path) is False
    finally:
        kernel.CloseHandle(handle)
    assert ui_project_routes.is_held(busy) is False  # the probe left no handle behind
    assert (snap(busy), snap(free)) == before
    assert busy.read_text() == "held" and free.read_text() == "free"


def short_name(path: str) -> str:
    """``path`` in its 8.3 short form, as send2trash's legacy Windows backend passes it."""
    from send2trash.win.legacy import get_short_path_name  # noqa: PLC0415 - Windows only

    return get_short_path_name(path)


@pytest.mark.skipif(
    sys.platform != "win32", reason="only Windows sends a folder's files in one trash call"
)
@pytest.mark.parametrize(
    "moved",
    ["all-but-last", "all-but-one-short", "first"],
    ids=["one-left", "one-left-8.3", "several-left"],
)
def test_a_trash_call_of_several_paths_names_only_the_file_in_use(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, bin_dir: Path, moved: str
) -> None:
    """Windows hand check: send2trash's legacy call raises ``WindowsError(None, msg, <all its
    paths>, 32)``, and the 409 named the first of them, usually in the bin already. A file is
    named only when it is the one path of the call still there; given in its 8.3 form (review
    of #2050: ``HIGHLI~1.JSO``) it is named by its long name."""
    p = make()
    if moved == "all-but-one-short" and not any(
        Path(short_name(str(f))).name != f.name for f in (p / "clips").iterdir()
    ):  # decided here: a skip raised in the request's handler reaches the test as a failure
        pytest.skip("this volume has no 8.3 names")
    calls: list[list[str]] = []
    real = projectdelete.send2trash.send2trash

    def locked(paths: list[str]) -> None:
        if len(paths) < 3 or calls:  # one batch fails: the clips folder's files
            real(paths)
            return
        calls.append(paths)
        if moved == "all-but-one-short":
            given = [short_name(x) for x in paths]
            aliased = [x for x, s in zip(paths, given, strict=True) if Path(s).name != Path(x).name]
            calls.append([aliased[0]])  # the one that stays
            real([x for x in paths if x != aliased[0]])
            raise PermissionError(None, "The process cannot access the file", given, 32)
        real(paths[: len(paths) - 1 if moved == "all-but-last" else 1])
        raise PermissionError(None, "The process cannot access the file", paths, 32)

    monkeypatch.setattr(projectdelete.send2trash, "send2trash", locked)
    res = ui_client.request("DELETE", "/api/projects/trip")
    assert res.status_code == 409, res.text
    detail = res.json()["detail"]
    if moved == "first":
        assert detail == "A file is in use; close it and try again."
    else:
        stays = calls[-1][-1]
        assert detail == f"A file is in use ({Path(stays).name}); close it and try again."
        assert stays != calls[0][0] or moved == "all-but-one-short"
    assert "~" not in detail and (p / "ui" / "meta.json").is_file()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (PermissionError(13, "Access is denied", "trip.cutpoint-lock"), 409),
        (OSError(5, "I/O"), 500),
    ],
    ids=["in-use", "other"],
)
def test_a_lock_that_fails_before_removal_sends_no_count(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, error: OSError, status: int
) -> None:
    """Review of #2050: the lock failed before anything was removed, and the reply's ``kept``
    counted only the plan's own kept files, not everything that is still there."""
    p = make()

    @contextlib.contextmanager
    def fail(*args, **kwargs):
        raise error
        yield

    monkeypatch.setattr(folders, "swap_lock", fail)
    res = ui_client.request("DELETE", "/api/projects/trip")
    assert res.status_code == status, res.text
    assert "kept" not in res.json() and (p / "final.mp4").is_file()


@pytest.mark.parametrize("reason", ["on a network share", "a drive is not fixed", "too big"])
def test_a_blocked_trash_asks_first_and_removes_nothing(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    p = make()
    moved: list[str] = []
    monkeypatch.setattr(projectdelete.send2trash, "send2trash", moved.extend)
    monkeypatch.setattr(projectdelete, "trash_blocker", lambda items: reason)
    res = ui_client.request("DELETE", "/api/projects/trip", json={})
    assert res.status_code == 409 and res.json()["code"] == "no_trash"
    assert reason in res.json()["detail"]
    assert moved == [] and (p / "highlights.json").is_file() and (p / "ui" / "meta.json").is_file()
    # the second, explicit confirm deletes for good without the probe
    res = ui_client.request("DELETE", "/api/projects/trip", json={"permanent": True})
    assert res.status_code == 200 and not p.exists()


def test_a_container_has_no_trash(ui_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    p = make()
    monkeypatch.setattr(projectdelete, "trash_blocker", REAL_TRASH_BLOCKER)
    monkeypatch.setattr(projectdelete, "in_container", lambda: True)
    res = ui_client.request("DELETE", "/api/projects/trip", json={})
    assert res.status_code == 409 and res.json()["code"] == "no_trash"
    assert "container" in res.json()["detail"] and (p / "highlights.json").is_file()


def test_a_source_video_of_any_project_is_never_deleted(ui_client: TestClient) -> None:
    p = make()
    other = ui.projects_dir() / "other"
    meta = {"name": "Other", "source": str(p / "ui" / "proxy")}
    write(other / "ui" / "meta.json", json.dumps(meta))
    plan = ui_client.get("/api/projects/trip/delete-plan").json()
    assert "ui/ (used as a source by project Other)" in plan["kept"]
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert (p / "ui" / "proxy" / "a.mp4").is_file()
    assert not (p / "highlights.json").exists() and not (p / "clips").exists()


@pytest.mark.parametrize(("listed", "recorded"), [("NFD", "NFC"), ("NFC", "NFD")])
@pytest.mark.parametrize("source", ["final.mp4", "ui/proxy/a.mp4", "ui/proxy"])
def test_a_source_recorded_in_the_other_unicode_form_stays(
    ui_client: TestClient, listed: str, recorded: str, source: str
) -> None:
    """HFS+ lists a folder decomposed that another project recorded composed (#1914)."""
    p = make()
    p = p.rename(p.with_name(unicodedata.normalize(listed, "Café-が")))
    other = ui.projects_dir() / "other"
    path = p.with_name(unicodedata.normalize(recorded, p.name)) / source
    write(other / "ui" / "meta.json", json.dumps({"name": "Other", "source": str(path)}))
    plan = projectdelete.make_plan(p, ui_projects.protected_sources(p))
    name = "final.mp4" if source == "final.mp4" else "ui/"
    assert f"{name} (used as a source by project Other)" in plan.kept
    assert p / name.rstrip("/") not in plan.items
    assert p / "highlights.json" in plan.items  # the project's own files still go


def test_a_source_listed_by_an_analysis_stays_too(ui_client: TestClient) -> None:
    p = make()
    other = ui.projects_dir() / "cli"
    hl = {"sources": [{"path": str(p / "final.mp4")}], "settings": {}}
    write(other / "highlights.json", json.dumps(hl))
    plan = ui_client.get("/api/projects/trip/delete-plan").json()
    assert "final.mp4 (used as a source by project cli)" in plan["kept"]
    assert plan["deleted"] == ["trip-final.mp4"]


def test_the_run_lock_is_held_while_files_go_and_the_project_is_marked(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = make()
    seen: dict[str, bool] = {}
    real = projectdelete.remove_items

    def spy(plan, *, permanent):
        seen["locked"] = folders.lock_held(p / runstate.LOCK_NAME)
        seen["marked"] = p in ui.DELETING
        with pytest.raises(HTTPException) as err:
            ui.project_dir("trip")
        seen["409"] = err.value.status_code == 409
        real(plan, permanent=permanent)

    monkeypatch.setattr(projectdelete, "remove_items", spy)
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert seen == {"locked": True, "marked": True, "409": True}
    assert not ui.DELETING and not p.exists()


def test_the_jobs_lock_is_free_while_files_go_and_no_job_starts(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Moving GBs to the trash must not hold the jobs lock (#1085, A272); a job request that
    # resolved the folder just before the delete marked it is still refused.
    footage = tmp_path / "footage"
    write(footage / "a.mp4", "x")
    res = ui_client.post("/api/projects", json={"name": "Trip", "source": str(footage)})
    assert res.status_code == 200, res.text
    pid = res.json()["id"]
    moving, release = threading.Event(), threading.Event()
    real = projectdelete.remove_items

    def slow(plan, *, permanent):
        moving.set()
        release.wait(10)
        real(plan, permanent=permanent)

    spawned: list[list[str]] = []

    def no_spawn(job, args):
        spawned.append(args)
        raise OSError("not in tests")

    monkeypatch.setattr(projectdelete, "remove_items", slow)
    monkeypatch.setattr(ui.Jobs, "_popen", staticmethod(no_spawn))
    # as resolved before the delete began: the 409 of project_dir is not seen
    monkeypatch.setattr(jobs_routes, "project_dir", lambda p: ui.projects_dir() / p)
    out: dict[str, int] = {}
    t = threading.Thread(
        target=lambda: out.update(
            code=ui_client.request("DELETE", f"/api/projects/{pid}").status_code
        )
    )
    t.start()
    try:
        assert moving.wait(10)
        lock = ui_client.app.state.jobs.lock
        free = lock.acquire(timeout=1)
        if free:
            lock.release()
        assert free, "the jobs lock is held while the files are moved"
        res = ui_client.post(f"/api/projects/{pid}/jobs", json={"action": "analyze"})
        assert res.status_code == 409, res.text
        assert not spawned
    finally:
        release.set()
        t.join(20)
    assert out == {"code": 200}
    assert not ui.DELETING


def test_a_job_for_a_folder_deleted_after_it_was_resolved_is_refused(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A job request that resolved the folder before a delete and reaches the jobs lock after
    # the delete ended (the mark is gone) must not start on the vanished folder.
    footage = tmp_path / "footage"
    write(footage / "a.mp4", "x")
    res = ui_client.post("/api/projects", json={"name": "Trip", "source": str(footage)})
    assert res.status_code == 200, res.text
    pid = res.json()["id"]
    spawned: list[list[str]] = []

    def no_spawn(job, args):
        spawned.append(args)
        raise OSError("not in tests")

    def deleted_meanwhile() -> None:
        assert ui_client.request("DELETE", f"/api/projects/{pid}").status_code == 200

    monkeypatch.setattr(ui.Jobs, "_popen", staticmethod(no_spawn))
    real_start = ui.Jobs.start

    def start_after_delete(self, *args, **kwargs):
        deleted_meanwhile()  # between the route's resolve and the check under the lock
        return real_start(self, *args, **kwargs)

    monkeypatch.setattr(ui.Jobs, "start", start_after_delete)
    res = ui_client.post(f"/api/projects/{pid}/jobs", json={"action": "analyze"})
    assert res.status_code == 404, res.text
    assert not spawned
    assert not (ui.projects_dir() / pid).exists()


def test_qa_folders_go_and_hud_presets_stay_with_a_reason(ui_client: TestClient) -> None:
    p = make()
    recorded(p / "clips_qa" / "qa.json", "{}")
    recorded(p / "clips_qa" / "flagged_01.jpg")
    write(p / "clips_qa" / "mine.txt")
    write(p / "hud_presets" / "game.json", "{}")
    plan = ui_client.get("/api/projects/trip/delete-plan").json()
    assert sorted(plan["kept"]) == [
        "clips_qa/mine.txt",
        "hud_presets/ (HUD presets you may have edited)",
    ]
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert sorted(f.name for f in p.rglob("*") if f.is_file()) == ["game.json", "mine.txt"]


@pytest.mark.skipif(sys.platform != "win32", reason="NTFS junctions")
def test_junctions_are_listed_and_never_followed(ui_client: TestClient, tmp_path: Path) -> None:
    import _winapi  # noqa: PLC0415

    p = make()
    elsewhere = tmp_path / "elsewhere"
    write(elsewhere / "precious.mp4")
    write(elsewhere / "001_a.mp4")
    manifest(elsewhere, ["001_a.mp4"])
    _winapi.CreateJunction(str(elsewhere), str(p / "ui" / "j"))
    _winapi.CreateJunction(str(elsewhere), str(p / "more_clips"))
    plan = ui_client.get("/api/projects/trip/delete-plan").json()
    assert {"ui/j/", "more_clips/"} <= set(plan["kept"])
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    survivors = sorted(f.name for f in elsewhere.iterdir())
    assert survivors == ["001_a.mp4", "manifest.json", "precious.mp4"]
    assert (p / "ui" / "j").exists() and (p / "more_clips").exists()
    assert not (p / "highlights.json").exists()


# Placeholders of the guide's "Project files" table, filled in as a run would
PLACEHOLDERS = {
    "<label>": "x", "<name>": "trip", "<id>": "run1", "<folder>": "clips",
    "<date>": "20261203", "<time>": "101500",
}  # fmt: skip


def agents_project_files() -> list[str]:
    """The names in the first column of the guide's "Project files" table."""
    text = (Path(__file__).resolve().parents[1] / "src" / "cutpoint" / "guide.md").read_text(
        encoding="utf-8"
    )
    table = text.split("## Project files", 1)[1].split("\n## ", 1)[0]
    names: list[str] = []
    for row in table.splitlines():  # the heading and |---| rows have no backticks
        if row.startswith("|"):
            names += re.findall(r"`([^`]+)`", row.split("|")[1])
    return names


def test_every_project_file_agents_md_names_is_deleted_with_the_project() -> None:
    """A file the table lists but the delete does not know keeps the project folder (#1085).
    The finals there go as Cutpoint writes them: recorded in ``.cutpoint-written.json``."""
    names = agents_project_files()
    assert {"highlights.json", "highlights.before-rerank.json"} <= set(names)  # all rows read
    assert len(names) > 15
    p = ui.projects_dir() / "trip"
    p.mkdir(parents=True)
    for name in names:
        if re.fullmatch(r"\.\w+", name):  # "(or `.fcpxml` / `.otio`)": a suffix, not a file
            continue
        for k, v in PLACEHOLDERS.items():
            name = name.replace(k, v)
        if name.endswith("/"):
            write(p / name / "a.mp4")
        elif projectdelete.FINAL_FILE.fullmatch(name):
            recorded(p / name, "{}")
        elif name == projectfiles.WRITTEN:
            assert (p / name).is_file()  # written with the finals above it in the table
        else:
            write(p / name, "{}")
    clips = sorted(f.name for f in (p / "clips").iterdir() if f.suffix != ".json")
    write(p / "clips" / "001_x.mp4")
    manifest(p / "clips", ["001_x.mp4"])
    assert clips == ["001_x.srt"]
    plan = projectdelete.make_plan(p)
    assert plan.kept == []


def test_a_project_with_a_record_file_is_deleted_whole(
    ui_client: TestClient, bin_dir: Path
) -> None:
    """The record of the finals (``.cutpoint-written.json``) never keeps the project folder."""
    p = make()
    written.save_recorded(p / "final.mp4", b"final video", by="assemble")
    assert (p / projectfiles.WRITTEN).is_file()
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert not p.exists()


def test_the_rerank_backup_is_one_of_the_project_files() -> None:
    assert projectfiles.RERANK_BACKUP in projectdelete.OWN_FILES


# --- sources in the ways a project can have them (#1933)


def reads(name: str, *inputs: Path | str, sources: tuple[Path, ...] = (), **meta) -> Path:
    """A project ``name`` (shown as ``Name``) made from ``inputs``, which found ``sources``."""
    q = ui.projects_dir() / name
    picked = {"source": str(inputs[0]), "inputs": [str(x) for x in inputs]} if inputs else {}
    write(q / "ui" / "meta.json", json.dumps({"name": name.title(), **picked, **meta}))
    if sources:
        hl = {"sources": [{"path": str(s)} for s in sources], "settings": {}}
        write(q / "highlights.json", json.dumps(hl))
    return q


def remap(old: Path | str, new: Path | str, **more) -> None:
    table = {"source_remap": {str(old): str(new)}, **more}
    write(Path(os.environ["CUTPOINT_HOME"]) / "config.json", json.dumps(table))


def plan_of(p: Path) -> projectdelete.Plan:
    return projectdelete.make_plan(p, ui_projects.protected_sources(p))


def gone(plan: projectdelete.Plan) -> set[Path]:
    """Every file the plan removes."""
    return {f for i in plan.items for f in ([i] if i.is_file() else i.rglob("*")) if f.is_file()}


USED = "(used as a source by project Other)"
# the record of the finals: it stays, listed last, while a recorded final it lists stays (as a
# source here), so a later delete still finds that final Cutpoint's
REC = projectfiles.WRITTEN
HELD = f"{REC} ({projectdelete.HELD_RECORD})"  # as the plan lists it


def test_a_video_not_analysed_yet_in_a_picked_project_folder_stays(
    ui_client: TestClient, bin_dir: Path
) -> None:
    p = make()
    reads("other", p)
    plan = ui_client.get("/api/projects/trip/delete-plan").json()
    assert plan["kept"] == [f"final.mp4 {USED}", f"trip-final.mp4 {USED}", HELD]
    assert plan["deleted"] == []
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert sorted(f.name for f in p.iterdir()) == [REC, "final.mp4", "trip-final.mp4", "ui"]


def test_a_clip_in_a_picked_clips_folder_stays_next_to_a_file_added_by_hand() -> None:
    p = make()
    write(p / "clips" / "hand-made.mp4")
    reads("other", p / "clips", sources=(p / "clips" / "hand-made.mp4",))
    plan = plan_of(p)
    assert {f"clips/001_a.mp4 {USED}", f"clips/002_b.mp4 {USED}"} <= set(plan.kept)
    # the rest of the folder goes, as with any file added by hand
    assert {p / "clips" / "001_a.srt", p / "clips" / "manifest.json"} <= set(plan.items)


def test_a_recursive_source_above_the_projects_keeps_videos_and_nothing_else(
    ui_client: TestClient,
) -> None:
    p = make()
    reads("other", ui.projects_dir().parent, recursive=True)
    assert plan_of(p).kept == [f"{n} {USED}" for n in ("clips/", "final.mp4", "trip-final.mp4")] + [
        HELD
    ]
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert sorted(f.name for f in p.iterdir()) == [
        REC,
        "clips",
        "final.mp4",
        "trip-final.mp4",
        "ui",
    ]
    # partly deleted (#2067): listed, and only Delete is available
    assert "trip" in [x["id"] for x in ui_client.get("/api/projects").json()["projects"]]
    assert ui_client.get("/api/projects/trip").status_code == 409


def test_a_source_above_the_projects_that_is_not_recursive_keeps_nothing() -> None:
    p = make()
    reads("other", ui.projects_dir().parent)
    reads("third", ui.projects_dir())
    assert plan_of(p).kept == []


def own_source(where: str, *sources: str) -> Path:
    """A project with a recording in its own folder, which it reads through that folder
    (``own``) or a recursive one above the projects; ``sources`` are those it recorded."""
    p = make()
    write(p / "holiday.mp4")
    source = p if where == "own" else ui.projects_dir().parent
    found = tuple(p / s for s in sources)
    return reads("trip", source, sources=found, recursive=where == "above")


@pytest.mark.parametrize("where", ["own", "above"])
def test_a_project_that_reads_its_own_folder_is_deleted_with_its_finals_and_clips(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    p = own_source(where, "holiday.mp4")
    assert gone(plan_of(p)) == gone(plan_before(p, monkeypatch))
    plan = ui_client.get("/api/projects/trip/delete-plan").json()
    assert plan["deleted"] == ["final.mp4", "trip-final.mp4"]
    assert plan["kept"] == ["holiday.mp4"]
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert [f.name for f in p.iterdir()] == ["holiday.mp4"]


@pytest.mark.parametrize("where", ["own", "above"])
def test_a_project_that_reads_its_own_folder_keeps_its_recordings(where: str) -> None:
    used = "(used as a source by project Trip)"
    p = own_source(where, "final.mp4")  # a recording of that name, analysed
    assert plan_of(p).kept == [f"final.mp4 {used}", "holiday.mp4", HELD]
    (p / "highlights.json").unlink()  # not analysed: any video may be a recording
    assert {f"final.mp4 {used}", f"trip-final.mp4 {used}"} <= set(plan_of(p).kept)


@pytest.mark.parametrize("where", ["own", "above"])
def test_another_project_keeps_the_files_of_one_that_reads_its_own_folder(where: str) -> None:
    p = own_source(where, "holiday.mp4")
    reads("other", p, sources=(p / "holiday.mp4",))
    assert plan_of(p).kept == [f"final.mp4 {USED}", "holiday.mp4", f"trip-final.mp4 {USED}", HELD]


def test_what_the_listing_leaves_out_goes() -> None:
    p = make()
    reads("other", p, exclude=["trip-*"])
    assert plan_of(p).kept == [f"final.mp4 {USED}", HELD]
    reads("other", ui.projects_dir(), recursive=True, exclude=["*/trip/"])
    assert plan_of(p).kept == []
    reads("other", p, kind="360")  # reads .insv and .lrv only
    assert plan_of(p).kept == []


def test_the_filters_an_analysis_recorded_count() -> None:
    p = make()
    other = ui.projects_dir() / "other"
    st = {"inputs": [str(ui.projects_dir())], "recursive": True, "exclude": ["*final*"]}
    write(other / "highlights.json", json.dumps({"sources": [], "settings": st}))
    assert plan_of(p).kept == ["clips/ (used as a source by project other)"]


@pytest.mark.parametrize("recursive", [False, True])
def test_a_video_a_source_folder_links_to_stays(tmp_path: Path, recursive: bool) -> None:
    p = make()
    footage = tmp_path / "footage"
    (footage / "day1").mkdir(parents=True)
    link_file(footage / ("day1" if recursive else ".") / "linked.mp4", p / "clips" / "001_a.mp4")
    reads("other", footage, recursive=recursive)
    assert plan_of(p).kept == [f"clips/ {USED}"]


def test_a_remapped_source_stays_where_it_is_read(tmp_path: Path) -> None:
    p = make()
    remap(tmp_path / "old-disk", p)
    reads("other", sources=(tmp_path / "old-disk" / "final.mp4",))
    assert plan_of(p).kept == [f"final.mp4 {USED}", HELD]
    reads("other", sources=(p / "final.mp4",))  # and where it was recorded
    remap(p, tmp_path / "new-disk")
    write(tmp_path / "new-disk" / "final.mp4")
    assert plan_of(p).kept == [f"final.mp4 {USED}", HELD]


@pytest.mark.parametrize("picked", ["old-disk/trip", "old-disk", "."])
def test_a_remapped_source_folder_is_listed_where_it_is_read(tmp_path: Path, picked: str) -> None:
    """The picked folder, one above it or one above the whole remapped folder."""
    p = make()
    remap(tmp_path / "videos" / "old-disk", ui.projects_dir())
    reads("other", tmp_path / "videos" / picked, recursive=picked != "old-disk/trip")
    kept = [f"final.mp4 {USED}", f"trip-final.mp4 {USED}"]
    assert plan_of(p).kept == ([] if picked == "old-disk/trip" else [f"clips/ {USED}"]) + kept + [
        HELD
    ]


def test_source_remap_exclude_is_not_read_from_the_target(tmp_path: Path) -> None:
    p = make()
    remap(tmp_path / "old-disk", p, source_remap_exclude=["*trip-final*"])
    reads("other", tmp_path / "old-disk")
    assert plan_of(p).kept == [f"final.mp4 {USED}", HELD]


@pytest.mark.parametrize("source", ["final.mp4", "clips/001_a.mp4", "ui/proxy", "."])
def test_a_source_under_another_spelling_is_known_by_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """As a mapped drive and its network path, or two cases on macOS: the paths never match."""
    p = make()
    link_dir(tmp_path / "share", ui.projects_dir())
    monkeypatch.setattr(projectdelete, "source_key", lambda path: os.path.abspath(path))  # noqa: PTH100
    reads("other", tmp_path / "share" / "trip" / source)
    names = {"clips/001_a.mp4": ["clips/"], "ui/proxy": ["ui/"]}
    expected = names.get(source, ["final.mp4"] + (["trip-final.mp4"] if source == "." else []))
    assert plan_of(p).kept == [
        *(f"{n} {USED}" for n in expected),
        *([HELD] if "final.mp4" in expected else []),  # it stays while a final it lists stays
    ]


def test_a_source_typed_in_another_case_stays() -> None:
    p = make()
    typed = p.with_name("TRIP") / "FINAL.mp4"
    if not typed.exists():
        pytest.skip("this disk tells upper and lower case apart")
    reads("other", typed)
    assert plan_of(p).kept == [f"final.mp4 {USED}", HELD]


def test_files_without_inode_numbers_are_not_all_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = make()
    reads("other", write(tmp_path / "a.mp4"))
    monkeypatch.setattr(projectdelete, "_file_id", lambda st: None)
    assert plan_of(p).kept == []


def test_an_item_that_cannot_be_compared_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    p = make()
    reads("other", p / "clips")
    protected = ui_projects.protected_sources(p)
    real = projectdelete.source_key

    def broken(path: str) -> str:
        if path.endswith("trip-final.mp4"):
            raise OSError("unreadable")
        return real(path)

    monkeypatch.setattr(projectdelete, "source_key", broken)
    why = "(could not be compared with the sources of your projects)"
    plan = projectdelete.make_plan(p, protected)
    assert plan.kept == [f"clips/ {USED}", f"trip-final.mp4 {why}", HELD]


def test_a_vanished_item_stays_in_the_plan_as_kept(tmp_path: Path) -> None:
    sources = projectdelete.Sources()
    sources.add(str(write(tmp_path / "a.mp4")), "Other")
    why = projectdelete._why_kept(tmp_path / "gone.mp4", sources, listed=True)
    assert why == "could not be compared with the sources of your projects"


def test_nothing_goes_when_the_projects_cannot_be_listed(
    ui_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = make()
    real = Path.iterdir

    def refuse(self: Path):
        if self == ui.projects_dir():
            raise PermissionError(13, "Permission denied")
        return real(self)

    monkeypatch.setattr(Path, "iterdir", refuse)
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 500
    assert (p / "final.mp4").is_file() and not ui.DELETING


def test_storage_that_may_hang_is_not_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A remap target on a network mount that does not hold the projects is no project file, and
    the old side of a remap entry, often an offline drive, is only compared by its path."""
    p = make()
    nas, videos = tmp_path / "nas", tmp_path / "videos"
    far = [nas, tmp_path / "offline", videos / "usb"]
    table = {
        str(tmp_path / "offline" / "card"): str(tmp_path / "card-copy"),
        str(videos / "usb"): str(p),  # below a source folder
        str(tmp_path / "old-disk"): str(nas),
    }
    remap("", "", source_remap=table)
    reads("other", tmp_path / "old-disk", sources=(tmp_path / "old-disk" / "a.mp4",))
    videos.mkdir()
    if sys.platform != "win32":  # there a symlink needs a privilege
        link_file(videos / "far.mp4", nas / "b.mp4")
    reads("third", videos, recursive=True)

    def is_far(path: str) -> bool:
        return any(Path(path).is_relative_to(f) for f in far)

    real_init = ui_projects._Storage.__init__

    def with_mounts(self, root: Path) -> None:
        real_init(self, root)
        self.mounts, self.home = [str(f) for f in far], None

    monkeypatch.setattr(ui_projects._Storage, "__init__", with_mounts)
    monkeypatch.setattr(projectdelete, "on_fixed_drive", lambda path: not is_far(path))
    asked: list[str] = []

    def record(m: pytest.MonkeyPatch, module, name: str) -> None:
        real = getattr(module, name)

        def call(path, *args, **kwargs):
            if not isinstance(path, int):
                asked.append(os.fsdecode(path))
            return real(path, *args, **kwargs)

        m.setattr(module, name, call)

    with monkeypatch.context() as m:
        for name in ("stat", "lstat", "scandir"):
            record(m, os, name)
        record(m, os.path, "realpath")  # Windows resolves without os.stat
        protected = ui_projects.protected_sources(p)
        touched = [a for a in asked if is_far(a)]
    assert asked and not touched
    # compared all the same: the folder the remap entry leads to is protected
    plan = projectdelete.make_plan(p, protected)
    assert "final.mp4 (used as a source by project Third)" in plan.kept


def test_the_old_side_of_a_remap_on_storage_that_may_hang_still_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = make()
    remap(tmp_path / "offline", ui.projects_dir())
    monkeypatch.setattr(
        ui_projects._Storage, "elsewhere", lambda self, path: Path(path).name == "offline"
    )
    reads("other", sources=(tmp_path / "offline" / "trip" / "final.mp4",))
    assert plan_of(p).kept == [f"final.mp4 {USED}", HELD]
    reads("other", sources=(tmp_path / "offline-2" / "trip" / "final.mp4",))
    assert plan_of(p).kept == []


def test_the_old_side_of_a_remap_on_the_storage_of_the_projects_is_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``cur`` is a link to ``archive`` on a mount that also holds the projects."""
    p = make()
    (tmp_path / "archive").mkdir()
    link_dir(tmp_path / "cur", tmp_path / "archive")
    remap(tmp_path / "cur", ui.projects_dir())
    monkeypatch.setattr(ui_projects._Storage, "remote", lambda self, path: Path(path).name == "cur")
    reads("other", sources=(tmp_path / "archive" / "trip" / "final.mp4",))
    assert plan_of(p).kept == [f"final.mp4 {USED}", HELD]


@pytest.mark.parametrize(
    ("typed", "plain"),
    [
        ("\\\\?\\D:\\a\\b.mp4", "D:\\a\\b.mp4"),
        ("\\\\?\\d:\\a", "d:\\a"),
        ("\\\\?\\UNC\\nas\\share\\b.mp4", "\\\\nas\\share\\b.mp4"),
        ("\\\\?\\unc\\nas\\share", "\\\\nas\\share"),
        ("\\\\nas\\share\\b.mp4", "\\\\nas\\share\\b.mp4"),
        ("D:\\a", "D:\\a"),
        ("\\\\?\\Volume{1}\\a", "\\\\?\\Volume{1}\\a"),
        # a loopback share of a drive names the same file as the drive path (#1982)
        ("\\\\localhost\\H$\\trip\\final.mp4", "H:\\trip\\final.mp4"),
        ("\\\\?\\UNC\\localhost\\h$\\trip\\final.mp4", "h:\\trip\\final.mp4"),
        ("\\\\LOCALHOST\\H$", "H:\\"),
        ("\\\\localhost\\share\\b.mp4", "\\\\localhost\\share\\b.mp4"),
        ("//localhost/H$/trip/final.mp4", "H:\\trip\\final.mp4"),  # Windows takes both slashes
        ("\\\\localhost\\H$x\\a", "\\\\localhost\\H$x\\a"),  # a share, not drive H
    ],
)
def test_the_extended_length_prefix_is_taken_off(
    monkeypatch: pytest.MonkeyPatch, typed: str, plain: str
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    assert projectdelete.plain_path(typed) == plain


def test_a_forward_slash_is_no_separator_to_turn_outside_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert projectdelete.plain_path("//localhost/H$/a") == "//localhost/H$/a"


@pytest.mark.parametrize(
    ("typed", "plain"),
    [
        ("\\\\127.0.0.1\\H$\\cp\\projects\\trip\\final.mp4", "H:\\cp\\projects\\trip\\final.mp4"),
        ("\\\\127.0.0.1\\H$", "H:\\"),
        ("\\\\0--1.ipv6-literal.net\\H$\\cp\\projects\\trip\\final.mp4", None),  # ::1
        ("\\\\localhost.\\H$\\cp\\projects\\trip\\final.mp4", None),
        ("\\\\.\\UNC\\localhost\\H$\\cp\\projects\\trip\\final.mp4", None),
        ("\\\\MYPC\\h$\\cp\\projects\\trip\\final.mp4", "h:\\cp\\projects\\trip\\final.mp4"),
        ("//mypc.home.lan/H$/cp/projects/trip/final.mp4", None),
        ("\\\\127.0.0.1\\share\\trip\\final.mp4", "\\\\localhost\\share\\trip\\final.mp4"),
        ("\\\\nas\\H$\\trip\\final.mp4", "\\\\nas\\H$\\trip\\final.mp4"),
        ("\\\\128.0.0.1\\H$\\a", "\\\\128.0.0.1\\H$\\a"),
    ],
)
def test_a_share_of_this_machine_under_any_of_its_names_is_compared_with_the_projects(
    monkeypatch: pytest.MonkeyPatch, typed: str, plain: str | None
) -> None:
    """Issue #2003: only ``localhost`` was known as this machine, so a source spelled through
    ``127.0.0.1``, ``::1``, ``localhost.``, ``\\\\.\\UNC\\`` or the machine's own name was read
    as another machine's, never compared, and the same file in the project was deleted."""
    plain = plain or "H:\\cp\\projects\\trip\\final.mp4"
    with monkeypatch.context() as m:
        m.setattr(sys, "platform", "win32")
        m.setattr(socket, "gethostname", lambda: "MyPC")
        m.setenv("COMPUTERNAME", "MYPC")
        m.setattr(ui_projects, "os", SimpleNamespace(path=ntpath))
        m.setattr(ui_projects, "unc_path", lambda p: p)
        m.setattr(projectdelete, "on_fixed_drive", lambda path: path[:2].upper() == "H:")
        assert projectdelete.plain_path(typed) == plain
        storage = ui_projects._Storage(Path("H:\\cp\\projects"))
        assert storage.elsewhere(typed) is ("nas" in typed or "128." in typed)


@pytest.mark.parametrize("share_first", [True, False])
def test_a_drive_share_does_not_hide_the_identity_of_a_local_source_folder(
    monkeypatch: pytest.MonkeyPatch, share_first: bool
) -> None:
    """Review of #2003: the drive-share path went in without its file identity and marked its
    folders seen, so a local source in the same folder stopped there and the folder's identity
    was never recorded: a project item spelled another way could go where it stayed before."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(projectdelete, "os", SimpleNamespace(path=ntpath, environ=os.environ))
    monkeypatch.setattr(
        projectdelete.Sources, "_key", lambda self, p: projectdelete.plain_path(p).lower()
    )
    monkeypatch.setattr(projectdelete.Sources, "_identity", staticmethod(lambda p: (0, p)))
    adds = [
        ("\\\\nas\\D$\\cp\\projects\\trip\\ui\\y.mp4", False),  # another computer's D$
        ("D:\\cp\\projects\\trip\\ui\\x.mp4", True),  # a local source in the same folder
    ]
    sources = projectdelete.Sources()
    for path, check in adds if share_first else adds[::-1]:
        sources.add(path, "Other", check=check)
    assert (0, "d:\\cp\\projects\\trip\\ui") in sources.ids


def test_a_drive_share_of_an_unknown_computer_keeps_the_same_path_here(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #2003: this machine under a name it cannot tell without asking the network (its
    address on the network, an alias) was read as another machine's, so the file was deleted.
    A drive's share of any computer now also keeps the same path here, by path alone."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(projectdelete, "source_key", lambda p: projectdelete.plain_path(p).lower())
    monkeypatch.setattr(projectdelete.Sources, "_identity", staticmethod(lambda p: None))
    sources = projectdelete.Sources()
    sources.add("\\\\192.168.1.5\\H$\\cp\\projects\\trip\\final.mp4", "Other", check=False)
    sources.add("\\\\nas\\videos\\trip\\b.mp4", "Other", check=False)  # not a drive's share
    assert sources.holds(Path("H:\\cp\\projects\\trip\\final.mp4")) == "Other"
    assert not any(k.startswith("h:\\videos") for k in sources.paths)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows extended-length paths")
@pytest.mark.parametrize("kind", ["file", "folder"])
def test_a_source_typed_with_the_extended_length_prefix_is_kept(kind: str) -> None:
    """``\\\\?\\D:`` was read as a network place, so nothing was compared (#1948)."""
    p = make()
    target = p / "final.mp4" if kind == "file" else p / "clips"
    reads("other", sources=("\\\\?\\" + str(target),))
    plan = plan_of(p)
    if kind == "file":
        assert f"final.mp4 {USED}" in plan.kept
    else:
        assert not gone(plan) & set(target.rglob("*"))
        assert f"clips/ {USED}" in plan.kept or any(x.startswith("clips") for x in plan.kept)
    assert target.exists()


@pytest.mark.parametrize(
    ("typed", "place"),
    [
        ("D:\\f\\a.mp4", None),
        ("\\\\?\\D:\\f\\a.mp4", None),
        ("\\\\nas\\share\\a.mp4", "\\\\nas"),
        ("\\\\?\\UNC\\nas\\share\\a.mp4", "\\\\nas"),
    ],
)
def test_a_typed_prefix_does_not_change_the_place(
    monkeypatch: pytest.MonkeyPatch, typed: str, place: str | None
) -> None:
    storage = object.__new__(ui_projects._Storage)
    storage.home = None
    with monkeypatch.context() as m:
        m.setattr(sys, "platform", "win32")
        m.setattr(ui_projects, "os", SimpleNamespace(path=ntpath))
        m.setattr(ui_projects, "unc_path", lambda p: p)
        m.setattr(projectdelete, "on_fixed_drive", lambda path: path[:2] == "D:")
        assert storage._place(typed) == place


LOCALHOST_SOURCES = [
    "\\\\localhost\\H$\\cp\\projects\\trip\\final.mp4",
    "//localhost/H$/cp/projects/trip/final.mp4",
    "\\\\?\\UNC\\LocalHost\\h$\\cp\\projects\\trip\\final.mp4",
    "\\\\localhost\\share\\trip\\final.mp4",
    "//LOCALHOST/share/trip/final.mp4",
]


@pytest.mark.parametrize("projects", ["\\\\localhost\\H$\\cp\\projects", "H:\\cp\\projects"])
@pytest.mark.parametrize("source", LOCALHOST_SOURCES)
def test_a_localhost_source_is_compared_with_the_projects(
    monkeypatch: pytest.MonkeyPatch, projects: str, source: str
) -> None:
    """A source on this machine's shares, in any spelling, is asked for its file identity, so the
    same file in the project stays; it was skipped as another machine's (#1982)."""
    with monkeypatch.context() as m:
        m.setattr(sys, "platform", "win32")
        m.setattr(ui_projects, "os", SimpleNamespace(path=ntpath))
        m.setattr(ui_projects, "unc_path", lambda p: p)
        m.setattr(projectdelete, "on_fixed_drive", lambda path: path[:2].upper() == "H:")
        storage = ui_projects._Storage(Path(projects))
        assert not storage.elsewhere(source)
        assert storage.elsewhere("\\\\nas\\share\\trip\\final.mp4")
        assert storage.elsewhere("//nas/H$/cp/projects/trip/final.mp4")


def _localhost_share(path: Path) -> str | None:
    """``path`` through this machine's admin share of its drive, if Windows serves one."""
    drive, rest = os.path.splitdrive(str(path))
    unc = f"\\\\localhost\\{drive[0]}$" + rest if len(drive) == 2 else None
    return unc if unc and Path(unc).is_dir() else None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows admin shares")
@pytest.mark.parametrize(
    ("spell", "kept"),
    [
        (lambda unc: unc, True),
        (lambda unc: unc.replace("\\", "/"), True),
        (lambda unc: "\\\\?\\UNC\\" + unc[2:], True),
        (lambda unc: unc.replace("\\\\localhost\\", "\\\\127.0.0.1\\", 1), True),
        (lambda unc: unc.replace("\\\\localhost\\", f"\\\\{socket.gethostname()}\\", 1), True),
        # perhaps this machine under a name not known here: the same path stays (#2003)
        (lambda unc: unc.replace("\\\\localhost\\", "\\\\nas.invalid\\", 1), True),
        (lambda unc: unc[: -len("final.mp4")] + "other.mp4", False),
    ],
    ids=[
        "backslashes",
        "forward-slashes",
        "extended-length",
        "loopback",
        "machine-name",
        "another-host",
        "another-file",
    ],
)
def test_a_source_on_a_localhost_share_stays_with_the_projects_on_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spell, kept: bool
) -> None:
    """The projects folder and a source both on ``\\\\localhost``: the same file stays (#1982)."""
    if not (projects := _localhost_share(tmp_path)):
        pytest.skip("no admin share of the drive of tmp_path")
    monkeypatch.setenv("CUTPOINT_PROJECTS_DIR", projects + "\\projects")
    config.get_config.cache_clear()
    p = make()
    reads("other", sources=(spell(str(p / "final.mp4")),))
    plan = plan_of(p)
    assert (f"final.mp4 {USED}" in plan.kept) is kept
    assert ((p / "final.mp4") in gone(plan)) is not kept


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("\\\\?\\D:\\projects\\trip\\final.mp4", "D:\\projects\\trip\\final.mp4"),
        ("\\\\?\\UNC\\home\\share\\trip\\final.mp4", "\\\\home\\share\\trip\\final.mp4"),
        ("..\\trip\\final.mp4", "C:\\footage\\..\\trip\\final.mp4"),
        ("\\\\?\\UNC\\nas\\share\\final.mp4", None),  # not where the projects are
    ],
)
def test_a_windows_link_target_is_no_network_path(
    monkeypatch: pytest.MonkeyPatch, target: str, expected: str | None
) -> None:
    """``os.readlink`` gives an absolute target as ``\\\\?\\C:\\...`` there."""
    link = SimpleNamespace(name="a.mp4", path="C:\\footage\\a.mp4", is_symlink=lambda: True)

    def scandir(path: str):
        return contextlib.nullcontext([link])

    fake = SimpleNamespace(path=ntpath, scandir=scandir, readlink=lambda path: target)
    storage = object.__new__(ui_projects._Storage)
    storage.home = "\\\\home"
    with monkeypatch.context() as m:
        m.setattr(sys, "platform", "win32")
        m.setattr(ui_projects, "os", fake)
        m.setattr(projectdelete, "source_key", lambda path: path)
        m.setattr(projectdelete, "on_fixed_drive", lambda path: path[:2] in ("C:", "D:"))
        found = ui_projects._links("C:\\footage", projectdelete.SourceFolder("x"), storage)
    assert found == ([] if expected is None else [expected])


# --- projects whose sources are unknown, and first analyses that stopped (#1942)

FINALS = ["final.mp4", "trip-final.mp4"]


MAY_USE = "(may be used by a damaged project)"


def stopped(name: str, *argv: str, cwd: Path, **more) -> Path:
    """A project with only the ``progress.json`` of the command line ``argv``."""
    q = ui.projects_dir() / name
    rec = {"command": argv[0], "argv": list(argv), "cwd": str(cwd), "status": "interrupted"}
    write(q / "progress.json", json.dumps({**rec, **more}))
    return q


@pytest.mark.parametrize(
    ("file", "text", "why"),
    [
        ("ui/meta.json", '{"name": "Oth', "cannot be read"),
        ("ui/meta.json", "[]", "cannot be read"),
        ("ui/meta.json", '{"inputs": "a.mp4"}', "cannot be read"),
        ("highlights.json", '{"sources": [{"pa', "cannot be read"),
        ("highlights.json", "", "cannot be read"),
        ("highlights.json", "null", "cannot be read"),
        # valid JSON that does not tell its sources (#1951)
        ("highlights.json", "{}", "is incomplete"),
        ("highlights.json", '{"sources": [{"path": 5}]}', "is incomplete"),
        ("highlights.json", '{"sources": [], "settings": {"inputs": "a.mp4"}}', "is incomplete"),
        ("highlights.json", '{"sources": [], "candidates": [1]}', "cannot be read"),
    ],
)
def test_finals_and_clips_stay_while_another_project_is_damaged(
    ui_client: TestClient, file: str, text: str, why: str
) -> None:
    p = make()
    write(reads("other", sources=(p / "holiday.mp4",)) / file, text)
    name = "other" if file == "ui/meta.json" else "Other (folder other)"
    plan = ui_client.get("/api/projects/trip/delete-plan").json()
    assert plan["kept"] == [f"{n} {MAY_USE}" for n in ("clips/", *FINALS)] + [HELD]
    assert plan["damaged"] == [f"project {name}: its {file} {why}"]
    assert plan["damaged_count"] == 1
    assert plan["deleted"] == []
    res = ui_client.request("DELETE", "/api/projects/trip")
    assert res.status_code == 200 and res.json()["kept"] == 4
    assert sorted(f.name for f in p.iterdir()) == [REC, "clips", *FINALS, "ui"]  # the rest went


def test_a_damaged_project_with_an_odd_name_still_opens_the_dialog(ui_client: TestClient) -> None:
    make()
    name = "Bad\udcff\nname"  # not valid Unicode, and a line break
    q = ui.projects_dir() / "other"
    write(q / "ui" / "meta.json", json.dumps({"name": name}))
    write(q / "highlights.json", "{")
    res = ui_client.get("/api/projects/trip/delete-plan")
    assert res.status_code == 200
    assert res.json()["damaged"] == [
        "project Bad? name (folder other): its highlights.json cannot be read"
    ]


def test_a_healthy_project_with_an_odd_name_does_not_break_the_plan(ui_client: TestClient) -> None:
    p = make()
    q = reads("other", p / "final.mp4")
    name = "Bad\udcff\nname"  # not valid Unicode, and a line break
    write(q / "ui" / "meta.json", json.dumps({"name": name, "inputs": [str(p / "final.mp4")]}))
    res = ui_client.get("/api/projects/trip/delete-plan")
    assert res.status_code == 200
    assert res.json()["kept"] == ["final.mp4 (used as a source by project Bad? name)", HELD]


def test_an_odd_name_of_the_project_itself_does_not_break_the_plan(ui_client: TestClient) -> None:
    p = make()
    write(p / "ui" / "meta.json", json.dumps({"name": "Bad\udcff\nname"}))
    res = ui_client.get("/api/projects/trip/delete-plan")
    assert res.status_code == 200
    assert res.json()["name"] == "Bad? name"


def test_a_file_name_that_is_not_valid_unicode_does_not_break_the_plan(
    ui_client: TestClient,
) -> None:
    if sys.platform == "win32":
        pytest.skip("a Windows file name is always valid Unicode")
    p = make()
    try:
        write(p / "bad\udcff.txt")
    except OSError:
        pytest.skip("this system cannot make such a file name")
    res = ui_client.get("/api/projects/trip/delete-plan")
    assert res.status_code == 200
    assert "bad?.txt" in res.json()["kept"]


def test_a_damaged_project_in_a_folder_that_is_not_valid_unicode(ui_client: TestClient) -> None:
    if sys.platform == "win32":
        pytest.skip("a Windows folder name is always valid Unicode")
    make()
    q = Path(os.fsdecode(os.fsencode(ui.projects_dir()) + b"/bad\xff"))
    try:
        write(q / "highlights.json", "{")
    except OSError:
        pytest.skip("this system cannot make such a folder name")
    res = ui_client.get("/api/projects/trip/delete-plan")
    assert res.status_code == 200
    assert res.json()["damaged"] == ["project bad?: its highlights.json cannot be read"]


def test_videos_a_damaged_project_may_use_are_listed_before_files_added_by_hand() -> None:
    p = make()
    write(p / "clips" / "000.mp4")
    write(reads("other") / "highlights.json", "{")
    write(ui.projects_dir() / "third" / "highlights.json", "{")
    videos = ["clips/001_a.mp4", "clips/002_b.mp4", *FINALS]
    plan = plan_of(p)
    assert plan.kept == [*(f"{n} {MAY_USE}" for n in videos), "clips/000.mp4", HELD]
    assert plan.damaged == [  # each reason once
        "project Other (folder other): its highlights.json cannot be read",
        "project third: its highlights.json cannot be read",
    ]
    assert p / "clips" / "manifest.json" in plan.items


@pytest.mark.parametrize("file", ["ui/meta.json", "highlights.json", "progress.json"])
@pytest.mark.parametrize("failures", [1, 1000])
def test_a_locked_file_is_tried_again_and_then_counts_as_damaged(
    monkeypatch: pytest.MonkeyPatch, file: str, failures: int
) -> None:
    p = make()
    if file == "progress.json":
        locked = stopped("other", "analyze", "a.mp4", cwd=p.parent) / file
    else:
        locked = reads("other", sources=(p / "holiday.mp4",)) / file
    real, left = Path.read_text, [failures]

    def read_text(self: Path, *args, **kwargs) -> str:
        if self == locked and left[0]:
            left[0] -= 1
            raise PermissionError(13, "Permission denied")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(cache.time, "sleep", lambda s: None)
    name = "Other (folder other)" if file == "highlights.json" else "other"
    plan = plan_of(p)
    if failures == 1:
        assert plan.kept == plan.damaged == []
    else:
        assert plan.kept == [f"{n} {MAY_USE}" for n in ("clips/", *FINALS)] + [HELD]
        assert plan.damaged == [f"project {name}: its {file} cannot be read"]


def test_many_locked_files_share_one_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    p = make()
    for n in range(20):
        reads(f"other{n:02}", sources=(p / "holiday.mp4",))
    real, tries, slept = Path.read_text, Counter[Path](), []

    def read_text(self: Path, *args, **kwargs) -> str:
        if self.parent.parent.name.startswith("other") or self.parent.name.startswith("other"):
            tries[self] += 1
            raise PermissionError(13, "Permission denied")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(ui_projects.time, "sleep", slept.append)
    assert len(plan_of(p).damaged) == 20
    assert 1.5 < sum(slept) < 2.01
    root = p.parent
    assert tries[root / "other00" / "ui" / "meta.json"] == cache.REPLACE_ATTEMPTS
    assert tries[root / "other19" / "ui" / "meta.json"] == 1
    # its meta.json is unreadable already: no wait for the next file
    assert {tries[root / f"other{n:02}" / "highlights.json"] for n in range(20)} == {1}


def test_a_source_that_cannot_be_checked_keeps_the_videos(monkeypatch: pytest.MonkeyPatch) -> None:
    """An OSError on one source of another project dropped its protection without a word, so
    the plan removed the finals that project reads."""
    p = make()
    reads("other", p, exclude=["trip-*"])
    real = projectdelete.source_key
    mine = os.path.normcase(os.path.abspath(p))  # noqa: PTH100

    def unreadable(path: str) -> str:
        if os.path.normcase(os.path.abspath(path)) == mine:  # noqa: PTH100
            raise OSError(5, "I/O error")
        return real(path)

    monkeypatch.setattr(projectdelete, "source_key", unreadable)
    plan = plan_of(p)
    assert plan.kept == [f"{n} {MAY_USE}" for n in ("clips/", *FINALS)] + [HELD]
    assert plan.damaged == ["project Other (folder other): its sources cannot be checked"]
    assert not {p / f for f in FINALS} & gone(plan)


def test_no_damage_is_reported_when_it_keeps_nothing() -> None:
    p = make()
    for f in (*FINALS, "clips/001_a.mp4", "clips/002_b.mp4"):
        (p / f).unlink()
    write(reads("other") / "highlights.json", "{")
    plan = plan_of(p)
    assert plan.kept == plan.damaged == []


def test_a_project_without_the_files_is_not_damaged() -> None:
    p = make()
    before = plan_of(p)
    (p.parent / "empty").mkdir()
    write(p.parent / "file-named-ui" / "ui", "x")
    reads("new")
    write(p.parent / "cli" / "highlights.json", '{"sources": []}')
    stopped("finished", "analyze", str(p), cwd=p, status="done")
    assert plan_of(p) == before and before.kept == []


@pytest.mark.parametrize("file", ["ui/meta.json", "highlights.json", "progress.json"])
def test_a_damaged_project_can_be_deleted(ui_client: TestClient, file: str) -> None:
    p = make()
    write(p / file, "{")
    assert ui_client.get("/api/projects/trip/delete-plan").json()["kept"] == []
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert not p.exists()


def test_a_project_file_nested_too_deeply_does_not_stop_the_delete(
    ui_client: TestClient,
) -> None:
    """Regression: ``ui/meta.json`` nested past the parser's depth raised RecursionError out of
    the delete, so the project the list marks as damaged could not be deleted."""
    p = make()
    deep = "[" * 100_000 + "]" * 100_000
    with pytest.raises(RecursionError):
        json.loads(deep)  # the guard: this Python really cannot parse it
    write(p / "ui" / "meta.json", deep)
    assert ui_client.get("/api/projects/trip/delete-plan").json()["kept"] == []
    assert ui_client.request("DELETE", "/api/projects/trip").status_code == 200
    assert not p.exists()


@pytest.mark.parametrize(
    ("argv", "kept"),
    [
        (["analyze", "trip/final.mp4"], ["final.mp4"]),
        (["edit", "trip/final.mp4", "--kind", "montage"], ["final.mp4"]),
        (["analyze", "trip"], FINALS),
        (["analyze", "--exclude", "trip-*", "--", "trip"], ["final.mp4"]),
        (["analyze", ".", "--recursive", "--exclude=*/clips/"], FINALS),
        (["analyze", "."], []),
        # a style deleted since
        (["analyze", "trip/final.mp4", "--style", "gone"], ["final.mp4"]),
        (["edit", "--style=gone", "trip/final.mp4"], ["final.mp4"]),
        (["analyze", "trip/final.mp4", "--styl", "gone"], ["final.mp4"]),
        (["edit", "--sty=gone", "trip/final.mp4"], ["final.mp4"]),
        # --s is --sheets, not --style: a healthy run with no inputs
        (["crashes", "--s", "5", "trip"], []),
        (["crashes", "--s=5", "trip"], []),
    ],
)
@pytest.mark.parametrize("status", ["interrupted", "running"])
def test_a_first_analysis_keeps_the_inputs_of_its_command(
    argv: list[str], kept: list[str], status: str
) -> None:
    p = make()
    stopped("other", *argv, cwd=p.parent, status=status)
    used = "(used as a source by project other)"
    assert plan_of(p).kept == [*(f"{n} {used}" for n in kept), *([HELD] if kept else [])]


def test_a_deleted_style_still_ends_the_scan_folders_of_a_360_analysis() -> None:
    p = make()
    argv = ["360", "analyze", "--scan", "trip/clips", "--style", "gone", "other"]
    stopped("other", *argv, cwd=p.parent, command="360 analyze")
    assert plan_of(p).kept == ["clips/ (used as a source by project other)"]


def test_the_inputs_of_a_first_analysis_are_remapped(tmp_path: Path) -> None:
    p = make()
    remap(tmp_path / "old-disk", p.parent)
    q = stopped("other", "analyze", "trip", cwd=tmp_path / "old-disk")
    write(q / "ui" / "meta.json", '{"name": "Other"}')  # names no inputs itself
    assert plan_of(p).kept == [f"{n} {USED}" for n in FINALS] + [HELD]


@pytest.mark.parametrize(
    "text",
    [
        "{}",
        '{"command": ["analyze"], "argv": ["analyze", "a.mp4"], "cwd": "/"}',
        '{"command": {"a": 1}, "argv": ["analyze", "a.mp4"], "cwd": "/"}',
        '{"command": "analyze", "argv": ["analyze", "--help"], "cwd": "/"}',
        '{"command": "analyze", "argv": ["analyze", "a.mp4", "--from-2031"], "cwd": "/"}',
        '{"command": "analyze", "argv": ["analyze"], "cwd": "/"}',
        '{"command": "new-command", "argv": ["new-command"], "cwd": "/"}',
    ],
)
def test_a_first_analysis_with_unknown_inputs_is_damaged(
    text: str, capsys: pytest.CaptureFixture[str]
) -> None:
    p = make()
    other = p.parent / "other"
    write(other / "progress.json", text)
    plan = plan_of(p)
    assert plan.kept == [f"{n} {MAY_USE}" for n in ("clips/", *FINALS)] + [HELD]
    assert plan.damaged == ["project other: its progress.json does not tell its sources"]
    assert capsys.readouterr() == ("", "")  # argparse prints no usage
    reads("other", p / "final.mp4")  # its meta.json tells the inputs
    assert plan_of(p).kept == [f"final.mp4 {USED}", HELD]


def plan_before(p: Path, monkeypatch: pytest.MonkeyPatch) -> projectdelete.Plan:
    """The plan as made before #1933: recorded paths only, compared by path."""
    old: dict[str, str] = {}
    for d in sorted(ui.projects_dir().iterdir()):
        meta = json.loads((d / "ui" / "meta.json").read_text(encoding="utf-8"))
        hl = d / "highlights.json"
        data = json.loads(hl.read_text(encoding="utf-8")) if hl.is_file() else {}
        for x in [*meta.get("inputs", []), *(s["path"] for s in data.get("sources", []))]:
            old.setdefault(unicodedata.normalize("NFC", projectdelete.source_key(x)), d.name)

    def why(item: Path, _protected, *, listed: bool) -> str | None:
        key = unicodedata.normalize("NFC", projectdelete.source_key(str(item)))
        return next((w for s, w in old.items() if s == key or s.startswith(key + os.sep)), None)

    with monkeypatch.context() as m:
        m.setattr(projectdelete, "_why_kept", why)
        return projectdelete.make_plan(p)


def test_no_plan_removes_more_than_before_nor_a_video_a_project_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = random.Random(1933)
    root = ui.projects_dir()
    kept_more = 0
    for _ in range(150):
        shutil.rmtree(root, ignore_errors=True)
        projects = [make(n) for n in ("trip", "Café")]
        for p in projects:
            if rng.random() < 0.5:
                write(p / "clips" / "hand-made.mp4")
            if rng.random() < 0.3:
                write(p / "ui" / "proxy" / "deep" / "b.mov")
        spots = [tmp_path, root, *(p / s for p in projects for s in (
            ".", "clips", "ui", "ui/proxy", "final.mp4", "clips/001_a.mp4", "missing.mp4",
        ))]  # fmt: skip
        old, new = tmp_path / "old-disk", rng.choice([root, *projects, projects[0] / "clips"])
        remap(old, new, source_remap_exclude=rng.choice([[], ["*001*"]]))
        picks = []
        for n in range(rng.randint(1, 3)):
            inputs = [rng.choice([*spots, old, old / "clips"]) for _ in range(rng.randint(1, 2))]
            exclude = rng.choice([[], [], ["*final*"], ["*/clips/"], ["*/trip/*"]])
            recursive = rng.random() < 0.4
            found = tuple(rng.sample(spots, rng.randint(0, 2)))
            reads(f"other{n}", *inputs, sources=found, recursive=recursive, exclude=exclude)
            picks += [(str(x), exclude, recursive) for x in inputs]
        for p in projects:
            before, now = plan_before(p, monkeypatch), plan_of(p)
            assert gone(now) <= gone(before)
            assert not {p / "highlights.json", p / "progress.json"} - set(now.items)
            kept_more += gone(now) != gone(before)
            removed = {f.resolve() for f in gone(now) if "ui" not in f.relative_to(p).parts}
            for x, exclude, recursive in picks:
                try:
                    listed = ui_projects.find_picked([x], exclude, recursive)
                except OSError:
                    continue
                assert not removed & {ui_projects.remap_source(f).resolve() for f in listed}
    assert kept_more > 30
