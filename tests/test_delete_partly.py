"""Delete a project that has to keep something of Cutpoint's (#2067): it stays listed as partly
deleted, its ``ui/meta.json`` a marker of what stayed, so a later delete can remove the rest."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import write
from cutpoint import projectdelete, written
from cutpoint.projectdelete import (
    CHANGED,
    HELD_RECORD,
    IN_USE,
    NOT_RECORDED,
    NOT_REMOVED,
    STOPPED,
    STOPPED_IN_USE,
    UNREAD_LISTED,
    UNREADABLE_RECORD,
)
from cutpoint.projectfiles import WRITTEN
from cutpoint.ui.files import _is_project

MODES = pytest.mark.parametrize("permanent", [False, True], ids=["trash", "permanent"])
USED = "used as a source by project Other"
OLD_META = {
    "name": "Trip",
    "kind": "360",
    "source": "D:/footage",
    "inputs": ["a.mp4", "b.mp4"],
    "style": "travel",
    "detection": {"style": "travel"},
    "clips": "clips_paths",
}


@pytest.fixture(autouse=True)
def bin_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in Recycle Bin inside tmp_path: no test ever trashes a real file."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()

    def fake(paths: list[str]) -> None:
        for p in paths:
            shutil.move(p, bin_ / f"{len(list(bin_.iterdir()))}-{Path(p).name}")

    monkeypatch.setattr(projectdelete.send2trash, "send2trash", fake)
    monkeypatch.setattr(projectdelete, "trash_blocker", lambda items: None)
    # raising=False: the tests also run, and fail, without the marker (#2067)
    monkeypatch.setattr(projectdelete, "_now", lambda: "2026-12-24T10:00:00+00:00", raising=False)
    return bin_


def project(tmp_path: Path, meta: str | None = json.dumps(OLD_META)) -> Path:
    """A project with its analysis; ``meta``: its ``ui/meta.json`` (None: a command-line project
    with no ``ui/``)."""
    p = tmp_path / "trip"
    write(p / "highlights.json", '{"sources": []}')
    if meta is not None:
        write(p / "ui" / "meta.json", meta)
        write(p / "ui" / "proxy" / "a.mp4", "proxy")
    return p


def recorded(path: Path, text: str = "x") -> Path:
    """``path`` written as Cutpoint writes a final or a QA file, recorded in its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    written.save_recorded(path, text.encode(), always=True, by="test")
    return path


def used(*paths: Path) -> projectdelete.Sources:
    """Another project reads ``paths`` as its sources."""
    sources = projectdelete.Sources()
    for path in paths:
        sources.add(str(path), "Other")
    return sources


def delete(
    p: Path, sources: projectdelete.Sources | None = None, *, permanent: bool
) -> projectdelete.Plan:
    plan = projectdelete.make_plan(p, sources)
    projectdelete.remove_items(plan, permanent=permanent)
    projectdelete.remove_folder(p)
    return plan


def names(folder: Path) -> list[str]:
    return sorted(f.name for f in folder.iterdir()) if folder.exists() else []


def marker(p: Path) -> object:
    return json.loads((p / "ui" / "meta.json").read_text(encoding="utf-8"))


@MODES
@pytest.mark.parametrize(
    ("meta", "kept_keys"),
    [
        (json.dumps(OLD_META), {"name": "Trip", "kind": "360"}),
        (None, {}),  # never had ui/meta.json: made
        ("[1, 2]", {}),  # not an object
        ('{"name": "Trip"', {}),  # damaged
    ],
    ids=["meta", "no-ui", "not-an-object", "damaged"],
)
def test_a_final_another_project_uses_leaves_the_project_marked_until_it_can_go(
    tmp_path: Path, bin_dir: Path, permanent: bool, meta: str | None, kept_keys: dict
) -> None:
    """Bug #2067: the delete kept the used final with its record but removed ``ui/`` and
    ``highlights.json``, so the folder was no project and the final could not be deleted from
    Cutpoint again."""
    p = project(tmp_path, meta)
    final = recorded(p / "final.mp4")
    recorded(p / "final.srt")
    plan = projectdelete.make_plan(p, used(final))
    assert plan.will_be_partly_deleted
    projectdelete.remove_items(plan, permanent=permanent)
    projectdelete.remove_folder(p)
    lines = [f"final.mp4 ({USED})", f"{WRITTEN} ({HELD_RECORD})"]
    assert plan.kept == lines and plan.partly_deleted and plan.marker_error is None
    assert names(p) == [WRITTEN, "final.mp4", "ui"] and names(p / "ui") == ["meta.json"]
    at = "2026-12-24T10:00:00+00:00"
    assert marker(p) == {**kept_keys, "partly_deleted": {"at": at, "kept": lines}}
    assert _is_project(p)
    if not permanent and meta is not None:  # the old ui/ is in the trash, whole: restorable
        (trashed,) = [d for d in bin_dir.iterdir() if d.name.endswith("-ui")]
        assert names(trashed) == ["meta.json", "proxy"]
        assert (trashed / "meta.json").read_text(encoding="utf-8") == meta


@MODES
def test_a_later_delete_rewrites_the_marker_while_held_and_then_removes_everything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, permanent: bool
) -> None:
    p = project(tmp_path)
    final = recorded(p / "final.mp4")
    delete(p, used(final), permanent=permanent)
    monkeypatch.setattr(projectdelete, "_now", lambda: "2026-12-25T08:00:00+00:00")
    plan = delete(p, used(final), permanent=permanent)  # still used
    assert plan.partly_deleted and names(p) == [WRITTEN, "final.mp4", "ui"]
    assert marker(p) == {
        "name": "Trip",
        "kind": "360",
        "partly_deleted": {"at": "2026-12-25T08:00:00+00:00", "kept": plan.kept},
    }
    plan = delete(p, permanent=permanent)  # the other project is gone
    assert plan.deleted == ["final.mp4"] and not plan.partly_deleted and not p.exists()


@MODES
def test_a_held_qa_record_leaves_the_project_marked(tmp_path: Path, permanent: bool) -> None:
    p = project(tmp_path)
    qa = p / "clips_qa"
    recorded(qa / "qa.json", "{}")
    sheet = recorded(qa / "flagged_01.jpg")
    write(qa / "notes.txt", "mine")  # the folder stays: its files go one by one
    plan = delete(p, used(sheet), permanent=permanent)
    assert sorted(plan.kept) == [
        f"clips_qa/{WRITTEN} ({HELD_RECORD})",
        f"clips_qa/flagged_01.jpg ({USED})",
        "clips_qa/notes.txt",
    ]
    assert plan.partly_deleted and marker(p)["partly_deleted"]["kept"] == plan.kept


@MODES
def test_a_removal_that_fails_leaves_the_project_marked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, permanent: bool
) -> None:
    """The plan could not know: the outcome decides, from what is on disk."""
    p = project(tmp_path)
    recorded(p / "final.mp4")
    stuck = recorded(p / "zz-final.mp4")
    real_unlink, real_trash = Path.unlink, projectdelete.send2trash.send2trash

    def unlink(self: Path, *a, **k) -> None:
        if self == stuck:
            raise OSError(5, "I/O error", str(self))
        real_unlink(self, *a, **k)

    def trash(paths: list[str]) -> None:
        if str(stuck) in paths:  # on Windows one call for both finals: neither goes
            raise OSError(5, "I/O error", str(stuck))
        real_trash(paths)

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(projectdelete.send2trash, "send2trash", trash)
    plan = projectdelete.make_plan(p)
    assert not plan.will_be_partly_deleted
    with pytest.raises(OSError, match="I/O"):
        projectdelete.remove_items(plan, permanent=permanent)
    # the record, for the next try: it lists the final that stays (to the trash on Windows
    # final.mp4 stays too, not reached: one call for both)
    assert (
        f"zz-final.mp4 ({NOT_REMOVED})" in plan.kept and f"{WRITTEN} ({HELD_RECORD})" in plan.kept
    )
    assert all(k.endswith(")") for k in plan.kept)  # each with its reason
    assert plan.partly_deleted and marker(p)["partly_deleted"]["kept"] == plan.kept
    assert not (p / "highlights.json").exists() and names(p / "ui") == ["meta.json"]
    assert _is_project(p)


@MODES
@pytest.mark.parametrize("case", ["changed", "unreadable record"])
def test_only_files_of_yours_leave_no_project(tmp_path: Path, permanent: bool, case: str) -> None:
    """A final changed since, or one whose record Cutpoint cannot read: nothing a later delete
    could do differently, so the folder stays with them and is no project."""
    p = project(tmp_path)
    final = recorded(p / "final.mp4", "video")
    recorded(p / "final.srt")  # goes, and with "changed" the record too
    if case == "changed":
        final.write_text("edited", encoding="utf-8")
    else:
        (p / WRITTEN).write_bytes((p / WRITTEN).read_bytes()[:-3])
    plan = delete(p, permanent=permanent)
    assert not plan.will_be_partly_deleted and not plan.partly_deleted
    if case == "changed":
        assert plan.kept == [f"final.mp4 ({CHANGED})"] and names(p) == ["final.mp4"]
    else:
        assert sorted(plan.kept) == [
            f"{WRITTEN} ({UNREADABLE_RECORD})",
            f"final.mp4 ({UNREAD_LISTED})",
            f"final.srt ({UNREAD_LISTED})",
        ]
        assert names(p) == [WRITTEN, "final.mp4", "final.srt"]
    assert not _is_project(p)


@MODES
def test_a_stale_marker_never_causes_a_deletion(tmp_path: Path, permanent: bool) -> None:
    """The marker is only shown: the delete acts on a fresh plan."""
    stale = {
        "partly_deleted": {"at": "2026-12-01T00:00:00+00:00", "kept": ["mine.mp4", "final.mp4"]}
    }
    p = project(tmp_path, json.dumps(stale))
    write(p / "mine.mp4", "mine")
    write(p / "final.mp4", "an older version's")
    plan = delete(p, permanent=permanent)
    assert plan.kept == [f"final.mp4 ({NOT_RECORDED})", "mine.mp4"] and not plan.partly_deleted
    assert names(p) == ["final.mp4", "mine.mp4"]
    assert (p / "mine.mp4").read_text(encoding="utf-8") == "mine"


@MODES
def test_a_marker_that_cannot_be_written_changes_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, permanent: bool
) -> None:
    p = project(tmp_path)
    final = recorded(p / "final.mp4")

    def read_only(*a, **k) -> None:
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(projectdelete.cache, "save_json", read_only)
    plan = delete(p, used(final), permanent=permanent)
    assert plan.marker_error == "Read-only file system" and not plan.partly_deleted
    # nothing of the project's identity goes without the marker: it stays the project it was
    assert names(p) == [WRITTEN, "final.mp4", "highlights.json", "ui"]
    assert names(p / "ui") == ["meta.json", "proxy"] and _is_project(p)
    assert json.loads((p / "ui" / "meta.json").read_text(encoding="utf-8")) == OLD_META
    assert set(plan.kept) == {
        f"final.mp4 ({USED})",
        f"{WRITTEN} ({HELD_RECORD})",
        f"highlights.json ({STOPPED})",
        f"ui/meta.json ({STOPPED})",
        f"ui/proxy/a.mp4 ({STOPPED})",
    }


@MODES
def test_a_failed_removal_and_a_marker_that_cannot_be_written_leave_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, permanent: bool
) -> None:
    """Review of #2068: ``ui/`` and ``highlights.json`` went although the marker failed (a full
    disk), so only the record and the final in use were left: no project, nothing to delete
    them from."""
    p = project(tmp_path)
    stuck = recorded(p / "final.mp4")
    real_unlink, real_trash = Path.unlink, projectdelete.send2trash.send2trash

    def unlink(self: Path, *a, **k) -> None:
        if self == stuck:
            raise PermissionError(13, "in use", str(self))
        real_unlink(self, *a, **k)

    def trash(paths: list[str]) -> None:
        if str(stuck) in paths:
            raise PermissionError(13, "in use", str(stuck))
        real_trash(paths)

    def full(*a, **k) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(projectdelete.send2trash, "send2trash", trash)
    monkeypatch.setattr(projectdelete.cache, "save_json", full)
    plan = projectdelete.make_plan(p)
    with pytest.raises(PermissionError):
        projectdelete.remove_items(plan, permanent=permanent)
    assert plan.marker_error == "No space left on device" and not plan.partly_deleted
    assert names(p) == [WRITTEN, "final.mp4", "highlights.json", "ui"] and _is_project(p)
    assert json.loads((p / "ui" / "meta.json").read_text(encoding="utf-8")) == OLD_META


@MODES
def test_a_meta_json_changed_after_the_plan_is_never_written_over(
    tmp_path: Path, bin_dir: Path, permanent: bool
) -> None:
    """Review of #2068: the marker replaced a ``ui/meta.json`` edited after the plan, and to
    the trash no copy of the edit went to the bin. It stays as any changed file does."""
    p = project(tmp_path)
    final = recorded(p / "final.mp4")
    plan = projectdelete.make_plan(p, used(final))
    edited = '{"name": "Renamed", "notes": "typed by hand"}'
    write(p / "ui" / "meta.json", edited)
    projectdelete.remove_items(plan, permanent=permanent)
    assert (p / "ui" / "meta.json").read_text(encoding="utf-8") == edited
    assert plan.marker_error and "changed" in plan.marker_error and not plan.partly_deleted
    assert names(p) == [WRITTEN, "final.mp4", "ui"] and names(p / "ui") == ["meta.json"]
    assert not any(f.name.endswith("meta.json") for f in bin_dir.iterdir())


@pytest.mark.parametrize(
    ("refused", "meta"),
    [("activity.json", None), ("transcript.txt", json.dumps(OLD_META))],
    ids=["first-item-no-ui", "later-item"],
)
def test_a_refused_trash_leaves_no_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refused: str, meta: str | None
) -> None:
    """Review of #2068: a refused trash moves nothing more, and the files that make the folder
    a project go last, so they still stand: nothing to mark (a project made on the command
    line gained one that listed its analysis as kept)."""
    p = project(tmp_path, meta)
    final = recorded(p / "final.mp4")
    write(p / "activity.json", "{}")
    write(p / "transcript.txt", "hello")
    real_trash = projectdelete.send2trash.send2trash

    def trash(paths: list[str]) -> None:  # on Windows one call: activity.json stays too
        if any(Path(x).name == refused for x in paths):
            raise projectdelete.send2trash.TrashPermissionError(paths[0])
        real_trash(paths)

    monkeypatch.setattr(projectdelete.send2trash, "send2trash", trash)
    plan = projectdelete.make_plan(p, used(final))
    with pytest.raises(projectdelete.NoTrash):
        projectdelete.remove_items(plan, permanent=False)
    assert not plan.partly_deleted and plan.marker is None
    assert (p / "highlights.json").is_file() and _is_project(p)
    assert names(p / "ui") == ([] if meta is None else ["meta.json", "proxy"])
    if meta is not None:
        assert json.loads((p / "ui" / "meta.json").read_text(encoding="utf-8")) == OLD_META


@MODES
def test_the_folder_is_a_project_at_every_step_of_the_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, permanent: bool
) -> None:
    """``ui/meta.json`` and ``highlights.json`` go last, the marker in between: a delete killed
    at any step leaves the old project or the marked one, never a folder that is neither."""
    p = project(tmp_path)
    final = recorded(p / "final.mp4")
    write(p / "transcript.txt", "hello")
    states: list[tuple[str, bool]] = []
    real_unlink, real_rmdir = Path.unlink, os.rmdir
    real_trash = projectdelete.send2trash.send2trash

    def watch(name: str) -> None:
        states.append((name, _is_project(p)))

    def unlink(self: Path, *a, **k) -> None:
        watch(self.name)
        real_unlink(self, *a, **k)
        watch(self.name)

    def rmdir(path, *a, **k) -> None:
        watch(os.fsdecode(path))
        real_rmdir(path, *a, **k)
        watch(os.fsdecode(path))

    def trash(paths: list[str]) -> None:
        watch(str(paths))
        real_trash(paths)
        watch(str(paths))

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(os, "rmdir", rmdir)
    monkeypatch.setattr(projectdelete.send2trash, "send2trash", trash)
    plan = delete(p, used(final), permanent=permanent)
    assert plan.partly_deleted and not (p / "highlights.json").exists()
    assert states and [s for s in states if not s[1]] == []
    assert len(states) >= 6  # transcript.txt, ui/ and highlights.json went, each by a call


def test_the_marker_folder_a_killed_delete_left_goes_with_the_next(tmp_path: Path) -> None:
    """To the trash the marker is written into ``.ui.cutpoint-tmp/`` first: one a delete killed
    before it moved in is Cutpoint's own, and the next delete removes it."""
    p = project(tmp_path)
    write(p / projectdelete.STAGING / "meta.json", "{}")
    plan = delete(p, permanent=False)
    assert plan.kept == [] and not p.exists()


@MODES
def test_a_folder_named_like_the_staging_one_made_after_the_plan_is_never_touched(
    tmp_path: Path, bin_dir: Path, permanent: bool
) -> None:
    """Review of #2068: to the trash the marker was staged in a ``.ui.cutpoint-tmp/`` made after
    the plan: its ``meta.json`` was written over and its other files moved into ``ui/``. It is
    not the delete's: it stays as it is, and so do ``ui/`` and ``highlights.json``."""
    p = project(tmp_path)
    final = recorded(p / "final.mp4")
    plan = projectdelete.make_plan(p, used(final))
    staging = p / projectdelete.STAGING
    write(staging / "meta.json", '{"mine": true}')
    write(staging / "my.txt", "mine")
    projectdelete.remove_items(plan, permanent=permanent)
    assert names(staging) == ["meta.json", "my.txt"]
    assert (staging / "meta.json").read_text(encoding="utf-8") == '{"mine": true}'
    assert (staging / "my.txt").read_text(encoding="utf-8") == "mine"
    if permanent:  # no staging for good: the marker goes over ui/meta.json
        assert plan.partly_deleted and names(p / "ui") == ["meta.json"]
    else:
        assert plan.marker_error == f"a folder named {projectdelete.STAGING} is in the way"
        assert not plan.partly_deleted and (p / "highlights.json").is_file()
        assert names(p / "ui") == ["meta.json", "proxy"] and marker(p) == OLD_META
        assert not any("my.txt" in f.name or f.name.endswith("tmp") for f in bin_dir.iterdir())


def test_a_link_named_like_the_staging_folder_is_not_followed(tmp_path: Path) -> None:
    p = project(tmp_path)
    final = recorded(p / "final.mp4")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    plan = projectdelete.make_plan(p, used(final))
    try:
        (p / projectdelete.STAGING).symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pytest.skip("no symlinks here")
    projectdelete.remove_items(plan, permanent=False)
    assert names(elsewhere) == [] and (p / projectdelete.STAGING).is_symlink()
    assert plan.marker_error and not plan.partly_deleted and (p / "highlights.json").is_file()


def stuck(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    """``path`` is in use: it can be neither deleted nor sent to the trash."""
    real_unlink, real_trash = Path.unlink, projectdelete.send2trash.send2trash

    def unlink(self: Path, *a, **k) -> None:
        if self == path:
            raise PermissionError(13, "in use", str(self))
        real_unlink(self, *a, **k)

    def trash(paths: list[str]) -> None:
        if str(path) in paths:
            raise PermissionError(13, "in use", str(path))
        real_trash(paths)

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(projectdelete.send2trash, "send2trash", trash)
    monkeypatch.setattr(projectdelete.cache.time, "sleep", lambda s: None)  # no retry waits


@MODES
@pytest.mark.parametrize("held", [True, False], ids=["held-final", "nothing-else-held"])
def test_a_highlights_json_in_use_is_in_the_marker_with_its_stamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, permanent: bool, held: bool
) -> None:
    """The project list lets a ``highlights.json`` win over the marker (a new analysis): one the
    delete could not remove is told apart by the stamp the marker records."""
    p = project(tmp_path)
    final = recorded(p / "final.mp4")
    real_unlink, real_trash = Path.unlink, projectdelete.send2trash.send2trash
    stuck(monkeypatch, p / "highlights.json")
    plan = projectdelete.make_plan(p, used(final) if held else None)
    with pytest.raises(PermissionError):
        projectdelete.remove_items(plan, permanent=permanent)
    st = (p / "highlights.json").lstat()
    stamp = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    assert projectdelete.highlights_stamp(p) == stamp
    mark = marker(p)["partly_deleted"]
    assert mark["highlights"] == stamp and mark["kept"] == plan.kept
    assert f"highlights.json ({IN_USE})" in plan.kept and plan.partly_deleted
    monkeypatch.setattr(Path, "unlink", real_unlink)  # closed, and the other project is gone
    monkeypatch.setattr(projectdelete.send2trash, "send2trash", real_trash)
    plan = delete(p, permanent=permanent)
    assert plan.kept == [] and not p.exists()


@MODES
def test_a_marker_has_no_highlights_stamp_when_highlights_json_went(
    tmp_path: Path, permanent: bool
) -> None:
    p = project(tmp_path)
    final = recorded(p / "final.mp4")
    delete(p, used(final), permanent=permanent)
    assert "highlights" not in marker(p)["partly_deleted"]
    assert projectdelete.highlights_stamp(p) is None


@MODES
def test_a_stale_marker_with_a_highlights_stamp_never_causes_a_deletion(
    tmp_path: Path, permanent: bool
) -> None:
    p = project(tmp_path, None)
    stale = {"at": "x", "kept": ["mine.mp4"], "highlights": {"size": 1, "mtime_ns": 1}}
    write(p / "ui" / "meta.json", json.dumps({"partly_deleted": stale}))
    write(p / "mine.mp4", "mine")
    plan = delete(p, permanent=permanent)
    assert plan.kept == ["mine.mp4"] and names(p) == ["mine.mp4"]


def test_a_marker_replaced_meanwhile_is_not_written_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rewrite (``highlights.json`` stayed) writes only over the marker this delete wrote."""
    p = project(tmp_path)
    final = recorded(p / "final.mp4")
    stuck(monkeypatch, p / "highlights.json")
    real_remove = projectdelete._remove

    def remove(items: list[Path], plan: projectdelete.Plan, **k) -> None:
        if p / "highlights.json" in items:  # an analysis started meanwhile wrote its own
            write(p / "ui" / "meta.json", '{"name": "New"}')
        real_remove(items, plan, **k)

    monkeypatch.setattr(projectdelete, "_remove", remove)
    plan = projectdelete.make_plan(p, used(final))
    with pytest.raises(PermissionError):
        projectdelete.remove_items(plan, permanent=True)
    assert marker(p) == {"name": "New"}
    assert plan.marker_error == "ui/meta.json is no longer the marker this delete wrote"
    assert plan.marker_reason_short == plan.marker_error


def checked(tmp_path: Path) -> Path:
    """The project of the Windows hand check 2 (#2067): finals and their subtitles with their
    record, the analysis, ``ui/``."""
    p = project(tmp_path)
    recorded(p / "final.mp4")
    recorded(p / "final.srt")
    write(p / "progress.json", "{}")
    write(p / "transcript.txt", "words")
    return p


@MODES
@pytest.mark.parametrize("error", [PermissionError, OSError], ids=["in-use", "other-error"])
@pytest.mark.parametrize("failing", ["final.mp4", "progress.json"])
def test_what_a_failed_removal_left_is_listed_with_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, permanent: bool, error: type, failing: str
) -> None:
    """Windows hand check of #2068 (D1): with ``final.mp4`` in use the delete stopped there, and
    ``final.srt``, ``progress.json``, ``transcript.txt`` and the record stayed listed without a
    reason, so a person could not tell why they stayed. Each now says why: the file that
    failed, the files the delete did not reach, and the record while a file it lists stays
    (else it was not reached either)."""
    p = checked(tmp_path)
    target = p / failing
    real_unlink, real_trash = Path.unlink, projectdelete.send2trash.send2trash

    def fail() -> OSError:
        return error(13 if error is PermissionError else 5, "refused", str(target))

    def unlink(self: Path, *a, **k) -> None:
        if self == target:
            raise fail()
        real_unlink(self, *a, **k)

    def trash(paths: list[str]) -> None:
        if str(target) in paths:
            raise fail()
        real_trash(paths)

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(projectdelete.send2trash, "send2trash", trash)
    monkeypatch.setattr(projectdelete.cache.time, "sleep", lambda s: None)
    plan = projectdelete.make_plan(p)
    with pytest.raises(error):
        projectdelete.remove_items(plan, permanent=permanent)
    own = IN_USE if error is PermissionError else NOT_REMOVED
    stopped = STOPPED_IN_USE if error is PermissionError else STOPPED
    # to the trash on Windows the top-level files go in one call: the finals did not go first
    one_call = sys.platform == "win32" and not permanent
    if failing == "final.mp4" or one_call:
        lines = [
            f"final.mp4 ({own if failing == 'final.mp4' else stopped})",
            f"final.srt ({stopped})",
            f"progress.json ({own if failing == 'progress.json' else stopped})",
            f"transcript.txt ({stopped})",
            f"{WRITTEN} ({HELD_RECORD})",  # it lists the finals that stay
        ]
    else:  # the finals went before: the record lists nothing that stays
        lines = [f"progress.json ({own})", f"transcript.txt ({stopped})", f"{WRITTEN} ({stopped})"]
    assert plan.kept == lines and plan.partly_deleted
    assert marker(p)["partly_deleted"]["kept"] == lines  # exactly the reply's lines
    assert not (p / "highlights.json").exists() and names(p / "ui") == ["meta.json"]
    monkeypatch.setattr(Path, "unlink", real_unlink)  # closed: the next delete removes all
    monkeypatch.setattr(projectdelete.send2trash, "send2trash", real_trash)
    plan = delete(p, permanent=permanent)
    assert plan.kept == [] and not p.exists()


def test_a_windows_trash_call_that_moves_none_names_no_file_it_cannot_tell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Windows the top-level files go in one trash call, which moves none of them when one is
    held and names them all: which one is in use is not known, so none is said to be."""
    p = checked(tmp_path)
    real_trash = projectdelete.send2trash.send2trash
    held = str(p / "final.mp4")

    def trash(paths: list[str]) -> None:
        if held in paths:
            raise PermissionError(None, "The process cannot access the file", paths, 32)
        real_trash(paths)

    monkeypatch.setattr(projectdelete.send2trash, "send2trash", trash)
    plan = projectdelete.make_plan(p)
    monkeypatch.setattr(projectdelete, "sys", SimpleNamespace(platform="win32"))
    with pytest.raises(PermissionError):
        projectdelete.remove_items(plan, permanent=False)
    assert plan.kept == [
        f"final.mp4 ({STOPPED_IN_USE})",
        f"final.srt ({STOPPED_IN_USE})",
        f"progress.json ({STOPPED_IN_USE})",
        f"transcript.txt ({STOPPED_IN_USE})",
        f"{WRITTEN} ({HELD_RECORD})",
    ]
    assert marker(p)["partly_deleted"]["kept"] == plan.kept
    monkeypatch.setattr(projectdelete.send2trash, "send2trash", real_trash)
    assert delete(p, permanent=False).kept == [] and not p.exists()


def _edit_meta(p: Path, mp: pytest.MonkeyPatch) -> None:
    write(p / "ui" / "meta.json", '{"name": "Renamed"}')


def _meta_a_folder(p: Path, mp: pytest.MonkeyPatch) -> None:
    (p / "ui" / "meta.json").unlink()
    (p / "ui" / "meta.json").mkdir()


def _staging_there(p: Path, mp: pytest.MonkeyPatch) -> None:
    write(p / projectdelete.STAGING / "mine.txt", "mine")


def _save_fails(err: OSError):
    def setup(p: Path, mp: pytest.MonkeyPatch) -> None:
        def save(*a, **k) -> None:
            raise err

        mp.setattr(projectdelete.cache, "save_json", save)

    return setup


def _made_again(p: Path, mp: pytest.MonkeyPatch) -> None:
    def move_in(staging: Path, ui: Path) -> None:
        write(ui / "meta.json", '{"name": "New"}')  # another program made it meanwhile
        raise FileExistsError(f"{ui / 'meta.json'} is there already")

    mp.setattr(projectdelete, "_move_in", move_in)


IN_USE_ERROR = PermissionError(
    "Cannot replace /x/trip/ui/meta.json (Access is denied): it is open in another program."
    " Close it and re-run."
)


@pytest.mark.parametrize(
    ("permanent", "setup", "short"),
    [
        (False, _edit_meta, "ui/meta.json changed since the delete was planned"),
        (True, _edit_meta, "ui/meta.json changed since the delete was planned"),
        (True, _meta_a_folder, "ui/meta.json is not a plain file"),
        (False, _staging_there, f"a folder named {projectdelete.STAGING} is in the way"),
        (True, _save_fails(IN_USE_ERROR), "ui/meta.json is in use or read-only"),
        (
            False,
            _save_fails(IN_USE_ERROR),
            "the marker file is in use or read-only",
        ),
        (True, _save_fails(OSError(28, "No space left on device")), "the disk is full"),
        (False, _save_fails(OSError(28, "No space left on device")), "the disk is full"),
        (True, _save_fails(OSError(30, "Read-only file system")), "the disk is read-only"),
        (True, _save_fails(OSError(5, "Input/output error")), projectdelete.MARKER_FAILED),
        (False, _made_again, "ui/meta.json is there already"),
    ],
    ids=[
        "changed-trash",
        "changed-permanent",
        "not-a-plain-file",
        "staging-in-the-way",
        "in-use-permanent",
        "in-use-trash",
        "disk-full-permanent",
        "disk-full-trash",
        "read-only-disk",
        "other-error",
        "made-again",
    ],
)
def test_a_marker_that_could_not_be_written_has_a_short_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, permanent: bool, setup, short: str
) -> None:
    """Windows hand check of #2068 (D2): the page showed the reason the marker could not be
    written as the full low-level message, with an absolute path and the command line's
    "re-run" advice. ``marker_reason_short`` says it in one clause, by the kind of failure."""
    p = project(tmp_path)
    final = recorded(p / "final.mp4")
    plan = projectdelete.make_plan(p, used(final))
    setup(p, monkeypatch)
    projectdelete.remove_items(plan, permanent=permanent)
    assert plan.marker_error and not plan.partly_deleted  # the full message, for the log
    assert plan.marker_reason_short == short
