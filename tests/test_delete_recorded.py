"""Delete a project: the finals and QA files go only as Cutpoint recorded them when it wrote them
(``.cutpoint-written.json``, :mod:`cutpoint.written`), never by their names."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from conftest import write
from cutpoint import cache, config, folders, projectdelete, written
from cutpoint.projectdelete import (
    CHANGED,
    HELD_RECORD,
    NOT_RECORDED,
    ODD_QA,
    ODD_RECORD,
    OLD_QA,
    UNREAD_LISTED,
    UNREADABLE_QA,
    UNREADABLE_RECORD,
)
from cutpoint.projectfiles import WRITTEN

MODES = pytest.mark.parametrize("permanent", [False, True], ids=["trash", "permanent"])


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
    return bin_


def project(tmp_path: Path) -> Path:
    p = tmp_path / "trip"
    write(p / "ui" / "meta.json", json.dumps({"name": "Trip"}))
    write(p / "highlights.json", '{"sources": []}')
    return p


def recorded(path: Path, text: str = "x") -> Path:
    """``path`` written as Cutpoint writes a final or a QA file, recorded in its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    written.save_recorded(path, text.encode(), always=True, by="test")
    return path


def delete(p: Path, *, permanent: bool) -> projectdelete.Plan:
    plan = projectdelete.make_plan(p)
    projectdelete.remove_items(plan, permanent=permanent)
    projectdelete.remove_folder(p)
    return plan


def names(folder: Path) -> list[str]:
    return sorted(f.name for f in folder.iterdir()) if folder.exists() else []


@MODES
def test_a_file_of_yours_named_like_a_final_stays(
    tmp_path: Path, bin_dir: Path, permanent: bool
) -> None:
    """Bug: project delete removed every file named like a final, so the user's own
    ``wedding-final.mp4`` went to the trash (or for good). Only recorded finals go now."""
    p = project(tmp_path)
    recorded(p / "final.mp4", "video")
    recorded(p / "final.srt", "1")
    write(p / "wedding-final.mp4", "mine")
    # another file only where case counts: a case-blind folder (NTFS) holds final.mp4 at that name
    other_case = [] if config.folds_case(p) else ["Final.mp4"]
    for name in other_case:
        write(p / name, "mine too")
    write(p / "final.ass", "old captions")  # .ass is never recorded
    plan = projectdelete.make_plan(p)
    assert plan.deleted == ["final.mp4"]
    assert sorted(plan.kept) == sorted(
        [f"{n} ({NOT_RECORDED})" for n in ["wedding-final.mp4", "final.ass", *other_case]]
    )
    projectdelete.remove_items(plan, permanent=permanent)
    projectdelete.remove_folder(p)
    assert names(p) == sorted([*other_case, "final.ass", "wedding-final.mp4"])
    assert (p / "wedding-final.mp4").read_text(encoding="utf-8") == "mine"
    assert not any("wedding" in f.name for f in bin_dir.iterdir())
    assert len(plan.kept) == 2 + len(other_case)  # counted from the disk


@MODES
def test_recorded_finals_go_with_their_srt_and_timeline(tmp_path: Path, permanent: bool) -> None:
    p = project(tmp_path)
    for name in ("final.mp4", "final.srt", "final.fcpxml", "trip-final.mp4", "final-2.mp4"):
        recorded(p / name)
    plan = delete(p, permanent=permanent)
    assert plan.deleted == ["final-2.mp4", "final.fcpxml", "final.mp4", "trip-final.mp4"]
    assert plan.kept == [] and not p.exists()


def test_an_old_project_keeps_its_finals_and_its_folder(tmp_path: Path) -> None:
    """No record (an older version made them): every final stays, listed with the reason."""
    p = project(tmp_path)
    for name in ("final.mp4", "final.srt", "trip-final.mp4"):
        write(p / name)
    plan = projectdelete.make_plan(p)
    assert plan.deleted == []
    assert plan.kept == [
        f"{n} ({NOT_RECORDED})" for n in ("final.mp4", "final.srt", "trip-final.mp4")
    ]
    projectdelete.remove_items(plan, permanent=True)
    projectdelete.remove_folder(p)
    assert names(p) == ["final.mp4", "final.srt", "trip-final.mp4"] and len(plan.kept) == 3


@pytest.mark.parametrize("change", ["size", "mtime"])
def test_a_recorded_final_you_changed_stays(tmp_path: Path, change: str) -> None:
    p = project(tmp_path)
    final = recorded(p / "final.mp4", "video")
    st = final.stat()
    if change == "size":
        final.write_text("re-encoded", encoding="utf-8")
        os.utime(final, ns=(st.st_atime_ns, st.st_mtime_ns))
    else:
        os.utime(final, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    plan = delete(p, permanent=True)
    assert plan.kept == [f"final.mp4 ({CHANGED})"] and plan.deleted == []
    assert names(p) == ["final.mp4"]


@MODES
@pytest.mark.parametrize("size", ["same", "other"])
def test_a_final_replaced_after_the_plan_stays(tmp_path: Path, permanent: bool, size: str) -> None:
    """The stamp is checked again right before the final goes: by its size, and by its time
    alone when the size is the same."""
    p = project(tmp_path)
    final = recorded(p / "final.mp4", "video")
    st = final.stat()
    plan = projectdelete.make_plan(p)
    assert final in plan.items
    text = "yours" if size == "same" else "yours, longer"  # saved over by the user, same name
    write(final, text)
    later = st.st_mtime_ns + 4_000_000_000  # beyond the 2 s rounding of a recorded time
    os.utime(final, ns=(st.st_atime_ns, later if size == "same" else st.st_mtime_ns))
    projectdelete.remove_items(plan, permanent=permanent)
    assert final.read_text(encoding="utf-8") == text
    assert plan.kept == [f"final.mp4 ({CHANGED})"]


def unreadable(record: Path, damage: str) -> None:
    """Make the record ``record`` damaged, of a newer version, or with ``files`` not a list."""
    data = json.loads(record.read_text(encoding="utf-8"))
    if damage == "damaged":
        record.write_bytes(record.read_bytes()[:-3])
    elif damage == "newer":
        record.write_text(json.dumps(data | {"version": 2}), encoding="utf-8")
    elif damage == "files not a list":
        record.write_text(json.dumps(data | {"files": {"final.mp4": 1}}), encoding="utf-8")
    else:  # every entry unusable: a name with a folder, a stamp of the wrong shape
        bad = [{**e, "name": "a/" + e["name"]} for e in data["files"]] + [{"name": "x", "stamp": 1}]
        record.write_text(json.dumps(data | {"files": bad}), encoding="utf-8")


DAMAGE = pytest.mark.parametrize(
    "damage", ["damaged", "newer", "files not a list", "no usable entry"]
)


@MODES
@DAMAGE
def test_a_record_that_cannot_be_read_stays_with_every_final(
    tmp_path: Path, damage: str, permanent: bool
) -> None:
    """Nothing Cutpoint cannot read goes: the record stays, listed, and so do the finals."""
    p = project(tmp_path)
    recorded(p / "final.mp4")
    unreadable(p / WRITTEN, damage)
    raw = (p / WRITTEN).read_bytes()
    for _ in range(2):  # a second delete finds the same
        plan = delete(p, permanent=permanent)
        assert sorted(plan.kept) == [
            f"{WRITTEN} ({UNREADABLE_RECORD})",
            f"final.mp4 ({UNREAD_LISTED})",
        ]
        assert names(p) == [WRITTEN, "final.mp4"] and (p / WRITTEN).read_bytes() == raw


ASIDE = ".cutpoint-written.unreadable.json"


@MODES
@DAMAGE
def test_a_record_kept_aside_stays_with_the_finals_only_it_lists(
    tmp_path: Path, damage: str, permanent: bool
) -> None:
    """The next export kept a damaged record aside (it wrote a fresh record over it before):
    the delete never reads or removes it, lists it as unreadable, and the finals only it lists
    stay, as maybe listed there; those of the new record go. A newer version's record stays in
    place, and nothing is recorded next to it."""
    p = project(tmp_path)
    recorded(p / "final.mp4")
    unreadable(p / WRITTEN, damage)
    raw = (p / WRITTEN).read_bytes()
    recorded(p / "final.srt")  # the next export
    plan = delete(p, permanent=permanent)
    if damage == "newer":
        assert sorted(plan.kept) == [
            f"{WRITTEN} ({UNREADABLE_RECORD})",
            f"final.mp4 ({UNREAD_LISTED})",
            f"final.srt ({UNREAD_LISTED})",
        ]
        assert names(p) == [WRITTEN, "final.mp4", "final.srt"]
        assert (p / WRITTEN).read_bytes() == raw
    else:
        assert sorted(plan.kept) == [
            f"{ASIDE} ({UNREADABLE_RECORD})",
            f"final.mp4 ({UNREAD_LISTED})",
        ]
        assert names(p) == [ASIDE, "final.mp4"] and (p / ASIDE).read_bytes() == raw
    assert not plan.partly_deleted  # as for an unreadable record: no marker


@MODES
def test_a_qa_record_kept_aside_stays(tmp_path: Path, permanent: bool) -> None:
    p = project(tmp_path)
    qa = p / "clips_qa"
    recorded(qa / "qa.json", "{}")
    unreadable(qa / WRITTEN, "damaged")
    recorded(qa / "flagged_01.jpg")
    plan = delete(p, permanent=permanent)
    assert sorted(plan.kept) == [
        f"clips_qa/{ASIDE} ({UNREADABLE_RECORD})",
        f"clips_qa/qa.json ({UNREAD_LISTED})",
    ]
    assert names(qa) == [ASIDE, "qa.json"]


def test_a_valid_record_with_no_entry_goes(tmp_path: Path) -> None:
    p = project(tmp_path)
    (p / WRITTEN).write_text(json.dumps({"version": 1, "files": []}), encoding="utf-8")
    delete(p, permanent=True)
    assert not p.exists()


@MODES
@DAMAGE
def test_a_qa_folder_whose_record_cannot_be_read_stays_whole(
    tmp_path: Path, damage: str, permanent: bool
) -> None:
    p = project(tmp_path)
    qa = p / "clips_qa"
    recorded(qa / "qa.json", "{}")
    unreadable(qa / WRITTEN, damage)
    plan = delete(p, permanent=permanent)
    assert plan.kept == [f"clips_qa/ ({UNREADABLE_QA})"]
    assert names(qa) == [WRITTEN, "qa.json"]


@MODES
def test_the_record_goes_last_and_stays_when_the_delete_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, permanent: bool
) -> None:
    """The record goes after the files it lists, by itself, before ``ui/``: a delete that stops
    part-way leaves it, so the next one still finds those finals Cutpoint's."""
    p = project(tmp_path)
    recorded(p / "final.mp4")
    recorded(p / "zz-final.mp4")  # sorts after the record's name
    order: list[list[str]] = []
    real_unlink, real_trash = Path.unlink, projectdelete.send2trash.send2trash
    fail = {"zz-final.mp4"}

    def gone(names_: list[str]) -> None:
        if fail & set(names_):
            raise OSError(5, "I/O error", names_[0])
        order.append(names_)

    def unlink(self: Path, *a, **k) -> None:
        gone([self.name])
        real_unlink(self, *a, **k)

    def trash(paths: list[str]) -> None:
        gone([Path(x).name for x in paths])
        real_trash(paths)

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(projectdelete.send2trash, "send2trash", trash)
    plan = projectdelete.make_plan(p)
    with pytest.raises(OSError, match="I/O"):
        projectdelete.remove_items(plan, permanent=permanent)
    assert (p / WRITTEN).is_file()  # left for the next try
    again = projectdelete.make_plan(p)
    # to the trash on Windows the files go in one call (_trash_unchanged): the failed call
    # moved neither final; elsewhere one by one, so final.mp4 went before the failure
    one_call = sys.platform == "win32" and not permanent
    left = ["final.mp4", "zz-final.mp4"] if one_call else ["zz-final.mp4"]
    assert again.deleted == left and (p / "zz-final.mp4") in again.items
    fail.clear()
    order.clear()
    projectdelete.remove_items(again, permanent=permanent)
    flat = [n for call in order for n in call]
    assert [WRITTEN] in order  # by itself
    assert flat.index(WRITTEN) > flat.index("zz-final.mp4")
    assert flat.index(WRITTEN) < flat.index("meta.json" if permanent else "ui")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows takes no name ending in a dot")
def test_a_record_entry_with_no_such_file_removes_none_of_another_name(tmp_path: Path) -> None:
    """Only the names the folder lists are looked up: ``x.mp4.`` in the record (Windows would
    open ``x.mp4`` under it) never makes ``x.mp4`` go, even with the very same size and time."""
    p = project(tmp_path)
    odd = recorded(p / "x.mp4.", "video")
    st = odd.stat()
    odd.unlink()
    write(p / "x.mp4", "video")
    os.utime(p / "x.mp4", ns=(st.st_atime_ns, st.st_mtime_ns))
    assert folders.owns(folders.entry_stamp(p / "x.mp4"), written.recorded(p)["x.mp4."])
    plan = delete(p, permanent=True)
    assert plan.kept == ["x.mp4"] and names(p) == ["x.mp4"]


@pytest.mark.parametrize(
    "blind",
    [
        True,
        pytest.param(
            False,
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="case never counts on Windows"
            ),
        ),
    ],
)
def test_a_final_recorded_in_another_case_goes_only_where_case_does_not_count(
    tmp_path: Path, case_insensitive, blind: bool
) -> None:
    p = project(tmp_path)
    if blind:
        case_insensitive(p)
    upper = recorded(p / "FINAL.MP4")
    upper.rename(p / "final.mp4")  # as a case-blind folder lists the same file
    plan = delete(p, permanent=True)
    assert names(p) == ([] if blind else ["final.mp4"])
    assert plan.kept == ([] if blind else [f"final.mp4 ({NOT_RECORDED})"])


@pytest.mark.parametrize("kind", ["link", "folder"])
@pytest.mark.parametrize("where", ["project", "qa"])
def test_a_record_that_is_not_a_plain_file_is_kept_and_not_followed(
    tmp_path: Path, kind: str, where: str
) -> None:
    p = project(tmp_path)
    folder = p if where == "project" else p / "clips_qa"
    final = "final.mp4" if where == "project" else "qa.json"
    elsewhere = recorded(tmp_path / "elsewhere" / final)  # a record that would match
    folder.mkdir(exist_ok=True)
    shutil.copy2(elsewhere, folder / final)
    if kind == "folder":
        (folder / WRITTEN).mkdir()
    else:
        try:
            (folder / WRITTEN).symlink_to(tmp_path / "elsewhere" / WRITTEN)
        except OSError:
            pytest.skip("no symlinks here")
    plan = delete(p, permanent=True)
    if where == "project":
        shown = f"{WRITTEN}{'/' if kind == 'folder' else ''}"
        assert plan.kept == [f"{shown} ({ODD_RECORD})", f"final.mp4 ({NOT_RECORDED})"]
    else:
        assert plan.kept == [f"clips_qa/ ({ODD_QA})"]
    assert names(folder) == [WRITTEN, final]
    assert (tmp_path / "elsewhere" / WRITTEN).is_file()


def test_the_records_lock_and_a_killed_writes_temp_file_go(tmp_path: Path) -> None:
    p = project(tmp_path)
    recorded(p / "final.mp4")
    write(p / f".{WRITTEN}.cutpoint-lock", "{}")
    write(p / f"{WRITTEN}.4242.{cache.host_tag()}.ab_c1234.tmp", "{")
    write(p / f"{WRITTEN}.mine.tmp")  # not a name Cutpoint writes
    plan = delete(p, permanent=False)
    assert plan.kept == [f"{WRITTEN}.mine.tmp"]


@MODES
def test_a_qa_folder_loses_only_its_recorded_unchanged_files(
    tmp_path: Path, permanent: bool
) -> None:
    p = project(tmp_path)
    qa = p / "clips_qa"
    recorded(qa / "qa.json", "{}")
    recorded(qa / "flagged_01.jpg")
    sheet = recorded(qa / "overview_01.jpg")
    write(qa / "overview_02.jpg")  # an older run's sheet the record does not list
    write(qa / "notes.txt", "mine")
    sheet.write_text("edited in Paint", encoding="utf-8")
    plan = delete(p, permanent=permanent)
    assert plan.kept == [
        "clips_qa/notes.txt",
        f"clips_qa/overview_01.jpg ({CHANGED})",
        f"clips_qa/overview_02.jpg ({NOT_RECORDED})",
    ]
    assert names(qa) == ["notes.txt", "overview_01.jpg", "overview_02.jpg"]


@MODES
@pytest.mark.parametrize("name", ["clips_qa", "clips_paths_qa"])
def test_a_qa_folder_without_a_record_stays_whole(
    tmp_path: Path, name: str, permanent: bool
) -> None:
    """An older version's QA folder: its files are no longer stamped when the delete is planned."""
    p = project(tmp_path)
    write(p / name / "qa.json", "{}")
    write(p / name / "flagged_01.jpg")
    plan = delete(p, permanent=permanent)
    assert plan.kept == [f"{name}/ ({OLD_QA})"]
    assert names(p / name) == ["flagged_01.jpg", "qa.json"]


@MODES
def test_a_qa_folder_with_its_record_goes_whole_record_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, permanent: bool
) -> None:
    p = project(tmp_path)
    qa = p / "clips_qa"
    recorded(qa / "qa.json", "{}")
    recorded(qa / "flagged_01.jpg")
    seen: list[str] = []
    real_unlink, real_trash = Path.unlink, projectdelete.send2trash.send2trash

    def unlink(self: Path, *a, **k) -> None:
        seen.append(self.name)
        real_unlink(self, *a, **k)

    def trash(paths: list[str]) -> None:
        seen.extend(Path(x).name for x in paths)
        real_trash(paths)

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(projectdelete.send2trash, "send2trash", trash)
    plan = delete(p, permanent=permanent)
    assert plan.kept == [] and not p.exists()
    qa_files = [n for n in seen if n in {"qa.json", "flagged_01.jpg", WRITTEN}]
    assert qa_files[-1] == WRITTEN and len(qa_files) == 3


@MODES
def test_a_final_another_project_uses_keeps_the_record_for_a_later_delete(
    tmp_path: Path, permanent: bool
) -> None:
    """A record that went while a final it lists stayed (another project's source) left that
    final looking like an older version's, so no later delete removed it."""
    p = project(tmp_path)
    final = recorded(p / "final.mp4")
    recorded(p / "final.srt")
    sources = projectdelete.Sources()
    sources.add(str(final), "Other")
    plan = projectdelete.make_plan(p, sources)
    assert plan.deleted == []
    projectdelete.remove_items(plan, permanent=permanent)
    assert names(p) == [WRITTEN, "final.mp4", "ui"]  # ui/: the marker
    assert sorted(plan.kept) == [
        f"{WRITTEN} ({HELD_RECORD})",
        "final.mp4 (used as a source by project Other)",
    ]
    plan = delete(p, permanent=permanent)  # the other project is gone
    assert plan.deleted == ["final.mp4"] and not p.exists()


@MODES
def test_a_qa_file_another_project_uses_keeps_the_qa_record(
    tmp_path: Path, permanent: bool
) -> None:
    p = project(tmp_path)
    qa = p / "clips_qa"
    recorded(qa / "qa.json", "{}")
    sheet = recorded(qa / "flagged_01.jpg")
    write(qa / "notes.txt", "mine")  # the folder stays: its files go one by one
    sources = projectdelete.Sources()
    sources.add(str(sheet), "Other")
    projectdelete.remove_items(projectdelete.make_plan(p, sources), permanent=permanent)
    assert names(qa) == [WRITTEN, "flagged_01.jpg", "notes.txt"]
    delete(p, permanent=permanent)
    assert names(p) == ["clips_qa"] and names(qa) == ["notes.txt"]
