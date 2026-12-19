"""``clips --force`` and ``extend`` decide which files of a clips folder are Cutpoint's by the size
and time it recorded (design of the clips folder rule, step 4): a file is Cutpoint's only while
both are as recorded; any other is the user's and is never replaced or deleted.

Planning, staging and swap are the real code; only the encoder is faked.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

import pytest

import test_case_blind_folder
from conftest import write
from cutpoint import cache, clips, extend, folders, planning
from export_helpers import install_fake_export
from test_case_blind_folder import RUNS, _files, _no_leftovers, _other_clips

project = test_case_blind_folder.project  # its fixtures
blind = test_case_blind_folder.blind

NOT_OURS = "Cutpoint cannot tell that they are its own"


@pytest.fixture
def encoded(monkeypatch):
    return install_fake_export(monkeypatch, clips, extend)


def _old(project: Path, *names: str) -> Path:
    """A clips folder an earlier run made, as Cutpoint writes it (``size`` and stamps):
    ``names`` and their .srt."""
    out = project / "clips"
    entries = []
    for n in names:
        srt = n.replace(".mp4", ".srt")
        write(out / n, f"old {n}")
        write(out / srt, f"old cues of {n}")
        entries.append({"file": n, "srt": srt, "size": (out / n).stat().st_size})
    folders.save_manifest(out, {"generator": planning.MANIFEST_GENERATOR, "clips": entries})
    return out


def _warnings(caplog) -> str:
    return "\n".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


def _entry(out: Path, name: str) -> dict:
    data = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    return next(e for e in data["clips"] if e["file"] == name)


# ------------------------------------------------- case 7: a .part.mp4 nobody recorded
@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("name", [".holiday.part.mp4", ".002_b.part.mp4", ".001_a.part.mp4"])
def test_a_part_file_nobody_recorded_stays_without_a_word(project, encoded, caplog, run, name):
    """Main deleted any ``.*.part.mp4`` at ``clips --force`` (planning.py:1000), later kept it
    with a WARNING calling it changed. Nothing records one as Cutpoint's: it stays, unnamed."""
    out = _old(project, "001_a.mp4", "002_b.mp4")
    write(out / name, b"MINE, the user's file")
    if run == "extend":
        _other_clips(project)
    RUNS[run](project)
    assert (out / name).read_bytes() == b"MINE, the user's file"
    assert name not in _warnings(caplog)
    _no_leftovers(project)


def test_the_plan_lists_no_part_file(project):
    out = _old(project, "001_a.mp4")
    write(out / ".003_c.part.mp4", "a leftover, or the user's")
    plan = planning.replace_plan(out, ["001_a.mp4"], set())
    assert ".003_c.part.mp4" not in plan.replace


# ------------------------------------------------------------- design section 5, one by one
@pytest.mark.parametrize("run", RUNS)
def test_a_trimmed_clip_at_a_name_a_new_clip_needs_stops_before_the_export(project, encoded, run):
    out = _old(project, "001_a.mp4", "002_b.mp4")
    write(out / "001_a.mp4", "trimmed by me")  # another size: no longer as recorded
    if run == "extend":
        _other_clips(project)
    before = _files(out)
    encoded.on_call = lambda _b: pytest.fail("nothing may be exported")
    with pytest.raises(FileExistsError, match=r"Cannot replace 001_a\.mp4 in .*so it is yours"):
        RUNS[run](project)
    assert _files(out) == before
    _no_leftovers(project)


@pytest.mark.parametrize("run", RUNS)
def test_a_clip_changed_in_place_with_the_same_size_is_the_users(project, encoded, run):
    out = _old(project, "001_a.mp4")
    clip = out / "001_a.mp4"
    st = clip.stat()
    clip.write_bytes(b"Y" * st.st_size)
    os.utime(clip, ns=(st.st_atime_ns, st.st_mtime_ns + 4_000_000_000))
    if run == "extend":
        _other_clips(project)
    with pytest.raises(FileExistsError, match=r"Cannot replace 001_a\.mp4 in"):
        RUNS[run](project)
    assert clip.read_bytes() == b"Y" * st.st_size


@pytest.mark.parametrize("run", RUNS)
def test_a_trimmed_clip_no_new_clip_needs_is_kept_with_the_warning(project, encoded, caplog, run):
    out = _old(project, "001_a.mp4", "002_b.mp4")
    write(out / "002_b.mp4", "trimmed by me")
    if run == "extend":
        _other_clips(project)
    RUNS[run](project)
    assert (out / "002_b.mp4").read_text(encoding="utf-8") == "trimmed by me"
    assert not (out / "002_b.srt").exists()  # Cutpoint's, and no longer listed
    assert (out / "001_a.mp4").read_bytes() != b"old 001_a.mp4"
    assert re.search(
        r"Kept 002_b\.mp4 in .*: 002_b\.mp4 changed since Cutpoint exported it .*so it is "
        r"yours; assemble includes them",
        _warnings(caplog),
    )
    _no_leftovers(project)


@pytest.mark.parametrize("run", RUNS)
def test_a_renamed_clip_is_kept_with_the_warning(project, encoded, caplog, run):
    out = _old(project, "001_a.mp4", "002_b.mp4")
    (out / "002_b.mp4").rename(out / "my best.mp4")  # size and time as recorded, another name
    if run == "extend":
        _other_clips(project)
    RUNS[run](project)
    assert (out / "my best.mp4").read_text(encoding="utf-8") == "old 002_b.mp4"
    assert "Cutpoint exported my best.mp4 as 002_b.mp4 (renamed during review)" in _warnings(caplog)


@pytest.mark.parametrize("run", RUNS)
def test_a_hand_edited_srt_is_kept_and_its_clip_gets_no_new_subtitles(project, encoded, run):
    out = _old(project, "001_a.mp4")
    write(out / "001_a.srt", "1\n00:00:00,000 --> 00:00:01,000\nmy own words\n")
    if run == "extend":
        _other_clips(project)
    RUNS[run](project)
    assert "my own words" in (out / "001_a.srt").read_text(encoding="utf-8")
    assert (out / "001_a.mp4").read_bytes() != b"old 001_a.mp4"
    assert "srt_stamp" not in _entry(out, "001_a.mp4")  # never recorded as Cutpoint's
    _no_leftovers(project)


@pytest.mark.parametrize("run", RUNS)
def test_a_listed_srt_as_recorded_is_replaced(project, encoded, run):
    out = _old(project, "001_a.mp4")
    if run == "extend":
        _other_clips(project)
    RUNS[run](project)
    assert "old cues" not in (out / "001_a.srt").read_text(encoding="utf-8")
    assert "srt_stamp" in _entry(out, "001_a.mp4")


@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("how", ["no stamps", "synced"])
def test_an_old_or_synced_folder_gets_one_message_before_the_export(project, encoded, run, how):
    out = _old(project, "001_a.mp4", "002_b.mp4", "003_c.mp4")
    if how == "no stamps":  # written before stamps were recorded
        data = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        for e in data["clips"]:
            e.pop("stamp", None), e.pop("srt_stamp", None)
        data.pop("stamp")
        (out / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    else:  # a sync that sets every time to when it copied
        for p in out.iterdir():
            os.utime(p, ns=(p.stat().st_atime_ns, p.stat().st_mtime_ns + 6_000_000_000))
    if run == "extend":
        _other_clips(project)
    before = _files(out)
    encoded.on_call = lambda _b: pytest.fail("nothing may be exported")
    with pytest.raises(FileExistsError) as err:
        RUNS[run](project)
    assert NOT_OURS in str(err.value)
    assert "Rename the folder, or use --out with a new one" in str(err.value)
    assert "003_c" not in str(err.value)  # one message, not one per file
    assert _files(out) == before
    _no_leftovers(project)


def test_an_old_folder_with_refused_names_gets_the_folder_message(project, encoded):
    """check_refused said "added or changed since an earlier run began" for a file of an old
    folder: nothing there is provably anyone's, so the folder's message comes first."""
    out = _old(project, "001_a.mp4")
    data = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    data.pop("stamp")
    (out / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    folders.resume_path(out).mkdir()
    cache.save_json(
        folders.resume_path(out) / folders.RESUME_FILE, {"clips": {}, "refused": ["001_a.mp4"]}
    )
    with pytest.raises(FileExistsError) as err:
        RUNS["clips"](project)
    assert NOT_OURS in str(err.value)
    assert "added or changed since an earlier run began" not in str(err.value)


def test_a_file_of_the_users_at_a_new_name_stops_before_the_export(project, encoded):
    out = _old(project, "002_b.mp4")
    write(out / "001_a.mp4", "mine")
    encoded.on_call = lambda _b: pytest.fail("nothing may be exported")
    with pytest.raises(FileExistsError, match=r"Cannot replace 001_a\.mp4 in"):
        RUNS["clips"](project)
    assert (out / "001_a.mp4").read_text(encoding="utf-8") == "mine"


def test_a_folder_named_like_new_subtitles_stops_before_the_export(project, encoded):
    out = _old(project, "002_b.mp4")
    (out / "001_a.srt").mkdir()
    encoded.on_call = lambda _b: pytest.fail("nothing may be exported")
    with pytest.raises(FileExistsError, match=r"Cannot replace 001_a\.srt in"):
        RUNS["clips"](project)
    assert (out / "001_a.srt").is_dir()


# ----------------------------------------- the swap journal held by another program (Windows)
def test_a_held_journal_gives_one_message_and_the_next_run_cleans_up(tmp_path, caplog):
    dst = tmp_path / "clips"
    write(dst / "a.mp4", "old a")
    folders.save_manifest(dst, {"clips": [{"file": "a.mp4"}]})
    new = folders.staging_path(dst)
    write(new / "a.mp4", "the new clip a")
    folders.save_manifest(new, {"clips": [{"file": "a.mp4"}]})
    real = folders.save_json
    bak = folders.backup_path(dst)

    def held(path, data, **kw):
        if path.name == ".cutpoint-swap.json" and isinstance(data, dict) and data.get("done"):
            # what the scanner leaves: the temp file of the write, and a refused replace
            write(path.with_name(f"{path.name}.{os.getpid()}.{cache.host_tag()}.ab12.tmp"))
            raise PermissionError(13, "Access is denied", str(path))
        real(path, data, **kw)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(folders, "save_json", held)
        with pytest.raises(PermissionError) as err:
            folders.swap_in(new, dst, ["a.mp4", "manifest.json"])
    message = str(err.value)
    assert f"Cutpoint's own record {bak / '.cutpoint-swap.json'}" in message
    assert "is open in another program" in message and "Run again." in message
    assert "did not put there" not in _warnings(caplog)
    assert (dst / "a.mp4").read_text(encoding="utf-8") == "old a"  # put back
    # the next run (another process) sweeps the temp file and the backup, without a word
    caplog.clear()
    with pytest.MonkeyPatch.context() as m:
        m.setattr(cache.procs, "pid_alive", lambda _pid, _t: False)
        folders.recover_swap(dst)
    assert not bak.exists()
    assert not _warnings(caplog)


def test_a_held_journal_and_a_failed_rollback_never_say_the_files_are_put_back(tmp_path, caplog):
    dst = tmp_path / "clips"
    write(dst / "a.mp4", "old a")
    folders.save_manifest(dst, {"clips": [{"file": "a.mp4"}]})
    new = folders.staging_path(dst)
    write(new / "a.mp4", "the new clip a")
    folders.save_manifest(new, {"clips": [{"file": "a.mp4"}]})
    real = folders.save_json

    def held(path, data, **kw):
        if path.name == ".cutpoint-swap.json" and isinstance(data, dict) and data.get("done"):
            raise PermissionError(13, "Access is denied", str(path))
        real(path, data, **kw)

    def broken(*_a, **_kw):
        raise OSError("disk trouble")

    with pytest.MonkeyPatch.context() as m, caplog.at_level(logging.ERROR):
        m.setattr(folders, "save_json", held)
        m.setattr(folders, "_roll_back", broken)
        with pytest.raises(PermissionError) as err:
            folders.swap_in(new, dst, ["a.mp4", "manifest.json"])
    assert "put back" not in str(err.value)
    assert "Could not put back every original file" in caplog.text


@pytest.mark.parametrize("created", [False, True], ids=["existing", "created"])
def test_a_journal_held_wherever_it_is_touched_gives_one_message(tmp_path, caplog, created):
    """Windows: a program opens the journal without delete sharing once it is written, so its
    "done" write, the rollback's delete of it and the removal of the backup all fail. Every
    original is back, so the run says only that (no "Could not put back"); the record stays
    for the next run, which removes it without a word."""
    dst = tmp_path / "clips"
    if not created:
        write(dst / "a.mp4", "old a")
        folders.save_manifest(dst, {"clips": [{"file": "a.mp4"}]})
    before = {} if created else _files(dst)
    new = folders.staging_path(dst)
    write(new / "a.mp4", "the new clip a")
    folders.save_manifest(new, {"clips": [{"file": "a.mp4"}]})
    bak = folders.backup_path(dst)
    journal = bak / ".cutpoint-swap.json"
    holding: list[bool] = []
    real = {n: getattr(os, n) for n in ("replace", "unlink", "rmdir")}
    real_save = folders.save_json

    def opened(path, data, **kw):  # the program opens it once it is written
        real_save(path, data, **kw)
        if Path(path) == journal:
            holding.append(True)

    def held(name):
        def op(*args, **kw):
            target = Path(args[1] if name == "replace" else args[0])
            if holding and target in (journal, bak):
                err = PermissionError(13, "Access is denied", str(target))
                err.winerror = 32  # type: ignore[attr-defined]  # what Windows says
                raise err
            return real[name](*args, **kw)

        return op

    with pytest.MonkeyPatch.context() as m, caplog.at_level(logging.DEBUG):
        m.setattr(folders, "save_json", opened)
        m.setattr(cache.time, "sleep", lambda _s: None)
        for name in real:
            m.setattr(os, name, held(name))
        with pytest.raises(PermissionError) as err:
            folders.swap_in(new, dst, ["a.mp4", "manifest.json"])
    message = str(err.value)
    assert message.startswith(f"Cannot finish replacing the files of {dst}: Cutpoint's own record")
    assert "so the old files are put back. Run again." in message
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert journal.exists()  # still held: left for the next run
    if created:
        assert not dst.exists()
    else:
        assert _files(dst) == before  # every original back
    assert (new / "a.mp4").read_text(encoding="utf-8") == "the new clip a"  # back, resumable
    # the next run, the program closed: clean, and its swap works
    caplog.clear()
    folders.recover_swap(dst)
    assert not bak.exists()
    write(new / "a.mp4", "the new clip a")
    folders.save_manifest(new, {"clips": [{"file": "a.mp4"}]})
    folders.swap_in(new, dst, ["a.mp4", "manifest.json"])
    assert (dst / "a.mp4").read_text(encoding="utf-8") == "the new clip a"
    assert not bak.exists() and not new.exists()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_temp_file_of_another_name_in_the_backup_is_still_named(tmp_path):
    assert folders._journal_temp(f".cutpoint-swap.json.12.{cache.host_tag()}.x1.tmp")
    assert not folders._journal_temp(".cutpoint-swap.json.12.00000000.x1.tmp")  # another host
    assert not folders._journal_temp(f"a.mp4.12.{cache.host_tag()}.x1.tmp")
    assert not folders._journal_temp(".cutpoint-swap.json.mine.tmp")


# ------------------------------------------ owner's answer 3: a clip renamed in case only
@pytest.mark.parametrize("written", [True, False], ids=["written-again", "not-in-the-run"])
def test_a_clip_renamed_in_case_only_goes_only_for_a_new_clip_of_its_name(
    tmp_path, blind, caplog, written
):
    """Its size and time are as recorded: Cutpoint's, on a folder that ignores case, and the
    file system finds it, so no name is probed. A new clip of its name replaces it, .srt too
    (only the spelling is lost); one the run does not write stays, as a renamed clip does."""
    out = tmp_path / "clips"
    write(out / "001_joke.mp4", "renamed")
    write(out / "001_joke.srt", "its subtitles")
    blind(out)
    folders.save_manifest(out, {"clips": [{"file": "001_Joke.mp4", "srt": "001_Joke.srt"}]})
    plan = planning.replace_plan(out, ["001_Joke.mp4" if written else "002_b.mp4"], set())
    if written:
        assert sorted(plan.replace) == ["001_Joke.mp4", "001_Joke.srt"] and plan.kept == []
    else:
        assert plan.replace == [] and plan.kept == ["001_joke.mp4"] and plan.changed == []


def test_a_clip_renamed_in_case_only_that_stays_keeps_its_srt(tmp_path, blind, caplog):
    """Only the clip was renamed in case: its .srt, Cutpoint's, stays with it, and the
    WARNING says it was renamed."""
    out = tmp_path / "clips"
    write(out / "001_A.mp4", "renamed")
    write(out / "001_a.srt", "its subtitles")
    blind(out)
    folders.save_manifest(out, {"clips": [{"file": "001_a.mp4", "srt": "001_a.srt"}]})
    plan = planning.replace_plan(out, ["002_b.mp4"], set())
    assert plan.replace == [] and plan.kept == ["001_A.mp4"]
    planning.warn_kept(out, plan, "")
    assert (
        f"Kept 001_A.mp4 in {out.absolute()}: Cutpoint exported 001_A.mp4 as 001_a.mp4 "
        "(renamed in case only); assemble includes them"
    ) in _warnings(caplog)
    assert "does not list" not in _warnings(caplog)
    plan = planning.replace_plan(out, ["001_a.mp4"], set())  # a new clip of its name: both go
    assert sorted(plan.replace) == ["001_a.mp4", "001_a.srt"] and plan.kept == []


# ------------------------------------------------- the temporary of an atomic write
@pytest.mark.parametrize("kind", ["file", "folder"])
def test_an_atomic_write_never_takes_a_temporary_name_that_is_in_use(tmp_path, kind):
    """``.<stem>.part<suffix>`` is a name anyone may use (a project folder holds the user's
    files): main wrote over it, and edit's link-or-copy deleted it first."""
    out = tmp_path / "final.mp4"
    mine = folders.part_path(out)
    if kind == "file":
        write(mine, b"MINE, the user's file")
    else:
        write(mine / "notes.txt", "mine")
    with folders.atomic_output(out) as part:
        assert part != mine and part.name.endswith(".part.mp4") and part.name.startswith(".final.")
        part.write_bytes(b"new")
    assert out.read_bytes() == b"new"
    if kind == "file":
        assert mine.read_bytes() == b"MINE, the user's file"
    else:
        assert (mine / "notes.txt").read_text(encoding="utf-8") == "mine"
    with pytest.raises(KeyboardInterrupt), folders.atomic_output(out) as part:
        raise KeyboardInterrupt
    assert not part.exists() and mine.exists()


def test_recovery_with_nothing_moved_aside_does_not_say_it_put_files_back(tmp_path, caplog):
    dst = tmp_path / "clips"
    write(dst / "a.mp4", "old a")
    folders.save_manifest(dst, {"clips": [{"file": "a.mp4"}]})
    bak = folders.backup_path(dst)
    old = [{"name": "a.mp4", "stamp": {"size": 5, "mtime_ns": 0}}]
    bak.mkdir()  # killed after the journal, before the first move
    journal = {"version": 2, "created": False, "done": False, "old": old, "new": []}
    cache.save_json(bak / ".cutpoint-swap.json", journal)
    folders.recover_swap(dst)
    assert not bak.exists() and (dst / "a.mp4").read_text(encoding="utf-8") == "old a"
    assert "Put back" not in _warnings(caplog)


def test_a_temporary_name_taken_by_a_folder_is_skipped_where_open_says_access_denied(
    tmp_path, monkeypatch
):
    """Windows' open() says EACCES, not EEXIST, when a folder has the name."""
    real_open = os.open

    def windows_open(path, flags, *args):
        if flags & os.O_EXCL and Path(path).is_dir():
            raise PermissionError(13, "Permission denied", str(path))
        return real_open(path, flags, *args)

    taken = tmp_path / ".final.part.mp4"
    write(taken / "notes.txt", "mine")
    monkeypatch.setattr(folders.os, "open", windows_open)
    made = folders.new_temp(tmp_path, ".final", ".part.mp4")
    assert made != taken and made.is_file() and made.parent == tmp_path
    assert (taken / "notes.txt").read_text(encoding="utf-8") == "mine"


def test_a_folder_without_write_permission_still_raises(tmp_path, monkeypatch):
    def denied(path, flags, *args):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(folders.os, "open", denied)
    with pytest.raises(PermissionError):
        folders.new_temp(tmp_path, ".final", ".part.mp4")
