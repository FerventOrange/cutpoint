"""Tests for ``cutpoint cache --max-size`` and ``cache_max_size`` (cutpoint.cacheprune.cap,
run_configured; #1058).

Every cache, project and source here is synthetic, under the test's isolated home.
"""

from __future__ import annotations

import json
import logging

import pytest

from conftest import envelope, messages, set_config, write
from cutpoint import cache, cacheprune, cli, folders, paths, runstate
from cutpoint.config import projects_dir
from test_cache_prune import _age, _folder, _project, _source

KB = 1000


@pytest.fixture
def cap(capsys):
    """Run ``cutpoint cache --max-size ARGS --json``; its envelope."""

    def run(*args: str) -> dict:
        capsys.readouterr()
        assert cli.main(["cache", "--max-size", *args, "--json"]) == 0
        return envelope(capsys.readouterr().out)

    return run


# --------------------------------------------------------------------------- sizes
@pytest.mark.parametrize(
    ("value", "size"),
    [
        ("50GB", 50_000_000_000),
        ("50gb", 50_000_000_000),
        ("500 MB", 500_000_000),
        (" 1.5TB ", 1_500_000_000_000),
        ("750kB", 750_000),
        ("50", 50_000_000_000),
        ("0.5", 500_000_000),
        (".5 gb", 500_000_000),
        (50, 50_000_000_000),
        (2.5, 2_500_000_000),
    ],
)
def test_parse_size(value, size):
    assert cacheprune.parse_size(value) == size


@pytest.mark.parametrize(
    "value",
    ["", "GB", "50 GiB", "50B", "-5GB", "5 G B", "1e3", "0", "0GB", "0.0000000001KB", True, None,
     [50], float("inf"), float("nan")],
)  # fmt: skip
def test_parse_size_rejects(value):
    with pytest.raises(ValueError, match=r"expected a size|greater than 0"):
        cacheprune.parse_size(value)


def test_sizes_are_decimal_as_paths_reports_them():
    assert cacheprune.human_size(cacheprune.parse_size("2GB")) == "2.0 GB"
    assert cacheprune.human_size(cacheprune.parse_size("120MB")) == "120 MB"


@pytest.mark.parametrize(
    ("size", "text"),
    [
        (0, "0 B"),
        (999, "999 B"),
        (1_000, "1 KB"),
        (100_000, "100 KB"),
        (1_000_000, "1 MB"),
        (120_000_000, "120 MB"),
        (1_000_000_000, "1.0 GB"),
        (999_499, "999 KB"),
        (999_500, "1 MB"),
        (999_499_999, "999 MB"),
        (999_500_000, "1.0 GB"),
    ],
)
def test_small_sizes_are_readable(size, text):
    assert cacheprune.human_size(size) == text


@pytest.mark.parametrize("value", ["lots", "0", "-1"])
def test_bad_max_size_is_bad_args(capsys, value):
    with pytest.raises(SystemExit) as exc:
        cli.main(["cache", "--max-size", value, "--json"])
    assert exc.value.code == 2
    assert envelope(capsys.readouterr().out)["error"]["code"] == "bad_args"


@pytest.mark.parametrize("argv", [[], ["--prune", "30", "--max-size", "1GB"]])
def test_prune_or_max_size_one_of_them(capsys, argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(["cache", *argv])
    assert exc.value.code == 2


# --------------------------------------------------------------------------- cache --max-size
def test_removes_least_recently_used_until_under_the_cap(cap):
    oldest = _folder("a-00000000000000aa", 90, size=10 * KB)
    older = _folder("b@120-00000000000000bb", 40, size=10 * KB)
    newer = _folder("c-00000000000000cc", 5, size=10 * KB)
    newest = _folder("d-00000000000000dd", 1, size=10 * KB)

    doc = cap("25KB")
    out = doc["outputs"]
    assert doc["ok"] and doc["command"] == "cache" and doc["warnings"] == []
    assert [r["path"] for r in out["removed"]] == [str(oldest), str(older)]
    assert out["count"] == 2 and out["freed_bytes"] == 20 * KB
    assert out["max_size_bytes"] == 25 * KB and "days" not in out
    # the cache folder also holds the prune's lock file, a few bytes
    assert 40 * KB <= out["cache_bytes"] < 41 * KB
    assert out["cache_bytes_after"] == out["cache_bytes"] - 20 * KB
    assert out["kept"] == {"recent": 2, "project": 0, "in_use": 0}
    assert not oldest.exists() and not older.exists()
    assert newer.is_dir() and newest.is_dir()
    assert not list(paths.cache_dir().glob(".*cutpoint-*"))  # no lock or leftover stays


def test_under_the_cap_removes_nothing(cap):
    folder = _folder("a-00000000000000aa", 400, size=10 * KB)
    out = cap("1GB")["outputs"]
    assert out["removed"] == [] and out["kept"]["recent"] == 1
    assert folder.is_dir()


def test_dry_run_removes_nothing(cap):
    old = _folder("a-00000000000000aa", 90, size=10 * KB)
    new = _folder("b-00000000000000bb", 1, size=10 * KB)
    out = cap("15KB", "--dry-run")["outputs"]
    assert out["dry_run"] is True and [r["path"] for r in out["removed"]] == [str(old)]
    assert out["cache_bytes_after"] == 10 * KB  # a dry run takes no lock
    assert old.is_dir() and new.is_dir()
    assert sorted(p.name for p in paths.cache_dir().iterdir()) == [old.name, new.name]


def test_project_folders_stay_unless_all_and_the_cap_warns(tmp_path, cap):
    src = _source(tmp_path)
    folder = cache.source_dir(src)
    write(folder / "audio16k.wav", b"\0" * (10 * KB))
    _age(folder, 90)
    _project("p", [str(src)])
    other = _folder("b-00000000000000bb", 1, size=10 * KB)

    doc = cap("5KB")
    out = doc["outputs"]
    assert [r["path"] for r in out["removed"]] == [str(other)]  # newer, but not a project's
    assert out["kept"]["project"] == 1 and folder.is_dir()
    [w] = doc["warnings"]
    assert w["code"] == "cache_over_cap" and w["files"] == [str(paths.cache_dir())]
    assert "folder(s) of projects" in w["message"] and "--all" in w["message"]

    doc = cap("5KB", "--all")
    assert [r["path"] for r in doc["outputs"]["removed"]] == [str(folder)]
    assert doc["warnings"] == [] and not folder.exists() and src.is_file()


def test_in_use_folders_stay_even_with_all_and_the_cap_warns(tmp_path, cap):
    src = _source(tmp_path)
    folder = cache.source_dir(src)
    write(folder / "audio16k.wav", b"\0" * (10 * KB))
    _age(folder, 90)
    project = _project("p", [str(src)], "progress.json")
    locked = _folder("b-00000000000000bb", 90, size=10 * KB)
    with (
        folders.swap_lock(project / runstate.LOCK_NAME, project),
        folders.swap_lock(locked / "timeline"),
    ):
        _age(locked, 90)
        doc = cap("5KB", "--all")
    assert doc["outputs"]["removed"] == [] and doc["outputs"]["kept"]["in_use"] == 2
    [w] = doc["warnings"]
    assert w["code"] == "cache_over_cap" and "in use" in w["message"]
    assert folder.is_dir() and locked.is_dir()


def test_other_files_count_and_are_never_removed(cap):
    notes = write(paths.cache_dir() / "notes" / "mine.txt", "x" * (20 * KB))
    folder = _folder("a-00000000000000aa", 90, size=10 * KB)
    doc = cap("15KB")
    assert [r["path"] for r in doc["outputs"]["removed"]] == [str(folder)]
    [w] = doc["warnings"]
    assert w["code"] == "cache_over_cap" and "other files" in w["message"]
    assert notes.is_file()


def test_a_folder_used_after_listing_stays(monkeypatch, cap):
    import os  # noqa: PLC0415

    folder = _folder("a-00000000000000aa", 90, size=10 * KB)
    real = cacheprune._locked
    calls = []

    def locked(path):
        calls.append(path)
        if len(calls) == 2:  # _remove's check: a run marks it used meanwhile
            os.utime(path)
        return real(path)

    monkeypatch.setattr(cacheprune, "_locked", locked)
    doc = cap("5KB")
    assert doc["outputs"]["removed"] == [] and doc["outputs"]["kept"]["in_use"] == 1
    assert [w["code"] for w in doc["warnings"]] == ["cache_over_cap"]
    assert folder.is_dir()


def test_text_output(caplog):
    folder = _folder("a-00000000000000aa", 90, size=10 * KB)
    _folder("b-00000000000000bb", 1, size=10 * KB)
    with caplog.at_level("INFO"):
        assert cli.main(["cache", "--max-size", "15KB", "--dry-run"]) == 0
    assert f"Would remove {folder}" in caplog.text
    assert "Would remove 1 cache folder for the 15 KB cap" in caplog.text
    assert "kept 1 used more recently" in caplog.text


def test_removals_are_logged_before_the_over_cap_warning(tmp_path, caplog):
    folder = _folder("a-00000000000000aa", 90, size=10 * KB)
    src = _source(tmp_path)
    keep = cache.source_dir(src)
    write(keep / "audio16k.wav", b"\0" * (10 * KB))
    _age(keep, 90)
    _project("p", [str(src)])
    with caplog.at_level(logging.INFO):
        assert cli.main(["cache", "--max-size", "5KB"]) == 0
    msgs = [r.getMessage() for r in caplog.records]
    removed = next(i for i, m in enumerate(msgs) if m.startswith(f"Removed {folder}"))
    summary = next(i for i, m in enumerate(msgs) if m.startswith("Removed 1 cache folder"))
    warned = next(i for i, m in enumerate(msgs) if "over its 5 KB cap" in m)
    assert removed < summary < warned
    assert not folder.exists() and keep.is_dir()


def test_cap_must_be_positive():
    with pytest.raises(ValueError, match="1 byte or more"):
        cacheprune.cap(0)


# --------------------------------------------------------------------------- automatic pass
def _analyze_marking(monkeypatch, src):
    """Fake ``analyze`` that uses the cache folder of ``src``, as a real run does."""
    import cutpoint.analyze  # noqa: PLC0415

    def fake(*a, **kw):
        write(cache.source_dir(src) / "audio16k.wav", b"\0" * (10 * KB))

    monkeypatch.setattr(cutpoint.analyze, "analyze", fake)


def _analyze(capsys, src, *extra: str) -> tuple[int, dict]:
    capsys.readouterr()
    code = cli.main(["analyze", str(src), "--out", "p", "--style", "gaming", *extra, "--json"])
    return code, envelope(capsys.readouterr().out)


def test_auto_pass_runs_after_analyze_when_configured(home, tmp_path, monkeypatch, capsys):
    set_config(home, cache_max_size="35KB")
    src = _source(tmp_path)
    _analyze_marking(monkeypatch, src)
    old = _folder("a-00000000000000aa", 90, size=10 * KB)
    older = _folder("b-00000000000000bb", 120, size=10 * KB)
    recent = _folder("c-00000000000000cc", 5, size=10 * KB)
    their_src = _source(tmp_path, "theirs.mp4")
    _project("other", [str(their_src)])
    theirs = cache.source_dir(their_src)
    write(theirs / "audio16k.wav", b"\0" * (10 * KB))
    _age(theirs, 400)  # the least recently used of all
    cache._USED.clear()  # made before this run

    code, doc = _analyze(capsys, src)
    assert code == 0 and doc["ok"] and doc["warnings"] == []
    assert not older.exists() and not old.exists()  # 50 KB -> 30 KB
    assert recent.is_dir() and theirs.is_dir()  # a project's folder: never by the auto pass
    assert cache.source_dir(src, create=False).is_dir()  # the current run's source


def test_auto_pass_never_removes_the_current_runs_sources(home, tmp_path, monkeypatch, capsys):
    set_config(home, cache_max_size="1KB")
    src = _source(tmp_path)
    _analyze_marking(monkeypatch, src)
    folder = cache.source_dir(src)
    write(folder / "audio16k.wav", b"\0" * (10 * KB))
    _age(folder, 400)  # long unused on disk, but this run uses it
    cache._USED.clear()

    code, doc = _analyze(capsys, src)
    assert code == 0 and folder.is_dir()
    [w] = doc["warnings"]
    assert w["code"] == "cache_over_cap" and "in use" in w["message"]


def test_no_key_no_pass(tmp_path, monkeypatch, capsys):
    src = _source(tmp_path)
    _analyze_marking(monkeypatch, src)
    monkeypatch.setattr(cacheprune, "cap", lambda *a, **kw: pytest.fail("no pass without a key"))
    old = _folder("a-00000000000000aa", 400, size=10 * KB)
    code, doc = _analyze(capsys, src)
    assert code == 0 and doc["warnings"] == [] and old.is_dir()


def test_a_failed_run_has_no_pass(home, tmp_path, monkeypatch, capsys):
    import cutpoint.analyze  # noqa: PLC0415

    set_config(home, cache_max_size="1KB")

    def fails(*a, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(cutpoint.analyze, "analyze", fails)
    monkeypatch.setattr(cacheprune, "cap", lambda *a, **kw: pytest.fail("no pass after a failure"))
    code, doc = _analyze(capsys, _source(tmp_path))
    assert code == 1 and doc["error"]["code"] == "error"


def test_other_commands_have_no_pass(home, monkeypatch, capsys):
    set_config(home, cache_max_size="1KB")
    monkeypatch.setattr(cacheprune, "cap", lambda *a, **kw: pytest.fail("no pass after paths"))
    assert cli.main(["paths", "--json"]) == 0
    assert {"analyze", "edit", "events", "360 analyze"} == cli.CACHE_CAP_COMMANDS


@pytest.mark.parametrize("value", ["lots", "0", True, {"gb": 5}])
def test_bad_config_value_is_a_warning_and_no_pass(home, tmp_path, monkeypatch, capsys, value):
    set_config(home, cache_max_size=value)
    src = _source(tmp_path)
    _analyze_marking(monkeypatch, src)
    monkeypatch.setattr(cacheprune, "cap", lambda *a, **kw: pytest.fail("no pass"))
    code, doc = _analyze(capsys, src)
    assert code == 0 and doc["ok"]
    [w] = doc["warnings"]
    assert w["code"] == "cache_cap_failed" and "cache_max_size" in w["message"]
    assert w["files"] == [str(paths.config_file())]


@pytest.mark.parametrize("err", [OSError(13, "denied"), KeyboardInterrupt()])
def test_a_failing_pass_is_a_warning(home, tmp_path, monkeypatch, capsys, caplog, err):
    set_config(home, cache_max_size=0.001)
    src = _source(tmp_path)
    _analyze_marking(monkeypatch, src)

    def fails(*a, **kw):
        assert runstate._ACTIVE is None  # after the run's record and lock
        raise err

    monkeypatch.setattr(cacheprune, "cap", fails)
    with caplog.at_level(logging.WARNING):
        code, doc = _analyze(capsys, src)
    assert code == 0 and doc["ok"] and doc["error"] is None
    assert [w["code"] for w in doc["warnings"]] == ["cache_cap_failed"]
    assert any("could not be checked" in m for m in messages(caplog))


def test_another_prune_running_is_a_warning(home, tmp_path, monkeypatch, capsys):
    set_config(home, cache_max_size="1KB")
    src = _source(tmp_path)
    _analyze_marking(monkeypatch, src)
    _folder("a-00000000000000aa", 400, size=10 * KB)
    with folders.swap_lock(paths.cache_dir() / cacheprune.PRUNE_LOCK):
        code, doc = _analyze(capsys, src)
    assert code == 0 and [w["code"] for w in doc["warnings"]] == ["cache_cap_failed"]


# --------------------------------------------------------------------------- runs going on
def test_a_running_project_without_files_keeps_the_folder_it_just_made(tmp_path, monkeypatch, cap):
    """A first analyze names its sources only after the first transcript (F1)."""
    monkeypatch.setattr(cacheprune, "RECENT_USE_S", 0.0)  # not kept as recently used
    project = projects_dir() / "new"
    with folders.swap_lock(project / runstate.LOCK_NAME, project):
        folder = cache.source_dir(_source(tmp_path))
        write(folder / "audio16k.wav", b"\0" * (10 * KB))
        cache._USED.clear()
        doc = cap("1KB")
    assert doc["outputs"]["removed"] == [] and doc["outputs"]["kept"]["in_use"] == 1
    assert folder.is_dir()


def test_a_folder_used_before_the_run_started_may_go(tmp_path, monkeypatch, cap):
    """Only folders used from a minute before the run's lock on count as the run's."""
    old = _folder("a-00000000000000aa", 90, size=10 * KB)
    project = projects_dir() / "new"
    with folders.swap_lock(project / runstate.LOCK_NAME, project):
        doc = cap("1KB")
    assert [r["path"] for r in doc["outputs"]["removed"]] == [str(old)]


@pytest.mark.parametrize("hours", [0.5, 1.5])
def test_a_folder_used_within_two_hours_stays(cap, hours):
    """A command without a run lock (detect, the AI Chat) may be using it; mark_used stamps
    a folder once an hour, so one read 59 minutes ago may look 2 hours old at most (F5)."""
    folder = _folder("a-00000000000000aa", hours / 24, size=10 * KB)
    doc = cap("1KB", "--all")
    assert doc["outputs"]["removed"] == [] and doc["outputs"]["kept"]["in_use"] == 1
    assert folder.is_dir()


def test_a_run_starting_after_the_listing_keeps_its_folder(tmp_path, monkeypatch, cap):
    import contextlib  # noqa: PLC0415

    folder = _folder("a-00000000000000aa", 2, size=10 * KB)
    project = projects_dir() / "new"
    project.mkdir(parents=True)
    # the run took its lock long after the folder's last use, as far as the check can tell
    monkeypatch.setattr(cacheprune, "RUN_START_SLACK_S", 3 * 86400.0)
    real, calls = cacheprune._locked, []
    with contextlib.ExitStack() as held:
        lock = folders.swap_lock(project / runstate.LOCK_NAME, project)

        def locked(path):
            calls.append(path)
            if len(calls) == 1:  # the listing: a run starts right after it
                held.enter_context(lock)
            return real(path)

        monkeypatch.setattr(cacheprune, "_locked", locked)
        doc = cap("1KB")
    assert doc["outputs"]["removed"] == [] and doc["outputs"]["kept"]["in_use"] == 1
    assert folder.is_dir()


# --------------------------------------------------------------------------- case
def test_project_folders_match_in_any_case_where_paths_do(tmp_path, monkeypatch, cap):
    """On Windows a project may name its source in another case than the folder has."""
    src = _source(tmp_path, "Match.mp4")
    folder = cache.source_dir(src)
    write(folder / "audio16k.wav", b"\0" * (10 * KB))
    _age(folder, 90)
    upper = folder.with_name(folder.name.upper())
    _project("p", [str(src)])
    gone = _folder("other-00000000000000cc", 90, size=10 * KB)
    real = cacheprune.os.path.normcase
    monkeypatch.setattr(cacheprune.os.path, "normcase", lambda p: real(p).lower())
    owners = cacheprune._owners()
    assert owners.owns(upper.name) and owners.owns(folder.name)
    # an offline source: every folder named after it, in any case
    _project("q", [str(tmp_path / "offline" / "Clip.mp4")])
    owners = cacheprune._owners()
    assert owners.owns("CLIP-00000000000000dd") and owners.owns("clip@60-00000000000000dd")
    monkeypatch.setattr(cacheprune.os.path, "normcase", real)
    if real("A") == "A":
        assert not cacheprune._owners().owns("CLIP-00000000000000dd")
    assert cap("1KB")["outputs"]["count"] == 1 and not gone.exists()


def test_a_stale_run_lock_of_another_computer_is_named(tmp_path, cap):
    """A lock left by a run on another computer counts as held: the warning names it (F6)."""
    import os  # noqa: PLC0415
    import time  # noqa: PLC0415

    project = projects_dir() / "elsewhere"
    lock = folders.lock_path(project / runstate.LOCK_NAME)
    record = {"pid": 4242, "host": "another-computer", "started": "x", "token": "t"}
    write(lock, json.dumps(record))
    taken = time.time() - 10 * 86400
    os.utime(lock, (taken, taken))
    kept = _folder("a-00000000000000aa", 5, size=10 * KB)  # used since the lock was taken
    old = _folder("b-00000000000000bb", 30, size=10 * KB)  # before it
    doc = cap("1KB")
    assert [r["path"] for r in doc["outputs"]["removed"]] == [str(old)]
    assert kept.is_dir() and doc["outputs"]["kept"]["in_use"] == 1
    [w] = doc["warnings"]
    assert w["code"] == "cache_over_cap"
    assert f"the run lock {lock} (taken " in w["message"]
    assert "delete it if no run is active" in w["message"]


def test_no_lock_named_when_no_run_kept_anything(tmp_path, cap):
    folder = _folder("a-00000000000000aa", 0.5 / 24, size=10 * KB)
    project = projects_dir() / "new"
    with folders.swap_lock(project / runstate.LOCK_NAME, project):
        doc = cap("1KB")
    [w] = doc["warnings"]
    assert folder.is_dir() and "the run lock" not in w["message"]
