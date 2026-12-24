"""#2088: the stall watchdog of ``ffmpeg_utils.run(watch=...)`` and the clip export's retry.

The watched children are small Python programs (``sys.executable``, on Windows a venv's
launcher that runs the interpreter as its own child) standing in for ffmpeg; the watchdog's
constants are shrunk so a window is a second or a few."""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from conftest import media_info
from cutpoint import encode, ffmpeg_utils, jsonout, procs
from cutpoint.ffmpeg_utils import FFmpegStalled, Watch

# CPU work counted in CPU time, not wall time, so a loaded machine only makes it slower: n
# rounds of 0.1 s CPU, each followed by 0.3 s asleep (well above CPU_MIN_S per window)
BUSY = (
    "import time\nfor _ in range({n}):\n    t = time.process_time() + 0.1\n"
    "    while time.process_time() < t: pass\n    time.sleep(0.3)"
)
SLEEP = "import time; time.sleep(30)"
WAKEUPS = "import time\nfor _ in range(1500): time.sleep(0.02)"
# a wrapper (a shim, a launcher): runs argv[1] as Python in its child and waits, idle itself
WRAP = "import subprocess, sys; sys.exit(subprocess.call([sys.executable, '-c', sys.argv[1]]))"
WIDE_S = 3.0  # the window of the tests where a child must NOT be stopped


def pid_line(path: Path) -> str:
    """Python that writes its pid to ``path`` (to check afterwards that it is dead)."""
    tmp = f"{path}.tmp"
    return f"import os; open({tmp!r}, 'w').write(str(os.getpid())); os.replace({tmp!r}, {str(path)!r})\n"


def dead(pid_file: Path) -> bool:
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while procs.pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)  # a killed process of another parent is reaped by init
    return not procs.pid_alive(pid) or _zombie(pid)


def _zombie(pid: int) -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


@pytest.fixture
def spawned(monkeypatch) -> list[subprocess.Popen]:
    """Shrunk constants; ``run(["python", *args])`` runs ``sys.executable *args``; the list
    gets every child started."""
    monkeypatch.setattr(ffmpeg_utils, "POLL_S", 0.05)
    monkeypatch.setattr(ffmpeg_utils, "CPU_MIN_S", 0.05)
    monkeypatch.setattr(ffmpeg_utils, "KILL_WAIT_S", 5.0)
    monkeypatch.setattr(ffmpeg_utils, "_command", lambda _tool, args: [sys.executable, *args])
    children: list[subprocess.Popen] = []
    spawn = ffmpeg_utils._spawn

    def recording(*a, **kw):
        proc = spawn(*a, **kw)
        children.append(proc)
        return proc

    monkeypatch.setattr(ffmpeg_utils, "_spawn", recording)
    return children


def _run(*args: str, stall: float | None = 1.0, cap: float | None = None) -> str:
    return ffmpeg_utils.run(["python", *args], watch=Watch("t.mp4", cap, stall))


@pytest.mark.slow
@pytest.mark.parametrize(
    "code",
    [
        BUSY.format(n=12),  # about 5 s, past the window
        # only I/O: 2 MiB written every 0.3 s for about 4 s, almost no CPU
        "import sys, time\nb = bytes(2 << 20)\nwith open(sys.argv[1], 'wb') as f:\n"
        "    for _ in range(14):\n        f.write(b); f.flush(); time.sleep(0.3)",
        # #2088 (c): 1 MB on stderr (more than a pipe holds), then a short sleep
        "import sys, time; sys.stderr.write('e' * 1000000); sys.stderr.flush(); time.sleep(0.3)",
    ],
    ids=["busy", "io-only", "full-pipe"],
)
def test_a_child_with_signs_of_life_is_not_stopped(spawned, tmp_path, code):
    out = _run("-c", code, str(tmp_path / "o.bin"), stall=WIDE_S)
    assert spawned[0].returncode == 0
    if "stderr" in code:
        assert out.count("e") == 1000000


@pytest.mark.slow
def test_a_busy_ffmpeg_behind_an_idle_wrapper_is_not_stopped(spawned):
    """#2088 F1/F2: a wrapper script, a shim or a launcher waits while its child (the real
    ffmpeg) works: the tree is watched, not the idle wrapper."""
    _run("-c", WRAP, BUSY.format(n=12), stall=WIDE_S)
    assert spawned[0].returncode == 0


@pytest.mark.parametrize(
    "code",
    [SLEEP, WAKEUPS, "wrapped", "orphaned"],
    ids=["asleep", "tiny-wakeups", "wrapped", "orphaned"],
)
def test_a_child_without_signs_of_life_is_stopped_with_all_it_started(spawned, tmp_path, code):
    """``wrapped``: the asleep ffmpeg behind a wrapper; ``orphaned``: the wrapper ended and left
    it running with the pipes. Afterwards nothing of the tree runs (#2088 F1: no orphan can go
    on writing the part file beside the retry)."""
    pids = tmp_path / "grandchild.pid"
    if code == "wrapped":
        args = ["-c", WRAP, pid_line(pids) + SLEEP]
    elif code == "orphaned":
        child = pid_line(pids) + SLEEP
        args = ["-c", f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}])"
                "; import time; time.sleep(0.3)"]  # fmt: skip
    else:
        args = ["-c", code]
    t0 = time.monotonic()
    with pytest.raises(FFmpegStalled) as caught:
        _run(*args, stall=1.0)
    assert (caught.value.kind, caught.value.seconds, caught.value.final) == ("stall", 1.0, False)
    assert spawned[0].poll() is not None  # dead and reaped before the error
    if code in ("wrapped", "orphaned"):
        assert dead(pids)
    assert time.monotonic() - t0 < 15


def test_a_busy_child_past_the_cap_is_stopped(spawned):
    with pytest.raises(FFmpegStalled) as caught:
        _run("-c", BUSY.format(n=100), stall=None, cap=0.5)
    assert caught.value.kind == "cap"
    assert spawned[0].poll() is not None


def test_a_child_that_ends_as_it_is_killed_leaves_nothing_running(spawned, monkeypatch):
    """It exits by itself right before the kill: the stall is reported, no process is left."""
    real = procs.ProcessTree.kill

    def kill(self):
        self.proc.terminate()
        self.proc.wait()
        real(self)  # on a process that has ended

    monkeypatch.setattr(procs.ProcessTree, "kill", kill)
    with pytest.raises(FFmpegStalled):
        _run("-c", SLEEP, stall=0.3)
    assert spawned[0].returncode is not None


def test_a_tree_that_has_ended_is_not_judged(spawned, monkeypatch):
    """#2088 (b): counters of processes that have exited stand still until communicate
    returns; that is no stall."""
    ended = procs.Activity(0.0, 0, changed=False, running=False)
    monkeypatch.setattr(procs.ProcessTree, "sample", lambda _self: ended)
    _run("-c", "import time; time.sleep(1.0)", stall=0.3)
    assert spawned[0].returncode == 0


@pytest.mark.slow
def test_time_the_machine_slept_starts_the_window_again(spawned, monkeypatch):
    """A jump of the clock (300 s) between two readings is no stall and not counted by the
    cap: the asleep child (3.5 s) outlives a 3 s window only because the window restarts."""
    t0 = time.monotonic()
    monkeypatch.setattr(
        ffmpeg_utils, "_now", lambda: time.monotonic() + (300 if time.monotonic() - t0 > 2 else 0)
    )
    _run("-c", "import time; time.sleep(3.5)", stall=3.0, cap=8.0)
    assert spawned[0].returncode == 0


def test_without_activity_readings_only_the_cap_stops_a_child(spawned, monkeypatch):
    """Counters that cannot be read (from the start, or no longer) never count as a stall."""
    first = procs.Activity(0.0, 0, changed=False, running=True)
    readings: list[procs.Activity | None] = [first]  # one reading, then none
    monkeypatch.setattr(
        procs.ProcessTree, "sample", lambda _self: readings.pop() if readings else None
    )
    _run("-c", "import time; time.sleep(0.8)", stall=0.2)  # cannot tell: never stopped as stalled
    readings.append(first)
    with pytest.raises(FFmpegStalled) as caught:
        _run("-c", SLEEP, stall=0.2, cap=0.5)
    assert caught.value.kind == "cap"


@pytest.mark.parametrize("where", ["poll-loop", "kill-wait", "scope-cancel"])
def test_ctrl_c_wins_over_the_stall(spawned, monkeypatch, where):
    """#2088 (d): Ctrl+C or the UI's Stop during the watched run or the kill's wait is an
    interrupt (exit 130), never a stall to retry; the child is dead."""
    scope = ffmpeg_utils.ChildScope()
    if where == "poll-loop":
        calls = iter(range(100))
        real = procs.ProcessTree.sample

        def sample(self):
            if next(calls) == 3:
                raise KeyboardInterrupt
            return real(self)

        monkeypatch.setattr(procs.ProcessTree, "sample", sample)
    else:
        real_kill = procs.ProcessTree.kill

        def kill(self):
            real_kill(self)
            proc = self.proc
            if where == "scope-cancel":
                scope.cancel()
            elif "wait" not in vars(proc):  # Ctrl+C during the wait after the kill (once)

                def wait(*_a, **_kw):
                    del proc.wait
                    raise KeyboardInterrupt

                proc.wait = wait

        monkeypatch.setattr(procs.ProcessTree, "kill", kill)
    with ffmpeg_utils.child_scope(scope), pytest.raises(KeyboardInterrupt):
        _run("-c", SLEEP, stall=0.3)
    child = spawned[0]
    subprocess.Popen.wait(child, 5)
    assert child.returncode is not None


def test_the_ui_stop_reaches_the_ffmpeg_behind_a_wrapper(spawned, tmp_path):
    """#2088 F1: ChildScope.kill (Ctrl+C in a parallel export, the UI's Stop) ends the whole
    watched tree, not only the wrapper."""
    scope = ffmpeg_utils.ChildScope()
    pids = tmp_path / "grandchild.pid"

    def stop() -> None:
        deadline = time.monotonic() + 30
        while not pids.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        scope.kill()

    threading.Thread(target=stop, daemon=True).start()
    with ffmpeg_utils.child_scope(scope), pytest.raises(KeyboardInterrupt):
        _run("-c", WRAP, pid_line(pids) + SLEEP, stall=None)
    assert dead(pids)


def test_a_tree_that_does_not_end_after_the_kill_is_not_retried(spawned, monkeypatch):
    """#2088 F4: something of the tree still runs after the kill's wait: a final error that
    says what to do, and the child stays in its scope so a later stop still reaches it."""
    monkeypatch.setattr(ffmpeg_utils, "KILL_WAIT_S", 0.3)
    monkeypatch.setattr(procs.ProcessTree, "alive", lambda _self: True)
    scope = ffmpeg_utils.ChildScope()
    with ffmpeg_utils.child_scope(scope), pytest.raises(FFmpegStalled) as caught:
        _run("-c", SLEEP, stall=0.3)
    assert caught.value.final and "Close the program" in str(caught.value)
    assert spawned[0] in scope._procs


def test_a_run_without_watch_is_started_and_read_as_before(spawned, monkeypatch):
    def tree(_proc):
        raise AssertionError("an unwatched run made a ProcessTree")

    popen = subprocess.Popen
    options: list[dict] = []

    def recording(*a, **kw):
        options.append(kw)
        return popen(*a, **kw)

    monkeypatch.setattr(procs, "ProcessTree", tree)
    monkeypatch.setattr(subprocess, "Popen", recording)
    out = ffmpeg_utils.run(["python", "-c", "import time; time.sleep(0.3); print('ok')"])
    assert out.strip() == "ok"
    assert "creationflags" not in options[0]


@pytest.mark.parametrize(
    ("value", "window"),
    [(None, 120.0), ("0", None), ("600", 600.0), ("abc", "error"), ("-5", "error")],
)
def test_stall_timeout_variable(monkeypatch, value, window):
    if value is None:
        monkeypatch.delenv("CUTPOINT_STALL_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("CUTPOINT_STALL_TIMEOUT", value)
    if window == "error":
        with pytest.raises(ValueError, match="CUTPOINT_STALL_TIMEOUT"):
            ffmpeg_utils.stall_window()
    else:
        assert ffmpeg_utils.stall_window() == window


# -- the counters ---------------------------------------------------------------------------


def test_counters_of_a_proc_stat_line_with_spaces_and_parentheses_in_the_name():
    rest = ["S", "77", *["0"] * 9, "250", "50", "7", "3", *["0"] * 4, "9000", *["0"] * 20]
    st = procs.parse_stat(f"1234 (ff (mp) eg) 1) {' '.join(rest)}")
    assert st == procs.StatFields("S", 77, 300, 10, 9000)
    assert procs.io_bytes("rchar: 100\nwchar: 23\nsyscr: 9\nread_bytes: 4096\n") == 123
    with pytest.raises(ValueError):
        procs.io_bytes("syscr: 9\n")
    parents = procs.parse_ps("  10     1\n  11    10\n  12    11\n  13     1\n")
    assert procs.tree_pids(10, parents) == {10, 11, 12}


def test_counters_of_a_windows_job():
    """JOBOBJECT_BASIC_AND_IO_ACCOUNTING_INFORMATION as QueryInformationJobObject fills it."""
    buf = struct.pack("<4q4I6Q", 15_000_000, 5_000_000, 1, 1, 99, 3, 2, 1, 5, 6, 7, 10, 20, 999)
    assert len(buf) == 96
    assert procs.job_accounting(buf) == procs.JobAccounting(2.0, 30, 3, 2)


@pytest.mark.skipif(not sys.platform.startswith(("linux", "win")), reason="Linux and Windows")
@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "behind-a-wrapper"])
def test_counters_of_a_running_tree_grow_with_its_work(tmp_path, wrapped):
    work = (
        "import sys, time\nt = time.process_time() + 0.3\nwhile time.process_time() < t: pass\n"
        f"open({str(tmp_path / 'o')!r}, 'wb').write(bytes(3 << 20))\n"
        "print('done', flush=True)\ntime.sleep(30)"
    )
    args = ["-c", WRAP, work] if wrapped else ["-c", work]
    proc = subprocess.Popen(
        [sys.executable, *args], stdout=subprocess.PIPE, text=True, **procs.watched_popen()
    )
    tree = procs.ProcessTree(proc)
    try:
        first = tree.sample()
        assert proc.stdout is not None and proc.stdout.readline() == "done\n"
        later = tree.sample()
    finally:
        tree.kill()
        proc.wait(5)
        proc.stdout.close()  # type: ignore[union-attr]
    assert first is not None and later is not None
    assert later.cpu_s - first.cpu_s >= 0.25 and later.io_bytes - first.io_bytes >= 3 << 20
    assert not tree.alive()


# -- the clip export ------------------------------------------------------------------------

STANDIN = """\
import pathlib, sys, time
count = pathlib.Path(sys.argv[1])
n = int(count.read_text()) if count.exists() else 0
count.write_text(str(n + 1))
pathlib.Path(sys.argv[-1]).write_bytes(b"half" if n < {stalls} else b"clip")
if n < {stalls}:
    time.sleep(30)
"""


@pytest.fixture
def standin(monkeypatch, tmp_path, spawned):
    """``encode``'s ffmpeg is :data:`STANDIN`: it stalls its first ``stalls`` runs (set the
    text with :func:`_standin`); the CPU encoder; clips probe as 2 s long."""
    monkeypatch.setenv("CUTPOINT_VIDEO_ENCODER", "cpu")
    monkeypatch.setenv("CUTPOINT_STALL_TIMEOUT", "1")
    monkeypatch.setattr(encode, "probe", lambda path: media_info(Path(path), duration=2.0))
    count = tmp_path / "runs.txt"

    def install(stalls: int, wrapper: bool = False) -> Path:
        script = tmp_path / "ffmpeg_standin.py"
        script.write_text(STANDIN.format(stalls=stalls), encoding="utf-8")
        exe = [sys.executable, str(script)]
        if wrapper:  # a wrapper script as the ffmpeg path, without exec (#2088 F1)
            sh = tmp_path / "ffmpeg-wrapper.sh"
            sh.write_text(f'#!/bin/sh\n"{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
            sh.chmod(0o755)
            exe = [str(sh)]
        monkeypatch.setattr(ffmpeg_utils, "_command", lambda _t, args: [*exe, str(count), *args])
        return count

    return install


def _export(tmp_path: Path) -> Path:
    info = media_info(tmp_path / "src.mp4")
    out = tmp_path / "clips" / "001_a.mp4"
    out.parent.mkdir()
    encode.export_clip_checked(
        info.path, info, 0.0, 2.0, out, encode.OutputFormat(64, 48, 25), False
    )
    return out


@pytest.mark.parametrize(
    "wrapper",
    [False, pytest.param(True, marks=pytest.mark.skipif(os.name == "nt", reason="a sh script"))],
    ids=["ffmpeg", "behind-a-wrapper"],
)
def test_a_clip_whose_ffmpeg_stalls_once_is_exported_again(standin, tmp_path, wrapper):
    count = standin(stalls=1, wrapper=wrapper)
    with jsonout.run("clips") as res:
        out = _export(tmp_path)
    assert out.read_bytes() == b"clip"
    assert count.read_text() == "2"
    assert [p.name for p in out.parent.iterdir()] == ["001_a.mp4"]  # no part file
    [warning] = res.warnings
    assert warning["code"] == "export_stalled"
    assert "001_a.mp4" in warning["message"] and "for 1 s" in warning["message"]
    assert warning["files"] == [str(tmp_path / "src.mp4")]


def test_a_clip_whose_ffmpeg_stalls_twice_stops_with_what_to_do(standin, tmp_path):
    count = standin(stalls=2)
    with pytest.raises(FFmpegStalled, match="twice") as caught:
        _export(tmp_path)
    assert "CUTPOINT_STALL_TIMEOUT=600" in str(caught.value) and str(tmp_path) in str(caught.value)
    assert count.read_text() == "2"  # no third run: the short-read retry adds none
    assert list((tmp_path / "clips").iterdir()) == []  # no clip, no part


def test_the_short_read_retry_and_the_silent_export_share_the_one_stall_retry(monkeypatch):
    """A clip's ClipSound carries its retry across every export of it."""
    monkeypatch.delenv("CUTPOINT_STALL_TIMEOUT", raising=False)
    runs: list[Watch | None] = []

    def run(_args, watch=None):
        runs.append(watch)
        raise FFmpegStalled("stall", kind="stall", seconds=120.0)

    monkeypatch.setattr(encode, "run", run)
    sound = encode.ClipSound(stalled=True)  # an earlier export of the clip used it
    enc = ffmpeg_utils.VideoEncoder("cpu")
    with pytest.raises(FFmpegStalled, match="twice"):
        encode._run_watched(["ffmpeg"], enc, Path("s.mp4"), 30.0, "001_a.mp4", sound)
    assert len(runs) == 1
    assert runs[0] == Watch("001_a.mp4", 600.0, 120.0)


@pytest.mark.skipif(not sys.platform.startswith(("linux", "win")), reason="Linux and Windows")
def test_the_counters_keep_what_an_ended_process_did(tmp_path):
    """A descendant that exits (reaped by its own parent, not the watched child) takes its
    counters with it; the tree's stay where they were, and the change counts as life."""
    worker = (
        "import time\nt = time.process_time() + 0.3\nwhile time.process_time() < t: pass\n"
        "print('busy', flush=True)\ntime.sleep(0.5)"
    )
    middle = (
        f"import subprocess, sys, time; subprocess.call([sys.executable, '-c', {worker!r}]); "
        "print('done', flush=True); time.sleep(30)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", WRAP, middle], stdout=subprocess.PIPE, text=True,
        **procs.watched_popen(),
    )  # fmt: skip
    tree = procs.ProcessTree(proc)
    try:
        assert proc.stdout is not None and proc.stdout.readline() == "busy\n"
        during = tree.sample()
        assert proc.stdout.readline() == "done\n"
        after = tree.sample()
    finally:
        tree.kill()
        proc.wait(5)
        proc.stdout.close()  # type: ignore[union-attr]
    assert during is not None and after is not None
    assert during.cpu_s >= 0.25 and after.cpu_s >= during.cpu_s and after.changed
