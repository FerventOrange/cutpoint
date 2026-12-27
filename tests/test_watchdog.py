"""#2088: the stall watchdog of ``ffmpeg_utils.run(watch=...)`` and the clip export's retry.

The watched children are small Python programs (``sys.executable``, on Windows a venv's
launcher that runs the interpreter as its own child) standing in for ffmpeg; the watchdog's
constants are shrunk so a window is a second or a few."""

from __future__ import annotations

import gc
import os
import struct
import subprocess
import sys
import threading
import time
import types
import weakref
from pathlib import Path

import pytest

import _watchdog
from _watchdog import (
    BUSY,
    LEAVES,
    READ,
    WIDE_S,
    _counted,
    alive_from,
    holder,
    read_in_steps,
    seen,
    started,
)
from conftest import media_info
from cutpoint import clips, encode, ffmpeg_utils, jsonout, procs
from cutpoint.ffmpeg_utils import FFmpegStalled, Watch

# The end of a stand-in that is meant to be stopped: one the watchdog never judged exits 3 at
# its own end, an FFmpegError (with the watch readings) in every test, never a run that passes
# as finished. The stand-ins of the tests where a child must NOT be stopped exit 0.
UNSTOPPED = "\nimport sys; sys.exit(3)"
SLEEP = "import time; time.sleep(30)" + UNSTOPPED
WAKEUPS = "import time\nfor _ in range(1500): time.sleep(0.02)" + UNSTOPPED
# a wrapper (a shim, a launcher): runs argv[1] as Python in its child and waits, idle itself
WRAP = "import subprocess, sys; sys.exit(subprocess.call([sys.executable, '-c', sys.argv[1]]))"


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
def test_a_child_with_signs_of_life_is_not_stopped(spawned, tmp_path, monkeypatch, code):
    out = _run("-c", started(monkeypatch, tmp_path) + code, str(tmp_path / "o.bin"), stall=WIDE_S)
    assert spawned[0].returncode == 0
    if "stderr" in code:
        assert out.count("e") == 1000000


@pytest.mark.slow
def test_a_busy_ffmpeg_behind_an_idle_wrapper_is_not_stopped(spawned, tmp_path, monkeypatch):
    """#2088 F1/F2: a wrapper script, a shim or a launcher waits while its child (the real
    ffmpeg) works: the tree is watched, not the idle wrapper (the child has started: its
    first line has run)."""
    _run("-c", WRAP, started(monkeypatch, tmp_path) + BUSY.format(n=12), stall=WIDE_S)
    assert spawned[0].returncode == 0


posix = pytest.mark.skipif(os.name == "nt", reason="POSIX: on Windows every watched run reads so")


@pytest.mark.parametrize(
    "code",
    [SLEEP, WAKEUPS, "wrapped", "orphaned", pytest.param("orphaned-read-in-steps", marks=posix)],
    ids=["asleep", "tiny-wakeups", "wrapped", "orphaned", "orphaned-read-in-steps"],
)
def test_a_child_without_signs_of_life_is_stopped_with_all_it_started(
    spawned, tmp_path, monkeypatch, code
):
    """``wrapped``: the asleep ffmpeg behind a wrapper; ``orphaned``: the wrapper ended and left
    it running with the pipes (``read-in-steps``: read as on Windows, #2208). Afterwards nothing
    of the tree runs (#2088 F1: no orphan can go on writing the part file beside the retry).
    The asleep ffmpeg is judged only once it has written its pid (:func:`started`), the wrapper
    of ``orphaned`` ends only then (on Linux also once a reading has listed it, :func:`seen`;
    the Windows job has it from its start), and it ends only when the test says so: a run the
    watchdog never judged cannot end as a success meanwhile."""
    pids, stop = tmp_path / "grandchild.pid", tmp_path / "stop"
    grandchild = code not in (SLEEP, WAKEUPS)
    if not grandchild:
        args = ["-c", code]
    else:
        child = pid_line(pids) + started(monkeypatch, tmp_path) + holder(stop) + UNSTOPPED
        args = ["-c", WRAP, child]
        if code.startswith("orphaned"):
            waits = [str(pids)]
            if sys.platform.startswith("linux"):
                waits.append(str(seen(monkeypatch, tmp_path)))
            args = ["-c", LEAVES, child, "0", *waits]
        if code == "orphaned-read-in-steps":
            read_in_steps(monkeypatch)
    t0 = time.monotonic()
    try:
        with pytest.raises(FFmpegStalled) as caught:
            _run(*args, stall=1.0)
        got = caught.value
        assert (got.kind, got.seconds, got.final) == ("stall", 1.0, False)
        assert spawned[0].poll() is not None  # dead and reaped before the error
        if grandchild:
            assert dead(pids)
        assert time.monotonic() - t0 < 15
    finally:
        stop.touch()  # a holder the stop missed ends now (no pid read from a file is signalled)


def test_a_busy_child_past_the_cap_is_stopped(spawned):
    with pytest.raises(FFmpegStalled) as caught:
        _run("-c", BUSY.format(n=100) + UNSTOPPED, stall=None, cap=0.5)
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
def test_time_the_machine_slept_starts_the_window_again(spawned, tmp_path, monkeypatch):
    """A jump of the clock (300 s) between two readings is no stall and counts only
    :data:`ffmpeg_utils.JUMP_S` (10 s) toward the cap: the idle child outlives a 3 s window
    (4 s of the watchdog's clock without the jump) only because the window restarts, and a
    20 s cap (14 s on its clock; the whole jump would be 304 s). The clock is scripted, one
    value a reading, and stands at 304 s once it has told the child to end, so no reading of
    a loaded runner comes late."""
    go = tmp_path / "go"
    clock = iter([0.0, 1.0, 2.0, 302.0, 303.0])

    def now() -> float:
        t = next(clock, None)
        if t is None:
            go.touch()
            return 304.0
        return t

    monkeypatch.setattr(ffmpeg_utils, "_now", now)
    idle = (
        "import os, time\nend = time.monotonic() + 60\n"
        f"while not os.path.exists({str(go)!r}) and time.monotonic() < end: time.sleep(0.05)"
    )
    _run("-c", idle, stall=3.0, cap=20.0)
    assert go.exists(), "the child ended before the watchdog's clock reached 304 s"
    assert spawned[0].returncode == 0


def _late(monkeypatch, times: list[float], then: float | None = None) -> list[float]:
    """The loop's clock reads ``times``, one a call, then goes on in steps of ``then`` (by
    default it stays at the last); returns the list of the values read."""
    read: list[float] = []

    def now() -> float:
        if len(read) < len(times):
            read.append(times[len(read)])
        else:
            read.append(read[-1] + (then or 0.0))
        return read[-1]

    monkeypatch.setattr(ffmpeg_utils, "_now", now)
    return read


def test_a_watch_late_at_every_step_still_ends_the_run_at_its_cap(spawned, readings, monkeypatch):
    """Every step comes 11 s after the last (more than JUMP_S: a starved machine or thread):
    no step is judged for a stall (1 s window), but each counts JUMP_S on the cap's clock, so
    the idle child is stopped at its 35 s cap on the fourth step (40 s), not left unjudged."""
    read = _late(monkeypatch, [0.0], then=11.0)
    with pytest.raises(FFmpegStalled) as caught:
        _run("-c", SLEEP, stall=1.0, cap=35.0)
    assert (caught.value.kind, caught.value.seconds) == ("cap", 35.0)
    assert read == [0.0, 11.0, 22.0, 33.0, 44.0]  # the loop's start, then four steps
    assert readings.summary(0).steps == 4  # (its jumps are of the real clock, not this one)
    assert readings.report().count("t.mp4: 11.0 s since the last reading") == 4
    assert spawned[0].poll() is not None


def test_a_watch_late_at_every_step_judges_no_stall(spawned, tmp_path, readings, monkeypatch):
    """Without a cap, steps that all come late (11 s apart) start the 1 s window again each
    time: the idle child, which ends once the clock has been read eight times, is not stopped."""
    go = tmp_path / "go"
    read = _late(monkeypatch, [0.0], then=11.0)
    late = ffmpeg_utils._now

    def now() -> float:
        got = late()
        if len(read) >= 8:
            go.touch()
        return got

    monkeypatch.setattr(ffmpeg_utils, "_now", now)
    idle = (
        "import os, time\nend = time.monotonic() + 60\n"
        f"while not os.path.exists({str(go)!r}) and time.monotonic() < end: time.sleep(0.05)"
    )
    _run("-c", idle, stall=1.0)
    assert go.exists(), "the child ended before the clock was read eight times"
    assert spawned[0].returncode == 0
    steps = readings.summary(0).steps
    assert steps >= 7 and readings.report().count("t.mp4: 11.0 s since the last") == steps


def test_one_long_gap_adds_jump_s_to_the_caps_clock_and_starts_the_window_again(
    spawned, monkeypatch
):
    """One gap of 300 s (a machine that slept once) after 1 s of steps: the cap's clock is
    1 + 10 (JUMP_S, not 300) + 1 + 1 = 13 s at the fourth step, where the 13 s cap stops the
    idle child; not stopped as stalled (3 s window): it started again at the gap."""
    read = _late(monkeypatch, [0.0, 1.0, 301.0, 302.0, 303.0, 304.0])
    with pytest.raises(FFmpegStalled) as caught:
        _run("-c", SLEEP, stall=3.0, cap=13.0)
    assert (caught.value.kind, caught.value.seconds) == ("cap", 13.0)
    assert read == [0.0, 1.0, 301.0, 302.0, 303.0]  # capped at the fourth step, not earlier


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
            # the first sample in the loop (0 is the base): raised before any stall judgement,
            # so slow polls of a loaded runner cannot let the 0.3 s window stop the child first
            if next(calls) == 1:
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

# A stand-in's run number (0 first) is its argv[1], counted by the test as it starts the run
# (:func:`_counted`), not by the stand-in: one killed before its first line ran counts too
STANDIN = """\
import pathlib, sys, time
n = int(sys.argv[1])
pathlib.Path(sys.argv[-1]).write_bytes(b"half" if n < {stalls} else b"clip")
if n < {stalls}:
    time.sleep(30)
    sys.exit(3)  # not stopped (UNSTOPPED)
"""


@pytest.fixture
def standin(monkeypatch, tmp_path, spawned):
    """``encode``'s ffmpeg is :data:`STANDIN`: it stalls (idles) its first ``stalls`` runs; the
    runs after them are read as alive (:func:`alive_from`: a 1 s window must not judge a
    fresh interpreter); the CPU encoder; clips probe as 2 s long."""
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
        monkeypatch.setattr(ffmpeg_utils, "_command", _counted(count, exe))
        alive_from(monkeypatch, spawned, stalls)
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
    # The worker exits only once the test has sampled it (a line on its stdin), not after a
    # sleep that a loaded runner can outlast before the sample
    worker = (
        "import sys, time\nt = time.process_time() + 0.3\nwhile time.process_time() < t: pass\n"
        "print('busy', flush=True)\nsys.stdin.readline()"
    )
    middle = (
        f"import subprocess, sys, time; subprocess.call([sys.executable, '-c', {worker!r}]); "
        "print('done', flush=True); time.sleep(30)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", WRAP, middle], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, **procs.watched_popen(),
    )  # fmt: skip
    tree = procs.ProcessTree(proc)
    try:
        assert proc.stdout is not None and proc.stdout.readline() == "busy\n"
        during = tree.sample()
        proc.stdin.write("sampled\n")  # type: ignore[union-attr]
        proc.stdin.flush()  # type: ignore[union-attr]
        assert proc.stdout.readline() == "done\n"
        after = tree.sample()
    finally:
        tree.kill()
        proc.wait(5)
        proc.stdin.close()  # type: ignore[union-attr]
        proc.stdout.close()  # type: ignore[union-attr]
    assert during is not None and after is not None
    assert during.cpu_s >= 0.25 and after.cpu_s >= during.cpu_s and after.changed


# -- the loudness measurements --------------------------------------------------------------

METER = """\
import sys, time
n = int(sys.argv[1])
if n < {stalls}:
    time.sleep(30)
    sys.exit(3)  # not stopped (UNSTOPPED)
for _ in range({busy}):
    t = time.process_time() + 0.1
    while time.process_time() < t: pass
    time.sleep(0.3)
sys.stderr.write("t: 0.5    TARGET:-23 LUFS    M: -20.0 S: -20.0\\nt: 0.6    TARGET:-23 LUFS    M: -inf\\n")
"""


@pytest.fixture
def meter(monkeypatch, tmp_path, spawned):
    """``ffmpeg_utils``' ffmpeg is :data:`METER`: it stalls (idles) its first ``stalls`` runs,
    then works ``busy`` rounds and prints two momentary blocks; returns the run counter's
    path. The runs after the stalled ones are read as alive (:func:`alive_from`); with
    ``real`` they are judged by their real readings once started (:func:`started`)."""
    monkeypatch.setenv("CUTPOINT_STALL_TIMEOUT", "1")
    count = tmp_path / "meter.txt"

    def install(stalls: int, busy: int = 0, real: bool = False) -> Path:
        script = tmp_path / "meter_standin.py"
        first = started(monkeypatch, tmp_path) if real else ""
        script.write_text(first + METER.format(stalls=stalls, busy=busy), encoding="utf-8")
        monkeypatch.setattr(
            ffmpeg_utils, "_command", _counted(count, [sys.executable, str(script)])
        )
        if not real:
            alive_from(monkeypatch, spawned, stalls)
        return count

    return install


def test_measure_watch_has_the_exports_cap_and_the_stall_window(monkeypatch):
    monkeypatch.delenv("CUTPOINT_STALL_TIMEOUT", raising=False)
    assert ffmpeg_utils.measure_watch("a", 10.0) == Watch("a", 600.0, 120.0)
    assert ffmpeg_utils.measure_watch("a", 100.0) == Watch("a", 2000.0, 120.0)
    monkeypatch.setenv("CUTPOINT_STALL_TIMEOUT", "0")
    assert ffmpeg_utils.measure_watch("a", 10.0) is None


def test_an_unwatched_measurement_is_run_as_before(spawned, monkeypatch):
    """No ``watch``: the same argv, no process tree, no creation flags."""
    calls: list[tuple[list[str], dict]] = []

    def fake(args, **kw):
        calls.append((args, kw))
        return "t: 0.5 TARGET:-23 LUFS M: -20.0"

    monkeypatch.setattr(ffmpeg_utils, "run", fake)
    with pytest.raises(ffmpeg_utils.FFmpegError):  # no loudness lines: only the argv matters
        ffmpeg_utils.measure_loudness(Path("v.mp4"))
    assert ffmpeg_utils.clip_momentary(Path("v.mp4"), 1) == [-20.0]
    assert calls[0][0] == [
        *["ffmpeg", "-hide_banner", "-nostats", "-i", "v.mp4", "-vn", "-af"],
        *["ebur128=peak=true:framelog=quiet", "-f", "null", "-"],
    ]
    assert calls[1][0] == [
        *["ffmpeg", "-nostats", "-hide_banner", "-i", "v.mp4", "-filter_complex"],
        *["[0:a:0]ebur128=peak=none", "-vn", "-sn", "-dn", "-f", "null", "-"],
    ]
    assert all(kw.get("watch") is None for _, kw in calls)


def test_an_unwatched_measurement_makes_no_tree_and_passes_no_creationflags(meter, monkeypatch):
    def tree(_proc):
        raise AssertionError("an unwatched run made a ProcessTree")

    popen = subprocess.Popen
    options: list[dict] = []

    def recording(*a, **kw):
        options.append(kw)
        return popen(*a, **kw)

    count = meter(stalls=0)
    monkeypatch.setattr(procs, "ProcessTree", tree)
    monkeypatch.setattr(subprocess, "Popen", recording)
    assert ffmpeg_utils.clip_momentary(Path("v.mp4"), 1) == [-20.0, -120.0]
    with pytest.raises(ffmpeg_utils.FFmpegError):  # the stand-in prints no loudness summary
        ffmpeg_utils.measure_loudness(Path("v.mp4"))
    assert count.read_text() == "2"
    assert options and all("creationflags" not in kw for kw in options)


def test_a_watched_measurement_that_stalls_is_stopped_and_leaves_no_process(meter, spawned):
    count = meter(stalls=2)
    t0 = time.monotonic()
    with pytest.raises(FFmpegStalled) as caught:
        ffmpeg_utils.clip_momentary(Path("v.mp4"), 1, watch=Watch("001_a.mp4", None, 1.0))
    assert time.monotonic() - t0 < 20
    assert (caught.value.kind, caught.value.seconds, caught.value.final) == ("stall", 1.0, False)
    assert count.read_text() == "1"  # the function does not retry
    assert [p.poll() is not None for p in spawned] == [True]
    with pytest.raises(FFmpegStalled):
        ffmpeg_utils.measure_loudness(Path("v.mp4"), watch=Watch("final.mp4", None, 1.0))


@pytest.mark.slow
def test_a_healthy_watched_measurement_is_not_stopped(meter):
    meter(stalls=0, busy=12, real=True)  # about 5 s of work, once started, in a 3 s window
    got = ffmpeg_utils.clip_momentary(Path("v.mp4"), 1, watch=Watch("001_a.mp4", None, WIDE_S))
    assert got == [-20.0, -120.0]


def test_the_peak_plan_measures_again_after_one_stall(meter):
    count = meter(stalls=1)
    with jsonout.run("clips") as res:
        got = encode.measure_watched(
            lambda w: ffmpeg_utils.clip_momentary(Path("v.mp4"), 1, watch=w),
            Path("v.mp4"),
            2.0,
            "001_a.mp4",
        )
    assert got == [-20.0, -120.0] and count.read_text() == "2"
    [warning] = res.warnings
    assert warning["code"] == "measure_stalled"
    assert "001_a.mp4" in warning["message"] and "for 1 s" in warning["message"]
    assert warning["files"] == [str(Path("v.mp4").resolve())]


def test_the_peak_plan_stops_the_run_when_the_measurement_stalls_twice(meter):
    """As a measurement that fails (an FFmpegError of ``plan_set`` ends the run), no clip is
    exported without compression."""
    count = meter(stalls=2)
    with jsonout.run("clips") as res, pytest.raises(FFmpegStalled, match="twice") as caught:
        encode.measure_watched(
            lambda w: ffmpeg_utils.clip_momentary(Path("v.mp4"), 1, watch=w),
            Path("v.mp4"),
            2.0,
            "001_a.mp4",
        )
    assert "measuring the loudness of 001_a.mp4" in str(caught.value)
    assert "CUTPOINT_STALL_TIMEOUT=600" in str(caught.value) and caught.value.final
    assert count.read_text() == "2"
    assert [w["code"] for w in res.warnings] == ["measure_stalled"]


def test_clips_peak_filters_hand_the_watch_to_the_measurement_and_stop_on_a_stall(monkeypatch):
    monkeypatch.delenv("CUTPOINT_STALL_TIMEOUT", raising=False)
    seen: list[Watch | None] = []

    def momentary(src, streams, start, duration, chain="", watch=None):
        seen.append(watch)
        raise FFmpegStalled("stall", kind="stall", seconds=120.0)

    monkeypatch.setattr(clips, "clip_momentary", momentary)
    info = media_info(Path("s.mp4"), 100.0, audio_streams=1)

    class Plan:
        def __init__(self):
            self.name, self.src, self.info = "001_a.mp4", info.path, info
            self.start, self.end, self.pano = 10.0, 15.0, False

    with jsonout.run("clips") as res, pytest.raises(FFmpegStalled, match="twice"):
        clips.peak_filters([Plan()], "light")
    assert seen == [Watch("001_a.mp4", 600.0, 120.0)] * 2
    assert [w["code"] for w in res.warnings] == ["measure_stalled"]


def test_a_final_stall_has_its_own_error_code():
    final = FFmpegStalled("x", kind="stall", seconds=1.0, final=True)
    assert jsonout.error_code(final) == "export_stalled"  # assemble's: no code set
    assert jsonout.error_code(FFmpegStalled("x", kind="stall", seconds=1.0)) == "error"
    measured = FFmpegStalled("x", kind="cap", seconds=1.0, final=True, code="measure_stalled")
    assert jsonout.error_code(measured) == "measure_stalled"
    assert jsonout.error_code(ffmpeg_utils.FFmpegError("x")) == "error"
    assert jsonout.error_code(KeyboardInterrupt()) == "interrupted"


def test_a_clip_that_stalls_twice_has_the_error_code_export_stalled(standin, tmp_path):
    standin(stalls=2)
    with jsonout.run("clips") as res, pytest.raises(FFmpegStalled, match="twice") as caught:
        _export(tmp_path)
    assert jsonout.error_code(caught.value) == "export_stalled"
    assert [w["code"] for w in res.warnings] == ["export_stalled"]  # the first stall: a warning
    assert res.error is None  # the envelope's error is set by the CLI, not here


def test_a_measurement_that_stalls_twice_has_the_error_code_measure_stalled(meter):
    meter(stalls=2)
    with pytest.raises(FFmpegStalled, match="twice") as caught:
        encode.measure_watched(
            lambda w: ffmpeg_utils.clip_momentary(Path("v.mp4"), 1, watch=w),
            Path("v.mp4"),
            2.0,
            "001_a.mp4",
        )
    assert jsonout.error_code(caught.value) == "measure_stalled"


# -- the end of a watched run: a child whose leftover holds its output open; the tree's cycle
# (a listed idle leftover: test_a_child_without_signs_of_life_..., orphaned)

linux = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Linux: readings of the tree, POSIX pipes"
)


def _unlisted(monkeypatch) -> None:
    """Every reading of a tree reads it ended (on Linux: what holds the pipes was never
    listed, and the child has exited or is about to)."""
    monkeypatch.setattr(
        procs.ProcessTree, "sample", lambda _self: procs.Activity(0.0, 0, False, False)
    )


@linux
def test_a_leftover_the_tree_never_listed_is_waited_for_as_on_main(spawned, tmp_path, monkeypatch):
    """No reading shows what holds the pipes (it may be the real ffmpeg, still writing): the
    run waits for it, as on main, and ends with all of the output and the child's status once
    it ends."""
    _unlisted(monkeypatch)
    grand, done = tmp_path / "grand.pid", tmp_path / "done"
    code = (
        pid_line(grand) + "import os, time\n"
        f"while not os.path.exists({f'{grand}.exit'!r}): time.sleep(0.02)\n"
        "time.sleep(1.0)\n"
        f"print('done', flush=True); open({str(done)!r}, 'w').close()\n"
    )
    out = _run("-c", LEAVES, code, "0", str(grand), stall=WIDE_S)
    assert out == "child out\ndone\nchild err\n" and done.exists()


@linux
def test_a_leftover_the_tree_never_listed_is_stopped_by_the_cap(spawned, tmp_path, monkeypatch):
    """Main skipped the cap while the tree read ended, so a leftover that never ends held the
    run forever: the cap stops it now (no stall check there: no readings to judge)."""
    _unlisted(monkeypatch)
    grand, stop = tmp_path / "grand.pid", tmp_path / "stop"
    try:
        with pytest.raises(FFmpegStalled) as caught:
            _run(
                "-c", LEAVES, pid_line(grand) + holder(stop), "0", str(grand), stall=WIDE_S, cap=1.0
            )
        assert (caught.value.kind, caught.value.seconds) == ("cap", 1.0)
    finally:
        stop.touch()  # the holder (out of the tree's reach) ends by itself


@linux
def test_a_working_leftover_is_waited_for_and_the_run_ends_with_the_child(
    spawned, tmp_path, monkeypatch
):
    """The launcher case: the child exits 0 while the process it started, which the tree lists,
    works on with its pipes (the real ffmpeg): the run is watched on and ends, as on main, once
    that process has finished and closed the pipes, with all of the output and the child's
    status."""
    grand, done = tmp_path / "grand.pid", tmp_path / "done"
    code = (
        started(monkeypatch, tmp_path)
        + pid_line(grand)
        + BUSY.format(n=12)
        + f"\nprint('done', flush=True); open({str(done)!r}, 'w').close()\n"
    )
    out = _run("-c", LEAVES, code, "0", str(grand), str(seen(monkeypatch, tmp_path)), stall=WIDE_S)
    assert done.exists(), "the working leftover was cut off"
    assert out == "child out\ndone\nchild err\n"
    assert spawned[0].returncode == 0


def test_a_watched_runs_tree_and_child_are_freed_without_the_cycle_collector(monkeypatch):
    """After the run, the child no longer holds its tree: both are freed by reference counting
    at once (on Windows the job handle with them), with the cyclic collector off."""
    monkeypatch.setattr(ffmpeg_utils, "POLL_S", 0.05)
    monkeypatch.setattr(ffmpeg_utils, "_command", lambda _tool, args: [sys.executable, *args])
    refs: list[weakref.ref] = []

    class Tree(procs.ProcessTree):
        def __init__(self, proc) -> None:
            refs.extend((weakref.ref(proc), weakref.ref(self)))
            super().__init__(proc)

    monkeypatch.setattr(procs, "ProcessTree", Tree)
    enabled = gc.isenabled()
    gc.disable()
    try:
        out = _run("-c", "print('ok')", stall=None)
        left = [r() is not None for r in refs]
    finally:
        if enabled:
            gc.enable()
    assert out == "ok\n"
    assert left == [False, False], "the child or its tree outlived the run"


# -- a watched run's output read as on Windows (ffmpeg_utils._PipeReader, #2208) ----------------


class _Pipe:
    """A text-mode output pipe as ``_PipeReader`` takes it: its codec; whether it was closed."""

    encoding, errors, closed = "utf-8", "replace", False

    def close(self) -> None:
        self.closed = True


class _Held:
    """#2208's shape: the watched child has exited and a process it left holds its pipes, idle
    (the tree reads running, with no sign of life), until the tree is killed. One object is the
    child, its tree and the pipes' read (b"": nothing yet; None: the end, once killed)."""

    def __init__(self) -> None:
        self.stdout, self.stderr = _Pipe(), _Pipe()
        self.pid, self.returncode, self.kills, self.reads = 1005, 0, 0, 0

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def sample(self) -> procs.Activity:
        return procs.Activity(1.0, 0, changed=False, running=True)

    def kill(self) -> None:
        self.kills += 1

    def alive(self) -> bool:
        return not self.kills

    def read(self, _pipe) -> bytes | None:
        self.reads += 1
        if self.reads > 2000 and not self.kills:  # three steps take a few dozen
            raise AssertionError("a read ignored its deadline")
        return None if self.kills else b""


@pytest.mark.parametrize("kind", ["stall", "cap"])
def test_a_run_whose_output_never_ends_is_still_judged(monkeypatch, kind):
    """#2208: on Windows a watched run's output was read by communicate(timeout=POLL_S), and one
    such call came back only after 29 s, as the process the child had left holding its pipes
    ended: neither the stall check nor the time limit ran meanwhile, and the run passed as a
    success. Read as on Windows now, pipes that never end hold up no step: the idle tree is
    stopped at the third step (one second apart on the loop's clock), by its 2.5 s window or
    its 2.5 s cap, and the rest of the output is read once the stop has ended the holder."""
    monkeypatch.setattr(ffmpeg_utils, "POLL_S", 0.01)
    _late(monkeypatch, [0.0], then=1.0)
    held = _Held()
    reader = ffmpeg_utils._PipeReader(held, held.read)  # type: ignore[arg-type]
    real, results = reader.read, []

    def read(seconds):
        results.append(real(seconds))
        return results[-1]

    reader.read = read
    watch = Watch("t.mp4", 2.5 if kind == "cap" else None, 2.5 if kind == "stall" else None)
    with pytest.raises(FFmpegStalled) as caught:
        ffmpeg_utils._watch_loop(held, None, None, "ffmpeg", watch, held, reader)  # type: ignore[arg-type]
    assert (caught.value.kind, caught.value.final) == (kind, False)
    assert held.kills == 1
    assert results == [None, None, None, ("", "")]  # three steps, then the rest after the stop
    assert held.stdout.closed and held.stderr.closed


def test_the_reader_pauses_briefly_after_bytes_and_longer_while_the_pipes_are_idle(monkeypatch):
    """#2208 review W1: a pause after a look that took bytes holds a chatty child (blocked on a
    full pipe) up only briefly: PIPE_MIN_S, then doubling up to PIPE_WAIT_S while the pipes stay
    empty, back to PIPE_MIN_S once bytes come again, and never past the read's deadline (here
    0.25 and 2 s, on a clock that only the pauses move)."""
    monkeypatch.setattr(ffmpeg_utils, "PIPE_MIN_S", 0.25)
    monkeypatch.setattr(ffmpeg_utils, "PIPE_WAIT_S", 2.0)
    now, sleeps = [0.0], []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    clock = types.SimpleNamespace(monotonic=lambda: now[0], sleep=sleep)
    monkeypatch.setattr(ffmpeg_utils, "time", clock)
    held = _Held()
    out = iter([b"a", *[b""] * 5, b"b"])  # stdout's looks; stderr stays empty
    reader = ffmpeg_utils._PipeReader(held, lambda p: next(out, b"") if p is held.stdout else b"")  # type: ignore[arg-type]
    assert reader.read(10.0) is None
    assert sleeps == [0.25, 0.5, 1.0, 2.0, 2.0, 0.25, 0.5, 1.0, 2.0, 0.5]
    assert now[0] == 10.0


class _Chatty(_Held):
    """A child that got a Ctrl+C with its pipe full: it writes its last lines and exits by
    itself once they have been read (its sixth read), not before; a kill notes whether it
    still ran."""

    def __init__(self) -> None:
        super().__init__()
        self.returncode, self.killed_running = None, False

    def read(self, _pipe) -> bytes | None:
        self.reads += 1
        if self.reads >= 6:
            self.returncode = 255
        return b"last line\n" if self.returncode is None else None

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("ffmpeg", timeout)
        return self.returncode

    def kill(self) -> None:
        self.killed_running = self.killed_running or self.returncode is None
        self.kills += 1


def test_a_ctrl_c_reads_the_pipes_while_the_child_gets_its_grace(monkeypatch):
    """#2208 review W2: on Windows, during the grace after a Ctrl+C, the pipes are read as
    communicate's threads read them before, so a child that writes as it exits ends by itself
    within the grace instead of being killed at its end."""
    monkeypatch.setattr(procs, "INTERRUPT_GRACE_S", 30.0)
    child = _Chatty()
    reader = ffmpeg_utils._PipeReader(child, child.read)  # type: ignore[arg-type]
    ffmpeg_utils._stop_watched(child, child, KeyboardInterrupt(), reader)  # type: ignore[arg-type]
    assert child.returncode == 255 and not child.killed_running


# bytes as an ffmpeg may write them, in two writes to each pipe: lines ended by \n and by \r\n,
# a lone \r (a progress line), UTF-8 (é, €), a byte that is not UTF-8, a last line left open
MIXED = (
    "import os\n"
    "os.write(1, b'one\\ntwo\\r\\nthr\\xc3'); os.write(2, b'e1\\r\\ne\\xe2\\x82')\n"
    "os.write(1, b'\\xa9e\\rfour\\xff\\r'); os.write(2, b'\\xac2\\n\\r\\npartial')\n"
)


@pytest.mark.parametrize("reader", ["run", pytest.param("read-in-steps", marks=posix)])
def test_a_watched_runs_output_is_the_text_an_unwatched_read_gives(spawned, monkeypatch, reader):
    """#2208: the output a watched run reads as on Windows is decoded at its end as text-mode
    pipes read it: the text ``subprocess.run(text=True)`` gives with run()'s encoding and
    errors (``read-in-steps``: one byte a read, so every line end and character is split)."""
    if reader == "read-in-steps":
        read_in_steps(monkeypatch, size=1)
    want = subprocess.run(
        [sys.executable, "-c", MIXED], capture_output=True, text=True, encoding="utf-8",
        errors="replace", check=True,
    )  # fmt: skip
    assert _run("-c", MIXED, stall=None) == want.stdout + want.stderr


# -- the readings a failed stall test shows (_watchdog.Readings) ---------------------------------

NAP = "import time; time.sleep(0.5)"  # about ten steps of the shrunk POLL_S, then it exits


def _watched_nap() -> None:
    ffmpeg_utils.run(["python", "-c", NAP], watch=Watch("t.mp4", None, WIDE_S))


@pytest.mark.parametrize("reader", ["run", pytest.param("read-in-steps", marks=posix)])
def test_the_readings_of_a_run_have_its_gaps_and_samples(spawned, readings, monkeypatch, reader):
    """``read-in-steps``: the rows of a read as on Windows (#2208) say what it took and which
    pipes reached their end."""
    if reader == "read-in-steps":
        read_in_steps(monkeypatch)
    _watched_nap()
    rows = readings.rows(0)
    samples = [row for row in rows if row[2] == "sample"]
    # the last one may be taken as the child exits: its counters cannot be read then (None)
    assert len(samples) >= 3 and all(row[3] is not None for row in samples[:-1])
    assert all(row[1] >= 0 for row in rows) and max(row[1] for row in rows) < ffmpeg_utils.JUMP_S
    assert rows[-1][2] == "alive"  # the end of the run asks whether the tree still runs
    report = readings.report()
    assert "run 0 (pid " in report and "sample  cpu=" in report and "gap" in report
    kind = "read" if reader == "read-in-steps" else READ
    assert f"{kind}    timed out" in report and "took" in report and "alive   False" in report
    if kind == "read":
        assert "read    returned: +0 B out, +0 B err; at the end: out, err" in report
    assert "spawn to the loop:" in report and "loop returned after" in report
    steps = readings.summary(0)
    assert steps.steps >= 3 and steps.jumps == 0 and 0 < steps.elapsed < 5.0
    assert "no readings of the watched tree" not in report


def test_a_run_that_cannot_be_read_shows_none_rows_and_its_debug_line(
    spawned, readings, monkeypatch
):
    monkeypatch.setattr(procs.ProcessTree, "sample", lambda _self: None)
    _watched_nap()
    assert [row[3] for row in readings.rows(0) if row[2] == "sample"].count(None) >= 3
    report = readings.report()
    assert "sample  None" in report
    assert report.count("no readings of the watched tree; only the time limit applies") == 1


def test_a_tree_that_reads_as_ended_is_logged_once_per_run(spawned, readings, monkeypatch):
    _unlisted(monkeypatch)
    _watched_nap()
    report = readings.report()
    assert "running=0" in report
    assert report.count("the watched tree reads as ended; only the time limit applies") == 1


def test_a_gap_over_jump_s_shows_its_debug_line(spawned, readings, monkeypatch):
    """The loop's clock jumps once, by more than :data:`ffmpeg_utils.JUMP_S` (patched down)."""
    monkeypatch.setattr(ffmpeg_utils, "JUMP_S", 1.0)
    real, calls = ffmpeg_utils._now, []

    def now() -> float:
        calls.append(1)
        return real() + (5.0 if len(calls) >= 4 else 0.0)

    monkeypatch.setattr(ffmpeg_utils, "_now", now)
    _watched_nap()
    report = readings.report()
    assert report.count("s since the last reading; the stall window starts again") == 1
    assert "t.mp4: 5." in report


def test_the_readings_keep_the_first_rows_and_the_last_of_each_run(readings):
    first, other = object(), object()
    for n in range(300):
        readings.add(first, "alive", n % 2 == 0, None)
    readings.add(other, "sample", None, None)
    kept = readings.rows(0)
    assert len(kept) == _watchdog.HEAD_ROWS + _watchdog.TAIL_ROWS
    assert "80 in the middle omitted" in readings.report()
    assert len(readings.rows(1)) == 1


def test_a_failed_test_carries_the_readings(readings):
    """The hook of ``_watchdog``: a section on the report of a failed call, none on a pass."""
    sections: list[tuple] = []
    item = types.SimpleNamespace(
        stash={_watchdog.READINGS: readings},
        add_report_section=lambda *args: sections.append(args),
    )
    _watchdog.pytest_runtest_makereport(item, types.SimpleNamespace(when="call", excinfo=None))
    assert sections == []
    _watchdog.pytest_runtest_makereport(item, types.SimpleNamespace(when="call", excinfo=1))
    assert sections == [("call", "watch readings", readings.report())]


def test_a_run_that_returns_before_its_first_step_reports_no_step(spawned, readings, monkeypatch):
    """The cap test's other way to see no stop: the first read returns before it ever times out."""
    monkeypatch.setattr(ffmpeg_utils, "POLL_S", 30.0)
    ffmpeg_utils.run(["python", "-c", "pass"], watch=Watch("t.mp4", None, WIDE_S))
    assert readings.summary(0) == _watchdog.Summary(0, 0, 0.0)
    report = readings.report()
    assert "to its first step: none ran; steps 0, over JUMP_S 0" in report
    assert f"{READ}    returned" in report and "loop returned" in report


def test_the_steps_over_jump_s_are_counted_and_add_jump_s_each_to_the_caps_clock(
    spawned, readings, monkeypatch
):
    """Every step later than JUMP_S (shrunk below the poll step) is a jump: derived as the
    loop does, from the times of the steps, each adding JUMP_S to the cap's clock."""
    monkeypatch.setattr(ffmpeg_utils, "JUMP_S", 0.25)
    monkeypatch.setattr(ffmpeg_utils, "POLL_S", 0.3)
    _watched_nap()
    got = readings.summary(0)
    assert got.steps >= 1 and got.jumps == got.steps
    assert got.elapsed == pytest.approx(0.25 * got.jumps)
    report = readings.report()
    assert f"over JUMP_S {got.jumps}, cap clock {got.elapsed:.2f}s (all three" in report
