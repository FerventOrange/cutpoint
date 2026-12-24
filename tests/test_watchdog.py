"""#2088: the stall watchdog of ``ffmpeg_utils.run(watch=...)`` and the clip export's retry.

The watched children are small Python programs (``sys.executable``) standing in for ffmpeg;
the watchdog's constants are shrunk so a window is a fraction of a second."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import media_info
from cutpoint import encode, ffmpeg_utils, jsonout, procs
from cutpoint.ffmpeg_utils import FFmpegStalled, Watch

BUSY = "import time\nt = time.monotonic() + {s}\nwhile time.monotonic() < t: pass\nprint('done')"
SLEEP = "import time; time.sleep(30)"
WAKEUPS = "import time\nfor _ in range(1500): time.sleep(0.02)"


@pytest.fixture
def spawned(monkeypatch) -> list[subprocess.Popen]:
    """Shrunk constants; ``run(["python", *args])`` runs ``sys.executable *args``; the list
    gets every child started."""
    monkeypatch.setattr(ffmpeg_utils, "POLL_S", 0.05)
    monkeypatch.setattr(ffmpeg_utils, "CPU_MIN_S", 0.2)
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


def _run(code: str, stall: float | None = 0.6, cap: float | None = None) -> str:
    return ffmpeg_utils.run(["python", "-c", code], watch=Watch("t.mp4", cap, stall))


@pytest.mark.slow
@pytest.mark.parametrize(
    "code",
    [
        BUSY.format(s=1.8),  # 3 windows of CPU
        # only I/O: 2 MiB written every 0.3 s, almost no CPU
        "import os, sys, time\nb = bytes(2 << 20)\nwith open(sys.argv[1], 'wb') as f:\n"
        "    for _ in range(6):\n        f.write(b); f.flush(); time.sleep(0.3)",
        # #2088 (c): 1 MB on stderr (more than a pipe holds), then a short sleep
        "import sys, time; sys.stderr.write('e' * 1000000); sys.stderr.flush(); time.sleep(0.3)",
    ],
    ids=["busy", "io-only", "full-pipe"],
)
def test_a_child_with_signs_of_life_is_not_stopped(spawned, tmp_path, code):
    out = ffmpeg_utils.run(
        ["python", "-c", code, str(tmp_path / "o.bin")], watch=Watch("t.mp4", None, 0.6)
    )
    assert spawned[0].returncode == 0
    if "stderr" in code:
        assert out.count("e") == 1000000


@pytest.mark.parametrize("code", [SLEEP, WAKEUPS], ids=["asleep", "tiny-wakeups"])
def test_a_child_without_signs_of_life_is_stopped(spawned, code):
    t0 = time.monotonic()
    with pytest.raises(FFmpegStalled) as caught:
        _run(code, stall=0.5)
    assert (caught.value.kind, caught.value.seconds, caught.value.final) == ("stall", 0.5, False)
    assert spawned[0].poll() is not None  # dead and reaped before the error
    assert time.monotonic() - t0 < 10


def test_a_busy_child_past_the_cap_is_stopped(spawned):
    with pytest.raises(FFmpegStalled) as caught:
        _run(BUSY.format(s=30), stall=None, cap=0.5)
    assert caught.value.kind == "cap"
    assert spawned[0].poll() is not None


def test_a_child_that_ends_as_it_is_killed_leaves_nothing_running(spawned, monkeypatch):
    """It exits by itself right before the kill: the stall is reported, no process is left."""
    real = subprocess.Popen.kill

    def kill(self):
        self.terminate()
        self.wait()
        real(self)  # on a process that has ended

    monkeypatch.setattr(subprocess.Popen, "kill", kill)
    with pytest.raises(FFmpegStalled):
        _run(SLEEP, stall=0.3)
    assert spawned[0].returncode is not None


def test_counters_that_stand_still_after_the_exit_are_not_a_stall(spawned, monkeypatch, tmp_path):
    """#2088 (b): the child has exited, but its pipe stays open (here: a grandchild holds it),
    so communicate goes on; frozen counters of an exited child are no stall."""
    monkeypatch.setattr(procs, "activity", lambda _p: (0.0, 0))  # never a sign of life
    code = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(1.2)'],"
        " stdout=sys.stdout, stderr=sys.stderr)\ntime.sleep(0.2)"
    )
    _run(code, stall=0.5)  # exited at 0.2 s, pipes closed at 1.2 s
    assert spawned[0].returncode == 0


def test_time_the_machine_slept_starts_the_window_again(spawned, monkeypatch):
    """A jump of the clock (300 s) between two readings is no stall and not counted by the
    cap: the asleep child (2 s) outlives a 1.5 s window only because the window restarts."""
    t0 = time.monotonic()
    monkeypatch.setattr(
        ffmpeg_utils, "_now", lambda: time.monotonic() + (300 if time.monotonic() - t0 > 1 else 0)
    )
    _run("import time; time.sleep(2.0)", stall=1.5, cap=3.0)
    assert spawned[0].returncode == 0


def test_without_activity_readings_only_the_cap_stops_a_child(spawned, monkeypatch):
    """Counters that cannot be read (from the start, or no longer) never count as a stall."""
    readings: list[tuple[float, int] | None] = [(0.0, 0)]  # one reading, then none
    monkeypatch.setattr(procs, "activity", lambda _p: readings.pop() if readings else None)
    _run("import time; time.sleep(0.8)", stall=0.2)  # cannot tell: never stopped as stalled
    readings.append((0.0, 0))
    with pytest.raises(FFmpegStalled) as caught:
        _run(SLEEP, stall=0.2, cap=0.5)
    assert caught.value.kind == "cap"


@pytest.mark.parametrize("where", ["poll-loop", "kill-wait", "scope-cancel"])
def test_ctrl_c_wins_over_the_stall(spawned, monkeypatch, where):
    """#2088 (d): Ctrl+C or the UI's Stop during the watched run or the kill's wait is an
    interrupt (exit 130), never a stall to retry; the child is dead."""
    scope = ffmpeg_utils.ChildScope()
    if where == "poll-loop":
        calls = iter(range(100))
        real = procs.activity

        def activity(proc):
            if next(calls) == 3:
                raise KeyboardInterrupt
            return real(proc)

        monkeypatch.setattr(procs, "activity", activity)
    else:
        real_kill = subprocess.Popen.kill

        def kill(self):
            real_kill(self)
            if where == "scope-cancel":
                scope.cancel()
            else:  # Ctrl+C during the wait after the kill (once)

                def wait(*_a, **_kw):
                    del self.wait
                    raise KeyboardInterrupt

                self.wait = wait

        monkeypatch.setattr(subprocess.Popen, "kill", kill)
    with ffmpeg_utils.child_scope(scope), pytest.raises(KeyboardInterrupt):
        _run(SLEEP, stall=0.3)
    child = spawned[0]
    subprocess.Popen.wait(child, 5)
    assert child.returncode is not None


def test_a_run_without_watch_never_reads_the_counters(spawned, monkeypatch):
    def activity(_proc):
        raise AssertionError("an unwatched run read the counters")

    monkeypatch.setattr(procs, "activity", activity)
    out = ffmpeg_utils.run(["python", "-c", "import time; time.sleep(0.3); print('ok')"])
    assert out.strip() == "ok"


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
    rest = " ".join(["S", *["0"] * 10, "250", "50", *["0"] * 30])  # fields 3.., utime 14, stime 15
    assert procs.stat_cpu_s(f"1234 (ff (mp) eg) 1) {rest}", 100) == 3.0
    assert procs.io_bytes("rchar: 100\nwchar: 23\nsyscr: 9\nread_bytes: 4096\n") == 123
    with pytest.raises(ValueError):
        procs.io_bytes("syscr: 9\n")
    assert procs.win_activity(15_000_000, 5_000_000, 10, 20) == (2.0, 30)


@pytest.mark.skipif(not sys.platform.startswith(("linux", "win")), reason="Linux and Windows")
def test_counters_of_a_running_child_grow_with_its_work(tmp_path):
    code = BUSY.format(s=0.6) + f"\nopen({str(tmp_path / 'o')!r}, 'wb').write(bytes(3 << 20))"
    code += "\nimport time; time.sleep(5)"
    with subprocess.Popen([sys.executable, "-c", code]) as proc:
        try:
            first = procs.activity(proc)
            time.sleep(1.5)
            later = procs.activity(proc)
        finally:
            proc.kill()
    assert first is not None and later is not None
    assert later[0] - first[0] >= 0.3 and later[1] - first[1] >= 3 << 20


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
    monkeypatch.setenv("CUTPOINT_STALL_TIMEOUT", "0.4")
    monkeypatch.setattr(encode, "probe", lambda path: media_info(Path(path), duration=2.0))
    count = tmp_path / "runs.txt"

    def install(stalls: int) -> Path:
        script = tmp_path / "ffmpeg_standin.py"
        script.write_text(STANDIN.format(stalls=stalls), encoding="utf-8")
        monkeypatch.setattr(
            ffmpeg_utils,
            "_command",
            lambda _t, args: [sys.executable, str(script), str(count), *args],
        )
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


def test_a_clip_whose_ffmpeg_stalls_once_is_exported_again(standin, tmp_path):
    count = standin(stalls=1)
    with jsonout.run("clips") as res:
        out = _export(tmp_path)
    assert out.read_bytes() == b"clip"
    assert count.read_text() == "2"
    assert [p.name for p in out.parent.iterdir()] == ["001_a.mp4"]  # no part file
    [warning] = res.warnings
    assert warning["code"] == "export_stalled"
    assert "001_a.mp4" in warning["message"] and "0.4 s" in warning["message"]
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
