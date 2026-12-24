"""#464: parallel clip export (export_workers, _ExportPool, ChildScope); #470: NVENC session
limit in the pool, and the ffprobe/decode children of worker threads in the scope.

The pool is tested with fake exports (threads and events), and with small real subprocesses
(``python -c``) standing in for ffmpeg where the point is that children are started, stopped
or killed. Nothing here needs ffmpeg.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import media_info, set_config, write
from cutpoint import audio_tracks, clips, config, ffmpeg_utils, folders, procs, sources, srt
from cutpoint.clips import ClipPlan
from cutpoint.encode import OutputFormat
from cutpoint.errors import EncoderUnavailableError, FFmpegError
from cutpoint.ffmpeg_utils import ChildScope, VideoEncoder, child_scope
from cutpoint.tail import TailResult

FMT = OutputFormat(1920, 1080, 30)
WAIT_S = 30  # upper bound of every wait; nothing takes this long unless a test is failing

# A stand-in for ffmpeg: runs until the flag file appears, then exits with code 7
# (a stopped ffmpeg exits non-zero); a killed one never reaches the exit. Its own deadline is
# well past every wait of the tests (WAIT_S, 3 * WAIT_S, 2 * WAIT_S soft stops), so a child
# that was not killed is told apart from one that gave up by itself under load.
CHILD = """\
import os, sys, time
deadline = time.monotonic() + 150
while not os.path.exists(sys.argv[1]) and time.monotonic() < deadline:
    time.sleep(0.02)
sys.exit(7)
"""


def until(condition, what: str = "condition") -> None:
    deadline = time.monotonic() + WAIT_S
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.01)


class GpuWaits(threading.Condition):
    """A scope's GPU slot condition that counts the waits of threads blocked for a slot."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def wait(self, timeout: float | None = None) -> bool:
        self.count += 1  # the condition's lock is held here
        return super().wait(timeout)


@pytest.fixture
def gpu_waits(monkeypatch) -> None:
    """Every ChildScope made from here on counts the waits for a GPU slot (``_gpu.count``)."""
    init = ChildScope.__init__

    def counted(self) -> None:
        init(self)
        self._gpu = GpuWaits()

    monkeypatch.setattr(ChildScope, "__init__", counted)


def plan(i: int, pano: bool = False) -> ClipPlan:
    src = Path("src.mp4")
    tail = TailResult(10.0 + i, 0.0, "none")
    entry = {"id": f"h{i:03d}", "source": str(src), "end": 10.0 + i, "score": 50}
    return ClipPlan(
        f"{i:03d}_c.mp4", entry, src, media_info(src), float(i), 10.0 + i, (float(i), 10.0 + i),
        tail, pano=pano,
    )  # fmt: skip


@pytest.fixture(autouse=True)
def no_transcripts(monkeypatch):
    monkeypatch.setattr(sources, "source_words", lambda _src, _lang=None: None)


@pytest.fixture
def kids(monkeypatch, tmp_path):
    """Every :func:`ffmpeg_utils.run` starts the CHILD script; ``kids.procs`` are the Popens.

    ``kids.release()`` lets the children exit by themselves; ``kids.killed`` lists the
    ``Popen.kill`` calls.
    """
    flag = tmp_path / "release"
    state = SimpleNamespace(procs=[], killed=[], flag=flag, release=flag.touch)
    real_popen = ffmpeg_utils.subprocess.Popen

    class Spy(real_popen):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            state.procs.append(self)

        def kill(self):
            state.killed.append(self)
            super().kill()

    # The base interpreter, not the venv's: on Windows the venv python.exe is a launcher that
    # starts the real interpreter, so a kill right after Popen could end the launcher only and
    # leave the interpreter holding the pipes. CHILD imports only os, sys and time.
    python = getattr(sys, "_base_executable", sys.executable)
    monkeypatch.setattr(
        ffmpeg_utils, "_command", lambda tool, args: [python, "-c", CHILD, str(flag)]
    )
    monkeypatch.setattr(ffmpeg_utils.subprocess, "Popen", Spy)
    yield state
    flag.touch()  # no child outlives the test
    for p in state.procs:
        p.wait(WAIT_S)


def ffmpeg() -> None:
    ffmpeg_utils.run(["ffmpeg", "-i", "x"])


def render(plans, tmp_path, workers):
    """Render into ``tmp_path / "out"`` (the stand-in children keep their flag in tmp_path)."""
    (tmp_path / "out").mkdir(exist_ok=True)
    return clips.render_clips(
        plans, tmp_path / "out", fmt=FMT, options=clips.ExportOptions(audio_fade=0.0),
        workers=workers,
    )  # fmt: skip


def fake_export(monkeypatch, behaviors):
    """``clips.export_clip_checked`` runs ``behaviors[clip name](out)`` (default: write it)."""
    started: list[str] = []

    def export(src, info, start, end, out, *_a, **_kw):
        started.append(out.name)
        fn = behaviors.get(out.name)
        return fn(out) if fn else out.write_bytes(b"new") and None

    monkeypatch.setattr(clips, "export_clip_checked", export)
    return started


# -- order, failure and cancel of the pool ---------------------------------------------------


def test_results_come_back_in_plan_order_when_jobs_finish_out_of_order(
    monkeypatch, tmp_path, caplog
):
    caplog.set_level("INFO")
    done = {n: threading.Event() for n in ("001_c.mp4", "002_c.mp4")}

    def first(out):  # finishes last
        assert done["002_c.mp4"].wait(WAIT_S)
        out.write_bytes(b"new")

    def last(out):  # finishes first
        out.write_bytes(b"new")
        done["002_c.mp4"].set()

    fake_export(monkeypatch, {"000_c.mp4": first, "002_c.mp4": last})
    results = render([plan(0), plan(1), plan(2)], tmp_path, workers=3)
    assert [r.out.name for r in results] == ["000_c.mp4", "001_c.mp4", "002_c.mp4"]
    msgs = [r.getMessage() for r in caplog.records if r.name == clips.logger.name]
    logged = [m.split()[0] for m in msgs if "src.mp4" in m]
    assert logged == ["000_c.mp4", "001_c.mp4", "002_c.mp4"]  # one line per clip, in order


@pytest.mark.slow
def test_first_failure_is_raised_starts_no_more_and_kills_the_encodes_in_flight(
    monkeypatch, tmp_path, kids
):
    seen: dict[str, BaseException] = {}

    def in_flight(out):
        with folders.atomic_output(out) as part:
            part.write_bytes(b"half")
            try:
                ffmpeg()
            except BaseException as err:
                seen["in_flight"] = err
                raise

    def fails(out):
        until(lambda: kids.procs, "the first encode to start ffmpeg")
        raise FFmpegError("ffmpeg failed (exit 1)")

    started = fake_export(monkeypatch, {"000_c.mp4": in_flight, "001_c.mp4": fails})
    with pytest.raises(FFmpegError, match="exit 1"):
        render([plan(i) for i in range(4)], tmp_path, workers=2)
    assert sorted(started) == ["000_c.mp4", "001_c.mp4"]  # the other two never started
    assert len(kids.procs) == 1
    assert kids.procs[0].poll() not in (None, 7)  # killed, not let go
    # what a stop causes in the other encode is no failure: a stop, so no retry on the CPU
    assert type(seen["in_flight"]) is KeyboardInterrupt
    assert list((tmp_path / "out").iterdir()) == []  # no .part, no clip


@pytest.fixture
def soft_stop(monkeypatch):
    monkeypatch.setattr(procs, "INTERRUPT_GRACE_S", 0.3)
    return 0.3


@pytest.fixture
def main_thread_interrupt(monkeypatch):
    """Ctrl+C in the main thread, once the first clip's result is taken (subtitles are
    written there); ``fired`` is set when it was raised."""
    fired = threading.Event()
    interrupt = KeyboardInterrupt()

    def write_srt(self, clip, source, start, end):
        fired.set()
        raise interrupt

    monkeypatch.setattr(srt.ClipSubtitles, "write", write_srt)
    return SimpleNamespace(fired=fired, exc=interrupt)


def interruptible_encodes(monkeypatch, kids):
    """Clip 0 writes at once; clips 1 and 2 run ffmpeg (the CHILD) inside atomic_output."""
    seen: dict[str, BaseException] = {}

    def encode(out):
        with folders.atomic_output(out) as part:
            part.write_bytes(b"half")
            try:
                ffmpeg()
            except BaseException as err:
                seen[out.name] = err
                raise

    fake_export(monkeypatch, {"001_c.mp4": encode, "002_c.mp4": encode})
    return seen


@pytest.mark.slow
def test_soft_interrupt_gives_ffmpeg_the_soft_stop_time_then_kills_it(
    monkeypatch, tmp_path, kids, soft_stop, main_thread_interrupt
):
    seen = interruptible_encodes(monkeypatch, kids)

    def interrupt_when_running(self, clip, source, start, end):
        until(lambda: len(kids.procs) == 2, "both encodes to run ffmpeg")
        raise main_thread_interrupt.exc

    monkeypatch.setattr(srt.ClipSubtitles, "write", interrupt_when_running)
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt) as err:
        render([plan(0), plan(1), plan(2)], tmp_path, workers=3)
    assert err.value is main_thread_interrupt.exc
    assert time.monotonic() - t0 >= soft_stop  # they were given the time first
    # Each child is killed; the stop loop kills what is still registered every poll, so a child
    # slow to die under load (its pipes still open) can be killed more than once.
    assert {id(p) for p in kids.killed} == {id(p) for p in kids.procs}
    assert all(p.poll() not in (None, 7) for p in kids.procs)
    assert {type(e) for e in seen.values()} == {KeyboardInterrupt}
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["000_c.mp4"]  # no .part files


@pytest.mark.slow
def test_soft_interrupt_lets_ffmpeg_that_got_the_ctrl_c_exit_without_a_kill(
    monkeypatch, tmp_path, kids, main_thread_interrupt
):
    """Within INTERRUPT_GRACE_S the children exit by themselves (the same Ctrl+C reached them):
    the non-zero exit is the stop, not an ffmpeg failure, and nothing is killed."""
    monkeypatch.setattr(procs, "INTERRUPT_GRACE_S", float(WAIT_S))
    seen = interruptible_encodes(monkeypatch, kids)

    def interrupt_when_running(self, clip, source, start, end):
        until(lambda: len(kids.procs) == 2, "both encodes to run ffmpeg")
        threading.Timer(0.1, kids.release).start()  # ffmpeg exits after the interrupt
        raise main_thread_interrupt.exc

    monkeypatch.setattr(srt.ClipSubtitles, "write", interrupt_when_running)
    with pytest.raises(KeyboardInterrupt) as err:
        render([plan(0), plan(1), plan(2)], tmp_path, workers=3)
    assert err.value is main_thread_interrupt.exc
    assert kids.killed == []
    assert [p.returncode for p in kids.procs] == [7, 7]
    assert {type(e) for e in seen.values()} == {KeyboardInterrupt}  # not FFmpegError
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["000_c.mp4"]


@pytest.mark.slow
def test_second_interrupt_kills_ffmpeg_at_once(monkeypatch, tmp_path, kids, main_thread_interrupt):
    soft_stop = 2.0 * WAIT_S  # the stop time a missing kill would wait for
    monkeypatch.setattr(procs, "INTERRUPT_GRACE_S", soft_stop)
    seen = interruptible_encodes(monkeypatch, kids)
    fired_at: list[float] = []

    def interrupt_when_running(self, clip, source, start, end):
        until(lambda: len(kids.procs) == 2, "both encodes to run ffmpeg")
        fired_at.append(time.monotonic())  # from here on: only the stop is timed
        main_thread_interrupt.fired.set()
        raise main_thread_interrupt.exc

    monkeypatch.setattr(srt.ClipSubtitles, "write", interrupt_when_running)
    real_wait = clips.wait
    second = []

    def wait(futures, timeout):
        if main_thread_interrupt.fired.is_set() and not second:
            second.append(1)
            raise KeyboardInterrupt  # Ctrl+C again while waiting for the workers
        return real_wait(futures, timeout)

    monkeypatch.setattr(clips, "wait", wait)
    with pytest.raises(KeyboardInterrupt) as err:
        render([plan(0), plan(1), plan(2)], tmp_path, workers=3)
    stopped_in = time.monotonic() - fired_at[0]
    assert err.value is main_thread_interrupt.exc
    # Timed from the Ctrl+C: only the stop is timed, not the Popen calls before it. A kill takes
    # milliseconds; the soft stop time (2 * WAIT_S) is the bug, so WAIT_S leaves a 2x margin on
    # both sides.
    assert stopped_in < WAIT_S, f"stop took {stopped_in:.1f}s (soft stop is {soft_stop:.0f}s)"
    assert len(kids.killed) == 2
    assert {type(e) for e in seen.values()} == {KeyboardInterrupt}
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["000_c.mp4"]


# -- ChildScope and run() --------------------------------------------------------------------


@pytest.mark.slow
def test_run_outside_a_scope_is_unchanged(kids):
    kids.release()
    with pytest.raises(FFmpegError, match=r"exit 7"):
        ffmpeg()
    assert kids.killed == []


@pytest.mark.slow
def test_child_that_ends_after_cancel_is_a_stop_so_the_gpu_is_not_blamed(monkeypatch, kids):
    """encode_with_fallback retries FFmpegError on libx264 and marks the GPU encoder failed; a
    cancelled child must raise KeyboardInterrupt instead, so neither happens."""
    nvenc = VideoEncoder("nvenc")
    monkeypatch.setattr(ffmpeg_utils, "video_encoder", lambda: nvenc)
    monkeypatch.setattr(ffmpeg_utils, "_GPU_ENCODE_FAILED", set())
    scope = ChildScope()
    attempts: list[str] = []
    outcome: list[BaseException] = []

    def encode(enc):
        attempts.append(enc.kind)
        ffmpeg()

    def worker():
        with child_scope(scope):
            try:
                ffmpeg_utils.encode_with_fallback(encode, "001_c.mp4")
            except BaseException as err:  # noqa: BLE001
                outcome.append(err)

    t = threading.Thread(target=worker)
    t.start()
    until(lambda: kids.procs, "ffmpeg to start")
    scope.cancel()
    kids.release()  # ffmpeg ends non-zero after the cancel
    t.join(WAIT_S)
    assert [type(e) for e in outcome] == [KeyboardInterrupt]
    assert attempts == ["nvenc"]  # no retry on libx264
    assert not ffmpeg_utils._GPU_ENCODE_FAILED


@pytest.mark.slow
def test_child_that_fails_just_before_the_cancel_is_a_stop_not_an_nvenc_failure(monkeypatch, kids):
    """ffmpeg gets the Ctrl+C with Python and can exit before the main thread cancels the scope
    (#464 F1): the failed exit waits STOP_GRACE_S for the cancel, so no retry on libx264.

    The cancel is sent once the worker waits for it, and the grace is WAIT_S: with the real
    0.3 s, a loaded machine that runs the cancelling thread late fails the test, not the code."""
    nvenc = VideoEncoder("nvenc")
    monkeypatch.setattr(ffmpeg_utils, "video_encoder", lambda: nvenc)
    monkeypatch.setattr(ffmpeg_utils, "_GPU_ENCODE_FAILED", set())
    monkeypatch.setattr(ffmpeg_utils, "STOP_GRACE_S", float(WAIT_S))
    scope = ChildScope()
    grace = threading.Event()  # the failed exit waits for a cancel
    real_wait_cancelled = scope.wait_cancelled

    def wait_cancelled(timeout: float) -> bool:
        grace.set()
        return real_wait_cancelled(timeout)

    monkeypatch.setattr(scope, "wait_cancelled", wait_cancelled)
    attempts: list[str] = []
    outcome: list[BaseException] = []

    def encode(enc):
        attempts.append(enc.kind)
        ffmpeg()

    def worker():
        with child_scope(scope):
            try:
                ffmpeg_utils.encode_with_fallback(encode, "001_c.mp4")
            except BaseException as err:  # noqa: BLE001
                outcome.append(err)

    t = threading.Thread(target=worker)
    t.start()
    until(lambda: kids.procs, "ffmpeg to start")
    kids.release()  # ffmpeg exits non-zero first ...
    until(grace.is_set, "the failed exit to wait for a cancel")
    assert kids.procs[0].poll() == 7
    scope.cancel()  # ... and the cancel follows
    t.join(WAIT_S)
    assert [type(e) for e in outcome] == [KeyboardInterrupt]
    assert attempts == ["nvenc"]
    assert not ffmpeg_utils._GPU_ENCODE_FAILED


def test_a_stall_in_one_worker_leaves_the_gpu_to_the_others(monkeypatch):
    """#2088: a GPU encode stopped by the stall watchdog is redone on libx264 for its clip
    only: during and after that redo, other workers' clips still start on the GPU."""
    nvenc = VideoEncoder("nvenc")
    monkeypatch.setattr(ffmpeg_utils, "video_encoder", lambda: nvenc)
    monkeypatch.setattr(ffmpeg_utils, "_GPU_ENCODE_FAILED", set())
    monkeypatch.setattr(ffmpeg_utils, "_GPU_ENCODE_SUSPECT", {})
    scope = ChildScope()
    in_redo, release = threading.Event(), threading.Event()
    outcome: list[object] = []

    def first(enc):
        if enc.kind != "cpu":
            raise ffmpeg_utils.FFmpegStalled("stalled", kind="stall", seconds=120.0)
        in_redo.set()
        assert release.wait(WAIT_S)
        return "cpu"

    def worker():
        with child_scope(scope):
            outcome.append(ffmpeg_utils.encode_with_fallback(first, "000_c.mp4"))

    t = threading.Thread(target=worker)
    t.start()
    assert in_redo.wait(WAIT_S)
    with child_scope(scope):
        assert ffmpeg_utils.encode_with_fallback(lambda enc: enc.kind, "001_c.mp4") == "nvenc"
    release.set()
    t.join(WAIT_S)
    assert outcome == ["cpu"]
    assert not ffmpeg_utils._GPU_ENCODE_SUSPECT and not ffmpeg_utils._GPU_ENCODE_FAILED
    with child_scope(scope):
        assert ffmpeg_utils.encode_with_fallback(lambda enc: enc.kind, "002_c.mp4") == "nvenc"


@pytest.mark.parametrize("redo_fails", [False, True])
def test_clips_starting_during_a_cpu_redo_use_the_cpu(monkeypatch, redo_fails):
    """A failed GPU encode marks its codec suspect until the CPU redo ends (#464 F6): a clip
    starting meanwhile goes to the CPU. A redo that fails too removes the mark, so the clips
    after it use the GPU again; one that works leaves the codec failed."""
    nvenc = VideoEncoder("nvenc")
    monkeypatch.setattr(ffmpeg_utils, "video_encoder", lambda: nvenc)
    monkeypatch.setattr(ffmpeg_utils, "_GPU_ENCODE_FAILED", set())
    monkeypatch.setattr(ffmpeg_utils, "_GPU_ENCODE_SUSPECT", {})
    in_redo, release = threading.Event(), threading.Event()
    outcome: list[object] = []

    def first(enc):
        if enc.kind != "cpu":
            raise FFmpegError("nvenc failed (exit 1)")
        in_redo.set()
        assert release.wait(WAIT_S)
        if redo_fails:
            raise FFmpegError("bad read (exit 1)")
        return "cpu"

    def worker():
        try:
            outcome.append(ffmpeg_utils.encode_with_fallback(first, "000_c.mp4"))
        except FFmpegError as err:
            outcome.append(err)

    t = threading.Thread(target=worker)
    t.start()
    assert in_redo.wait(WAIT_S)
    assert {nvenc.codec: 1} == ffmpeg_utils._GPU_ENCODE_SUSPECT
    assert ffmpeg_utils.encode_with_fallback(lambda enc: enc.kind, "001_c.mp4") == "cpu"
    release.set()
    t.join(WAIT_S)
    assert not ffmpeg_utils._GPU_ENCODE_SUSPECT
    if redo_fails:
        assert isinstance(outcome[0], FFmpegError)
        assert not ffmpeg_utils._GPU_ENCODE_FAILED
        assert ffmpeg_utils.encode_with_fallback(lambda enc: enc.kind, "002_c.mp4") == "nvenc"
    else:
        assert outcome == ["cpu"]
        assert {nvenc.codec} == ffmpeg_utils._GPU_ENCODE_FAILED
        assert ffmpeg_utils.encode_with_fallback(lambda enc: enc.kind, "002_c.mp4") == "cpu"


@pytest.mark.slow
def test_main_thread_interrupt_is_not_replaced_by_an_earlier_worker_failure(monkeypatch, tmp_path):
    """A worker's FFmpegError is recorded first (ffmpeg exited from the same Ctrl+C), then the
    KeyboardInterrupt reaches the main thread in its result wait: KeyboardInterrupt (exit 130)
    leaves render_clips, not the FFmpegError (#464 F1)."""
    release = threading.Event()
    pools: list[clips._ExportPool] = []

    class Pool(clips._ExportPool):
        def __init__(self, *a, **kw):
            pools.append(self)
            super().__init__(*a, **kw)

    def slow(out):
        assert release.wait(WAIT_S)
        out.write_bytes(b"new")

    def fails(out):
        raise FFmpegError("ffmpeg failed (exit 255)")

    fake_export(monkeypatch, {"000_c.mp4": slow, "001_c.mp4": fails})
    monkeypatch.setattr(clips, "_ExportPool", Pool)
    real_wait = clips.wait
    interrupt = KeyboardInterrupt()
    fired: list[int] = []

    def wait(futures, timeout):
        if not fired:
            fired.append(1)
            until(lambda: pools and pools[0].failure is not None, "the worker failure")
            release.set()
            raise interrupt  # Ctrl+C in the main thread's result wait
        return real_wait(futures, timeout)

    monkeypatch.setattr(clips, "wait", wait)
    with pytest.raises(KeyboardInterrupt) as err:
        render([plan(0), plan(1), plan(2)], tmp_path, workers=2)
    assert err.value is interrupt
    assert isinstance(pools[0].failure, FFmpegError)  # it was recorded first


@pytest.mark.slow
def test_scope_kill_kills_running_children_and_new_ones_do_not_start(kids):
    scope = ChildScope()
    outcome: list[BaseException] = []

    def worker():
        with child_scope(scope):
            try:
                ffmpeg()
            except BaseException as err:  # noqa: BLE001
                outcome.append(err)

    t = threading.Thread(target=worker)
    t.start()
    until(lambda: kids.procs, "ffmpeg to start")
    scope.kill()
    t.join(WAIT_S)
    assert [type(e) for e in outcome] == [KeyboardInterrupt]
    assert kids.procs[0].poll() not in (None, 7)
    with child_scope(scope), pytest.raises(KeyboardInterrupt):
        ffmpeg()
    assert len(kids.procs) == 1


class _UnkillableProc:
    """A child whose kill() fails, as for one that already exited or is not ours to kill."""

    pid = 4242

    def kill(self):
        raise OSError("access denied")


def test_scope_kill_goes_on_when_a_process_cannot_be_killed():
    scope = ChildScope()
    scope.add(_UnkillableProc())
    scope.kill()  # the failed kill does not raise
    assert scope.cancelled


# -- export_workers --------------------------------------------------------------------------


def encoder(monkeypatch, kind: str | None):
    """:func:`clips.video_encoder` answers ``kind``, or fails to choose one for None."""

    def choose():
        if kind is None:
            raise EncoderUnavailableError("cannot encode")
        return VideoEncoder(kind)

    monkeypatch.setattr(clips, "video_encoder", choose)


PLANS = [SimpleNamespace(pano=False)] * 3
UNPROBED = "unprobed"  # the encoder must not be probed: the answer is certain without it


@pytest.mark.parametrize(
    ("configured", "plans", "kind", "expected"),
    [
        ("auto", PLANS, "nvenc", 2),
        ("auto", PLANS, "cpu", 1),
        (3, PLANS, "cpu", 3),  # a number is taken as is, libx264 included
        (3, PLANS[:1], UNPROBED, 1),  # no second clip
        (3, [*PLANS, SimpleNamespace(pano=True)], UNPROBED, 1),  # a 360 clip
        (1, PLANS, UNPROBED, 1),
        # the first export raises the encoder's error, as a sequential run does
        (3, PLANS, None, 1),
    ],
    ids=["auto-gpu", "auto-cpu", "number", "one-clip", "360-clip", "one-worker", "no-encoder"],
)
def test_export_workers(home, monkeypatch, configured, plans, kind, expected):
    monkeypatch.delenv("CUTPOINT_EXPORT_WORKERS")  # the suite sets 1; config.json decides here
    set_config(home, export_workers=configured)
    if kind == UNPROBED:

        def probe():
            raise AssertionError("encoder probed")

        monkeypatch.setattr(clips, "video_encoder", probe)
    else:
        encoder(monkeypatch, kind)
    assert clips.export_workers(plans) == expected


# -- config parsing --------------------------------------------------------------------------


UNSET = object()


@pytest.mark.parametrize(
    ("env", "value", "expected"),
    [
        (None, UNSET, None),  # auto by default
        (None, " AUTO ", None),
        (None, "3", 3),
        (None, 0, 1),  # clamped to 1-MAX_EXPORT_WORKERS
        (None, 99, config.MAX_EXPORT_WORKERS),
        ("0", 3, 1),  # the variable wins over the file and is clamped the same way
        # anything else is one error naming the key (file) or the variable (env) and the value
        (None, True, ValueError),  # int() would accept a bool or a float
        (None, 1.5, ValueError),
        (None, "two", ValueError),
        (None, [2], ValueError),  # int() raises TypeError
        ("1.5", UNSET, ValueError),
    ],
)
def test_config_export_workers_values(home, monkeypatch, env, value, expected):
    monkeypatch.delenv("CUTPOINT_EXPORT_WORKERS")  # the suite sets 1; only `env` sets it
    set_config(home, **({} if value is UNSET else {"export_workers": value}))
    if env is not None:
        monkeypatch.setenv("CUTPOINT_EXPORT_WORKERS", env)
    if expected is not ValueError:
        assert config.export_workers() == expected
        return
    with pytest.raises(ValueError) as err:
        config.export_workers()
    if env is None:
        assert f"{home / 'config.json'}: export_workers is {value!r}" in str(err.value)
    else:
        assert f"CUTPOINT_EXPORT_WORKERS is {env!r}" in str(err.value)


def test_env_export_workers_is_in_the_cache_key(home, monkeypatch):
    monkeypatch.delenv("CUTPOINT_EXPORT_WORKERS")  # the suite sets 1; config.json decides
    set_config(home, export_workers=1)
    assert config.export_workers() == 1
    monkeypatch.setenv("CUTPOINT_EXPORT_WORKERS", "3")  # no cache_clear: the key changed
    assert config.export_workers() == 3
    monkeypatch.delenv("CUTPOINT_EXPORT_WORKERS")
    assert config.export_workers() == 1


def test_a_bad_env_value_is_not_cached(home, monkeypatch):
    monkeypatch.setenv("CUTPOINT_EXPORT_WORKERS", "x")
    for _ in range(2):
        with pytest.raises(ValueError, match="CUTPOINT_EXPORT_WORKERS"):
            config.export_workers()


# -- render_clips and export_clips -----------------------------------------------------------


def test_one_worker_takes_the_sequential_path_on_the_calling_thread(monkeypatch, tmp_path):
    def no_pool(*_a, **_kw):
        raise AssertionError("pool used")

    monkeypatch.setattr(clips, "_ExportPool", no_pool)
    threads: list[threading.Thread] = []

    def export(out):
        threads.append(threading.current_thread())
        out.write_bytes(b"x")

    fake_export(monkeypatch, {f"{i:03d}_c.mp4": export for i in range(3)})
    results = render([plan(i) for i in range(3)], tmp_path, workers=1)
    assert [r.out.name for r in results] == ["000_c.mp4", "001_c.mp4", "002_c.mp4"]
    assert set(threads) == {threading.current_thread()}


def test_once_per_source_checks_run_on_the_main_thread_before_any_export_starts(
    monkeypatch, tmp_path
):
    """The log/flat, color and audio track checks run once per source, up front (#464)."""
    main = threading.current_thread()
    events: list[tuple[str, str, threading.Thread]] = []

    def recorder(name):
        def record(src, *_a, **_kw):
            events.append((name, Path(src).name, threading.current_thread()))

        return record

    monkeypatch.setattr(clips, "warn_if_log", recorder("log"))
    monkeypatch.setattr(clips, "bt709_filter", lambda info: recorder("color")(info.path))
    monkeypatch.setattr(clips, "export_tracks", recorder("tracks"))

    def export(out):
        events.append(("export", out.name, threading.current_thread()))
        out.write_bytes(b"x")

    fake_export(monkeypatch, {f"{i:03d}_c.mp4": export for i in range(3)})
    a, b = Path("a.mp4"), Path("b.mp4")
    plans = []
    for i, (src, streams) in enumerate([(a, 1), (b, 2), (a, 1)]):
        p = plan(i)
        p.src = src
        p.info = media_info(src, audio_streams=streams)
        plans.append(p)
    render(plans, tmp_path, workers=2)

    checks = [e for e in events if e[0] != "export"]
    assert sorted((n, s) for n, s, _ in checks) == [
        ("color", "a.mp4"), ("color", "b.mp4"), ("log", "a.mp4"), ("log", "b.mp4"),
        ("tracks", "b.mp4"),
    ]  # fmt: skip
    assert {t for _, _, t in checks} == {main}
    first_export = next(i for i, e in enumerate(events) if e[0] == "export")
    assert all(e[0] != "export" for e in events[: len(checks)])
    assert first_export == len(checks)


def test_a_360_plan_is_never_pooled(monkeypatch, tmp_path):
    """workers > 1 with a 360 plan renders in order with the exporter, on this thread."""
    monkeypatch.setattr(clips, "_ExportPool", lambda *a, **kw: pytest.fail("pool used"))
    threads: list[threading.Thread] = []

    class Pano:
        def export(self, source, start, end, out, **_kw):
            threads.append(threading.current_thread())
            out.write_bytes(b"x")
            return None, {"pano": True}, None

    fake_export(monkeypatch, {})
    results = clips.render_clips(
        [plan(0), plan(1, pano=True)], tmp_path, fmt=FMT,
        options=clips.ExportOptions(audio_fade=0.0), pano=Pano(), workers=2,
    )  # fmt: skip
    assert [r.pano for r in results] == [None, {"pano": True}]
    assert threads == [threading.current_thread()]


def _segments_project(home: Path, n: int) -> tuple[Path, Path]:
    project = home / "projects" / "p"
    src = write(project / "src.mp4", b"x")
    segs = [
        {"source": str(src), "start": 10.0 * i, "end": 10.0 * i + 4, "label": f"m{i}",
         "speech_aware": False, "smart_tail": False}
        for i in range(n)
    ]  # fmt: skip
    return project, write(project / "seg.json", json.dumps(segs))


def test_manifest_and_names_are_the_same_for_one_and_two_workers(home, monkeypatch):
    n = 4
    project, seg = _segments_project(home, n)
    monkeypatch.setattr(clips, "probe", media_info)
    encoder(monkeypatch, "nvenc")
    live = {"now": 0, "max": 0}
    lock = threading.Lock()
    done = [threading.Event() for _ in range(n)]
    pairs = [False]  # two workers: clip 2k+1 is done before clip 2k

    def export(src, info, start, end, out, *_a, **_kw):
        i = int(out.name[:3]) - 1
        with lock:
            live["now"] += 1
            live["max"] = max(live["max"], live["now"])
        # Clips finish in reverse order within each pair: 2 before 1, 4 before 3.
        if i % 2 == 0 and pairs[0]:
            assert done[i + 1].wait(WAIT_S)
        out.write_bytes(f"clip {out.name}".encode())
        done[i].set()
        with lock:
            live["now"] -= 1

    monkeypatch.setattr(clips, "export_clip_checked", export)

    def run(workers: str) -> tuple[list[str], list[dict], dict]:
        monkeypatch.setenv("CUTPOINT_EXPORT_WORKERS", workers)
        pairs[0] = workers == "2"
        for e in done:
            e.clear()
        live.update(now=0, max=0)
        out = clips.export_clips(project, selection=clips.Selection(segments=seg), force=True)
        files = sorted(p.name for p in out.iterdir())
        data = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        return files, data["clips"], dict(live)

    files1, manifest1, live1 = run("1")
    files2, manifest2, live2 = run("2")
    assert live1["max"] == 1
    assert live2["max"] == 2
    assert files1 == files2
    assert [c["file"] for c in manifest1] == [c["file"] for c in manifest2]
    assert [c["file"] for c in manifest2] == sorted(c["file"] for c in manifest2)
    assert all("stamp" in c for c in manifest1 + manifest2)
    times = ("stamp", "srt_stamp")  # the times differ between two runs
    assert [{k: v for k, v in c.items() if k not in times} for c in manifest1] == [
        {k: v for k, v in c.items() if k not in times} for c in manifest2
    ]
    assert len(manifest2) == n
    out = home / "projects" / "p" / "clips"
    assert [(out / c["file"]).read_bytes() for c in manifest2] == [
        f"clip {c['file']}".encode() for c in manifest2
    ]


def test_failed_parallel_export_leaves_no_clips_folder_or_partials(home, monkeypatch):
    project, seg = _segments_project(home, 3)
    monkeypatch.setattr(clips, "probe", media_info)
    monkeypatch.setenv("CUTPOINT_EXPORT_WORKERS", "2")
    encoder(monkeypatch, "nvenc")

    def export(src, info, start, end, out, *_a, **_kw):
        if out.name.startswith("002"):
            raise FFmpegError("ffmpeg failed (exit 1)")
        out.write_bytes(b"new")

    monkeypatch.setattr(clips, "export_clip_checked", export)
    with pytest.raises(FFmpegError):
        clips.export_clips(project, selection=clips.Selection(segments=seg))
    assert not (project / "clips").exists()
    # #109 phase 6: only the finished clips are kept, hidden, for the next run
    kept = project / ".clips.cutpoint-resume"
    assert sorted(p.name for p in project.iterdir() if p.name.startswith(".")) == [kept.name]
    assert "002" not in " ".join(p.name for p in kept.iterdir())


# -- #470: NVENC session limit -----------------------------------------------------------------

# What ffmpeg 6.1 prints when the GeForce session limit is reached (libavcodec/nvenc.c).
SESSION_ERR = (
    "ffmpeg failed (exit 187):\n"
    "[h264_nvenc @ 0x5581] OpenEncodeSessionEx failed: out of memory (10)\n"
    "[h264_nvenc @ 0x5581] No capable devices found\n"
    "[vost#0:0/h264_nvenc @ 0x5582] Error while opening encoder - maybe incorrect parameters\n"
    "Conversion failed!"
)


@pytest.mark.parametrize(
    "text",
    [
        SESSION_ERR,
        "[h264_nvenc @ 0x1] OpenEncodeSessionEx failed: incompatible client key (21)",
        "[h264_nvenc @ 0x1] OpenEncodeSessionEx failed: out of memory (10): driver text",  # 7.x
    ],
)
def test_session_limit_texts_are_recognised(text):
    assert ffmpeg_utils.nvenc_session_limit(FFmpegError(text))


@pytest.mark.parametrize(
    "text",
    [
        "[h264_nvenc @ 0x1] No capable devices found",  # alone: no NVENC GPU at all
        "[h264_nvenc @ 0x1] OpenEncodeSessionEx failed: no encode device (1)",
        "[h264_nvenc @ 0x1] OpenEncodeSessionEx failed: unsupported device (2)",
        "[h264_nvenc @ 0x1] InitializeEncoder failed: invalid param (8)",
        "[h264_nvenc @ 0x1] Cannot load libnvidia-encode.so.1",
        "[aac @ 0x1] out of memory (10)",
        "ffmpeg failed (exit 1):\nError during demuxing: Input/output error",
    ],
)
def test_other_failures_are_not_a_session_limit(text):
    assert not ffmpeg_utils.nvenc_session_limit(FFmpegError(text))


@pytest.fixture
def nvenc(monkeypatch):
    """video_encoder auto chose NVENC; no codec is failed or suspect."""
    enc = VideoEncoder("nvenc")
    monkeypatch.setattr(ffmpeg_utils, "video_encoder", lambda: enc)
    monkeypatch.setattr(ffmpeg_utils, "_GPU_ENCODE_FAILED", set())
    monkeypatch.setattr(ffmpeg_utils, "_GPU_ENCODE_SUSPECT", {})
    return enc


class FakeEncodes:
    """Fake encodes for :func:`encode_with_fallback` in an :class:`_ExportPool`: ``fail[name]``
    GPU attempts of clip ``name`` fail with :data:`SESSION_ERR` (the first one once ``hold`` is
    running); ``hold`` runs until :attr:`release` is set. Records attempts and how many fake
    encodes ran when each started."""

    def __init__(self, fail: dict[str, int], hold: str | None = None) -> None:
        self.fail = dict(fail)
        self.hold = hold
        self.attempts: list[tuple[str, str, int]] = []  # (name, kind, encodes already running)
        self.running = 0
        self.lock = threading.Lock()
        self.held, self.release = threading.Event(), threading.Event()

    def job(self, name: str):
        def encode(enc):
            with self.lock:
                self.attempts.append((name, enc.kind, self.running))
                self.running += 1
            try:
                if name == self.hold:
                    self.held.set()
                    assert self.release.wait(WAIT_S)
                elif enc.kind != "cpu" and self.fail.get(name):
                    self.fail[name] -= 1
                    assert self.hold is None or self.held.wait(WAIT_S)
                    raise FFmpegError(SESSION_ERR)
                return enc.kind
            finally:
                with self.lock:
                    self.running -= 1

        return lambda: ffmpeg_utils.encode_with_fallback(encode, name)

    def tries(self, name: str) -> list[str]:
        return [kind for n, kind, _ in self.attempts if n == name]


def test_session_limit_in_the_pool_drops_to_one_gpu_encode_and_retries_on_the_gpu(
    nvenc, caplog, gpu_waits
):
    caplog.set_level("INFO")
    fake = FakeEncodes({"a": 1}, hold="b")
    with clips._ExportPool([fake.job(n) for n in ("a", "b", "c", "d")], 2) as pool:
        until(lambda: pool.scope._gpu_limit == 1, "the GPU limit")
        until(lambda: pool.scope._gpu.count, "the retry of a to wait for b")
        assert fake.tries("a") == ["nvenc"]
        fake.release.set()
        assert [pool.result(i) for i in range(4)] == ["nvenc"] * 4
    assert fake.tries("a") == ["nvenc", "nvenc"]  # retried on the GPU, not libx264
    retry = [i for i, (n, *_) in enumerate(fake.attempts) if n == "a"][1]
    after = fake.attempts[retry:]
    assert [running for *_, running in after] == [0, 0, 0]  # then one encode at a time
    assert not ffmpeg_utils._GPU_ENCODE_FAILED
    assert not ffmpeg_utils._GPU_ENCODE_SUSPECT
    # the drop to one GPU encode is said once, as INFO, not as a WARNING
    said = [r.levelname for r in caplog.records if r.name == ffmpeg_utils.logger.name]
    assert said == ["INFO"]
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_session_limit_at_one_gpu_encode_falls_back_to_libx264(nvenc, caplog):
    """The retry runs alone; when it fails too, the clip is redone on libx264 and the run
    goes on there, as after any GPU failure. A clip starting alone under the limit is not
    retried on the GPU either."""
    fake = FakeEncodes({"a": 2, "c": 1}, hold="b")
    with clips._ExportPool([fake.job(n) for n in ("a", "b")], 2) as pool:
        until(lambda: pool.scope._gpu_limit == 1, "the GPU limit")
        fake.release.set()
        assert [pool.result(i) for i in range(2)] == ["cpu", "nvenc"]
        ffmpeg_utils._GPU_ENCODE_FAILED.clear()  # as if the GPU worked again
        fake.hold = None
        with child_scope(pool.scope):
            assert fake.job("c")() == "cpu"
    assert fake.tries("a") == ["nvenc", "nvenc", "cpu"]
    assert fake.tries("c") == ["nvenc", "cpu"]
    assert {nvenc.codec} == ffmpeg_utils._GPU_ENCODE_FAILED
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 2
    assert all("OpenEncodeSessionEx failed: out of memory (10)" in w for w in warnings)


def mark_gpu_off(codec: str, mark: str) -> None:
    if mark == "failed":
        ffmpeg_utils._GPU_ENCODE_FAILED.add(codec)
    else:  # another clip's CPU redo still runs
        ffmpeg_utils._GPU_ENCODE_SUSPECT[codec] = 1


@pytest.mark.parametrize("mark", ["failed", "suspect"])
def test_a_clip_waiting_for_a_gpu_slot_goes_to_the_cpu_once_the_gpu_failed(
    nvenc, caplog, mark, gpu_waits
):
    """The codec failed for the run while the clip waited under the limit: no NVENC attempt and
    no WARNING, as for the clips after the failure in a sequential run."""
    scope = ChildScope()
    scope.limit_gpu()
    assert scope.acquire_gpu()  # the clip running alone
    attempts: list[str] = []

    def encode(enc):
        attempts.append(enc.kind)
        return enc.kind

    t, outcome = in_worker(scope, lambda: ffmpeg_utils.encode_with_fallback(encode, "c"))
    until(lambda: scope._gpu.count, "the clip to wait for the slot")
    assert attempts == []  # waiting for the slot
    mark_gpu_off(nvenc.codec, mark)
    scope.release_gpu()
    t.join(WAIT_S)
    assert outcome == ["cpu"]
    assert attempts == ["cpu"]
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    if mark == "suspect":
        assert {nvenc.codec: 1} == ffmpeg_utils._GPU_ENCODE_SUSPECT  # not the redo's mark


def test_a_session_retry_goes_to_the_cpu_once_the_gpu_failed_meanwhile(nvenc, caplog):
    fake = FakeEncodes({"a": 1}, hold="b")
    with clips._ExportPool([fake.job(n) for n in ("a", "b")], 2) as pool:
        until(lambda: pool.scope._gpu_limit == 1, "the GPU limit")
        mark_gpu_off(nvenc.codec, "failed")
        fake.release.set()
        assert [pool.result(i) for i in range(2)] == ["cpu", "nvenc"]
    assert fake.tries("a") == ["nvenc", "cpu"]
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


@pytest.mark.parametrize("err", [SESSION_ERR, "ffmpeg failed (exit 1):\nnvenc broke"])
def test_outside_a_pool_a_gpu_failure_still_goes_to_libx264_at_once(nvenc, err):
    attempts: list[str] = []

    def encode(enc):
        attempts.append(enc.kind)
        if enc.kind == "nvenc":
            raise FFmpegError(err)
        return enc.kind

    assert ffmpeg_utils.encode_with_fallback(encode, "000_c.mp4") == "cpu"
    assert attempts == ["nvenc", "cpu"]
    assert {nvenc.codec} == ffmpeg_utils._GPU_ENCODE_FAILED


def test_other_gpu_failures_in_the_pool_are_not_retried_on_the_gpu(nvenc):
    attempts: list[str] = []

    def encode(enc):
        attempts.append(enc.kind)
        if enc.kind == "nvenc":
            raise FFmpegError(
                "ffmpeg failed (exit 1):\nInitializeEncoder failed: invalid param (8)"
            )
        return enc.kind

    scope = ChildScope()
    with child_scope(scope):
        assert ffmpeg_utils.encode_with_fallback(encode, "000_c.mp4") == "cpu"
    assert attempts == ["nvenc", "cpu"]
    assert scope._gpu_limit is None


def test_a_clip_waiting_for_the_slot_of_a_failed_gpu_encode_goes_to_the_cpu(
    nvenc, caplog, monkeypatch, gpu_waits
):
    """The clip holding the only slot fails (not a session error): its suspect mark is made
    before the slot is freed, so the waiting clip makes no GPU attempt and logs no WARNING."""
    scope = ChildScope()
    scope.limit_gpu()
    attempts: dict[str, list[str]] = {"a": [], "b": []}
    fail = threading.Event()

    def job(name):
        def encode(enc):
            attempts[name].append(enc.kind)
            if name == "a" and enc.kind == "nvenc":
                assert fail.wait(WAIT_S)
                raise FFmpegError("ffmpeg failed (exit 1):\nnvenc broke")
            return enc.kind

        return lambda: ffmpeg_utils.encode_with_fallback(encode, name)

    first_line = ffmpeg_utils._first_error_line

    def slow_warning(err):  # the old order marked after the WARNING: let b take the slot first
        deadline = time.monotonic() + 1.0
        while not attempts["b"] and time.monotonic() < deadline:
            time.sleep(0.01)
        return first_line(err)

    monkeypatch.setattr(ffmpeg_utils, "_first_error_line", slow_warning)
    ta, out_a = in_worker(scope, job("a"))
    until(lambda: attempts["a"], "a to hold the slot")
    tb, out_b = in_worker(scope, job("b"))
    until(lambda: scope._gpu.count, "b to wait for the slot")
    assert attempts["b"] == []  # waiting for the slot
    fail.set()
    ta.join(WAIT_S)
    tb.join(WAIT_S)
    assert (out_a, out_b) == (["cpu"], ["cpu"])
    assert attempts == {"a": ["nvenc", "cpu"], "b": ["cpu"]}
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 1
    assert not ffmpeg_utils._GPU_ENCODE_SUSPECT  # counted once, ended by the redo
    assert {nvenc.codec} == ffmpeg_utils._GPU_ENCODE_FAILED


def test_a_thread_waiting_for_a_gpu_slot_stops_on_cancel(gpu_waits):
    scope = ChildScope()
    scope.limit_gpu()
    assert scope.acquire_gpu() is True
    outcome: list[BaseException] = []

    def waiter():
        try:
            scope.acquire_gpu()
        except BaseException as err:  # noqa: BLE001
            outcome.append(err)

    t = threading.Thread(target=waiter)
    t.start()
    until(lambda: scope._gpu.count, "the thread to wait for the slot")
    assert t.is_alive()
    scope.cancel()
    t.join(WAIT_S)
    assert [type(e) for e in outcome] == [KeyboardInterrupt]


# -- #470: ffprobe and decode children of worker threads -------------------------------------


def in_worker(scope: ChildScope, fn) -> tuple[threading.Thread, list[object]]:
    """Start ``fn()`` on a thread inside ``scope``; the list gets its result or exception."""
    outcome: list[object] = []

    def worker():
        with child_scope(scope):
            try:
                outcome.append(fn())
            except BaseException as err:  # noqa: BLE001
                outcome.append(err)

    t = threading.Thread(target=worker)
    t.start()
    return t, outcome


def probe_json():
    return ffmpeg_utils.ffprobe_json("x.mp4", show_streams=True)


def span_check():
    return audio_tracks._confirm_on_span(Path("src.mp4"), 2, (0,), 0.0, 5.0)


def decode():
    return list(ffmpeg_utils.decode_raw("x.mp4", size=(2, 2), hwaccel=None))


@pytest.mark.slow
@pytest.mark.parametrize("fn", [probe_json, span_check, decode])
def test_scope_kill_kills_ffprobe_span_check_and_decode_children(kids, fn):
    """A sibling failure or a second Ctrl+C kills them at once, and the stop is no failure: the
    span check does not swallow it as a failed compare (#470)."""
    scope = ChildScope()
    t, outcome = in_worker(scope, fn)
    until(lambda: kids.procs, "the child to start")
    scope.kill()
    t.join(3 * WAIT_S)  # a kill ends it in milliseconds; this only survives a stalled runner
    assert not t.is_alive()
    assert [type(e) for e in outcome] == [KeyboardInterrupt]
    assert kids.procs[0].poll() not in (None, 7)  # killed, not run to its exit


@pytest.mark.slow
@pytest.mark.parametrize("fn", [probe_json, span_check, decode])
def test_child_that_ends_after_cancel_raises_keyboard_interrupt(kids, fn):
    scope = ChildScope()
    t, outcome = in_worker(scope, fn)
    until(lambda: kids.procs, "the child to start")
    scope.cancel()
    kids.release()  # it exits non-zero after the cancel
    t.join(WAIT_S)
    assert [type(e) for e in outcome] == [KeyboardInterrupt]
    if fn is not decode:  # decode_raw kills a child that has not exited by its output's end
        assert kids.killed == []


@pytest.mark.parametrize("fn", [ffmpeg, probe_json, span_check, decode])
def test_no_child_starts_after_cancel(kids, fn):
    scope = ChildScope()
    scope.cancel()
    with child_scope(scope), pytest.raises(KeyboardInterrupt):
        fn()
    assert kids.procs == []


@pytest.mark.parametrize("stop", ["cancel", "kill"])
def test_a_child_added_after_the_scope_stopped_is_killed(stop):
    """A stop between ``scope.check()`` and ``scope.add(proc)`` does not miss the new child."""
    scope = ChildScope()
    getattr(scope, stop)()

    class Proc:
        killed = 0

        def kill(self):
            self.killed += 1

    proc = Proc()
    scope.add(proc)
    assert proc.killed == 1


@pytest.mark.slow
def test_ffprobe_failure_in_a_scope_is_the_same_error_as_outside(kids):
    kids.release()
    with pytest.raises(FFmpegError, match=r"ffprobe failed on x.mp4 \(exit 7\)"):
        probe_json()
    t, outcome = in_worker(ChildScope(), probe_json)
    t.join(WAIT_S)
    assert [type(e) for e in outcome] == [FFmpegError]
    assert str(outcome[0]).startswith("ffprobe failed on x.mp4 (exit 7)")


def test_ffprobe_json_has_a_default_timeout():
    import inspect  # noqa: PLC0415

    default = inspect.signature(ffmpeg_utils.ffprobe_json).parameters["timeout"].default
    assert default == ffmpeg_utils.FFPROBE_TIMEOUT_S
    assert 60 <= default < float("inf")


@pytest.mark.slow
@pytest.mark.parametrize("scoped", [False, True])
def test_ffprobe_json_timeout_kills_it_and_is_an_ffmpeg_error(kids, scoped):
    def probe():
        return ffmpeg_utils.ffprobe_json("x.mp4", show_streams=True, timeout=0.3)

    if scoped:
        t, outcome = in_worker(ChildScope(), probe)
        t.join(WAIT_S)
        err = outcome[0]
    else:
        with pytest.raises(FFmpegError) as info:
            probe()
        err = info.value
    assert isinstance(err, FFmpegError)
    assert str(err) == "ffprobe timed out after 0.3s on x.mp4"
    assert kids.procs[0].poll() not in (None, 7)
