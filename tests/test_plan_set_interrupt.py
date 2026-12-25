"""The loudness measurements that plan an export (:func:`encode.plan_set`) stop at once.

They run on :func:`ffmpeg_utils.map_in_steps` with ``first_error``: a Ctrl+C in the waiting
thread, or a measurement that stalls twice, ends the plan within seconds, the running
measurements' children are killed and the queued ones never start. The measurements go through
:func:`encode.measure_watched` (the stall watchdog and its retry, as ``clips --compress-peaks``)
to a watched :func:`ffmpeg_utils.run` whose stand-in child (:mod:`tests.test_prompt_interrupt`)
runs a wrapper that starts a grandchild; both ignore Ctrl+C, and the grandchild ends by itself
after :data:`LIFE_S` (a leaked one cannot hold a CI job), long after the waits here."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from cutpoint import encode, ffmpeg_utils
from cutpoint.ffmpeg_utils import FFmpegStalled
from test_pool_interrupt import WAIT_S, Caller, _all_gone, _spawned
from test_prompt_interrupt import IGNORES, MARGIN_S, WRAP, children, gone, pid_line  # noqa: F401

SPEECH = [-30.0] * 50  # momentary loudness of a clip (5 s of speech)
N = 6  # clips in the plan, measured 2 at a time
LIFE_S = 25  # the stand-in's own end; > WAIT_S + MARGIN_S, so a stop that waited for it fails
HANGS = IGNORES.replace("time.sleep(60)", f"time.sleep({LIFE_S})")
assert HANGS != IGNORES


def _hanging(tmp_path: Path, ran: list[int]):
    """Clip ``i``'s measurement: a watched run of a wrapper whose grandchild hangs (its pid in
    ``tmp_path/<i>.pid``, killed by the ``children`` fixture afterwards)."""

    def measure(i: int, _chain: str) -> list[float]:
        ran.append(i)
        code = pid_line(tmp_path / f"{i}.pid") + HANGS
        encode.measure_watched(
            lambda watch: [float(ffmpeg_utils.run(["ffmpeg", "-c", WRAP, code], watch=watch))],
            Path(f"{i}.mp4"),
            5.0,
            f"{i:03d}_a.mp4",
        )
        raise AssertionError("the hung measurement returned")

    return measure


def _pids(tmp_path: Path, n: int) -> list[int]:
    deadline = time.monotonic() + WAIT_S
    while len(list(tmp_path.glob("*.pid"))) < n and time.monotonic() < deadline:
        time.sleep(0.02)
    files = sorted(tmp_path.glob("*.pid"))
    assert len(files) >= n, f"{len(files)} grandchildren started in {WAIT_S:g} s, not {n}"
    return [int(f.read_text()) for f in files]


@pytest.fixture
def plan(monkeypatch):
    monkeypatch.setenv("CUTPOINT_STALL_TIMEOUT", "600")  # the watchdog never fires here
    monkeypatch.setattr(encode, "MEASURE_WORKERS", 2)

    def run(measure):
        return lambda: encode.plan_set("light", measure, [5.0] * N, [True] * N)

    return run


@pytest.mark.slow
def test_ctrl_c_during_the_plan_kills_the_measurements_at_once(
    children,  # noqa: F811 - fixture
    plan,
    monkeypatch,
    tmp_path,
):
    """KeyboardInterrupt in the waiting thread (as a timed wait raises it on Windows after
    Ctrl+C) while two measurements hang: it leaves within seconds, not after the stall window;
    both trees (the grandchild behind the wrapper too) have ended and no queued clip started."""
    ran: list[int] = []
    real_wait = ffmpeg_utils.wait
    raised: list[float] = []

    def interrupted(fs, timeout=None, **kw):
        assert timeout == pytest.approx(ffmpeg_utils.procs.STEP_S)  # a step, never untimed
        if not raised and children.live and len(list(tmp_path.glob("*.pid"))) >= 2:
            raised.append(time.monotonic())
            raise KeyboardInterrupt  # in the thread that waits: the caller's
        return real_wait(fs, timeout, **kw)

    monkeypatch.setattr(ffmpeg_utils, "wait", interrupted)
    caller = Caller(plan(_hanging(tmp_path, ran)))
    assert isinstance(caller.join("the Ctrl+C"), KeyboardInterrupt), caller.error
    assert raised, "the two measurements never both started"
    assert caller.ended - raised[0] < MARGIN_S, f"stopped in {caller.ended - raised[0]:.1f} s"
    assert sorted(ran) == [0, 1], ran
    assert all(gone(pid) for pid in _pids(tmp_path, 2))
    _all_gone(children)


@pytest.mark.slow
def test_a_second_stall_ends_the_plan_at_once_and_kills_the_other_measurement(
    children,  # noqa: F811 - fixture
    plan,
    tmp_path,
):
    """Clip 0 stalls on its retry too while clip 1 hangs: the final FFmpegStalled leaves (not
    the KeyboardInterrupt its kill causes in clip 1), within seconds; clip 1's tree has ended
    and clips 2-5 never start."""
    ran: list[int] = []
    hang = _hanging(tmp_path, ran)
    attempts: list[int] = []

    def stalls(_watch):
        attempts.append(0)
        raise FFmpegStalled("stalled", kind="stall", seconds=120.0)

    def measure(i: int, chain: str) -> list[float]:
        if i:
            return hang(i, chain)
        ran.append(0)
        _spawned(children, 1)
        _pids(tmp_path, 1)  # clip 1's grandchild runs
        return encode.measure_watched(stalls, Path("0.mp4"), 5.0, "000_a.mp4")

    caller = Caller(plan(measure))
    err = caller.join("the second stall")
    assert isinstance(err, FFmpegStalled) and err.final, err
    assert "000_a.mp4" in str(err) and "measuring the loudness" in str(err)
    assert len(attempts) == 2  # one retry
    assert sorted(ran) == [0, 1], ran
    assert all(gone(pid) for pid in _pids(tmp_path, 1))
    _all_gone(children)


def test_the_plan_gets_the_measurements_in_clip_order_when_they_end_out_of_order(plan, monkeypatch):
    """Of each pair of clips the second ends first (in both rounds); plan_peaks and
    plan_makeup still get clip i's measurement at index i."""
    got: dict[str, list[list[float]]] = {}
    plan_peaks, plan_makeup = encode.plan_peaks, encode.plan_makeup

    def peaks(preset, series, *a, **kw):
        got["series"] = series
        return plan_peaks(preset, series, *a, **kw)

    def makeup(p, series, compressed):
        got["compressed"] = compressed
        return plan_makeup(p, series, compressed)

    monkeypatch.setattr(encode, "plan_peaks", peaks)
    monkeypatch.setattr(encode, "plan_makeup", makeup)
    done = {chain: [threading.Event() for _ in range(N)] for chain in (False, True)}

    def measure(i: int, chain: str) -> list[float]:
        ended = done[bool(chain)]
        try:
            if i % 2 == 0:
                assert ended[i + 1].wait(WAIT_S), f"clip {i + 1} never ended"
            return [x - i - (10 if chain else 0) for x in SPEECH]
        finally:
            ended[i].set()

    result = plan(measure)()
    assert result is not None and all(g is not None for g in result.gains)
    assert got["series"] == [[x - i for x in SPEECH] for i in range(N)]
    assert got["compressed"] == [[x - i - 10 for x in SPEECH] for i in range(N)]
