"""Ctrl+C stops :func:`ffmpeg_utils.map_in_steps` promptly even when its ffmpeg children hang.

The frame grabs of analysis and of AI Chat's watching run ffmpeg on a few threads. The thread
that waits for them waits in steps (on Windows an untimed wait does not see Ctrl+C), and on
KeyboardInterrupt the calls not started never run and the running children are killed at once.
The children are the small Python programs of :mod:`tests.test_prompt_interrupt` standing in
for ffmpeg; they ignore Ctrl+C and sleep a minute."""

from __future__ import annotations

import threading
import time

import pytest

from cutpoint import category, ffmpeg_utils
from test_prompt_interrupt import IGNORES, MARGIN_S, children, gone  # noqa: F401 - fixture

WAIT_S = 10.0  # the longest a test waits for another thread; a named failure after it


def _ordered(n: int, fail: set[int]):
    """A call that ends in reverse item order (each waits for the next one to end) and raises
    ``ValueError(x)`` for the items in ``fail``."""
    ended = [threading.Event() for _ in range(n + 1)]
    ended[n].set()

    def fn(x: int) -> int:
        try:
            assert ended[x + 1].wait(WAIT_S), f"item {x + 1} never ended"
            if x in fail:
                raise ValueError(x)
            return x * 10
        finally:
            ended[x].set()

    return fn


def _plain(first_bad: int):
    """The call of :func:`_ordered` without the waits: ``ValueError`` for the items from
    ``first_bad`` on that are odd (none for 0)."""

    def fn(x: int) -> int:
        if first_bad and x >= first_bad and x % 2:
            raise ValueError(x)
        return x * 10

    return fn


@pytest.mark.parametrize(
    ("workers", "in_thread"),
    [(1, False), (4, False), (4, True)],
    ids=["one-worker", "pool", "pool-from-a-worker-thread"],
)
def test_results_in_item_order_and_the_first_exception_by_order(workers, in_thread):
    """As ``list(pool.map(fn, items))``: the results in item order whatever order the calls
    end in, and of two failures the one of the earlier item (here the later to fail). Called
    from a thread that is not the main one (the UI's and AI Chat's), it works the same."""
    out: dict[str, object] = {}

    def body() -> None:
        # one worker runs the calls in order in this thread: no reverse waits there
        ok, bad = (
            (_ordered(4, set()), _ordered(4, {1, 3})) if workers > 1 else (_plain(0), _plain(1))
        )
        out["ok"] = ffmpeg_utils.map_in_steps(ok, range(4), workers)
        try:
            ffmpeg_utils.map_in_steps(bad, range(4), workers)
        except ValueError as err:
            out["err"] = err

    if in_thread:
        t = threading.Thread(target=body)
        t.start()
        t.join(WAIT_S * 3)
        assert not t.is_alive(), "map_in_steps never returned in a worker thread"
    else:
        body()
    assert out["ok"] == [0, 10, 20, 30]
    err = out["err"]
    assert isinstance(err, ValueError) and err.args == (1,)


def test_ctrl_c_stops_two_hung_grabs_at_once(children, monkeypatch):  # noqa: F811 - fixture
    """KeyboardInterrupt in the waiting thread (as a timed wait raises it on Windows after
    Ctrl+C) while two grabs hang: it leaves within seconds, the two items not started never
    run, both children have ended and no thread of the pool is left."""
    ran: list[int] = []
    real_wait = ffmpeg_utils.wait
    raised: list[float] = []
    deadline = time.monotonic() + WAIT_S

    def interrupted(fs, timeout=None):
        assert timeout == pytest.approx(ffmpeg_utils.procs.STEP_S)  # a step, never untimed
        if not raised and children.live and (len(children) >= 2 or time.monotonic() > deadline):
            raised.append(time.monotonic())
            raise KeyboardInterrupt
        return real_wait(fs, timeout)

    monkeypatch.setattr(ffmpeg_utils, "wait", interrupted)

    def grab(x: int) -> bytes:
        ran.append(x)
        return ffmpeg_utils._exec("ffmpeg", ["-c", IGNORES], None, "x.mp4").stdout

    with pytest.raises(KeyboardInterrupt):
        ffmpeg_utils.map_in_steps(grab, range(4), 2)
    elapsed = time.monotonic() - raised[0]
    assert len(children) == 2, f"{len(children)} children started in {WAIT_S:g} s, not 2"
    assert sorted(ran) == [0, 1], ran
    assert elapsed < MARGIN_S, f"stopped in {elapsed:.1f} s"
    for child in children:
        assert child.returncode is not None and gone(child.pid)
    left = [t.name for t in threading.enumerate() if t.name.startswith("cutpoint-map")]
    assert not left, left


def test_a_cancel_of_the_callers_scope_stops_two_hung_grabs(children):  # noqa: F811 - fixture
    """A caller that is itself in a ChildScope (an export worker) gets no Ctrl+C: a kill of its
    scope from another thread stops the helper's hung grabs within a step and raises
    KeyboardInterrupt there; both children have ended and no thread of the pool is left."""
    outer = ffmpeg_utils.ChildScope()
    out: list[BaseException] = []

    def caller() -> None:
        with ffmpeg_utils.child_scope(outer):
            try:
                ffmpeg_utils.map_in_steps(
                    lambda _x: ffmpeg_utils._exec("ffmpeg", ["-c", IGNORES], None, "x.mp4"),
                    range(4),
                    2,
                )
            except BaseException as err:  # noqa: BLE001 - the test looks at it
                out.append(err)

    t = threading.Thread(target=caller)
    t.start()
    deadline = time.monotonic() + WAIT_S
    while len(children) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(children) == 2, f"{len(children)} children started in {WAIT_S:g} s, not 2"
    outer.kill()
    t.join(WAIT_S)
    assert not t.is_alive(), f"map_in_steps still ran {WAIT_S:g} s after the outer kill"
    assert len(out) == 1 and isinstance(out[0], KeyboardInterrupt), out
    for child in children:
        assert child.returncode is not None and gone(child.pid)
    left = [t.name for t in threading.enumerate() if t.name.startswith("cutpoint-map")]
    assert not left, left


def test_category_grabs_through_the_helper(monkeypatch):
    """category's grab pool hands its calls, its items and GRAB_WORKERS to map_in_steps."""
    seen: list = []

    def recorder(fn, items, workers):
        seen.append((list(items), workers))
        return [fn(x) for x in items]

    monkeypatch.setattr(category, "map_in_steps", recorder)
    assert category._parallel(lambda x: x + 1, [1, 2, 3]) == [2, 3, 4]
    assert seen == [([1, 2, 3], category.GRAB_WORKERS)]
