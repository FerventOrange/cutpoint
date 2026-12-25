"""Ctrl+C stops :func:`ffmpeg_utils.map_in_steps` promptly even when its ffmpeg children hang.

The frame grabs of analysis run ffmpeg on a few threads. The thread that waits for them waits
in steps (on Windows an untimed wait does not see Ctrl+C), and on KeyboardInterrupt or a call's
own exception the calls still queued never run and the running children are killed at once.
The children are the small Python programs of :mod:`tests.test_prompt_interrupt` standing in
for ffmpeg; they ignore Ctrl+C and sleep a minute, so a stop that waited for them would end
only after the named waits of :data:`WAIT_S` here."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext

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
    end in, and of two failures the one of the earlier item (here the later to fail); no items,
    no results. Called from a thread that is not the main one (the UI's and AI Chat's), it
    works the same."""
    out: dict[str, object] = {}

    def body() -> None:
        # one worker runs the calls in order in this thread: no reverse waits there
        ok, bad = (
            (_ordered(4, set()), _ordered(4, {1, 3})) if workers > 1 else (_plain(0), _plain(1))
        )
        out["ok"] = ffmpeg_utils.map_in_steps(ok, range(4), workers)
        out["none"] = ffmpeg_utils.map_in_steps(ok, [], workers)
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
    assert out["ok"] == [0, 10, 20, 30] and out["none"] == []
    err = out["err"]
    assert isinstance(err, ValueError) and err.args == (1,)


class Caller:
    """``map_in_steps`` run in a thread of its own (the waiting thread), so a stop that does
    not work fails at a named wait; ``error`` is what it raised, ``ended`` when."""

    def __init__(self, call: Callable[[], object], scope: ffmpeg_utils.ChildScope | None = None):
        self.error: BaseException | None = None
        self.result: object = None
        self.ended = 0.0

        def body() -> None:
            with ffmpeg_utils.child_scope(scope) if scope else nullcontext():
                try:
                    self.result = call()
                except BaseException as err:  # noqa: BLE001 - the test looks at it
                    self.error = err
            self.ended = time.monotonic()

        self.thread = threading.Thread(target=body, name="caller")
        self.thread.start()

    def join(self, after: str) -> BaseException | None:
        self.thread.join(WAIT_S)
        assert not self.thread.is_alive(), f"map_in_steps still ran {WAIT_S:g} s after {after}"
        return self.error


def _hang(ran: list[int]) -> Callable[[int], bytes]:
    """A grab whose stand-in child ignores Ctrl+C and sleeps a minute."""

    def grab(x: int) -> bytes:
        ran.append(x)
        return ffmpeg_utils._exec("ffmpeg", ["-c", IGNORES], None, "x.mp4").stdout

    return grab


def _spawned(started, n: int) -> None:
    deadline = time.monotonic() + WAIT_S
    while len(started) < n and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(started) >= n, f"{len(started)} children started in {WAIT_S:g} s, not {n}"


def _hold_failed_workers(monkeypatch, started) -> None:
    """A worker whose call failed takes no next item until every child started so far has
    ended (the helper killed them): as with ``pool.map``, the worker is free at once and could
    start a later item in the instant before the helper sees the failure."""

    def hold(future: Future) -> None:
        if future.cancelled() or future.exception() is None:
            return
        deadline = time.monotonic() + WAIT_S
        while any(c.returncode is None for c in started) and time.monotonic() < deadline:
            time.sleep(0.02)

    class Held(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            # The call starts once the hold is added: a future already done gets its callback
            # run by the thread that adds it, the helper's (which then held up its own kill)
            added = threading.Event()

            def gated(*a, **kw):
                added.wait(WAIT_S)
                return fn(*a, **kw)

            future = super().submit(gated, *args, **kwargs)
            future.add_done_callback(hold)  # run by the worker before it takes the next item
            added.set()
            return future

    monkeypatch.setattr(ffmpeg_utils, "ThreadPoolExecutor", Held)


def _all_gone(started) -> None:
    for child in started:
        assert child.returncode is not None and gone(child.pid)
    left = [t.name for t in threading.enumerate() if t.name.startswith("cutpoint-map")]
    assert not left, left


def test_ctrl_c_stops_two_hung_grabs_at_once(children, monkeypatch):  # noqa: F811 - fixture
    """KeyboardInterrupt in the waiting thread (as a timed wait raises it on Windows after
    Ctrl+C) while two grabs hang: it leaves within seconds, the two items not started never
    run, both children have ended and no thread of the pool is left."""
    ran: list[int] = []
    real_wait = ffmpeg_utils.wait
    raised: list[float] = []
    deadline = time.monotonic() + WAIT_S

    def interrupted(fs, timeout=None, **kw):
        assert timeout == pytest.approx(ffmpeg_utils.procs.STEP_S)  # a step, never untimed
        if not raised and children.live and (len(children) >= 2 or time.monotonic() > deadline):
            raised.append(time.monotonic())
            raise KeyboardInterrupt  # in the thread that waits: the caller's
        return real_wait(fs, timeout, **kw)

    monkeypatch.setattr(ffmpeg_utils, "wait", interrupted)
    caller = Caller(lambda: ffmpeg_utils.map_in_steps(_hang(ran), range(4), 2))
    assert isinstance(caller.join("the Ctrl+C"), KeyboardInterrupt), caller.error
    assert len(children) == 2, f"{len(children)} children started in {WAIT_S:g} s, not 2"
    assert sorted(ran) == [0, 1], ran
    assert caller.ended - raised[0] < MARGIN_S, f"stopped in {caller.ended - raised[0]:.1f} s"
    _all_gone(children)


def test_a_calls_own_error_kills_the_other_grabs_at_once(children, monkeypatch):  # noqa: F811
    """Review L3: item 0 fails while item 1's grab hangs: its error leaves within seconds,
    the hung child is killed, items 2 and 3 never run."""
    _hold_failed_workers(monkeypatch, children)
    ran: list[int] = []
    hang = _hang(ran)

    def fn(x: int) -> bytes:
        if x == 0:
            ran.append(0)
            _spawned(children, 1)
            raise ValueError(0)
        return hang(x)

    caller = Caller(lambda: ffmpeg_utils.map_in_steps(fn, range(4), 2))
    err = caller.join("item 0 failed")
    assert isinstance(err, ValueError) and err.args == (0,), err
    assert sorted(ran) == [0, 1], ran
    _all_gone(children)


def test_ctrl_c_while_the_workers_end_wins_over_a_calls_error(children, monkeypatch):  # noqa: F811
    """Review L1: item 0 fails, and a Ctrl+C comes while the helper waits for item 1's worker
    to end: KeyboardInterrupt leaves, not the call's error (vision and activity catch that one
    and the run would go on)."""
    ran: list[int] = []
    hang = _hang(ran)
    real_wait = ffmpeg_utils.wait
    injected = threading.Event()

    def fn(x: int) -> bytes:
        if x == 0:
            _spawned(children, 1)
            raise ValueError(0)
        try:
            return hang(x)
        finally:  # item 1's worker ends only after the Ctrl+C: the final wait does run
            injected.wait(WAIT_S)

    def interrupted(fs, timeout=None, **kw):
        if len(fs) > 1 and not injected.is_set() and children.live:  # the final wait: all
            injected.set()
            raise KeyboardInterrupt
        return real_wait(fs, timeout, **kw)

    monkeypatch.setattr(ffmpeg_utils, "wait", interrupted)
    caller = Caller(lambda: ffmpeg_utils.map_in_steps(fn, range(4), 2))
    err = caller.join("the Ctrl+C")
    assert injected.is_set(), "the final wait never ran"
    assert isinstance(err, KeyboardInterrupt), err
    _all_gone(children)


@pytest.mark.parametrize("stop", ["cancel", "kill"])
def test_a_stop_of_the_callers_scope_stops_two_hung_grabs(children, stop):  # noqa: F811
    """A caller that is itself in a ChildScope (an export worker) gets no Ctrl+C: a cancel of
    its scope (no child of its own killed) or a kill, from another thread, stops the helper's
    hung grabs within a step and raises KeyboardInterrupt there; both children have ended
    and no thread of the pool is left."""
    outer = ffmpeg_utils.ChildScope()
    caller = Caller(lambda: ffmpeg_utils.map_in_steps(_hang([]), range(4), 2), outer)
    _spawned(children, 2)
    getattr(outer, stop)()
    assert isinstance(caller.join(f"the outer {stop}"), KeyboardInterrupt), caller.error
    assert len(children) == 2
    _all_gone(children)


def test_first_error_returns_in_item_order_with_calls_started_later(monkeypatch):
    """``first_error`` without a failure: the results in item order, with items 2 and 3
    started only after the first steps of the wait (in a draft of #2117 the wait loop rebound
    a name the workers read, which broke exactly those calls)."""
    real_wait = ffmpeg_utils.wait
    steps: list[float] = []

    def counting(fs, timeout=None, **kw):
        steps.append(time.monotonic())
        return real_wait(fs, timeout, **kw)

    def fn(x: int) -> int:
        if x < 2:  # both workers busy until the wait has gone round twice
            deadline = time.monotonic() + WAIT_S
            while len(steps) < 3 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(steps) >= 3, f"{len(steps)} wait steps in {WAIT_S:g} s"
        return x * 10

    monkeypatch.setattr(ffmpeg_utils, "wait", counting)
    caller = Caller(lambda: ffmpeg_utils.map_in_steps(fn, range(5), 2, first_error=True))
    assert caller.join("the start") is None, caller.error
    assert caller.result == [0, 10, 20, 30, 40]


def test_first_error_raises_a_later_items_error_at_once(children, monkeypatch):  # noqa: F811
    """``first_error``: item 2 fails while items 0 and 1 hang: its error leaves within
    seconds (by item order it would wait a minute for item 0), the children are killed and
    item 3 never runs."""
    _hold_failed_workers(monkeypatch, children)
    ran: list[int] = []
    hang = _hang(ran)
    raised: list[float] = []

    def fn(x: int) -> bytes:
        if x == 2:
            ran.append(2)
            _spawned(children, 2)
            raised.append(time.monotonic())
            raise ValueError(2)
        return hang(x)

    caller = Caller(lambda: ffmpeg_utils.map_in_steps(fn, range(4), 3, first_error=True))
    err = caller.join("item 2 failed")
    assert isinstance(err, ValueError) and err.args == (2,), err
    assert caller.ended - raised[0] < MARGIN_S, f"stopped in {caller.ended - raised[0]:.1f} s"
    assert sorted(ran) == [0, 1, 2], ran
    _all_gone(children)


def test_first_error_of_two_failures_raises_the_earlier_items(monkeypatch):
    """Review F1: ``first_error``, item 2 and then item 1 fail before one scan (the wait here
    returns them in that completion order): item 1's error leaves, the first in item order.
    Item 1 is in the call before item 2 fails: a call that starts after a failure is refused,
    and then item 2's error is the right one (CI saw that when item 1's worker started late)."""
    subs: list[Future] = []
    entered: list[int] = []
    real_wait = ffmpeg_utils.wait
    entered_1 = threading.Event()  # item 1 is in the call: no failure can refuse it now
    failed_2 = threading.Event()  # item 2's future is done with its error

    class Recorded(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            subs.append(super().submit(fn, *args, **kwargs))
            if args[0] == 2:  # only sets an event: runs here at once if item 2 already ended
                subs[-1].add_done_callback(lambda _: failed_2.set())
            return subs[-1]

    def both_failed(fs, timeout=None, **kw):
        _, late = real_wait(subs[1:], WAIT_S)  # both failures before this scan
        assert not late, f"items 1 and 2 had not both ended after {WAIT_S:g} s"
        return [f for f in reversed(subs) if f.done()], {f for f in fs if not f.done()}

    def fn(x: int) -> int:
        entered.append(x)  # item 0 may be refused (its worker late): it fails nothing
        if x == 2:
            assert entered_1.wait(WAIT_S), "item 1 never entered the call"
            raise ValueError(2)
        if x == 1:
            entered_1.set()
            assert failed_2.wait(WAIT_S), "item 2's future never ended"
            raise ValueError(1)
        return 0

    monkeypatch.setattr(ffmpeg_utils, "ThreadPoolExecutor", Recorded)
    monkeypatch.setattr(ffmpeg_utils, "wait", both_failed)
    caller = Caller(lambda: ffmpeg_utils.map_in_steps(fn, range(3), 3, first_error=True))
    err = caller.join("items 1 and 2 failed")
    assert {1, 2} <= set(entered), (entered, err)
    assert isinstance(err, ValueError) and err.args == (1,), err


def test_first_error_starts_no_call_after_a_failure(children, monkeypatch):  # noqa: F811
    """Review F4: ``first_error``, item 0 fails while item 1's grab hangs: the next item its
    freed worker takes never enters the call (without ``first_error`` it can, and its child is
    killed at once), so no child starts for it; item 0's error leaves, the hung child is
    killed and no thread of the pool is left."""
    entered: list[int] = []
    hang = _hang([])

    def fn(x: int) -> bytes:
        entered.append(x)
        if x == 0:
            _spawned(children, 1)
            raise ValueError(0)
        return hang(x)

    caller = Caller(lambda: ffmpeg_utils.map_in_steps(fn, range(5), 2, first_error=True))
    err = caller.join("item 0 failed")
    assert isinstance(err, ValueError) and err.args == (0,), err
    assert sorted(entered) == [0, 1], entered
    assert len(children) == 1, f"{len(children)} children started, not 1"
    _all_gone(children)


def test_default_mode_refuses_no_call_after_a_failure():
    """Without ``first_error`` a failed item stops nothing before the helper reaches it in item
    order: item 1 fails at once while item 0 is still running, and items 2 and 3 still enter
    the call (item 3 releases item 0); the error of item 1 leaves after item 0 has ended."""
    entered: list[int] = []
    item_3_entered = threading.Event()

    def fn(x: int) -> int:
        entered.append(x)
        if x == 0:
            assert item_3_entered.wait(WAIT_S), "item 3 never entered the call"
        elif x == 1:
            raise ValueError(1)
        elif x == 3:
            item_3_entered.set()
        return x * 10

    caller = Caller(lambda: ffmpeg_utils.map_in_steps(fn, range(4), 2))
    err = caller.join("item 1 failed")
    assert isinstance(err, ValueError) and err.args == (1,), err
    assert sorted(entered) == [0, 1, 2, 3], entered


def test_first_error_never_raises_a_refusal_that_ends_first(monkeypatch):
    """Review F4: a call refused after item 0 failed can end before item 0's future is done
    (here item 0's future is held until the helper has scanned the refusal): the helper waits
    on and raises item 0's error, never the refusal."""
    entered: list[int] = []
    started_1 = threading.Event()
    failed_0 = threading.Event()  # item 0's call has ended (so later calls refuse)
    refused = threading.Event()  # a wait returned a refusal
    release = threading.Event()  # the scan after it has run: item 0's future may be done
    real_wait = ffmpeg_utils.wait

    class Late(Future):
        """The future the helper sees: done once the call's is; item 0's only after release."""

        def __init__(self, real: Future, hold: bool) -> None:
            super().__init__()
            self.real = real
            real.add_done_callback(lambda _: self._mirror(hold))

        def cancel(self) -> bool:
            return self.real.cancel() and super().cancel()

        def _mirror(self, hold: bool) -> None:
            if self.real.cancelled():
                return
            if hold:
                failed_0.set()
                release.wait(WAIT_S)
            err = self.real.exception()
            if err is None:
                self.set_result(self.real.result())
            else:
                self.set_exception(err)

    class LatePool(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            return Late(super().submit(fn, *args, **kwargs), hold=args[0] == 0)

    def stepping(fs, timeout=None, **kw):
        if refused.is_set():
            release.set()
        done, rest = real_wait(fs, timeout, **kw)
        if any(
            not f.cancelled() and isinstance(f.exception(), ffmpeg_utils._Refused) for f in done
        ):
            refused.set()
        return done, rest

    def fn(x: int) -> int:
        entered.append(x)
        if x == 0:
            assert started_1.wait(WAIT_S), "item 1 never started"
            raise ValueError(0)
        started_1.set()
        assert failed_0.wait(WAIT_S), "item 0 never failed"
        return 10  # its worker goes on to item 2, which refuses

    monkeypatch.setattr(ffmpeg_utils, "ThreadPoolExecutor", LatePool)
    monkeypatch.setattr(ffmpeg_utils, "wait", stepping)
    caller = Caller(lambda: ffmpeg_utils.map_in_steps(fn, range(4), 2, first_error=True))
    err = caller.join("item 0 failed")
    assert refused.is_set(), "no refusal ended before item 0's future"
    assert isinstance(err, ValueError) and err.args == (0,), err
    assert sorted(entered) == [0, 1], entered


def test_category_grabs_through_the_helper(monkeypatch):
    """category's grab pool hands its calls, its items and GRAB_WORKERS to map_in_steps."""
    seen: list = []

    def recorder(fn, items, workers):
        seen.append((list(items), workers))
        return [fn(x) for x in items]

    monkeypatch.setattr(category, "map_in_steps", recorder)
    assert category._parallel(lambda x: x + 1, [1, 2, 3]) == [2, 3, 4]
    assert seen == [([1, 2, 3], category.GRAB_WORKERS)]
