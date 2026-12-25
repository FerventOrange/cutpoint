"""VramMonitor enters and leaves without waiting on nvidia-smi (#372)."""

from __future__ import annotations

import subprocess
import threading
import time

from cutpoint.events import common
from cutpoint.events.common import VramMonitor


def test_enter_and_exit_do_not_wait_on_a_slow_poll(monkeypatch):
    started, release = threading.Event(), threading.Event()

    hold_s = 30.0  # the poll's hold: a wait on it shows as this long, far above the budgets below

    def slow() -> int:
        started.set()
        release.wait(hold_s)
        return 4000

    monkeypatch.setattr(common, "gpu_memory_used_mib", slow)
    try:
        t0 = time.perf_counter()
        vm = VramMonitor().__enter__()
        entering = time.perf_counter() - t0
        assert started.wait(10), "the poll never started"  # the poll is in flight
        t0 = time.perf_counter()
        vm.__exit__(None, None, None)
        leaving = time.perf_counter() - t0
    finally:
        release.set()  # the late poll returns after exit
    assert entering < 5.0, f"entering took {entering:.1f} s: a synchronous baseline"
    assert leaving < 5.0, f"leaving took {leaving:.1f} s: a join on the poll"
    vm._thread.join(10)
    assert not vm._thread.is_alive()
    assert vm.summary() == {"baseline_mib": None, "peak_mib": None}  # its result dropped


def test_baseline_is_the_first_reading_and_peak_the_max(monkeypatch):
    readings = iter([1000, 3000, 2000])
    seen = threading.Event()
    n = [0]

    def poll() -> int | None:
        n[0] += 1
        if n[0] >= 3:
            seen.set()
        return next(readings, None)

    monkeypatch.setattr(common, "gpu_memory_used_mib", poll)
    with VramMonitor(interval_s=0.01) as vm:
        assert seen.wait(2)
    vm._thread.join(2)
    assert vm.summary() == {"baseline_mib": 1000, "peak_mib": 3000}


def test_no_nvidia_smi_gives_none(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", missing)
    with VramMonitor(interval_s=0.01) as vm:
        time.sleep(0.05)
    vm._thread.join(2)
    assert vm.summary() == {"baseline_mib": None, "peak_mib": None}
