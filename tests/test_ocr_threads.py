"""OCR engine thread cap (#374) and lanes (#403): every OcrEngine passes the cap to
RapidOCR, split over its lanes, which run OCR calls at once with the output of one lane
(fake engine class, no model)."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from cutpoint.events import discover, killfeed, ocr_engine, ocr_read
from cutpoint.events.regions import Region
from overlap import Overlap


def _fake_rapidocr(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    made: list[dict[str, Any]] = []

    class RapidOCR:
        def __init__(self, **kwargs: Any) -> None:
            made.append(kwargs)

        def __call__(self, *_args: Any, **_kwargs: Any) -> tuple[None, None]:
            return None, None  # no text

    module = ModuleType("rapidocr_onnxruntime")
    module.RapidOCR = RapidOCR  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", module)
    return made


def test_thread_cap_is_at_most_four_and_the_cpu_count() -> None:
    assert min(4, os.cpu_count() or 1) == ocr_engine.OCR_THREADS
    assert 1 <= ocr_engine.OCR_THREADS <= 4


def _layer_engine(tmp_path: Path) -> None:
    ocr_engine.OcrEngine(lanes=1)


def _two_lanes(tmp_path: Path) -> None:
    ocr_engine.OcrEngine(lanes=2)


def _discovery(tmp_path: Path) -> None:
    src = SimpleNamespace(name="a.mp4", path=tmp_path / "a.mp4", io_path=tmp_path / "a.mp4")
    discover._ocr_frames(
        [(src, 1.0)], discover.DiscoverParams(), tmp_path / "frames", tmp_path / "ocr.jsonl"
    )


def _kwargs(threads: int, **more: Any) -> dict[str, Any]:
    return {"det_limit_type": "max", "intra_op_num_threads": threads, **more}


@pytest.mark.parametrize("threads", [3, 4])
@pytest.mark.parametrize(
    ("make", "per_engine", "count", "more"),
    [
        # the OCR layer: every thread, RapidOCR's own rec batching (raw reads, cache key)
        (_layer_engine, 1, 1, {}),
        # lanes split the thread cap
        (_two_lanes, 2, 2, {}),
        # discovery: one lane with every thread, each box recognised alone (#443)
        (_discovery, 1, 1, {"rec_batch_num": 1}),
    ],
    ids=["ocr-layer", "two-lanes", "discovery"],
)
def test_engines_get_the_thread_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, make, per_engine, count, more, threads
) -> None:
    """#374, #403, #443: what each OcrEngine passes to RapidOCR."""
    made = _fake_rapidocr(monkeypatch)
    monkeypatch.setattr(ocr_engine, "OCR_THREADS", threads)
    # discovery makes its engine for the first frame to read
    monkeypatch.setattr(discover, "_burst_frames", lambda *a: [np.zeros((72, 128, 3), np.uint8)])
    make(tmp_path)
    assert made == [_kwargs(threads // per_engine, **more)] * count


def test_the_ocr_layer_keeps_rapidocrs_rec_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only discovery recognises one box at a time (#443): the OCR layer's engines (as
    pipeline and ocr_prefetch make them) keep RapidOCR's batching, so its raw reads and
    their cache key are unchanged."""
    made = _fake_rapidocr(monkeypatch)
    monkeypatch.setattr(ocr_engine, "OCR_THREADS", 4)

    engine = ocr_engine.OcrEngine()

    assert engine.rec_batch is None
    assert len(made) == ocr_engine.OCR_LANES
    assert all("rec_batch_num" not in kwargs for kwargs in made)


class _Lanes:
    """Fake RapidOCR engines that track how many run at once: detection finds one box
    per bright row band, recognition reads a strip as the text of its mean pixel value.
    ``overlap`` counts the calls in flight; ``overlap.reset(expect=True)`` before a two-lane
    run makes its first call wait for the second, so ``peak`` shows that they ran at once.
    Each call takes ``delay(img, use_det)`` seconds; by default the darkest strip is the
    slowest, so later inputs finish first."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.busy: set[int] = set()
        self.overlap = Overlap()

    @property
    def peak(self) -> int:
        return self.overlap.max

    @staticmethod
    def delay(img: np.ndarray, use_det: bool) -> float:
        return 0.05 if not use_det and img.mean() < 15 else 0.01

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        lanes = self

        class RapidOCR:
            def __init__(self, **kwargs: Any) -> None:
                pass

            def __call__(self, img, use_det=True, use_cls=True, use_rec=True):
                with lanes.lock:
                    assert id(self) not in lanes.busy  # one thread per engine at a time
                    lanes.busy.add(id(self))
                with lanes.overlap.call():
                    time.sleep(lanes.delay(img, use_det))
                with lanes.lock:
                    lanes.busy.discard(id(self))
                if not use_det:
                    return [[f"v{int(img.mean())}", 0.9]], None
                ys = np.flatnonzero(img.max(axis=(1, 2)) > 0)
                if not len(ys):
                    return None, None
                box = np.array([[2, ys[0]], [40, ys[0]], [40, ys[-1]], [2, ys[-1]]], float)
                return [box], None

        module = ModuleType("rapidocr_onnxruntime")
        module.RapidOCR = RapidOCR  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", module)


def test_rows_recognised_at_once_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    lanes = _Lanes()
    lanes.install(monkeypatch)
    img = np.zeros((100, 60, 3), np.uint8)
    for i in range(4):
        img[i * 25 : i * 25 + 20] = 10 * (i + 1)
    rows = [(i * 25 + 2, 14, i * 25 + 18, 50) for i in range(4)]

    out, peaks = [], []
    for n in (1, 2):
        lanes.overlap.reset(expect=n == 2)
        out.append(ocr_engine.OcrEngine(lanes=n).read_rows(img, rows, 0.5, pad=2))
        peaks.append((lanes.peak, lanes.overlap.why()))

    assert out[0] == out[1]
    assert [text for _, text, _ in out[1]] == ["v10", "v20", "v30", "v40"]
    assert [p for p, _ in peaks] == [1, 2], peaks


def test_character_positions_stay_with_their_strip_on_every_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``read_rows(..., xs=...)`` recognises through the engines' ``text_rec`` (#1575): with two
    lanes each strip's positions are its own, in the order of the items, whichever lane
    reads it, and the two engines are the ones that read."""
    overlap = Overlap()
    busy: set[int] = set()
    users: list[int] = []
    lock = threading.Lock()

    class RapidOCR:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def load_img(self, img: np.ndarray) -> np.ndarray:
            return img

        def preprocess(self, img: np.ndarray) -> tuple[np.ndarray, None, None]:
            return img, None, None

        def text_rec(self, img: np.ndarray, return_word_box: bool) -> tuple[list, None]:
            assert return_word_box
            with lock:
                assert id(self) not in busy  # one thread per engine at a time
                busy.add(id(self))
                users.append(id(self))
            with overlap.call():
                time.sleep(0.05 if img.mean() < 15 else 0.01)  # the first strip is slowest
            with lock:
                busy.discard(id(self))
            v = int(img.mean())
            text = f"v{v}"  # the characters sit at columns v // 10 + 0, 1, 2 of the strip
            cols = [[v // 10 + k for k in range(len(text))]]
            return [(text, 0.9, (float(img.shape[1]), [list(text)], cols, None, None))], None

        def __call__(self, *_a: Any, **_k: Any) -> Any:
            raise AssertionError("positions are read through text_rec")

    module = ModuleType("rapidocr_onnxruntime")
    module.RapidOCR = RapidOCR  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", module)
    img = np.zeros((100, 60, 3), np.uint8)
    for i in range(4):
        img[i * 25 : i * 25 + 20] = 10 * (i + 1)
    rows = [(i * 25 + 2, 14, i * 25 + 18, 50) for i in range(4)]
    c = 10  # the strips' left edge: 14 - 2 * pad

    out, peaks = [], []
    for n in (1, 2):
        overlap.reset(expect=n == 2)
        users.clear()
        xs: list[Any] = []
        items = ocr_engine.OcrEngine(lanes=n).read_rows(img, rows, 0.5, pad=2, xs=xs)
        out.append((items, xs))
        peaks.append((overlap.max, overlap.why(), len(set(users))))

    for items, xs in out:
        assert [text for _, text, _ in items] == ["v10", "v20", "v30", "v40"]
        assert xs == [[c + i + 1 + k + 0.5 for k in range(3)] for i in range(4)]
    assert out[0] == out[1]
    assert [(p, n) for p, _, n in peaks] == [(1, 1), (2, 2)], peaks


def test_reader_gates_regions_at_once_with_the_records_of_one_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lanes = _Lanes()
    lanes.delay = lambda img, use_det: 0.05 if img.shape[0] == 60 else 0.01  # a is slowest
    lanes.install(monkeypatch)
    regions = tuple(
        Region(name, x, 0, 100, h, "notice", gate="det")
        for name, x, h in (("a", 0, 60), ("b", 100, 50))
    )
    rects = {r.name: (r.x, r.y, r.w, r.h) for r in regions}
    frames = [np.zeros((60, 200, 3), np.uint8) for _ in range(3)]
    frames[1][10:30, :100] = 50  # region a shows text from frame 1, b from frame 2
    frames[2][10:30] = 50

    states = []

    peaks = []

    def records(n: int) -> list[dict[str, Any]]:
        lanes.overlap.reset(expect=n == 2)
        engine = ocr_engine.OcrEngine(lanes=n)
        size = (1920, 1080)
        reader = ocr_read.OcrReader(
            regions, rects, (0, 0, 200, 60), engine, killfeed.OcrParams(), 1.0, "bottom", size
        )
        recs = [reader.read(i, i / 3, f)[0].regions for i, f in enumerate(frames)]
        states.append(reader.state()[0])
        peaks.append((lanes.peak, lanes.overlap.why()))
        return recs

    one, two = records(1), records(2)

    assert one == two
    assert [list(s["rows"]) for s in states] == [["a", "b"]] * 2  # keyed in region order
    assert [list(r) for r in two] == [["a", "b"]] * 3  # in region order
    assert [r["a"]["g"] for r in two] == ["det", "read", "keep"]
    assert [r["b"]["g"] for r in two] == ["det", "det", "read"]
    assert two[2]["b"]["items"]
    assert [p for p, _ in peaks] == [1, 2], peaks


@pytest.mark.slow
def test_rapidocr_ignores_the_det_side(monkeypatch: pytest.MonkeyPatch) -> None:
    """With det_limit_type="max", RapidOCR 1.4.4 picks the detection size from the image
    (#443), so OcrEngine passes no det_limit_side_len: any value reads the same. Fails when
    a RapidOCR version honours it: then the engine's comment is wrong."""
    rapidocr = pytest.importorskip("rapidocr_onnxruntime")
    import functools  # noqa: PLC0415

    import cv2  # noqa: PLC0415

    img = np.zeros((200, 1400, 3), np.uint8)  # wider than 960: scaled if the side were used
    for i, word in enumerate(("Alpha downed Bravo", "Charlie 1234 eliminated")):
        cv2.putText(img, word, (20 + 500 * i, 60 + 80 * i), 0, 1.4, (255, 255, 255), 3)

    plain = ocr_engine.OcrEngine(lanes=1)(img, 0.5)
    monkeypatch.setattr(
        rapidocr, "RapidOCR", functools.partial(rapidocr.RapidOCR, det_limit_side_len=320)
    )
    small = ocr_engine.OcrEngine(lanes=1)(img, 0.5)

    assert [text for _, text, _ in plain] == ["Alpha downed Bravo", "Charlie 1234 eliminated"]
    assert repr(small) == repr(plain)


def _pool_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith(ocr_engine.POOL_PREFIX)]


def _wait_no_pool_threads() -> bool:
    deadline = time.monotonic() + 5
    while _pool_threads() and time.monotonic() < deadline:
        time.sleep(0.01)
    return not _pool_threads()


def test_clear_engines_closes_the_lane_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1480: clearing an engine cache shuts the engine's lane threads down."""
    _fake_rapidocr(monkeypatch)
    assert _wait_no_pool_threads()
    make = ocr_engine.engine_cache(lambda: ocr_engine.OcrEngine(lanes=2))
    engine = make()
    assert engine.map(lambda x: x * 2, [1, 2, 3]) == [2, 4, 6]
    assert _pool_threads()
    ocr_engine.clear_engines(make)
    assert _wait_no_pool_threads()
    assert make.cache_info().currsize == 0  # type: ignore[attr-defined]
    assert make() is not engine  # the next call makes a new engine
    ocr_engine.clear_engines(make)
    assert _wait_no_pool_threads()


def test_closed_engine_still_maps_and_close_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read still holding a closed engine finishes (on its own thread)."""
    _fake_rapidocr(monkeypatch)
    with ocr_engine.OcrEngine(lanes=2) as engine:
        pass
    engine.close()
    assert engine.map(lambda x: x + 1, [1, 2]) == [2, 3]
    assert _wait_no_pool_threads()


def test_map_on_a_shut_down_pool_runs_on_the_calling_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pool closed by another thread between the check and the submit is not an error."""
    _fake_rapidocr(monkeypatch)
    engine = ocr_engine.OcrEngine(lanes=2)
    assert engine._pool is not None
    engine._pool.shutdown()
    assert engine.map(lambda x: x + 1, [1, 2, 3]) == [2, 3, 4]
    engine.close()


def test_map_runs_each_item_once_when_fn_raises_runtimeerror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_rapidocr(monkeypatch)
    calls: list[int] = []

    def fn(x: int) -> int:
        calls.append(x)
        raise RuntimeError("boom")

    engine = ocr_engine.OcrEngine(lanes=2)
    pool = engine._pool
    with engine, pytest.raises(RuntimeError, match="boom"):
        engine.map(fn, [1, 2, 3])
    assert pool is not None
    pool.shutdown(wait=True)  # close() does not wait for queued items: every one has run now
    assert sorted(calls) == [1, 2, 3]


def test_close_lets_running_work_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_rapidocr(monkeypatch)
    engine = ocr_engine.OcrEngine(lanes=2)
    started, go = threading.Event(), threading.Event()

    def slow(x: int) -> int:
        started.set()
        go.wait(5)
        return x

    out: list[list[int]] = []
    t = threading.Thread(target=lambda: out.append(engine.map(slow, [1, 2])))
    t.start()
    assert started.wait(5)
    engine.close()  # does not wait, does not cancel
    go.set()
    t.join(5)
    assert out == [[1, 2]]
    assert _wait_no_pool_threads()


def test_shared_ocr_release_closes_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_rapidocr(monkeypatch)
    shared = ocr_engine.SharedOcr(lanes=2)
    engine = shared()
    engine.map(lambda x: x, [1, 2])
    shared.release()
    assert _wait_no_pool_threads()
