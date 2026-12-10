"""The RapidOCR engine of the OCR layer (split from ``killfeed.py``, #1085 A347):
:class:`OcrEngine` and :class:`SharedOcr`.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import queue
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from cutpoint import memguard, state

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- OCR logic


# onnxruntime intra-op threads for the OCR models (det, cls, rec). CPU OCR stops scaling at
# about 4 threads: 8 / 4 / 2 / 1 threads took 4.0 / 3.3 / 6.9 / 8.7 s per 1280 px frame on an
# 8-core CPU, so 4 is ~18% faster than the default (one per physical core). Capped at the CPU
# count so small machines are not oversubscribed. The output does not depend on it (#374).
OCR_THREADS = min(4, os.cpu_count() or 1)
# OCR lanes (#403): the thread budget split over engines that run at once. Crops and row strips
# are small and use intra-op threads poorly: on 4 vCPUs, 2 engines x 2 threads read a 300 s
# clip's HUD in 286 s instead of 345 s with 1 x 4 (4 x 1 was slower). The output does not
# depend on it.
OCR_LANES = 2 if OCR_THREADS >= 4 else 1


_SHARES_FAILED: list[bool] = state.register_container(
    __name__, "_SHARES_FAILED", []
)  # the recogniser gave no character positions once (logged)


def _char_shares(engine: Any, img: np.ndarray) -> list[tuple[str, float, list[float]]] | None:
    """What a recognition-only call of RapidOCR ``engine`` reads in the row strip ``img``, as
    ``(text, score, shares)``: ``shares`` is the x of the centre of each character of the
    text (spaces too) as a share of the strip's width (#1575). The public call drops the
    positions when it detects nothing, so this calls its steps itself, as it does (load,
    resize, recognise with ``return_word_box``): the text and score are the same. None
    when the installed RapidOCR gives no positions (logged once at DEBUG): read the strip
    with the public call then."""
    try:
        pic, _, _ = engine.preprocess(engine.load_img(img))
        res, _ = engine.text_rec(pic, True)
        out = []
        for text, score, info in res:
            cols, words = float(info[0]), [ch for word in info[1] for ch in word]
            at = [c for word in info[2] for c in word]
            if "".join(words) != text or len(at) != len(text) or (text and cols <= 0):
                raise ValueError("character positions do not match the text")
            out.append((str(text), float(score), [(c + 0.5) / cols for c in at]))
        return out
    except Exception as exc:  # noqa: BLE001 - any RapidOCR change: read without positions
        if not _SHARES_FAILED:
            _SHARES_FAILED.append(True)
            logger.debug("OCR gives no character positions (%s): icon lines cut by width", exc)
        return None


POOL_PREFIX = "ocr-lane"  # thread_name_prefix of an engine's lane pool


class OcrEngine:
    """Thin wrapper around RapidOCR (onnxruntime, CPU).

    With ``lanes`` > 1 it holds that many RapidOCR engines, which share the
    :data:`OCR_THREADS` budget, and :meth:`map` and :meth:`read_rows` run OCR calls on
    them at once. Each call runs on one engine, which gives the same result on any of
    them, so the output does not depend on the lanes.

    ``rec_batch`` sets how many text boxes a full call (:meth:`__call__`) recognises in one
    batch; None keeps RapidOCR's default (6). A batch pads every box to the widest one, so
    the text of a box can depend on the others: 1 recognises each box alone.
    """

    def __init__(self, lanes: int | None = None, rec_batch: int | None = None) -> None:
        from rapidocr_onnxruntime import RapidOCR  # noqa: PLC0415

        memguard.check("ocr")
        self.lanes = OCR_LANES if lanes is None else lanes
        self.rec_batch = rec_batch
        extra: dict[str, Any] = {} if rec_batch is None else {"rec_batch_num": rec_batch}

        # Default det config upscales the short side to 736 px ("limit_type: min"),
        # which makes wide HUD strips ~10x slower; cap the long side instead. RapidOCR
        # 1.4.4 then picks the limit from the image's long side (960 below 960 px, 1500
        # below 1500 px, else 2000), so crops up to 2000 px are never scaled and
        # det_limit_side_len would change nothing (#443).
        engines = [
            RapidOCR(
                det_limit_type="max",
                intra_op_num_threads=max(1, OCR_THREADS // self.lanes),
                **extra,
            )
            for _ in range(self.lanes)
        ]
        self._free: queue.SimpleQueue[Any] = queue.SimpleQueue()  # the engines not in use
        for e in engines:
            self._free.put(e)
        self._pool = ThreadPoolExecutor(self.lanes, POOL_PREFIX) if self.lanes > 1 else None

    @contextlib.contextmanager
    def _lane(self) -> Iterator[Any]:
        """An engine no other thread uses meanwhile."""
        e = self._free.get()
        try:
            yield e
        finally:
            self._free.put(e)

    def map(self, fn: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
        """``fn`` of every item, in order; on the lanes at once when there are several.
        ``fn`` may make OCR calls of this engine but not call :meth:`map` again."""
        pool = self._pool
        if pool is None or len(items) < 2:
            return [fn(x) for x in items]
        futures = []
        try:
            for x in items:
                futures.append(pool.submit(fn, x))
        except RuntimeError:  # closed by another thread meanwhile: the rest on this one
            pass
        return [f.result() for f in futures] + [fn(x) for x in items[len(futures) :]]

    def close(self) -> None:
        """Shut the lane pool down (#1480). Idempotent. Work already submitted still
        finishes (``wait=False, cancel_futures=False``: this never blocks, and an engine
        another thread is still reading with is not cut off); the idle threads exit, and a
        later :meth:`map` runs on the calling thread. The OCR engines are freed with the
        object."""
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=False)

    def __enter__(self) -> OcrEngine:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def detect(self, bgr: np.ndarray, scale: float = 1.0) -> list[list]:
        """Text boxes only (no recognition), used by the "det" gate.

        ``scale`` < 1 detects on a downscaled copy (much cheaper); boxes are
        returned in the coordinates of ``bgr``.
        """
        img = bgr
        if scale < 1.0:
            import cv2  # noqa: PLC0415

            img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        with self._lane() as e:
            result, _ = e(np.ascontiguousarray(img), use_cls=False, use_rec=False)
        boxes = [b.tolist() if hasattr(b, "tolist") else b for b in (result or [])]
        if scale < 1.0:
            boxes = [[[p[0] / scale, p[1] / scale] for p in b] for b in boxes]
        return boxes

    def read_rows(
        self,
        bgr: np.ndarray,
        rows: list[tuple[float, float, float, float]],
        min_score: float,
        pad: float = 6.0,
        xs: list[list[float] | None] | None = None,
    ) -> list[tuple[list, str, float]]:
        """Recognise text rows ``(y0, x0, y1, x1)`` of ``bgr`` without a second
        detection pass (one recognition per row strip, ~25-60 ms each).

        Returns items shaped like :meth:`__call__` (box = padded row rectangle). With a list
        ``xs``, also appends to it, per item, the x of each character of its text (px of
        ``bgr``; :func:`_char_shares`), or None where the recogniser gave none (#1575).
        """
        h, w = bgr.shape[:2]
        strips = []
        for y0, x0, y1, x1 in rows:
            a, b = int(max(0, y0 - pad / 2)), int(min(h, y1 + pad / 2))
            c, d = int(max(0, x0 - 2 * pad)), int(min(w, x1 + pad))
            if b - a >= 6 and d - c >= 6:
                strips.append((a, b, c, d))

        def recognise(strip: tuple[int, int, int, int]) -> Any:
            a, b, c, d = strip
            img = np.ascontiguousarray(bgr[a:b, c:d])
            with self._lane() as e:
                if xs is not None:
                    got = _char_shares(e, img)
                    if got is not None:
                        return got
                res, _ = e(img, use_det=False, use_cls=False, use_rec=True)
            return [(*item, None) for item in res or []]

        out = []
        for (a, b, c, d), res in zip(strips, self.map(recognise, strips), strict=True):
            for item in res:
                text, score = str(item[0]), float(item[1])
                if score >= min_score and text.strip():
                    out.append(([[c, a], [d, a], [d, b], [c, b]], text, score))
                    if xs is not None:
                        shares = item[2]
                        xs.append(None if shares is None else [c + s * (d - c) for s in shares])
        return out

    def __call__(self, bgr: np.ndarray, min_score: float) -> list[tuple[list, str, float]]:
        with self._lane() as e:
            result, _ = e(np.ascontiguousarray(bgr), use_cls=False)
        return [
            (box, text, float(score))
            for box, text, score in (result or [])
            if float(score) >= min_score and text.strip()
        ]


class SharedOcr:
    """One lazily built :class:`OcrEngine` for several reads (#1085 A694, A707): the first
    call builds it with ``kwargs`` (the memory guard checks then, as for any engine), later
    calls return the same one until :meth:`release`, which frees it for the next models.
    Thread-safe: one engine is built however many threads ask at once."""

    def __init__(self, **kwargs: Any) -> None:
        self._kwargs = kwargs
        self._lock = threading.Lock()
        self._engine: OcrEngine | None = None

    def __call__(self) -> OcrEngine:
        with self._lock:
            if self._engine is None:
                self._engine = OcrEngine(**self._kwargs)
            return self._engine

    def release(self) -> None:
        """Drop the engine; the next call builds a new one."""
        with self._lock:
            engine, self._engine = self._engine, None
        if engine is not None and (close := getattr(engine, "close", None)) is not None:
            close()


def engine_cache(make: Callable[[], Any]) -> Callable[[], Any]:
    """A ``functools.cache`` of ``make`` that remembers what it made, so
    :func:`clear_engines` can close it (#1480)."""
    made: list[Any] = []

    def build() -> Any:
        engine = make()
        made.append(engine)
        return engine

    cached = functools.cache(build)
    cached.made = made  # type: ignore[attr-defined]
    return cached


def clear_engines(make_engine: Callable[[], Any] | None) -> None:
    """Drop the engines an :func:`engine_cache` made: close each, then clear the cache, so
    the next call makes a new one. Does nothing for another callable. An engine a running
    read still holds finishes its work (:meth:`OcrEngine.close` does not cut it off)."""
    if getattr(make_engine, "cache_info", None) is None:
        return
    made: list[Any] = getattr(make_engine, "made", [])
    engines, made[:] = list(made), []
    for engine in engines:
        close = getattr(engine, "close", None)
        if close is not None:
            close()
    make_engine.cache_clear()  # type: ignore[union-attr]
