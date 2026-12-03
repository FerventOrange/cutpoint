"""The synthetic HUD clip of the discovery end-to-end test (OpenCV text, invented game) and
the OCR cache comparison, shared by the OCR tests."""

from __future__ import annotations

import contextlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cutpoint import progress
from cutpoint.events import ocr_raw, pipeline
from cutpoint.events.killfeed import OcrParams
from events_fakes import stub_run_events

W, H, FPS, SECONDS = 1280, 720, 4, 60
GAME = "tilefall"  # invented game key
NAMES = ["Ash", "Kip", "Nova", "Quill", "Orrin", "Sable", "Tarn", "Vex", "Wren", "Brim"]
# drawn feed rectangle (x, y, w, h) in the 1280x720 frame: top right
FEED = (840, 30, 420, 130)


def _label(img: np.ndarray, text: str, org: tuple[int, int], scale: float, color: tuple) -> None:
    """Draw ``text`` with its baseline at ``org`` on a dark box, so OCR reads it cleanly."""
    import cv2  # noqa: PLC0415

    thick = 2 if scale < 1.1 else 3
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 8, y - th - 8), (x + tw + 8, y + base + 8), (10, 10, 10), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _frame(base: np.ndarray, t: float, seconds: int) -> np.ndarray:
    """One frame at time ``t``: the static watermark, the feed and the notice."""
    img = base.copy()
    slot = int(t / 1.2)
    if t < (slot + 1) * 1.2 - 0.05:  # feed text changes every 1.2 s, with a short gap
        for row in range(3):
            text = f"{NAMES[(slot + row) % 10]} downed {NAMES[(slot * 3 + row * 7 + 1) % 10]}"
            _label(img, text, (860, 70 + row * 36), 0.9, (255, 255, 255))
    k = int(t // 6)
    if k < seconds // 6 and k * 6 + 1.0 <= t <= k * 6 + 3.5:  # notice: 2.5 s of every 6 s
        text = f"Gate {NAMES[k % 10]} opened"
        import cv2  # noqa: PLC0415

        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)
        _label(img, text, ((W - tw) // 2, 360), 1.3, (0, 255, 255))
    return img


def make_clip(path: Path, seconds: int = SECONDS) -> None:
    """Write the synthetic clip (``seconds`` long): frames drawn with OpenCV, piped as raw bgr24
    into ffmpeg."""
    base = np.zeros((H, W, 3), np.uint8)
    base[:] = (0x40, 0x30, 0x20)  # bgr of 0x203040
    _label(base, "MARKER 07", (20, 690), 0.9, (255, 255, 255))  # static watermark
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", str(path),
    ]  # fmt: skip
    log = path.with_suffix(".log")  # stderr to a file: a full pipe cannot block ffmpeg
    with log.open("wb") as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)
        assert proc.stdin is not None
        try:
            for i in range(seconds * FPS):
                proc.stdin.write(_frame(base, i / FPS, seconds).tobytes())
        except OSError:  # BrokenPipeError, or EINVAL on Windows
            pass  # ffmpeg exited early; the return code below reports why
        finally:
            with contextlib.suppress(OSError):
                proc.stdin.close()
        try:
            rc = proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
    assert rc == 0, log.read_text(errors="replace")[-300:]


def ocr_cache_files(folder: Path) -> dict[str, Any]:
    """Every cache file under ``folder`` by relative path: the bytes, a raw chunk's decoded
    content (its zip and gzip headers hold the write time) and the OCR result without its
    ``elapsed_s`` and source path (each run has its own folder)."""
    out: dict[str, Any] = {}
    for p in sorted(folder.rglob("*")):
        if not p.is_file():
            continue
        data: Any = p.read_bytes()
        if p.name.startswith("events-ocr-"):
            doc = json.loads(data)
            doc["stats"].pop("elapsed_s")
            doc.pop("source")
            data = doc
        elif p.suffix == ".zip":
            chunk = ocr_raw._decode(data)
            data = (
                chunk.frames,
                chunk.state,
                {k: v.tobytes() for k, v in chunk.images.items()},
                {k: v.tobytes() for k, v in chunk.arrays.items()},
            )
        out[p.relative_to(folder).as_posix()] = data
    return out


# ---- OCR record builders of the discovery tests (plain dicts, no image) ----
FEED_NAMES = ["Ash", "Boxer", "Kip", "Nova", "Quill", "Orrin", "Sable", "Tarn", "Vex", "Wren"]


def box(text: str, x: int, y: int, w: int = 160, h: int = 20, score: float = 0.9) -> dict[str, Any]:
    """One OCR box record with its top left at ``(x, y)``."""
    return {"x0": x, "y0": y, "x1": x + w, "y1": y + h, "text": text, "score": score}


def quad(x: float, y: float, w: float, h: float) -> list[list[float]]:
    """The four corners of a box with its top left at ``(x, y)``, as the OCR engine gives a
    read's position."""
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def text_frame(source: str, b: int, k: int, boxes: list[dict[str, Any]]) -> dict[str, Any]:
    """One OCR frame record: burst ``b``, frame ``k`` of ``source`` (60 s bursts, 1.5 s apart)."""
    return {
        "id": f"{source}@{b * 60 + k * 1.5:.1f}",
        "source": source,
        "burst": b,
        "k": k,
        "frame": f"b{b:03d}_{k}.jpg",
        "boxes": boxes,
    }


FEED_ROW_NAMES = [*FEED_NAMES, "Yarrow", "Zeb", "Pell", "Ulric", "Dace", "Fenn"]


def stacked_feed_frames(
    newest: str, rows: int = 3, x: int = 1500, y: int = 40, pitch: int = 30
) -> list[dict[str, Any]]:
    """40 bursts x 4 frames of a full ``rows``-row feed at ``(x, y)`` that gets a new kill row
    between every two frames: at the top (``newest`` "top", the older rows move down) or at
    the bottom ("bottom", they move up). Kill ``i`` is "<name> downed <name>", invented names,
    a killer of its own among the rows on screen."""
    names = FEED_ROW_NAMES

    def kill(i: int) -> str:
        return f"{names[i % 16]} downed {names[(7 * i + i // 16 + 3) % 16]}"

    out = []
    for b in range(40):
        for k in range(4):
            newest_first = [kill(b * 10 + k + rows - 1 - r) for r in range(rows)]
            texts = newest_first if newest == "top" else newest_first[::-1]
            boxes = [box(t, x, y + r * pitch) for r, t in enumerate(texts)]
            out.append(text_frame("rec.mp4", b, k, boxes))
    return out


def stub_ocr_run(
    monkeypatch: Any, sources: list[Any], highlights: dict[str, Any] | None = None
) -> None:
    """``run_events`` over ``sources`` with every ``PROGRESS`` update printed as a line, the
    run's inputs faked (:func:`events_fakes.stub_run_events`) and no OCR engine; the test fakes
    discovery, OCR and where the run stops."""
    monkeypatch.setenv(progress.ENV, "1")
    monkeypatch.setattr(progress, "MIN_INTERVAL_S", 0.0)
    stub_run_events(monkeypatch, sources, highlights)
    monkeypatch.setattr(pipeline, "OcrEngine", lambda: None)


class StopAtVlm(Exception):
    """Where :func:`stub_ocr_layer`'s ``run_events`` stops: the VLM layer's first call."""


def stub_ocr_layer(
    monkeypatch: Any, sources: list[Any], highlights: dict[str, Any] | None = None
) -> None:
    """:func:`stub_ocr_run` with no preset found and a run that stops after the OCR layer
    (:class:`StopAtVlm`); the test fakes discovery and OCR (and may set ``load_preset``)."""
    stub_ocr_run(monkeypatch, sources, highlights)
    monkeypatch.setattr(pipeline, "load_preset", lambda *a: None)

    def stop(*a: Any, **k: Any) -> None:
        raise StopAtVlm

    monkeypatch.setattr(pipeline, "game_prompt", stop)  # the VLM layer's first call


def run_ocr_layer(project: Path, *, stops: type[BaseException] = StopAtVlm, **kw: Any) -> Any:
    """``run_events`` of ``project`` with the OCR layer only (game ``zonewar``, invented),
    expected to stop with ``stops``; returns the ``pytest.raises`` info."""
    with pytest.raises(stops) as info:
        pipeline.run_events(project, layers=("ocr",), ocr=OcrParams(game="zonewar"), **kw)
    return info


def progress_lines(capsys: Any, drop: tuple[str, ...] = ()) -> list[dict]:
    """The ``PROGRESS`` lines printed to stderr so far (``drop``: keys left out)."""
    return [
        {k: v for k, v in json.loads(x.removeprefix("PROGRESS ")).items() if k not in drop}
        for x in capsys.readouterr().err.splitlines()
        if x.startswith("PROGRESS ")
    ]
