"""Discovery plans each source's decode before OCR (#1592): a non-16:9 frame is decoded so its
picture is about 720 px high (never smaller than before) and read cropped to the picture; OCR
records say which decode read them (``decode_v``). Synthetic frames, fake probe and engine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cutpoint.events import discover, ocr_engine
from cutpoint.events.discover import DECODE_MAX_PICTURE, DECODE_MAX_SIDE, DECODE_VERSION
from cutpoint.events.picture import Picture, frame_picture
from cutpoint.events.regions import ref_map
from cutpoint.imageio import read_image

WIDTH = 1280
LETTERBOX = Picture(656, 369, 608, 342)  # 16:9 game in a 9:16 frame


def _plan(
    monkeypatch: pytest.MonkeyPatch, size: tuple[int, int], pic: Picture | None
) -> discover._Plan:
    """The plan for a ``size`` source whose picture is ``pic`` (None: not found)."""
    monkeypatch.setattr(
        discover, "probe", lambda _p: SimpleNamespace(width=size[0], height=size[1])
    )
    monkeypatch.setattr(discover, "source_picture", lambda _s, _z: pic or frame_picture(*size))
    monkeypatch.setattr(discover, "cached_picture", lambda _s: pic)
    src = SimpleNamespace(name="a.mp4", io_path=Path("a.mp4"))
    return discover._decode_plan(src, WIDTH)


def test_16_9_is_decoded_as_before(monkeypatch):
    assert _plan(monkeypatch, (1920, 1080), None) == discover._Plan(WIDTH, None, None)


def test_43_without_bars_is_decoded_as_before(monkeypatch):
    size = (1440, 1080)
    assert _plan(monkeypatch, size, frame_picture(*size)) == discover._Plan(WIDTH, None, None)


def test_picture_not_found_is_decoded_as_before(monkeypatch):
    assert _plan(monkeypatch, (1080, 1920), None) == discover._Plan(WIDTH, None, None)


def test_probe_failure_is_decoded_as_before(monkeypatch):
    def fail(_p):
        raise OSError("no file")

    monkeypatch.setattr(discover, "probe", fail)
    src = SimpleNamespace(name="a.mp4", io_path=Path("a.mp4"))
    assert discover._decode_plan(src, WIDTH) == discover._Plan(WIDTH, None, None)


def test_letterboxed_picture_in_a_portrait_frame_is_read_cropped(monkeypatch):
    plan = _plan(monkeypatch, (1080, 1920), LETTERBOX)
    assert plan.pic == LETTERBOX
    assert plan.decode_v == DECODE_VERSION
    assert abs(plan.width - WIDTH) <= 4  # the picture is as high as a 16:9 frame's at WIDTH


def test_wide_picture_without_bars_is_decoded_larger(monkeypatch):
    size = (2560, 1080)
    plan = _plan(monkeypatch, size, frame_picture(*size))
    assert plan.pic is None  # nothing to crop
    assert plan.decode_v == DECODE_VERSION
    assert plan.width * 1080 / 2560 == pytest.approx(720, abs=2)
    assert plan.width > WIDTH


@pytest.mark.parametrize("size", [(3840, 400), (7680, 600)])
def test_caps_hold_for_a_thin_strip(monkeypatch, size):
    plan = _plan(monkeypatch, size, frame_picture(*size))
    h = round(size[1] * plan.width / size[0])
    assert plan.width >= WIDTH  # never below today's decode
    assert plan.width <= max(WIDTH, DECODE_MAX_PICTURE)
    assert max(plan.width, h) <= DECODE_MAX_SIDE


# --- reading -------------------------------------------------------------------------------


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """Finds the bright patch in the image it gets (as OCR would find text); returns the shapes
    it was given."""
    seen: list[tuple[int, int]] = []

    class Engine:
        def __init__(self, **_kwargs):
            pass

        def __call__(self, img, min_score):
            seen.append(img.shape[:2])
            ys, xs = np.nonzero(img[:, :, 0] > 200)
            if not len(xs):
                return []
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            return [([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "word", 0.9)]

    monkeypatch.setattr(ocr_engine, "OcrEngine", Engine)
    return seen


def _run(tmp_path: Path, src):
    """Reads one burst of ``src``; the monkeypatched ``_decode_plan`` decides the plan."""
    return discover._ocr_frames(
        [(src, 0.0)], discover.DiscoverParams(), tmp_path / "frames", tmp_path / "ocr.jsonl"
    )


def _src(tmp_path: Path):
    return SimpleNamespace(name="s.mp4", path=tmp_path / "s.mp4", io_path=tmp_path / "s.mp4")


def test_boxes_of_a_cropped_read_map_to_the_whole_frame_reference(tmp_path, monkeypatch, engine):
    w, h = 180, 320
    img = np.zeros((h, w, 3), np.uint8)
    img[150:170, 60:100] = 255  # the text, inside the picture
    pic = Picture(0, 369, 1080, 342)  # the middle band of the 9:16 reference frame
    monkeypatch.setattr(discover, "_burst_frames", lambda *_a: [img.copy()] * 4)
    monkeypatch.setattr(discover, "_decode_plan", lambda _s, _w: discover._Plan(w, pic, 1))
    got = _run(tmp_path, _src(tmp_path))
    assert engine[0][0] < h  # the engine got the crop, not the whole frame
    m = ref_map(w, h)
    assert got[0]["boxes"] == [
        {
            "x0": round(m.ref_x(60)),
            "y0": round(m.ref_y(150)),
            "x1": round(m.ref_x(100)),
            "y1": round(m.ref_y(170)),
            "text": "word",
            "score": 0.9,
        }
    ]
    assert got[0]["decode_v"] == DECODE_VERSION


def test_boxes_map_through_the_crop_offset_of_a_picture_with_side_bars(
    tmp_path, monkeypatch, engine
):
    w, h = 420, 180
    img = np.zeros((h, w, 3), np.uint8)
    img[70:90, 100:140] = 255  # the text, inside the picture (frame columns 50..370)
    m = ref_map(w, h)
    x0, x1 = round(m.ref_x(50)), round(m.ref_x(370))
    pic = Picture(x0, round(m.ref_y(0)), x1 - x0, round(m.ref_y(h)) - round(m.ref_y(0)))
    monkeypatch.setattr(discover, "_burst_frames", lambda *_a: [img.copy()] * 4)
    monkeypatch.setattr(discover, "_decode_plan", lambda _s, _w: discover._Plan(w, pic, 1))
    got = _run(tmp_path, _src(tmp_path))
    assert abs(engine[0][1] - 321) <= 2  # the engine got the picture, not the bars
    box = got[0]["boxes"][0]
    assert box["x0"] == round(m.ref_x(100))
    assert box["x1"] == round(m.ref_x(140))


def test_frames_are_decoded_at_the_plan_width_and_saved_at_the_param_width(
    tmp_path, monkeypatch, engine
):
    asked: list[int] = []
    img = np.zeros((90, 2000, 3), np.uint8)

    def burst(_path, _t, _n, _step, width):
        asked.append(width)
        return [img.copy()] * 4

    monkeypatch.setattr(discover, "_burst_frames", burst)
    monkeypatch.setattr(discover, "_decode_plan", lambda _s, _w: discover._Plan(1706, None, 1))
    got = _run(tmp_path, _src(tmp_path))
    assert set(asked) == {1706}  # the plan's width, not DiscoverParams.width
    saved = read_image(tmp_path / "frames" / got[0]["frame"])
    assert saved is not None
    assert saved.shape[1] == discover.DiscoverParams().width == WIDTH


def test_a_record_of_today_has_no_decode_v(tmp_path, monkeypatch, engine):
    img = np.zeros((72, 100, 3), np.uint8)
    monkeypatch.setattr(discover, "_burst_frames", lambda *_a: [img.copy()] * 4)
    monkeypatch.setattr(discover, "_decode_plan", lambda _s, w: discover._Plan(w))
    got = _run(tmp_path, _src(tmp_path))
    assert all("decode_v" not in f for f in got)


def test_cache_follows_the_decode_plan_for_non_16_9_frames(tmp_path, monkeypatch, engine):
    """Records without decode_v stay valid while the plan is today's and are read again once a
    plan finds a picture; records with the current decode_v are kept."""
    img = np.zeros((72, 100, 3), np.uint8)  # not 16:9, as saved
    decoded: list[int] = []

    def burst(*_a):
        decoded.append(1)
        return [img.copy()] * 4

    plans = {"now": discover._Plan(100)}
    monkeypatch.setattr(discover, "_burst_frames", burst)
    monkeypatch.setattr(discover, "_decode_plan", lambda _s, _w: plans["now"])
    src = _src(tmp_path)

    _run(tmp_path, src)
    assert len(decoded) == 1
    _run(tmp_path, src)
    assert len(decoded) == 1  # same plan (picture not found): from the cache

    plans["now"] = discover._Plan(100, None, DECODE_VERSION)  # a picture was found
    _run(tmp_path, src)
    assert len(decoded) == 2  # read again
    again = _run(tmp_path, src)
    assert len(decoded) == 2  # the new records are kept
    assert all(f["decode_v"] == DECODE_VERSION for f in again)
    lines = (tmp_path / "ocr.jsonl").read_text("utf-8").splitlines()
    assert all(json.loads(x).get("decode_v") == DECODE_VERSION for x in lines[-4:])


def test_16_9_records_are_never_read_again_for_the_plan(tmp_path, monkeypatch, engine):
    img = np.zeros((72, 128, 3), np.uint8)
    decoded: list[int] = []
    monkeypatch.setattr(discover, "_burst_frames", lambda *_a: decoded.append(1) or [img] * 4)
    monkeypatch.setattr(discover, "_decode_plan", lambda _s, w: discover._Plan(w))
    src = _src(tmp_path)
    _run(tmp_path, src)
    _run(tmp_path, src)
    assert len(decoded) == 1
