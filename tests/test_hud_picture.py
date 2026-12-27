"""HUD limits measured against the picture inside a frame's black bars (#1533): a vertical
frame, or a 16:9 game letterboxed in one, has its side, centre, area and text-height limits on
its own picture (:mod:`cutpoint.events.picture`), while 16:9 footage stays as it was. Synthetic
frames and invented HUD texts only."""

from __future__ import annotations

import hashlib
import json
import random
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from cutpoint.events import discover, hud_map, killfeed, ocr_raw, picture, regions
from cutpoint.events.common import Source
from cutpoint.events.discover import (
    SMALL_TEXT_H,
    DiscoverParams,
    _banner_proposal,
    cluster_regions,
    notice_proposals,
)
from cutpoint.events.killfeed import OcrParams
from cutpoint.events.ocr_read import READ_GEOMETRY_VERSION, Interpreter, OcrReader
from cutpoint.events.picture import FULL, Picture
from cutpoint.events.regions import Region, bigtext_region
from ocr_helpers import box, text_frame

# a 1080x608 16:9 game in the middle of a 1080x1920 frame, and where it sits in the reference
LB_SIZE, LB_TOP, LB_H = (1080, 1920), 656, 608
LETTERBOX = Picture(656, 369, 608, 342)
PORTRAIT = picture.frame_picture(606, 1080)  # a 606x1080 frame, no bars: 657,0 606x1080


def _letterboxed(n: int = 6) -> list[np.ndarray]:
    """``n`` 9:16 frames with a changing picture between black bars."""
    rng = np.random.default_rng(1533)
    w, h = LB_SIZE
    out = []
    for _ in range(n):
        img = np.zeros((h, w, 3), np.uint8)
        img[LB_TOP : LB_TOP + LB_H] = rng.integers(40, 255, (LB_H, w, 3), np.uint8)
        out.append(img)
    return out


def _src(tmp_path: Path, name: str = "clip.mp4") -> Source:
    cdir = tmp_path / f"cache-{name}"
    cdir.mkdir(parents=True, exist_ok=True)
    return Source(tmp_path / name, 60.0, cdir, [])


def _near(a: Picture, b: Picture, tol: int = 4) -> bool:
    return all(abs(p - q) <= tol for p, q in zip(a.key(), b.key(), strict=True))


# --------------------------------------------------------------------------- the picture


def test_the_picture_between_inner_bars_of_a_vertical_frame():
    got = picture.find_picture([picture.small(f) for f in _letterboxed()])
    assert _near(got, LETTERBOX), got
    assert got.scale == pytest.approx(342 / 1080, abs=0.01)


def test_a_vertical_frame_without_bars_is_its_own_picture():
    lit = [np.full((1080, 606, 3), 90 + 20 * k, np.uint8) for k in range(6)]
    assert picture.find_picture(lit) == PORTRAIT == Picture(657, 0, 606, 1080)
    assert PORTRAIT.scale == 1.0


def test_a_16x9_frame_with_bars_of_its_own_is_the_whole_reference():
    rng = np.random.default_rng(7)
    frames = []
    for _ in range(6):
        img = np.zeros((1080, 1920, 3), np.uint8)
        img[140:940] = rng.integers(40, 255, (800, 1920, 3), np.uint8)  # 2.4:1 letterbox
        frames.append(img)
    assert picture.find_picture(frames) == FULL


def test_the_picture_is_cached_per_source_and_never_for_16x9(tmp_path, monkeypatch):
    src = _src(tmp_path)
    assert picture.source_picture(src, (1920, 1080), lambda: pytest.fail("read")) == FULL
    assert picture.source_picture(src, (1280, 720)) == FULL
    assert not list(src.cdir.iterdir())  # nothing decoded or written for 16:9
    got = picture.source_picture(src, LB_SIZE, _letterboxed)
    assert _near(got, LETTERBOX)
    monkeypatch.setattr(picture, "_decoded", lambda _s: pytest.fail("decoded again"))
    assert picture.source_picture(src, LB_SIZE) == got
    assert picture.cached_picture(src) == got


def test_a_scope_game_in_a_vertical_frame_is_found():
    """A 2.39:1 picture in a 9:16 frame keeps 0.24 of the frame's height."""
    rng = np.random.default_rng(239)
    frames = []
    for _ in range(6):
        img = np.zeros((1920, 1080, 3), np.uint8)
        img[734:1186] = rng.integers(40, 255, (452, 1080, 3), np.uint8)
        frames.append(picture.small(img))
    assert _near(picture.find_picture(frames), Picture(656, 413, 608, 254))


def test_a_21x9_frame_without_bars_is_logged_and_mapped_as_the_whole_frame(tmp_path, caplog):
    """The scaled frames' rounded height (136, not 135) must not grow the rectangle (#1641)."""
    rng = np.random.default_rng(1641)
    frames = [rng.integers(40, 255, (136, 320, 3), np.uint8) for _ in range(6)]
    whole = picture.frame_picture(2560, 1080)
    assert whole == Picture(0, 135, 1920, 810)
    assert picture.find_picture(frames, (2560, 1080)) == whole
    src = _src(tmp_path)
    with caplog.at_level("INFO", logger=picture.logger.name):
        assert picture.source_picture(src, (2560, 1080), lambda: frames) == whole
    assert "black bars" not in caplog.text


def test_a_found_rectangle_never_extends_beyond_the_fitted_frame():
    got = picture._ref_rect(2560, 1080, (-20, 1100), (0, 2600))
    assert got == picture.frame_picture(2560, 1080)


def test_repeated_frames_count_once_and_give_the_frame(tmp_path):
    """A clip shorter than a keyframe interval: every grab is the same frame, whose dark rows
    would all look like steady bars."""
    src = _src(tmp_path)
    one = _letterboxed(1)[0]
    got = picture.source_picture(src, LB_SIZE, lambda: [one.copy() for _ in range(12)])
    assert got == picture.frame_picture(*LB_SIZE)
    assert picture.cached_picture(src) is None


def test_too_few_frames_give_the_frame_and_are_not_cached(tmp_path):
    src = _src(tmp_path)
    got = picture.source_picture(src, LB_SIZE, lambda: _letterboxed(2))
    assert got == picture.frame_picture(*LB_SIZE)
    assert picture.cached_picture(src) is None


def test_discovery_gives_only_non_16x9_frames_a_picture(tmp_path):
    """Discovery finds the picture in its own saved frames; a 16:9 source with black bars of
    its own keeps its records as they are."""
    from cutpoint.imageio import write_jpeg  # noqa: PLC0415

    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()
    wide, tall = _src(tmp_path, "wide.mp4"), _src(tmp_path, "tall.mp4")
    rng = np.random.default_rng(3)
    recs = []
    for k, img in enumerate(_letterboxed()):
        write_jpeg(frame_dir / f"t{k}.jpg", img, 80)  # as discovery saves its frames
        recs.append({"id": f"t{k}", "src_key": discover.src_key(tall), "frame": f"t{k}.jpg"})
        bars = np.zeros((720, 1280, 3), np.uint8)
        bars[90:630] = rng.integers(40, 255, (540, 1280, 3), np.uint8)
        write_jpeg(frame_dir / f"w{k}.jpg", bars, 80)
        recs.append({"id": f"w{k}", "src_key": discover.src_key(wide), "frame": f"w{k}.jpg"})
    out = discover._add_pictures(recs, [wide, tall], frame_dir)
    assert [f for f in out if f["id"][0] == "w"] == [f for f in recs if f["id"][0] == "w"]
    pics = {tuple(f["picture"]) for f in out if f["id"][0] == "t"}
    assert len(pics) == 1 and _near(Picture(*pics.pop()), LETTERBOX)
    assert picture.cached_picture(wide) is None


def test_discover_regions_clusters_frames_with_their_picture(tmp_path, monkeypatch):
    """discover_regions gives the records of a letterboxed source its picture before it
    clusters them; a 16:9 source's records stay as they were."""
    from cutpoint.imageio import write_jpeg  # noqa: PLC0415

    out_dir = tmp_path / "disc"
    frame_dir = out_dir / "frames"
    frame_dir.mkdir(parents=True)
    tall, wide = _src(tmp_path, "tall.mp4"), _src(tmp_path, "wide.mp4")
    rng = np.random.default_rng(5)
    recs = []
    for k, img in enumerate(_letterboxed()):
        for src, im, tag in (
            (tall, img, "t"),
            (wide, rng.integers(40, 255, (720, 1280, 3), np.uint8), "w"),
        ):
            write_jpeg(frame_dir / f"{tag}{k}.jpg", im, 80)
            recs.append(
                {
                    "id": f"{discover.src_key(src)}@{k * 1.5:.1f}",
                    "source": src.name,
                    "src_key": discover.src_key(src),
                    "t": k * 1.5,
                    "burst": 0,
                    "k": k,
                    "frame": f"{tag}{k}.jpg",
                    "boxes": [],
                }
            )
    seen: list[list[dict[str, Any]]] = []
    real = discover.cluster_regions

    def cluster(frames, params):
        seen.append(frames)
        return real(frames, params)

    monkeypatch.setattr(discover, "_ocr_frames", lambda *_a, **_k: recs)
    monkeypatch.setattr(
        discover, "probe", lambda _p: types.SimpleNamespace(width=LB_SIZE[0], height=LB_SIZE[1])
    )
    monkeypatch.setattr(discover, "cluster_regions", cluster)
    discover.discover_regions([tall, wide], out_dir, "zonewar")
    (frames,) = seen
    mine = [f for f in frames if f["src_key"] == discover.src_key(tall)]
    assert len(mine) == 6
    assert all(_near(Picture(*f["picture"]), LETTERBOX, 6) for f in mine)
    assert [f for f in frames if f["src_key"] == discover.src_key(wide)] == [
        r for r in recs if r["src_key"] == discover.src_key(wide)
    ]


# --------------------------------------------------------------------------- discovery limits


def test_discovery_fits_the_picture_to_the_sources_real_size(tmp_path, monkeypatch):
    """The saved frame is 1280 wide with an even height; the rectangle is fitted to the real
    1918x817 frame, not to that rounded copy."""
    from cutpoint.imageio import write_jpeg  # noqa: PLC0415

    real, saved = (1918, 817), (1280, 544)
    src = _src(tmp_path, "odd.mp4")
    monkeypatch.setattr(
        discover, "probe", lambda _p: types.SimpleNamespace(width=real[0], height=real[1])
    )
    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()
    rng = np.random.default_rng(5)
    recs = []
    for k in range(6):
        img = rng.integers(40, 255, (saved[1], saved[0], 3), np.uint8)
        write_jpeg(frame_dir / f"o{k}.jpg", img, 95)
        recs.append({"id": f"o{k}", "src_key": discover.src_key(src), "frame": f"o{k}.jpg"})
    out = discover._add_pictures(recs, [src], frame_dir)
    want = picture.frame_picture(*real)
    assert want != picture.frame_picture(*saved)
    assert {tuple(f["picture"]) for f in out} == {tuple(want.key())}


def _names(rng: random.Random) -> str:
    return rng.choice("BCDFGKLMNPRST") + "".join(
        rng.choice("aeiou") + rng.choice("nrlkst") for _ in range(2)
    )


def _feed_frames(x: int, pic: Picture | None) -> list[dict[str, Any]]:
    """40 bursts x 4 frames of a two-row feed of new names at ``x`` (reference px)."""
    rng = random.Random(x)
    out = []
    for b in range(40):
        for k in range(4):
            rows = [
                box(f"{_names(rng)} downed {_names(rng)}", x, 300 + 22 * r, 200, 18) for r in (0, 1)
            ]
            f = text_frame("rec.mp4", b, k, rows)
            out.append(f | ({"picture": pic.key()} if pic else {}))
    return out


def test_a_feed_at_the_edge_of_a_portrait_picture_is_a_side_feed():
    # 13 px inside the left edge of the 606 px wide picture: centre at 0.21 of the picture,
    # 0.40 of the reference
    frames = _feed_frames(PORTRAIT.x + 13, PORTRAIT)
    kinds = {p["kind"] for p in cluster_regions(frames, DiscoverParams())[0]}
    assert "feed" in kinds
    feed = next(p for p in cluster_regions(frames, DiscoverParams())[0] if p["kind"] == "feed")
    assert feed["evidence"]["picture"] == PORTRAIT.key()
    # the same frames measured against the whole reference: no side feed
    flat = [{k: v for k, v in f.items() if k != "picture"} for f in frames]
    assert "feed" not in {p["kind"] for p in cluster_regions(flat, DiscoverParams())[0]}


def _banner_frames(pic: Picture | None, h: int, x: int = 860, y: int = 520) -> list[dict[str, Any]]:
    """Tall text of ``h`` px at ``x``, ``y`` (200 px wide; centred in the letterboxed picture
    by default) in a few bursts."""
    out = []
    for b in range(12):
        text = f"SECTOR {'ABCDEFGHIJKL'[b]} SECURED"
        boxes = [box(text, x, y, 200, h)] if b % 3 == 0 else []
        f = text_frame("rec.mp4", b, 0, boxes) | {"t": b * 60.0}
        out.append(f | ({"picture": pic.key()} if pic else {}))
    return out


def test_a_banner_on_a_small_picture_passes_the_scaled_banner_height():
    h = 15  # 47 px on a picture that filled the reference, under SMALL_TEXT_H here
    assert h < SMALL_TEXT_H and h >= SMALL_TEXT_H * LETTERBOX.scale
    got = _banner_proposal(_banner_frames(LETTERBOX, h), SMALL_TEXT_H)
    assert got is not None and got["evidence"]["picture"] == LETTERBOX.key()
    assert _banner_proposal(_banner_frames(None, h), SMALL_TEXT_H) is None


@pytest.mark.parametrize(
    ("pic", "x", "y"),
    [
        (PORTRAIT, 600, 520),  # centre x 700: in 0.3-0.7 of the reference, left of the picture's
        (LETTERBOX, 860, 660),  # centre y 680: in 0.1-0.8 of the reference, below the picture's
    ],
)
def test_the_banner_window_is_the_middle_of_the_picture(pic, x, y):
    h = 40  # over SMALL_TEXT_H on both pictures
    assert _banner_proposal(_banner_frames(None, h, x, y), SMALL_TEXT_H) is not None
    assert _banner_proposal(_banner_frames(pic, h, x, y), SMALL_TEXT_H) is None


def _notice_frames(pic: Picture | None, w: int = 300, h: int = 16) -> list[dict[str, Any]]:
    """A left-anchored notice line of new words (``w`` x ``h`` px) in 6 bursts, inside the
    letterboxed picture."""
    out = []
    for b in range(6):
        for k in range(3):
            text = f"Relay {'ABCDEF'[b]}{'mnopqr'[b]} reached"
            f = text_frame("rec.mp4", b, k, [box(text, 700, 450, w, h)])
            out.append(f | ({"picture": pic.key()} if pic else {}))
    return out


def test_the_notice_area_cap_is_a_share_of_the_picture():
    params = DiscoverParams()
    mask = np.zeros((discover.GH, discover.GW), bool)
    # 420 px wide, padded (4 px up and down on the picture, 12 on the reference, #1571): over 6%
    # of the 608x342 picture, far under 6% of the reference
    assert len(notice_proposals(_notice_frames(None, 420), (), params, mask)) == 1
    assert notice_proposals(_notice_frames(LETTERBOX, 420), (), params, mask) == []


def test_the_notice_text_height_floor_follows_the_picture():
    params = DiscoverParams()
    mask = np.zeros((discover.GH, discover.GW), bool)
    # 8 px: under NOTICE_MIN_H, over it times the picture's scale; padded 250x32, under the cap
    assert notice_proposals(_notice_frames(None, 200, 8), (), params, mask) == []
    assert len(notice_proposals(_notice_frames(LETTERBOX, 200, 8), (), params, mask)) == 1


def test_the_notice_text_height_ceiling_follows_the_picture():
    params = DiscoverParams()
    mask = np.zeros((discover.GH, discover.GW), bool)
    # 30 px: under 6% of the reference height, over 6% of the picture's; padded 150x54, under
    # the area cap
    assert len(notice_proposals(_notice_frames(None, 120, 30), (), params, mask)) == 1
    assert notice_proposals(_notice_frames(LETTERBOX, 120, 30), (), params, mask) == []


def test_notice_text_the_big_text_region_reads_on_a_small_picture_is_covered():
    params = DiscoverParams()
    mask = np.zeros((discover.GH, discover.GW), bool)
    frames = _notice_frames(LETTERBOX, 200, 16)  # 16 px: over 36 x the picture's scale
    assert len(notice_proposals(frames, (), params, mask)) == 1
    assert notice_proposals(frames, (bigtext_region(),), params, mask) == []


def _centre_frames(pic: Picture | None) -> list[dict[str, Any]]:
    """40 bursts x 4 frames of 15 px words that change, centred in the letterboxed picture."""
    rng = random.Random(15)
    out = []
    for b in range(40):
        for k in range(4):
            text = f"{_names(rng).upper()} {_names(rng).upper()} HELD"
            f = text_frame("rec.mp4", b, k, [box(text, 860, 520, 200, 15)])
            out.append(f | ({"picture": pic.key()} if pic else {}))
    return out


def test_centred_text_of_a_small_picture_is_a_banner():
    def kinds(frames: list[dict[str, Any]]) -> list[str]:
        # rule-made proposals only (the tall-box fallback has no mean_rows)
        props = cluster_regions(frames, DiscoverParams())[0]
        return [p["kind"] for p in props if "mean_rows" in p["evidence"]]

    assert "banner" in kinds(_centre_frames(LETTERBOX))
    assert "banner" not in kinds(_centre_frames(None))


def _block_frames(pic: Picture | None) -> list[dict[str, Any]]:
    """A 360x174 px block of changing text (30% of the letterboxed picture, 3% of the
    reference): four rows of 14 px text over four of 20 px, two styles, 22 px apart (on the
    picture's grid of 8 px cells one block, #1571)."""
    rng = random.Random(30)
    out = []
    for b in range(40):
        for k in range(4):
            rows = [
                box(
                    f"{_names(rng)} {_names(rng)} {_names(rng)}",
                    780,
                    402 + 22 * r,
                    360,
                    14 if r < 4 else 20,
                )
                for r in range(8)
            ]
            f = text_frame("rec.mp4", b, k, rows)
            out.append(f | ({"picture": pic.key()} if pic else {}))
    return out


def test_scattered_text_cap_is_a_share_of_the_picture():
    """Too large a share of the picture to be a HUD element: no proposal, and not cut into
    two smaller ones by text style first (_style_split)."""

    def found(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
        props = cluster_regions(frames, DiscoverParams())[0]
        # rule-made proposals (the tall-box banner fallback is no grid component)
        return [p for p in props if "mean_rows" in p["evidence"] and 380 <= p["y"] <= 620]

    assert found(_block_frames(None))
    assert found(_block_frames(LETTERBOX)) == []


def test_text_under_the_big_text_height_of_a_small_picture_is_read_there():
    """The big-text region reads text of its min_text_h times the picture's scale: such text
    in it is covered, not an outside notice."""
    big = bigtext_region()
    b = box("RELAY", 900, 500, 100, 20)
    assert not discover._is_covered(b, (big,))
    assert discover._is_covered(b, (big,), LETTERBOX.scale)


def test_notice_region_scales_the_big_text_height():
    p = {"name": "n", "x": 700, "y": 400, "w": 300, "h": 40, "evidence": {"median_text_h": 12}}
    assert discover.notice_region(p)["det_scale"] == 1.0
    small = p | {"evidence": {"median_text_h": 12, "picture": LETTERBOX.key()}}
    assert discover.notice_region(small)["det_scale"] == 0.6


# --------------------------------------------------------------------------- the OCR read

BIG = Region("big", 300, 110, 1320, 700, "bigtext", min_text_h=36)


class _Det:
    """An engine whose detection finds one 20 px tall box in any crop."""

    def detect(self, crop: np.ndarray, scale: float = 1.0) -> list:
        return [[[10, 10], [210, 10], [210, 30], [10, 30]]]

    def __call__(self, crop: np.ndarray, min_score: float) -> list:
        return []


@pytest.mark.parametrize("det_scale", [1.0, 0.35])  # 0.35: rows re-detected at full size
def test_the_reader_keeps_text_over_min_text_h_times_the_picture_scale(det_scale):
    from cutpoint.events import menu_rules  # noqa: PLC0415
    from cutpoint.events.ocr_read import OcrReader  # noqa: PLC0415

    region = Region("big", 300, 110, 1320, 700, "bigtext", min_text_h=36, det_scale=det_scale)
    rects = {"big": regions.scaled(region, 1920, 1080)}
    union = menu_rules._union(list(rects.values()))
    crop = np.full((700, 1320, 3), 100, np.uint8)

    def rows(text_scale: float) -> Any:
        reader = OcrReader(
            (region,), rects, union, _Det(), OcrParams(), 1.0, "bottom", (1920, 1080), text_scale
        )
        return reader._look(region, crop)[1]

    assert rows(1.0) is None  # 20 px < 36: no text, nothing to read
    assert rows(LETTERBOX.scale) == [(10, 10, 30, 210)]


def test_the_interpretation_scales_min_text_h_with_the_picture():
    quad = [[0, 0], [300, 0], [300, 20], [0, 20]]  # 20 px text, bigtext needs 1.4 x min_h
    plain = Interpreter(OcrParams(), 1.0)
    plain.handle(1.0, BIG, None, [(quad, "TOWER CAPTURED", 0.9)])
    assert plain.tracker.events == []
    small = Interpreter(OcrParams(), 1.0, text_scale=LETTERBOX.scale)
    small.handle(1.0, BIG, None, [(quad, "TOWER CAPTURED", 0.9)])
    assert [e["text"] for e in small.tracker.events] == ["TOWER CAPTURED"]


# the letterboxed picture's text geometry (#1565): frame px per reference px of text
LB_SCALE = regions.ref_map(*LB_SIZE).to_px_y
LB_TEXT = LB_SCALE * LETTERBOX.scale  # ~0.56: the 1080x608 game's px per 1080p px


class _Boxes:
    """An engine whose detection finds ``boxes`` in any crop and that keeps the crops it
    reads."""

    def __init__(self, boxes: list) -> None:
        self.boxes = boxes
        self.read: list[tuple[int, ...]] = []

    def detect(self, crop: np.ndarray, scale: float = 1.0) -> list:
        return self.boxes

    def __call__(self, crop: np.ndarray, min_score: float) -> list:
        self.read.append(crop.shape)
        return []


def _lb_reader(region: Region, engine: Any) -> OcrReader:
    """An OCR reader of ``region`` on the letterboxed 9:16 source."""
    from cutpoint.events import menu_rules  # noqa: PLC0415

    rects = {region.name: regions.scaled(region, *LB_SIZE)}
    union = menu_rules._union(list(rects.values()))
    return OcrReader(
        (region,), rects, union, engine, OcrParams(), LB_SCALE, "bottom", LB_SIZE, LETTERBOX.scale
    )


def _line(y: float, x1: float = 200, h: float = 11) -> list:
    return [[10, y], [x1, y], [x1, y + h], [10, y + h]]


def test_close_lines_of_a_letterboxed_picture_are_rows_of_their_own():
    # two 11 px lines 16 px apart: a 20 px line 28 px apart on a 1080p frame
    notice = Region("note", 800, 450, 300, 60, "notice")
    reader = _lb_reader(notice, _Boxes([_line(10), _line(26)]))
    rows = reader._look(notice, np.zeros((107, 533, 3), np.uint8))[1]
    assert rows is not None and len(rows) == 2


def test_a_new_line_of_a_letterboxed_picture_is_a_new_layout():
    # the line's right end moves 20 px (36 px on a 1080p frame): new text to read
    notice = Region("note", 800, 450, 300, 60, "notice")
    engine = _Boxes([_line(10)])
    reader = _lb_reader(notice, engine)
    crop = np.zeros((107, 533, 3), np.uint8)
    assert reader._look(notice, crop)[1] is not None
    engine.boxes = [_line(10, x1=220)]
    assert reader._look(notice, crop)[1] is not None


def test_a_letterboxed_region_is_enlarged_no_more_than_on_its_frame():
    # ``upscale`` x the frame's reference size, not the smaller picture's: 2.5 / 0.56 read a
    # crop at 4.4x for minutes more and no events (#1565)
    score = Region("score", 900, 500, 40, 20, "score", gate="read", upscale=2.5)
    engine = _Boxes([])
    reader = _lb_reader(score, engine)
    reader._full_read(score, np.zeros((20, 40, 3), np.uint8))
    f = 2.5 / LB_SCALE  # ~1.41, as before #1565
    assert engine.read == [(round(20 * f), round(40 * f), 3)]


def test_the_feed_of_a_letterboxed_picture_measures_its_gaps_on_the_picture():
    interp = Interpreter(OcrParams(), LB_SCALE, text_scale=LETTERBOX.scale)
    assert interp.scale == interp.feed.scale == pytest.approx(LB_TEXT)
    assert Interpreter(OcrParams(), 1.5).feed.scale == 1.5  # 16:9: as before


class _Stop(BaseException):
    """Ends a read when the reader is made."""


def _read_setup(tmp_path, monkeypatch, size: tuple[int, int], frames: int = 6) -> dict[str, Any]:
    """The text scale the OCR read gives its reader and interpretation, and its raw key, for
    a source probed at ``size`` (its picture found in ``frames`` :func:`_letterboxed` frames);
    ``src``: the source."""
    seen: dict[str, Any] = {}
    preset = regions.preset_from_dict({"game": "g", "regions": []})
    monkeypatch.setattr(killfeed, "game_key_for_path", lambda *_a, **_k: "g")
    monkeypatch.setattr(killfeed, "load_preset", lambda *_a, **_k: preset)

    def all_regions(self, picture=None):
        seen.setdefault("regions_pictures", []).append(picture)  # the cache key asks for none
        return (BIG,)

    monkeypatch.setattr(regions.HudPreset, "all_regions", all_regions)
    monkeypatch.setattr(
        killfeed,
        "probe",
        lambda _p: type("I", (), {"width": size[0], "height": size[1], "duration": 5.0}),
    )
    monkeypatch.setattr(picture, "_decoded", lambda _s: _letterboxed(frames))
    real = killfeed._raw_store

    def raw_store(*a, **k):
        seen["key"] = (store := real(*a, **k)).key
        return store

    class Interp(killfeed.OcrInterpretation):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen["interp"] = self.interp.text_scale
            seen["picture"] = self.picture_key

    def reader(*a, **_k):
        seen["reader"] = a[-1]
        raise _Stop

    monkeypatch.setattr(killfeed, "_raw_store", raw_store)
    monkeypatch.setattr(killfeed, "OcrInterpretation", Interp)
    monkeypatch.setattr(killfeed, "OcrReader", reader)
    src = Source(tmp_path / "clip.mp4", 5.0, tmp_path / f"c{size[0]}", [])
    src.cdir.mkdir()
    with pytest.raises(_Stop):
        killfeed.detect_ocr_events(src, OcrParams(), object())
    seen["src"] = src
    return seen


def test_the_read_scales_min_text_h_for_a_letterboxed_source(tmp_path, monkeypatch):
    seen = _read_setup(tmp_path, monkeypatch, LB_SIZE)
    assert seen["reader"] == seen["interp"] == pytest.approx(LETTERBOX.scale, abs=0.01)
    assert seen["key"]["mapping"] == regions.REF_VERSION
    assert seen["key"]["geometry"] == READ_GEOMETRY_VERSION
    assert _near(Picture(*seen["key"]["picture"]), LETTERBOX)
    assert _near(Picture(*seen["picture"]), LETTERBOX)


@pytest.mark.parametrize("size", [(1920, 1080), (1280, 720), (3840, 2160)])
def test_the_big_text_region_of_16x9_footage_is_the_reference_one(size):
    """#1949: a 16:9 frame (no bars) gets the very numbers it got before the region followed
    the picture."""
    want = Region("bigtext", 300, 110, 1320, 700, "bigtext", "det", 6, 36, 0.35)
    pic = picture.frame_picture(*size)
    assert pic == FULL
    assert bigtext_region(pic) == bigtext_region() == want
    preset = regions.preset_from_dict({"game": "g", "regions": []})
    assert preset.all_regions(pic) == (want,)


@pytest.mark.parametrize("pic", [LETTERBOX, PORTRAIT, picture.frame_picture(2560, 1080)])
def test_the_big_text_region_of_a_picture_inside_bars_lies_on_it(pic):
    """#1949: the generic big-text region was at fixed frame coordinates, on the bars or the
    wrong part of the game when the picture is not the reference; it covers the same share of
    the picture as on a 16:9 frame, wholly inside it."""
    big, ref = bigtext_region(pic), bigtext_region()
    assert (big.x, big.y, big.w, big.h) != (ref.x, ref.y, ref.w, ref.h)
    assert pic.x <= big.x and big.x + big.w <= pic.x + pic.w
    assert pic.y <= big.y and big.y + big.h <= pic.y + pic.h
    got = ((big.x - pic.x) / pic.w, (big.y - pic.y) / pic.h, big.w / pic.w, big.h / pic.h)
    want = (ref.x / 1920, ref.y / 1080, ref.w / 1920, ref.h / 1080)
    assert got == pytest.approx(want, abs=0.002)
    assert (big.every, big.min_text_h, big.det_scale) == (ref.every, ref.min_text_h, 0.35)


def test_the_read_places_the_big_text_region_on_the_picture(tmp_path, monkeypatch):
    """#1949: the OCR read asks for the regions with the picture it found (none: 16:9), and a
    non-16:9 source's raw key carries a geometry version that older reads of the region at
    fixed coordinates do not have."""
    seen = _read_setup(tmp_path, monkeypatch, LB_SIZE)
    assert any(p is not None and _near(p, LETTERBOX) for p in seen["regions_pictures"])
    assert seen["key"]["geometry"] == 3
    assert FULL in _read_setup(tmp_path, monkeypatch, (1920, 1080))["regions_pictures"]


def test_the_read_of_16x9_footage_is_keyed_and_scaled_as_before(tmp_path, monkeypatch):
    seen = _read_setup(tmp_path, monkeypatch, (1920, 1080))
    assert seen["reader"] == seen["interp"] == 1.0
    assert not {"mapping", "geometry", "picture"} & set(seen["key"])
    assert seen["picture"] is None


def test_the_raw_key_of_a_non_16x9_source_follows_its_picture(tmp_path, monkeypatch):
    key = ocr_raw.raw_key(3.0, [], "bottom", 0.5, [])
    monkeypatch.setattr(
        killfeed, "probe", lambda _p: type("I", (), {"width": 1080, "height": 1920})
    )
    lit = [np.full((1920, 1080, 3), 90 + 20 * k, np.uint8) for k in range(6)]
    keys = []
    for name, frames in (("a.mp4", _letterboxed()), ("b.mp4", lit)):
        monkeypatch.setattr(picture, "_decoded", lambda _s, frames=frames: frames)
        keys.append(killfeed._raw_store(_src(tmp_path, name), key, can_read=True).key)
    assert keys[0] != keys[1]
    assert keys[1]["picture"] == picture.frame_picture(1080, 1920).key()


def _complete_read(src: Source, key: dict[str, Any]) -> str:
    """A complete raw read of ``src`` for ``key`` as a reading run keys it; its folder name."""
    store = killfeed._raw_store(src, key, can_read=True)
    store.start(0, {"width": 1080, "height": 1920, "duration": 5.0})
    store.finish({})
    return store.folder.name


@pytest.mark.parametrize("later", [None, "found"])
def test_a_replay_finds_a_read_made_while_the_picture_was_not_cached(tmp_path, monkeypatch, later):
    """The read's picture came from too few distinct frames (the whole frame, not cached); a
    run that reads no footage replays it, also after a picture was cached since (#1560)."""
    key = ocr_raw.raw_key(3.0, [], "bottom", 0.5, [])
    monkeypatch.setattr(
        killfeed, "probe", lambda _p: type("I", (), {"width": 1080, "height": 1920})
    )
    monkeypatch.setattr(picture, "_decoded", lambda _s: _letterboxed(2))
    src = _src(tmp_path)
    made = _complete_read(src, key)
    assert picture.cached_picture(src) is None
    if later:
        picture.source_picture(src, LB_SIZE, _letterboxed)
        assert picture.cached_picture(src) is not None
    monkeypatch.setattr(killfeed, "probe", lambda _p: pytest.fail("probed"))
    monkeypatch.setattr(picture, "_decoded", lambda _s: pytest.fail("decoded"))
    store = killfeed._raw_store(src, key, can_read=False)
    assert store.folder.name == made
    assert (store.meta() or {}).get("complete")
    assert store.key["picture"] == picture.frame_picture(1080, 1920).key()


@pytest.mark.parametrize("left", ["unmapped", "interrupted"])
def test_a_replay_passes_over_a_read_it_cannot_replay(tmp_path, monkeypatch, left):
    """An old read keyed without the mapping (made before #1265), or an interrupted read under
    the picture cached since, does not hide the complete read made before (#1560)."""
    key = ocr_raw.raw_key(3.0, [], "bottom", 0.5, [])
    monkeypatch.setattr(
        killfeed, "probe", lambda _p: type("I", (), {"width": 1080, "height": 1920})
    )
    monkeypatch.setattr(picture, "_decoded", lambda _s: _letterboxed(2))
    src = _src(tmp_path)
    info = {"width": 1080, "height": 1920, "duration": 5.0}
    if left == "unmapped":
        old = ocr_raw.RawStore(src.cdir, key)
        old.start(0, info)
        old.finish({})
    made = _complete_read(src, key)
    if left == "interrupted":
        picture.source_picture(src, LB_SIZE, _letterboxed)
        killfeed._raw_store(src, key, can_read=True).start(0, info)  # never finished
    store = killfeed._raw_store(src, key, can_read=False)
    assert store.folder.name == made
    assert (store.meta() or {}).get("complete")


def test_a_replay_only_run_replays_a_read_made_while_the_picture_was_not_cached(
    tmp_path, monkeypatch
):
    seen = _read_setup(tmp_path, monkeypatch, LB_SIZE, frames=2)
    src = seen["src"]
    assert picture.cached_picture(src) is None
    store = ocr_raw.RawStore(src.cdir, seen["key"])
    store.start(0, {"width": LB_SIZE[0], "height": LB_SIZE[1], "duration": 5.0})
    store.finish({})
    monkeypatch.setattr(killfeed, "probe", lambda _p: pytest.fail("probed"))
    monkeypatch.setattr(picture, "_decoded", lambda _s: pytest.fail("decoded"))
    _events, stats = killfeed.detect_ocr_events(src, OcrParams(), None)
    assert stats.get("replayed") is True
    assert seen["key"] == store.key


def test_a_replay_takes_no_read_of_other_settings_or_without_a_picture(tmp_path, monkeypatch):
    key = ocr_raw.raw_key(3.0, [], "bottom", 0.5, [])
    src = _src(tmp_path)
    mapped = killfeed._MAPPED
    for other in (
        ocr_raw.raw_key(2.0, [], "bottom", 0.5, []) | mapped | {"picture": LETTERBOX.key()},
        key | mapped,  # no picture: made before #1533
        # no read geometry: made before #1565, with the frame's tolerances
        key | {"mapping": regions.REF_VERSION, "picture": LETTERBOX.key()},
    ):
        old = ocr_raw.RawStore(src.cdir, other)
        old.start(0, {"width": 1080, "height": 1920, "duration": 5.0})
        old.finish({})
    store = killfeed._raw_store(src, key, can_read=False)
    assert store.key == ocr_raw.RawStore(src.cdir, key).key and store.meta() is None


def test_a_16x9_replay_without_a_read_writes_nothing(tmp_path):
    src = _src(tmp_path)
    key = ocr_raw.raw_key(3.0, [], "bottom", 0.5, [])
    store = killfeed._raw_store(src, key, can_read=False)
    assert store.key == ocr_raw.RawStore(src.cdir, key).key
    assert not list(src.cdir.iterdir())


# --------------------------------------------------------------------------- 16:9 unchanged


def _golden_frames() -> list[dict[str, Any]]:
    """A 16:9 discovery sample with boxes at the limits #1533 made picture-relative: feeds at
    the side limit, banners at the small-text height, notices at the notice heights, hints near
    the centre limits, and scattered world text."""
    rng = random.Random(1533)
    words = ["Kip", "Alder", "Brin", "Cove", "Dusk", "Ember", "Flint", "Gale", "Hollow", "Ivy"]

    def nm() -> str:
        return rng.choice("BCDFGKLMNPRST") + "".join(
            rng.choice("aeiou") + rng.choice("nrlkst") for _ in range(2)
        )

    frames = []
    for b in range(40):
        for k in range(4):
            bs = [box("HEALTH", 20, 1040, w=100), box("RESERVE", 1780, 1040, w=120)]
            bs += [box(f"{nm()} downed {nm()}", 1500, 40 + 30 * r) for r in range(3)]
            bs += [box(f"{nm()} {nm()}", 60, 300 + 22 * r, w=200, h=18) for r in range(2)]
            bs += [box(f"{nm()} hit {nm()}", 470, 140 + 22 * r, w=200, h=18) for r in range(2)]
            if b % 3 == 0:
                bs.append(box(f"ROUND {words[b % 10].upper()} WON", 760, 420, w=400, h=37))
            if b % 4 == 1:
                bs.append(box(f"ZONE {words[b % 10].upper()} LOST", 760, 520, w=400, h=36))
            for h, y in ((9, 600), (10, 640), (30, 700), (31, 760), (64, 820), (65, 900)):
                if (b + h) % 3 == 0 and k < 3:
                    bs.append(box(f"Objective {words[(b + h) % 10]} taken", 860, y, w=220, h=h))
            for x in (440, 470, 1380, 1410):
                if (b + x) % 5 == 0:
                    bs.append(box(f"Hint {words[(b * k + x) % 10]} here", x, 990, w=180, h=22))
            for _ in range(rng.randint(0, 2)):
                x, y = rng.randint(0, 1800), rng.randint(0, 1040)
                text = rng.choice(words) * rng.randint(1, 3)
                bs.append(box(text, x, y, w=rng.randint(40, 300), h=rng.randint(8, 40)))
            frames.append(text_frame("rec.mp4", b, k, bs))
    return frames


def _digest(frames: list[dict[str, Any]]) -> str:
    params = DiscoverParams()
    proposals, maps = cluster_regions(frames, params)
    found = discover.proposals_to_regions(proposals)
    game = discover.gameplay_frames(frames, params)
    extra = notice_proposals(game, (*found, bigtext_region()), params, maps["static"])
    out = {
        "proposals": proposals,
        "stats": maps["stats"],
        "regions": [r.key() for r in found],
        "extra": extra,
        "extra_regions": [discover.notice_region(p) for p in extra],
    }
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()


# the digests of origin/main before #1533 (aaa58dce) on these frames: 16:9 discovery stays
# byte-identical. The second drops the low boxes, so the banner comes from _banner_proposal
GOLDEN = "559d3b1045f6b3061c051a786fcb8b7309cf1ede128e8cc27f7736138aa3b4ee"
GOLDEN_FALLBACK = "4ef18504062e167de572c490aae6208e8ba5baddf6576d32c7130128dbd5e7a1"


def test_16x9_discovery_is_byte_identical():
    frames = _golden_frames()
    assert _digest(frames) == GOLDEN
    low = [f | {"boxes": [b for b in f["boxes"] if not 800 <= b["y0"] <= 950]} for f in frames]
    assert _digest(low) == GOLDEN_FALLBACK


# --------------------------------------------------------------------------- vision HUD map


def test_the_vision_map_caps_a_region_at_a_share_of_the_picture():
    from test_hud_map import _feed_rows, _frames, _group  # noqa: PLC0415

    # three feed rows inside the letterboxed picture: about 324x132 px once padded, over 15% of
    # the 608x342 picture, far under 15% of the reference
    frames = _frames(4, 2, lambda _b, n: _feed_rows(n, x=700, w=300))
    zone = (690, 90, 320, 140)
    assert hud_map.judge(_group("kill_feed", zone), frames, 2)["confirmed"]
    rec = hud_map.judge(_group("kill_feed", zone), frames, 2, pic=LETTERBOX)
    assert not rec["confirmed"] and rec["why"] == "too large"


def test_the_vision_map_measures_against_the_picture_of_the_frames_shown(tmp_path):
    from test_hud_map import FEED_BOX, _feed_rows, _frames, _reply, _write_images  # noqa: PLC0415

    def mapped(pic: Picture | None, folder: Path) -> dict[str, Any] | None:
        frames = _frames(4, 2, lambda _b, n: _feed_rows(n))
        frames = [f | ({"picture": pic.key()} if pic else {}) for f in frames]
        _write_images(folder, frames)
        return hud_map.map_hud([], frames, folder, lambda *_a: _reply(FEED_BOX), "m")

    plain = mapped(None, tmp_path / "a" / "frames")
    assert plain is not None and "picture" not in plain  # 16:9: as before
    assert plain["elements"][0]["confirmed"]
    small = mapped(LETTERBOX, tmp_path / "b" / "frames")
    assert small is not None and small["picture"] == LETTERBOX.key()
    assert small["elements"][0]["why"] == "too large"


def test_settle_and_top_up_cap_vision_regions_at_a_share_of_the_picture():
    from test_hud_map import FEED_FRAMES, _el, _hud, _preset  # noqa: PLC0415

    feed = _el("kill_feed", (690, 400, 324, 132))  # over 15% of the picture
    hud = {"model": "m", "elements": [feed]}
    assert [r.kind for r in hud_map.settle(hud, [], set())[1]] == ["feed"]
    assert hud_map.settle(hud | {"picture": LETTERBOX.key()}, [], set())[1] == []

    banner = _el("objective_banner", (700, 420, 400, 200))  # over 25% of the picture
    _, changes = hud_map.top_up(_preset(), _hud(banner), FEED_FRAMES)
    assert changes["added"]
    small = _hud(banner) | {"picture": LETTERBOX.key()}
    assert hud_map.top_up(_preset(), small, FEED_FRAMES)[1]["added"] == []


# --------------------------------------------------------------------------- label positions


def _labelled_prompts(
    tmp_path: Path, rects: list[tuple[int, int, int, int]], pic: Picture | None
) -> dict[str, str]:
    """The prompt the labeller sends for a notice proposal at each of ``rects`` (one per
    name), on frames of a picture ``pic`` (None: 16:9 frames, no picture recorded)."""
    from cutpoint.events import feed_labels  # noqa: PLC0415

    folder = tmp_path / "frames"
    folder.mkdir()
    img = np.full((1080, 1920, 3) if pic is None else (1920, 1080, 3), 40, np.uint8)
    frames = []
    for b in range(8):
        boxes = [box(f"Fuel {b * 7 + n}", x, y, w, h) for n, (x, y, w, h) in enumerate(rects)]
        f = text_frame("rec.mp4", b, 0, boxes) | {"t": b * 60.0}
        frames.append(f | ({} if pic is None else {"picture": pic.key()}))
        cv2.imwrite(str(folder / f["frame"]), img)
    sent: dict[str, str] = {}

    def ask(prompt: str, jpegs: list[bytes], schema: dict[str, Any]) -> dict[str, Any]:
        sent[str(len(sent))] = prompt
        return {"text_in_box": "x", "label": "other"}

    proposals = [
        {"name": f"r{n}", "kind": "notice", "score": 0.5, "x": x, "y": y, "w": w, "h": h}
        for n, (x, y, w, h) in enumerate(rects)
    ]
    feed_labels.label_proposals(proposals, frames, folder, ask, "m")
    return sent


def test_label_positions_are_places_on_a_letterboxed_picture(tmp_path):
    """A 16:9 game letterboxed in a 9:16 frame: its top, middle and bottom regions (all in the
    reference's middle third) are named by their place on the picture (#1559)."""
    from cutpoint.events import feed_labels  # noqa: PLC0415

    rects = [(1180, 372, 60, 28), (930, 526, 60, 28), (680, 676, 60, 28)]
    got = _labelled_prompts(tmp_path, rects, LETTERBOX)
    places = ["top-right", "middle-centre", "bottom-left"]
    assert [p.split(" (")[1].split(" of the screen")[0] for p in got.values()] == places
    # the picture is part of the cache key: words measured before it are not reused
    p = {"x": 1180, "y": 372, "w": 60, "h": 28}
    assert feed_labels._key("m", p, [], LETTERBOX) != feed_labels._key("m", p, [])
    # a proposal's own picture (its evidence) wins over the frames'
    assert feed_labels.picture_of({"evidence": {"picture": LETTERBOX.key()}}, []) == LETTERBOX
    assert feed_labels.picture_of({"evidence": {}}, [{"picture": PORTRAIT.key()}]) == PORTRAIT


def test_label_prompts_of_16x9_footage_are_as_before(tmp_path):
    from cutpoint.events import feed_labels  # noqa: PLC0415

    rects = [(1500, 100, 300, 100), (800, 500, 300, 100), (100, 900, 300, 100)]
    got = list(_labelled_prompts(tmp_path, rects, None).values())
    wheres = [
        "top-right of the screen, 300x100 px of 1920x1080",
        "middle-centre of the screen, 300x100 px of 1920x1080",
        "bottom-left of the screen, 300x100 px of 1920x1080",
    ]
    assert got == [feed_labels._PROMPT.format(n=4, where=w) for w in wheres]
    p = {"x": 1500, "y": 100, "w": 300, "h": 100}
    assert feed_labels._key("m", p, [], FULL) == feed_labels._key("m", p, [])


# --------------------------------------------------------------------------- the top-up (#1594)


def _centre_boxes(pic: Picture) -> list[dict[str, Any]]:
    """One box in each of the 24 centre cells of the 8 x 6 grid of ``pic`` (a menu's text)."""
    cw, ch = pic.w / 8, pic.h / 6
    return [
        box(
            "Menu entry", int(pic.x + cw * gx + cw / 2) - 20, int(pic.y + ch * gy + ch / 2) - 10, 40
        )
        for gx in range(1, 7)
        for gy in range(1, 5)
    ]


def _topped_up_frames(
    home: Path, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int], menu: list[dict[str, Any]]
) -> tuple[list[str], list[dict[str, Any]]]:
    """Run ``pipeline._discover``'s top-up over one source whose saved discovery frames are
    ``size`` px, with one frame of ``menu`` boxes among six of HUD text along the top. Returns
    the ids of the frames :func:`hud_map.top_up` gets and the saved records."""
    from cutpoint import paths  # noqa: PLC0415
    from cutpoint.events import pipeline  # noqa: PLC0415
    from cutpoint.imageio import write_jpeg  # noqa: PLC0415
    from test_hud_map import _hud, _installed, _TopMapper  # noqa: PLC0415

    project = home / "proj"
    folder = project / "discovery" / "zonewar"
    (folder / "frames").mkdir(parents=True)
    src = _src(home, "session.mp4")
    rng = np.random.default_rng(1594)
    w, h = size
    recs = []
    for k in range(7):
        img = np.zeros((h, w, 3), np.uint8)
        if size == LB_SIZE:
            img[LB_TOP : LB_TOP + LB_H] = rng.integers(40, 255, (LB_H, w, 3), np.uint8)
        else:
            img[:] = rng.integers(40, 255, (h, w, 3), np.uint8)
        write_jpeg(folder / "frames" / f"f{k}.jpg", img, 80)
        hud = [box("Score", 20 + 60 * i, 10, 40) for i in range(20)]
        recs.append(
            {
                "id": f"{discover.src_key(src)}@{k * 1.5:.1f}",
                "source": src.name,
                "src_key": discover.src_key(src),
                "t": k * 1.5,
                "burst": 0,
                "k": k,
                "frame": f"f{k}.jpg",
                "boxes": menu if k == 3 else hud,
            }
        )
    (folder / "ocr.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    _installed(paths.presets_dir())

    def fake(srcs: Any, out: Path, game: str, params: Any, on_frame: Any = None, **kw: Any):
        disc = {"frames": [r["id"] for r in recs], "hud_map": _hud()}
        return {"regions": [], "discovery": disc}

    got: list[list[str]] = []

    def spy(data: Any, hud: Any, frames: list[dict[str, Any]]):
        got.append([f["id"] for f in frames])
        return data, {}

    monkeypatch.setattr(discover, "discover_regions", fake)
    monkeypatch.setattr(hud_map, "top_up", spy)
    pipeline._discover(
        project, [src], OcrParams(game="zonewar"), None, 1, "user", hud_mapper=_TopMapper()
    )
    assert len(got) == 1
    return got[0], recs


def test_the_top_up_finds_a_menu_on_the_letterboxed_picture(home, monkeypatch):
    """A frame whose text fills the centre of the picture inside the black bars is a menu in
    the top-up as in the main pass (its records carry no picture on disk)."""
    ids, recs = _topped_up_frames(home, monkeypatch, LB_SIZE, _centre_boxes(LETTERBOX))
    assert ids == [r["id"] for r in recs if r["k"] != 3]


def test_the_top_up_of_16x9_footage_is_as_before(home, monkeypatch):
    """No picture is added to 16:9 records: the menu test is the reference grid's, so text
    that covers only a sixth of its centre (4 of the 24 cells) stays, and a full-frame menu goes."""
    ids, recs = _topped_up_frames(home, monkeypatch, (1280, 720), _centre_boxes(LETTERBOX))
    assert ids == [r["id"] for r in recs]


def test_the_top_up_of_16x9_footage_still_drops_a_full_frame_menu(home, monkeypatch):
    ids, recs = _topped_up_frames(home, monkeypatch, (1280, 720), _centre_boxes(FULL))
    assert ids == [r["id"] for r in recs if r["k"] != 3]


# ------------------------------------------------------- the covered set follows the picture


class _Stop(Exception):
    pass


def _covered_by_discovery(
    monkeypatch, frames: list[dict[str, Any]], covered: tuple[Region, ...] | None
) -> tuple[tuple[Region, ...], list[dict[str, Any]]]:
    """What discover_regions hands notice_proposals as covered, and what it proposes then."""
    seen: list[Any] = []
    real = notice_proposals  # not the spy of an earlier call

    def spy(game_frames, cover, params, mask, *args):
        seen.append((cover, real(game_frames, cover, params, mask, *args)))
        raise _Stop

    monkeypatch.setattr(discover, "_ocr_frames", lambda *_a, **_k: frames)
    monkeypatch.setattr(discover, "_add_pictures", lambda fs, *_a, **_k: fs)
    monkeypatch.setattr(discover, "notice_proposals", spy)
    # the clustering is not under test: nothing static (a line fixed in place would be)
    maps = {"static": np.zeros((discover.GH, discover.GW), bool), "grid": discover.GRID}
    monkeypatch.setattr(discover, "cluster_regions", lambda *_a, **_k: ([], maps))
    with pytest.raises(_Stop):
        discover.discover_regions(
            [], Path("unused"), "zonewar", **({} if covered is None else {"covered": covered})
        )
    return seen[0]


def _notice_at(
    pic: Picture | None, x: int, h: int = 16, src: str = "rec.mp4"
) -> list[dict[str, Any]]:
    """A 60 px wide, ``h`` px tall changing notice line whose centre is at reference x."""
    out = []
    for b in range(6):
        for k in range(3):
            text = f"Relay {'ABCDEF'[b]}{'mnopqr'[b]} reached"
            f = text_frame(src, b, k, [box(text, x - 30, 450, 60, h)])
            out.append(f | ({"picture": pic.key()} if pic else {}))
    return out


@pytest.mark.parametrize("own", [False, True])
def test_discovery_covers_what_the_reader_reads_on_the_picture(monkeypatch, own):
    """The big-text check discovery counts as covered is the one the reader places on the
    frame's picture: text at the side of a tall picture, outside it, is a notice; inside it
    is not (own: a preset's check comes from HudPreset.all_regions(), unplaced; discovery
    hands it on unplaced and notice_proposals places it per frame)."""
    covered = (bigtext_region(),) if own else None
    cover, side = _covered_by_discovery(monkeypatch, _notice_at(LETTERBOX, 700), covered)
    assert [(r.x, r.y, r.w, r.h) for r in cover if r.kind == "bigtext"] == [(300, 110, 1320, 700)]
    assert len(side) == 1  # centre 700: in the fixed rectangle, left of the placed one
    _, middle = _covered_by_discovery(monkeypatch, _notice_at(LETTERBOX, 960), covered)
    assert middle == []


@pytest.mark.parametrize("own", [False, True])
def test_discovery_covers_a_16_9_source_as_before(monkeypatch, own):
    covered = (bigtext_region(),) if own else None
    cover, side = _covered_by_discovery(monkeypatch, _notice_at(None, 700, 40), covered)
    assert [(r.x, r.y, r.w, r.h) for r in cover] == [(300, 110, 1320, 700)]
    assert side == []  # centre 700 is inside the fixed rectangle


def test_a_16_9_source_among_letterboxed_ones_keeps_the_fixed_rectangle(monkeypatch):
    """The reader places the check on each source's own picture: the 16:9 source's line (40 px,
    centre 700, in the fixed rectangle, left of the one placed on the others) is read as big
    text there, so it is no notice, though most frames are letterboxed."""
    frames = [
        *_notice_at(LETTERBOX, 960, src="a.mp4"),
        *_notice_at(LETTERBOX, 960, src="b.mp4"),
        *_notice_at(None, 700, 40, src="wide.mp4"),
    ]
    _, found = _covered_by_discovery(monkeypatch, frames, None)
    assert found == []
