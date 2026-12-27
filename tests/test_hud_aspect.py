"""HUD regions on footage that is not 16:9 (#1085 A138, #1265): the frame fits centred inside
the 1920x1080 reference at one scale (``regions.ref_map``), so ``regions.scaled`` reads a stored
box at the pixels it was found at and a 16:9 frame maps as before."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from cutpoint import paths
from cutpoint.events import (
    discover,
    feed_labels,
    hud_map,
    killfeed,
    ocr_engine,
    ocr_raw,
    picture,
    regions,
)
from cutpoint.events.common import Source
from cutpoint.events.ocr_read import READ_GEOMETRY_VERSION
from cutpoint.events.regions import Region

SIZES = [(3440, 1440), (1440, 1080), (1080, 1920), (1920, 1080)]  # 21:9, 4:3, 9:16, 16:9
OTHER = [(2560, 1080), (1440, 1080), (1080, 1920), (1920, 1050)]  # 21:9, 4:3, 9:16, 2.9% off


def _engine(box: list[tuple[int, int]]):
    class Engine:
        def __init__(self, **_kwargs):
            pass

        def __call__(self, img, min_score):
            return [(box, "KIP ELIMINATED ALDER", 0.9)]

    return Engine


def _src(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(name="a.mp4", path=tmp_path / "a.mp4", io_path=tmp_path / "a.mp4")


@pytest.mark.parametrize(("w", "h"), SIZES)
def test_discovered_box_reads_back_at_its_pixel_row(tmp_path, monkeypatch, w, h):
    # a box on the bottom edge of the frame
    x0, y0, x1, y1 = int(w * 0.70), int(h * 0.92), int(w * 0.95), int(h * 0.97)
    box = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    monkeypatch.setattr(discover, "_burst_frames", lambda *_a: [np.zeros((h, w, 3), np.uint8)] * 4)
    monkeypatch.setattr(ocr_engine, "OcrEngine", _engine(box))
    frames = discover._ocr_frames(
        [(_src(tmp_path), 0.0)], discover.DiscoverParams(), tmp_path / "f", tmp_path / "o.jsonl"
    )
    b = frames[0]["boxes"][0]
    r = Region("r", b["x0"], b["y0"], b["x1"] - b["x0"], b["y1"] - b["y0"], "feed")
    sx, sy, sw, sh = regions.scaled(r, w, h)
    assert abs(sx - x0) <= 4 and abs(sy - y0) <= 4
    assert abs(sw - (x1 - x0)) <= 6 and abs(sh - (y1 - y0)) <= 6
    assert b["y1"] <= discover.REF_H  # not clamped away on 4:3


@pytest.mark.parametrize(("w", "h"), SIZES)
def test_a_vision_box_lands_on_the_frame_row(w, h):
    # a box on the bottom 8% of the frame, on the 0-1000 scale of the image
    x, y, bw, bh = hud_map.to_ref([700, 900, 950, 980], (w, h))
    r = Region("r", x, y, bw, bh, "feed")
    sx, sy, _sw, sh = regions.scaled(r, w, h)
    assert abs(sy - 0.9 * h) <= 4 and abs(sh - 0.08 * h) <= 6
    assert abs(sx - 0.7 * w) <= 4


@pytest.mark.parametrize(("w", "h"), SIZES)
def test_the_label_crop_cuts_the_proposal_rows(w, h):
    img = np.zeros((h, w, 3), np.uint8)
    top = int(h * 0.9)
    img[top : int(h * 0.97), int(w * 0.7) : int(w * 0.95)] = 255
    # the proposal in reference pixels: the same band
    x, y, bw, bh = hud_map.to_ref([w * 0.7, h * 0.9, w * 0.95, h * 0.97], (w, h), pixels=True)
    p = {"x": x, "y": y, "w": bw, "h": bh}
    jpg = feed_labels.crop_jpeg(img, p)
    assert jpg is not None
    crop = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert crop.mean() > 100  # mostly the bright band, not the rows above it


def _preset(path: Path, res, mapping=None) -> None:
    disc: dict = {"source_resolution": res}
    if mapping:
        disc["mapping"] = mapping
    path.write_text(
        json.dumps(
            {
                "game": "gx",
                "source": "discovered",
                "regions": [{"name": "feed", "x": 1, "y": 2, "w": 300, "h": 100, "kind": "feed"}],
                "discovery": disc,
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("res", "mapping", "kept"),
    [
        ([3440, 1440], None, False),  # made with the width factor: discovered again
        ([1440, 1080], None, False),
        ([3440, 1440], 2, False),  # x and y scaled apart (#1265): discovered again
        ([1080, 1920], 2, False),
        ([3440, 1440], regions.REF_VERSION, True),
        ([1920, 1080], None, True),  # 16:9 was never wrong
        ([1920, 1080], 2, True),
        ([1366, 768], None, True),
        (None, None, True),
    ],
)
def test_old_discovered_presets_of_other_aspects_are_not_loaded(
    tmp_path, monkeypatch, res, mapping, kept
):
    monkeypatch.setattr(regions.paths, "presets_dir", lambda: tmp_path)
    _preset(tmp_path / "gx.json", res, mapping)
    assert (regions.load_preset("gx") is not None) is kept


@pytest.mark.parametrize(("w", "h", "again"), [(3440, 1440, True), (1920, 1080, False)])
def test_cached_frames_without_a_version_are_read_again_only_when_not_16x9(
    tmp_path, monkeypatch, w, h, again
):
    reads = []

    class Engine:
        def __init__(self, **_kwargs):
            pass

        def __call__(self, img, min_score):
            reads.append(1)
            return []

    monkeypatch.setattr(discover, "_burst_frames", lambda *_a: [np.zeros((h, w, 3), np.uint8)] * 4)
    monkeypatch.setattr(ocr_engine, "OcrEngine", Engine)
    bursts = [(_src(tmp_path), 0.0)]
    args = (discover.DiscoverParams(), tmp_path / "f", tmp_path / "o.jsonl")
    first = discover._ocr_frames(bursts, *args)
    assert all(f["ref_v"] == discover.REF_VERSION for f in first)
    old = [{k: v for k, v in f.items() if k != "ref_v"} for f in first]  # an older cache
    (tmp_path / "o.jsonl").write_text("".join(json.dumps(r) + "\n" for r in old), encoding="utf-8")
    reads.clear()
    redone = discover._ocr_frames(bursts, *args)
    assert bool(reads) is again
    # a frame read again carries the version; a kept 16:9 record is as it was
    assert all(("ref_v" in f) is again for f in redone)
    saved = discover.read_ocr_samples(args[2])
    assert all(("ref_v" in r) is again for r in saved)
    assert all(r["ref_v"] == discover.REF_VERSION for r in saved if again)


def test_a_stale_project_preset_does_not_hide_a_fresh_user_preset(tmp_path, monkeypatch):
    user = tmp_path / "user"
    user.mkdir()
    monkeypatch.setattr(regions.paths, "presets_dir", lambda: user)
    project = tmp_path / "proj"
    (project / "hud_presets").mkdir(parents=True)
    _preset(project / "hud_presets" / "gx.json", [3440, 1440])
    _preset(user / "gx.json", [3440, 1440], mapping=regions.REF_VERSION)
    got = regions.load_preset("gx", project)
    assert got is not None and got.path == user / "gx.json"


def _map_frames(tmp_path: Path, size: tuple[int, int]):
    from test_hud_map import FEED_BOX, _feed_rows, _frames, _reply  # noqa: PLC0415

    frames = _frames(4, 2, lambda _b, n: _feed_rows(n))
    folder = tmp_path / "frames"
    folder.mkdir(exist_ok=True)
    for f in frames:
        cv2.imwrite(str(folder / f["frame"]), np.full((size[1], size[0], 3), 40, np.uint8))
    asked: list[int] = []

    def ask(*_a):
        asked.append(1)
        return _reply(FEED_BOX)

    return frames, folder, ask, asked


@pytest.mark.parametrize(("size", "again"), [((3440, 1440), True), ((1920, 1080), False)])
def test_cached_vision_boxes_without_a_version_are_asked_again_only_when_not_16x9(
    tmp_path, size, again
):
    frames, folder, ask, asked = _map_frames(tmp_path, size)
    hud_map.map_hud([], frames, folder, ask, "m")
    path = tmp_path / "hud_map.json"
    store = json.loads(path.read_text(encoding="utf-8"))
    assert all(v["ref_v"] == discover.REF_VERSION for v in store.values())
    for v in store.values():  # an older cache
        v.pop("ref_v")
    path.write_text(json.dumps(store), encoding="utf-8")
    asked.clear()
    hud_map.map_hud([], frames, folder, ask, "m")
    assert bool(asked) is again


def test_a_rediscovered_stale_preset_keeps_what_the_user_set(home, monkeypatch):
    from test_hud_map import _top_up  # noqa: PLC0415

    folder = paths.presets_dir()
    folder.mkdir(parents=True, exist_ok=True)
    old = {
        "game": "zonewar",
        "source": "discovered",
        "player_tags": ["Kip"],
        "banner_phrases": ["VICTORY"],
        "match": ["zone"],
        "title": "Zone War",
        "bigtext": False,
        "feed": {"newest": "top"},
        "regions": [{"name": "feed", "x": 1, "y": 2, "w": 300, "h": 100, "kind": "feed"}],
        "discovery": {"source_resolution": [3440, 1440]},
    }
    (folder / "zonewar.json").write_text(json.dumps(old), encoding="utf-8")
    stats, ran, _ = _top_up(home, monkeypatch, None, None)
    assert stats["zonewar"]["installed"] is True and len(ran) == 1
    backup = folder / "zonewar.json.mapping1"
    assert json.loads(backup.read_text(encoding="utf-8")) == old
    new = json.loads((folder / "zonewar.json").read_text(encoding="utf-8"))
    assert new["player_tags"] == ["Kip"] and new["match"] == ["zone"]
    assert new["banner_phrases"] == ["VICTORY"] and new["title"] == "Zone War"
    assert new["bigtext"] is False and new["feed"] == {"newest": "top"}


def test_a_rediscovered_stale_preset_keeps_an_earlier_backup(home, monkeypatch):
    from test_hud_map import _top_up  # noqa: PLC0415

    folder = paths.presets_dir()
    folder.mkdir(parents=True, exist_ok=True)
    old = {
        "game": "zonewar",
        "source": "discovered",
        "regions": [{"name": "feed", "x": 1, "y": 2, "w": 300, "h": 100, "kind": "feed"}],
        "discovery": {"source_resolution": [3440, 1440], "mapping": 2},
    }
    (folder / "zonewar.json").write_text(json.dumps(old), encoding="utf-8")
    (folder / "zonewar.json.mapping1").write_text("earlier", encoding="utf-8")
    stats, _, _ = _top_up(home, monkeypatch, None, None)
    assert stats["zonewar"]["installed"] is True
    assert (folder / "zonewar.json.mapping1").read_text(encoding="utf-8") == "earlier"
    backup = folder / "zonewar.json.mapping2"
    assert json.loads(backup.read_text(encoding="utf-8")) == old


def test_a_rediscovered_stale_preset_drops_the_old_row_notices(home, monkeypatch):
    """``row_notices`` is what discovery found, not the user: a new discovery that finds no
    icon feed clears it (the user's ``newest`` stays)."""
    from test_hud_map import _top_up  # noqa: PLC0415

    folder = paths.presets_dir()
    folder.mkdir(parents=True, exist_ok=True)
    old = {
        "game": "zonewar",
        "source": "discovered",
        "feed": {"newest": "top", "row_notices": True},
        "regions": [{"name": "feed", "x": 1, "y": 2, "w": 300, "h": 100, "kind": "feed"}],
        "discovery": {"source_resolution": [3440, 1440]},
    }
    (folder / "zonewar.json").write_text(json.dumps(old), encoding="utf-8")
    stats, _, _ = _top_up(home, monkeypatch, None, None)
    assert stats["zonewar"]["installed"] is True
    new = json.loads((folder / "zonewar.json").read_text(encoding="utf-8"))
    assert new["feed"] == {"newest": "top"}


def test_discovery_writes_the_mapping_version(tmp_path, monkeypatch):
    from test_hud_map import _discover  # noqa: PLC0415

    assert _discover(tmp_path, monkeypatch)["discovery"]["mapping"] == discover.REF_VERSION


# --------------------------------------------------------------------------- one scale (#1265)


def _old_scaled(r: Region, w: int, h: int) -> tuple[int, int, int, int]:
    """``regions.scaled`` before #1265: x and y scaled apart."""
    sx, sy = w / 1920, h / 1080
    x, y = int(r.x * sx) // 2 * 2, int(r.y * sy) // 2 * 2
    return x, y, min(int(r.w * sx) // 2 * 2, w - x), min(int(r.h * sy) // 2 * 2, h - y)


def test_16x9_regions_and_scales_are_unchanged():
    rng = np.random.default_rng(1265)
    # 16:9, and within 2% of it (1366x768, 854x480): x and y scale apart as before
    for w, h in ((1920, 1080), (1280, 720), (2560, 1440), (3840, 2160), (1366, 768), (854, 480)):
        m = regions.ref_map(w, h)
        assert (m.to_px_x, m.to_px_y, m.to_ref_x, m.to_ref_y) == (
            w / 1920,
            h / 1080,
            1920 / w,
            1080 / h,
        )
        assert (m.ox, m.oy) == (0.0, 0.0)
        for _ in range(200):
            x, y = int(rng.integers(0, 1900)), int(rng.integers(0, 1060))
            r = Region(
                "r", x, y, int(rng.integers(1, 1920 - x)), int(rng.integers(1, 1080 - y)), "feed"
            )
            assert regions.scaled(r, w, h) == _old_scaled(r, w, h)


@pytest.mark.parametrize(("w", "h"), OTHER)
def test_the_frame_fits_centred_at_one_scale(w, h):
    m = regions.ref_map(w, h)
    s = min(1920 / w, 1080 / h)
    assert m.to_ref_x == m.to_ref_y == pytest.approx(s)
    # the frame's corners: centred in the reference, touching two of its edges
    x0, y0, x1, y1 = m.ref_x(0), m.ref_y(0), m.ref_x(w), m.ref_y(h)
    assert x0 == pytest.approx(1920 - x1) and y0 == pytest.approx(1080 - y1)
    assert min(x0, y0) == 0
    assert x1 - x0 == pytest.approx(w * s) and y1 - y0 == pytest.approx(h * s)
    # a square region is a square in the frame (x and y no longer scale apart)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    _, _, fw, fh = regions.scaled(
        Region("sq", round(cx) - 50, round(cy) - 50, 100, 100, "feed"), w, h
    )
    assert abs(fw - fh) <= 2 and fw == pytest.approx(100 / s, abs=2)


@pytest.mark.parametrize(("w", "h"), OTHER)
def test_a_region_in_a_band_has_no_pixels_and_is_skipped(w, h, caplog):
    m = regions.ref_map(w, h)
    # a region wholly in the band left or above the frame (where a 16:9 HUD edge would be)
    band = Region(
        "band",
        0,
        0,
        max(2, int(m.ox) - 2) if m.ox else 400,
        max(2, int(m.oy) - 2) if m.oy else 400,
        "feed",
    )
    inside = Region("in", round(m.ref_x(w * 0.4)), round(m.ref_y(h * 0.4)), 60, 30, "feed")
    _, _, bw, bh = regions.scaled(band, w, h)
    assert bw <= 0 or bh <= 0
    assert killfeed.readable_regions((band, inside), w, h, "a.mp4") == (inside,)


def test_a_16x9_picture_letterboxed_in_a_vertical_frame_is_read_where_it_is(tmp_path, monkeypatch):
    """A landscape game in a 9:16 frame: the picture is read at its smaller reference size, and
    a feed box found on it reads back on the picture, its shape kept."""
    w, h, top = 1080, 1920, 656  # a 1080x608 picture in the middle of the frame
    x0, y0, x1, y1 = 760, top + 40, 1060, top + 160  # a feed at the picture's top right
    box = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    monkeypatch.setattr(discover, "_burst_frames", lambda *_a: [np.zeros((h, w, 3), np.uint8)] * 4)
    monkeypatch.setattr(ocr_engine, "OcrEngine", _engine(box))
    frames = discover._ocr_frames(
        [(_src(tmp_path), 0.0)], discover.DiscoverParams(), tmp_path / "f", tmp_path / "o.jsonl"
    )
    b = frames[0]["boxes"][0]
    bw, bh = b["x1"] - b["x0"], b["y1"] - b["y0"]
    assert bw / bh == pytest.approx((x1 - x0) / (y1 - y0), rel=0.05)  # not stretched
    assert bw == pytest.approx((x1 - x0) * 1080 / 1920, abs=2)  # the picture's shrunk size
    assert 656 <= b["x0"] < b["x1"] <= 1264 and 369 <= b["y0"] < b["y1"] <= 711
    # the vision model's box of the same feed lands on the same reference box
    vx, vy, vw, vh = hud_map.to_ref([x0, y0, x1, y1], (w, h), pixels=True)
    assert abs(vx - b["x0"]) <= 1 and abs(vy - b["y0"]) <= 1
    assert abs(vw - bw) <= 1 and abs(vh - bh) <= 1
    sx, sy, sw, sh = regions.scaled(Region("feed", b["x0"], b["y0"], bw, bh, "feed"), w, h)
    assert abs(sx - x0) <= 4 and abs(sy - y0) <= 4
    assert abs(sw - (x1 - x0)) <= 6 and abs(sh - (y1 - y0)) <= 6


def _raw_meta(cdir: Path, key: dict, size: tuple[int, int]) -> None:
    store = ocr_raw.RawStore(cdir, key)
    store.start(0, {"width": size[0], "height": size[1], "duration": 10.0})


@pytest.mark.parametrize(
    ("size", "mapped"),
    [((1920, 1080), False), ((1280, 720), False), ((1366, 768), False), ((854, 480), False)]
    + [((1920, 1050), True)]  # just over 2% from 16:9
    + [(s, True) for s in OTHER],
)
def test_the_raw_ocr_key_has_the_mapping_only_when_not_16x9(tmp_path, monkeypatch, size, mapped):
    key = ocr_raw.raw_key(3.0, [], "bottom", 0.5, [])
    src = SimpleNamespace(cdir=tmp_path, io_path=tmp_path / "a.mp4")
    probed = SimpleNamespace(width=size[0], height=size[1])
    monkeypatch.setattr(killfeed, "probe", lambda _p: probed)
    lit = [np.full((size[1] // 4, size[0] // 4, 3), 100 + 10 * k, np.uint8) for k in range(4)]
    monkeypatch.setattr(picture, "_decoded", lambda _s: lit)  # no black bars
    got = killfeed._raw_store(src, key, can_read=True)  # nothing read yet: the probe
    whole = {
        "mapping": regions.REF_VERSION,
        "geometry": READ_GEOMETRY_VERSION,
        "picture": picture.frame_picture(*size).key(),
    }
    assert got.key == (key | whole if mapped else key)
    # a read made before: a 16:9 one is kept, another is read again under the new key
    _raw_meta(tmp_path, key, size)
    monkeypatch.setattr(killfeed, "probe", lambda _p: pytest.fail("probed"))
    again = killfeed._raw_store(src, key, can_read=False)
    assert again.key == got.key
    assert (again.meta() is None) is mapped


class _Stop(BaseException):
    """Ends a read at its first decode."""


def _killfeed_read(tmp_path, monkeypatch, probed: SimpleNamespace, rot: int) -> tuple[tuple, dict]:
    """The crop rectangle the OCR read decodes and its raw cache key, for a source probed as
    ``probed`` whose display rotation is ``rot``."""
    seen: dict = {}
    preset = regions.preset_from_dict({"game": "g", "bigtext": False, "regions": []})
    feed = Region("feed", 800, 300, 300, 300, "feed")
    monkeypatch.setattr(killfeed, "game_key_for_path", lambda *_a, **_k: "g")
    monkeypatch.setattr(killfeed, "load_preset", lambda *_a, **_k: preset)
    monkeypatch.setattr(regions.HudPreset, "all_regions", lambda self, picture=None: (feed,))
    monkeypatch.setattr(killfeed, "probe", lambda _p: probed)
    monkeypatch.setattr("cutpoint.ffmpeg_utils.display_rotation", lambda _p: rot)
    real = killfeed._raw_store

    def raw_store(*a, **k):
        seen["key"] = (store := real(*a, **k)).key
        return store

    def iter_frames(path, fps, rect, *a, **k):
        seen["rect"] = rect
        raise _Stop

    monkeypatch.setattr(killfeed, "_raw_store", raw_store)
    monkeypatch.setattr(killfeed, "iter_frames", iter_frames)
    src = Source(tmp_path / "clip.mp4", 5.0, tmp_path / f"c{rot}{probed.width}", [])
    with pytest.raises(_Stop):
        killfeed.detect_ocr_events(src, killfeed.OcrParams(), object())
    return seen["rect"], seen["key"]


def test_a_rotated_portrait_source_reads_its_hud_on_the_upright_frame(tmp_path, monkeypatch):
    """Coded 1920x1080 with a rotation of 90, shown 1080x1920 (#1265, #1032): the regions land
    where they do on an upright portrait file, not on the stored landscape frame."""
    turned = SimpleNamespace(
        width=1080, height=1920, duration=5.0, rotation=90, stored_width=1920, stored_height=1080
    )
    upright = SimpleNamespace(width=1080, height=1920, duration=5.0, rotation=0)
    landscape = SimpleNamespace(width=1920, height=1080, duration=5.0, rotation=0)
    rect, key = _killfeed_read(tmp_path, monkeypatch, turned, 90)
    plain, plain_key = _killfeed_read(tmp_path, monkeypatch, upright, 0)
    flat, flat_key = _killfeed_read(tmp_path, monkeypatch, landscape, 0)
    assert rect == plain != flat
    assert rect == regions.scaled(Region("feed", 800, 300, 300, 300, "feed"), 1080, 1920)
    assert key["mapping"] == plain_key["mapping"] == regions.REF_VERSION
    assert "mapping" not in flat_key
    assert key["rot"] == 90 and "rot" not in plain_key and "rot" not in flat_key
