"""Det-gate scales of big text on sources below 1080p and on pictures inside black bars
(#1570): the effective scale, the gate and re-detect that use it, and the raw read keys.
Fake OCR engine, synthetic frames and regions, no footage."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from cutpoint.events import killfeed, menu_rules, ocr_raw, picture
from cutpoint.events.common import Source
from cutpoint.events.killfeed import OcrParams
from cutpoint.events.ocr_read import DET_SCALE_BAND, OcrReader, effective_det_scale
from cutpoint.events.regions import preset_from_dict, scaled

BIG, NOTICE = 0.35, 0.6  # det scales of the big text check and of a notice region
LB_SIZE, LB_TOP, LB_H = (1080, 1920), 656, 608  # a 9:16 frame with a 608 px picture
LB_SCALE = 0.566  # frame px per reference px of its text (the picture's)


# --------------------------------------------------------------------------- the scale


@pytest.mark.parametrize("scale", [1.0, 1078 / 1080, 1.5, 2.0])
def test_a_1080p_source_keeps_its_own_det_scale(scale):
    """1080p and above, and a source a hair below it (inside the dead band), keep the very
    same float, so their key and gate are those of before #1570."""
    for det in (BIG, NOTICE):
        got = effective_det_scale(det, scale)
        assert got is det
        assert repr(got) == repr(det)


@pytest.mark.parametrize(
    ("scale", "big", "notice"),
    [
        (720 / 1080, 0.525, 0.9),
        (608 / 1080, 0.622, 1.0),
        (480 / 1080, 0.7875, 1.0),
        (LB_SCALE, 0.618, 1.0),
    ],
)
def test_smaller_text_gets_a_larger_det_scale(scale, big, notice):
    assert effective_det_scale(BIG, scale) == pytest.approx(big, abs=1e-3)
    assert effective_det_scale(NOTICE, scale) == pytest.approx(notice, abs=1e-3)


@pytest.mark.parametrize("scale", [0.1, 0.3, 480 / 1080, 0.9])
def test_the_det_scale_is_never_more_than_one(scale):
    for det in (0.1, BIG, NOTICE, 0.99):
        assert effective_det_scale(det, scale) <= 1.0


@pytest.mark.parametrize("scale", [0.3, 0.5, 720 / 1080, 1.0, 2.0])
def test_a_region_that_does_not_shrink_is_untouched(scale):
    assert effective_det_scale(1.0, scale) == 1.0
    assert effective_det_scale(1.25, scale) == 1.25


def test_the_dead_band_edge():
    inside = 1 / (1 + DET_SCALE_BAND * 0.9)
    outside = 1 / (1 + DET_SCALE_BAND * 1.5)
    assert effective_det_scale(BIG, inside) == BIG
    assert effective_det_scale(BIG, outside) > BIG


# --------------------------------------------------------------------------- the reader


class _Engine:
    """An OCR engine whose detection always finds one tall box; records each ``detect``
    scale."""

    def __init__(self) -> None:
        self.scales: list[float] = []

    def detect(self, crop: np.ndarray, scale: float = 1.0) -> list[list[list[float]]]:
        self.scales.append(scale)
        return [[[10.0, 10.0], [300.0, 10.0], [300.0, 110.0], [10.0, 110.0]]]

    def read_rows(self, crop, rows, min_score, pad=6.0) -> list[tuple[list, str, float]]:
        return [([[10, 10], [300, 10], [300, 110], [10, 110]], "Hold", 0.95)]

    def __call__(self, crop: np.ndarray, min_score: float) -> list:
        return []


def _region(det_scale: float, kind: str) -> dict[str, Any]:
    return {
        "name": kind, "x": 320, "y": 160, "w": 960, "h": 600, "kind": kind,
        "gate": "det", "det_scale": det_scale, "min_text_h": 36,
    }  # fmt: skip


def _read(size: tuple[int, int], det_scale: float, kind: str):
    """The detect scales of the first read of a det-gated region on a ``size`` frame."""
    regions = preset_from_dict(
        {"game": "zonewar", "regions": [_region(det_scale, kind)], "bigtext": False}
    ).all_regions()
    rects = {r.name: scaled(r, *size) for r in regions}
    union = menu_rules._union(list(rects.values()))
    engine: Any = _Engine()
    scale = size[1] / 1080
    reader = OcrReader(
        regions, rects, union, engine, OcrParams(game="zonewar"), scale, "bottom", size
    )
    crop = np.full((union[3], union[2], 3), 100, np.uint8)
    reader.read(0, 0.0, crop)
    return reader, engine.scales


@pytest.mark.parametrize(
    ("size", "kind", "det", "gate", "redetect"),
    [
        ((1920, 1080), "bigtext", BIG, BIG, True),
        ((1920, 1080), "notice", NOTICE, NOTICE, True),
        ((1280, 720), "bigtext", BIG, 0.525, True),
        ((1280, 720), "notice", NOTICE, 0.9, True),  # still under 1: the re-detect runs
        ((854, 480), "bigtext", BIG, 0.7875, True),
        ((854, 480), "notice", NOTICE, 1.0, False),  # gate at full size: no second call
    ],
)
def test_the_gate_and_the_redetect_follow_the_effective_scale(size, kind, det, gate, redetect):
    reader, scales = _read(size, det, kind)
    assert reader.det[kind] == pytest.approx(gate, abs=1e-3)
    assert scales[0] == pytest.approx(gate, abs=1e-3)
    if redetect:
        assert len(scales) == 2 and scales[1] == 1.0
    else:
        assert scales == [1.0]  # the gate's call only


def test_a_1080p_reader_detects_at_the_scales_of_before():
    for kind, det in (("bigtext", BIG), ("notice", NOTICE)):
        reader, scales = _read((1920, 1080), det, kind)
        assert reader.det[kind] is det
        assert scales == [det, 1.0]


def test_a_picture_inside_black_bars_gates_at_its_text_size():
    """A 9:16 frame: the frame's scale is above 1, the picture's text is smaller."""
    size = LB_SIZE
    regions = preset_from_dict(
        {"game": "zonewar", "regions": [_region(BIG, "bigtext")], "bigtext": False}
    ).all_regions()
    rects = {r.name: scaled(r, *size) for r in regions}
    union = menu_rules._union(list(rects.values()))
    engine: Any = _Engine()
    frame_scale = size[1] / 1080
    reader = OcrReader(
        regions, rects, union, engine, OcrParams(game="zonewar"),
        frame_scale, "bottom", size, LB_SCALE / frame_scale,
    )  # fmt: skip
    reader.read(0, 0.0, np.full((union[3], union[2], 3), 100, np.uint8))
    assert engine.scales[0] == pytest.approx(0.618, abs=1e-3)
    assert engine.scales[1] == 1.0


# --------------------------------------------------------------------------- the raw key


def _key() -> dict[str, Any]:
    """The raw key of a read with a big text check (0.35) and a notice region (0.6)."""
    regions = preset_from_dict(
        {
            "game": "zonewar",
            "regions": [_region(NOTICE, "notice")],
            "bigtext": True,
        }
    ).all_regions()
    assert {r.name: r.det_scale for r in regions} == {"notice": NOTICE, "bigtext": BIG}
    return ocr_raw.raw_key(3.0, [r.key() for r in regions], "bottom", 0.5, [])


def _src(tmp_path: Path, name: str = "clip.mp4") -> Source:
    cdir = tmp_path / f"cache-{name}"
    cdir.mkdir(parents=True, exist_ok=True)
    return Source(tmp_path / name, 60.0, cdir, [])


def _probe(monkeypatch, size: tuple[int, int]) -> None:
    monkeypatch.setattr(
        killfeed, "probe", lambda _p: SimpleNamespace(width=size[0], height=size[1])
    )
    if size == LB_SIZE:
        monkeypatch.setattr(picture, "_decoded", lambda _s: _letterboxed())
    else:  # lit frames, no black bars
        lit = [np.full((size[1] // 4, size[0] // 4, 3), 90 + 20 * k, np.uint8) for k in range(6)]
        monkeypatch.setattr(picture, "_decoded", lambda _s: lit)


def _letterboxed(n: int = 6) -> list[np.ndarray]:
    rng = np.random.default_rng(1570)
    w, h = LB_SIZE
    out = []
    for _ in range(n):
        img = np.zeros((h, w, 3), np.uint8)
        img[LB_TOP : LB_TOP + LB_H] = rng.integers(40, 255, (LB_H, w, 3), np.uint8)
        out.append(img)
    return out


def _store(tmp_path, monkeypatch, size, name="clip.mp4", can_read=True):
    _probe(monkeypatch, size)
    return killfeed._raw_store(_src(tmp_path, name), _key(), can_read=can_read)


def test_a_1080p_key_is_the_key_of_before(tmp_path, monkeypatch):
    key = _key()
    for size in ((1920, 1080), (3840, 2160), (1078 * 16 // 9, 1078)):
        store = _store(tmp_path, monkeypatch, size, name=f"{size[0]}.mp4")
        assert store.key == key
        assert not {"det", "mapping", "geometry", "picture"} & set(store.key)


@pytest.mark.parametrize(
    ("size", "det"),
    [
        ((1280, 720), {"bigtext": 0.525, "notice": 0.9}),
        ((854, 480), {"bigtext": 0.7875, "notice": 1.0}),
    ],
)
def test_a_16x9_source_below_1080p_is_keyed_with_its_det_scales(tmp_path, monkeypatch, size, det):
    store = _store(tmp_path, monkeypatch, size)
    assert store.key == _key() | {"det": pytest.approx(det, abs=1e-3)}
    assert not {"mapping", "geometry", "picture"} & set(store.key)


def test_a_letterboxed_source_is_keyed_with_its_picture_and_det_scales(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch, LB_SIZE)
    got = store.key
    assert got["mapping"] == killfeed._MAPPED["mapping"]
    assert got["geometry"] == killfeed._MAPPED["geometry"]
    assert "picture" in got
    assert got["det"]["bigtext"] == pytest.approx(0.618, abs=0.01)
    assert got["det"]["notice"] == 1.0


def test_a_letterboxed_read_of_the_big_text_region_at_fixed_coordinates_is_not_reused(
    tmp_path, monkeypatch
):
    """#1949: a non-16:9 source's raw read made before the big-text region followed the picture
    (geometry 2) is read again; a 16:9 source's key is the same as before (the test above)."""
    src = _src(tmp_path)
    _probe(monkeypatch, LB_SIZE)
    got = killfeed._raw_store(src, _key(), can_read=True).key
    old = ocr_raw.RawStore(src.cdir, got | {"geometry": 2})
    old.start(0, {"width": LB_SIZE[0], "height": LB_SIZE[1], "duration": 5.0})
    old.finish({})
    assert (old.meta() or {}).get("complete")
    found = killfeed._raw_store(src, _key(), can_read=False)
    assert found.folder != old.folder
    assert not (found.meta() or {}).get("complete")


def test_a_16x9_read_is_reused_below_1080p(tmp_path, monkeypatch):
    """The key of a 16:9 source holds no geometry, so its existing read is found."""
    _probe(monkeypatch, (1280, 720))
    src = _src(tmp_path)
    key = killfeed._raw_store(src, _key(), can_read=True).key
    assert "geometry" not in key
    old = ocr_raw.RawStore(src.cdir, key)
    old.start(0, {"width": 1280, "height": 720, "duration": 5.0})
    old.finish({})
    found = killfeed._raw_store(src, _key(), can_read=False)
    assert found.folder == old.folder
    assert (found.meta() or {}).get("complete")


def test_sizes_have_their_own_raw_reads(tmp_path, monkeypatch):
    stores = [
        _store(tmp_path, monkeypatch, size, name=f"{size[0]}.mp4")
        for size in ((1920, 1080), (1280, 720), (854, 480), LB_SIZE)
    ]
    assert len({s.folder.name for s in stores}) == 4
    assert len({str(sorted(s.key.items(), key=str)) for s in stores}) == 4


def test_a_read_made_before_the_det_key_is_read_again_below_1080p(tmp_path, monkeypatch):
    """A 720p read keyed without ``det`` is not taken any more; a 1080p one is kept."""
    for size, kept in (((1920, 1080), True), ((1280, 720), False)):
        _probe(monkeypatch, size)
        src = _src(tmp_path, f"{size[0]}.mp4")
        old = ocr_raw.RawStore(src.cdir, _key())
        old.start(0, {"width": size[0], "height": size[1], "duration": 5.0})
        old.finish({})
        store = killfeed._raw_store(src, _key(), can_read=True)
        assert bool((store.meta() or {}).get("complete")) is kept


# --------------------------------------------------------------------------- offline replay


def _complete(store: ocr_raw.RawStore, size: tuple[int, int]) -> str:
    store.start(0, {"width": size[0], "height": size[1], "duration": 5.0})
    store.finish({})
    return store.folder.name


def _offline(monkeypatch) -> None:
    monkeypatch.setattr(killfeed, "probe", lambda _p: pytest.fail("probed"))
    monkeypatch.setattr(picture, "_decoded", lambda _s: pytest.fail("decoded"))


@pytest.mark.parametrize("size", [(1280, 720), (854, 480), LB_SIZE])
def test_a_replay_finds_the_read_made_with_det_scales(tmp_path, monkeypatch, size):
    _probe(monkeypatch, size)
    src = _src(tmp_path)
    made = _complete(killfeed._raw_store(src, _key(), can_read=True), size)
    _offline(monkeypatch)
    store = killfeed._raw_store(src, _key(), can_read=False)
    assert store.folder.name == made
    assert (store.meta() or {}).get("complete")
    assert "det" in store.key
    assert ("picture" in store.key) is (size == LB_SIZE)


def test_a_replay_takes_no_read_of_other_settings(tmp_path, monkeypatch):
    src = _src(tmp_path)
    other = ocr_raw.raw_key(2.0, [], "bottom", 0.5, [])
    _complete(ocr_raw.RawStore(src.cdir, other | {"det": {"bigtext": 0.5}}), (1280, 720))
    _offline(monkeypatch)
    store = killfeed._raw_store(src, _key(), can_read=False)
    assert store.meta() is None


def test_latest_complete_ignores_the_given_entries(tmp_path):
    key = _key() | killfeed._MAPPED
    made = _complete(
        ocr_raw.RawStore(tmp_path, key | {"picture": [1, 2, 3, 4], "det": {"bigtext": 0.6}}),
        LB_SIZE,
    )
    assert ocr_raw.latest_complete(tmp_path, key, "picture") is None
    found = ocr_raw.latest_complete(tmp_path, key, "picture", ("det",))
    assert found is not None and found.folder.name == made
    # an entry that is not given still has to match
    assert ocr_raw.latest_complete(tmp_path, key | {"engine": "x"}, "picture", ("det",)) is None


# --------------------------------------------------------------------------- a cached picture


def _letterboxed_reads(tmp_path, monkeypatch):
    """A letterboxed source with its picture cached, an old read (keyed with the mapping and
    picture, no ``det``) and a new one (with ``det``), both complete. Returns both folders."""
    _probe(monkeypatch, LB_SIZE)
    src = _src(tmp_path)
    new = killfeed._raw_store(src, _key(), can_read=True)  # finds and caches the picture
    pic = picture.cached_picture(src)
    assert pic is not None and "det" in new.key
    old_key = _key() | killfeed._MAPPED | {"picture": pic.key()}
    old = _complete(ocr_raw.RawStore(src.cdir, old_key), LB_SIZE)
    made = _complete(new, LB_SIZE)
    assert old != made
    return src, old, made


@pytest.mark.parametrize("can_read", [False, True])
def test_a_cached_picture_takes_the_read_made_with_det_scales(tmp_path, monkeypatch, can_read):
    src, old, made = _letterboxed_reads(tmp_path, monkeypatch)
    _offline(monkeypatch)
    store = killfeed._raw_store(src, _key(), can_read=can_read)
    assert store.folder.name == made != old
    assert "det" in store.key


def test_a_cached_picture_replays_a_read_made_before_the_det_key(tmp_path, monkeypatch):
    _probe(monkeypatch, LB_SIZE)
    src = _src(tmp_path)
    killfeed._raw_store(src, _key(), can_read=True)  # caches the picture
    pic = picture.cached_picture(src)
    assert pic is not None
    old = _complete(
        ocr_raw.RawStore(src.cdir, _key() | killfeed._MAPPED | {"picture": pic.key()}), LB_SIZE
    )
    _offline(monkeypatch)
    store = killfeed._raw_store(src, _key(), can_read=False)
    assert store.folder.name == old
    assert (store.meta() or {}).get("complete")
    assert "det" not in store.key


@pytest.mark.parametrize("can_read", [False, True])
def test_a_cached_picture_with_a_mapped_read_probes_nothing(tmp_path, monkeypatch, can_read):
    src, _old, _made = _letterboxed_reads(tmp_path, monkeypatch)

    def _no_probe(_path):
        raise AssertionError("probe called")

    monkeypatch.setattr(killfeed, "probe", _no_probe)
    killfeed._raw_store(src, _key(), can_read=can_read)


def _only_det_reads(tmp_path, monkeypatch):
    """A letterboxed source with its picture cached and one complete read, made with the
    det scales now (keyed under ``det``, no read without it), plus a more recently used
    complete read under another picture. Returns the source and the first read's folder."""
    _probe(monkeypatch, LB_SIZE)
    src = _src(tmp_path)
    new = killfeed._raw_store(src, _key(), can_read=True)  # finds and caches the picture
    assert picture.cached_picture(src) is not None and "det" in new.key
    made = _complete(new, LB_SIZE)
    other_key = _key() | killfeed._MAPPED | {"picture": [0, 0, 10, 10], "det": {"bigtext": 1.0}}
    other = ocr_raw.RawStore(src.cdir, other_key)
    _complete(other, LB_SIZE)
    os.utime(other.meta_path, (time.time() + 100, time.time() + 100))
    assert other.folder.name != made
    return src, made


def test_a_det_only_read_of_the_cached_picture_is_found_without_reading(tmp_path, monkeypatch):
    src, made = _only_det_reads(tmp_path, monkeypatch)
    _offline(monkeypatch)
    store = killfeed._raw_store(src, _key(), can_read=False)
    assert store.folder.name == made
    assert "det" in store.key and store.key.get("picture") != [0, 0, 10, 10]


def test_a_reading_run_probes_nothing_for_a_det_only_read(tmp_path, monkeypatch):
    src, made = _only_det_reads(tmp_path, monkeypatch)

    def _no_probe(_path):
        raise AssertionError("probe called")

    monkeypatch.setattr(killfeed, "probe", _no_probe)
    store = killfeed._raw_store(src, _key(), can_read=True)
    assert store.folder.name == made


# --------------------------------------------------------------------------- 1080p and above


@pytest.mark.parametrize("size", [(2560, 1080), (1920, 1200), (1080, 1920)])
def test_a_non_16x9_frame_at_1080p_keeps_the_key_of_main(tmp_path, monkeypatch, size):
    """21:9, 16:10 and an unbarred 9:16: keyed with the mapping and the picture, no ``det``."""
    _probe(monkeypatch, size)
    lit = [np.full((size[1] // 4, size[0] // 4, 3), 90 + 20 * k, np.uint8) for k in range(6)]
    monkeypatch.setattr(picture, "_decoded", lambda _s: lit)  # no black bars, even at 9:16
    store = killfeed._raw_store(_src(tmp_path), _key(), can_read=True)
    pic = picture.source_picture(_src(tmp_path, "other.mp4"), size)
    assert "det" not in store.key
    assert store.key == _key() | killfeed._MAPPED | {"picture": pic.key()}


# --------------------------------------------------------------------------- the old-read fallback

REPLAY_LOG = "replaying the read made before the detection scale changed"


def _replays(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if REPLAY_LOG in r.getMessage()]


def _old_read(tmp_path, monkeypatch, size=(1280, 720), name="clip.mp4"):
    """A source with only a complete read keyed without ``det`` (made before #1570)."""
    _probe(monkeypatch, size)
    src = _src(tmp_path, name)
    plain = ocr_raw.RawStore(src.cdir, _key())
    _complete(plain, size)
    return src, plain


def test_a_replay_takes_the_read_made_before_the_det_key(tmp_path, monkeypatch, caplog):
    src, plain = _old_read(tmp_path, monkeypatch)
    _offline(monkeypatch)
    with caplog.at_level(logging.INFO, logger=killfeed.logger.name):
        store = killfeed._raw_store(src, _key(), can_read=False)
    assert store.folder == plain.folder
    assert "det" not in store.key
    assert (store.meta() or {}).get("complete")
    assert len(_replays(caplog)) == 1 and src.name in _replays(caplog)[0]


def test_a_live_read_of_a_source_with_an_old_read_reads_with_det_scales(
    tmp_path, monkeypatch, caplog
):
    src, plain = _old_read(tmp_path, monkeypatch)
    with caplog.at_level(logging.INFO, logger=killfeed.logger.name):
        store = killfeed._raw_store(src, _key(), can_read=True)
    assert store.folder != plain.folder
    assert "det" in store.key
    assert store.meta() is None
    assert not _replays(caplog)


@pytest.mark.parametrize("older", [False, True])
def test_a_read_made_with_det_scales_wins_over_the_old_read(tmp_path, monkeypatch, caplog, older):
    """Either the read of the det scales now, or an older complete one with other scales."""
    src, plain = _old_read(tmp_path, monkeypatch)
    if older:
        made = _complete(
            ocr_raw.RawStore(src.cdir, _key() | {"det": {"bigtext": 0.6}}), (1280, 720)
        )
    else:
        made = _complete(killfeed._raw_store(src, _key(), can_read=True), (1280, 720))
    assert made != plain.folder.name
    _offline(monkeypatch)
    with caplog.at_level(logging.INFO, logger=killfeed.logger.name):
        store = killfeed._raw_store(src, _key(), can_read=False)
    assert store.folder.name == made
    assert "det" in store.key
    assert not _replays(caplog)


def test_a_1080p_source_takes_its_old_read_without_a_log_line(tmp_path, monkeypatch, caplog):
    src, plain = _old_read(tmp_path, monkeypatch, (1920, 1080))
    _offline(monkeypatch)
    with caplog.at_level(logging.INFO, logger=killfeed.logger.name):
        store = killfeed._raw_store(src, _key(), can_read=False)
    assert store.folder == plain.folder
    assert not _replays(caplog)


@pytest.mark.parametrize("what", ["incomplete", "not 16:9"])
def test_an_old_read_that_cannot_be_replayed_is_not(tmp_path, monkeypatch, caplog, what):
    _probe(monkeypatch, (1280, 720))
    src = _src(tmp_path)
    plain = ocr_raw.RawStore(src.cdir, _key())
    if what == "incomplete":
        plain.start(0, {"width": 1280, "height": 720, "duration": 5.0})
    else:
        _complete(plain, (1280, 800))
    _offline(monkeypatch)
    with caplog.at_level(logging.INFO, logger=killfeed.logger.name):
        store = killfeed._raw_store(src, _key(), can_read=False)
    assert store.folder != plain.folder
    assert not (store.meta() or {}).get("complete")
    assert not _replays(caplog)
