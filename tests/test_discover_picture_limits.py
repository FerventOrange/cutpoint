"""Discovery's px limits follow the picture inside black bars (#1571).

Each scene is a 16:9 HUD, then the same HUD placed on a letterboxed 16:9 picture in a 9:16
frame (scale 0.32) and on a 21:9 picture (scale 0.75, the HUD in its centred 16:9 part). The
grid, menu grid, row bins, score slot width, notice anchor and padding, and region padding are
measured on the picture, so the small and wide pictures give what 16:9 gives; before, a fixed
px value of the reference read the small picture's text as if it were three times as large.
Synthetic, invented text only.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from cutpoint.events import discover, hud_map
from cutpoint.events.discover import (
    GRID,
    DiscoverParams,
    Grid,
    cluster_regions,
    gameplay_frames,
    grid_of,
    notice_proposals,
    proposals_to_regions,
    score_proposals,
)
from cutpoint.events.picture import FULL, Picture
from cutpoint.events.regions import bigtext_region

LETTERBOX = Picture(656, 369, 608, 342)  # 16:9 game in a 9:16 frame (scale 0.3167)
WIDE = Picture(0, 135, 1920, 810)  # a 21:9 frame (scale 0.75)
Rect = tuple[int, int, int, int]


def _place(pic: Picture) -> tuple[float, float, float]:
    """(scale, x offset, y offset) that put a 16:9 scene on ``pic`` (on a 21:9 picture the HUD
    sits in a centred 16:9 part)."""
    s = pic.h / 1080
    return s, pic.x + (pic.w - 1920 * s) / 2, pic.y


def _on(frames: list[dict[str, Any]], pic: Picture) -> list[dict[str, Any]]:
    """The 16:9 scene ``frames`` on picture ``pic`` (reference px, with its ``picture`` key)."""
    if pic == FULL:
        return frames
    s, ox, oy = _place(pic)
    out = []
    for f in frames:
        bs = [
            b
            | {
                "x0": round(ox + b["x0"] * s),
                "x1": round(ox + b["x1"] * s),
                "y0": round(oy + b["y0"] * s),
                "y1": round(oy + b["y1"] * s),
            }
            for b in f["boxes"]
        ]
        out.append(f | {"boxes": bs, "picture": pic.key()})
    return out


def _back(rect: tuple[float, float, float, float], pic: Picture) -> Rect:
    """A rectangle found on ``pic``, in the 16:9 scene's px."""
    if pic == FULL:
        return tuple(int(v) for v in rect)  # type: ignore[return-value]
    s, ox, oy = _place(pic)
    x, y, w, h = rect
    return round((x - ox) / s), round((y - oy) / s), round(w / s), round(h / s)


def _run(frames: list[dict[str, Any]], pic: Picture) -> dict[str, Any]:
    """Discovery's rules on the scene on ``pic``, as :func:`discover.discover_regions` runs
    them; rectangles in the 16:9 scene's px."""
    params = DiscoverParams()
    fr = _on(frames, pic)
    proposals, maps = cluster_regions(fr, params)
    regions = proposals_to_regions(proposals)
    game = gameplay_frames(fr, params)
    cover = (*regions, bigtext_region())
    extra = notice_proposals(game, cover, params, maps["static"], grid=maps["grid"])
    return {
        "menu_frames": maps["stats"]["menu_frames"],
        "proposals": [(p["kind"], _back((p["x"], p["y"], p["w"], p["h"]), pic)) for p in proposals],
        "regions": [(r.kind, _back((r.x, r.y, r.w, r.h), pic)) for r in regions],
        "extra": [_back((p["x"], p["y"], p["w"], p["h"]), pic) for p in extra],
    }


class _Names:
    def __init__(self) -> None:
        self.rng = random.Random(1571)

    def __call__(self) -> str:
        r = self.rng
        return r.choice("BCDFGKLMNPRST") + "".join(
            r.choice("aeiou") + r.choice("nrlkst") for _ in range(2)
        )


def _frame(b: int, k: int, bs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": f"rec.mp4@{b * 60 + k * 1.5:.1f}",
        "source": "rec.mp4",
        "burst": b,
        "k": k,
        "frame": f"b{b:03d}_{k}.jpg",
        "boxes": bs,
    }


def _bx(text: str, x: float, y: float, w: float = 160, h: float = 20) -> dict[str, Any]:
    return {"x0": x, "y0": y, "x1": x + w, "y1": y + h, "text": text, "score": 0.9}


def _hud() -> list[dict[str, Any]]:
    """Fixed HUD labels in every frame."""
    return [_bx("HEALTH", 20, 1040, 100), _bx("RESERVE", 1780, 1040, 120)]


def _scene(add: Any) -> list[dict[str, Any]]:
    """40 bursts x 4 frames of the fixed HUD plus ``add(b, k)``'s boxes."""
    return [_frame(b, k, _hud() + add(b, k)) for b in range(40) for k in range(4)]


# --------------------------------------------------------------------------- 16:9 unchanged


def test_every_limit_is_its_reference_value_on_16x9():
    """On a 16:9 picture each limit is the constant itself (same value and type), so 16:9
    discovery stays byte-identical (``test_16x9_discovery_is_byte_identical`` checks it)."""
    for v in (discover.CELL, discover.ROW_BIN, discover.NOTICE_PAD_Y, discover.REGION_PAD):
        assert discover._px(v, FULL) is v
    for v in (discover.SCORE_SLOT_PX, discover.NOTICE_ANCHOR_PX, discover.STYLE_ROW):
        assert discover._pxf(v, FULL) is v
    frames = _on(_scene(lambda b, k: []), FULL)
    assert grid_of(frames) is GRID
    assert (GRID.gw, GRID.gh) == (discover.GW, discover.GH)
    assert grid_of([]) is GRID


def test_the_grid_of_a_letterboxed_picture_starts_at_its_corner():
    g = grid_of(_on(_scene(lambda b, k: []), LETTERBOX))
    assert g.cell == 8 and (LETTERBOX.x - g.ox) % 8 == 0 and (LETTERBOX.y - g.oy) % 8 == 0
    assert g.x(g.col(LETTERBOX.x)) == LETTERBOX.x and g.y(g.row(LETTERBOX.y)) == LETTERBOX.y
    assert g.col_end(g.x(5)) == 5 and g.col_end(g.x(5) + 1) == 6
    assert Grid().gw * Grid().cell == 1920


# --------------------------------------------------------------------------- the limits


def _feed(y: int) -> list[dict[str, Any]]:
    nm = _Names()
    return _scene(
        lambda b, k: [_bx(f"{nm()} downed {nm()}", 1560, y + 26 * r, 300, 20) for r in range(2)]
    )


def test_row_bins_follow_the_picture():
    """ROW_BIN: a 2-row feed on the letterboxed picture is two rows wherever it sits, not one
    row at some heights (14 px bins over 8 px rows: a dynamic readout, not a feed)."""
    kinds = [_run(_feed(y), LETTERBOX)["proposals"][0][0] for y in range(200, 400, 10)]
    assert kinds == ["feed"] * 20


def _score(gap: int) -> list[dict[str, Any]]:
    """Two round counters ``gap`` px apart at the top middle, one value per burst."""
    return _scene(
        lambda b, k: [
            _bx(str(b // 5), 940 - gap // 2, 30, 24, 30),
            _bx(str(b // 7), 940 + gap // 2, 30, 24, 30),
        ]
    )


@pytest.mark.parametrize(("pic", "gap"), [(FULL, 60), (LETTERBOX, 60), (FULL, 30), (WIDE, 30)])
def test_score_slots_follow_the_picture(pic, gap):
    """SCORE_SLOT_PX: two counters side by side are two score slots, not one slot of two
    values that never settles."""
    found = score_proposals(gameplay_frames(_on(_score(gap), pic), DiscoverParams()))
    assert len(found) == 2
    assert all(p["evidence"].get("picture") == (None if pic == FULL else pic.key()) for p in found)


def _menu() -> list[dict[str, Any]]:
    """A row of 18 HUD boxes; every 5th burst a menu of 28 options over the centre."""
    nm = _Names()

    def add(b: int, k: int) -> list[dict[str, Any]]:
        if b % 5 == 0:
            return [
                _bx(f"Option {nm()}", 300 + 230 * (i % 6), 220 + 130 * (i // 6), 200, 26)
                for i in range(28)
            ]
        return [_bx(f"AMMO {i}", 40 + 90 * i, 1000, 80) for i in range(18)]

    return _scene(add)


@pytest.mark.parametrize("pic", [FULL, LETTERBOX])
def test_the_menu_grid_is_the_picture(pic):
    """The 8 x 6 menu grid: a menu over a letterboxed picture's centre is a menu (it lies in
    a third of the reference's centre cells only) and gives no notice regions."""
    got = _run(_menu(), pic)
    assert got["menu_frames"] == 32
    assert not [k for k, _ in got["regions"] if k == "notice"]


def test_the_hud_fit_check_follows_the_picture_menu_grid():
    """#1591: the fit check's records carry their picture, so its grid (``discovery.fit_ref``)
    is made from the frames the picture's menu grid picks, as discovery's are: a menu over a
    letterboxed picture's centre is no gameplay. The reference's grid (used for it before
    #1591) took all 160 frames, those 32 menu frames among them, as gameplay."""
    from cutpoint.events import game_fit  # noqa: PLC0415

    frames = _on(_menu(), LETTERBOX)
    params = DiscoverParams()
    assert len(frames) == 160
    kept = gameplay_frames(frames, params)
    assert len(kept) == 128
    assert game_fit.profile(kept, params.min_score).frames == 128


def _wide_notice(w: int) -> list[dict[str, Any]]:
    """A one-line centred notice ``w`` px wide, now and then."""
    nm = _Names()
    return _scene(
        lambda b, k: (
            [_bx(f"Objective {nm()} was taken by {nm()}", 960 - w // 2, 760, w, 20)]
            if b % 10 == 0 and k == 1
            else []
        )
    )


@pytest.mark.parametrize("pic", [LETTERBOX, WIDE])
def test_the_notice_padding_follows_the_picture(pic):
    """NOTICE_PAD_Y: a wide notice is padded as on 16:9 (12 px of the reference on the
    letterboxed picture went over the area cap and dropped it)."""
    want = _run(_wide_notice(1000), FULL)["extra"]
    got = _run(_wide_notice(1000), pic)["extra"]
    assert len(want) == 1 and len(got) == 1
    assert all(abs(a - b) <= 3 for a, b in zip(got[0], want[0], strict=True))


def _drift(step: int) -> list[dict[str, Any]]:
    """World text at one height whose left edge moves ``step`` px between sightings."""
    nm = _Names()
    return _scene(
        lambda b, k: (
            [_bx(f"{nm()} {nm()} here", 700 + (b // 10) * step, 640, 200, 22)]
            if k == 0 and b % 10 == 0
            else []
        )
    )


@pytest.mark.parametrize("pic", [FULL, LETTERBOX])
def test_the_notice_anchor_follows_the_picture(pic):
    """NOTICE_ANCHOR_PX: text that drifts 50 px of the picture per sighting is no notice
    (24 px of the reference held it in place on the small picture)."""
    assert _run(_drift(50), pic)["extra"] == []


def _neighbours(gap: int) -> list[dict[str, Any]]:
    """A 2-row feed at the right edge and a changing readout ``gap`` px left of it."""
    nm = _Names()
    rng = random.Random(7)

    def add(b: int, k: int) -> list[dict[str, Any]]:
        bs = [_bx(f"{nm()} downed {nm()}", 1560, 300 + 26 * r, 300, 20) for r in range(2)]
        return [*bs, _bx(f"{rng.randint(100, 999)} m", 1560 - gap - 80, 300, 80, 20)]

    return _scene(add)


@pytest.mark.parametrize("pic", [LETTERBOX, WIDE])
def test_the_grid_cell_follows_the_picture(pic):
    """CELL: a readout 100 px left of a feed is not joined to it (24 px cells and the gap
    bridging of the reference reach across it on a smaller picture)."""
    want = [r for k, r in _run(_neighbours(100), FULL)["regions"] if k == "feed"]
    got = [r for k, r in _run(_neighbours(100), pic)["regions"] if k == "feed"]
    assert len(want) == 1 and len(got) == 1
    assert abs(got[0][2] - want[0][2]) <= 3 * 24  # the feed's width, not feed and readout


def _feed_label() -> list[dict[str, Any]]:
    """A 3-row feed with a fixed label 32 px above its top row."""
    nm = _Names()
    return _scene(
        lambda b, k: [
            _bx("SQUAD", 1700, 250, 90, 18),
            *(_bx(f"{nm()} downed {nm()}", 1560, 300 + 30 * r, 300, 20) for r in range(3)),
        ]
    )


@pytest.mark.parametrize("pic", [FULL, LETTERBOX])
def test_the_region_padding_follows_the_picture(pic):
    """REGION_PAD (and the grid): the feed region does not reach over the label above it."""
    (feed,) = [r for k, r in _run(_feed_label(), pic)["regions"] if k == "feed"]
    assert feed[1] > 250 + 9  # the label's centre is outside


def _two_styles(y0: int) -> list[dict[str, Any]]:
    """Chat (3 rows of 14 px text) right above a battle log (2 rows of 24 px), at the left."""
    nm = _Names()
    return _scene(
        lambda b, k: [
            *(_bx(f"{nm()}: hello {nm()}", 30, y0 + 18 * r, 260, 14) for r in range(3)),
            *(_bx(f"{nm()} downed {nm()}", 30, y0 + 60 + 32 * r, 300, 24) for r in range(2)),
        ]
    )


def test_the_style_rows_follow_the_picture():
    """STYLE_ROW: chat over a battle log is cut into two bands wherever it sits on the
    letterboxed picture (12 px row bins of the reference merge their rows at some heights)."""
    for y0 in range(400, 600, 20):
        assert len(_run(_two_styles(y0), FULL)["proposals"]) == 2
        assert len(_run(_two_styles(y0), LETTERBOX)["proposals"]) == 2, y0


def _jittered_feed(seed: int) -> list[dict[str, Any]]:
    """A 4-row kill feed (9.7 px pitch, text 6.5 +- 0.5 px, the last row 1 px taller) on the
    letterbox, in whole reference px: each box's centre is off by up to 1.5 px, 1-2 boxes per
    line; in 30% of the frames, its rows filling from the top (#1597)."""
    rng = random.Random(seed)
    nm = _Names()
    hud = [
        {"x0": 662, "y0": 698, "x1": 694, "y1": 704, "text": "HEALTH", "score": 0.9},
        {"x0": 1220, "y0": 698, "x1": 1258, "y1": 704, "text": "RESERVE", "score": 0.9},
    ]
    frames = []
    for b in range(40):
        for k in range(4):
            bs: list[dict[str, Any]] = []
            if rng.random() < 0.3:
                for r in range(rng.randint(1, 4)):
                    line_h = 6.5 + rng.uniform(-0.5, 0.5) + (1 if r == 3 else 0)
                    x = 1084
                    for _ in range(rng.randint(1, 2)):
                        c = 543 + 9.7 * r + rng.uniform(-1.5, 1.5)
                        h = line_h + rng.uniform(-0.5, 0.5)
                        w = rng.randint(40, 90)
                        bs.append(
                            {
                                "x0": x,
                                "y0": round(c - h / 2),
                                "x1": x + w,
                                "y1": round(c + h / 2),
                                "text": nm() + nm(),
                                "score": 0.9,
                            }
                        )
                        x += w + 3
            frames.append(_frame(b, k, hud + bs) | {"picture": LETTERBOX.key()})
    return frames


@pytest.mark.parametrize("seed", range(10))
def test_a_jittered_feed_on_a_small_picture_is_one_region(seed):
    """STYLE_ROW floor: on a letterbox the scaled row (3.8 px) is under a line's own jitter, so a
    feed line fell into two rows and a kill feed was cut in two through one (#1597)."""
    proposals, _ = cluster_regions(_jittered_feed(seed), DiscoverParams())
    assert len(proposals) == 1


def _banner_over_log(y0: int) -> list[dict[str, Any]]:
    """A banner of 6 rows of 40 px text (most of the group's boxes) with a 4-line log of 10 px
    text 12 px apart under it, at the right of the picture."""
    nm = _Names()
    return _scene(
        lambda b, k: [
            *(
                _bx(f"{nm()} {nm()}", 1400 + 110 * c, y0 + 50 * r, 100, 40)
                for r in range(6)
                for c in range(4)
            ),
            *(
                _bx(f"{nm()} {nm()}", 1400, y0 + 310 + 12 * r, 120, 10)
                for r in range(4)
                for _ in range(2)
            ),
        ]
    )


def test_a_small_log_under_a_banner_is_its_own_proposal_on_a_small_picture():
    """STYLE_ROW floor: the 25th percentile of a group's boxes is the banner's height when 75% of
    them are banner text, so the log's 4 lines merged into the banner on a letterbox (#1598)."""
    for y0 in (200, 220):
        kinds = sorted(k for k, _ in _run(_banner_over_log(y0), LETTERBOX)["proposals"])
        assert kinds == ["dynamic", "feed"], y0


def test_the_vision_map_padding_follows_the_picture():
    """hud_map.PAD: a region the vision HUD map confirms is padded by 12 px of a 16:9 picture
    (9 px on the 21:9 one), as discovery pads its own."""
    from test_hud_map import FEED, _feed_rows, _frames, _group  # noqa: PLC0415

    frames = _frames(4, 2, lambda _b, n: _feed_rows(n))
    x, y, w, h = hud_map.judge(_group("kill_feed", FEED), frames, 2)["rect"]
    assert (x, y, x + w, y + h) == (1488, 88, 1892, 220)  # the rows (1500,100)-(1880,208)
    x, y, w, h = hud_map.judge(_group("kill_feed", FEED), frames, 2, pic=WIDE)["rect"]
    assert (x, y, x + w, y + h) == (1491, 91, 1889, 217)


def test_a_score_region_is_padded_on_its_picture():
    """REGION_PAD of a score readout, from discovery or the vision map: on its picture."""
    e = {"kind": "score", "rect": [900, 300, 40, 20], "evidence": {"values": [12]}}
    full = hud_map.new_region(e, "score")
    small = hud_map.new_region(e, "score", LETTERBOX)
    assert (full.x, full.y, full.w, full.h) == (888, 288, 64, 44)
    assert (small.x, small.y, small.w, small.h) == (896, 296, 48, 28)
