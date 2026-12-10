"""A kill entry of an icon feed wrapped onto two rows (#1601): the killer's name, a group and a
trailing part over the victim's name and a group is one kill, not a notice (synthetic crops,
invented names)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from cutpoint.events import feed_parser
from cutpoint.events.feed_parser import FeedParser
from cutpoint.events.killfeed import OcrParams
from cutpoint.events.ocr_read import FrameRec, OcrInterpretation
from cutpoint.events.regions import Region, preset_from_dict
from ocr_helpers import quad

BLACK, WHITE, ORANGE = (10, 10, 10), (255, 255, 255), (30, 140, 240)
ICON = {"row_notices": True}  # a discovered icon feed's preset ``feed``
TOP = "[AB] Alder (Tank) -Shell"
BELOW = "[CD] Boxer7 (Jeep)"
H = 30  # text height of a row (px)


def _item(x0: float, y0: float, x1: float, text: str, h: float = H) -> tuple[list, str, float]:
    return [[x0, y0], [x1, y0], [x1, y0 + h], [x0, y0 + h]], text, 0.95


def _feed(rows: list[tuple[float, float, float, float]], plate: bool = False) -> np.ndarray:
    """A dark feed crop with white letter strokes over each ``(x0, y0, x1, h)`` row, evenly
    spaced (no icon gap); ``plate``: the first row on a coloured highlight across its width."""
    img = np.full((240, 400, 3), BLACK, np.uint8)
    for n, (x0, y0, x1, h) in enumerate(rows):
        a, b, x0, x1 = int(y0), int(y0 + h), int(x0), int(x1)
        if plate and n == 0:
            img[a:b, x0:x1] = ORANGE
        img[a + h // 4 : b - h // 4, x0 + 6 : x1 - 6 : 7] = WHITE
    return img


def _parse(
    texts: list[str],
    rows: list[tuple[float, float, float, float]] | None = None,
    cfg: dict[str, Any] = ICON,
    tags: tuple[str, ...] = (),
    plate: bool = False,
    img: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Events of ``texts``, one OCR box a row, at ``rows`` ``(x0, y0, x1, h)`` (by default
    300 px wide at 34 px a row)."""
    rows = rows or [(0, 34 * n, 300, H) for n in range(len(texts))]
    items = [_item(x0, y0, x1, t, h) for t, (x0, y0, x1, h) in zip(texts, rows, strict=True)]
    image = img if img is not None else _feed(rows, plate)
    return FeedParser(cfg, tags, 1.0).parse(image, items)


def _kinds(evs: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [(e["type"], e["text"]) for e in evs]


def test_a_wrapped_entry_is_one_kill() -> None:
    evs = _parse([TOP, BELOW], tags=("Alder",))
    assert len(evs) == 1
    (ev,) = evs
    assert (ev["type"], ev["killer"], ev["victim"]) == ("kill", "Alder", "Boxer7")
    assert ev["player_kill"] and not ev["player_death"]
    assert ev["raw"] == f"{TOP} | {BELOW}"
    assert ev["entry"] == "icon" and "_wide" not in ev
    assert (ev["killer_hue"], ev["victim_hue"]) == ("white", "white")


def test_the_victims_tag_makes_it_a_death() -> None:
    (ev,) = _parse([TOP, BELOW], tags=("Boxer7",))
    assert ev["player_death"] and not ev["player_kill"]


def test_a_coloured_top_row_still_pairs() -> None:
    (ev,) = _parse([TOP, BELOW], plate=True)
    assert (ev["type"], ev["killer"], ev["victim"]) == ("kill", "Alder", "Boxer7")
    assert ev["killer_hue"] == "orange"


def test_a_gapped_top_row_still_pairs() -> None:
    """The entry's icon may sit inside the top row: a gap that made no kill there."""
    img = _feed([(0, 34, 300, H)])
    img[0:H, 0:60] = (230, 140, 30)
    img[10:20, 70:95] = WHITE  # the icon in its gap, too near the start for a name before it
    img[0:H, 105:300] = ORANGE
    for x in [*range(6, 54, 9), *range(111, 294, 9)]:
        img[8:22, x : x + 2] = WHITE
    parser = FeedParser(ICON, (), 1.0)
    items = [_item(0, 0, 300, TOP)]
    assert parser._icon_line(img, [(*items[0], None)], TOP, 0.95) == (None, True)
    evs = parser.parse(img, [*items, _item(0, 34, 300, BELOW)])
    assert [(e["type"], e["killer"], e["victim"]) for e in evs] == [("kill", "Alder", "Boxer7")]


def test_rows_further_apart_are_no_pair() -> None:
    gap = feed_parser.PAIR_ROW_GAP * H
    evs = _parse([TOP, BELOW], [(0, 0, 300, H), (0, H + gap + 2, 300, H)])
    assert [e["type"] for e in evs] == ["notice", "notice"]
    evs = _parse([TOP, BELOW], [(0, 0, 300, H), (0, H + gap - 2, 300, H)])
    assert [e["type"] for e in evs] == ["kill"]


def test_rows_overlapping_as_a_feed_packs_them_pair() -> None:
    """Rows of a real feed overlap (0.1-0.45 text heights measured); past PAIR_ROW_OVERLAP
    they are no pair."""
    over = feed_parser.PAIR_ROW_OVERLAP * H
    evs = _parse([TOP, BELOW], [(0, 0, 300, H), (0, H - over + 2, 300, H)])
    assert [e["type"] for e in evs] == ["kill"]
    evs = _parse([TOP, BELOW], [(0, 0, 300, H), (0, H - over - 1, 300, H)])
    assert "kill" not in [e["type"] for e in evs]


def test_in_a_packed_right_aligned_feed_only_the_wrapped_entry_pairs() -> None:
    """Every two adjacent rows of a feed fit the geometry (overlapping by a third of a text
    height, right edges lined up, left edges apart): only the rows' text makes a pair."""
    texts = [
        "Kip has found the bombs",
        "Wren destroyed Cedar",
        TOP,
        BELOW,
        "Quill has left the game",
        "[EF] Cedar (Boat)",
        "[GH] Orrin (Kart) -Spark",
    ]
    lefts = [120, 150, 40, 160, 100, 170, 60]
    rows = [(x0, 20 * n, 300, H) for n, x0 in enumerate(lefts)]
    evs = _parse(texts, rows)
    kills = [(e["killer"], e["victim"]) for e in evs if e["type"] == "kill"]
    assert kills == [("Wren", "Cedar"), ("Alder", "Boxer7")]
    notices = [e["text"] for e in evs if e["type"] == "notice"]
    assert texts[0] in notices and texts[4] in notices and texts[6] in notices


def test_rows_lined_up_on_one_side_pair() -> None:
    right = _parse([TOP, BELOW], [(0, 0, 300, H), (150, 34, 300, H)])
    left = _parse([TOP, BELOW], [(0, 0, 300, H), (0, 34, 200, H)])
    assert [e["type"] for e in right] == [e["type"] for e in left] == ["kill"]


def test_rows_lined_up_on_no_side_are_no_pair() -> None:
    evs = _parse([TOP, BELOW], [(0, 0, 300, H), (60, 34, 260, H)])
    assert "kill" not in [e["type"] for e in evs]


def test_rows_of_other_heights_are_no_pair() -> None:
    evs = _parse([TOP, BELOW], [(0, 0, 300, H), (0, 34, 300, 18)])
    assert "kill" not in [e["type"] for e in evs]


@pytest.mark.parametrize(
    ("top", "below"),
    [
        (TOP, "[CD] Boxer7 (Jeep) -Shell"),  # the lower row has a trailing part
        (TOP, "[CD] Boxer7 (Jeep) (Crate)"),  # the lower row has two groups
        ("[AB] Alder (Tank) -Shell (Crate)", BELOW),  # the trailing part has a group
        ("[AB] Alder (Tank) -Shell [x]", BELOW),  # ... or a bracket of its own
        ("[AB] Alder (Tank)", BELOW),  # no trailing part
        ("[AB] Alder -Shell", BELOW),  # no group in the upper row
        (TOP, "[CD] Boxer7 Jeep"),  # no group in the lower row
        ("Kip has found the bombs", "Wren has left the game"),  # two plain notices
        ("Alder: look (here) now", BELOW),  # a chat line
        ("Alder destroyed (Tank) Wren", BELOW),  # a kill word
        (TOP, "Boxer7 eliminated (Jeep)"),
    ],
)
def test_other_row_shapes_are_no_pair(top: str, below: str) -> None:
    evs = _parse([top, below])
    assert not [e for e in evs if e["type"] == "kill" and e["raw"] == f"{top} | {below}"]


def test_three_rows_pair_only_the_first_two() -> None:
    evs = _parse([TOP, BELOW, "[EF] Cedar (Boat)"])
    assert _kinds(evs)[0] == ("kill", "Alder > Boxer7")
    assert all(e["type"] != "kill" for e in evs[1:])


def test_the_top_row_alone_stays_a_notice() -> None:
    assert _kinds(_parse([TOP])) == [("notice", TOP)]


def test_log_rows_are_no_pair() -> None:
    texts = ["2:20 Kip", TOP, BELOW, "2:24 Wren"]
    evs = _parse(texts)
    assert "kill" not in [e["type"] for e in evs]


def test_a_preset_with_team_colours_reads_no_pair() -> None:
    cfg = ICON | {"colors": {"blue": "ally", "orange": "enemy"}}
    assert "kill" not in [e["type"] for e in _parse([TOP, BELOW], cfg=cfg)]


def test_a_one_line_entry_reads_no_pair() -> None:
    """``"entry": "one_line"`` reads only entries of one row."""
    assert "kill" not in [e["type"] for e in _parse([TOP, BELOW], cfg=ICON | {"entry": "one_line"})]


def test_a_feed_without_row_notices_reads_no_pair() -> None:
    assert _parse([TOP, BELOW], cfg={}) == []


# --------------------------------------------------------------------------- through the reader

POPUP = Region("popup", 660, 760, 600, 160, "player_popup", gate="read", every=1)
FEED = Region("feed", 1500, 100, 380, 160, "feed", gate="read", every=1)


def _interpret(frames: dict[float, dict[str, list[str]]], tags: tuple[str, ...]) -> list:
    """Events of invented OCR reads at 1 frame a second, one row per line 24 px apart (20 px
    text)."""
    data = {"game": "zonewar", "regions": [], "feed": ICON}
    interp = OcrInterpretation(
        "rec.mp4",
        OcrParams(game="zonewar", fps=1.0, player_tags=tags),
        preset_from_dict(data, None),
        (FEED, POPUP),
        (1920, 1080),
        {},
    )
    for n in range(int(max(frames)) + 1):
        recs = {}
        for r in (FEED, POPUP):
            lines = frames.get(float(n), {}).get(r.name, [])
            items = [(quad(0, 24 * i, 300, 20), line, 0.95) for i, line in enumerate(lines)]
            recs[r.name] = {"g": "read", "items": items}
        interp.add(FrameRec(n=n, t=float(n), regions=recs))
    return interp.finish()


@pytest.mark.parametrize("tags", [("Alder",), ()], ids=["tagged", "no tags"])
def test_the_reader_makes_one_kill_the_popup_pairs_with(tags: tuple[str, ...]) -> None:
    frames = {t: {"feed": [TOP, BELOW]} for t in (20.0, 21.0)}
    frames |= {t: frames[t] | {"popup": ["Unit destroyed +12"]} for t in (20.0, 21.0)}
    evs = _interpret(frames, tags)
    kills = [e for e in evs if e["type"] == "kill"]
    assert len(kills) == 1
    (k,) = kills
    assert (k["killer"], k["victim"], k["player_kill"]) == ("Alder", "Boxer7", True)
    assert not [e for e in evs if e["type"] == "notice"]
