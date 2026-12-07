"""Icon kill lines ("name [weapon icon] name", no kill word) in the generic feed parser
(#433; synthetic crops, invented names)."""

from __future__ import annotations

import numpy as np
import pytest

from cutpoint.events.feed_parser import FeedParser, _icon_cut, icon_split
from cutpoint.events.tracker import EventTracker

BLUE, ORANGE, BLACK, WHITE = (230, 140, 30), (30, 140, 240), (10, 10, 10), (255, 255, 255)
ICON = {"row_notices": True}  # a discovered icon feed's preset ``feed``


def _line(widths: tuple[int, int, int] = (110, 70, 120), h: int = 30) -> np.ndarray:
    """A kill line crop: a blue name box, a black icon box with a white gun, an orange
    name box; white letter strokes on the name boxes."""
    wa, wg, wb = widths
    img = np.zeros((h, wa + wg + wb, 3), np.uint8)
    img[:, :wa] = BLUE
    img[:, wa : wa + wg] = BLACK
    img[10:20, wa + 10 : wa + wg - 10] = WHITE
    img[:, wa + wg :] = ORANGE
    for x in [*range(6, wa - 6, 9), *range(wa + wg + 6, wa + wg + wb - 6, 9)]:
        img[8:22, x : x + 2] = WHITE
    return img


def _item(x0: int, x1: int, text: str, h: int = 30) -> tuple[list, str, float]:
    return [[x0, 0], [x1, 0], [x1, h], [x0, h]], text, 0.95


def test_one_box_line_is_a_kill() -> None:
    img = _line()
    evs = FeedParser(ICON, ("Boxer7",), 1.0).parse(img, [_item(0, 300, "AlderBoxer7")])
    assert len(evs) == 1
    ev = evs[0]
    assert (ev["type"], ev["killer"], ev["victim"]) == ("kill", "Alder", "Boxer7")
    assert (ev["killer_hue"], ev["victim_hue"]) == ("blue", "orange")
    assert ev["player_death"] and not ev["player_kill"]


def test_two_boxes_a_narrow_icon_apart_are_a_kill() -> None:
    # 33 px between two 30 px boxes: a knife or pistol icon, 1.1 box heights
    items = [_item(0, 110, "Alder"), _item(143, 300, "Boxer7")]
    evs = FeedParser(ICON, (), 1.0).parse(_line(), items)
    assert [(e["killer"], e["victim"]) for e in evs] == [("Alder", "Boxer7")]


def test_two_boxes_split_by_an_icon_gap_are_a_kill() -> None:
    img = _line()
    items = [_item(0, 110, "Alder"), _item(180, 300, "Boxer7")]
    evs = FeedParser(ICON, (), 1.0).parse(img, items)
    assert [(e["killer"], e["victim"]) for e in evs] == [("Alder", "Boxer7")]


def test_plain_rows_are_no_kills() -> None:
    img = np.full((30, 300, 3), BLACK, np.uint8)
    img[8:22, 10:290:7] = WHITE
    parser = FeedParser(ICON, (), 1.0)

    def kills(items: list) -> list:
        return [e for e in parser.parse(img, items) if e["type"] == "kill"]

    assert kills([_item(0, 300, "Alder has found the bombs")]) == []
    # two boxes without an icon gap, and readouts across one
    assert kills([_item(0, 110, "Alder"), _item(116, 300, "Boxer7")]) == []
    assert kills([_item(0, 90, "FPS:106"), _item(160, 300, "GPU:8.5")]) == []


def test_icon_lines_need_the_flag() -> None:
    """Without ``row_notices`` (a preset that is no discovered icon feed) icon lines are
    not read: two words split by a gap are often a menu row ("Brightness | Medium")."""
    img = _line()
    parser = FeedParser({}, ("Boxer7",), 1.0)
    assert parser.parse(img, [_item(0, 300, "AlderBoxer7")]) == []
    assert parser.parse(img, [_item(0, 110, "Alder"), _item(180, 300, "Boxer7")]) == []


def test_three_boxes_are_no_kill() -> None:
    """A row of three words split by gaps (a menu bar) pairs no names."""
    img = np.full((30, 420, 3), BLACK, np.uint8)
    img[8:22, 10:410:7] = WHITE
    items = [_item(0, 80, "ZUNO"), _item(160, 250, "KARVE"), _item(330, 420, "TESSAMINEX")]
    assert [e["type"] for e in FeedParser(ICON, (), 1.0).parse(img, items)] == ["notice"]


def test_colour_map_keeps_the_mapped_rule() -> None:
    """A preset with team colours keeps its one-line rule: the icon split is for presets
    without a colour map."""
    img = _line()
    parser = FeedParser(ICON | {"colors": {"blue": "ally", "orange": "enemy"}}, (), 1.0)
    assert parser.parse(img, [_item(0, 300, "AlderBoxer7")]) == []


def test_row_notices_read_other_feed_rows() -> None:
    """With ``row_notices`` a feed row that is no kill and has no icon gap is a notice; an
    icon kill line stays a kill, and a row split by an icon gap into no names is neither."""
    img = np.zeros((90, 300, 3), np.uint8)
    img[:30] = _line()
    img[30:60, :] = BLACK
    img[38:52, 10:290:7] = WHITE
    img[60:] = _line()
    items = [
        _item(0, 300, "AlderBoxer7"),
        [[[0, 30], [300, 30], [300, 60], [0, 60]], "Kip has left the game", 0.9],
        [[[0, 60], [300, 60], [300, 90], [0, 90]], "FPS:106GPU:8.5", 0.9],
    ]
    evs = FeedParser(ICON, (), 1.0).parse(img, items)
    assert [(e["type"], e["text"]) for e in evs] == [
        ("kill", "Alder > Boxer7"),
        ("notice", "Kip has left the game"),
    ]
    assert evs[1]["unknown"]


def _track(parser: FeedParser, reads: list[tuple[float, list[tuple[str, str]], float]]) -> list:
    """Track one-box kill line reads ``(t, (killer, victim) of the rows top first,
    confidence)``; each row's crop is sized to its names (10 px a character)."""
    tracker = EventTracker(persist_s=3.0, fuzzy=0.8)
    for t, rows, conf in reads:
        for a, b in rows:
            img = _line((10 * len(a) + 10, 70, 10 * len(b) + 10))
            w = img.shape[1]
            item = ([[0, 0], [w, 0], [w, 30], [0, 30]], a + b, conf)
            for ev in parser.parse(img, [item]):
                tracker.see(t, ev.pop("type"), ev.pop("key"), exclusive=True, **ev)
    return tracker.finish()


def test_icon_kill_keeps_its_most_complete_names() -> None:
    """A kill line read cut while it slides in or fades ("Boxe") takes the longer names of
    later reads, even when a cut read has the higher confidence, and keeps the player
    flag of the read with the player's whole name."""
    reads = [(1.0, [("Alder", "Boxe")], 0.99), (1.3, [("Alder", "Boxer7")], 0.9)]
    reads.append((1.6, [("A1der", "Boxe")], 0.99))  # a misread and cut read: not taken
    (ev,) = _track(FeedParser(ICON, ("Boxer7",), 1.0), reads)
    assert (ev["killer"], ev["victim"], ev["text"]) == ("Alder", "Boxer7", "Alder > Boxer7")
    assert ev["confidence"] == 0.99
    assert ev["player_death"] and not ev["player_kill"]


def test_two_kills_of_one_killer_stay_two() -> None:
    """A long killer name makes two lines' keys similar; the victims are not one name cut,
    so the new line (on top) is a second kill, not a read of the first."""
    killer = "AlderwoodRanger2024"
    first, second = (killer, "Boxer7"), (killer, "Kip")
    reads = [(1.0, [first], 0.9), (1.3, [second, first], 0.9)]
    evs = _track(FeedParser(ICON, (), 1.0), reads)
    assert sorted(e["text"] for e in evs) == [f"{killer} > Boxer7", f"{killer} > Kip"]


@pytest.mark.parametrize(
    "reads",
    [
        [("Alder", "Nova"), ("Alder", "Nava"), ("Alder", "Nova")],  # one letter misread
        [("Kip", "Boxer7"), ("Klp", "Boxer7")],
        [("FootSniffa12", "dramaticrail39"), ("FootSniffa12", "drarnati")],  # cut + "rn"
    ],
)
def test_misread_short_names_stay_one_kill(reads: list[tuple[str, str]]) -> None:
    evs = _track(
        FeedParser(ICON, (), 1.0), [(1.0 + 0.3 * i, [r], 0.9) for i, r in enumerate(reads)]
    )
    assert [e["text"] for e in evs] == [" > ".join(reads[0])]


def test_a_read_with_junk_once_does_not_win() -> None:
    """The longest read seen twice wins over a longer read seen once."""
    reads = [("Alder", "Boxer7"), ("Alder", "Boxer7"), ("Alder", "Boxer7 Zx")]
    evs = _track(
        FeedParser(ICON, (), 1.0), [(1.0 + 0.3 * i, [r], 0.9) for i, r in enumerate(reads)]
    )
    assert [e["text"] for e in evs] == ["Alder > Boxer7"]


@pytest.mark.parametrize(
    ("text", "k", "cut"), [("Kip V2Boxer7", 6, 6), ("Alder Boxer7", 6, 6), ("AlderBoxer7", 5.4, 5)]
)
def test_icon_cut_takes_the_nearest_boundary(text: str, k: float, cut: int) -> None:
    """The nearest space or word boundary to the gap's share; a space wins only a tie."""
    assert _icon_cut(text, k) == cut


def _two_lines() -> tuple[np.ndarray, list]:
    """A colour-team entry over two rows: a blue actor line above an orange target line."""
    img = np.zeros((70, 200, 3), np.uint8)
    img[:30], img[40:] = BLUE, ORANGE
    for x in range(6, 194, 9):
        img[8:22, x : x + 2] = WHITE
        img[48:62, x : x + 2] = WHITE
    items = [_item(0, 200, "Alder"), [[[0, 40], [200, 40], [200, 70], [0, 70]], "Boxer7", 0.95]]
    return img, items


@pytest.mark.parametrize("entry", [None, "auto", "two_line", "paren"])
def test_a_two_line_colour_entry_is_read_by_auto_and_older_entry_names(entry) -> None:
    """``"two_line"`` and ``"paren"`` were entry names of their own (#1085 A18, A21): a hand
    preset that still names them loads and reads as ``"auto"``."""
    img, items = _two_lines()
    feed = {"colors": {"blue": "ally", "orange": "enemy"}}
    parser = FeedParser(feed | ({"entry": entry} if entry else {}), (), 1.0)
    evs = parser.parse(img, items)
    assert [(e["killer"], e["victim"], e["killer_team"]) for e in evs] == [
        ("Alder", "Boxer7", "ally")
    ]


def test_one_line_entry_reads_no_two_line_colour_entry() -> None:
    img, items = _two_lines()
    feed = {"colors": {"blue": "ally", "orange": "enemy"}, "entry": "one_line"}
    assert FeedParser(feed, (), 1.0).parse(img, items) == []


# --------------------------------------------------------------------------- coloured backgrounds

LETTERBOX = 0.566  # a 16:9 game in a 9:16 frame: its text at this share of 1080p (#1565)


def _small(img: np.ndarray, s: float) -> np.ndarray:
    import cv2  # noqa: PLC0415

    return img if s == 1.0 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def _terrain_row(s: float, stripe: int = 8) -> np.ndarray:
    """One dark name over bright khaki terrain that passes the colour test: patches ``stripe``
    px wide, shifted a little from row to row, about half of every row (the crop's top and
    bottom rows too, also shrunk): the terrain makes coloured columns on both sides of the
    name, and the name's dark plate a run of uncoloured ones between them."""
    import cv2  # noqa: PLC0415

    rng = np.random.default_rng(1565)
    img = np.full((34, 420, 3), (70, 75, 80), np.uint8)
    for y, shift in enumerate(rng.integers(0, 4, 34)):
        img[y, ((np.arange(420) + shift) // stripe) % 2 == 0] = (90, 180, 200)
    cv2.rectangle(img, (150, 5), (200, 29), (40, 20, 45), -1)
    cv2.putText(img, "Vo", (153, 25), cv2.FONT_HERSHEY_DUPLEX, 0.7, (80, 30, 75), 2)
    return _small(img, s)


def _icon_row(s: float) -> np.ndarray:
    """Two coloured names on a dark feed with a white gun icon between them."""
    import cv2  # noqa: PLC0415

    img = np.full((34, 420, 3), 35, np.uint8)
    cv2.putText(img, "Kipper", (12, 25), cv2.FONT_HERSHEY_DUPLEX, 0.8, BLUE, 2, cv2.LINE_AA)
    cv2.rectangle(img, (120, 12), (175, 22), WHITE, -1)
    cv2.rectangle(img, (150, 22), (158, 28), WHITE, -1)
    cv2.putText(img, "Alderan", (190, 25), cv2.FONT_HERSHEY_DUPLEX, 0.8, ORANGE, 2, cv2.LINE_AA)
    return _small(img, s)


def _parse(img: np.ndarray, text: str, s: float) -> list:
    h, w = img.shape[:2]
    return FeedParser(ICON, (), s).parse(img, [_item(0, w, text, h)])


@pytest.mark.parametrize("s", [1.0, LETTERBOX, 0.41])  # 34, 19 and 14 px rows
def test_a_name_over_coloured_terrain_is_no_icon_line(s: float) -> None:
    # read without spaces, as small text often is: one word on each side would be names
    evs = _parse(_terrain_row(s), "QuillmarshDove", s)
    assert not any(e["type"] == "kill" for e in evs)


@pytest.mark.parametrize("s", [1.0, LETTERBOX])
@pytest.mark.parametrize("text", ["Kipper Alderan", "KipperAlderan"])
def test_an_icon_line_on_a_dark_feed_stays_a_kill(s: float, text: str) -> None:
    (ev,) = _parse(_icon_row(s), text, s)
    assert (ev["type"], ev["killer"], ev["victim"]) == ("kill", "Kipper", "Alderan")


def _highlight_row(s: float) -> np.ndarray:
    """A highlighted kill line: the whole row on one solid colour, white names and a white
    gun icon about as tall as the text."""
    import cv2  # noqa: PLC0415

    img = np.full((34, 420, 3), (40, 90, 200), np.uint8)
    cv2.putText(img, "Kipper", (12, 25), cv2.FONT_HERSHEY_DUPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
    img[3:31, 120:175] = WHITE
    cv2.putText(img, "Alderan", (190, 25), cv2.FONT_HERSHEY_DUPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
    return _small(img, s)


@pytest.mark.parametrize("s", [1.0, LETTERBOX])
def test_an_icon_line_on_a_coloured_highlight_stays_a_kill(s: float) -> None:
    assert [e["type"] for e in _parse(_highlight_row(s), "KipperAlderan", s)] == ["kill"]


@pytest.mark.parametrize("s", [1.0, LETTERBOX])
@pytest.mark.parametrize("px", [1, 2])
def test_a_coloured_underline_under_an_icon_line_keeps_the_kill(s: float, px: int) -> None:
    img = _icon_row(s).copy()
    img[-px:] = ORANGE  # an underline (or the box outline) in the crop's bottom row
    (ev,) = _parse(img, "Kipper Alderan", s)
    assert (ev["type"], ev["killer"], ev["victim"]) == ("kill", "Kipper", "Alderan")


# --------------------------------------------------------------------------- gap width


def _gapped(h: int, gap: float, fill: str) -> np.ndarray:
    """A blue name box (6 letters), a gap of ``gap`` crop heights on a dark feed and an orange
    name box (7 letters), ``h`` px tall: in the gap a white gun in a black box (``"icon"``), a
    pale cream bar (``"bar"``, a weapon's bar between the names) or the dim strokes of a faded
    glyph next to a space (``"faded"``)."""
    wa, wg, wb = 4 * h, round(gap * h), round(4.6 * h)
    img = np.full((h, wa + wg + wb, 3), 25, np.uint8)
    img[:, :wa] = BLUE
    img[:, wa + wg :] = ORANGE
    for x in [*range(3, wa - 3, h // 3), *range(wa + wg + 3, wa + wg + wb - 3, h // 3)]:
        img[h // 4 : h - h // 4, x : x + 2] = WHITE
    mid = slice(h // 3, h - h // 3)
    if fill == "icon":
        img[mid, wa + 2 : wa + wg - 2] = WHITE
    elif fill == "bar":
        img[mid, wa + 2 : wa + wg - 2] = (200, 225, 235)  # cream: too pale for a colour
    else:
        img[h // 3, wa + 2 : wa + h // 3] = 70  # a faded "=" at the name's end, then a space
        img[h - h // 3, wa + 2 : wa + h // 3] = 70
    return img


def _kill_types(img: np.ndarray) -> list[str]:
    h, w = img.shape[:2]
    return [
        e["type"]
        for e in FeedParser(ICON, (), h / 30).parse(img, [_item(0, w, "KipperAlderan", h)])
    ]


@pytest.mark.parametrize("h", [30, 17])  # a 1080p feed row and the same row in a letterbox
def test_a_faded_glyph_and_a_space_are_no_icon_gap(h: int) -> None:
    assert "kill" not in _kill_types(_gapped(h, 1.05, "faded"))


@pytest.mark.parametrize("h", [30, 17])
@pytest.mark.parametrize(("fill", "gap"), [("icon", 1.4), ("bar", 1.35)])
def test_an_icon_or_a_weapon_bar_between_names_stays_a_kill(h: int, fill: str, gap: float) -> None:
    assert _kill_types(_gapped(h, gap, fill)) == ["kill"]


# --------------------------------------------------------------------------- the row's own text


def _dark_stretch_row(s: float) -> np.ndarray:
    """One dim name over khaki terrain patches (as :func:`_terrain_row`) that leave a dark
    stretch of background under the name's middle: no terrain over that gap, only beside it."""
    import cv2  # noqa: PLC0415

    rng = np.random.default_rng(1566)
    img = np.full((34, 420, 3), (30, 30, 35), np.uint8)
    for y, shift in enumerate(rng.integers(0, 4, 34)):
        on = ((np.arange(420) + shift) // 8) % 2 == 0
        on[150:260] = False
        img[y, on] = (90, 180, 200)
    cv2.putText(img, "Quillmarsh", (110, 25), cv2.FONT_HERSHEY_DUPLEX, 0.8, (60, 40, 70), 2)
    return _small(img, s)


@pytest.mark.parametrize("s", [1.0, LETTERBOX])
def test_a_dark_stretch_between_terrain_patches_is_no_icon_gap(s: float) -> None:
    assert not any(e["type"] == "kill" for e in _parse(_dark_stretch_row(s), "QuillmarshDove", s))


@pytest.mark.parametrize("s", [1.0, LETTERBOX])
@pytest.mark.parametrize("edges", [["bottom"], ["top"], ["top", "bottom"]])
def test_other_rows_text_at_the_crop_edges_keeps_the_icon_gap(s: float, edges: list) -> None:
    # the feed rows above and below reach the crop's edge rows: red letter ends, 4 px deep
    img = np.ascontiguousarray(_icon_row(1.0))
    for x in range(0, 420, 10):
        for edge in edges:
            img[(slice(0, 4) if edge == "top" else slice(-4, None)), x : x + 4] = (40, 40, 210)
    (ev,) = _parse(_small(img, s), "KipperAlderan", s)
    assert (ev["type"], ev["killer"], ev["victim"]) == ("kill", "Kipper", "Alderan")


def test_a_narrower_gap_is_not_taken_when_the_widest_is_terrain() -> None:
    # two blue name boxes 1.4 heights apart, then terrain behind a wider gap and an orange
    # box: the wide gap is no icon gap, so the narrow one is no name boundary either
    img = np.full((34, 430, 3), 30, np.uint8)
    img[:, :100] = BLUE
    img[:, 148:250] = BLUE
    img[:, 360:] = ORANGE
    for x in (250, 320):  # two patches at the edges: no terrain beside the narrow gap
        img[[0, 1, 32, 33], x : x + 40] = (90, 180, 200)
    for y in range(2, 32):  # and sparse terrain in between, a sixth of each row and column
        img[y, 250:360][((np.arange(110) + 2 * y) // 2) % 6 == 0] = (90, 180, 200)
    assert icon_split(img, "KipperAlderanVo") is None


def _plate_row(s: float) -> np.ndarray:
    """An orange and a blue name plate with white names, between them a gun icon in its own
    dark box 3 crop heights wide, and long stretches of khaki terrain in the crop's top two
    and bottom three rows, above and below the plates and the box."""
    import cv2  # noqa: PLC0415

    img = np.full((34, 420, 3), (70, 75, 80), np.uint8)
    for rows, runs in (([0, 1], [(0, 255), (390, 418)]), ([31, 32, 33], [(0, 88), (184, 250)])):
        for a, b in runs:  # long stretches of terrain, as measured
            img[rows, a:b] = (90, 180, 200)
    img[2:31, 4:150] = ORANGE
    img[2:31, 252:416] = BLUE
    img[2:31, 150:252] = 30  # the icon's dark box
    cv2.putText(img, "Kipper", (12, 24), cv2.FONT_HERSHEY_DUPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
    img[10:18, 165:235] = WHITE
    img[18:26, 175:186] = WHITE
    cv2.putText(img, "Alderan", (262, 24), cv2.FONT_HERSHEY_DUPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
    return _small(img, s)


@pytest.mark.parametrize("s", [1.0, LETTERBOX])
def test_an_icon_in_a_dark_box_between_name_plates_keeps_its_gap(s: float) -> None:
    (ev,) = _parse(_plate_row(s), "KipperAlderan", s)
    assert (ev["type"], ev["killer"], ev["victim"]) == ("kill", "Kipper", "Alderan")


@pytest.mark.parametrize("s", [1.0, LETTERBOX])
def test_a_names_dark_plate_over_long_terrain_stretches_splits_as_a_box(s: float) -> None:
    # with the terrain in 64 px stretches, under ICON_PATCHES patches beside the name's dark
    # plate, the plate still looks like an icon's dark box between two name plates and splits
    # the name (see feed_parser's ICON_GAP comment); the halves are no names, as the terrain
    # leaves icon-wide gaps between their coloured columns (#1575): no kill, and no notice
    sp = icon_split(_terrain_row(s, stripe=64), "QuillmarshDove")
    assert sp is not None
    assert _parse(_terrain_row(s, stripe=64), "QuillmarshDove", s) == []
