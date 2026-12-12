"""Icon kill lines cut by where OCR put their characters (#1575): synthetic crops with invented
names and the character positions (``xs``) a recogniser would give, so no OCR model runs
(except the one RapidOCR guard, which skips without it)."""

from __future__ import annotations

import itertools
import logging
import sys
from types import ModuleType
from typing import Any

import cv2
import numpy as np
import pytest

from cutpoint.events import feed_parser, killfeed, ocr_engine, ocr_raw
from cutpoint.events.feed_parser import (
    FeedParser,
    IconSplit,
    _blank_columns,
    _hue_dist,
    _icon_name,
    _own_hue,
    _trim_to_colour,
    _unread_break,
    icon_split,
)
from cutpoint.events.ocr_engine import OcrEngine, _char_shares
from cutpoint.events.tracker import FUZZY, PERSIST_S, EventTracker
from ocr_raw_helpers import _Engine, _preset, _run, _screen

Colour = tuple[int, int, int]
BLUE, ORANGE, BLACK, WHITE = (230, 140, 30), (30, 140, 240), (10, 10, 10), (255, 255, 255)
CREAM = (200, 225, 240)  # a pale weapon text or bar: saturation too low to count as colour
ICON = {"row_notices": True}  # a discovered icon feed's preset ``feed``
H = 30
PITCH = 10  # px a character takes
ICON_W, ICON_Y = 36, (6, 24)  # the icon of a kill line: 1.2 h wide, 0.6 h tall (#1575)


def _icon(img: np.ndarray, x0: int, x1: int = 0) -> None:
    """A solid light shape (a weapon icon) over columns ``x0`` to ``x1`` of ``img`` (default: the
    icon's width from ``x0``), in the middle rows. No character x lies over it."""
    img[ICON_Y[0] : ICON_Y[1], x0 : x1 or x0 + ICON_W] = WHITE


def _crop(
    wa: int,
    gap: int,
    wb: int,
    colour: Colour | list[Colour] = ORANGE,
    ink: list[tuple[float, Colour]] | None = None,
    bar: bool = False,
    icon_at: int | None = None,
) -> np.ndarray:
    """A kill line crop: a blue name box ``wa`` wide, a dark gap ``gap`` wide (with a pale
    bar when ``bar``) that holds an icon (:func:`_icon`, at ``icon_at`` px into the gap, by
    default in its middle; an icon line needs one, #1575), a name box ``wb`` wide in
    ``colour`` (a list: the box in that many equal parts of those colours), and 2 px strokes
    ``ink`` ``(x, colour)`` as letters."""
    img = np.zeros((H, wa + gap + wb, 3), np.uint8)
    img[:, :wa] = BLUE
    img[:, wa : wa + gap] = BLACK
    if bar:
        img[14:17, wa + 10 : wa + gap - 10] = CREAM
    _icon(img, wa + (icon_at if icon_at is not None else (gap - ICON_W) // 2))
    cols = [colour] if isinstance(colour, tuple) else colour
    cuts = np.linspace(wa + gap, wa + gap + wb, len(cols) + 1).astype(int)
    for c, a, b in zip(cols, cuts[:-1], cuts[1:], strict=True):
        img[:, a:b] = c
    for x, colour in ink or []:
        img[8:22, int(x) : int(x) + 2] = colour
    return img


def _item(img: np.ndarray, text: str) -> tuple[list, str, float]:
    w = img.shape[1]
    return [[0, 0], [w, 0], [w, H], [0, H]], text, 0.95


def _kills(img: np.ndarray, text: str, xs: list[float] | None) -> list[tuple[str, str]]:
    evs = FeedParser(ICON, (), 1.0).parse(img, [_item(img, text)], [xs])
    return [(e["killer"], e["victim"]) for e in evs if e["type"] == "kill"]


class Row:
    """One kill line: the ``left`` name, pale ``weapon`` text over the gap, the ``right``
    name; its crop, and the text and character positions OCR would give it."""

    def __init__(
        self, left: str, right: str, weapon: str = "", bar: bool = False, **crop_args: Any
    ) -> None:
        wa, wb = PITCH * len(left) + 10, PITCH * len(right) + 10
        gap = max(70, PITCH * len(weapon) + 60) if weapon else 70
        self.chars: list[tuple[str, float]] = []
        ink: list[tuple[float, Colour]] = []

        def put(s: str, x0: float, colour: Colour) -> None:
            for i, ch in enumerate(s):
                x = x0 + i * PITCH + PITCH / 2
                self.chars.append((ch, x))
                if not ch.isspace():
                    ink.append((x - 1, colour))

        put(left, 5, WHITE)
        if weapon:
            self.chars.append((" ", wa + 5))
            put(weapon, wa + 20, CREAM)
            self.chars.append((" ", wa + gap - 5))
        put(right, wa + gap + 5, WHITE)
        self.gap = (wa, wa + gap)
        # pale weapon text fills the start of the gap: the icon sits after it, and the bar (which
        # would join the text into one wide shape under its characters) is the icon's own
        at = PITCH * len(weapon) + 22 if weapon else None
        self.img = _crop(wa, gap, wb, ink=ink, bar=bar and not weapon, icon_at=at, **crop_args)

    def read(self, spaces: bool = True) -> tuple[str, list[float]]:
        """The text and the x of each of its characters; ``spaces`` False: OCR dropped the
        spaces (it does in small text)."""
        chars = [(c, x) for c, x in self.chars if spaces or not c.isspace()]
        return "".join(c for c, _ in chars), [x for _, x in chars]

    def kill(self, spaces: bool = True) -> tuple[str, str] | None:
        text, xs = self.read(spaces)
        kills = _kills(self.img, text, xs)
        return kills[0] if kills else None


def _flat(names: tuple[str, str] | None) -> tuple[str, str] | None:
    """The names without spaces (OCR may drop them: the same line reads the same)."""
    return None if names is None else (names[0].replace(" ", ""), names[1].replace(" ", ""))


# --------------------------------------------------------------------------- the probe rows

# row, the two halves the cut must give, and the kill's names (the tags and vehicles are cut off)
ROWS = {
    # a clan tag glued to each name, the victim's tag opener right after the icon
    "tag": (
        Row("=QZ=Kipper", "=RV=Alder", bar=True),
        ("=QZ=Kipper", "=RV=Alder"),
        ("Kipper", "Alder"),
    ),
    # a vehicle code in brackets on both names and a pale weapon bar
    "vehicle": (
        Row("Kipper (Lark M2)", "Alder (Fen K4)", bar=True),
        ("Kipper (Lark M2)", "Alder (Fen K4)"),
        ("Kipper", "Alder"),
    ),
    # pale weapon text and a bar between two multi-word names with tags and vehicles
    "pale text + bar": (
        Row("Kip Rowan (Lark II)", "=RV= Alder Fen", weapon="Mx51", bar=True),
        ("Kip Rowan (Lark II)", "=RV= Alder Fen"),
        ("Kip Rowan", "Alder Fen"),
    ),
    # pale weapon words before the icon, between the names
    "pale words": (
        Row("=QZ= Kip Rowan (Lark II)", "Alder Fen (Pz Ka)", weapon="Bx9 rifle"),
        ("=QZ= Kip Rowan (Lark II)", "Alder Fen (Pz Ka)"),
        ("Kip Rowan", "Alder Fen"),
    ),
}


@pytest.mark.parametrize("name", ROWS)
@pytest.mark.parametrize("spaces", [True, False], ids=["spaces kept", "spaces dropped"])
def test_a_kill_line_is_cut_at_its_characters(name: str, spaces: bool) -> None:
    """Each half is the whole name with its tag and vehicle whether OCR kept the spaces or
    dropped them: the victim's tag opener does not stay with the killer, and a vehicle code
    is not cut in two."""
    row, halves, names = ROWS[name]
    text, xs = row.read(spaces)
    sp = icon_split(row.img, text, xs)
    assert sp is not None
    assert _flat((sp.left, sp.right)) == _flat(halves)
    assert _flat(row.kill(spaces)) == _flat(names)


def test_pale_text_over_the_gap_is_in_neither_name() -> None:
    row = Row("Kip Rowan", "Alder Fen", weapon="Mx51 rifle", bar=True)
    text, xs = row.read()
    sp = icon_split(row.img, text, xs)
    assert isinstance(sp, IconSplit)
    assert (sp.left, sp.right) == ("Kip Rowan", "Alder Fen")
    assert (sp.left_hue, sp.right_hue) == ("blue", "orange")


def test_a_run_reaching_into_the_gap_from_a_side_stays_with_it() -> None:
    """The victim's tag opener sits in the gap's edge, glued to its name: it is the victim's,
    not the killer's and not dropped."""
    row = Row("Kipper", "=RV=Alder")
    row.chars = [(c, x - 16 if i >= len("Kipper") else x) for i, (c, x) in enumerate(row.chars)]
    assert row.chars[6][1] < row.gap[1]  # the first character is over the gap
    text, xs = row.read()
    sp = icon_split(row.img, text, xs)
    assert sp is not None and (sp.left, sp.right) == ("Kipper", "=RV=Alder")


def test_a_gap_that_characters_run_through_is_not_a_split() -> None:
    """A name's letters on terrain lose their colour: the crop has a gap, the characters run
    through it at their normal spacing, so it is the inside of one name, not an icon line."""
    name = "KipRowandaleyMossbankWren"
    xs = [5 + i * PITCH + PITCH / 2 for i in range(len(name))]
    w = PITCH * len(name) + 10
    ink = [(x - 1, WHITE if x < 90 or x > w - 90 else CREAM) for x in xs]
    img = _crop(90, 60, w - 150, colour=BLUE, ink=ink)
    assert icon_split(img, name, xs) is None
    assert _kills(img, name, xs) == []


def test_a_menu_tab_row_is_not_a_kill() -> None:
    """Three tabs far apart in one box: the widest gap splits it, but the left half holds an
    empty stretch of its own between two tabs, and so it is no name."""
    img = np.zeros((H, 340, 3), np.uint8)
    chars: list[tuple[str, float]] = []
    for word, x0, x1 in (("ZUNO", 5, 50), ("KARVE", 105, 160), ("TESSAMINEX", 235, 340)):
        img[:, x0 - 5 : x1] = ORANGE
        for i, ch in enumerate(word):
            x = x0 + i * PITCH + PITCH / 2
            chars.append((ch, x))
            img[8:22, int(x) - 1 : int(x) + 1] = WHITE
    chars.insert(9, (" ", 197.5))  # OCR writes the spaces between tabs
    chars.insert(4, (" ", 77.5))
    text, xs = "".join(c for c, _ in chars), [x for _, x in chars]
    assert _kills(img, text, xs) == []


def test_an_unspaced_menu_tab_row_is_main_s_width_cut_kill() -> None:
    """The same tabs with no space written between them: the break in the gap is unspaced, so
    the line is cut by width and judged by the text only, as on main. That is a kill (#1596)."""
    img = np.zeros((H, 340, 3), np.uint8)
    chars: list[tuple[str, float]] = []
    for word, x0, x1 in (("ZUNO", 5, 50), ("KARVE", 105, 160), ("TESSAMINEX", 235, 340)):
        img[:, x0 - 5 : x1] = ORANGE
        for i, ch in enumerate(word):
            x = x0 + i * PITCH + PITCH / 2
            chars.append((ch, x))
            img[8:22, int(x) - 1 : int(x) + 1] = WHITE
    text, xs = "".join(c for c, _ in chars), [x for _, x in chars]
    assert _kills(img, text, xs) == [("ZUNOKARVETE", "SSAMINEX")]


@pytest.mark.parametrize(
    ("right", "kill"), [([ORANGE, BLUE], False), ([ORANGE, ORANGE, ORANGE, ORANGE, BLUE], True)]
)
def test_a_half_must_be_mostly_one_colour(right: list[Colour], kill: bool) -> None:
    """Half of one colour and half of another is no name; four fifths of one is."""
    assert (Row("Kipper", "Alderan", colour=right).kill() is not None) == kill


@pytest.mark.parametrize(("letters", "kill"), [(32, True), (33, False)])
def test_a_half_is_at_most_32_letters_and_digits(letters: int, kill: bool) -> None:
    victim = ("Quillmarsh" * 4)[:letters]
    assert (Row("Kipper", victim).kill() is not None) == kill


def test_a_half_of_many_words_with_a_vehicle_is_a_name() -> None:
    """OCR splits names into words and a vehicle in brackets adds more: three to eight words
    are one name (the old rule took one or two)."""
    row = Row("Kip Rowan Alder Fen (Lark II)", "Mox Tarn Wick Hale (Fen K4)", bar=True)
    want = ("KipRowanAlderFen", "MoxTarnWickHale")
    assert _flat(row.kill()) == want
    assert _flat(row.kill(spaces=False)) == want


# ------------------------------------------------ hue, blank columns and the trim (#1575)

Seg = tuple[str, Any, Any, bool]


def _hue(deg: float, s: float = 0.8, v: float = 0.95) -> Colour:
    """The BGR colour of hue ``deg`` (OpenCV keeps it to 2 degrees)."""
    px = np.array([[[round(deg / 2) % 180, round(s * 255), round(v * 255)]]], np.uint8)
    b, g, r = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def T(text: str, hue: float | Colour | None, thin: bool = False) -> Seg:
    """Characters of a name in a plate of hue ``hue`` (None: dark, no colour; Colour: pale);
    10 px each; ``thin``: only the 2 middle columns of each are coloured, as a thin glyph."""
    return ("t", text, hue, thin)


def F(width: int, colour: Colour | None = None) -> Seg:
    """``width`` px without characters in ``colour`` (None: dark)."""
    return ("f", width, colour, False)


def _strip(*parts: Seg) -> tuple[np.ndarray, str, list[float]]:
    """A kill line crop of the ``parts`` side by side, its text and the x of each character."""
    cols: list[Colour] = [BLACK] * 5
    text, xs = "", []
    icons: list[int] = []
    for kind, what, colour, thin in parts:
        if kind == "i":
            icons.append(len(cols) + (what - ICON_W) // 2)
        if kind in "fi":
            cols += [colour or BLACK] * what
            continue
        paint = BLACK if colour is None else colour if isinstance(colour, tuple) else _hue(colour)
        for ch in what:
            text += ch
            xs.append(len(cols) + PITCH / 2)
            cols += [BLACK] * 4 + [paint] * 2 + [BLACK] * 4 if thin else [paint] * PITCH
    cols += [BLACK] * 5
    img = np.tile(np.array(cols, np.uint8)[None], (H, 1, 1))
    for x0 in icons:
        _icon(img, x0)
    return img, text, xs


def _names(*parts: Seg) -> tuple[str, str] | None:
    img, text, xs = _strip(*parts)
    kills = _kills(img, text, xs)
    return kills[0] if kills else None


def I(width: int) -> Seg:  # noqa: E743
    """``width`` px without characters, dark, with an icon in the middle."""
    return ("i", width, None, False)


GAP = I(70)
KILLER, VICTIM = T("Kipperwood", 210), T("Alder77", 350)


@pytest.mark.parametrize(
    "hues",
    [(190, 210), (238, 262), (30, 46), (350, 10)],
    ids=["cyan-blue", "blue-purple", "orange-yellow", "red across the wrap"],
)
def test_a_plate_of_one_colour_split_by_a_name_band_edge_is_one_colour(
    hues: tuple[int, int],
) -> None:
    """Hues within 25 degrees of the half's own are one colour, wherever the colour names
    cut (the old share of one named band saw half and half)."""
    names = (T("Alder", hues[0]), T("Wren7", hues[1]))
    assert _names(KILLER, GAP, *names) == ("Kipperwood", "AlderWren7")
    assert _names(*names, GAP, T("Kipperwood", 210)) == ("AlderWren7", "Kipperwood")


def test_a_blue_and_a_purple_blue_name_are_kills() -> None:
    assert _names(T("Kipperwood", 206), GAP, T("Alder77", 250)) == ("Kipperwood", "Alder77")


def test_a_half_the_hue_share_of_two_thirds_exactly_is_a_name() -> None:
    """The far end of the name is another colour (no trim there): 4 of 6 characters of the
    colour pass, 3 of 5 do not."""
    assert _names(KILLER, GAP, T("Alde", 350), T("r7", 120)) == ("Kipperwood", "Alder7")
    assert _names(KILLER, GAP, T("Ald", 350), T("e7", 120)) is None


def test_hue_dist_is_the_angle_between_hues() -> None:
    for a, b, d in [(10, 350, 20), (350, 10, 20), (0, 180, 180), (0, 181, 179), (0, 360, 0)]:
        assert _hue_dist(a, b) == d
    assert _hue_dist(30.0, 55.0) == 25.0 == _hue_dist(55.0, 30.0)


def test_own_hue_is_the_circular_median() -> None:
    assert _own_hue([100.0, 102.0, 104.0]) == 102.0
    assert _own_hue([350.0, 10.0, 10.0]) == 10.0  # not the linear middle, 123
    assert _own_hue([350.0, 350.0, 350.0, 10.0, 12.0]) == 350.0
    assert _own_hue([350.0, 10.0]) == 10.0  # a tie: the first of the equals
    assert _own_hue([100.0, 100.0, 100.0, 100.0, 250.0]) == 100.0


def test_a_hue_exactly_25_degrees_from_the_median_counts_as_the_colour() -> None:
    exact: list[float | None] = [*[125.0] * 12, *[150.0] * 7]
    over: list[float | None] = [*[125.0] * 12, *[151.0] * 7]
    assert _icon_name("Alder7", 3, exact, float(H))
    assert not _icon_name("Alder7", 3, over, float(H))


def test_a_dim_emblem_between_a_tag_and_a_name_is_no_gap() -> None:
    """A grey emblem (not dark: bright pixels, no colour) is wider than 1.2 crop heights
    but the name is still one; it is no empty stretch like the space between menu tabs."""
    emblem = F(40, (140, 140, 140))
    assert _names(T("=QZ=", 210), emblem, T("Kipper", 210), GAP, VICTIM) == ("Kipper", "Alder77")


@pytest.mark.parametrize(("width", "kill"), [(35, True), (36, False)])
def test_a_blank_run_of_1_2_crop_heights_inside_a_half_is_no_name(width: int, kill: bool) -> None:
    got = _names(T("=QZ=", 210), F(width), T("Kipper", 210), GAP, VICTIM)
    assert (got is not None) == kill


def test_blank_columns_are_those_without_a_bright_pixel() -> None:
    img = np.full((H, 4, 3), 89, np.uint8)  # V 89: dim
    img[3, 1] = (90, 90, 90)  # one pixel at V 90
    img[:, 2] = (0, 0, 250)
    assert _blank_columns(img) == [True, False, False, True]
    assert _blank_columns(np.zeros((0, 0, 3), np.uint8)) == []


def test_a_pure_red_name_is_trimmed_like_any_other() -> None:
    img, text, xs = _strip(KILLER, GAP, T("41", 60), T("Alder77", 0))
    sp = icon_split(img, text, xs)
    assert sp is not None and sp.right == "Alder77"


def test_pale_text_glued_to_the_gap_ends_of_both_names_is_trimmed() -> None:
    """A short code after the killer and a number before the victim, both in another colour:
    not part of the names."""
    parts = (KILLER, T("x7", 60), GAP, T("41", 60), VICTIM)
    img, text, xs = _strip(*parts)
    sp = icon_split(img, text, xs)
    assert sp is not None and (sp.left, sp.right) == ("Kipperwood", "Alder77")
    assert _kills(img, text, xs) == [("Kipperwood", "Alder77")]


def test_a_name_made_only_of_foreign_characters_is_no_split() -> None:
    """The side's colour is that of a coloured stretch without characters; the name's own
    letters are another colour: nothing of the name is its own."""
    img, text, xs = _strip(KILLER, GAP, F(150, _hue(120)), VICTIM)
    assert icon_split(img, text, xs) is None
    assert _kills(img, text, xs) == []


def test_thin_glyphs_of_the_names_own_colour_at_the_end_are_kept() -> None:
    img, text, xs = _strip(T("Kipperwood", 210), T("l", 210, thin=True), GAP, VICTIM)
    sp = icon_split(img, text, xs)
    assert sp is not None and sp.left == "Kipperwoodl"


def test_characters_without_colour_at_the_end_are_kept() -> None:
    """OCR put two characters over the dark gap: nothing says they are foreign."""
    img, text, xs = _strip(KILLER, T("ii", None), GAP, VICTIM)
    sp = icon_split(img, text, xs)
    assert sp is not None and sp.left == "Kipperwoodii"
    # ... but past a foreign one they go with it
    img, text, xs = _strip(KILLER, T("x7", 60), T("ii", None), GAP, VICTIM)
    sp = icon_split(img, text, xs)
    assert sp is not None and sp.left == "Kipperwood"


@pytest.mark.parametrize(
    ("parts", "want"),
    [
        (
            (
                KILLER,
                GAP,
                T("WXYZ", _hue(213, s=0.15, v=0.7)),
                T("ABC", 213),
                T("DEF", _hue(213, s=0.15, v=0.7)),
                T("GHI", 25),
                F(200, _hue(25)),
            ),
            ("Kipperwood", "WXYZABCDEFGHI"),
        ),
        (
            (
                F(200, _hue(25)),
                T("GHI", 25),
                T("DEF", _hue(213, s=0.15, v=0.7)),
                T("ABC", 213),
                T("WXYZ", _hue(213, s=0.15, v=0.7)),
                GAP,
                VICTIM,
            ),
            ("GHIDEFABCWXYZ", "Alder77"),
        ),
    ],
    ids=["victim", "killer"],
)
def test_a_name_with_few_own_coloured_letters_is_kept_whole_in_either_direction(
    parts: tuple[Seg, ...], want: tuple[str, str]
) -> None:
    """Three matching letters cannot justify cutting text when the side background dominates (#1615)."""
    img, text, xs = _strip(*parts)
    assert _kills(img, text, xs) == [want]


def test_a_name_the_trim_leaves_too_short_is_no_kill() -> None:
    parts = (KILLER, GAP, T("41", 60), T("Zo", 350), F(60, _hue(350)))
    img, text, xs = _strip(*parts)
    sp = icon_split(img, text, xs)
    assert sp is not None and sp.right == "Zo"
    assert _kills(img, text, xs) == []
    # the same line with a three letter name is one
    assert _names(KILLER, GAP, T("41", 60), T("Zoe", 350), F(50, _hue(350))) == (
        "Kipperwood",
        "Zoe",
    )


def test_without_positions_the_names_are_not_trimmed() -> None:
    img, text, _ = _strip(KILLER, T("x7", 60), GAP, T("41", 60), VICTIM)
    sp = icon_split(img, text, None)
    assert sp is not None and sp.left + sp.right == text  # every character kept


def test_two_name_boxes_are_not_trimmed_by_colour() -> None:
    img = np.full((H, 420, 3), 25, np.uint8)
    img[:, 0:60] = BLUE
    img[:, 60:100] = _hue(60)
    img[:, 190:290] = ORANGE
    evs = _two_boxes(img, (0, 100, "Kipper41"), (190, 290, "Alderan"))
    assert [(e["killer"], e["victim"]) for e in evs if e["type"] == "kill"] == [
        ("Kipper41", "Alderan")
    ]


def _blocks(*states: float | None) -> list[float | None]:
    """The column hues of characters 10 px each (one state per character)."""
    return [s for s in states for _ in range(PITCH)]


_TRIM = [
    # text, per-character hue, own, span, from_end, expected span
    ("Kip41", (100, 100, 100, 200, 200), (0, 5), True, (0, 3)),
    ("41Kip", (200, 200, 100, 100, 100), (0, 5), False, (2, 5)),
    ("Kip41", (100, 100, 100, 200, 200), (0, 5), False, (0, 5)),  # the far end: own first
    ("Kipii", (100, 100, 100, None, None), (0, 5), True, (0, 5)),  # none ones are kept
    ("Kip4i", (100, 100, 100, 200, None), (0, 5), True, (0, 3)),  # ... but not past a foreign
    (
        "KipperwoodMk.II",
        (100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 200, 200, None, 200, 200),
        (0, 15),
        True,
        (0, 10),
    ),  # hue-less punctuation after a foreign suffix is trimmed with the suffix
    (
        "Kipperwoodx..",
        (100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 200, None, None),
        (0, 13),
        True,
        (0, 10),
    ),  # pale punctuation glued to a name is trimmed when own-colour evidence is strong
    ("41ii", (200, 200, None, None), (0, 4), True, (0, 0)),  # no own character: none
    ("iiKip", (None, None, 100, 100, 100), (0, 5), False, (0, 5)),
    ("ab", (200, 200), (0, 2), True, (0, 2)),  # under 3 characters: told nothing
    ("Kip41", (100, 100, 100, 200, 200), (0, 0), True, (0, 0)),  # an empty span
]


@pytest.mark.parametrize(
    ("states", "from_end"),
    [
        ((25, 25, 25, None, None, None, 213, 213, 213, None, None, None, None), True),
        ((None, None, None, None, 213, 213, 213, None, None, None, 25, 25, 25), False),
    ],
    ids=["killer", "victim"],
)
def test_trim_to_colour_keeps_a_name_with_too_few_own_coloured_letters(
    states: tuple[float | None, ...], from_end: bool
) -> None:
    """Three own-coloured letters out of thirteen cannot justify cutting the name (#1615)."""
    text = "abcdefghijklm"
    xs = [5.0 + PITCH * i for i in range(len(text))]
    assert _trim_to_colour(text, xs, (0, len(text)), _blocks(*states), 25.0, from_end) == (
        0,
        len(text),
    )


@pytest.mark.parametrize(("text", "states", "span", "from_end", "want"), _TRIM)
def test_trim_to_colour_drops_foreign_characters_at_the_gap_end(
    text: str,
    states: tuple[float | None, ...],
    span: tuple[int, int],
    from_end: bool,
    want: tuple[int, int],
) -> None:
    xs = [5.0 + PITCH * i for i in range(len(text))]
    assert _trim_to_colour(text, xs, span, _blocks(*states), 100.0, from_end) == want


def test_trim_to_colour_judges_a_character_by_half_of_its_coloured_columns() -> None:
    """A character with 6 of 10 columns near the colour, or 5, is its own; 4 of 10 is foreign
    and goes (the characters before it are own)."""
    for near, want in [(6, (0, 4)), (5, (0, 4)), (4, (0, 3))]:
        hues = [*_blocks(100, 100, 100), *[100.0] * near, *[200.0] * (10 - near)]
        assert _trim_to_colour("Kipx", [5.0, 15.0, 25.0, 35.0], (0, 4), hues, 100.0, True) == want


# ------------------------------------------- the icon in the gap (#1575, owner's answer Q203 a)
#
# Two coloured names 3 h wide, a dark gap 2 h wide, characters at a 0.5 h pitch over the names.
# A line with positions is an icon line only when the gap holds a shape OCR did not read as
# letters: its widest light part is at least 0.4 h wide and at most 0.24 of it lies under
# character boxes.

HEIGHTS = [24, 48]


class Line:
    """A crop of height ``h``: the names, the gap and what ``draw`` puts in it, with the text
    and the x of each character: 6 over each name, and ``extra`` ``(x, char)`` over the gap.
    The names step across the gap with no space between them (an unspaced break in the gap,
    #1596); ``spaced`` writes a space at each break in the gap instead, as OCR does for most
    rows without an icon: before and after the ``extra`` characters, or one in the middle."""

    def __init__(
        self,
        h: int,
        draw: Any = None,
        extra: list[tuple[int, str]] | None = None,
        spaced: bool = False,
    ):
        self.h = h
        self.gap = (3 * h, 5 * h)
        self.img = np.zeros((h, 8 * h, 3), np.uint8)
        self.img[:, : 3 * h] = BLUE
        self.img[:, 5 * h :] = ORANGE
        if draw:
            draw(self.img, self.gap[0], h)
        half = h // 4
        chars = [(c, half + i * h // 2) for i, c in enumerate("Kipper")]
        mid = [(c, x) for x, c in extra or []]
        if spaced and not any(c == " " for c, _ in mid):
            mid = [(" ", 3 * h + 1), *mid, (" ", 5 * h - 1)] if mid else [(" ", 4 * h)]
        chars += mid
        chars += [(c, 5 * h + half + i * h // 2) for i, c in enumerate("Alder7")]
        self.text = "".join(c for c, _ in chars)
        self.xs = [float(x) for _, x in chars]

    def split(self) -> IconSplit | None:
        return icon_split(self.img, self.text, self.xs)


def _solid(w: float, hh: float = 0.6, colour: Colour = WHITE) -> Any:
    """A shape ``w`` h wide, ``hh`` h tall, in the middle of the gap."""

    def draw(img: np.ndarray, x0: int, h: int) -> None:
        pw, ph = round(w * h), round(hh * h)
        x, y = x0 + (2 * h - pw) // 2, (h - ph) // 2
        img[y : y + ph, x : x + pw] = colour

    return draw


def _shape_right(h: int, w: float) -> int:
    """The right edge (exclusive) of the :func:`_solid` shape of width ``w`` h."""
    pw = round(w * h)
    return 3 * h + (2 * h - pw) // 2 + pw


def _outline(img: np.ndarray, x0: int, h: int) -> None:
    pw, ph = round(1.5 * h), round(0.6 * h)
    x, y = x0 + (2 * h - pw) // 2, (h - ph) // 2
    cv2.rectangle(img, (x, y), (x + pw - 1, y + ph - 1), WHITE, 1)


def _glyphs(img: np.ndarray, x0: int, h: int) -> None:
    """White glyphs 0.3 h wide at a 0.5 h pitch across the gap."""
    for i in range(4):
        x = x0 + i * h // 2 + h // 8
        img[h // 4 : 3 * h // 4, x : x + round(0.3 * h)] = WHITE


def _band(img: np.ndarray, x0: int, h: int) -> None:
    """A bright band over the whole gap and the crop's full height, with dark words in it."""
    img[:, x0 : x0 + 2 * h] = (200, 200, 200)
    for i in range(4):
        x = x0 + i * h // 2 + h // 8
        img[h // 4 : 3 * h // 4, x : x + round(0.3 * h)] = BLACK


def _narrow_band(img: np.ndarray, x0: int, h: int) -> None:
    """A bright band 0.8 h wide and the crop's full height inside the gap."""
    x = x0 + h // 2
    img[:, x : x + round(0.8 * h)] = (200, 200, 200)


def _glyph_xs(h: int) -> list[tuple[int, str]]:
    """A character on each of the 4 glyphs, set off from the names by a space each (so that
    they are a run of their own inside the gap, not a name's end)."""
    on = [(3 * h + i * h // 2 + h // 8 + round(0.15 * h), "ab"[i % 2]) for i in range(4)]
    return [(3 * h + 1, " "), *on, (5 * h - 1, " ")]


def _over_shape(h: int, w: float, k: int) -> list[tuple[int, str]]:
    """One character whose box (0.5 h wide) lies ``k`` px over the right end of the shape."""
    return [(_shape_right(h, w) - k + h // 4, "x")]


@pytest.mark.parametrize("h", HEIGHTS)
@pytest.mark.parametrize(
    "case",
    [
        "solid",
        "outline",
        "solid with a stray character at its edge",
        "coloured icon",
    ],
)
def test_a_shape_in_the_gap_that_no_character_covers_splits_the_line(h: int, case: str) -> None:
    line = {
        "solid": Line(h, _solid(1.2)),
        "outline": Line(h, _outline),
        # the box of one character covers 0.2 of the shape's columns
        "solid with a stray character at its edge": Line(
            h, _solid(1.2), _over_shape(h, 1.2, round(0.2 * round(1.2 * h)))
        ),
        # dark enough to count by colour only (grey 32, 22 over the gap's grey), and under 0.3 h
        # tall so that its columns do not count as a name's colour
        "coloured icon": Line(h, _solid(1.2, hh=0.25, colour=(95, 0, 0))),
    }[case]
    sp = line.split()
    assert isinstance(sp, IconSplit)
    assert (sp.left, sp.right)[0].startswith("Kipper") and sp.right.endswith("Alder7")


@pytest.mark.parametrize("h", HEIGHTS)
@pytest.mark.parametrize(
    "case",
    [
        "glyphs read by OCR",
        "blob under characters",
        "empty gap",
        "full-height band",
        "narrow full-height band",
    ],
)
def test_a_gap_without_an_unread_shape_is_no_icon_line(h: int, case: str) -> None:
    line = {
        # white glyphs 0.3 h wide, each with its character: text, not an icon
        "glyphs read by OCR": Line(h, _glyphs, _glyph_xs(h), spaced=True),
        # one joined blob 1.0 h wide, 3 characters over it (their boxes cover all of it)
        "blob under characters": Line(
            h,
            _solid(1.0),
            [(_shape_right(h, 1.0) - h + h // 2 * i + h // 4, "abc"[i]) for i in range(3)],
            spaced=True,
        ),
        "empty gap": Line(h, spaced=True),
        # the band is the background: the dark words in it are read as the text they are
        "full-height band": Line(h, _band, _glyph_xs(h), spaced=True),
        # 0.8 h wide from the crop's top row to its bottom row, no characters over it: it is
        # light against the gap's median, but as tall as the crop it is background
        "narrow full-height band": Line(h, _narrow_band, spaced=True),
    }[case]
    assert line.split() is None


@pytest.mark.parametrize("h", HEIGHTS)
def test_the_same_lines_are_cut_by_width_without_positions(h: int) -> None:
    """The width cut (no ``xs``) needs no shape in the gap: an empty one splits."""
    line = Line(h)
    sp = icon_split(line.img, line.text, None)
    assert isinstance(sp, IconSplit)
    assert sp.left + sp.right == line.text


@pytest.mark.parametrize("h", HEIGHTS)
@pytest.mark.parametrize("over", [False, True], ids=["under 0.4 h", "0.4 h"])
def test_a_part_must_be_at_least_0_4_crop_heights_wide(h: int, over: bool) -> None:
    px = int(0.4 * h) + 1 if over else int(0.4 * h)  # 24: 9 or 10, 48: 19 or 20 (0.4 h: 9.6, 19.2)

    def draw(img: np.ndarray, x0: int, h: int) -> None:
        img[h // 5 : 4 * h // 5, x0 + h : x0 + h + px] = WHITE

    assert (Line(h, draw, spaced=True).split() is not None) == over


@pytest.mark.parametrize("h", HEIGHTS)
@pytest.mark.parametrize("over", [False, True], ids=["0.24", "over 0.24"])
def test_at_most_0_24_of_the_part_may_lie_under_characters(h: int, over: bool) -> None:
    pw = round(1.2 * h)
    k = int(0.24 * pw) + (1 if over else 0)  # 24: 6 or 7 of 29, 48: 13 or 14 of 58 px
    assert (k / pw > 0.24) == over
    line = Line(h, _solid(1.2), _over_shape(h, 1.2, k), spaced=True)
    assert (line.split() is None) == over


@pytest.mark.parametrize("h", HEIGHTS)
def test_a_tiny_mark_is_no_icon_and_does_not_change_the_widest_part(h: int) -> None:
    """A mark far narrower than an icon is no icon by itself, and next to a real one the
    line is still split by that one."""
    mark = max(1, int(0.08 * h))  # square, well under the width of an icon

    def only(img: np.ndarray, x0: int, h: int) -> None:
        img[h // 2 : h // 2 + mark, x0 + h : x0 + h + mark] = WHITE

    def both(img: np.ndarray, x0: int, h: int) -> None:
        _solid(1.2)(img, x0, h)
        only(img, x0 + h // 3, h)

    assert Line(h, only, spaced=True).split() is None
    assert isinstance(Line(h, both).split(), IconSplit)


# --------------------------------------------------------------------------- the fallback


@pytest.mark.parametrize("xs_of", [lambda n: None, lambda n: [5.0] * (n - 1)])
def test_without_positions_the_line_is_cut_by_width_and_logged_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, xs_of: Any
) -> None:
    """No positions (or ones that do not fit the text): the cut at the gap's share of the
    width, and one DEBUG line for the whole run."""
    monkeypatch.setattr(feed_parser, "_NO_POSITIONS", [])
    img = Row("Alder", "Boxer7").img
    text = "AlderBoxer7"
    with caplog.at_level(logging.DEBUG, logger=feed_parser.logger.name):
        for _ in range(2):
            assert _kills(img, text, xs_of(len(text))) == [("Alder", "Boxer7")]
    notes = [r for r in caplog.records if "without character positions" in r.getMessage()]
    assert len(notes) == 1 and notes[0].levelno == logging.DEBUG


# ------------------------------------------------------------ two boxes read on their own


def _two_boxes(img: np.ndarray, a: tuple[int, int, str], b: tuple[int, int, str]) -> list[dict]:
    """The events of a row OCR read as two name boxes ``(x0, x1, text)`` (no positions)."""
    items = [([[x0, 0], [x1, 0], [x1, H], [x0, H]], text, 0.95) for x0, x1, text in (a, b)]
    return FeedParser(ICON, (), 1.0).parse(img, items)


def test_a_two_tone_tag_and_name_box_read_on_its_own_is_a_kill() -> None:
    """A green tag glued to a blue name in one box, then an orange box: the two-box path
    judges the names by their text, not by one colour per box."""
    img = np.full((H, 420, 3), 25, np.uint8)
    img[:, 0:45] = (60, 200, 60)
    img[:, 45:110] = BLUE
    img[:, 190:290] = ORANGE
    evs = _two_boxes(img, (0, 110, "[QZ]Kipper"), (190, 290, "Alderan"))
    assert [(e["killer"], e["victim"]) for e in evs if e["type"] == "kill"] == [
        ("Kipper", "Alderan")
    ]


def test_a_name_box_and_a_three_word_notice_box_are_no_kill() -> None:
    """A blue name, an icon, then white notice text of three words: not a kill."""
    cv2 = pytest.importorskip("cv2")
    img = np.full((H, 420, 3), 25, np.uint8)
    cv2.putText(img, "Kipper", (5, 22), cv2.FONT_HERSHEY_DUPLEX, 0.7, BLUE, 2)
    cv2.rectangle(img, (100, 10), (140, 20), WHITE, -1)
    cv2.putText(img, "planted the bomb", (170, 22), cv2.FONT_HERSHEY_DUPLEX, 0.7, WHITE, 1)
    assert _two_boxes(img, (0, 95, "Kipper"), (165, 410, "planted the bomb")) == []


# --------------------------------------------------------------------------- the engine


class _Rec:
    """A RapidOCR stand-in whose recogniser gives the positions of "Kip Rowan"."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def load_img(self, img: Any) -> Any:
        return img

    def preprocess(self, img: Any) -> tuple[Any, None, None]:
        if self.fail:
            raise AttributeError("preprocess")
        return img, None, None

    def text_rec(self, img: Any, return_word_box: bool) -> tuple[list, None]:
        assert return_word_box
        cols = [[0, 1, 2], [4, 5, 6, 7, 8]]
        words = [["K", "i", "p"], ["R", "o", "w", "a", "n"]]
        return [("KipRowan", 0.9, (10.0, words, cols, None, None))], None

    def __call__(self, img: Any, **_kw: Any) -> tuple[list, None]:
        self.calls += 1
        return [("Kip Rowan", 0.9)], None


def test_char_shares_are_the_centres_of_the_characters_as_a_share_of_the_strip() -> None:
    got = _char_shares(_Rec(), np.zeros((20, 100, 3), np.uint8))
    assert got is not None
    ((text, score, shares),) = got
    assert (text, score) == ("KipRowan", 0.9)
    assert shares == pytest.approx([0.05, 0.15, 0.25, 0.45, 0.55, 0.65, 0.75, 0.85])


def test_a_recogniser_without_positions_is_read_by_the_public_call_and_logged_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(ocr_engine, "_SHARES_FAILED", [])
    module = ModuleType("rapidocr_onnxruntime")
    rec = _Rec(fail=True)
    module.RapidOCR = lambda **_kw: rec  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", module)
    monkeypatch.setattr("cutpoint.memguard.check", lambda *_a, **_k: None)
    engine = OcrEngine(lanes=1)
    bgr = np.zeros((40, 200, 3), np.uint8)
    with caplog.at_level(logging.DEBUG, logger=ocr_engine.logger.name):
        for _ in range(2):
            xs: list = []
            items = engine.read_rows(bgr, [(5, 0, 25, 100)], 0.5, xs=xs)
            assert [t for _, t, _ in items] == ["Kip Rowan"] and xs == [None]
    assert rec.calls == 2
    assert len([r for r in caplog.records if "no character positions" in r.getMessage()]) == 1


@pytest.mark.slow
def test_rapidocr_gives_one_position_per_character_and_the_public_calls_text() -> None:
    """Guard of the private steps :func:`_char_shares` calls: a RapidOCR that changes them
    fails here, not as icon lines silently cut by width."""
    pytest.importorskip("rapidocr_onnxruntime")
    import cv2  # noqa: PLC0415

    strip = np.zeros((40, 360, 3), np.uint8)
    cv2.putText(strip, "Alder Fen 4271", (10, 28), cv2.FONT_HERSHEY_DUPLEX, 0.8, WHITE, 2)
    engine = OcrEngine(lanes=1)
    with engine._lane() as e:
        got = _char_shares(e, strip)
        plain, _ = e(strip, use_det=False, use_cls=False, use_rec=True)
    assert got is not None and plain
    ((text, score, shares),) = got
    assert (text, score) == (plain[0][0], plain[0][1])
    assert text.strip() and len(shares) == len(text)
    assert all(0 < a < b < 1 for a, b in itertools.pairwise(shares))


# --------------------------------------------------------------------------- the raw cache


def test_the_raw_cache_keeps_the_characters_x_and_replays_them(tmp_path, monkeypatch) -> None:
    """A feed read's ``xs`` are in the raw chunks, and a replay without an engine hands them
    to the parser."""
    _run(tmp_path, monkeypatch, _Engine())
    reads = [
        rec["r"]["feed"]
        for z in sorted(tmp_path.glob("ocr-raw-*/chunk-*.zip"))
        for rec in ocr_raw._decode(z.read_bytes()).frames
        if rec["r"].get("feed", {}).get("g") == "read"
    ]
    assert reads
    for g in reads:
        assert [len(x) for x in g["xs"]] == [len(text) for _, text, _ in g["items"]]

    seen: list[Any] = []
    real = FeedParser.parse

    def spy(self: FeedParser, img: Any, items: Any, xs: Any = None) -> Any:
        seen.append(xs)
        return real(self, img, items, xs)

    monkeypatch.setattr(killfeed, "GENERIC_VERSION", killfeed.GENERIC_VERSION + 1)
    monkeypatch.setattr(FeedParser, "parse", spy)
    _run(tmp_path, monkeypatch, None)  # no engine: replayed from the raw read
    assert seen and all(x and all(isinstance(v, list) for v in x) for x in seen)


def test_each_feed_rows_positions_stay_with_it_when_a_score_zone_drops_a_row(
    tmp_path, monkeypatch
) -> None:
    """A score region over the first feed row removes that row's item; the parser still gets
    one list of positions per remaining item, live and replayed (rows of 3, 4 and 3 letters,
    the dropped one has 5)."""
    zone = (1400, 50, 100, 40)  # over "Orrin" only

    class Engine(_Engine):
        def _boxes(self, crop: np.ndarray) -> list[tuple[str, list[list[float]]]]:
            if crop.shape[:2] != (zone[3], zone[2]):
                return super()._boxes(crop)
            self.calls += 1
            return [
                (
                    text,
                    [
                        [x - zone[0], y - zone[1]],
                        [x - zone[0] + 60, y - zone[1]],
                        [x - zone[0] + 60, y - zone[1] + 24],
                    ],
                )
                for text, x, y, _ in _screen(self.t)
                if text == "Orrin"
            ]

    preset = _preset()
    preset["regions"].append(
        {"name": "score", "x": zone[0], "y": zone[1], "w": zone[2], "h": zone[3], "kind": "score"}
    )
    seen: list[tuple[list[str], Any]] = []
    real = FeedParser.parse

    def spy(self: FeedParser, img: Any, items: Any, xs: Any = None) -> Any:
        seen.append(([t for _, t, _ in items], xs))
        return real(self, img, items, xs)

    monkeypatch.setattr(FeedParser, "parse", spy)
    _run(tmp_path, monkeypatch, Engine(), preset)
    live, seen[:] = list(seen), []
    monkeypatch.setattr(killfeed, "GENERIC_VERSION", killfeed.GENERIC_VERSION + 1)
    _run(tmp_path, monkeypatch, None, preset)  # no engine: replayed from the raw read
    for texts_xs in (live, seen):
        assert texts_xs
        assert all("Orrin" not in texts for texts, _ in texts_xs)
        assert {len(texts) for texts, _ in texts_xs} >= {1, 3}  # rows of different lengths
        for texts, xs in texts_xs:
            assert xs is not None
            assert [len(x) for x in xs] == [len(t) for t in texts]


# --------------------------------------------------------------------------- a rejected gap row


def _parse_line(img: np.ndarray, text: str, xs: list[float]) -> tuple[FeedParser, list[dict]]:
    box = [[0, 0], [img.shape[1], 0], [img.shape[1], img.shape[0]], [0, img.shape[0]]]
    parser = FeedParser(ICON, (), 1.0)
    return parser, parser.parse(img, [(box, text, 0.95)], [xs])


@pytest.mark.parametrize("h", HEIGHTS)
def test_a_row_with_an_icon_gap_the_icon_rule_rejects_gives_no_kill_and_no_notice(h: int) -> None:
    """Coloured names around an uncoloured gap that characters run through (so it holds no
    unread shape) is an icon line without a kill: not a notice either, though its text reads
    as one (#1575)."""
    line = Line(h, _glyphs, _glyph_xs(h))
    assert line.split() is None
    parser, evs = _parse_line(line.img, line.text, line.xs)
    assert evs == []
    assert parser.notice_boxes == []
    # the row has an icon gap: the parser's icon line reports it, with no kill
    box = [[0, 0], [line.img.shape[1], 0], [line.img.shape[1], h], [0, h]]
    names = [(box, line.text, 0.95, line.xs)]
    assert parser._icon_line(line.img, names, line.text, 0.95) == (None, True)


@pytest.mark.parametrize("h", HEIGHTS)
def test_the_same_crop_with_an_icon_in_the_gap_is_a_kill(h: int) -> None:
    line = Line(h, _solid(1.2))
    _, evs = _parse_line(line.img, line.text, line.xs)
    assert [e["type"] for e in evs] == ["kill"]


@pytest.mark.parametrize("h", HEIGHTS)
def test_a_text_row_without_a_gap_is_still_a_notice(h: int) -> None:
    img = np.full((h, 8 * h, 3), 10, np.uint8)
    text = "Kipper left game"
    xs = [float(i * h // 2) for i in range(len(text))]
    parser, evs = _parse_line(img, text, xs)
    assert [e["type"] for e in evs] == ["notice"]
    assert len(parser.notice_boxes) == 1


# --------------------------------------------------------------------------- one row, two cuts (#1596)


def _pale_bracket_row() -> tuple[np.ndarray, str, list[float], list[float]]:
    """One feed row (invented names; the victim has a tag in brackets) read twice with the same raw text and pixels but two sets
    of character positions: the first cuts it right, the second cuts the killer inside its name
    ("Corva|@Tilbury") and leads the victim with the pale weapon text, which is left out of the
    victim's name as far over the gap (#1349; before it, its bracket group made the name "Hx7")."""
    killer, shell, victim = "Corva@Tilbury", "Hx7(Ap)", "Brisko(Fen4)"
    wa = PITCH * len(killer) + 10
    gap = ICON_W + 20 + PITCH * len(shell) + 15
    wb = PITCH * len(victim) + 10
    img = _crop(wa, gap, wb, icon_at=10)
    img[:, 5 + PITCH * 5 : wa] = (60, 60, 60)  # the killer's letters after the 5th on terrain
    text = killer + " " + shell + victim  # the OCR dropped the space before the victim
    shell_x0 = wa + gap - 70  # the last weapon character 1.5 pitch before the victim
    xs = [5 + i * PITCH + PITCH / 2 for i in range(len(killer))] + [wa + 50.0]
    xs += [shell_x0 + i * PITCH + PITCH / 2 for i in range(len(shell))]
    xs += [wa + gap + 5 + i * PITCH + PITCH / 2 for i in range(len(victim))]
    for x, ch in zip(xs, text, strict=True):
        if ch.strip():
            img[8:22, int(x) - 1 : int(x) + 1] = CREAM if shell_x0 <= x < wa + gap else WHITE
    k = len(killer) + 1 + len(shell)  # the victim's first character
    first = xs[:k] + [x + 3 for x in xs[k:]]  # the weapon->victim step 1.8 pitch
    second = list(xs)
    second[5 : len(killer)] = [x + 8 for x in second[5 : len(killer)]]  # "@" one column late
    second[k:] = [x - 2 for x in second[k:]]  # the weapon->victim step 1.3 pitch
    return img, text, first, second


def test_a_row_read_again_with_another_cut_stays_one_kill() -> None:
    img, text, first, second = _pale_bracket_row()
    tracker = EventTracker(PERSIST_S, FUZZY)
    reads = []
    for t, xs in ((238.7, first), (244.0, second)):
        _, evs = _parse_line(img, text, xs)
        assert [e["type"] for e in evs] == ["kill"]
        reads.append(evs[0])
        e = dict(evs[0])
        tracker.see(t, e.pop("type"), e.pop("key"), exclusive=True, region="feed", **e)
        tracker.keep_alive(tracker.events, t + 1.0)  # the row stays on screen between reads
    # the cuts differ (the test would prove nothing otherwise), the raw text does not
    assert reads[0]["killer"] == "Corva@Tilbury" and reads[0]["victim"] == "Brisko"
    # the pale weapon text over the gap is no part of the victim's name in either read (#1349)
    assert len(reads[1]["killer"]) == 5 and reads[1]["victim"] == "Brisko"
    assert reads[0]["raw"] == reads[1]["raw"]
    kills = [e for e in tracker.events if e["type"] == "kill"]
    assert len(kills) == 1
    assert (kills[0]["killer"], kills[0]["victim"]) == ("Corva@Tilbury", "Brisko")
    assert kills[0]["sightings"] == 2


def _see_line(tracker: EventTracker, t: float, killer: str, victim: str, raw: str) -> None:
    tracker.see(
        t,
        "kill",
        killer,
        exclusive=True,
        region="feed",
        entry="icon",
        killer=killer,
        victim=victim,
        raw=raw,
        confidence=0.9,
    )


def test_two_identical_rows_in_one_frame_stay_two_kills() -> None:
    tracker = EventTracker(PERSIST_S, FUZZY)
    for _ in range(2):
        _see_line(tracker, 10.0, "Corva", "Brisko", "Corva Hx7 Brisko")
    assert len(tracker.events) == 2
    _see_line(tracker, 11.0, "Corva", "Brisko", "Corva Hx7 Brisko")  # the next frame: a repeat
    assert len(tracker.events) == 2


@pytest.mark.parametrize("raw", ["", "   ", None])
def test_an_empty_raw_never_matches_through_the_raws(raw: str | None) -> None:
    tracker = EventTracker(PERSIST_S, FUZZY)
    _see_line(tracker, 10.0, "Corva", "Brisko", raw)  # type: ignore[arg-type]
    _see_line(tracker, 11.0, "Mirel", "Tolga", raw)  # type: ignore[arg-type]
    assert len(tracker.events) == 2
    assert all(not e["_raws"] for e in tracker.events)


def test_the_raws_stay_out_of_the_tracked_event_dicts() -> None:
    tracker = EventTracker(PERSIST_S, FUZZY)
    _see_line(tracker, 10.0, "Corva", "Brisko", "Corva Hx7 Brisko")
    _see_line(tracker, 11.0, "Corva", "Brisko", "Corva Hx7 Brisko")
    out = tracker.finish()
    assert len(out) == 1 and out[0]["sightings"] == 2
    assert not any(k.startswith("_") for k in out[0])


# ------------------------------------------- the gated fallback to the width cut (#1596)
#
# A rejected icon line (no unread shape in its gap) is still cut by width and judged by its
# text as before #1575 when OCR wrote no space at a break whose middle lies in the gap: on a
# small source a narrow icon is mostly covered by the boxes of name letters that lost their
# colour. Rows with a written space at the break, or with no break in the gap, stay no kill.

SMALL = [(22, 8), (30, 10)]  # (row height, character pitch)


def _synth(case: str, h: int, pitch: int) -> tuple[np.ndarray, str, list[float]]:
    """An icon row of invented names, as a recogniser reads a small source.
    over: letters read over a narrow icon, no space (the icon is mostly under their boxes).
    reach: the left name's colourless tail ``(K7)`` runs into the gap and touches the icon.
    thru: no icon; the right name's colourless tag starts at the gap, read through it."""
    y0, y1 = int(0.27 * h), int(0.73 * h)
    chars: list[tuple[str, float]] = []
    boxes: list[tuple[int, int, Colour]] = []  # name boxes
    ink: list[tuple[int, int]] = []  # letter strokes (white, middle rows)
    icons: list[tuple[int, int]] = []

    def name(s: str, colour: Colour, x: int) -> int:
        boxes.append((x, x + pitch * len(s) + 4, colour))
        for i, ch in enumerate(s):
            cx = x + 2 + i * pitch + pitch / 2
            chars.append((ch, cx))
            ink.append((int(cx) - 1, int(cx) + 1))
        return x + pitch * len(s) + 4

    def tail(s: str, x: int, extra: int) -> int:
        for i, ch in enumerate(s):
            cx = x + 2 + i * pitch + pitch / 2
            chars.append((ch, cx))
            ink.append(
                (int(cx) - pitch // 2 + 1, int(cx) + pitch // 2 + (extra if i in (1, 2) else 1))
            )
        return x + 2 + len(s) * pitch

    if case == "over":
        g0 = name("Varn9Lo", BLUE, 0)
        iw = int(1.3 * h)
        icons.append((g0 + 6, g0 + 6 + iw))
        chars += [("AQ7"[k], g0 + 6 + 0.25 * iw + k * pitch) for k in range(3)]
        name("Brisko", ORANGE, g0 + 6 + iw + 6)
    elif case == "reach":
        g0 = name("Tilbury", BLUE, 0)
        t1 = tail("(K7)", g0, 1)
        icons.append((t1, t1 + int(0.6 * h)))
        name("Corvane", ORANGE, t1 + int(0.6 * h) + 3)
    else:
        x = name("Halden", BLUE, 0)
        chars.append((" ", x + 1))
        x = tail("=Ka=", x + int(0.35 * pitch) - 2, 0) + 2
        name("Ostrava", ORANGE, x)
    width = max(b for _, b, _ in boxes) + 4
    img = np.full((h, width, 3), BLACK, np.uint8)
    for a, b, colour in boxes:
        img[:, a:b] = colour
    for a, b in ink:
        img[y0:y1, max(0, a) : b] = WHITE
    for a, b in icons:
        img[int(0.3 * h) : int(0.7 * h), a:b] = WHITE
    return img, "".join(c for c, _ in chars), [float(x) for _, x in chars]


def _kills_of(img: np.ndarray, text: str, xs: list[float] | None) -> list[tuple[str, str]]:
    w, h = img.shape[1], img.shape[0]
    item = ([[0, 0], [w, 0], [w, h], [0, h]], text, 0.95)
    evs = FeedParser(ICON, (), 1.0).parse(img, [item], [xs])
    return [(e["killer"], e["victim"]) for e in evs if e["type"] == "kill"]


@pytest.mark.parametrize(("h", "pitch"), SMALL)
@pytest.mark.parametrize(
    ("case", "kill"),
    [
        ("reach", [("Tilbury", "7)Corvane")]),
        ("over", [("Varn9LoAQ", "7Brisko")]),
        ("thru", []),
    ],
)
def test_the_fallback_judges_an_unspaced_break_in_the_gap_as_before_1575(
    h: int, pitch: int, case: str, kill: list[tuple[str, str]]
) -> None:
    """reach: a name run reaching into the gap without a space, an icon touching it; over:
    letters read over a narrow icon without a space: both are kills, with the names of the width
    cut, which is what the line gave before #1575 (its cut is by width, not at the letters). thru: a row with no icon, whose text is read
    across the gap with no break in it, is still no kill."""
    img, text, xs = _synth(case, h, pitch)
    assert _kills_of(img, text, xs) == kill
    if case != "thru":
        assert _kills_of(img, text, None) == kill


@pytest.mark.parametrize("h", HEIGHTS)
@pytest.mark.parametrize("case", ["under 0.4 h", "over 0.24"])
def test_a_rejected_line_with_an_unspaced_break_is_cut_by_width(h: int, case: str) -> None:
    """The lines of the coverage limits, written without a space at the break: the same kill as
    without positions, flagged ``by_width``."""
    if case == "under 0.4 h":
        px = int(0.4 * h)

        def draw(img: np.ndarray, x0: int, h: int) -> None:
            img[h // 5 : 4 * h // 5, x0 + h : x0 + h + px] = WHITE

        line = Line(h, draw)
    else:
        pw = round(1.2 * h)
        line = Line(h, _solid(1.2), _over_shape(h, 1.2, int(0.24 * pw) + 1))
    sp = line.split()
    main = icon_split(line.img, line.text, None)
    assert sp is not None and main is not None and sp.by_width
    assert (sp.left, sp.right) == (main.left, main.right)
    assert _kills_of(line.img, line.text, line.xs) == _kills_of(line.img, line.text, None) != []


def test_a_cut_by_width_line_is_judged_by_its_text_alone() -> None:
    """A rejected line with an unspaced break in its gap keeps main's text rule: a left name of
    three words is no name (at most 2 words a side), whatever its colours say."""
    px = int(0.4 * 24)

    def draw(img: np.ndarray, x0: int, h: int) -> None:
        img[h // 5 : 4 * h // 5, x0 + h : x0 + h + px] = WHITE

    line = Line(24, draw)
    assert _kills_of(line.img, line.text, line.xs) != []  # two words at most: a kill
    chars = list(zip(line.text, line.xs, strict=True))
    for after in (3, 2):  # "Kipper" -> "Ki p per", a space between neighbouring characters
        chars.insert(after, (" ", (chars[after - 1][1] + chars[after][1]) / 2))
    text, xs = "".join(c for c, _ in chars), [x for _, x in chars]
    assert text.startswith("Ki p per")
    sp = icon_split(line.img, text, xs)
    assert sp is not None and sp.by_width
    assert _kills_of(line.img, text, xs) == []


def test_a_line_with_a_shape_in_its_gap_is_not_cut_by_width() -> None:
    sp = Line(24, _solid(1.2)).split()
    assert sp is not None and not sp.by_width


@pytest.mark.parametrize("h", HEIGHTS)
@pytest.mark.parametrize("case", ["empty gap", "narrow full-height band", "glyphs read by OCR"])
def test_a_rejected_line_without_an_unspaced_break_is_no_kill_and_no_notice(
    h: int, case: str
) -> None:
    """Q213: a line whose gap holds no unread shape and no unspaced break gives no kill and
    no notice event."""
    line = {
        "empty gap": Line(h, spaced=True),
        "narrow full-height band": Line(h, _narrow_band, spaced=True),
        "glyphs read by OCR": Line(h, _glyphs, _glyph_xs(h), spaced=True),
    }[case]
    w = line.img.shape[1]
    item = ([[0, 0], [w, 0], [w, h], [0, h]], line.text, 0.95)
    assert FeedParser(ICON, (), 1.0).parse(line.img, [item], [line.xs]) == []


@pytest.mark.parametrize(
    ("text", "xs", "span", "want"),
    [
        # a space written at the break: False
        ("Kip Alder", [5.0, 15.0, 25.0, 55.0, 65.0, 75.0, 85.0, 95.0, 105.0], (30, 50), False),
        # no space, the middle of the step (25 to 75: 50) in the gap
        ("KipAlder", [5.0, 15.0, 25.0, 75.0, 85.0, 95.0, 105.0, 115.0], (30, 60), True),
        # no space, the middle (50) is outside the gap
        ("KipAlder", [5.0, 15.0, 25.0, 75.0, 85.0, 95.0, 105.0, 115.0], (60, 80), False),
        # text too short to have two runs
        ("Ki", [5.0, 15.0], (0, 20), False),
    ],
)
def test_unread_break(text: str, xs: list[float], span: tuple[int, int], want: bool) -> None:
    assert _unread_break(text, xs, *span) is want
