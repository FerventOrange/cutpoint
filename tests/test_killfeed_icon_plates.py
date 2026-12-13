"""Icon kill lines whose icon and victim's name sit on coloured plates while the killer's name
is drawn without colour (#1789): :func:`~cutpoint.events.feed_parser.icon_gap` finds no gap in
them, so one OCR box is cut at the widest step between its characters when that step holds an
icon on a plate. Synthetic crops, invented names, character positions as OCR would give them."""

from __future__ import annotations

import numpy as np
import pytest

from cutpoint.events import feed_parser
from cutpoint.events.feed_parser import FeedParser, icon_gap, plate_split

Colour = tuple[int, int, int]
GREY, GREEN, RED = (60, 60, 60), (120, 160, 40), (50, 50, 200)  # BGR
BLUE, ORANGE, BLACK, WHITE = (230, 140, 30), (30, 140, 240), (10, 10, 10), (255, 255, 255)
ICON = {"row_notices": True}  # a discovered icon feed's preset ``feed``
H = 30
PITCH = 10  # px a character takes
GAP = 70  # px between the killer's name and the victim's plate


def _row(
    left: str,
    right: str,
    killer_bg: Colour = GREY,
    plate: Colour = GREEN,
    victim_bg: Colour = RED,
    icon: bool = True,
) -> tuple[np.ndarray, str, list[float]]:
    """A kill line crop, its text read as one box with no space at the icon, and the x of each
    character: white ``left`` on ``killer_bg``, a white icon (unless not ``icon``) on a
    ``plate`` ``GAP`` px wide, and white ``right`` on ``victim_bg``."""
    wa, wb = PITCH * len(left) + 10, PITCH * len(right) + 10
    img = np.zeros((H, wa + GAP + wb, 3), np.uint8)
    img[:, :wa] = killer_bg
    img[:, wa : wa + GAP] = plate
    img[:, wa + GAP :] = victim_bg
    if icon:
        img[6:24, wa + 17 : wa + 53] = WHITE
    xs: list[float] = []
    for s, x0 in ((left, 0), (right, wa + GAP)):
        for i in range(len(s)):
            x = x0 + 5 + i * PITCH + PITCH / 2
            xs.append(x)
            img[8:22, int(x) - 1 : int(x) + 1] = WHITE
    return img, left + right, xs


def _events(img: np.ndarray, text: str, xs: list[float]) -> list[dict]:
    w = img.shape[1]
    item = ([[0, 0], [w, 0], [w, H], [0, H]], text, 0.95)
    return FeedParser(ICON, (), 1.0).parse(img, [item], [xs])


def _kills(evs: list[dict]) -> list[tuple[str, str]]:
    return [(e["killer"], e["victim"]) for e in evs if e["type"] == "kill"]


def test_an_icon_on_a_plate_splits_one_box_into_a_kill() -> None:
    img, text, xs = _row("Kipwren", "Ashmoor")
    assert icon_gap(img) is None  # the layout the coloured-gap rule cannot read
    evs = _events(img, text, xs)
    assert _kills(evs) == [("Kipwren", "Ashmoor")]
    ev = evs[0]
    assert (ev["entry"], ev["victim_hue"]) == ("icon", "red")


def test_a_written_space_at_the_icon_still_splits() -> None:
    img, _, xs = _row("Kipwren", "Ashmoor")
    text = "Kipwren Ashmoor"
    xs = [*xs[:7], (xs[6] + xs[7]) / 2, *xs[7:]]
    assert _kills(_events(img, text, xs)) == [("Kipwren", "Ashmoor")]


def test_a_plate_without_an_icon_is_no_kill() -> None:
    img, text, xs = _row("Kipwren", "Ashmoor", icon=False)
    assert _kills(_events(img, text, xs)) == []


def test_a_wide_spaced_menu_row_is_no_kill() -> None:
    # two words far apart on one dark panel, a picture between them: no plate
    img, text, xs = _row("Quartz", "Lantern", plate=GREY, victim_bg=GREY)
    assert _kills(_events(img, text, xs)) == []
    img, text, xs = _row("Quartz", "Lantern", plate=GREY, victim_bg=GREY, icon=False)
    assert _kills(_events(img, text, xs)) == []


def test_a_plate_in_two_colours_is_no_plate() -> None:
    # coloured terrain behind the gap, not one plate
    img, text, xs = _row("Kipwren", "Ashmoor")
    wa = PITCH * 7 + 10
    for x in range(wa, wa + GAP):
        img[:, x] = BLUE if (x // 6) % 2 else ORANGE
    img[6:24, wa + 17 : wa + 53] = WHITE
    assert _kills(_events(img, text, xs)) == []


def test_a_card_in_one_colour_is_no_kill() -> None:
    # a white picture between two words on one coloured card: the names lie on the plate too
    img, text, xs = _row("Quartz", "Lantern", killer_bg=GREEN, plate=GREEN, victim_bg=GREEN)
    assert _kills(_events(img, text, xs)) == []


def test_an_empty_box_reads_nothing() -> None:
    # an OCR box of no height gives an empty crop
    img, text, xs = _row("Kipwren", "Ashmoor")
    w = img.shape[1]
    item = ([[0, 10], [w, 10], [w, 10], [0, 10]], text, 0.95)
    evs = FeedParser(ICON, (), 1.0).parse(img, [item], [xs])
    assert _kills(evs) == []
    assert icon_gap(img[10:10]) is None
    assert plate_split(img[10:10], text, xs) is None


def test_a_two_word_notice_is_no_kill() -> None:
    # one box, a plain space between two words on a plate: no step an icon fits in
    img = np.zeros((H, 160, 3), np.uint8)
    img[:] = GREEN
    text = "Beacon placed"
    xs = [5 + i * PITCH + PITCH / 2 for i in range(len(text))]
    for x in xs:
        img[8:22, int(x) - 1 : int(x) + 1] = WHITE
    evs = _events(img, text, xs)
    assert _kills(evs) == []
    assert [e["type"] for e in evs] == ["notice"]


def test_a_plate_icon_between_no_names_is_no_kill_and_no_notice() -> None:
    img, text, xs = _row("Kipwren", "12/40")
    assert [e["type"] for e in _events(img, text, xs)] == []


def test_coloured_name_plates_keep_the_gap_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    # the layout before #1789: coloured names, a dark icon box; the new path never runs
    def no_plate(*_a: object) -> None:
        raise AssertionError("plate_split ran on a line icon_gap reads")

    monkeypatch.setattr(feed_parser, "plate_split", no_plate)
    img = np.zeros((H, 300, 3), np.uint8)
    img[:, :110] = BLUE
    img[:, 110:180] = BLACK
    img[10:20, 120:170] = WHITE
    img[:, 180:] = ORANGE
    for x in [*range(6, 104, 9), *range(186, 294, 9)]:
        img[8:22, x : x + 2] = WHITE
    item = ([[0, 0], [300, 0], [300, H], [0, H]], "AlderBoxer7", 0.95)
    xs = [12.0 + 20 * i for i in range(5)] + [195.0 + 18 * i for i in range(6)]
    evs = FeedParser(ICON, (), 1.0).parse(img, [item], [xs])
    assert [(e["killer"], e["victim"], e["killer_hue"]) for e in evs] == [
        ("Alder", "Boxer7", "blue")
    ]
