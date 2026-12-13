"""Icon kill lines whose icon and victim's name sit on coloured plates while the killer's name
is drawn without colour (#1789): :func:`~cutpoint.events.feed_parser.icon_gap` finds no gap in
them, so one OCR box is cut at the widest step between its characters when that step holds an
icon on a plate. Synthetic crops, invented names, character positions as OCR would give them."""

from __future__ import annotations

import random

import numpy as np
import pytest

from cutpoint.events import feed_parser
from cutpoint.events.feed_parser import FeedParser, icon_gap, plate_split
from cutpoint.events.killfeed import OcrParams
from cutpoint.events.ocr_read import FrameRec, OcrInterpretation
from cutpoint.events.regions import Region, preset_from_dict
from cutpoint.events.tracker import FUZZY, PERSIST_S, EventTracker

Colour = tuple[int, int, int]
GREY, GREEN, RED = (60, 60, 60), (120, 160, 40), (50, 50, 200)  # BGR
DARK, YELLOW = (25, 25, 25), (20, 200, 240)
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


def test_a_plate_row_without_two_names_stays_a_notice() -> None:
    # no kill, and no icon gap either: the row reads as it did before #1789
    img, text, xs = _row("Kipwren", "joined: team")
    assert plate_split(img, text, xs) is not None  # an icon on a plate, but no victim's name
    assert [e["type"] for e in _events(img, text, xs)] == ["notice"]


# A chat line with an emote, or a card in one colour with a picture between two words, can
# read as a plate kill: the parser cannot tell it from a kill line on the names' colours (real
# rows measured too unreliable, #1789), so such kills are flagged ``_plate`` and dropped where
# the region reads like chat, may be chat or is too short to tell (OcrInterpretation._drop_chat)
EMOTE = {"killer_bg": DARK, "plate": YELLOW, "victim_bg": DARK}  # white text on dark chat
SAME_BLUE = {"killer_bg": BLUE, "plate": GREEN, "victim_bg": BLUE}  # both names on one blue


def _pass(
    row: dict, chat_lines: int, source: str | None, every: int = 1, word: bool = False
) -> tuple[list[dict], dict]:
    """A pass over one feed region of 640 frames at 1 fps (over the 10 minutes the chat label
    needs): ``row`` (the :func:`_row` options) rendered as its top row on frames 300-304, and
    ``chat_lines`` invented chat lines of their own on every ``every``-th frame below it.
    ``word``: the kill counts as read by another rule (no ``_plate``). ``source``: the preset's
    (``"discovered"``, or None for a hand-made one)."""
    row_img, text, xs = _row("Wobblyfin", "Heyall", **row)
    w = row_img.shape[1]
    img = np.zeros((H, 400, 3), np.uint8)
    img[:, :w] = row_img
    data: dict = {"game": "tilefall", "regions": [], "feed": {"row_notices": True}}
    if source is not None:
        data["source"] = source
    stats: dict = {}
    interp = OcrInterpretation(
        "rec.mp4",
        OcrParams(game="tilefall", fps=1.0),
        preset_from_dict(data, None),
        (Region("box", 0, 0, 400, 400, "feed"),),
        (1920, 1080),
        stats,
    )
    rng = random.Random(1789)
    for n in range(640):
        shown = 300 <= n < 305
        items: list = [[[[0, 0], [w, 0], [w, H], [0, H]], text, 0.95]] if shown else []
        all_xs: list = [xs] if shown else []
        for k in range(chat_lines if n % every == 0 else 0):
            y = 60 + 30 * k
            words = " ".join("".join(rng.choices("abcdefghij", k=6)) for _ in range(3))
            items.append([[[0, y], [200, y], [200, y + 20], [0, y + 20]], words, 0.9])
            all_xs.append(None)
        regions = {"box": {"g": "read", "items": items, "xs": all_xs, "rows": [[0, H]]}}
        bands = {"box": img if shown else np.zeros_like(img)}
        interp.add(FrameRec(n=n, t=float(n), regions=regions, bands=bands))
    if word:
        for e in interp.interp.tracker.events:
            e.pop("_plate", None)
    return interp.finish(), stats["feed_regions"]["box"]


@pytest.mark.parametrize("row", [EMOTE, SAME_BLUE], ids=["emote", "same_blue"])
def test_a_plate_read_kill_is_flagged(row: dict) -> None:
    img, text, xs = _row("Wobblyfin", "Heyall", **row)
    assert [(e["type"], e.get("_plate")) for e in _events(img, text, xs)] == [("kill", True)]


@pytest.mark.parametrize("row", [EMOTE, SAME_BLUE], ids=["emote", "same_blue"])
@pytest.mark.parametrize(
    ("source", "label"), [("discovered", "chat"), (None, "chat_like")], ids=["chat", "chat_like"]
)
def test_a_plate_read_kill_in_a_chat_region_is_no_kill(
    row: dict, source: str | None, label: str
) -> None:
    events, info = _pass(row, 2, source)
    assert info["label"] == "chat" or info.get(label)
    assert [e for e in events if e["type"] == "kill"] == []
    assert info["dropped"].get("kill") == 1


def test_a_plate_read_kill_in_a_feed_region_stays() -> None:
    events, info = _pass(EMOTE, 0, "discovered")
    assert info["label"] == "feed" and info["dropped"] == {}
    assert [(e["killer"], e["victim"]) for e in events if e["type"] == "kill"] == [
        ("Wobblyfin", "Heyall")
    ]


def test_a_coloured_killer_of_its_own_hue_still_splits() -> None:
    img, text, xs = _row("Kipwren", "Ashmoor", killer_bg=BLUE)
    assert _kills(_events(img, text, xs)) == [("Kipwren", "Ashmoor")]


def test_plate_kills_are_flagged_and_a_gap_rule_read_clears_the_flag() -> None:
    img, text, xs = _row("Kipwren", "Ashmoor")
    (ev,) = _events(img, text, xs)
    assert ev["_plate"] is True
    tracker = EventTracker(PERSIST_S, FUZZY)
    fields = {k: v for k, v in ev.items() if k not in ("type", "key")}
    tracker.see(1.0, "kill", ev["key"], exclusive=True, **fields)
    tracker.see(1.5, "kill", ev["key"], exclusive=True, **fields)
    assert tracker.events[0]["_plate"] is True  # read only by plate_split so far
    tracker.see(2.0, "kill", ev["key"], exclusive=True, **(fields | {"_plate": False}))
    tracker.see(2.5, "kill", ev["key"], exclusive=True, **fields)
    assert "_plate" not in tracker.events[0]  # once read by another rule, it stays a kill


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


def test_a_plate_kill_in_a_region_with_few_kills_for_its_lines_is_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("INFO"):
        events, info = _pass(EMOTE, 1, "discovered", every=4)
    assert info["label"] == "feed" and not info.get("unsure")
    assert info["merged"] >= 100
    assert [e for e in events if e["type"] == "kill"] == []
    assert info["dropped"].get("kill") == 1
    assert "reads few kills" in caplog.text


def test_a_plate_feed_of_mostly_kills_keeps_them() -> None:
    events, info = _pass(EMOTE, 0, "discovered")
    assert info["dropped"] == {}
    assert len([e for e in events if e["type"] == "kill"]) == 1


def test_word_kills_in_a_region_with_a_low_share_stay() -> None:
    events, info = _pass(EMOTE, 1, "discovered", every=4, word=True)
    assert info["merged"] >= 100 and info["dropped"] == {}
    assert len([e for e in events if e["type"] == "kill"]) == 1
