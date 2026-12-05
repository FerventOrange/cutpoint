"""Icon kill lines cut by where OCR put their characters (#1575): synthetic crops with invented
names and the character positions (``xs``) a recogniser would give, so no OCR model runs
(except the one RapidOCR guard, which skips without it)."""

from __future__ import annotations

import itertools
import logging
import sys
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from cutpoint.events import feed_parser, killfeed, ocr_engine, ocr_raw
from cutpoint.events.feed_parser import FeedParser, IconSplit, icon_split
from cutpoint.events.ocr_engine import OcrEngine, _char_shares
from ocr_raw_helpers import _Engine, _preset, _run, _screen

Colour = tuple[int, int, int]
BLUE, ORANGE, BLACK, WHITE = (230, 140, 30), (30, 140, 240), (10, 10, 10), (255, 255, 255)
CREAM = (200, 225, 240)  # a pale weapon text or bar: saturation too low to count as colour
ICON = {"row_notices": True}  # a discovered icon feed's preset ``feed``
H = 30
PITCH = 10  # px a character takes


def _crop(
    wa: int,
    gap: int,
    wb: int,
    colour: Colour | list[Colour] = ORANGE,
    ink: list[tuple[float, Colour]] | None = None,
    bar: bool = False,
) -> np.ndarray:
    """A kill line crop: a blue name box ``wa`` wide, a dark gap ``gap`` wide (with a pale
    bar when ``bar``), a name box ``wb`` wide in ``colour`` (a list: the box in that
    many equal parts of those colours), and 2 px strokes ``ink`` ``(x, colour)`` as letters."""
    img = np.zeros((H, wa + gap + wb, 3), np.uint8)
    img[:, :wa] = BLUE
    img[:, wa : wa + gap] = BLACK
    if bar:
        img[14:17, wa + 10 : wa + gap - 10] = CREAM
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
        self.img = _crop(wa, gap, wb, ink=ink, bar=bar, **crop_args)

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
    # the 16:9 shape: no icon, pale weapon words between the names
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
    for word, x0, x1 in (("PLAY", 5, 50), ("STORE", 105, 160), ("CHARACTERS", 235, 340)):
        img[:, x0 - 5 : x1] = ORANGE
        for i, ch in enumerate(word):
            x = x0 + i * PITCH + PITCH / 2
            chars.append((ch, x))
            img[8:22, int(x) - 1 : int(x) + 1] = WHITE
    text, xs = "".join(c for c, _ in chars), [x for _, x in chars]
    assert _kills(img, text, xs) == []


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
