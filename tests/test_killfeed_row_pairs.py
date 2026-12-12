"""A kill entry of an icon feed wrapped onto two rows (#1601): the killer's name, a group and a
trailing part over the victim's name and a group is one kill, not a notice (synthetic crops,
invented names)."""

from __future__ import annotations

import difflib
from typing import Any

import numpy as np
import pytest

from cutpoint.events import feed_parser
from cutpoint.events.feed_parser import FeedParser
from cutpoint.events.killfeed import OcrParams
from cutpoint.events.ocr_read import FrameRec, OcrInterpretation
from cutpoint.events.regions import Region, preset_from_dict
from cutpoint.events.tracker import (
    KILL_ROW_S,
    PAIR_FUZZY,
    PAIR_ROW_S,
    derive_streaks,
    merge_kill_reads,
)
from ocr_helpers import quad

BLACK, WHITE, ORANGE = (10, 10, 10), (255, 255, 255), (30, 140, 240)
ICON = {"row_notices": True}  # a discovered icon feed's preset ``feed``
TOP = "[AB] Alder (Tank) -Shell"
BELOW = "[CD] Boxer7 (Jeep)"
H = 30  # text height of a row (px)
PITCH = 22  # rows overlap by 8 px (0.27 text heights), as a real feed packs them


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
    300 px wide at :data:`PITCH` px a row)."""
    rows = rows or [(0, PITCH * n, 300, H) for n in range(len(texts))]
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
    img = _feed([(0, PITCH, 300, H)])
    img[0:H, 0:60] = (230, 140, 30)
    img[10:20, 70:95] = WHITE  # the icon in its gap, too near the start for a name before it
    img[0:H, 105:300] = ORANGE
    for x in [*range(6, 54, 9), *range(111, 294, 9)]:
        img[8:22, x : x + 2] = WHITE
    parser = FeedParser(ICON, (), 1.0)
    items = [_item(0, 0, 300, TOP)]
    assert parser._icon_line(img, [(*items[0], None)], TOP, 0.95) == (None, True)
    evs = parser.parse(img, [*items, _item(0, PITCH, 300, BELOW)])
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
    right = _parse([TOP, BELOW], [(0, 0, 300, H), (150, PITCH, 300, H)])
    left = _parse([TOP, BELOW], [(0, 0, 300, H), (0, PITCH, 200, H)])
    assert [e["type"] for e in right] == [e["type"] for e in left] == ["kill"]


def test_rows_lined_up_on_no_side_are_no_pair() -> None:
    evs = _parse([TOP, BELOW], [(0, 0, 300, H), (60, PITCH, 260, H)])
    assert "kill" not in [e["type"] for e in evs]


def test_rows_of_other_heights_are_no_pair() -> None:
    evs = _parse([TOP, BELOW], [(0, 0, 300, H), (0, PITCH, 300, 18)])
    assert "kill" not in [e["type"] for e in evs]


@pytest.mark.parametrize(("low", "pairs"), [(22, True), (20, False)], ids=["1.36", "1.5"])
def test_rows_up_to_1_4_times_as_high_pair(low: int, pairs: bool) -> None:
    """OCR boxes a row in another script lower: a top row 1.36 times as high as its row 2
    still pairs, one 1.5 times as high does not."""
    evs = _parse([TOP, BELOW], [(0, 0, 300, H), (0, 24, 300, low)])
    assert ("kill" in [e["type"] for e in evs]) is pairs


@pytest.mark.parametrize(("y", "pairs"), [(H, True), (PITCH, True), (H + 3, False)])
def test_only_rows_that_touch_or_overlap_pair(y: int, pairs: bool) -> None:
    """Rows touching (gap 0) or overlapping are one entry's two rows; a gap of a tenth of a
    text height already parts them."""
    evs = _parse([TOP, BELOW], [(0, 0, 300, H), (0, y, 300, H)])
    assert ("kill" in [e["type"] for e in evs]) is pairs


def test_a_one_row_kill_over_a_cut_off_part_of_the_next_is_no_pair() -> None:
    """A one-row kill whose icon gap OCR missed reads as a top row; the right part of the next
    kill, cut off by the crop, as a row 2. Half a text height apart they are two entries: the
    kill gets no victim from the row below."""
    top, cut = "[AB] Alder (Tank) -Shell Kip", "Boxer7 (Jeep)"
    evs = _parse([top, cut], [(0, 0, 300, H), (100, H + 14, 300, H)])
    assert not [e for e in evs if e["type"] == "kill"]


def test_a_top_row_over_a_kill_past_a_missing_row_two_is_no_pair() -> None:
    """Another killer's top row and, below it, a one-row kill read as a name and a group, with
    the top row's own row 2 between them not read: a gap of 0.4 text heights, no pair (no
    death of the tagged player)."""
    top, kill = "[EF] Cedar (Boat) -Spark", "[AB] Alder (Tank)"
    evs = _parse([top, kill], [(0, 0, 300, H), (40, H + 12, 300, H)], tags=("Alder",))
    assert not [e for e in evs if e["type"] == "kill"]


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


@pytest.mark.parametrize(
    ("tag", "player"),
    [
        ("QX", "Boxer Reed"),
        ("QX7", "Boxer Reed"),
        ("7Q", "Boxer Reed"),
        ("ABCDE", "Boxer Reed"),
        ("QX7", "QX7 Boxer Reed"),  # a player tag with the clan tag in it
        ("QX7", "QX7BoxerReed"),
    ],
)
def test_a_tag_word_before_a_two_word_victim_is_dropped(tag: str, player: str) -> None:
    """Row 2 reading a clan tag without its brackets (OCR dropped the icons around it, spaces
    kept) and a two-word name: the name is the two words, a death of the player, also when the
    player tag holds the clan tag (the row as read is checked too)."""
    below = f"{tag} Boxer Reed (Jeep)"
    evs = _parse([TOP, below], tags=(player,))
    assert [(e["type"], e["killer"], e["victim"]) for e in evs] == [("kill", "Alder", "Boxer Reed")]
    assert evs[0]["player_death"] and evs[0]["raw"] == f"{TOP} | {below}"


@pytest.mark.parametrize(
    "below",
    [
        "bramble Boxer Reed (Jeep)",  # a lower-case word
        "Qx Boxer Reed (Jeep)",  # mixed case, no digit
        "QXYZAB Boxer Reed (Jeep)",  # six characters
        "Q Boxer Reed (Jeep)",  # one
        "QX Boxer Reed Moss (Jeep)",  # four words
    ],
)
def test_a_three_word_victim_without_a_tag_word_is_no_pair(below: str) -> None:
    assert "kill" not in [e["type"] for e in _parse([TOP, below])]


def test_a_two_word_victim_keeps_both_words() -> None:
    (ev,) = _parse([TOP, "Boxer Reed (Jeep)"])
    assert (ev["type"], ev["victim"]) == ("kill", "Boxer Reed")


def test_a_tag_word_before_the_killers_name_is_kept() -> None:
    """Only row 2 drops a tag word: a three-word killer row stays no pair, and a lone row reads
    as before."""
    top = "QX7 Alder Wick (Tank) -Shell"
    assert "kill" not in [e["type"] for e in _parse([top, BELOW])]
    assert "kill" not in [e["type"] for e in _parse(["QX7 Boxer Reed (Jeep)"])]


def test_three_rows_pair_only_the_first_two() -> None:
    evs = _parse([TOP, BELOW, "[EF] Cedar (Boat)"])
    # an icon entry's groups are its vehicles (#1349)
    assert _kinds(evs)[0] == ("kill", "Alder (Tank) > Boxer7 (Jeep)")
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
    """Events of invented OCR reads at 1 frame a second, one row per line 16 px apart (20 px
    text: rows overlap, as a real feed packs them)."""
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
            items = [(quad(0, 16 * i, 300, 20), line, 0.95) for i, line in enumerate(lines)]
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


# --------------------------------------------------------------------------- reads of one entry

# Two wrapped entries of one killer, and their victims as OCR reads them later on: the tracker's
# side-by-side rule misses these variants, :func:`merge_kill_reads`'s names rule matches them
ENTRY_A = ("[AB] Alderwick (Tank) -Shell", "[CD] Boxer77 (Jeep)")
ENTRY_A_LATE = ("[AB] Alderwick (Tank) -Shell", "[CD] 8oxen77 (Jeep)")
ENTRY_B = ("[AB] Alderwick (Tank) -Spark", "[EF] Quillmere5 (Boat)")
ENTRY_B_LATE = ("[AB] Alderwick (Tank) -Spark", "[EF] Qu1llnere8 (Boat)")


def test_a_wrapped_entry_read_again_late_is_one_kill() -> None:
    """A wrapped entry stays longer than a one-row kill: its reads 7-11 s after the first, with
    the victim read another way, are the same kill (before #1601's PAIR_ROW_S, two)."""
    frames = {float(t): {"feed": [*ENTRY_A]} for t in range(20, 27)}
    frames |= {float(t): {"feed": [*ENTRY_A_LATE]} for t in range(27, 32)}
    kills = [e for e in _interpret(frames, ("Alderwick",)) if e["type"] == "kill"]
    assert len(kills) == 1
    assert (kills[0]["t"], kills[0]["end"], kills[0]["sightings"]) == (20.0, 31.0, 12)
    assert kills[0]["killer"] == "Alderwick" and kills[0]["player_kill"]
    assert "_pair" not in kills[0]


def test_two_wrapped_entries_of_one_killer_read_again_late_are_two_kills() -> None:
    """Two entries of one killer on screen together, each read again late with its victim read
    another way: two kills, not four (a 4x multikill where the screen shows two)."""
    frames = {float(t): {"feed": [*ENTRY_A, *ENTRY_B]} for t in range(20, 27)}
    frames |= {float(t): {"feed": [*ENTRY_A_LATE, *ENTRY_B_LATE]} for t in range(27, 32)}
    kills = [e for e in _interpret(frames, ("Alderwick",)) if e["type"] == "kill"]
    assert sorted(k["victim"] for k in kills) == ["Boxer77", "Quillmere5"]
    assert all((k["t"], k["end"]) == (20.0, 31.0) for k in kills)


def _read(
    t: float, end: float, victim: str, pair: bool, killer: str = "Alderwick"
) -> dict[str, Any]:
    """A kill event as the tracker leaves it for :func:`merge_kill_reads`, read every second
    from ``t`` to ``end``; ``pair``: read as an entry wrapped onto two rows."""
    times = [t + n for n in range(int(end - t) + 1)]
    ev = {"type": "kill", "t": t, "end": end, "killer": killer, "victim": victim}
    ev |= {"_times": times, "sightings": len(times), "confidence": 0.9, "entry": "icon"}
    return ev | ({"_pair": True} if pair else {})


@pytest.mark.parametrize("pair", [True, False], ids=["two rows", "one row"])
def test_only_a_wrapped_entry_joins_reads_past_kill_row_s(pair: bool) -> None:
    """Reads of one entry 7 s after its first: one kill for a wrapped entry, two for a one-row
    kill (KILL_ROW_S unchanged)."""
    first = _read(20.0, 26.0, "Boxer77", pair)
    late = _read(20.0 + KILL_ROW_S + 1, 31.0, "8oxen77", pair)
    assert len(merge_kill_reads([first, late])) == (1 if pair else 2)


@pytest.mark.parametrize(("late", "kills"), [(PAIR_ROW_S - 1, 1), (PAIR_ROW_S + 1, 2)])
def test_a_wrapped_entry_joins_reads_up_to_pair_row_s(late: float, kills: int) -> None:
    """A wrapped entry's group takes a read up to PAIR_ROW_S after its first one, not later,
    though it was read up to then: a later entry of the same names is a kill of its own."""
    first = _read(20.0, 20.0 + late - 1, "Boxer77", True)
    again = _read(20.0 + late, 20.0 + late + 2, "8oxen77", True)
    assert len(merge_kill_reads([first, again])) == kills


# Reads of a wrapped entry that today's names rule misses or that come late (invented names of
# the lengths and ratios measured): (killer, victim) first, (killer, victim) read again, seconds
SHAPES = {
    # a late read of the victim's last 10 of 19 characters (one look-alike): within PAIR_ROW_S
    "cut victim, late": (("Orrin", "Wintergreenhollow42"), ("Orrin", "enho1low42"), 7.3),
    # the killer read 13 of 17 characters, 0.73 alike and neither nested nor misread, the victim
    # the same: the joined names are 0.83 alike
    "misread killer": (("4Brackenmoor29xy7", "Quillmere"), ("rackenm6or2Qx", "Quillmere"), 2.0),
}


@pytest.mark.parametrize("pair", [True, False], ids=["two rows", "one row"])
@pytest.mark.parametrize("shape", list(SHAPES))
def test_reads_of_a_wrapped_entry_join_it(shape: str, pair: bool) -> None:
    """Each shape is one kill for a wrapped entry; a one-row kill's reads are merged as before
    (two kills)."""
    (k1, v1), (k2, v2), late = SHAPES[shape]
    first = _read(50.0, 50.0 + late - 1, v1, pair, k1)
    again = _read(50.0 + late, 50.0 + late + 1, v2, pair, k2)
    assert len(merge_kill_reads([first, again])) == (1 if pair else 2)


def test_a_late_read_joins_the_closest_of_one_killers_two_entries() -> None:
    """Two wrapped entries of one killer on screen together; a late read, its killer misread by
    a letter (0.94 alike) and the victim read 13 of 18 characters (0.77), joins the entry of
    the most similar names (0.86 against 0.80), not a third kill."""
    killer = "Thistledownmarsh7"
    one = _read(50.0, 59.0, "Fernwaldcastlemoor", True, killer)
    two = _read(50.0, 59.0, "Fernwaldcastletons", True, killer)
    late = _read(60.0, 61.0, "waldca6tleton", True, "Thistledownmarshk")
    out = merge_kill_reads([one, two, late])
    assert [(k["victim"], k["end"]) for k in out] == [
        ("Fernwaldcastlemoor", 59.0),
        ("Fernwaldcastletons", 61.0),
    ]


# Late reads of a wrapped entry with the killer read cut and the victim read in part (the
# measured shapes: joined names 0.77 and 0.79 alike, below FUZZY but at PAIR_FUZZY or more):
# (killer, victim) first, (killer, victim) read again, the joined names' ratio
PARTIAL = {
    # the victim's middle missing
    "middle": (("Thistledownmarsh7", "Wintergreenhollow42"), ("Thistledown", "Winterllow42"), 0.78),
    # the victim's tag missing and two letters misread
    "tag": (("Thistledownmarsh7", "QX7Fernwaldmoor"), ("Thistledown", "Fernwaldnoar"), 0.764),
    "tag, longer cut": (
        ("Thistledownmarsh7", "QX7Fernwaldmoor"),
        ("Thistledownm", "Fernwaldnoar"),
        0.786,
    ),
}


@pytest.mark.parametrize("pair", [True, False], ids=["two rows", "one row"])
@pytest.mark.parametrize("shape", list(PARTIAL))
def test_a_cut_killer_and_a_partial_victim_join_a_wrapped_entry(shape: str, pair: bool) -> None:
    """One kill for a wrapped entry (PAIR_FUZZY); a one-row kill's reads stay two (FUZZY)."""
    (k1, v1), (k2, v2), ratio = PARTIAL[shape]
    k, v = feed_parser._fold(k1 + v1), feed_parser._fold(k2 + v2)
    assert difflib.SequenceMatcher(None, k, v).ratio() == pytest.approx(ratio, abs=0.001)
    first = _read(50.0, 56.0, v1, pair, k1)
    again = _read(57.0, 58.0, v2, pair, k2)
    assert len(merge_kill_reads([first, again])) == (1 if pair else 2)


def test_joined_names_under_pair_fuzzy_stay_two_kills() -> None:
    """A killer read cut and a victim read with more missing, the joined names 0.72 alike
    (under PAIR_FUZZY): two kills."""
    k = feed_parser._fold("Thistledownmarsh7QX7Fernwaldmoor")
    v = feed_parser._fold("ThistledoFernwaldnoar")
    assert difflib.SequenceMatcher(None, k, v).ratio() == pytest.approx(0.717, abs=0.001)
    assert PAIR_FUZZY > 0.717
    first = _read(50.0, 56.0, "QX7Fernwaldmoor", True, "Thistledownmarsh7")
    again = _read(57.0, 58.0, "Fernwaldnoar", True, "Thistledo")
    assert len(merge_kill_reads([first, again])) == 2


def test_two_wrapped_kills_read_again_in_part_are_a_double_kill() -> None:
    """Two wrapped entries of the player 10 s apart, each read again late with the killer cut
    and the victim read in part: two kills, a DOUBLE KILL (before PAIR_FUZZY, a 4x)."""
    killer, cut = "Thistle Downmarsh7", "Thistle Down"
    a = (f"[AB] {killer} (Tank) -Shell", "[CD] Wintergreenhollow42 (Jeep)")
    a_late = (f"[AB] {cut} (Tank) -Shell", "[CD] Winterllow42 (Jeep)")
    b = (f"[AB] {killer} (Tank) -Spark", "[EF] QX7Fernwaldmoor (Boat)")
    b_late = (f"[AB] {cut} (Tank) -Spark", "[EF] Fernwaldnoar (Boat)")
    frames: dict[float, dict[str, list[str]]] = {}
    for start, entry, late in ((20, a, a_late), (30, b, b_late)):
        frames |= {float(t): {"feed": [*entry]} for t in range(start, start + 7)}
        frames |= {float(t): {"feed": [*late]} for t in range(start + 7, start + 10)}
    evs = _interpret(frames, ("Thistle",))
    kills = [e for e in evs if e["type"] == "kill"]
    assert [(k["t"], k["victim"], k["player_kill"]) for k in kills] == [
        (20.0, "Wintergreenhollow42", True),
        (30.0, "QX7Fernwaldmoor", True),
    ]
    derive_streaks(evs)
    multi = [e for e in evs if e["type"] == "multikill"]
    assert [(e["kills"], e["text"].split(" (")[0]) for e in multi] == [(2, "DOUBLE KILL")]


def test_a_killers_other_kill_after_a_wrapped_entry_stays_a_kill() -> None:
    """The same killer and a clearly different victim right after a wrapped entry: two kills."""
    first = _read(20.0, 26.0, "Boxer77", True)
    other = _read(27.0, 30.0, "Quillmere5", True)
    assert len(merge_kill_reads([first, other])) == 2


LONG_KILLER, LONG_VICTIM = "Thistledownmarsh7", "Wintergreenhollow42"


@pytest.mark.parametrize("pair", [True, False], ids=["two rows", "one row"])
@pytest.mark.parametrize(
    ("killer", "victim"),
    [
        (LONG_KILLER, "llow42"),  # the victim's last 6 of 19 characters
        (LONG_KILLER, "Winte"),  # ... its first 5
        ("arsh7", LONG_VICTIM),  # the killer's last 5 of 17
        ("This", LONG_VICTIM),  # ... its first 4
    ],
)
def test_a_short_cut_of_a_name_joins_a_wrapped_entry(killer: str, victim: str, pair: bool) -> None:
    """A read of a wrapped entry with one name cut to a few characters (as little alike as
    another name, so no rule on ratios takes it) is that entry: one kill. One-row reads merge
    as before: two."""
    first = _read(50.0, 55.0, LONG_VICTIM, pair, LONG_KILLER)
    cut = _read(56.0, 57.0, victim, pair, killer)
    assert len(merge_kill_reads([first, cut])) == (1 if pair else 2)


def test_a_cut_of_three_characters_is_no_cut() -> None:
    """Three characters of a name are too few to tell it: with the killer the same and the
    victim that little alike, the read stays a kill of its own."""
    first = _read(50.0, 55.0, LONG_VICTIM, True, LONG_KILLER)
    cut = _read(56.0, 57.0, "w42", True, LONG_KILLER)
    assert len(merge_kill_reads([first, cut])) == 2


def test_a_cut_on_one_side_does_not_hide_another_name_on_the_other() -> None:
    """Only a cut on the side that is little alike makes it the same name: a clearly other
    killer over a cut of the same victim is another kill."""
    first = _read(50.0, 55.0, LONG_VICTIM, True, "Ab12")
    other = _read(56.0, 57.0, LONG_VICTIM[:-1], True, "Zq9x")
    assert len(merge_kill_reads([first, other])) == 2
