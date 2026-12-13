"""Icon kill lines with vehicles in brackets and pale weapon text after the icon (#1349):
``killer (vehicle) [icon] weapon victim (vehicle)``, no kill word (synthetic crops, invented
names and codes; no OCR)."""

from __future__ import annotations

import numpy as np
import pytest

from cutpoint.events.feed_parser import FeedParser, split_name
from cutpoint.events.tracker import FUZZY, PERSIST_S, EventTracker, merge_kill_reads

BLUE, ORANGE, BLACK, WHITE = (230, 140, 30), (30, 140, 240), (10, 10, 10), (255, 255, 255)
CREAM = (200, 225, 240)  # pale text: too little saturation to count as colour
ICON = {"row_notices": True}  # a discovered icon feed's preset ``feed``
H, PITCH, ICON_W = 30, 10, 36


def _line(killer: str, weapon: str, victim: str, lead: int = 0) -> tuple[np.ndarray, str, list]:
    """One OCR box over a kill line: ``killer`` on a blue plate, a dark gap with an icon and
    then the pale ``weapon`` text, ``victim`` on an orange plate; OCR wrote no space between
    the weapon and the victim. ``lead``: the victim's first characters are this many pitches
    before its plate (glyphs OCR put just over the gap). Returns the crop, text and the x of
    each character."""
    wa = PITCH * len(killer) + 10
    gap = 15 + ICON_W + 10 + PITCH * len(weapon) + 5
    wb = PITCH * len(victim) + 10
    img = np.zeros((H, wa + gap + wb, 3), np.uint8)
    img[:, :wa] = BLUE
    img[:, wa : wa + gap] = BLACK
    img[:, wa + gap :] = ORANGE
    img[6:24, wa + 15 : wa + 15 + ICON_W] = WHITE  # the icon
    text, xs = killer, [5 + i * PITCH + PITCH / 2 for i in range(len(killer))]
    w0 = wa + 15 + ICON_W + 10
    text += weapon
    xs += [w0 + i * PITCH + PITCH / 2 for i in range(len(weapon))]
    text += victim
    xs += [wa + gap + 5 + (i - lead) * PITCH + PITCH / 2 for i in range(len(victim))]
    for ch, x in zip(text, xs, strict=True):
        if ch.strip():
            pale = wa <= x < wa + gap
            img[8:22, int(x) - 1 : int(x) + 1] = CREAM if pale else WHITE
    return img, text, xs


def _parse(img: np.ndarray, items: list, xs: list | None = None) -> list[dict]:
    evs = FeedParser(ICON, (), 1.0).parse(img, items, xs)
    return [e for e in evs if e["type"] == "kill"]


def _box(x0: int, x1: int, text: str) -> tuple[list, str, float]:
    return [[x0, 0], [x1, 0], [x1, H], [x0, H]], text, 0.95


@pytest.mark.parametrize(
    ("killer", "weapon", "victim", "want"),
    [
        (
            "Kipper(Lark-M2)",
            "Bx-27QR",
            "=RV=Alder(Fen-K4)",
            ("Kipper", "Lark-M2", "Alder", "Fen-K4"),
        ),
        ("[QZ]Kipper(Lark)", "Qv-9M", "Alder77(Fen)", ("Kipper", "Lark", "Alder77", "Fen")),
        ("Kipper(Lark)", "Mx 550 Zt", "*RV*Alder(Fen)", ("Kipper", "Lark", "Alder", "Fen")),
    ],
)
def test_pale_weapon_text_glued_to_the_victim_is_cut_and_the_vehicles_are_read(
    killer: str, weapon: str, victim: str, want: tuple[str, str, str, str]
) -> None:
    img, text, xs = _line(killer, weapon, victim)
    (ev,) = _parse(img, [_box(0, img.shape[1], text)], [xs])
    got = (ev["killer"], ev["killer_vehicle"], ev["victim"], ev["victim_vehicle"])
    assert got == want
    assert ev["entry"] == "icon"
    assert ev["text"] == f"{want[0]} ({want[1]}) > {want[2]} ({want[3]})"


def test_glyphs_just_over_the_gap_stay_with_the_victim() -> None:
    """#1575: one or two characters OCR put just over the gap's edge are the name's, not pale
    text (here no weapon text: the victim's first two characters lie 1.5 pitches early)."""
    img, text, xs = _line("Kipper(Lark)", "", "Alder(Fen)", lead=2)
    (ev,) = _parse(img, [_box(0, img.shape[1], text)], [xs])
    assert (ev["killer"], ev["victim"]) == ("Kipper", "Alder")


def test_two_boxes_split_at_the_icon_read_the_vehicles() -> None:
    """OCR read the killer with its weapon text as one box and the victim as another."""
    img, _, _ = _line("Kipper(Lark)", "Bx-27", "Alder(Fen)")
    items = [_box(0, 130, "=QZ=Kipper(Lark)Bx-27"), _box(200, img.shape[1], "[RV]Alder (Fen)")]
    (ev,) = _parse(img, items)
    assert (ev["killer"], ev["killer_vehicle"]) == ("Kipper", "Lark")
    assert (ev["victim"], ev["victim_vehicle"]) == ("Alder", "Fen")


def test_kill_word_rows_still_need_the_presets_kill_words_for_vehicles() -> None:
    img = np.zeros((40, 300, 3), np.uint8)
    item = _box(0, 300, "Kip (Tiger) destroyed Alder (Zeta)")
    (ev,) = FeedParser(ICON, (), 1.0).parse(img, [item])
    assert ev["killer_vehicle"] is None and ev["victim_vehicle"] is None


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("[AB]Kipper (Lark)", ("Kipper", "Lark")),
        ("[AB] Kipper", ("Kipper", None)),
        ("*AB*Kipper(Lark II)", ("Kipper", "Lark II")),
        ("=AB=Kip Rowan (Lark)", ("Kip Rowan", "Lark")),
        ("Kipper*", ("Kipper*", None)),  # a lone star is no tag
    ],
)
def test_clan_tags_are_not_vehicles(text: str, want: tuple[str, str | None]) -> None:
    assert split_name(text) == want


def test_a_tracked_line_keeps_the_vehicles_of_its_most_complete_read() -> None:
    tracker = EventTracker(PERSIST_S, FUZZY)

    def see(t: float, killer: str, kv: str | None, conf: float) -> None:
        tracker.see(
            t,
            "kill",
            killer,
            exclusive=True,
            region="feed",
            entry="icon",
            killer=killer,
            victim="Alder",
            killer_vehicle=kv,
            victim_vehicle="Fen",
            raw=f"{killer} Alder",
            confidence=conf,
        )

    see(1.0, "Kipper", "Lark", 0.8)
    see(1.3, "Kipper", "Lark", 0.8)
    see(1.6, "Kipp", None, 0.99)  # a cut read of higher confidence, without the vehicle
    (ev,) = tracker.finish()
    assert (ev["killer"], ev["killer_vehicle"], ev["victim_vehicle"]) == ("Kipper", "Lark", "Fen")
    assert ev["text"] == "Kipper (Lark) > Alder (Fen)"


def _see(
    tracker: EventTracker, t: float, killer: str, kv: str | None = "Lark", vv: str | None = "Fen"
) -> None:
    tracker.see(
        t,
        "kill",
        killer,
        exclusive=True,
        region="feed",
        entry="icon",
        killer=killer,
        victim="Alder",
        killer_vehicle=kv,
        victim_vehicle=vv,
        raw=f"{killer} Alder",
        confidence=0.9,
    )


def test_two_killers_of_one_victim_and_vehicle_are_two_kills() -> None:
    """A victim's name and vehicle read again with a clearly other killer is another kill, not
    a misread of the first (an icon line always has the victim's vehicle, #1349)."""
    tracker = EventTracker(PERSIST_S, FUZZY)
    _see(tracker, 1.0, "Kipper")
    _see(tracker, 4.0, "Boxer7")
    assert [e["killer"] for e in tracker.finish()] == ["Kipper", "Boxer7"]


def test_a_misread_killer_of_one_victim_and_vehicle_stays_one_kill() -> None:
    tracker = EventTracker(PERSIST_S, FUZZY)
    _see(tracker, 1.0, "Kipper")
    _see(tracker, 1.3, "Kippor")
    assert len(tracker.finish()) == 1


def test_a_cut_vehicle_read_first_gives_way_to_the_most_seen_one() -> None:
    tracker = EventTracker(PERSIST_S, FUZZY)
    _see(tracker, 1.0, "Kipper", vv="Fe")
    for i in range(5):
        _see(tracker, 1.3 + 0.3 * i, "Kipper", vv="Fenwick")
    (ev,) = tracker.finish()
    assert ev["victim_vehicle"] == "Fenwick"


def test_vehicle_reads_seen_as_often_keep_the_longest() -> None:
    tracker = EventTracker(PERSIST_S, FUZZY)
    _see(tracker, 1.0, "Kipper", vv="Fen")
    _see(tracker, 1.3, "Kipper", vv="Fenwick")
    (ev,) = tracker.finish()
    assert ev["victim_vehicle"] == "Fenwick"


def test_merged_reads_of_one_row_keep_a_vehicle_only_another_read_had() -> None:
    kept = {
        "type": "kill",
        "t": 1.0,
        "end": 2.0,
        "_times": [1.0, 2.0],
        "sightings": 3,
        "confidence": 0.9,
        "killer": "Marigold",
        "victim": "Kipper",
        "killer_vehicle": None,
        "victim_vehicle": "Fen",
        "text": "Marigold > Kipper (Fen)",
    }
    other = kept | {
        "t": 2.5,
        "end": 3.0,
        "_times": [2.5, 3.0],
        "sightings": 2,
        "killer": "Mari",
        "killer_vehicle": "Lark",
        "text": "Mari (Lark) > Kipper (Fen)",
    }
    (ev,) = merge_kill_reads([kept, other])
    assert ev is kept and ev["killer"] == "Marigold"
    assert (ev["killer_vehicle"], ev["victim_vehicle"]) == ("Lark", "Fen")
    assert ev["text"] == "Marigold (Lark) > Kipper (Fen)"
