"""Reads of one icon kill row stay one kill when their names as cut by width (``_wide``) are
one line, as before #1575, while the names kept are those of the cut by positions (#1596).
Invented names; the tracker is fed the sightings a parser would give."""

from __future__ import annotations

import pytest

from cutpoint.events.feed_parser import split_name
from cutpoint.events.tracker import (
    FUZZY,
    PERSIST_S,
    EventTracker,
    merge_kill_reads,
)
from test_killfeed_char_positions import _crop, _pale_bracket_row, _parse_line

ROW1 = "Tm4@harrowgateBTD2)R58T3mirel2(RT5)"
ROW2 = "VKTm4@harrowgate(B7D2)R58T3mirel26(GhRT5)"
ROW3 = "harrowgate(B7D2)R58T3mirel26(GhRT5)"
# (raw, the names of the cut by positions, the text cut by width)
ONE_ROW = [
    (238.667, ROW1, (ROW1[:19], ROW1[24:]), (ROW1[:17], ROW1[17:])),
    (241.0, ROW1, (ROW1[:19], ROW1[24:]), (ROW1[:17], ROW1[17:])),
    (244.0, ROW2, (ROW2[:5], ROW2[22:]), (ROW2[:17], ROW2[17:])),
    (244.333, ROW3, (ROW3[:11], ROW3[11:]), (ROW3[:11], ROW3[11:])),
]


def _wide(cut: tuple[str, str]) -> tuple[str | None, ...]:
    return tuple(split_name(x.strip())[0] for x in cut)


def _see(tr: EventTracker, t: float, raw: str, names: tuple[str, str], cut: tuple[str, str]):
    return tr.see(
        t,
        "kill",
        names[0],
        exclusive=True,
        region="feed",
        entry="icon",
        killer=names[0],
        victim=names[1],
        raw=raw,
        confidence=0.9,
        _wide=_wide(cut),
    )


def _kills(tr: EventTracker, merge: bool = False) -> list[dict]:
    evs = merge_kill_reads(tr.events) if merge else tr.events
    return [e for e in evs if e["type"] == "kill"]


def test_three_reads_of_one_row_with_other_cuts_are_one_kill() -> None:
    tr = EventTracker(PERSIST_S, FUZZY)
    for t, raw, names, cut in ONE_ROW:
        _see(tr, t, raw, names, cut)
        tr.keep_alive(tr.events, t + 1.0)
    # the trimmed names differ read to read, so only the width-cut names tell them
    assert len({n for _, _, n, _ in ONE_ROW}) == 3
    kills = _kills(tr)
    assert len(kills) == 1
    # identity only: the names kept are the cut by positions, not the width-cut names
    assert kills[0]["killer"] in {n[0] for _, _, n, _ in ONE_ROW}
    assert kills[0]["victim"] in {n[1] for _, _, n, _ in ONE_ROW}
    assert (kills[0]["killer"], kills[0]["victim"]) not in {_wide(c) for *_, c in ONE_ROW}
    assert kills[0]["sightings"] == 4


K = "VKTm4@harrowgate(B7D2)"
TWO_KILLS = [
    ("Wren(GhRT5)", "Kips(GhRT5)", None),
    ("Wren(GhRT5)", "Kips(GhRT5)", 5),
    ("R58T3mirel26", "R58T3brannoc", None),
    ("Wrenn", "Kipso", None),  # short victims: flat ratio about 0.86
    ("Wrenn", "Kipso", 5),
]


@pytest.mark.parametrize(("v1", "v2", "cut_k2"), TWO_KILLS)
def test_two_kills_of_one_killer_that_differ_in_the_victim_stay_two(v1, v2, cut_k2) -> None:
    tr = EventTracker(PERSIST_S, FUZZY)
    for t in (230.0, 231.0, 232.0, 233.0):
        _see(tr, t, K + v1, (K, v1), (K, v1))
    for t in (235.0, 236.0, 237.0):
        _see(tr, t, K + v2, (K[:cut_k2] if cut_k2 else K, v2), (K, v2))
    assert len(_kills(tr)) == 2
    assert len(_kills(tr, merge=True)) == 2


def test_two_reads_in_one_frame_with_the_same_width_cut_names_stay_two() -> None:
    tr = EventTracker(PERSIST_S, FUZZY)
    cut = (ROW1[:17], ROW1[17:])
    _see(tr, 10.0, ROW1, (ROW1[:19], ROW1[24:]), cut)
    _see(tr, 10.0, ROW2, (ROW2[:5], ROW2[22:]), cut)
    assert len(_kills(tr)) == 2
    assert len(_kills(tr, merge=True)) == 2


def _kill(t: float, end: float, names: tuple[str, str], cut: tuple[str, str]) -> dict:
    """A finished kill event as the tracker leaves it for :func:`merge_kill_reads`: its names,
    its width-cut names and the frames it was seen in."""
    return {
        "type": "kill",
        "t": t,
        "end": end,
        "killer": names[0],
        "victim": names[1],
        "_wide": _wide(cut),
        "_times": [t],
        "sightings": 1,
        "confidence": 0.9,
    }


def test_merge_kill_reads_does_not_merge_two_kills_on_width_cut_names() -> None:
    """One killer gets two kills; every width cut is valid. The tracker keeps them apart through
    its reads, and the merge, which tells reads by the names kept only, does not join them."""
    rows = [
        (("Wenberfinfinvinz46", "Isze42"), ("Wenberfinfinvinz46Is", "ze42")),
        (("Wenberfinfinvinz46", "Isze42"), ("Wenberfinfinvi", "nz46Isze42")),
        (("Wenberfinfinvin", "Isze42"), ("Wenberfinfinvin", "z46Isze42")),
        (("Wenberfinfinvinz", "IszeA2"), ("Wenberfinfinvinz4", "6IszeA2")),
        (("Wenberfinfinvinz46", "Zeden66"), ("Wenberfinfinvin", "z46Zeden66")),
        (("Wenberfinfinvin", "Zeden66"), ("Wenberfinfinvinz46", "Zeden66")),
        (("Wenberfinfinvinz46", "Zeden66"), ("Wenberfinfinvi", "nz46Zeden66")),
        (("Wenberfinfinvinz", "Zeden66"), ("Wenberfinfinvinz4", "6Zeden66")),
    ]
    tr = EventTracker(PERSIST_S, FUZZY)
    times = (230.0, 231.0, 232.0, 233.0, 235.0, 236.0, 237.0, 238.0)
    for t, (names, cut) in zip(times, rows, strict=True):
        _see(tr, t, cut[0] + cut[1], names, cut)
    assert len(_kills(tr)) == 2
    assert len(_kills(tr, merge=True)) == 2


def test_merge_kill_reads_keeps_two_kills_of_one_killer_apart() -> None:
    a = _kill(230.0, 231.0, (K, "Wrenn"), (K, "Wrenn"))
    b = _kill(232.0, 233.0, (K[:5], "Kipso"), (K, "Kipso"))
    assert len(merge_kill_reads([a, b])) == 2


def test_the_parser_sets_the_width_cut_names_and_the_finished_events_have_no_such_key() -> None:
    img, text, first, second = _pale_bracket_row()
    tr = EventTracker(PERSIST_S, FUZZY)
    for t, xs in ((238.7, first), (244.0, second)):
        _, evs = _parse_line(img, text, xs)
        assert len(evs) == 1
        ev = dict(evs[0])
        wide = ev["_wide"]
        assert len(wide) == 2 and all(wide)
        tr.see(t, ev.pop("type"), ev.pop("key"), exclusive=True, region="feed", **ev)
        tr.keep_alive(tr.events, t + 1.0)
    out = tr.finish()
    assert len([e for e in out if e["type"] == "kill"]) == 1
    assert not any(k.startswith("_") for e in out for k in e)


def test_the_same_raw_row_is_still_one_kill_with_no_width_cut_names() -> None:
    tr = EventTracker(PERSIST_S, FUZZY)
    for t, names in ((10.0, ("Corva", "Brisko")), (11.0, ("Cor", "Hx7"))):
        tr.see(
            t,
            "kill",
            names[0],
            exclusive=True,
            region="feed",
            entry="icon",
            killer=names[0],
            victim=names[1],
            raw="Corva Hx7 Brisko",
            confidence=0.9,
        )
    assert len(_kills(tr)) == 1


def _icon_row(left: str, right: str, left_pad: int = 0, right_pitch: int = 10):
    """An icon kill line as the parser reads it: the crop, its text and its characters' x. The
    ``left_pad`` px of the left name's colour past its letters and a narrow ``right_pitch`` move
    the cut by width toward the end of the text, while the cut by positions stays right."""
    wa, wb, gap = 10 * len(left) + 10 + left_pad, right_pitch * len(right) + 10, 70
    chars = [(c, 10 + 10 * i) for i, c in enumerate(left)]
    chars += [(c, wa + gap + 5 + right_pitch * (i + 0.5)) for i, c in enumerate(right)]
    ink = [(x - 1, (255, 255, 255)) for _, x in chars]
    return _crop(wa, gap, wb, ink=ink), "".join(c for c, _ in chars), [x for _, x in chars]


def _parsed(left: str, right: str, **row_args) -> dict:
    img, text, xs = _icon_row(left, right, **row_args)
    _, evs = _parse_line(img, text, xs)
    assert len(evs) == 1
    assert (evs[0]["killer"], evs[0]["victim"]) == (left, split_name(right)[0])
    return dict(evs[0])


def _feed(tr: EventTracker, t: float, ev: dict) -> None:
    ev = dict(ev)
    tr.see(t, ev.pop("type"), ev.pop("key"), exclusive=True, region="feed", **ev)
    tr.keep_alive(tr.events, t + 1.0)


def test_a_width_cut_a_side_too_short_sets_no_width_cut_names() -> None:
    whole = _parsed("Alderwick", "Corvane1")
    assert whole["_wide"] == ("Alderwick", "Corvane1")
    short = _parsed("Alderwick", "Corvane1", left_pad=300, right_pitch=6)
    assert "_wide" not in short


def test_a_read_the_width_cut_rejects_does_not_join_the_kill_of_its_killer_before() -> None:
    """Alderwick kills one victim (4 reads), then another whose second read is cut by width
    to a side main would reject: two kills, through the real parser, before and after the merge."""
    tr = EventTracker(PERSIST_S, FUZZY)
    for t in (10.0, 11.0, 12.0, 13.0):
        _feed(tr, t, _parsed("Alderwick", "Boxer17"))
    _feed(tr, 15.0, _parsed("Alderwick", "Corvane1", left_pad=300, right_pitch=6))
    assert len(_kills(tr)) == 2
    assert len(_kills(tr, merge=True)) == 2


def test_a_read_without_width_cut_names_neither_joins_through_nor_adds_to_them() -> None:
    tr = EventTracker(PERSIST_S, FUZZY)
    _see(tr, 10.0, "AlderwickBoxer77", ("Alderwick", "Boxer77"), ("Alderwick", "Boxer77"))
    first = tr.events[0]
    assert first["_wide"] == ("Alderwick", "Boxer77")
    # its names differ from the event's, and so would the names it was cut into
    plain = {"entry": "icon", "killer": "Alderw", "victim": "Corvane", "raw": "AlderwCorvane"}
    assert tr.see(11.0, "kill", "Alderw", exclusive=True, region="feed", confidence=0.9, **plain)
    assert len(_kills(tr)) == 2
    assert tr.events[1].get("_wide") is None
    # a read without them that is the event's line by its own names joins it, adding nothing
    same = {"entry": "icon", "killer": "Alderwick", "victim": "Boxer77", "raw": "x Alderwick Boxer"}
    assert not tr.see(12.0, "kill", "Alderwick", exclusive=True, region="feed", **same)
    assert first["_wide"] == ("Alderwick", "Boxer77")
    assert list(first["_wide_reads"]) == [("Alderwick", "Boxer77")]


def test_the_width_cut_names_of_an_event_are_its_most_complete_pair() -> None:
    tr = EventTracker(PERSIST_S, FUZZY)
    short = ("Wenberfinfinvin", "Isze")
    full = ("Wenberfinfinvinz46", "Isze42")
    kept = ("Wenberfinfinvin", "Isze42")
    once = ("Wenberfinfinvinz46x", "Isze42")
    # the fuller pair is seen twice, a still longer one once, the short one first and last:
    # the event keeps the most complete pair seen at least twice, not the first or the latest
    for t, cut in ((10.0, short), (11.0, full), (12.0, full), (13.0, once), (14.0, short)):
        _see(tr, t, "".join(cut), kept, cut)
    (e,) = _kills(tr)
    assert e["_wide"] == full


def test_a_width_cut_side_too_short_once_its_group_is_split_sets_no_width_cut() -> None:
    """The cut by width gives ``AlderwickKz`` and ``9(GhRT5)``: both pass as names by their text,
    but the second is ``9`` once its group is split off, under the shortest name main takes."""
    assert _parsed("Alderwick", "Kz9(GhRT5)")["_wide"] == ("Alderwick", "Kz9")
    assert "_wide" not in _parsed("Alderwick", "Kz9(GhRT5)", left_pad=25)
