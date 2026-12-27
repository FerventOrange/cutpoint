"""Menu frames in the OCR events layer (fake decoder and OCR engine, invented HUD texts)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cutpoint.events import menu_rules as menu_rules_mod
from cutpoint.events.feed_parser import FeedParser
from cutpoint.events.killfeed import OcrParams
from cutpoint.events.menu_rules import MENU, menu_rules, text_frames
from cutpoint.events.ocr_read import (
    FrameRec,
    OcrInterpretation,
    _feed_changed,
    _picture_cells,
    _picture_share,
)
from cutpoint.events.picture import FULL, Picture, frame_picture
from cutpoint.events.regions import Region, preset_from_dict, ref_map
from cutpoint.events.tracker import EventTracker
from ocr_menus_helpers import (
    FEED,
    FPS,
    NOTICE,
    _Engine,
    _feed_preset,
    _lobby,
    _menu,
    _moving_records,
    _preset,
    _run,
    _screen,
)


def test_menu_frames_give_no_events(tmp_path: Path, monkeypatch) -> None:
    events, stats = _run(tmp_path, monkeypatch, _Engine())
    banners = [(e["text"], e["t"]) for e in events if e["type"] == "banner"]
    assert banners == [("Squad wiped", 5.0), ("Squad wiped", 40.0)]
    assert not [e for e in events if 20 <= e["t"] < 30]  # menu lines are no notices
    assert stats["menu_frames"] == 30  # 10 s at 3 fps
    assert stats["menu_spans"] == [[20.0, 30.0]]  # #440: merged, kept with the result
    # cached: read back without an engine (no OCR)
    assert _run(tmp_path, monkeypatch, None) == (events, stats)


def test_menu_and_event_frames_are_logged_at_debug_without_ocr_text(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    caplog.set_level(logging.DEBUG, logger="cutpoint.events.menu_rules")
    _run(tmp_path, monkeypatch, _Engine())
    lines = [r.getMessage() for r in caplog.records if " menu test " in r.getMessage()]
    assert len([x for x in lines if not x.endswith("-> none")]) == 30  # 20-30 s at 3 fps
    texts = ("Squad", "Hull", "Option", "Hold")
    assert not [x for x in lines if any(t in x for t in texts)]  # no OCR text


def test_menu_rules_name_the_rule() -> None:
    def frame(n: int, boxes: int, spread: bool) -> dict[str, Any]:
        pos = [
            (300 + 240 * (i % 6), 200 + 130 * (i // 6)) if spread else (20, 30 * i)
            for i in range(boxes)
        ]
        edge = [{"x0": x, "y0": y, "x1": x + 60, "y1": y + 20} for x, y in pos]
        return {"id": n, "t": n / 3, "source": "rec.mp4", "boxes": edge}

    frames = [frame(n, 30, False) for n in range(10)] + [frame(10, 30, True), frame(11, 70, False)]
    rules, info = menu_rules(frames)
    assert [rules[n] for n in range(12)] == ["none"] * 10 + ["cover", "jump"]
    assert (info["median"], info["jump"]) == (30.0, 60.0)
    assert info["static_s"] == info["text_lines"] == float("inf")  # no feed times: off
    assert {f["t"] for f in frames if rules[f["id"]] != "none"} == {10 / 3, 11 / 3}


def test_list_menu_with_a_quiet_median() -> None:
    # the 2-column, 32-line options list (centre cover ~0.33) among frames of 1-2 boxes
    def frame(n: int, lines: list[tuple[str, float, float]]) -> dict[str, Any]:
        boxes = [{"x0": x, "y0": y, "x1": x + 96, "y1": y + 24} for _, x, y in lines]
        return {"id": n, "t": n / 3, "source": "rec.mp4", "boxes": boxes}

    listed = [("Hull breached", 500, 260)]
    listed += [
        (f"Option {chr(65 + i)}", 500 + (i % 2) * 700, 290 + (i // 2) * 38) for i in range(31)
    ]
    frames = [frame(n, _screen(n / 3 + 40)) for n in range(20)] + [frame(20, listed)]
    rules, info = menu_rules(frames)
    assert {f["t"] for f in frames if rules[f["id"]] != "none"} == {20 / 3}
    assert rules[20] == "list" and info["jump"] == float("inf")


def test_box_jump_needs_a_busy_median() -> None:
    def frame(n: int, boxes: int) -> dict[str, Any]:
        edge = [{"x0": 20, "y0": 30 * i, "x1": 80, "y1": 30 * i + 20} for i in range(boxes)]
        return {"id": n, "t": n / 3, "source": "rec.mp4", "boxes": edge}

    # region boxes are few: 30 boxes along an edge are no jump over a median of 4
    frames = [frame(n, 2 + n % 5) for n in range(20)] + [frame(20, 30)]
    assert set(menu_rules(frames)[0].values()) == {"none"}
    # a quiet HUD (median 0): the jump is off, not inf x 0
    assert menu_rules([frame(n, 0) for n in range(5)])[1]["jump"] == float("inf")


def test_full_feed_is_no_menu(tmp_path: Path, monkeypatch) -> None:
    names = ["Orrin", "Pell", "Quade", "Sorrel", "Tamsin", "Ulric", "Varo", "Wynn", "Yarrow"]
    names += ["Zeb"]

    def screen(t: float) -> list[tuple[str, float, float]]:
        rows = 10 if abs(t - 30) < 1e-6 else 1 + int(t) % 2  # one frame with a full feed
        out = [("Hold", 900, 820)]
        for r in range(rows):
            y = 60 + r * 30
            out += [(names[r], 1410, y), ("destroyed", 1500, y), (names[9 - r], 1640, y)]
        return out

    fx, fy, fw, fh = FEED
    preset = _preset() | {"banner_phrases": []}
    preset["regions"] = [
        *preset["regions"],
        {"name": "feed", "x": fx, "y": fy, "w": fw, "h": fh, "kind": "feed", "gate": "det"},
    ]
    events, stats = _run(tmp_path, monkeypatch, _Engine(screen, (NOTICE, FEED)), preset)
    assert stats["menu_frames"] == 0
    full = {(e["killer"], e["victim"]) for e in events if e["type"] == "kill" and e["t"] == 30.0}
    assert len(full) >= 8  # the rows new in that frame (the first ones were already on screen)


def test_drop_sightings() -> None:
    tr = EventTracker(persist_s=8.0, fuzzy=0.8)
    for t in (1.0, 2.0, 3.0):
        tr.see(t, "banner", "SQUAD WIPED", text="SQUAD WIPED")
    tr.see(2.0, "banner", "HULL BREACHED", text="HULL BREACHED")
    tr.drop_sightings({1.0, 2.0})
    assert [(e["text"], e["t"], e["sightings"]) for e in tr.finish()] == [("SQUAD WIPED", 3.0, 1)]
    # kept events (feed sightings, kills) keep every sighting
    tr.see(4.0, "kill", "ORRIN > PELL", text="Orrin > Pell", region="feed")
    tr.drop_sightings({3.0, 4.0}, keep=lambda e: e["type"] == "kill")
    assert [(e["text"], e["t"]) for e in tr.finish()] == [("Orrin > Pell", 4.0)]


def test_drop_sightings_ends_an_event_at_its_last_sighting_kept() -> None:
    tr = EventTracker(persist_s=8.0, fuzzy=0.8)
    for t in (1.0, 2.0, 3.0, 4.0):
        tr.see(t, "banner", "SQUAD WIPED", text="SQUAD WIPED")
    for t in (1.0, 3.0, 5.0):
        tr.see(t, "banner", "HULL BREACHED", text="HULL BREACHED")
    # the first one's last two sightings; one in the middle of the second (its end stays)
    tr.drop_sightings({3.0, 4.0})
    got = [(e["text"], e["t"], e["end"], e["sightings"]) for e in tr.finish()]
    assert got == [("SQUAD WIPED", 1.0, 2.0, 2), ("HULL BREACHED", 1.0, 5.0, 2)]


@pytest.mark.parametrize(
    ("text", "split"),
    [
        ("Nym requests assistance now", None),  # inside a longer word
        ("NymAssistVel", ("Nym", "Vel", "assist")),  # camelCase joined
        ("Ashdestroyed Kip", ("Ash", "Kip", "kill")),  # a long kill word joined to a name
        ("Nym skilled Vel", None),
        ("Qorv2assist Vel", ("Qorv2", "Vel", "assist")),  # after digits
    ],
)
def test_kill_words_match_whole_words(text: str, split: tuple | None) -> None:
    assert FeedParser({}, (), 1.0)._word_split(text) == split  # "assist" among the defaults


def test_a_preset_phrase_matches_across_any_space() -> None:
    own = FeedParser({"kill_words": {"shot down": "kill"}}, (), 1.0)
    assert own._word_split("Nym SHOT  DOWN Vel") == ("Nym", "Vel", "kill")


def test_a_crash_word_joined_to_the_name_is_a_crash() -> None:
    words = {"kill_words": {"has crashed": "crash", "crashed": "crash"}}
    crash = FeedParser(words, (), 1.0).parse(
        np.zeros((40, 400, 3), np.uint8),
        [([[0, 0], [300, 0], [300, 24], [0, 24]], "Kiphas crashed", 0.9)],
    )
    assert [(e["type"], e["victim"]) for e in crash] == [("crash", "Kip")]


# --------------------------------------------------------------------------- static screens


def _quiet_menu(t: float) -> list[tuple[str, float, float]]:
    """Gameplay, and at 20-30 s a menu of 8 boxes (far below the 24 boxes every box
    rule needs) with a banner phrase on it and 2 rows of tabs."""
    if not 20 <= t < 30:
        return [("Hold", 900, 820)]
    out = [("Hull breached", 320, 220)]
    out += [(f"Tab {chr(65 + i)}", 320 + 180 * (i % 4), 760 + 100 * (i // 4)) for i in range(7)]
    return out


def _dirs(tmp_path: Path, *names: str) -> list[Path]:
    """One folder (and so one OCR cache) per run."""
    out = [tmp_path / n for n in names]
    for d in out:
        d.mkdir()
    return out


def test_still_menu_with_few_boxes_gives_no_events(tmp_path: Path, monkeypatch) -> None:
    moving, still = _dirs(tmp_path, "moving", "still")
    # moving frames: the box rules let the quiet menu through
    events, stats = _run(moving, monkeypatch, _Engine(_quiet_menu))
    assert [e["t"] for e in events if e["type"] == "banner"] == [20.0]
    assert stats["menu_frames"] == stats["static_frames"] == 0
    # the menu holds still: a static screen
    events, stats = _run(still, monkeypatch, _Engine(_quiet_menu), still=lambda t: 20 <= t < 30)
    assert not [e for e in events if 20 <= e["t"] < 30]
    assert stats["static_area"] == 0.45  # the notice region: 1320 x 700 of 1920 x 1080
    assert stats["menu_frames"] == stats["static_frames"] == 30  # 10 s at 3 fps


def _feed_screen(t: float) -> list[tuple[str, float, float]]:
    """Still gameplay at 20-40 s: a kill in the feed from 24 s, a banner beside it at
    24-26 s and one far from it at 32-34 s."""
    out = [("Hold", 900, 820)]
    if t >= 24:
        out += [("Orrin", 1410, 60), ("destroyed", 1500, 60), ("Pell", 1640, 60)]
    if 24 <= t < 26:
        out.append(("Squad wiped", 860, 400))
    if 32 <= t < 34:
        out.append(("Hull breached", 860, 400))
    return out


def test_still_gameplay_keeps_feed_kills(tmp_path: Path, monkeypatch) -> None:
    moving, still = _dirs(tmp_path, "moving", "still")
    engine = _Engine(_feed_screen, (NOTICE, FEED))
    ref, ref_stats = _run(moving, monkeypatch, engine, _feed_preset())
    assert ref_stats["static_frames"] == 0  # moving gameplay is no static screen
    events, stats = _run(still, monkeypatch, engine, _feed_preset(), still=lambda t: 20 <= t < 40)
    kills = [(e["t"], e["killer"], e["victim"]) for e in events if e["type"] == "kill"]
    assert kills == [(e["t"], e["killer"], e["victim"]) for e in ref if e["type"] == "kill"]
    assert kills == [(24.0, "Orrin", "Pell")]
    banners = [(e["text"], e["t"]) for e in events if e["type"] == "banner"]
    # still gameplay with no other menu frame near it is no static screen (#554): both
    # banners stay
    assert {e["text"] for e in ref if e["type"] == "banner"} == {"Squad wiped", "Hull breached"}
    assert banners == [("Squad wiped", 24.0), ("Hull breached", 32.0)]
    assert stats["static_frames"] == stats["menu_frames"] == 0


def test_box_rule_menu_keeps_feed_kills(tmp_path: Path, monkeypatch) -> None:
    def screen(t: float) -> list[tuple[str, float, float]]:
        out = _screen(t)  # the options grid at 20-30 s (rule cover)
        if t >= 25:  # a kill in the feed while the grid is open
            out += [("Orrin", 1410, 60), ("destroyed", 1500, 60), ("Pell", 1640, 60)]
        return out

    events, stats = _run(tmp_path, monkeypatch, _Engine(screen, (NOTICE, FEED)), _feed_preset())
    assert stats["menu_frames"] == 30 and stats["static_frames"] == 0
    kills = [(e["t"], e["killer"], e["victim"]) for e in events if e["type"] == "kill"]
    assert kills == [(25.0, "Orrin", "Pell")]
    assert not [e for e in events if 20 <= e["t"] < 30 and e["type"] != "kill"]  # menu text


def _scoped(t: float) -> list[tuple[str, float, float]]:
    """Still gameplay at 20-26.3 s (no feed): a banner phrase at 22-24 s."""
    out = [("Hold", 900, 820)]
    if 22 <= t < 24:
        out.append(("Hull breached", 860, 400))
    return out


def _minimap(t: float, frame: np.ndarray) -> None:
    """A small HUD corner (40 x 40 px) that changes every frame."""
    frame[:40, :40] = int(t * 3) * 97 % 256


def test_still_gameplay_with_a_moving_small_hud_is_no_static_screen(
    tmp_path: Path, monkeypatch
) -> None:
    events, stats = _run(
        tmp_path, monkeypatch, _Engine(_scoped), still=lambda t: 20 <= t < 26.5, paint=_minimap
    )
    # the HUD area holds still 6.3 s (the corner moves its thumbnail by far less than
    # STATIC_MAX_DIFF), over STATIC_MIN_S, but shows no menu text: below STATIC_BARE_MIN_S
    assert stats["static_frames"] == stats["menu_frames"] == 0
    assert [(e["text"], e["t"]) for e in events if e["type"] == "banner"] == [
        ("Hull breached", 22.0)
    ]


def test_short_still_screen_with_menu_text_is_static(tmp_path: Path, monkeypatch) -> None:
    def screen(t: float) -> list[tuple[str, float, float]]:
        out = _scoped(t)
        if 20 <= t < 26.5:  # a result screen: a phrase and words of its own
            out += [("Tally board", 700, 300), ("Proceed", 900, 600)]
        return out

    events, stats = _run(
        tmp_path, monkeypatch, _Engine(screen), still=lambda t: 20 <= t < 26.5, paint=_minimap
    )
    assert stats["static_frames"] == stats["menu_frames"] == 20  # 20-26.3 s at 3 fps
    assert not [e for e in events if e["type"] == "banner"]


def test_one_notice_in_still_gameplay_is_no_menu_text(tmp_path: Path, monkeypatch) -> None:
    def screen(t: float) -> list[tuple[str, float, float]]:
        out = [("Hold", 900, 820)]
        if 22 <= t < 24:  # one gameplay notice, sliding in (read twice)
            out.append(("Ridge sighted", 860, 400 if t < 23 else 420))
        return out

    events, stats = _run(
        tmp_path, monkeypatch, _Engine(screen), still=lambda t: 20 <= t < 26.5, paint=_minimap
    )
    # 6.3 s still with one line of new text: no menu text, below STATIC_BARE_MIN_S
    assert stats["static_frames"] == stats["menu_frames"] == 0
    notices = [(e["text"], e["t"], e["sightings"]) for e in events if e["text"] != "Hold"]
    assert notices == [("Ridge sighted", 22.0, 2)]  # its sighting is kept


def test_short_still_menu_in_a_sparsely_read_region_is_static(tmp_path: Path, monkeypatch) -> None:
    def screen(t: float) -> list[tuple[str, float, float]]:
        if 20.3 <= t < 25.5:  # a result screen with 2 lines of its own
            return [("Tally board", 700, 300), ("Proceed", 900, 600)]
        return [("Hold", 900, 820)]

    preset = _preset()
    preset["regions"] = [preset["regions"][0] | {"every": 6}]  # read every 2 s at 3 fps
    _, stats = _run(
        tmp_path, monkeypatch, _Engine(screen), preset, still=lambda t: 20.3 <= t < 25.4
    )
    # 20.33-25.33 s still; its lines are read at 22 s and kept alive at 24 s only, so
    # their ends are padded by the 2 s read interval to cover half of the part
    assert stats["static_frames"] == stats["menu_frames"] == 16


def test_long_still_menu_without_menu_text_is_static(tmp_path: Path, monkeypatch) -> None:
    def screen(t: float) -> list[tuple[str, float, float]]:
        # a 16 s still menu showing only a banner phrase (no new menu text), after a
        # menu grid (rule cover) at 6-12 s
        if 6 <= t < 12:
            return _menu()
        return [("Hull breached", 320, 220)] if 18 <= t < 34 else [("Hold", 900, 820)]

    first, second = _dirs(tmp_path, "near", "alone")
    events, stats = _run(first, monkeypatch, _Engine(screen), still=lambda t: 18 <= t < 34)
    assert stats["static_frames"] == 48  # 16 s at 3 fps, 6 s after the grid
    assert stats["menu_frames"] == 48 + 18
    assert not [e for e in events if e["type"] == "banner" and e["t"] >= 18]

    # the same still stretch with no menu frame within STATIC_ANCHOR_S is no static screen
    def alone(t: float) -> list[tuple[str, float, float]]:
        return screen(t) if t >= 18 else [("Hold", 900, 820)]

    _, stats = _run(second, monkeypatch, _Engine(alone), still=lambda t: 18 <= t < 34)
    assert stats["static_frames"] == stats["menu_frames"] == 0


def _still_records(times: list[float], grey: list[float]) -> list[dict[str, Any]]:
    """Frame records at ``times`` whose thumbnails are one grey level each, with
    their still run ids (:class:`StillRuns` at 3 fps)."""
    runs = menu_rules_mod.StillRuns(FPS)
    shape = menu_rules_mod.MENU.static_thumb[::-1]
    return [
        {"id": n, "t": t, "source": "rec.mp4", "boxes": [], "still": runs.add(t, np.full(shape, g))}
        for n, (t, g) in enumerate(zip(times, grey, strict=True))
    ]


def test_static_rule_needs_still_runs_and_feed_times() -> None:
    times = [n / 3 for n in range(40)]  # 13 s still
    still = _still_records(times, [90.0] * 40)
    # 13 s of stillness alone is no menu (#554); with 2 lines that stay it is
    assert set(menu_rules(still, feed_times=set())[0].values()) == {"none"}
    both = menu_rules(still, feed_times=set(), text_spans=[(0.0, 13.0), (0.0, 13.0)])[0]
    assert set(both.values()) == {"static"}
    assert set(menu_rules(still)[0].values()) == {"none"}  # no feed times: off
    # records without a still run (made before still runs existed): never static
    old = [{k: v for k, v in f.items() if k != "still"} for f in still]
    assert set(menu_rules(old, feed_times=set())[0].values()) == {"none"}
    # a small change (a cursor) stays still; a larger one starts a new run
    diff = menu_rules_mod.MENU.static_max_diff
    grey = [90.0] * 10 + [90 + 2 * diff] * 10 + [90 + 2.5 * diff] * 5 + [90 + 2 * diff] * 15
    # 2 menu lines read as the cursor's screen opens (3.5 s), on screen to the end: 0-3 s
    # is too short; 3.3-13 s holds still with the cursor
    lines = [(3.5, 13.0), (3.5, 13.0)]
    rules = menu_rules(_still_records(times, grey), feed_times=set(), text_spans=lines)[0]
    assert [rules[n] for n in (0, 9, 10, 22, 39)] == ["none", "none", "static", "static", "static"]
    # without menu text 9.7 s is below STATIC_BARE_MIN_S
    rules = menu_rules(_still_records(times, grey), feed_times=set())[0]
    assert set(rules.values()) == {"none"}


def test_static_menu_text_needs_lines_that_stay() -> None:
    times = [n / 3 for n in range(19)]  # 0-6.0 s still (a spawn map)
    records = _still_records(times, [90.0] * 19)

    def rules(spans: list[tuple[float, float]]) -> set[str]:
        return set(menu_rules(records, feed_times=set(), text_spans=spans)[0].values())

    assert rules([]) == {"none"}  # no menu text: below STATIC_BARE_MIN_S
    assert rules([(0.0, 6.0), (0.3, 6.0)]) == {"static"}  # 2 menu lines that stay
    assert rules([(-1.5, 6.0), (-1.5, 6.0)]) == {"static"}  # read as the menu opened
    assert rules([(0.0, 6.0)]) == {"none"}  # one notice line, however long
    assert rules([(2.0, 4.0), (2.0, 4.0)]) == {"none"}  # a 2-line notice box flashing 2 s
    assert rules([(2.0, 2.0), (3.0, 3.0)]) == {"none"}  # one-frame reads
    assert rules([(-3.0, 6.0), (-3.0, 6.0)]) == {"none"}  # read before the guard window


def test_bare_static_screen_needs_menu_frames_near_it() -> None:
    times = [n / 3 for n in range(40)]  # 0-13 s still, no menu text
    records = _still_records(times, [90.0] * 40)
    everything = {f["id"] for f in records}
    assert menu_rules_mod.static_frames(records, set()) == set()
    near = [13.0 + menu_rules_mod.MENU.static_anchor_s]  # another rule's menu frame after the part
    assert menu_rules_mod.static_frames(records, set(), None, near) == everything
    far = [13.0 + menu_rules_mod.MENU.static_anchor_s + 0.5]
    assert menu_rules_mod.static_frames(records, set(), None, far) == set()
    before = [-menu_rules_mod.MENU.static_anchor_s]
    assert menu_rules_mod.static_frames(records, set(), None, before) == everything
    # #1875: idle gameplay held still for over 45 s; however long a bare part holds still, it
    # needs menu frames near it
    long = _still_records([k / 3 for k in range(600)], [90.0] * 600)  # 0-199.7 s
    assert menu_rules_mod.static_frames(long, set()) == set()
    late = [long[-1]["t"] + menu_rules_mod.MENU.static_anchor_s]
    assert menu_rules_mod.static_frames(long, set(), None, late) == {f["id"] for f in long}
    assert set(menu_rules(records, feed_times=set(), text_spans=[])[0].values()) == {"none"}


def test_still_screen_with_menu_text_is_no_evidence_for_a_bare_one() -> None:
    # 0-6 s a still screen with 2 lines that stay, then 6.3-19.3 s another bare still screen
    # (a preparation phase after a text screen): only the first is static
    times = [n / 3 for n in range(58)]
    grey = [90.0] * 19 + [200.0] * 39
    records = _still_records(times, grey)
    rules = menu_rules(records, feed_times=set(), text_spans=[(0.0, 6.0), (0.0, 6.0)])[0]
    assert {rules[n] for n in range(19)} == {"static"}
    assert {rules[n] for n in range(19, 58)} == {"none"}


def test_static_goes_before_text_for_a_still_text_screen() -> None:
    times = [n / 3 for n in range(49)]  # 16 s still; 5 lines read together at 1-8 s
    records = _still_records(times, [90.0] * 49)
    lines = [(1.0, 8.0)] * menu_rules_mod.MENU.text_lines
    texts = text_frames(records, lines)
    assert texts  # the text rule fires on 1-8 s...
    rules = menu_rules(records, feed_times=set(), text_spans=lines)[0]
    # ...and the bare still screen around it is near those frames: static, not text
    assert {rules[i] for i in texts} == {"static"}


def test_static_runs_end_at_gaps() -> None:
    # equal thumbnails across a 30 s gap (a skipped range): no still run over it
    times = [0.0, 1 / 3, 2 / 3, 1.0, 9.0, 9 + 1 / 3, 9 + 2 / 3, 40.0, 40 + 1 / 3]
    records = _still_records(times, [90.0] * len(times))
    assert len({f["still"] for f in records}) == 3
    assert menu_rules_mod.static_frames(records, set()) == set()
    # long enough but too few frames (a very low OCR rate): no static screen
    sparse = [dict(f, still=0) for f in _still_records([0.0, 6.0], [90.0, 90.0])]
    assert menu_rules_mod.static_frames(sparse, set()) == set()


def test_small_hud_area_has_no_static_rule(tmp_path: Path, monkeypatch) -> None:
    corner = {"name": "notice", "x": 20, "y": 20, "w": 400, "h": 200, "kind": "notice"}
    preset = _preset() | {"regions": [corner | {"gate": "det"}]}

    def screen(t: float) -> list[tuple[str, float, float]]:
        return [("Hull breached", 40, 40)] if 20 <= t < 30 else []

    events, stats = _run(
        tmp_path, monkeypatch, _Engine(screen, ((20, 20, 400, 200),)), preset, lambda t: True
    )
    assert stats["static_area"] == 0.04  # 400 x 200 of 1920 x 1080
    assert stats["static_frames"] == 0
    assert [e["t"] for e in events if e["type"] == "banner"] == [20.0]


def test_progress_within_a_source(tmp_path: Path, monkeypatch) -> None:
    shares: list[float] = []
    _run(tmp_path, monkeypatch, _Engine(), on_progress=shares.append)
    assert shares == sorted(set(shares))  # rising, once per percent
    assert len(shares) == 100 and shares[0] == 0.0 and shares[-1] == 0.99


# --------------------------------------------------------------------------- text screens


def test_text_screen_needs_many_lines_that_stay() -> None:
    times = [n / 3 for n in range(75)]  # 25 s of moving frames
    records = _moving_records(times)

    def text(spans: list[tuple[float, float]]) -> list[float]:
        rules = menu_rules(records, feed_times=set(), text_spans=spans)[0]
        return [f["t"] for f in records if rules[f["id"]] == "text"]

    lobby = [(4.0, 14.0)] * 5  # 5 lines on screen 4-14 s
    assert text(lobby) == [t for t in times if 4.0 <= t <= 14.0]
    assert text(lobby[:4]) == []  # 4 lines: an objective, a location and an overlay or two
    assert text([(4.0, 9.5)] * 5) == []  # lines that stay 5.5 s (< TEXT_STAY_S)
    # a HUD player list on screen all match (> TEXT_STAY_MAX_S) and a 3-line notice box
    assert text([(-80.0, 20.0)] * 7 + [(4.0, 14.0)] * 3) == []
    assert text([(-80.0, 20.0)] * 7 + lobby) == [t for t in times if 4.0 <= t <= 14.0]
    # flashing notices and kill lines next to two lasting labels, however many at once
    assert text([(0.0, 20.0)] * 2 + [(4 + i / 3, 5 + i / 3) for i in range(30)]) == []
    # held 2.7 s (< TEXT_MIN_S): the stretch of frames with 5 such lines at once
    assert text([(4.0, 12.0)] * 4 + [(9.3, 15.3)]) == []
    assert text([(4.0, 12.0)] * 4 + [(9.0, 15.0)]) == [t for t in times if 9.0 <= t <= 12.0]
    # off without feed times or text spans (a HUD area too small for the static rule)
    assert set(menu_rules(records, text_spans=lobby)[0].values()) == {"none"}
    assert set(menu_rules(records, feed_times=set())[0].values()) == {"none"}
    assert menu_rules(records, feed_times=set(), text_spans=lobby)[1]["text_lines"] == 5


def test_text_screen_ends_at_gaps() -> None:
    # 5 lasting lines, but the frames 4-6 s and 8-10 s are apart by 2 s (a skipped range)
    times = [4.0, 4 + 1 / 3, 4 + 2 / 3, 5.0, 6.0, 8.0, 9.0, 10.0, 20.0]
    records = _moving_records(times)
    rules = menu_rules(records, feed_times=set(), text_spans=[(0.0, 12.0)] * 5)[0]
    assert set(rules.values()) == {"none"}  # each part holds 2 s
    # (staying lines, first read together): the sixth line came 5 s after the others
    shown = menu_rules_mod.staying_lines(records, [(0.0, 12.0)] * 5 + [(5.0, 12.0)])
    assert shown == [(5, 5)] * 3 + [(6, 5)] * 5 + [(0, 0)]


def test_text_screen_at_low_ocr_frame_rates() -> None:
    # --ocr-fps 0.5: frames 2 s apart, as far apart as StillRuns allows (2 frame intervals)
    records = _moving_records([2.0 * n for n in range(13)])  # 0-24 s
    lobby = [(4.0, 14.0)] * 5
    gap = menu_rules_mod.StillRuns(0.5).max_gap
    assert gap == 4.0
    rules = menu_rules(records, feed_times=set(), text_spans=lobby, max_gap=gap)[0]
    assert [f["t"] for f in records if rules[f["id"]] == "text"] == [
        4.0,
        6.0,
        8.0,
        10.0,
        12.0,
        14.0,
    ]
    rules = menu_rules(records, feed_times=set(), text_spans=lobby)[0]  # 1 s: never a stretch
    assert set(rules.values()) == {"none"}


def test_text_screen_skips_hud_lines_of_short_sources() -> None:
    times = [n / 3 for n in range(135)]  # a 45 s source, under TEXT_STAY_MAX_S
    records = _moving_records(times)

    def text(spans: list[tuple[float, float]], keys: list | None = None) -> list[float]:
        rules = menu_rules(records, feed_times=set(), text_spans=spans, text_keys=keys)[0]
        return [f["t"] for f in records if rules[f["id"]] == "text"]

    hud, lobby = [(0.0, 45.0)] * 7, [(4.0, 14.0)] * 5  # a player list on screen all along
    assert text(hud) == []
    # first read late: a missed read, a region read every few frames, a fade-in
    assert text([(1.5, 45.0)] * 7) == []
    assert text([(4.5, 45.0)] * 7) == []
    assert text(hud + lobby) == [t for t in times if 4.0 <= t <= 14.0]
    # the list hidden by a scoreboard at 20-25 s comes back as new spans of the same lines
    pieces = [(0.0, 20.0)] * 7 + [(25.0, 45.0)] * 7
    names = [f"player {i}" for i in range(7)] * 2
    assert text(pieces, names) == []
    assert text(pieces) != []  # without keys each piece is a screen of its own
    # the same lobby at the start and the end: on screen for under TEXT_HUD_SHARE of the read
    twice = [(0.0, 8.0)] * 5 + [(37.0, 45.0)] * 5
    shown = text(twice, [f"map {i}" for i in range(5)] * 2)
    assert shown == [t for t in times if t <= 8.0 or t >= 37.0]


def test_text_screen_needs_lines_read_together() -> None:
    times = [n / 3 for n in range(75)]
    records = _moving_records(times)

    def text(spans: list[tuple[float, float]]) -> list[float]:
        rules = menu_rules(records, feed_times=set(), text_spans=spans)[0]
        return [f["t"] for f in records if rules[f["id"]] == "text"]

    # gameplay labels that arrive one by one, 2.5 s apart: 5 on screen at 11-17 s
    labels = [(2.0 + 2.5 * i, 17.0) for i in range(4)] + [(11.0, 17.0)]
    assert text(labels) == []
    # a screen that opens with 3 of them at once
    assert text(labels[:2] + [(10.0, 17.0)] * 2 + [(11.0, 17.0)]) == [
        t for t in times if 11.0 <= t <= 17.0
    ]


def test_gap_between_menu_screens_is_a_menu() -> None:
    """#409: a loading screen between two menu screens (no text the rules see, no still run)
    was kept as gameplay, so lobby-heavy sources let lobby time reach the candidates."""
    times = [n / 3 for n in range(120)]  # 40 s of moving frames
    records = _moving_records(times)

    def fill(second: float | None, feed: set[float], frames=records) -> list[float]:
        spans = [(4.0, 10.0)] * 5  # a text screen
        spans += [(second, second + 6)] * 5 if second is not None else []  # and another
        rules = menu_rules(frames, feed_times=feed, text_spans=spans)[0]
        return [f["t"] for f in frames if rules[f["id"]] == "fill"]

    assert fill(18.0, set()) == [t for t in times if 10.0 < t < 18.0]  # 8 s apart
    assert fill(18.0, {14.0}) == []  # a feed sighting between them: gameplay
    assert fill(26.0, set()) == []  # 16 s apart (> MENU_FILL_S)
    # still gameplay at 14-30 s (the static rule) next to one text screen: no gap end
    still = [f | {"still": -1} if 14.0 <= f["t"] <= 30.0 else f for f in records]
    rules = menu_rules(still, feed_times=set(), text_spans=[(4.0, 10.0)] * 5)[0]
    assert {rules[f["id"]] for f in still if 14.0 <= f["t"] <= 30.0} == {"static"}
    assert fill(None, set(), still) == []


def test_moving_lobby_gives_no_events(tmp_path: Path, monkeypatch) -> None:
    events, stats = _run(tmp_path, monkeypatch, _Engine(_lobby))  # never still
    assert not [e for e in events if 20 <= e["t"] < 32]
    assert [(e["text"], e["t"]) for e in events if e["type"] == "banner"] == [("Squad wiped", 40.0)]
    assert stats["static_frames"] == 0
    assert stats["menu_frames"] == stats["text_frames"] > 0


def test_row_notices_that_stay_are_no_feed_lines(tmp_path: Path, monkeypatch) -> None:
    """A row_notices feed: a row that scrolls out is a notice, a row that stays all
    clip (lobby text in the feed's area) is none."""
    x, y, w, h = FEED
    preset = _preset() | {"feed": {"row_notices": True}}
    preset["regions"] = [
        *preset["regions"],
        {"name": "feed", "x": x, "y": y, "w": w, "h": h, "kind": "feed", "gate": "det"},
    ]

    def screen(t: float) -> list[tuple[str, float, float]]:
        out = [("Hold", 900, 820), ("Waiting for other players", 1650, 50)]
        if 10 <= t < 14:
            out.append(("Kip has left the game", 1650, 100))
        if 12 <= t < 16:  # a new row: Kip's row is read again (Ana's once: OCR noise)
            out.append(("Ana has left the game", 1650, 130))
        return out

    events, _ = _run(tmp_path, monkeypatch, _Engine(screen, (NOTICE, FEED)), preset)
    notices = [(e["text"], e["t"]) for e in events if e.get("region") == "feed"]
    assert notices == [("Kip has left the game", 10.0)]  # not the 60 s "Waiting" row


def _menu_over_feed(t: float) -> list[tuple[str, float, float]]:
    """The options menu at 20-30 s, with settings rows ("name | value") in the feed's
    area; an icon kill line (two names an icon apart) at 40-43 s."""
    if 20 <= t < 30:
        rows = [("Brightness", "Medium"), ("Subtitles", "Enabled")]
        feed = [(a, 1410, 100 + 40 * r) for r, (a, _) in enumerate(rows)]
        feed += [(b, 1640, 100 + 40 * r) for r, (_, b) in enumerate(rows)]
        return _menu() + feed
    out = [("Hold", 900, 820)]
    if 40 <= t < 43:
        out += [("Alder", 1410, 100), ("Boxer7", 1640, 100)]
    return out


def test_menu_rows_over_an_icon_feed_are_no_kills(tmp_path: Path, monkeypatch) -> None:
    """Settings rows of a menu over a discovered icon feed (``row_notices``) read as icon
    lines on the menu frames; those kills are dropped with the menu, the kill after it
    stays. Without the flag no icon line is read."""
    engine = _Engine(_menu_over_feed, (NOTICE, FEED))
    preset = _feed_preset() | {"feed": {"row_notices": True}}
    events, stats = _run(tmp_path, monkeypatch, engine, preset)
    assert stats["menu_frames"] == 30
    kills = [(e["killer"], e["victim"], e["t"]) for e in events if e["type"] == "kill"]
    assert kills == [("Alder", "Boxer7", 40.0)]
    (plain := tmp_path / "plain").mkdir()
    events, stats = _run(plain, monkeypatch, engine, _feed_preset())
    assert stats["menu_frames"] == 30
    assert [e for e in events if e["type"] == "kill"] == []


def _rows_on_quiet_menu(t: float) -> list[tuple[str, float, float]]:
    """The quiet menu at 20-30 s with 3 settings rows in the feed's area."""
    out = _quiet_menu(t)
    if 20 <= t < 30:
        rows = [("Brightness", "Medium"), ("Subtitles", "Enabled"), ("Capture", "Alpha")]
        out += [(a, 1410, 100 + 40 * r) for r, (a, _) in enumerate(rows)]
        out += [(b, 1640, 100 + 40 * r) for r, (_, b) in enumerate(rows)]
    return out


def test_rows_on_a_still_menu_over_an_icon_feed_are_no_kills(tmp_path: Path, monkeypatch) -> None:
    """Rows of a still menu read as icon kills open with the screen: no feed activity,
    so the static rule finds the menu and drops them with its text."""
    engine = _Engine(_rows_on_quiet_menu, (NOTICE, FEED))
    preset = _feed_preset() | {"feed": {"row_notices": True}}
    events, stats = _run(tmp_path, monkeypatch, engine, preset, still=lambda t: 20 <= t < 30)
    assert stats["menu_frames"] == stats["static_frames"] == 30
    assert [e for e in events if e["type"] == "kill"] == []
    assert not [e for e in events if 20 <= e["t"] < 30]


@pytest.mark.parametrize("end", [28.0, 31.0, 36.0])
def test_icon_kill_in_still_gameplay_is_kept(tmp_path: Path, monkeypatch, end: float) -> None:
    """An icon kill that turns up partway through still gameplay (shown 4, 7 or 12 s)
    is feed activity."""

    def screen(t: float) -> list[tuple[str, float, float]]:
        out = [("Hold", 900, 820)]
        if 24 <= t < end:
            out += [("Alder", 1410, 100), ("Boxer7", 1640, 100)]
        return out

    engine = _Engine(screen, (NOTICE, FEED))
    preset = _feed_preset() | {"feed": {"row_notices": True}}
    events, _ = _run(tmp_path, monkeypatch, engine, preset, still=lambda t: 20 <= t < 40)
    kills = [(e["killer"], e["victim"], e["t"]) for e in events if e["type"] == "kill"]
    assert kills == [("Alder", "Boxer7", 24.0)]


# ------------------------------------------------- feed rows first read inside a menu span (#1531)

_Row = tuple[str, str, float, float]  # killer, victim, shown from, shown to


def _menu_feed_screen(rows: list[_Row], menu: tuple[float, float] = (20, 30)):
    """The options grid over ``menu`` (rule cover) and one kill line "killer destroyed
    victim" per row of ``rows`` while it is shown, each on a feed line of its own."""

    def screen(t: float) -> list[tuple[str, float, float]]:
        out = _menu() if menu[0] <= t < menu[1] else [("Hold", 900, 820)]
        for i, (a, b, start, end) in enumerate(rows):
            if start <= t < end:
                y = 60 + 40 * i
                out += [(a, 1410, y), ("destroyed", 1500, y), (b, 1640, y)]
        return out

    return screen


def _feed_events(
    tmp_path: Path,
    monkeypatch,
    rows: list[_Row],
    menu: tuple[float, float] = (20, 30),
    team_colours: bool = False,
) -> list[dict[str, Any]]:
    """The kill events of one run; ``team_colours``: every parsed kill is an icon line whose
    names have two team colours (what a real feed row has), as the parser reads them."""
    if team_colours:
        real = FeedParser.parse

        def parse(self, *args, **kwargs):
            out = real(self, *args, **kwargs)
            for e in out:
                if e.get("type") == "kill":
                    e |= {"entry": "icon", "killer_hue": "red", "victim_hue": "blue"}
            return out

        monkeypatch.setattr(FeedParser, "parse", parse)
    engine = _Engine(_menu_feed_screen(rows, menu), (NOTICE, FEED))
    events, stats = _run(tmp_path, monkeypatch, engine, _feed_preset())
    assert stats["menu_spans"] == [[float(menu[0]), float(menu[1])]]
    return [e for e in events if e["type"] == "kill"]


def _feed_kills(
    tmp_path: Path, monkeypatch, rows: list[_Row], menu: tuple[float, float] = (20, 30)
) -> list[tuple[str, str, float]]:
    kills = _feed_events(tmp_path, monkeypatch, rows, menu)
    return [(e["killer"], e["victim"], e["t"]) for e in kills]


def test_rows_drawn_with_a_menu_over_the_feed_are_no_kills(tmp_path: Path, monkeypatch) -> None:
    """A menu opening over the feed area with 3 "X destroyed Y" rows (a scoreboard): none
    is a kill; a real kill after the menu stays."""
    rows = [
        ("Orrin", "Pell", 20, 30),
        ("Quade", "Sorrel", 20, 30),
        ("Tamsin", "Ulric", 20, 30),
        ("Varo", "Wynn", 40, 43),
    ]
    assert _feed_kills(tmp_path, monkeypatch, rows) == [("Varo", "Wynn", 40.0)]


def test_rows_appearing_together_partway_through_a_menu_are_dropped(
    tmp_path: Path, monkeypatch
) -> None:
    """3 rows first read on one frame at 25 s, no opening: a menu's batch, not a feed."""
    rows = [("Orrin", "Pell", 25, 30), ("Quade", "Sorrel", 25, 30), ("Tamsin", "Ulric", 25, 30)]
    assert _feed_kills(tmp_path, monkeypatch, rows) == []


@pytest.mark.parametrize("n", [1, 2])
def test_one_or_two_rows_appearing_partway_through_a_menu_are_kept(
    tmp_path: Path, monkeypatch, n: int
) -> None:
    """A feed adds a row, or two at once (a double kill), while a menu is open."""
    pairs = [("Orrin", "Pell"), ("Quade", "Sorrel")][:n]
    rows = [(a, b, 25, 30) for a, b in pairs]
    kills = _feed_kills(tmp_path, monkeypatch, rows)
    assert kills == [(a, b, 25.0) for a, b in pairs]


def test_row_read_only_just_after_a_menu_opened_is_dropped(tmp_path: Path, monkeypatch) -> None:
    """A row first read within the guard of the opening and gone before the menu closes is
    the menu's; the same row also shown after the menu is a kill, timed after the span."""
    assert _feed_kills(tmp_path, monkeypatch, [("Orrin", "Pell", 20.5, 30)]) == []
    (more := tmp_path / "more").mkdir()
    kills = _feed_kills(more, monkeypatch, [("Orrin", "Pell", 20.5, 35)])
    assert [(k, v) for k, v, _ in kills] == [("Orrin", "Pell")]
    assert kills[0][2] >= 30.0


def test_row_on_screen_before_a_menu_covers_it_is_one_kill(tmp_path: Path, monkeypatch) -> None:
    rows = [("Orrin", "Pell", 15, 40)]
    assert _feed_kills(tmp_path, monkeypatch, rows, menu=(20, 32)) == [("Orrin", "Pell", 15.0)]


def test_row_on_screen_before_a_menu_covers_it_keeps_its_menu_sightings(
    tmp_path: Path, monkeypatch
) -> None:
    """A row read before the menu span began and still shown inside it is one kill whose
    sightings on the menu frames are kept: it lasts until the row leaves."""
    kills = _feed_events(tmp_path, monkeypatch, [("Orrin", "Pell", 15, 25)], menu=(20, 32))
    assert [(e["killer"], e["victim"], e["t"]) for e in kills] == [("Orrin", "Pell", 15.0)]
    assert kills[0]["end"] >= 24.0


@pytest.mark.parametrize(
    "rows, kept",
    [
        ([("Orrin", "Pell", 25, 30), ("Quade", "Sorrel", 25, 30), ("Tamsin", "Ulric", 25, 30)], []),
        ([("Orrin", "Pell", 25, 30)], [25.0]),
        ([("Orrin", "Pell", 20.5, 30)], []),
    ],
    ids=["three together", "one later in the span", "one just after the opening"],
)
def test_kill_lines_with_team_colours_in_a_menu_span_need_a_changed_feed(
    tmp_path: Path, monkeypatch, rows: list[_Row], kept: list[float]
) -> None:
    """A kill line read only on menu frames needs both team colours and a changed feed (not
    just a late first read): a batch or a read at the opening is the menu's."""
    kills = _feed_events(tmp_path, monkeypatch, rows, team_colours=True)
    assert [e["t"] for e in kills] == kept


def test_feed_changed_boundaries() -> None:
    g, together = MENU.static_feed_guard_s, MENU.text_together
    spans = [[20.0, 30.0]]
    assert not _feed_changed(20.0 + g, spans, [], 1)  # not later than the guard after the start
    assert _feed_changed(20.0 + g + 0.01, spans, [], 1)
    assert _feed_changed(
        30.0, spans, [], 1
    )  # the span's end (one read interval after its last frame) counts, as before
    assert not _feed_changed(30.01, spans, [], 1)  # outside the span
    onset = 24.0  # a screen opening inside the span
    assert not _feed_changed(onset + g, spans, [onset], 1)
    assert _feed_changed(onset + g + 0.01, spans, [onset], 1)
    assert _feed_changed(onset - 0.5, spans, [onset], 1)  # an opening after it is no guard
    assert _feed_changed(25.0, spans, [], together - 1)
    assert not _feed_changed(25.0, spans, [], together)


# --------------------------------------------------------------------------- menu spans (#440)


def test_no_menu_gives_no_spans(tmp_path: Path, monkeypatch) -> None:
    def gameplay(t: float) -> list[tuple[str, float, float]]:
        return [("Hold", 900, 820)]

    _, stats = _run(tmp_path, monkeypatch, _Engine(gameplay))
    assert stats["menu_frames"] == 0 and stats["menu_spans"] == []


# a small picture inside a letterboxed frame (reference px): its 24 centre cells are 120 x 90
PICTURE = Picture(480, 270, 960, 540)


def _picture_records(picture: Picture) -> list[dict[str, Any]]:
    """The menu test's frame records of an interpretation: 10 frames of gameplay with 24 boxes
    along the left edge, then one with a box in each of the picture's 24 centre cells."""
    region = Region("notice", 0, 0, 1920, 1080, "notice", "det")
    interp = OcrInterpretation(
        "rec.mp4",
        OcrParams(game="zonewar", fps=3.0),
        preset_from_dict({"game": "zonewar", "regions": []}, None),
        (region,),
        (1920, 1080),
        {},
        picture=picture,
    )
    edge = [[20.0, 30.0 * i, 80.0, 30.0 * i + 20] for i in range(24)]
    centre = [
        [x, y, x + 20.0, y + 20.0]
        for x in (PICTURE.x + 120 * gx + 50 for gx in range(1, 7))
        for y in (PICTURE.y + 90 * gy + 35 for gy in range(1, 5))
    ]
    for n in range(11):
        boxes = centre if n == 10 else edge
        interp.add(FrameRec(n=n, t=n / 3, regions={"notice": {"g": "det", "boxes": boxes}}))
    return interp.frame_boxes


def test_menu_cover_is_measured_on_the_picture() -> None:
    # the boxes fill the picture's centre but only 8 of the frame's 24 centre cells
    frames = _picture_records(PICTURE)
    assert {tuple(f["picture"]) for f in frames} == {tuple(PICTURE.key())}
    rules, _ = menu_rules(frames)
    assert [rules[n] for n in range(11)] == ["none"] * 10 + ["cover"]
    # the same boxes on the frame itself are no menu: what the records lacked before
    rules, _ = menu_rules([{k: v for k, v in f.items() if k != "picture"} for f in frames])
    assert set(rules.values()) == {"none"}


def test_a_16_9_interpretation_records_no_picture() -> None:
    frames = _picture_records(FULL)
    assert all("picture" not in f for f in frames)
    assert set(menu_rules(frames)[0].values()) == {"none"}


# --------------------------------------------------- HUD area inside black bars (#1665)

HUD = (360, 280, 1200, 520)  # 0.30 of the game: over MENU.static_min_area
WORDS = ("Armory", "Barracks", "Courtyard", "Dockyard", "Embassy", "Foundry")


def _menu_pass(
    size: tuple[int, int], game: tuple[int, int, int, int], picture: Picture
) -> dict[str, Any]:
    """The stats of one game's pass in a ``size`` frame whose ``game`` rectangle (frame px)
    shows it: gameplay, a moving screen of 6 lines at 20-32 s and a still one of 2 at 60-72 s."""
    k = game[3] / 1080  # frame px per px of the game
    m = ref_map(*size)
    x, y = game[0] + HUD[0] * k, game[1] + HUD[1] * k
    region = Region(
        "notice",
        round(m.ref_x(x)),
        round(m.ref_y(y)),
        round(HUD[2] * k * m.to_ref_x),
        round(HUD[3] * k * m.to_ref_y),
        "notice",
        "det",
    )
    stats: dict[str, Any] = {}
    interp = OcrInterpretation(
        "rec.mp4",
        OcrParams(game="zonewar", fps=3.0),
        preset_from_dict({"game": "zonewar", "regions": []}, None),
        (region,),
        size,
        stats,
        picture.scale,
        picture,
    )
    for n in range(300):
        t = n / 3
        words = WORDS if 20 <= t < 32 else ("Garage", "Loadout") if 60 <= t < 72 else ()
        items = []
        for i, word in enumerate(words):
            x0, y0, x1, y1 = 100 * k, (40 + 75 * i) * k, 400 * k, (80 + 75 * i) * k
            items.append(([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], word, 0.95))
        read = {"g": "read", "items": items, "boxes": []}
        grey = 90 if 60 <= t < 72 else 80 * (n % 3)
        thumb = np.full((18, 32, 3), grey, np.uint8)
        interp.add(FrameRec(n=n, t=t, thumb=thumb, regions={"notice": read}))
    interp.finish()
    return stats


@pytest.mark.parametrize(
    ("size", "game"),
    [
        ((1080, 1920), (0, 656, 1080, 608)),  # bars at the top and bottom of a vertical frame
        ((2560, 1080), (320, 0, 1920, 1080)),  # bars at the sides of a 21:9 frame
    ],
)
def test_a_game_inside_black_bars_gets_the_menu_rules_it_gets_without(
    size: tuple[int, int], game: tuple[int, int, int, int]
) -> None:
    m = ref_map(*size)
    x, y, w, h = game
    left, top = round(m.ref_x(x)), round(m.ref_y(y))
    picture = Picture(left, top, round(m.ref_x(x + w)) - left, round(m.ref_y(y + h)) - top)
    plain = _menu_pass((1920, 1080), (0, 0, 1920, 1080), FULL)
    barred = _menu_pass(size, game, picture)
    assert plain["static_frames"] > 0 and plain["text_frames"] > 0
    keys = ("menu_frames", "static_frames", "text_frames", "menu_spans")
    assert {k: barred[k] for k in keys} == {k: plain[k] for k in keys}
    assert barred["static_area"] == plain["static_area"] == 0.3


@pytest.mark.parametrize(
    "size", [(1920, 1080), (1366, 768), (1440, 1080), (1080, 1920), (2560, 1080)]
)
def test_the_hud_area_without_black_bars_is_its_share_of_the_frame(size: tuple[int, int]) -> None:
    """Exactly, whatever the reference px round to: no result changes without bars. FULL is also
    the picture of a read made before pictures were found."""
    rect = (10, 20, 333, 251)
    share = 333 * 251 / (size[0] * size[1])
    assert _picture_share(rect, frame_picture(*size), size) == share
    assert _picture_share(rect, FULL, size) == share


def test_a_region_over_the_black_bars_counts_only_inside_the_picture() -> None:
    size = (2560, 1080)  # 1920 x 810 at y 135 in the reference
    sides = Picture(240, 135, 1440, 810)
    assert _picture_share((0, 0, 2560, 1080), sides, size) == pytest.approx(1.0)
    assert _picture_share((0, 0, 320 + 480, 1080), sides, size) == pytest.approx(0.25)
    assert _picture_share((0, 0, 300, 1080), sides, size) == 0.0


# a 16:9 game in a vertical frame, and a HUD area half over the bar above it: thumbnail rows 0-8
# of 18 touch the bar, rows 9-17 show the game
TALL = (1080, 1920)
TALL_PICTURE = Picture(656, 369, 608, 342)
HALF = Region("hud", 656, 41, 608, 670, "notice", "det")


def _flicker_pass(
    regions: tuple[Region, ...], size: tuple[int, int], picture: Picture, first: int, last: int = 18
) -> tuple[OcrInterpretation, dict[str, Any]]:
    """120 s of calm gameplay: the thumbnail rows from ``first`` to ``last`` change by 4 grey
    levels every frame, the others are black."""
    stats: dict[str, Any] = {}
    interp = OcrInterpretation(
        "rec.mp4",
        OcrParams(game="zonewar", fps=3.0),
        preset_from_dict({"game": "zonewar", "source": "discovered", "regions": []}, None),
        regions,
        size,
        stats,
        picture.scale,
        picture,
    )
    for n in range(360):
        thumb = np.zeros((18, 32, 3), np.uint8)
        thumb[first:last] = 90 + 4 * (n % 2)
        reads = {r.name: {"g": "det", "boxes": []} for r in regions}
        interp.add(FrameRec(n=n, t=n / 3, thumb=thumb, regions=reads))
    return interp, stats


def test_black_bars_under_the_hud_area_do_not_hide_movement() -> None:
    """The bars never change: in the mean over all cells they halved the change of 4 levels,
    under MENU.static_max_diff, so calm gameplay was one long still screen (#1665)."""
    full = Region("hud", 0, 0, 1920, 1080, "notice", "det")
    for args in (((full,), (1920, 1080), FULL, 0), ((HALF,), TALL, TALL_PICTURE, 9)):
        interp, stats = _flicker_pass(*args)
        interp.finish()
        assert stats["static_area"] == 1.0
        assert stats["static_frames"] == 0
        assert stats["menu_spans"] == []


@pytest.mark.parametrize(
    ("chat_h", "last"),
    [
        (100, 18),  # chat over the top of the picture: the rest of it still moves
        # chat over all of it but one row of cells, which holds still: too little to judge, and
        # the cells over the bars do not add to it
        (290, 17),
    ],
)
def test_chat_beside_black_bars_is_masked_inside_the_picture_only(chat_h: int, last: int) -> None:
    chat = Region("chat", 656, 369, 608, chat_h, "feed", "det")
    interp, _ = _flicker_pass((HALF, chat), TALL, TALL_PICTURE, 9, last)
    before = [f["still"] for f in interp.frame_boxes]
    interp._still_without_chat({"chat": []})
    assert [f["still"] for f in interp.frame_boxes] == before == list(range(360))


@pytest.mark.parametrize(
    ("size", "picture", "rect"),
    [
        ((1920, 1080), FULL, (0, 0, 1920, 1080)),
        ((1440, 1080), frame_picture(1440, 1080), (0, 0, 1440, 1080)),  # 4:3, no bars
        (TALL, frame_picture(*TALL), (0, 0, 1080, 1920)),
        (TALL, TALL_PICTURE, (0, 656, 1080, 608)),  # bars, but the HUD area ends at them
    ],
)
def test_no_thumbnail_cell_is_masked_without_bars_under_the_hud_area(
    size: tuple[int, int], picture: Picture, rect: tuple[int, int, int, int]
) -> None:
    assert _picture_cells(rect, picture, size) is None
