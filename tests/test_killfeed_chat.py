"""Stream chat in a discovered feed region: the chat label's thresholds, the lines it counts
and the events a chat region gives up (synthetic reads, invented names; no OCR)."""

from __future__ import annotations

import json
import logging
import random
import string
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from cutpoint.events import killfeed, ocr_raw, ocr_read
from cutpoint.events.common import Source
from cutpoint.events.feed_parser import FeedParser
from cutpoint.events.killfeed import OcrParams, detect_ocr_events
from cutpoint.events.menu_rules import _clear_cells
from cutpoint.events.ocr_read import (
    CHAT_LINES_PER_HOUR,
    CHAT_MERGE_WITHIN_S,
    CHAT_MIN_FOOTAGE_S,
    CHAT_UNSURE_LINES_PER_HOUR,
    FrameRec,
    OcrInterpretation,
    _chat_lines,
    chat_label,
    merged_lines,
)
from cutpoint.events.regions import Region, preset_from_dict

# ------------------------------------------------------------------------ chat_label


@pytest.mark.parametrize(
    ("lines", "hours", "label"),
    [
        (6000, 1.0, "chat"),  # at the chat rate
        (5999, 1.0, "unsure"),  # just below it
        (3000, 1.0, "unsure"),  # at the unsure rate
        (2999, 1.0, "feed"),  # just below it
        (1000, 599 / 3600, "short"),  # under 10 minutes: too short to tell, at a chat rate
        (100, 599 / 3600, "feed"),  # under 10 minutes, a feed rate
        (1000, 600 / 3600, "chat"),  # exactly 10 minutes counts, at 6000/h
    ],
)
def test_chat_label_thresholds_and_footage_floor(lines: int, hours: float, label: str) -> None:
    assert chat_label(lines, hours)[0] == label


def test_chat_label_rate_and_no_footage() -> None:
    assert chat_label(12000, 2.0) == ("chat", 6000.0)
    assert chat_label(500, 0.0) == ("feed", 0.0)
    assert CHAT_MIN_FOOTAGE_S == 600.0


# ---------------------------------------------------------------------- _chat_lines


def test_chat_lines_collapse_variants_and_ignore_weak_items() -> None:
    box = [[0, 0], [10, 0], [10, 10]]
    items = [
        (box, "Mango Fan: GG, nice!", 0.9),
        (box, "mango fan gg nice", 0.8),  # case and punctuation variants of the first
        (box, "MANGO FAN... GG NICE!!", 0.7),
        (box, "Hi", 0.95),  # fewer than 3 letters or digits
        (box, "?!.", 0.95),  # no letters at all
        (box, "Totally different line", 0.59),  # not sure enough
        (box, "Another line", 0.6),  # at the confidence floor
        (box, "ok1", 0.9),  # three characters count
    ]
    assert _chat_lines(items) == {"mango fan gg nice", "another line", "ok1"}


def test_chat_lines_count_non_latin_text() -> None:
    box = [[0, 0], [10, 0], [10, 10]]
    items = [
        (box, "안녕하세요 여러분", 0.9),
        (box, "こんにちは みなさん", 0.9),
        (box, "大家好今天玩什么", 0.9),
    ]
    assert len(_chat_lines(items)) == 3


# --------------------------------------------------------------------- merged_lines (#1611)


def test_merged_lines_count_close_ocr_variants_of_a_line_once() -> None:
    first = {
        "nova joined the blue team": 0.0,
        "nova joincd the blue team": 0.3,  # OCR variants of the same row, read again
        "nova jo1ned the blue tearn": 0.7,
        "rook left the match early": 0.7,  # another line, at the same time
        "rook 1eft the match early": 1.0,
    }
    assert merged_lines(first) == 2
    assert merged_lines({}) == 0


def test_merged_lines_keep_a_group_open_while_its_variants_come() -> None:
    step = CHAT_MERGE_WITHIN_S * 0.75
    line = "nova joined the blue team"
    # each variant comes within the window of the one before: one group, though the last
    # comes long after the first
    chained = {line: 0.0, "nova joincd the blue team": step, "nova jo1ned the blue team": 2 * step}
    assert merged_lines(chained) == 1
    # the same variant after a gap longer than the window is a new line
    assert merged_lines({line: 0.0, "nova joincd the blue team": CHAT_MERGE_WITHIN_S + 1}) == 2


def test_merged_lines_keep_varied_lines_apart() -> None:
    # 2000 varied lines read within seconds of each other: many open groups at once
    first = {_chat(n): n / 100 for n in range(2000)}
    assert merged_lines(first) == len(first)


# ------------------------------------------------------ OcrInterpretation drops chat

FPS = 1.0
SEC = 1200  # 20 min of 1 fps frames: 1/3 h
HOURS = SEC / FPS / 3600
KILL_AT = (100, 400, 700)
CHAT_BOX = Region("chat_box", 0, 0, 400, 400, "feed")
GAME_FEED = Region("game_feed", 1500, 0, 400, 400, "feed")
BOX = [[0, 0], [100, 0], [100, 20], [0, 20]]


def _chat(*key: int) -> str:
    """An invented chat line of 2-6 words of random letters, the same for the same ``key``:
    varied text like real chat, so the close OCR variants merge
    (:func:`~cutpoint.events.ocr_read.merged_lines`) leaves its lines apart."""
    rng = random.Random(":".join(map(str, key)))
    words = (
        "".join(rng.choices(string.ascii_lowercase, k=rng.randint(2, 8)))
        for _ in range(rng.randint(2, 6))
    )
    return f"user{rng.randint(1, 999)}: " + " ".join(words)


def _kill(n: int) -> list[tuple[Any, str, float]]:
    return [(BOX, f"Pilot{n} destroyed Target{n}", 0.95)]


def _preset(tmp_path: Path, source: str | None) -> Any:
    data: dict[str, Any] = {"game": "tilefall", "regions": []}
    if source is not None:
        data["source"] = source
    path = tmp_path / "tilefall.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return preset_from_dict(data, path)


def _run(
    tmp_path: Path,
    rates: dict[str, int],
    source: str | None = "discovered",
    sec: int = SEC,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """20 minutes of frames: region ``r`` reads ``rates[r]`` distinct invented chat lines per
    frame, and every region reads one kill at each of KILL_AT."""
    regions = tuple(r for r in (CHAT_BOX, GAME_FEED) if r.name in rates)
    stats: dict[str, Any] = {}
    interp = OcrInterpretation(
        "rec.mp4",
        OcrParams(game="tilefall", fps=FPS),
        _preset(tmp_path, source),
        regions,
        (1920, 1080),
        stats,
    )
    for n in range(sec):
        recs = {}
        for r in regions:
            items = [(BOX, _chat(n, k), 0.9) for k in range(rates[r.name])]
            recs[r.name] = {"g": "read", "items": (_kill(n) if n in KILL_AT else []) + items}
        interp.add(FrameRec(n=n, t=n / FPS, regions=recs))
    return interp.finish(), stats


def _kills(events: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in events:
        if e["type"] == "kill":
            out[e["region"]] = out.get(e["region"], 0) + 1
    return out


def test_chat_region_gives_no_events_and_other_regions_keep_theirs(tmp_path: Path) -> None:
    # 3 distinct lines per frame over 1/3 h: about 10800/h; the game feed reads only its kills
    events, stats = _run(tmp_path, {"chat_box": 3, "game_feed": 0})
    assert _kills(events) == {"game_feed": 3}
    info = stats["feed_regions"]
    assert set(info) == {"chat_box", "game_feed"}
    assert set(info["chat_box"]) == {
        "label",
        "lines_per_hour",
        "lines",
        "merged",
        "hours",
        "bands",
        "dropped",
    }
    assert info["chat_box"]["label"] == "chat"
    assert info["chat_box"]["dropped"] == {"kill": 3}
    assert info["chat_box"]["lines"] >= 3 * SEC
    assert info["chat_box"]["merged"] == info["chat_box"]["lines"]  # varied chat: none merge
    assert info["chat_box"]["lines_per_hour"] >= CHAT_LINES_PER_HOUR
    assert info["chat_box"]["hours"] == round(HOURS, 3)
    assert info["game_feed"]["label"] == "feed"
    assert info["game_feed"]["dropped"] == {}


# --------------------------------- close OCR variants of rows read again count once (#1611)


def _garble(text: str, rng: random.Random) -> str:
    """``text`` with one or two letters misread, as OCR does on a frame now and then."""
    chars = list(text)
    for _ in range(rng.randint(1, 2)):
        chars[rng.randrange(len(chars))] = rng.choice(string.ascii_lowercase)
    return "".join(chars)


def _scroll_run(
    tmp_path: Path, every_s: float, kills: bool = False
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """15 minutes at 3 fps of one discovered region that scrolls: a new line at the bottom every
    ``every_s`` s, the last 6 lines on screen and read again on each frame, half of the reads
    with one or two letters misread. With ``kills`` the first lines at or after KILL_AT s are
    kill lines, read whole."""
    fps, sec, rows = 3.0, 900, 6
    rng = random.Random(1611)
    region = Region("box", 0, 0, 400, 400, "feed")
    stats: dict[str, Any] = {}
    interp = OcrInterpretation(
        "rec.mp4",
        OcrParams(game="tilefall", fps=fps),
        _preset(tmp_path, "discovered"),
        (region,),
        (1920, 1080),
        stats,
    )
    shown: list[str] = []
    made = 0
    todo = list(KILL_AT) if kills else []
    for n in range(int(sec * fps)):
        t = n / fps
        while made * every_s <= t:
            line = _chat(made, 7)
            if todo and made * every_s >= todo[0]:
                at = todo.pop(0)
                line = f"Pilot{at} destroyed Target{at}"
            shown = [*shown, line][-rows:]
            made += 1
        items = [
            (
                _box(20 + 30 * i),
                line if "destroyed" in line or rng.random() < 0.5 else _garble(line, rng),
                0.9,
            )
            for i, line in enumerate(shown)
        ]
        interp.add(FrameRec(n=n, t=t, regions={"box": {"g": "read", "items": items}}))
    return interp.finish(), stats


def test_a_log_read_again_with_ocr_variants_is_no_chat(tmp_path: Path) -> None:
    # a log row every 4 s (900 lines/h), each read again with misread letters for 24 s
    events, stats = _scroll_run(tmp_path, 4.0, kills=True)
    info = stats["feed_regions"]["box"]
    assert info["lines"] / info["hours"] >= CHAT_LINES_PER_HOUR  # counted raw: chat
    assert info["lines_per_hour"] < CHAT_UNSURE_LINES_PER_HOUR  # its variants merged: a feed
    assert info["label"] == "feed"
    assert "bands" not in info
    assert _kills(events) == {"box": len(KILL_AT)}


def test_fast_varied_chat_with_ocr_variants_stays_chat(tmp_path: Path) -> None:
    # 8000 different messages per hour, each read again with misread letters while on screen
    events, stats = _scroll_run(tmp_path, 3600 / 8000, kills=True)
    info = stats["feed_regions"]["box"]
    assert info["label"] == "chat"
    assert info["merged"] < info["lines"]
    assert info["lines_per_hour"] >= CHAT_LINES_PER_HOUR
    assert info["dropped"] == {"kill": len(KILL_AT)}
    assert _kills(events) == {}


# ----------------------------------------------- a game log under stream chat (#1532)

LOG_FPS = 3.0  # a chat row shows a new line at each frame: over the chat rate at 3 fps
LOG_SEC = 780  # seconds of footage: over CHAT_MIN_FOOTAGE_S, the last of LOG_KILLS inside
LOG_KILLS = tuple(3 * s for s in KILL_AT)  # frames


def _box(y: int, h: int = 20, k: float = 1.0) -> list[list[int]]:
    """A text box at row ``y`` of height ``h``, both scaled by ``k``."""
    y0, y1, x1 = round(y * k), round((y + h) * k), round(200 * k)
    return [[0, y0], [x1, y0], [x1, y1], [0, y1]]


def _bands_run(
    tmp_path: Path,
    *,
    chat_ys: tuple[int, ...] = (20, 50, 80, 110, 140, 170, 200, 230),
    log_ys: tuple[int, ...] = (340, 370),
    log_h: int = 20,
    log_lines_per_frame: int = 0,
    log_misread: float = 0.0,
    stripe_ys: tuple[int, ...] = (),
    source: str | None = "discovered",
    sec: int = LOG_SEC,
    size: tuple[int, int] = (1920, 1080),
    text_scale: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One discovered region: stream chat rows (a new line each frame), log rows (a line that
    changes every 3 minutes, or ``log_lines_per_frame`` new lines each frame; a
    ``log_misread`` share of its reads with one or two letters misread) of ``log_h`` px and ``stripe_ys`` rows of a line that never changes; at LOG_KILLS a kill by a Pilot on
    the last log row and one by a Viewer on the second chat row. ``size`` is the frame size
    (boxes scale with its height over 1080) and ``text_scale`` scales row positions and heights."""
    k = size[1] / 1080
    sc = k * text_scale
    rng = random.Random(1611)
    region = Region("box", 0, 0, 400, 400, "feed")
    stats: dict[str, Any] = {}
    interp = OcrInterpretation(
        "rec.mp4",
        OcrParams(game="tilefall", fps=LOG_FPS),
        _preset(tmp_path, source),
        (region,),
        size,
        stats,
    )
    for n in range(int(sec * LOG_FPS)):
        kill = n in LOG_KILLS
        items: list[tuple[Any, str, float]] = []
        for k, y in enumerate(chat_ys):
            text = f"Viewer{n} destroyed Chatter{n}" if kill and k == 1 else _chat(n, k)
            items.append((_box(y, 20, sc), text, 0.95))
        for k, y in enumerate(stripe_ys):
            items.append((_box(y, 20, sc), f"stripe{k} never changes", 0.9))
        for j, y in enumerate(log_ys):
            text = f"logline {n // 540 + j} state"
            if log_lines_per_frame:
                text = _chat(n, j, 1)
            elif log_misread:
                text = _chat(n // 540 + j, 9)  # a log line, unlike the next one
                if rng.random() < log_misread:
                    text = _garble(text, rng)
            if kill and j == len(log_ys) - 1:
                text = f"Pilot{n} destroyed Target{n}"
            items.append((_box(y, log_h, sc), text, 0.95))
        interp.add(FrameRec(n=n, t=n / LOG_FPS, regions={"box": {"g": "read", "items": items}}))
    return interp.finish(), stats


def _who(events: list[dict[str, Any]]) -> set[str]:
    """Which kills survived: "log" (a Pilot's), "chat" (a Viewer's)."""
    return {
        "log" if str(e.get("killer", "")).startswith("Pilot") else "chat"
        for e in events
        if e["type"] == "kill"
    }


def _band_labels(stats: dict[str, Any]) -> list[str]:
    return [b["label"] for b in stats["feed_regions"]["box"]["bands"]]


def test_log_under_chat_with_another_text_height_keeps_its_kills(tmp_path: Path) -> None:
    events, stats = _bands_run(tmp_path, log_h=24)  # 20 % taller than the chat
    info = stats["feed_regions"]["box"]
    assert info["label"] == "chat"
    assert _who(events) == {"log"}
    assert _band_labels(stats) == ["chat", "feed"]
    assert set(info["bands"][0]) == {
        "y0",
        "y1",
        "text_h",
        "lines",
        "merged",
        "lines_per_hour",
        "label",
    }
    assert info["bands"][0]["lines_per_hour"] >= CHAT_LINES_PER_HOUR
    assert info["bands"][1]["lines_per_hour"] < CHAT_UNSURE_LINES_PER_HOUR
    assert info["bands"][0]["y1"] == info["bands"][1]["y0"]
    assert info["dropped"] == {"kill": 3}  # the chat's kills only


def test_a_log_band_read_again_with_ocr_variants_keeps_its_kills(tmp_path: Path) -> None:
    # the log rows are read again with misread letters: counted raw they read like chat, their
    # variants merged like a log (#1611)
    events, stats = _bands_run(tmp_path, log_h=24, log_misread=0.8)
    info = stats["feed_regions"]["box"]
    assert info["label"] == "chat"
    assert _band_labels(stats) == ["chat", "feed"]
    log = info["bands"][1]
    assert log["lines"] / info["hours"] >= CHAT_LINES_PER_HOUR
    assert log["merged"] < log["lines"]
    assert log["lines_per_hour"] < CHAT_UNSURE_LINES_PER_HOUR
    assert _who(events) == {"log"}
    assert info["dropped"] == {"kill": 3}  # the chat's kills only


@pytest.mark.parametrize(
    ("size", "text_scale"),
    [((1920, 1080), 1.0), ((1280, 720), 1.0), ((1920, 1080), 0.5)],
)
def test_log_under_chat_of_the_same_height_is_told_apart_by_its_rate(
    tmp_path: Path, size: tuple[int, int], text_scale: float
) -> None:
    events, stats = _bands_run(tmp_path, size=size, text_scale=text_scale)
    assert _who(events) == {"log"}
    assert _band_labels(stats) == ["chat", "feed"]
    assert stats["feed_regions"]["box"]["dropped"] == {"kill": 3}


def test_one_log_row_at_the_bottom_edge_is_kept(tmp_path: Path) -> None:
    events, stats = _bands_run(tmp_path, log_ys=(370,))
    assert _who(events) == {"log"}
    assert _band_labels(stats) == ["chat", "feed"]


def test_a_quiet_stripe_in_the_middle_of_chat_is_not_a_log(tmp_path: Path) -> None:
    # chat above and below two rows of lines that never change: no edge, so no feed
    events, stats = _bands_run(
        tmp_path,
        chat_ys=(20, 50, 80, 110, 230, 260, 290, 320),
        log_ys=(),
        stripe_ys=(155, 185),
    )
    assert _who(events) == set()
    assert stats["feed_regions"]["box"]["label"] == "chat"
    bands = stats["feed_regions"]["box"]["bands"]
    assert len(bands) == 3
    assert bands[1]["lines_per_hour"] < CHAT_UNSURE_LINES_PER_HOUR  # a feed rate, yet in the middle
    assert _band_labels(stats) == ["chat"] * 3
    assert stats["feed_regions"]["box"]["dropped"] == {"kill": 3}


def test_a_log_as_busy_as_chat_is_dropped_with_it(tmp_path: Path) -> None:
    # the log's text is taller (two bands), but its rows show new lines as often as chat's
    events, stats = _bands_run(tmp_path, log_h=24, log_lines_per_frame=1)
    assert _who(events) == set()
    assert _band_labels(stats) == ["chat", "chat"]
    assert stats["feed_regions"]["box"]["dropped"] == {"kill": 6}


def test_all_chat_region_drops_every_event(tmp_path: Path) -> None:
    events, stats = _bands_run(tmp_path, log_ys=())
    assert _kills(events) == {}
    assert _band_labels(stats) == ["chat"]
    assert stats["feed_regions"]["box"]["dropped"] == {"kill": 3}


def test_a_static_row_at_the_top_edge_of_chat_is_not_a_feed_band(tmp_path: Path) -> None:
    # a header that never changes above chat, and no log: fewer than LOG_MIN_LINES lines
    events, stats = _bands_run(tmp_path, log_ys=(), stripe_ys=(0,))
    assert _kills(events) == {}
    assert "feed" not in _band_labels(stats)
    assert "unsure" not in _band_labels(stats)
    assert set(_band_labels(stats)) == {"chat"}
    assert stats["feed_regions"]["box"]["label"] == "chat"


def test_hand_made_preset_keeps_a_mixed_region_whole(tmp_path: Path) -> None:
    events, stats = _bands_run(tmp_path, log_h=24, source=None)
    info = stats["feed_regions"]["box"]
    assert info["label"] == "feed"
    assert info["chat_like"] is True
    assert "bands" not in info
    assert _who(events) == {"log", "chat"}
    assert info["dropped"] == {}


def test_footage_under_ten_minutes_is_not_cut_in_bands(tmp_path: Path) -> None:
    events, stats = _bands_run(tmp_path, log_h=24, sec=500)
    info = stats["feed_regions"]["box"]
    assert info["label"] == "feed"
    assert info["too_short"] is True
    assert "bands" not in info
    assert _who(events) == {"log", "chat"}


def test_feed_parser_events_carry_their_row_and_the_tracker_output_none() -> None:
    parser = FeedParser({}, (), 1.0)
    img = np.zeros((400, 400, 3), np.uint8)
    items = [
        (_box(40, 30), "Kip destroyed Alder", 0.9),
        (_box(200, 30), "Birch destroyed Cedar", 0.9),
    ]
    events = parser.parse(img, items)
    assert sorted(e["_row_y"] for e in events) == [55.0, 215.0]
    # the interpretation puts them on the tracker, whose events are plain
    out, _ = _bands_run_plain()
    assert out
    assert not [k for e in out for k in e if k.startswith("_")]


def _bands_run_plain() -> tuple[list[dict[str, Any]], None]:
    region = Region("box", 0, 0, 400, 400, "feed")
    interp = OcrInterpretation(
        "rec.mp4", OcrParams(game="tilefall", fps=FPS), None, (region,), (1920, 1080), {}
    )
    for n in range(5):
        items = [(_box(100), f"Pilot{n} destroyed Target{n}", 0.95)]
        interp.add(FrameRec(n=n, t=n / FPS, regions={"box": {"g": "read", "items": items}}))
    return interp.finish(), None


def test_unsure_region_stays_a_feed_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="cutpoint.events.ocr_read")
    # one line per frame: about 3600/h, between the two rates
    events, stats = _run(tmp_path, {"chat_box": 1, "game_feed": 0})
    info = stats["feed_regions"]["chat_box"]
    assert CHAT_UNSURE_LINES_PER_HOUR <= info["lines_per_hour"] < CHAT_LINES_PER_HOUR
    assert info["label"] == "feed"
    assert info["unsure"] is True
    assert "chat_like" not in info
    assert info["dropped"] == {}
    assert _kills(events) == {"chat_box": 3, "game_feed": 3}
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("may be stream chat" in m for m in warned)


@pytest.mark.parametrize("source", [None, "user"])
def test_hand_made_preset_is_never_relabelled_chat(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, source: str | None
) -> None:
    caplog.set_level(logging.INFO, logger="cutpoint.events.ocr_read")
    events, stats = _run(tmp_path, {"chat_box": 3, "game_feed": 0}, source=source)
    info = stats["feed_regions"]["chat_box"]
    assert info["label"] == "feed"
    assert info["chat_like"] is True
    assert info["dropped"] == {}
    assert _kills(events) == {"chat_box": 3, "game_feed": 3}
    assert any(
        "not discovered" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
    )


def test_real_feed_with_few_distinct_lines_keeps_its_kills(tmp_path: Path) -> None:
    # a game log that shows the same few lines over and over is a handful of distinct lines
    events, stats = _run(tmp_path, {"game_feed": 0})
    assert _kills(events) == {"game_feed": 3}
    info = stats["feed_regions"]["game_feed"]
    assert info["label"] == "feed"
    assert "unsure" not in info
    assert "chat_like" not in info
    assert info["lines"] == 3  # only the three kill lines


def test_short_footage_keeps_the_feed_with_a_warning_and_its_events(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="cutpoint.events.ocr_read")
    # 500 s at a chat rate: under the 10 minute floor
    events, stats = _run(tmp_path, {"chat_box": 3, "game_feed": 0}, sec=500)
    info = stats["feed_regions"]["chat_box"]
    assert info["label"] == "feed"
    assert info["too_short"] is True
    assert info["dropped"] == {}
    assert info["lines_per_hour"] >= CHAT_LINES_PER_HOUR
    assert _kills(events) == {"chat_box": 2, "game_feed": 2}
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("too short to tell" in m for m in warned)


@pytest.mark.parametrize(
    ("rate", "source", "sec", "kills"),
    [
        (1, "discovered", SEC, 3),  # unsure
        (3, "discovered", 500, 2),  # too short to tell
        (3, None, SEC, 3),  # chat-like, but a hand-made preset
    ],
)
def test_plate_kills_are_dropped_where_the_region_may_be_chat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rate: int,
    source: str | None,
    sec: int,
    kills: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # every kill read as plate_split reads one (#1789): the chat region's go, the feed's stay
    parse = FeedParser.parse

    def plate_parse(self: FeedParser, *a: Any, **k: Any) -> list[dict[str, Any]]:
        return [e | {"_plate": True} if e["type"] == "kill" else e for e in parse(self, *a, **k)]

    monkeypatch.setattr(FeedParser, "parse", plate_parse)
    caplog.set_level(logging.INFO, logger="cutpoint.events.ocr_read")
    events, stats = _run(tmp_path, {"chat_box": rate, "game_feed": 0}, source=source, sec=sec)
    assert _kills(events) == {"game_feed": kills}
    assert stats["feed_regions"]["chat_box"]["dropped"] == {"kill": kills}
    assert stats["feed_regions"]["game_feed"]["dropped"] == {}
    assert not [k for e in events for k in e if k.startswith("_")]
    said = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    line = f"region 'chat_box' may be stream chat: {kills} kill(s) read only at an icon on a plate"
    assert sum(line in m for m in said) == 1
    assert not any("'game_feed' may be stream chat" in m for m in said)


def test_a_plate_kill_in_a_log_band_of_chat_is_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a chat region keeps its log band's kills (#1532), but not those only plate_split read
    flagged = f"Pilot{LOG_KILLS[0]}"
    parse = FeedParser.parse

    def plate_parse(self: FeedParser, *a: Any, **k: Any) -> list[dict[str, Any]]:
        evs = parse(self, *a, **k)
        return [e | {"_plate": True} if e.get("killer") == flagged else e for e in evs]

    monkeypatch.setattr(FeedParser, "parse", plate_parse)
    events, stats = _bands_run(tmp_path, log_h=24)
    assert _band_labels(stats) == ["chat", "feed"]
    pilots = sorted(e["killer"] for e in events if e["type"] == "kill")
    assert pilots == sorted(f"Pilot{n}" for n in LOG_KILLS[1:])
    assert stats["feed_regions"]["box"]["dropped"] == {"kill": 4}  # the chat's 3 and the plate's


# ------------------------------------------- "det" gate: order against the later passes


def _det_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Like :func:`_run` with "det"-gated regions; spies on what ``drop_labels`` and
    ``menu_rules`` (which makes ``menu_spans``) are given."""
    chat = Region("chat_box", 0, 0, 400, 400, "feed", gate="det")
    game = Region("game_feed", 1500, 0, 400, 400, "feed", gate="det")
    seen: dict[str, Any] = {}
    real_drop = ocr_read.Interpreter.drop_labels
    real_rules = ocr_read.menu_rules

    def drop_labels(self: Any) -> None:
        seen["labels"] = {e.get("region") for e in self.tracker.events}
        real_drop(self)

    def menu_rules(frames: Any, **kw: Any) -> Any:
        seen["feed_times"] = set(kw["feed_times"] or ())
        return real_rules(frames, **kw)

    monkeypatch.setattr(ocr_read.Interpreter, "drop_labels", drop_labels)
    monkeypatch.setattr(ocr_read, "menu_rules", menu_rules)
    stats: dict[str, Any] = {}
    interp = OcrInterpretation(
        "rec.mp4",
        OcrParams(game="tilefall", fps=FPS),
        _preset(tmp_path, "discovered"),
        (chat, game),
        (1920, 1080),
        stats,
    )
    for n in range(SEC):
        items = [(BOX, _chat(n, k), 0.9) for k in range(3)]
        chat_rec = {"g": "read", "items": (_kill(n) if n in KILL_AT else []) + items}
        game_rec = {"g": "read", "items": _kill(n + 1) if n == 300 else []}
        interp.add(FrameRec(n=n, t=n / FPS, regions={"chat_box": chat_rec, "game_feed": game_rec}))
    return interp.finish(), stats, seen


def test_det_gated_chat_is_dropped_before_labels_and_menu_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events, stats, seen = _det_run(tmp_path, monkeypatch)
    assert stats["feed_regions"]["chat_box"]["label"] == "chat"
    assert stats["feed_regions"]["chat_box"]["dropped"] == {"kill": 3}
    assert _kills(events) == {"game_feed": 1}
    assert seen["labels"] == {"game_feed"}  # drop_labels never saw a chat event
    assert seen["feed_times"] == {300.0}  # nor did the menu test (chat kills at 100, 400, 700)
    assert "menu_spans" in stats


# --------------------------------------------- detect_ocr_events: replay, resume, avoid

DUR = 1200.0
CHAT_RECT = (0, 0, 400, 400)
HUD_RECT = (1000, 800, 500, 100)


class _Stop(Exception):
    pass


class _Engine:
    """Fake OCR: 4 invented chat lines per second in the chat region (two of them with a
    kill line), a notice now and then in the HUD region."""

    def __init__(self) -> None:
        self.t = 0.0

    def _rows(self, crop: Any) -> list[tuple[str, list[list[int]]]]:
        h, w = crop.shape[:2]
        if (w, h) == CHAT_RECT[2:]:
            n = round(self.t)
            out = []
            for k in range(4):
                text = _chat(n, k)
                if n in (100, 700) and k == 0:
                    text = f"Alder{n} destroyed Kip{n}"
                x1 = 300 + (n % 7) * 12 if k == 3 else 300
                y = 20 + 30 * k
                out.append((text, [[5, y], [x1, y], [x1, y + 24], [5, y + 24]]))
            return out
        if int(self.t) % 50 < 5:
            return [("Hold the line", [[5, 5], [200, 5], [200, 29], [5, 29]])]
        return []

    def detect(self, crop: Any, scale: float = 1.0) -> list[Any]:
        return [b for _, b in self._rows(crop)]

    def read_rows(
        self, crop: Any, rows: Any, min_score: float, pad: float = 6.0, xs: Any = None
    ) -> list[Any]:
        return [(b, t, 0.95) for t, b in self._rows(crop)]

    def __call__(self, crop: Any, m: Any) -> list[Any]:
        return [(b, t, 0.9) for t, b in self._rows(crop)]


def _detect(
    cdir: Path,
    mp: pytest.MonkeyPatch,
    engine: _Engine | None,
    stop: int | None = None,
    avoid: list[tuple[float, float]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    def region(name: str, r: tuple[int, ...], kind: str) -> dict[str, Any]:
        x, y, w, h = r
        return {"name": name, "x": x, "y": y, "w": w, "h": h, "kind": kind, "gate": "det"}

    data = {
        "game": "tilefall",
        "source": "discovered",
        "bigtext": False,
        "banner_phrases": ["Hold the line"],
        "regions": [region("chat", CHAT_RECT, "feed"), region("hud", HUD_RECT, "notice")],
    }
    path = cdir / "tilefall.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    mp.setattr(killfeed, "load_preset", lambda *_a, **_k: preset_from_dict(data, path))
    mp.setattr(killfeed, "probe", lambda _p: SimpleNamespace(width=1920, height=1080, duration=DUR))
    mp.setattr(killfeed, "gpu_pass_for", lambda _p: None)
    made = [0]

    def frames(
        path: Any,
        fps: float,
        rect: tuple[int, int, int, int],
        hw: Any,
        errors: Any,
        start: float = 0.0,
        dur: float | None = None,
        cancel: Any = None,
        exit_codes: Any = None,
    ) -> Any:
        _, _, w, h = rect
        end = DUR if dur is None else start + dur
        k = 0
        while start + k / fps < end - 1e-6:
            if stop is not None and made[0] >= stop:
                raise _Stop
            made[0] += 1
            t = start + k / fps
            if engine is not None:
                engine.t = t
            yield t, np.full((h, w, 3), (int(t) * 53) % 256, np.uint8)
            k += 1

    mp.setattr(killfeed, "iter_frames", frames)
    src = Source(cdir / "rec.mp4", DUR, cdir, [])
    return detect_ocr_events(src, OcrParams(game="tilefall", fps=FPS), engine, avoid=avoid)


def _stable(stats: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in stats.items() if k not in ("elapsed_s", "replayed")}


def test_chat_replay_and_resume_match_the_live_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live, resumed = (tmp_path / n for n in ("live", "resumed"))
    for d in (live, resumed):
        d.mkdir()
    events, stats = _detect(live, monkeypatch, _Engine())
    assert stats["feed_regions"]["chat"]["label"] == "chat"
    assert events
    assert not [e for e in events if e.get("region") == "chat"]
    assert stats["feed_regions"]["chat"]["dropped"]
    assert stats["ocr_calls"]["chat"] > 0

    # interpretation changes: the cached raw read is interpreted again, no OCR (no engine)
    monkeypatch.setattr(killfeed, "GENERIC_VERSION", killfeed.GENERIC_VERSION + 1)
    events2, stats2 = _detect(live, monkeypatch, None)
    assert stats2["replayed"]
    assert events2 == events
    assert stats2["feed_regions"] == stats["feed_regions"]
    assert stats["feed_regions"]["chat"]["bands"]
    assert _stable(stats2) == _stable(stats)

    # a read interrupted in its second chunk, then resumed
    stop = ocr_raw.CHUNK_FRAMES + 400
    with pytest.raises(_Stop):
        _detect(resumed, monkeypatch, _Engine(), stop=stop)
    events3, stats3 = _detect(resumed, monkeypatch, _Engine())
    assert events3 == events
    assert stats3["feed_regions"] == stats["feed_regions"]


def test_avoid_rates_chat_on_decoded_hours_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 300 s skipped: 900 s decoded, 0.25 h, still over the 10 minute floor
    _, stats = _detect(tmp_path, monkeypatch, _Engine(), avoid=[(300.0, 600.0)])
    info = stats["feed_regions"]["chat"]
    assert info["hours"] == pytest.approx(0.25, abs=0.002), stats["frames"]
    assert info["label"] == "chat"
    assert info["lines_per_hour"] >= CHAT_LINES_PER_HOUR
    # 900 s skipped: 300 s decoded, too short to tell, however many lines
    short = tmp_path / "short"
    short.mkdir()
    _, stats = _detect(short, monkeypatch, _Engine(), avoid=[(0.0, 900.0)])
    info = stats["feed_regions"]["chat"]
    assert info["hours"] == round(300 / 3600, 3)
    assert info["label"] == "feed"
    assert info["too_short"] is True
    assert info["dropped"] == {}


def test_a_pass_without_a_feed_region_records_an_empty_feed_regions(tmp_path: Path) -> None:
    """The self-checks (#1073) tell "no feed region" from an older file without the key."""
    banner = Region("banner", 0, 0, 400, 100, "banner")
    stats: dict[str, Any] = {}
    interp = OcrInterpretation(
        "rec.mp4",
        OcrParams(game="tilefall", fps=FPS),
        _preset(tmp_path, "discovered"),
        (banner,),
        (1920, 1080),
        stats,
    )
    for n in range(5):
        interp.add(FrameRec(n=n, t=n / FPS, regions={"banner": {"g": "read", "items": []}}))
    interp.finish()
    assert stats["feed_regions"] == {}


# ------------------------- a discovered icon feed (``row_notices``) that reads like chat (#1846)

HUD_BOX = [1100.0, 820.0, 1300.0, 850.0]  # another det region's box, reference px
HUD_SPOT = dict(zip(("x0", "y0", "x1", "y1"), HUD_BOX, strict=True))  # as the menu test has it
ICON_SEC = 720  # 1 fps frames: over CHAT_MIN_FOOTAGE_S, the last of KILL_AT inside
# a kill per KILL_AT: names unlike each other (alike ones read as a label, drop_labels)
ICON_KILLS = dict(zip(KILL_AT, ("Alder Boxer7", "Corwin Dahlia", "Ember Fenwick"), strict=True))


def _row_notices_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, chat: bool
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """A discovered preset whose det-gated feed region has ``row_notices`` (the vision model
    labelled it a kill feed): with ``chat``, stream chat rows over its two log rows (a notice
    line that changes every 10 s), else the log rows only (a real feed). A kill line on the
    last log row for 3 s from each of KILL_AT, read as an icon kill line (only a
    ``row_notices`` feed reads one); a "hud" region shows one box on every frame. Returns the
    events, the stats and the menu test's frame records."""
    parse = FeedParser.parse

    def icon_parse(self: FeedParser, *a: Any, **k: Any) -> list[dict[str, Any]]:
        evs = parse(self, *a, **k)
        return [e | {"entry": "icon"} if e["type"] == "kill" else e for e in evs]

    monkeypatch.setattr(FeedParser, "parse", icon_parse)
    data = {"game": "tilefall", "source": "discovered", "regions": []}
    data["feed"] = {"row_notices": True}
    (path := tmp_path / "tilefall.json").write_text(json.dumps(data), encoding="utf-8")
    feed = Region("box", 0, 0, 400, 400, "feed", gate="det")
    hud = Region("hud", 1000, 800, 500, 100, "notice", gate="det")
    stats: dict[str, Any] = {}
    interp = OcrInterpretation(
        "rec.mp4",
        OcrParams(game="tilefall", fps=FPS),
        preset_from_dict(data, path),
        (feed, hud),
        (1920, 1080),
        stats,
    )
    chat_ys = (20, 50, 80, 110, 140, 170, 200, 230) if chat else ()
    for n in range(ICON_SEC):
        items = [(_box(y), f"{_chat(n, k)} cheering loudly", 0.95) for k, y in enumerate(chat_ys)]
        for j, y in enumerate((340, 370)):
            text = f"{_chat(n // 10 + j, 9)} has left the game"
            if j == 1 and (kill := next((k for k in KILL_AT if k <= n < k + 3), None)):
                text = ICON_KILLS[kill].replace(" ", " destroyed ")
            items.append((_box(y, 24), text, 0.95))
        regions = {"box": {"g": "read", "items": items}, "hud": {"g": "det", "boxes": [HUD_BOX]}}
        interp.add(FrameRec(n=n, t=n / FPS, regions=regions))
    return interp.finish(), stats, interp.frame_boxes


def test_a_row_notices_feed_that_reads_like_chat_adds_no_menu_boxes_and_no_kills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events, stats, frames = _row_notices_run(tmp_path, monkeypatch, chat=True)
    info = stats["feed_regions"]["box"]
    assert info["label"] == "chat"
    assert _band_labels(stats) == ["chat", "feed"]  # its log band reads like a feed ...
    assert _kills(events) == {}  # ... but no icon kill line is kept, there or in the chat
    assert not [e for e in events if e.get("region") == "box"]  # nor a row notice
    assert info["dropped"]["kill"] == len(KILL_AT)
    assert info["dropped"]["notice"] > 0
    assert all(f["boxes"] == [HUD_SPOT] for f in frames)  # the other region's box stays


def test_a_real_row_notices_feed_keeps_its_menu_boxes_and_kills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events, stats, frames = _row_notices_run(tmp_path, monkeypatch, chat=False)
    assert stats["feed_regions"]["box"]["label"] == "feed"
    assert _kills(events) == {"box": len(KILL_AT)}
    assert all(e["entry"] == "icon" for e in events if e["type"] == "kill")
    assert [e for e in events if e["type"] == "notice" and e.get("region") == "box"]
    # its notice rows count in the menu test, beside the other region's box (not a kill row)
    assert all(HUD_SPOT in f["boxes"] for f in frames)
    assert sum(len(f["boxes"]) == 3 for f in frames) == ICON_SEC - 3 * len(KILL_AT)


# ---------------------------------- a still menu behind a chat region (#1850)


def _still_run(
    tmp_path: Path,
    feed: Region,
    hud: Region,
    items: Callable[[int], list[tuple[Any, str, float]]],
    thumb: Callable[[int], np.ndarray],
    hud_items: Callable[[int], list[tuple[Any, str, float]]] | None = None,
    webcams: tuple[list[int], ...] = (),
) -> dict[str, Any]:
    """The stats of a discovered preset's pass: ``feed`` reads ``items(second)``, the HUD area
    looks like ``thumb(second)`` and ``hud`` reads ``hud_items(second)`` (else only detects).
    ``webcams``: boxes its HUD map marked as a webcam, each in one frame (#1875)."""
    data: dict[str, Any] = {"game": "tilefall", "source": "discovered", "regions": []}
    if webcams:
        marks = [_webcam_mark(b) for b in webcams]
        data["discovery"] = {"hud_map": {"elements": marks}}
    (path := tmp_path / "tilefall.json").write_text(json.dumps(data), encoding="utf-8")
    stats: dict[str, Any] = {}
    interp = OcrInterpretation(
        "rec.mp4",
        OcrParams(game="tilefall", fps=FPS),
        preset_from_dict(data, path),
        (feed, hud),
        (1920, 1080),
        stats,
    )
    for n in range(ICON_SEC):
        hud = {"g": "read", "items": hud_items(n)} if hud_items else {"g": "det", "boxes": []}
        regions = {feed.name: {"g": "read", "items": items(n)}, "hud": hud}
        interp.add(FrameRec(n=n, t=n / FPS, thumb=thumb(n), regions=regions))
    interp.finish()
    return stats


def _chat_rows(n: int, bottom: int) -> list[tuple[Any, str, float]]:
    return [(_box(y), _chat(n, y), 0.95) for y in range(20, bottom, 30)]


STILL = range(300, 360)  # seconds the picture outside the feed region holds still
FULL_HUD = Region("hud", 0, 0, 1920, 1080, "notice", gate="det")


def test_a_menu_that_holds_still_behind_stream_chat_is_menu_time(tmp_path: Path) -> None:
    """Stream chat scrolls on over a menu: its part of the picture ended the menu's still run
    every few seconds, so the menu was no static screen (#1850)."""
    rng = np.random.default_rng(0)

    def thumb(n: int) -> np.ndarray:
        # 400 x 400 px of chat touch 7 x 7 of the 18 x 32 cells; gameplay moves everywhere
        out = np.full((18, 32, 3), 90 if n in STILL else rng.integers(256), np.uint8)
        out[:7, :7] = rng.integers(256, size=(7, 7, 1))
        return out

    def menu_lines(n: int) -> list[tuple[Any, str, float]]:
        # a still screen needs menu evidence since #1875 (here its text); this test is about
        # the chat cells being left out of the stillness measure
        lines = ("Choose a map", "Start the next round")
        return [(_box(600 + 40 * i), s, 0.95) for i, s in enumerate(lines)] if n in STILL else []

    stats = _still_run(
        tmp_path, CHAT_BOX, FULL_HUD, lambda n: _chat_rows(n, 380), thumb, menu_lines
    )
    assert stats["feed_regions"]["chat_box"]["label"] == "chat"
    assert stats["static_frames"] == stats["menu_frames"] == len(STILL)
    assert stats["menu_spans"] == [[300.0, 360.0]]


def test_chat_over_most_of_the_hud_area_leaves_the_still_test_as_it_is(tmp_path: Path) -> None:
    """Without the chat too little of the picture is left to judge (here nothing): moving
    gameplay must not pass as one long still screen (#1850)."""
    rng = np.random.default_rng(0)
    stats = _still_run(
        tmp_path,
        Region("chat_box", 0, 0, 1000, 700, "feed"),
        Region("hud", 100, 100, 200, 60, "notice", gate="det"),
        lambda n: _chat_rows(n, 680),
        lambda _: rng.integers(256, size=(18, 32, 3), dtype=np.uint8),
    )
    assert stats["feed_regions"]["chat_box"]["label"] == "chat"
    assert stats["static_frames"] == 0
    assert stats["menu_spans"] == []


def test_a_log_band_under_chat_stays_in_the_still_test(tmp_path: Path) -> None:
    """Only the chat rows of a chat region leave the still-screen test: movement behind its log
    rows still says that the picture is no menu (#1850)."""
    rng = np.random.default_rng(0)

    def items(n: int) -> list[tuple[Any, str, float]]:
        log = [(_box(y, 24), _chat(n // 10, y), 0.95) for y in (340, 370)]
        return _chat_rows(n, 201) + log

    def thumb(n: int) -> np.ndarray:
        out = np.full((18, 32, 3), 90 if n in STILL else rng.integers(256), np.uint8)
        out[:7] = rng.integers(256, size=(7, 32, 1))  # the feed region's rows of cells
        return out

    feed = Region("chat_box", 0, 0, 1920, 400, "feed")
    stats = _still_run(tmp_path, feed, FULL_HUD, items, thumb)
    assert [b["label"] for b in stats["feed_regions"]["chat_box"]["bands"]] == ["chat", "feed"]
    assert stats["static_frames"] == 0


# ---------------------------------- a still menu beside the streamer's webcam (#1875)


def _webcam_mark(box: list[int], seen: int = 1) -> dict[str, Any]:
    """A ``webcam`` element of a HUD map as discovery saves it (marked in ``seen`` frames)."""
    mark: dict[str, Any] = {"kind": "webcam", "box": box, "seen": seen, "confirmed": seen >= 2}
    return mark | ({} if seen >= 2 else {"why": "marked in one frame"})


WEBCAM = [0, 700, 520, 380]  # reference px, 9.5 % of the picture


def _menu_text(n: int) -> list[tuple[Any, str, float]]:
    """Two lines of menu text over STILL: the evidence a still screen needs since #1875."""
    lines = ("Choose a map", "Start the next round")
    return [(_box(600 + 40 * i), s, 0.95) for i, s in enumerate(lines)] if n in STILL else []


def _moving_in(
    boxes: tuple[list[int], ...], still: range | None = STILL, seed: int = 0
) -> Callable[[int], np.ndarray]:
    """Thumbnails of FULL_HUD whose cells under ``boxes`` change every second; the others
    hold still over ``still`` and change every second outside it (all the time: None)."""
    rng = np.random.default_rng(seed)
    moving = ~_clear_cells((0, 0, 1920, 1080), [(x, y, x + w, y + h) for x, y, w, h in boxes])

    def thumb(n: int) -> np.ndarray:
        calm = still is not None and n in still
        # moving frames stay well off the still level, so none joins the still run by chance
        out = np.full((18, 32, 3), 90 if calm else rng.integers(130, 256), np.uint8)
        out[moving] = rng.integers(256, size=(int(moving.sum()), 1))
        return out

    return thumb


def _webcam_run(
    tmp_path: Path, thumb: Callable[[int], np.ndarray], webcams: tuple[list[int], ...]
) -> dict[str, Any]:
    return _still_run(tmp_path, GAME_FEED, FULL_HUD, lambda _: [], thumb, _menu_text, webcams)


def test_a_still_menu_beside_a_moving_webcam_is_menu_time(tmp_path: Path) -> None:
    """The webcam's cells left the still run of the menu beside it every second; the box the
    HUD map marked in one frame leaves the still test (#1875)."""
    stats = _webcam_run(tmp_path, _moving_in((WEBCAM,)), (WEBCAM,))
    assert stats["static_webcams"] == 1
    assert stats["static_frames"] == stats["menu_frames"] == len(STILL)
    assert stats["menu_spans"] == [[300.0, 360.0]]


def test_without_a_webcam_mark_the_moving_webcam_ends_the_still_runs(tmp_path: Path) -> None:
    """No mark, no change: the picture moves, so there is no still screen (as before #1875)."""
    stats = _webcam_run(tmp_path, _moving_in((WEBCAM,)), ())
    assert "static_webcams" not in stats
    assert stats["static_frames"] == 0
    assert stats["menu_spans"] == []


@pytest.mark.parametrize(
    "boxes",
    [
        ([0, 0, 1000, 700],),  # 34 % of the picture
        ([0, 0, 900, 440], [1000, 0, 900, 440]),  # 19 % each, 38 % together
    ],
)
def test_webcam_marks_over_a_fifth_of_the_picture_stay_in_the_still_test(
    tmp_path: Path, boxes: tuple[list[int], ...]
) -> None:
    """Leaving that much out would hide the game's own motion: none of the boxes is left out."""
    stats = _webcam_run(tmp_path, _moving_in(boxes), boxes)
    assert "static_webcams" not in stats
    assert stats["static_frames"] == 0
    assert stats["menu_spans"] == []


def test_a_webcam_mark_outside_the_picture_changes_nothing(tmp_path: Path) -> None:
    """A mark wholly off the frame (a corrupted or hand-edited preset) masks no cell."""
    off = [5000, 5000, 100, 100]
    stats = _webcam_run(tmp_path, _moving_in((WEBCAM,)), (off,))
    assert "static_webcams" not in stats
    assert stats["static_frames"] == 0
    assert stats["menu_spans"] == []


def test_busy_gameplay_beside_a_webcam_stays_gameplay(tmp_path: Path) -> None:
    stats = _webcam_run(tmp_path, _moving_in((WEBCAM,), still=None), (WEBCAM,))
    assert stats["static_webcams"] == 1
    assert stats["static_frames"] == 0
    assert stats["menu_spans"] == []


def test_a_discovered_preset_takes_the_webcam_marks_of_its_hud_map() -> None:
    elements = [
        _webcam_mark([10, 616, 589, 464]),
        _webcam_mark([4, 753, 461, 326], seen=2),
        _webcam_mark([10, 616, 589, 464]),  # the same box again
        {"kind": "chat", "box": [1600, 0, 300, 200], "seen": 2, "confirmed": True},
        {"kind": "webcam", "box": [1, 2, 3]},
        {"kind": "webcam", "box": [0, 0, 0, 10]},
        {"kind": "webcam", "box": ["a", 0, 10, 10]},
        {"kind": "webcam", "box": [True, 0, 10, 10]},
        {"kind": "webcam", "box": ["0", "0", "10", "10"]},
        {"kind": "webcam", "box": "0, 0, 10, 10"},
        {"kind": "webcam", "box": [0, 0, 10, 10, 10]},
        {"kind": "webcam", "box": [0, 0, -10, 10]},
        {"kind": "webcam", "box": [float("nan"), 0, 10, 10]},
        {"kind": "webcam", "box": [0, 0, float("inf"), 10]},
        {"kind": "webcam", "box": [float("-inf"), 0, 10, 10]},
        {"kind": "webcam", "box": [1e308, 0, 10, 10]},
        {"kind": "webcam", "box": [0, 0, 1e308, 10]},
        "not an element",
    ]
    data = {
        "game": "tilefall",
        "source": "discovered",
        "regions": [],
        "discovery": {"hud_map": {"elements": elements}},
    }
    preset = preset_from_dict(data)
    assert preset.webcams == ((10, 616, 589, 464), (4, 753, 461, 326))
    assert preset.key()["webcams"] == [[10, 616, 589, 464], [4, 753, 461, 326]]
    assert preset_from_dict(data | {"source": ""}).webcams == ()  # only discovery's map


@pytest.mark.parametrize(
    "discovery",
    [
        None,
        {},
        {"hud_map": {"elements": [{"kind": "chat", "box": [0, 0, 400, 400], "seen": 2}]}},
        {"hud_map": "not a map"},
    ],
)
def test_a_preset_without_webcam_marks_keeps_its_cache_key(discovery: Any) -> None:
    """Its cached results stay valid (#1875): the key is the one of the version before."""
    data: dict[str, Any] = {"game": "tilefall", "source": "discovered", "regions": []}
    if discovery is not None:
        data["discovery"] = discovery
    preset = preset_from_dict(data)
    assert preset.webcams == ()
    assert preset.key() == {
        "phrases": list(preset.phrases),
        "feed": {},
        "bigtext": True,
        "preset_tags": [],
        "source": "discovered",
    }
