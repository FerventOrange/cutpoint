"""A game log next to stream chat in ONE discovered feed region, through the whole read path
(#1532): fake OCR boxes -> ``OcrReader`` -> raw cache -> ``OcrInterpretation`` (``_drop_chat``
and ``_bands``) -> feed parser -> kill-feed tracker -> the events ``detect_ocr_events``
returns, which ``run_events`` scores. Synthetic reads, invented names; no OCR model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import test_killfeed_chat
from cutpoint.events.ocr_read import CHAT_LINES_PER_HOUR, CHAT_MIN_FOOTAGE_S
from test_killfeed_chat import CHAT_RECT, _detect

FPS = 1.0  # one frame a second; a chat row shows two new lines (two boxes) per frame: 7200 lines/h
DUR = CHAT_MIN_FOOTAGE_S  # the shortest footage a chat label is given for: 10 minutes
KILLS = (100, 300, 500)  # seconds
CHAT_YS = (20, 50, 80, 110, 140, 170, 200, 230)  # a new chat line on every row, every frame
TOP_LOG = (20, 50)
BOTTOM_LOG = (340, 370)


def _row(y: int, h: int = 20, w: int = 200, x: int = 5) -> list[list[int]]:
    return [[x, y], [w, y], [w, y + h], [x, y + h]]


class _Engine:
    """Fake OCR for the chat region (the 400 x 400 crop): ``chat_ys`` rows of chat that change
    every frame (a Viewer's "A killed B" typed at each KILLS frame on the second one) and
    ``log_ys`` rows of a game log: a line that changes every 2.5 minutes, and at each KILLS
    frame (for ``log_on`` seconds from it) a kill by a Pilot on row ``kill_row``."""

    def __init__(
        self,
        chat_ys: tuple[int, ...],
        log_ys: tuple[int, ...] = (),
        *,
        log_h: int = 20,
        kill_row: int = 0,
        log_on: int | None = None,
    ) -> None:
        self.t = 0.0
        self.chat_ys, self.log_ys, self.log_h = chat_ys, log_ys, log_h
        self.kill_row, self.log_on = kill_row, log_on

    def _rows(self, crop: Any) -> list[tuple[str, list[list[int]]]]:
        h, w = crop.shape[:2]
        if (w, h) != CHAT_RECT[2:]:
            return []
        n = round(self.t * FPS)  # the frame
        sec = int(self.t)
        out = []
        for k, y in enumerate(self.chat_ys):
            text = f"viewer{n}x{k} says hello{n}"
            if self.t in KILLS and k == 1:
                text = f"Viewer{n} destroyed Chatter{n}"
            out.append((text, _row(y, w=190)))
            out.append((f"viewer{n}x{k} again{n}", _row(y, x=200, w=390)))  # a second line
        starts = [k for k in KILLS if k <= self.t < k + (self.log_on or 1)]
        for j, y in enumerate(self.log_ys):
            # a fading feed's rows are there only for a while after a kill
            text = f"logline {sec // 150 + j} state" if self.log_on is None else ""
            if starts and j == self.kill_row:
                text = f"Pilot{starts[0]} destroyed Target{starts[0]}"
            if text:
                out.append((text, _row(y, self.log_h)))
        # the "det" gate of a feed reads when its newest (bottom) row changes: its width does
        out.sort(key=lambda r: r[1][0][1])
        text, box = out[-1]
        out[-1] = (text, _row(box[0][1], box[2][1] - box[0][1], 300 + (n % 7) * 24, box[0][0]))
        return out

    def detect(self, crop: Any, scale: float = 1.0) -> list[Any]:
        return [b for _, b in self._rows(crop)]

    def read_rows(self, crop: Any, rows: Any, min_score: float, pad: float = 6.0, xs: Any = None):
        return [(b, t, 0.95) for t, b in self._rows(crop)]

    def __call__(self, crop: Any, m: Any) -> list[Any]:
        return [(b, t, 0.9) for t, b in self._rows(crop)]


def _run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: _Engine
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    monkeypatch.setattr(test_killfeed_chat, "FPS", FPS)
    monkeypatch.setattr(test_killfeed_chat, "DUR", DUR)
    events, stats = _detect(tmp_path, monkeypatch, engine)
    info = stats["feed_regions"]["chat"]
    # the premises of every case: a discovered region that reads as chat over 20 minutes
    assert info["label"] == "chat"
    assert info["hours"] * 3600 >= CHAT_MIN_FOOTAGE_S
    assert info["hours"] * 3600 == pytest.approx(DUR, abs=2)
    assert info["lines_per_hour"] >= CHAT_LINES_PER_HOUR
    return events, stats


def _kills(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e["type"] == "kill" and e.get("region") == "chat"]


@pytest.mark.parametrize(
    ("edge", "chat_ys", "log_ys", "kill_row"),
    [
        ("top", (120, 150, 180, 210, 240, 270, 300, 330), TOP_LOG, 0),
        ("bottom", CHAT_YS, BOTTOM_LOG, 1),
    ],
)
def test_log_band_at_a_region_edge_keeps_its_kills_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    edge: str,
    chat_ys: tuple[int, ...],
    log_ys: tuple[int, ...],
    kill_row: int,
) -> None:
    engine = _Engine(chat_ys, log_ys, kill_row=kill_row)
    events, stats = _run(tmp_path, monkeypatch, engine)
    chat_events = [e for e in events if e.get("region") == "chat"]
    # the log's three kills, whole, and nothing else: the Viewer's typed "A killed B" (and all
    # other chat rows) gave no event
    assert [e["killer"] for e in chat_events] == [f"Pilot{n}" for n in KILLS]
    assert {e["type"] for e in chat_events} == {"kill"}
    assert not [e for e in events if "Viewer" in str(e.get("killer", ""))]
    assert not [k for e in events for k in e if k.startswith("_")]
    info = stats["feed_regions"]["chat"]
    assert info["dropped"] == {"kill": 3}  # the chat's three typed kills
    labels = [b["label"] for b in info["bands"]]
    assert labels == (["feed", "chat"] if edge == "top" else ["chat", "feed"])


def test_chat_only_region_still_drops_every_event_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events, stats = _run(tmp_path, monkeypatch, _Engine(CHAT_YS))
    assert not [e for e in events if e.get("region") == "chat"]
    info = stats["feed_regions"]["chat"]
    assert [b["label"] for b in info["bands"]] == ["chat"]
    assert info["dropped"] == {"kill": 3}


# ------------------------------------------------ the fading kill feed (known limit, #1532)


def test_fading_kill_feed_under_the_noise_floor_is_dropped_as_noise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PINS TODAY'S BEHAVIOUR, not a wish: a kill feed whose rows are on screen only 6 s after
    each of 3 kills (18 boxes, 1.5 % of the busiest chat row's 1200) is under STYLE_MIN_SHARE
    (10 %) of it, so its row is noise, no band is made for it and its kills are DROPPED with
    the chat's. The docs list this limit."""
    events, stats = _run(tmp_path, monkeypatch, _Engine(CHAT_YS, BOTTOM_LOG, kill_row=1, log_on=6))
    info = stats["feed_regions"]["chat"]
    assert [b["label"] for b in info["bands"]] == ["chat"]
    assert _kills(events) == []
    assert info["dropped"] == {"kill": 6}  # the chat's 3 typed kills and the log's 3


def test_fading_kill_feed_on_screen_over_the_noise_floor_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same feed shown 90 s after each kill (270 boxes, 22.5 % of the busiest chat row) is
    over the floor: the band is made and the kills are KEPT. The cut is the screen time, not
    the kills."""
    events, stats = _run(tmp_path, monkeypatch, _Engine(CHAT_YS, BOTTOM_LOG, kill_row=1, log_on=90))
    info = stats["feed_regions"]["chat"]
    assert [b["label"] for b in info["bands"]] == ["chat", "feed"]
    assert [e["killer"] for e in _kills(events)] == [f"Pilot{n}" for n in KILLS]
