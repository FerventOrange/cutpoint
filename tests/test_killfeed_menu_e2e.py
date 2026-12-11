"""Rows of a results or after-action screen drawn over a DISCOVERED kill feed inside a menu
span give no kills, while a single kill first read late in that span is kept (#1531), through
``detect_ocr_events``: fake OCR boxes -> raw read -> interpretation -> menu spans -> tracker.
Synthetic reads, invented names; no OCR model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ocr_menus_helpers import FEED, NOTICE, _Engine, _feed_preset, _menu, _run

MENU = (20.0, 30.0)  # the options grid: a menu span of 10 s
RESULTS = [("Orrin", "Pell"), ("Quade", "Sorrel"), ("Tamsin", "Ulric"), ("Varo", "Wynn")]


def _screen(
    late: tuple[str, str, float, float] | None, after: tuple[str, str, float, float] | None
):
    """Gameplay, the menu at 20-30 s with ``RESULTS`` rows drawn over the feed from its
    opening to its end, one ``late`` kill line inside it and one ``after`` it."""

    def screen(t: float) -> list[tuple[str, float, float]]:
        out = _menu() if MENU[0] <= t < MENU[1] else [("Hold", 900, 820)]
        rows = [(a, b, *MENU) for a, b in RESULTS]
        rows += [r for r in (late, after) if r]
        for i, (a, b, start, end) in enumerate(rows):
            if start <= t < end:
                y = 60 + 40 * i
                out += [(a, 1410, y), ("destroyed", 1500, y), (b, 1640, y)]
        return out

    return screen


def _kills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, screen: Any) -> list[dict[str, Any]]:
    preset = _feed_preset()
    preset["source"] = "discovered"  # a feed region the analysis found, not a hand-made one
    events, stats = _run(tmp_path, monkeypatch, _Engine(screen, (NOTICE, FEED)), preset)
    assert stats["menu_spans"] == [list(MENU)]
    assert "feed" in stats["feed_regions"]
    return [e for e in events if e["type"] == "kill"]


def test_results_rows_over_a_discovered_feed_give_no_kills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _kills(tmp_path, monkeypatch, _screen(None, None)) == []


def test_one_late_kill_in_the_menu_span_is_kept_among_the_results_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kill is first read 5 s after the menu opened, alone on its frame (fewer than 3 rows
    together, past the 2 s guard): the feed changed. The 4 rows of the opening are no kills."""
    kills = _kills(tmp_path, monkeypatch, _screen(("Zeno", "Yarrow", 25.0, 28.0), None))
    assert [(k["killer"], k["victim"], k["t"]) for k in kills] == [("Zeno", "Yarrow", 25.0)]


def test_a_kill_after_the_menu_is_kept_among_the_results_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kills = _kills(tmp_path, monkeypatch, _screen(None, ("Zeno", "Yarrow", 40.0, 43.0)))
    assert [(k["killer"], k["victim"], k["t"]) for k in kills] == [("Zeno", "Yarrow", 40.0)]
