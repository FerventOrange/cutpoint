"""The end of a discovered kill feed that new rows appear at (#1479): discovery sets
``"feed": {"newest": "top"}`` when new rows show at the top, so the OCR gate reads every new
kill of such a feed; else the bottom row stays the newest (synthetic OCR frames and engine,
invented names)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from cutpoint.events import discover
from ocr_helpers import stacked_feed_frames
from ocr_menus_helpers import FEED, NOTICE, _Engine, _feed_preset, _run

# discovery's feed region of stacked_feed_frames: rows at x 1500, y 40 + 30 r
FEED_RECT = (1488, 28, 184, 104)


def _discover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frames: list[dict[str, Any]]
) -> dict[str, Any]:
    monkeypatch.setattr(discover, "_ocr_frames", lambda *_a, **_k: frames)
    monkeypatch.setattr(discover, "probe", lambda _p: None)
    return discover.discover_regions([], tmp_path / "disc", "zonewar")


# A full three-row feed, newest at the top, a new kill every 2 s; the older rows move down.
# The first two kills read the same width (the OCR gate compares row widths, to about 8 px),
# the later ones alternate by 24 px, so only the newest row tells every new kill (the bottom
# row does not at 2 s).
KILLS = [
    "Ash killed Kip",
    "Kip killed Ash",
    "Nova killed Tarn",
    "Vex killed Kip",
    "Wren killed Nova",
    "Zeb killed Ash",
    "Sable killed Kip",
    "Dax killed Kip",
]


def _top_newest_screen() -> list[tuple[str, float, float, float, float]]:
    """``(text, x, y, from_s, to_s)`` rows: from ``2 n`` s kill ``n + 2`` at the top."""
    shows = []
    for n in range(len(KILLS) - 2):
        for slot in range(3):
            shows.append((KILLS[n + 2 - slot], 1410, 60 + 40 * slot, 2.0 * n, 2.0 * n + 2))
    return shows


def test_a_top_newest_feed_is_found_and_every_kill_is_read_when_it_shows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proposal = _discover(tmp_path, monkeypatch, stacked_feed_frames("top"))
    assert [r["kind"] for r in proposal["regions"]] == ["feed"]
    assert proposal.get("feed") == {"newest": "top"}
    assert proposal["discovery"]["feed_newest"] == {"top": 120, "bottom": 0}

    shows = _top_newest_screen()

    def screen(t: float) -> list[tuple[str, float, float]]:
        return [(text, x, y) for text, x, y, a, b in shows if a <= t < b]

    preset = _feed_preset() | {"feed": proposal.get("feed", {})}
    events, _ = _run(tmp_path, monkeypatch, _Engine(screen, (NOTICE, FEED)), preset)
    kills = sorted((e["t"], e["killer"], e["victim"]) for e in events if e["type"] == "kill")
    # the three rows of the first frame at 0 s, then each kill as its row shows
    want = [(0.0, *k.split(" killed ")) for k in KILLS[:3]]
    want += [(2.0 * (i - 2), *k.split(" killed ")) for i, k in enumerate(KILLS) if i >= 3]
    assert kills == sorted(want)


def test_a_bottom_newest_feed_keeps_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proposal = _discover(tmp_path, monkeypatch, stacked_feed_frames("bottom"))
    assert [r["kind"] for r in proposal["regions"]] == ["feed"]
    assert "feed" not in proposal  # the bottom row is the newest, as without the test
    assert proposal["discovery"]["feed_newest"] == {"top": 0, "bottom": 120}


def test_a_feed_that_cannot_tell_is_newest_at_the_bottom() -> None:
    # one row at a time: no row read before beside a new one, no vote
    assert discover.feed_newest(stacked_feed_frames("top", rows=1), [FEED_RECT]) == (
        "bottom",
        {"top": 0, "bottom": 0},
    )
    # new rows at the top in half the bursts, at the bottom in the other half
    mixed = stacked_feed_frames("top")[:80] + stacked_feed_frames("bottom")[80:]
    assert discover.feed_newest(mixed, [FEED_RECT]) == ("bottom", {"top": 60, "bottom": 60})
    # a few top votes are not enough
    few = stacked_feed_frames("top")[:2] + stacked_feed_frames("bottom", rows=1)[2:]
    assert discover.feed_newest(few, [FEED_RECT]) == ("bottom", {"top": 1, "bottom": 0})


def test_a_still_bottom_newest_feed_whose_top_row_ocr_misses_now_and_then_stays_bottom() -> None:
    """The oldest (top) row of a newest-at-bottom feed missed in a frame and read again in the
    next is no new row at the top: it comes back above the rows, not in the top row's place."""
    frames, first = [], {}
    for f in stacked_feed_frames("bottom"):
        first.setdefault(f["burst"], f["boxes"])
        boxes = [dict(b) for b in first[f["burst"]]]  # the burst holds still
        if (f["burst"] + f["k"]) % 4 == 1:  # a quarter of the frames miss the top row
            boxes = [b for b in boxes if b["y0"] != min(o["y0"] for o in boxes)]
        frames.append(f | {"boxes": boxes})
    newest, votes = discover.feed_newest(frames, [FEED_RECT])
    assert (newest, votes["top"]) == ("bottom", 0)
