"""Lines that move on screen with no keep frame are no menu text (#1573,
MenuParams.text_move_px). Synthetic screens, invented text."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cutpoint.events import killfeed
from cutpoint.events.menu_rules import MENU
from cutpoint.events.ocr_read import _moving
from cutpoint.events.picture import Picture
from ocr_menus_helpers import NOTICE, _Engine, _preset, _run

WORDS = ("Armory", "Barracks", "Courtyard", "Dockyard", "Embassy", "Foundry")


def _drifting(t: float) -> list[tuple[str, float, float]]:
    """Gameplay with 6 world labels at 20-32 s that drift down 15 px every frame (3 fps) and
    jump back every 2 s: each spans 75 px and is read on every frame (never a keep frame)."""
    if 20 <= t < 32:
        off = round(45 * t) % 90
        return [(w, 600, 230 + 75 * i + off) for i, w in enumerate(WORDS)]
    return [("Hold", 900, 820)]


def _swaying(t: float) -> list[tuple[str, float, float]]:
    """Gameplay with 6 world labels at 20-32 s that step 20 px every frame (3 fps) over a
    40 px range: each is read on every frame (never a keep frame), but spans under 48 px."""
    if 20 <= t < 32:
        off = 20 * (round(3 * t) % 3)
        return [(w, 600, 230 + 75 * i + off) for i, w in enumerate(WORDS)]
    return [("Hold", 900, 820)]


def _paging(t: float) -> list[tuple[str, float, float]]:
    """A menu at 20-32 s whose 6 list lines move 150 px down every other 3 s (a list the
    tracker reads as the same lines at two rows), still in between (keep frames)."""
    if 20 <= t < 32:
        off = 150 * (int(t // 3) % 2)
        return [(w, 600, 230 + 75 * i + off) for i, w in enumerate(WORDS)]
    return [("Hold", 900, 820)]


def test_labels_that_drift_with_no_keep_frame_are_no_menu(tmp_path: Path, monkeypatch) -> None:
    _, stats = _run(tmp_path, monkeypatch, _Engine(_drifting))
    assert stats["text_frames"] == 0
    assert stats["menu_frames"] == 0


def test_a_menu_whose_lines_jump_between_rows_but_hold_still_stays(
    tmp_path: Path, monkeypatch
) -> None:
    events, stats = _run(tmp_path, monkeypatch, _Engine(_paging))
    assert stats["text_frames"] > 0
    assert not [e for e in events if 21 <= e["t"] < 32]


class _ReadEngine(_Engine):
    """:class:`_Engine` that also reads a whole crop (the "read" gate)."""

    def __call__(self, crop: np.ndarray, min_score: float) -> list[tuple[list, str, float]]:
        return [(b, text, 0.95) for text, b in self._boxes(crop)]


def test_drifting_lines_of_a_region_without_det_gate_count(tmp_path: Path, monkeypatch) -> None:
    """A region read in full every time has no keep frames, so its lines never move."""
    x, y, w, h = NOTICE
    side = (300, 920, 1320, 120)  # a det-gated region below it, so the menu test runs
    preset = _preset()
    preset["regions"] = [
        {"name": "notice", "x": x, "y": y, "w": w, "h": h, "kind": "notice", "gate": "read"},
        {"name": "side", "x": side[0], "y": side[1], "w": side[2], "h": side[3], "kind": "notice"},
    ]
    _, stats = _run(tmp_path, monkeypatch, _ReadEngine(_drifting, (NOTICE, side)), preset)
    assert stats["text_frames"] > 0


def test_moving_needs_reads_a_range_no_keep_frame_and_a_det_gate() -> None:
    far = MENU.text_move_px + 10
    once = {"region": "notice", "_y": (100.0, 100.0 + far, MENU.text_move_reads - 1)}
    twice = once | {"_y": (100.0, 100.0 + far, MENU.text_move_reads)}
    assert not _moving(once, {"notice"})
    assert _moving(twice, {"notice"})
    assert not _moving(twice | {"_kept": 1}, {"notice"})  # a keep frame: it held still
    assert not _moving(twice, set())  # no det gate: no keep evidence
    near = twice | {"_y": (100.0, 100.0 + MENU.text_move_px - 1, 5)}
    assert not _moving(near, {"notice"})


def test_a_small_hud_with_text_lines_runs_without_the_text_rule(
    tmp_path: Path, monkeypatch
) -> None:
    """Too small a HUD area for the static and text rules: its lines' moving flags are not
    used (the text rule gets no lines)."""
    corner = (20, 20, 400, 200)
    preset = _preset() | {
        "regions": [{"name": "notice", "x": 20, "y": 20, "w": 400, "h": 200, "kind": "notice"}]
    }

    def screen(t: float) -> list[tuple[str, float, float]]:
        return [("Foundry gate", 40, 40)] if 20 <= t < 30 else []

    _, stats = _run(tmp_path, monkeypatch, _Engine(screen, (corner,)), preset)
    assert stats["text_frames"] == 0


WIDE = Picture(0, 135, 1920, 810)  # the picture of a 21:9 frame in the reference: scale 0.75


@pytest.mark.parametrize(("pic", "menu"), [(None, True), (WIDE.key(), False)])
def test_the_moving_limit_follows_the_game_picture(
    tmp_path: Path, monkeypatch, pic: list[int] | None, menu: bool
) -> None:
    """Labels swaying 40 px: under the 48 px limit of a 16:9 picture (a text screen), over the
    36 px of a picture at 0.75 of the reference height (no menu)."""
    assert MENU.text_move_px * WIDE.scale < 40 < MENU.text_move_px
    real = Picture.from_key
    monkeypatch.setattr(killfeed.Picture, "from_key", lambda _k: real(pic))
    _, stats = _run(tmp_path, monkeypatch, _Engine(_swaying))
    assert (stats["text_frames"] > 0) is menu
