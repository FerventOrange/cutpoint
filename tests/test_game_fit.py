"""The HUD fit check (#822): edge text in the same screen cells fits, text in another
corner does not, too little text or no grid reference decides nothing, a merged two-game
discovery splits, and the key of a source that does not fit (invented boxes and paths)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from cutpoint.events import game_fit
from cutpoint.events.game_fit import (
    Profile,
    against_ref,
    against_run,
    profile,
    same_picture,
    split_group,
)
from cutpoint.events.picture import FULL, Picture
from cutpoint.events.regions import REF_VERSION, Region, misfit_key
from ocr_helpers import box

MIN_SCORE = 0.5
TOP_LEFT = Region("feed", 0, 0, 400, 200, "feed")
BOTTOM_RIGHT = Region("corner", 1600, 900, 320, 180, "notice")
# box centres per layout: top-left cells 0,0 1,0 1,1; bottom-right cells 14,10 15,11
AT = {
    "a": [(60, 40), (120, 80), (200, 150)],
    "b": [(1700, 960), (1800, 1000), (1880, 1050)],
    "c": [(60, 40)],  # one box a frame: too little text to tell
}


def _box(cx: int, cy: int, text: str = "ab12", score: float = 0.9) -> dict:
    """A 40 x 16 px OCR box centred on ``(cx, cy)``."""
    return box(text, cx - 20, cy - 8, 40, 16, score)


def _frames(corner: str, n: int = 8, per: int = 3) -> list[dict]:
    """``n`` frames with ``per`` boxes in the top-left (``"a"``) or bottom-right (``"b"``)."""
    return [{"id": f"{corner}{i}", "boxes": [_box(*p) for p in AT[corner][:per]]} for i in range(n)]


# pictures inside black bars (reference px): a 16:9 game letterboxed in a 9:16 frame (the picture
# the diagnosis of #1591 measured), and a 4:3 frame
LB = Picture(656, 369, 608, 342)
P43 = Picture(240, 0, 1440, 1080)
FRAME_SIZE = {LB: (1080, 1920), P43: (1440, 1080)}  # the frames that show them


def _place(frame: dict, pic: Picture, tag: bool = True) -> dict:
    """``frame`` (boxes in 16:9 reference px) with its boxes at the same place on ``pic``: as
    the OCR records of a source that shows that picture; ``tag`` adds its ``picture`` key."""
    sx, sy = pic.w / game_fit.REF_W, pic.h / game_fit.REF_H
    boxes = [
        b
        | {
            "x0": pic.x + b["x0"] * sx,
            "x1": pic.x + b["x1"] * sx,
            "y0": pic.y + b["y0"] * sy,
            "y1": pic.y + b["y1"] * sy,
        }
        for b in frame["boxes"]
    ]
    return frame | {"boxes": boxes} | ({"picture": pic.key()} if tag else {})


def _on(corner: str, pic: Picture, n: int = 8) -> list[dict]:
    """:func:`_frames` as a source that shows ``pic`` has them."""
    return [_place(f, pic) for f in _frames(corner, n)]


def test_edge_boxes_need_score_letters_and_an_edge_outside_the_big_text() -> None:
    frame = {
        "boxes": [
            _box(60, 40),  # kept
            _box(60, 40, score=0.2),  # low score
            _box(60, 40, text="+"),  # fewer than two letters or digits
            _box(960, 540),  # centre of the screen
            _box(960, 150),  # top edge row, but in the big-text region
        ]
    }
    assert game_fit.edge_boxes(frame, MIN_SCORE) == [_box(60, 40)]


def test_the_grid_counts_each_cell_once_per_frame() -> None:
    frames = [{"boxes": [_box(60, 40), _box(70, 50), _box(1880, 1050)]}, {"boxes": [_box(60, 40)]}]
    p = profile(frames, MIN_SCORE)
    assert p.frames == 2 and p.boxes == 4
    assert p.grid() == {"0,0": 1.0, "15,11": 0.5}
    assert p.ref() == {
        "cells": [16, 12],
        "grid": {"0,0": 1.0, "15,11": 0.5},
        "frames": 2,
        "boxes": 4,
    }


def test_text_in_the_same_cells_fits() -> None:
    ref = profile(_frames("a", 10), MIN_SCORE).ref()
    fit = against_ref(profile(_frames("a"), MIN_SCORE), ref)
    assert fit is not None and fit.ok
    assert fit.ref == "preset" and fit.score == pytest.approx(1.0)
    assert fit.record() == {"score": 1.0, "frames": 8, "ref": "preset"}


def test_text_in_another_corner_does_not_fit() -> None:
    ref = profile(_frames("a", 10), MIN_SCORE).ref()
    fit = against_ref(profile(_frames("b"), MIN_SCORE), ref)
    assert fit is not None and not fit.ok and fit.score == 0.0


def test_a_layout_sharing_one_cell_does_not_fit() -> None:
    """One cell of three in common, the rest elsewhere: below the threshold."""
    ref = profile(_frames("a", 10), MIN_SCORE).ref()
    other = [(60, 40), (1700, 960), (1800, 1000), (1880, 500)]
    frames = [{"boxes": [_box(*p) for p in other]} for _ in range(8)]
    fit = against_ref(profile(frames, MIN_SCORE), ref)
    assert fit is not None and not fit.ok
    assert fit.score == pytest.approx(1 / (3**0.5 * 4**0.5))
    assert fit.score < game_fit.TAU_GRID


@pytest.mark.parametrize("frames", [_frames("b", n=3), _frames("b", n=8, per=1)])
def test_too_little_text_decides_nothing(frames: list[dict]) -> None:
    """Fewer than 4 gameplay frames, or fewer than 15 edge boxes."""
    ref = profile(_frames("a", 10), MIN_SCORE).ref()
    assert against_ref(profile(frames, MIN_SCORE), ref) is None


@pytest.mark.parametrize(
    "ref",
    [
        None,  # a preset of an earlier version, or written by hand (any non-dict)
        # the per-region fit_ref of an earlier version (other cells: the same check)
        {"inside": 1.0, "occ": {"feed": 1.0}},
        {"cells": [16, 12], "grid": "bad"},
        {"cells": [16, 12], "grid": {"0,0": "x"}},
        {"cells": [16, 12], "grid": {}},  # all zero: nothing to compare with
        {"cells": [16, 12], "grid": {"0,0": float("nan")}},
        {"cells": [16, 12], "grid": {"0,0": -0.5}},
        {"cells": [16, 12], "grid": {"junk": 5}},
        {"cells": [16, 12], "grid": {"0,0": 1.5}},
        {"cells": [16, 12], "grid": {"16,0": 1.0}},  # outside the grid
    ],
)
def test_a_preset_without_a_grid_fit_ref_decides_nothing(ref) -> None:
    """No split until a discovery writes a grid fit_ref."""
    assert against_ref(profile(_frames("b"), MIN_SCORE), ref) is None


def test_a_merged_discovery_of_two_games_splits_greedily() -> None:
    """One discovery over two games; the source with the most frames leads, the others
    join when their grid looks like the group's."""
    profs = {
        "a1": profile(_frames("a", 12), MIN_SCORE),
        "a2": profile(_frames("a", 8), MIN_SCORE),
        "b1": profile(_frames("b", 8), MIN_SCORE),
        "b2": profile(_frames("b", 2), MIN_SCORE),  # too little to tell
    }
    fits = split_group(profs, {"a1": 300.0, "a2": 600.0, "b1": 900.0, "b2": 60.0})
    assert fits["a1"] is not None and fits["a1"].ok and fits["a1"].ref == "run"
    assert fits["a2"] is not None and fits["a2"].ok
    assert fits["b1"] is not None and not fits["b1"].ok and fits["b1"].score == 0.0
    assert fits["b2"] is None


def test_the_largest_group_leads_not_the_longest_source() -> None:
    """The Windows case in numbers: one source of game B has the most frames (52), but the
    two of game A have more together (50 + 42): A's group leads, B does not fit it."""
    profs = {
        "a1": profile(_frames("a", 50), MIN_SCORE),
        "a2": profile(_frames("a", 42), MIN_SCORE),
        "b": profile(_frames("b", 52), MIN_SCORE),
    }
    fits = split_group(profs, {"a1": 600.0, "a2": 500.0, "b": 700.0})
    assert fits["a1"] is not None and fits["a1"].ok and fits["a1"].score == pytest.approx(1.0)
    assert fits["a2"] is not None and fits["a2"].ok
    assert fits["b"] is not None and not fits["b"].ok and fits["b"].score == 0.0


def test_groups_of_equal_frames_tie_on_sources_then_seed_then_order() -> None:
    # 10 + 10 frames of A against 20 of B: the group of more sources leads
    profs = {
        "a1": profile(_frames("a", 10), MIN_SCORE),
        "a2": profile(_frames("a", 10), MIN_SCORE),
        "b": profile(_frames("b", 20), MIN_SCORE),
    }
    fits = split_group(profs, {"b": 900.0})
    assert fits["a1"].ok and fits["a2"].ok and not fits["b"].ok
    # one source each, as many frames: the first in the order (the longest) leads
    profs = {"a": profile(_frames("a", 12), MIN_SCORE), "b": profile(_frames("b", 12), MIN_SCORE)}
    fits = split_group(profs, {"a": 300.0, "b": 600.0})
    assert fits["b"].ok and not fits["a"].ok
    fits = split_group(profs, {"a": 600.0, "b": 300.0})
    assert fits["a"].ok and not fits["b"].ok


def test_a_group_without_enough_evidence_keeps_every_guess() -> None:
    profs = {k: profile(_frames("a", 2), MIN_SCORE) for k in ("x", "y")}
    assert split_group(profs, {}) == {"x": None, "y": None}


def test_fixed_sources_join_the_group_untested() -> None:
    profs = {
        "b0": profile(_frames("b", 20), MIN_SCORE),  # decided before: leads, stays
        "a1": profile(_frames("a", 8), MIN_SCORE),
    }
    fits = split_group(profs, {}, frozenset({"b0"}))
    assert set(fits) == {"a1"}
    assert fits["a1"] is not None and not fits["a1"].ok


def _digest(path: str) -> str:
    norm = os.path.normcase(Path(path).absolute())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:6]


def test_a_misfit_is_keyed_by_its_file_name() -> None:
    def free(_key: str) -> bool:
        return False

    assert misfit_key("/rec/Neon Drift/Box Stack.mp4", free) == "box-stack"
    name = "/rec/Neon Drift/Box Stack 2024.11.14 - 19.01.53.09.DVR.mp4"
    assert misfit_key(name, free) == "box-stack"


@pytest.mark.parametrize(
    "path", ["/rec/VODs/2026-11-08 19-01-53.mkv", "/rec/VODs/a1.mp4", "/rec/VODs/videos.mp4"]
)
def test_a_misfit_with_a_generic_name_gets_the_folder_key_and_a_hash(path: str) -> None:
    assert misfit_key(path, lambda _k: False) == f"vods-{_digest(path)}"


def test_a_misfit_whose_name_is_taken_gets_the_folder_key_and_a_hash() -> None:
    path = "/rec/Neon Drift/Box Stack.mp4"
    assert misfit_key(path, {"box-stack"}.__contains__) == f"neon-drift-{_digest(path)}"


def test_profiles_pool() -> None:
    a = Profile(4, 10, (("0,0", 2),))
    b = Profile(6, 20, (("0,0", 3), ("15,11", 6)))
    assert a + b == Profile(10, 30, (("0,0", 5), ("15,11", 6)))
    assert (a + b).grid() == {"0,0": 0.5, "15,11": 0.6}


def test_a_sum_keeps_the_picture_of_the_side_with_more_frames() -> None:
    boxed = Profile(8, 24, (("0,0", 8),), tuple(LB.key()))
    flat = Profile(12, 36, (("0,0", 12),))
    assert (boxed + flat).picture is None and (flat + boxed).picture is None
    assert (boxed + flat).frames == 20
    big = Profile(12, 36, (("0,0", 12),), tuple(LB.key()))
    small = Profile(2, 6, (("0,0", 2),))
    assert (big + small).picture == tuple(LB.key()) and (small + big).picture == tuple(LB.key())
    assert (Profile() + big).picture == tuple(LB.key())  # an empty start takes the first's


# --------------------------------------------------------------------------- picture (#1591)
# A source that shows a smaller picture between black bars: its boxes count as if that picture
# filled the reference, so a HUD lands in the same cells as on 16:9 footage; a source of another
# picture never fits (the preset's regions are px of the picture it was made on).


def test_a_letterboxed_layout_fits_itself_and_another_layout_is_a_misfit() -> None:
    ref = profile(_on("a", LB), MIN_SCORE).ref()
    same = against_ref(profile(_on("a", LB, 10), MIN_SCORE), ref)
    assert same is not None and same.ok and same.score == pytest.approx(1.0)
    assert not same.other_picture
    other = against_ref(profile(_on("b", LB), MIN_SCORE), ref)
    assert other is not None and not other.ok and other.score == 0.0
    assert not other.other_picture  # the grids differ, not the picture


def test_a_letterboxed_hud_lands_in_the_cells_it_has_on_16_9() -> None:
    """Without the picture mapping the layout's boxes land in the reference's centre cells and
    none counts (the bug of #1591); with it the grid is the one 16:9 footage of it has."""
    flat = profile(_frames("a"), MIN_SCORE)
    boxed = profile(_on("a", LB), MIN_SCORE)
    assert boxed.boxes == flat.boxes == 24
    assert boxed.grid() == flat.grid()
    assert boxed.picture == tuple(LB.key()) and flat.picture is None
    unmapped = profile(
        [{k: v for k, v in f.items() if k != "picture"} for f in _on("a", LB)], MIN_SCORE
    )
    assert unmapped.boxes == 0


def test_big_text_follows_the_picture() -> None:
    """The big-text area is the picture's, like the menu cells: a box in its band above the
    menu's rows is no edge box on any picture, and corner boxes are counted (with only the menu
    cells mapped the big-text test saw their raw place, in the reference's big-text area, and
    none counted)."""
    for pic in (FULL, LB):
        assert game_fit.edge_boxes(_place({"boxes": [_box(960, 150)]}, pic), MIN_SCORE) == []
    assert [len(game_fit.edge_boxes(f, MIN_SCORE)) for f in _on("a", LB)] == [3] * 8


def test_boxes_in_the_black_bars_count_for_nothing() -> None:
    """On a letterboxed picture a box centred in the bars (a caption of a vertical recording)
    is no edge box: it adds to neither ``boxes`` nor the evidence. 16:9 frames have no bars."""
    bars = [_box(100, 540), _box(1850, 540), _box(960, 60)]  # left, right, above the picture
    frames = [_place({"boxes": [_box(60, 40)]}, LB) for _ in range(5)]
    caption = [f | {"boxes": f["boxes"] + bars} for f in frames]  # raw frame px
    only = profile(frames, MIN_SCORE)
    withbars = profile(caption, MIN_SCORE)
    assert only.boxes == 5 and not only.enough()
    assert withbars.boxes == 5 and not withbars.enough()  # 20 and enough without the skip
    assert withbars.grid() == only.grid() == {"0,0": 1.0}
    assert [len(game_fit.edge_boxes(f, MIN_SCORE)) for f in caption] == [1] * 5
    # 16:9: every box is inside the picture, so all of them count as before
    flat = [{"boxes": [_box(60, 40), _box(100, 540), _box(1850, 540)]}]
    assert len(game_fit.edge_boxes(flat[0], MIN_SCORE)) == 3


FRAMES_16_9_GOLDEN = {
    "cells": [16, 12],
    "grid": {"0,0": 1.0, "1,0": 1.0, "1,1": 1.0},
    "frames": 8,
    "boxes": 24,
}


@pytest.mark.parametrize("tagged", [False, True], ids=["no-picture-key", "full-picture-key"])
def test_the_fit_ref_of_16_9_frames_is_byte_identical(tagged: bool) -> None:
    """Footage that is 16:9 keeps its ``fit_ref`` exactly as before #1591: no ``picture`` key,
    whether its records carry none or the full picture."""
    frames = [f | ({"picture": FULL.key()} if tagged else {}) for f in _frames("a")]
    ref = profile(frames, MIN_SCORE).ref()
    assert json.dumps(ref, sort_keys=True) == json.dumps(FRAMES_16_9_GOLDEN, sort_keys=True)
    assert "picture" not in ref


def test_a_letterboxed_fit_ref_records_its_picture() -> None:
    ref = profile(_on("a", LB), MIN_SCORE).ref()
    assert ref["picture"] == [656, 369, 608, 342]
    assert game_fit.valid_ref(ref)
    assert game_fit.ref_picture(ref) == LB
    json.dumps(ref)  # the key is plain JSON (a list)
    assert game_fit.ref_picture(FRAMES_16_9_GOLDEN) == FULL


def test_a_fit_ref_without_a_picture_is_still_valid() -> None:
    assert game_fit.valid_ref(FRAMES_16_9_GOLDEN)


@pytest.mark.parametrize(
    "key",
    [
        [1, 2, 3],
        [1, 2, 3, 4, 5],
        [0, 0, 0, 5],
        [0, 0, 5, 0],
        [0, 0, -5, 5],
        [0, 0, 1.5, 5],
        [0, 0, True, 5],
        [0, 0, "5", 5],
        "656,369,608,342",
        None,
        {"x": 0},
    ],
)
def test_a_malformed_picture_makes_the_fit_ref_invalid(key) -> None:
    assert not game_fit.valid_ref(FRAMES_16_9_GOLDEN | {"picture": key})
    assert (
        against_ref(profile(_frames("a"), MIN_SCORE), FRAMES_16_9_GOLDEN | {"picture": key}) is None
    )


@pytest.mark.parametrize(
    ("other", "same"),
    [
        (LB, True),
        (Picture(656 + 19, 369, 608, 342), True),  # left edge 19 px (1% of 1920) off
        (Picture(656 - 19, 369, 608 + 19, 342), True),  # left edge the other way, right the same
        (Picture(656, 369, 608 + 19, 342), True),  # right edge 19 off
        (Picture(656, 369 + 11, 608, 342), True),  # top edge 11 px (1% of 1080) off
        (Picture(656, 369, 608, 342 - 11), True),  # bottom edge 11 off
        (Picture(656 + 20, 369, 608, 342), False),  # 20 px: another picture
        (Picture(656, 369, 608 + 20, 342), False),
        (Picture(656, 369 + 12, 608, 342), False),  # 12 px on y
        (Picture(656, 369, 608, 342 + 12), False),
        (FULL, False),
        (P43, False),
    ],
)
def test_same_picture_is_within_one_percent_of_the_reference_per_edge(other, same) -> None:
    assert same_picture(LB, other) is same
    assert same_picture(other, LB) is same  # symmetric


def test_a_source_of_another_picture_is_a_misfit_for_the_preset() -> None:
    """Whatever its grid: the preset's regions are px of the picture it was made on."""
    ref = profile(_on("a", LB), MIN_SCORE).ref()
    for other in (_frames("a"), _on("a", P43), _on("a", Picture(656 + 20, 369, 608, 342))):
        fit = against_ref(profile(other, MIN_SCORE), ref)
        assert fit is not None and not fit.ok
        assert fit.other_picture and fit.score == 0.0 and fit.ref == "preset"
        assert fit.frames == 8
    # a ref of 16:9 footage (no picture) against a letterboxed source
    fit = against_ref(profile(_on("a", LB), MIN_SCORE), FRAMES_16_9_GOLDEN)
    assert fit is not None and not fit.ok and fit.other_picture
    # a source a pixel or two off the preset's picture is the same picture
    near = against_ref(profile(_on("a", Picture(656 + 5, 369 + 3, 608, 342)), MIN_SCORE), ref)
    assert near is not None and near.ok and not near.other_picture


def test_a_source_of_another_picture_with_too_little_evidence_is_a_misfit() -> None:
    """The picture gate comes before the evidence check (#1591): a few frames of another picture
    do not fit the preset's regions either; too little evidence of the same picture decides
    nothing."""
    ref = profile(_on("a", LB), MIN_SCORE).ref()
    few = profile(_on("a", P43, 2), MIN_SCORE)
    assert not few.enough()
    fit = against_ref(few, ref)
    assert fit == game_fit.Fit(False, 0.0, 2, "preset", other_picture=True)
    fit = against_run(few, profile(_on("a", LB), MIN_SCORE))
    assert fit == game_fit.Fit(False, 0.0, 2, "run", other_picture=True)
    same = profile(_on("a", LB, 2), MIN_SCORE)
    assert against_ref(same, ref) is None
    assert against_run(same, profile(_on("a", LB), MIN_SCORE)) is None


def test_a_source_of_another_picture_is_a_misfit_for_the_run() -> None:
    boxed = profile(_on("a", LB), MIN_SCORE)
    flat = profile(_frames("a"), MIN_SCORE)
    fit = against_run(flat, boxed)
    assert fit is not None and not fit.ok
    assert fit.other_picture and fit.score == 0.0 and fit.ref == "run"
    # the same picture is compared by grid as before
    same = against_run(profile(_on("a", LB, 10), MIN_SCORE), boxed)
    assert same is not None and same.ok and not same.other_picture
    # nothing to compare with: no picture to differ from, and no grid
    assert against_run(flat, Profile()) is None


def test_two_letterboxed_games_in_one_run_split() -> None:
    profs = {
        "a1": profile(_on("a", LB, 12), MIN_SCORE),
        "a2": profile(_on("a", LB, 8), MIN_SCORE),
        "b1": profile(_on("b", LB, 8), MIN_SCORE),
    }
    fits = split_group(profs, {"a1": 300.0, "a2": 200.0, "b1": 100.0})
    assert fits["a1"] is not None and fits["a1"].ok
    assert fits["a2"] is not None and fits["a2"].ok
    assert fits["b1"] is not None and not fits["b1"].ok and not fits["b1"].other_picture


def test_a_16_9_source_and_a_letterboxed_one_never_group() -> None:
    """The same layout on two pictures: the one with fewer frames is split off."""
    profs = {
        "flat": profile(_frames("a", 12), MIN_SCORE),
        "boxed": profile(_on("a", LB, 8), MIN_SCORE),
    }
    fits = split_group(profs, {"flat": 300.0, "boxed": 600.0})
    assert fits["flat"] is not None and fits["flat"].ok
    assert fits["boxed"] is not None and not fits["boxed"].ok and fits["boxed"].other_picture
    # whichever is longest, the group with more frames leads
    fits = split_group(profs, {"flat": 600.0, "boxed": 300.0})
    assert fits["flat"].ok and fits["boxed"].other_picture


def test_a_source_with_too_little_evidence_and_another_picture_is_split_off() -> None:
    """A source below the evidence bar still has its frames' picture: it does not fit the
    winning group's; one of the group's picture decides nothing."""
    profs = {
        "lead": profile(_frames("a", 12), MIN_SCORE),
        "few_boxed": profile(_on("a", LB, 2), MIN_SCORE),
        "few_flat": profile(_frames("a", 2), MIN_SCORE),
        "none": Profile(),
    }
    assert not profs["few_boxed"].enough()
    fits = split_group(profs, {"lead": 900.0, "few_boxed": 100.0, "few_flat": 50.0, "none": 10.0})
    assert fits["lead"] is not None and fits["lead"].ok
    assert fits["few_boxed"] == game_fit.Fit(False, 0.0, 2, "run", other_picture=True)
    assert fits["few_flat"] is None and fits["none"] is None


def test_a_fixed_source_of_another_picture_is_not_pooled_into_the_group() -> None:
    """Decided sources of the seed's picture join the group untested; one of another picture
    does not (here it would pull the group's grid towards its own layout)."""
    profs = {
        "fixed": profile(_frames("b", 4), MIN_SCORE),
        "boxed": profile(_on("a", LB, 12), MIN_SCORE),
    }
    fits = split_group(profs, {}, frozenset({"fixed"}))
    assert set(fits) == {"boxed"}
    assert fits["boxed"] is not None and fits["boxed"].ok
    assert fits["boxed"].score == pytest.approx(1.0)  # its own grid only


# --------------------------------------------------------------------------- pipeline


class _Fake:
    """Fake discovery and sampler for ``pipeline._discover``: each source's text sits in the
    top-left (``"a"``) or bottom-right (``"b"``) corner, as ``corner`` of its file name says;
    discovery proposes a region in each corner its kept sources use."""

    def __init__(self, corner: dict[str, str]) -> None:
        self.corner = corner
        self.runs: list[tuple[str, list[str], bool]] = []  # (game, file names, re-cluster)
        self.sampled: list[str] = []
        self.fail: set[tuple[str, bool]] = set()  # (game, re-cluster) runs that are interrupted
        self.ref: object = None  # when set, the fit_ref every discovery proposes
        self.frames: dict[str, int] = {}  # per file name: frames a discovery reads (else 12/8)
        self.kept: list[set[str]] = []  # the kept src_keys of each re-cluster
        self.pictures: dict[str, Picture] = {}  # per file name: its picture inside black bars

    def records(self, src, n: int) -> list[dict]:
        """OCR records as the cache holds them: those of a source with a picture have its boxes
        on it, a saved frame and the frame mapping, and no ``picture`` (:meth:`tagged`)."""
        from cutpoint.events import discover  # noqa: PLC0415

        key = discover.src_key(src)
        out = _frames(self.corner[src.name], n)
        pic = self.pictures.get(src.name)
        if pic is not None:
            out = [_place(f, pic, tag=False) for f in out]
        recs = [
            f | {"id": f"{key}@{i}", "source": src.name, "src_key": key} for i, f in enumerate(out)
        ]
        if pic is not None:
            recs = [r | {"frame": f"{i}.jpg", "ref_v": REF_VERSION} for i, r in enumerate(recs)]
        return recs

    def tagged(self, recs: list[dict]) -> list[dict]:
        """``recs`` with the picture of their source (what discovery works on)."""
        return [
            r
            | (
                {"picture": self.pictures[r["source"]].key()}
                if r["source"] in self.pictures
                else {}
            )
            for r in recs
        ]

    def discover_regions(self, srcs, out_dir, game, params, on_frame=None, keep_src_keys=None, **_):
        import json  # noqa: PLC0415
        from dataclasses import asdict  # noqa: PLC0415

        from cutpoint.events import discover  # noqa: PLC0415

        self.runs.append((game, [s.name for s in srcs], keep_src_keys is not None))
        if (game, keep_src_keys is not None) in self.fail:
            raise KeyboardInterrupt
        recs = [
            r
            for i, s in enumerate(srcs)
            for r in self.records(s, self.frames.get(s.name, 12 if i == 0 else 8))
        ]
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ocr.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8"
        )
        if any("frame" in r for r in recs):
            (out_dir / "frames").mkdir(exist_ok=True)
            for r in recs:
                if "frame" in r:
                    (out_dir / "frames" / r["frame"]).write_bytes(b"x")
        if keep_src_keys is not None:
            self.kept.append(set(keep_src_keys))
            recs = [r for r in recs if discover._src(r) in keep_src_keys]
        used = {self.corner[r["source"]] for r in recs}
        regs = [r for c, r in (("a", TOP_LEFT), ("b", BOTTOM_RIGHT)) if c in used]
        first = self.pictures.get(srcs[0].name)
        proposal = {
            "game": game,
            "source": "discovered",
            "regions": [asdict(r) for r in regs],
            "discovery": {
                # the first source's frame size, as discovery records it
                "source_resolution": list(FRAME_SIZE.get(first, (1920, 1080))),
                "geometry": discover.GEOMETRY_VERSION,
                "mapping": REF_VERSION,
                "proposals": [{"name": "feed", "evidence": {"samples": ["PlayerOne: gg"]}}],
                "frames": [r["id"] for r in recs],
                "fit_ref": self.ref
                if self.ref is not None
                else profile(self.tagged(recs), MIN_SCORE).ref(),
            },
        }
        # as discover_regions writes it
        (out_dir / "proposal.json").write_text(json.dumps(proposal), encoding="utf-8")
        return proposal

    def sample_frames(self, sources, out_dir, params, make_engine=None) -> list[dict]:
        self.sampled += [s.name for s in sources]
        return [r for s in sources for r in self.records(s, 8)]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Sources in the game folder ``Neon Drift`` (one first guess, ``neon-drift``)."""
    from types import SimpleNamespace  # noqa: PLC0415

    from cutpoint.events import discover, pipeline  # noqa: PLC0415
    from cutpoint.events.killfeed import OcrParams  # noqa: PLC0415

    state = SimpleNamespace(project=tmp_path / "proj", fake=None)

    def sources(
        corner: dict[str, str],
        where: str = "Neon Drift",
        pictures: dict[str, Picture] | None = None,
    ) -> list:
        """``pictures``: per file name, the picture inside black bars its frames show (those
        footage frames are read as 9:16 ones and the picture is found as given)."""
        state.fake = fake = _Fake(corner)
        fake.pictures = dict(pictures or {})
        if pictures:
            monkeypatch.setattr(discover, "read_image", lambda _p: np.zeros((8, 4, 3), np.uint8))
            monkeypatch.setattr(
                discover,
                "source_picture",
                lambda src, _size, _frames=None: fake.pictures.get(src.name, FULL),
            )
        monkeypatch.setattr(discover, "discover_regions", fake.discover_regions)
        monkeypatch.setattr(game_fit, "sample_frames", fake.sample_frames)
        out = []
        for name in corner:
            path = tmp_path / where / name
            path.parent.mkdir(exist_ok=True)
            if not path.exists():  # rewritten, it would be another file
                path.write_bytes(b"x")
            out.append(SimpleNamespace(path=path, name=name, duration=600.0, io_path=path))
        return out

    def run(srcs, force=None) -> dict:
        return pipeline._discover(state.project, srcs, OcrParams(), force, 4, "user")

    state.sources, state.run = sources, run
    return state


def _forget_footage(srcs) -> None:
    """Delete the records of the sources' footage (``game_key.json``, #1587)."""
    from cutpoint.events import regions  # noqa: PLC0415

    for s in srcs:
        _record_file(s.path).unlink(missing_ok=True)
    assert all(regions.footage_key(str(s.path)) is None for s in srcs)


def _recorded_key(path) -> str:
    """The key of the footage's record (which must exist)."""
    from cutpoint.events import regions  # noqa: PLC0415

    record = regions.footage_key(str(path))
    assert record is not None
    return record.key


def _record_file(path) -> Path:
    from cutpoint import cache  # noqa: PLC0415
    from cutpoint.events import regions  # noqa: PLC0415

    return cache.source_folder(Path(path)) / regions.FOOTAGE_KEY_FILE


def _keys(project) -> dict[str, str]:
    from cutpoint.events import regions  # noqa: PLC0415

    # Entry names are case-folded where the file system ignores case (Windows): compare
    # with ``os.path.normcase(name)`` for names with capitals.
    return {Path(k).name: v["key"] for k, v in regions.load_game_keys(project).items()}


def test_two_games_in_one_folder_get_two_presets(folder, caplog) -> None:
    from cutpoint import paths  # noqa: PLC0415
    from cutpoint.events import regions  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a", "beta one.mp4": "b"})
    with caplog.at_level("INFO"):
        folder.run(srcs)
    assert folder.fake.runs == [
        ("neon-drift", ["alpha one.mp4", "alpha two.mp4", "beta one.mp4"], False),
        ("neon-drift", ["alpha one.mp4", "alpha two.mp4", "beta one.mp4"], True),  # again
        ("beta-one", ["beta one.mp4"], False),
    ]
    assert folder.fake.sampled == []  # discovery read enough frames of each
    assert (
        "beta one.mp4 does not fit the HUD preset 'neon-drift' (score 0.00); "
        "discovering it as 'beta-one'"
    ) in caplog.messages
    assert _keys(folder.project) == {
        "alpha one.mp4": "neon-drift",
        "alpha two.mp4": "neon-drift",
        "beta one.mp4": "beta-one",
    }
    entries = regions.load_game_keys(folder.project)
    beta = entries[regions.source_id(srcs[2].path)]
    assert beta["guess"] == "neon-drift" and beta["tag"] == regions.source_tag(srcs[2].path)
    # its text lands in cells the folder's game never uses
    assert beta["fit"] == {"score": 0.0, "frames": 8, "ref": "run"}
    # the folder's preset was made again from the sources that fit: no region of the other game
    names = [r.name for r in regions.load_preset("neon-drift").regions]
    assert names == ["feed"]
    assert (paths.presets_dir() / "beta-one.json").is_file()
    for s, key in zip(srcs, ("neon-drift", "neon-drift", "beta-one"), strict=True):
        assert regions.game_key_for_path(str(s.path), None, folder.project) == key

    # a second run reads the decisions: no discovery, no sampling, no INFO line
    folder.fake.runs.clear()
    caplog.clear()
    with caplog.at_level("INFO"):
        assert folder.run(srcs) == {}
    assert folder.fake.runs == [] and folder.fake.sampled == []
    assert not [m for m in caplog.messages if "does not fit" in m]


def test_one_game_in_one_folder_keeps_one_discovery(folder, caplog) -> None:
    srcs = folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a"})
    with caplog.at_level("INFO"):
        folder.run(srcs)
    assert folder.fake.runs == [("neon-drift", ["alpha one.mp4", "alpha two.mp4"], False)]
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift", "alpha two.mp4": "neon-drift"}
    assert not [m for m in caplog.messages if "does not fit" in m]


def test_out_of_memory_in_the_fit_check_names_the_step_and_the_sources(folder, monkeypatch) -> None:
    from cutpoint.errors import LowMemoryError, is_out_of_memory  # noqa: PLC0415

    folder.run(folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a"}))
    srcs = folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a", "alpha three.mp4": "a"})
    err = RuntimeError("CUDA out of memory. Tried to allocate 64.00 MiB (GPU 0)")

    def sample(sources, out_dir, params, make_engine=None):
        raise err

    monkeypatch.setattr(game_fit, "sample_frames", sample)
    with pytest.raises(LowMemoryError) as got:
        folder.run(srcs)
    assert str(got.value).startswith(
        "Out of memory in the HUD fit check (neon-drift: alpha three.mp4); close other programs"
    )
    assert got.value.__cause__ is err and is_out_of_memory(err)


def test_a_plain_error_in_the_fit_check_is_not_a_discovery_failure(folder, monkeypatch) -> None:
    """#1287: an error in the HUD fit check is warned as a fit-check failure, not as HUD
    region discovery (which would say no preset is installed)."""
    from cutpoint.analyze import _ocr_failed  # noqa: PLC0415
    from cutpoint.events import pipeline  # noqa: PLC0415

    folder.run(folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a"}))
    srcs = folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a", "alpha three.mp4": "a"})
    err = RuntimeError("decoder broke")

    def sample(sources, out_dir, params, make_engine=None):
        raise err

    monkeypatch.setattr(game_fit, "sample_frames", sample)
    with pytest.raises(RuntimeError) as got:
        folder.run(srcs)
    assert got.value is err
    assert pipeline.ocr_failure(err) == pipeline.OcrFailure(
        [str(s.path) for s in srcs], False, 0, True
    )
    message, files = _ocr_failed(got.value)
    assert message == (
        "OCR failed in the HUD fit check (decoder broke): menu filtering and HUD events "
        "(kill feed, banners, notices) skipped for every source"
    )
    assert files == [str(s.path) for s in srcs]


def test_a_plain_error_writing_the_preset_is_not_a_discovery_failure(folder, monkeypatch) -> None:
    """#1297: an error in installing a discovered HUD preset is warned as an install failure,
    not as HUD region discovery (which would say no preset is installed); every source is
    listed as not read."""
    from cutpoint.analyze import _ocr_failed  # noqa: PLC0415
    from cutpoint.events import discover_run  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a"})
    err = RuntimeError("disk full")

    def install(self, game, proposal):
        raise err

    monkeypatch.setattr(discover_run.DiscoverRun, "_install_preset", install)
    with pytest.raises(RuntimeError) as got:
        folder.run(srcs)
    assert got.value is err
    message, files = _ocr_failed(got.value)
    assert message == (
        "OCR failed writing the HUD preset (disk full): menu filtering and HUD events "
        "(kill feed, banners, notices) skipped for every source"
    )
    assert files == [str(s.path) for s in srcs]


def test_a_new_source_is_checked_against_the_preset_found(folder, caplog) -> None:
    from cutpoint.events import regions  # noqa: PLC0415

    folder.run(folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a"}))
    srcs = folder.sources(
        {"alpha one.mp4": "a", "alpha two.mp4": "a", "alpha three.mp4": "a", "beta two.mp4": "b"}
    )
    with caplog.at_level("INFO"):
        folder.run(srcs)
    assert folder.fake.sampled == ["alpha three.mp4", "beta two.mp4"]  # the undecided ones
    assert folder.fake.runs == [("beta-two", ["beta two.mp4"], False)]
    assert _keys(folder.project)["alpha three.mp4"] == "neon-drift"
    assert _keys(folder.project)["beta two.mp4"] == "beta-two"
    fit = regions.load_game_keys(folder.project)[regions.source_id(srcs[2].path)]["fit"]
    assert fit["ref"] == "preset" and fit["score"] == 1.0
    assert (
        "beta two.mp4 does not fit the HUD preset 'neon-drift' (score 0.00); "
        "discovering it as 'beta-two'"
    ) in caplog.messages


def test_a_second_misfit_joins_the_first_misfits_preset(folder, caplog) -> None:
    srcs = folder.sources(
        {"alpha one.mp4": "a", "alpha two.mp4": "a", "beta one.mp4": "b", "beta two.mp4": "b"}
    )
    with caplog.at_level("INFO"):
        folder.run(srcs)
    assert "beta two.mp4 fits the HUD preset 'beta-one' discovered for beta one.mp4" in (
        caplog.messages
    )
    # one discovery for both of the other game; the second fits the first one's preset
    assert [g for g, _, again in folder.fake.runs if not again] == ["neon-drift", "beta-one"]
    assert _keys(folder.project)["beta two.mp4"] == "beta-one"


def test_game_and_force(folder) -> None:
    """``--game`` skips the check; ``--discover-regions`` checks every source again."""
    from cutpoint.events import pipeline  # noqa: PLC0415
    from cutpoint.events.killfeed import OcrParams  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a", "beta one.mp4": "b"})
    pipeline._discover(folder.project, srcs, OcrParams(game="zone-war"), None, 4, "user")
    assert folder.fake.runs == [("zone-war", ["alpha one.mp4", "beta one.mp4"], False)]
    assert _keys(folder.project) == {}
    folder.fake.runs.clear()
    folder.run(srcs)  # --game recorded zone-war per footage (#1587): read with it, no check
    assert folder.fake.runs == [] and folder.fake.sampled == []
    assert _keys(folder.project) == {"alpha one.mp4": "zone-war", "beta one.mp4": "zone-war"}
    folder.run(srcs, force=True)  # the records are ignored: the first guess has no preset yet,
    # so it is discovered like a new game (one pass, one re-cluster of the sources that fit),
    # then the check splits the misfit off
    assert folder.fake.runs == [
        ("neon-drift", ["alpha one.mp4", "beta one.mp4"], False),
        ("neon-drift", ["alpha one.mp4", "beta one.mp4"], True),
        ("beta-one", ["beta one.mp4"], False),
    ]
    assert folder.fake.sampled == []
    assert _keys(folder.project)["beta one.mp4"] == "beta-one"


def test_date_named_videos_of_two_games_in_a_generic_folder(folder, caplog) -> None:
    """One group keyed by the first file's name; the misfit's own name is generic: the
    folder key and a hash of its path."""
    srcs = folder.sources(
        {
            "2026-11-08 19-01-53.mkv": "a",
            "2026-11-08 21-30-00.mkv": "a",
            "2026-11-09 18-00-00.mkv": "b",
        },
        where="VODs",
    )
    with caplog.at_level("INFO"):
        folder.run(srcs)
    from cutpoint.events import regions  # noqa: PLC0415

    folder_id = regions.source_id(srcs[0].path.parent)
    assert regions.load_game_groups(folder.project) == {folder_id: "2026-11-08 19-01-53"}
    misfit = f"vods-{_digest(str(srcs[2].path))}"
    assert [g for g, _, again in folder.fake.runs if not again] == ["2026-11-08-19-01-53", misfit]
    assert _keys(folder.project) == {
        "2026-11-08 19-01-53.mkv": "2026-11-08-19-01-53",
        "2026-11-08 21-30-00.mkv": "2026-11-08-19-01-53",
        "2026-11-09 18-00-00.mkv": misfit,
    }
    assert (
        "2026-11-09 18-00-00.mkv does not fit the HUD preset '2026-11-08-19-01-53' (score 0.00); "
        f"discovering it as '{misfit}'"
    ) in caplog.messages


_R1, _R2, _R3 = (f"Replay 2026-11-08 {h}-01-53.mp4" for h in (19, 20, 21))


@pytest.mark.parametrize(
    ("corner", "frames"),
    [
        # the group's seed (most gameplay frames of its game) is also the first by name
        ({_R1: "a", _R2: "a", _R3: "b"}, {_R1: 14, _R2: 8, _R3: 8}),
        # the other game is first by name (it names the key), the seed comes second
        ({_R1: "b", _R2: "a", _R3: "a"}, {_R1: 8, _R2: 14, _R3: 8}),
        # the Windows case: the other game's source has the most frames of any one source,
        # but the game of two sources has more in total (50 + 42 > 52)
        ({_R1: "a", _R2: "a", _R3: "b"}, {_R1: 50, _R2: 42, _R3: 52}),
    ],
)
def test_a_mixed_date_group_keeps_its_key_on_the_largest_group(folder, caplog, corner, frames):
    """Two sources of one game and one of another in a date group of a generic folder: the
    game of the largest group (most gameplay frames in total) keeps the date group's key,
    its preset's regions and fit_ref come from that game's frames only, and the other game
    gets the misfit key."""
    from cutpoint.events import discover, regions  # noqa: PLC0415

    srcs = folder.sources(corner, where="clips")
    folder.fake.frames = frames
    with caplog.at_level("INFO"):
        folder.run(srcs)
    key = "replay-2026-11-08-19-01-53"
    a = [s for s in srcs if corner[s.name] == "a"]
    (b,) = [s for s in srcs if corner[s.name] == "b"]
    misfit = misfit_key(str(b.path), {key}.__contains__)  # its own name, unless that is the key
    assert _keys(folder.project) == {os.path.normcase(s.name): key for s in a} | {
        os.path.normcase(b.name): misfit
    }
    entries = regions.load_game_keys(folder.project)
    leader = max(a, key=lambda s: folder.fake.frames[s.name])
    fit = entries[regions.source_id(leader.path)]["fit"]
    # the seed fits its own preset
    assert fit == {"score": 1.0, "frames": frames[leader.name], "ref": "run"}
    assert entries[regions.source_id(b.path)]["fit"]["score"] == 0.0
    # one OCR pass over all three, a re-cluster from the leader's game only, the misfit's own
    assert folder.fake.runs == [
        (key, list(corner), False),
        (key, list(corner), True),
        (misfit, [b.name], False),
    ]
    assert folder.fake.kept == [{discover.src_key(s) for s in a}]
    preset = regions.load_preset(key)
    assert [r.name for r in preset.regions] == ["feed"]  # no region of the other game
    data = json.loads(Path(preset.path).read_text(encoding="utf-8"))
    a_recs = [r for s in a for r in folder.fake.records(s, folder.fake.frames[s.name])]
    assert data["discovery"]["fit_ref"] == profile(a_recs, MIN_SCORE).ref()
    assert game_fit.against_ref(
        profile(folder.fake.records(leader, frames[leader.name]), MIN_SCORE),
        data["discovery"]["fit_ref"],
    ).ok
    assert [r.name for r in regions.load_preset(misfit).regions] == ["corner"]
    assert (
        f"{b.name} does not fit the HUD preset '{key}' (score 0.00); discovering it as '{misfit}'"
    ) in caplog.messages


def test_sampling_loads_no_ocr_model_without_frames_to_read(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace  # noqa: PLC0415

    from cutpoint.events import discover, ocr_engine  # noqa: PLC0415

    def engine(**_kwargs):
        raise AssertionError("OCR model loaded")

    monkeypatch.setattr(ocr_engine, "OcrEngine", engine)
    monkeypatch.setattr(discover, "_burst_frames", lambda *a: [])  # nothing decodes
    path = tmp_path / "gone.mp4"
    src = SimpleNamespace(path=path, name=path.name, duration=600.0, io_path=path)
    assert game_fit.sample_frames([src], tmp_path / "_fit", discover.DiscoverParams()) == []
    assert not (tmp_path / "_fit").exists()  # no empty folder left behind


def test_an_interrupted_misfit_discovery_keeps_the_split(folder) -> None:
    """The folder's preset is installed only from the sources that fit, each decision is
    saved when made: a run interrupted in the misfit's discovery leaves no mixed preset, and
    the next run discovers the misfit under the key it was given (no hash key)."""
    from cutpoint.events import regions  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a", "beta one.mp4": "b"})
    folder.fake.fail = {("beta-one", False)}
    with pytest.raises(KeyboardInterrupt):
        folder.run(srcs)
    assert [r.name for r in regions.load_preset("neon-drift").regions] == ["feed"]
    assert regions.load_preset("beta-one") is None
    assert _keys(folder.project) == {
        "alpha one.mp4": "neon-drift",
        "alpha two.mp4": "neon-drift",
        "beta one.mp4": "beta-one",
    }
    folder.fake.fail.clear()
    folder.fake.runs.clear()
    folder.run(srcs)
    assert folder.fake.runs == [("beta-one", ["beta one.mp4"], False)]
    assert folder.fake.sampled == []
    assert regions.load_preset("beta-one") is not None


def test_an_interrupted_split_installs_no_preset(folder) -> None:
    from cutpoint.events import regions  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a", "beta one.mp4": "b", "alpha two.mp4": "a"})
    folder.fake.fail = {("neon-drift", True)}  # in the re-cluster from the sources that fit
    with pytest.raises(KeyboardInterrupt):
        folder.run(srcs)
    assert regions.load_preset("neon-drift") is None  # not the mix of both games
    assert _keys(folder.project) == {}


def test_a_lost_decision_finds_the_preset_made_from_its_source(folder, caplog) -> None:
    """The decisions file is gone (or another project): the misfit's own earlier preset is
    not "taken", so it keeps its key and is not discovered again."""
    from cutpoint.events import regions  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a", "beta one.mp4": "b"})
    folder.run(srcs)
    regions.game_keys_path(folder.project).unlink()
    _forget_footage(srcs)  # else the footage's own record names the key (#1587)
    folder.fake.runs.clear()
    with caplog.at_level("INFO"):
        folder.run(srcs)
    assert folder.fake.runs == []  # both presets exist
    assert _keys(folder.project)["beta one.mp4"] == "beta-one"
    assert (
        "beta one.mp4 does not fit the HUD preset 'neon-drift' (score 0.00); "
        "discovering it as 'beta-one'"
    ) in caplog.messages


def test_a_lost_decision_keeps_the_footages_record(folder, caplog) -> None:
    """The decisions file is gone but the footage's record is not: each source reads with the
    key it was decided to have, with no check and no discovery."""
    from cutpoint.events import regions  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a", "beta one.mp4": "b"})
    folder.run(srcs)
    regions.game_keys_path(folder.project).unlink()
    folder.fake.runs.clear()
    with caplog.at_level("INFO"):
        folder.run(srcs)
    assert folder.fake.runs == [] and folder.fake.sampled == []
    assert _keys(folder.project) == {
        "alpha one.mp4": "neon-drift",
        "alpha two.mp4": "neon-drift",
        "beta one.mp4": "beta-one",
    }
    assert not [m for m in caplog.messages if "does not fit" in m]


def test_an_installed_preset_keeps_no_samples_or_frames(folder) -> None:
    """A647: OCR text samples and record ids (file names) stay in proposal.json."""
    import json  # noqa: PLC0415

    from cutpoint import paths  # noqa: PLC0415
    from cutpoint.events import regions  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a"})
    folder.run(srcs)
    text = (paths.presets_dir() / "neon-drift.json").read_text(encoding="utf-8")
    assert "PlayerOne" not in text and "alpha one" not in text
    disc = json.loads(text)["discovery"]
    assert "proposals" not in disc and "frames" not in disc and "fit_ref" in disc
    kept = json.loads(
        (folder.project / "discovery" / "neon-drift" / "proposal.json").read_text("utf-8")
    )["discovery"]
    assert kept["proposals"] and kept["frames"]
    assert regions.load_preset("neon-drift", folder.project) is not None


def test_a_lost_decision_without_the_proposal_is_not_made_from_the_source(folder) -> None:
    """made_from reads the project's proposal.json: gone, the preset is another source's."""
    from cutpoint.events import regions  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a", "beta one.mp4": "b"})
    folder.run(srcs)
    regions.game_keys_path(folder.project).unlink()
    _forget_footage(srcs)
    (folder.project / "discovery" / "beta-one" / "proposal.json").unlink()
    folder.run(srcs)
    assert _keys(folder.project)["beta one.mp4"] not in ("beta-one", "neon-drift")


def test_an_old_preset_with_samples_and_frames_still_loads(tmp_path) -> None:
    import json  # noqa: PLC0415

    from cutpoint import paths  # noqa: PLC0415
    from cutpoint.events import discover, regions  # noqa: PLC0415

    old = {
        "game": "old-game",
        "source": "discovered",
        "regions": [{"name": "feed", "x": 10, "y": 10, "w": 300, "h": 120, "kind": "feed"}],
        "discovery": {
            "proposals": [{"name": "feed", "evidence": {"samples": ["PlayerOne: gg"]}}],
            "frames": ["a.mp4~1@0"],
        },
    }
    paths.presets_dir().mkdir(parents=True, exist_ok=True)
    (paths.presets_dir() / "old-game.json").write_text(json.dumps(old), encoding="utf-8")
    assert regions.load_preset("old-game", None) is not None
    assert "frames" not in discover.installable(old)["discovery"]
    assert discover.proposal_frames(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert discover.proposal_frames(tmp_path / "bad.json") is None


def test_a_preset_with_an_old_fit_ref_splits_nothing(folder, caplog) -> None:
    """A preset of an earlier version (per-region fit_ref, or none) decides nothing: every
    source keeps the guess, without a misfit discovery."""
    from cutpoint import paths  # noqa: PLC0415
    from cutpoint.events import regions  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a", "beta one.mp4": "b"})
    for ref in ({"inside": 1.0, "occ": {"feed": 1.0}}, None):
        target = paths.presets_dir() / "neon-drift.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        disc = {"fit_ref": ref} if ref is not None else {}
        target.write_text(
            json.dumps({"game": "neon-drift", "regions": [asdict(TOP_LEFT)], "discovery": disc}),
            encoding="utf-8",
        )
        regions.game_keys_path(folder.project).unlink(missing_ok=True)
        folder.fake.runs.clear()
        with caplog.at_level("INFO"):
            folder.run(srcs)
        assert folder.fake.runs == []
        assert _keys(folder.project) == {
            "alpha one.mp4": "neon-drift",
            "beta one.mp4": "neon-drift",
        }
        assert not [m for m in caplog.messages if "does not fit" in m]
        entries = regions.load_game_keys(folder.project)
        assert all(e["fit"] is None for e in entries.values())


def test_discover_regions_clusters_only_the_kept_sources_and_writes_fit_ref(
    tmp_path, monkeypatch, caplog
) -> None:
    from types import SimpleNamespace  # noqa: PLC0415

    from cutpoint.events import discover  # noqa: PLC0415

    keys = {"a.mp4": "a.mp4~0000aaaa", "b.mp4": "b.mp4~0000bbbb"}
    names = ["Kip", "Zorbo", "Mellan", "Quaff", "Dross", "Tavik", "Brinn", "Oskel", "Pyra"]
    names += ["Velt", "Hunn"]  # invented

    def ocr_frames(bursts, params, frame_dir, cache_path, on_frame=None, make_engine=None):
        out = []
        for bi, (src, _t) in enumerate(bursts):
            for k in range(params.burst_frames):
                boxes = [  # a changing stack at the top right, a label at the bottom left
                    _box(
                        1700,
                        60 + 30 * row,
                        text=f"{names[(bi * 4 + k + row) % 11]} hit {names[(bi * 3 + k * 2 + row * 5) % 11]}",
                    )
                    for row in range(3)
                ] + [_box(100, 1000, text="AMMO")]
                key = keys[src.name]
                out.append(
                    {
                        "id": f"{key}@{bi}.{k}",
                        "source": src.name,
                        "src_key": key,
                        "t": bi + k,
                        "burst": bi,
                        "k": k,
                        "frame": f"{bi}_{k}.jpg",
                        "boxes": boxes,
                    }
                )
        return out

    monkeypatch.setattr(discover, "_ocr_frames", ocr_frames)
    monkeypatch.setattr(discover, "probe", lambda path: None)
    monkeypatch.setattr(discover, "write_overlay", lambda *a: None)
    monkeypatch.setattr(discover, "src_key", lambda src: keys[src.name])
    srcs = [
        SimpleNamespace(name=n, path=tmp_path / n, io_path=tmp_path / n, duration=600.0)
        for n in keys
    ]
    params = discover.DiscoverParams(bursts=12)
    with caplog.at_level("INFO"):
        got = discover.discover_regions(
            srcs, tmp_path / "out", "zone-war", params, keep_src_keys={keys["a.mp4"]}
        )
    # the log counts the kept source and its bursts, not every source of the run
    assert (
        "Region discovery for zone-war again: 6 bursts x 4 frames over 1 source(s), "
        "from the frames already read"
    ) in caplog.messages
    frames = got["discovery"]["frames"]
    assert frames and all(f.startswith("a.mp4~0000aaaa@") for f in frames)
    ref = got["discovery"]["fit_ref"]
    assert ref["cells"] == [16, 12] and ref["frames"] == len(frames)
    # the stack at the top right and the label at the bottom left, in every frame
    assert ref["grid"] == {"14,0": 1.0, "14,1": 1.0, "0,11": 1.0}
    assert ref["boxes"] == 4 * len(frames)


def test_a_stale_decision_keeps_its_key_while_another_source_holds_it(folder) -> None:
    """beta one's file changed (stale decision) while beta two keeps "beta-one": beta one
    gets its old key back, no hash key and no new discovery."""
    import os  # noqa: PLC0415

    srcs = folder.sources(
        {"alpha one.mp4": "a", "alpha two.mp4": "a", "beta one.mp4": "b", "beta two.mp4": "b"}
    )
    folder.run(srcs)
    assert _keys(folder.project)["beta one.mp4"] == "beta-one"
    assert _keys(folder.project)["beta two.mp4"] == "beta-one"
    st = srcs[2].path.stat()
    os.utime(srcs[2].path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    folder.fake.runs.clear()
    folder.run(srcs)
    assert folder.fake.runs == []
    assert folder.fake.sampled == ["beta one.mp4"]
    assert _keys(folder.project)["beta one.mp4"] == "beta-one"


def _old_preset(discovery: dict | None) -> tuple[Path, bytes]:
    """A preset ``neon-drift`` of an earlier version: its file and bytes."""
    from cutpoint import cache, paths  # noqa: PLC0415

    data = {"game": "neon-drift", "regions": [asdict(TOP_LEFT)], "banner_phrases": ["ACE"]}
    if discovery is not None:
        data["discovery"] = discovery
    target = paths.presets_dir() / "neon-drift.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    cache.save_json(target, data)
    return target, target.read_bytes()


@pytest.mark.parametrize(
    "discovery",
    [
        None,
        {"elapsed_s": 12.5},
        {"elapsed_s": 12.5, "fit_ref": {"inside": 1.0, "occ": {"feed": 1}}},
    ],
)
def test_a_forced_discovery_gives_an_old_preset_the_fit_ref_only(folder, caplog, discovery) -> None:
    """``--discover-regions`` over a preset without a grid fit_ref adds (or replaces) only
    ``discovery.fit_ref``: regions and every other key stay."""
    srcs = folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a"})
    target, before = _old_preset(discovery)
    old = json.loads(before)
    with caplog.at_level("INFO"):
        folder.run(srcs, force=True)
    got = json.loads(target.read_text(encoding="utf-8"))
    ref = got["discovery"].pop("fit_ref")
    assert ref["cells"] == [16, 12] and set(ref["grid"]) == {"0,0", "1,0", "1,1"}
    old.setdefault("discovery", {}).pop("fit_ref", None)
    assert got == old
    assert list(got) == list(old)  # key order kept
    assert (
        f"Added the HUD fit check to the preset 'neon-drift' (its regions are unchanged): {target}"
    ) in caplog.messages
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift", "alpha two.mp4": "neon-drift"}


@pytest.mark.parametrize(
    ("corner", "discovery", "force", "keys", "runs"),
    [
        # too little text to make a grid of
        ({"alpha one.mp4": "c", "alpha two.mp4": "c"}, {"elapsed_s": 12.5}, True, None, None),
        # no source fits the preset's grid: they are split off, the grid stays
        (
            {"beta one.mp4": "b", "beta two.mp4": "b"},
            {"elapsed_s": 12.5, "fit_ref": profile(_frames("a", 10), MIN_SCORE).ref()},
            True,
            {"beta one.mp4": "beta-one", "beta two.mp4": "beta-one"},
            None,
        ),
        # without --discover-regions nothing is discovered
        ({"alpha one.mp4": "a", "beta one.mp4": "b"}, None, None, None, []),
    ],
    ids=["too-little-text", "no-source-fits", "without-force"],
)
def test_a_discovery_that_adds_no_fit_check_leaves_the_preset(
    folder, caplog, corner, discovery, force, keys, runs
) -> None:
    srcs = folder.sources(corner)
    target, before = _old_preset(discovery)
    with caplog.at_level("INFO"):
        folder.run(srcs, force=force)
    assert target.read_bytes() == before
    assert not [m for m in caplog.messages if "Added the HUD fit check" in m]
    if keys is not None:
        assert _keys(folder.project) == keys
    if runs is not None:
        assert folder.fake.runs == runs


@pytest.mark.parametrize(
    ("ref", "written"),
    [
        (None, True),  # the fake's own: every source's frames
        ({"cells": [16, 12], "grid": {"0,0": 1.0}, "frames": 2, "boxes": 6}, False),
        ({"cells": [16, 12], "grid": {"0,0": 1.0}, "frames": 8, "boxes": 8}, False),
        ({"cells": [16, 12], "grid": {}, "frames": 8, "boxes": 0}, False),
        ({"inside": 1.0, "occ": {"feed": 1.0}}, False),  # not a grid
    ],
)
def test_a_forced_discovery_of_a_named_game_writes_the_discovery_ref(folder, ref, written) -> None:
    """With ``--game`` nothing is checked: every source is the game, discovery's fit_ref of
    them all is written when it is usable."""
    from cutpoint.events import pipeline  # noqa: PLC0415
    from cutpoint.events.killfeed import OcrParams  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a"})
    folder.fake.ref = ref
    target, before = _old_preset({"elapsed_s": 12.5})
    pipeline._discover(folder.project, srcs, OcrParams(game="neon-drift"), True, 4, "user")
    if written:
        got = json.loads(target.read_text(encoding="utf-8"))
        assert set(got["discovery"]["fit_ref"]["grid"]) == {"0,0", "1,0", "1,1"}
    else:
        assert target.read_bytes() == before


def test_a_forced_discovery_over_a_preset_splits_like_a_new_one(folder, caplog) -> None:
    """Two games in the folder, an older preset: the sources are checked against each other,
    the preset gets the grid of the leader's group only, the other game is split off."""
    srcs = folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a", "beta one.mp4": "b"})
    target, before = _old_preset({"elapsed_s": 12.5})
    with caplog.at_level("INFO"):
        folder.run(srcs, force=True)
    got = json.loads(target.read_text(encoding="utf-8"))
    leader_group = profile(_frames("a", 12) + _frames("a", 8), MIN_SCORE).ref()
    assert got["discovery"].pop("fit_ref") == leader_group
    assert got == json.loads(before)  # regions and every other key as they were
    assert (
        "beta one.mp4 does not fit the HUD preset 'neon-drift' (score 0.00); "
        "discovering it as 'beta-one'"
    ) in caplog.messages
    assert [g for g, _, _ in folder.fake.runs] == ["neon-drift", "beta-one"]
    assert _keys(folder.project) == {
        "alpha one.mp4": "neon-drift",
        "alpha two.mp4": "neon-drift",
        "beta one.mp4": "beta-one",
    }


def test_a_forced_discovery_anchors_on_the_presets_grid(folder, caplog) -> None:
    """The preset's game is the minority of the folder: its grid fit_ref decides, so its own
    source stays and the new grid is made from it; the other game is split off."""
    srcs = folder.sources({"beta one.mp4": "b", "beta two.mp4": "b", "alpha one.mp4": "a"})
    target, before = _old_preset(
        {"elapsed_s": 12.5, "fit_ref": profile(_frames("a", 10), MIN_SCORE).ref()}
    )
    with caplog.at_level("INFO"):
        folder.run(srcs, force=True)
    got = json.loads(target.read_text(encoding="utf-8"))
    # alpha one's 8 discovery frames (the third source), not the folder's majority
    assert got["discovery"].pop("fit_ref") == profile(_frames("a", 8), MIN_SCORE).ref()
    old = json.loads(before)
    old["discovery"].pop("fit_ref")
    assert got == old
    assert _keys(folder.project) == {
        "alpha one.mp4": "neon-drift",
        "beta one.mp4": "beta-one",
        "beta two.mp4": "beta-one",
    }
    assert "beta two.mp4 fits the HUD preset 'beta-one' discovered for beta one.mp4" in (
        caplog.messages
    )


def test_a_preset_that_cannot_be_written_does_not_stop_the_run(folder, caplog, monkeypatch) -> None:
    from cutpoint import cache  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a"})
    target, before = _old_preset(None)
    save = cache.save_json

    def locked(path, data, **kw):
        if Path(path) == target:
            raise PermissionError(13, "Permission denied", str(path))
        save(path, data, **kw)

    monkeypatch.setattr(cache, "save_json", locked)
    with caplog.at_level("INFO"):
        folder.run(srcs, force=True)
    assert target.read_bytes() == before
    warned = [r for r in caplog.records if r.levelname == "WARNING"]
    assert any(
        "Could not add the HUD fit check" in r.message and str(target) in r.message for r in warned
    )
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift", "alpha two.mp4": "neon-drift"}


# --------------------------------------------------------------------------- footage record
# #1587: the key a source was decided to have is kept in its cache folder (game_key.json), so a
# new project over the same footage reads it with that preset, whatever its vision setting.


def _install(game: str, ref: object = None, *, discovery: dict | None = None, **top) -> None:
    """A discovered preset ``game`` (top-left feed) in the user's presets, with ``ref`` as its
    grid fit_ref, ``discovery`` more of its discovery block and ``top`` more top-level keys."""
    from cutpoint import cache, paths  # noqa: PLC0415

    disc = dict(discovery or {})
    if ref is not None:
        disc["fit_ref"] = ref
    folder = paths.presets_dir()
    folder.mkdir(parents=True, exist_ok=True)
    data = {"game": game, "source": "discovered", "regions": [asdict(TOP_LEFT)], "discovery": disc}
    cache.save_json(folder / f"{game}.json", data | top)


def _record(path) -> dict | None:
    file = _record_file(path)
    return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None


def _write_record(path, **raw: object) -> None:
    """A raw ``game_key.json`` (a valid one unless ``raw`` says otherwise)."""
    data = {"version": 1, "key": "zone-war", "how": "fit"} | raw
    file = _record_file(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(data), encoding="utf-8")


def _later(folder, tmp_path, name: str = "later") -> None:
    """A new project over the same footage."""
    folder.project = tmp_path / name
    folder.fake.runs.clear()
    folder.fake.sampled.clear()


EARLIER = "{}: HUD preset '{}' from an earlier run over this footage"


def test_a_recorded_key_is_used_without_the_fit_check(folder, tmp_path, caplog) -> None:
    from cutpoint.events import regions  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a", "beta one.mp4": "b"})
    folder.run(srcs)  # an earlier project decides both: the second is a misfit
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift", "beta one.mp4": "beta-one"}
    _later(folder, tmp_path)
    with caplog.at_level("INFO"):
        assert folder.run(srcs) == {}
    assert folder.fake.runs == [] and folder.fake.sampled == []
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift", "beta one.mp4": "beta-one"}
    for s, key in zip(srcs, ("neon-drift", "beta-one"), strict=True):
        entry = regions.load_game_keys(folder.project)[regions.source_id(s.path)]
        assert entry == {
            "tag": regions.source_tag(s.path),
            "guess": "neon-drift",
            "key": key,
            "fit": None,
        }
        assert EARLIER.format(s.name, key) in caplog.messages
        assert regions.game_key_for_path(str(s.path), None, folder.project) == key
    assert not [m for m in caplog.messages if "does not fit" in m]


def test_a_recorded_key_beats_a_sample_that_would_not_fit(folder, tmp_path) -> None:
    """#1587: the sample of a fit check can score below the threshold for footage a project
    decided to have the preset (its text in other cells than the discovery's): the record
    keeps the key, a source seen for the first time is still checked."""
    from cutpoint.events import regions  # noqa: PLC0415

    ref = profile(_frames("a", 10), MIN_SCORE).ref()
    _install("neon-drift", ref)
    srcs = folder.sources({"beta one.mp4": "b"})
    sample = profile(folder.fake.records(srcs[0], 8), MIN_SCORE)
    fit = against_ref(sample, ref)
    assert fit is not None and fit.score < game_fit.TAU_GRID
    regions.save_footage_key(str(srcs[0].path), "neon-drift", "fit")
    folder.run(srcs)
    assert _keys(folder.project) == {"beta one.mp4": "neon-drift"}
    assert folder.fake.runs == [] and folder.fake.sampled == []
    # without the record the same footage does not fit
    _forget_footage(srcs)
    _later(folder, tmp_path)
    folder.run(srcs)
    assert folder.fake.sampled == ["beta one.mp4"]
    assert _keys(folder.project) == {"beta one.mp4": "beta-one"}


@pytest.mark.parametrize(
    "raw",
    [
        {"key": "no-such-preset"},  # its preset is gone
        {"version": 2},
        {"key": ""},
        {"key": "Zone: War"},  # its preset loads (a preset's game may be any text), no key
        "{not json",
    ],
    ids=["preset-gone", "version-2", "empty-key", "invalid-key", "corrupt"],
)
def test_a_record_that_cannot_be_used_falls_back_to_the_check(folder, raw) -> None:
    """The first guess is discovered as for new footage, and the record is replaced."""
    from cutpoint import paths  # noqa: PLC0415

    _install("zone-war")
    plain = {"game": "Zone: War", "regions": [asdict(TOP_LEFT)]}
    (paths.presets_dir() / "zone-colon.json").write_text(json.dumps(plain), encoding="utf-8")
    srcs = folder.sources({"alpha one.mp4": "a"})
    if isinstance(raw, dict):
        _write_record(srcs[0].path, **raw)
    else:
        _write_record(srcs[0].path)  # makes the folder
        _record_file(srcs[0].path).write_text(raw, encoding="utf-8")
    folder.run(srcs)
    assert folder.fake.runs == [("neon-drift", ["alpha one.mp4"], False)]
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift"}
    assert _recorded_key(srcs[0].path) == "neon-drift"
    assert _record(srcs[0].path) == {"version": 1, "key": "neon-drift", "how": "fit"}


def test_game_wins_over_a_record_and_records_game(folder) -> None:
    from cutpoint.events import pipeline  # noqa: PLC0415
    from cutpoint.events.killfeed import OcrParams  # noqa: PLC0415

    _install("other-game")
    srcs = folder.sources({"alpha one.mp4": "a"})
    _write_record(srcs[0].path, key="other-game")
    pipeline._discover(folder.project, srcs, OcrParams(game="zone-war"), None, 4, "user")
    assert folder.fake.runs == [("zone-war", ["alpha one.mp4"], False)]
    assert _record(srcs[0].path) == {"version": 1, "key": "zone-war", "how": "game"}


def test_game_with_an_invalid_key_is_refused_and_records_nothing(folder) -> None:
    from cutpoint import jsonout  # noqa: PLC0415
    from cutpoint.events import pipeline, regions  # noqa: PLC0415
    from cutpoint.events.killfeed import OcrParams  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a"})
    with pytest.raises(jsonout.ArgumentError):
        pipeline._discover(folder.project, srcs, OcrParams(game="../x"), None, 4, "user")
    assert regions.footage_key(str(srcs[0].path)) is None and _record(srcs[0].path) is None
    assert folder.fake.runs == []


def test_force_ignores_the_record(folder, caplog) -> None:

    _install("zone-war")
    srcs = folder.sources({"alpha one.mp4": "a"})
    _write_record(srcs[0].path)
    with caplog.at_level("INFO"):
        folder.run(srcs, force=True)
    assert not [m for m in caplog.messages if "from an earlier run" in m]
    assert folder.fake.runs[0][0] == "neon-drift"
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift"}
    assert _recorded_key(srcs[0].path) == "neon-drift"


def test_a_preset_match_hint_wins_over_the_record(folder, caplog) -> None:
    from cutpoint.events import regions  # noqa: PLC0415

    _install("zone-war")
    _install("hinted", match=["alpha"])
    srcs = folder.sources({"alpha one.mp4": "a"})
    _write_record(srcs[0].path)
    with caplog.at_level("INFO"):
        folder.run(srcs)
    assert not [m for m in caplog.messages if "from an earlier run" in m]
    assert folder.fake.runs == [] and folder.fake.sampled == []
    assert _keys(folder.project) == {}  # the hint decides, nothing is recorded for it
    assert _recorded_key(srcs[0].path) == "zone-war"  # the record is left alone
    assert regions.game_key_for_path(str(srcs[0].path), None, folder.project) == "hinted"


def test_a_decision_of_the_project_wins_over_the_record(folder, caplog) -> None:

    srcs = folder.sources({"alpha one.mp4": "a"})
    folder.run(srcs)
    _install("zone-war")
    _write_record(srcs[0].path)  # another project decided otherwise since
    folder.fake.runs.clear()
    with caplog.at_level("INFO"):
        folder.run(srcs)
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift"}
    assert not [m for m in caplog.messages if "from an earlier run" in m]
    assert _recorded_key(srcs[0].path) == "zone-war"  # the project does not touch it


def test_a_stale_decision_is_replaced_from_the_record(folder, tmp_path, caplog) -> None:
    """The file changed since the project decided (another tag, another cache folder): the
    record of the file as it is now is read instead of checking it again."""
    from cutpoint.events import regions  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a"})
    folder.run(srcs)
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift"}
    st = srcs[0].path.stat()
    os.utime(srcs[0].path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    _install("zone-war")
    _write_record(srcs[0].path)  # an other project decided the changed file
    folder.fake.runs.clear()
    with caplog.at_level("INFO"):
        folder.run(srcs)
    assert folder.fake.runs == [] and folder.fake.sampled == []
    entry = regions.load_game_keys(folder.project)[regions.source_id(srcs[0].path)]
    assert entry["key"] == "zone-war" and entry["tag"] == regions.source_tag(srcs[0].path)
    assert EARLIER.format("alpha one.mp4", "zone-war") in caplog.messages


def test_each_decision_is_recorded_with_how(folder) -> None:
    ref = profile(_frames("a", 10), MIN_SCORE).ref()
    _install("neon-drift", ref)
    srcs = folder.sources(
        {"alpha one.mp4": "a", "beta one.mp4": "b", "beta two.mp4": "b", "gamma one.mp4": "c"}
    )
    folder.run(srcs)
    got = {s.name: _record(s.path) for s in srcs}
    key = {"alpha one.mp4": "neon-drift", "gamma one.mp4": "neon-drift"}
    key |= {"beta one.mp4": "beta-one", "beta two.mp4": "beta-one"}
    how = {
        "alpha one.mp4": "fit",  # fits the preset
        "gamma one.mp4": "fit",  # too little text to tell: the first guess stays
        "beta one.mp4": "misfit",  # does not fit: a key of its own
        "beta two.mp4": "fit",  # fits the first misfit's preset
    }
    assert got == {n: {"version": 1, "key": key[n], "how": how[n]} for n in key}


def test_a_first_source_is_checked_and_recorded_as_before(folder, caplog) -> None:
    from cutpoint.events import regions  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a"})
    assert regions.footage_key(str(srcs[0].path)) is None
    with caplog.at_level("INFO"):
        folder.run(srcs)
    assert folder.fake.runs == [("neon-drift", ["alpha one.mp4"], False)]
    assert not [m for m in caplog.messages if "from an earlier run" in m]
    assert _record(srcs[0].path) == {"version": 1, "key": "neon-drift", "how": "fit"}
    # a second source of the game is sampled against the preset found
    more = folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a"})
    folder.run(more)
    assert folder.fake.sampled == ["alpha two.mp4"]


def test_a_footage_record_round_trips(tmp_path) -> None:
    from cutpoint import cache  # noqa: PLC0415
    from cutpoint.events import regions  # noqa: PLC0415

    path = tmp_path / "a.mp4"
    path.write_bytes(b"x")
    regions.save_footage_key(str(path), "zone-war", "game")
    assert _recorded_key(path) == "zone-war"
    file = cache.source_folder(path) / "game_key.json"
    assert json.loads(file.read_text(encoding="utf-8")) == {
        "version": 1,
        "key": "zone-war",
        "how": "game",
    }
    regions.save_footage_key(str(path), "other", "fit")  # a later decision overwrites
    assert _recorded_key(path) == "other"
    assert sorted(p.name for p in file.parent.iterdir() if "game_key" in p.name) == [
        "game_key.json"
    ]


def test_reading_a_footage_record_creates_no_folder(tmp_path) -> None:
    from cutpoint import cache  # noqa: PLC0415
    from cutpoint.events import regions  # noqa: PLC0415

    path = tmp_path / "a.mp4"
    path.write_bytes(b"x")
    assert regions.footage_key(str(path)) is None
    assert not cache.source_folder(path).exists()


def test_a_file_that_cannot_be_read_records_nothing(tmp_path) -> None:
    from cutpoint import cache  # noqa: PLC0415
    from cutpoint.events import regions  # noqa: PLC0415

    gone = tmp_path / "gone.mp4"
    before = sorted(cache.cache_root().glob("*")) if cache.cache_root().exists() else []
    regions.save_footage_key(str(gone), "zone-war", "fit")  # no error
    assert regions.footage_key(str(gone)) is None
    after = sorted(cache.cache_root().glob("*")) if cache.cache_root().exists() else []
    assert after == before


def test_a_record_that_cannot_be_written_warns_and_fails_nothing(
    folder, tmp_path, monkeypatch, caplog
) -> None:
    from cutpoint import cache  # noqa: PLC0415
    from cutpoint.events import regions  # noqa: PLC0415

    save = cache.save_json

    def locked(path, data, **kw):
        if Path(path).name == "game_key.json":
            raise PermissionError(13, "Permission denied", str(path))
        save(path, data, **kw)

    monkeypatch.setattr(cache, "save_json", locked)
    srcs = folder.sources({"alpha one.mp4": "a"})
    with caplog.at_level("INFO"):
        folder.run(srcs)
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift"}  # the decision itself is kept
    warned = [r.message for r in caplog.records if r.levelname == "WARNING"]
    assert any(
        "could not record its HUD preset 'neon-drift'" in m and "Permission denied" in m
        for m in warned
    )
    assert regions.footage_key(str(srcs[0].path)) is None


def test_the_record_does_not_depend_on_the_vision_setting(folder, tmp_path) -> None:
    """#1587: a preset with a region the vision model added (a popup line): new projects over
    the same footage, with vision on and off, read the same key, with no check."""
    from cutpoint.events import feed_labels, pipeline  # noqa: PLC0415
    from cutpoint.events.killfeed import OcrParams  # noqa: PLC0415

    class Mapper:
        model = "ollama@localhost:11434:m"

        def usable(self, *, top_up: bool = False) -> bool:
            return True

        def ready(self) -> None:
            return None

        def release(self) -> None:
            pass

    ref = profile(_frames("a", 10), MIN_SCORE).ref()
    popup = {"name": "popup", "x": 200, "y": 980, "w": 300, "h": 40, "kind": "player_popup"}
    _install(
        "neon-drift",
        ref,
        discovery={"label_v": feed_labels.LABEL_VERSION, "hud_map": {"x": 1}},
        regions=[asdict(TOP_LEFT), popup | {"origin": "vision"}],
    )
    srcs = folder.sources({"alpha one.mp4": "a"})
    folder.run(srcs)  # the first project decides it
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift"}
    for i, vision in enumerate((True, False, True, False)):
        _later(folder, tmp_path, f"later{i}")
        pipeline._discover(
            folder.project,
            srcs,
            OcrParams(),
            None,
            4,
            "user",
            labeler=(lambda *a, **k: {}) if vision else None,
            hud_mapper=Mapper() if vision else None,
        )
        assert _keys(folder.project) == {"alpha one.mp4": "neon-drift"}, vision
        assert folder.fake.runs == [] and folder.fake.sampled == [], vision


def _count_writes(monkeypatch) -> list[str]:
    """The footage records written from now on (the file names of their sources)."""
    from cutpoint.events import regions  # noqa: PLC0415

    writes: list[str] = []
    save = regions.save_footage_key

    def counting(path, key, how, moved_from=None) -> OSError | None:
        writes.append(Path(path).name)
        return save(path, key, how, moved_from)

    monkeypatch.setattr(regions, "save_footage_key", counting)
    return writes


def test_misfits_write_each_sources_record_once(folder, monkeypatch) -> None:
    """#1587: the decisions are saved after each step of the run, the record only when it
    changes."""
    writes = _count_writes(monkeypatch)
    srcs = folder.sources(
        {"alpha one.mp4": "a", "beta one.mp4": "b", "beta two.mp4": "b", "gamma one.mp4": "a"}
    )
    folder.run(srcs)
    assert sorted(writes) == sorted(s.name for s in srcs)


def test_a_second_run_with_unchanged_decisions_writes_no_record(
    folder, tmp_path, monkeypatch
) -> None:
    srcs = folder.sources({"alpha one.mp4": "a", "beta one.mp4": "b"})
    folder.run(srcs)
    writes = _count_writes(monkeypatch)
    folder.run(srcs)  # the same project
    _later(folder, tmp_path)
    folder.run(srcs)  # a new project, read from the records
    assert writes == []


def test_a_second_game_run_with_an_unchanged_record_writes_nothing(folder, monkeypatch) -> None:
    from cutpoint.events import pipeline  # noqa: PLC0415
    from cutpoint.events.killfeed import OcrParams  # noqa: PLC0415

    _install("other-game")
    srcs = folder.sources({"alpha one.mp4": "a"})
    writes = _count_writes(monkeypatch)
    pipeline._discover(folder.project, srcs, OcrParams(game="zone-war"), None, 4, "user")
    assert writes == ["alpha one.mp4"]
    pipeline._discover(folder.project, srcs, OcrParams(game="zone-war"), None, 4, "user")
    assert writes == ["alpha one.mp4"]
    # a changed decision still writes
    pipeline._discover(folder.project, srcs, OcrParams(game="other-game"), None, 4, "user")
    assert writes == ["alpha one.mp4"] * 2
    assert _record(srcs[0].path) == {"version": 1, "key": "other-game", "how": "game"}


def test_a_record_that_cannot_be_written_warns_once_per_source(folder, monkeypatch, caplog) -> None:
    """The decisions are saved after each step: the failed write is warned once per source in
    the run, not once per save."""
    from cutpoint import cache  # noqa: PLC0415

    save = cache.save_json

    def locked(path, data, **kw):
        if Path(path).name == "game_key.json":
            raise PermissionError(13, "Permission denied", str(path))
        save(path, data, **kw)

    monkeypatch.setattr(cache, "save_json", locked)
    srcs = folder.sources({"alpha one.mp4": "a", "beta one.mp4": "b", "beta two.mp4": "b"})
    with caplog.at_level("INFO"):
        folder.run(srcs)
    warned = [r.message for r in caplog.records if r.levelname == "WARNING"]
    for s in srcs:
        mine = [m for m in warned if m.startswith(f"{s.name}: could not record")]
        assert len(mine) == 1 and "Permission denied" in mine[0]
    assert len(warned) == len(srcs)


def test_a_record_of_an_older_shape_is_still_used(folder, tmp_path, caplog) -> None:
    """No ``how`` and no ``from``: read as unknown how, and the key is used as before."""
    from cutpoint.events import regions  # noqa: PLC0415

    _install("zone-war")
    srcs = folder.sources({"alpha one.mp4": "a"})
    _write_record(srcs[0].path)
    _record_file(srcs[0].path).write_text('{"version": 1, "key": "zone-war"}', encoding="utf-8")
    assert regions.footage_key(str(srcs[0].path)) == regions.FootageKey("zone-war", "", None)
    with caplog.at_level("INFO"):
        folder.run(srcs)
    assert folder.fake.runs == [] and folder.fake.sampled == []
    assert _keys(folder.project) == {"alpha one.mp4": "zone-war"}
    assert EARLIER.format("alpha one.mp4", "zone-war") in caplog.messages
    assert "feed_from" not in next(iter(regions.load_game_keys(folder.project).values()))


def test_a_new_project_keeps_the_date_group_of_the_records(folder, tmp_path) -> None:
    """#1587: date-named videos in a generic folder read from records: the folder still maps
    to its first file name, so a video added later follows the group's key."""
    from cutpoint.events import regions  # noqa: PLC0415

    first = {"2026-11-08 19-01-53.mkv": "a", "2026-11-09 20-00-00.mkv": "a"}
    srcs = folder.sources(first, where="videos")
    folder.run(srcs)
    folder_id = regions.source_id(srcs[0].path.parent)
    assert regions.load_game_groups(folder.project) == {folder_id: "2026-11-08 19-01-53"}
    # another project over the same footage reads the records: no listing decides the group
    _later(folder, tmp_path)
    folder.run(srcs)
    assert folder.fake.runs == []  # read from the records
    assert regions.load_game_groups(folder.project) == {folder_id: "2026-11-08 19-01-53"}
    # a video added later, first by name: it follows the group, not the listing
    more = folder.sources(first | {"2026-11-07 08-00-00.mkv": "a"}, where="videos")
    new = str(more[2].path)
    assert regions.first_guess(new, folder.project) == "2026-11-08-19-01-53"
    assert regions.game_key_for_path(new, None, folder.project) == "2026-11-08-19-01-53"


# ---------------------------------------------------------------------------- old projects
# #1587 (Q202 b): a project that decided before the footage's record existed (a
# ``game_keys.json`` entry, no ``game_key.json``) writes the record from its decision.


def _old_project(folder, srcs) -> None:
    """A project that decided ``srcs`` before records existed: decide, then lose the records."""
    folder.run(srcs)
    _forget_footage(srcs)
    folder.fake.runs.clear()
    folder.fake.sampled.clear()


def _edit_entries(folder, srcs, **fields: object) -> None:
    """Change the project's ``game_keys.json`` entry of every source in ``srcs``."""
    from cutpoint.events import regions  # noqa: PLC0415

    entries = regions.load_game_keys(folder.project)
    for s in srcs:
        entries[regions.source_id(s.path)].update(fields)
    regions.save_game_keys(folder.project, entries)


def test_an_old_project_run_again_writes_the_footages_record(folder) -> None:
    from cutpoint.events import regions  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a"})
    _old_project(folder, srcs)
    folder.run(srcs)
    assert regions.footage_key(str(srcs[0].path)) == regions.FootageKey("neon-drift", "fit", None)
    assert folder.fake.runs == [] and folder.fake.sampled == []  # read from its decision


def test_an_old_project_does_not_override_an_existing_record(folder) -> None:
    _install("zone-war")
    srcs = folder.sources({"alpha one.mp4": "a"})
    _old_project(folder, srcs)
    _write_record(srcs[0].path, key="zone-war", how="game")  # another project decided otherwise
    folder.run(srcs)
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift"}  # the project keeps A
    assert _record(srcs[0].path) == {"version": 1, "key": "zone-war", "how": "game"}


def test_an_old_decision_with_an_unplain_key_writes_no_record(folder) -> None:
    from cutpoint import paths  # noqa: PLC0415

    plain = {"game": "Zone: War", "regions": [asdict(TOP_LEFT)]}
    paths.presets_dir().mkdir(parents=True, exist_ok=True)
    (paths.presets_dir() / "zone-colon.json").write_text(json.dumps(plain), encoding="utf-8")
    srcs = folder.sources({"alpha one.mp4": "a"})
    _old_project(folder, srcs)
    _edit_entries(folder, srcs, key="Zone: War")
    folder.run(srcs)
    assert _record(srcs[0].path) is None


def test_an_old_decision_whose_preset_does_not_load_writes_no_record(folder) -> None:
    from cutpoint import paths  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a"})
    _old_project(folder, srcs)
    _edit_entries(folder, srcs, key="ghost-game")  # no such preset
    assert not (paths.presets_dir() / "ghost-game.json").exists()
    folder.run(srcs)
    assert _record(srcs[0].path) is None


def test_an_old_decision_keeps_the_key_a_feed_move_left(folder) -> None:
    from cutpoint.events import regions  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a"})
    _old_project(folder, srcs)
    _edit_entries(folder, srcs, feed_from="old-game")
    folder.run(srcs)
    assert regions.footage_key(str(srcs[0].path)) == regions.FootageKey(
        "neon-drift", "fit", "old-game"
    )


@pytest.mark.parametrize(
    ("fit", "how"),
    [
        ({"score": 0.2, "frames": 8, "ref": "grid"}, "misfit"),
        ({"score": 0.57, "frames": 8, "ref": "grid"}, "fit"),
        ({"score": 0.93, "frames": 8, "ref": "grid"}, "fit"),
        (None, "fit"),
    ],
    ids=["below-tau", "at-tau", "above-tau", "no-fit"],
)
def test_an_old_decision_is_recorded_as_misfit_below_the_threshold(folder, fit, how) -> None:
    srcs = folder.sources({"alpha one.mp4": "a"})
    _old_project(folder, srcs)
    _edit_entries(folder, srcs, fit=fit)
    folder.run(srcs)
    assert _record(srcs[0].path) == {"version": 1, "key": "neon-drift", "how": how}


def test_an_old_decision_is_recorded_once(folder, monkeypatch) -> None:
    srcs = folder.sources({"alpha one.mp4": "a", "beta one.mp4": "b"})
    _old_project(folder, srcs)
    writes = _count_writes(monkeypatch)
    folder.run(srcs)
    folder.run(srcs)
    assert sorted(writes) == sorted(s.name for s in srcs)


def test_force_and_game_write_no_record_from_an_old_decision(folder) -> None:
    from cutpoint.events import pipeline  # noqa: PLC0415
    from cutpoint.events.killfeed import OcrParams  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a"})
    _old_project(folder, srcs)
    folder.run(srcs, force=True)  # decides again: the record is the new decision's, not the old
    assert folder.fake.runs and _record(srcs[0].path) == {
        "version": 1,
        "key": "neon-drift",
        "how": "fit",
    }
    _forget_footage(srcs)
    pipeline._discover(folder.project, srcs, OcrParams(game="zone-war"), None, 4, "user")
    assert _record(srcs[0].path) == {"version": 1, "key": "zone-war", "how": "game"}


def test_a_forced_run_over_an_old_decision_records_only_its_own_decision(
    folder, monkeypatch
) -> None:
    """#1587 F12: ``--discover-regions`` decides again, so the old entry's key is never recorded."""
    _install("zone-war")
    srcs = folder.sources({"alpha one.mp4": "a"})
    _old_project(folder, srcs)
    misfit = {"score": 0.2, "frames": 8, "ref": "grid"}  # the old entry would be a "misfit" record
    _edit_entries(folder, srcs, key="zone-war", fit=misfit)
    writes = _count_writes(monkeypatch)
    folder.run(srcs, force=True)
    assert writes == ["alpha one.mp4"]  # the forced decision only, not the old entry too
    assert _record(srcs[0].path) == {"version": 1, "key": "neon-drift", "how": "fit"}


def test_a_new_project_reads_the_record_an_old_project_wrote(folder, tmp_path) -> None:
    srcs = folder.sources({"alpha one.mp4": "a", "beta one.mp4": "b"})
    _old_project(folder, srcs)
    folder.run(srcs)  # the old project, run again: writes the records
    assert _recorded_key(srcs[0].path) == "neon-drift"
    assert _recorded_key(srcs[1].path) == "beta-one"
    _later(folder, tmp_path)
    assert folder.run(srcs) == {}
    assert folder.fake.runs == [] and folder.fake.sampled == []  # no sample, no discovery
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift", "beta one.mp4": "beta-one"}


def test_an_old_decision_whose_record_cannot_be_written_warns_and_fails_nothing(
    folder, monkeypatch, caplog
) -> None:
    from cutpoint import cache  # noqa: PLC0415

    srcs = folder.sources({"alpha one.mp4": "a", "beta one.mp4": "b"})
    _old_project(folder, srcs)
    save = cache.save_json

    def locked(path, data, **kw):
        if Path(path).name == "game_key.json":
            raise PermissionError(13, "Permission denied", str(path))
        save(path, data, **kw)

    monkeypatch.setattr(cache, "save_json", locked)
    with caplog.at_level("INFO"):
        folder.run(srcs)
    warned = [r.message for r in caplog.records if r.levelname == "WARNING"]
    assert sorted(m.split(":")[0] for m in warned if "could not record" in m) == sorted(
        s.name for s in srcs
    )
    assert folder.fake.runs == []  # the run itself went on from the decisions


# --------------------------------------------------------------------------- picture (#1591)
# The pipeline over sources that show a picture inside black bars: their OCR records get their
# picture (``_fit_frames``), so the fit check sees their HUD, and a source of another picture
# is a misfit with a key and a discovery of its own.


def _presets() -> list[str]:
    from cutpoint import paths  # noqa: PLC0415

    return sorted(p.name for p in paths.presets_dir().glob("*.json"))


def _preset_data(game: str = "neon-drift") -> dict:
    from cutpoint import paths  # noqa: PLC0415

    return json.loads((paths.presets_dir() / f"{game}.json").read_text(encoding="utf-8"))


def test_two_letterboxed_games_in_one_folder_get_two_presets(folder, caplog) -> None:
    """The fit check reads the records on their picture: the layouts are told apart (read in
    reference cells every box of this picture is a centre box and none counts)."""
    from cutpoint.events import regions  # noqa: PLC0415

    names = {"alpha one.mp4": "a", "alpha two.mp4": "a", "beta one.mp4": "b"}
    srcs = folder.sources(names, pictures=dict.fromkeys(names, LB))
    with caplog.at_level("INFO"):
        folder.run(srcs)
    assert folder.fake.runs == [
        ("neon-drift", ["alpha one.mp4", "alpha two.mp4", "beta one.mp4"], False),
        ("neon-drift", ["alpha one.mp4", "alpha two.mp4", "beta one.mp4"], True),
        ("beta-one", ["beta one.mp4"], False),
    ]
    assert folder.fake.sampled == []
    assert _keys(folder.project) == {
        "alpha one.mp4": "neon-drift",
        "alpha two.mp4": "neon-drift",
        "beta one.mp4": "beta-one",
    }
    assert (
        "beta one.mp4 does not fit the HUD preset 'neon-drift' (score 0.00); "
        "discovering it as 'beta-one'"
    ) in caplog.messages
    assert _presets() == ["beta-one.json", "neon-drift.json"]
    for game in ("neon-drift", "beta-one"):
        assert _preset_data(game)["discovery"]["fit_ref"]["picture"] == LB.key()
    entries = regions.load_game_keys(folder.project)
    assert entries[regions.source_id(srcs[2].path)]["fit"] == {
        "score": 0.0,
        "frames": 8,
        "ref": "run",
    }


def test_sampled_frames_of_a_letterboxed_source_are_checked_on_its_picture(folder) -> None:
    """A new source is sampled and checked against the preset found, on its picture."""
    names = {"alpha one.mp4": "a", "alpha two.mp4": "a"}
    folder.run(folder.sources(names, pictures=dict.fromkeys(names, LB)))
    names |= {"alpha three.mp4": "a", "beta two.mp4": "b"}
    srcs = folder.sources(names, pictures=dict.fromkeys(names, LB))
    folder.run(srcs)
    assert folder.fake.sampled == ["alpha three.mp4", "beta two.mp4"]
    assert _keys(folder.project)["alpha three.mp4"] == "neon-drift"
    assert _keys(folder.project)["beta two.mp4"] == "beta-two"


def _mixed(folder) -> list:
    """Two 16:9 sources of a layout and one of it letterboxed."""
    return folder.sources(
        {"alpha one.mp4": "a", "alpha two.mp4": "a", "alpha boxed.mp4": "a"},
        pictures={"alpha boxed.mp4": LB},
    )


def test_a_letterboxed_source_never_groups_with_16_9_ones(folder, caplog) -> None:
    """The same layout on another picture is a misfit with a key of its own; the message says
    why (its score is 0, which says nothing)."""
    srcs = _mixed(folder)
    with caplog.at_level("INFO"):
        folder.run(srcs)
    assert _keys(folder.project) == {
        "alpha one.mp4": "neon-drift",
        "alpha two.mp4": "neon-drift",
        "alpha boxed.mp4": "alpha-boxed",
    }
    assert (
        "alpha boxed.mp4 does not fit the HUD preset 'neon-drift' "
        "(its picture differs from the preset's (size or place in the frame)); "
        "discovering it as 'alpha-boxed'"
    ) in caplog.messages
    assert not [m for m in caplog.messages if "score 0.00" in m]
    assert "picture" not in _preset_data("neon-drift")["discovery"]["fit_ref"]
    assert _preset_data("alpha-boxed")["discovery"]["fit_ref"]["picture"] == LB.key()


def test_a_misfit_for_its_picture_is_kept_by_a_later_project_and_checked_again_by_force(
    folder, tmp_path, caplog
) -> None:
    """The recorded decision is read, nothing is discovered or written; ``--force``
    checks the source again."""
    srcs = _mixed(folder)
    folder.run(srcs)
    assert _keys(folder.project)["alpha boxed.mp4"] == "alpha-boxed"
    before = {p: (p, _preset_data(p[:-5])) for p in _presets()}
    _later(folder, tmp_path)
    assert folder.run(srcs) == {}
    assert folder.fake.runs == [] and folder.fake.sampled == []
    assert _keys(folder.project)["alpha boxed.mp4"] == "alpha-boxed"
    assert {p: (p, _preset_data(p[:-5])) for p in _presets()} == before
    assert _record(srcs[2].path) == {"version": 1, "key": "alpha-boxed", "how": "misfit"}

    _later(folder, tmp_path, "forced")
    with caplog.at_level("INFO"):
        folder.run(srcs, force=True)
    assert folder.fake.runs  # checked again: discovered
    assert any("alpha boxed.mp4 does not fit the HUD preset" in m for m in caplog.messages)
    assert _keys(folder.project)["alpha boxed.mp4"] != "neon-drift"  # a key of its own
    assert _keys(folder.project)["alpha one.mp4"] == "neon-drift"


# an old preset: a fit_ref made from reference cells (no ``picture``) of 4:3 footage


def _old_style(folder) -> tuple[list, dict, dict]:
    """A project that discovered ``neon-drift`` from two 4:3 sources, whose preset (and proposal)
    then get the ``fit_ref`` an earlier version made: the records' boxes in reference cells,
    without ``picture``. Returns the sources, the new-style ref and the old one."""
    from cutpoint import cache, paths  # noqa: PLC0415

    names = {"alpha one.mp4": "a", "alpha two.mp4": "a"}
    srcs = folder.sources(names, pictures=dict.fromkeys(names, P43))
    folder.run(srcs)
    new = _preset_data()["discovery"]["fit_ref"]
    assert new["picture"] == P43.key()
    recs = [r for s in srcs for r in folder.fake.records(s, 12 if s is srcs[0] else 8)]
    old = profile(recs, MIN_SCORE).ref()  # untagged: in reference cells
    assert "picture" not in old and old["grid"] != new["grid"]
    for target in (
        paths.presets_dir() / "neon-drift.json",
        folder.project / "discovery" / "neon-drift" / "proposal.json",
    ):
        data = json.loads(target.read_text(encoding="utf-8"))
        data["discovery"]["fit_ref"] = old
        cache.save_json(target, data)
    return srcs, new, old


def _more(folder, extra: dict[str, str] | None = None) -> list:
    """The two sources of :func:`_old_style` and a new 4:3 one of the layout (and ``extra``)."""
    names = {"alpha one.mp4": "a", "alpha two.mp4": "a", "alpha three.mp4": "a"} | (extra or {})
    return folder.sources(names, pictures=dict.fromkeys(names, P43))


def test_an_old_fit_ref_is_made_again_once_from_the_discovery_records(folder, caplog) -> None:
    _, new, old = _old_style(folder)
    unchanged = _preset_data()
    presets = _presets()
    srcs = _more(folder)
    with caplog.at_level("INFO"):
        folder.run(srcs)
    got = _preset_data()
    assert got["discovery"]["fit_ref"] == new  # with the picture
    got["discovery"]["fit_ref"] = old
    assert got == unchanged  # its regions and every other key as they were
    assert _presets() == presets  # no preset of another key
    assert folder.fake.runs == []
    assert _keys(folder.project)["alpha three.mp4"] == "neon-drift"
    assert not [m for m in caplog.messages if "does not fit" in m]
    refreshed = [m for m in caplog.messages if "Added the HUD fit check" in m]
    assert len(refreshed) == 1

    # a source a later project adds is checked against it, and it is not made again
    caplog.clear()
    after = _preset_data()
    names = {"alpha four.mp4": "a"}
    folder.run(_more(folder, names))
    assert _preset_data() == after
    assert not [m for m in caplog.messages if "Added the HUD fit check" in m]
    assert _keys(folder.project)["alpha four.mp4"] == "neon-drift"


def test_an_old_fit_ref_without_records_is_compared_in_reference_cells(folder, caplog) -> None:
    """No discovery records to make it from: it decides as before, so a source of the footage
    it was made on is no misfit for its picture, and nothing is written."""
    from cutpoint import cache, paths  # noqa: PLC0415

    srcs, _, old = _old_style(folder)
    cache.save_json(
        paths.presets_dir() / "neon-drift.json",
        _preset_data() | {"discovery": {"fit_ref": old}},
    )
    shutil.rmtree(folder.project / "discovery")
    before = (paths.presets_dir() / "neon-drift.json").read_bytes()
    with caplog.at_level("INFO"):
        folder.run(_more(folder))
    assert (paths.presets_dir() / "neon-drift.json").read_bytes() == before
    assert _presets() == ["neon-drift.json"]
    assert _keys(folder.project)["alpha three.mp4"] == "neon-drift"
    assert not [m for m in caplog.messages if "does not fit" in m]
    assert folder.fake.sampled == ["alpha three.mp4"]
    assert srcs  # decided by the first project


def test_a_preset_of_16_9_footage_is_never_treated_as_an_old_one(folder, caplog) -> None:
    """Its ``source_resolution`` says 16:9: a fit_ref without ``picture`` is 16:9's, so a 4:3
    source is a misfit for its picture and the preset is not touched."""
    from cutpoint import cache, paths  # noqa: PLC0415

    _old_style(folder)
    target = paths.presets_dir() / "neon-drift.json"
    data = _preset_data()
    data["discovery"]["source_resolution"] = [1920, 1080]
    cache.save_json(target, data)
    before = target.read_bytes()
    with caplog.at_level("INFO"):
        folder.run(_more(folder))
    assert target.read_bytes() == before
    assert _keys(folder.project)["alpha three.mp4"] == "alpha-three"
    assert (
        "alpha three.mp4 does not fit the HUD preset 'neon-drift' "
        "(its picture differs from the preset's (size or place in the frame)); "
        "discovering it as 'alpha-three'"
    ) in caplog.messages


# --------------------------------------------------------------------------- review fixes (#1591)


def _no_misfit(caplog) -> bool:
    return not [m for m in caplog.messages if "does not fit" in m]


def test_a_forced_run_with_a_boxed_source_of_little_evidence_keeps_the_16_9_preset(
    folder, tmp_path, caplog, monkeypatch
) -> None:
    """``--force`` over a 16:9 preset: the letterboxed source has too few frames to compare, yet
    its picture is another one, so it is a misfit and its frames make no part of the new
    ``fit_ref``. A later 16:9 project keeps the preset: no misfit, no new preset."""
    folder.run(folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a"}))
    names = {"alpha boxed.mp4": "a", "alpha one.mp4": "a", "alpha two.mp4": "a"}
    srcs = folder.sources(names, pictures={"alpha boxed.mp4": LB})
    folder.fake.frames["alpha boxed.mp4"] = 2
    sample = folder.fake.sample_frames
    monkeypatch.setattr(
        game_fit,
        "sample_frames",
        lambda s, *a, **k: (
            [] if all(x.name == "alpha boxed.mp4" for x in s) else sample(s, *a, **k)
        ),
    )
    _later(folder, tmp_path, "forced")
    with caplog.at_level("INFO"):
        folder.run(srcs, force=True)
    assert _keys(folder.project) == {
        "alpha boxed.mp4": "alpha-boxed",
        "alpha one.mp4": "neon-drift",
        "alpha two.mp4": "neon-drift",
    }
    assert any(
        "alpha boxed.mp4 does not fit the HUD preset 'neon-drift'" in m for m in caplog.messages
    )
    ref = _preset_data()["discovery"]["fit_ref"]
    assert "picture" not in ref  # 16:9's
    assert ref["frames"] == 16 and ref["boxes"] == 48  # the two 16:9 sources only
    presets = _presets()
    assert presets == ["alpha-boxed.json", "neon-drift.json"]
    kept = _preset_data()

    _later(folder, tmp_path, "third")
    caplog.clear()
    later = folder.sources({"alpha one.mp4": "a", "alpha three.mp4": "a"})
    with caplog.at_level("INFO"):
        folder.run(later)
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift", "alpha three.mp4": "neon-drift"}
    assert _no_misfit(caplog)
    assert _presets() == presets
    assert _preset_data() == kept


def _hinted(folder, *, old: bool) -> list:
    """``neon-drift`` with a match hint for ``alpha boxed.mp4`` (a source the check does not
    test: it is the game by hint) that shows a letterboxed picture and has the most frames,
    plus two 16:9 sources of the layout. ``old``: the preset has no ``fit_ref`` (an earlier
    version's), so a forced run checks the sources against each other."""
    from cutpoint import cache, paths  # noqa: PLC0415

    folder.run(folder.sources({"alpha one.mp4": "a", "alpha two.mp4": "a"}))
    target = paths.presets_dir() / "neon-drift.json"
    data = _preset_data() | {"match": ["boxed"]}
    if old:
        data["discovery"].pop("fit_ref")
    cache.save_json(target, data)
    names = {"alpha boxed.mp4": "a", "alpha one.mp4": "a", "alpha two.mp4": "a"}
    return folder.sources(names, pictures={"alpha boxed.mp4": LB})


@pytest.mark.parametrize("old", [False, True], ids=["refit-against-the-grid", "split-by-run"])
def test_a_forced_fit_ref_pools_the_sources_of_one_picture_only(folder, tmp_path, old) -> None:
    """A source the check does not test (a match hint) with the most frames and another picture
    adds nothing to the new ``fit_ref``: it keeps no picture and counts the 16:9 frames only."""
    srcs = _hinted(folder, old=old)
    _later(folder, tmp_path, "forced")
    folder.run(srcs, force=True)
    ref = _preset_data()["discovery"]["fit_ref"]
    assert "picture" not in ref
    assert ref["frames"] == 16 and ref["boxes"] == 48
    assert _presets() == ["neon-drift.json"]
    assert _keys(folder.project) == {"alpha one.mp4": "neon-drift", "alpha two.mp4": "neon-drift"}


def test_a_forced_run_in_a_new_project_keeps_the_misfits_earlier_key(
    folder, tmp_path, caplog
) -> None:
    """The footage record says misfit with key ``alpha-boxed``: forced in a new project (no
    decision of its own), the source keeps that key instead of a hashed one, and no new preset
    file appears."""
    srcs = _mixed(folder)
    folder.run(srcs)
    assert _record(srcs[2].path) == {"version": 1, "key": "alpha-boxed", "how": "misfit"}
    presets = _presets()
    _later(folder, tmp_path, "forced")
    with caplog.at_level("INFO"):
        folder.run(srcs, force=True)
    assert _keys(folder.project)["alpha boxed.mp4"] == "alpha-boxed"
    assert _presets() == presets == ["alpha-boxed.json", "neon-drift.json"]
    assert any("discovering it as 'alpha-boxed'" in m for m in caplog.messages)


def test_a_fit_record_is_not_the_misfits_own_key(folder, tmp_path) -> None:
    """A record of how ``fit`` names the shared key of a game, never the source's own: a forced
    misfit does not take over another source's preset by it."""
    _install("alpha-boxed", ref=profile(_frames("b", 8), MIN_SCORE).ref())
    srcs = _mixed(folder)
    _write_record(srcs[2].path, key="alpha-boxed", how="fit")
    other = _preset_data("alpha-boxed")
    folder.run(srcs, force=True)
    key = _keys(folder.project)["alpha boxed.mp4"]
    assert key != "alpha-boxed" and key.startswith("neon-drift-")  # hashed: that name is taken
    assert _preset_data("alpha-boxed") == other


# what is damaged: the ref_v of one record, a saved frame, an ocr.jsonl line, a source of the
# records left out of the run, the proposal's fit_ref
OLD_STYLE_KEEPS = [
    "record-version",
    "saved-frame",
    "record-line",
    "source-left-out",
    "proposal-ref",
]


def _break_records(folder, how: str, srcs: list) -> list:
    """Damage what an old ``fit_ref`` would be made again from; returns the sources to run."""
    base = folder.project / "discovery" / "neon-drift"
    lines = (base / "ocr.jsonl").read_text(encoding="utf-8").splitlines()
    if how == "record-version":
        rec = json.loads(lines[0]) | {"ref_v": REF_VERSION + 1}
        lines[0] = json.dumps(rec)
    elif how == "saved-frame":
        next((base / "frames").glob("*.jpg")).unlink()
    elif how == "record-line":
        del lines[0]
    elif how == "proposal-ref":
        from cutpoint import cache  # noqa: PLC0415

        prop = json.loads((base / "proposal.json").read_text(encoding="utf-8"))
        prop["discovery"]["fit_ref"]["frames"] += 1
        cache.save_json(base / "proposal.json", prop)
    (base / "ocr.jsonl").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    if how == "source-left-out":
        return [s for s in srcs if s.name != "alpha two.mp4"]
    return srcs


@pytest.mark.parametrize("how", OLD_STYLE_KEEPS)
def test_an_old_fit_ref_is_not_made_again_from_records_that_changed(folder, caplog, how) -> None:
    """Any doubt about the records the old ref was made from leaves the preset byte for byte
    as it is; its sources are then compared in reference cells, so none is a misfit."""
    from cutpoint import paths  # noqa: PLC0415

    srcs, _, _ = _old_style(folder)
    target = paths.presets_dir() / "neon-drift.json"
    before = target.read_bytes()
    run = _break_records(folder, how, _more(folder))
    with caplog.at_level("INFO"):
        folder.run(run)
    assert target.read_bytes() == before
    assert _presets() == ["neon-drift.json"]
    assert _no_misfit(caplog)
    assert not [m for m in caplog.messages if "Added the HUD fit check" in m]
    assert _keys(folder.project)["alpha three.mp4"] == "neon-drift"
    assert srcs


@pytest.mark.parametrize(
    "resolution", ["missing", "text", [1920], [0, 1080], [1920.0, 1080.0], [True, 1080]]
)
def test_a_preset_without_a_readable_source_resolution_counts_as_an_old_one(
    folder, caplog, resolution
) -> None:
    """Its ``fit_ref`` without a picture is made again from the records like a 4:3
    preset's, so a 4:3 source of the footage is no misfit for its picture."""
    from cutpoint import cache, paths  # noqa: PLC0415

    _, new, _ = _old_style(folder)
    target = paths.presets_dir() / "neon-drift.json"
    data = _preset_data()
    if resolution == "missing":
        data["discovery"].pop("source_resolution")
    else:
        data["discovery"]["source_resolution"] = resolution
    cache.save_json(target, data)
    with caplog.at_level("INFO"):
        folder.run(_more(folder))
    assert _preset_data()["discovery"]["fit_ref"] == new
    assert _keys(folder.project)["alpha three.mp4"] == "neon-drift"
    assert _no_misfit(caplog)
    assert len([m for m in caplog.messages if "Added the HUD fit check" in m]) == 1


@pytest.mark.parametrize("resolution", ["missing", "text", [1920]])
def test_an_old_preset_without_a_source_resolution_or_records_makes_no_picture_misfit(
    folder, caplog, resolution
) -> None:
    from cutpoint import cache, paths  # noqa: PLC0415

    _, _, old = _old_style(folder)
    disc = {"fit_ref": old} | ({} if resolution == "missing" else {"source_resolution": resolution})
    target = paths.presets_dir() / "neon-drift.json"
    cache.save_json(target, _preset_data() | {"discovery": disc})
    shutil.rmtree(folder.project / "discovery")
    before = target.read_bytes()
    with caplog.at_level("INFO"):
        folder.run(_more(folder))
    assert target.read_bytes() == before
    assert _keys(folder.project)["alpha three.mp4"] == "neon-drift"
    assert _no_misfit(caplog)
