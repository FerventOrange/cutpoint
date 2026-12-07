"""HUD fit check (#822): does a source's HUD text land where a preset's game shows it?

The game key of a source is first guessed from its folder or recorder file name
(:func:`cutpoint.events.regions.first_guess`), so games recorded into one folder share
a guess. Once a preset exists for the guess (found, or discovered in this run), each
source whose key was guessed is checked against it; one whose text lands elsewhere gets
a key and a discovery of its own (:func:`cutpoint.events.pipeline._discover`).

Only text along the screen edges counts (a HUD hugs them, the game view fills the
centre): OCR boxes of at least the discovery's minimum score with two letters or digits,
centred in the outer cells of discovery's coarse 8 x 6 menu grid and outside the big-text
region (:func:`edge_boxes`). The signal is a grid of :data:`GRID_W` x :data:`GRID_H` cells
over the reference frame: per cell, the share of gameplay frames with an edge box centred
in it (:meth:`Profile.grid`). The preset's regions play no part.

A frame that is not 16:9 can show a smaller picture between black bars of its own (``picture``
of its OCR record, :mod:`cutpoint.events.picture`): its boxes count as if that picture filled
the reference (:func:`_centre`), on its menu grid too, so a letterboxed HUD lands in the same
edge cells as on 16:9 footage (#1591). 16:9 frames are counted as they are. A profile and the
``fit_ref`` made from it keep the picture most of their frames show (``picture``, none for
16:9). The preset's regions are reference px of the picture it was discovered on, so a source
on another picture (an edge more than 1% of the reference away, :func:`same_picture`) does not
fit it, nor the sources of another picture in one run (:func:`split_group`), whatever the
grids: it gets a key and a discovery of its own.

A source fits a reference when the cosine of the two grids is at least :data:`TAU_GRID`.
The reference is the other sources of the same discovery run (:func:`split_group`) or the
preset's ``discovery.fit_ref``, which discovery writes (:meth:`Profile.ref`). A preset
without a grid ``fit_ref`` (none, or the per-region one of an earlier version) decides
nothing: its sources keep the guess until a discovery writes one (:func:`against_ref`).
Too little evidence (fewer than :data:`MIN_FRAMES` gameplay frames or :data:`MIN_BOXES`
edge boxes) decides nothing either: the guess stays, unless the source's frames show another
picture (that decides first, whatever the evidence).

No game names and no game-specific parsing: only positions of text boxes.
"""

from __future__ import annotations

import contextlib
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

from cutpoint.events.discover import (
    MENU_CELL_H,
    MENU_CELL_W,
    REF_H,
    REF_W,
    DiscoverParams,
    _ocr_frames,
    _picture,
    plan_bursts,
)
from cutpoint.events.picture import FULL, Picture
from cutpoint.events.regions import Region, bigtext_region

# the edge-cell grid of the signal (columns, rows over REF_W x REF_H)
GRID_W, GRID_H = 16, 12
# A source fits when cos(grid, reference grid) >= TAU_GRID. Provisional: on 9 sources of 5
# games, same-game pairs scored 0.62-0.99 and cross-game pairs at most 0.51.
TAU_GRID = 0.57
# evidence: fewer gameplay frames or edge boxes than these decide nothing
MIN_FRAMES = 4
MIN_BOXES = 15
# a source with fewer gameplay frames than TOP_UP_FRAMES in the run's discovery gets
# SAMPLE_BURSTS bursts of its own (DiscoverParams.burst_frames frames each)
TOP_UP_FRAMES = 8
SAMPLE_BURSTS = 2
# two pictures are one when each edge is at most 1% of the reference's width (x) or height (y)
# from the other's: 19 and 11 px (#1591)
PICTURE_TOL_X = round(REF_W / 100)
PICTURE_TOL_Y = round(REF_H / 100)


def same_picture(a: Picture, b: Picture) -> bool:
    """Whether pictures ``a`` and ``b`` are one: each edge within :data:`PICTURE_TOL_X` or
    :data:`PICTURE_TOL_Y` reference px."""
    return (
        abs(a.x - b.x) <= PICTURE_TOL_X
        and abs(a.x + a.w - b.x - b.w) <= PICTURE_TOL_X
        and abs(a.y - b.y) <= PICTURE_TOL_Y
        and abs(a.y + a.h - b.y - b.h) <= PICTURE_TOL_Y
    )


def _centre(b: dict[str, Any], pic: Picture = FULL) -> tuple[float, float]:
    """A box's centre in the reference as if its frame's picture ``pic`` filled it; on
    :data:`~cutpoint.events.picture.FULL` (16:9) as it is."""
    cx, cy = (b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2
    if pic == FULL:
        return cx, cy
    return (cx - pic.x) * REF_W / pic.w, (cy - pic.y) * REF_H / pic.h


def _inside(b: dict[str, Any], r: Region, pic: Picture = FULL) -> bool:
    cx, cy = _centre(b, pic)
    return r.x <= cx <= r.x + r.w and r.y <= cy <= r.y + r.h


def edge_boxes(frame: dict[str, Any], min_score: float) -> list[dict[str, Any]]:
    """The boxes of an OCR record that count: score at least ``min_score``, two letters
    or digits, centred in an outer cell of the 8 x 6 menu grid and not in the big-text
    region (both of the frame's picture, :func:`_centre`)."""
    big = bigtext_region()
    pic = _picture(frame)
    out = []
    for b in frame.get("boxes", []):
        if float(b.get("score", 0)) < min_score:
            continue
        if sum(c.isalnum() for c in str(b.get("text", ""))) < 2:
            continue
        cx, cy = _centre(b, pic)
        if pic != FULL and not (0 <= cx < REF_W and 0 <= cy < REF_H):
            continue  # in the bars, outside the picture (captions of a vertical recording)
        gx = int(cx // MENU_CELL_W)
        gy = int(cy // MENU_CELL_H)
        if 1 <= gx <= 6 and 1 <= gy <= 4:
            continue
        if not _inside(b, big, pic):
            out.append(b)
    return out


def _cell(b: dict[str, Any], pic: Picture = FULL) -> str | None:
    """The grid cell (``"x,y"``) of a box's centre on its frame's picture ``pic``
    (:func:`_centre`); None outside it."""
    cx, cy = _centre(b, pic)
    if not (0 <= cx < REF_W and 0 <= cy < REF_H):
        return None
    return f"{int(cx * GRID_W / REF_W)},{int(cy * GRID_H / REF_H)}"


@dataclass(frozen=True)
class Profile:
    """Counts of one or more sources' gameplay frames over the edge-cell grid.

    Attributes:
        frames: Gameplay frames.
        boxes: Edge boxes (:func:`edge_boxes`).
        seen: Per grid cell (``"x,y"``): frames with an edge box centred in it (cells
            with one only).
        picture: The picture most of the frames show (its key), None for 16:9 (FULL); a
            sum keeps that of the side with more frames (callers sum one picture only).
    """

    frames: int = 0
    boxes: int = 0
    seen: tuple[tuple[str, int], ...] = ()
    picture: tuple[int, ...] | None = None

    def __add__(self, other: Profile) -> Profile:
        seen = dict(self.seen)
        for cell, n in other.seen:
            seen[cell] = seen.get(cell, 0) + n
        return Profile(
            self.frames + other.frames,
            self.boxes + other.boxes,
            tuple(seen.items()),
            self.picture if self.frames >= other.frames else other.picture,
        )

    @property
    def pic(self) -> Picture:
        """The :class:`~cutpoint.events.picture.Picture` of ``picture``."""
        return Picture.from_key(self.picture)

    def grid(self) -> dict[str, float]:
        """Per cell, the share of gameplay frames with an edge box in it."""
        return {cell: n / self.frames if self.frames else 0.0 for cell, n in self.seen}

    def enough(self) -> bool:
        """Whether the counts can decide anything."""
        return bool(self.seen) and self.frames >= MIN_FRAMES and self.boxes >= MIN_BOXES

    def ref(self) -> dict[str, Any]:
        """The ``discovery.fit_ref`` of a preset made from these frames (``picture`` only
        when it is not 16:9's)."""
        return {
            "cells": [GRID_W, GRID_H],
            "grid": {cell: round(v, 3) for cell, v in sorted(self.grid().items())},
            "frames": self.frames,
            "boxes": self.boxes,
        } | ({"picture": list(self.picture)} if self.picture is not None else {})


def profile(frames: Iterable[dict[str, Any]], min_score: float) -> Profile:
    """The :class:`Profile` of gameplay ``frames`` (OCR records); each cell counts once
    per frame, its boxes on the frame's picture (:func:`_centre`)."""
    n = boxes = 0
    seen: dict[str, int] = {}
    pics: Counter[Picture] = Counter()
    for f in frames:
        n += 1
        pic = _picture(f)
        pics[pic] += 1
        hit: set[str] = set()
        for b in edge_boxes(f, min_score):
            boxes += 1
            cell = _cell(b, pic)
            if cell is not None:
                hit.add(cell)
        for cell in hit:
            seen[cell] = seen.get(cell, 0) + 1
    common = pics.most_common(1)[0][0] if pics else FULL
    return Profile(n, boxes, tuple(seen.items()), None if common == FULL else tuple(common.key()))


def cosine(a: dict[str, float], b: dict[str, float]) -> float | None:
    """Cosine of two grids over the union of their cells; None when either is all zero."""
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return None
    return sum(a.get(k, 0.0) * v for k, v in b.items()) / (na * nb)


@dataclass(frozen=True)
class Fit:
    """A conclusive fit test: ``ok`` and the numbers it was decided on. ``score`` is the
    grid cosine; ``ref`` is ``run`` (other sources of this run) or ``preset``.
    ``other_picture``: a misfit for its picture (:func:`same_picture`), ``score`` 0."""

    ok: bool
    score: float
    frames: int
    ref: str
    other_picture: bool = False

    def record(self) -> dict[str, Any]:
        """The ``fit`` of a ``game_keys.json`` entry."""
        return {"score": round(self.score, 3), "frames": self.frames, "ref": self.ref}


def _relative(p: Profile, grid: dict[str, float], ref: str) -> Fit | None:
    cos = cosine(p.grid(), grid)
    if cos is None:
        return None
    return Fit(cos >= TAU_GRID, cos, p.frames, ref)


def valid_ref(ref: Any) -> TypeGuard[dict[str, Any]]:
    """Whether ``ref`` is a usable ``discovery.fit_ref``: a grid of this signal (not the
    per-region ``occ`` of an earlier version, nor one of other cells), each value a share
    from 0 to 1 (NaN is not), and a ``picture``, when it has one, of four whole numbers with a
    width and height (none: 16:9, or a ref made before #1591)."""
    if not isinstance(ref, dict) or ref.get("cells") != [GRID_W, GRID_H]:
        return False
    if "picture" in ref and not _valid_picture(ref["picture"]):
        return False
    grid = ref.get("grid")
    return isinstance(grid, dict) and all(
        _valid_cell(k) and isinstance(v, int | float) and not isinstance(v, bool) and 0 <= v <= 1
        for k, v in grid.items()
    )


def _valid_picture(key: Any) -> bool:
    """Whether ``key`` is a picture's key (:meth:`~cutpoint.events.picture.Picture.key`)."""
    return (
        isinstance(key, list)
        and len(key) == 4
        and all(isinstance(v, int) and not isinstance(v, bool) for v in key)
        and key[2] > 0
        and key[3] > 0
    )


def ref_picture(ref: dict[str, Any]) -> Picture:
    """The picture of a valid ``fit_ref`` (:func:`valid_ref`): FULL without ``picture``."""
    return Picture.from_key(ref.get("picture"))


def _valid_cell(key: Any) -> bool:
    """Whether ``key`` names a cell of the grid (``"x,y"``)."""
    m = re.fullmatch(r"([0-9]+),([0-9]+)", key) if isinstance(key, str) else None
    return m is not None and int(m[1]) < GRID_W and int(m[2]) < GRID_H


def against_ref(p: Profile, ref: Any) -> Fit | None:
    """Fit of a source's profile to a preset's ``fit_ref``; a misfit when the source's picture
    is not the ref's (:func:`same_picture`; a ref without one is 16:9's), also on too little
    evidence. None: too little evidence, or no grid ``fit_ref`` (missing, or of an earlier
    version) to compare with."""
    if not valid_ref(ref):
        return None
    # the picture decides before the evidence (#1591): the preset's regions do not match
    # another picture, however few frames show it
    if p.frames and not same_picture(p.pic, ref_picture(ref)):
        return Fit(False, 0.0, p.frames, "preset", other_picture=True)
    if not p.enough():
        return None
    return _relative(p, {k: float(v) for k, v in ref["grid"].items()}, "preset")


def against_run(p: Profile, other: Profile) -> Fit | None:
    """Fit of a source's profile to another profile of this run (``ref`` ``run``); a misfit
    when ``other`` has frames of another picture (:func:`same_picture`), also on too little
    evidence in ``p``. None: too little evidence in ``p``."""
    # the picture decides before the evidence (#1591): never one group over two pictures
    if p.frames and other.frames and not same_picture(p.pic, other.pic):
        return Fit(False, 0.0, p.frames, "run", other_picture=True)
    if not p.enough():
        return None
    return _relative(p, other.grid(), "run")


def split_group(
    profiles: dict[str, Profile], durations: dict[str, float], fixed: frozenset[str] = frozenset()
) -> dict[str, Fit | None]:
    """Which sources of one discovery run fit together: the largest group leads.

    A group grows from a seed (a source with enough evidence): its profile starts as the
    seed plus the ``fixed`` sources (decided before, never tested) of the seed's picture
    (:func:`same_picture`); the others, longest first, join when their picture is the seed's
    and their grid fits the group's, which then pools them too. Each source
    with enough evidence is tried as the seed; the group with the most gameplay frames in
    total wins, so the game most of the run shows keeps the key even when one source of
    another game is the longest. Ties: the group of more sources, then the seed with more
    gameplay frames, then the seed first in the order (longest, then path).

    Returns:
        Per source not in ``fixed``: its :class:`Fit` (``ref`` ``run``) against the
        winning group, or None when there is too little evidence (its own, or no source
        has enough); a source of too little evidence with frames of another picture than the
        winning group's is a misfit (``other_picture``, #1591).
    """
    order = sorted(profiles, key=lambda k: (-durations.get(k, 0.0), k))
    usable = [k for k in order if profiles[k].enough()]
    out: dict[str, Fit | None] = {k: None for k in order if k not in fixed}
    if not usable:
        return out

    def grow(seed: str) -> tuple[Profile, int, dict[str, Fit | None]]:
        """The group grown from ``seed``: its pooled profile, its sources, the fits."""
        group, members, fits = profiles[seed], 1, {}
        for k in fixed:
            if k != seed and k in profiles:
                if profiles[k].frames and not same_picture(profiles[k].pic, group.pic):
                    continue  # never one group over two pictures (#1591)
                group += profiles[k]
                members += 1
        if seed not in fixed:
            fits[seed] = against_run(profiles[seed], group)
        for k in order:
            if k == seed or k in fixed or not profiles[k].enough():
                continue
            fit = fits[k] = against_run(profiles[k], group)
            if fit is not None and fit.ok:
                group += profiles[k]
                members += 1
        return group, members, fits

    # every seed grows a group: n^2 grid comparisons, cheap for a folder's sources
    grown = [(i, seed, *grow(seed)) for i, seed in enumerate(usable)]
    best = max(grown, key=lambda g: (g[2].frames, g[3], profiles[g[1]].frames, -g[0]))
    out.update(best[4])
    # the picture decides before the evidence (#1591): a source with too few frames of another
    # picture than the winning group's does not fit it either
    for k in order:
        if k not in fixed and k not in best[4]:
            out[k] = against_run(profiles[k], best[2])
    return out


def sample_frames(
    sources: list[Any],
    out_dir: Path,
    params: DiscoverParams,
    make_engine: Callable[[], Any] | None = None,
) -> list[dict[str, Any]]:
    """OCR :data:`SAMPLE_BURSTS` bursts of each source into ``out_dir`` (``frames/`` and
    ``ocr.jsonl``, cached like discovery's); the OCR model loads only when a frame needs
    reading (``make_engine``: the run's, as for discovery). Folders left empty (nothing
    decoded) are removed, ``out_dir``'s parent too."""
    bursts = [b for s in sources for b in plan_bursts([s], SAMPLE_BURSTS)]
    if not bursts:
        return []
    got = _ocr_frames(
        bursts, params, out_dir / "frames", out_dir / "ocr.jsonl", make_engine=make_engine
    )
    for folder in (out_dir / "frames", out_dir, out_dir.parent):  # nothing read: no empty folders
        with contextlib.suppress(OSError):
            folder.rmdir()  # only when empty
    return got


__all__ = [
    "Fit",
    "Profile",
    "against_ref",
    "against_run",
    "cosine",
    "edge_boxes",
    "profile",
    "ref_picture",
    "same_picture",
    "sample_frames",
    "split_group",
]
