"""Contact sheets for checking the visual layer by eye (``cutpoint events --sheets``).

Writes JPEG grids to ``<project>/visual_check/``:

* ``beauty_top.jpg``: highest beauty-shot scores (one per 20 s of a source)
* ``friends_top.jpg``: highest friends scores, with person boxes (green =
  counted, red = dropped as the wearer's own body / gear)
* ``lift_people.jpg``: lift and stopped footage with detections, to check
  that the wearer's boots and gear do not count as friends
* ``beauty_bottom.jpg``: lowest beauty scores (boots, lift bar, phone, dark)
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from cutpoint import cache
from cutpoint.errors import FFmpegError
from cutpoint.events.common import SourceGuard
from cutpoint.ffmpeg_utils import grab_images

logger = logging.getLogger(__name__)


def grab(path: Path, t: float, width: int = 480) -> np.ndarray | None:
    """One BGR frame at ``t`` (fast seek), scaled to ``width``."""
    import cv2  # noqa: PLC0415

    try:  # seek rounded to 0.01 s, as the sheets have always been cut
        png = grab_images(path, round(max(0.0, t), 2), width=width, fmt="png")[0]
    except FFmpegError:
        return None
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)


def contact_sheet(
    items: list[dict[str, Any]],
    out: Path,
    cols: int = 4,
    width: int = 480,
    title: str | None = None,
    save: Callable[[Path, bytes], None] | None = None,
) -> Path | None:
    """Tile frames with captions and optional boxes into one JPEG.

    Args:
        items: ``{"path", "t", "caption", "boxes": [(x1, y1, x2, y2, kept), ...]}``
            with box coordinates normalised to 0-1. ``"frame"`` (a BGR image of the tile's
            size, ``width`` is then not used; drawn on) replaces ``path`` and ``t``: the frame is
            already decoded. ``"highlight"`` (a BGR colour) fills the caption band, black
            without it.
        out: Output JPEG (written like every file of a held folder, see
            :func:`cutpoint.cache.save_bytes`).
        cols: Tiles per row.
        width: Tile width (px).
        title: A line of text on a black strip above the grid (None: no strip).
        save: Writes the JPEG bytes to ``out`` (None: the default above); ``360 qa`` passes
            one that records the sheet (:func:`cutpoint.written.save_recorded`).
    """
    import cv2  # noqa: PLC0415

    tiles = []
    for it in items:
        img = it["frame"] if "frame" in it else grab(Path(it["path"]), it["t"], width)
        if img is None:
            continue
        h, w = img.shape[:2]
        for x1, y1, x2, y2, kept in it.get("boxes", []):
            cv2.rectangle(
                img,
                (int(x1 * w), int(y1 * h)),
                (int(x2 * w), int(y2 * h)),
                (0, 220, 0) if kept else (0, 0, 255),
                2,
            )
        cv2.rectangle(img, (0, h - 22), (w, h), it.get("highlight") or (0, 0, 0), -1)
        cv2.putText(
            img,
            it["caption"][:70],
            (4, h - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(img)
    if not tiles:
        return None
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    blank = np.zeros_like(tiles[0])
    while len(tiles) % cols:
        tiles.append(blank)
    grid = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    if title is not None:
        strip = np.zeros((26, grid.shape[1], 3), np.uint8)
        cv2.putText(
            strip,
            title[:150],
            (6, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        grid = np.vstack([strip, grid])
    # the bytes cv2.imwrite gives, written atomically (held back while `analyze` runs)
    ok, buf = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if ok:
        if save is None:
            cache.save_bytes(out, buf.tobytes(), parents=True)
        else:
            save(out, buf.tobytes())
    return out


def _spread_top(
    cands: list[tuple[float, str, float, Any]], n: int, gap_s: float = 20.0, reverse: bool = True
) -> list[tuple[float, str, float, Any]]:
    """Best ``n`` candidates ``(score, source, t, extra)``, at least ``gap_s`` apart per source."""
    out: list[tuple[float, str, float, Any]] = []
    for c in sorted(cands, key=lambda c: c[0], reverse=reverse):
        if all(c[1] != o[1] or abs(c[2] - o[2]) >= gap_s for o in out):
            out.append(c)
        if len(out) >= n:
            break
    return out


_Frame = tuple[float, str, float, Any]  # (score, source, t, extra)
_Boxes = dict[tuple[str, int], list[tuple[float, ...]]]  # (source, frame index): person boxes


def _source_frames(s: Any) -> tuple[list[_Frame], list[_Frame], list[_Frame], _Boxes] | None:
    """One source's beauty, friends and lift frames and its person boxes per frame, for
    :func:`write_visual_sheets`; None when its visual layer has not run."""
    from cutpoint.events import visual as V  # noqa: PLC0415
    from cutpoint.telemetry import extract  # noqa: PLC0415

    rules = V.PeopleRules()
    beauty: list[_Frame] = []
    friends: list[_Frame] = []
    lift: list[_Frame] = []
    boxes_of: _Boxes = {}
    d = V.load_visual(s)
    if d is None:
        return None
    sc = V.frame_scores(d)
    fr = V.friends_score(sc)
    try:
        tel = extract(s.path, s.duration)
    except Exception as err:  # noqa: BLE001 - unreadable telemetry: no lift or stop masking
        SourceGuard(
            "contact sheets",
            message="{name}: telemetry not read ({err}); its frames are not masked",
            debug_what="telemetry",
            log=logger,
        ).skip(err, s.name, s.path)
        tel = None
    masked = np.zeros(len(d.t), bool)
    if tel is not None:
        g = tel.grid
        idx = np.clip((d.t / 0.1).astype(int), 0, tel.n - 1)
        masked = (g["lift_mask"][idx] > 0) | (g["still_mask"][idx] > 0)
    is_self = V.self_boxes(d, rules)
    for row, me in zip(d.det, is_self, strict=True):
        fi, lab, score, x1, y1, x2, y2 = row
        if int(lab) != V.COCO_PERSON or score < rules.min_score:
            continue
        kept = not me and y2 - y1 >= rules.min_height
        boxes_of.setdefault((str(s.path), int(fi)), []).append((x1, y1, x2, y2, kept))
    beauty_all = V.beauty_score(sc)
    for i, t in enumerate(d.t):
        extra = (i, sc["beauty_zs"][i], sc["aesthetic"][i], fr[i], int(sc["count"][i]))
        beauty.append((float(beauty_all[i]), str(s.path), float(t), extra))
        friends.append((float(fr[i]), str(s.path), float(t), extra))
        if masked[i] and boxes_of.get((str(s.path), i)):
            lift.append((float(np.random.default_rng(i).random()), str(s.path), float(t), extra))
    return beauty, friends, lift, boxes_of


def write_visual_sheets(project: Path, sources: list[Any], n: int = 24) -> list[Path]:
    """Write the contact sheets for a project's sources (visual layer must have run).

    A source whose visual data fails to read is left out of the sheets (a WARNING and a
    ``step_failed`` warning name it); when every source with visual data fails, the last
    error is raised. A source whose telemetry fails to read stays, unmasked (same warnings). An out-of-memory error stops the run
    (:class:`~cutpoint.errors.LowMemoryError`).
    """
    beauty: list[_Frame] = []
    friends: list[_Frame] = []
    lift: list[_Frame] = []
    boxes_of: _Boxes = {}
    guard = SourceGuard(
        "contact sheets",
        oom_what="the contact sheets",
        debug_what="contact sheet frames",
        log=logger,
    )
    done = 0
    for s in sources:
        try:
            got = _source_frames(s)
        except Exception as err:  # noqa: BLE001 - one unreadable source, logged
            guard.skip(err, s.name, s.path)
            continue
        if got is None:
            continue
        done += 1
        beauty += got[0]
        friends += got[1]
        lift += got[2]
        boxes_of.update(got[3])
    # not one bad file: the step failed (a source without visual data counts for neither)
    guard.raise_if_all_failed(len(guard.failed) + done)
    out_dir = project / "visual_check"
    written = []

    def items(sel: list[tuple[float, str, float, Any]], what: str) -> list[dict[str, Any]]:
        res = []
        for score, path, t, (i, bz, ae, f, cnt) in sel:
            res.append(
                {
                    "path": _io(path),
                    "t": t,
                    "caption": f"{Path(path).stem} {t:.0f}s {what} {score:.2f} "
                    f"zs {bz:.2f} aes {ae:.1f} fr {f:.2f} n{cnt}",
                    "boxes": boxes_of.get((path, i), []),
                }
            )
        return res

    for name, sel, what in (
        ("beauty_top", _spread_top(beauty, n), "beauty"),
        ("beauty_bottom", _spread_top(beauty, n // 2, reverse=False), "beauty"),
        ("friends_top", _spread_top(friends, n), "friends"),
        ("lift_people", _spread_top(lift, n), "lift"),
    ):
        p = contact_sheet(items(sel, what), out_dir / f"{name}.jpg")
        if p:
            written.append(p)
            logger.info("Wrote %s", p)
    return written


def _io(path: str) -> str:
    from cutpoint.config import remap_source  # noqa: PLC0415

    return str(remap_source(path))
