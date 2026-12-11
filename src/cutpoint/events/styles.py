"""Bands of one text style: the rows of a group of text cut where their style changes.

Discovery cuts a group of text whose rows change text height (stream chat over a battle log)
into one proposal per style (:func:`cutpoint.events.discover._style_split`, #787); the read
cuts a discovered feed region that reads like chat by text height or by how many different
lines its rows show (:meth:`cutpoint.events.ocr_read.OcrInterpretation._drop_chat`, #1532).
Both bin text boxes into rows of :func:`row_size`, keep the rows of :func:`kept_rows` and cut
them with :func:`style_bands`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

# the rows are cut where the median text height changes by STYLE_JUMP or more and holds for
# STYLE_MIN_ROWS rows; rows with fewer than STYLE_MIN_SHARE of the busiest row's boxes (or fewer
# than STYLE_MIN_BOXES) are noise
STYLE_ROW = 12  # reference pixels per row
# ...and on a picture smaller than 16:9's (scale below 1), a row is never narrower than the
# STYLE_ROW_LINE-th percentile of the smaller half of the group's box heights (one line of its
# smaller text, #1597, #1598):
# boxes are whole reference px, so a line's centre moves by a px or two between frames however
# small the picture; in 3.8 px rows (scale 0.32) one feed line spread over two rows, passed as a
# band of STYLE_MIN_ROWS of its own and cut a kill feed in two. Lines of the smaller text still
# fall in rows of their own (a line pitch is more than a line), so chat stays apart from a log.
STYLE_ROW_LINE = 25
STYLE_JUMP = 0.15
STYLE_MIN_ROWS = 2
STYLE_MIN_SHARE = 0.1
STYLE_MIN_BOXES = 3


def row_size(step: float, scale: float, heights: Sequence[float]) -> float:
    """The size of a row in reference px: ``step`` (:data:`STYLE_ROW` on the picture), and on
    a picture smaller than 16:9's (``scale`` below 1) at least the :data:`STYLE_ROW_LINE`-th
    percentile of the smaller half of the box ``heights``: when most of the group is tall
    banner text, the whole group's percentile would be the banner's height and merge a small
    log under it (#1598)."""
    if scale < 1 and heights:
        hs = sorted(heights)
        line = float(np.percentile(hs[: (len(hs) + 1) // 2], STYLE_ROW_LINE))
        step = max(step, line)
    return step


def kept_rows(boxes: Mapping[int, int]) -> list[int]:
    """The rows, top to bottom, of ``boxes`` (row -> its box count) that are no noise: at least
    :data:`STYLE_MIN_BOXES` boxes and :data:`STYLE_MIN_SHARE` of the busiest row's."""
    busiest = max(boxes.values(), default=0)
    return sorted(
        r for r, n in boxes.items() if n >= max(STYLE_MIN_BOXES, STYLE_MIN_SHARE * busiest)
    )


def differs(a: float, b: float) -> bool:
    """Whether text heights ``a`` and ``b`` are of two styles (:data:`STYLE_JUMP`)."""
    return abs(a - b) / max(a, b) >= STYLE_JUMP


def style_bands(
    keep: Sequence[int],
    height: Mapping[int, float],
    *,
    min_rows: int = STYLE_MIN_ROWS,
    rate: Mapping[int, float] | None = None,
    rate_cut: float = 0.0,
    open_end: bool = False,
) -> list[list[int]]:
    """The rows ``keep`` (top to bottom, at least one) in bands of one style, top to bottom.

    A new band starts where a row's median box height (``height``) differs from the band's by
    :data:`STYLE_JUMP` or more (:func:`differs`) and the next row agrees with it (a lone row is
    noise), or, with ``rate`` (per row a rate, such as distinct lines per hour), where the row's
    rate is on the other side of ``rate_cut`` than the band's median rate and the next row's is
    on its side; and only once the band has ``min_rows`` rows. With ``open_end`` the last row,
    which has no next row, agrees (a band of one row may end the rows). A last band shorter than
    ``min_rows`` rows joins the band before it.
    """
    bands: list[list[int]] = [[keep[0]]]
    for i, r in enumerate(keep[1:], 1):
        band = bands[-1]
        nxt = keep[i + 1] if i + 1 < len(keep) else None
        ref = float(np.median([height[q] for q in band]))
        agrees = open_end if nxt is None else not differs(height[nxt], height[r])
        cut = differs(height[r], ref) and agrees
        if rate is not None and not cut:
            side = rate[r] >= rate_cut
            was = float(np.median([rate[q] for q in band])) >= rate_cut
            follows = open_end if nxt is None else (rate[nxt] >= rate_cut) == side
            cut = side != was and follows
        if cut and len(band) >= min_rows:
            bands.append([r])
        else:
            band.append(r)
    if len(bands) > 1 and len(bands[-1]) < min_rows:
        last = bands.pop()  # popped first: `bands[-2] += bands.pop()` stores at the wrong index
        bands[-1] += last
    return bands
