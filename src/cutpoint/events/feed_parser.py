"""Kill-feed parsing of the OCR layer (split from ``killfeed.py``, #1085 A347).

:class:`FeedParser` reads kill rows, icon kill lines and notices from a "feed" region's OCR
boxes, with the text and player-tag matching (:func:`fuzzy_contains`, :func:`is_player`,
:func:`player_side`) and the pixel helpers (:func:`text_hue`, :func:`icon_split`) it uses.
"""

from __future__ import annotations

import difflib
import functools
import logging
import re
from collections.abc import Callable, Iterable
from itertools import pairwise
from typing import Any, NamedTuple

import numpy as np

from cutpoint import state
from cutpoint.events.text import (
    alnum_tokens,
    alnum_words,
    camel_split,
    is_mark,
    is_unspaced,
    notice_letters,
    split_unspaced,
    strip_accents,
    strip_accents_mapped,
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- text utils


def norm(text: str) -> str:
    """Upper-case letters and digits in any script and single spaces (for fuzzy comparisons,
    :func:`~cutpoint.events.text.alnum_words`)."""
    return alnum_words(text)


def fuzzy_contains(text: str, phrase: str, thr: float = 0.8) -> bool:
    """Whether ``phrase`` occurs in ``text`` allowing OCR typos.

    Words of ``text`` also end at camelCase boundaries ("TargetDestroyed" is
    "TARGET DESTROYED") and between letters and digits ("ROUND5"), and each character of a
    script written without spaces (Han, Kana, Thai, Lao, Khmer, Myanmar) is a word of its own
    (:func:`~cutpoint.events.text.split_unspaced`, #1095), so "击杀" is found in "玩家甲击杀玩家乙"
    as a phrase of two words. Latin, Greek and Cyrillic accents are left out of both
    (:func:`~cutpoint.events.text.strip_accents`), as OCR may drop or add one: "ELIMINE" is
    "ÉLIMINÉ".

    * phrases of <= 4 characters (e.g. "ACE") must equal a whole word; an unspaced phrase of
      <= 4 letters (its marks do not count: "ฆ่า" is 2) must equal a run of whole words;
    * other single-word phrases must fuzzy-match one word (or two adjacent
      words OCR split apart) of similar length, so "DEF ATK" is not "DEFEAT";
    * multi-word phrases are compared with the text with spaces removed,
      because OCR often drops spaces ("ReverseFriendlyFire hasbeen activated"),
      but only with a stretch of whole words (:func:`_word_spans`): it starts
      and ends at a word boundary or an end of the text and its length is
      within a fifth of the phrase's. So "Targetdestroyed" matches "TARGET
      DESTROYED", while "SHIELD UP" is not found inside "BLOCKEDSHIELDUPGRADE".
    """
    t = split_unspaced(strip_accents(norm(camel_split(text))))
    whole = strip_accents(norm(phrase))
    p = split_unspaced(whole)
    if not t or not p:
        return False
    words = t.split()
    if p != whole and sum(not is_mark(c) for c in whole if c != " ") <= 4:
        return f" {p} " in f" {t} "  # a short unspaced phrase: whole words, exactly
    if len(p) <= 4:
        return p in words
    if " " not in p:
        cands = words + [a + b for a, b in pairwise(words)]
        return any(
            abs(len(w) - len(p)) <= max(1, len(p) // 5)
            and difflib.SequenceMatcher(None, w, p).ratio() >= max(thr, 0.85)
            for w in cands
        )
    if f" {p} " in f" {t} ":
        return True
    pc = p.replace(" ", "")
    m = difflib.SequenceMatcher(None, "", pc)  # the phrase's index is built once
    for span in _word_spans(t, len(pc), max(1, len(pc) // 5)):
        m.set_seq1(span)
        if m.quick_ratio() >= thr and m.ratio() >= thr:  # quick_ratio: an upper bound
            return True
    return False


def _word_spans(t: str, n: int, tol: int) -> list[str]:
    """Space-less stretches of whole words of the normalized text ``t`` that are
    ``n`` +- ``tol`` characters long; letter and digit runs are words."""
    toks = re.findall(r"[^\s\d]+|\d+", t)
    bounds = [0]
    for tok in toks:
        bounds.append(bounds[-1] + len(tok))
    tc = "".join(toks)
    out = []
    for i, a in enumerate(bounds):
        for b in bounds[i + 1 :]:
            if b - a > n + tol:
                break
            if b - a >= n - tol:
                out.append(tc[a:b])
    return out


def similar(a: str, b: str) -> float:
    """SequenceMatcher ratio of two normalized strings; 0 when both are empty (two texts
    with no letters or digits are no match). An accent never makes two texts less alike: the
    larger of the ratio as read and the ratio without accents
    (:func:`~cutpoint.events.text.strip_accents`), as OCR may drop one ("José" is "Jose")."""
    x, y = norm(a).replace(" ", ""), norm(b).replace(" ", "")
    if not (x or y):
        return 0.0
    ratio = difflib.SequenceMatcher(None, x, y).ratio()
    bx, by = strip_accents(x), strip_accents(y)
    if (bx, by) == (x, y):
        return ratio
    return max(ratio, difflib.SequenceMatcher(None, bx, by).ratio())


# Letters OCR reads for one another, folded to one form when names are compared
_LOOKALIKES = str.maketrans("0158L", "OISBI")
TAG_MIN_FUZZY = 5  # shorter player tags must match a whole word of the name
# A tag read with OCR errors (:func:`_find_tag`): the edits (a dropped, added or, in a long tag,
# another letter) allowed by the tag's length (letters and digits), so a name that is another
# player's does not pass for the tag. Measured on gameplay footage (a 13-letter tag, misread in 11
# of 42 kill rows): one letter read as another (r as n), one or two dropped, never more than two.
TAG_EDIT_STEPS = (7, 12, 16)  # a tag this long or longer allows one, two, three edits more
TAG_SUBSTITUTE_MIN = 12  # a shorter tag allows no letter read as another ("Moonrock", "Moonreck")


def _fold(text: str) -> str:
    """Upper-case letters and digits, no spaces, no accents ("JOSÉ" is "JOSE"), look-alikes
    folded ("O0" and "OO" are one form), for comparing two reads of a name."""
    return strip_accents(norm(text)).replace(" ", "").translate(_LOOKALIKES)


def _tag_edits(n_tag: int) -> int:
    """The edits a tag of ``n_tag`` letters and digits may be read with (:data:`TAG_EDIT_STEPS`)."""
    return sum(n_tag >= size for size in TAG_EDIT_STEPS)


@state.register_cache
@functools.lru_cache(maxsize=8192)
def _find_tag(text: str, tag: str) -> tuple[int, int] | None:
    """Where the folded ``tag`` is in the folded ``text``, as (start, end), allowing the OCR
    errors of :func:`_tag_edits`; None if nowhere. The closest stretch wins (the earlier on a
    tie)."""
    at = text.find(tag)
    if at >= 0:
        return at, at + len(tag)
    allowed = _tag_edits(len(tag))
    if not allowed:
        return None
    sub = 1 if len(tag) >= TAG_SUBSTITUTE_MIN else 2  # else a letter read as another costs two
    best: tuple[int, int, int] | None = None
    for size in range(len(tag) - allowed, len(tag) + allowed + 1):
        for start in range(len(text) - size + 1):
            row = list(range(len(tag) + 1))
            for i in range(1, size + 1):
                prev, row = row, [i]
                for j, c in enumerate(tag, 1):
                    same = text[start + i - 1] == c
                    row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (0 if same else sub)))
            if row[-1] <= allowed and (best is None or row[-1] < best[0]):
                best = (row[-1], start, start + size)
    return None if best is None else (best[1], best[2])


def _fuzzy_player(n: str, words: set[str], t: str) -> bool:
    """Whether the folded name ``n`` holds the folded tag ``t`` read with OCR errors. A read
    that needs an edit counts only when it is the whole name or a whole word of it, or the tag
    is at least :data:`TAG_SUBSTITUTE_MIN` letters long: "Dunmorrow" is no read of "Dunmore" and
    "Phoenician" none of "Phoenix". A missed credit is better than a false one."""
    found = _find_tag(n, t)
    if not found:
        return False
    if n.find(t) >= 0 or len(t) >= TAG_SUBSTITUTE_MIN:
        return True
    return any(_find_tag(w, t) == (0, len(w)) for w in (n, *words))


def is_player(name: str, tags: tuple[str, ...]) -> bool:
    """Whether an OCR'd name is one of the user's tags, allowing OCR variants: spaces and
    punctuation are ignored ("Mari _gold"), look-alike letters are one (:func:`_fold`:
    "M00nrock"), a clan tag or a weapon may be read with the name, and a long enough tag may
    be read with a letter dropped or added (:func:`_find_tag`: "Marigld" for "Marigold"; a
    long tag also with a letter read as another). A tag of fewer than :data:`TAG_MIN_FUZZY`
    letters and digits must be a whole word: "Kip" is no part of "Skipper"."""
    n = _fold(name)
    split = camel_split(name)
    words = {_fold(split[a:b]) for a, b, _ in alnum_tokens(split)}
    for tag in tags:
        t = _fold(tag)
        if not (n and t):
            continue
        if t == n or t in words or t == _fold(split_name(name)[0]):
            return True
        if len(t) >= TAG_MIN_FUZZY and _fuzzy_player(n, words, t):
            return True
    return False


def player_side(actor: str, target: str, tags: tuple[str, ...]) -> tuple[bool, bool]:
    """Whether the actor and the target of a feed row are one of the user's tags
    (:func:`is_player` per side; both are when a player kills themself). When neither is, but
    the two names joined hold a tag of 7 letters or more (OCR cut the row between the names at
    the wrong place: "Stonhar,QQ" and "uillmere77" for "Stonhar,Q" and "Quillmere77"), the side
    that holds most of the tag is; neither is when the sides hold equal parts. A shorter tag is
    not looked for in two joined names: "Mike" and "Vince" are no "Kevin"."""
    p_actor = bool(actor.strip()) and is_player(actor, tags)
    p_target = is_player(target, tags)
    if p_actor or p_target or not actor.strip():
        return p_actor, p_target
    na, nt = _fold(actor), _fold(target)
    for tag in tags:
        t = _fold(tag)
        found = _find_tag(na + nt, t) if _tag_edits(len(t)) >= 1 else None
        if found and found[0] < len(na) < found[1]:  # a match inside one name is no tag
            on_actor = max(0, min(found[1], len(na)) - found[0])
            on_target = max(0, found[1] - max(found[0], len(na)))
            if on_actor != on_target:
                return on_actor > on_target, on_target > on_actor
    return False, False


# --------------------------------------------------------------------------- pixels


_HUES = (  # upper hue limits (degrees) of the colour names
    (15, "red"),
    (38, "orange"),
    (68, "yellow"),
    (160, "green"),
    (200, "cyan"),
    (250, "blue"),
    (320, "purple"),
    (361, "red"),
)


def text_hue(bgr: np.ndarray) -> str | None:
    """Dominant colour name of the text in a box crop ("white" or None if unclear).

    Game-agnostic: looks at bright pixels only (text, not the darker outline
    or the scene behind it) and names the median hue of the saturated ones.
    """
    if bgr.size == 0:
        return None
    import cv2  # noqa: PLC0415

    hsv = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    bright = hsv[hsv[:, 2] >= 150]
    if len(bright) < 8:
        return None
    sat = bright[bright[:, 1] >= 90]
    if len(sat) < max(6, 0.25 * len(bright)):
        return "white" if np.median(bright[:, 1]) < 60 else None
    h = float(np.median(sat[:, 0])) * 2  # OpenCV hue is 0-180
    return next((name for limit, name in _HUES if h < limit), None)


# Icon kill lines without a kill word ("name [weapon icon] name"): the two names are split
# by a stretch of ICON_GAP text heights or more. OCR boxes split there, or one box spans
# the whole line; then the names sit on coloured columns (their box or their text: at least
# ICON_FILL of a column's pixels have saturation >= ICON_SAT and value >= ICON_VAL, in 0-255;
# white text and dark icon boxes have neither) and the icon gap is the widest run of other
# columns, with a text height of coloured columns on both sides. The text is cut there by where
# OCR put its characters (``xs``, #1575): a run of characters (no space, no step of more than
# ICON_JUMP character widths) left of the gap, or reaching into it from the left, is the left
# name's, and so on the right; a run inside the gap (pale weapon text, a weapon bar read as
# "-") is no name, and a run through the whole gap means the gap is inside a name (a name's
# letters on terrain lose their colour): the line has no icon gap. Spaces do not decide the cut:
# OCR keeps or drops them with the text's size (the ICON_INK block below says where one is the
# fallback for a line the coverage rule rejects). Without positions (a read of another gate, an
# RapidOCR without them) the characters are shared out by the widths on both sides and the cut
# moved to the nearest word boundary within ICON_SNAP characters (a space wins a tie), as
# before. Only the widest gap counts: when it is no
# icon gap, the line has none (a narrower one is a gap between letters, #1565). Background is
# colour in both the crop's top and bottom rows (the background around the text) that carries on
# to the crop's middle third; another feed row's text in an edge row leaves an almost clear row
# (under ICON_CLEAR coloured) before it. The gap is no icon gap where both rows are patchy colour,
# ICON_EDGE to ICON_PLATE of the row coloured, with ICON_EDGE or more of each over the gap unless
# that colour stops at a box (clear rows over the gap in both outer thirds, every row between them
# under 2 ICON_CLEAR: terrain above and below an icon's dark box between two name plates), or over
# either side in ICON_PATCHES or more separate patches (a name's plate, solid to the crop's edges,
# is one): the coloured columns there are terrain behind the feed, not names, and the gap is a
# name's own text over it or dark background between patches.
# Measured: such terrain rows were 20-44% coloured, their edge rows too, over the gap or only
# beside it, and no row under 33%; a dark feed's edge rows over an icon gap 0%, the next feed
# row's text 38% of the bottom row, with rows of 0-7% between it and the line's own text; a solid
# highlight plate, or a coloured underline or outline in the edge row, colours the whole row
# (ICON_PLATE or more) and is kept, as before; name plates with an icon's dark box between them,
# terrain in the edge rows (64% and 38%, 79% and 30% over the gap), the box's own rows 0-7% over
# the gap. Lost to the side test (kept by the rule before #1565, accepted): an icon in its own
# dark box between names drawn straight on terrain, as it looks like a dark stretch of background
# under a name, and a crop so tight that its edge rows cut coloured capitals. Split although no
# icon line (accepted): a name's own dark plate over terrain in long stretches, fewer than
# ICON_PATCHES patches beside it, as it looks like an icon's dark box between name plates.
# ICON_GAP is 1.2, not 1.0: a faded glyph and a space inside a name measured 1.00-1.10 crop
# heights, weapon icons and bars between names 1.35-1.70 (#1565).
ICON_GAP = 1.2
# An icon line with character positions needs a shape in its gap that OCR did not read as
# letters (#1575): ICON_INK grey levels over the gap's median grey make light ink; the widest
# part of it is ICON_PART crop heights wide or more, and at most ICON_UNREAD of the part's
# columns lie under character boxes. A line it rejects is still judged as before #1575 (cut by
# width, names by their text only) when an unspaced break between two runs of characters lies
# in the gap (:func:`_unread_break`): on a small source a narrow icon is mostly covered by the
# boxes of name letters that lost their colour (#1596)
ICON_INK = 40
ICON_PART = 0.4
ICON_UNREAD = 0.24
# Two OCR boxes of one row are an icon line's names at this many box heights apart or more:
# discovery's own test of an icon feed (discover.FEED_ICON_GAP). A space between words leaves
# 0.3-0.5, a narrow icon (a knife, a pistol) 1.0-1.2: unlike a gap in one box's pixels
# (ICON_GAP), it stays at 1.0 (#1565)
ICON_PAIR_GAP = 1.0
ICON_EDGE = 0.2
ICON_PLATE = 0.9
ICON_PATCHES = 3
ICON_CLEAR = ICON_EDGE / 4
ICON_SAT = 60
ICON_VAL = 90
ICON_FILL = 0.3
ICON_SNAP = 2.5
# A step between two characters' centres of more than this many character widths (the median
# step of the line) is a space OCR did not write: synthetic lines measured 1.0-1.4 inside words
# and 2 or more at a space or an icon (#1575)
ICON_JUMP = 1.6
# Hue-less characters at the start of an icon line's victim name that reach more than ICON_REACH
# character pitches over the icon gap are pale text after the icon (a weapon's name, glued by
# OCR to the victim's name, #1349): those of them more than ICON_OVER pitches over the gap are no
# part of the name. On an air-combat feed such text reached 4-10 pitches over the gap and its
# last character lay 0.1-1.5 from the gap's edge, the tag opener or first character of the name
# within 1.0; one or two glyphs OCR put just over the gap (1.5 pitches or less) stay (#1575).
# The killer's side keeps its hue-less letters (a name's letters on terrain lose their colour):
# text after its bracket group is left out of its name anyway (:func:`split_name`)
ICON_OVER = 1.0
ICON_REACH = 2.0
# A name of an icon line: at most ICON_NAME_MAX letters and digits (a clan tag, two words and a
# vehicle in brackets fit), ICON_HUE_SHARE or more of its coloured columns within ICON_HUE_BAND
# degrees of its own colour (the circular median hue of those columns: no fixed bands, whose
# edges split one colour), and no run of blank columns (nothing bright in them: a dim emblem is
# none) ICON_GAP crop heights wide between its coloured ones (a menu tab row: tabs far apart).
# Not its words: OCR keeps or drops spaces with the text's size (#1575)
ICON_NAME_MAX = 32
ICON_HUE_SHARE = 2 / 3
ICON_HUE_BAND = 25.0
_ICON_NAME_BAD = re.compile(r"[:%/]")
# A kill entry of an icon feed that wraps onto two rows (#1601): the killer's name, a group and
# a trailing part over the victim's name and a group (:meth:`FeedParser._row_pair`). Measured
# on real footage, the rows of a feed overlap by 0.1-0.45 text heights and line up on one side
# within 0.16, so the rows' text tells an entry; the geometry only keeps rows apart that are not
# one entry's two rows.
# Row 2's top edge lies at most PAIR_ROW_GAP text heights below row 1's bottom edge: the rows
# touch or overlap. Real wrapped entries measured -0.47 to -0.19; rows of two entries (a one-row
# kill over a cut-off part of the next, or with a row between them OCR did not read) measured
# +0.41 to +0.48.
PAIR_ROW_GAP = 0.0
# ... and at most PAIR_ROW_OVERLAP text heights above it.
PAIR_ROW_OVERLAP = 0.6
# Their left or right edges lie within PAIR_ALIGN text heights of each other.
PAIR_ALIGN = 1.0
# The taller row's text height is at most PAIR_HEIGHT times the other's: measured 0.88-1.00 of
# each other, and 1.36 for a row 2 in another script, which OCR boxes lower.
PAIR_HEIGHT = 1.4
# On a wrapped entry's victim row a first word of 2-5 letters or digits, all capitals or with a
# digit, before a two-word name is a clan tag OCR read without its brackets (:func:`_tag_word`)
_TAG_WORD_RE = re.compile(r"[^\W_]{2,5}")
_BRACKETS = "()[]\uff08\uff09"
_CLOSING_RE = re.compile(r"[\s.,;!?)\]\uff09]*")


def _tag_word(word: str) -> bool:
    """Whether ``word`` is tag-shaped (:data:`_TAG_WORD_RE`): 2-5 letters or digits, all
    capitals or with a digit ("AB", "X7", "42Q"; not "Kip" or "reed")."""
    return bool(_TAG_WORD_RE.fullmatch(word)) and (
        word.isupper() or any(ch.isdigit() for ch in word)
    )


def column_hues(bgr: np.ndarray) -> list[float | None]:
    """The hue in degrees of each column of a box crop (the median hue of its coloured
    pixels), or None when fewer than :data:`ICON_FILL` of its pixels are coloured
    (saturation >= :data:`ICON_SAT`, value >= :data:`ICON_VAL`)."""
    import cv2  # noqa: PLC0415

    if bgr.size == 0:
        return []
    hsv = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2HSV)
    return _hues(hsv, _coloured(bgr, hsv))


def _hues(hsv: np.ndarray, coloured: np.ndarray) -> list[float | None]:
    out: list[float | None] = []
    for x in range(hsv.shape[1]):
        m = coloured[:, x]
        if m.sum() < ICON_FILL * len(m):
            out.append(None)
            continue
        out.append(float(np.median(hsv[m, x, 0])) * 2)  # OpenCV hue is 0-180
    return out


def _hue_name(h: float | None) -> str | None:
    return None if h is None else next((n for lim, n in _HUES if h < lim), None)


def _blank_columns(bgr: np.ndarray) -> list[bool]:
    """Whether each column of a box crop holds nothing bright (value under :data:`ICON_VAL`
    everywhere): background. A dim emblem or a pale glyph is no blank column."""
    import cv2  # noqa: PLC0415

    if bgr.size == 0:
        return []
    hsv = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2HSV)
    return [bool(b) for b in ~(hsv[..., 2] >= ICON_VAL).any(axis=0)]


def _hue_dist(a: float, b: float) -> float:
    """The angle between two hues in degrees (0-180)."""
    d = abs(a - b) % 360
    return min(d, 360 - d)


def _own_hue(hues: list[float]) -> float:
    """The circular median of ``hues``: the hue among them with the least summed angle to
    all the others (the first of equals)."""
    vals, counts = np.unique(np.asarray(hues, dtype=float), return_counts=True)
    d = np.abs(vals[:, None] - vals[None, :]) % 360
    cost = (np.minimum(d, 360 - d) * counts[None, :]).sum(axis=1)
    return float(vals[int(np.argmin(cost))])


def _coloured(bgr: np.ndarray, hsv: np.ndarray | None = None) -> np.ndarray:
    """The pixels of ``bgr`` that :func:`column_hues` counts as coloured (saturation >=
    :data:`ICON_SAT`, value >= :data:`ICON_VAL`); ``hsv``: its HSV image when made already."""
    if hsv is None:
        import cv2  # noqa: PLC0415

        hsv = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2HSV)
    return (hsv[..., 1] >= ICON_SAT) & (hsv[..., 2] >= ICON_VAL)


def _icon_cut(text: str, k: float) -> int:
    """Where to cut ``text`` into two names near character ``k`` when OCR gave no character
    positions: the nearest space or word boundary (:func:`_is_bound`) within
    :data:`ICON_SNAP` characters where the right name does not start with punctuation (a
    space wins a tie), else ``k`` rounded."""
    near = [i for i in range(1, len(text)) if abs(i - k) <= ICON_SNAP]

    def space(i: int) -> bool:
        return text[i].isspace() or text[i - 1].isspace()

    bounds = [
        i
        for i in near
        if space(i) or (_is_bound(text, i) and (text[i].isalnum() or text[i].isspace()))
    ]
    return min(bounds, key=lambda i: (abs(i - k), not space(i))) if bounds else round(k)


def _pitch(xs: list[float], vis: list[int]) -> float:
    """The median step between the centres of the characters ``vis`` (indices into ``xs``)."""
    return float(np.median(np.diff([xs[i] for i in vis])))


def _icon_in_gap(bgr: np.ndarray, text: str, xs: list[float], a: int, b: int) -> bool:
    """Whether the gap ``a:b`` of an icon line's crop ``bgr`` holds a shape OCR did not read as
    letters: the widest part of its light ink (coloured, or :data:`ICON_INK` grey levels over
    the gap's median grey; 8-connected) is :data:`ICON_PART` crop heights wide or more, and at
    most :data:`ICON_UNREAD` of that part's columns lie under a character's box (its x plus or
    minus half the character pitch; a quarter of the crop height with one character). Parts
    from the crop's top row to its bottom row are background and are left out. ``xs``: the x of each character of ``text``."""
    h, w = bgr.shape[:2]
    grey = np.ascontiguousarray(bgr).astype(np.int32).mean(axis=2)
    light = _coloured(bgr) | (grey - np.median(grey[:, a:b]) >= ICON_INK)
    part = _widest_part(light[:, a:b])
    if part is None:
        return False
    pw, x = part
    if pw < ICON_PART * h:
        return False
    vis = [i for i, ch in enumerate(text) if not ch.isspace()]
    half = _pitch(xs, vis) / 2 if len(vis) > 1 else h / 4
    boxed = np.zeros(w, bool)
    for i in vis:
        boxed[max(0, int(np.floor(xs[i] - half))) : max(0, int(np.ceil(xs[i] + half)))] = True
    return float(boxed[a + x : a + x + pw].mean()) <= ICON_UNREAD


def _widest_part(mask: np.ndarray) -> tuple[int, int] | None:
    """The width and left column of the widest 8-connected part of ``mask`` (the larger of
    equals), or None: parts from its top row to its bottom row (background or a plate's edge)
    are left out."""
    import cv2  # noqa: PLC0415

    h = mask.shape[0]
    stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)[2]
    parts = [
        (int(pw), int(area), int(x))
        for x, y, pw, ph, area in stats[1:, :5]
        if not (y == 0 and y + ph == h)
    ]
    if not parts:
        return None
    pw, _, x = max(parts, key=lambda p: (p[0], p[1]))
    return pw, x


def _char_runs(text: str, xs: list[float]) -> list[list[int]] | None:
    """The characters of ``text`` (``xs``: the x of each) in runs of one word or name part:
    a run ends at a space or a step of more than :data:`ICON_JUMP` character widths. None
    with fewer than three characters, too few to measure a character's width."""
    vis = [i for i, ch in enumerate(text) if not ch.isspace()]
    if len(vis) < 3:
        return None
    pitch = _pitch(xs, vis)
    runs: list[list[int]] = []
    for i in vis:
        last = runs[-1][-1] if runs else None
        if (
            last is None
            or i > last + 1  # a space between them
            or xs[i] - xs[last] > ICON_JUMP * max(pitch, 1e-6)
        ):
            runs.append([i])
        else:
            runs[-1].append(i)
    return runs


def _unread_break(text: str, xs: list[float], a: int, b: int) -> bool:
    """Whether two neighbouring runs of characters (:func:`_char_runs`) of ``text`` have no
    written space between them and the middle of the step from the last character of the first
    to the first of the next lies in the gap ``a:b``: a break OCR wrote no space at, where an
    icon sits. ``xs``: the x of each character."""
    runs = _char_runs(text, xs) or []
    return any(
        r1[0] == r0[-1] + 1 and a <= (xs[r0[-1]] + xs[r1[0]]) / 2 < b for r0, r1 in pairwise(runs)
    )


def _position_cut(
    text: str, xs: list[float], a: int, b: int
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """The two names of an icon line ``text`` around the gap ``a:b`` (crop px) by its
    characters' x ``xs`` (:data:`ICON_JUMP`), as character spans ``(first, last + 1)``: the
    runs left of the gap or reaching into it from the left, and those right of it or reaching
    into it from the right; a run inside the gap is left out. Empty spans ``(0, 0)`` when a
    run reaches through the whole gap (the gap is inside a name: no icon gap); None without
    enough characters to tell."""
    runs = _char_runs(text, xs)
    if runs is None:
        return None
    left: list[list[int]] = []
    right: list[list[int]] = []
    for run in runs:
        lo, hi = xs[run[0]], xs[run[-1]]
        if lo < a and hi >= b:
            return (0, 0), (0, 0)
        if lo < a:
            left.append(run)
        elif hi >= b:
            right.append(run)

    def span(side: list[list[int]]) -> tuple[int, int]:
        return (side[0][0], side[-1][-1] + 1) if side else (0, 0)

    return span(left), span(right)


def _trim_to_colour(
    text: str,
    xs: list[float],
    span: tuple[int, int],
    hues: list[float | None],
    own: float,
    from_end: bool,
    edge: float | None = None,
) -> tuple[int, int]:
    """``span`` of ``text`` without the characters at its gap-facing end (the end when
    ``from_end``, else the start) that are not in the name's own colour ``own`` (pale weapon
    text and codes glued to a name). A character's columns (``hues``, a character pitch wide
    round its x) are its own when at least half of the coloured ones are within
    :data:`ICON_HUE_BAND` of ``own``, foreign when fewer are, and none when no column is
    coloured (a thin or pale glyph, or a character OCR put over the gap: not told). Trim only
    when at least half of the visible characters are their own colour (those over the gap
    left out); a weaker majority can mean the feed background supplied the side's colour. Then
    drop the gap-facing characters before the first own one if any are foreign; else drop
    those with no colour that lie more than :data:`ICON_OVER` pitches over the gap when such
    characters reach more than :data:`ICON_REACH` over it; the gap's edge on this side is at x
    ``edge`` (#1349; None: none is dropped so). With no own character and a foreign one, the
    span is empty."""
    lo, hi = span
    vis = [i for i, ch in enumerate(text) if not ch.isspace()]
    if lo >= hi or len(vis) < 3:
        return span
    half = _pitch(xs, vis) / 2

    def over(i: int) -> float:
        """How many pitches character ``i`` lies over the gap (0 without ``edge``)."""
        if edge is None:
            return 0.0
        return (xs[i] - edge if from_end else edge - xs[i]) / (2 * half)

    def state(i: int) -> int:
        w = [
            h
            for h in hues[max(0, int(xs[i] - half)) : max(0, int(xs[i] + half) + 1)]
            if h is not None
        ]
        if not w:
            return 0
        return 1 if 2 * sum(_hue_dist(h, own) <= ICON_HUE_BAND for h in w) >= len(w) else -1

    idx = [i for i in range(lo, hi) if not text[i].isspace()]
    states = [state(i) for i in idx]
    pale = {i for i, k in zip(idx, states, strict=True) if k == 0 and over(i) > ICON_OVER}
    if not any(over(i) > ICON_REACH for i in pale):
        pale = set()
    letter_idx = [i for i in idx if text[i].isalpha() and i not in pale]
    own_count = sum(k > 0 for i, k in zip(idx, states, strict=True) if text[i].isalpha())
    if own_count == 0:
        return (0, 0) if any(k < 0 for k in states) else span
    if own_count * 2 < len(letter_idx):
        return span
    order = zip(idx[::-1], states[::-1], strict=True) if from_end else zip(idx, states, strict=True)
    foreign = False
    cut = span  # without the hue-less characters over the gap seen so far
    for i, k in order:
        if k > 0:
            if not foreign:
                return cut
            return (lo, i + 1) if from_end else (i, hi)
        foreign = foreign or k < 0
        if not foreign and i in pale:
            cut = (lo, i) if from_end else (i + 1, hi)
    return (0, 0) if foreign else span


class IconSplit(NamedTuple):
    """An icon kill line's names (:func:`icon_split`): their text, their most common colour,
    and the hue of each of their columns (:func:`column_hues`) and whether it is blank
    (:func:`_blank_columns`). ``by_width``: the line was cut by width because the coverage rule
    rejected it at an unspaced break (:func:`_unread_break`); its names are judged by their text
    only, as before #1575 (#1596); so are those of :func:`plate_split` (#1789). ``wide``: the two names as the cut by width
    (:func:`_icon_cut`) gives them, whatever the cut used: the tracker tells reads of one line
    by them too, as before #1575 (identity only, #1596)."""

    left: str
    right: str
    left_hue: str | None
    right_hue: str | None
    left_cols: list[float | None]
    right_cols: list[float | None]
    left_blank: list[bool]
    right_blank: list[bool]
    by_width: bool = False
    wide: tuple[str, str] = ("", "")


_NO_POSITIONS: list[bool] = state.register_container(
    __name__, "_NO_POSITIONS", []
)  # an icon line was cut without character positions (logged)


def icon_gap(bgr: np.ndarray, hues: list[float | None] | None = None) -> tuple[int, int] | None:
    """The icon gap ``(a, b)`` (crop columns) of an icon kill line's crop ``bgr``, or None when
    it has none: the widest run of uncoloured columns (:func:`column_hues`) at least
    :data:`ICON_GAP` crop heights wide with a crop height of coloured columns on both
    sides, unless the crop's top and bottom rows both show patchy colour over the gap or
    beside it (:func:`_terrain`). ``hues``: ``column_hues(bgr)`` when the caller has it."""
    h, w = bgr.shape[:2]
    if bgr.size == 0:
        return None
    if hues is None:
        hues = column_hues(bgr)
    on = np.array([_hue_name(x) is not None for x in hues])
    best: tuple[int, int] | None = None
    x = 0
    while x < w:
        end = x
        while end < w and on[end] == on[x]:
            end += 1
        if (
            not on[x]
            and end - x >= ICON_GAP * h
            and on[:x].sum() >= h
            and on[end:].sum() >= h
            and (best is None or end - x > best[1] - best[0])
        ):
            best = (x, end)
        x = end
    return None if best is None or _terrain(bgr, *best) else best


def icon_split(
    bgr: np.ndarray,
    text: str,
    xs: list[float] | None = None,
    gap: tuple[int, int] | None = None,
) -> IconSplit | None:
    """The two names of one OCR box ``text`` (crop ``bgr``) that spans an icon kill line, or
    None.

    The icon gap is the widest run of uncoloured columns (:func:`column_hues`) at least
    :data:`ICON_GAP` crop heights wide with a crop height of coloured columns on both
    sides, unless the crop's top and bottom rows both show patchy colour (:data:`ICON_EDGE`
    to :data:`ICON_PLATE` of the row coloured) over the gap or beside it (:func:`_terrain`):
    then the line has no icon gap, as no narrower gap is one either. With ``xs`` the gap must hold
    a shape OCR did not read as letters (:func:`_icon_in_gap`), else the line is none, unless
    an unspaced break of its characters lies in the gap (:func:`_unread_break`): it is then cut
    by width and not trimmed, as without ``xs``, and flagged ``by_width`` (#1596). Each name's
    colour is the most common one on its side. The text is cut by its characters' x ``xs``
    (crop px, :func:`_position_cut`); a gap characters run through is none. Characters at the
    gap-facing end are trimmed only when at least half of the visible characters are their own
    colour (:func:`_trim_to_colour`; the circular median hue of the side's coloured columns),
    and at the victim's start hue-less ones far over the gap (pale weapon text glued to the
    name, :data:`ICON_OVER`, #1349).
    Without ``xs`` it is cut at the share of
    the width left of the gap (:func:`_icon_cut`), and not trimmed. ``gap``: the icon gap of
    :func:`icon_gap` when the caller has it (else found here)."""
    w = bgr.shape[1]
    hues = column_hues(bgr)
    best = icon_gap(bgr, hues) if gap is None else gap
    if best is None:
        return None
    a, b = best
    t = text.strip()
    cut = _icon_cut(t, len(t) * a / max(1, a + w - b))
    wide = t[:cut].strip(), t[cut:].strip()
    names = None
    by_width = False
    if xs is not None and len(xs) == len(text):
        spans = None
        if _icon_in_gap(bgr, text, xs, a, b):
            spans = _position_cut(text, xs, a, b)
        elif _unread_break(text, xs, a, b):
            by_width = True
        else:
            return None
        if spans is not None:
            sides = ((0, a, True), (b, w, False))
            names = ("", "")
            if all(lo < hi for lo, hi in spans):
                trimmed = []
                for (lo, hi), (x0, x1, end) in zip(spans, sides, strict=True):
                    side = [x for x in hues[x0:x1] if x is not None]
                    own = _own_hue(side) if side else None
                    if own is not None:
                        edge = None if end else b  # the victim's side only (ICON_OVER)
                        lo, hi = _trim_to_colour(text, xs, (lo, hi), hues, own, end, edge)
                    trimmed.append(text[lo:hi].strip())
                names = (trimmed[0], trimmed[1])
    if names is None:
        if not by_width and not _NO_POSITIONS:
            _NO_POSITIONS.append(True)
            logger.debug("an icon line without character positions: cut by width")
        names = wide
    left, right = names
    if not left or not right:
        return None
    return _split(bgr, hues, (a, b), (left, right), by_width, wide)


def _split(
    bgr: np.ndarray,
    hues: list[float | None],
    gap: tuple[int, int],
    names: tuple[str, str],
    by_width: bool,
    wide: tuple[str, str],
) -> IconSplit:
    """The :class:`IconSplit` of a line's crop ``bgr`` (``hues``: its :func:`column_hues`) cut
    into ``names`` at the gap ``(a, b)``: each name's most common colour, and its columns' hues
    and blankness, on its side of the gap."""
    a, b = gap
    cols = [_hue_name(x) for x in hues]

    def common(side: list[str | None]) -> str | None:
        named = [c for c in side if c]
        return max(set(named), key=named.count) if named else None

    blank = _blank_columns(bgr)
    return IconSplit(
        names[0],
        names[1],
        common(cols[:a]),
        common(cols[b:]),
        hues[:a],
        hues[b:],
        blank[:a],
        blank[b:],
        by_width,
        wide,
    )


def _plate_icon(bgr: np.ndarray, a: int, b: int) -> float | None:
    """The hue of the plate an icon sits on in the gap ``a:b`` of a line's crop ``bgr``
    (:func:`plate_split`), or None when the gap is none: :data:`ICON_HUE_SHARE` or more of its
    columns coloured (:func:`column_hues`), as many of those within :data:`ICON_HUE_BAND`
    degrees of their own hue (one plate, not terrain; that hue is the plate's), and light ink on
    it: pixels :data:`ICON_INK` grey levels or more over the plate's median grey whose widest
    part (:func:`_widest_part`) is :data:`ICON_PART` crop heights wide or more. Parts from the
    crop's top row to its bottom row are left out: the plate's own edge, not an icon."""
    import cv2  # noqa: PLC0415

    h = bgr.shape[0]
    gap = np.ascontiguousarray(bgr[:, a:b])
    hsv = cv2.cvtColor(gap, cv2.COLOR_BGR2HSV)
    coloured = _coloured(gap, hsv)
    named = [x for x in _hues(hsv, coloured) if x is not None]
    if len(named) < ICON_HUE_SHARE * (b - a):
        return None
    own = _own_hue(named)
    if sum(_hue_dist(x, own) <= ICON_HUE_BAND for x in named) < ICON_HUE_SHARE * len(named):
        return None
    grey = gap.astype(np.int32).mean(axis=2)
    part = _widest_part(grey - np.median(grey[coloured]) >= ICON_INK)
    return own if part is not None and part[0] >= ICON_PART * h else None


def _span_hue(hues: list[float | None]) -> tuple[float, float | None]:
    """The share of the columns ``hues`` (:func:`column_hues`) that are coloured, and the own
    hue of those (:func:`_own_hue`; None without any)."""
    named = [x for x in hues if x is not None]
    return len(named) / max(1, len(hues)), (_own_hue(named) if named else None)


def plate_split(bgr: np.ndarray, text: str, xs: list[float]) -> IconSplit | None:
    """The two names of one OCR box ``text`` (crop ``bgr``, ``xs``: the x of each character in
    crop px) that spans an icon kill line whose icon sits on a coloured plate, or None: the
    layout :func:`icon_gap` finds no gap in, as its killer's name is drawn without colour and
    its icon and victim's name on coloured plates (#1789). The gap is the widest step between
    two neighbouring characters, less a character pitch (:func:`_pitch`), when it is
    :data:`ICON_GAP` crop heights wide or more and holds an icon on a plate
    (:func:`_plate_icon`). The names' columns (their characters' x plus or minus half a pitch)
    must tell the layout, not a chat line with an emote or a card in one colour: the victim's
    :data:`ICON_PLATE` or more coloured, its own hue more than :data:`ICON_HUE_BAND` from the
    plate's (a plate of its own), and the killer's at most ``1 - ICON_HUE_SHARE`` coloured (no
    colour) or its own hue more than :data:`ICON_HUE_BAND` from both. The text is cut there; the
    names are judged by their text only, as a line cut by width (``by_width``). Not read
    (accepted): a kill whose victim's plate has the icon plate's colour, such as a team kill on
    a feed that colours the icon by team; it stays a notice
    (``test_both_sides_in_one_blue_are_no_kill``)."""
    vis = [i for i, ch in enumerate(text) if not ch.isspace()]
    if bgr.size == 0 or len(vis) < 3 or len(xs) != len(text):
        return None
    steps = np.diff([xs[i] for i in vis])
    k = int(np.argmax(steps))
    half = _pitch(xs, vis) / 2
    w = bgr.shape[1]
    a = max(0, int(xs[vis[k]] + half))
    b = min(w, int(xs[vis[k + 1]] - half))
    if b - a < ICON_GAP * bgr.shape[0]:
        return None
    plate = _plate_icon(bgr, a, b)
    if plate is None:
        return None
    hues = column_hues(bgr)

    def span(i: int, j: int) -> tuple[float, float | None]:
        return _span_hue(hues[max(0, int(xs[i] - half)) : max(0, int(xs[j] + half))])

    v_share, victim = span(vis[k + 1], vis[-1])
    if victim is None or v_share < ICON_PLATE or _hue_dist(victim, plate) <= ICON_HUE_BAND:
        return None
    k_share, killer = span(vis[0], vis[k])
    if (
        killer is not None
        and k_share > 1 - ICON_HUE_SHARE
        and min(_hue_dist(killer, plate), _hue_dist(killer, victim)) <= ICON_HUE_BAND
    ):
        return None
    names = text[: vis[k] + 1].strip(), text[vis[k + 1] :].strip()
    return _split(bgr, hues, (a, b), names, True, names)


def _terrain(bgr: np.ndarray, a: int, b: int) -> bool:
    """Whether the coloured columns of an icon line's crop ``bgr`` are terrain behind the
    text around the gap ``a:b``: its top and bottom rows both patchy colour
    (:data:`ICON_EDGE` to :data:`ICON_PLATE` of the row), each :data:`ICON_EDGE` or more
    coloured over the gap, or over either side in :data:`ICON_PATCHES` or more separate
    patches (one name's solid plate is one). Not where a row of the crop's outer thirds is
    clear (under :data:`ICON_CLEAR`): an edge row's colour is then another feed row's text;
    the colour over the gap does not count where it stops at an icon's opaque box (clear rows
    over the gap in both outer thirds, every row between them under twice
    :data:`ICON_CLEAR`)."""
    h, w = bgr.shape[:2]
    if h < 2:
        return False
    coloured = _coloured(bgr)
    rows = coloured[[0, h - 1]]
    if not all(ICON_EDGE <= row.mean() < ICON_PLATE for row in rows):
        return False
    # background carries on from the edge to the middle third; a clear row on the way means
    # the edge row shows another feed row's text
    third = -(-h // 3)

    def carries(cover: np.ndarray) -> bool:
        return (
            not (cover[:third] < ICON_CLEAR).any() and not (cover[h - third :] < ICON_CLEAR).any()
        )

    if not carries(coloured.mean(axis=1)):
        return False

    def patches(row: np.ndarray) -> int:
        return int(row[0]) + int(np.count_nonzero(row[1:] & ~row[:-1]))

    # over the gap, terrain behind the text carries on into it; colour that stops at an opaque
    # box (an icon's dark box between name plates: clear rows in both outer thirds, all rows
    # between them under 2 ICON_CLEAR) is background around the box
    gap = coloured[:, a:b].mean(axis=1)
    clear = np.flatnonzero(gap < ICON_CLEAR)
    box = bool(
        clear.size
        and clear[0] < third
        and clear[-1] >= h - third
        and (gap[clear[0] : clear[-1] + 1] < 2 * ICON_CLEAR).all()
    )
    if all(row[a:b].mean() >= ICON_EDGE for row in rows) and not box:
        return True
    return any(
        all(row[x:end].mean() >= ICON_EDGE and patches(row[x:end]) >= ICON_PATCHES for row in rows)
        for x, end in ((0, a), (b, w))
        if end > x
    )


def _icon_name(
    text: str,
    min_len: int,
    cols: list[float | None] | None = None,
    h: float = 0.0,
    blank: list[bool] | None = None,
) -> bool:
    """Whether ``text`` reads as one name of an icon kill line: ``min_len`` letters and
    digits or more, half of them letters, no ":" "%" "/" (readouts such as "FPS:106" or
    "3/4") and no bracket without its other half (an item cut off in a chat line; a clan tag
    has both). Without ``cols`` (a name box OCR read on its own): one or two words, as OCR
    splits names. With the column hues of a name cut out of one box (``cols``, crop height
    ``h``; ``blank``: which columns hold nothing bright, by default the hueless ones):
    :data:`ICON_NAME_MAX` letters and digits at most, :data:`ICON_HUE_SHARE` or more of its
    coloured columns within :data:`ICON_HUE_BAND` degrees of their circular median, and no run
    of blank columns :data:`ICON_GAP` crop heights wide between its coloured ones (tabs of a
    menu row; a dim emblem is no gap), not its words: OCR drops spaces in small text and keeps
    them in large (#1575)."""
    n = _alnum_len(text)
    if not (
        n >= min_len
        and sum(ch.isalpha() for ch in text) >= 0.5 * n
        and not _ICON_NAME_BAD.search(text)
        and text.count("[") == text.count("]")
    ):
        return False
    if cols is None:
        return len(text.split()) <= 2
    if n > ICON_NAME_MAX:
        return False
    named = [c for c in cols if c is not None]
    if not named:
        return True
    own = _own_hue(named)
    if sum(_hue_dist(c, own) <= ICON_HUE_BAND for c in named) < ICON_HUE_SHARE * len(named):
        return False
    on = [c is not None for c in cols]
    gaps = blank if blank is not None else [not c for c in on]
    first, last = on.index(True), len(on) - 1 - on[::-1].index(True)
    run = 0
    for x in range(first, last + 1):
        run = run + 1 if gaps[x] else 0
        if run >= ICON_GAP * h:
            return False
    return True


def by_centre[T](
    items: Iterable[T],
    centre: Callable[[T], Any],
    tol: float,
    order: Callable[[T], Any] | None = None,
) -> list[list[T]]:
    """``items`` grouped into rows, top to bottom (#1085 A338): in ``order`` (by default by
    ``centre``), an item whose ``centre`` is within ``tol`` of the centre of the first item
    of the row before joins that row, else it starts one. Each caller keeps its tolerance."""
    rows: list[list[T]] = []
    anchor: Any = 0.0
    for it in sorted(items, key=order or centre):
        cy = centre(it)
        if rows and abs(anchor - cy) <= tol:
            rows[-1].append(it)
        else:
            rows.append([it])
            anchor = cy
    return rows


def _rows(items: list[tuple], tol: float) -> list[list[tuple]]:
    """Group OCR boxes into text rows by vertical centre, each row sorted by x."""
    rows = by_centre(items, lambda i: np.mean([p[1] for p in i[0]]), tol)
    return [sorted(r, key=lambda i: min(p[0] for p in i[0])) for r in rows]


def _row_y(row: list[tuple]) -> float:
    """The vertical centre of a text row's boxes (crop px), an event's ``_row_y`` (#1532)."""
    return float(
        (min(min(p[1] for p in i[0]) for i in row) + max(max(p[1] for p in i[0]) for i in row)) / 2
    )


def _merge_adjacent(items: list[tuple], gap: float) -> list[tuple]:
    """Join OCR boxes of one row that touch (no weapon icon between them).

    OCR sometimes splits one name ("layer" + "ame" for PlayerName); the
    killer and victim boxes are always separated by the weapon icon (~40 px).
    Items are ``(box, text, score, xs)``: joined boxes join their characters' x too.
    """
    out: list[tuple] = []
    for it in items:
        if out:
            prev = out[-1]
            prev_right = max(p[0] for p in prev[0])
            left = min(p[0] for p in it[0])
            if left - prev_right < gap:
                box = [
                    [min(prev[0][0][0], it[0][0][0]), prev[0][0][1]],
                    [max(prev_right, max(p[0] for p in it[0])), prev[0][1][1]],
                    [max(prev_right, max(p[0] for p in it[0])), prev[0][2][1]],
                    [min(prev[0][3][0], it[0][3][0]), prev[0][3][1]],
                ]
                xs = None if prev[3] is None or it[3] is None else [*prev[3], *it[3]]
                out[-1] = (box, prev[1] + it[1], min(prev[2], it[2]), xs)
                continue
        out.append(it)
    return out


def _box_crop(img: np.ndarray, box: list) -> np.ndarray:
    xs, ys = [int(p[0]) for p in box], [int(p[1]) for p in box]
    return img[max(0, min(ys)) : max(ys), max(0, min(xs)) : max(xs)]


_CLAN_RE = re.compile(
    r"^\s*(\[[^\]]{1,8}\]|\^[^\^]{1,8}\^|=[^=]{1,8}=|-[^-]{1,8}-|\*[^*]{1,8}\*)\s*"
)
# Generic words that work from the first row on; no game's phrases belong here: a preset's
# ``kill_words`` lists them ("shot down": "kill", "crashed": "crash", ...)
DEFAULT_KILL_WORDS = {
    "destroyed": "kill",
    "killed": "kill",
    "eliminated": "kill",
    "assist": "assist",
}


def paren_groups(text: str) -> list[tuple[int, int]]:
    """Top-level ``(...)`` spans (OCR full-width parens accepted; an unclosed
    group at the end of the text runs to the end)."""
    out, depth, start = [], 0, -1
    for i, ch in enumerate(text):
        if ch in "(\uff08":
            if depth == 0:
                start = i
            depth += 1
        elif ch in ")\uff09" and depth:
            depth -= 1
            if depth == 0:
                out.append((start, i + 1))
    if depth and start >= 0:
        out.append((start, len(text)))
    return out


def _alnum_len(text: str) -> int:
    """Letters and digits in any script (Korean names count too)."""
    return sum(ch.isalnum() for ch in text)


def _before_group(text: str) -> str:
    """Text before the first ``(`` group (the whole text if there is none)."""
    g = paren_groups(text)
    return text[: g[0][0]] if g else text


def _last_token(text: str) -> str:
    """Name right before a vehicle group: the last token, clan tags dropped."""
    toks = [t for t in re.split(r"\s+", text.strip()) if t]
    while toks and _CLAN_RE.fullmatch(toks[-1] + " "):
        toks.pop()
    return _CLAN_RE.sub("", toks[-1]) if toks else ""


def split_name(text: str) -> tuple[str, str | None]:
    """``"[CLAN] Name (Vehicle)"`` -> ``("Name", "Vehicle")`` (tags stripped)."""
    t = _CLAN_RE.sub("", text.strip())
    groups = paren_groups(t)
    if groups and groups[0][0] > 0:
        a, b = groups[0]
        name = _CLAN_RE.sub("", t[:a].strip()).strip() or _last_token(t[:a])
        return re.sub(r"^[\W_]+", "", name).rstrip(" -_>"), t[a + 1 : b].strip(" )\uff09") or None
    return t.strip(" -_>"), None


# What follows a kill word of a popup line that names who did it: "by Kip", "by: Kip", "by - Kip",
# "by [AB] Kip", or "by" ending the line (the name on the next OCR row); not "by +12", "by 3",
# "by (x2)". OCR may also glue a capitalised name to it ("byKip", not "bystander"; an all-caps
# "BYKIP" is not found). English "by" only: a per-preset by-word is a follow-up (#1582)
_NOT_NAME = r"(?!\+|\d[\d,.]*(?!\w)|[(\uff08]\s*[x\u00d7]?\s*\d)"
_BY_NAME_RE = re.compile(
    rf"\s*by(?:\s*[:\-\u2013.\u2026]*\s*$|\s*[:\-\u2013]?\s+{_NOT_NAME}\S|[:\-\u2013]\s*{_NOT_NAME}\S)",
    re.IGNORECASE,
)
_BY_GLUED_RE = re.compile(r"\s*[Bb]y(?=[A-Z])")
# A line that is scored ("+150", "+ 150", as the popup discovery reads a score) or counted
# ("(x2)", "x2") stays the player's kill though it has "by <word>" ("killed by headshot +150")
_SCORED_RE = re.compile(r"\+\s*\d|(?<![^\W\d_])[x\u00d7]\s*\d+(?!\w)", re.IGNORECASE)
KILL_WORD_GLUE = 7  # kill words this long may be joined to a name on one side
# A chat line's mark before a row's kill word: "Kip: he got killed", "Kip (mod): he got killed",
# "Kip [mod]: he got killed" (OCR also reads it full width)
_SENTENCE_RE = re.compile(r"[^\s:;\uff1a\uff1b]\s*[:;\uff1a\uff1b]")
_CLOCK_RE = re.compile(r"\s*\d{1,2}:\d{2}(?!\d)\s*")
# A clock that starts a row, as OCR may read it: "2:20", "[2:20]", "(2:20)", "#2:20", "2: 20", "2;20"
_LEAD_CLOCK_RE = re.compile(
    r"\s*[\[(\uff08#]?\s*\d{1,3}\s*[:;\uff1a\uff1b]\s*\d{2}(?!\d)\s*[\])\uff09]?\s*"
)


def _is_chat(actor: str) -> bool:
    """Whether the text before a kill word reads as a chat line (:data:`_SENTENCE_RE`). What
    a row starts with is no chat mark: the clock of a log row that stayed alone ("2:20 Kip
    destroyed Alder") or a clan tag's own colon ("[A:B] Kip destroyed Alder"). A colon after
    the tag is one ("[mod]: he got killed"), so the tag stays as one character."""
    clock = _LEAD_CLOCK_RE.match(actor)
    text = actor[clock.end() :] if clock else actor
    return _SENTENCE_RE.search(_CLAN_RE.sub("_", text)) is not None


def _is_bound(text: str, i: int) -> bool:
    """Whether position ``i`` of ``text`` is a word boundary, as in
    :func:`fuzzy_contains`: an end of the text, a character that is no letter
    or digit on either side, a camelCase step ("yA"), a letter/digit step or a character of a
    script written without spaces on either side (#1095). A combining mark belongs to the
    letter before it: no boundary is before a mark, and after one the letter decides."""
    if i <= 0 or i >= len(text):
        return True
    b = text[i]
    j = i - 1
    while j > 0 and is_mark(text[j]):
        j -= 1
    a = text[j]
    if is_mark(b):
        return not a.isalnum()
    if not (a.isalnum() and b.isalnum()):
        return True
    if is_unspaced(a) or is_unspaced(b):
        return True
    return (a.islower() and b.isupper()) or a.isdigit() != b.isdigit()


def kill_text(e: dict[str, Any]) -> str:
    """A kill's ``text``: ``"Kip (Tiger) > Alder (Zeta)"``, each vehicle when it has one."""

    def side(name: str, veh: str) -> str:
        return f"{e.get(name) or ''}{f' ({e[veh]})' if e.get(veh) else ''}"

    return f"{side('killer', 'killer_vehicle')} > {side('victim', 'victim_vehicle')}"


def _join_log_rows(lines: list[tuple]) -> tuple[list[tuple], set[int]]:
    """The entries of a clock-stamped log ("2:20 Kip destroyed" over "Alder (Tank)"): with two
    or more rows that start with a clock, each such row and the rows up to the next one are
    one entry, without the clock. Returns the lines and the indices of the log's lines, also
    those above its first clock (an entry cut off by the scroll)."""
    starts = [k for k, line in enumerate(lines) if _CLOCK_RE.match(line[0])]
    if len(starts) < 2:
        return lines, set()
    out = lines[: starts[0]]
    log = set(range(starts[0]))
    for a, b in zip(starts, [*starts[1:], len(lines)], strict=True):
        part = lines[a:b]
        text = " ".join(line[0] for line in part)
        conf = min(line[1] for line in part)
        log.add(len(out))
        out.append((_CLOCK_RE.sub("", text, count=1), conf, part[0][2], part[0][3]))
    return out, log


class FeedParser:
    """Game-agnostic kill-feed parsing for "feed" regions.

    Two forms are recognised (both from one region crop):

    * a row containing a kill word ("A destroyed B", "A eliminated B"): actor before the
      word, target after it;
    * icon feeds without words, where an entry is a coloured *actor* line and
      a differently coloured *target* line, or two coloured names on one row
      (``"entry": "one_line"`` reads only these; any other ``entry``, such as the
      default ``"auto"``, reads both);
      without a colour map, in a discovered icon feed (``"row_notices": true``), a
      row of two names split by an icon gap is a kill, left name first
      (:meth:`_icon_line`), and so is an entry wrapped onto two rows
      (:meth:`_row_pair`; not with ``one_line``).

    A clock-stamped log's wrapped rows are joined first; only the kill words read them, as a
    log tells much more than kills.

    Team colours come from the preset (``"colors": {"red": "enemy", "blue":
    "ally", ...}``, keyed by the colour names :func:`text_hue` returns). A kill
    is the player's when the actor matches one of the player tags (fuzzy,
    ignoring ``_ . -``). Without the preset's own ``kill_words`` the generic
    :data:`DEFAULT_KILL_WORDS` read the rows, and a ``"Name (group)"`` group of such a row
    fills no ``killer_vehicle`` or ``victim_vehicle``. An icon feed's kill line (``"entry":
    "icon"``) has no words to mistake for one: its names' trailing groups are the vehicles
    (#1349).
    """

    def __init__(self, cfg: dict[str, Any], tags: tuple[str, ...], scale: float) -> None:
        own = cfg.get("kill_words")
        self.words = {k.upper(): v for k, v in (own or DEFAULT_KILL_WORDS).items()}
        # a player popup's line (:meth:`popup_verb`): the generic words and the preset's own
        self.popup_words = {k.upper(): v for k, v in (DEFAULT_KILL_WORDS | dict(own or {})).items()}
        # "Name (Vehicle)": the group of a kill-word row is a vehicle only in a feed whose preset
        # words it (its own kill_words); else it is left out of the event's fields. An icon
        # line's groups are its vehicles (#1349)
        self.vehicles = bool(own)
        self.colors: dict[str, str] = dict(cfg.get("colors") or {})
        # "one_line" or "auto"; older entry names ("two_line", "paren") read as "auto"
        self.entry = "one_line" if cfg.get("entry") == "one_line" else "auto"
        self.tags = tags
        self.scale = scale
        self.row_tol = float(cfg.get("row_tol", 10)) * scale
        self.min_name = int(cfg.get("min_name", 3))
        self.row_notices = bool(cfg.get("row_notices", False))
        self.notice_boxes: list[list] = []  # the last parse's notice rows (crop px)
        self._img: np.ndarray | None = None

    def _team(self, img: np.ndarray, row: list[tuple]) -> str | None:
        hues = [text_hue(_box_crop(img, i[0])) for i in row]
        hues = [h for h in hues if h]
        if not hues:
            return None
        hue = max(set(hues), key=hues.count)
        return self.colors.get(hue, hue)

    def _event(
        self,
        actor: str,
        target: str,
        verb: str,
        a_team: str | None,
        t_team: str | None,
        conf: float,
        raw: str,
        vehicles: bool = False,
    ) -> dict[str, Any] | None:
        """A kill or other event of ``actor`` and ``target``; their ``"Name (group)"`` groups
        are the vehicles with the preset's own kill words or with ``vehicles`` (an icon line)."""
        a_name, a_veh = split_name(actor)
        t_name, t_veh = split_name(target)
        if not (self.vehicles or vehicles):
            a_veh = t_veh = None
        if _alnum_len(t_name) < self.min_name:
            return None
        if verb == "kill" and _alnum_len(a_name) < self.min_name:
            return None
        teamkill = bool(a_team and t_team and a_team == t_team == "ally" and verb == "kill")
        # The player check uses the whole text before the vehicle group: OCR
        # splits names ("Player Name") and glues clan tags to them.
        p_actor, p_target = player_side(_before_group(actor), _before_group(target), self.tags)
        etype = "kill" if verb == "kill" else verb
        text = (
            kill_text(
                {
                    "killer": a_name,
                    "killer_vehicle": a_veh,
                    "victim": t_name,
                    "victim_vehicle": t_veh,
                }
            )
            if verb == "kill"
            else raw[:120]
        )
        # key: actor + vehicle + verb. The target's OCR varies too much ("Churchill
        # VIl" / "M61 shot Churchill Vll" when the colour split fails); repeated
        # kills by one actor are kept apart by exclusive per-frame matching and, when
        # the first row is gone, by a clearly different victim (EventTracker._other_victim).
        key = norm(f"{a_name} {a_veh or ''}:{verb}") if a_name else norm(f"{t_name}:{verb}")
        return {
            "type": etype,
            "key": key,
            "text": text,
            "killer": a_name,
            "victim": t_name,
            "killer_vehicle": a_veh,
            "victim_vehicle": t_veh,
            "killer_team": a_team,
            "victim_team": t_team,
            "teamkill": teamkill,
            "player": p_actor or p_target,
            "player_kill": p_actor and verb == "kill",
            "player_death": p_target and verb in ("kill", "crash"),
            "verb": verb,
            "raw": raw[:160],
            "confidence": round(conf, 3),
        }

    def _word_split(
        self, line: str, words: dict[str, str] | None = None
    ) -> tuple[str, str, str] | None:
        """(actor, target, verb) around the longest kill word of ``line`` (of ``words``, the
        feed's :attr:`words` when None), or None.

        A kill word matches whole words only (case ignored): a word of fewer
        than :data:`KILL_WORD_GLUE` letters starts and ends at a word boundary of
        :func:`_is_bound`, so "assist" is not found in "assistance" or "killed"
        in "skilled" but is in "PlayerAssistFoe". A longer one needs a boundary
        on one side only, since OCR often joins a name to it ("Ashdestroyed
        Kip", "Kiphas crashed"). Latin, Greek and Cyrillic accents are left out of the line and
        the words when they are compared ("ELIMINE" is "ÉLIMINÉ"); the names keep theirs.
        """
        bare, at = strip_accents_mapped(line)
        for word, verb in sorted((words or self.words).items(), key=lambda kv: -len(kv[0])):
            word = strip_accents(word)
            pat = r"\s+".join(map(re.escape, word.split()))
            glue = len(word.replace(" ", "")) >= KILL_WORD_GLUE
            for m in re.finditer(pat, bare, re.IGNORECASE):
                a, b = _is_bound(bare, m.start()), _is_bound(bare, m.end())
                if (a or b) if glue else (a and b):
                    start, end = m.start(), m.end()
                    if at is not None:  # back to the line as read
                        start = at[start]
                        end = at[end] if end < len(at) else len(line)
                    return line[:start].strip(), line[end:].strip(), verb
        return None

    def _icon_line(
        self, img: np.ndarray, names: list[tuple], line: str, conf: float
    ) -> tuple[dict[str, Any] | None, bool]:
        """A kill from an icon kill line ("name [weapon icon] name", no kill word) when the
        preset maps no colours to teams and its feed has ``row_notices`` (a feed discovery
        found as an icon feed): exactly two name boxes ``names`` at least
        :data:`ICON_PAIR_GAP` text heights apart, or one box split by :func:`icon_split` (or, when
        :func:`icon_gap` finds no gap, by :func:`plate_split`, #1789: its kill is flagged
        ``_plate``, and a row it makes no kill of has no icon gap). The
        left name is the killer (the usual order); both must read as names
        (:func:`_icon_name`: by their text, and for a one-box line their columns' colours too). Returns the kill (or
        None) and whether the row has an icon gap (one :func:`icon_split` rejects, for want of an
        unread shape or names, still has it). The colours (:func:`text_hue` of a box,
        or the name's side of :func:`icon_split`) are kept as ``killer_hue`` and
        ``victim_hue``. A line :func:`icon_split` cut by width at an unspaced break
        (``by_width``) is judged by the text only, as a pair of boxes. ``_wide``: the names as
        the cut by width gives them (:attr:`IconSplit.wide`; a pair of boxes: their own), which
        the tracker also tells reads of one line by (identity only, #1596); left out when that
        cut makes no kill (a side no name or too short, as before #1575). ``names`` are ``(box, text, score, xs)``; ``xs`` (the characters'
        x in ``img``, or None) cut a one-box line (#1575)."""
        if not names:
            return None, False
        if len(names) > 2:  # menu rows ("ZUNO | KARVE | TESSAMINEX"), no name pair
            return None, False
        plate = False  # split by plate_split: a row it makes no kill of stays a notice
        if len(names) == 2:
            (ba, ta, *_), (bb, tb, *_) = names
            h = float(np.median([max(p[1] for p in b) - min(p[1] for p in b) for b in (ba, bb)]))
            if min(p[0] for p in bb) - max(p[0] for p in ba) < ICON_PAIR_GAP * h:
                return None, False
            ca, cb = _box_crop(img, ba), _box_crop(img, bb)
            ha, hb = text_hue(ca), text_hue(cb)
            cols_a = cols_b = blank_a = blank_b = None  # two name boxes: judged by their text only
            h_a = h_b = 0.0
            wide = (ta, tb)
        else:
            box, text, _, xs = names[0]
            crop = _box_crop(img, box)
            x0 = max(0, min(int(p[0]) for p in box))
            local = None if xs is None else [x - x0 for x in xs]
            gap = icon_gap(crop)
            if gap is None:  # an icon on a coloured plate? (#1789)
                sp = None if local is None else plate_split(crop, text, local)
                if sp is None:
                    return None, False
                plate = True
            else:
                sp = icon_split(crop, text, local, gap)
                if sp is None:  # a gap, but no kill: no notice either
                    return None, True
            ta, tb, ha, hb, cols_a, cols_b, blank_a, blank_b, by_width, wide = sp
            if by_width:  # cut by width: judged by the text only, as before #1575 (#1596)
                cols_a = cols_b = blank_a = blank_b = None
            h_a = h_b = crop.shape[0]
        ta, tb = ta.strip(), tb.strip()
        if not (
            _icon_name(ta, self.min_name, cols_a, h_a, blank_a)
            and _icon_name(tb, self.min_name, cols_b, h_b, blank_b)
        ):
            return None, not plate
        ev = self._event(ta, tb, "kill", None, None, conf, line, vehicles=True)
        if ev:
            ev |= {"killer_hue": ha, "victim_hue": hb, "entry": "icon"}
            if plate:  # no kill where the region reads like chat (OcrInterpretation._drop_chat)
                ev["_plate"] = True
            # the names as cut by width, for the tracker only (EventTracker.see, #1596), when
            # that cut makes a kill as before #1575: both sides names by their text and long
            # enough once their groups are split off (as _event checks them)
            wl, wr = (x.strip() for x in wide)
            pair = tuple(split_name(x)[0] for x in (wl, wr))
            if (
                _icon_name(wl, self.min_name)
                and _icon_name(wr, self.min_name)
                and all(_alnum_len(x) >= self.min_name for x in pair)
            ):
                ev["_wide"] = pair
        return ev, ev is not None or not plate

    def popup_verb(self, line: str) -> str | None:
        """The verb of a line of the player's own popup (a ``player_popup`` region: "Unit
        destroyed +12"): that of its longest kill word, of :data:`DEFAULT_KILL_WORDS` and the
        preset's own ``kill_words`` (whole words, as :meth:`_word_split`), or None. Who did it
        needs no name: the popup tells the player what they did. A kill word followed by "by"
        and a word ("Foe downed by Kip") says the player was killed: None, so the line is a
        notice, not their kill, unless it also has points or a count ("... +150", "(x2)": a
        kill of the player, #1576). An assist keeps its verb."""
        sp = self._word_split(line, self.popup_words)
        if sp is None:
            return None
        if (
            sp[2] == "kill"
            and (_BY_NAME_RE.match(sp[1]) or _BY_GLUED_RE.match(sp[1]))
            and not _SCORED_RE.search(line)
        ):
            return None
        return sp[2]

    def parse(
        self,
        img: np.ndarray,
        items: list[tuple[list, str, float]],
        xs: list[list[float] | None] | None = None,
    ) -> list[dict[str, Any]]:
        """Events (dicts with ``type`` and ``key``) for one OCR'd feed crop; ``xs``: per item
        the x of each character of its text (crop px) or None (#1575). Each event has its row's
        vertical centre in crop px as ``_row_y`` (:func:`_row_y`; the first row of an entry of
        two rows), which tells the log rows of a region that reads like chat (#1532)."""
        self._img = img
        at = xs if xs is not None and len(xs) == len(items) else [None] * len(items)
        rows = _rows([(i[0], i[1], i[2], x) for i, x in zip(items, at, strict=True)], self.row_tol)
        lines = [
            (
                " ".join(i[1] for i in r).strip(),
                float(np.mean([i[2] for i in r])),
                self._team(img, r),
                r,
            )
            for r in rows
        ]
        lines, log = _join_log_rows(lines)
        out: list[dict[str, Any]] = []
        used: set[int] = set()
        gapped: set[int] = set()  # rows split by an icon gap that made no kill
        for k, (line, conf, team, row) in enumerate(lines):
            sp = self._word_split(line)
            if sp is None:
                continue
            actor, target, verb = sp
            if verb in ("kill", "assist", "crash") and _is_chat(actor):
                used.add(k)  # no other form reads it either
                continue
            if verb in ("crash",):
                actor, target = "", actor
            ev = self._event(actor, target, verb, team, None, conf, line)
            if ev:
                if k in log and verb == "kill":  # two kills of one actor stay on screen long
                    ev["entry"] = "text"
                ev["_row_y"] = _row_y(row)
                out.append(ev)
                used.add(k)
        if self.entry == "auto":
            k = 0
            while k < len(lines) - 1:
                if k in used or k + 1 in used:
                    k += 1
                    continue
                (a, ca, ta, _), (b, cb, tb, _) = lines[k], lines[k + 1]
                teams = {"ally", "enemy", "squad", "self"}
                if (
                    ta in teams
                    and tb in teams
                    and ta != tb
                    and {ta, tb} != {"ally", "squad"}
                    and {ta, tb} != {"ally", "self"}
                    and {ta, tb} != {"squad", "self"}
                ):
                    # actor line may end with the weapon after the icon: keep the name
                    ev = self._event(a, b, "kill", ta, tb, min(ca, cb), f"{a} | {b}")
                    if ev:
                        ev["_row_y"] = _row_y(lines[k][3])
                        out.append(ev)
                        used |= {k, k + 1}
                        k += 2
                        continue
                k += 1
        for k, (line, conf, _, row) in enumerate(lines):
            if k in used:
                continue
            names = _merge_adjacent([i for i in row if len(norm(i[1])) >= 2], gap=14 * self.scale)
            if not self.colors:
                if self.row_notices:  # a discovered icon feed
                    ev, gap = self._icon_line(img, names, line, conf)
                    if ev:
                        ev["_row_y"] = _row_y(row)
                        out.append(ev)
                        used.add(k)
                    elif gap:
                        gapped.add(k)
                continue
            if len(names) < 2:
                continue
            ka = self._team(img, [names[0]])
            kb = self._team(img, [names[-1]])
            if ka and kb and ka != kb and {ka, kb} <= {"ally", "enemy", "squad", "self"}:
                ev = self._event(names[0][1], names[-1][1], "kill", ka, kb, conf, line)
                if ev:
                    ev["_row_y"] = _row_y(row)
                    out.append(ev)
                    used.add(k)
        if self.row_notices and not self.colors and self.entry == "auto":
            k = 0
            while k < len(lines) - 1:
                ev = None
                if not ({k, k + 1} & (used | log)) and k + 1 not in gapped:
                    ev = self._row_pair(img, lines[k], lines[k + 1])
                if ev:
                    out.append(ev)
                    used |= {k, k + 1}
                    k += 2
                else:
                    k += 1
        if self.row_notices:
            out += self._row_notices(lines, used | gapped | log)
        return out

    def _row_pair(self, img: np.ndarray, top: tuple, below: tuple) -> dict[str, Any] | None:
        """A kill from an icon feed's entry wrapped onto two rows (#1601), or None: ``top``
        reads a name, one ``(...)`` group and a trailing part with no bracket of its own (no
        victim), ``below`` a name and one group with nothing after it but closing punctuation
        (a leading clan tag allowed on both). ``below`` lies right under ``top``
        (:data:`PAIR_ROW_GAP`, :data:`PAIR_ROW_OVERLAP`), their left or right edges line up
        (:data:`PAIR_ALIGN`) and their text heights are alike (:data:`PAIR_HEIGHT`); neither row
        has a kill word or reads as chat. The top row is the killer, as in one row. Rows are
        ``(text, confidence, team, boxes)`` of :meth:`parse`."""
        (t1, c1, _, r1), (t2, c2, _, r2) = top, below

        def ys(row: list[tuple]) -> tuple[float, float]:
            return min(p[1] for i in row for p in i[0]), max(p[1] for i in row for p in i[0])

        def xs(row: list[tuple]) -> tuple[float, float]:
            return min(p[0] for i in row for p in i[0]), max(p[0] for i in row for p in i[0])

        def height(row: list[tuple]) -> float:
            return float(
                np.median([max(p[1] for p in i[0]) - min(p[1] for p in i[0]) for i in row])
            )

        h1, h2 = height(r1), height(r2)
        if min(h1, h2) <= 0 or max(h1, h2) > PAIR_HEIGHT * min(h1, h2):
            return None
        h = float(np.median([max(p[1] for p in i[0]) - min(p[1] for p in i[0]) for i in r1 + r2]))
        gap = ys(r2)[0] - ys(r1)[1]
        if not -PAIR_ROW_OVERLAP * h <= gap <= PAIR_ROW_GAP * h:
            return None
        (l1, e1), (l2, e2) = xs(r1), xs(r2)
        if abs(l1 - l2) > PAIR_ALIGN * h and abs(e1 - e2) > PAIR_ALIGN * h:
            return None
        if any(self._word_split(t) or _is_chat(t) for t in (t1, t2)):
            return None

        def parts(text: str, victim: bool = False) -> tuple[str, str, str] | None:
            """The name before the row's only group, what follows the group and the row's text
            (from the name on when a tag word was dropped). On the victim's row (``victim``) a
            name of three words whose first is tag-shaped (:func:`_tag_word`) is the other two:
            a clan tag between two icons, which OCR drops, read with spaces kept."""
            t = _CLAN_RE.sub("", text.strip())
            groups = paren_groups(t)
            if len(groups) != 1 or groups[0][0] == 0:
                return None
            a, b = groups[0]
            name = t[:a].strip()
            words = name.split()
            if victim and len(words) == 3 and _tag_word(words[0]):
                name = " ".join(words[1:])
                text = f"{name} {t[a:]}"
            return (name, t[b:], text) if _icon_name(name, self.min_name) else None

        p1, p2 = parts(t1), parts(t2, victim=True)
        if p1 is None or p2 is None:
            return None
        tail = p1[1]
        if not _alnum_len(tail) or any(ch in _BRACKETS for ch in tail):
            return None
        if not _CLOSING_RE.fullmatch(p2[1]):
            return None
        ev = self._event(t1, p2[2], "kill", None, None, min(c1, c2), f"{t1} | {t2}", vehicles=True)
        if ev and p2[2] != t2:
            # a dropped tag word may be part of a player tag: check the rows as read too, as
            # the one-row path checks the whole text before the vehicle group
            p_actor, p_target = player_side(_before_group(t1), _before_group(t2), self.tags)
            ev["player"] = ev["player"] or p_actor or p_target
            ev["player_kill"] = ev["player_kill"] or p_actor
            ev["player_death"] = ev["player_death"] or p_target
        if ev:

            def hue(row: list[tuple]) -> str | None:
                (x0, x1), (y0, y1) = xs(row), ys(row)
                return text_hue(_box_crop(img, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))

            # ``_pair``: a two-row entry, which stays longer (tracker.PAIR_ROW_S)
            ev |= {"killer_hue": hue(r1), "victim_hue": hue(r2), "entry": "icon", "_pair": True}
        return ev

    def _row_notices(self, lines: list[tuple], skip: set[int]) -> list[dict[str, Any]]:
        """Notices from feed rows that made no event and have no icon gap (not in
        ``skip``): a name and text ("Kip has left the game"), at least two words of which
        4 or more letters, 60% of the characters letters (as notice regions read). Their
        boxes are kept in ``notice_boxes`` for the menu test (kill rows stay out of it: a
        full feed is no menu)."""
        out = []
        self.notice_boxes = []
        for k, (line, conf, _, row) in enumerate(lines):
            if k in skip or len(line.split()) < 2 or not notice_letters(line):
                continue
            h = float(np.median([max(p[1] for p in i[0]) - min(p[1] for p in i[0]) for i in row]))
            self.notice_boxes += [i[0] for i in row]
            out.append(
                {
                    "type": "notice",
                    "key": norm(line),
                    "text": line[:120],
                    "confidence": round(conf, 3),
                    "text_h": round(h / self.scale),
                    "unknown": True,
                    "_row_y": _row_y(row),
                }
            )
        return out
