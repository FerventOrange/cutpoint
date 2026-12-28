"""The OCR read and its interpretation (split from ``killfeed.py``, #1085 A347).

:class:`OcrReader` OCRs the HUD regions of each decoded frame into :class:`FrameRec`
records; :class:`OcrInterpretation` (through :class:`Interpreter` per region) turns them into
events.
"""

from __future__ import annotations

import difflib
import logging
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np

from cutpoint.events.feed_parser import (
    FeedParser,
    _alnum_len,
    _fold,
    _rows,
    by_centre,
    fuzzy_contains,
    norm,
    similar,
)
from cutpoint.events.menu_rules import (
    MENU,
    StillRuns,
    _clear_cells,
    _grey,
    _log_menu_frames,
    _still_rect,
    _thumb_bgr,
    _union,
    feed_stacks,
    menu_rules,
    staying_spans,
    still_stretches,
)
from cutpoint.events.menu_rules import logger as menu_logger
from cutpoint.events.menu_spans import merge_menu_frames
from cutpoint.events.ocr_engine import OcrEngine
from cutpoint.events.picture import FULL, Picture, frame_picture
from cutpoint.events.regions import (
    HudPreset,
    RefMap,
    Region,
    letters,
    marker_seen,
    ref_map,
    scaled,
)
from cutpoint.events.score_readout import ScoreTracker
from cutpoint.events.styles import STYLE_ROW, kept_rows, row_size, style_bands
from cutpoint.events.text import alnum_tokens, alnum_words, is_mark, notice_letters, strip_accents
from cutpoint.events.tracker import (
    FUZZY,
    KILL_REREAD_GAP_S,
    KILL_ROW_S,
    LINE_ENTRIES,
    PERSIST_S,
    REPLAY_MIN_LETTERS,
    EventTracker,
    collapse_banner_bursts,
    learn_announcements,
    mark_replay_kills,
    merge_kill_reads,
    replay_spans,
)

if TYPE_CHECKING:
    from cutpoint.events.killfeed import OcrParams

logger = logging.getLogger(__name__)

MIN_TEXT_SCORE = 0.6  # recognised text below this score is dropped

# Chat overlays (Twitch VODs): a discovered "feed" region that shows this many text lines per
# hour of footage is chat, not a kill feed. The limits apply to the lines once their close OCR
# variants are merged (:func:`merged_lines`, #1611). Measured on real footage, merged: chat about
# 10600-34000 lines/h, the busiest event logs about 2400-4300 (9406 before the merge); a quiet
# chat panel can read in that range too (2404 after the merge), kill feeds and game logs 30-2200
# distinct. Neither the share of frames with text nor colons or name counts separate them.
CHAT_LINES_PER_HOUR = 6000  # at or above: label "chat" (no events)
CHAT_UNSURE_LINES_PER_HOUR = 3000  # from here up to CHAT_LINES_PER_HOUR: stays "feed", warned
# A short sample says too little (a menu in the region can read as many lines in minutes):
# at least 10 minutes of footage.
CHAT_MIN_FOOTAGE_S = 600.0
# A real kill feed turns most of its lines into kills; a chat panel read as a feed read 3 kills
# over 549 merged lines, one of them a false plate kill (#1793). In a region whose kills (read by
# any rule, not only plate_split) are under PLATE_MIN_KILL_SHARE of its merged lines, the kills
# only plate_split read (``_plate``) are dropped; that needs more than 50 merged lines per plate
# kill. Kills over merged lines, measured: plate feed 47%, icon feed 7.6%, text log 12%, sparse
# chat panel 0.55%; 0.02 is the geometric midpoint of the icon feed's and the chat panel's.
# Notice regions read no kills (0 of 61 lines) and hold no plate kills.
PLATE_MIN_KILL_SHARE = 0.02
CHAT_MIN_CONF = 0.6  # text boxes read less surely are not counted
CHAT_MIN_CHARS = 3  # nor those with fewer letters and digits
# A row that stays on screen is read again on every frame, each read garbled a little
# differently: those variants are one line (:func:`merged_lines`, #1611). A line joins a
# group whose first line it matches by CHAT_MERGE_SIMILAR (difflib ratio) when the group last
# got a line at most CHAT_MERGE_WITHIN_S before it was first read, trying the likeliest groups
# first (CHAT_MERGE_TRIES). A region's rows and bands count the groups of the region's lines.
# Measured: a busy game log of 1782 distinct lines in 11 min was 813 groups (9406 -> 4291
# lines/h); chat lines are varied text and stay apart. Cost per footage hour, once per region:
# about 1 s for that log, 7 s for chat of 40000 short lines/h, 23 s for chat of 20000 lines/h of
# 60-120 characters (62 s with 32 tries instead of 4, the same groups on that log).
CHAT_MERGE_SIMILAR = 0.8
CHAT_MERGE_WITHIN_S = 20.0
CHAT_MERGE_BINS = 127  # character count bins of the quick test (ASCII letters and digits apart)
CHAT_MERGE_TRIES = 4  # difflib ratios per line at most, the likeliest groups first
LOG_MIN_LINES = 3  # a kept band of a chat region has this many lines: a row that never changes is no log (#1532)
# Feed rows read as notices (``row_notices``) that stay longer than this are no feed lines but
# text that stays in the feed's area (a lobby line: "We're estimating your chances to win..."
# for 49 s in one VOD); feed lines scroll out within seconds (kill lines and notices
# there: up to 10 s).
ROW_NOTICE_MAX_S = 20.0
# Two words that come back this often with neither ever seen with another name are a label
# ("Target | Marked"), not two players: a replay shows a kill twice at most
LABEL_REPEATS = 3
# A system line of the feed ("friendly fire is now active") read as a kill row with the names
# cut in the wrong place. The same line read as a notice recurs, a kill's two names do not read
# like it: a notice text that comes back NOTICE_LINE_REPEATS times in one region (reads at least
# NOTICE_LINE_APART_S apart, each similar to the first, :data:`NOTICE_LINE_SIMILAR`) is a system
# line, and a kill in that region whose two names joined read like it (at least
# NOTICE_LINE_MIN_CHARS letters and digits) is that line. Measured on gameplay footage: 12 of 270
# kill rows were such a line; no real kill row was. A notice that is a kill's own row (read as a
# notice when the icon gap was missed) does not count.
NOTICE_LINE_REPEATS = 5
NOTICE_LINE_APART_S = 10.0
NOTICE_LINE_SIMILAR = 0.7
NOTICE_LINE_MIN_CHARS = 12


def _moving(e: dict[str, Any], det: set[str], scale: float = 1.0) -> bool:
    """Whether a text line moved on screen (:attr:`MenuParams.text_move_px`): read at least
    :attr:`MenuParams.text_move_reads` times, its height spans at least
    :attr:`MenuParams.text_move_px` reference px times ``scale`` (the picture's,
    :mod:`cutpoint.events.picture`: 1 for 16:9 footage), and it never had a keep frame. A line
    of a region without a det gate (``det``: the names of those with one) has no keep frames, so
    it never counts as moving."""
    lo, hi, n = e.get("_y", (0.0, 0.0, 0))
    return (
        e.get("region") in det
        and n >= MENU.text_move_reads
        and hi - lo >= MENU.text_move_px * scale
        and not e.get("_kept")
    )


def _two_hues(e: dict[str, Any]) -> bool:
    """Whether a kill line's names have two team colours, which labels and menu rows do not."""
    hues = {e.get("killer_hue"), e.get("victim_hue")}
    return len(hues) == 2 and not hues & {None, "white"}


def _feed_changed(
    t0: float, spans: Iterable[Iterable[float]], onsets: Iterable[float], together: int
) -> bool:
    """Whether a feed event first read at ``t0`` on menu frames shows the feed changed (#1531):
    first read more than :attr:`MenuParams.static_feed_guard_s` after its menu span (``spans``,
    ``[start, end]``) began and after every screen opening (``onsets``), and fewer than
    :attr:`MenuParams.text_together` feed events of its region were first read on that frame
    (``together``, itself included). A menu drawn over the feed opens with all its rows at
    once; a feed adds one or two (a double kill)."""
    guard = MENU.static_feed_guard_s
    return (
        together < MENU.text_together
        and any(a + guard < t0 <= b for a, b in spans)
        and not any(0 <= t0 - o <= guard for o in onsets)
    )


def _phrase_end(text: str, last: str) -> int:
    """Where in ``text`` the first read of ``last`` (a phrase's last word, as :func:`norm` gives
    it) ends, or -1: found in the :func:`norm` form of a run of letters and digits, and mapped
    back to ``text`` though NFKC or case folding changed it (fullwidth letters, decomposed
    accents, "ß" read as "SS"); the marks after the end belong to it (#1095). Latin, Greek and
    Cyrillic accents are left out of both, as :func:`fuzzy_contains` leaves them out."""
    last = strip_accents(last)
    for a, b, form in alnum_tokens(text):
        at = strip_accents(form).find(last)
        if at < 0:
            continue
        need = at + len(last)
        if text.isascii():
            return a + need
        end = next(
            j for j in range(a + 1, b + 1) if len(strip_accents(alnum_words(text[a:j]))) >= need
        )
        while end < len(text) and is_mark(text[end]):
            end += 1
        return end
    return -1


class Interpreter:
    """Turns OCR results of one region into tracked events."""

    def __init__(
        self,
        params: OcrParams,
        scale: float,
        preset: HudPreset | None = None,
        text_scale: float = 1.0,
    ) -> None:
        self.params = params
        # frame px per reference px of text: reference px (``min_text_h``, row tolerances,
        # gaps) are for a picture that fills the reference, so they are times the scale of the
        # source's picture in it (:mod:`cutpoint.events.picture`, #1533, #1565)
        self.scale = scale * text_scale
        # per region its crop's left and top in frame px and the frame's RefMap (``ref_box``):
        # set by :class:`OcrInterpretation`; unknown text lines get their height on screen
        # (``_y``: lowest and highest row centre in reference px and the number of reads), for
        # the menu test's moving lines (:attr:`MenuParams.text_move_px`); feed events get their
        # row's centre in reference px (``_row_y``, for the log rows of a chat region, #1532)
        self.ref: Mapping[str, tuple[float, float, RefMap]] = {}
        self.text_scale = text_scale
        self.preset = preset
        self.phrases = preset.phrases if preset else ()
        self.tags = tuple(
            dict.fromkeys([*params.player_tags, *(preset.player_tags if preset else ())])
        )
        self.tracker = EventTracker(PERSIST_S, FUZZY)
        # short big-text lines with digits ("4 VS 5"), which make no event: tracked apart for
        # :func:`learn_announcements` only, so the menu test and the kill and feed rules never
        # see them
        self.digits = EventTracker(PERSIST_S, FUZZY)
        self.feed = FeedParser(preset.feed if preset else {}, self.tags, self.scale)

    def drop_labels(self) -> None:
        """Forget the icon kills that are no kills by how they behave: a line that stays
        unbroken longer than :data:`ROW_NOTICE_MAX_S`, and two words that come back
        :data:`LABEL_REPEATS` times with neither ever seen with another name. Lines with two
        team colours stay (:func:`_two_hues`): two kills of one pair can follow each other."""
        tracker = self.tracker
        lines = [e for e in tracker.events if e["type"] == "kill" and e.get("entry") == "icon"]
        # The name test of a line depends on its (killer, victim) only, so it is made once per
        # distinct pair, and each name comparison once (#1085, A703: it was every line with
        # every other, twice). Lines are not bucketed by killer: a misread killer still matches.
        counts = Counter((e["killer"], e["victim"]) for e in lines)
        same_memo: dict[tuple[str | None, str | None], bool] = {}
        side_memo: dict[tuple[str | None, str | None], bool] = {}
        verdicts: dict[tuple[str, str], bool] = {}

        def same(a: str | None, b: str | None) -> bool:
            if (a, b) not in same_memo:
                same_memo[a, b] = tracker._nested(a, b) or tracker._misread(a, b)
            return same_memo[a, b]

        def same_side(a: str | None, b: str | None) -> bool:
            """One side of :meth:`EventTracker._same_line`."""
            if (a, b) not in side_memo:
                side_memo[a, b] = same(a, b) or similar(a or "", b or "") >= tracker.fuzzy
            return side_memo[a, b]

        def names_label(p: tuple[str, str]) -> bool:
            if p not in verdicts:
                # :meth:`EventTracker._same_line` of two lines with these names
                repeats = {q for q in counts if same_side(p[0], q[0]) and same_side(p[1], q[1])}
                verdicts[p] = sum(counts[q] for q in repeats) >= LABEL_REPEATS and not any(
                    same(n, o) for q in counts if q not in repeats for n in p for o in q
                )
            return verdicts[p]

        def label(e: dict[str, Any]) -> bool:
            if _two_hues(e):
                return False
            runs = _runs(e["_times"], MENU.static_feed_guard_s)
            if max(run[-1] - run[0] for run in runs) > ROW_NOTICE_MAX_S:
                return True
            return names_label((e["killer"], e["victim"]))

        gone = {id(e) for e in lines if label(e)}
        tracker.events = [e for e in tracker.events if id(e) not in gone]

    def drop_notice_kills(self) -> None:
        """Forget the kills that are a system line read as a kill row (see
        :data:`NOTICE_LINE_REPEATS`)."""
        tracker = self.tracker
        lines: dict[Any, list[list[Any]]] = {}  # region -> [first text, texts, read times]
        kills = [e for e in tracker.events if e["type"] == "kill"]

        def own_row(e: dict[str, Any], text: str) -> bool:
            """Whether the notice is the row of a kill in its region, read without the icon gap."""
            return any(
                k.get("region") == e.get("region")
                and e["t"] - KILL_ROW_S <= k["t"] <= e["end"] + KILL_ROW_S
                and _row_text_ratio(k, text) >= NOTICE_LINE_SIMILAR
                for k in kills
            )

        for e in sorted((e for e in tracker.events if e["type"] == "notice"), key=lambda e: e["t"]):
            text = _fold(e.get("text") or "")
            if len(text) < NOTICE_LINE_MIN_CHARS or own_row(e, text):
                continue
            if e.get("unknown") and e.get("sightings", 1) < 2:
                continue
            for line in lines.setdefault(e.get("region"), []):
                if difflib.SequenceMatcher(None, line[0], text).ratio() >= NOTICE_LINE_SIMILAR:
                    line[1].add(text)
                    if e["t"] - line[2][-1] >= NOTICE_LINE_APART_S:
                        line[2].append(e["t"])
                    break
            else:
                lines[e.get("region")].append([text, {text}, [e["t"]]])
        recurring = {
            region: {t for line in found if len(line[2]) >= NOTICE_LINE_REPEATS for t in line[1]}
            for region, found in lines.items()
        }

        def system_line(e: dict[str, Any]) -> bool:
            names = _fold(e.get("killer") or "") + _fold(e.get("victim") or "")
            return len(names) >= NOTICE_LINE_MIN_CHARS and any(
                difflib.SequenceMatcher(None, names, t).ratio() >= NOTICE_LINE_SIMILAR
                for t in recurring.get(e.get("region"), ())
            )

        tracker.events = [e for e in tracker.events if not (e["type"] == "kill" and system_line(e))]

    def _phrases(self, t: float, region: Region, text: str, conf: float) -> bool:
        """Phrase matches, keeping only the longest of nested matches
        ("TARGET DESTROYED", not also "DESTROYED"); the text after the
        phrase is kept as ``detail`` ("by -XMPL- Pinecone4711 (Strv m/40L)")."""
        hits = [ph for ph in self.phrases if fuzzy_contains(text, ph, FUZZY)]
        hits = [ph for ph in hits if not any(ph != o and norm(ph) in norm(o) for o in hits)]
        for ph in hits:
            end = _phrase_end(text, norm(ph).split()[-1])
            detail = text[end:].strip(" :.-")[:80] if end >= 0 else ""
            self.tracker.see(
                t,
                "banner",
                ph,
                text=ph,
                raw=text[:120],
                detail=detail,
                confidence=round(conf, 3),
                region=region.name,
            )
        return bool(hits)

    def handle(
        self,
        t: float,
        region: Region,
        img: np.ndarray,
        items: list[tuple[list, str, float]],
        xs: list[list[float] | None] | None = None,
    ) -> None:
        """Interpret OCR ``items`` of ``region`` (crop ``img``) at time ``t``: feeds,
        banners, notices, big text and the player's own popup (:meth:`_popup_line`). A "score"
        region makes no text event: its reads go to :class:`ScoreTracker` only. ``xs``: per
        item its characters' x (crop px) or None, for a feed's icon lines."""
        if not items or region.kind == "score":
            return
        if region.kind == "replay":
            # a replay or killcam marker the vision HUD map pointed at: text there means a
            # replay is on screen (one event per stretch; what it says does not matter)
            # each OCR item on its own: a feed row that reaches into the box is no marker
            # (or, when none is, the items of one row joined: a marker read in parts)
            cap = 2 * len(letters(region.marker))

            def marked(text: str) -> bool:
                return sum(ch.isalpha() for ch in text) >= REPLAY_MIN_LETTERS and (
                    not region.marker
                    or (len(letters(text)) <= cap and marker_seen(text, region.marker))
                )

            hits = [i[1] for i in items if marked(i[1])]
            if not hits and len(items) > 1:
                joined = (" ".join(i[1] for i in row) for row in _rows(items, 12 * self.scale))
                hits = [text for text in joined if marked(text)]
            line = " ".join(hits).strip()
            if line:
                self.tracker.see(
                    t,
                    "replay",
                    "replay",
                    text=line[:40],
                    confidence=round(float(np.mean([i[2] for i in items])), 3),
                    region=region.name,
                )
            return
        if region.kind == "feed":
            ref = self.ref.get(region.name)
            for ev in self.feed.parse(img, items, xs):
                if ref is None:
                    ev.pop("_row_y", None)
                elif "_row_y" in ev:  # its row in reference px (#1532)
                    ev["_row_y"] = _plain(ref[2].ref_y(ref[1] + ev["_row_y"]))
                # exclusive: identical rows on screen at once are separate kills
                self.tracker.see(
                    t, ev.pop("type"), ev.pop("key"), exclusive=True, region=region.name, **ev
                )
            return
        min_h = region.min_text_h * self.scale
        rows = _rows(items, 12 * self.scale)
        for row in rows:
            h = float(np.median([max(p[1] for p in i[0]) - min(p[1] for p in i[0]) for i in row]))
            if region.kind in ("bigtext", "banner") and h < min_h:
                continue
            line = " ".join(i[1] for i in row).strip()
            c = float(np.mean([i[2] for i in row]))
            if region.kind == "player_popup" and self._popup_line(t, region, line, c):
                continue
            if self._phrases(t, region, line, c):
                continue
            if region.kind == "bigtext" and h < 1.4 * min_h:
                continue  # unknown text must be really big to count as a banner
            etype = "notice" if region.kind in ("notice", "player_popup") else "bigtext"
            tracker = self.tracker
            if not notice_letters(line):
                if etype == "notice" or not any(ch.isdigit() for ch in line):
                    continue  # ranges, reticle marks; numbers in a notice are never learned
                tracker = self.digits  # numbers: no event unless learned as an announcement
            tracker.see(
                t,
                etype,
                norm(line),
                text=line[:120],
                confidence=round(c, 3),
                region=region.name,
                text_h=round(h / self.scale),
                unknown=True,
            )
            ref = self.ref.get(region.name)
            if ref is not None and tracker.touched:  # the event just seen
                boxes = [ref_box(i[0], ref) for i in row]
                y = (min(b[1] for b in boxes) + max(b[3] for b in boxes)) / 2
                e = tracker.touched[-1]
                lo, hi, n = e.get("_y", (y, y, 0))
                e["_y"] = (min(lo, y), max(hi, y), n + 1)

    def _popup_line(self, t: float, region: Region, line: str, conf: float) -> bool:
        """A line of the player's own popup (a ``player_popup`` region) with a kill word
        (:meth:`FeedParser.popup_verb`): a ``kill`` of the player, or an ``assist``, tracked as a
        feed row is (one line seen again is one event, also when a counter grows in it:
        "(x2)" counts no second kill; two such lines on screen at once are two). Its other
        lines are read as a notice region's are. Returns whether the line made an event."""
        verb = self.feed.popup_verb(line)
        if verb not in ("kill", "assist"):
            return False
        self.tracker.see(
            t,
            verb,
            norm(line),
            exclusive=True,
            text=line[:120],
            raw=line[:160],
            killer="",
            victim="",
            verb=verb,
            player=True,
            player_kill=verb == "kill",
            player_death=False,
            entry="popup",
            confidence=round(conf, 3),
            region=region.name,
        )
        return True


def _killer_unreadable(e: dict[str, Any]) -> bool:
    """Whether a feed kill's killer name holds no letter or digit."""
    return not any(ch.isalnum() for ch in str(e.get("killer") or ""))


def _row_text_ratio(k: dict[str, Any], text: str, raws: bool = False) -> float:
    """How alike (difflib ratio) the folded notice ``text`` (:func:`_fold`) is to the row of
    the kill ``k``: its two names joined, folded, and with ``raws`` also each raw read of the
    row (``_raws``, ``raw``), the best of them."""
    rows = [_fold(k.get("killer") or "") + _fold(k.get("victim") or "")]
    if raws:
        rows += [_fold(r) for r in (*k.get("_raws", ()), k.get("raw") or "") if r]
    return max(difflib.SequenceMatcher(None, row, text).ratio() for row in rows)


def merge_row_notices(events: list[dict[str, Any]], feeds: Iterable[str]) -> list[dict[str, Any]]:
    """Merge the reads of a kill's own feed row as a notice into that kill (#1600; the events
    not merged away are returned in their order, the kills and the notices that keep some of
    their reads are updated in place). Run on the tracker's events, which still have their
    ``_times``.

    A row read as a kill in some frames is a notice (``row_notices``) in the frames where no
    icon gap was found. A notice of a ``feeds`` region that is no longer than
    :data:`ROW_NOTICE_MAX_S` (longer is text that stays there) can hold reads of the feed kills
    of that region whose folded row reads like it (:func:`_row_text_ratio` over the joined
    names and the raw reads, at least :data:`NOTICE_LINE_SIMILAR`) and that were never seen in
    a frame it was seen in (two rows on screen at once). The tracker can chain the notice reads
    of two rows of one pair into one notice, so each read time of the notice goes to the
    nearest such kill (its time span before any merge; the most alike on a tie), and a kill
    takes the times it got only as far as they follow on from its span (as grown by the
    notices before, taken in time order) without a step longer than
    :data:`~cutpoint.events.tracker.KILL_REREAD_GAP_S`. The kill then starts at the first
    time the row was seen, as kill or notice, ends at the last, counts those sightings and
    keeps its names, confidence and player flags. A notice none of whose times are left is
    dropped; one with times left keeps only those."""
    feeds = set(feeds)
    kills = [
        e
        for e in events
        if e.get("type") == "kill" and e.get("entry") != "popup" and e.get("region") in feeds
    ]
    if not kills:
        return events
    spans = {id(k): (k["t"], k["end"]) for k in kills}  # the kills' own lifetimes

    def dist(k: dict[str, Any], t: float) -> float:
        t0, t1 = spans[id(k)]
        return max(t0 - t, t - t1, 0.0)

    def following(k: dict[str, Any], got: list[float]) -> list[float]:
        """The times of ``got`` that follow on from the kill's current span (after the merges
        of earlier notices), both ways."""
        t0, t1 = k["t"], k["end"]
        kept = [t for t in got if t0 <= t <= t1]
        after = sorted(t for t in got if t > t1)
        before = sorted((t for t in got if t < t0), reverse=True)
        for side, edge in ((after, t1), (before, t0)):
            for t in side:
                if abs(t - edge) > KILL_REREAD_GAP_S:
                    break
                kept.append(t)
                edge = t
        return kept

    notices = [e for e in events if e.get("type") == "notice" and e.get("region") in feeds]
    gone: set[int] = set()
    for n in sorted(notices, key=lambda e: e["t"]):
        text = _fold(n.get("text") or "")
        times = sorted(n.get("_times", ()))
        if not (text and times) or n["end"] - n["t"] > ROW_NOTICE_MAX_S:
            continue
        alike = [
            (r, k)
            for k in kills
            if k.get("region") == n.get("region")
            and not set(times) & set(k.get("_times", ()))
            and (r := _row_text_ratio(k, text, raws=True)) >= NOTICE_LINE_SIMILAR
        ]
        if not alike:
            continue
        got: dict[int, list[float]] = {}
        for t in times:
            _, k = min(alike, key=lambda x: (dist(x[1], t), -x[0]))
            got.setdefault(id(k), []).append(t)
        taken: set[float] = set()
        for _, k in alike:
            kept = following(k, got.get(id(k), []))
            if not kept:
                continue
            k["t"] = min(k["t"], round(min(kept), 2))
            k["end"] = max(k["end"], round(max(kept), 2))
            k["sightings"] = k.get("sightings", 1) + len(kept)
            if "_times" in k:
                k["_times"] = sorted(set(k["_times"]) | set(kept))
            taken |= set(kept)
        rest = [t for t in times if t not in taken]
        if not rest:
            gone.add(id(n))
        elif taken:
            n["_times"], n["sightings"] = rest, len(rest)
            n["t"], n["end"] = round(rest[0], 2), round(rest[-1], 2)
    return [e for e in events if id(e) not in gone]


def pair_popup_kills(
    events: list[dict[str, Any]], tags: Iterable[str] = ()
) -> list[dict[str, Any]]:
    """The kills of a player popup (``entry`` ``"popup"``, :meth:`Interpreter._popup_line`)
    with the kill feed's (#1534): a popup kill within :data:`KILL_ROW_S` of a death of the
    player the feed read is dropped (a "killed by" popup); each other one is paired with a
    feed kill within :data:`KILL_ROW_S` that is no death of the player, one to one: feed
    kills already credited to the player first, then the nearest pairs. A paired feed kill is the player's (``player_kill``; ``credit``
    ``"popup"`` when the feed did not credit it by ``player_tags``) and keeps its names; its
    popup kill is dropped. A popup kill without a feed kill stays a kill of its own. With
    player ``tags`` only a feed kill whose killer is the player or has no readable name may
    be paired: a readable other name is another player's kill (#1575)."""
    popups = [e for e in events if e.get("type") == "kill" and e.get("entry") == "popup"]
    if not popups:
        return events
    tags = tuple(tags)
    feed = [e for e in events if e.get("type") == "kill" and e.get("entry") != "popup"]
    deaths = [float(e["t"]) for e in feed if e.get("player_death")]
    gone = {id(p) for p in popups if any(abs(float(p["t"]) - d) <= KILL_ROW_S for d in deaths)}
    pairs = sorted(  # feed kills already the player's first (#1534 F1), then the nearest
        (
            (not f.get("player_kill"), abs(float(p["t"]) - float(f["t"])), i, j)
            for i, p in enumerate(popups)
            if id(p) not in gone
            for j, f in enumerate(feed)
            if not f.get("player_death")
            and abs(float(p["t"]) - float(f["t"])) <= KILL_ROW_S
            and (not tags or f.get("player_kill") or _killer_unreadable(f))
        ),
        key=lambda x: (x[0], x[1]),
    )
    used: set[int] = set()
    for _, _, i, j in pairs:
        if id(popups[i]) in gone or j in used:
            continue
        used.add(j)
        gone.add(id(popups[i]))
        f = feed[j]
        if not f.get("player_kill"):
            f["credit"] = "popup"
        f["player"] = f["player_kill"] = True
    return [e for e in events if id(e) not in gone]


def _runs(times: list[float], gap: float) -> list[list[float]]:
    """The sorted ``times`` in runs without a step longer than ``gap``."""
    runs: list[list[float]] = []
    for t in sorted(times):
        if runs and t - runs[-1][-1] <= gap:
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def group_rows(
    boxes: list[list], min_h: float, tol: float
) -> list[tuple[float, float, float, float, float]]:
    """Group detected text boxes into rows ``(cy, x0, x1, y0, y1)``, top to bottom.

    Boxes shorter than ``min_h`` are ignored; boxes whose vertical centres are
    within ``tol`` of the previous row's centre join that row.
    """
    kept = [b for b in boxes if not (min_h and _box_h(b) < min_h)]
    return [
        (
            _box_cy(row[0]),
            min(min(p[0] for p in b) for b in row),
            max(max(p[0] for p in b) for b in row),
            min(min(p[1] for p in b) for b in row),
            max(max(p[1] for p in b) for b in row),
        )
        for row in by_centre(kept, _box_cy, tol, order=lambda b: sum(p[1] for p in b))
    ]


def _box_h(b: list) -> Any:
    return max(p[1] for p in b) - min(p[1] for p in b)


def _box_cy(b: list) -> Any:
    return (min(p[1] for p in b) + max(p[1] for p in b)) / 2


# --------------------------------------------------------------------------- reader


# The OCR read's text geometry on a frame that is not 16:9 (raw OCR cache key "geometry"): 1:
# row tolerances, layout steps, row padding, feed gaps and ``upscale`` follow the source's
# picture as ``min_text_h`` does; 2: ``upscale`` follows the frame again (#1565); 3: the
# generic big-text region is read on the picture, not at fixed frame coordinates (#1949)
READ_GEOMETRY_VERSION = 3

# Region kinds whose interpretation looks at pixels: only their reads keep a band.
PIXEL_KINDS = ("feed",)

# Det-gate skip (``OcrParams.det_skip``, #807): a det-gated region whose grey crop, scaled
# down DET_SKIP_SCALE times, differs from the one of its last det run by less than
# DET_SKIP_MAX_DIFF (0-255) in every DET_SKIP_TILE px tile (mean abs difference) keeps that
# run's outcome without a det call. Measured: a third and a tenth of the det calls on two
# clips, no event lost.
DET_SKIP_SCALE = 4
DET_SKIP_TILE = 8
DET_SKIP_MAX_DIFF = 8.0


def _skip_image(crop: np.ndarray) -> np.ndarray:
    """The grey crop scaled down :data:`DET_SKIP_SCALE` times (uint8), the det skip compares."""
    import cv2  # noqa: PLC0415

    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = grey.shape
    size = (max(1, w // DET_SKIP_SCALE), max(1, h // DET_SKIP_SCALE))
    return cv2.resize(grey, size, interpolation=cv2.INTER_AREA)


def _tile_diff(a: np.ndarray, b: np.ndarray) -> float:
    """The largest mean abs difference of ``a`` and ``b`` over :data:`DET_SKIP_TILE` px tiles
    (the tiles at the right and bottom edges may be smaller)."""
    d = np.abs(a.astype(np.float32) - b.astype(np.float32))
    ys = np.arange(0, d.shape[0], DET_SKIP_TILE)
    xs = np.arange(0, d.shape[1], DET_SKIP_TILE)
    sums = np.add.reduceat(np.add.reduceat(d, ys, axis=0), xs, axis=1)
    counts = np.outer(np.diff(ys, append=d.shape[0]), np.diff(xs, append=d.shape[1]))
    return float((sums / counts).max())


@dataclass
class FrameRec:
    """One decoded frame as :class:`OcrReader` saw it: all :class:`OcrInterpretation`
    needs, and what the raw OCR cache keeps (:mod:`cutpoint.events.ocr_raw`).

    ``regions`` has a record per region the reader looked at: ``{"g": "det"}`` (a
    "det" gate call; the layout did not change and has no text rows), ``{"g":
    "keep"}`` (the layout did not change: the text is still on screen) or ``{"g":
    "read", "items": [[box, text, score], ...]}`` (an OCR call). Records of "det"
    gate regions other than feeds carry the gate's ``boxes`` (reference px ``[x0,
    y0, x1, y1]``, for the menu test); a "det" or "keep" record the det skip made
    without a det call (``OcrParams.det_skip``) has ``"s": 1`` and the boxes of the
    region's last det call; reads in regions whose kind looks at pixels
    (:data:`PIXEL_KINDS`) carry ``rows``, the crop rows ``[a, b]`` their
    boxes cover, whose pixels are stacked in ``bands``, and, when the recogniser gave them,
    ``xs``: per item the x of each character of its text (crop px; None for an item
    without), which cut an icon line at its names (#1575). A region skipped by its
    ``every`` has no record.
    ``thumb`` is the :func:`_thumb_bgr` thumbnail of the :func:`_still_rect` area (None
    without "det" gates).
    """

    n: int
    t: float
    thumb: np.ndarray | None = None
    regions: dict[str, dict[str, Any]] = field(default_factory=dict)
    bands: dict[str, np.ndarray] = field(default_factory=dict)


def _plain(v: Any) -> Any:
    """A numpy number as a Python one (JSON; the same arithmetic live and replayed)."""
    return v.item() if hasattr(v, "item") else v


def ref_box(box: list, ref: tuple[float, float, RefMap]) -> list[Any]:
    """An OCR box of a crop as ``[x0, y0, x1, y1]`` in reference px (#1085 A341); ``ref``:
    the crop's left and top in frame px and the frame's :class:`RefMap`."""
    rx, ry, m = ref
    return [
        _plain(m.ref_x(rx + min(p[0] for p in box))),
        _plain(m.ref_y(ry + min(p[1] for p in box))),
        _plain(m.ref_x(rx + max(p[0] for p in box))),
        _plain(m.ref_y(ry + max(p[1] for p in box))),
    ]


def _spot_boxes(boxes: Iterable[list[list[float]]]) -> list[dict[str, Any]]:
    """The menu test's boxes of one frame from its regions' ``boxes`` (reference px): regions
    overlap (notices inside the big-text area), so one box per ~12 px spot."""
    spots = {
        (round((a + c) / 24), round((b + d) / 24)): (a, b, c, d)
        for bs in boxes
        for a, b, c, d in bs
    }
    return [{"x0": a, "y0": b, "x1": c, "y1": d} for a, b, c, d in spots.values()]


def _band_rows(items: list[list], h: int) -> list[list[int]]:
    """The rows of a crop of height ``h`` that the boxes of OCR ``items`` cover,
    merged: all the rows the colour rules read (:func:`_box_crop` and
    :func:`_merge_adjacent`, whose boxes keep the rows of their parts)."""
    spans = []
    for box, _, _ in items:
        ys = [int(p[1]) for p in box]
        a, b, _ = slice(max(0, min(ys)), max(ys)).indices(h)
        if b > a:
            spans.append([a, b])
    merged: list[list[int]] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def _band_image(
    shape: tuple[int, ...], rows: list[list[int]], band: np.ndarray | None
) -> np.ndarray:
    """A crop of ``shape``: the pixels of ``band`` at ``rows``, black elsewhere."""
    img = np.zeros(shape, np.uint8)
    off = 0
    for a, b in rows:
        assert band is not None  # rows are of a band
        img[a:b] = band[off : off + b - a]
        off += b - a
    return img


def _crop_shape(
    rect: tuple[int, int, int, int], union: tuple[int, int, int, int]
) -> tuple[int, ...]:
    """Shape of a region's crop of the decoded ``union`` (cut where it ends)."""
    x, y, w, h = rect
    ux, uy, uw, uh = union
    return len(range(uh)[y - uy : y - uy + h]), len(range(uw)[x - ux : x - ux + w]), 3


DET_SCALE_BAND = 0.02  # a detection scale this close to the region's own is kept (#1570)


def effective_det_scale(det_scale: float, scale: float) -> float:
    """The shrink a "det" gate detects at: ``det_scale`` made for 1080p footage, followed
    to the text's size (#1570).

    A region's ``det_scale`` below 1 (a cheaper detection of big text) was measured with
    text at its 1080p size. On a frame whose text is smaller (a 16:9 source under 1080p, or
    a picture inside black bars; ``scale`` is the frame px per reference px of text,
    :attr:`OcrReader.scale`) the same shrink leaves text at or below what the detector
    finds. It is ``det_scale / scale``, at most 1 (never enlarged). ``det_scale`` itself
    (the same float) at 1080p and above, for a region that does not shrink, and when the
    result is within :data:`DET_SCALE_BAND` of it.
    """
    if det_scale >= 1.0 or scale >= 1.0:
        return det_scale
    eff = min(1.0, det_scale / scale)
    return det_scale if eff <= det_scale * (1 + DET_SCALE_BAND) else eff


class OcrReader:
    """The gates and OCR calls of :func:`detect_ocr_events`: decoded frames in,
    :class:`FrameRec` records out. Its state (each region's last layout, rows and
    mask) goes into every raw OCR cache chunk, so a read resumes."""

    def __init__(
        self,
        regions: tuple[Region, ...],
        rects: dict[str, tuple[int, int, int, int]],
        union: tuple[int, int, int, int],
        engine: OcrEngine,
        params: OcrParams,
        scale: float,
        newest: str,
        size: tuple[int, int],
        text_scale: float = 1.0,
    ) -> None:
        self.regions = regions
        self.rects = rects
        self.union = union
        self.engine = engine
        self.params = params
        # frame px per reference px of text, as in :class:`Interpreter` (#1565)
        self.scale = scale * text_scale
        # frame px per reference px of the whole frame: ``upscale`` is relative to it, so a
        # region is never enlarged more than on a picture that fills the frame (#1565)
        self.frame_scale = scale
        # det gates' detection scale per region, by the text's size (#1570)
        self.det = {r.name: effective_det_scale(r.det_scale, self.scale) for r in regions}
        self.newest = -1 if newest == "bottom" else 0
        self.map = ref_map(*size)
        self.thumbs = any(r.gate == "det" for r in regions)  # the static-screen test
        x, y, w, h = _still_rect(regions, rects)
        self.still = (slice(y - union[1], y - union[1] + h), slice(x - union[0], x - union[0] + w))
        self.last_layout: dict[str, list[tuple[int, ...]] | None] = {r.name: None for r in regions}
        self.last_rows: dict[str, list[tuple[float, float, float, float, float]]] = {}
        # det skip: per det-gated region the image of its last det run and that run's boxes
        self.det_skip = params.det_skip
        self.anchor: dict[str, np.ndarray] = {}
        self.last_boxes: dict[str, list[list[float]]] = {}

    def _det_changed(self, r: Region, crop: np.ndarray, rec: dict[str, Any]) -> bool:
        """Text-layout gate: True when the detected text *rows* changed.

        Boxes are grouped into rows by vertical centre; a row is (centre y,
        left x, right x) quantised to ~8 reference px. Detection jitter splits
        and merges boxes inside a row, so comparing rows instead of boxes
        keeps recognition to real changes (a new feed entry, a scroll, a new
        message).
        """
        boxes = self.engine.detect(crop, self.det[r.name])
        if r.kind != "feed":  # a full feed is no menu
            rx, ry, _, _ = self.rects[r.name]
            ref = (rx, ry, self.map)
            rec["boxes"] = [ref_box(b, ref) for b in boxes]
        rows = group_rows(boxes, r.min_text_h * self.scale, 10 * self.scale)
        q = 8 * self.scale
        layout = [tuple(round(v / q) for v in (cy, x0, x1)) for cy, x0, x1, _, _ in rows]
        prev, self.last_layout[r.name] = self.last_layout[r.name], layout
        self.last_rows[r.name] = rows
        if not layout:
            return False
        if r.kind == "feed":
            # Feeds add entries at one end (by default the bottom) and scroll or
            # fade the rest, which were already read: recognise only when a row
            # was added or the newest row changed.
            if not prev or len(layout) > len(prev):
                return True
            new = self.newest
            return max(abs(a - b) for a, b in zip(prev[new], layout[new], strict=True)) > 1
        if prev is None or len(prev) != len(layout):
            return True
        return any(
            max(abs(a - b) for a, b in zip(pa, pb, strict=True)) > 1
            for pa, pb in zip(prev, layout, strict=True)
        )

    def _look(
        self, r: Region, crop: np.ndarray
    ) -> tuple[dict[str, Any], list[tuple[float, float, float, float]] | None, list | None]:
        """The gate of region ``r`` and its OCR calls but the row recognition: ``(record,
        rows, items)``: a det-gated region to read has its ``rows`` (``y0, x0, y1, x1``), a
        read-gated one its ``items``; neither when the layout did not change."""
        if r.gate == "det":
            g: dict[str, Any] = {}
            if self.det_skip:
                small = _skip_image(crop)
                anchor = self.anchor.get(r.name)
                if anchor is not None and _tile_diff(small, anchor) < DET_SKIP_MAX_DIFF:
                    # unchanged since the last det run: its outcome, without a det call
                    g["g"] = "keep" if self.last_layout[r.name] else "det"
                    g["s"] = 1
                    if r.name in self.last_boxes:
                        g["boxes"] = list(self.last_boxes[r.name])
                    return g, None, None
                self.anchor[r.name] = small
            changed = self._det_changed(r, crop, g)
            if self.det_skip and "boxes" in g:
                self.last_boxes[r.name] = g["boxes"]
            if not changed:
                g["g"] = "keep" if self.last_layout[r.name] else "det"
                return g, None, None
            rows = self.last_rows[r.name]
            if self.det[r.name] < 1.0:
                # the cheap gate's boxes clip the ends of rows: re-detect at
                # full resolution for exact row boxes (~35 ms)
                rows = group_rows(
                    self.engine.detect(crop), r.min_text_h * self.scale, 10 * self.scale
                )
            return g, [(y0, x0, y1, x1) for _, x0, x1, y0, y1 in rows], None
        return {}, None, self._full_read(r, crop)  # the "read" gate

    def _full_read(self, r: Region, crop: np.ndarray) -> list[tuple[list, str, float]]:
        """Detection and recognition on the crop, enlarged first when ``r.upscale`` asks for
        more than the decoded size (``upscale`` x the reference size of the frame, also on a
        smaller picture inside a frame that is not 16:9: enlarging by the picture's scale too
        cost minutes for no events, #1565; ``upscale`` 1 reads the crop as decoded, whatever
        the source's size); boxes in crop px."""
        f = r.upscale / self.frame_scale
        if r.upscale == 1.0 or f <= 1.0:
            return self.engine(crop, MIN_TEXT_SCORE)
        import cv2  # noqa: PLC0415

        big = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        return [
            ([[p[0] / f, p[1] / f] for p in box], text, score)
            for box, text, score in self.engine(big, MIN_TEXT_SCORE)
        ]

    def read(self, n: int, t: float, frame: np.ndarray) -> tuple[FrameRec, dict[str, np.ndarray]]:
        """The record of frame ``n`` (time ``t``) and the crops of the regions read."""
        rec = FrameRec(n, t, _thumb_bgr(frame[self.still]) if self.thumbs else None)
        crops: dict[str, np.ndarray] = {}
        ux, uy, _, _ = self.union
        due = [r for r in self.regions if r.every <= 1 or not n % r.every]
        cut = {}
        for r in due:
            x, y, w, h = self.rects[r.name]
            cut[r.name] = frame[y - uy : y - uy + h, x - ux : x - ux + w]
        due = [r for r in due if cut[r.name].size]  # a crop clipped to nothing has no text
        # the regions' gates at once (each region's state is its own), then the rows in order;
        # the rows of new regions are keyed in region order, as the state is saved as is
        for r in due:
            if r.gate == "det":
                self.last_rows.setdefault(r.name, [])
        each = getattr(self.engine, "map", None) or (lambda fn, xs: [fn(x) for x in xs])
        looks = each(lambda r: self._look(r, cut[r.name]), due)
        for r, (g, text_rows, items) in zip(due, looks, strict=True):
            rec.regions[r.name] = g
            crop = cut[r.name]
            xs: list[list[float] | None] = []
            if text_rows is not None:
                pad = 6 * self.scale
                if r.kind in PIXEL_KINDS:  # icon lines are cut at their characters (#1575)
                    items = self.engine.read_rows(crop, text_rows, MIN_TEXT_SCORE, pad=pad, xs=xs)
                else:
                    items = self.engine.read_rows(crop, text_rows, MIN_TEXT_SCORE, pad=pad)
            elif items is None:
                continue
            g["g"] = "read"
            g["items"] = [
                [[[_plain(v) for v in p] for p in box], str(text), float(score)]
                for box, text, score in items
            ]
            if len(xs) == len(items) and any(x is not None for x in xs):
                g["xs"] = [None if x is None else [round(float(v), 1) for v in x] for x in xs]
            if r.kind in PIXEL_KINDS and (rows := _band_rows(g["items"], crop.shape[0])):
                g["rows"] = rows
                rec.bands[r.name] = np.concatenate([crop[a:b] for a, b in rows])
            crops[r.name] = crop
        return rec, crops

    def state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """The reader's state: JSON (layouts, rows; with the det skip its last boxes) and
        arrays (with the det skip its images)."""
        arrays: dict[str, np.ndarray] = {}
        state: dict[str, Any] = {"layout": self.last_layout, "rows": self.last_rows}
        if self.det_skip:
            state["boxes"] = self.last_boxes
            arrays = {
                f"anchor{i}": a
                for i, r in enumerate(self.regions)
                if (a := self.anchor.get(r.name)) is not None
            }
        return state, arrays

    def restore(self, state: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        """Continue from a :meth:`state`."""
        layout = state["layout"]
        self.last_layout = {
            r.name: None if layout.get(r.name) is None else [tuple(v) for v in layout[r.name]]
            for r in self.regions
        }
        self.last_rows = {k: [tuple(v) for v in rows] for k, rows in state["rows"].items()}
        self.last_boxes = {
            k: [list(b) for b in boxes] for k, boxes in state.get("boxes", {}).items()
        }
        self.anchor = {
            r.name: a
            for i, r in enumerate(self.regions)
            if (a := arrays.get(f"anchor{i}")) is not None
        }


# --------------------------------------------------------------------------- interpretation


def _chat_boxes(items: Iterable[tuple[Any, str, float]]) -> list[tuple[Any, str]]:
    """The sure enough, long enough text boxes of one read, for :func:`chat_label`: (box,
    line), the line its lower-case letters and digits (any script) and single spaces."""
    out = []
    for box, text, score in items:
        line = " ".join(re.sub(r"[^\w ]|_", "", text.casefold()).split())
        if score >= CHAT_MIN_CONF and _alnum_len(line) >= CHAT_MIN_CHARS:
            out.append((box, line))
    return out


def _chat_lines(items: Iterable[tuple[Any, str, float]]) -> set[str]:
    """The distinct text lines of one read (:func:`_chat_boxes`), for :func:`chat_label`."""
    return {line for _box, line in _chat_boxes(items)}


def _char_counts(line: str) -> np.ndarray:
    """``line``'s characters counted in :data:`CHAT_MERGE_BINS` bins (code point modulo)."""
    codes = np.fromiter(map(ord, line), dtype=np.int64, count=len(line))
    return np.bincount(codes % CHAT_MERGE_BINS, minlength=CHAT_MERGE_BINS).astype(np.int32)


def merged_lines(first_seen: Mapping[str, float]) -> int:
    """How many lines the distinct text lines ``first_seen`` (line -> time it was first read,
    s) are once the close OCR variants of one row count once: their groups
    (:func:`line_groups`)."""
    return len(set(line_groups(first_seen).values()))


def line_groups(first_seen: Mapping[str, float]) -> dict[str, int]:
    """The group (numbered from 0) of each of the distinct text lines ``first_seen`` (line ->
    time it was first read, s), the close OCR variants of one row in one group
    (:data:`CHAT_MERGE_SIMILAR`, :data:`CHAT_MERGE_WITHIN_S`): lines in the order first read (ties in ``first_seen``'s order),
    each joining an open group whose first line it matches, else beginning one. Only the groups
    that got a line in the last :data:`CHAT_MERGE_WITHIN_S` are compared, and difflib's ratio
    is computed only for those whose characters (:func:`_char_counts`, an upper bound of
    difflib's ``quick_ratio``, all open groups at once) allow it: at most
    :data:`CHAT_MERGE_TRIES` of them, the highest bound first (ties: the group begun first),
    the first that matches taking the line."""
    reps: list[str] = []  # the open groups' first lines, in the order they began
    ids: list[int] = []  # their numbers
    out: dict[str, int] = {}
    made = 0  # groups begun
    cap = 256  # rows of the arrays below; the first len(reps) are the open groups
    counts = np.zeros((cap, CHAT_MERGE_BINS), dtype=np.int32)  # their :func:`_char_counts`
    sizes = np.zeros(cap, dtype=np.int64)  # their lengths
    last = np.zeros(cap)  # when each last got a line
    work = np.zeros_like(counts)
    now: float | None = None
    sm = difflib.SequenceMatcher(autojunk=False)
    for line, t in sorted(first_seen.items(), key=lambda kv: kv[1]):
        g = len(reps)
        if t != now:  # the lines of one read share their time: close groups once per read
            now = t
            keep = t - last[:g] <= CHAT_MERGE_WITHIN_S
            if not keep.all():
                reps = [r for r, k in zip(reps, keep, strict=True) if k]
                ids = [i for i, k in zip(ids, keep, strict=True) if k]
                n = len(reps)
                counts[:n], sizes[:n] = counts[:g][keep], sizes[:g][keep]
                last[:n] = last[:g][keep]
                g = n
        chars = _char_counts(line)
        matches = np.minimum(counts[:g], chars, out=work[:g]).sum(axis=1)
        bound = 2 * matches / (sizes[:g] + len(line))
        maybe = np.flatnonzero(bound >= CHAT_MERGE_SIMILAR)
        # the likeliest first (ties: the older group), at most CHAT_MERGE_TRIES of them
        maybe = maybe[np.argsort(-bound[maybe], kind="stable")[:CHAT_MERGE_TRIES]]
        if len(maybe):
            sm.set_seq2(line)  # seq2's index is built once per line
        for k in maybe:
            sm.set_seq1(reps[k])
            if sm.ratio() >= CHAT_MERGE_SIMILAR:
                last[k] = t
                out[line] = ids[k]
                break
        else:
            if g == cap:
                cap *= 2
                counts = np.resize(counts, (cap, CHAT_MERGE_BINS))
                work = np.zeros_like(counts)
                sizes, last = np.resize(sizes, cap), np.resize(last, cap)
            reps.append(line)
            ids.append(made)
            counts[g], sizes[g], last[g] = chars, len(line), t
            out[line] = made
            made += 1
    return out


def chat_label(lines: int, hours: float) -> tuple[str, float]:
    """How a feed region reads, from the ``lines`` text lines it showed in ``hours`` of
    footage (:func:`merged_lines`): ("chat" | "unsure" | "short" | "feed", lines per hour). A
    chat overlay shows far more different lines than a kill feed. Footage under
    :data:`CHAT_MIN_FOOTAGE_S` is too short to tell: "short" at the chat rate, else "feed".
    """
    rate = lines / hours if hours > 0 else 0.0
    if hours * 3600 < CHAT_MIN_FOOTAGE_S:
        return ("short" if rate >= CHAT_LINES_PER_HOUR else "feed"), rate
    if rate >= CHAT_LINES_PER_HOUR:
        return "chat", rate
    if rate >= CHAT_UNSURE_LINES_PER_HOUR:
        return "unsure", rate
    return "feed", rate


def _inside_bars(
    picture: Picture, size: tuple[int, int]
) -> tuple[float, float, float, float] | None:
    """The game ``picture`` (x0, y0, x1, y1) in px of a ``size`` frame with black bars around it
    (#1665), or None when it fills the frame or is not known."""
    if picture in (FULL, frame_picture(*size)):
        return None
    m = ref_map(*size)
    x0, y0 = m.px_x(picture.x), m.px_y(picture.y)
    return x0, y0, m.px_x(picture.x + picture.w), m.px_y(picture.y + picture.h)


def _picture_share(
    rect: tuple[int, int, int, int], picture: Picture, size: tuple[int, int]
) -> float:
    """The share of the game ``picture`` that ``rect`` (x, y, w, h in px of a ``size`` frame)
    covers: of the part inside the black bars, what ``rect`` has over them left out, else of
    the whole frame (:func:`_inside_bars`)."""
    x, y, w, h = rect
    inner = _inside_bars(picture, size)
    if inner is None:
        return w * h / max(1, size[0] * size[1])
    x0, y0, x1, y1 = inner
    inside = max(0.0, min(x + w, x1) - max(x, x0)) * max(0.0, min(y + h, y1) - max(y, y0))
    return inside / ((x1 - x0) * (y1 - y0))


def _picture_cells(
    rect: tuple[int, int, int, int], picture: Picture, size: tuple[int, int]
) -> np.ndarray | None:
    """Which cells of the still-screen thumbnail of ``rect`` lie inside the game ``picture``
    (:func:`~cutpoint.events.menu_rules._clear_cells` of the black bars, which never change and so
    would hide movement), or None when all do. A picture's edges are rounded to reference px, so
    a cell under a bar by no more than one is inside."""
    inner = _inside_bars(picture, size)
    if inner is None:
        return None
    width, height = size
    px = ref_map(*size).to_px_x  # one scale for x and y: the frame is not 16:9
    x0, y0 = math.floor(inner[0] - px), math.floor(inner[1] - px)
    x1, y1 = math.ceil(inner[2] + px), math.ceil(inner[3] + px)
    bars = [(0, 0, x0, height), (x1, 0, width, height), (0, 0, width, y0), (0, y1, width, height)]
    cells = _clear_cells(rect, [b for b in bars if b[2] > b[0] and b[3] > b[1]])
    return None if cells.all() else cells


def _union_share(
    rects: list[tuple[int, int, int, int]], picture: Picture, size: tuple[int, int]
) -> float:
    """The share of the game ``picture`` (as :func:`_picture_share`) that the union of
    ``rects`` (x, y, w, h in px of a ``size`` frame) covers, overlaps counted once."""
    x0, y0, x1, y1 = _inside_bars(picture, size) or (0.0, 0.0, float(size[0]), float(size[1]))
    clipped = [(max(x, x0), max(y, y0), min(x + w, x1), min(y + h, y1)) for x, y, w, h in rects]
    clipped = [c for c in clipped if c[2] > c[0] and c[3] > c[1]]
    xs = sorted({v for c in clipped for v in (c[0], c[2])})
    ys = sorted({v for c in clipped for v in (c[1], c[3])})
    area = sum(
        (b - a) * (d - c)
        for a, b in pairwise(xs)
        for c, d in pairwise(ys)
        if any(r[0] <= a and b <= r[2] and r[1] <= c and d <= r[3] for r in clipped)
    )
    return area / max(1.0, (x1 - x0) * (y1 - y0))


def _webcam_rects(
    boxes: tuple[tuple[int, int, int, int], ...], picture: Picture, size: tuple[int, int]
) -> list[tuple[int, int, int, int]]:
    """The HUD map's webcam ``boxes`` (reference px) as (x0, y0, x1, y1) px of a ``size``
    frame for the still-screen test (#1875); none when together they cover more than
    :attr:`~cutpoint.events.menu_rules.MenuParams.static_webcam_max_share` of the game
    ``picture`` (so no box is either)."""
    width, height = size
    m = ref_map(width, height)
    rects = [m.rect(x, y, w, h, width, height) for x, y, w, h in boxes]
    if not rects or _union_share(rects, picture, size) > MENU.static_webcam_max_share:
        return []
    return [(x, y, x + w, y + h) for x, y, w, h in rects]


class OcrInterpretation:
    """The interpretation of :func:`detect_ocr_events`: :class:`FrameRec` records in,
    events out (counts go into ``stats``). A live read gives it each record as the
    reader makes it, so a replay of the raw OCR cache is the same by construction."""

    def __init__(
        self,
        src_name: str,
        params: OcrParams,
        preset: HudPreset | None,
        regions: tuple[Region, ...],
        size: tuple[int, int],
        stats: dict[str, Any],
        text_scale: float = 1.0,
        picture: Picture = FULL,
    ) -> None:
        width, height = size
        self.src_name = src_name
        # the picture's key goes into the menu test's frame records (None: a 16:9 frame)
        self.picture_key = None if picture == FULL else picture.key()
        self.regions = regions
        self.interp = Interpreter(params, ref_map(width, height).to_px_y, preset, text_scale)
        rects = {r.name: scaled(r, width, height) for r in regions}
        union = _union(list(rects.values()))
        self.shapes = {name: _crop_shape(rect, union) for name, rect in rects.items()}
        self.stats = stats
        stats |= {"frames": 0, "ocr_calls": {r.name: 0 for r in regions}}
        det = any(r.gate == "det" for r in regions)
        if det:
            stats["det_calls"] = {r.name: 0 for r in regions if r.gate == "det"}
            if params.det_skip:  # det calls the det skip saved (not in det_calls)
                stats["det_skipped"] = {r.name: 0 for r in regions if r.gate == "det"}
        # menu test: the det boxes of every region in reference px, per frame
        self.menus = preset is not None and det
        self.det_boxes: dict[str, list[list[float]]] = {}
        self.frame_boxes: list[dict[str, Any]] = []
        # static and text screens (see MENU.static_min_area): only when the HUD area sees enough
        # of the picture
        self.rects = rects
        self.still_rect = _still_rect(regions, rects)
        self.still_area = area = _picture_share(self.still_rect, picture, size)
        self.still_cells = _picture_cells(self.still_rect, picture, size)  # None: all of them
        seen = area >= MENU.static_min_area and (self.still_cells is None or self.still_cells.any())
        self.still_runs = StillRuns(params.fps) if self.menus and seen else None
        # the HUD map's webcam boxes leave the still test with the chat (#1875)
        self.webcams = (
            _webcam_rects(preset.webcams, picture, size)
            if self.still_runs is not None and preset is not None
            else []
        )
        if self.menus:
            stats["static_area"] = round(area, 2)
        self.region_events: dict[str, list[dict[str, Any]]] = {}
        self.scores = ScoreTracker(scale=text_scale)  # the "score" regions' reads
        # the "score" regions' rectangles in frame px: a text line centred in one is a counter
        # read by a text region too, not text
        self.score_zones = [
            (x, y, x + w, y + h)
            for r in regions
            if r.kind == "score"
            for x, y, w, h in [rects[r.name]]
        ]
        # distinct text lines read per feed region and the time each was first read
        # (:func:`chat_label`, :func:`merged_lines`); only a discovered preset's regions can be
        # labelled chat, a hand-made preset's feed is the user's word
        self.lines: dict[str, dict[str, float]] = {r.name: {} for r in regions if r.kind == "feed"}
        self.discovered = preset is not None and preset.source == "discovered"
        # what the rows of a discovered preset's feed regions read, for the bands of one that
        # reads like chat (:meth:`_bands`, #1532): its :func:`_chat_boxes` counted by centre
        # (reference px below the crop's top, rounded) and height (reference px), and per
        # distinct line the centres it was read at (one bit per px)
        self.row_boxes: dict[str, Counter[tuple[int, float]]] = {}
        self.row_lines: dict[str, dict[str, int]] = {}
        # the thumbnail of each frame record with a still run id (its index), only when a region
        # can be labelled chat, whose cells then leave the still test (#1850), or there are
        # webcam boxes (#1875)
        self.thumbs: dict[int, np.ndarray] = {}
        if self.discovered:
            self.row_boxes = {name: Counter() for name in self.lines}
            self.row_lines = {name: {} for name in self.lines}
        # a "row_notices" feed's notice rows count in the menu test (a menu or loading
        # screen's text there), in reference px
        self.feed_notices = bool(preset and preset.feed.get("row_notices"))
        # per frame record (its index) with a discovered feed's notice rows in it, the det boxes
        # by region: a feed that reads like chat has them taken out after the pass (#1846)
        self.notice_dets: dict[int, dict[str, list[list[float]]]] = {}
        m = ref_map(width, height)
        self.ref = {n: (x, y, m) for n, (x, y, _, _) in rects.items()}
        self.interp.ref = self.ref

    def _outside_scores(
        self, items: list[tuple[list, str, float]], ref: tuple[float, float, RefMap]
    ) -> list[tuple[list, str, float]]:
        """``items`` of a text region (crop at ``ref``) without the lines whose box centre lies
        in a "score" region."""
        rx, ry = ref[0], ref[1]

        def inside(box: list) -> bool:
            cx = rx + (min(p[0] for p in box) + max(p[0] for p in box)) / 2
            cy = ry + (min(p[1] for p in box) + max(p[1] for p in box)) / 2
            return any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in self.score_zones)

        return [it for it in items if not inside(it[0])]

    def add(self, rec: FrameRec) -> list[str]:
        """Interpret one frame; returns the names of the regions whose reading made a
        new event."""
        interp, tracker, stats = self.interp, self.interp.tracker, self.stats
        stats["frames"] += 1
        new = []
        for r in self.regions:
            g = rec.regions.get(r.name)
            if g is None:
                continue
            if r.gate == "det":
                stats["det_skipped" if g.get("s") else "det_calls"][r.name] += 1
                if self.menus and r.kind != "feed":
                    self.det_boxes[r.name] = g.get("boxes", [])
                elif self.menus and self.feed_notices and g["g"] == "det":
                    self.det_boxes[r.name] = []  # no text rows
                if g["g"] == "keep":  # same text still on screen
                    tracker.keep_alive(self.region_events.get(r.name, []), rec.t)
                if g["g"] != "read":
                    continue
            stats["ocr_calls"][r.name] += 1
            img = _band_image(self.shapes[r.name], g.get("rows", []), rec.bands.get(r.name))
            items = [(box, text, score) for box, text, score in g["items"]]
            at = dict(zip(map(id, items), g.get("xs") or [], strict=False))
            if r.kind == "score":
                self.scores.see(rec.t, r.name, items, self.ref[r.name])
                continue
            if self.score_zones:
                items = self._outside_scores(items, self.ref[r.name])
            if r.name in self.lines:
                boxes = _chat_boxes(items)
                first = self.lines[r.name]
                for _, line in boxes:
                    first.setdefault(line, rec.t)
                if r.name in self.row_boxes:
                    self._see_rows(r.name, boxes)
            n_before = len(tracker.events)
            if r.gate == "det":
                tracker.reset_touched()
                interp.digits.reset_touched()
                interp.feed.notice_boxes = []
                interp.handle(rec.t, r, img, items, [at.get(id(i)) for i in items])
                self.region_events[r.name] = [*tracker.touched, *interp.digits.touched]
                if self.menus and self.feed_notices and r.kind == "feed":
                    ref = self.ref[r.name]
                    self.det_boxes[r.name] = [ref_box(b, ref) for b in interp.feed.notice_boxes]
            else:
                interp.handle(rec.t, r, img, items)
            if len(tracker.events) > n_before:
                new.append(r.name)
        if self.menus:
            if self.discovered and any(self.det_boxes.get(n) for n in self.lines):
                self.notice_dets[len(self.frame_boxes)] = dict(self.det_boxes)
            record: dict[str, Any] = {
                "id": rec.n,
                "t": rec.t,
                "source": self.src_name,
                "boxes": _spot_boxes(self.det_boxes.values()),
            }
            if self.picture_key is not None:
                record["picture"] = self.picture_key
            self.frame_boxes.append(record)
            if self.still_runs is not None and rec.thumb is not None:
                grey = _grey(rec.thumb)
                if self.still_cells is not None:
                    grey = grey[self.still_cells]
                self.frame_boxes[-1]["still"] = self.still_runs.add(rec.t, grey)
                if (self.discovered and self.lines) or self.webcams:
                    self.thumbs[len(self.frame_boxes) - 1] = rec.thumb
        return new

    def _see_rows(self, name: str, boxes: list[tuple[Any, str]]) -> None:
        """Count the :func:`_chat_boxes` of a read of feed region ``name`` by row
        (:attr:`row_boxes`, :attr:`row_lines`)."""
        _, ry, m = self.ref[name]
        top = m.ref_y(ry)
        counts, seen = self.row_boxes[name], self.row_lines[name]
        for box, line in boxes:
            ys = [p[1] for p in box]
            y0, y1 = m.ref_y(ry + min(ys)), m.ref_y(ry + max(ys))
            cy = max(0, round((y0 + y1) / 2 - top))
            counts[cy, round(y1 - y0, 1)] += 1
            seen[line] = seen.get(line, 0) | 1 << cy

    def _bands(self, name: str, hours: float, groups: dict[str, int]) -> list[dict[str, Any]]:
        """The rows of feed region ``name``, which reads like chat over ``hours`` of footage, in
        bands of one text style (#1532), ``groups`` its lines' :func:`line_groups`: its boxes (:attr:`row_boxes`) in rows of
        :func:`~cutpoint.events.styles.row_size` (on the source's picture, from the crop's top)
        without the noise rows (:func:`~cutpoint.events.styles.kept_rows`), cut where the text
        height changes or a row's lines per hour (the ``groups`` of its lines) cross
        :data:`CHAT_LINES_PER_HOUR`
        (:func:`~cutpoint.events.styles.style_bands`; a band may be one row). Each band, top
        to bottom: ``y0``, ``y1`` (reference px; the cuts between bands halfway between their
        rows, the first from the crop's top, the last to its bottom), ``text_h`` (median box
        height, in reference px of text), ``lines`` (distinct), ``merged`` (the ``groups`` of
        those lines), ``lines_per_hour`` (of ``merged``) and ``label``: that of
        :func:`chat_label` (``feed`` or ``unsure``) for a band at the top or the bottom of the
        region, when there are two or more bands (a log is a block, not stripes; a band of one
        row only at a ``feed`` rate), else ``chat``. Empty without rows."""
        counts = self.row_boxes.get(name)
        if not counts:
            return []
        _, ry, m = self.ref[name]
        top, bottom = m.ref_y(ry), m.ref_y(ry + self.shapes[name][0])
        scale = self.interp.text_scale
        heights = [h for (_, h), n in counts.items() for _ in range(n)] if scale < 1 else []
        step = row_size(STYLE_ROW if scale == 1 else STYLE_ROW * scale, scale, heights)
        boxes: Counter[int] = Counter()
        row_h: dict[int, list[tuple[float, int]]] = {}
        row_mask: dict[int, int] = {}
        for (cy, h), n in sorted(counts.items()):
            r = round(cy / step)
            boxes[r] += n
            row_h.setdefault(r, []).append((h, n))
            row_mask[r] = row_mask.get(r, 0) | 1 << cy
        keep = kept_rows(boxes)
        if not keep:
            return []
        seen = self.row_lines[name]

        def text_h(rows: list[int]) -> float:
            hs = [hn for r in rows for hn in row_h[r]]
            return float(np.median(np.repeat([h for h, _ in hs], [n for _, n in hs])))

        def in_rows(mask: int) -> list[str]:
            return [line for line, rows in seen.items() if rows & mask]

        def merged(lines: list[str]) -> int:
            return len({groups[line] for line in lines})

        height = {r: text_h([r]) for r in keep}
        rate = {r: merged(in_rows(row_mask[r])) / hours for r in keep}
        bands = style_bands(
            keep, height, min_rows=1, rate=rate, rate_cut=CHAT_LINES_PER_HOUR, open_end=True
        )
        cuts = [top, *(top + (a[-1] + b[0]) / 2 * step for a, b in pairwise(bands)), bottom]
        out = []
        for i, (band, lo, hi) in enumerate(zip(bands, cuts, cuts[1:], strict=False)):
            mask = 0
            for r in band:
                mask |= row_mask[r]
            lines = in_rows(mask)
            n_merged = merged(lines)
            label, per_hour = chat_label(n_merged, hours)
            edge = len(bands) > 1 and i in (0, len(bands) - 1)
            log = n_merged >= LOG_MIN_LINES and (
                label == "feed" or (label == "unsure" and len(band) > 1)
            )
            out.append(
                {
                    "y0": round(lo),
                    "y1": round(hi),
                    "text_h": round(text_h(band) / scale),
                    "lines": len(lines),
                    "merged": n_merged,
                    "lines_per_hour": round(per_hour),
                    "label": label if edge and log else "chat",
                }
            )
        return out

    def _drop_chat(self) -> None:
        """Label the feed regions (:func:`chat_label`) from the lines the whole pass read,
        and forget the events of the ones that are chat. The raw text stays in the raw OCR
        cache. A discovered region that reads like chat keeps the events of its bands that read
        like a feed, by the centre of their row (``_row_y``; :meth:`_bands`, #1532), but not the
        row notices and icon kill lines only a ``row_notices`` feed reads, and its notice rows
        leave the menu test's frame boxes (#1846). Its chat bands leave the still-screen test
        (:meth:`_still_without_chat`, #1850).
        ``stats["feed_regions"]``: per feed region its ``label``, ``lines_per_hour`` (of the
        ``merged`` lines, :func:`merged_lines`), ``lines`` (the distinct lines), ``merged``,
        ``hours``, for a chat region its ``bands`` and the ``dropped`` event counts by type. Kills
        only :func:`~cutpoint.events.feed_parser.plate_split` read (``_plate``, #1789) are
        dropped in a region labelled chat, unsure or too short to tell, its log bands too, and in
        one whose kills are under PLATE_MIN_KILL_SHARE of its merged lines (#1793)."""
        tracker, stats = self.interp.tracker, self.stats
        hours = stats["frames"] / self.interp.params.fps / 3600
        report: dict[str, dict[str, Any]] = {}
        chat: dict[str, list[tuple[int, int]]] = {}  # chat region -> its bands kept as a feed
        for name, lines in self.lines.items():
            groups = line_groups(lines)
            merged = len(set(groups.values()))
            label, rate = chat_label(merged, hours)
            info: dict[str, Any] = {
                "label": label,
                "lines_per_hour": round(rate),
                "lines": len(lines),
                "merged": merged,
                "hours": round(hours, 3),
            }
            if label == "chat" and not self.discovered:
                logger.warning(
                    "%s: region %r reads like chat (%.0f lines/h) but the preset was not "
                    "discovered; kept as a feed",
                    self.src_name,
                    name,
                    rate,
                )
                info["label"] = "feed"
                info["chat_like"] = True
            elif label == "chat":
                info["bands"] = self._bands(name, hours, groups)
                chat[name] = [(b["y0"], b["y1"]) for b in info["bands"] if b["label"] != "chat"]
                if chat[name]:
                    logger.info(
                        "%s: region %r reads like stream chat (%.0f lines/h): feed events only "
                        "from its rows at y %s (reference px)",
                        self.src_name,
                        name,
                        rate,
                        ", ".join(f"{a}-{b}" for a, b in chat[name]),
                    )
                else:
                    logger.info(
                        "%s: region %r reads like stream chat (%.0f lines/h): no feed events",
                        self.src_name,
                        name,
                        rate,
                    )
            elif label == "short":
                info["label"] = "feed"
                info["too_short"] = True
                logger.warning(
                    "%s: region %r reads %.0f lines/h, like chat, but the footage is too "
                    "short to tell; kept as a feed",
                    self.src_name,
                    name,
                    rate,
                )
            elif label == "unsure":
                info["label"] = "feed"
                info["unsure"] = True
                logger.warning(
                    "%s: region %r may be stream chat (%.0f lines/h); kept as a feed",
                    self.src_name,
                    name,
                    rate,
                )
            report[name] = info | {"dropped": {}}
        # kills read only by plate_split (``_plate``, #1789) in a region that reads like chat,
        # or may: a chat line with an emote can look like a name, an icon on a plate and a name
        chatty = {
            n
            for n, r in report.items()
            if r["label"] == "chat" or any(r.get(k) for k in ("chat_like", "unsure", "too_short"))
        }
        # ... or in a region whose kills are a tiny share of its merged lines (#1793)
        kills: dict[str, int] = {}
        for e in tracker.events:
            if e["type"] == "kill" and e.get("region") in report:
                kills[e["region"]] = kills.get(e["region"], 0) + 1
        sparse = {
            n for n, r in report.items() if kills.get(n, 0) < PLATE_MIN_KILL_SHARE * r["merged"]
        }
        plate_out = chatty | sparse
        if chat or plate_out:

            def in_log(e: dict[str, Any]) -> bool:
                y = e.get("_row_y")
                return y is not None and any(a <= y <= b for a, b in chat[e["region"]])

            def row_notices_only(e: dict[str, Any]) -> bool:
                """An event only a ``row_notices`` feed reads: a row notice or an icon kill
                line. Discovery's kill feed label of a region that reads like chat is no
                icon feed, its log bands included (#1846)."""
                return e["type"] == "notice" or e.get("entry") == "icon"

            kept = []
            for e in tracker.events:
                if (e.get("region") in chat and (not in_log(e) or row_notices_only(e))) or (
                    e.get("_plate") and e.get("region") in plate_out
                ):
                    dropped = report[e["region"]]["dropped"]
                    dropped[e["type"]] = dropped.get(e["type"], 0) + 1
                else:
                    kept.append(e)
            tracker.events = kept
            for name in sorted(plate_out - set(chat)):
                n = report[name]["dropped"].get("kill", 0)
                if n and name in chatty:
                    logger.info(
                        "%s: region %r may be stream chat: %d kill(s) read only at an icon on a "
                        "plate left out",
                        self.src_name,
                        name,
                        n,
                    )
                elif n:
                    logger.info(
                        "%s: region %r reads few kills for its %d lines: %d kill(s) read only "
                        "at an icon on a plate left out",
                        self.src_name,
                        name,
                        report[name]["merged"],
                        n,
                    )
        # the notice rows of a region that reads like chat are no menu text either (#1846)
        for i, dets in self.notice_dets.items():
            if any(dets.get(name) for name in chat):
                self.frame_boxes[i]["boxes"] = _spot_boxes(
                    bs for name, bs in dets.items() if name not in chat
                )
        self._still_without_chat({name: report[name]["bands"] for name in chat})
        stats["feed_regions"] = report  # empty: the pass had no feed region (self-checks, #1073)

    def _still_without_chat(self, chat: dict[str, list[dict[str, Any]]]) -> None:
        """Give the frame records their still run ids again without the thumbnail cells that
        the chat bands of the ``chat`` regions (their :meth:`_bands`; the whole region without
        any) touch: stream chat scrolls on while the menu behind it holds still (#1850), and
        without those of the HUD map's webcam boxes (:attr:`webcams`, #1875). Only cells inside
        the picture count (:func:`_picture_cells`). When the other cells see less than
        :attr:`MenuParams.static_min_area` of the picture, the webcam's stay in; when they still
        do, the records are left as they are."""
        if not self.thumbs:
            return
        boxes = []
        for name, bands in chat.items():
            x, y, w, h = self.rects[name]
            m = self.ref[name][2]
            rows = [(b["y0"], b["y1"]) for b in bands if b["label"] == "chat"] if bands else None
            spans = [(y, y + h)] if rows is None else [(m.px_y(a), m.px_y(b)) for a, b in rows]
            boxes += [(x, math.floor(a), x + w, math.ceil(b)) for a, b in spans]
        if self.webcams and self._still_without([*boxes, *self.webcams]):
            self.stats["static_webcams"] = len(self.webcams)
        elif boxes:
            self._still_without(boxes)

    def _still_without(self, boxes: list[tuple[int, int, int, int]]) -> bool:
        """Give the frame records their still run ids again without the thumbnail cells
        ``boxes`` (x0, y0, x1, y1 frame px) touch (:meth:`_still_without_chat`); False, and the
        records left as they are, when no cell is left out or the other cells see less than
        :attr:`MenuParams.static_min_area` of the picture."""
        clear = _clear_cells(self.still_rect, boxes)
        left = clear if self.still_cells is None else clear[self.still_cells]
        if left.all() or self.still_area * left.mean() < MENU.static_min_area:
            return False
        if self.still_cells is not None:
            clear &= self.still_cells
        runs = StillRuns(self.interp.params.fps)
        for i, thumb in self.thumbs.items():
            record = self.frame_boxes[i]
            record["still"] = runs.add(record["t"], _grey(thumb)[clear])
        return True

    def finish(self) -> list[dict[str, Any]]:
        """The events, after the menu frames' sightings are dropped (JSON presets)."""
        tracker, stats = self.interp.tracker, self.stats
        self._drop_chat()
        self.interp.drop_labels()
        self.interp.drop_notice_kills()
        menu: set[float] = set()
        if self.menus:
            feeds = {r.name for r in self.regions if r.kind == "feed"}

            def feed_event(e: dict[str, Any]) -> bool:
                """Feed sightings and kills (kills come from the feed region); :func:`kept`
                decides which keep their menu sightings. Feed rows read as notices
                (``row_notices``) are dropped like other notices. A player popup's kills are
                no feed events (#1534)."""
                t = e.get("type")
                return (t == "kill" and e.get("entry") != "popup") or (
                    e.get("region") in feeds and t != "notice"
                )

            # still screens' opening times: menu rows read as icon kills open with the
            # screen, a real kill turns up partway through a still stretch
            opened = [
                run[0]["t"]
                for run in still_stretches(self.frame_boxes)
                if run[0].get("still") is not None and len(run) >= MENU.static_min_frames
            ]

            # when screens opened (#1534), filled in once the menu rules ran: the still
            # stretches' openings and the frames whose menu rule (no ``fill``) differs from the
            # frame before's, so also the first frame of each run of such menu frames. The box
            # rules (``cover``, ``jump``, ``list``) are one kind: a change between them is no
            # opening, as a popup's own text can turn a ``jump`` frame into a ``cover`` one
            onsets: list[float] = []
            # feed events of one region first read on one frame (see :func:`_feed_changed`)
            together: Counter[tuple[str | None, float]] = Counter()

            def kept(e: dict[str, Any]) -> bool:
                """Events that keep their sightings on menu frames. A feed event first read
                before a menu span keeps them; one first read inside it only when the feed
                changed (:func:`_feed_changed`, #1531): a menu or scoreboard drawn over the
                feed shows rows that are no fresh event. A kill line (:data:`LINE_ENTRIES`)
                keeps them only when the feed changed and its names have two team colours:
                a coloured menu row opens with its menu.
                A player popup's kill and assist lines (``entry`` ``"popup"``, #1534) are kept
                when first read more than :attr:`MenuParams.static_feed_guard_s` after their
                menu span began and after the screen they sit on opened (``onsets``): a centre
                popup sits where pause and results screens draw, and a results screen shows its
                kill line when it opens, also right after other menu frames, while a popup on
                gameplay the menu test took for a menu turns up partway through it."""
                t0 = e["_times"][0]
                if e.get("entry") == "popup":
                    return _feed_changed(t0, menu_spans, onsets, 1)
                if not feed_event(e):
                    return False
                changed = _feed_changed(t0, menu_spans, onsets, together[e.get("region"), t0])
                if e.get("entry") in LINE_ENTRIES:
                    return _two_hues(e) and changed
                inside = any(a <= round(t0, 2) < b for a, b in menu_spans)
                return not inside or changed

            def feed_activity(e: dict[str, Any]) -> bool:
                """Feed events that guard still frames from the static rule: not icon kills
                first read within MENU.static_feed_guard_s of a still screen's opening."""
                if not feed_event(e):
                    return False
                t0 = e["_times"][0]
                icon = e.get("entry") == "icon"
                return not icon or all(abs(t0 - t) > MENU.static_feed_guard_s for t in opened)

            tracked = tracker.events
            feed_times = {t for e in tracked if feed_activity(e) for t in e["_times"]}
            # new menu text: when texts that are no preset phrase were first read, until when
            # shown; ``end`` moves only on the frames a region is read, so it is padded by one
            # read interval
            step: dict[str | None, float] = {
                r.name: r.every / self.interp.params.fps for r in self.regions
            }
            unknown = [e for e in tracked if e.get("unknown")]

            def shown(e: dict[str, Any]) -> tuple[float, float]:
                return e["_times"][0], e["end"] + step.get(e.get("region"), 0.0)

            max_gap = MENU.static_max_gap_s if self.still_runs is None else self.still_runs.max_gap
            frames = self.frame_boxes
            lines = [e for e in unknown if e.get("region") not in feeds]
            text_spans = [shown(e) for e in lines]
            text_keys: list[Any] = [(e.get("region"), e["_key"]) for e in lines]  # a line's spans
            det = {r.name for r in self.regions if r.gate == "det"}
            moving = [_moving(e, det, self.interp.text_scale) for e in lines]
            for name in sorted(feeds):  # a feed's rows are one stack (see MENU.text_lines)
                rows = [e for e in unknown if e.get("region") == name]
                # the rows that stay as lines of their own, then those on screen together merged
                staying = staying_spans(
                    frames, [shown(e) for e in rows], [(name, e["_key"]) for e in rows], max_gap
                )
                for i, span in enumerate(feed_stacks(staying)):
                    text_spans.append(span)
                    text_keys.append((name, i))
                    moving.append(False)
            moving_lines: list[bool] | None = moving
            if self.still_runs is None:
                feed_times, text_spans, moving_lines = None, None, None
            rules, menu_info = menu_rules(
                frames,
                feed_times=feed_times,
                text_spans=text_spans,
                text_keys=text_keys,
                max_gap=max_gap,
                moving=moving_lines,
            )
            if menu_logger.isEnabledFor(logging.DEBUG):  # the logger of its lines
                _log_menu_frames(
                    self.src_name,
                    frames,
                    rules,
                    menu_info,
                    tracked,
                    feed_times,
                    text_spans,
                    text_keys,
                    max_gap,
                    moving_lines,
                )
            onsets.extend(opened)
            last = "none"
            for f in frames:
                rule = rules[f["id"]]
                kind = "box" if rule in ("cover", "jump", "list") else rule
                if kind not in ("none", "fill") and kind != last:
                    onsets.append(f["t"])
                last = kind
            menu = {f["t"] for f in frames if rules[f["id"]] != "none"}
            menu_spans = merge_menu_frames(menu, self.interp.params.fps)
            together.update(
                (e.get("region"), e["_times"][0]) for e in tracker.events if feed_event(e)
            )
            tracker.drop_sightings(menu, keep=kept)
            self.interp.digits.drop_sightings(menu)
            stats["menu_frames"] = len(menu)
            stats["menu_spans"] = menu_spans
            stats["static_frames"] = sum(r == "static" for r in rules.values())
            stats["text_frames"] = sum(r == "text" for r in rules.values())
        tracker.events = merge_kill_reads(tracker.events)  # needs the sightings' times
        tracker.events = merge_row_notices(  # needs the sightings' times too
            tracker.events, (r.name for r in self.regions if r.kind == "feed")
        )
        tracker.events = pair_popup_kills(tracker.events, self.interp.tags)
        events = tracker.finish()
        if self.feed_notices:
            feeds = {r.name for r in self.regions if r.kind == "feed"}
            events = [
                e
                for e in events
                if not (
                    e.get("type") == "notice"
                    and e.get("region") in feeds
                    and e["end"] - e["t"] > ROW_NOTICE_MAX_S
                )
            ]
        spans = replay_spans(events)
        if spans:  # kills shown again in a replay are no kills of the player
            replay_step = (
                max(r.every for r in self.regions if r.kind == "replay") / self.interp.params.fps
            )
            stats["replays"] = len(spans)
            stats["replay_kills"] = mark_replay_kills(events, spans, replay_step)
        events = collapse_banner_bursts(events)
        events = learn_announcements(events, self.interp.digits.finish())
        if any(r.kind == "score" for r in self.regions):
            scores, stats["score_slots"] = self.scores.finish(menu)
            events += scores
        for e in events:
            e["kind"] = "ocr"
        return events
