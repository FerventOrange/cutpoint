"""Event tracking of the OCR layer (split from ``killfeed.py``, #1085 A347).

:class:`EventTracker` turns repeated sightings into events; the passes over a source's events
(:func:`merge_kill_reads`, :func:`collapse_banner_bursts`, :func:`learn_announcements`,
:func:`mark_replay_kills`, :func:`link_teamkills`, :func:`derive_streaks`) follow it.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any

import numpy as np

from cutpoint.events.feed_parser import _alnum_len, _fold, kill_text, norm, similar
from cutpoint.events.text import alnum_tokens, has_letter_run, letter_runs

# --------------------------------------------------------------------------- tracking


FUZZY = 0.8  # SequenceMatcher ratio for phrase / dedupe matches
PERSIST_S = 8.0  # an entry seen again within this is the same event
# Kill lines tracked by their two names: icon lines and the kills of a clock-stamped log
LINE_ENTRIES = ("icon", "text")
VEHICLES = ("killer_vehicle", "victim_vehicle")
# Two reads of an icon kill line's name are one name when the shorter shares a run of
# ICON_PART of its characters with the longer (a cut read with noise at the cut)
ICON_PART = 0.8
# ... or when the shorter is within one edit per ICON_EDIT_CHARS of its characters (at least
# one) of a start of the longer (misread letters: "NAVA" for "NOVA", "DRARNATI" of
# "DRAMATICRAIL39")
ICON_EDIT_CHARS = 4
# Reads of one kill row that were not matched as it was tracked (a name split at the wrong
# place, a different cut of it) are one kill when the later read starts within KILL_ROW_S of the
# earlier one's start (a feed row lasts about 5 s: the median kill event of the measured footage
# is 4.7 s) and no later than KILL_REREAD_GAP_S after its last sighting (a row is missed for a
# few frames while it slides in or fades; at 3 frames a second that is a second or two).
KILL_ROW_S = 6.0
KILL_REREAD_GAP_S = 2.0
# ... within PAIR_ROW_S instead for a kill entry wrapped onto two rows (``_pair``, #1601): such
# entries stayed 9-13 s on screen on the measured footage, and their reads 7-11 s after the
# first one became kills of their own. One-row kills keep KILL_ROW_S.
PAIR_ROW_S = 14.0
# ... and in such a group a name read cut to its start or end, of at least CUT_MIN_CHARS
# characters, is that name (:func:`_cut`)
CUT_MIN_CHARS = 4
# ... and in such a group a read whose joined names (killer and victim) are PAIR_FUZZY alike is
# that entry (one-row groups keep FUZZY): on the measured footage a killer read cut and a victim
# read with its middle or its tag missing were 0.77-0.79 alike
PAIR_FUZZY = 0.75
SAME_NAME = 0.9  # a side this similar is the same name, so a mismatch on the other side is a kill
# ... and a side this little similar (difflib ratio of the folded names) that is neither nested
# nor misread is clearly another name: a killer's second kill, not an OCR variant of the first
OTHER_NAME = 0.5
# A banner phrase that comes back BANNER_BURST_MIN times running, each time within
# BANNER_BURST_GAP_S of the last, on the same longer line of text, is text that stays on a
# screen (a scoreboard with player names, a tournament table), not announcements. Such banners
# on the measured gameplay were at least 45 s apart and never three in a row within a minute.
BANNER_BURST_GAP_S = 60.0
BANNER_BURST_MIN = 3
# Learned announcements (:func:`learn_announcements`): a word of a big-text line no phrase
# matched, or a short line with digits and a word read as its shape ("4 VS 5" is "# VS #"; a
# bare number such as "+100" or "12:34" is never learned), that comes back as a short pop-up
# all through a source is an announcement. Notice-sized lines never are: item and action
# prompts recur there. Appearances: reads of
# the key that start within ANNOUNCE_BRIEF_S of the previous one's end are one (one pop-up read
# in two regions); one longer than ANNOUNCE_LONG_S is a label or a place name, not a pop-up. A
# key is learned with at least ANNOUNCE_MIN_N short appearances, at most ANNOUNCE_LONG_SHARE of
# all its appearances long, a median gap of at least ANNOUNCE_MIN_GAP_S between the short ones,
# and short ones in at least ANNOUNCE_MIN_PARTS different ANNOUNCE_PART_S stretches (so at
# least 30 minutes of one source).
ANNOUNCE_MIN_N = 10
ANNOUNCE_BRIEF_S = 8.0
ANNOUNCE_LONG_S = 30.0
ANNOUNCE_LONG_SHARE = 0.2
ANNOUNCE_MIN_GAP_S = 30.0
ANNOUNCE_PART_S = 600.0
ANNOUNCE_MIN_PARTS = 4
# ... and not a mark that stays on screen (a channel logo whose reads drop out, #1909): its
# appearances (from the first read to the last one's end) cover at most ANNOUNCE_MAX_SHARE of
# the time from the key's first read to its last. A 5 s pop-up every 30 s (the densest the gap
# gate lets through) covers 17%, and no key learned on the cached bench results covered more
# than 8.5%; a mark read a quarter of the time or more is held, not popping up.
ANNOUNCE_MAX_SHARE = 0.25
# ... and not a mark that comes back on a timer (#1909): the median distance of the gaps
# between its short appearances from their median gap is more than ANNOUNCE_REGULAR of that
# median. A timer's gaps differ only by a read or two (a missed showing doubles one gap, which
# a median ignores); gaps tied to play vary far more. 5% is half a minute on a 10-minute cycle.
ANNOUNCE_REGULAR = 0.05
ANNOUNCE_WORD_LETTERS = 4  # a word of 4 letters or more, any script (a letter's marks are in it)


def _count_read(reads: dict[tuple, dict[str, Any]], fields: dict[str, Any]) -> dict[str, Any]:
    """Count a kill line's read ``fields`` in ``reads`` (keyed by its names): its count ``n``,
    its names' colours (of its first sighting) and per side the vehicle read most often, the
    longest of equals (a cut read such as "Fe" of "Fenwick" does not stick, #1349); each
    vehicle's reads are counted in ``_vehicles``. Returns the read's entry."""
    read = (fields.get("killer"), fields.get("victim"))
    seen = reads.setdefault(
        read,
        {"n": 0, "_vehicles": {k: {} for k in VEHICLES}}
        | {k: fields.get(k) for k in ("killer_hue", "victim_hue")},
    )
    seen["n"] += 1
    for k in VEHICLES:
        counts = seen["_vehicles"][k]
        if fields.get(k):
            counts[fields[k]] = counts.get(fields[k], 0) + 1
        seen[k] = max(counts, key=lambda v: (counts[v], len(v))) if counts else None
    return seen


class EventTracker:
    """De-duplicates repeated sightings into events with a start and an end."""

    def __init__(self, persist_s: float, fuzzy: float) -> None:
        self.persist_s = persist_s
        self.fuzzy = fuzzy
        self.events: list[dict[str, Any]] = []
        self._active: list[dict[str, Any]] = []
        self.touched: list[dict[str, Any]] = []  # events seen since reset_touched()

    def reset_touched(self) -> None:
        """Start collecting the events matched or created by the next sightings."""
        self.touched = []

    def keep_alive(self, events: list[dict[str, Any]], t: float) -> None:
        """Extend ``events`` to ``t`` without a new reading (their text is still
        on screen: the region's text layout did not change). ``_kept`` counts such frames
        per event (the menu test's moving lines, :attr:`MenuParams.text_move_px`)."""
        for e in {id(e): e for e in events}.values():
            e["end"] = round(t, 2)
            e["_kept"] = e.get("_kept", 0) + 1

    @staticmethod
    def _same_victim(e: dict[str, Any], fields: dict[str, Any]) -> bool:
        """Same player victim (name + vehicle): one kill even if the actor's name
        was misread. AI targets (no vehicle group) never match this way."""
        if not (e.get("victim_vehicle") and fields.get("victim_vehicle")):
            return False
        return (
            similar(
                f"{e.get('victim')}{e['victim_vehicle']}",
                f"{fields.get('victim')}{fields['victim_vehicle']}",
            )
            >= 0.85
        )

    @staticmethod
    def _nested(a: str | None, b: str | None) -> bool:
        """Whether one name (normalized, spaces ignored) is part of the other: a read cut
        while the line slides in or fades ("BOXE" of "BOXER7"), allowing OCR noise at the cut
        (at least :data:`ICON_PART` of the shorter name in one run: "PDRAMATIC" of
        "DRAMATICRAIL39")."""
        na, nb = norm(a or "").replace(" ", ""), norm(b or "").replace(" ", "")
        if not (na and nb):
            return False
        m = difflib.SequenceMatcher(None, na, nb, autojunk=False)
        run = m.find_longest_match(0, len(na), 0, len(nb)).size
        return run >= ICON_PART * min(len(na), len(nb))

    @staticmethod
    def _misread(a: str | None, b: str | None) -> bool:
        """Whether one name (normalized, spaces ignored) is the other, or its start (a cut
        read), but for misread letters: the shorter one is within one edit per
        :data:`ICON_EDIT_CHARS` characters (at least one) of a start of the longer. A short
        name misread by one letter ("NAVA" for "NOVA", "KLP" for "KIP") or a cut read with
        "rn" for "m" ("DRARNATI" of "DRAMATICRAIL39") is no other name."""
        na, nb = norm(a or "").replace(" ", ""), norm(b or "").replace(" ", "")
        if not (na and nb):
            return False
        short, long = sorted((na, nb), key=len)
        row = list(range(len(long) + 1))  # edits from "" to each start of ``long``
        for i, ch in enumerate(short, 1):
            prev, row = row, [i]
            for j, c in enumerate(long, 1):
                row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (ch != c)))
        return min(row) <= max(1, len(short) // ICON_EDIT_CHARS)

    @staticmethod
    def _other_victim(e: dict[str, Any], fields: dict[str, Any]) -> bool:
        """Whether a kill event and a kill sighting of one killer (the key) name clearly
        different victims (:func:`_other_name`): a second kill by the same killer, not a
        misread of the first (an OCR variant of the victim stays one kill)."""
        if e["type"] != "kill" or fields.get("verb") != "kill":
            return False
        return _other_name(e.get("victim") or "", fields.get("victim") or "")

    def _same_line(self, e: dict[str, Any], fields: dict[str, Any]) -> bool:
        """Whether an icon kill event and a sighting are one line: per side the names are
        nested (:meth:`_nested`), misread (:meth:`_misread`) or similar. Two lines of one
        killer ("Alder > Kip", "Alder > Boxer7") are two kills even when a long killer name
        makes the keys similar. (:meth:`see` also takes the same raw row text, whatever its cut,
        and the same names as cut by width.)"""
        return self._same_names(
            (e.get("killer"), e.get("victim")), (fields.get("killer"), fields.get("victim"))
        )

    def _same_names(self, a: tuple[str | None, ...], b: tuple[str | None, ...]) -> bool:
        """Whether two (killer, victim) pairs are one line by :meth:`_same_line`'s rule."""
        return all(
            self._nested(x, y) or self._misread(x, y) or similar(x or "", y or "") >= self.fuzzy
            for x, y in zip(a, b, strict=True)
        )

    @staticmethod
    def _flat_raw(fields: dict[str, Any]) -> str:
        """The sighting's raw row text as its upper-cased letters and digits only (no spaces), "" when it
        has none: the same row read again with another cut has the same one."""
        return norm(fields.get("raw") or "").replace(" ", "")

    @staticmethod
    def _best_read(reads: dict[tuple, dict[str, Any]]) -> tuple:
        """The (killer, victim) read of the most letters and digits over both names among the
        ``reads`` (read: its count ``n``) seen at least twice, or among all when none repeats
        (a tie keeps the earlier read; :meth:`_most_complete`)."""
        pool = [r for r in reads if reads[r]["n"] >= 2] or list(reads)
        return max(pool, key=lambda r: _alnum_len(r[0] or "") + _alnum_len(r[1] or ""))

    @staticmethod
    def _see_wide(e: dict[str, Any], wide: tuple) -> None:
        """Count a read's names as cut by width (``wide``) for the icon kill line ``e``: its
        ``_wide`` are those of its most complete such read, as :meth:`_most_complete` picks
        the names (#1596). Identity only: the event's names stay those of
        :meth:`_most_complete`, and ``_wide`` is written to no file."""
        e.setdefault("_wide_reads", {}).setdefault(wide, {"n": 0})["n"] += 1
        e["_wide"] = EventTracker._best_read(e["_wide_reads"])

    @staticmethod
    def _most_complete(e: dict[str, Any], fields: dict[str, Any]) -> None:
        """An icon kill line's names and colours from its most complete read, whatever its
        confidence: each read (killer, victim) of the line is counted in ``_reads``, and the
        names are those of the read with the most letters and digits over both names among
        the reads seen at least twice, or among all when none repeats (a read with junk
        glued on, seen once, does not win; both names from one read, so two bad splits are
        not combined; a tie keeps the earlier read). Only reads of one line
        (:meth:`_same_line`) get here. Measured on one VOD: a cut read ("dramati", 0.95)
        often has a higher confidence than the whole line ("dramatic_rail39", 0.91). The
        vehicles are those of that read, or of the most seen read that has one (#1349)."""
        # a kill first read with no entry (a log row before its clock showed) has no reads yet
        _count_read(e.setdefault("_reads", {}), fields)
        killer, victim = EventTracker._best_read(e["_reads"])
        best = e["_reads"][(killer, victim)]
        e |= {k: best[k] for k in ("killer_hue", "victim_hue")}
        by_count = sorted(e["_reads"].values(), key=lambda r: -r["n"])
        for k in VEHICLES:
            e[k] = best[k] or next((r[k] for r in by_count if r[k]), None)
        e |= {"killer": killer, "victim": victim}
        e["text"] = kill_text(e)

    def see(
        self, t: float, etype: str, key: str, exclusive: bool = False, **fields: Any
    ) -> dict[str, Any] | None:
        """Record a sighting; returns the new event or None if it was a repeat.

        With ``exclusive`` an event matches at most one sighting per frame
        (time ``t``): two similar feed rows on screen at once are two events. An icon line
        is also the same event when its raw row text (letters and digits, spaces ignored;
        ``_raws``) was already read for it, so a row read again with another cut of its names
        stays one kill, or when its names as cut by width (``_wide``, set only for a read the cut
        by width accepted) are one line (:meth:`_same_names`) with those of the event
        (:meth:`_see_wide`): the reads the cut by width made one kill before #1575 stay one
        (#1596). A sighting without ``_wide`` (a read the cut by width rejects, a log row) is
        matched by its own names only and adds nothing to the event's ``_wide``: names the cut
        by width never gave are not compared as if it had.
        """
        self._active = [e for e in self._active if t - e["end"] <= self.persist_s]
        flat = self._flat_raw(fields)
        wide = fields.pop("_wide", None)
        wide = tuple(wide) if wide else None
        for e in self._active:
            if exclusive and e.get("_seen_t") == t:
                continue
            # " #n" keys (repeated identical feed rows) only match exactly
            dup = " #" in key or " #" in e["_key"]
            icon = e.get("entry") in LINE_ENTRIES and fields.get("entry") in LINE_ENTRIES
            if icon:  # one line by its names (:meth:`_same_line`) or raw text; key: the killer's
                match = (
                    e["_key"] == key
                    if dup
                    else self._same_line(e, fields)
                    or (bool(flat) and flat in e.get("_raws", ()))
                    or (wide is not None and "_wide" in e and self._same_names(e["_wide"], wide))
                    # one victim (name and vehicle) with a misread killer; on icon lines, which
                    # always read the victim's vehicle, not with a clearly other killer: two
                    # players can shoot down one victim's vehicle (#1349)
                    or (
                        exclusive
                        and self._same_victim(e, fields)
                        and not (
                            e.get("entry") == fields.get("entry") == "icon"
                            and _other_name(e.get("killer") or "", fields.get("killer") or "")
                        )
                    )
                )
            else:
                match = (
                    e["_key"] == key or (not dup and similar(e["_key"], key) >= self.fuzzy)
                ) and not self._other_victim(e, fields)
                match = match or (exclusive and self._same_victim(e, fields))
            if e["type"] == etype and match:
                # only plate_split's reads (``_plate``, #1789): every read of the event was one
                plate = bool(e.get("_plate")) and bool(fields.get("_plate"))
                e["end"] = round(t, 2)
                e["sightings"] += 1
                e["_seen_t"] = t
                e["_times"].append(t)
                if icon and flat:
                    e.setdefault("_raws", set()).add(flat)
                if fields.get("_pair"):  # a two-row read of the line, whatever its confidence
                    e["_pair"] = True
                if fields.get("confidence", 0) > e.get("confidence", 0):
                    # keep a player flag found in any reading
                    flags = {
                        k: bool(e.get(k)) or bool(fields.get(k))
                        for k in ("player", "player_kill", "player_death")
                        if k in fields
                    }
                    e.update({k: v for k, v in fields.items() if k != "text"} | flags)
                if icon:
                    self._most_complete(e, fields)
                    if wide is not None:
                        self._see_wide(e, wide)
                    # the names may come from a read of lower confidence: keep a player
                    # flag found in any read
                    for k in ("player", "player_kill", "player_death"):
                        if k in fields:
                            e[k] = bool(e.get(k)) or bool(fields[k])
                e.pop("_plate", None)
                if plate:
                    e["_plate"] = True
                self.touched.append(e)
                return None
        ev = {
            "t": round(t, 2),
            "end": round(t, 2),
            "type": etype,
            "_key": key,
            "sightings": 1,
            "_seen_t": t,
            "_times": [t],
            **fields,
        }
        if fields.get("entry") in LINE_ENTRIES:  # the reads of a kill line (_most_complete)
            ev["_reads"] = {}
            _count_read(ev["_reads"], fields)
            ev["_raws"] = {flat} if flat else set()
            if wide is not None:
                self._see_wide(ev, wide)
        self.events.append(ev)
        self._active.append(ev)
        self.touched.append(ev)
        return ev

    def drop_sightings(
        self, times: set[float], keep: Callable[[dict[str, Any]], bool] | None = None
    ) -> None:
        """Forget the sightings at ``times`` (menu frames), except those of the
        events ``keep`` accepts (feed sightings and kills).

        An event seen only then is dropped; the others start at their first
        remaining sighting and count only the remaining ones, and one whose last
        sighting was dropped ends at its last remaining one.
        """
        kept = []
        for e in self.events:
            if keep is not None and keep(e):
                kept.append(e)
                continue
            seen = [t for t in e["_times"] if t not in times]
            if seen:
                if e["_times"][-1] in times:  # its last sightings were dropped: it ends earlier
                    e["end"] = round(seen[-1], 2)
                e["_times"], e["sightings"] = seen, len(seen)
                e["t"] = round(seen[0], 2)
                kept.append(e)
        ids = {id(e) for e in kept}
        self.events = kept
        self._active = [e for e in self._active if id(e) in ids]

    def finish(self, min_sightings: int = 1) -> list[dict[str, Any]]:
        """Events with internal keys removed (single sightings optionally dropped).

        Teamkill flags are (re)computed by :func:`link_teamkills`.
        """
        out = []
        for e in self.events:
            if e.get("unknown") and e["sightings"] < 2:
                continue  # one-frame OCR noise in a generic text region
            if e["sightings"] >= min_sightings or e["type"] == "banner":
                out.append({k: v for k, v in e.items() if not k.startswith("_")})
        return out


def _other_name(a: str, b: str) -> bool:
    """Whether two reads of a name are clearly two names: both read, their folded forms
    (:func:`~cutpoint.events.feed_parser._fold`, look-alikes such as "8" and "B" as one) similar
    by less than :data:`OTHER_NAME` and neither nested nor misread
    (:meth:`EventTracker._nested`, :meth:`EventTracker._misread`)."""
    x, y = _fold(a), _fold(b)
    if not (x and y):
        return False
    return (
        difflib.SequenceMatcher(None, x, y).ratio() < OTHER_NAME
        and not EventTracker._nested(x, y)
        and not EventTracker._misread(x, y)
    )


def _same_kill_read(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two kill events are reads of one feed row: per side the names are nested,
    misread or similar (:meth:`EventTracker._same_line`'s rules), or the two names joined
    are similar (:data:`FUZZY`; OCR can cut the row between the names at another place, so
    neither side matches). Never when the two were seen in one frame (``_times``, which the
    tracker keeps until it finishes): the tracker keeps two rows on screen at once apart on
    purpose. Never when one side is the same player and the other clearly another (a killer
    with two victims, a victim of two killers): that is two kills. A wrong cut changes both
    sides, so a side that is nearly the same name (:data:`SAME_NAME`) while the other does not
    match is two kills too ("Alderwick > Boxer77" and "Alderwick > Boxer12")."""
    if set(a.get("_times", ())) & set(b.get("_times", ())):
        return False
    sides = [(_fold(a.get(s) or ""), _fold(b.get(s) or "")) for s in ("killer", "victim")]
    if not all(x and y for x, y in sides):
        return False
    ratios = [difflib.SequenceMatcher(None, x, y).ratio() for x, y in sides]
    if max(ratios) >= 0.9 and min(ratios) < 0.5:
        return False
    if all(
        EventTracker._nested(x, y) or EventTracker._misread(x, y) or r >= FUZZY
        for (x, y), r in zip(sides, ratios, strict=True)
    ):
        return True
    if max(ratios) >= SAME_NAME:
        return False
    joined = difflib.SequenceMatcher(None, sides[0][0] + sides[1][0], sides[0][1] + sides[1][1])
    return joined.ratio() >= FUZZY


def _has_pair(group: list[dict[str, Any]]) -> bool:
    """Whether a group of :func:`merge_kill_reads` holds a kill entry wrapped onto two rows."""
    return any(x.get("_pair") for x in group)


def _cut(a: str, b: str) -> bool:
    """Whether the shorter of two folded names is the start or the end of the other, at least
    :data:`CUT_MIN_CHARS` long: a name read cut while its entry slides in or out."""
    short, long = sorted((a, b), key=len)
    return (
        len(short) >= CUT_MIN_CHARS
        and short != long
        and (long.startswith(short) or long.endswith(short))
    )


def _pair_read_score(group: list[dict[str, Any]], e: dict[str, Any]) -> float | None:
    """How close the kill ``e`` is to a group holding a wrapped entry (#1601) by its names:
    the best ratio of the joined names (killer and victim) over the group's reads that ``e``
    is a read of, or None when it is a read of none. ``e`` is a read of ``x`` by
    :func:`_same_kill_read`; when per side the names are nearly the same (:data:`SAME_NAME`) or
    one is a cut of the other (:func:`_cut`); or when the joined names are similar
    (:data:`PAIR_FUZZY`, below the one-row :data:`FUZZY`), also when one side is nearly the
    same name, which :func:`_same_kill_read` takes for a killer's second kill. Names clearly
    other on one side (under :data:`OTHER_NAME` while the other is nearly the same) stay two
    kills, unless that side is a cut (a short cut of a long name is that little alike)."""
    best = None
    for x in group:
        sides = [(_fold(x.get(s) or ""), _fold(e.get(s) or "")) for s in ("killer", "victim")]
        if not all(a and b for a, b in sides):
            continue
        ratios = [difflib.SequenceMatcher(None, a, b).ratio() for a, b in sides]
        joined = difflib.SequenceMatcher(
            None, sides[0][0] + sides[1][0], sides[0][1] + sides[1][1]
        ).ratio()
        cuts = [_cut(a, b) for a, b in sides]
        low = [r < OTHER_NAME and not c for c, r in zip(cuts, ratios, strict=True)]
        if max(ratios) >= SAME_NAME and any(low):  # a cut on the other side is no other name
            continue
        one = all(c or r >= SAME_NAME for c, r in zip(cuts, ratios, strict=True))
        one = one or _same_kill_read(x, e) or joined >= PAIR_FUZZY
        if one and (best is None or joined > best):
            best = joined
    return best


def merge_kill_reads(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge the kill events that are reads of one feed row into one (the events not merged
    away are returned in their order; the merged one is updated in place). Run on the
    tracker's events, which still have their ``_times`` (:meth:`EventTracker.finish` removes
    them).

    The tracker joins sightings of a row when their names match side by side, which fails for
    OCR variants and for a row split at another place ("Mari > goldKip" and "Marigold > Kip"),
    so one row can leave two kills, which would count twice. Reads of one row are
    close in time (:data:`KILL_ROW_S`, or :data:`PAIR_ROW_S` for a group holding a kill entry
    wrapped onto two rows; :data:`KILL_REREAD_GAP_S`) and have the same names
    (:func:`_same_kill_read`). The read kept is that of the most letters and digits over both
    names among those seen at least twice, or among all when none was (a cut read often has a
    higher confidence than the whole row, as in :meth:`EventTracker._most_complete`; the more
    confident one on a tie). It starts at the first read's start and ends at the last read's end,
    counts all the sightings and keeps any player flag of the reads. Two kills of one killer, or
    of one victim, with another name on the other side stay two.

    A group holding a kill entry wrapped onto two rows (``_pair``, #1601) also takes the reads
    :func:`_pair_read_score` finds its own, and of several such groups the read joins the one
    of the most similar joined names (two entries of one killer on screen together)."""
    kills = sorted((e for e in events if e.get("type") == "kill"), key=lambda e: e["t"])
    groups: list[list[dict[str, Any]]] = []
    live: list[list[dict[str, Any]]] = []  # the groups that can still take a read
    for e in kills:
        live = [
            g
            for g in live
            if e["t"] - g[0]["t"] <= (PAIR_ROW_S if _has_pair(g) else KILL_ROW_S)
            and e["t"] - max(x["end"] for x in g) <= KILL_REREAD_GAP_S
        ]
        open_ = [
            g
            for g in live
            if not any(set(x.get("_times", ())) & set(e.get("_times", ())) for x in g)
        ]
        # a wrapped entry's group (#1601) takes the read it is closest to by its names
        pairs = [(_pair_read_score(g, e), n) for n, g in enumerate(open_) if _has_pair(g)]
        scored = [(score, n) for score, n in pairs if score is not None]
        if scored:
            open_[max(scored, key=lambda sn: (sn[0], -sn[1]))[1]].append(e)
            continue
        for g in open_:
            if not _has_pair(g) and any(_same_kill_read(x, e) for x in g):
                g.append(e)
                break
        else:
            groups.append([e])
            live.append(groups[-1])
    dropped: set[int] = set()
    for g in groups:
        if len(g) == 1:
            continue
        seen_twice = [x for x in g if x.get("sightings", 1) >= 2] or g
        best = max(
            seen_twice,
            key=lambda x: (
                _alnum_len(x.get("killer") or "") + _alnum_len(x.get("victim") or ""),
                x.get("confidence") or 0,
            ),
        )
        best["t"] = min(x["t"] for x in g)
        best["end"] = max(x["end"] for x in g)
        best["sightings"] = sum(x.get("sightings", 1) for x in g)
        if "_times" in best:
            best["_times"] = sorted({t for x in g for t in x.get("_times", ())})
        for k in ("player", "player_kill", "player_death"):
            if k in best:
                best[k] = any(bool(x.get(k)) for x in g)
        # a vehicle the kept read lacks, from the group's other reads (most sightings first)
        others = sorted((x for x in g if x is not best), key=lambda x: -x.get("sightings", 1))
        filled = False
        for k in VEHICLES:
            if not best.get(k):
                veh = next((x[k] for x in others if x.get(k)), None)
                if veh:
                    best[k], filled = veh, True
        if filled and best.get("type") == "kill":
            best["text"] = kill_text(best)
        dropped |= {id(x) for x in g if x is not best}
    return [e for e in events if id(e) not in dropped]


def collapse_banner_bursts(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first banner of each burst of text that stays on a screen (:data:`BANNER_BURST_MIN`
    or more in a row, each within :data:`BANNER_BURST_GAP_S` of the one before). Such text is a
    scoreboard or table that holds a phrase in a player name: its banners have a ``raw`` line
    longer than the phrase and the same line every time (:func:`similar`). Banners that
    announce something come in the same words each time but with nothing else on the line or
    with another ``detail`` each time ("ELIMINATED" and a name), so they are never collapsed,
    however often they come. The ones kept have ``recurrences``, the number of banners dropped
    after them. Other event types and the banners not in such a burst are returned as they
    were. Measured on a held-out scoreboard whose player names include "ACE": 14 banners within
    6 minutes, 10-50 s apart, all read from one screen."""
    texts: dict[int, str] = {}

    def screen(e: dict[str, Any]) -> str:
        """The text on the banner's line besides the phrase when it holds a name, else ""."""
        if id(e) not in texts:
            texts[id(e)] = _line_rest(e.get("raw") or "", e.get("text") or "")
        return texts[id(e)]

    banners = [e for e in events if e.get("type") == "banner"]
    dropped: set[int] = set()
    for run in _held_runs(banners, lambda e: e.get("text") or "", screen):
        run[0]["recurrences"] = len(run) - 1
        dropped |= {id(e) for e in run[1:]}
    return [e for e in events if id(e) not in dropped]


NAME_RUN = 3  # three letters in a row, any script, make a name (a letter's marks are in it)


def _line_rest(raw: str, phrase: str) -> str:
    """The text of the line ``raw`` besides ``phrase`` when it holds a name (three letters in a
    row), else "" (:func:`collapse_banner_bursts`)."""
    line = norm(raw).replace(" ", "")
    phrase = norm(phrase).replace(" ", "")
    # a score ("+100") is no screen, a name is; a phrase OCR reads the same wrong way every
    # time is removed at its best fuzzy match, or the leftover would pass as a name
    rest = line.replace(phrase, "", 1)
    if phrase and phrase not in line:
        best, at = 0.0, 0  # strictly better only, so a tie keeps the leftmost window
        for i in range(len(line) - len(phrase) + 1):
            ratio = difflib.SequenceMatcher(None, line[i : i + len(phrase)], phrase).ratio()
            if ratio > best:
                best, at = ratio, i
        if best >= FUZZY:
            rest = line[:at] + line[at + len(phrase) :]
    return rest if has_letter_run(rest, NAME_RUN) else ""


def _held_runs(
    events: list[dict[str, Any]],
    phrase: Callable[[dict[str, Any]], str],
    screen: Callable[[dict[str, Any]], str],
) -> list[list[dict[str, Any]]]:
    """The runs of ``events`` that are text staying on a screen: :data:`BANNER_BURST_MIN` or
    more in a row, each within :data:`BANNER_BURST_GAP_S` of the one before, with a similar
    ``phrase`` and the same ``screen`` text besides it (never an empty one)."""
    runs: list[list[dict[str, Any]]] = []
    for e in sorted(events, key=lambda e: e["t"]):
        for run in runs:
            if (
                e["t"] - run[-1]["t"] <= BANNER_BURST_GAP_S
                and screen(e)
                and similar(phrase(run[0]), phrase(e)) >= FUZZY
                and similar(screen(run[0]), screen(e)) >= FUZZY
            ):
                run.append(e)
                break
        else:
            runs.append([e])
    return [run for run in runs if len(run) >= BANNER_BURST_MIN and all(screen(e) for e in run)]


def _announce_keys(text: str) -> list[str]:
    """The keys a line can be learned by (:func:`learn_announcements`): its words of 4 letters
    or more, upper-case, any script; for a line with none, its shape: its upper-case words with
    each run of digits as "#" ("4 VS 5" is "# VS #"), when it has a word of 2 letters or more
    (none for a bare number: "+100", "12:34", "2 - 3"; none for one letter beside digits, a
    misread counter such as "x10")."""
    words = [w.upper() for w in letter_runs(text, ANNOUNCE_WORD_LETTERS)]
    if words:
        return list(dict.fromkeys(words))
    upper = text.upper()
    shape = " ".join(re.sub(r"\d+", "#", upper[a:b]) for a, b, _ in alnum_tokens(upper))
    return [shape] if has_letter_run(shape, 2) else []


def _announce_screen(e: dict[str, Any], key: str, learned: set[str], fixed: set[str]) -> str:
    """The text on an event's line besides the announcement, for the held-screen test: for a
    word ``key``, the rest of the line without the ``fixed`` words of the announcement (tokens of
    :func:`norm`) and every ``learned`` word in it when that holds a name (three letters in a
    row, as :func:`_line_rest`), else ""; for a shape, its digits."""
    text = e.get("text") or ""
    if letter_runs(key, ANNOUNCE_WORD_LETTERS) != [key]:
        return " ".join(re.findall(r"\d+", text))
    line = "".join(w for w in norm(text).split() if w not in fixed)
    for word in sorted(learned.intersection(_announce_keys(text)), key=len, reverse=True):
        line = line.replace(norm(word).replace(" ", ""), "", 1) if norm(word) else line
    return line if has_letter_run(line, NAME_RUN) else ""


def learn_announcements(
    events: list[dict[str, Any]], extra: Sequence[dict[str, Any]] = ()
) -> list[dict[str, Any]]:
    """Flag the big-text lines no phrase matched that come back as short pop-ups all through
    the source: ``announce`` True and ``announce_words`` (the learned keys in the line,
    :func:`_announce_keys`). Any such line counts, a one-word line too, but not notices (an item
    or action prompt recurs there as often) and not banners. ``extra``: the short big-text lines
    with digits that the interpretation keeps out of its events (:meth:`Interpreter.handle`);
    the flagged ones are added to the events returned, the others dropped.

    Per key, reads that start within :data:`ANNOUNCE_BRIEF_S` of the last one's end are one
    appearance, and a key is learned under the gate of :data:`ANNOUNCE_MIN_N`. The first event
    of each short appearance is flagged, but text that stays on a screen
    (:func:`_held_runs` with the key as the phrase and :func:`_announce_screen`: the line without
    every learned key and the words in at least half of the key's lines, so another word of the
    announcement is no name) keeps only its first. The event type stays as it was."""
    by_key: dict[str, list[dict[str, Any]]] = {}
    for e in (*events, *extra):
        if e.get("type") == "bigtext" and e.get("unknown"):
            for key in _announce_keys(e.get("text") or ""):
                by_key.setdefault(key, []).append(e)
    shown: dict[str, list[dict[str, Any]]] = {}  # learned key -> first events of its appearances
    for key, found in by_key.items():
        apps: list[list[dict[str, Any]]] = []
        end = 0.0
        for e in sorted(found, key=lambda e: e["t"]):
            if apps and e["t"] - end <= ANNOUNCE_BRIEF_S:
                apps[-1].append(e)
                end = max(end, e["end"])
            else:
                apps.append([e])
                end = e["end"]
        spans = [max(x["end"] for x in a) - a[0]["t"] for a in apps]
        brief = [a for a, span in zip(apps, spans, strict=True) if span <= ANNOUNCE_LONG_S]
        starts = [a[0]["t"] for a in brief]
        gaps = [b - a for a, b in pairwise(starts)]
        gap = float(np.median(gaps)) if gaps else 0.0
        if (
            len(brief) < ANNOUNCE_MIN_N
            or len(apps) - len(brief) > ANNOUNCE_LONG_SHARE * len(apps)
            or gap < ANNOUNCE_MIN_GAP_S
            or len({int(t // ANNOUNCE_PART_S) for t in starts}) < ANNOUNCE_MIN_PARTS
            or sum(spans) > ANNOUNCE_MAX_SHARE * (end - apps[0][0]["t"])
            or float(np.median([abs(g - gap) for g in gaps])) <= ANNOUNCE_REGULAR * gap
        ):
            continue
        shown[key] = [a[0] for a in brief]
    learned = set(shown)
    for key, firsts in shown.items():
        # the announcement's own words, short ones too ("YOU", "RED"): tokens in at least half
        # of the key's lines; a name beside it repeats only within a burst
        counts: dict[str, int] = {}
        for e in by_key[key]:
            for w in set(norm(e.get("text") or "").split()):
                counts[w] = counts.get(w, 0) + 1
        fixed = {w for w, n in counts.items() if 2 * n >= len(by_key[key])}
        runs = _held_runs(
            firsts,
            lambda e, k=key: k,
            lambda e, k=key, f=fixed: _announce_screen(e, k, learned, f),
        )
        held = {id(e) for run in runs for e in run[1:]}
        for e in firsts:
            if id(e) not in held:
                e["announce"] = True
                e.setdefault("announce_words", []).append(key)
    return [*events, *(e for e in extra if e.get("announce"))]


def link_teamkills(events: list[dict[str, Any]], generic_teamkills: bool = False) -> None:
    """(Re)compute the ``teamkill`` flag of kill events in place.

    A kill is a teamkill only when ``generic_teamkills`` (the preset's
    ``feed.teamkills``: it trusts its colours) and both name colours read as ally, and never
    one read during a replay (``replay``, :func:`mark_replay_kills`).
    Applied to cached results too, so the rule can change without re-OCR.
    """
    for e in events:
        if e.get("type") == "kill":
            e["teamkill"] = bool(
                generic_teamkills
                and not e.get("replay")
                and e.get("killer_team") == "ally"
                and e.get("victim_team") == "ally"
            )


# Replays (#1069): a "replay" region (the vision HUD map's replay or killcam marker,
# :mod:`cutpoint.events.hud_map`) with text in it, REPLAY_MIN_LETTERS letters at least, in
# text like the region's learned marker (``marker``, :func:`cutpoint.events.regions.marker_seen`:
# a round notice or a name shown in the same place is no replay), read REPLAY_MIN_SIGHTINGS
# times or on screen for REPLAY_MIN_S (the det gate reads a still marker once and keeps it
# while its text boxes stay), is a replay on screen from its first read to its last. A kill
# first read then, or within one read interval after it (never before: a replay often starts
# right after the live kill it shows, which stays the player's), is a kill shown again (a
# killcam, an end-of-round replay): it already happened live, so it is no kill or death of the
# player and no teamkill. The event stays, marked ``replay`` (``replay_of``: the time of the
# live read of the same kill, when there is one), and scores like another player's kill
# (nothing of its own: the player's kills are the only kills that score).
# A replay can go on after its marker is gone (another point of view): a kill read within
# REPLAY_CHAIN_S after a replay span's end, or after the last kill so taken, is in the replay
# too, up to REPLAY_CHAIN_MAX_S after the marker's end (a busy feed does not chain on for
# ever). And a kill read again with the killer and victim of a live kill read before a replay
# started, within REPLAY_COPY_S of it, is that kill shown again (a kill of the player or a
# death of the player alike), when it is read no later after the replay's start than the live
# kill was before it, plus REPLAY_CHAIN_S (a replay runs at about real speed). Both need a replay span: a game without a
# marker found never loses a kill read twice (a respawn game can have the same pair twice).
REPLAY_MIN_LETTERS = 3
REPLAY_MIN_SIGHTINGS = 2
REPLAY_MIN_S = 1.5
REPLAY_CHAIN_S = 8.0
REPLAY_CHAIN_MAX_S = 20.0
REPLAY_COPY_S = 60.0


def replay_spans(events: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """The ``(start, end)`` of the ``replay`` events read :data:`REPLAY_MIN_SIGHTINGS` times or
    shown for :data:`REPLAY_MIN_S`."""
    return [
        (float(e["t"]), float(e["end"]))
        for e in events
        if e.get("type") == "replay"
        and (
            e.get("sightings", 1) >= REPLAY_MIN_SIGHTINGS
            or float(e["end"]) - float(e["t"]) >= REPLAY_MIN_S
        )
    ]


def mark_replay_kills(
    events: list[dict[str, Any]], spans: list[tuple[float, float]], pad: float
) -> int:
    """Mark the kills shown again in a replay as ``replay`` and clear their player and
    teamkill flags, in place: those first read in a replay span (or ``pad`` seconds after it,
    never before it), those read on within :data:`REPLAY_CHAIN_S` after it (the span grows
    with each, up to :data:`REPLAY_CHAIN_MAX_S` after the marker's end) and copies of a live
    kill read before a span started, within :data:`REPLAY_COPY_S` of it and no later after
    the span's start than the live kill was before it (plus :data:`REPLAY_CHAIN_S`). A copy
    gets the live kill's time as ``replay_of``; the live kill keeps its credit. Returns how
    many."""
    n = 0
    live: list[dict[str, Any]] = []
    # [start, end so far, the marker's own end]
    marks = sorted([float(a), float(b), float(b)] for a, b in spans)
    for e in sorted((e for e in events if e.get("type") == "kill"), key=lambda e: e["t"]):
        t = float(e["t"])
        span = next((s for s in marks if s[0] <= t <= s[1] + pad), None)
        if span is None:
            span = next(
                (
                    s
                    for s in marks
                    if s[1] < t <= min(s[1] + REPLAY_CHAIN_S, s[2] + REPLAY_CHAIN_MAX_S)
                ),
                None,
            )
            if span is not None:
                span[1] = t  # the replay goes on (another point of view)

        def replayed(lt: float, t: float = t) -> bool:
            """A replay started between the live read at ``lt`` and ``t``, and ``t`` is no
            later after its start than ``lt`` was before it (plus REPLAY_CHAIN_S)."""
            return any(lt < s[0] <= t and t - s[0] <= s[0] - lt + REPLAY_CHAIN_S for s in marks)

        same = [
            k
            for k in live
            if t - float(k["t"]) <= REPLAY_COPY_S
            and _names_match(k.get("killer"), e.get("killer"))
            and _names_match(k.get("victim"), e.get("victim"))
            and replayed(float(k["t"]))
        ]
        if span is None and not same:
            live.append(e)
            continue
        if same:
            e["replay_of"] = same[-1]["t"]
        e["replay"] = True
        for k in ("player", "player_kill", "player_death", "teamkill"):
            if k in e:
                e[k] = False
        n += 1
    return n


def _names_match(a: Any, b: Any) -> bool:
    """Whether two OCR reads of a name are the same name (letters and digits, case and a
    misread letter or two aside)."""
    from difflib import SequenceMatcher  # noqa: PLC0415

    x = "".join(ch for ch in str(a or "").lower() if ch.isalnum())
    y = "".join(ch for ch in str(b or "").lower() if ch.isalnum())
    return bool(x and y) and SequenceMatcher(None, x, y, autojunk=False).ratio() >= 0.8


def derive_streaks(events: list[dict[str, Any]], window_s: float = 20.0) -> None:
    """Add ``multikill`` events for 2+ player kills within ``window_s`` (in place).

    Only feed kills (they carry ``verb``) are considered; a self-kill
    (``player_death`` set too) is no kill here. Idempotent: old derived events are dropped first.
    """
    events[:] = [e for e in events if e.get("type") != "multikill"]
    kills = sorted(
        (
            e
            for e in events
            if e.get("type") == "kill"
            and e.get("verb")
            and e.get("player_kill")
            and not e.get("player_death")
        ),
        key=lambda e: e["t"],
    )
    i = 0
    while i < len(kills):
        j = i
        while j + 1 < len(kills) and kills[j + 1]["t"] - kills[j]["t"] <= window_s:
            j += 1
        if j > i:
            n = j - i + 1
            word = {2: "DOUBLE", 3: "TRIPLE"}.get(n, f"{n}x")
            # a player popup's kill names no victim (#1534)
            victims = ", ".join(k["victim"] for k in kills[i : j + 1] if k.get("victim"))
            events.append(
                {
                    "t": kills[i]["t"],
                    "end": kills[j]["t"],
                    "type": "multikill",
                    "text": f"{word} KILL" + (f" ({victims})" if victims else ""),
                    "kills": n,
                    "player": True,
                    "confidence": 1.0,
                    "region": kills[i].get("region"),
                    "kind": "ocr",
                }
            )
        i = j + 1
    events.sort(key=lambda e: e["t"])
