"""Per-game HUD regions for OCR, in 1920x1080 reference pixels.

Games use JSON presets, looked up in this order: the project's
``<project>/hud_presets/<game>.json``, then the user presets in
``<CUTPOINT_HOME>/presets`` (where region discovery writes by default). They are
written by region discovery (:mod:`cutpoint.events.discover`) and calibrated
by hand. No game presets ship with the package.

The user folder is the installed, trusted tier. Project presets are per-project
overrides and are never trusted.

Preset JSON::

    {"game": "my-game", "title": "My Game", "match": ["my game"],
     "player_tags": [],
     "regions": [{"name": "killfeed", "x": 1400, "y": 40, "w": 500, "h": 160,
                  "kind": "feed", "gate": "det", "every": 1}, ...],
     "banner_phrases": ["ROUND WON", ...],
     "feed": {"kill_words": {"eliminated": "kill", ...}, "colors": {...}},
     "bigtext": true,
     "view": "first-person", "hype": "  hype: 0-1 ...\\n",
     "events": [{"name": "objective", "when": [...], "score": 6}, ...]}

``view`` and ``hype`` adjust the VLM prompt; ``events`` defines event types
(:mod:`cutpoint.events.eventtypes`), whose banner ``prefix`` phrases are
added to the phrases of JSON presets.

Region entries take any :class:`Region` field (``gate``, ``every``, ``det_scale``,
...); missing ones use the defaults (``gate`` ``"det"``). A ``gate`` other than ``"det"`` or
``"read"`` (the ``"mask"`` gate of older presets) reads as ``"det"`` with one WARNING. Other keys are ignored: region discovery
marks the extra notice regions it adds where text shows outside every other
region with ``"origin": "outside"``, the regions the vision HUD map added
(:mod:`cutpoint.events.hud_map`) with ``"origin": "vision"`` and the vision model's name for a
discovered region as ``"label"`` (``kill_feed``, ``player_popup``, ``chat``, ...); none of them changes the region
or its cache key, but a discovered preset's ``feed`` region labelled ``chat`` is not read.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import re
import time
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from cutpoint import cache, paths, state
from cutpoint.library import RESERVED_STEMS, case_clash_problem

if TYPE_CHECKING:  # picture.py imports this module
    from cutpoint.events.picture import Picture

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Region:
    """A HUD rectangle to OCR.

    Attributes:
        name: Region id ("killfeed", "banner", ...).
        x, y, w, h: Rectangle in 1920x1080 reference pixels.
        kind: How OCR text is interpreted: "feed" (stacked text lines: "A
            destroyed B" or coloured names), "banner", "bigtext" (large
            centred text), "notice", "player_popup" (the player's own short popup lines, read
            as a notice region is, but a line with a kill word is a kill of the player:
            :meth:`cutpoint.events.ocr_read.Interpreter.handle`), "score" (a small on-screen
            number such as a round score or a counter;
            :class:`cutpoint.events.score_readout.ScoreTracker`) or
            "replay" (a replay or killcam marker the vision HUD map found: text there marks
            a replay, whose kills are no kills of the player;
            :func:`cutpoint.events.tracker.mark_replay_kills`).
        gate: When to run recognition: "det" (the default: RapidOCR text *detection*
            on the crop; recognition only when the text-box layout changed) or "read"
            (detection and recognition on every frame the region is due).
        every: Process the region on every n-th sampled frame only (banners
            need ~1 fps, kill feeds the full OCR rate).
        min_text_h: Generic banners: only text lines at least this tall
            (reference px, for a picture that fills the reference; times the picture's
            scale on other footage, :mod:`cutpoint.events.picture`) count.
        det_scale: "det" gate: run text detection on the crop downscaled by
            this factor (big text survives 0.35x; feeds need ~0.6x).
        upscale: "read" gate: OCR the crop enlarged to this factor of its
            1920x1080 reference size (of the whole frame, also when the source's picture is
            smaller; small, thin digits read far better at 2.5x); 1:
            as decoded. Left out of the cache key at 1, so older keys stay.
        marker: "replay" regions: the marker text discovery's OCR read there most often (the
            vision HUD map learns it from the footage); only text like it (:func:`marker_seen`)
            marks a replay. Empty: any text does. Left out of the cache key when empty.
    """

    name: str
    x: int
    y: int
    w: int
    h: int
    kind: str
    gate: str = "det"
    every: int = 1
    min_text_h: int = 0
    det_scale: float = 1.0
    upscale: float = 1.0
    marker: str = ""

    def key(self) -> dict[str, Any]:
        """Cache-key dict (also the region's preset JSON entry): every field, ``upscale``
        only when it is not 1, ``marker`` only when set."""
        d = asdict(self)
        if self.upscale == 1.0:
            del d["upscale"]
        if not self.marker:
            del d["marker"]
        return d


def letters(text: str) -> str:
    """The letters of ``text``, lower case (how marker texts are compared)."""
    return "".join(ch for ch in text.lower() if ch.isalpha())


def _reserved_head(head: str) -> bool:
    """Whether ``head`` (a name up to its first dot, ``~`` marks removed) is a Windows device
    name such as "con" or "LPT1 " (Windows reads "con.json" and "con.x.json" as the device)."""
    return head.rstrip("~").rstrip(" ").lower() in RESERVED_STEMS


def key_stem(key: str) -> str:
    """The file or folder name a game ``key`` is saved under (without ``.json``): the key,
    except that a key Windows reads as a device name ("con", "NUL.x", "com1") gets a ``~``
    after the part before its first dot ("con~", "NUL~.x"). A key that is that name plus
    ``~`` ("con~") gets one more, so two keys never share a name; :func:`stem_key` undoes it."""
    head, dot, rest = key.partition(".")
    return f"{head}~{dot}{rest}" if _reserved_head(head) else key


def stem_key(stem: str) -> str:
    """The game key of a preset file stem: the inverse of :func:`key_stem`."""
    head, dot, rest = stem.partition(".")
    return f"{head[:-1]}{dot}{rest}" if head.endswith("~") and _reserved_head(head) else stem


def key_path(folder: Path, key: str, suffix: str = "") -> Path:
    """``folder / <key_stem(key)><suffix>``; a file or folder already there under the plain
    key (made on Linux or macOS before the name was escaped) stays the one in use, unless that
    name is another key's escaped one ("con~" for "con"). ``os.path`` probes: a busy device
    name such as COM1 may make ``Path.is_file`` raise."""
    plain = folder / f"{key}{suffix}"
    if key_stem(key) == key:
        return plain
    if stem_key(key) == key and (os.path.isfile(plain) or os.path.isdir(plain)):  # noqa: PTH112, PTH113
        return plain
    return folder / f"{key_stem(key)}{suffix}"


def marker_seen(text: str, marker: str) -> bool:
    """Whether OCR ``text`` reads like the replay ``marker`` (both compared by their
    :func:`letters`): a common run of at least 3 letters and 60% of the longer one, so a
    partial or misread marker ("DREPL" or "DREPLAY" for "REPLAY") counts and other text (a
    round notice, a name such as "Playmaker") does not."""
    from difflib import SequenceMatcher  # noqa: PLC0415

    a, b = letters(text), letters(marker)
    if not a or not b:
        return False
    m = SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
    return m.size >= max(3, 0.6 * max(len(a), len(b)))


GATES = ("det", "read")  # the gates a region may have (Region.gate)
REF_W, REF_H = 1920, 1080  # the reference frame the region rectangles are in
_WARNED: set[tuple[Any, ...]] = state.register_container(
    __name__, "_WARNED", set()
)  # region warnings given, one per region and place


# the frame mapping (:class:`RefMap`); 3: one scale for x and y, the frame centred in the
# reference (#1265); 4: discovery and the OCR read measure their limits against the picture
# inside the frame's black bars (:mod:`cutpoint.events.picture`, #1533). Discovered records,
# presets and HUD maps of frames that are not 16:9 made with another one are made again; a
# raw OCR read of such a frame is keyed with it
REF_VERSION = 4


@dataclass(frozen=True)
class RefMap:
    """Where a frame sits in the 1920x1080 reference (#1265). A frame within
    :data:`ASPECT_TOL` of 16:9 (:func:`is_ref_aspect`) fills it, x and y scaled on their own;
    any other is scaled by one factor for x and y so that the whole frame fits inside it,
    centred: a wider one (21:9) touches its left and right edges with bands above and below, a
    narrower one (4:3, 9:16) its top and bottom with bands left and right. A picture
    letterboxed inside the frame is read where it is, at its smaller reference size.

    Attributes:
        to_ref_x, to_ref_y: Reference px per frame px (equal unless the frame is 16:9-ish).
        to_px_x, to_px_y: Frame px per reference px.
        ox, oy: The frame's left and top edge in reference px (0 on the side it touches).
    """

    to_ref_x: float
    to_ref_y: float
    to_px_x: float
    to_px_y: float
    ox: float = 0.0
    oy: float = 0.0

    def ref_x(self, x: float) -> float:
        """Frame x to reference x."""
        return x * self.to_ref_x + self.ox

    def ref_y(self, y: float) -> float:
        """Frame y to reference y."""
        return y * self.to_ref_y + self.oy

    def px_x(self, x: float) -> float:
        """Reference x to frame x."""
        return (x - self.ox) * self.to_px_x

    def px_y(self, y: float) -> float:
        """Reference y to frame y."""
        return (y - self.oy) * self.to_px_y

    def rect(
        self, x: float, y: float, w: float, h: float, width: int, height: int, min_side: int = 0
    ) -> tuple[int, int, int, int]:
        """A reference rectangle in the ``width`` x ``height`` frame: even values, the part
        inside the frame (width or height not positive when none of it is); a side at least
        ``min_side`` px before it is cut to the frame."""
        fx, fy = int(self.px_x(x)) // 2 * 2, int(self.px_y(y)) // 2 * 2
        fw = max(min_side, int(w * self.to_px_x) // 2 * 2)
        fh = max(min_side, int(h * self.to_px_y) // 2 * 2)
        if fx < 0:  # in the band left of the frame
            fx, fw = 0, fw + fx
        if fy < 0:
            fy, fh = 0, fh + fy
        return fx, fy, min(fw, width - fx), min(fh, height - fy)


IDENTITY = RefMap(1.0, 1.0, 1.0, 1.0)  # values that are reference px already
# a frame whose aspect is within this share of 16:9 (1366x768, 854x480) fills the reference
ASPECT_TOL = 0.02


def is_ref_aspect(width: float, height: float) -> bool:
    """Whether a ``width`` x ``height`` frame is 16:9 within :data:`ASPECT_TOL`: it fills the
    reference, x and y scaled on their own, as every frame did before #1265."""
    return height > 0 and abs(width / height / (REF_W / REF_H) - 1) <= ASPECT_TOL


def ref_map(width: float, height: float) -> RefMap:
    """How a ``width`` x ``height`` frame maps to the reference (:class:`RefMap`). The one place
    a frame size becomes reference px: every reader, discovery and the vision boxes use it."""
    if is_ref_aspect(width, height):
        return RefMap(REF_W / width, REF_H / height, width / REF_W, height / REF_H)
    if width * REF_H > height * REF_W:  # wider than 16:9: touches left and right
        s, k = REF_W / width, width / REF_W
        return RefMap(s, s, k, k, 0.0, (REF_H * width - height * REF_W) / (2 * width))
    s, k = REF_H / height, height / REF_H
    return RefMap(s, s, k, k, (REF_W * height - width * REF_H) / (2 * height))


def clamp_box(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int] | None:
    """The part of the rectangle inside the 1920x1080 reference frame, or None when
    its width or height is not positive or none of it is inside."""
    if w <= 0 or h <= 0:
        return None
    x0, y0, x1, y1 = max(0, x), max(0, y), min(REF_W, x + w), min(REF_H, y + h)
    return (x0, y0, x1 - x0, y1 - y0) if x1 > x0 and y1 > y0 else None


def guard_entry(entry: dict[str, Any], where: str) -> dict[str, Any] | None:
    """A region (preset entry or :meth:`Region.key`) kept inside the reference frame.

    Clamped to the frame when that leaves a rectangle of positive size (WARNING naming
    the region and both rectangles); None, with a WARNING, when its width or height is not
    positive or it lies wholly outside. Each warning is given once per region and ``where``.
    """
    box = tuple(entry.get(k) for k in ("x", "y", "w", "h"))
    name = entry.get("name", "?")
    try:
        ints = tuple(int(v) for v in box)  # type: ignore[arg-type]
        got = clamp_box(*ints)
    except (TypeError, ValueError):
        ints, got = box, None
    if got == ints:
        return entry
    shown = "{}@{},{} {}x{}".format(name, *box)
    if (where, shown) not in _WARNED:
        _WARNED.add((where, shown))
        if got is None:
            logger.warning("%s: region %s dropped: empty or outside the frame", where, shown)
        else:
            logger.warning("%s: region %s clamped to %d,%d %dx%d", where, shown, *got)
    return None if got is None else entry | dict(zip("xywh", got, strict=True))


def guard_regions(regions: Iterable[Region], where: str) -> list[Region]:
    """``regions`` kept inside the reference frame (:func:`guard_entry`), others dropped."""
    out = []
    for r in regions:
        kept = guard_entry({"name": r.name, "x": r.x, "y": r.y, "w": r.w, "h": r.h}, where)
        if kept is not None:
            out.append(replace(r, x=kept["x"], y=kept["y"], w=kept["w"], h=kept["h"]))
    return out


def _regions(data: dict[str, Any], where: str = "preset") -> tuple[Region, ...]:
    """Regions of preset JSON (unknown keys are ignored); a region outside the frame is
    clamped or dropped (:func:`guard_entry`)."""
    names = {f.name for f in fields(Region)}
    built = []
    for r in as_list(data.get("regions")):
        try:
            entry = {k: v for k, v in r.items() if k in names}
            if entry.get("gate", "det") not in GATES:
                if (where, "gate") not in _WARNED:
                    _WARNED.add((where, "gate"))
                    logger.warning(
                        "%s: region gate %r is not supported any more: read with the det gate",
                        where,
                        entry["gate"],
                    )
                entry["gate"] = "det"
            built.append(Region(**entry))
        except (AttributeError, TypeError):
            shown = repr(r)[:80]
            if (where, shown) not in _WARNED:
                _WARNED.add((where, shown))
                logger.warning(
                    "%s: region %s dropped: not a region (needs name, kind, x, y, w, h)",
                    where,
                    shown,
                )
    return tuple(guard_regions(built, where))


# The one banner table (#1479): every generic banner phrase, what it does and its VLM window
# seed priority. Each phrase is looked for on screen (merged into every JSON preset's phrases;
# matching is fuzzy, and of nested matches only the longest counts, so "TARGET DESTROYED" is not
# also "DESTROYED"). Its role says what a banner whose text starts with it does
# (:mod:`cutpoint.events.eventtypes` derives its lists from here):
#
# * ``payoff``: scored (the ``banners`` event type), tails a clip and seeds a VLM window with the
#   priority given: an outcome, a feat or the player's own death;
# * ``seed``: seeds a VLM window (``eventtypes.BANNER_SEED``), no points: progress, or a word
#   too common in other text to score on its own;
# * ``detect``: recorded only, no seed and no points: shown while a round or match is still open.
BANNER_ROLES = ("payoff", "seed", "detect")
BANNERS: dict[str, tuple[str, float | None]] = {
    # outcomes of a round or match
    "WON ROUND": ("payoff", 1.3),
    "ROUND WON": ("payoff", 1.3),
    "LOST ROUND": ("payoff", 1.3),
    "ROUND LOST": ("payoff", 1.3),
    "VICTORY": ("payoff", 1.3),
    "DEFEAT": ("payoff", 1.3),
    "YOU WIN": ("payoff", 1.3),
    "YOU LOSE": ("payoff", 1.3),
    "WINNER": ("payoff", 1.3),
    "CHAMPION": ("payoff", 1.3),
    "GAME OVER": ("payoff", 1.3),
    # feats
    "ACE": ("payoff", 2.0),
    "CLUTCH": ("payoff", 2.0),
    "DOUBLE KILL": ("payoff", 0.6),
    "TRIPLE KILL": ("payoff", 0.6),
    "MULTI KILL": ("payoff", 0.6),
    "KILLING SPREE": ("payoff", 0.6),
    "FIRST BLOOD": ("payoff", 0.6),
    "HEADSHOT": ("payoff", 0.6),
    "TARGET DESTROYED": ("payoff", 0.6),
    "SHOT DOWN": ("payoff", 0.6),
    "MISSION ACCOMPLISHED": ("payoff", 0.6),
    "MISSION COMPLETE": ("payoff", 0.6),
    # the player's own end
    "MISSION FAILED": ("payoff", 0.6),
    "YOU DIED": ("payoff", 0.6),
    "WASTED": ("payoff", 0.6),
    # progress, and words other text uses too ("DRAW YOUR WEAPON", "KILLED BY ...")
    "LEVEL UP": ("seed", None),
    "RANK UP": ("seed", None),
    "ACHIEVEMENT": ("seed", None),
    "ACHIEVEMENT UNLOCKED": ("seed", None),
    "NEW RECORD": ("seed", None),
    "DRAW": ("seed", None),
    "DESTROYED": ("seed", None),
    "KILLED": ("seed", None),
    # shown while a round or match is still open
    "MATCH POINT": ("detect", None),
    "OVERTIME": ("detect", None),
    "ELIMINATED": ("detect", None),
}
GENERIC_BANNERS: tuple[str, ...] = tuple(BANNERS)


@dataclass
class HudPreset:
    """Regions and vocabulary for one game.

    Attributes:
        game: Preset key (the preset's ``game``, or a slug of the game's name).
        regions: HUD rectangles to OCR.
        phrases: Banner phrases: the preset's list plus :data:`GENERIC_BANNERS`.
        player_tags: Extra in-game names listed in the preset.
        feed: Feed parsing options (``kill_words``, ``colors``, ...).
        bigtext: Add the generic big-centred-text check.
        path: JSON file the preset came from.
        title: Human-readable game name (VLM prompt).
        view: Camera view for the VLM prompt ("first-person"; empty: none).
        hype: The VLM prompt's hype rubric line (empty: the generic one).
        events: Event types (raw ``events`` entries, see
            :mod:`cutpoint.events.eventtypes`).
        source: The preset's ``source`` ("discovered" for one made by discovery).
        webcams: The boxes (x, y, w, h in reference px) the vision HUD map of a discovered
            preset marked as the streamer's webcam (``discovery.hud_map``, in one frame or
            more): only the still-screen test leaves them out (#1875).
    """

    game: str
    regions: tuple[Region, ...]
    phrases: tuple[str, ...]
    player_tags: tuple[str, ...] = ()
    feed: dict[str, Any] = field(default_factory=dict)
    bigtext: bool = True
    path: Path | None = None
    title: str = ""
    view: str = ""
    hype: str = ""
    events: tuple[dict[str, Any], ...] = ()
    source: str = ""
    webcams: tuple[tuple[int, int, int, int], ...] = ()

    def all_regions(self, picture: Picture | None = None) -> tuple[Region, ...]:
        """Preset regions plus the generic big-text region when enabled, placed on the
        source's ``picture`` (:func:`bigtext_region`)."""
        if self.bigtext and not any(r.kind == "bigtext" for r in self.regions):
            return (*self.regions, bigtext_region(picture))
        return self.regions

    def key(self) -> dict[str, Any]:
        """Extra cache-key fields of the preset. ``webcams`` only when there are any: a preset
        without them keeps the key, so its cached results, it had before #1875."""
        return {
            "phrases": list(self.phrases),
            "feed": self.feed,
            "bigtext": self.bigtext,
            "preset_tags": list(self.player_tags),
            "source": self.source,
        } | ({"webcams": [list(b) for b in self.webcams]} if self.webcams else {})


def bigtext_region(picture: Picture | None = None) -> Region:
    """The generic big-banner check: screen centre, every 6th frame (0.5 fps at the
    default 3 fps), tall text only, detected on a 0.35x downscale.

    The rectangle is given for a picture that fills the reference. With the ``picture`` of a
    frame that is not 16:9 (:mod:`cutpoint.events.picture`) it covers the same part of that
    picture, so it is not on the black bars around it: the inverse of how
    :func:`cutpoint.events.game_fit._centre` takes a box into the picture. None, or a picture
    that fills the reference (16:9), gives the rectangle as it is."""
    x, y, w, h = 300, 110, 1320, 700
    if picture is not None and (picture.x, picture.y, picture.w, picture.h) != (0, 0, REF_W, REF_H):
        x0 = picture.x + round(x * picture.w / REF_W)
        y0 = picture.y + round(y * picture.h / REF_H)
        x1 = picture.x + round((x + w) * picture.w / REF_W)
        y1 = picture.y + round((y + h) * picture.h / REF_H)
        x, y, w, h = x0, y0, x1 - x0, y1 - y0
    return Region(
        "bigtext",
        x,
        y,
        w,
        h,
        "bigtext",
        gate="det",
        every=6,
        min_text_h=36,
        det_scale=0.35,
    )


# folder -> (mtime_ns, sorted *.json, settled)
_preset_listings: dict[str, tuple[int, list[Path], bool]] = state.register_container(
    __name__, "_preset_listings", {}
)
_LISTING_SETTLE_NS = 2_000_000_000  # mtime granularity: FAT/exFAT 2 s, the coarsest we accept


def _preset_listing(folder: Path) -> list[Path]:
    """The sorted ``*.json`` files of ``folder`` (empty when it is no folder), listed again
    when its modification time changes (a file added, removed or renamed; #1267). A listing
    made while the mtime is under 2 s old is not trusted (a file added in the same timestamp
    tick would not change it), like git's racily-clean rule."""
    try:
        mtime = folder.stat().st_mtime_ns
    except OSError:
        _preset_listings.pop(str(folder), None)
        return []
    hit = _preset_listings.get(str(folder))
    if hit is None or hit[0] != mtime or not hit[2]:
        files = sorted(folder.glob("*.json"))
        settled = mtime < time.time_ns() - _LISTING_SETTLE_NS
        hit = _preset_listings[str(folder)] = (mtime, files, settled)
    return hit[1]


def preset_files(project: Path | None = None) -> list[Path]:
    """JSON preset files: project-local first, then user presets."""
    dirs = ([project / "hud_presets"] if project else []) + [paths.presets_dir()]
    return [p for d in dirs for p in _preset_listing(d)]


_warned_invalid: set[Path] = state.register_container(
    __name__, "_warned_invalid", set()
)  # invalid presets already warned about (once per path)
_warned_stale: set[Path] = state.register_container(
    __name__, "_warned_stale", set()
)  # stale presets already noted (once per path)


def new_run() -> None:
    """Forget the presets warned about (:func:`cutpoint.events.eventtypes.new_run` calls it)."""
    _warned_invalid.clear()
    _warned_stale.clear()


# path -> ((mtime_ns, size, file id), parsed JSON): the preset and game_keys.json files read
_parsed: dict[str, tuple[tuple[int, int, int], Any]] = state.register_container(
    __name__, "_parsed", {}
)


def _load_json(path: Path) -> Any:
    """:func:`cutpoint.cache.load_json` of ``path``, parsed once per version of the file
    (#1085 A705): kept by its modification time, size and file id, so an edit or an atomic
    replace reads it again; a file a hold keeps (:func:`cutpoint.cache.hold_outputs`) is read
    each time. Callers must not change what it returns."""
    if cache.is_held(path):
        return cache.load_json(path)
    try:
        st = path.stat()
    except OSError:
        return cache.load_json(path)
    key, hit = (st.st_mtime_ns, st.st_size, st.st_ino), _parsed.get(str(path))
    if hit is not None and hit[0] == key:
        return hit[1]
    data = cache.load_json(path)
    _parsed[str(path)] = (key, data)
    return data


def _read_json(path: Path) -> dict[str, Any] | None:
    data = _load_json(path)
    if not isinstance(data, dict):
        if path not in _warned_invalid:
            _warned_invalid.add(path)
            logger.warning("Ignoring invalid HUD preset %s", path)
        return None
    return data


def is_installed_path(path: Path | None) -> bool:
    """Whether a preset at ``path`` is installed: built in (``path`` None) or a user preset
    (in :func:`~cutpoint.paths.presets_dir`), not a project one."""
    return path is None or path.parent == paths.presets_dir()


def preset_from_dict(data: dict[str, Any], path: Path | None = None) -> HudPreset:
    """Build a :class:`HudPreset` from preset JSON (unknown keys are ignored). In a discovered
    preset, a ``feed`` region the vision model labelled ``chat`` is left out: chat is no kill
    feed (#1479; discovery leaves it out now, an older preset still has it)."""
    if data.get("source") == "discovered":
        data = data | {
            "regions": [
                r
                for r in as_list(data.get("regions"))
                if not (
                    isinstance(r, dict) and r.get("kind") == "feed" and r.get("label") == "chat"
                )
            ]
        }
    phrases = tuple(map(str, data.get("banner_phrases", [])))
    events = tuple(e for e in data.get("events") or [] if isinstance(e, dict))
    phrases = tuple(dict.fromkeys([*phrases, *GENERIC_BANNERS, *_event_phrases(events)]))
    game = str(data.get("game") or (stem_key(path.stem) if path else "game"))
    return HudPreset(
        game=game,
        regions=_regions(data, f"preset {game}"),
        phrases=phrases,
        player_tags=tuple(as_list(data.get("player_tags"))),
        feed=dict(data.get("feed") or {}),
        bigtext=bool(data.get("bigtext", True)),
        path=path,
        title=str(data.get("title", "")),
        view=str(data.get("view", "")),
        hype=str(data.get("hype", "")),
        events=events,
        source=str(data.get("source", "")),
        webcams=_webcam_boxes(data),
    )


# No picture is this many reference px across: a larger value in a preset's box (also NaN
# or inf, which fail the comparison) is a damaged file, and scaling it to frame px would
# overflow (#1875).
BOX_MAX_PX = 1_000_000


def _webcam_boxes(data: dict[str, Any]) -> tuple[tuple[int, int, int, int], ...]:
    """The ``webcam`` boxes of a discovered preset's ``discovery.hud_map`` elements (reference
    px), confirmed or not: the map seldom marks a webcam in two of its frames, and these boxes
    only mask the still-screen test (#1875). Malformed entries are left out."""
    disc = data.get("discovery") if data.get("source") == "discovered" else None
    hud = disc.get("hud_map") if isinstance(disc, dict) else None
    out: list[tuple[int, int, int, int]] = []
    for e in as_list(hud.get("elements")) if isinstance(hud, dict) else []:
        box = e.get("box") if isinstance(e, dict) and e.get("kind") == "webcam" else None
        if not isinstance(box, list) or len(box) != 4:
            continue
        if not all(
            isinstance(v, int | float) and not isinstance(v, bool) and abs(v) <= BOX_MAX_PX
            for v in box
        ):
            continue
        x, y, w, h = (round(v) for v in box)
        if w > 0 and h > 0:
            out.append((x, y, w, h))
    return tuple(dict.fromkeys(out))


def as_list(v: Any) -> list[Any]:
    """A preset value that may be one item or a list, as a list (falsy: empty)."""
    return v if isinstance(v, list) else [v] if v else []


def _event_phrases(events: tuple[dict[str, Any], ...]) -> list[str]:
    """Banner ``prefix`` phrases of event types, so OCR looks for them too."""
    out = []
    for e in events:
        for m in e.get("when") or []:
            if isinstance(m, dict) and m.get("type") == "banner":
                p = m.get("prefix")
                out += [str(x).upper() for x in as_list(p)]
    return out


def stale_mapping(data: dict[str, Any]) -> bool:
    """Whether ``data`` is a discovered preset of footage that is not 16:9, made with another
    frame mapping than :data:`REF_VERSION` (``discovery.mapping``): its rectangles sit in the
    wrong place."""
    disc = data.get("discovery")
    if data.get("source") != "discovered" or not isinstance(disc, dict):
        return False
    res = disc.get("source_resolution")
    if disc.get("mapping") == REF_VERSION or not isinstance(res, list) or len(res) != 2:
        return False
    try:
        w, h = float(res[0]), float(res[1])
    except (TypeError, ValueError):
        return False
    return h > 0 and not is_ref_aspect(w, h)


def load_preset(game: str | None, project: Path | None = None) -> HudPreset | None:
    """The HUD preset for ``game``.

    Lookup order: project, then user (``<CUTPOINT_HOME>/presets``). A discovered
    preset of footage that is not 16:9 made with an older frame mapping is skipped
    (:func:`stale_mapping`), so discovery makes it again.

    Returns:
        The preset, or None when ``game`` has none (discovery can create one).
    """
    if not game:
        return None
    for path in preset_files(project):
        data = _read_json(path)
        if data and (data.get("game") or stem_key(path.stem)) == game:
            if stale_mapping(data):
                if path not in _warned_stale:
                    _warned_stale.add(path)
                    logger.info("Ignoring HUD preset %s: made with an older frame mapping", path)
                continue  # a fresh preset of the same game further on still counts
            return preset_from_dict(data, path)
    return None


def _fold(text: str) -> str:
    """``text`` NFC-normalised and case-folded (how hints and paths are compared)."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())


_KINDS = ("HUD preset", "discovery folder")  # the order :func:`_twins` decides in


def _fs_fold(text: str) -> str:
    """``text`` as a case-insensitive file system compares it: NFC (macOS keeps names
    decomposed) and simple lower case. Not :func:`_fold`: ``casefold`` also merges "ß" with
    "ss" and "ﬁ" with "fi", which NTFS and APFS keep apart."""
    return unicodedata.normalize("NFC", text).lower()


def game_key_clash(
    key: str, project: Path | None = None, kinds: tuple[str, ...] = _KINDS
) -> str | None:
    """Why ``key`` must not be used: a HUD preset (project or user) or a ``discovery`` folder
    of ``project`` has a name that differs from it only in case or Unicode form, so they would
    be one file or folder on Windows and macOS: a lookup misses it and discovery would write
    over it. The message names that file or folder. Presets decide (see :func:`_twins`): none
    when a preset has the key's own name, whatever the folders are called. ``kinds``: which
    of the two to compare with. Compares the listed names, not the disk, so it is the same
    on every OS. None when clear."""
    for kind, name, path in _twins(key, project, kinds):
        msg = case_clash_problem([name], key, kind, _fs_fold, "case or Unicode form")
        return f"HUD preset key {key!r}: {msg} ({path}); use that name"
    return None


def _taken_names(project: Path | None) -> list[tuple[str, str, Path]]:
    """``(kind, name, path)`` of every HUD preset (project or user; its name is the key
    :func:`load_preset` looks it up by: its ``game``, else its file stem) and, with ``project``,
    every ``discovery`` folder (named by the key's stem). Listed names, not probes of the disk."""
    out: list[tuple[str, str, Path]] = []
    for p in preset_files(project):
        data = _read_json(p)
        out.append(("HUD preset", str((data or {}).get("game") or stem_key(p.stem)), p))
    if project is not None:
        out += [("discovery folder", stem_key(d.name), d) for d in _discovery_folders(project)]
    return out


def _twins(
    key: str, project: Path | None, kinds: tuple[str, ...] = _KINDS
) -> list[tuple[str, str, Path]]:
    """The :func:`_taken_names` whose name differs from ``key`` only in case or Unicode form
    (:func:`_fs_fold`). Presets decide, the folders follow: when a preset has the name ``key``
    there are none; else the presets that differ from it are the twins; only when no preset
    matches at all, the folders are looked at the same way (one with the name: none; else the
    ones that differ)."""
    taken = _taken_names(project)
    for kind in kinds:
        names = [t for t in taken if t[0] == kind]
        if any(name == key for _, name, _ in names):
            return []
        if twins := [t for t in names if _fs_fold(t[1]) == _fs_fold(key)]:
            return twins
    return []


def discovery_dir(project: Path, key: str) -> Path:
    """The ``discovery`` folder of ``key``: :func:`key_path`, except that an existing folder
    whose name differs from the key's only in case or Unicode form (the key was adopted from a
    preset spelt otherwise, :func:`adopt_key`) is the one used, so none is made beside it on a
    case-sensitive disk. Several such folders: the one of the key's own name, else the first
    in sorted order (DEBUG line); a folder holds only discovery work that can be made again,
    so no data is at stake in the choice."""
    root = project / "discovery"
    names = sorted(d.name for d in _discovery_folders(project))
    if not names or any(stem_key(n) == key for n in names):
        return key_path(root, key)
    twins = [n for n in names if _fs_fold(stem_key(n)) == _fs_fold(key)]
    if not twins:
        return key_path(root, key)
    if len(twins) > 1:
        logger.debug("Several discovery folders match %r (%s); using %s", key, twins, twins[0])
    return root / twins[0]


def _discovery_folders(project: Path) -> list[Path]:
    """The folders in ``<project>/discovery`` (none when there is no such folder)."""
    with contextlib.suppress(OSError):
        return [d for d in (project / "discovery").iterdir() if d.is_dir()]
    return []


def adopt_key(key: str, project: Path | None = None) -> tuple[str, list[Path]]:
    """For a key Cutpoint detected (nothing the user typed): the spelling an existing HUD preset
    or ``discovery`` folder has when it differs only in case or Unicode form (the same game),
    so that preset is used and no second file or folder is made beside it. ``(key, [])`` when
    there is none. When several presets spell it in more than one way (possible on a
    case-sensitive file system), ``(key, their paths)``: the caller does not guess. Several
    folders do not make it ambiguous: the key stays as detected and :func:`discovery_dir`
    picks the folder the same way every time (no data is at stake)."""
    twins = _twins(key, project)
    names = {name for _, name, _ in twins}
    if len(names) > 1:
        if twins[0][0] == "discovery folder":
            return key, []
        return key, [p for _, _, p in twins]
    return (names.pop() if names else key), []


def preset_for_path(
    path: str, override: str | None = None, project: Path | None = None
) -> str | None:
    """Game key for ``path`` (or ``override`` when not "auto").

    The ``match`` hints of JSON presets, in lookup order (project, user), compared ignoring
    case and Unicode normalisation form (a decomposed "é" matches a composed one, #1728).
    Returns None when nothing matches (see :func:`game_key_for_path`).
    """
    if override and override != "auto":
        return override
    low = _fold(path)
    for p in preset_files(project):
        data = _read_json(p) or {}
        if any(_fold(str(h)) in low for h in as_list(data.get("match"))):
            return str(data.get("game") or stem_key(p.stem))
    return None


_DATE_RE = re.compile(r"\s+\d{4}[.\-_]\d{2}[.\-_]\d{2}.*$")

# folder names that say nothing about the game: footage of many games lands in them, so
# their name would give unrelated games one preset (#822)
GENERIC_FOLDERS = frozenset(
    {
        "videos",
        "vods",
        "captures",
        "recordings",
        "clips",
        "gameplay",
        "footage",
        "desktop",
        "downloads",
        "src",
        "replay",
    }
)
_DIGITS_RE = re.compile(r"[0-9-]+")


def _is_generic(slug: str) -> bool:
    """Whether a slug names no game: one of :data:`GENERIC_FOLDERS`, "game" (also the slug
    of a name without letters or digits, such as "🎮" or "___"), at most two ASCII characters
    ("a", "b2"; two Han characters such as "星海" name a game, #1095) or only digits and dashes
    (a date or a number)."""
    return (
        slug in GENERIC_FOLDERS
        or slug == "game"
        or (len(slug) <= 2 and slug.isascii())
        or bool(_DIGITS_RE.fullmatch(slug))
    )


def game_key_for_path(path: str, override: str | None = None, project: Path | None = None) -> str:
    """Like :func:`preset_for_path` but never None.

    Order: ``override`` and the presets' ``match`` hints (:func:`preset_for_path`), then
    the decision the HUD fit check of an earlier run recorded for this file in
    ``<project>/discovery/game_keys.json`` (:func:`decided_entry`; only with ``project``),
    then the first guess (:func:`first_guess`), spelt as an existing preset or discovery folder
    spells it when they differ only in case (:func:`adopt_key`). Lookup only: the fit check
    runs in :func:`cutpoint.events.pipeline._discover`.
    """
    known = preset_for_path(path, override, project)
    if known:
        return known
    guess = first_guess(path, project)
    entry = decided_entry(path, project, guess) if project is not None else None
    return adopt_key(str(entry["key"]) if entry else guess, project)[0]


def first_guess(path: str, project: Path | None = None) -> str:
    """The game key a file's name and folder suggest.

    A slug of the game name, taken from a recorder-style file name
    ("Some Game 2024.11.14 - 19.01.53.09.DVR.mp4" -> "some-game") unless that name is
    generic (see :func:`_is_generic`; "Desktop 2024.11.14 ... .DVR.mp4" of a desktop
    capture), else the parent folder's name unless it is generic, else the file name
    without extension. In a generic folder, files named by a date or number only (OBS:
    "2026-11-08 19-01-53.mkv"), or by a generic recorder name and a date ("Replay
    2026-11-08 19-01-53.mkv", "Desktop 2024.11.14 ... .DVR.mp4"), share the key of the first such video in the folder, by
    name (:func:`date_group`), so one game recorded there gets one discovery; the
    fit check splits other games off.
    """
    p = Path(path)
    stem = _DATE_RE.sub("", p.stem)
    if stem != p.stem and not _is_generic(_game_slug(stem)):
        name = stem
    elif p.parent.name and not _is_generic(_game_slug(p.parent.name)):
        name = p.parent.name
    else:
        name = date_group(path, project)[1] or p.stem
    return _game_slug(name)


def _date_only(stem: str) -> bool:
    """Whether a file name says only when it was recorded: digits and separators, or a
    recorder-style name whose game part is generic ("Replay 2026-11-08 19-01-53",
    "Desktop 2024.11.14 - 19.01.53.09.DVR")."""
    if _DIGITS_RE.fullmatch(_game_slug(stem)):
        return True
    game = _DATE_RE.sub("", stem)
    return game != stem and _is_generic(_game_slug(game))


_listings: dict[tuple[str, int], list[str]] = state.register_container(
    __name__, "_listings", {}
)  # (folder, mtime_ns) -> sorted date stems


def _date_stems(folder: Path) -> list[str]:
    """The names (without extension) of the date-named videos in ``folder``, sorted; cached
    per folder and modification time. Raises OSError when it cannot be listed."""
    from cutpoint.utils import VIDEO_EXTS  # noqa: PLC0415

    key = (str(folder), folder.stat().st_mtime_ns)
    if key not in _listings:
        _listings[key] = sorted(
            q.stem
            for q in folder.iterdir()
            if q.suffix.lower() in VIDEO_EXTS and _date_only(q.stem) and q.is_file()
        )
    return _listings[key]


def date_group(path: str, project: Path | None = None) -> tuple[str, str | None]:
    """For a file named by a date or number only, or by a generic recorder name and a date
    (:func:`_date_only`), in a named folder: the folder's
    :func:`source_id` and the name (without extension) of the first such video in it,
    sorted by name. With ``project``, the name recorded in ``game_keys.json`` for the folder
    wins (deleting the oldest recording, or a folder offline, changes no key); otherwise the
    folder is listed, or the folder of its ``source_remap`` copy when it cannot be. The name
    is None for other files and when no folder can be listed."""
    p = Path(path)
    folder = source_id(p.parent)
    if not p.parent.name or not _date_only(p.stem):
        return folder, None
    if project is not None:
        stored = load_game_groups(project).get(folder)
        if isinstance(stored, str) and stored:
            return folder, stored
    try:
        stems = _date_stems(p.parent)
    except OSError:
        from cutpoint.config import remap_source  # noqa: PLC0415

        try:
            stems = _date_stems(remap_source(path).parent)
        except OSError:
            return folder, None
    return folder, stems[0] if stems else None


# --------------------------------------------------------------------------- fit decisions
# The HUD fit check (cutpoint.events.game_fit) records per source which key it decided in
# <project>/discovery/game_keys.json, so later runs and every reader of the key agree:
# {"version": 1, "sources": {"<path>": {"tag", "guess", "key", "fit"}}}
GAME_KEYS_VERSION = 1


def game_keys_path(project: Path) -> Path:
    """The fit check's decisions of ``project``."""
    return project / "discovery" / "game_keys.json"


def source_id(path: str | Path) -> str:
    """A source's entry name in ``game_keys.json``: its absolute path, case-folded where
    the file system ignores case."""
    return os.path.normcase(Path(path).absolute())


def source_tag(path: str | Path, io_path: Path | None = None) -> str:
    """Short digest of a source's path and the size and mtime of the file read for it
    (``io_path``, by default its ``source_remap`` copy or the path itself), like the key of
    :func:`cutpoint.cache.source_dir`."""
    key = str(Path(path))
    if io_path is None:
        from cutpoint.config import remap_source  # noqa: PLC0415

        io_path = remap_source(path)
    try:
        st = io_path.stat()
        key += f"|{st.st_size}|{st.st_mtime_ns}"
    except OSError:  # gone: the path alone still tells files apart
        pass
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]


def _game_keys_part(project: Path, part: str) -> dict[str, Any]:
    data = _load_json(game_keys_path(project))
    if not isinstance(data, dict) or data.get("version") != GAME_KEYS_VERSION:
        return {}
    got = data.get(part)
    return {str(k): v for k, v in got.items()} if isinstance(got, dict) else {}


def load_game_keys(project: Path) -> dict[str, dict[str, Any]]:
    """The recorded decisions per :func:`source_id`; a missing or unreadable file, or one
    of another version, gives none."""
    return {k: v for k, v in _game_keys_part(project, "sources").items() if isinstance(v, dict)}


def load_game_groups(project: Path) -> dict[str, str]:
    """The recorded first file name per folder of date-named videos (:func:`date_group`)."""
    return {k: v for k, v in _game_keys_part(project, "groups").items() if isinstance(v, str)}


def save_game_keys(
    project: Path, entries: dict[str, dict[str, Any]], groups: dict[str, str] | None = None
) -> None:
    """Write the decisions and the date groups (atomically); ``groups`` None keeps the
    recorded ones."""
    groups = load_game_groups(project) if groups is None else groups
    game_keys_path(project).parent.mkdir(parents=True, exist_ok=True)
    cache.save_json(
        game_keys_path(project),
        {"version": GAME_KEYS_VERSION, "sources": entries, "groups": groups},
    )


def decided_entry(path: str, project: Path, guess: str | None = None) -> dict[str, Any] | None:
    """The recorded decision for ``path`` while it still holds: same file (its
    :func:`source_tag`) and same first guess (``guess``, by default :func:`first_guess`).
    None when there is none or it is stale."""
    entry = load_game_keys(project).get(source_id(path))
    if not entry or not isinstance(entry.get("key"), str) or not entry["key"]:
        return None
    if entry.get("guess") != (guess if guess is not None else first_guess(path, project)):
        return None
    return entry if entry.get("tag") == source_tag(path) else None


# The key a source was last decided to have, kept in its cache folder (#1587): a new project
# over the same file reads it with that preset without the fit check.
# {"version": 1, "key": "<key>", "how": "fit" | "misfit" | "game" | "feed", "from": "<key>"}
# ("from": the key a "feed" move left, absent otherwise)
FOOTAGE_KEY_FILE = "game_key.json"
FOOTAGE_KEY_VERSION = 1


class FootageKey(NamedTuple):
    """A footage's recorded decision: its key, how it was made, and the key a feed move left."""

    key: str
    how: str
    moved_from: str | None = None


def save_footage_key(
    path: str, key: str, how: str, moved_from: str | None = None
) -> OSError | None:
    """Record ``key`` as the decision for the footage ``path`` (atomically, in its cache
    folder), with ``moved_from`` the key a feed move left. The error when the write failed,
    else None; a file that cannot be read records nothing and is not a failure."""
    try:
        folder = cache.source_dir(Path(path))
    except OSError as err:
        logger.debug("%s: no cache folder to record its HUD preset %r: %s", path, key, err)
        return None
    data: dict[str, Any] = {"version": FOOTAGE_KEY_VERSION, "key": key, "how": how}
    if moved_from:
        data["from"] = moved_from
    try:
        cache.save_json(folder / FOOTAGE_KEY_FILE, data)
    except OSError as err:
        # a record is a shortcut for the next project; failing to write it fails nothing
        return err
    return None


def footage_key(path: str) -> FootageKey | None:
    """The decision recorded for the footage ``path`` by :func:`save_footage_key`; None when
    there is none, it is unreadable or of another version, or the file has no cache folder."""
    try:
        folder = cache.source_dir(Path(path), create=False)
    except OSError:
        return None
    data = cache.load_json(folder / FOOTAGE_KEY_FILE)
    if not isinstance(data, dict) or data.get("version") != FOOTAGE_KEY_VERSION:
        return None
    key, how, moved = data.get("key"), data.get("how"), data.get("from")
    if not isinstance(key, str) or not key:
        return None
    return FootageKey(
        key,
        how if isinstance(how, str) else "",
        moved if isinstance(moved, str) and moved else None,
    )


def misfit_key(path: str, taken: Callable[[str], bool]) -> str:
    """The key for a source that does not fit its first guess's HUD preset: a slug of its
    file name (the recorder-style game name when there is one), or
    ``<folder key>-<6 hex digits of its path>`` when that name is generic or ``taken``
    (the key of another group or of a preset)."""
    p = Path(path)
    stem = _DATE_RE.sub("", p.stem)
    name = stem if stem != p.stem and not _is_generic(_game_slug(stem)) else p.stem
    key = _game_slug(name)
    if _is_generic(key) or taken(key):
        digest = hashlib.sha1(source_id(path).encode("utf-8")).hexdigest()[:6]
        key = f"{_game_slug(p.parent.name)}-{digest}"
    return key


def _game_slug(name: str) -> str:
    """Preset key for a game name ("Counter-strike 2" -> "counter-strike-2",
    "vidéo ünï 日本" -> "vidéo-ünï-日本").

    The key is persisted (preset file stem and OCR cache key). The name is NFC-normalised
    and lower-cased; each character that is not a letter or digit (``str.isalnum``) or a
    combining mark (Unicode category M, such as the vowel signs of "हिन्दी") becomes "-",
    runs of "-" collapse to one and leading or trailing ones go; an empty result is
    "game". Non-ASCII letters, digits and marks stay as they are, without folding: "²"
    and "Ⅻ" stay (NFKC would make them "2" and "xii", but also turn "™" into "tm").
    """
    text = unicodedata.normalize("NFC", name).lower()
    slug = "".join(
        c if c.isalnum() or unicodedata.category(c).startswith("M") else "-" for c in text
    )
    return re.sub(r"-+", "-", slug).strip("-") or "game"


def scaled(region: Region, width: int, height: int) -> tuple[int, int, int, int]:
    """Region rectangle in a ``width`` x ``height`` frame (even values, :meth:`RefMap.rect`)."""
    return ref_map(width, height).rect(region.x, region.y, region.w, region.h, width, height)
